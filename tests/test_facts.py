"""Fact map: which facts the patient revealed (fake judge LLM, temporary DB)."""

import asyncio
import sqlite3
from types import SimpleNamespace

from patienos.bot import track_facts
from patienos.config import Settings, get_settings
from patienos.facts import FactTracker, case_facts, last_exchange, parse_reveals
from patienos.models import load_case
from patienos.session import session_from_body, start_conversation
from patienos.store import ConversationStore


def _case():
    return load_case(get_settings().cases_dir / f"{get_settings().default_case}.json")


class _FakeJudge:
    """Stands in for the judge LLM: returns canned replies and records prompts."""

    settings = SimpleNamespace(model="fake-judge")

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def get_llm_adapter(self):
        return SimpleNamespace(get_messages_for_logging=lambda context: context.get_messages())

    async def run_inference(self, context, **kwargs):
        self.prompts.append(context.get_messages()[-1]["content"])
        return self.replies.pop(0)


def test_case_facts_cover_symptoms_and_hidden_facts_but_not_instructor_data():
    case = _case()
    facts = case_facts(case)
    assert [f.id for f in facts] == [s.id for s in case.presenting_complaint.known_symptoms] + [
        f.id for f in case.hidden_facts
    ]
    assert facts[0].public()["category"] == "Presenting complaint"
    text = " ".join(f.text for f in facts).lower()
    assert case.instructor_only.diagnosis.lower() not in text


def test_last_exchange_joins_doctor_lines_since_the_previous_reply():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi doctor"},
        {"role": "user", "content": "Where is the pain?"},
        {"role": "user", "content": "Does it spread?"},
        {"role": "assistant", "content": "Into my left arm."},
    ]
    assert last_exchange(messages) == (
        messages[:2],
        "Where is the pain?\nDoes it spread?",
        "Into my left arm.",
    )
    assert last_exchange([{"role": "user", "content": "Hello"}]) == ([], "", "")
    # A doctor line after the last reply isn't part of that exchange.
    assert last_exchange([*messages, {"role": "user", "content": "And?"}])[1:] == (
        "Where is the pain?\nDoes it spread?",
        "Into my left arm.",
    )


def test_judge_sees_the_conversation_so_far():
    case = _case()
    judge = _FakeJudge("[]", "[]")
    tracker = FactTracker(case, judge)
    earlier = [
        {"role": "user", "content": "Do you smoke?"},
        {"role": "assistant", "content": "Yes, I do."},
    ]
    asyncio.run(tracker.update("How many a day?", "About twenty.", earlier))
    assert "Doctor: Do you smoke?\nPatient: Yes, I do." in judge.prompts[0]
    asyncio.run(tracker.update("Hello", "Hi"))
    assert "(none: this is the first exchange)" in judge.prompts[1]


def test_parse_reveals_keeps_only_known_ids_and_reads_asked():
    allowed = {"a", "b"}
    assert parse_reveals('[{"id": "a", "asked": false}, {"id": "zzz"}, 3]', allowed) == [
        ("a", False)
    ]
    assert parse_reveals('Sure: [{"id": "b", "asked": true}] is it', allowed) == [("b", True)]
    # Old format, or `asked` missing: counts as asked. Duplicates collapse.
    assert parse_reveals('["a", {"id": "b"}, "a"]', allowed) == [("a", True), ("b", True)]
    assert parse_reveals("none", allowed) == []
    assert parse_reveals("[not json", allowed) == []
    assert parse_reveals(None, allowed) == []


async def test_tracker_asks_only_about_locked_facts_and_keeps_reveal_order():
    case = _case()
    first, second = case.hidden_facts[0].id, case.hidden_facts[1].id
    judge = _FakeJudge(f'["{second}"]', f'["{first}", "{second}"]')
    tracker = FactTracker(case, judge, unlocked=["not-a-fact"])
    assert tracker.unlocked == []

    assert await tracker.update("Does it go anywhere?", "Yes, ...") == [second]
    assert await tracker.update("Anything else?", "Well, ...") == [first]
    assert tracker.unlocked == [second, first]
    assert f'id="{second}"' not in judge.prompts[1]  # already revealed: not asked again

    msg = tracker.message([first])
    assert msg["type"] == "facts" and msg["new"] == [first]
    assert msg["total"] == len(case_facts(case))
    assert [f["id"] for f in msg["unlocked"]] == [second, first]
    assert set(msg["unlocked"][0]) == {"id", "category", "text", "asked"}


async def test_volunteered_facts_are_marked_but_presenting_symptoms_never_are():
    case = _case()
    symptom, hidden = case.presenting_complaint.known_symptoms[0].id, case.hidden_facts[0].id
    judge = _FakeJudge(
        f'[{{"id": "{symptom}", "asked": false}}, {{"id": "{hidden}", "asked": false}}]'
    )
    tracker = FactTracker(case, judge)
    assert await tracker.update("When did it start?", "...") == [symptom, hidden]
    assert tracker.volunteered == {hidden}
    said = {"doctor": "When did it start?", "patient": "..."}  # the exchange that revealed them
    assert tracker.saved() == [
        {"id": symptom, "asked": True, **said},
        {"id": hidden, "asked": False, **said},
    ]
    assert [f["asked"] for f in tracker.message()["unlocked"]] == [True, False]


def test_judge_sees_the_unlock_rule_of_hidden_facts_only():
    case = _case()
    judge = _FakeJudge("[]")
    asyncio.run(FactTracker(case, judge).update("Hello", "Hi"))
    prompt = judge.prompts[0]
    assert prompt.count("<ask_when>") == len(case.hidden_facts)
    assert f"<ask_when>{case.hidden_facts[0].reveal_when}</ask_when>" in prompt


def test_tracker_loads_old_and_new_saved_formats():
    case = _case()
    a, b, c = (f.id for f in case.hidden_facts[:3])
    tracker = FactTracker(
        case, _FakeJudge(), [a, {"id": b, "asked": False}, {"id": c}, "not-a-fact", a]
    )
    assert tracker.unlocked == [a, b, c]
    assert tracker.volunteered == {b}


async def test_track_facts_sends_and_saves_new_facts_after_a_reply():
    case = _case()
    fact = case.hidden_facts[0].id
    tracker = FactTracker(case, _FakeJudge(f'["{fact}"]', "[]"))
    sent, saved = [], []

    class _Aggregator:
        def __init__(self):
            self.handlers = {}

        def event_handler(self, name):
            def deco(fn):
                self.handlers[name] = fn
                return fn

            return deco

    class _Context:
        def get_messages(self):
            return [
                {"role": "user", "content": "Does it spread?"},
                {"role": "assistant", "content": "Into my arm."},
            ]

    async def send(message):
        sent.append(message)

    aggregator = _Aggregator()
    tasks = track_facts(aggregator, _Context(), tracker, send, saved.append)
    reply = aggregator.handlers["on_assistant_turn_stopped"]
    await reply(aggregator, None)
    await reply(aggregator, None)  # nothing new the second time: no message
    await asyncio.gather(*tasks)

    assert saved == [[{"id": fact, "asked": True, "doctor": "Does it spread?", "patient": "Into my arm."}]]
    assert [m["new"] for m in sent] == [[fact]]


def test_store_keeps_revealed_facts_and_resume_loads_them():
    settings = Settings(_env_file=None, anthropic_api_key="test")
    store = ConversationStore(settings.conversations_db)
    conv = start_conversation(settings, store)
    assert conv["facts"] == []
    facts = [{"id": "b", "asked": True}, {"id": "a", "asked": False}]
    store.save_facts(conv["id"], facts)
    assert store.get(conv["id"])["facts"] == facts
    session = session_from_body(settings, {"conversation_id": conv["id"]})
    assert session.unlocked_facts == facts


def test_store_adds_facts_column_to_an_old_database(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE conversations (id TEXT PRIMARY KEY, user_id TEXT, case_id TEXT NOT NULL,"
            " personality_id TEXT NOT NULL, prompt_id TEXT NOT NULL,"
            " messages TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,"
            " updated_at TEXT NOT NULL)"
        )
        db.execute("INSERT INTO conversations VALUES ('x', NULL, 'c', 'p', 'h', '[]', 't', 't')")
    store = ConversationStore(path)
    assert store.get("x")["facts"] == []


async def test_fact_check_is_traced_under_the_turn_and_flags_leaks(span_exporter):
    from opentelemetry import trace

    exporter = span_exporter

    case = _case()
    leaked = case.hidden_facts[0].id
    tracker = FactTracker(case, _FakeJudge(f'[{{"id": "{leaked}", "asked": false}}]'))
    with trace.get_tracer("test").start_as_current_span("turn") as turn:
        turn_ctx = turn.get_span_context()

    handlers = {}

    class _Aggregator:
        def event_handler(self, name):
            return lambda fn: handlers.setdefault(name, fn)

    class _Context:
        def get_messages(self):
            return [
                {"role": "user", "content": "When did it start?"},
                {"role": "assistant", "content": "Monday. Also my arm hurts."},
            ]

    async def send(message):
        pass

    tasks = track_facts(
        _Aggregator(), _Context(), tracker, send, lambda facts: None, turn_context=lambda: turn_ctx
    )
    await handlers["on_assistant_turn_stopped"](None, None)
    await asyncio.gather(*tasks)

    (span,) = [s for s in exporter.get_finished_spans() if s.name == "fact_check"]
    assert span.parent.span_id == turn_ctx.span_id
    assert span.attributes["langfuse.observation.type"] == "evaluator"
    assert span.attributes["gen_ai.request.model"] == "fake-judge"
    assert "<facts>" in span.attributes["langfuse.observation.input"]  # the judge's real prompt
    assert span.attributes["langfuse.observation.metadata.raw_reply"].startswith("[")
    assert span.attributes["langfuse.observation.level"] == "WARNING"
    assert list(span.attributes["langfuse.observation.metadata.volunteered"]) == [leaked]
