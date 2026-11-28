"""Fact map: which facts the patient revealed (fake judge LLM, temporary DB)."""

import asyncio
import sqlite3

from patienos.bot import track_facts
from patienos.config import Settings, get_settings
from patienos.facts import FactTracker, case_facts, last_exchange, parse_ids
from patienos.models import load_case
from patienos.session import session_from_body, start_conversation
from patienos.store import ConversationStore


def _case():
    return load_case(get_settings().cases_dir / "acs_chest_pain_template.json")


class _FakeJudge:
    """Stands in for the judge LLM: returns canned replies and records prompts."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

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
    assert last_exchange(messages) == ("Where is the pain?\nDoes it spread?", "Into my left arm.")
    assert last_exchange([{"role": "user", "content": "Hello"}]) == ("", "")


def test_parse_ids_keeps_only_known_ids():
    allowed = {"a", "b"}
    assert parse_ids('["a", "zzz", 3]', allowed) == ["a"]
    assert parse_ids('Sure: ["b"] is it', allowed) == ["b"]
    assert parse_ids("none", allowed) == []
    assert parse_ids("[not json", allowed) == []
    assert parse_ids(None, allowed) == []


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
    assert set(msg["unlocked"][0]) == {"id", "category", "text"}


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

    assert saved == [[fact]]
    assert [m["new"] for m in sent] == [[fact]]


def test_store_keeps_revealed_facts_and_resume_loads_them():
    settings = Settings(_env_file=None, anthropic_api_key="test")
    store = ConversationStore(settings.conversations_db)
    conv = start_conversation(settings, store)
    assert conv["facts"] == []
    store.save_facts(conv["id"], ["b", "a"])
    assert store.get(conv["id"])["facts"] == ["b", "a"]
    session = session_from_body(settings, {"conversation_id": conv["id"]})
    assert session.unlocked_facts == ["b", "a"]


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
