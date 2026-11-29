from pathlib import Path

import pytest

from patienos.config import Settings
from patienos.dashboard import render_dashboard
from patienos.debrief import (
    Extraction,
    FactJudgement,
    judgements,
    run_debrief,
    score,
    transcript_from_messages,
)
from patienos.models import Importance, load_case

SETTINGS = Settings(_env_file=None)
# The transcript below is a chest-pain consultation, so pin the test case to match.
CASE = load_case(Path(__file__).parent / "fixtures" / "acs_chest_pain_template.json")

MESSAGES = [
    {"role": "user", "content": "Hello, I'm Dr. Lee. What brings you in today?"},
    {"role": "assistant", "content": "I've been getting this pressure in my chest."},
    {"role": "user", "content": "Does the pain spread anywhere?"},
    {"role": "user", "content": [{"type": "text", "text": "Like your arm or jaw?"}]},
    {"role": "assistant", "content": "Yeah, down my left arm, and this morning into my jaw."},
    {"role": "user", "content": "Do you smoke?"},
    {"role": "assistant", "content": "About twenty a day, I'm afraid."},
    {"role": "system", "content": "ignored"},
]


def _judgement(fact_id, **kw):
    base = dict(
        fact_id=fact_id,
        uncovered=False,
        student_turn=None,
        student_quote=None,
        patient_turn=None,
        patient_quote=None,
        rationale="",
    )
    return FactJudgement(**{**base, **kw})


def _extraction():
    facts = [_judgement(f.id) for f in CASE.hidden_facts]
    facts[0] = _judgement(
        "radiation_left_arm_jaw",
        uncovered=True,
        student_turn=3,
        student_quote="Does the pain spread anywhere?",
        patient_turn=4,
        patient_quote="down my left arm, and this morning into my jaw",
    )
    facts[2] = _judgement(
        "smoking",
        uncovered=True,
        student_turn=5,
        student_quote="Do you smoke?",
        patient_turn=6,
        patient_quote="About forty a day",  # not in the transcript
    )
    return Extraction(facts=facts)


def test_transcript_merges_and_numbers_turns():
    turns = transcript_from_messages(MESSAGES)
    assert [t.speaker for t in turns] == ["Doctor", "Patient"] * 3
    assert turns[2].text == "Does the pain spread anywhere? Like your arm or jaw?"
    assert turns[2].index == 3


# What the live fact checker saved during the call (FactTracker.saved()).
FACTS = [
    {
        "id": "radiation_left_arm_jaw", "asked": True,
        "doctor": "Does the pain spread anywhere?\nLike your arm or jaw?",
        "patient": "Yeah, down my left arm, and this morning into my jaw.",
    },
    {"id": "smoking", "asked": False, "doctor": "Do you smoke?", "patient": "About twenty a day, I'm afraid."},
    "father_heart_attack",  # saved before evidence existed: a plain id
]  # fmt: skip


def test_judgements_come_from_the_live_fact_checks():
    turns = transcript_from_messages(MESSAGES)
    j = {x.fact_id: x for x in judgements(CASE, turns, FACTS).facts}
    assert [x.fact_id for x in judgements(CASE, turns, FACTS).facts] == [
        f.id for f in CASE.hidden_facts
    ]
    asked = j["radiation_left_arm_jaw"]
    assert asked.uncovered and (asked.student_turn, asked.patient_turn) == (3, 4)
    assert asked.student_quote == turns[2].text
    assert asked.patient_quote == "Yeah, down my left arm, and this morning into my jaw."
    volunteered = j["smoking"]  # told unprompted: no doctor question credited
    assert volunteered.uncovered and volunteered.student_quote is None
    assert volunteered.patient_turn == 6
    old = j["father_heart_attack"]
    assert old.uncovered and old.patient_quote is None
    assert not j["alcohol"].uncovered


def test_scores_by_importance_and_flags_bad_quotes():
    turns = transcript_from_messages(MESSAGES)
    r = score(CASE, turns, _extraction(), session_id="s1", personality_id="chatty", model="m")
    assert (r.overall.uncovered, r.overall.total) == (2, len(CASE.hidden_facts))
    crit = r.by_importance[Importance.critical]
    assert (crit.uncovered, crit.total) == (2, 5)
    assert r.by_importance[Importance.relevant].uncovered == 0
    by_id = {f.fact_id: f for f in r.facts}
    assert by_id["radiation_left_arm_jaw"].patient_quote_verified
    assert not by_id["smoking"].patient_quote_verified  # flagged, still counted
    assert by_id["smoking"].uncovered


def test_missing_judgement_counts_as_missed():
    turns = transcript_from_messages(MESSAGES)
    ex = Extraction(facts=_extraction().facts[:1])
    r = score(CASE, turns, ex, session_id="s", personality_id="p", model="m")
    assert r.overall.uncovered == 1


def test_dashboard_renders_and_escapes():
    turns = transcript_from_messages(MESSAGES + [{"role": "user", "content": "<script>x</script>"}])
    r = score(CASE, turns, _extraction(), session_id="s", personality_id="p", model="m")
    html = render_dashboard(r)
    critical = r.by_importance[Importance.critical]
    assert f"{critical.uncovered} of {critical.total} uncovered" in html
    assert "<script>x" not in html
    assert "not found verbatim" in html


async def test_run_debrief_writes_files(tmp_path):
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    r = await run_debrief(
        settings, CASE, MESSAGES, session_id="abc/1", personality_id="shy", facts=FACTS
    )
    assert r and (tmp_path / "abc_1.json").is_file() and (tmp_path / "abc_1.html").is_file()
    assert r.overall.uncovered == 3
    assert all(f.student_quote_verified and f.patient_quote_verified for f in r.facts)


@pytest.mark.parametrize("messages", [[], [{"role": "user", "content": "hello?"}]])
async def test_empty_call_is_skipped(messages, tmp_path):
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    assert await run_debrief(settings, CASE, messages, session_id="x", personality_id="p") is None


def test_sample_report_has_feelings_chart():
    from patienos.debrief import sample_report

    report = sample_report(SETTINGS)
    assert report.feelings[0].turn == 0
    # each point after the start sits on a doctor turn
    doctor = {t.index for t in report.transcript if t.speaker == "Doctor"}
    assert {p.turn for p in report.feelings[1:]} <= doctor
    html = render_dashboard(report)
    assert "How the patient felt" in html and 'class="fline s-trust"' in html


async def test_debrief_is_traced_under_the_conversation(tmp_path, span_exporter):
    import json

    from opentelemetry import trace

    facts = [*FACTS[1:], {**FACTS[0], "patient": "something not in this transcript"}]
    with trace.get_tracer("test").start_as_current_span("conversation") as conversation:
        parent = trace.set_span_in_context(conversation)
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    report = await run_debrief(
        settings, CASE, MESSAGES, session_id="s1", personality_id="shy", facts=facts,
        trace_parent=parent,
    )

    (span,) = [s for s in span_exporter.get_finished_spans() if s.name == "debrief"]
    assert span.parent.span_id == conversation.get_span_context().span_id
    assert span.attributes["langfuse.observation.type"] == "evaluator"
    out = json.loads(span.attributes["langfuse.observation.output"])
    assert (out["uncovered"], out["total"]) == (report.overall.uncovered, report.overall.total)
    missed = list(span.attributes["langfuse.observation.metadata.missed"])
    assert missed == [r.fact_id for r in report.facts if not r.uncovered]
    unverified = list(span.attributes["langfuse.observation.metadata.unverified_quotes"])
    assert "radiation_left_arm_jaw" in unverified
    assert unverified == [
        r.fact_id
        for r in report.facts
        if not (r.student_quote_verified and r.patient_quote_verified)
    ]
    assert span.attributes["langfuse.observation.level"] == "WARNING"


def test_pipecat_still_exposes_the_conversation_context_bot_py_reads():
    # bot.py reads this private field to put the debrief in the conversation's trace.
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker

    worker = PipelineWorker(Pipeline([]), enable_tracing=True)
    assert callable(worker._tracing_context.get_conversation_context)


def test_gate_unlocks_only_marks_facts_a_gate_held_back():
    from patienos.dashboard import _gate_unlocks
    from patienos.debrief import FactResult, FeelingPoint
    from patienos.models import Importance

    pts = [FeelingPoint(turn=t, values={"trust": tr, "shame": sh})
           for t, tr, sh in [(0, 40, 70), (1, 50, 60), (3, 60, 40)]]

    def fact(fid, turn, **gates):
        return FactResult(fact_id=fid, category="x", importance=Importance.relevant, fact=fid,
                          reveal_when="", uncovered=True, patient_turn=turn, **gates)

    marks = _gate_unlocks(pts, [
        fact("trust_opened", 4, min_trust=55),  # trust was 40, 50 before, 60 at turn 3
        fact("shame_opened", 4, max_shame=50),  # shame was above 50 earlier
        fact("never_closed", 4, min_trust=30),  # gate never held it back
        fact("no_gate", 4),
        fact("still_closed", 2, min_trust=55),  # trust 50 after turn 1: not opened by the gate
    ])
    assert list(marks) == [2]
    assert [(r.fact_id, feel) for r, feel, _ in marks[2]] == [("trust_opened", "trust"), ("shame_opened", "shame")]
