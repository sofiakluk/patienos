from pathlib import Path

import pytest

from patienos.config import Settings
from patienos.dashboard import render_dashboard
from patienos.debrief import (
    Extraction,
    FactJudgement,
    build_extraction_prompt,
    load_report,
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


def test_prompt_hides_importance():
    prompt = build_extraction_prompt(CASE, transcript_from_messages(MESSAGES))
    assert "critical" not in prompt.lower()
    assert all(f'id="{f.id}"' in prompt for f in CASE.hidden_facts)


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


async def test_run_debrief_writes_files(tmp_path, monkeypatch):
    async def fake_extract(settings, case, turns):
        return _extraction()

    monkeypatch.setattr("patienos.debrief.extract", fake_extract)
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    r = await run_debrief(settings, CASE, MESSAGES, session_id="abc/1", personality_id="shy")
    assert r and (tmp_path / "abc_1.json").is_file() and (tmp_path / "abc_1.html").is_file()


@pytest.mark.parametrize("fails", [False, True])
async def test_report_is_readable_while_the_llm_works(tmp_path, monkeypatch, fails):
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    seen = []

    async def fake_extract(*_):
        seen.append(load_report(settings, "s"))
        if fails:
            raise RuntimeError("boom")
        return _extraction()

    monkeypatch.setattr("patienos.debrief.extract", fake_extract)
    run = run_debrief(settings, CASE, MESSAGES, session_id="s", personality_id="p")
    if fails:
        with pytest.raises(RuntimeError):
            await run
    else:
        await run

    (pending,) = seen
    assert pending.status == "pending" and not pending.facts and pending.ring[0].score is None
    html = render_dashboard(pending)
    assert 'data-poll=""' in html and "Your feedback" in html and " uncovered</span>" not in html
    done = load_report(settings, "s")
    assert done.status == ("failed" if fails else "ready")
    html = render_dashboard(done)
    assert "data-poll=" not in html
    assert ("couldn't be generated" in html) == fails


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


async def test_debrief_is_traced_under_the_conversation(tmp_path, monkeypatch, span_exporter):
    import json

    from opentelemetry import trace

    async def fake_extract(settings, case, turns):
        e = _extraction()
        e.facts[0].patient_quote = "something the patient never said"  # unverifiable
        return e

    monkeypatch.setattr("patienos.debrief.extract", fake_extract)
    with trace.get_tracer("test").start_as_current_span("conversation") as conversation:
        parent = trace.set_span_in_context(conversation)
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    report = await run_debrief(
        settings, CASE, MESSAGES, session_id="s1", personality_id="shy", trace_parent=parent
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


async def test_debrief_model_call_is_a_generation_with_usage(monkeypatch, span_exporter):
    from patienos.debrief import extract

    async def fake_cli(settings, prompt):
        usage = {"input_tokens": 2, "cache_creation_input_tokens": 1198, "output_tokens": 300}
        return _extraction(), usage

    monkeypatch.setattr("patienos.debrief._extract_claude_cli", fake_cli)
    settings = Settings(_env_file=None, debrief_provider="claude-cli")
    await extract(settings, CASE, transcript_from_messages(MESSAGES))

    (span,) = [s for s in span_exporter.get_finished_spans() if s.name == "debrief_llm"]
    assert span.attributes["langfuse.observation.type"] == "generation"
    assert span.attributes["gen_ai.request.model"] == settings.debrief_model
    assert span.attributes["gen_ai.usage.input_tokens"] == 1200  # cached prompt included
    assert span.attributes["gen_ai.usage.output_tokens"] == 300
    assert '"fact_id"' in span.attributes["langfuse.observation.output"]


def test_pipecat_still_exposes_the_conversation_context_bot_py_reads():
    # bot.py reads this private field to put the debrief in the conversation's trace.
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker

    worker = PipelineWorker(Pipeline([]), enable_tracing=True)
    assert callable(worker._tracing_context.get_conversation_context)
