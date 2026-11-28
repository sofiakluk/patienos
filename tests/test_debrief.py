from pathlib import Path

import pytest

from patienos.config import Settings
from patienos.dashboard import render_dashboard
from patienos.debrief import (
    Extraction,
    FactJudgement,
    build_extraction_prompt,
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
    assert f"2 of {len(CASE.hidden_facts)} hidden facts uncovered" in html
    assert "<script>" not in html
    assert "not found verbatim" in html


async def test_run_debrief_writes_files(tmp_path, monkeypatch):
    async def fake_extract(settings, case, turns):
        return _extraction()

    monkeypatch.setattr("patienos.debrief.extract", fake_extract)
    settings = Settings(_env_file=None, debriefs_dir=tmp_path)
    r = await run_debrief(settings, CASE, MESSAGES, session_id="abc/1", personality_id="shy")
    assert r and (tmp_path / "abc_1.json").is_file() and (tmp_path / "abc_1.html").is_file()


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
