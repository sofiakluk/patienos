"""The OSCE examiner (patienos.examiner) and the two-step debrief it runs in."""

import asyncio
import json
from pathlib import Path

import pytest

from patienos.config import Settings
from patienos.dashboard import render_dashboard, render_pending
from patienos.debrief import (
    ExamMark,
    ExamResult,
    load_report,
    run_debrief,
    sample_report,
    score,
    transcript_from_messages,
    Extraction,
)
from patienos.delivery import DeliveryTurn
from patienos.examiner import CRITERIA, ExamError, build_prompt, examine, parse_exam
from patienos.models import load_case
from patienos.prompt import render
from patienos.safeguard import FlagCategory, QuestionFlag

CASE = load_case(Path(__file__).parent / "fixtures" / "acs_chest_pain_template.json")
MESSAGES = [
    {"role": "user", "content": "Hello, I'm Dr Lee. What brings you in?"},
    {"role": "assistant", "content": "Chest pain, since this morning."},
    {"role": "user", "content": "Does it spread anywhere?"},
    {"role": "assistant", "content": "Into my left arm."},
]
GOOD = json.dumps({
    "marks": {item: {"score": 2, "turns": [1], "note": "Well done."} for item in CRITERIA},
    "global_rating": 4,
    "strengths": ["You introduced yourself clearly (turn 1)."],
    "improvements": ["Ask one question at a time (turn 3)."],
})


class _FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    async def run_inference(self, context):
        self.prompts.append(context.get_messages()[-1]["content"])
        return self.reply


def _report():
    turns = transcript_from_messages(MESSAGES)
    report = score(CASE, turns, Extraction(facts=[]), session_id="s", personality_id="p", model="m")
    report.delivery = [
        DeliveryTurn(turn=1, words=10, wpm=140),
        DeliveryTurn(turn=2, words=10, wpm=230, loudness=8, interrupted=True),
    ]
    report.flags = [{"category": "off_task", "reason": "asked for a recipe", "turn": 2, "question": "q"}]
    return report


def test_the_examiner_sees_the_transcript_and_the_measurements_but_not_the_answer():
    prompt = build_prompt(CASE, _report())
    assert "[3] Doctor: Does it spread anywhere?" in prompt
    assert "turn 3: spoke fast (230 words/min), raised voice, talked over the patient" in prompt
    assert "turn 3: off_task: asked for a recipe" in prompt
    assert CASE.instructor_only.diagnosis not in prompt
    system = render("osce_examiner_system.j2")
    assert all(f"- {item}:" in system for item in CRITERIA)  # every item is explained


def test_parse_exam_keeps_only_sensible_marks():
    raw = json.dumps({
        "marks": {
            "empathy": {"score": 7, "turns": [3, 99, "x"], "note": "  warm  "},
            "clarity": {"score": -1},
            "made_up": {"score": 2},
            "listening": {"score": "high"},
        },
        "global_rating": 9,
        "strengths": ["a", "b", "c", "d"],
    })  # fmt: skip
    exam = parse_exam(f"Sure:\n```json\n{raw}\n```", turns=4)
    assert exam.marks["empathy"] == ExamMark(score=2, turns=[3], note="warm")
    assert exam.marks["clarity"].score == 0
    assert set(exam.marks) == {"empathy", "clarity"}
    assert exam.global_rating is None and exam.strengths == ["a", "b", "c"]
    for bad in ("no json", '{"marks": {}}', '{"marks": {"made_up": {"score": 1}}}'):
        with pytest.raises(ExamError):
            parse_exam(bad, turns=4)


async def test_examine_marks_every_item(monkeypatch):
    llm = _FakeLLM(GOOD)
    exam = await examine(Settings(_env_file=None), CASE, _report(), llm=llm)
    assert set(exam.marks) == set(CRITERIA) and exam.global_rating == 4
    assert exam.model == Settings(_env_file=None).llm_model  # OSCE_MODEL empty


async def test_debrief_saves_pending_at_once_then_ready_with_the_exam(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, debriefs_dir=tmp_path, osce_exam=True)
    seen = {}

    async def fake_examine(settings, case, report, llm=None):
        seen["on disk"] = load_report(settings, "s1").status  # the page could open already
        return ExamResult(marks={"empathy": ExamMark(score=2)}, model="m")

    monkeypatch.setattr("patienos.examiner.examine", fake_examine)
    report = await run_debrief(settings, CASE, MESSAGES, session_id="s1", personality_id="p")
    assert seen["on disk"] == "pending"
    assert report.status == "ready" and report.exam.marks["empathy"].score == 2
    assert load_report(settings, "s1").exam == report.exam


async def test_a_failed_or_slow_exam_still_gives_a_ready_debrief(tmp_path, monkeypatch):
    async def broken(settings, case, report, llm=None):
        raise ExamError("unusable exam")

    monkeypatch.setattr("patienos.examiner.examine", broken)
    settings = Settings(_env_file=None, debriefs_dir=tmp_path, osce_exam=True)
    report = await run_debrief(settings, CASE, MESSAGES, session_id="s2", personality_id="p")
    assert report.status == "ready" and report.exam is None and "unusable" in report.exam_error

    async def slow(settings, case, report, llm=None):
        await asyncio.sleep(5)

    monkeypatch.setattr("patienos.examiner.examine", slow)
    settings = Settings(_env_file=None, debriefs_dir=tmp_path, osce_exam=True, osce_timeout_s=0.05)
    report = await run_debrief(settings, CASE, MESSAGES, session_id="s3", personality_id="p")
    assert report.exam is None and "longer than" in report.exam_error


async def test_the_debrief_waits_for_the_last_fact_check_while_the_examiner_marks(tmp_path, monkeypatch):
    async def fake_examine(settings, case, report, llm=None):
        return ExamResult(marks={"empathy": ExamMark(score=1)})

    monkeypatch.setattr("patienos.examiner.examine", fake_examine)
    found: list[dict] = []
    fact = CASE.hidden_facts[0].id

    async def last_check():  # finishes after the hang-up, like a real fact check
        await asyncio.sleep(0.05)
        found.append({"id": fact, "asked": True, "doctor": "Does it spread anywhere?",
                      "patient": "Into my left arm."})  # fmt: skip

    check = asyncio.create_task(last_check())
    settings = Settings(_env_file=None, debriefs_dir=tmp_path, osce_exam=True)
    report = await run_debrief(
        settings, CASE, MESSAGES, session_id="s4", personality_id="p",
        facts=lambda: list(found), background={check},
    )  # fmt: skip
    assert next(r for r in report.facts if r.fact_id == fact).uncovered


async def test_debrief_keeps_flags_and_skips_the_exam_when_it_is_off(tmp_path, monkeypatch):
    async def must_not_run(*args, **kwargs):
        raise AssertionError("the examiner is off")

    monkeypatch.setattr("patienos.examiner.examine", must_not_run)
    flags = [
        QuestionFlag(category=FlagCategory.ok, reason="", turn=1, question="q0"),
        QuestionFlag(category=FlagCategory.off_task, reason="recipe", turn=2, question="q1"),
    ]
    settings = Settings(_env_file=None, debriefs_dir=tmp_path, osce_exam=False)
    report = await run_debrief(
        settings, CASE, MESSAGES, session_id="s5", personality_id="p", flags=flags
    )
    assert report.status == "ready" and report.exam is None and report.exam_error is None
    assert [f["category"] for f in report.flags] == ["off_task"]  # "ok" isn't a flag


def test_the_page_shows_a_loading_circle_until_the_examiner_is_done():
    report = sample_report(Settings(_env_file=None))
    pending = render_dashboard(report.model_copy(update={"status": "pending", "exam": None}))
    assert 'class="loader"' in pending and "The examiner is marking" in pending
    assert '<main class="wrap" data-status="pending" data-poll=' in pending
    assert "data-since=" in pending

    ready = render_dashboard(report)
    assert 'class="loader"' not in ready and "Examiner's feedback" in ready
    assert "Global rating: Pass (3/5)" in ready
    assert '<a href="#t7">7</a>' in ready  # "(turn 7)" links to the transcript

    failed = render_dashboard(report.model_copy(update={"exam": None, "exam_error": "timed out"}))
    assert "couldn't mark" in failed and "estimated" in failed

    assert 'class="loader"' in render_pending()  # before the first save, too


def test_a_swapped_in_section_is_revealed_not_left_invisible():
    # The examiner card is itself a revealed section ([data-reveal]) and is swapped in whole
    # when the marks arrive. Revealing only its descendants left it paused at opacity 0: a gap.
    from patienos.dashboard import _JS

    report = sample_report(Settings(_env_file=None))
    pending = render_dashboard(report.model_copy(update={"status": "pending", "exam": None}))
    assert 'data-reveal="350" id="examiner" data-live' in pending
    assert "[root, ...root.querySelectorAll('[data-reveal]')]" in _JS  # the root itself counts
    assert "if (old.classList.contains('in')) fresh.classList.add('in');" in _JS
