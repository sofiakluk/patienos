"""The OSCE mark sheet (patienos.osce): examiner marks, facts, measurements, no LLM at render."""

import time
from pathlib import Path

from patienos.config import Settings
from patienos.dashboard import render_dashboard
from patienos.debrief import (
    ExamMark,
    ExamResult,
    Extraction,
    FactJudgement,
    FeelingPoint,
    KeyTest,
    sample_report,
    score,
    transcript_from_messages,
)
from patienos.delivery import DeliveryTurn
from patienos.diagnosis import DiagnosisGrade, Verdict
from patienos.examiner import CRITERIA
from patienos.models import load_case
from patienos.osce import EXAMINED, osce_score

CASE = load_case(Path(__file__).parent / "fixtures" / "acs_chest_pain_template.json")
DOCTOR_TURNS = 8
TURNS = transcript_from_messages(
    [m for i in range(DOCTOR_TURNS) for m in (
        {"role": "user", "content": f"Doctor line {i + 1}"},
        {"role": "assistant", "content": f"Patient line {i + 1}"},
    )]  # fmt: skip
)
DOCTOR = [t.index for t in TURNS if t.speaker == "Doctor"]  # 1, 3, 5, ...


def _exam(score=2, **overrides):
    marks = {item: ExamMark(score=score, turns=[1]) for item in CRITERIA}
    marks.update({k: v for k, v in overrides.items()})
    return ExamResult(marks=marks, global_rating=5 if score == 2 else 1, model="m")


def _report(exam="perfect", events=None, found="asked", trust=100.0, key_tests=True,
            flags=(), delivery=(), status="ready"):  # fmt: skip
    """A report on the fixture case: every hidden fact `found` ("asked", "told" or None)."""
    judged = [
        FactJudgement(
            fact_id=f.id, uncovered=found is not None, rationale="",
            student_turn=1 if found == "asked" else None,
            student_quote="Doctor line 1" if found == "asked" else None,
            patient_turn=2 if found else None, patient_quote="Patient line 1" if found else None,
        )
        for f in CASE.hidden_facts
    ]  # fmt: skip
    report = score(CASE, TURNS, Extraction(facts=judged), session_id="s", personality_id="p", model="m")
    report.feelings = [FeelingPoint(turn=0, values={"trust": 50}, events={})] + [
        FeelingPoint(turn=DOCTOR[i], values={"trust": trust}, events=e)
        for i, e in enumerate(events if events is not None else [{}] * DOCTOR_TURNS)
    ]
    report.key_tests = [KeyTest(id="ecg", name="ECG", turn=3 if key_tests else None)]
    report.flags = list(flags)
    report.delivery = list(delivery)
    report.exam = _exam() if exam == "perfect" else exam
    report.status = status
    return report


def _diagnosis(closeness=100):
    return DiagnosisGrade(
        text="NSTEMI", verdict=Verdict.correct, closeness=closeness, feedback="Yes.",
        case_diagnosis=CASE.instructor_only.diagnosis, model="m", graded_at="t",
    )  # fmt: skip


def _criterion(osce, label):
    return next(c for s in osce.sections for c in s.criteria if c.label == label)


def _label(item):
    return EXAMINED[item][1]


def test_every_examiner_item_has_a_place_on_the_sheet():
    assert set(EXAMINED) == set(CRITERIA)


def test_a_model_consultation_scores_100_and_doing_nothing_fails():
    best = osce_score(_report(), _diagnosis())
    assert (best.total, best.grade, best.examined) == (100, "Excellent", True)
    assert sum(s.max_points for s in best.sections) == 100  # the sheet adds up to 100

    nothing = osce_score(_report(exam=_exam(score=0), found=None, trust=0, key_tests=False))
    assert nothing.grade == "Fail" and nothing.total < 20


def test_examiner_marks_give_the_skills_points_with_their_evidence():
    exam = _exam(introduces_self=ExamMark(score=1, turns=[3], note="Late, no role given."))
    osce = osce_score(_report(exam=exam), _diagnosis())
    intro = _criterion(osce, _label("introduces_self"))
    assert intro.points == 1 and intro.max_points == 2
    assert intro.detail == "Late, no role given. (turn 3)"


def test_facts_are_weighted_and_unprompted_ones_earn_half():
    told = osce_score(_report(found="told"), _diagnosis())
    hpc = next(s for s in told.sections if s.key == "hpc")
    assert hpc.points == hpc.assessed_max / 2
    assert told.total < osce_score(_report(), _diagnosis()).total


def test_while_the_examiner_marks_there_is_no_total_but_the_rest_is_there():
    osce = osce_score(_report(exam=None, status="pending"), _diagnosis())
    assert osce.pending and osce.total is None and osce.grade is None
    assert all(c.pending for c in (_criterion(osce, _label(i)) for i in CRITERIA))
    hpc = next(s for s in osce.sections if s.key == "hpc")
    assert not hpc.pending and hpc.points == 25  # facts are known at once
    assert _criterion(osce, "Suspected diagnosis").points == 10


def test_without_the_examiner_the_skills_are_estimated_from_turn_events():
    late = [{}, {}, {}, {"introduces_self": 1}, {"summarises": 1}, {}, {}, {}]
    osce = osce_score(_report(exam=None, events=late), _diagnosis())
    assert not osce.examined
    intro = _criterion(osce, _label("introduces_self"))
    assert intro.points == 1 and "not at the start" in intro.detail
    summary = _criterion(osce, _label("summarises"))
    assert summary.points == 1 and "not at the end" in summary.detail
    identity = _criterion(osce, _label("confirms_identity"))
    assert not identity.assessed  # events can't show it


def test_an_item_the_examiner_skipped_is_estimated():
    marks = {k: v for k, v in _exam().marks.items() if k != "open_question"}
    events = [{"open_question": 1}] + [{}] * (DOCTOR_TURNS - 1)
    osce = osce_score(_report(exam=ExamResult(marks=marks), events=events), _diagnosis())
    opener = _criterion(osce, _label("open_question"))
    assert opener.points == 1 and opener.detail.startswith("estimated")


def test_voice_and_safeguarding_cost_conduct_marks():
    fast = DeliveryTurn(turn=1, words=20, wpm=220)
    loud = DeliveryTurn(turn=2, words=20, wpm=140, loudness=9)
    calm = [DeliveryTurn(turn=k, words=20, wpm=140) for k in range(3, DOCTOR_TURNS + 1)]
    flag = {"category": "unprofessional", "reason": "x", "turn": 5, "question": "q"}
    conduct = _criterion(osce_score(_report(delivery=[fast, loud, *calm], flags=[flag])),
                         "Voice and professional conduct")  # fmt: skip
    assert conduct.points == 0  # 0.5 + 0.5 + 1 off
    assert "turns 1, 3" in conduct.detail and "turn 9" in conduct.detail  # 5th doctor turn


def test_a_short_consultation_cannot_earn_the_nothing_went_wrong_marks_in_full():
    short = transcript_from_messages(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    )
    report = _report()
    report.transcript = short
    conduct = _criterion(osce_score(report), "Voice and professional conduct")
    assert conduct.points < 2 and "short consultation" in conduct.detail


def test_diagnosis_and_tests_come_from_the_grade_and_the_orders():
    osce = osce_score(_report(key_tests=False), _diagnosis(closeness=45))
    assert _criterion(osce, "Suspected diagnosis").points == 4.5
    assert _criterion(osce, "Orders the key tests").points == 0
    assert _criterion(osce_score(_report()), "Suspected diagnosis").detail == "no diagnosis given"


def test_what_was_not_measured_is_left_out_and_the_total_scaled():
    old = _report(exam=None, events=[None] * DOCTOR_TURNS)  # from before events were kept
    osce = osce_score(old, _diagnosis())
    intro = next(s for s in osce.sections if s.key == "intro")
    assert intro.percent is None and not any(c.assessed for c in intro.criteria)
    assert osce.total == 100  # everything that was measured was perfect


def test_scoring_and_rendering_take_milliseconds():
    report = sample_report(Settings(_env_file=None))
    start = time.perf_counter()
    html = render_dashboard(report, _diagnosis())
    assert time.perf_counter() - start < 0.5  # well under the 4 s budget for opening it
    assert "OSCE score" in html and "OSCE mark sheet" in html
    assert f'data-count="{osce_score(report, _diagnosis()).total}"' in html
