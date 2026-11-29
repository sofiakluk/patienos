"""Post-call debrief: which hidden facts did the doctor uncover?

No extra LLM call: the facts come from the live fact checker (patienos.facts),
which judged every patient reply during the call and saved, per fact, the
exchange that revealed it and whether the doctor asked for it. Everything here
is deterministic:

* Scores (8/12 uncovered, 5/5 critical, ...) are counted in Python from the
  case's `importance` labels. The fact checker never sees `importance`.
* Quotes are the saved exchange, located in the transcript (so they verify).

Then an OSCE examiner (patienos.examiner, Sonnet) marks the consultation skills
from the transcript. It starts at hang-up, so it works while the student types
the suspected diagnosis: `run_debrief` saves a `pending` report with everything
measured at once (the page opens with a loading circle where the marks go), and
the `ready` report once the examiner is done. The OSCE mark sheet itself is put
together when the page is rendered (patienos.osce).

Traced in Langfuse under the conversation as a `debrief` evaluator (scores,
missed facts, unverified quotes).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from opentelemetry import trace
from opentelemetry.context import Context
from pydantic import BaseModel, Field

from patienos.config import Settings
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB, SLOW_WPM, DeliveryTurn
from patienos.feelings import FeelingState, fact_gates
from patienos.investigations import OrderedTest, key_tests, load_catalogue
from patienos.models import HiddenFact, Importance, PatientCase

# --------------------------------------------------------------------------- #
# Transcript
# --------------------------------------------------------------------------- #

_SPEAKERS = {"user": "Doctor", "assistant": "Patient"}
_tracer = trace.get_tracer("patienos.debrief")


class Turn(BaseModel):
    index: int  # 1-based, as shown to the extractor and in the dashboard
    speaker: str  # "Doctor" | "Patient"
    text: str


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def transcript_from_messages(messages: list[Any]) -> list[Turn]:
    """Pipecat/Anthropic-style messages -> numbered doctor/patient turns.

    Skips system messages, tool traffic and provider-specific objects; merges
    consecutive messages from the same speaker (STT can split one utterance).
    """
    turns: list[Turn] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in _SPEAKERS:
            continue
        text = _text(m.get("content")).strip()
        if not text:
            continue
        speaker = _SPEAKERS[m["role"]]
        if turns and turns[-1].speaker == speaker:
            turns[-1].text += " " + text
        else:
            turns.append(Turn(index=len(turns) + 1, speaker=speaker, text=text))
    return turns


def render_transcript(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.index}] {t.speaker}: {t.text}" for t in turns)


# --------------------------------------------------------------------------- #
# Judgements from the live fact checker
# --------------------------------------------------------------------------- #


class FactJudgement(BaseModel):
    """What the extractor returns per hidden fact."""

    fact_id: str
    uncovered: bool = Field(
        description="True if the patient actually stated the core of this fact in the transcript."
    )
    student_turn: int | None = Field(
        description="Turn number of the doctor question that elicited it; null if none."
    )
    student_quote: str | None = Field(
        description="Verbatim excerpt of that doctor turn; null if none."
    )
    patient_turn: int | None = Field(
        description="Turn number where the patient disclosed it; null if not uncovered."
    )
    patient_quote: str | None = Field(
        description="Verbatim excerpt of the patient's disclosure; null if not uncovered."
    )
    rationale: str = Field(description="One short sentence explaining the judgement.")


class Extraction(BaseModel):
    facts: list[FactJudgement]


def judgements(case: PatientCase, turns: list[Turn], facts: list) -> Extraction:
    """One judgement per hidden fact from what the live fact checker saved.

    `facts` is `FactTracker.saved()`: {"id", "asked", "doctor", "patient"} in
    reveal order (older conversations: plain ids or no exchange, then no quotes).
    """
    found = {f["id"]: f for f in (x if isinstance(x, dict) else {"id": x} for x in facts)}
    out = []
    for f in case.hidden_facts:
        e = found.get(f.id)
        if e is None:
            out.append(FactJudgement(
                fact_id=f.id, uncovered=False, student_turn=None, student_quote=None,
                patient_turn=None, patient_quote=None,
                rationale="Not revealed during the consultation.",
            ))  # fmt: skip
            continue
        said = (e.get("patient") or "").strip()
        patient = next(
            (t for t in reversed(turns) if t.speaker == "Patient" and said and said in t.text),
            None,
        )
        before = turns[patient.index - 2] if patient and patient.index > 1 else None
        doctor = before if before and before.speaker == "Doctor" and e.get("asked", True) else None
        out.append(FactJudgement(
            fact_id=f.id, uncovered=True,
            student_turn=doctor.index if doctor else None,
            student_quote=doctor.text if doctor else None,
            patient_turn=patient.index if patient else None,
            patient_quote=said or None,
            rationale="Asked for and told." if e.get("asked", True)
            else "The patient told it without being asked.",
        ))  # fmt: skip
    return Extraction(facts=out)


# --------------------------------------------------------------------------- #
# Deterministic scoring
# --------------------------------------------------------------------------- #


class FactResult(BaseModel):
    fact_id: str
    category: str
    importance: Importance
    fact: str
    reveal_when: str
    uncovered: bool
    student_turn: int | None = None
    student_quote: str | None = None
    student_quote_verified: bool = True
    patient_turn: int | None = None
    patient_quote: str | None = None
    patient_quote_verified: bool = True
    rationale: str = ""
    # The fact's feeling gates (patienos.feelings.fact_gates): the patient only says it
    # with trust >= min_trust and shame <= max_shame. None = no such gate.
    min_trust: int | None = None
    max_shame: int | None = None


class Tally(BaseModel):
    uncovered: int
    total: int


class FeelingPoint(BaseModel):
    """The patient's eight feelings (0-100) right after one doctor turn; turn 0 = start."""

    turn: int  # transcript index of the doctor turn that caused it
    values: dict[str, float]
    note: str = ""  # the appraiser's one-line reading of that turn
    # What the doctor did in that turn ({event: intensity}, audio events included),
    # for the OSCE mark sheet (patienos.osce). None in reports from before it was kept.
    events: dict[str, float] | None = None


def feeling_points(state: FeelingState | None, turns: list[Turn]) -> list[FeelingPoint]:
    if state is None or not state.history:
        return []
    doctor = [t.index for t in turns if t.speaker == "Doctor"] or [0]
    points = [FeelingPoint(turn=0, values=FeelingState(state.case).values(), events={})]
    for log in state.history:
        # ponytail: k-th appraisal = k-th doctor turn; voice interruptions can shift this by one
        points.append(FeelingPoint(
            turn=doctor[min(log.turn, len(doctor)) - 1], values=log.values, note=log.just_now,
            events=dict(log.events),
        ))
    return points


class RingSegment(BaseModel):
    """One dimension of the score ring, 0-100; None = not measured this session."""

    key: str
    label: str
    score: float | None
    detail: str


_TONE_SCORE = {"positive": 100, "neutral": 85, "sad": 60, "frustrated": 20}


def ring_scores(
    overall: Tally, feelings: list[FeelingPoint], delivery: list[DeliveryTurn]
) -> list[RingSegment]:
    """Content and empathy from the talk; loudness, pace, interruptions and tone from the voice."""
    segs = [RingSegment(key="content", label="History", score=100 * overall.uncovered / overall.total
                        if overall.total else None,
                        detail=f"{overall.uncovered} of {overall.total} hidden facts uncovered")]
    trust = feelings[-1].values.get("trust") if feelings else None
    segs.append(RingSegment(key="empathy", label="Rapport", score=trust,
                            detail=f"patient's trust at the end: {trust:.0f}/100" if trust is not None
                            else "no feelings model for this case"))

    loud = [t for t in delivery if t.loudness is not None]
    raised = sum(t.loudness >= LOUD_DB for t in loud)
    quiet = sum(t.loudness <= QUIET_DB for t in loud)
    segs.append(RingSegment(key="loudness", label="Loudness",
                            score=100 - 100 * (raised + 0.5 * quiet) / len(loud) if loud else None,
                            detail=f"{raised} raised, {quiet} too quiet, of {len(loud)} turns" if loud
                            else "not measured"))

    paced = [t for t in delivery if t.wpm is not None and t.words >= 6]
    fast = sum(t.wpm >= FAST_WPM for t in paced)
    slow = sum(t.wpm <= SLOW_WPM for t in paced)
    avg = sum(t.wpm for t in paced) / len(paced) if paced else 0
    segs.append(RingSegment(key="pace", label="Pace",
                            score=100 - 100 * (fast + 0.5 * slow) / len(paced) if paced else None,
                            detail=f"avg {avg:.0f} wpm, {fast} turns too fast" if paced else "not measured"))

    n = sum(t.interrupted for t in delivery)
    segs.append(RingSegment(key="interruptions", label="Turn-taking",
                            score=max(0, 100 - 25 * n) if delivery else None,
                            detail=f"talked over the patient {n}x" if delivery else "not measured"))

    toned = [t for t in delivery if t.tone in _TONE_SCORE]
    segs.append(RingSegment(key="tone", label="Tone",
                            score=sum(_TONE_SCORE[t.tone] for t in toned) / len(toned) if toned else None,
                            detail=", ".join(f"{sum(t.tone == k for t in toned)} {k}" for k in _TONE_SCORE
                                             if any(t.tone == k for t in toned)) if toned
                            else "no tone model installed"))
    return segs


def overall_score(segs: list[RingSegment]) -> float | None:
    got = [s.score for s in segs if s.score is not None]
    return sum(got) / len(got) if got else None


class KeyTest(BaseModel):
    """A test the case expects the student to order, and whether they did."""

    id: str
    name: str
    turn: int | None  # doctor turns before the order; None = never ordered


def key_test_results(case: PatientCase, orders: list[OrderedTest], catalogue) -> list[KeyTest]:
    first = {}
    for o in orders:
        first.setdefault(o.id, o.turn)
    return [KeyTest(id=i, name=n, turn=first.get(i)) for i, n in key_tests(case, catalogue)]


class ExamMark(BaseModel):
    """The OSCE examiner's mark for one item (patienos.examiner.CRITERIA)."""

    score: int  # 0 not done, 1 partly, 2 done well
    turns: list[int] = []  # transcript turns that show it
    note: str = ""  # a few words to the student


class ExamResult(BaseModel):
    """What the OSCE examiner (patienos.examiner) made of the consultation."""

    marks: dict[str, ExamMark]  # item id -> mark; a missing item falls back to the estimate
    global_rating: int | None = None  # 1 clear fail, 2 borderline, 3 pass, 4 good, 5 excellent
    strengths: list[str] = []
    improvements: list[str] = []
    model: str = ""
    seconds: float = 0.0


class DebriefReport(BaseModel):
    session_id: str
    case_id: str
    case_title: str
    personality_id: str
    created_at: str
    model: str
    overall: Tally
    by_importance: dict[Importance, Tally]
    facts: list[FactResult]
    transcript: list[Turn]
    learning_objectives: list[str] = []
    feelings: list[FeelingPoint] = []  # empty when the case has no feelings block
    delivery: list[DeliveryTurn] = []  # voice only: how the doctor spoke, per doctor turn
    ring: list[RingSegment] = []
    orders: list[OrderedTest] = []  # tests ordered during the talk, in order
    key_tests: list[KeyTest] = []  # the case's key tests, ordered or not
    # Safeguarding flags (not "ok"): {"category", "reason", "turn" (k-th doctor question), "question"}
    flags: list[dict] = []
    # The OSCE examiner's marks; None while pending, or if it failed (then `exam_error`).
    exam: ExamResult | None = None
    exam_error: str | None = None
    # "pending": saved right after the call, the examiner still marking (the page polls).
    status: Literal["pending", "ready", "failed"] = "ready"


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^\w']+", " ", s).strip()


def _verified(quote: str | None, turn: int | None, turns: list[Turn], speaker: str) -> bool:
    """True if the quote occurs (modulo punctuation/case) in a turn by `speaker`.

    Prefers the cited turn but accepts any turn by that speaker, since a wrong
    turn number is a smaller error than a made-up quote.
    """
    if not quote:
        return True
    # An excerpt may elide words with "..."; every remaining piece must be there.
    pieces = [_norm(p) for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return True
    candidates = [t for t in turns if t.speaker == speaker]
    candidates.sort(key=lambda t: t.index != turn)  # cited turn first
    return any(all(p in _norm(t.text) for p in pieces) for t in candidates)


def score(
    case: PatientCase,
    turns: list[Turn],
    extraction: Extraction | None,
    *,
    session_id: str,
    personality_id: str,
    model: str,
) -> DebriefReport:
    """`extraction=None` gives the pending report: everything known without the LLM."""
    judged = {j.fact_id: j for j in extraction.facts} if extraction else {}
    unknown = set(judged) - {f.id for f in case.hidden_facts}
    if unknown:
        logger.warning(f"debrief: extractor returned unknown fact ids {sorted(unknown)}")

    results: list[FactResult] = []
    for f in case.hidden_facts if extraction else []:
        j = judged.get(f.id)
        if j is None:
            logger.warning(f"debrief: no judgement for {f.id}; counting it as missed")
        results.append(_result(f, j, turns))

    by_importance: dict[Importance, Tally] = {}
    for imp in Importance:
        group = [r for r in results if r.importance == imp]
        by_importance[imp] = Tally(uncovered=sum(r.uncovered for r in group), total=len(group))

    return DebriefReport(
        status="ready" if extraction else "pending",
        session_id=session_id,
        case_id=case.case_id,
        case_title=case.title,
        personality_id=personality_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=model,
        overall=Tally(uncovered=sum(r.uncovered for r in results), total=len(case.hidden_facts)),
        by_importance=by_importance,
        facts=results,
        transcript=turns,
        learning_objectives=case.instructor_only.learning_objectives,
    )


def _result(f: HiddenFact, j: FactJudgement | None, turns: list[Turn]) -> FactResult:
    base = dict(
        fact_id=f.id,
        category=f.category,
        importance=f.importance,
        fact=f.fact,
        reveal_when=f.reveal_when,
    )
    base["min_trust"], base["max_shame"] = fact_gates(f)
    if j is None:
        return FactResult(**base, uncovered=False, rationale="Not judged by the extractor.")
    # An unverifiable quote is flagged in the dashboard, not scored as missed:
    # a near-verbatim excerpt shouldn't cost the student a point.
    return FactResult(
        **base,
        uncovered=j.uncovered,
        student_turn=j.student_turn,
        student_quote=j.student_quote,
        student_quote_verified=_verified(j.student_quote, j.student_turn, turns, "Doctor"),
        patient_turn=j.patient_turn,
        patient_quote=j.patient_quote,
        patient_quote_verified=_verified(j.patient_quote, j.patient_turn, turns, "Patient"),
        rationale=j.rationale,
    )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


async def run_debrief(
    settings: Settings,
    case: PatientCase,
    messages: list[Any],
    *,
    session_id: str,
    personality_id: str,
    feelings: FeelingState | None = None,
    delivery: list[DeliveryTurn] | None = None,
    orders: list[OrderedTest] | None = None,
    facts: list | Callable[[], list] | None = None,
    flags: list | None = None,
    background: Iterable[asyncio.Future] = (),
    trace_parent: Context | None = None,
) -> DebriefReport | None:
    """Transcript + live checks -> report, saved twice. None if nothing was said.

    1. At once, a `pending` report with everything already measured: the page
       opens on it and shows a loading circle where the examiner's marks go.
    2. When the OSCE examiner has marked the transcript (`OSCE_EXAM`; patienos.examiner)
       and the `background` work has finished (the last reply's fact check), the
       `ready` report. If the examiner fails, the report is ready without it and the
       mark sheet estimates those items from the per-turn events.

    `facts` is the live fact checker's `FactTracker.saved()`, or the method itself,
    so the ready report sees facts that `background` checks find after hang-up.
    `flags` are the safeguarding flags (`QuestionFlag`s or dicts; "ok" is dropped).

    `trace_parent` is the conversation span's context, so the debrief shows up in
    the conversation's trace; without it the debrief gets a trace of its own.
    """
    from patienos.dashboard import render_dashboard

    turns = transcript_from_messages(messages)
    if not any(t.speaker == "Patient" for t in turns):
        logger.info(f"debrief {session_id}: empty conversation, skipped")
        return None
    read_facts = facts if callable(facts) else (lambda: facts or [])

    def build(status: str) -> DebriefReport:
        """Everything measured, read again each time (late fact checks and flags land)."""
        report = score(
            case,
            turns,
            judgements(case, turns, read_facts()),
            session_id=session_id,
            personality_id=personality_id,
            model=settings.facts_model or settings.llm_model,  # the live fact checker's model
        )
        report.feelings = feeling_points(feelings, turns)
        report.delivery = delivery or []
        report.ring = ring_scores(report.overall, report.feelings, report.delivery)
        report.orders = list(orders or [])
        report.key_tests = key_test_results(
            case, report.orders, load_catalogue(settings.investigations_file)
        )
        report.flags = [
            f if isinstance(f, dict) else f.model_dump(mode="json")
            for f in flags or []
            if (f.get("category") if isinstance(f, dict) else f.category) != "ok"
        ]
        report.status = status
        return report

    with _tracer.start_as_current_span(
        "debrief",
        context=trace_parent,
        attributes={
            "langfuse.observation.type": "evaluator",
            "langfuse.session.id": session_id,
            "langfuse.observation.input": render_transcript(turns),
        },
    ) as span:
        report = build("pending" if settings.osce_exam else "ready")
        _save(settings, report)  # the page can open now
        if settings.osce_exam:
            exam, error = await _exam_while_settling(settings, case, report, background)
            report = build("ready")
            report.exam, report.exam_error = exam, error
            if error:
                span.set_attribute("langfuse.observation.level", "WARNING")
        span.set_attribute(
            "langfuse.observation.output",
            json.dumps(
                {
                    "uncovered": report.overall.uncovered,
                    "total": report.overall.total,
                    "by_importance": {
                        k.value: t.model_dump() for k, t in report.by_importance.items()
                    },
                    "exam": report.exam.model_dump() if report.exam else report.exam_error,
                }
            ),
        )
        span.set_attribute(
            "langfuse.observation.metadata.missed",
            [r.fact_id for r in report.facts if not r.uncovered],
        )
        unverified = [
            r.fact_id
            for r in report.facts
            if not (r.student_quote_verified and r.patient_quote_verified)
        ]
        span.set_attribute("langfuse.observation.metadata.unverified_quotes", unverified)
        if unverified:  # a quote the model couldn't back with the transcript
            span.set_attribute("langfuse.observation.level", "WARNING")
    _save(settings, report)
    html_path = settings.debriefs_dir / f"{_safe(session_id)}.html"
    html_path.write_text(render_dashboard(report), "utf-8")
    logger.info(
        f"debrief {session_id}: {report.overall.uncovered}/{report.overall.total} hidden facts "
        f"uncovered, OSCE exam {'done' if report.exam else report.exam_error or 'off'} -> {html_path}"
    )
    return report


async def _exam_while_settling(
    settings: Settings, case: PatientCase, report: DebriefReport, background: Iterable[asyncio.Future]
) -> tuple[ExamResult | None, str | None]:
    """Run the examiner and, meanwhile, let the call's last background checks finish.

    Returns (exam, None) or (None, reason). Never raises: the debrief must be saved.
    """
    from patienos.examiner import examine

    async def settle() -> None:
        pending = [t for t in background if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=settings.osce_timeout_s)

    async def mark() -> tuple[ExamResult | None, str | None]:
        try:
            return await asyncio.wait_for(examine(settings, case, report), settings.osce_timeout_s), None
        except TimeoutError:
            logger.warning(f"debrief {report.session_id}: OSCE exam timed out")
            return None, f"the examiner took longer than {settings.osce_timeout_s:.0f} s"
        except Exception as e:  # noqa: BLE001 - fall back to the estimate
            logger.warning(f"debrief {report.session_id}: OSCE exam failed: {e}")
            return None, str(e)[:200] or type(e).__name__

    result, _ = await asyncio.gather(mark(), settle())
    return result


def _safe(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", session_id)


def _save(settings: Settings, report: DebriefReport) -> None:
    settings.debriefs_dir.mkdir(parents=True, exist_ok=True)
    path = settings.debriefs_dir / f"{_safe(report.session_id)}.json"
    path.write_text(report.model_dump_json(indent=2), "utf-8")


def load_report(settings: Settings, session_id: str) -> DebriefReport | None:
    path = settings.debriefs_dir / f"{_safe(session_id)}.json"
    if not path.is_file():
        return None
    return DebriefReport.model_validate_json(path.read_text("utf-8"))


# --------------------------------------------------------------------------- #
# Sample report for /debrief-test: the real feelings engine on a scripted
# bad-news consultation, so the dashboard can be styled without a call or LLM.
# --------------------------------------------------------------------------- #

_SAMPLE = [  # (doctor, patient, appraisal events, appraiser note)
    ("Hello, I'm Dr. Weber. What brings you in today?",
     "Morning, doctor! So, am I going to live? Ha. I've got a crossword waiting.",
     {"introduces_self": 1, "open_question": 1}, "friendly start"),
    ("Do you have any pain?",
     "Not pain really. A dull ache in my upper back, three weeks or so.",
     {"relevant_question": 1}, ""),
    ("Any changes in your weight?",
     "My belt's gone in two notches. Seven kilos, maybe. Ingrid says I look thin.",
     {"relevant_question": 1}, ""),
    ("The CT shows a pancreatic mass with biliary obstruction and likely hepatic mets.",
     "A what? Doctor, I... what does that mean?",
     {"bad_news_blunt": 1, "jargon": 1}, "news dropped in jargon, no warning"),
    ("Sorry, that was far too fast. Can I explain it properly?",
     "...Yes. Please.",
     {"repair": 1, "checks_understanding": 0.6}, "apologised for rushing"),
    ("There is a growth in the pancreas. I'm afraid it looks like cancer.",
     "Cancer. Like my mother. I knew it, I think. I just hoped.",
     {"bad_news_plain": 1, "mentions_mother": 0.6}, "plain, kind words"),
    ("That must be a huge shock. What's going through your mind right now?",
     "Toronto. My granddaughter. Will I still see her?",
     {"empathy": 1, "asks_ice": 1}, "named the shock, asked his worries"),
    ("We can treat the jaundice this week, and plan the next steps together.",
     "So there is something you can do. Alright. Alright.",
     {"hope_given": 1, "reassurance": 0.7, "plain_language": 0.6}, "a concrete next step"),
]


def sample_report(settings: Settings) -> DebriefReport:
    from patienos.models import load_case

    case = load_case(settings.cases_dir / "walter_pancreatic_bad_news.json")
    state = FeelingState(case)
    messages: list[dict] = []
    for doctor, patient, events, note in _SAMPLE:
        state.step(events, dt=20, just_now=note)
        messages += [{"role": "user", "content": doctor}, {"role": "assistant", "content": patient}]
    turns = transcript_from_messages(messages)
    found = {"pain": (3, 4), "weight_loss": (5, 6), "family_history": (11, 12),
             "ice_concern": (13, 14)}
    judgements = [
        FactJudgement(
            fact_id=f.id, uncovered=f.id in found, rationale="Sample data.",
            student_turn=found.get(f.id, (None, None))[0],
            student_quote=turns[found[f.id][0] - 1].text if f.id in found else None,
            patient_turn=found.get(f.id, (None, None))[1],
            patient_quote=turns[found[f.id][1] - 1].text if f.id in found else None,
        )
        for f in case.hidden_facts
    ]
    report = score(case, turns, Extraction(facts=judgements), session_id="debrief-test",
                   personality_id=case.suggested_personality or "default", model="sample data")
    report.feelings = feeling_points(state, turns)
    # (wpm, loudness dB, interrupted, tone): the blunt jargon turn was rushed and loud.
    voice = [(140, 0.5, False, "positive"), (150, -1.0, False, "neutral"), (145, 0.0, False, "neutral"),
             (205, 7.5, True, "frustrated"), (120, -2.0, False, "neutral"), (110, -3.0, False, "neutral"),
             (105, -2.5, False, "positive"), (130, -1.0, False, "positive")]
    report.delivery = [
        DeliveryTurn(turn=i + 1, seconds=4.0, db=-28 + db, loudness=db, words=14, wpm=wpm,
                     pauses=1 if wpm < 130 else 0, longest_pause=0.9 if wpm < 130 else 0.0,
                     interrupted=cut, tone=tone, tone_conf=0.8)
        for i, (wpm, db, cut, tone) in enumerate(voice)
    ]
    report.ring = ring_scores(report.overall, report.feelings, report.delivery)
    from patienos.investigations import order  # tests he ordered, for the Tests section

    catalogue = load_catalogue(settings.investigations_file)
    report.orders = [order(case, catalogue, q, turn=t) for q, t in [("obs", 1), ("lft", 2)]]
    report.key_tests = key_test_results(case, report.orders, catalogue)
    report.exam = ExamResult(  # what the OSCE examiner might make of it (scripted, no LLM)
        marks={
            item: ExamMark(score=score, turns=turns, note=note)
            for item, score, turns, note in [
                ("introduces_self", 2, [1], "Name given at the start."),
                ("confirms_identity", 0, [], "Never confirmed his name or date of birth."),
                ("consent", 0, [], "No purpose or consent before starting."),
                ("open_question", 2, [1], "A good open start."),
                ("explores_ice", 2, [13], "Asked what was going through his mind."),
                ("empathy", 2, [13], "Named the shock with warmth."),
                ("questioning", 1, [3, 5], "Closed questions early, few follow-ups."),
                ("listening", 1, [7], "Talked over him with the news."),
                ("clarity", 1, [7, 11], "Jargon at first, then plain words."),
                ("summarises", 0, [], "No summary back to him."),
                ("checks_understanding", 1, [9], "Offered to explain; no check after."),
                ("closes", 1, [15], "A next step, but no proper close."),
            ]
        },
        global_rating=3,
        strengths=[
            "You repaired the blunt news quickly and named his shock warmly (turns 9 and 13).",
            "You gave a concrete next step he could hold on to (turn 15).",
        ],
        improvements=[
            "Warn him before bad news and avoid terms like hepatic mets (turn 7).",
            "Summarise and check his understanding before you close (turn 15).",
        ],
        model="sample data",
        seconds=9.0,
    )
    return report
