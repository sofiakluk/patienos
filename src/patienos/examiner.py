"""OSCE examiner: a thorough model marks the consultation skills from the transcript.

`run_debrief` starts it at hang-up, so it works while the student types the
suspected diagnosis (usually 10-30 s; the exam takes about 5-15 s on Sonnet).
It marks the items an OSCE examiner judges from the whole conversation
(introduction, ICE, empathy, questioning, listening, clarity, closing), 0/1/2
each, plus a global rating and a few strengths and things to improve. It gets
the transcript, what was measured from the voice (pace, loudness, talking over
the patient, tone) and the safeguarding flags.

Facts (which history items were asked) are not its job: the live fact checker
already decided those per reply. `patienos.osce` puts both into the mark sheet.

Model `OSCE_MODEL` (default `LLM_MODEL`, Sonnet: steadier marks than a small
model), effort `OSCE_EFFORT`; prompt in `prompts/osce_examiner_*.j2`.
"""

from __future__ import annotations

import json
import time

from opentelemetry import trace
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService

from patienos.config import Settings
from patienos.debrief import DebriefReport, ExamMark, ExamResult, render_transcript
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB
from patienos.llm import create_llm_service
from patienos.models import PatientCase
from patienos.prompt import render

# The items the examiner marks, in mark-sheet order (described in osce_examiner_system.j2).
CRITERIA = (
    "introduces_self", "confirms_identity", "consent", "open_question", "explores_ice",
    "empathy", "questioning", "listening", "clarity", "summarises", "checks_understanding",
    "closes",
)  # fmt: skip

_tracer = trace.get_tracer("patienos.examiner")


class ExamError(RuntimeError):
    pass


def measured_lines(report: DebriefReport) -> list[str]:
    """What the audio showed per doctor turn, only where something stood out."""
    doctor = [t.index for t in report.transcript if t.speaker == "Doctor"]
    lines = []
    # ponytail: k-th measured turn = k-th doctor message (as in the dashboard)
    for turn, d in zip(doctor, report.delivery):
        bits = []
        if d.wpm is not None and d.words >= 6 and d.wpm >= FAST_WPM:
            bits.append(f"spoke fast ({d.wpm:.0f} words/min)")
        if d.loudness is not None and d.loudness >= LOUD_DB:
            bits.append("raised voice")
        elif d.loudness is not None and d.loudness <= QUIET_DB:
            bits.append("very quiet")
        if d.interrupted:
            bits.append("talked over the patient")
        if d.tone == "frustrated":
            bits.append("frustrated tone")
        if bits:
            lines.append(f"turn {turn}: " + ", ".join(bits))
    return lines


def flag_lines(report: DebriefReport) -> list[str]:
    doctor = [t.index for t in report.transcript if t.speaker == "Doctor"]
    lines = []
    for f in report.flags:
        k = f.get("turn")
        where = f"turn {doctor[k - 1]}" if isinstance(k, int) and 0 < k <= len(doctor) else "a turn"
        lines.append(f"{where}: {f.get('category')}: {f.get('reason', '')}")
    return lines


def build_prompt(case: PatientCase, report: DebriefReport) -> str:
    return render(
        "osce_examiner_turn.j2",
        case=case,
        transcript=render_transcript(report.transcript),
        measured=measured_lines(report),
        voice=bool(report.delivery),
        flags=flag_lines(report),
    )


def _sentences(items, limit: int = 3) -> list[str]:
    out = [" ".join(str(x).split()) for x in items or [] if isinstance(x, str)]
    return [x[:240] for x in out if x][:limit]


def parse_exam(raw: str, *, turns: int, model: str = "", seconds: float = 0.0) -> ExamResult:
    """The examiner's JSON reply as an ExamResult. Raises ExamError if it has no marks.

    Unknown items are dropped, scores kept within 0-2, turn numbers within the
    transcript. A missing item stays missing (the mark sheet estimates it).
    """
    try:
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    except ValueError as e:
        raise ExamError(f"unusable exam: {raw[:200]!r}") from e
    marks = {}
    for item, mark in (data.get("marks") or {}).items():
        if item not in CRITERIA or not isinstance(mark, dict):
            continue
        try:
            score = max(0, min(2, round(float(mark.get("score")))))
        except (TypeError, ValueError):
            continue
        cited = {int(t) for t in mark.get("turns") or [] if isinstance(t, int | float)}
        marks[item] = ExamMark(
            score=score,
            turns=sorted(t for t in cited if 1 <= t <= turns),
            note=" ".join(str(mark.get("note") or "").split())[:160],
        )
    if not marks:
        raise ExamError(f"exam without marks: {raw[:200]!r}")
    rating = data.get("global_rating")
    rating = round(rating) if isinstance(rating, int | float) and 1 <= rating <= 5 else None
    return ExamResult(
        marks=marks,
        global_rating=rating,
        strengths=_sentences(data.get("strengths")),
        improvements=_sentences(data.get("improvements")),
        model=model,
        seconds=round(seconds, 1),
    )


def _model(settings: Settings) -> str:
    return settings.osce_model or settings.llm_model


def create_examiner(settings: Settings) -> LLMService:
    """The examiner: same provider as the patient, `OSCE_MODEL` if set."""
    exam_settings = settings.model_copy(
        update={
            "llm_model": _model(settings),
            "llm_effort": settings.osce_effort,
            "llm_thinking": None,
            "llm_max_tokens": 2000,
        }
    )
    return create_llm_service(exam_settings, render("osce_examiner_system.j2"))


async def examine(
    settings: Settings, case: PatientCase, report: DebriefReport, *, llm: LLMService | None = None
) -> ExamResult:
    """Mark the consultation. Raises ExamError (or the provider's error) on failure.

    Traced as an `osce_exam` evaluator in the conversation's Langfuse session.
    """
    context = LLMContext()
    context.add_message({"role": "user", "content": build_prompt(case, report)})
    with _tracer.start_as_current_span(
        "osce_exam",
        attributes={
            "langfuse.observation.type": "evaluator",
            "langfuse.session.id": report.session_id,
            "gen_ai.request.model": _model(settings),
        },
    ) as span:
        start = time.monotonic()
        raw = await (llm or create_examiner(settings)).run_inference(context) or ""
        exam = parse_exam(
            raw, turns=len(report.transcript), model=_model(settings),
            seconds=time.monotonic() - start,
        )  # fmt: skip
        span.set_attribute("langfuse.observation.output", exam.model_dump_json())
        missing = [c for c in CRITERIA if c not in exam.marks]
        if missing:
            span.set_attribute("langfuse.observation.metadata.unmarked", missing)
            span.set_attribute("langfuse.observation.level", "WARNING")
    return exam
