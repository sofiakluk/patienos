"""The student's suspected diagnosis, typed after the consultation, and its grade.

After "End consultation" the web app asks for a suspected diagnosis
(`POST /api/conversations/{id}/diagnosis`). One LLM call (`DIAGNOSIS_MODEL`,
default `LLM_MODEL`; prompt in `prompts/diagnosis_grader_*.j2`) compares it with
the case's `instructor_only.diagnosis` and differentials, and returns a verdict,
how close the student got (0-100) and one or two sentences of feedback. The
grade is saved with the conversation, shown to the student at once, and again on
the debrief dashboard.

One diagnosis per conversation: the grade shows the case diagnosis, so the
answer can't be changed afterwards.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum

from loguru import logger
from opentelemetry import trace
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService
from pydantic import BaseModel, Field

from patienos.config import Settings
from patienos.llm import create_llm_service
from patienos.models import PatientCase
from patienos.prompt import render
from patienos.store import ConversationStore

MAX_LENGTH = 300  # characters: a diagnosis, not an essay

_tracer = trace.get_tracer("patienos.diagnosis")


class Verdict(StrEnum):
    correct = "correct"
    partially_correct = "partially_correct"  # right track, not the diagnosis itself
    differential = "differential"  # an alternative a clinician would consider instead
    incorrect = "incorrect"


class DiagnosisGrade(BaseModel):
    """A graded diagnosis, as saved with the conversation and sent to the browser."""

    text: str  # what the student typed
    verdict: Verdict
    closeness: int = Field(ge=0, le=100)
    feedback: str
    case_diagnosis: str
    differentials: list[str] = []
    model: str
    graded_at: str


class GradingError(RuntimeError):
    pass


def clean(text: str) -> str:
    """The student's text on one line, without surrounding blanks."""
    return " ".join(text.split())


def build_prompt(case: PatientCase, diagnosis: str) -> str:
    return render("diagnosis_grader_turn.j2", case=case, diagnosis=diagnosis)


def parse_grade(raw: str) -> tuple[Verdict, int, str]:
    """(verdict, closeness, feedback) from the grader's JSON reply.

    Raises GradingError for a reply without a usable grade. The closeness is kept
    inside its verdict's band, so the label and the number never contradict.
    """
    try:
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        verdict = Verdict(data["verdict"])
        closeness = max(0, min(100, round(float(data["closeness"]))))
        feedback = " ".join(str(data["feedback"]).split())
    except (ValueError, KeyError, TypeError) as e:
        raise GradingError(f"unusable grade: {raw[:200]!r}") from e
    if not feedback:
        raise GradingError(f"grade without feedback: {raw[:200]!r}")
    if verdict == Verdict.correct:
        closeness = max(closeness, 80)
    elif verdict == Verdict.incorrect:
        closeness = min(closeness, 30)
    return verdict, closeness, feedback


def _model(settings: Settings) -> str:
    return settings.diagnosis_model or settings.llm_model


def create_grader(settings: Settings) -> LLMService:
    """The grader: same provider as the patient, `DIAGNOSIS_MODEL` if set, short replies."""
    grader_settings = settings.model_copy(
        update={
            "llm_model": _model(settings),
            "llm_effort": "low",
            "llm_thinking": None,
            "llm_max_tokens": 400,
        }
    )
    return create_llm_service(grader_settings, render("diagnosis_grader_system.j2"))


async def grade(
    settings: Settings,
    case: PatientCase,
    diagnosis: str,
    *,
    session_id: str | None = None,
    llm: LLMService | None = None,
) -> DiagnosisGrade:
    """Grade one suspected diagnosis. Raises GradingError if no grade came back.

    Traced as a `diagnosis_grade` evaluator in the conversation's Langfuse session.
    """
    prompt = build_prompt(case, diagnosis)
    context = LLMContext()
    context.add_message({"role": "user", "content": prompt})
    with _tracer.start_as_current_span(
        "diagnosis_grade",
        attributes={
            "langfuse.observation.type": "evaluator",
            "gen_ai.request.model": _model(settings),
            "langfuse.observation.input": diagnosis,
            **({"langfuse.session.id": session_id} if session_id else {}),
        },
    ) as span:
        try:
            raw = await (llm or create_grader(settings)).run_inference(context) or ""
            verdict, closeness, feedback = parse_grade(raw)
        except Exception as e:
            logger.warning(f"diagnosis grading failed: {e}")
            span.record_exception(e)
            span.set_attribute("langfuse.observation.level", "ERROR")
            if isinstance(e, GradingError):
                raise
            raise GradingError(str(e)) from e
        span.set_attribute(
            "langfuse.observation.output",
            json.dumps({"verdict": verdict.value, "closeness": closeness, "feedback": feedback}),
        )
    return DiagnosisGrade(
        text=diagnosis,
        verdict=verdict,
        closeness=closeness,
        feedback=feedback,
        case_diagnosis=case.instructor_only.diagnosis,
        differentials=case.instructor_only.differentials,
        model=_model(settings),
        graded_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def load_diagnosis(settings: Settings, conversation_id: str) -> DiagnosisGrade | None:
    """The graded diagnosis saved with a conversation, if the student gave one."""
    conversation = ConversationStore(settings.conversations_db).get(conversation_id)
    saved = (conversation or {}).get("diagnosis")
    return DiagnosisGrade.model_validate(saved) if saved else None
