"""Which case facts the patient has revealed, for the frontend's fact map.

After every patient reply a second, out-of-band LLM call reads the last
exchange and names the facts the patient just told the doctor. The patient
LLM is untouched: this only observes, so it adds no latency to the reply.

The judge also says whether the doctor *asked* for each fact (the question
matched the fact's `reveal_when`) or the patient volunteered it. Volunteered
facts are shown as such and are a patient leak, not something the student found.

The frontend gets the revealed facts as an RTVI server message:

    {"type": "facts", "total": 41, "new": ["mouth_ulcers"],
     "unlocked": [{"id": ..., "category": ..., "text": ..., "asked": true}, ...]}

`unlocked` is the full list every time (in reveal order), so a client that
connects late or misses a message is still correct. Facts that are not
revealed never leave the server.

shortcut: an LLM judge can miss a reveal or see one that isn't there. Good
enough for a training fact map; score with care.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass

from loguru import logger
from opentelemetry import trace
from opentelemetry.trace import SpanContext
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService

from patienos.config import Settings
from patienos.llm import create_llm_service
from patienos.models import PatientCase
from patienos.prompt import render
from patienos.tracing import under

CATEGORY_LABELS = {
    "presenting": "Presenting complaint",
    "symptom": "Symptoms",
    "history": "Past history",
    "medication": "Medications",
    "allergy": "Allergies",
    "family": "Family history",
    "social": "Social history",
    "ice": "Ideas, concerns, expectations",
    "other": "Other",
}


@dataclass(frozen=True)
class Fact:
    id: str
    category: str  # a CATEGORY_LABELS key
    text: str
    reveal_when: str | None = None  # None: a presenting symptom, told freely

    def public(self) -> dict:
        return {"id": self.id, "category": CATEGORY_LABELS[self.category], "text": self.text}


def case_facts(case: PatientCase) -> list[Fact]:
    """Every fact a doctor can find: the presenting symptoms, then the hidden facts."""
    facts = [
        Fact(s.id, "presenting", s.description) for s in case.presenting_complaint.known_symptoms
    ]
    facts += [Fact(f.id, f.category, f.fact, f.reveal_when) for f in case.hidden_facts]
    return facts


def last_exchange(messages: list[dict]) -> tuple[list[dict], str, str]:
    """Split a transcript at its last patient reply.

    Returns (the messages before the exchange, the doctor lines since the previous
    patient reply, the last patient reply). Doctor lines after it are ignored.
    """
    replies = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not replies:
        return [], "", ""
    end = start = replies[-1]
    while start > 0 and messages[start - 1]["role"] != "assistant":
        start -= 1
    doctor = "\n".join(m["content"] for m in messages[start:end])
    return messages[:start], doctor, messages[end]["content"]


def parse_reveals(reply: str | None, allowed: set[str]) -> list[tuple[str, bool]]:
    """(fact id, asked) pairs from the judge's reply, ignoring ids it made up.

    The judge answers `[{"id": ..., "asked": true|false}]`. A bare id, or an
    object without `asked`, counts as asked.
    """
    match = re.search(r"\[.*?\]", reply or "", re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    reveals: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            fact_id, asked = item.get("id"), item.get("asked") is not False
        else:
            fact_id, asked = item, True
        if isinstance(fact_id, str) and fact_id in allowed and fact_id not in seen:
            seen.add(fact_id)
            reveals.append((fact_id, asked))
    return reveals


def create_fact_llm(settings: Settings) -> LLMService:
    """The judge: same provider as the patient, `FACTS_MODEL` if set, short replies."""
    judge_settings = settings.model_copy(
        update={"llm_model": settings.facts_model or settings.llm_model, "llm_max_tokens": 256}
    )
    return create_llm_service(judge_settings, render("fact_tracker_system.j2"))


class FactTracker:
    def __init__(self, case: PatientCase, llm: LLMService, unlocked: Iterable = ()):
        self.facts = case_facts(case)
        self._by_id = {f.id: f for f in self.facts}
        self._llm = llm
        self.unlocked: list[str] = []  # reveal order
        self.volunteered: set[str] = set()  # told without the doctor asking
        self.evidence: dict[str, dict] = {}  # id -> {"doctor", "patient"}: the exchange that told it
        for item in unlocked:  # stored as saved() writes it; older conversations: plain ids
            item = {"id": item} if isinstance(item, str) else item
            fact_id = item.get("id")
            if fact_id in self._by_id and fact_id not in self.unlocked:
                self.unlocked.append(fact_id)
                if not item.get("asked", True):
                    self.volunteered.add(fact_id)
                if "patient" in item:
                    self.evidence[fact_id] = {"doctor": item.get("doctor", ""), "patient": item["patient"]}

    def saved(self) -> list[dict]:
        """What the store keeps (and the debrief reads): revealed facts in order,
        whether each was asked for, and the exchange that revealed it."""
        return [
            {"id": i, "asked": i not in self.volunteered, **self.evidence.get(i, {})}
            for i in self.unlocked
        ]

    def message(self, new: Iterable[str] = ()) -> dict:
        return {
            "type": "facts",
            "total": len(self.facts),
            "new": list(new),
            "unlocked": [
                {**self._by_id[i].public(), "asked": i not in self.volunteered}
                for i in self.unlocked
            ],
        }

    async def update(self, doctor: str, patient: str, earlier: list[dict] = ()) -> list[str]:
        """Ask the judge which still-hidden facts are now told completely. Returns their ids.

        `earlier` is the transcript before this exchange: details told over several
        replies add up.
        """
        locked = [f for f in self.facts if f.id not in self.unlocked]
        if not locked or not patient.strip():
            return []
        prompt = render(
            "fact_tracker_turn.j2", facts=locked, earlier=earlier, doctor=doctor, patient=patient
        )
        context = LLMContext(messages=[{"role": "user", "content": prompt}])
        span = trace.get_current_span()  # the `fact_check` span bot.py opened around this call
        if span.is_recording():
            span.set_attribute("gen_ai.request.model", self._llm.settings.model)
            span.set_attribute(
                "langfuse.observation.input",
                json.dumps(self._llm.get_llm_adapter().get_messages_for_logging(context)),
            )
        reply = await self._llm.run_inference(context)
        span.set_attribute("langfuse.observation.metadata.raw_reply", reply or "")
        new = []
        for fact_id, asked in parse_reveals(reply, {f.id for f in locked}):
            self.unlocked.append(fact_id)
            self.evidence[fact_id] = {"doctor": doctor, "patient": patient}
            # Presenting symptoms are told freely by design, so they always count.
            if not asked and self._by_id[fact_id].reveal_when:
                self.volunteered.add(fact_id)
            new.append(fact_id)
        return new

    async def check(
        self, doctor: str, patient: str, earlier: list[dict], parent: SpanContext | None = None
    ) -> list[str]:
        """`update`, traced as a `fact_check` evaluator under `parent` (a turn).

        WARNING level when the patient volunteered a fact. Never raises: a failed
        check is logged and reveals nothing.
        """
        with trace.get_tracer("patienos.facts").start_as_current_span(
            "fact_check",
            context=under(parent),
            attributes={
                "langfuse.observation.type": "evaluator",
                "langfuse.observation.input": json.dumps({"doctor": doctor, "patient": patient}),
            },
        ) as span:
            try:
                new = await self.update(doctor, patient, earlier)
            except Exception as e:  # noqa: BLE001 - a failed check must not end the call
                logger.exception("Fact check failed")
                span.record_exception(e)
                span.set_attribute("langfuse.observation.level", "ERROR")
                return []
            volunteered = [i for i in new if i in self.volunteered]
            span.set_attribute(
                "langfuse.observation.output",
                json.dumps([{"id": i, "asked": i not in self.volunteered} for i in new]),
            )
            span.set_attribute("langfuse.observation.metadata.volunteered", volunteered)
            if volunteered:  # a leak: the patient said a hidden fact nobody asked for
                span.set_attribute("langfuse.observation.level", "WARNING")
        if new:
            logger.info(f"Facts revealed: {new} (volunteered: {volunteered})")
        return new
