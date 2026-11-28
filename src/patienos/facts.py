"""Which case facts the patient has revealed, for the frontend's fact map.

After every patient reply a second, out-of-band LLM call reads the last
exchange and names the facts the patient just told the doctor. The patient
LLM is untouched: this only observes, so it adds no latency to the reply.

The frontend gets the revealed facts as an RTVI server message:

    {"type": "facts", "total": 12, "new": ["radiation_left_arm_jaw"],
     "unlocked": [{"id": ..., "category": ..., "text": ...}, ...]}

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

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService

from patienos.config import Settings
from patienos.llm import create_llm_service
from patienos.models import PatientCase, Recall
from patienos.prompt import render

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
    # recall="detail" in the case: only counts once its specifics are said, so a
    # patient with low recall giving the vague version hasn't revealed it yet.
    detail: bool = False

    def public(self) -> dict:
        return {"id": self.id, "category": CATEGORY_LABELS[self.category], "text": self.text}


def case_facts(case: PatientCase) -> list[Fact]:
    """Every fact a doctor can find: the presenting symptoms, then the hidden facts."""
    facts = [
        Fact(s.id, "presenting", s.description) for s in case.presenting_complaint.known_symptoms
    ]
    facts += [
        Fact(f.id, f.category, f.fact, detail=f.recall is Recall.detail) for f in case.hidden_facts
    ]
    return facts


def last_exchange(messages: list[dict]) -> tuple[str, str]:
    """(doctor lines since the previous reply, last patient reply) from a transcript."""
    patient, doctor = "", []
    for m in reversed(messages):
        if m["role"] == "assistant":
            if patient:
                break
            patient = m["content"]
        elif patient:
            doctor.append(m["content"])
    return "\n".join(reversed(doctor)), patient


def parse_ids(reply: str | None, allowed: set[str]) -> list[str]:
    """The fact ids in the judge's reply, ignoring anything it made up."""
    match = re.search(r"\[.*?\]", reply or "", re.DOTALL)
    if not match:
        return []
    try:
        ids = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [i for i in ids if isinstance(i, str) and i in allowed]


def create_fact_llm(settings: Settings) -> LLMService:
    """The judge: same provider as the patient, `FACTS_MODEL` if set, short replies."""
    judge_settings = settings.model_copy(
        update={"llm_model": settings.facts_model or settings.llm_model, "llm_max_tokens": 256}
    )
    return create_llm_service(judge_settings, render("fact_tracker_system.j2"))


class FactTracker:
    def __init__(self, case: PatientCase, llm: LLMService, unlocked: Iterable[str] = ()):
        self.facts = case_facts(case)
        self._by_id = {f.id: f for f in self.facts}
        self._llm = llm
        self.unlocked: list[str] = [i for i in unlocked if i in self._by_id]

    def message(self, new: Iterable[str] = ()) -> dict:
        return {
            "type": "facts",
            "total": len(self.facts),
            "new": list(new),
            "unlocked": [self._by_id[i].public() for i in self.unlocked],
        }

    async def update(self, doctor: str, patient: str) -> list[str]:
        """Ask the judge which still-hidden facts this exchange revealed. Returns their ids."""
        locked = [f for f in self.facts if f.id not in self.unlocked]
        if not locked or not patient.strip():
            return []
        prompt = render("fact_tracker_turn.j2", facts=locked, doctor=doctor, patient=patient)
        reply = await self._llm.run_inference(
            LLMContext(messages=[{"role": "user", "content": prompt}])
        )
        new = parse_ids(reply, {f.id for f in locked})
        self.unlocked += [i for i in new if i not in self.unlocked]
        return new
