"""Appraisal: turns the doctor's last turn into feeling events, and keeps the state.

A small, fast LLM call reads the last few lines of the conversation and returns
which events from the catalogue happened (intensity 0-1) plus one sentence on
what the patient just felt. `PatientMind` ties it to a `FeelingState` and gives
chat, eval and the voice bot one call: `await mind.on_doctor_turn(...)`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContext

from patienos.config import Settings
from patienos.feelings import EVENTS, FeelingState, estimate_dt
from patienos.llm import create_llm_service
from patienos.models import PatientCase

_SYSTEM = """You analyse one turn of a doctor-patient conversation for a training simulator. \
Decide which of the listed events the DOCTOR's LAST turn contains, from the patient's point of \
view. Give each event that happened an intensity from 0.3 (slight) to 1.0 (clear, strong). \
List ONLY events that happened: never write an event with 0. Be strict: a plain clinical \
question is only "relevant_question"; "empathy" needs real acknowledgement of feelings or situation.
Score ONLY what the doctor says in the LAST turn. Earlier lines are context: they tell you \
what the patient already knows, but events from them must not be scored again (e.g. \
"introduces_self" only if the doctor gives their name in THIS turn; "bad_news_*" only if \
THIS turn delivers new serious news, not when it follows up on news already given). \
Use the context to judge the last turn: serious news with no warning shot or permission \
beforehand is "bad_news_blunt"; a long list of tests, numbers or steps is "info_dump"; \
unexplained medical terms or abbreviations are "jargon"; two or more separate questions in \
one turn are "multiple_questions" (one short question with "or" is not).

Also write "just_now": ONE short sentence, second person, about what the patient felt about \
this turn if it mattered emotionally (e.g. "The doctor cut you off and suggested it's stress; \
you feel dismissed again."). Use "" if nothing notable happened.

Events:
{events}

Patient: {patient}

Reply with ONLY a JSON object, no code fence: {{"events": {{"<event_id>": 0.8}}, "just_now": "..."}}"""


def _catalogue(case: PatientCase) -> str:
    lines = [f"- {k}: {desc}" for k, (desc, _) in EVENTS.items()]
    if case.feelings:
        lines += [f"- {t.id}: {t.description}" for t in case.feelings.triggers]
    return "\n".join(lines)


def parse_appraisal(raw: str, known: set[str]) -> tuple[dict[str, float], str]:
    try:
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    except ValueError:
        logger.warning(f"appraisal: unparsable reply {raw[:200]!r}")
        return {}, ""
    events = {}
    for k, v in (data.get("events") or {}).items():
        try:
            if k in known and float(v) > 0:
                events[k] = min(1.0, float(v))
        except (TypeError, ValueError):
            continue
    just_now = data.get("just_now") or ""
    return events, just_now if isinstance(just_now, str) else ""


@dataclass
class PatientMind:
    """Feelings + appraiser for one session."""

    settings: Settings
    case: PatientCase
    state: FeelingState = field(init=False)
    _llm: object = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.state = FeelingState(self.case)
        p = self.case.patient
        system = _SYSTEM.format(
            events=_catalogue(self.case),
            patient=f"{p.name}, {p.age}, {p.health_literacy}",
        )
        appraisal_settings = self.settings.model_copy(update={
            "llm_model": self.settings.appraisal_model or self.settings.llm_model,
            "llm_effort": "low", "llm_thinking": None, "llm_max_tokens": 800,
        })
        self._llm = create_llm_service(appraisal_settings, system)

    async def appraise(self, recent: list[dict]) -> tuple[dict[str, float], str]:
        """`recent` = the last few {"role","content"} messages, ending with the doctor."""
        lines = [
            f"{'DOCTOR' if m['role'] == 'user' else 'PATIENT'}: {m['content']}"
            for m in recent[-5:] if m.get("role") in ("user", "assistant")
        ]
        context = "\n".join(lines[:-1]) or "(start of the consultation)"
        content = (f"Context (do NOT score):\n{context}\n\n"
                   f"Doctor's LAST turn (score only this):\n{lines[-1] if lines else ''}")
        ctx = LLMContext()
        ctx.add_message({"role": "user", "content": content})
        try:
            raw = await self._llm.run_inference(ctx) or ""
        except Exception as e:  # noqa: BLE001 - feelings must never break the conversation
            logger.warning(f"appraisal failed: {e}")
            return {}, ""
        return parse_appraisal(raw, set(self.state.effects))

    async def on_doctor_turn(self, messages: list[dict], dt: float | None = None) -> str:
        """Appraise the last doctor message, update the feelings, return the state block."""
        doctor = messages[-1]["content"] if messages else ""
        prev = next((m["content"] for m in reversed(messages[:-1]) if m.get("role") == "assistant"), "")
        events, just_now = await self.appraise(messages)
        self.state.step(events, estimate_dt(doctor, prev) if dt is None else dt, just_now)
        return self.state.render()


STATE_MARK = "<current_state>"


def with_state(messages: list[dict], state_block: str) -> list[dict]:
    """Messages for the patient LLM: old state blocks removed, the new one before the last turn."""
    msgs = [m for m in messages if not (m.get("role") == "system" and STATE_MARK in str(m.get("content")))]
    if not msgs:
        return [{"role": "system", "content": state_block}]
    return [*msgs[:-1], {"role": "system", "content": state_block}, msgs[-1]]
