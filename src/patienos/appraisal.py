"""Appraisal: turns the doctor's last turn into feeling events, and keeps the state.

A small, fast LLM call reads the last few lines of the conversation and returns
which events from the catalogue happened (intensity 0-1) plus one sentence on
what the patient just felt. `PatientMind` ties it to a `FeelingState` and gives
chat, eval and the voice bot one call: `await mind.on_doctor_turn(...)`.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

from loguru import logger
from opentelemetry import trace
from pipecat.processors.aggregators.llm_context import LLMContext

from patienos.config import Settings
from patienos.delivery import AUDIO_EVENTS, REMARK_COOLDOWN, REMARKS, DeliveryTurn
from patienos.feelings import EVENTS, FeelingState, estimate_dt
from patienos.llm import create_llm_service
from patienos.models import PatientCase
from patienos.tracing import under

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
    # Audio events come from patienos.delivery; the LLM only sees text.
    lines = [f"- {k}: {desc}" for k, (desc, _) in EVENTS.items() if k not in AUDIO_EVENTS]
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
    _remarked: dict[str, int] = field(init=False, default_factory=dict)  # kind -> turn
    turn_context: object = None  # () -> SpanContext of the current turn, set by bot.py for tracing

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
        self._model = appraisal_settings.llm_model

    async def appraise(self, recent: list[dict], delivery: str = "") -> tuple[dict[str, float], str]:
        """`recent` = the last few {"role","content"} messages, ending with the doctor.

        `delivery` = how the turn sounded (DeliveryTurn.note()), for "just_now" only.
        """
        lines = [
            f"{'DOCTOR' if m['role'] == 'user' else 'PATIENT'}: {m['content']}"
            for m in recent[-5:] if m.get("role") in ("user", "assistant")
        ]
        context = "\n".join(lines[:-1]) or "(start of the consultation)"
        content = (f"Context (do NOT score):\n{context}\n\n"
                   f"Doctor's LAST turn (score only this):\n{lines[-1] if lines else ''}")
        if delivery:
            content += (f"\n\nHow it sounded (measured from audio, already scored; mention it "
                        f"in just_now if it matters): {delivery}")
        ctx = LLMContext()
        ctx.add_message({"role": "user", "content": content})
        with trace.get_tracer("patienos.appraisal").start_as_current_span(
            "appraisal",
            context=under(self.turn_context() if self.turn_context else None),
            attributes={
                "langfuse.observation.type": "generation",
                "gen_ai.request.model": self._model,
                "langfuse.observation.input": json.dumps(
                    self._llm.get_llm_adapter().get_messages_for_logging(ctx)
                ),
            },
        ) as span:
            try:
                raw = await self._llm.run_inference(ctx) or ""
            except Exception as e:  # noqa: BLE001 - feelings must never break the conversation
                logger.warning(f"appraisal failed: {e}")
                span.set_attribute("langfuse.observation.level", "ERROR")
                span.set_attribute("langfuse.observation.status_message", str(e))
                return {}, ""
            span.set_attribute("langfuse.observation.output", raw)
        return parse_appraisal(raw, set(self.state.effects) - set(AUDIO_EVENTS))

    def _remark(self, delivery: DeliveryTurn) -> None:
        """Make the patient say something about a striking delivery, once per cooldown.

        Goes to the front of the moments, so it lands in this answer (or the next one
        if the appraisal was slower than the voice budget).
        """
        heard = delivery.events()
        for kind, say in REMARKS.items():
            if kind in heard and self.state.turn - self._remarked.get(kind, -99) >= REMARK_COOLDOWN:
                self._remarked[kind] = self.state.turn
                self.state.pending_moments.insert(0, say)
                return

    async def on_doctor_turn(
        self, messages: list[dict], dt: float | None = None, delivery: DeliveryTurn | None = None
    ) -> str:
        """Appraise the last doctor message, update the feelings, return the state block.

        `delivery` (voice only) adds the events measured from audio; the stronger
        of audio and text wins when both saw the same event (e.g. "interrupts").
        """
        doctor = messages[-1]["content"] if messages else ""
        prev = next((m["content"] for m in reversed(messages[:-1]) if m.get("role") == "assistant"), "")
        events, just_now = await self.appraise(messages, delivery.note() if delivery else "")
        if delivery:
            for k, v in delivery.events().items():
                events[k] = max(v, events.get(k, 0.0))
        self.state.step(events, estimate_dt(doctor, prev) if dt is None else dt, just_now)
        logger.info(f"feelings: appraisal {self.state.turn} done: {events}")
        if delivery:
            self.state.history[-1].delivery = delivery.model_dump()
            self._remark(delivery)
        return self.state.render()

    async def replay(self, messages: list[dict], deliveries: list[DeliveryTurn] = ()) -> bool:
        """After the call: if some doctor turns were never appraised, redo them all.

        Builds the feelings again from the transcript (doctor turns merged as in the
        debrief), all appraisals at once, so the chart covers every turn. Keeps the
        live state when it is already complete. Returns True if it replayed.
        """
        from patienos.debrief import transcript_from_messages

        turns = transcript_from_messages(messages)
        doctor = [i for i, t in enumerate(turns) if t.speaker == "Doctor"]
        if len(self.state.history) >= len(doctor):
            return False
        logger.warning(f"feelings: {len(self.state.history)} of {len(doctor)} doctor turns "
                       "appraised live; replaying the transcript")
        msgs = [{"role": "user" if t.speaker == "Doctor" else "assistant", "content": t.text} for t in turns]
        results = await asyncio.gather(*(self.appraise(msgs[: i + 1]) for i in doctor))
        state = FeelingState(self.case)
        for k, (i, (events, just_now)) in enumerate(zip(doctor, results)):
            heard = deliveries[k] if k < len(deliveries) else None
            if heard:
                for e, v in heard.events().items():
                    events[e] = max(v, events.get(e, 0.0))
            prev = msgs[i - 1]["content"] if i else ""
            state.step(events, estimate_dt(msgs[i]["content"], prev), just_now)
            if heard:
                state.history[-1].delivery = heard.model_dump()
        self.state = state
        return True


STATE_MARK = "<current_state>"


def with_state(messages: list[dict], state_block: str) -> list[dict]:
    """Messages for the patient LLM: old state blocks removed, the new one before the last turn."""
    msgs = [m for m in messages if not (m.get("role") == "system" and STATE_MARK in str(m.get("content")))]
    if not msgs:
        return [{"role": "system", "content": state_block}]
    return [*msgs[:-1], {"role": "system", "content": state_block}, msgs[-1]]
