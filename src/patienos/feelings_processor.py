"""Pipecat processor that gives the voice patient its feelings.

Sits between the user aggregator and the LLM. On each doctor turn it starts the
appraisal, waits at most `budget_s` for it (so voice latency stays low), puts the
`<current_state>` block into the context just before the doctor's words, and
nudges the TTS emotion and speed. If the appraisal is slower than the budget,
this turn uses the previous state and the new one lands on the next turn; people
also react to a remark with words first and change their openness a beat later.

Pipecat can answer a turn speculatively (before the doctor's turn has surely
ended). Such a turn gets only a `speculation=True` frame; if it is confirmed, no
other frame follows. So speculative frames are appraised too, each doctor turn
once: a later frame for the same turn with the same words reuses the result, and
one with different words (the speculation was revised) undoes it and appraises
again.
"""

from __future__ import annotations

import asyncio
import copy
import time

from loguru import logger
from pipecat.frames.frames import Frame, LLMContextFrame, TTSUpdateSettingsFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from patienos.appraisal import PatientMind, with_state


class FeelingsProcessor(FrameProcessor):
    def __init__(
        self, mind: PatientMind, budget_s: float = 0.6, base_speed: float | None = None, delivery=None
    ):
        super().__init__()
        self._mind = mind
        self._delivery = delivery  # patienos.delivery.DeliveryReader: closes the turn's audio stats
        self._budget = budget_s
        self._base_speed = base_speed or 1.0
        self._last_turn_at = time.monotonic()
        self._last_voice: tuple[str | None, float] | None = None
        self.tasks: set[asyncio.Task] = set()  # appraisals still running; the debrief waits for them
        self._turn: tuple[int, str] | None = None  # (doctor turn number, words) last appraised
        self._before = None  # (state, last_turn_at, delivery) before that turn, to undo it

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            try:
                await self._apply(frame)
            except Exception as e:  # noqa: BLE001 - feelings must never break the call
                logger.warning(f"feelings skipped this turn: {e}")
        await self.push_frame(frame, direction)

    async def _apply(self, frame: LLMContextFrame) -> None:
        messages = frame.context.get_messages()
        spec = getattr(frame, "speculation", False)
        if not messages or messages[-1].get("role") != "user":
            logger.debug(f"feelings: context frame not ending in a doctor turn (speculation={spec}), skipped")
            return
        msgs = [m for m in messages if m.get("role") in ("user", "assistant")]
        turn = (sum(m["role"] == "user" for m in msgs), str(messages[-1].get("content")))
        task = None
        if self._turn == turn:  # same turn again (speculation confirmed, or pushed twice)
            logger.info(f"feelings: doctor turn {turn[0]} seen again (speculation={spec}), reused")
            task = next(iter(self.tasks), None)
        else:
            if self._turn and self._turn[0] == turn[0] and self._before:
                # a speculation for this turn was revised: undo it, appraise the new words
                await asyncio.gather(*self.tasks, return_exceptions=True)
                state, self._last_turn_at, heard = self._before
                self._mind.state = state
                self._before = (copy.deepcopy(state, {id(state.case): state.case}), self._last_turn_at, heard)
            else:
                heard = self._delivery.take() if self._delivery else None
                self._before = (
                    copy.deepcopy(self._mind.state, {id(self._mind.case): self._mind.case}),
                    self._last_turn_at, heard,
                )
            now = time.monotonic()
            dt, self._last_turn_at = now - self._last_turn_at, now
            self._turn = turn
            logger.info(f"feelings: appraising doctor turn {turn[0]} (speculation={spec}): {turn[1][:60]!r}")
            task = asyncio.create_task(self._mind.on_doctor_turn(msgs, dt=dt, delivery=heard))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        try:
            block = await asyncio.wait_for(asyncio.shield(task), self._budget) if task else self._mind.state.render()
        except TimeoutError:
            block = self._mind.state.render()  # previous state; the task still updates it
        frame.context.set_messages(with_state(messages, block))
        await self._update_voice()

    async def _update_voice(self) -> None:
        emotion, speed, volume = self._mind.state.voice_hint()
        if (emotion, speed, volume) == self._last_voice:
            return
        self._last_voice = (emotion, speed, volume)
        logger.info(f"voice: {emotion} speed {speed} volume {volume}")
        try:
            from pipecat.services.cartesia.tts import (
                CartesiaTTSService,
                GenerationConfig,
            )

            cfg = GenerationConfig(emotion=emotion, speed=round(self._base_speed * speed, 2), volume=volume)
            await self.push_frame(TTSUpdateSettingsFrame(delta=CartesiaTTSService.Settings(generation_config=cfg)))
        except Exception as e:  # noqa: BLE001 - voice hints are optional
            logger.debug(f"voice hint not applied: {e}")
