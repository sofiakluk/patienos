"""How the doctor speaks: loudness, pace, pauses, interruptions and tone, per turn.

`DeliveryReader` sits right after the STT service (and after Pipecat's voice
reader, if installed). Per doctor turn it measures:

* loudness: RMS of the doctor's speech in dBFS, relative to the first
  `CALIBRATION_S` seconds of their speech (so mic gain doesn't matter),
* pace: words per minute and the longest pause, from Deepgram word timestamps,
* interruptions: the doctor started speaking while the patient was speaking,
* tone: Pipecat Voice Reader's tone label + arousal, when `pipecat-ai[expressivity]`
  is installed (`voice_reader()` returns None otherwise).

The turn closes when the feelings processor calls `take()` (before the patient
LLM runs) or, without feelings, when the patient starts speaking. Each turn
becomes a `DeliveryTurn`: logged for the debrief and turned into feeling events
(`events()`) that go into the same `FeelingState.step()` as the LLM appraisal.
"""

from __future__ import annotations

import math

import numpy as np
from loguru import logger
from pydantic import BaseModel

# Calibration knobs. Mics, rooms and people differ: tune these, don't trust them.
CALIBRATION_S = 5.0  # seconds of doctor speech that define "normal" loudness
LOUD_DB = 6.0  # this many dB above normal = raised voice
QUIET_DB = -9.0  # this far below normal = hard to hear
FAST_WPM = 185  # relaxed clinical talk is ~120-160 wpm
SLOW_WPM = 80
PAUSE_S = 0.7  # a gap between words this long counts as a pause
TONE_CONF = 0.55  # Voice Reader confidence needed to act on a tone

# Delivery event -> feeling effect. Added to feelings.EVENTS; never shown to the
# appraisal LLM (it can't hear audio), only produced here.
AUDIO_EVENTS: dict[str, tuple[str, dict[str, float]]] = {
    "raised_voice": ("doctor's voice is clearly louder than their normal", {"fear": 6, "anger": 6, "trust": -6}),
    "too_quiet": ("doctor is hard to hear", {"confusion": 6}),
    "speaks_fast": ("doctor speaks fast", {"confusion": 8, "anger": 2}),
    "harsh_tone": ("doctor's voice sounds frustrated or tense", {"anger": 6, "trust": -5}),
    "warm_tone": ("doctor's voice sounds warm", {"trust": 3, "fear": -3}),
}


# What the patient says out loud about a delivery event, strongest first.
REMARKS: dict[str, str] = {
    "interrupts": "the doctor talked over you; point out you weren't finished (hurt or irritated, in character)",
    "raised_voice": "the doctor's voice got loud; react to it, e.g. ask why they're raising their voice or say it startles you",
    "harsh_tone": "the doctor sounds irritated; pick up on it, e.g. ask if you did something wrong",
    "speaks_fast": "the doctor talked too fast; ask them to slow down, you couldn't follow",
    "too_quiet": "you could barely hear the doctor; ask them to speak up",
}
REMARK_COOLDOWN = 3  # turns before the patient remarks on the same thing again


class DeliveryTurn(BaseModel):
    """What the audio says about one doctor turn. None = not measured."""

    turn: int  # k-th doctor turn, 1-based
    seconds: float = 0.0  # speech time used for loudness
    db: float | None = None  # mean RMS of the speech, dBFS
    loudness: float | None = None  # dB relative to the calibrated normal
    words: int = 0
    wpm: float | None = None
    pauses: int = 0  # gaps >= PAUSE_S between words
    longest_pause: float | None = None
    interrupted: bool = False  # started while the patient was talking
    tone: str | None = None  # positive | neutral | sad | frustrated
    tone_conf: float | None = None
    arousal: float | None = None

    def events(self) -> dict[str, float]:
        ev: dict[str, float] = {}
        if self.loudness is not None:
            if self.loudness >= LOUD_DB:
                ev["raised_voice"] = min(1.0, 0.5 + (self.loudness - LOUD_DB) / 12)
            elif self.loudness <= QUIET_DB:
                ev["too_quiet"] = 0.6
        if self.wpm is not None and self.words >= 6 and self.wpm >= FAST_WPM:
            ev["speaks_fast"] = min(1.0, 0.5 + (self.wpm - FAST_WPM) / 80)
        if self.interrupted:
            ev["interrupts"] = 0.8
        if self.tone and (self.tone_conf or 0) >= TONE_CONF:
            if self.tone == "frustrated":
                ev["harsh_tone"] = self.tone_conf
            elif self.tone == "positive":
                ev["warm_tone"] = self.tone_conf
        return {k: round(v, 2) for k, v in ev.items()}

    def note(self) -> str:
        """One line for the appraisal prompt, '' when nothing stood out."""
        bits = []
        if self.loudness is not None and self.loudness >= LOUD_DB:
            bits.append(f"raised voice (+{self.loudness:.0f} dB)")
        elif self.loudness is not None and self.loudness <= QUIET_DB:
            bits.append("very quiet")
        if self.wpm is not None and self.words >= 6:
            if self.wpm >= FAST_WPM:
                bits.append(f"fast ({self.wpm:.0f} wpm)")
            elif self.wpm <= SLOW_WPM:
                bits.append(f"slow, with pauses ({self.wpm:.0f} wpm)")
        if self.interrupted:
            bits.append("talked over the patient")
        if self.tone and (self.tone_conf or 0) >= TONE_CONF and self.tone != "neutral":
            bits.append(f"tone sounds {self.tone}")
        return ", ".join(bits)


def _words(result) -> list[tuple[float, float]]:
    """(start, end) of each word in a Deepgram result (live object or REST dict)."""
    try:
        if isinstance(result, dict):
            ws = result["results"]["channels"][0]["alternatives"][0].get("words") or []
            return [(float(w["start"]), float(w["end"])) for w in ws]
        ws = result.channel.alternatives[0].words or []
        return [(float(w.start), float(w.end)) for w in ws]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return []


class TurnMeter:
    """Pure accumulator for one session; the processor feeds it frames."""

    def __init__(self) -> None:
        self.turns: list[DeliveryTurn] = []
        self.baseline_db: float | None = None
        self._calib_sq = 0.0
        self._calib_n = 0
        self._reset()

    def _reset(self) -> None:
        self._sq = 0.0
        self._n = 0
        self._rate = 16000
        self._words: list[tuple[float, float]] = []
        self._interrupted = False
        self._tone: tuple[str, float] | None = None
        self._arousal: float | None = None

    def audio(self, pcm: bytes, sample_rate: int) -> None:
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64) / 32768.0
        if not x.size:
            return
        self._rate = sample_rate
        sq = float(np.dot(x, x))
        self._sq += sq
        self._n += x.size
        if self.baseline_db is None:
            self._calib_sq += sq
            self._calib_n += x.size
            if self._calib_n >= CALIBRATION_S * sample_rate:
                self.baseline_db = _db(self._calib_sq, self._calib_n)
                logger.info(f"delivery: normal loudness {self.baseline_db:.1f} dBFS")

    def words(self, result) -> None:
        self._words += _words(result)

    def interrupted(self) -> None:
        self._interrupted = True

    def perception(self, signals) -> None:
        for s in signals or []:
            if s.name == "tone" and s.labels:
                self._tone = (s.labels[0][0], float(s.labels[0][1]))
            elif s.name == "arousal" and s.value is not None:
                self._arousal = float(s.value)

    def take(self) -> DeliveryTurn | None:
        """Close the current turn. None when nothing was heard."""
        if not self._n and not self._words and not self._interrupted:
            return None
        t = DeliveryTurn(turn=len(self.turns) + 1, interrupted=self._interrupted,
                         seconds=round(self._n / self._rate, 1))
        if self._n:
            t.db = round(_db(self._sq, self._n), 1)
            if self.baseline_db is not None:  # None while still calibrating
                t.loudness = round(t.db - self.baseline_db, 1)
        w = sorted(set(self._words))
        t.words = len(w)
        if len(w) >= 2:
            gaps = [b[0] - a[1] for a, b in zip(w, w[1:])]
            # Gaps > 5 s are separate utterances (doctor waited), not pauses in speech.
            speaking = sum(e - s for s, e in w) + sum(g for g in gaps if 0 < g <= 5)
            t.wpm = round(60 * len(w) / speaking, 0) if speaking > 0 else None
            pauses = [g for g in gaps if PAUSE_S <= g <= 5]
            t.pauses = len(pauses)
            t.longest_pause = round(max(pauses), 1) if pauses else 0.0
        if self._tone:
            t.tone, t.tone_conf = self._tone[0], round(self._tone[1], 2)
        t.arousal = None if self._arousal is None else round(self._arousal, 2)
        self.turns.append(t)
        self._reset()
        return t


    def close(self) -> list[DeliveryTurn]:
        """End of call: close the last turn (a doctor line the patient never answered)."""
        self.take()
        return self.turns


def _db(sq: float, n: int) -> float:
    return 20 * math.log10(math.sqrt(sq / n) + 1e-9) if n else -90.0


def DeliveryReader():  # noqa: N802 - built lazily so tests don't import pipecat frames
    from pipecat.frames.frames import (
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        Frame,
        InputAudioRawFrame,
        TranscriptionFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    class _DeliveryReader(FrameProcessor):
        def __init__(self) -> None:
            super().__init__()
            self.meter = TurnMeter()
            self._user = False
            self._bot = False

        def take(self) -> DeliveryTurn | None:
            t = self.meter.take()
            if t:
                logger.info(f"delivery turn {t.turn}: {t.note() or 'nothing notable'} ({t.model_dump(exclude_none=True)})")
            return t

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            try:
                if isinstance(frame, InputAudioRawFrame):
                    if self._user:
                        self.meter.audio(frame.audio, frame.sample_rate)
                elif isinstance(frame, VADUserStartedSpeakingFrame):
                    if not self._user and self._bot:
                        self.meter.interrupted()
                    self._user = True
                elif isinstance(frame, VADUserStoppedSpeakingFrame):
                    self._user = False
                elif isinstance(frame, BotStartedSpeakingFrame):
                    if not self._bot:
                        self.take()  # without feelings nobody else closes the turn
                    self._bot = True
                elif isinstance(frame, BotStoppedSpeakingFrame):
                    self._bot = False
                elif isinstance(frame, TranscriptionFrame):
                    self.meter.words(frame.result)
                    self.meter.perception(getattr(frame, "perception", None))
            except Exception as e:  # noqa: BLE001 - measuring must never break the call
                logger.debug(f"delivery: {e}")
            await self.push_frame(frame, direction)

    return _DeliveryReader()


def voice_reader():
    """Pipecat Voice Reader (local tone model), or None when its extra isn't installed."""
    try:
        from pipecat.expressive.processors.voice_reader import PipecatVoiceReader

        return PipecatVoiceReader(variant="tiny")
    except ImportError:
        logger.info('delivery: no tone model (uv add "pipecat-ai[expressivity]" to enable)')
        return None

