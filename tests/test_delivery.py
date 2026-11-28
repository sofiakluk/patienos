import numpy as np

from patienos.debrief import FeelingPoint, Tally, overall_score, ring_scores
from patienos.delivery import FAST_WPM, TurnMeter


def _tone(level: float, seconds: int = 1) -> bytes:
    return np.full(16000 * seconds, level * 32768).astype(np.int16).tobytes()


def _words(n: int, step: float = 0.25) -> dict:
    ws = [{"start": i * step, "end": i * step + 0.2} for i in range(n)]
    return {"results": {"channels": [{"alternatives": [{"words": ws}]}]}}


def test_loud_fast_interrupting_turn_becomes_events():
    m = TurnMeter()
    m.audio(_tone(0.05, 5), 16000)  # 5 s calibration
    assert m.take().loudness is not None
    m.audio(_tone(0.2), 16000)  # 4x amplitude = +12 dB
    m.words(_words(12))
    m.interrupted()
    t = m.take()
    assert 11 < t.loudness < 13
    assert t.wpm > FAST_WPM
    assert {"raised_voice", "speaks_fast", "interrupts"} <= set(t.events())
    assert "raised voice" in t.note()
    assert m.take() is None  # nothing heard since


def test_calm_turn_has_no_events():
    m = TurnMeter()
    m.audio(_tone(0.05, 5), 16000)
    m.take()
    m.audio(_tone(0.05), 16000)
    m.words(_words(10, step=0.4))  # ~150 wpm with short gaps
    t = m.take()
    assert t.events() == {} and t.note() == ""


def test_ring_scores_skip_unmeasured_slices():
    segs = ring_scores(Tally(uncovered=3, total=4), [FeelingPoint(turn=1, values={"trust": 60})], [])
    by = {s.key: s.score for s in segs}
    assert by["content"] == 75 and by["empathy"] == 60
    assert by["loudness"] is None and by["tone"] is None
    assert overall_score(segs) == 67.5


def test_patient_remarks_on_loud_voice_once_per_cooldown():
    import asyncio
    from unittest.mock import AsyncMock

    from patienos.appraisal import PatientMind
    from patienos.config import get_settings
    from patienos.delivery import DeliveryTurn
    from patienos.models import load_case

    settings = get_settings()
    mind = PatientMind(settings, load_case(settings.cases_dir / "walter_pancreatic_bad_news.json"))
    mind.appraise = AsyncMock(return_value=({}, ""))
    loud = DeliveryTurn(turn=1, loudness=10.0)
    msgs = [{"role": "user", "content": "WHAT BRINGS YOU IN?"}]
    block = asyncio.run(mind.on_doctor_turn(msgs, dt=5, delivery=loud))
    assert "raising their voice" in block
    block = asyncio.run(mind.on_doctor_turn(msgs, dt=5, delivery=loud))
    assert "raising their voice" not in block  # cooldown
