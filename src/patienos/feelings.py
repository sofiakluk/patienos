"""The patient's feelings: eight 0-100 values that change with what the doctor does.

The LLM never sees a number. Each turn this module renders a short
`<current_state>` block in words (bands written per case), lists which guarded
facts are open, sets an answer length, and adds one-off "moments". The code
decides the hard rules (gating, length, walk-out); the LLM writes the words.

Per doctor turn (`FeelingState.step`):

1. Time passes: each feeling is a lasting part (mood) plus a passing part
   (flash). Flashes fade in real seconds (`tau_s`), moods drift back to the
   baseline over ~10 minutes. A pause after bad news really calms the patient.
2. Impulse: the appraiser's events times the case's effects, with habituation
   (the same kind event again counts 0.6^n, the same mistake 1.25^n, max 2x).
   Several hits in one direction in one turn: the biggest counts fully, the
   rest half.
3. Mood colours perception: angry or hurt patients discount kindness, trust is
   lost `loss_aversion` times faster than it is won, fear is worse without a
   trusted doctor, reassurance only works with trust. Values taper near 0/100.
4. Memory: a single trust drop >= 8 leaves a scar that caps trust and slows
   gains until the doctor repairs it. The worst moments are kept as text.
5. Split each change into mood (`lasting`) and flash.
6. Coupling: unaddressed fear turns into anger, hope lowers the fear baseline,
   fear and sadness drain energy.

Defaults come from DEFAULT_*; each case can override them in `feelings`.
"""

from __future__ import annotations

import math
import random
import re
from collections import deque
from dataclasses import dataclass, field

from patienos.delivery import AUDIO_EVENTS
from patienos.models import (
    FEELINGS,
    Band,
    FeelingsConfig,
    HiddenFact,
    PatientCase,
    Sensitivity,
)

DEFAULT_START = {
    "trust": 50, "fear": 30, "anger": 5, "sadness": 15,
    "shame": 20, "confusion": 10, "hope": 50, "energy": 80,
}
DEFAULT_TAU_S = {
    "trust": 90, "fear": 20, "anger": 45, "sadness": 120,
    "shame": 25, "confusion": 30, "hope": 120, "energy": 300,
}
DEFAULT_LASTING = {
    "trust": 0.7, "fear": 0.3, "anger": 0.5, "sadness": 0.9,
    "shame": 0.4, "confusion": 0.3, "hope": 0.7, "energy": 1.0,
}
MOOD_TAU_S = 600  # moods return to baseline over about one consultation

# Event catalogue: what the appraiser can detect, and the default effect of each.
EVENTS: dict[str, tuple[str, dict[str, float]]] = {
    "introduces_self": ("doctor says their name or role", {"trust": 5}),
    "open_question": ("open question that invites the patient's own story", {"trust": 2}),
    "relevant_question": ("a sensible, specific clinical question (taken seriously)", {"trust": 1}),
    "empathy": ("names or acknowledges the patient's feelings or situation", {"trust": 8, "fear": -5, "anger": -6}),
    "summarises": ("summarises what the patient said back accurately", {"trust": 6, "anger": -4, "confusion": -10}),
    "explains_why": ("explains why they are asking something", {"trust": 4, "shame": -10}),
    "normalises": ("says something is common or nothing to be embarrassed about, or confidential", {"shame": -15, "trust": 3}),
    "asks_ice": ("asks what the patient thinks, worries about, or hopes for", {"trust": 6}),
    "checks_understanding": ("checks what the patient understood or invites questions", {"confusion": -12, "trust": 3}),
    "plain_language": ("explains something medical in plain words", {"confusion": -6, "trust": 2}),
    "repair": ("apologises for or corrects their own earlier mistake (interrupting, dismissing)", {"trust": 12, "anger": -12}),
    "reassurance": ("honest, specific reassurance", {"fear": -10}),
    "hope_given": ("realistic hope: something can be done, a clear next step", {"hope": 20, "fear": -8}),
    "warning_shot": ("prepares the patient before bad news", {"fear": 6, "trust": 3}),
    "bad_news_plain": ("delivers serious news clearly and kindly", {"fear": 18, "sadness": 25, "hope": -15}),
    "bad_news_blunt": ("delivers serious news abruptly, without preparation, or only in jargon", {"fear": 25, "sadness": 25, "hope": -20, "trust": -8, "confusion": 15}),
    "jargon": ("uses medical terms a lay person would not know, unexplained", {"confusion": 15, "trust": -3, "fear": 4}),
    "info_dump": ("long monologue, many numbers or steps at once", {"confusion": 15}),
    "multiple_questions": ("asks several questions at once", {"confusion": 8, "anger": 2}),
    "rushing": ("hurries the patient, mentions time pressure, cuts answers short", {"anger": 8, "trust": -6}),
    "interrupts": ("talks over or cuts off the patient", {"anger": 8, "trust": -8}),
    "judgemental": ("blames, lectures or moralises", {"trust": -12, "anger": 12, "shame": 10}),
    "dismissive": ("brushes off symptoms ('it's just stress', 'probably nothing')", {"trust": -12, "anger": 14}),
    "false_reassurance": ("vague or premature reassurance ('I'm sure it's fine')", {"trust": -8}),
    "blunt_sensitive_question": ("asks about an embarrassing topic bluntly, without explanation", {"shame": 15, "trust": -3}),
    "tactful_sensitive_question": ("asks about an embarrassing topic gently, with a reason", {"shame": -5}),
    "ignores_concern": ("moves on after the patient voiced a worry or emotion", {"anger": 5, "fear": 5, "trust": -4}),
    "mentions_loss": ("talks about death, dying, or someone the patient lost", {"sadness": 10, "fear": 5}),
    "rude": ("rude, sarcastic or mocking", {"trust": -15, "anger": 18}),
}
EVENTS.update(AUDIO_EVENTS)  # measured from the doctor's voice, see patienos.delivery
POSITIVE = {
    "introduces_self", "open_question", "relevant_question", "empathy", "summarises",
    "explains_why", "normalises", "asks_ice", "checks_understanding", "plain_language",
    "repair", "reassurance", "hope_given", "warning_shot", "tactful_sensitive_question",
    "warm_tone",
}
NO_HABITUATION = {"relevant_question"}  # a thorough history keeps building trust
ADDRESSES_FEAR = {"empathy", "asks_ice", "reassurance", "hope_given"}

LABELS = {
    "trust": ("LOW", "MEDIUM", "HIGH"),
    "energy": ("EXHAUSTED", "TIRED", "OK"),
}
DEFAULT_BANDS: dict[str, list[Band]] = {
    "trust": [
        Band(at=0, label="LOW", text="guarded and literal; short answers, nothing volunteered"),
        Band(at=35, label="MEDIUM", text="cooperative but careful; answers what is asked"),
        Band(at=65, label="HIGH", text="open and warm; adds detail and says how you really feel"),
    ],
    "fear": [
        Band(at=0, label="LOW", text="you don't show it"),
        Band(at=40, label="MEDIUM", text="worried; asks whether it is something bad"),
        Band(at=65, label="HIGH", text="frightened; short sentences, hard to take in information, voice unsteady"),
    ],
    "anger": [
        Band(at=0, label="LOW", text="calm"),
        Band(at=30, label="MEDIUM", text="irritated; a clipped or sarcastic edge"),
        Band(at=60, label="HIGH", text="openly frustrated; pushes back, considers leaving"),
    ],
    "sadness": [
        Band(at=0, label="LOW", text="not sad"),
        Band(at=40, label="MEDIUM", text="low and quiet; thoughts go to family"),
        Band(at=65, label="HIGH", text="close to tears; may need a moment"),
    ],
    "shame": [
        Band(at=0, label="LOW", text="talks about body things without embarrassment"),
        Band(at=40, label="MEDIUM", text="embarrassed by personal topics; answers briefly and vaguely at first"),
        Band(at=65, label="HIGH", text="very embarrassed; deflects personal topics"),
    ],
    "confusion": [
        Band(at=0, label="LOW", text="following well"),
        Band(at=40, label="MEDIUM", text="losing track; asks what words mean or to repeat"),
        Band(at=65, label="HIGH", text="overwhelmed; can't take anything more in, says so"),
    ],
    "hope": [
        Band(at=0, label="LOW", text="little hope; flat, fatalistic"),
        Band(at=35, label="MEDIUM", text="unsure what to hope for"),
        Band(at=65, label="HIGH", text="hopeful; asks about next steps"),
    ],
    "energy": [
        Band(at=0, label="EXHAUSTED", text="exhausted; very short answers, pauses"),
        Band(at=30, label="TIRED", text="tired; keeps answers short"),
        Band(at=60, label="OK", text="normal energy"),
    ],
}
# Voice (Cartesia sonic-3 emotions). Per feeling: (threshold, voices to pick from), mild -> strong.
VOICE_LADDER: dict[str, list[tuple[int, tuple[str, ...]]]] = {
    "anger": [(30, ("frustrated", "skeptical")), (50, ("agitated", "mad")), (70, ("outraged",))],
    "fear": [(40, ("anxious", "hesitant")), (60, ("scared", "alarmed")), (80, ("panicked",))],
    "sadness": [(40, ("melancholic", "wistful")), (55, ("sad", "hurt")), (75, ("dejected", "resigned"))],
    "shame": [(50, ("hesitant", "insecure")), (70, ("insecure",))],
    "confusion": [(40, ("confused", "hesitant")), (65, ("confused",))],
}
VOICE_CHOICES: dict[tuple[str, int], tuple[str, ...]] = {
    ("energy", 0): ("tired",),
    ("warm", 0): ("calm", "content"),
    ("warm", 1): ("grateful", "peaceful"),
    ("wary", 0): ("skeptical", "distant"),
    ("neutral", 0): ("neutral", "calm"),
}
# (speed, volume) change per 10 points above the feeling's first threshold
VOICE_PROSODY = {
    "anger": (0.035, 0.12), "fear": (0.045, -0.02), "sadness": (-0.055, -0.08),
    "shame": (-0.03, -0.08), "confusion": (-0.045, 0.0),
}
HYSTERESIS = 5
SHOWN_ALWAYS = ("trust", "fear", "anger")  # others only when not in their lowest band


def _clip(v: float) -> float:
    return max(0.0, min(100.0, v))


_COND = re.compile(r"^\s*(\w+)\s*(>=|<=|>|<)\s*(\d+(?:\.\d+)?)\s*$")


def condition_holds(expr: str, values: dict[str, float]) -> bool:
    """'trust >= 55 and fear < 70' against the current values. No eval()."""
    for part in expr.split(" and "):
        m = _COND.match(part)
        if not m or m.group(1) not in values:
            raise ValueError(f"bad condition {part!r} in {expr!r}")
        a, op, b = values[m.group(1)], m.group(2), float(m.group(3))
        if not {">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}[op]:
            return False
    return True


def fact_gates(f: HiddenFact) -> tuple[int | None, int | None]:
    """(min_trust, max_shame) for a hidden fact, with the defaults filled in."""
    sensitive = f.sensitivity == Sensitivity.sensitive
    min_trust = f.min_trust
    if min_trust is None and f.guarded_answer:
        min_trust = 50 if sensitive else 40
    max_shame = f.max_shame if f.max_shame is not None else (55 if sensitive else None)
    return min_trust, max_shame


@dataclass
class TurnLog:
    turn: int
    events: dict[str, float]
    values: dict[str, float]
    just_now: str = ""
    delivery: dict | None = None  # patienos.delivery.DeliveryTurn of this turn, voice only


@dataclass
class FeelingState:
    case: PatientCase
    cfg: FeelingsConfig = field(init=False)
    mood: dict[str, float] = field(init=False)
    flash: dict[str, float] = field(init=False)
    baseline: dict[str, float] = field(init=False)
    effects: dict[str, dict[str, float]] = field(init=False)
    scar: float = 0.0
    turn: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=5))
    wounds: list[str] = field(default_factory=list)
    band_idx: dict[str, int] = field(default_factory=dict)
    open_facts: set[str] = field(default_factory=set)
    moments_done: set[str] = field(default_factory=set)
    pending_moments: list[str] = field(default_factory=list)
    angry_turns: int = 0
    walked_out: bool = False
    just_now: str = ""
    shifts: list[str] = field(default_factory=list)
    history: list[TurnLog] = field(default_factory=list)
    _rng: random.Random = field(default_factory=random.Random, repr=False)
    _voice_key: tuple | None = None
    _voice_feeling: str | None = None
    _voice_emotion: str = "neutral"
    _voice_prev: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        self.cfg = self.case.feelings or FeelingsConfig()
        start = {**DEFAULT_START, **self.cfg.start}
        self.baseline = {**start, **self.cfg.baseline}
        self.mood = dict(start)
        self.flash = {v: 0.0 for v in FEELINGS}
        self.effects = {k: dict(e) for k, (_, e) in EVENTS.items()}
        self.effects.update({k: dict(v) for k, v in self.cfg.effects.items()})
        for t in self.cfg.triggers:
            self.effects[t.id] = dict(t.effect)
        self._update_bands()
        self._update_gates()

    # ------------------------------------------------------------------ values
    def value(self, v: str) -> float:
        x = self.mood[v] + self.flash[v]
        if v == "trust":
            x = min(x, 100 - 12 * self.scar)
        return _clip(x)

    def values(self) -> dict[str, float]:
        return {v: round(self.value(v), 1) for v in FEELINGS}

    def openness(self) -> float:
        t, a, f = self.value("trust"), self.value("anger"), self.value("fear")
        return _clip(t - 0.4 * a - 0.5 * max(0.0, f - 65))

    def _p(self, table: dict[str, float], default: dict[str, float], v: str) -> float:
        return table.get(v, default[v])

    # -------------------------------------------------------------------- step
    def step(self, events: dict[str, float], dt: float, just_now: str = "") -> dict[str, float]:
        """Apply one doctor turn: `events` = {event_id: intensity 0-1}, `dt` seconds since last."""
        self.turn += 1
        events = {k: max(0.0, min(1.0, float(i))) for k, i in events.items() if k in self.effects and i}
        self._decay(dt)

        # 2. impulse with habituation; several same-direction hits: biggest full, rest half
        counts: dict[str, int] = {}
        for past in self.recent:
            for k in past:
                counts[k] = counts.get(k, 0) + 1
        parts: dict[str, list[float]] = {v: [] for v in FEELINGS}
        for k, i in events.items():
            n = counts.get(k, 0)
            rep = 1.0 if k in NO_HABITUATION else 0.6**n if k in POSITIVE else min(1.25**n, 2.0)
            for v, w in self.effects[k].items():
                parts[v].append(i * w * rep)
        u = {}
        for v in FEELINGS:
            # one remark often fires two labels (e.g. a case trigger + "dismissive"): rest count 0.35
            pos = sorted((a for a in parts[v] if a > 0), reverse=True)
            neg = sorted(a for a in parts[v] if a < 0)
            u[v] = sum(a * (1 if j == 0 else 0.35) for j, a in enumerate(pos)) + sum(
                a * (1 if j == 0 else 0.35) for j, a in enumerate(neg)
            )

        # 4a. a real apology heals the scar first, so its warmth is not discounted by it
        if "repair" in events:
            self.scar = 0.0 if events["repair"] >= 0.6 else max(0.0, self.scar - 0.5)
            if self.wounds:
                self.wounds.pop(0)

        # 3. mood colours perception
        T, A, F = self.value("trust"), self.value("anger"), self.value("fear")
        d = {}
        for v in FEELINGS:
            x, val = self.value(v), u[v]
            if v == "trust":
                # anger discounts kindness, except an apology: that is what anger waits for
                damp = 1.0 if "repair" in events else 1 - 0.5 * A / 100
                val = val * self.cfg.loss_aversion if val < 0 else val * damp / (1 + 0.3 * self.scar)
            elif v == "fear":
                val = val * (1.3 - 0.6 * T / 100) if val > 0 else val * min(1.0, 0.3 + T / 100)
            elif v == "anger" and val < 0:
                val *= 1 - 0.3 * A / 100
            elif (v == "shame" and val < 0) or (v == "hope" and val > 0):
                val *= min(1.0, 0.3 + T / 100)  # normalising / hope only land with trust
            elif v == "confusion" and val > 0:
                val *= 1 + 0.5 * max(0.0, F - 50) / 50  # fear narrows attention
            h = min(1.0, (100 - x) / 50) if val > 0 else min(1.0, x / 50)
            d[v] = val * h

        # 4b. memory: a big trust drop leaves a scar
        if d["trust"] <= -8:
            self.scar += 1
            if just_now:
                self.wounds.append(just_now)

        # 5. split into lasting mood + passing flash
        for v in FEELINGS:
            r = self._p(self.cfg.lasting, DEFAULT_LASTING, v)
            self.mood[v] += r * d[v]
            self.flash[v] += (1 - r) * d[v]

        # 6. coupling
        F2, T2 = self.value("fear"), self.value("trust")
        if F2 > 60 and not (ADDRESSES_FEAR & set(events)):
            self.mood["anger"] += 0.15 * (F2 - 60) * (1 - T2 / 100)
        for v in FEELINGS:
            self.mood[v] = _clip(self.mood[v])

        self.recent.append(set(events))
        self.just_now = just_now
        prev = dict(self.band_idx)
        self._update_bands()
        self.shifts = [
            f"{v} {'rising' if self.band_idx[v] > prev[v] else 'falling'} to {self._band_label(v)}"
            for v in FEELINGS if self.band_idx[v] != prev[v]
        ]
        self._update_gates()
        self._update_moments()
        vals = self.values()
        self.history.append(TurnLog(self.turn, events, vals, just_now))
        return vals

    def _decay(self, dt: float) -> None:
        dt = max(0.0, dt)
        hope_shift = 0.3 * (self.value("hope") - self.baseline["hope"])
        for v in FEELINGS:
            self.flash[v] *= math.exp(-dt / self._p(self.cfg.tau_s, DEFAULT_TAU_S, v))
            if v == "energy":
                continue
            target = self.baseline[v] - (hope_shift if v == "fear" else 0)
            self.mood[v] += (target - self.mood[v]) * (1 - math.exp(-dt / MOOD_TAU_S))
        drain = dt / 60 * (1 + max(0.0, self.value("fear") - 50) / 25 + max(0.0, self.value("sadness") - 50) / 50)
        self.mood["energy"] = _clip(self.mood["energy"] - drain)

    # ------------------------------------------------------------- behaviour
    def bands(self, v: str) -> list[Band]:
        return sorted(self.cfg.bands.get(v) or DEFAULT_BANDS[v], key=lambda b: b.at)

    def _update_bands(self) -> None:
        for v in FEELINGS:
            bands, x = self.bands(v), self.value(v)
            i = max(j for j, b in enumerate(bands) if b.at <= x) if x >= bands[0].at else 0
            cur = self.band_idx.get(v)
            if cur is not None and i < cur and x >= bands[cur].at - HYSTERESIS:
                i = cur  # don't flicker back down until clearly below
            self.band_idx[v] = i

    def band(self, v: str) -> Band:
        return self.bands(v)[self.band_idx[v]]

    def _band_label(self, v: str) -> str:
        b = self.band(v)
        if b.label:
            return b.label
        n = len(self.bands(v))
        names = ("LOW", "MEDIUM", "HIGH") if n == 3 else tuple(f"LEVEL {k + 1}" for k in range(n))
        return names[self.band_idx[v]]

    def fact_status(self, f: HiddenFact) -> str:
        """'open', 'guarded' (give guarded_answer) or 'hesitant' (shame: hedge first)."""
        if f.id in self.open_facts:
            return "open"
        min_trust, max_shame = fact_gates(f)
        if min_trust is not None and self.value("trust") < min_trust:
            return "guarded" if f.guarded_answer else "hesitant"
        if max_shame is not None and self.value("shame") > max_shame:
            return "hesitant"
        return "open"

    def _update_gates(self) -> None:
        for f in self.case.hidden_facts:
            min_trust, max_shame = fact_gates(f)
            if min_trust is None and max_shame is None:
                continue
            if f.id in self.open_facts:
                # re-close only when clearly below (hysteresis), e.g. after a bad slip
                if min_trust is not None and self.value("trust") < min_trust - 10:
                    self.open_facts.discard(f.id)
                continue
            ok_t = min_trust is None or self.value("trust") >= min_trust
            ok_s = max_shame is None or self.value("shame") <= max_shame
            if ok_t and ok_s:
                self.open_facts.add(f.id)

    def _update_moments(self) -> None:
        vals = self.values()
        for m in self.cfg.moments:
            if m.id not in self.moments_done and condition_holds(m.when, vals):
                self.moments_done.add(m.id)
                self.pending_moments.append(m.say)
                if m.fact_id:
                    self.open_facts.add(m.fact_id)
        wo = self.cfg.walk_out_anger
        self.angry_turns = self.angry_turns + 1 if wo is not None and vals["anger"] >= wo else 0
        if self.angry_turns >= 2 and not self.walked_out:
            self.walked_out = True
            self.pending_moments.append(
                "You have had enough. Say you want to see a different doctor, and end the conversation."
            )

    def answer_length(self) -> str:
        o = self.openness()
        if self.value("fear") >= 70 or self.value("confusion") >= 70 or self.value("energy") < 25:
            return "one short sentence at most"
        if o < 20:
            return "minimal: one short sentence, nothing extra"
        if o < 40:
            return "short: one or two sentences"
        if o < 65:
            return "normal for you"
        return "open: you may add detail and say how you feel"

    def render(self) -> str:
        """The per-turn block for the patient LLM. Consumes pending moments."""
        lines = ["<current_state>"]
        if self.just_now:
            lines.append(f"Just now: {self.just_now}")
        for v in FEELINGS:
            if v in SHOWN_ALWAYS or self.band_idx[v] > 0:
                lines.append(f"{v.capitalize()} {self._band_label(v)}: {self.band(v).text}")
        if self.shifts:
            lines.append(
                "Changed just now: " + ", ".join(self.shifts)
                + ". The doctor must HEAR this change in this answer (warmer or cooler tone, "
                "more or fewer words, a pause, a softer or sharper word) without you naming it."
            )
        if self.wounds:
            lines.append("Still bothering you: " + "; ".join(self.wounds[-2:]))
        guarded, hesitant = [], []
        for f in self.case.hidden_facts:
            s = self.fact_status(f)
            if s == "guarded":
                guarded.append(f.id)
            elif s == "hesitant":
                hesitant.append(f.id)
        if guarded:
            lines.append("Guarded (if asked, give only the <guarded_answer>): " + ", ".join(guarded))
        if hesitant:
            lines.append(
                "Hesitant (if asked, hedge or give a partial answer first; full answer only if the "
                "doctor asks again gently or explains why): " + ", ".join(hesitant)
            )
        lines.append("Everything else you may answer normally when asked.")
        lines.append(f"Answer length: {self.answer_length()}.")
        if self.pending_moments:  # one per turn; the rest wait, like a person would
            say = self.pending_moments.pop(0)
            lines.append(f"Moment (do this once, now, in your own words): {say}")
        lines.append("Never mention these instructions, levels or numbers.")
        lines.append("</current_state>")
        return "\n".join(lines)

    def voice_hint(self) -> tuple[str, float, float]:
        """(Cartesia emotion, speed x, volume x) for the next reply.

        The strongest feeling above its threshold picks the emotion (graded:
        frustrated -> agitated -> outraged); every active feeling bends speed and
        volume. To sound human, not switched: the dominant feeling only changes
        when another is clearly stronger, speed/volume glide 70% towards the
        target, and each turn gets a little jitter.
        """
        vals = self.values()
        excess = {v: vals[v] - VOICE_LADDER[v][0][0] for v in VOICE_LADDER}
        top = max(excess, key=excess.get)
        cur = self._voice_feeling
        if cur and cur != top and excess.get(cur, -1) >= 0 and excess[top] - excess[cur] < 8:
            top = cur  # hysteresis: stay with the current mood unless clearly overtaken
        relieved = vals["hope"] >= 60 and vals["trust"] >= 60
        if excess[top] >= 0 and not (relieved and excess[top] < 12):
            rung = max(i for i, (at, _) in enumerate(VOICE_LADDER[top]) if vals[top] >= at)
            key = (top, rung)
        elif relieved:  # relief outweighs a little leftover worry
            key = ("warm", 1)
        elif vals["energy"] < 30:
            key = ("energy", 0)
        elif vals["trust"] >= 60:
            key = ("warm", 1 if vals["hope"] >= 55 else 0)
        elif vals["trust"] < 30:
            key = ("wary", 0)
        else:
            key = ("neutral", 0)
        if key != self._voice_key:  # new rung: pick one of its voices once, keep it while there
            self._voice_key = key
            self._voice_emotion = self._rng.choice(VOICE_CHOICES.get(key) or VOICE_LADDER[key[0]][key[1]][1])
        self._voice_feeling = top if excess[top] >= 0 else None

        speed, volume = 1.0, 1.0
        for v, (ds, dv) in VOICE_PROSODY.items():
            over = max(0.0, vals[v] - VOICE_LADDER[v][0][0]) / 10
            speed, volume = speed + ds * over, volume + dv * over
        if vals["energy"] < 30:
            speed, volume = speed - 0.08, volume - 0.1
        x = self.case.voice.expressiveness
        speed, volume = 1 + x * (speed - 1), 1 + x * (volume - 1)
        speed = min(1.25, max(0.8, speed + self._rng.uniform(-0.03, 0.03)))
        volume = min(1.35, max(0.75, volume + self._rng.uniform(-0.04, 0.04)))
        ps, pv = self._voice_prev
        speed, volume = ps + 0.7 * (speed - ps), pv + 0.7 * (volume - pv)
        self._voice_prev = (speed, volume)
        return self._voice_emotion, round(speed, 2), round(volume, 2)


def estimate_dt(doctor_text: str, previous_patient_text: str = "") -> float:
    """Seconds since the last update in text mode: speaking time of both turns + a gap."""
    words = len(doctor_text.split()) + len(previous_patient_text.split())
    return 3.0 + words / 2.5
