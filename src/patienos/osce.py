"""OSCE-style mark sheet for the debrief: 100 points, like a history-taking station.

Real OSCE history stations are marked on a checklist of domains (introduction,
presenting complaint, background history, the patient's ideas, concerns and
expectations, communication, closing, clinical reasoning) plus a simulated
patient's rating and the examiner's global rating. Where the marks come from:

* History items: the hidden facts the live fact checker found, weighted by the
  case's importance (critical 3, relevant 2, background 1). A fact the patient
  told unprompted earns half: the student didn't elicit it.
* Consultation skills (introduction, ICE, empathy, questioning, listening,
  clarity, closing): the OSCE examiner (patienos.examiner), which marks the
  transcript 0/1/2 per item while the student types the diagnosis. Without it
  (turned off, failed, an old report) they are estimated from the appraiser's
  per-turn events, and the items events can't show are "not assessed".
* Voice and conduct: measured from the audio (pace, loudness, tone) plus the
  safeguarding flags.
* Diagnosis: the graded suspected diagnosis (patienos.diagnosis); none given = 0.
* Investigations: the case's key tests that were ordered.
* Patient's rating: the simulated patient's trust at the end.

Built when the debrief page is rendered, in milliseconds (the slow part, the
examiner, already ran). While the examiner is still marking (`status="pending"`)
its items are pending and there is no total yet. A criterion that can't be
measured is left out and the total scaled to the assessed points, so it stays
out of 100.

shortcut: the grade bands are fixed; real OSCEs set each station's pass mark from
the cohort (borderline regression).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from pydantic import BaseModel

from patienos.debrief import DebriefReport, FactResult
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB
from patienos.diagnosis import DiagnosisGrade
from patienos.facts import CATEGORY_LABELS
from patienos.models import Importance

_WEIGHT = {Importance.critical: 3, Importance.relevant: 2, Importance.background: 1}
_EDGE = 3  # "at the start" / "at the end" = within the first / last three doctor turns
_FULL_LENGTH = 6  # doctor turns needed to earn "nothing went wrong" marks in full

GRADES = ((80, "Excellent"), (70, "Good"), (60, "Pass"), (50, "Borderline"), (0, "Fail"))
RATINGS = {1: "Clear fail", 2: "Borderline", 3: "Pass", 4: "Good", 5: "Excellent"}


class Criterion(BaseModel):
    label: str
    points: float
    max_points: float
    detail: str  # the evidence, e.g. "turn 3" or "2 of 3 critical"
    assessed: bool = True
    pending: bool = False  # the examiner is still marking it
    turns: list[int] = []  # transcript turns that show it (examiner items)


class Section(BaseModel):
    key: str
    label: str
    max_points: float
    criteria: list[Criterion]

    @property
    def pending(self) -> bool:
        return any(c.pending for c in self.criteria)

    @property
    def assessed_max(self) -> float:
        return sum(c.max_points for c in self.criteria if c.assessed)

    @property
    def points(self) -> float:
        return sum(c.points for c in self.criteria if c.assessed and not c.pending)

    @property
    def percent(self) -> float | None:
        if self.pending or not self.assessed_max:
            return None
        return 100 * self.points / self.assessed_max


class OsceScore(BaseModel):
    sections: list[Section]
    total: int | None  # out of 100, scaled to the assessed criteria; None while pending
    grade: str | None  # from fixed bands (GRADES); None while pending
    pending: bool = False
    examined: bool = False  # the skills items come from the examiner, not the estimate


def fmt(x: float) -> str:
    """Points for display: one decimal at most, no trailing .0."""
    return f"{round(x, 1):g}"


def _turns(numbers: Iterable[int]) -> str:
    n = sorted(set(numbers))
    return "" if not n else ("turn " if len(n) == 1 else "turns ") + ", ".join(map(str, n))


def _not_assessed(label: str, points: float, why: str) -> Criterion:
    return Criterion(label=label, points=0, max_points=points, detail=why, assessed=False)


# --------------------------------------------------------------------------- facts


def _fact_credit(r: FactResult) -> float:
    if not r.uncovered:
        return 0.0
    return 0.5 if not r.student_quote else 1.0  # told unprompted: half


def _fact_criteria(groups: list[tuple[str, list[FactResult]]], section_max: float) -> list[Criterion]:
    """One criterion per group; the section's points split by importance weight."""
    weight = sum(_WEIGHT[r.importance] for _, g in groups for r in g)
    out = []
    for label, group in groups:
        w = sum(_WEIGHT[r.importance] for r in group)
        earned = sum(_WEIGHT[r.importance] * _fact_credit(r) for r in group)
        found = sum(r.uncovered and bool(r.student_quote) for r in group)
        told = sum(r.uncovered and not r.student_quote for r in group)
        crit = [r for r in group if r.importance == Importance.critical]
        bits = [f"{found} of {len(group)} found"]
        if told:
            bits.append(f"{told} told unprompted")
        if crit:
            bits.append(f"{sum(r.uncovered for r in crit)} of {len(crit)} critical")
        out.append(Criterion(
            label=label,
            points=section_max * earned / weight if weight else 0.0,
            max_points=section_max * w / weight if weight else 0.0,
            detail=", ".join(bits),
        ))  # fmt: skip
    return out


# --------------------------------------------------------------------------- estimates from events


class _Events:
    """The appraiser's events per doctor turn, in order, with transcript turn numbers."""

    def __init__(self, report: DebriefReport):
        points = [p for p in report.feelings if p.turn > 0]
        self.known = bool(points) and all(p.events is not None for p in points)
        self.turns = [(p.turn, p.events or {}) for p in points]

    def where(self, events: tuple[str, ...], window: str = "all") -> list[int]:
        turns = {"start": self.turns[:_EDGE], "end": self.turns[-_EDGE:]}.get(window, self.turns)
        return [t for t, ev in turns if any(e in ev for e in events)]

    @property
    def length(self) -> float:
        """How much of a "nothing went wrong" mark a consultation this long can earn."""
        return min(1.0, len(self.turns) / _FULL_LENGTH)


def _at(events: tuple[str, ...], window: str, late: float, missing: str):
    """Estimate: full marks if it happened at the start/end, `late` (a share) elsewhere."""

    def estimate(ev: _Events, full: float) -> tuple[float, str]:
        if hits := ev.where(events, window):
            return full, _turns(hits)
        if other := ev.where(events):
            return full * late, f"{_turns(other)}, not at the {window}"
        return 0.0, missing

    return estimate


def _without(events: tuple[str, ...]):
    """Estimate: full marks minus one per turn with a slip, less for a short consultation."""

    def estimate(ev: _Events, full: float) -> tuple[float, str]:
        slips = ev.where(events)
        detail = f"slips in {_turns(slips)}" if slips else "no slips noticed"
        if ev.length < 1:
            detail += f"; short consultation ({len(ev.turns)} turns)"
        return max(0.0, full - len(slips)) * ev.length, detail

    return estimate


def _empathy(ev: _Events, full: float) -> tuple[float, str]:
    good = ev.where(("empathy", "normalises", "repair"))
    bad = ev.where(("rude", "judgemental", "dismissive", "false_reassurance", "ignores_concern"))
    share = 1.0 if len(good) >= 2 else 0.5 if good else 0.0
    detail = _turns(good) or "no empathic response noticed"
    if bad:
        detail += f"; dismissive or harsh in {_turns(bad)}"
    return max(0.0, full * share - len(bad)), detail


def _ice(ev: _Events, full: float) -> tuple[float, str]:
    asked = ev.where(("asks_ice",))
    return (full, _turns(asked)) if asked else (0.0, "never asked")


# The examiner's items (patienos.examiner.CRITERIA): section, label, points, estimate
# from the per-turn events when there is no exam (None = can't be estimated).
EXAMINED: dict[str, tuple[str, str, float, Callable | None]] = {
    "introduces_self": ("intro", "Introduces themselves (name, role)", 2,
                        _at(("introduces_self",), "start", 0.5, "didn't give your name or role")),
    "confirms_identity": ("intro", "Confirms the patient's identity", 1, None),
    "consent": ("intro", "Explains the purpose, asks for consent", 1, None),
    "open_question": ("intro", "Opens with an open question", 1,
                      _at(("open_question",), "start", 0.5, "no open question")),
    "explores_ice": ("ice", "Explores ideas, concerns and expectations", 4, _ice),
    "empathy": ("communication", "Empathy and rapport", 4, _empathy),
    "questioning": ("communication", "Questioning technique", 3,
                    _without(("multiple_questions", "blunt_sensitive_question"))),
    "listening": ("communication", "Active listening", 3,
                  _without(("interrupts", "ignores_concern", "rushing"))),
    "clarity": ("communication", "Clear language and signposting", 3,
                _without(("jargon", "info_dump", "bad_news_blunt"))),
    "summarises": ("closing", "Summarises back to the patient", 2,
                   _at(("summarises",), "end", 0.5, "no summary")),
    "checks_understanding": ("closing", "Checks understanding, asks for anything else", 2,
                             _at(("checks_understanding",), "end", 0.5, "never checked")),
    "closes": ("closing", "Explains next steps and closes", 1, None),
}  # fmt: skip


def _examined(report: DebriefReport, ev: _Events, item: str) -> Criterion:
    _, label, full, estimate = EXAMINED[item]
    if report.status == "pending" and report.exam is None:
        return Criterion(label=label, points=0, max_points=full, detail="the examiner is marking",
                         pending=True)
    mark = report.exam.marks.get(item) if report.exam else None
    if mark is not None:
        detail = mark.note or ("done well" if mark.score == 2 else "partly" if mark.score else "not done")
        if mark.turns:
            detail = f"{detail} ({_turns(mark.turns)})"
        return Criterion(label=label, points=full * mark.score / 2, max_points=full, detail=detail,
                         turns=mark.turns)
    if estimate is None or not ev.known:
        return _not_assessed(label, full, "not measured without the examiner")
    points, detail = estimate(ev, full)
    return Criterion(label=label, points=points, max_points=full, detail=f"estimated: {detail}")


def _conduct(report: DebriefReport) -> Criterion:
    """Voice and conduct, measured: pace, loudness and tone per turn, safeguarding flags."""
    doctor = [t.index for t in report.transcript if t.speaker == "Doctor"]
    off, where = 0.0, []
    for turn, d in zip(doctor, report.delivery):  # k-th measured turn = k-th doctor message
        fast = d.wpm is not None and d.words >= 6 and d.wpm >= FAST_WPM
        loud = d.loudness is not None and (d.loudness >= LOUD_DB or d.loudness <= QUIET_DB)
        if fast or loud or d.tone == "frustrated":
            off += 0.5
            where.append(turn)
    flagged = [doctor[f["turn"] - 1] for f in report.flags
               if isinstance(f.get("turn"), int) and 0 < f["turn"] <= len(doctor)]  # fmt: skip
    off += len(flagged)
    length = min(1.0, len(doctor) / _FULL_LENGTH)
    bits = []
    if where:
        bits.append(f"pace, volume or tone off in {_turns(where)}")
    if flagged:
        bits.append(f"safeguarding flag in {_turns(flagged)}")
    if not bits:
        bits.append("no problems measured" if report.delivery else "no safeguarding flags")
    if length < 1:
        bits.append(f"short consultation ({len(doctor)} turns)")
    return Criterion(label="Voice and professional conduct", points=max(0.0, 2 - off) * length,
                     max_points=2, detail="; ".join(bits))


# --------------------------------------------------------------------------- the sheet


def osce_score(report: DebriefReport, diagnosis: DiagnosisGrade | None = None) -> OsceScore:
    ev = _Events(report)
    facts = report.facts

    def examined(section: str) -> list[Criterion]:
        return [_examined(report, ev, item) for item, (s, *_) in EXAMINED.items() if s == section]

    def by_category(*cats: str) -> list[tuple[str, list[FactResult]]]:
        return [(CATEGORY_LABELS.get(c, c), g) for c in cats if (g := [r for r in facts if r.category == c])]

    symptoms = [r for r in facts if r.category == "symptom"]
    hpc_groups = [(f"{imp.value.capitalize()} symptom details", g) for imp in Importance
                  if (g := [r for r in symptoms if r.importance == imp])]  # fmt: skip
    ice_facts = [("The patient's ICE uncovered", g) for _, g in by_category("ice")]

    dx = (
        Criterion(label="Suspected diagnosis", points=diagnosis.closeness / 10, max_points=10,
                  detail=f"{diagnosis.closeness}/100 close: {diagnosis.text}")
        if diagnosis else
        Criterion(label="Suspected diagnosis", points=0, max_points=10, detail="no diagnosis given")
    )  # fmt: skip
    keys = report.key_tests
    ordered = sum(k.turn is not None for k in keys)
    tests = (
        Criterion(label="Orders the key tests", points=5 * ordered / len(keys), max_points=5,
                  detail=f"{ordered} of {len(keys)} ordered")
        if keys else _not_assessed("Orders the key tests", 5, "no key tests in this case")
    )  # fmt: skip
    trust = report.feelings[-1].values.get("trust") if report.feelings else None
    rating = (
        Criterion(label="Simulated patient's trust at the end", points=5 * trust / 100,
                  max_points=5, detail=f"trust {trust:.0f}/100")
        if trust is not None else
        _not_assessed("Simulated patient's trust at the end", 5, "no feelings model for this case")
    )  # fmt: skip

    sections = [
        Section(key="intro", label="Introduction", max_points=5, criteria=examined("intro")),
        Section(key="hpc", label="Presenting complaint", max_points=25,
                criteria=_fact_criteria(hpc_groups, 25)),
        Section(key="background", label="Background history", max_points=20,
                criteria=_fact_criteria(by_category("history", "medication", "allergy", "family",
                                                    "social", "other"), 20)),
        Section(key="ice", label="Patient's perspective (ICE)", max_points=10,
                criteria=[*examined("ice"), *_fact_criteria(ice_facts, 6)]),
        Section(key="communication", label="Communication", max_points=15,
                criteria=[*examined("communication"), _conduct(report)]),
        Section(key="closing", label="Closing", max_points=5, criteria=examined("closing")),
        Section(key="reasoning", label="Diagnosis and tests", max_points=15, criteria=[dx, tests]),
        Section(key="patient", label="Patient's rating", max_points=5, criteria=[rating]),
    ]  # fmt: skip

    if any(s.pending for s in sections):
        return OsceScore(sections=sections, total=None, grade=None, pending=True)
    assessed = sum(s.assessed_max for s in sections)
    total = round(100 * sum(s.points for s in sections) / assessed) if assessed else 0
    grade = next(label for floor, label in GRADES if total >= floor)
    return OsceScore(sections=sections, total=total, grade=grade, examined=report.exam is not None)
