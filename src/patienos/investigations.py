"""Tests the doctor orders during a consultation (bloods, ECG, X-ray, ...).

The catalogue (`data/investigations.json`) lists what can be ordered. It is the
same for every case, so seeing it gives nothing away. A case gives its own
results in `instructor_only.investigations`; a catalogue test the case doesn't
list comes back with the catalogue's normal result, so ordering everything is
possible but not informative. Vital signs and the physical examination come
from the case's `vitals` and `exam_findings` unless the case lists them.

Results go to the doctor's screen only. The patient model just hears that a
test was ordered (see `patient_note`), never the result, and nothing here ever
enters the patient's system prompt.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from patienos.models import Investigation, PatientCase

Kind = Literal["bedside", "lab", "ecg", "imaging", "procedure"]


class CatalogueTest(BaseModel):
    id: str
    name: str
    kind: Kind
    aliases: list[str] = []
    normal: str


class ShownImage(BaseModel):
    url: str  # served by the voice server at /media
    caption: str | None = None
    source: str


class OrderedTest(BaseModel):
    """One test the doctor ordered, as stored with the conversation and shown to them."""

    id: str
    name: str
    kind: Kind
    turn: int  # doctor turns before the order (0 = before saying anything)
    result: str
    key: bool = False  # a test the case expects; shown green on screen and in the debrief
    images: list[ShownImage] = []
    ordered_at: str

    def for_doctor(self) -> dict:
        """What the doctor's screen gets, including whether it was a key test (green).

        Only tests the doctor has ordered: key tests not ordered yet are never sent.
        """
        return self.model_dump()


@lru_cache
def load_catalogue(path: Path) -> tuple[CatalogueTest, ...]:
    import json

    data = json.loads(path.read_text("utf-8"))
    return tuple(CatalogueTest.model_validate(t) for t in data["tests"])


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def find_test(catalogue: tuple[CatalogueTest, ...], query: str) -> CatalogueTest | None:
    """The test an id, name or alias names (any case or punctuation), else None."""
    q = _norm(query)
    if not q:
        return None
    for t in catalogue:
        if q in {_norm(t.id), _norm(t.name), *(_norm(a) for a in t.aliases)}:
            return t
    return None


def _case_result(case: PatientCase, test_id: str) -> Investigation | None:
    return next((i for i in case.instructor_only.investigations if i.id == test_id), None)


def _default_result(case: PatientCase, test: CatalogueTest) -> str:
    io = case.instructor_only
    if test.id == "obs" and io.vitals:
        return "; ".join(f"{k.replace('_', ' ').capitalize()}: {v}" for k, v in io.vitals.items())
    if test.id == "exam" and io.exam_findings:
        return " ".join(f if f.endswith(".") else f + "." for f in io.exam_findings)
    return test.normal


def order(
    case: PatientCase, catalogue: tuple[CatalogueTest, ...], query: str, turn: int
) -> OrderedTest | None:
    """Resolve an order to its result. None when no catalogue test matches `query`."""
    test = find_test(catalogue, query)
    if test is None:
        return None
    own = _case_result(case, test.id)
    return OrderedTest(
        id=test.id,
        name=test.name,
        kind=test.kind,
        turn=turn,
        result=own.result if own and own.result else _default_result(case, test),
        key=bool(own and own.key),
        images=[
            ShownImage(url=f"/media/{img.file}", caption=img.caption, source=img.source)
            for img in (own.images if own else [])
        ],
        ordered_at=datetime.now(UTC).isoformat(),
    )


def key_tests(case: PatientCase, catalogue: tuple[CatalogueTest, ...]) -> list[tuple[str, str]]:
    """(id, name) of the tests this case expects the student to order."""
    names = {t.id: t.name for t in catalogue}
    return [(i.id, names.get(i.id, i.id)) for i in case.instructor_only.investigations if i.key]


def patient_note(test_name: str) -> str:
    """Stage direction for the patient model: a test was ordered, not its result."""
    return (
        f"(Not spoken, for you only: the doctor has just ordered a test: {test_name}. "
        "You do not know the result and never make one up. If it comes up, react as you "
        "naturally would, for example ask what it is for or when you will hear back.)"
    )
