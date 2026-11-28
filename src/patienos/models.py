"""Schemas for the two simulator inputs: a patient case and a personality.

A case says WHAT is true about the patient. A personality says HOW the patient
talks. The two are independent JSON files, so any case can be combined with any
personality at session start.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    # Typos in hand-written JSON should fail loudly, not be silently ignored.
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# Patient case
# --------------------------------------------------------------------------- #


class Sensitivity(StrEnum):
    """How personal a fact feels to the patient. Personalities can react to it."""

    normal = "normal"
    sensitive = "sensitive"


class Recall(StrEnum):
    """How a fact survives a poor memory (persona axis "recall").

    `core` is remembered at every recall level. `detail` is the kind of thing a
    patient with low recall can't produce on demand: medicine names and doses,
    what an allergy was to, which relative had what.
    """

    core = "core"
    detail = "detail"


class Importance(StrEnum):
    """Teaching relevance of a fact. Instructor-facing only; never shown to the LLM."""

    critical = "critical"
    relevant = "relevant"
    background = "background"


class PatientIdentity(_Strict):
    name: str
    age: int = Field(ge=0, le=120)
    sex: Literal["male", "female", "other"]
    occupation: str | None = None
    living_situation: str | None = None
    health_literacy: str = Field(
        description="How the patient talks about health, e.g. which medical words they know."
    )


class KnownSymptom(_Strict):
    """A symptom the patient came in with and talks about freely."""

    id: str
    description: str
    details: str | None = None


class PresentingComplaint(_Strict):
    chief_complaint: str
    opening_statement: str = Field(
        description="Roughly what the patient says when asked what brings them in."
    )
    known_symptoms: list[KnownSymptom] = Field(min_length=1)


class HiddenFact(_Strict):
    """Something the patient knows but only says when the doctor asks about it."""

    id: str
    category: Literal[
        "symptom", "history", "medication", "allergy", "family", "social", "ice", "other"
    ]
    fact: str
    reveal_when: str = Field(description="Which kinds of doctor questions unlock this fact.")
    sensitivity: Sensitivity = Sensitivity.normal
    recall: Recall = Recall.core
    vague: str | None = Field(
        default=None,
        description="For recall='detail': all a patient with low recall can say without help.",
    )
    importance: Importance = Importance.relevant  # instructor-only

    @model_validator(mode="after")
    def _vague_only_for_details(self) -> HiddenFact:
        if self.vague and self.recall is not Recall.detail:
            raise ValueError(f"fact {self.id!r}: 'vague' needs \"recall\": \"detail\"")
        return self


class InstructorOnly(_Strict):
    """Ground truth for tutors, scoring and debriefs. Never sent to the patient LLM."""

    diagnosis: str
    differentials: list[str] = []
    vitals: dict[str, str] = {}
    exam_findings: list[str] = []
    learning_objectives: list[str] = []


class CaseVoice(_Strict):
    cartesia_voice_id: str | None = Field(
        default=None, description="Overrides the default TTS voice so it fits age and sex."
    )


class PatientCase(_Strict):
    schema_version: Literal["1.0"] = "1.0"
    case_id: str
    title: str
    language: str = "en"
    setting: str
    patient: PatientIdentity
    presenting_complaint: PresentingComplaint
    hidden_facts: list[HiddenFact]
    pertinent_negatives: list[str] = []
    knowledge_limits: list[str] = []
    voice: CaseVoice = CaseVoice()
    instructor_only: InstructorOnly

    @model_validator(mode="after")
    def _unique_ids(self) -> PatientCase:
        ids = [s.id for s in self.presenting_complaint.known_symptoms] + [
            f.id for f in self.hidden_facts
        ]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate fact/symptom ids: {sorted(dupes)}")
        return self


# --------------------------------------------------------------------------- #
# Personality
# --------------------------------------------------------------------------- #


class PersonalityVoice(_Strict):
    """TTS hints. Applied when the TTS provider supports them."""

    speed: float | None = Field(default=None, ge=0.6, le=1.5)
    emotion: str | None = None


class Personality(_Strict):
    personality_id: str
    name: str
    description: str
    speech_style: list[str] = Field(min_length=1)
    answer_length: str
    sensitive_topics: str = Field(
        description="How this personality handles facts marked 'sensitive' once asked."
    )
    example_lines: list[str] = []
    voice: PersonalityVoice = PersonalityVoice()


# --------------------------------------------------------------------------- #
# Persona axes (language proficiency, medical history recall, ...)
# --------------------------------------------------------------------------- #


class PersonaLevel(_Strict):
    """One level of a persona axis, e.g. language proficiency "basic"."""

    id: str
    name: str
    description: str = Field(description="One line for people choosing the level.")
    rules: list[str] = Field(min_length=1, description="What the patient LLM is told.")
    example_lines: list[str] = []
    # Recall axis: facts marked recall="detail" are given in their vague version.
    forgets_details: bool = False


class PersonaAxis(_Strict):
    """An independent dial on how the patient talks or remembers. Any level of any
    axis combines with any case, personality and level of another axis."""

    axis_id: str
    name: str
    description: str
    default: str
    levels: list[PersonaLevel] = Field(min_length=1)

    @model_validator(mode="after")
    def _levels_ok(self) -> PersonaAxis:
        ids = [level.id for level in self.levels]
        if len(ids) != len(set(ids)):
            raise ValueError(f"axis {self.axis_id!r}: duplicate level ids")
        if self.default not in ids:
            raise ValueError(f"axis {self.axis_id!r}: default {self.default!r} is not a level")
        return self

    def level(self, level_id: str) -> PersonaLevel:
        for level in self.levels:
            if level.id == level_id:
                return level
        raise ValueError(
            f"unknown {self.axis_id} level {level_id!r}. Available: {[lv.id for lv in self.levels]}"
        )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_case(path: Path) -> PatientCase:
    return PatientCase.model_validate(_load_json(path))


def load_personality(path: Path) -> Personality:
    return Personality.model_validate(_load_json(path))


def load_persona_axes(directory: Path) -> list[PersonaAxis]:
    """Every axis in `directory` (one JSON file each), in file-name order."""
    axes = [PersonaAxis.model_validate(_load_json(p)) for p in sorted(directory.glob("*.json"))]
    ids = [a.axis_id for a in axes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate persona axis ids in {directory}")
    return axes


def resolve_persona(
    axes: list[PersonaAxis], choice: dict[str, str] | None
) -> dict[str, PersonaLevel]:
    """Map `{"language": "basic"}` to a level per axis; axes left out get their default."""
    choice = dict(choice or {})
    unknown = set(choice) - {a.axis_id for a in axes}
    if unknown:
        raise ValueError(f"unknown persona axes {sorted(unknown)}. Available: {[a.axis_id for a in axes]}")
    return {a.axis_id: a.level(choice.get(a.axis_id) or a.default) for a in axes}


def resolve(directory: Path, name: str) -> Path:
    """Map an id like 'chatty' to `<directory>/chatty.json`, refusing path tricks."""
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"invalid id: {name!r}")
    path = directory / f"{name}.json"
    if not path.is_file():
        available = sorted(p.stem for p in directory.glob("*.json"))
        raise FileNotFoundError(f"{path} not found. Available: {available}")
    return path
