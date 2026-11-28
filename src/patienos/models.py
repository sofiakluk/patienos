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
    background: list[str] = Field(
        default=[], description="Life story the patient may chat about: family, hobbies, values, fears."
    )


class KnownSymptom(_Strict):
    """A symptom the patient came in with and talks about freely."""

    id: str
    description: str
    details: str | None = None
    say_as: str | None = Field(default=None, description="Roughly how the patient puts it.")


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
    say_as: str | None = Field(default=None, description="Roughly how the patient puts it.")
    guarded_answer: str | None = Field(
        default=None,
        description="What the patient says instead until the doctor has built rapport.",
    )
    sensitivity: Sensitivity = Sensitivity.normal
    importance: Importance = Importance.relevant  # instructor-only


class InstructorOnly(_Strict):
    """Ground truth for tutors, scoring and debriefs. Never sent to the patient LLM."""

    diagnosis: str
    differentials: list[str] = []
    vitals: dict[str, str] = {}
    exam_findings: list[str] = []
    learning_objectives: list[str] = []
    sources: list[str] = []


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
    student_briefing: str | None = Field(
        default=None, description="Shown to the student before the talk. Never sent to the patient LLM."
    )
    suggested_personality: str | None = Field(
        default=None, description="Personality used when the session does not pick one."
    )
    patient: PatientIdentity
    presenting_complaint: PresentingComplaint
    hidden_facts: list[HiddenFact]
    pertinent_negatives: list[str] = []
    knowledge_limits: list[str] = []
    character: list[str] = Field(
        default=[], description="Case-specific manner and quirks, e.g. hard of hearing, jokes to hide fear."
    )
    situational_behaviour: list[str] = Field(
        default=[], description="How the patient reacts to what the doctor does (jargon, empathy, bad news...)."
    )
    never_says: list[str] = []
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
# Loading
# --------------------------------------------------------------------------- #


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_case(path: Path) -> PatientCase:
    return PatientCase.model_validate(_load_json(path))


def load_personality(path: Path) -> Personality:
    return Personality.model_validate(_load_json(path))


def resolve(directory: Path, name: str) -> Path:
    """Map an id like 'chatty' to `<directory>/chatty.json`, refusing path tricks."""
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"invalid id: {name!r}")
    path = directory / f"{name}.json"
    if not path.is_file():
        available = sorted(p.stem for p in directory.glob("*.json"))
        raise FileNotFoundError(f"{path} not found. Available: {available}")
    return path
