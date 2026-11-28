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
    min_trust: int | None = Field(
        default=None, ge=0, le=100,
        description="Trust (0-100) needed before the full answer. Default: 40 for facts "
        "with a guarded_answer (50 if also sensitive), else no trust gate.",
    )
    max_shame: int | None = Field(
        default=None, ge=0, le=100,
        description="Shame above this makes the patient hedge. Default: 55 for sensitive facts.",
    )


# --------------------------------------------------------------------------- #
# Feelings (see patienos.feelings)
# --------------------------------------------------------------------------- #

FEELINGS = ("trust", "fear", "anger", "sadness", "shame", "confusion", "hope", "energy")


def _check_feeling_keys(d: dict, where: str) -> None:
    unknown = set(d) - set(FEELINGS)
    if unknown:
        raise ValueError(f"{where}: unknown feelings {sorted(unknown)}; use {FEELINGS}")


class Band(_Strict):
    """How a feeling shows from `at` upwards, in this patient's own way."""

    at: float = Field(ge=0, le=100)
    label: str | None = None
    text: str


class Trigger(_Strict):
    """A case-specific event the appraiser looks for, e.g. Margaret hears 'hospital'."""

    id: str
    description: str
    effect: dict[str, float]

    @model_validator(mode="after")
    def _keys(self) -> Trigger:
        _check_feeling_keys(self.effect, f"trigger {self.id}")
        return self


class Moment(_Strict):
    """Something the patient says once, the first time `when` becomes true."""

    id: str
    when: str = Field(description="e.g. 'trust >= 55 and fear < 70'")
    say: str = Field(description="Roughly what to say or do, in the patient's voice.")
    fact_id: str | None = Field(default=None, description="Hidden fact this moment volunteers.")


class FeelingsConfig(_Strict):
    """Per-case emotion parameters. Everything has a sensible default."""

    start: dict[str, float] = {}
    baseline: dict[str, float] = Field(default={}, description="Defaults to start.")
    loss_aversion: float = Field(default=1.3, ge=0.5, le=3)
    tau_s: dict[str, float] = Field(default={}, description="Seconds for a flash to fade.")
    lasting: dict[str, float] = Field(default={}, description="Share of a change that stays (0-1).")
    effects: dict[str, dict[str, float]] = Field(
        default={}, description="Event -> feeling deltas; overrides the defaults per event."
    )
    triggers: list[Trigger] = []
    bands: dict[str, list[Band]] = {}
    moments: list[Moment] = []
    walk_out_anger: float | None = 85

    @model_validator(mode="after")
    def _keys(self) -> FeelingsConfig:
        for name in ("start", "baseline", "tau_s", "lasting", "bands"):
            _check_feeling_keys(getattr(self, name), name)
        for ev, eff in self.effects.items():
            _check_feeling_keys(eff, f"effects.{ev}")
        return self


class InvestigationImage(_Strict):
    """An image shown with a test result, e.g. from the MultiCaRe dataset."""

    file: str = Field(description="Path under data/media/, e.g. 'margaret_heart_failure_hoh/cxr.jpg'.")
    caption: str | None = None
    source: str = Field(description="Where it comes from and its licence, e.g. 'PMC1234567, CC BY 4.0'.")


class Investigation(_Strict):
    """This case's result for one orderable test (an id from data/investigations.json).

    A test the case doesn't list comes back with the catalogue's normal result.
    """

    id: str
    result: str | None = Field(
        default=None,
        description="None = the default: vitals / exam_findings for 'obs' / 'exam', else the "
        "catalogue's normal result. Lets a case mark a test as key without restating it.",
    )
    key: bool = Field(
        default=False, description="A test the student should order; the debrief flags it if missed."
    )
    images: list[InvestigationImage] = []


class InstructorOnly(_Strict):
    """Ground truth for tutors, scoring and debriefs. Never sent to the patient LLM."""

    diagnosis: str
    differentials: list[str] = []
    vitals: dict[str, str] = {}
    exam_findings: list[str] = []
    # Results of tests the doctor can order during the talk (see patienos.investigations).
    investigations: list[Investigation] = []
    learning_objectives: list[str] = []
    sources: list[str] = []

    @model_validator(mode="after")
    def _unique_investigations(self) -> InstructorOnly:
        ids = [i.id for i in self.investigations]
        if dupes := {i for i in ids if ids.count(i) > 1}:
            raise ValueError(f"duplicate investigation ids: {sorted(dupes)}")
        return self


class CaseVoice(_Strict):
    cartesia_voice_id: str | None = Field(
        default=None, description="Overrides the default TTS voice so it fits age and sex."
    )
    speed: float | None = Field(
        default=None, ge=0.6, le=1.5, description="Base speaking speed for this patient (older: slower)."
    )
    expressiveness: float = Field(
        default=1.0, ge=0.0, le=2.0,
        description="How far feelings swing speed and volume (0 = flat, 1 = default, 2 = theatrical).",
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
    feelings: FeelingsConfig | None = None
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
        if self.feelings:
            known = {f.id for f in self.hidden_facts}
            bad = {m.fact_id for m in self.feelings.moments if m.fact_id} - known
            if bad:
                raise ValueError(f"feelings.moments: unknown fact ids {sorted(bad)}")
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


def combine_personalities(ps: list[Personality]) -> Personality:
    """Blend several personalities into one (e.g. shy+distrustful). Lists are joined;
    text fields are joined with ' / ' so the LLM blends them; voice speed is averaged."""
    if len(ps) == 1:
        return ps[0]
    speeds = [p.voice.speed for p in ps if p.voice.speed is not None]
    return Personality(
        personality_id="+".join(p.personality_id for p in ps),
        name=" + ".join(p.name for p in ps),
        description=" Also: ".join(p.description for p in ps),
        speech_style=[s for p in ps for s in p.speech_style],
        answer_length=" / ".join(p.answer_length for p in ps),
        sensitive_topics=" / ".join(p.sensitive_topics for p in ps),
        example_lines=[s for p in ps for s in p.example_lines],
        voice=PersonalityVoice(
            speed=round(sum(speeds) / len(speeds), 2) if speeds else None,
            emotion=next((p.voice.emotion for p in ps if p.voice.emotion), None),
        ),
    )


def resolve(directory: Path, name: str) -> Path:
    """Map an id like 'chatty' to `<directory>/chatty.json`, refusing path tricks."""
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"invalid id: {name!r}")
    path = directory / f"{name}.json"
    if not path.is_file():
        available = sorted(p.stem for p in directory.glob("*.json"))
        raise FileNotFoundError(f"{path} not found. Available: {available}")
    return path
