"""Resolves which case and personality a session uses and renders its prompt."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from patienos.config import Settings
from patienos.models import (
    PatientCase,
    Personality,
    combine_personalities,
    load_case,
    load_personality,
    resolve,
)
from patienos.prompt import build_system_prompt, prompt_fingerprint


@dataclass(frozen=True)
class PatientSession:
    case: PatientCase
    personality: Personality
    system_prompt: str
    prompt_id: str
    user_id: str | None = None


def build_session(
    settings: Settings,
    case_id: str | None = None,
    personality_id: str | None = None,
    user_id: str | None = None,
) -> PatientSession:
    case = load_case(resolve(settings.cases_dir, case_id or settings.default_case))
    ids = personality_id or case.suggested_personality or settings.default_personality
    # "shy+distrustful" blends several personalities into one patient
    personality = combine_personalities(
        [load_personality(resolve(settings.personalities_dir, i.strip())) for i in ids.split("+")]
    )
    prompt = build_system_prompt(case, personality)
    return PatientSession(
        case=case,
        personality=personality,
        system_prompt=prompt,
        prompt_id=prompt_fingerprint(prompt),
        user_id=user_id,
    )


def session_from_body(settings: Settings, body: Any) -> PatientSession:
    """Read `{"case_id", "personality_id", "user_id"}` from the runner's /start body."""
    body = body if isinstance(body, dict) else {}
    return build_session(
        settings,
        case_id=body.get("case_id"),
        personality_id=body.get("personality_id"),
        user_id=body.get("user_id"),
    )
