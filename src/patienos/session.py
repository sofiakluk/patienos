"""Resolves which case and personality a session uses and renders its prompt.

Every voice session belongs to a stored conversation: `/start` with a
`conversation_id` resumes it (same case, personality and transcript), without
one it starts a new conversation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from patienos.config import Settings
from patienos.models import (
    PatientCase,
    PersonaLevel,
    Personality,
    load_case,
    load_persona_axes,
    load_personality,
    resolve,
    resolve_persona,
)
from patienos.prompt import build_system_prompt, prompt_fingerprint
from patienos.store import ConversationStore


@dataclass(frozen=True)
class PatientSession:
    case: PatientCase
    personality: Personality
    system_prompt: str
    prompt_id: str
    user_id: str | None = None
    persona: dict[str, PersonaLevel] = field(default_factory=dict)  # axis id -> chosen level
    conversation_id: str | None = None
    history: list[dict] = field(default_factory=list)  # stored transcript to resume from
    unlocked_facts: list[str] = field(default_factory=list)  # fact ids revealed so far


def build_session(
    settings: Settings,
    case_id: str | None = None,
    personality_id: str | None = None,
    user_id: str | None = None,
    persona: dict[str, str] | None = None,
) -> PatientSession:
    """`persona`: axis id -> level id; axes left out use their default. Raises on bad ids."""
    case = load_case(resolve(settings.cases_dir, case_id or settings.default_case))
    personality = load_personality(
        resolve(settings.personalities_dir, personality_id or settings.default_personality)
    )
    levels = resolve_persona(load_persona_axes(settings.persona_dir), persona)
    prompt = build_system_prompt(case, personality, levels)
    return PatientSession(
        case=case,
        personality=personality,
        system_prompt=prompt,
        prompt_id=prompt_fingerprint(prompt),
        user_id=user_id,
        persona=levels,
    )


def persona_ids(session: PatientSession) -> dict[str, str]:
    """The session's persona as stored and traced: axis id -> level id."""
    return {axis: level.id for axis, level in session.persona.items()}


def start_conversation(
    settings: Settings,
    store: ConversationStore,
    case_id: str | None = None,
    personality_id: str | None = None,
    user_id: str | None = None,
    persona: dict[str, str] | None = None,
) -> dict:
    """Validate the case, personality and persona, then store a new, empty conversation.

    The persona is stored with every axis filled in, so a later change of an axis's
    default doesn't change a stored conversation.
    """
    case_id = case_id or settings.default_case
    personality_id = personality_id or settings.default_personality
    session = build_session(settings, case_id, personality_id, user_id, persona)  # raises
    return store.create(
        case_id=case_id,
        personality_id=personality_id,
        prompt_id=session.prompt_id,
        user_id=user_id,
        persona=persona_ids(session),
    )


def session_from_body(settings: Settings, body: Any) -> PatientSession:
    """Session for the runner's /start body.

    `{"conversation_id"}` resumes a stored conversation; otherwise
    `{"case_id", "personality_id", "user_id", "persona"}` (all optional) start a new one.
    """
    body = body if isinstance(body, dict) else {}
    store = ConversationStore(settings.conversations_db)
    if conversation_id := body.get("conversation_id"):
        conversation = store.get(conversation_id)
        if conversation is None:
            raise ValueError(f"unknown conversation_id {conversation_id!r}")
    else:
        conversation = start_conversation(
            settings,
            store,
            body.get("case_id"),
            body.get("personality_id"),
            body.get("user_id"),
            body.get("persona"),
        )
    session = build_session(
        settings,
        conversation["case_id"],
        conversation["personality_id"],
        conversation["user_id"],
        conversation.get("persona"),
    )
    return replace(
        session,
        conversation_id=conversation["id"],
        history=conversation["messages"],
        unlocked_facts=conversation.get("facts", []),
    )
