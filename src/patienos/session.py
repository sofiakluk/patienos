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
    Personality,
    combine_personalities,
    load_case,
    load_personality,
    resolve,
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
    conversation_id: str | None = None
    history: list[dict] = field(default_factory=list)  # stored transcript to resume from
    # Facts revealed so far: {"id", "asked"} (plain ids in older conversations).
    unlocked_facts: list = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)  # tests ordered so far (OrderedTest dumps)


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


def start_conversation(
    settings: Settings,
    store: ConversationStore,
    case_id: str | None = None,
    personality_id: str | None = None,
    user_id: str | None = None,
) -> dict:
    """Validate the case and personality, then store a new, empty conversation."""
    case_id = case_id or settings.default_case
    session = build_session(settings, case_id, personality_id, user_id)  # raises on bad ids
    # Same fallback as build_session, so the stored id is the personality actually used.
    personality_id = (
        personality_id or session.case.suggested_personality or settings.default_personality
    )
    return store.create(
        case_id=case_id, personality_id=personality_id, prompt_id=session.prompt_id, user_id=user_id
    )


def session_from_body(settings: Settings, body: Any) -> PatientSession:
    """Session for the runner's /start body.

    `{"conversation_id"}` resumes a stored conversation; otherwise
    `{"case_id", "personality_id", "user_id"}` (all optional) start a new one.
    """
    body = body if isinstance(body, dict) else {}
    store = ConversationStore(settings.conversations_db)
    if conversation_id := body.get("conversation_id"):
        conversation = store.get(conversation_id)
        if conversation is None:
            raise ValueError(f"unknown conversation_id {conversation_id!r}")
    else:
        conversation = start_conversation(
            settings, store, body.get("case_id"), body.get("personality_id"), body.get("user_id")
        )
    session = build_session(
        settings,
        conversation["case_id"],
        conversation["personality_id"],
        conversation["user_id"],
    )
    return replace(
        session,
        conversation_id=conversation["id"],
        history=conversation["messages"],
        unlocked_facts=conversation.get("facts", []),
        orders=conversation.get("orders", []),
    )
