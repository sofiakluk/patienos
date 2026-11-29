"""HTTP API for a custom frontend, served by the Pipecat runner on the same port.

    GET  /api/cases                         pick a case
    GET  /api/personalities                 pick a personality
    GET  /api/investigations                tests that can be ordered (same for every case)
    POST /api/conversations                 new conversation  {case_id?, personality_id?, user_id?}
    GET  /api/conversations?user_id=...     previous conversations, newest first
    GET  /api/conversations/{id}            one conversation with its transcript
    POST /api/conversations/{id}/diagnosis  grade the suspected diagnosis  {diagnosis}

Voice then connects through the runner: `POST /start` with
`{"transport": "webrtc", "body": {"conversation_id": id}}`. The same call
resumes an existing conversation.

Case listings show only what a trainee may see before the consultation: never
`instructor_only` or the hidden facts.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel

from patienos.config import Settings, get_settings
from patienos.diagnosis import MAX_LENGTH, GradingError, clean, grade
from patienos.facts import case_facts
from patienos.investigations import load_catalogue
from patienos.models import load_case, load_personality, resolve
from patienos.session import start_conversation
from patienos.store import ConversationStore

router = APIRouter(prefix="/api")


class NewConversation(BaseModel):
    case_id: str | None = None
    personality_id: str | None = None
    user_id: str | None = None


class SuspectedDiagnosis(BaseModel):
    diagnosis: str


GRADE_TIMEOUT_S = 90  # the grade is one short LLM call; the claude CLI adds its start-up


SettingsDep = Annotated[Settings, Depends(get_settings)]


def _store(settings: SettingsDep) -> ConversationStore:
    return ConversationStore(settings.conversations_db)


StoreDep = Annotated[ConversationStore, Depends(_store)]


@router.get("/cases")
def list_cases(settings: SettingsDep) -> list[dict]:
    cases = []
    for path in sorted(settings.cases_dir.glob("*.json")):
        case = load_case(path)
        p = case.patient
        cases.append(
            {
                "case_id": path.stem,
                "title": case.title,
                "language": case.language,
                # Preview for the case picker: who the patient is and what they come in
                # with, which they say freely anyway. Never a hidden fact's content.
                "patient": {"name": p.name, "age": p.age, "sex": p.sex, "occupation": p.occupation},
                "chief_complaint": case.presenting_complaint.chief_complaint,
                "opening_statement": case.presenting_complaint.opening_statement,
                "setting": case.setting,
                "fact_count": len(case_facts(case)),
            }
        )
    return cases


@router.get("/personalities")
def list_personalities(settings: SettingsDep) -> list[dict]:
    out = []
    for path in sorted(settings.personalities_dir.glob("*.json")):
        p = load_personality(path)
        out.append({"personality_id": path.stem, "name": p.name, "description": p.description})
    return out


@router.get("/investigations")
def list_investigations(settings: SettingsDep) -> list[dict]:
    """The order catalogue: names to search, never a case's results. Ordering
    itself goes over the live connection (RTVI client request `order_test`)."""
    return [
        {"id": t.id, "name": t.name, "kind": t.kind, "aliases": t.aliases}
        for t in load_catalogue(settings.investigations_file)
    ]


@router.post("/conversations", status_code=201)
def create_conversation(
    body: NewConversation, settings: SettingsDep, store: StoreDep
) -> dict:
    try:
        return start_conversation(settings, store, body.case_id, body.personality_id, body.user_id)
    except (ValueError, FileNotFoundError) as e:  # unknown or malformed id
        raise HTTPException(404, str(e)) from None


@router.get("/conversations")
def list_conversations(store: StoreDep, user_id: str | None = None) -> list[dict]:
    return store.list(user_id)


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, store: StoreDep) -> dict:
    conversation = store.get(conversation_id)
    if conversation is None:
        raise HTTPException(404, f"unknown conversation {conversation_id!r}")
    return conversation


@router.post("/conversations/{conversation_id}/diagnosis")
async def submit_diagnosis(
    conversation_id: str, body: SuspectedDiagnosis, settings: SettingsDep, store: StoreDep
) -> dict:
    """Grade the student's suspected diagnosis against the case, save and return the grade.

    Once per conversation, and only after the patient has said something: the
    grade shows the case diagnosis.
    """
    conversation = store.get(conversation_id)
    if conversation is None:
        raise HTTPException(404, f"unknown conversation {conversation_id!r}")
    text = clean(body.diagnosis)
    if not text:
        raise HTTPException(422, "Type a diagnosis first.")
    if len(text) > MAX_LENGTH:
        raise HTTPException(422, f"Keep the diagnosis under {MAX_LENGTH} characters.")
    if conversation["diagnosis"]:
        raise HTTPException(409, "This consultation already has a graded diagnosis.")
    if not any(m["role"] == "assistant" for m in conversation["messages"]):
        raise HTTPException(409, "There is nothing to grade yet: the patient hasn't spoken.")
    case = load_case(resolve(settings.cases_dir, conversation["case_id"]))
    try:
        result = await asyncio.wait_for(
            grade(settings, case, text, session_id=conversation_id), GRADE_TIMEOUT_S
        )
    except (GradingError, TimeoutError) as e:
        logger.warning(f"Conversation {conversation_id}: diagnosis not graded: {e!r}")
        raise HTTPException(502, "Your diagnosis could not be graded. Please try again.") from None
    saved = result.model_dump(mode="json")
    if not store.save_diagnosis(conversation_id, saved):  # another request got there first
        raise HTTPException(409, "This consultation already has a graded diagnosis.")
    return saved
