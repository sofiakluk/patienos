"""Conversation API, storage and resume (temporary DB, see conftest.py)."""

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.workers.runner import WorkerRunner
from test_llm_stream import _FakeClient

from patienos.api import router
from patienos.bot import persist_transcript
from patienos.config import Settings, get_settings
from patienos.llm import create_llm_service
from patienos.models import load_case
from patienos.session import session_from_body, start_conversation
from patienos.store import ConversationStore, transcript


@pytest.fixture
def settings():
    return Settings(_env_file=None, anthropic_api_key="test")  # DB path from conftest


@pytest.fixture
def api(settings):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_listings_show_no_instructor_or_hidden_data(api):
    cases = api.get("/api/cases").json()
    cases_dir = get_settings().cases_dir
    assert [c["case_id"] for c in cases] == sorted(p.stem for p in cases_dir.glob("*.json"))
    text = json.dumps(cases).lower()
    for preview in cases:
        assert set(preview) == {
            "case_id", "title", "language", "patient", "chief_complaint",
            "opening_statement", "setting", "fact_count",
        }  # fmt: skip
        case = load_case(cases_dir / f"{preview['case_id']}.json")
        assert preview["patient"]["name"] == case.patient.name
        assert preview["fact_count"] == len(case.presenting_complaint.known_symptoms) + len(
            case.hidden_facts
        )
        io = case.instructor_only
        for secret in [io.diagnosis, *io.learning_objectives, *io.sources]:
            assert secret.lower() not in text, secret[:60]
        for fact in case.hidden_facts:  # hidden facts appear only once the patient says them
            assert fact.fact.lower() not in text, fact.id
    for secret in ("acute coronary", "nstemi", "sildenafil", "instructor"):
        assert secret not in text
    assert [p["personality_id"] for p in api.get("/api/personalities").json()] == [
        "chatty",
        "distrustful",
        "overly_positive",
        "shy",
    ]


def test_create_list_and_get_conversations(api):
    created = api.post(
        "/api/conversations", json={"personality_id": "shy", "user_id": "doc-1"}
    )
    assert created.status_code == 201
    conv = created.json()
    assert conv["case_id"] == "acs_chest_pain_template"
    assert conv["personality_id"] == "shy"
    assert conv["messages"] == [] and conv["message_count"] == 0
    api.post("/api/conversations", json={"user_id": "doc-2"})

    mine = api.get("/api/conversations", params={"user_id": "doc-1"}).json()
    assert [c["id"] for c in mine] == [conv["id"]]
    assert "messages" not in mine[0]  # listings stay small
    assert len(api.get("/api/conversations").json()) == 2
    assert api.get(f"/api/conversations/{conv['id']}").json() == conv


@pytest.mark.parametrize(
    "body", [{"case_id": "no_such_case"}, {"personality_id": "angry"}, {"case_id": "../x"}]
)
def test_bad_ids_are_404(api, body):
    assert api.post("/api/conversations", json=body).status_code == 404
    assert api.get("/api/conversations").json() == []  # nothing half-created


def test_unknown_conversation_is_404(api):
    assert api.get("/api/conversations/nope").status_code == 404


def test_resume_restores_case_personality_and_transcript(settings):
    store = ConversationStore(settings.conversations_db)
    conv = start_conversation(settings, store, personality_id="shy", user_id="doc-1")
    history = [
        {"role": "user", "content": "What brings you in?"},
        {"role": "assistant", "content": "Chest pressure."},
    ]
    store.save_messages(conv["id"], history, conv["prompt_id"])

    session = session_from_body(settings, {"conversation_id": conv["id"]})
    assert session.conversation_id == conv["id"]
    assert session.personality.personality_id == "shy"
    assert session.user_id == "doc-1"
    assert session.history == history
    with pytest.raises(ValueError, match="unknown conversation_id"):
        session_from_body(settings, {"conversation_id": "nope"})


def test_transcript_keeps_only_dialogue_text():
    messages = [
        {"role": "system", "content": "x"},
        {"role": "user", "content": "Hi"},
        LLMSpecificMessage(llm="anthropic", message={"type": "thinking"}),
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "..."},
                {"type": "text", "text": "Hello, doctor."},
            ],
        },
        {"role": "assistant", "content": ""},
    ]
    assert transcript(messages) == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello, doctor."},
    ]


async def test_pipeline_saves_each_reply_when_resuming(settings):
    """The real aggregators save after the patient's reply, on top of the stored history."""
    store = ConversationStore(settings.conversations_db)
    conv = start_conversation(settings, store)
    history = [
        {"role": "user", "content": "What brings you in?"},
        {"role": "assistant", "content": "Chest pressure."},
    ]
    store.save_messages(conv["id"], history, conv["prompt_id"])
    session = session_from_body(settings, {"conversation_id": conv["id"]})

    llm = create_llm_service(settings, session.system_prompt)
    llm._client = _FakeClient(["Since ", "Monday."])
    context = LLMContext(messages=list(session.history))
    user, assistant = LLMContextAggregatorPair(context)
    worker = PipelineWorker(Pipeline([user, llm, assistant]), cancel_on_idle_timeout=False)
    persist_transcript(assistant, context, store, session)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())

    await asyncio.sleep(0.3)
    await worker.queue_frames(
        [LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Since when?"}], run_llm=True)]
    )
    await asyncio.sleep(0.5)
    # Saved by the reply event itself, before the session ends.
    assert store.get(conv["id"])["messages"] == [
        *history,
        {"role": "user", "content": "Since when?"},
        {"role": "assistant", "content": "Since Monday."},
    ]
    await worker.queue_frames([EndFrame()])
    await asyncio.wait_for(run, 5)


def test_new_conversation_uses_the_cases_suggested_personality(api):
    walter = api.post("/api/conversations", json={"case_id": "walter_pancreatic_bad_news"}).json()
    assert walter["personality_id"] == "overly_positive"
    chosen = api.post(
        "/api/conversations",
        json={"case_id": "walter_pancreatic_bad_news", "personality_id": "shy"},
    ).json()
    assert chosen["personality_id"] == "shy"
