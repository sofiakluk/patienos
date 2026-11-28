"""Drives the real Pipecat Anthropic service with a fake client (no network).

Checks the exact request our factory produces for Claude Sonnet 5.5 and that
streamed tokens leave the service as separate LLMTextFrames (so TTS can start
before the reply is finished).
"""

from types import SimpleNamespace as NS

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from patienos.config import Settings
from patienos.llm import create_llm_service
from patienos.session import build_session

_USAGE = NS(
    input_tokens=10,
    output_tokens=5,
    cache_creation_input_tokens=0,
    cache_read_input_tokens=0,
    output_tokens_details=None,
)


class _FakeStream:
    def __init__(self, chunks):
        self._events = [NS(type="message_start", message=NS(usage=_USAGE))]
        self._events.append(NS(type="content_block_start", content_block=NS(type="text")))
        self._events += [
            NS(type="content_block_delta", delta=NS(type="text_delta", text=c)) for c in chunks
        ]
        self._events.append(
            NS(type="message_delta", delta=NS(stop_reason="end_turn", stop_details=None), usage=_USAGE)
        )

    def __aiter__(self):
        self._it = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


class _FakeClient:
    def __init__(self, chunks):
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))
        self._chunks = chunks

    async def _create(self, **params):
        self.calls.append(params)
        return _FakeStream(self._chunks)


async def test_sonnet_request_and_token_streaming():
    settings = Settings(_env_file=None, anthropic_api_key="test")
    session = build_session(settings)
    llm = create_llm_service(settings, session.system_prompt)
    chunks = ["It's like ", "a weight ", "on my chest."]
    fake = _FakeClient(chunks)
    llm._client = fake

    context = LLMContext()
    context.add_message({"role": "user", "content": "What brings you in today?"})

    down, _ = await run_test(
        llm,
        frames_to_send=[LLMContextFrame(context=context)],
        expected_down_frames=[
            LLMServiceMetadataFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
            LLMTextFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
        ],
    )
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == chunks

    (params,) = fake.calls
    assert params["model"] == "claude-sonnet-5-5"
    assert params["stream"] is True
    assert params["thinking"] == {"type": "between_tools"}
    assert params["output_config"] == {"effort": "low"}
    for forbidden in ("temperature", "top_p", "top_k"):
        assert forbidden not in params and forbidden not in params.get("extra_body", {})

    system = params["system"]
    system_text = system if isinstance(system, str) else "".join(b["text"] for b in system)
    assert system_text == session.system_prompt
    # Prompt caching marks the static system prompt.
    assert not isinstance(system, str) and "cache_control" in system[-1]
    assert params["messages"][-1]["role"] == "user"


def test_openai_compatible_provider_points_at_base_url():
    settings = Settings(_env_file=None, llm_provider="openai", llm_api_key="test")
    llm = create_llm_service(settings, "You are the patient.")
    assert str(llm._client.base_url) == "https://api.anthropic.com/v1/"
    assert llm._settings.model == "claude-sonnet-5-5"
    assert llm._settings.system_instruction == "You are the patient."
