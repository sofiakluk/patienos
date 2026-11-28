"""One consultation = one trace: conversation -> turn -> llm, typed input included.

Runs a real PipelineWorker with tracing on, the Claude service on a fake client,
and an in-memory span exporter.
"""

import asyncio
import json

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EndFrame,
    LLMMessagesAppendFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.workers.runner import WorkerRunner
from test_llm_stream import _FakeClient

from patienos.config import Settings
from patienos.llm import create_llm_service
from patienos.tracing import TypedTurnObserver, _ObservationTypes


async def test_typed_turns_nest_under_one_conversation():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(_ObservationTypes())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    llm = create_llm_service(Settings(_env_file=None, anthropic_api_key="test"), "You are a patient.")
    llm._client = _FakeClient(["Chest pain."])
    user, assistant = LLMContextAggregatorPair(LLMContext())
    worker = PipelineWorker(
        Pipeline([user, llm, assistant]), enable_tracing=True, cancel_on_idle_timeout=False
    )
    worker.add_observer(TypedTurnObserver(worker.turn_tracking_observer))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())

    def typed(text):
        return LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)

    await asyncio.sleep(0.3)
    await worker.queue_frames([typed("What brings you in?")])
    await asyncio.sleep(0.3)
    await worker.queue_frames([BotStartedSpeakingFrame()])  # the patient is answering
    await asyncio.sleep(0.1)
    await worker.queue_frames([typed("Since when?")])
    await asyncio.sleep(0.3)
    await worker.queue_frames([EndFrame()])
    await asyncio.wait_for(run, 5)

    spans = exporter.get_finished_spans()
    by_id = {s.context.span_id: s for s in spans}
    (conversation,) = [s for s in spans if s.name == "conversation"]
    turns = [s for s in spans if s.name == "turn"]
    llms = [s for s in spans if s.name == "llm"]

    assert len(turns) == 2 and len(llms) == 2
    assert {s.context.trace_id for s in spans} == {conversation.context.trace_id}
    assert all(by_id[t.parent.span_id] is conversation for t in turns)
    # Each LLM call sits under its own turn.
    assert {by_id[s.parent.span_id].context.span_id for s in llms} == {
        t.context.span_id for t in turns
    }
    # Each call shows the system prompt and the dialogue so far.
    second = json.loads(max(llms, key=lambda s: s.start_time).attributes["input"])
    assert second[0] == {"role": "system", "content": "You are a patient."}
    assert [m["role"] for m in second[1:]] == ["user", "assistant", "user"]
    assert conversation.attributes["langfuse.observation.type"] == "agent"
    assert all(t.attributes["langfuse.observation.type"] == "chain" for t in turns)
