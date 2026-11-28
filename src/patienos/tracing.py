"""Langfuse tracing through Pipecat's built-in OpenTelemetry spans.

Pipecat emits one `conversation` span per session, one `turn` span per
exchange, and `stt` / `llm` / `tts` spans inside each turn (with model, input,
output, token usage and TTFB). Langfuse ingests OTLP over HTTP, so we only need
to point an exporter at it. We do not initialize the Langfuse SDK as well: it
would install a second tracer provider next to Pipecat's.

One consultation = one Langfuse trace, drawn as a graph:
`conversation` (agent) -> `turn` (chain) -> `stt` / `llm` / `tts` (generations).
Langfuse only draws the graph when a trace has agent/chain-type observations, so
`_ObservationTypes` labels Pipecat's spans; typed doctor messages open turns like
speech does (`TypedTurnObserver`); FastAPI's own HTTP spans are dropped.

Note: the `llm` span input contains the full system prompt, including hidden
facts. Fine for developers; restrict Langfuse access if trainees get accounts.
"""

from __future__ import annotations

import base64
import dataclasses

from loguru import logger
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import NonRecordingSpan, SpanContext
from pipecat.frames.frames import LLMMessagesAppendFrame, UserStartedSpeakingFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.turn_tracking_observer import TurnTrackingObserver
from pipecat.utils.tracing.setup import setup_tracing

from patienos.config import Settings

_initialized = False

# Span name -> Langfuse observation type. stt/llm/tts become generations on their own.
_TYPES = {"conversation": "agent", "turn": "chain"}


def under(span_context: SpanContext | None) -> Context | None:
    """Context to start a child of `span_context` (e.g. the current turn).

    Pipecat passes trace context explicitly, so in its tasks there is no current
    span; None keeps whatever is current (the chat REPL's spans).
    """
    return trace.set_span_in_context(NonRecordingSpan(span_context)) if span_context else None


class _ObservationTypes(SpanProcessor):
    def on_start(self, span, parent_context=None):
        if obs_type := _TYPES.get(span.name):
            span.set_attribute("langfuse.observation.type", obs_type)


class TypedTurnObserver(BaseObserver):
    """Opens a turn for each typed doctor message (prebuilt client's text box).

    Pipecat starts a turn only on speech (UserStartedSpeakingFrame), so without
    this every typed exchange after the first lands directly under `conversation`.
    """

    def __init__(self, tracker: TurnTrackingObserver):
        super().__init__()
        self._tracker = tracker

    async def on_push_frame(self, data: FramePushed):
        f = data.frame
        if (
            data.first_push
            and isinstance(f, LLMMessagesAppendFrame)
            and f.run_llm
            and any(m.get("role") == "user" for m in f.messages)
        ):
            await self._tracker.on_push_frame(
                dataclasses.replace(data, frame=UserStartedSpeakingFrame())
            )


def init_tracing(settings: Settings) -> bool:
    """Set up the global tracer provider once per process. Returns True if enabled."""
    global _initialized
    if _initialized:
        return True

    exporter = None
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        token = base64.b64encode(
            f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
        ).decode()
        class _NoHttpSpans(OTLPSpanExporter):
            # FastAPI traces every runner request as its own trace; not part of a consultation.
            def export(self, spans):
                return super().export([s for s in spans if s.instrumentation_scope.name != "fastapi"])

        exporter = _NoHttpSpans(
            endpoint=f"{settings.langfuse_host.rstrip('/')}/api/public/otel/v1/traces",
            headers={"Authorization": f"Basic {token}"},
        )
    elif not settings.tracing_console:
        logger.info("Tracing disabled: set LANGFUSE_PUBLIC_KEY/SECRET_KEY or TRACING_CONSOLE")
        return False

    _initialized = setup_tracing(
        service_name="patienos",
        exporter=exporter,
        console_export=settings.tracing_console,
    )
    if _initialized:
        trace.get_tracer_provider().add_span_processor(_ObservationTypes())
        logger.info(f"Tracing enabled (langfuse={'yes' if exporter else 'no'})")
    return _initialized


def session_attributes(
    *, session_id: str, case_id: str, personality_id: str, prompt_id: str, user_id: str | None
) -> dict:
    """Attributes for the root `conversation` span, in the keys Langfuse maps.

    `langfuse.session.id` groups all traces of one consultation; metadata keys
    become filterable trace metadata in the Langfuse UI.
    """
    attrs = {
        "langfuse.session.id": session_id,
        "langfuse.trace.name": f"consultation:{case_id}",
        "langfuse.trace.tags": [f"case:{case_id}", f"personality:{personality_id}"],
        "langfuse.trace.metadata.case_id": case_id,
        "langfuse.trace.metadata.personality_id": personality_id,
        "langfuse.trace.metadata.prompt_id": prompt_id,
    }
    if user_id:
        attrs["langfuse.user.id"] = user_id
    return attrs
