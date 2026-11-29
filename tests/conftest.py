import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from patienos.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_conversation_db(tmp_path, monkeypatch):
    """Tests never touch the real var/conversations.db."""
    monkeypatch.setenv("CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    # The OSCE examiner is a real LLM call: tests that want it fake it and turn it on.
    monkeypatch.setenv("OSCE_EXAM", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def span_exporter():
    """Spans finished during the test, in memory.

    OpenTelemetry allows one global tracer provider per process, so tests share
    it and each gets its own exporter.
    """
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield exporter
    exporter.shutdown()  # stop collecting for later tests
