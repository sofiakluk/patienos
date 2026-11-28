"""Quick test to verify safeguard observations appear in Langfuse tracing.

Run with: uv run python test_safeguard_tracing.py

This creates a fake conversation with safeguard classifications and exports
the spans. Check your Langfuse dashboard for a trace named "test-safeguard-trace".
"""

import asyncio
import uuid
from opentelemetry import trace
from patienos.config import Settings
from patienos.session import build_session
from patienos.tracing import init_tracing, session_attributes
from patienos.safeguard import create_safeguard

async def main():
    settings = Settings(_env_file=".env")

    # Initialize tracing
    if not init_tracing(settings):
        print("❌ Tracing not enabled. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env")
        return

    print("✅ Tracing enabled")

    # Create a safeguard
    session = build_session(settings)
    session_id = f"test-{uuid.uuid4()}"
    safeguard = create_safeguard(settings, session.case, session.personality, session_id)

    if not safeguard:
        print("❌ Safeguard not enabled")
        return

    print("✅ Safeguard enabled")

    # Create a fake conversation trace
    tracer = trace.get_tracer("patienos.test")

    with tracer.start_as_current_span(
        "conversation",
        attributes=session_attributes(
            session_id=session_id,
            case_id=session.case.case_id,
            personality_id=session.personality.personality_id,
            prompt_id=session.prompt_id,
            user_id="test-doctor",
        ),
    ):
        print(f"📊 Created conversation span with session_id: {session_id}")

        # Simulate a turn with classification
        with tracer.start_as_current_span("turn", attributes={"turn.number": 1}) as turn_span:
            print("  Created turn #1")

            # Classify a question (this creates a safeguard span)
            question = "You're wasting my time, hurry up!"
            from opentelemetry import context as otel_context
            ctx = otel_context.get_current()

            # Create safeguard span manually like the processor does
            with tracer.start_as_current_span(
                "safeguard",
                context=ctx,
                attributes={
                    "langfuse.session.id": session_id,
                    "langfuse.observation.input": question,
                },
            ) as sg_span:
                flag = await safeguard.classify(question, [])
                if flag:
                    sg_span.set_attribute("safeguard.category", flag.category.value)
                    sg_span.set_attribute("safeguard.reason", flag.reason)
                    sg_span.set_attribute("langfuse.observation.output", flag.category.value)
                    sg_span.set_attribute("langfuse.observation.metadata.category", flag.category.value)
                    sg_span.set_attribute("langfuse.observation.metadata.reason", flag.reason)
                    sg_span.set_attribute("langfuse.observation.metadata.turn", flag.turn)
                    sg_span.set_attribute("langfuse.observation.metadata.flagged", flag.category.value != "ok")

                    print(f"  ✓ Safeguard classified: {flag.category.value} - {flag.reason}")

        # Simulate another turn
        with tracer.start_as_current_span("turn", attributes={"turn.number": 2}) as turn_span:
            print("  Created turn #2")

            question = "What brings you in today?"
            ctx = otel_context.get_current()

            with tracer.start_as_current_span(
                "safeguard",
                context=ctx,
                attributes={
                    "langfuse.session.id": session_id,
                    "langfuse.observation.input": question,
                },
            ) as sg_span:
                flag = await safeguard.classify(question, [{"role": "assistant", "content": "Hello"}])
                if flag:
                    sg_span.set_attribute("safeguard.category", flag.category.value)
                    sg_span.set_attribute("safeguard.reason", flag.reason)
                    sg_span.set_attribute("langfuse.observation.output", flag.category.value)
                    sg_span.set_attribute("langfuse.observation.metadata.category", flag.category.value)
                    sg_span.set_attribute("langfuse.observation.metadata.reason", flag.reason)
                    sg_span.set_attribute("langfuse.observation.metadata.turn", flag.turn)
                    sg_span.set_attribute("langfuse.observation.metadata.flagged", flag.category.value != "ok")

                    print(f"  ✓ Safeguard classified: {flag.category.value} - {flag.reason}")

        # Add summary to trace
        summary = safeguard.summary()
        if summary["total_flags"] > 0:
            span = trace.get_current_span()
            span.set_attribute("langfuse.trace.metadata.safeguard_total_flags", summary["total_flags"])
            for cat, count in summary["by_category"].items():
                span.set_attribute(f"langfuse.trace.metadata.safeguard_{cat}_count", count)
            print(f"\n📈 Summary: {summary['total_flags']} flags")

    # Force export
    print("\n⏳ Flushing spans to Langfuse...")
    trace.get_tracer_provider().force_flush()
    print("✅ Done! Check Langfuse for trace with session_id:", session_id)
    print(f"   Trace name: consultation:{session.case.case_id}")

if __name__ == "__main__":
    asyncio.run(main())
