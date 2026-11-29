"""Text-only console chat with the virtual patient.

Uses the same case/personality loading, system prompt and LLM factory as the
voice bot, but needs only an LLM key. Handy for iterating on disclosure
behaviour and prompt wording without STT/TTS in the loop.

    uv run patienos-chat --case sarah_celiac_unclear --personality shy

Commands: /prompt (print system prompt), /feelings (current values), /reset, /quit

Each patient reply is checked for revealed facts in the background, as in the
voice bot; on /quit (or Ctrl-D) the debrief dashboard opens in the browser with
those results (see patienos.debrief).

With Langfuse configured, each run is one `conversation` trace (same session
attributes as the voice bot) with a `turn` span per exchange.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
import webbrowser

from dotenv import load_dotenv
from loguru import logger
from opentelemetry import trace
from pipecat.processors.aggregators.llm_context import LLMContext

from patienos.appraisal import PatientMind, with_state
from patienos.config import get_settings
from patienos.debrief import run_debrief
from patienos.facts import FactTracker, create_fact_llm, last_exchange
from patienos.feelings import FeelingState
from patienos.llm import create_llm_service
from patienos.safeguard import create_safeguard
from patienos.session import build_session
from patienos.store import transcript
from patienos.tracing import init_tracing, session_attributes


async def _chat(case_id: str | None, personality_id: str | None) -> None:
    settings = get_settings()
    session = build_session(settings, case_id, personality_id)
    llm = create_llm_service(settings, session.system_prompt)
    safeguard = create_safeguard(settings, session.case, session.personality, f"chat-{uuid.uuid4()}")
    tracing = init_tracing(settings)
    session_id = f"chat-{uuid.uuid4()}"
    tracer = trace.get_tracer("patienos.chat")

    print(
        f"Case: {session.case.title} | Personality: {session.personality.name} "
        f"| prompt {session.prompt_id} | LLM {settings.llm_provider}:{settings.llm_model}"
        f"{f' | session {session_id}' if tracing else ''}\n"
        "You are the doctor. Type /flags to see flagged questions, /quit to exit.\n"
    )
    with tracer.start_as_current_span(
        "conversation",
        attributes=session_attributes(
            session_id=session_id,
            case_id=session.case.case_id,
            personality_id=session.personality.personality_id,
            prompt_id=session.prompt_id,
            user_id=None,
        ),
    ) as conv_span:
        try:
            mind = PatientMind(settings, session.case) if settings.feelings and session.case.feelings else None
            tracker = (
                FactTracker(session.case, create_fact_llm(settings))
                if settings.facts_tracking
                else None
            )
            context = await _repl(
                llm, safeguard, session, tracer, settings.llm_model, session_id, mind, tracker
            )
        finally:
            if tracing:
                # The batch exporter would drop unsent spans when the process exits.
                trace.get_tracer_provider().force_flush()

    if settings.debrief_enabled:
        print("Grading the consultation...")
        try:
            report = await run_debrief(
                settings,
                session.case,
                context.get_messages(),
                session_id=session_id,
                personality_id=session.personality.personality_id,
                feelings=mind.state if mind else None,
                facts=tracker.saved() if tracker else [],
                flags=safeguard.session_flags.all_flags if safeguard else [],
                trace_parent=trace.set_span_in_context(conv_span),
            )
        except Exception as e:  # noqa: BLE001 - the chat itself already succeeded
            print(f"(debrief failed: {e})")
            return
        finally:
            if tracing:
                trace.get_tracer_provider().force_flush()  # the debrief spans, before exit
        if report:
            o = report.overall
            per = ", ".join(
                f"{t.uncovered}/{t.total} {imp.value}" for imp, t in report.by_importance.items()
            )
            path = settings.debriefs_dir / f"{session_id}.html"
            print(f"Hidden patient facts uncovered: {o.uncovered}/{o.total} ({per})\n{path}")
            webbrowser.open(path.as_uri())


async def _repl(
    llm,
    safeguard,
    session,
    tracer,
    model: str,
    session_id: str,
    mind: PatientMind | None = None,
    tracker: FactTracker | None = None,
) -> LLMContext:
    context = LLMContext()
    turn = 0
    # Live fact checks, as in the voice bot: in the background, one at a time.
    fact_lock, fact_checks = asyncio.Lock(), []

    async def check_facts(earlier, doctor, patient):
        async with fact_lock:
            await tracker.check(doctor, patient, earlier)

    while True:
        try:
            text = (await asyncio.to_thread(input, "doctor> ")).strip()
        except EOFError:
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/prompt":
            print(session.system_prompt)
            continue
        if text == "/feelings":
            print(mind.state.values() if mind else "(feelings off for this case)")
            continue
        if text == "/reset":
            context = LLMContext()
            if mind:
                mind.state = FeelingState(mind.case)  # same mind, so the debrief sees it
            if tracker:  # the debrief grades only the dialogue after the reset
                await asyncio.gather(*fact_checks)
                tracker.unlocked.clear()
                tracker.volunteered.clear()
                tracker.evidence.clear()
            print("(conversation reset)")
            continue
        if text == "/flags":
            if safeguard:
                summary = safeguard.summary()
                print(f"\n--- Safeguard Flags ({summary['total_flags']} total) ---")
                if summary['total_flags'] == 0:
                    print("No flags recorded.")
                else:
                    for flag in summary['flagged_questions']:
                        print(f"Turn {flag['turn']}: [{flag['category']}] {flag['reason']}")
                        print(f"  Question: \"{flag['question']}\"")
                print()
            else:
                print("(Safeguarding is disabled)\n")
            continue

        turn += 1
        context.add_message({"role": "user", "content": text})

        # Run LLM and safeguard in parallel (same as voice bot behavior)
        classify_task = None
        if safeguard:
            classify_task = asyncio.create_task(
                safeguard.classify(text, context.get_messages()[:-1], turn)
            )

        call_context = context
        if mind:
            block = await mind.on_doctor_turn(context.get_messages())
            call_context = LLMContext()
            call_context.set_messages(with_state(context.get_messages(), block))
            v = mind.state.values()
            print(f"  (feelings: {', '.join(f'{k} {round(x)}' for k, x in v.items())} | "
                  f"events {', '.join(mind.state.history[-1].events) or '-'})")
        # Same shape as the voice bot: turn -> llm.
        with (
            tracer.start_as_current_span(
                "turn", attributes={"turn.number": turn, "langfuse.session.id": session_id}
            ),
            tracer.start_as_current_span(
                "llm",
                attributes={
                    "gen_ai.request.model": model,
                    # System prompt + dialogue (incl. <current_state>), as in the voice bot's llm spans.
                    "langfuse.observation.input": json.dumps(
                        llm.get_llm_adapter().get_messages_for_logging(call_context)
                    ),
                },
            ) as span,
        ):
            try:
                reply = await llm.run_inference(call_context) or ""
            except Exception as e:  # noqa: BLE001 - surface API/auth errors and keep the session alive
                context.set_messages(context.get_messages()[:-1])
                span.record_exception(e)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                print(f"(LLM error: {e})\n")
                continue
            span.set_attribute("langfuse.observation.output", reply)

        context.add_message({"role": "assistant", "content": reply})
        print(f"patient> {reply}\n")
        if tracker:
            exchange = last_exchange(transcript(context.get_messages()))
            fact_checks.append(asyncio.create_task(check_facts(*exchange)))

        # Wait for classification to finish and show flag if any
        if classify_task:
            try:
                flag = await classify_task
                if flag and flag.category.value != "ok":
                    print(f"[flag: {flag.category.value}, {flag.reason}]")
            except Exception:  # noqa: BLE001
                pass
        print()
    await asyncio.gather(*fact_checks)  # the debrief reads their results
    return context


def main() -> None:
    load_dotenv()
    # Pipecat logs the system prompt, hidden facts included, at DEBUG.
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    parser = argparse.ArgumentParser(description="Text chat with the virtual patient")
    parser.add_argument("--case", default=None)
    parser.add_argument("--personality", default=None)
    args = parser.parse_args()
    asyncio.run(_chat(args.case, args.personality))


if __name__ == "__main__":
    main()
