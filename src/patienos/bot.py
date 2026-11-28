"""Voice pipeline: streaming STT -> LLM (virtual patient) -> streaming TTS.

Every stage streams, so the stages overlap:
  * Deepgram sends interim transcripts while the doctor is still talking; Silero
    VAD and the user-turn logic decide when the doctor has finished.
  * The LLM streams tokens as soon as the turn closes.
  * Cartesia (WebSocket) starts speaking the first sentence while the LLM is
    still writing the rest.
  * When the doctor talks over the patient, the pending LLM and TTS output is
    cancelled, and only what was actually spoken is kept in the context.

Run with:  uv run patienos  (then open http://localhost:7860/client)
"""

from __future__ import annotations

import asyncio
import json

from loguru import logger
from opentelemetry import trace
from opentelemetry.trace import SpanContext
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService, GenerationConfig
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import LLMService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from patienos.appraisal import PatientMind
from patienos.config import Settings, get_settings
from patienos.debrief import run_debrief
from patienos.delivery import DeliveryReader, voice_reader
from patienos.facts import FactTracker, create_fact_llm, last_exchange
from patienos.feelings_processor import FeelingsProcessor
from patienos.investigations import OrderedTest, load_catalogue, order, patient_note
from patienos.llm import create_llm_service
from patienos.safeguard import SafeguardProcessor, create_safeguard
from patienos.session import PatientSession, session_from_body
from patienos.store import ConversationStore, transcript
from patienos.tracing import TypedTurnObserver, init_tracing, session_attributes, under


def base_speed(session) -> float:
    """Case speed (age) times personality speed (e.g. chatty talks faster)."""
    return round((session.case.voice.speed or 1.0) * (session.personality.voice.speed or 1.0), 2)


def create_services(
    settings: Settings, session: PatientSession
) -> tuple[STTService, LLMService, TTSService]:
    if not settings.deepgram_api_key:
        raise ValueError("DEEPGRAM_API_KEY is not set")
    if not settings.cartesia_api_key:
        raise ValueError("CARTESIA_API_KEY is not set")

    stt = DeepgramSTTService(
        api_key=settings.deepgram_api_key,
        settings=DeepgramSTTService.Settings(
            model=settings.deepgram_model,
            language=session.case.language,
        ),
    )

    llm = create_llm_service(settings, session.system_prompt)

    pv = session.personality.voice
    tts_kwargs: dict = {
        # A voice set in the case wins; otherwise one that matches the patient's sex.
        "voice": session.case.voice.cartesia_voice_id
        or (
            settings.cartesia_female_voice_id
            if session.case.patient.sex == "female"
            else settings.cartesia_voice_id
        ),
    }
    speed = base_speed(session)
    if speed != 1.0 or pv.emotion is not None:
        tts_kwargs["generation_config"] = GenerationConfig(speed=speed, emotion=pv.emotion)
    tts = CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(**tts_kwargs),
    )
    return stt, llm, tts


def persist_transcript(assistant_aggregator, context: LLMContext, store, session):
    """Save the whole transcript after every patient reply. Returns the save function."""

    def save():
        store.save_messages(
            session.conversation_id, transcript(context.get_messages()), session.prompt_id
        )

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_reply(aggregator, message):
        save()

    return save


def track_facts(
    assistant_aggregator, context: LLMContext, tracker: FactTracker, send, save, turn_context=None
):
    """After every patient reply, find the facts it revealed and send the fact map.

    Runs in the background so the next turn never waits for the judge. One check
    at a time, so the unlocked list stays in order. `send` posts an RTVI server
    message, `save` stores `tracker.saved()`. `turn_context()` returns the current
    turn's span context: each check is traced under that turn as a `fact_check`
    evaluator, at WARNING level when the patient volunteered a fact.
    """
    lock = asyncio.Lock()
    tasks: set[asyncio.Task] = set()
    tracer = trace.get_tracer("patienos.facts")

    async def check(doctor: str, patient: str, earlier: list[dict], parent: SpanContext | None):
        async with lock:
            with tracer.start_as_current_span(
                "fact_check",
                context=under(parent),
                attributes={
                    "langfuse.observation.type": "evaluator",
                    "langfuse.observation.input": json.dumps({"doctor": doctor, "patient": patient}),
                },
            ) as span:
                try:
                    new = await tracker.update(doctor, patient, earlier)
                except Exception as e:  # noqa: BLE001 - a failed check must not end the call
                    logger.exception("Fact check failed")
                    span.record_exception(e)
                    span.set_attribute("langfuse.observation.level", "ERROR")
                    return
                volunteered = [i for i in new if i in tracker.volunteered]
                span.set_attribute(
                    "langfuse.observation.output",
                    json.dumps([{"id": i, "asked": i not in tracker.volunteered} for i in new]),
                )
                span.set_attribute("langfuse.observation.metadata.volunteered", volunteered)
                if volunteered:  # a leak: the patient said a hidden fact nobody asked for
                    span.set_attribute("langfuse.observation.level", "WARNING")
            if new:
                logger.info(f"Facts revealed: {new} (volunteered: {volunteered})")
                save(tracker.saved())
                await send(tracker.message(new))

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_reply(aggregator, message):
        earlier, doctor, patient = last_exchange(transcript(context.get_messages()))
        if patient:
            # Read now: the turn may have ended by the time the check runs.
            parent = turn_context() if turn_context else None
            task = asyncio.create_task(check(doctor, patient, earlier, parent))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    return tasks


def take_orders(worker: PipelineWorker, context: LLMContext, session, store, settings) -> list:
    """Tests the doctor orders from the screen ("order_test" client requests).

    Each order is answered with its result (only the doctor sees it), saved with
    the conversation and returned in the list for the debrief. The patient only
    hears that a test was ordered: a system note in the context, without a reply.
    """
    catalogue = load_catalogue(settings.investigations_file)
    orders = [OrderedTest.model_validate(o) for o in session.orders]

    @worker.rtvi.event_handler("on_client_message")
    async def on_client_message(rtvi, msg):
        if msg.type != "order_test":
            return
        query = str((msg.data or {}).get("test", ""))
        messages = context.get_messages()
        turn = sum(1 for m in transcript(messages) if m["role"] == "user")
        result = order(session.case, catalogue, query, turn)
        if result is None:
            await rtvi.send_error_response(msg, f"{query!r} is not available in this case.")
            return
        orders.append(result)
        store.save_orders(session.conversation_id, [o.model_dump() for o in orders])
        logger.info(f"Test ordered at turn {turn}: {result.id}")
        # Not before the first message: a leading system message would be taken as
        # the system prompt (see the Anthropic adapter). The patient hasn't met the
        # doctor yet then, so there is nothing to react to anyway.
        if messages:
            await worker.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[{"role": "system", "content": patient_note(result.name)}],
                    run_llm=False,
                )
            )
        await rtvi.send_server_response(msg, result.for_doctor())

    return orders


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    settings = get_settings()
    session = session_from_body(settings, runner_args.body)
    # One conversation can span several connections; Langfuse groups them by it.
    session_id = session.conversation_id
    logger.info(
        f"Conversation {session_id}: case={session.case.case_id} "
        f"personality={session.personality.personality_id} prompt={session.prompt_id} "
        f"resumed_messages={len(session.history)}"
    )

    tracing = init_tracing(settings)
    stt, llm, tts = create_services(settings, session)

    # The system prompt lives in the LLM service settings, so the context only
    # holds the dialogue (the stored one when resuming). The doctor speaks first.
    context = LLMContext(messages=list(session.history))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            # Two spoken words to interrupt the patient, so coughs and "mm-hmm" don't.
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=2)]
            ),
        ),
    )

    # Delivery (patienos.delivery): how the doctor speaks, per turn, from the audio.
    delivery = DeliveryReader()
    tone = voice_reader() if settings.voice_tone else None
    # Feelings (patienos.feelings): appraise each doctor turn, add <current_state>.
    feelings = []
    mind = None
    if settings.feelings and session.case.feelings:
        mind = PatientMind(settings, session.case)
        feelings = [FeelingsProcessor(mind, base_speed=base_speed(session), delivery=delivery)]

    # Safeguard processor runs in parallel, does not delay the patient reply
    safeguard = create_safeguard(settings, session.case, session.personality, session_id)
    safeguard_processor = (
        SafeguardProcessor(safeguard, session_id) if safeguard else None
    )

    pipeline_stages = [
        transport.input(),
        stt,
        *([tone] if tone else []),
        delivery,
        user_aggregator,
    ]
    if safeguard_processor:
        pipeline_stages.append(safeguard_processor)
    pipeline_stages.extend(feelings)
    pipeline_stages.extend([
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ])

    pipeline = Pipeline(pipeline_stages)

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        enable_tracing=tracing,
        conversation_id=session_id,
        additional_span_attributes=session_attributes(
            session_id=session_id,
            case_id=session.case.case_id,
            personality_id=session.personality.personality_id,
            prompt_id=session.prompt_id,
            user_id=session.user_id,
        ),
    )
    store = ConversationStore(settings.conversations_db)
    save = persist_transcript(assistant_aggregator, context, store, session)
    tracker = None
    if settings.facts_tracking:
        tracker = FactTracker(session.case, create_fact_llm(settings), session.unlocked_facts)
        track_facts(
            assistant_aggregator,
            context,
            tracker,
            send=worker.rtvi.send_server_message,
            save=lambda facts: store.save_facts(session.conversation_id, facts),
            turn_context=(
                worker.turn_trace_observer.get_current_turn_context
                if worker.turn_trace_observer
                else None
            ),
        )
    if worker.turn_trace_observer:  # trace the appraisal and safeguard under the current turn
        turn_context = worker.turn_trace_observer.get_current_turn_context
        if mind:
            mind.turn_context = turn_context
        if safeguard_processor:
            safeguard_processor.turn_context = turn_context
    orders = take_orders(worker, context, session, store, settings)
    if worker.turn_tracking_observer:
        worker.add_observer(TypedTurnObserver(worker.turn_tracking_observer))
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    # The conversation span's context, so the post-call debrief joins this trace.
    conversation_trace: dict = {}

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        logger.info("Client ready - waiting for the doctor to start the consultation")
        # shortcut: Pipecat has no public getter and clears it when the call ends;
        # use one if a Pipecat upgrade adds it.
        if ctx := getattr(worker, "_tracing_context", None):
            conversation_trace["ctx"] = ctx.get_conversation_context()
        if tracker:  # the fact map so far, also after a resume
            await rtvi.send_server_message(tracker.message())
        if orders:  # results of tests ordered before a resume
            await rtvi.send_server_message(
                {"type": "orders", "orders": [o.for_doctor() for o in orders]}
            )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Conversation {session_id}: client disconnected")
        await runner.cancel()

    try:
        await runner.run()
    finally:
        save()  # also keeps a doctor line the patient never got to answer

    # The call is over: grade the transcript. Failures must not crash the runner.
    if settings.debrief_enabled:
        try:
            report = await run_debrief(
                settings,
                session.case,
                context.get_messages(),
                session_id=session_id,
                personality_id=session.personality.personality_id,
                feelings=mind.state if mind else None,
                delivery=delivery.meter.close(),
                orders=orders,
                trace_parent=conversation_trace.get("ctx"),
            )
            if report:
                logger.info(f"Debrief ready: /debrief/{session_id}")
        except Exception:  # noqa: BLE001
            logger.exception(f"Session {session_id}: debrief failed")


async def bot(runner_args: RunnerArguments):
    """Entry point discovered by the Pipecat development runner."""
    transport_params = {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    }
    transport = await create_transport(runner_args, transport_params)
    try:
        await run_bot(transport, runner_args)
    except Exception:  # noqa: BLE001 - any setup failure must close the call
        # Without this the browser waits on a dead call, e.g. after an unknown case_id.
        logger.exception("Session failed")
        if conn := getattr(runner_args, "webrtc_connection", None):
            await conn.disconnect()
