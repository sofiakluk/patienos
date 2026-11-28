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

import uuid

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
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
from pipecat.workers.runner import WorkerRunner

from patienos.appraisal import PatientMind
from patienos.config import Settings, get_settings
from patienos.feelings_processor import FeelingsProcessor
from patienos.llm import create_llm_service
from patienos.session import PatientSession, session_from_body
from patienos.tracing import TypedTurnObserver, init_tracing, session_attributes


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
        # The case can pick a voice that fits the patient's age and sex.
        "voice": session.case.voice.cartesia_voice_id or settings.cartesia_voice_id,
    }
    speed = base_speed(session)
    if speed != 1.0 or pv.emotion is not None:
        tts_kwargs["generation_config"] = GenerationConfig(speed=speed, emotion=pv.emotion)
    tts = CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(**tts_kwargs),
    )
    return stt, llm, tts


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    settings = get_settings()
    session = session_from_body(settings, runner_args.body)
    session_id = getattr(runner_args, "session_id", None) or str(uuid.uuid4())
    logger.info(
        f"Session {session_id}: case={session.case.case_id} "
        f"personality={session.personality.personality_id} prompt={session.prompt_id}"
    )

    tracing = init_tracing(settings)
    stt, llm, tts = create_services(settings, session)

    # The system prompt lives in the LLM service settings, so the context only
    # holds the dialogue. The doctor speaks first, as in a real consultation.
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    # Feelings (patienos.feelings): appraise each doctor turn, add <current_state>.
    feelings = []
    if settings.feelings and session.case.feelings:
        feelings = [FeelingsProcessor(PatientMind(settings, session.case),
                                      base_speed=base_speed(session))]

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            *feelings,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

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
    if worker.turn_tracking_observer:
        worker.add_observer(TypedTurnObserver(worker.turn_tracking_observer))
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        logger.info("Client ready - waiting for the doctor to start the consultation")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Session {session_id}: client disconnected")
        await runner.cancel()

    await runner.run()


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
