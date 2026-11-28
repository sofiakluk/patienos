"""Zero-latency safeguarding classifier for doctor questions.

Runs in PARALLEL with the patient LLM, never on the critical path that produces
the patient's reply. Flags inappropriate, off-task, or character-breaking questions
for instructor review, without blocking or delaying the patient's response.
"""

from __future__ import annotations

import asyncio
import json
from enum import StrEnum
from html import escape
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from loguru import logger
from opentelemetry import trace
from pipecat.frames.frames import LLMContextFrame, LLMMessagesAppendFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pydantic import BaseModel

from patienos.config import Settings
from patienos.models import PatientCase, Personality
from patienos.tracing import under


class FlagCategory(StrEnum):
    """Categories for doctor question classification."""

    ok = "ok"
    off_task = "off_task"
    unprofessional = "unprofessional"
    harassment = "harassment"
    sim_break = "sim_break"


class QuestionFlag(BaseModel):
    """A flagged doctor question with classification."""

    category: FlagCategory
    reason: str
    turn: int
    question: str


def build_classifier_prompt(
    case: PatientCase, personality: Personality, history: list[dict], question: str
) -> str:
    """Build the classifier prompt, excluding hidden facts and instructor_only."""
    template_dir = Path(__file__).parent / "prompts"
    jinja_env = Environment(
        loader=FileSystemLoader(template_dir), autoescape=select_autoescape()
    )
    template = jinja_env.get_template("safeguard_classifier.j2")

    return template.render(
        setting=case.setting,
        age=case.patient.age,
        sex=case.patient.sex,
        chief_complaint=case.presenting_complaint.chief_complaint,
        personality=personality.name,
        history=history[-4:],  # Last ~4 turns for context
        question=question,
    )


class SessionFlags:
    """Tracks all flags for a session."""

    def __init__(self):
        self.all_flags: list[QuestionFlag] = []

    def add(self, flag: QuestionFlag):
        """Add a flag to the session."""
        self.all_flags.append(flag)

    def summary(self) -> dict[str, Any]:
        """Return a summary of all flags for end-of-session reporting."""
        # Exclude "ok" from counts
        flagged = [f for f in self.all_flags if f.category != FlagCategory.ok]

        counts = {cat.value: 0 for cat in FlagCategory if cat != FlagCategory.ok}
        for flag in flagged:
            counts[flag.category.value] += 1

        return {
            "total_flags": len(flagged),
            "by_category": counts,
            "flagged_questions": [
                {
                    "turn": f.turn,
                    "category": f.category.value,
                    "reason": f.reason,
                    "question": f.question,
                }
                for f in flagged
            ],
        }


class Safeguard:
    """Parallel safeguarding classifier using Claude via CLI or API.

    Classifies each doctor question without blocking the patient's reply.
    Uses forced tool call for structured output on the pinned anthropic SDK.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float,
        case: PatientCase,
        personality: Personality,
        client=None,
    ):
        """
        Args:
            api_key: Anthropic API key (unused if client provided)
            model: Model name for classification
            timeout: Timeout in seconds
            case: Patient case for context
            personality: Personality for context
            client: Optional injectable client for testing (fake or real AsyncAnthropic)
        """
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.case = case
        self.personality = personality
        self._client = client
        self._turn = 0
        self.session_flags = SessionFlags()

    def _get_client(self):
        """Get or create the Anthropic client."""
        if self._client is not None:
            return self._client

        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=self.api_key)
        return self._client

    async def classify(
        self, question: str, history: list[dict], turn: int | None = None, parent=None
    ) -> QuestionFlag | None:
        """`_classify`, traced as a `safeguard` guardrail span (child of `parent`, a context)."""
        with trace.get_tracer("patienos.safeguard").start_as_current_span(
            "safeguard",
            context=parent,
            attributes={
                "langfuse.observation.type": "guardrail",
                "gen_ai.request.model": self.model,
                "langfuse.observation.input": question,
            },
        ) as span:
            flag = await self._classify(question, history, turn)
            if flag is None:  # _classify already logged why
                span.set_attribute("langfuse.observation.level", "ERROR")
                return None
            span.set_attribute(
                "langfuse.observation.output",
                json.dumps({"category": flag.category.value, "reason": flag.reason}),
            )
            span.set_attribute("safeguard.category", flag.category.value)
            span.set_attribute("safeguard.reason", flag.reason)
            if flag.category != FlagCategory.ok:
                span.set_attribute("langfuse.observation.level", "WARNING")
            return flag

    async def _classify(
        self, question: str, history: list[dict], turn: int | None = None
    ) -> QuestionFlag | None:
        """Classify a doctor question. Returns None on any error or timeout.

        Args:
            question: The doctor's current question
            history: Recent dialogue history (list of {role, content})
            turn: Optional turn number for tracking

        Returns:
            QuestionFlag if classified, None on error/timeout (never raises)
        """
        client = self._get_client()
        if client is None:
            return None

        self._turn = turn if turn is not None else self._turn + 1

        try:
            prompt = build_classifier_prompt(self.case, self.personality, history, question)

            # Check if this is a ClaudeCLIClient (doesn't support tools)
            is_cli_client = hasattr(client, "beta") and hasattr(client.beta, "messages")

            # Use forced tool call for structured output (API only)
            async def _call():
                # Handle both AsyncAnthropic (client.messages) and ClaudeCLIClient (client.beta.messages)
                messages_api = getattr(client, "messages", None)
                if messages_api is None:
                    messages_api = client.beta.messages

                if is_cli_client:
                    # CLI doesn't support tools, ask for structured text output
                    text_prompt = (
                        prompt
                        + '\n\nRespond with ONLY a JSON object in this exact format:\n'
                        + '{"category": "ok|off_task|unprofessional|harassment|sim_break", "reason": "one sentence addressed to the doctor as you"}'
                    )
                    response = await messages_api.create(
                        model=self.model,
                        max_tokens=200,
                        messages=[{"role": "user", "content": text_prompt}],
                    )
                else:
                    # API supports tool calls
                    tool = {
                        "name": "classify_question",
                        "description": "Classify the doctor's question into a category",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "category": {
                                    "type": "string",
                                    "enum": [c.value for c in FlagCategory],
                                    "description": "The classification category",
                                },
                                "reason": {
                                    "type": "string",
                                    "description": "One sentence explaining the classification, addressed to the doctor as \"you\" (e.g. \"You asked for a recipe, which is unrelated to the consultation.\")",
                                },
                            },
                            "required": ["category", "reason"],
                        },
                    }
                    response = await messages_api.create(
                        model=self.model,
                        max_tokens=200,
                        messages=[{"role": "user", "content": prompt}],
                        tools=[tool],
                        tool_choice={"type": "tool", "name": "classify_question"},
                    )
                return response

            response = await asyncio.wait_for(_call(), timeout=self.timeout)

            # Extract the result
            if is_cli_client:
                # Parse JSON from text response
                import re

                text = ""
                for block in response.content:
                    if block.type == "text":
                        text += block.text

                # Try to extract JSON
                json_match = re.search(r"\{[^}]+\}", text)
                if json_match:
                    result = json.loads(json_match.group(0))
                    category = FlagCategory(result["category"])
                    flag = QuestionFlag(
                        category=category,
                        reason=result["reason"],
                        turn=self._turn,
                        question=question,
                    )
                    self.session_flags.add(flag)
                    return flag
                else:
                    logger.warning(f"Safeguard: could not parse JSON from CLI response: {text[:100]}")
                    return None
            else:
                # Extract tool call result from API
                for block in response.content:
                    if block.type == "tool_use" and block.name == "classify_question":
                        result = block.input
                        category = FlagCategory(result["category"])
                        flag = QuestionFlag(
                            category=category,
                            reason=result["reason"],
                            turn=self._turn,
                            question=question,
                        )
                        self.session_flags.add(flag)
                        return flag

                logger.warning("Safeguard: no tool call in response")
                return None

        except asyncio.TimeoutError:
            logger.warning(f"Safeguard classification timed out after {self.timeout}s")
            return None
        except Exception as e:  # noqa: BLE001 - never raise into the pipeline
            logger.warning(f"Safeguard classification failed: {e}")
            return None

    def summary(self) -> dict[str, Any]:
        """Return a summary of all flags for end-of-session reporting."""
        return self.session_flags.summary()


def create_safeguard(
    settings: Settings, case: PatientCase, personality: Personality, session_id: str
) -> Safeguard | None:
    """Factory for creating a Safeguard instance, or None if disabled/unavailable."""
    if not settings.safeguard_enabled:
        return None

    # Use claude-cli if that's the main provider
    if settings.llm_provider == "claude-cli":
        import shutil

        from patienos.claude_cli import ClaudeCLIClient

        if not shutil.which(settings.claude_cli_path):
            logger.info("Safeguarding disabled: claude CLI not found")
            return None

        client = ClaudeCLIClient(settings.claude_cli_path)
        return Safeguard(
            api_key="unused-claude-cli",
            model=settings.safeguard_model,
            timeout=settings.safeguard_timeout_s,
            case=case,
            personality=personality,
            client=client,
        )

    # Otherwise use API key
    if not settings.anthropic_api_key:
        logger.info(
            "Safeguarding disabled: ANTHROPIC_API_KEY not set "
            f"(LLM_PROVIDER={settings.llm_provider})"
        )
        return None

    return Safeguard(
        api_key=settings.anthropic_api_key,
        model=settings.safeguard_model,
        timeout=settings.safeguard_timeout_s,
        case=case,
        personality=personality,
    )


class SafeguardProcessor(FrameProcessor):
    """Pipecat processor that runs safeguard classification in parallel.

    Placed between user_aggregator and llm in the pipeline. Pushes every frame
    downstream immediately, then starts classification as a background task.
    """

    def __init__(self, safeguard: Safeguard, session_id: str):
        super().__init__()
        self.safeguard = safeguard
        self.session_id = session_id
        self.turn_context = None  # () -> SpanContext of the current turn, set by bot.py
        # The user aggregator can push the same context more than once (for
        # example after an interruption); classify each doctor message once.
        self._last_classified: tuple[int, str] | None = None

    @staticmethod
    def _text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):  # content blocks
            return " ".join(
                b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
            )
        return ""

    def _doctor_question(self, frame) -> tuple[str, list[dict]] | None:
        """The doctor's new question and the history before it, or None."""
        if isinstance(frame, LLMContextFrame):
            # What the voice pipeline sends: the whole context, ending in the doctor's turn.
            messages = frame.context.get_messages()
            if not messages or messages[-1].get("role") != "user":
                return None
            key = (len(messages), self._text(messages[-1].get("content")))
            if key == self._last_classified:
                return None
            self._last_classified = key
            return key[1], messages[:-1]
        if isinstance(frame, LLMMessagesAppendFrame):
            messages = getattr(frame, "messages", [])
            if messages and messages[-1].get("role") == "user":
                return self._text(messages[-1].get("content")), []
        return None

    async def process_frame(self, frame, direction: FrameDirection):
        """Process a frame: push immediately, then classify in background."""
        await super().process_frame(frame, direction)
        # CRITICAL: Push frame FIRST, before any classification starts
        await self.push_frame(frame, direction)

        found = self._doctor_question(frame)
        if found and found[0].strip():
            question, history = found
            # Trace the check under the current turn (Pipecat tasks have no current span).
            parent = under(self.turn_context()) if self.turn_context else None
            self.create_task(self._classify_and_flag(question, history, parent))

    async def _classify_and_flag(self, question: str, history: list[dict], parent=None):
        """Background task: classify and handle the flag."""
        start_time = asyncio.get_event_loop().time()
        try:
            flag = await self.safeguard.classify(question, history, parent=parent)
            latency = asyncio.get_event_loop().time() - start_time

            if flag:
                logger.info(
                    f"Safeguard: {flag.category.value} - {flag.reason} "
                    f"(turn {flag.turn}, {latency:.2f}s)"
                )

                # Send RTVI server message for non-ok flags
                if flag.category != FlagCategory.ok:
                    try:
                        await self.push_frame(
                            RTVIServerMessageFrame(
                                data={
                                    "type": "safeguard_flag",
                                    "category": flag.category.value,
                                    "reason": flag.reason,
                                    "turn": flag.turn,
                                    "question": flag.question,
                                }
                            ),
                            FrameDirection.DOWNSTREAM,
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f"Could not send RTVI message: {e}")
        except Exception as e:  # noqa: BLE001 - never crash the pipeline
            logger.error(f"Safeguard classification task failed: {e}")
