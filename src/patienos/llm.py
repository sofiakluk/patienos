"""Provider-agnostic LLM adapter.

The rest of the app asks for "an LLM service for this system prompt" and gets a
Pipecat `LLMService`. Pipecat services already share one conversation format
(`LLMContext`) and one streaming frame protocol, so swapping providers only
means registering another factory here. Nothing in the pipeline, prompt or
tracing code changes.

Reusing Pipecat's provider services (instead of wrapping SDKs ourselves) keeps
token streaming, interruption handling, TTFB metrics and `@traced_llm` spans.

To add a provider, register a factory like `_openai` below.
"""

from __future__ import annotations

from collections.abc import Callable

from pipecat.services.llm_service import LLMService

from patienos.config import Settings

LLMFactory = Callable[[Settings, str], LLMService]

_REGISTRY: dict[str, LLMFactory] = {}


def register(name: str) -> Callable[[LLMFactory], LLMFactory]:
    def deco(fn: LLMFactory) -> LLMFactory:
        _REGISTRY[name] = fn
        return fn

    return deco


def available_providers() -> list[str]:
    return sorted(_REGISTRY)


def create_llm_service(settings: Settings, system_prompt: str) -> LLMService:
    try:
        factory = _REGISTRY[settings.llm_provider]
    except KeyError:
        raise ValueError(
            f"Unknown LLM provider {settings.llm_provider!r}. "
            f"Available: {available_providers()}"
        ) from None
    llm = factory(settings, system_prompt)

    # The traced `llm` input is built from this; Pipecat leaves out the system
    # prompt (it lives in the service settings), so each Langfuse call would show
    # only the dialogue. Prepend it so every call shows the full request.
    adapter = llm.get_llm_adapter()
    dialogue = adapter.get_messages_for_logging
    adapter.get_messages_for_logging = lambda context: [
        {"role": "system", "content": system_prompt},
        *dialogue(context),
    ]
    return llm


def _anthropic_settings(settings: Settings, system_prompt: str):
    from pipecat.services.anthropic.llm import AnthropicLLMService

    kwargs: dict = {
        "model": settings.llm_model,
        "system_instruction": system_prompt,
        "max_tokens": settings.llm_max_tokens,
        # The system prompt is identical on every turn of a session, so caching
        # it cuts input cost and time to first token from the second turn on.
        "enable_prompt_caching": True,
    }
    # Never send temperature/top_p: current Claude models reject non-default values.
    if settings.llm_effort:
        kwargs["effort"] = settings.llm_effort
    if settings.llm_thinking:
        kwargs["thinking"] = AnthropicLLMService.ThinkingConfig(type=settings.llm_thinking)
    return AnthropicLLMService.Settings(**kwargs)


@register("anthropic")
def _anthropic(settings: Settings, system_prompt: str) -> LLMService:
    from pipecat.services.anthropic.llm import AnthropicLLMService

    if not settings.anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set")

    return AnthropicLLMService(
        api_key=settings.anthropic_api_key,
        settings=_anthropic_settings(settings, system_prompt),
    )


@register("openai")
def _openai(settings: Settings, system_prompt: str) -> LLMService:
    """Any OpenAI-compatible Chat Completions API, picked by LLM_BASE_URL."""
    from pipecat.services.openai.llm import OpenAILLMService

    # Required: without it the OpenAI client would send OPENAI_API_KEY to LLM_BASE_URL.
    if not settings.llm_api_key:
        raise ValueError("LLM_API_KEY is not set")

    return OpenAILLMService(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url or None,
        settings=OpenAILLMService.Settings(
            model=settings.llm_model,
            system_instruction=system_prompt,
            max_completion_tokens=settings.llm_max_tokens,
        ),
    )


@register("claude-cli")
def _claude_cli(settings: Settings, system_prompt: str) -> LLMService:
    """Dev stopgap: the same Pipecat service, backed by the logged-in `claude` CLI.

    Uses the claude.ai plan instead of an API key. See patienos.claude_cli.
    """
    import shutil

    from pipecat.services.anthropic.llm import AnthropicLLMService

    from patienos.claude_cli import ClaudeCLIClient

    if not shutil.which(settings.claude_cli_path):
        raise ValueError(
            f"claude CLI not found ({settings.claude_cli_path!r}); install Claude Code "
            "and run `claude` once to log in, or set CLAUDE_CLI_PATH"
        )
    return AnthropicLLMService(
        api_key="unused-claude-cli",
        client=ClaudeCLIClient(settings.claude_cli_path),
        settings=_anthropic_settings(settings, system_prompt),
    )
