"""Dev-only Claude backend: the local `claude` CLI, logged in with a claude.ai plan.

A stopgap until there is an `ANTHROPIC_API_KEY`. `ClaudeCLIClient` stands in for
the `AsyncAnthropic` client inside Pipecat's stock `AnthropicLLMService`, so
streaming, interruptions, TTFB metrics and `llm` tracing spans stay unchanged.

Each request runs one headless `claude -p` process:

* `--output-format stream-json --include-partial-messages` prints the raw
  Anthropic stream events (`message_start`, `content_block_delta`, ...). They are
  passed to Pipecat as attribute objects, just like the SDK would yield them.
* The CLI keeps its own history only through `--resume`, which would drift from
  Pipecat's context (interruptions truncate what the patient "said"). So every
  request is stateless: earlier turns are rendered as a transcript on stdin.
* Tools, MCP servers, slash commands and user/project settings (hooks, plugins,
  CLAUDE.md) are switched off, and the process runs in an empty directory, so
  the patient sees little besides our system prompt. The CLI still adds a few
  hundred tokens of environment context; the prompt's stay-in-character rules
  cover that.
* `ANTHROPIC_API_KEY` is removed from the child's environment, so the CLI uses
  its claude.ai login, not the API key, even after the key is added to `.env`.

Cost: ~0.2-2 s extra per turn for the process start, and usage counts against
the plan's limits. Fine for text chat and trying things out; switch to
`LLM_PROVIDER=anthropic` for real voice latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from loguru import logger

_ROLE_LABELS = {"user": "Doctor", "assistant": "Patient"}
_USAGE_DEFAULTS = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
    "output_tokens_details": None,
}
_STREAM_LIMIT = 16 * 1024 * 1024  # one JSON line can hold a whole message


class ClaudeCLIError(RuntimeError):
    pass


def _ns(value: Any) -> Any:
    """JSON -> nested SimpleNamespace, so `event.delta.text` works like SDK objects.

    Missing attributes must stay missing: Pipecat routes deltas with
    `hasattr(delta, "text" / "partial_json" / "thinking")`.
    """
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_ns(v) for v in value]
    return value


def _event(raw: dict) -> SimpleNamespace:
    # Pipecat reads these usage fields as plain attributes.
    if raw.get("type") == "message_start":
        raw["message"]["usage"] = {**_USAGE_DEFAULTS, **(raw["message"].get("usage") or {})}
    elif raw.get("type") == "message_delta":
        raw["usage"] = {**_USAGE_DEFAULTS, **(raw.get("usage") or {})}
    return _ns(raw)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def system_text(system: Any) -> str:
    """The `system` param is a string or a list of text blocks (with cache_control)."""
    if not system or not isinstance(system, (str, list)):
        return ""
    return _text(system)


def render_messages(messages: list[dict]) -> str:
    """Anthropic `messages` -> one prompt for a stateless `claude -p` call.

    A single doctor turn is sent as is. Longer dialogues become a transcript,
    with the doctor's latest line last.
    """
    turns = [(m["role"], _text(m["content"]).strip()) for m in messages]
    turns = [(r, t) for r, t in turns if t]
    if not turns:
        raise ClaudeCLIError("no message text to send")
    if len(turns) == 1 and turns[0][0] == "user":
        return turns[0][1]

    *history, (last_role, last_text) = turns
    lines = [f"{_ROLE_LABELS.get(r, r)}: {t}" for r, t in history]
    return (
        "<conversation_so_far>\n"
        + "\n\n".join(lines)
        + "\n</conversation_so_far>\n\n"
        + f"{_ROLE_LABELS.get(last_role, last_role)}: {last_text}\n\n"
        + "Reply as the patient to the doctor's last line. "
        + "Output only the patient's spoken words, with no speaker label."
    )


class ClaudeCLIClient:
    """Duck-types the `client.beta.messages.create(**params)` call Pipecat makes."""

    def __init__(self, claude_path: str = "claude"):
        self.claude_path = claude_path
        self._workdir = Path(tempfile.mkdtemp(prefix="patienos-claude-cli-"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def build_command(self, params: dict) -> tuple[list[str], str]:
        prompt_file = self._workdir / "system_prompt.txt"
        prompt_file.write_text(system_text(params.get("system")), encoding="utf-8")
        cmd = [
            self.claude_path,
            "-p",
            "--output-format", "stream-json",
            "--include-partial-messages",
            "--verbose",  # required by stream-json in print mode
            "--system-prompt-file", str(prompt_file),
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--exclude-dynamic-system-prompt-sections",
            "--no-session-persistence",
            "--model", params["model"],
        ]  # fmt: skip
        effort = (params.get("output_config") or {}).get("effort")
        if effort:
            cmd += ["--effort", effort]
        # max_tokens, thinking, betas and cache_control have no CLI equivalent.
        return cmd, render_messages(params["messages"])

    async def create(self, **params: Any) -> Any:
        cmd, prompt = self.build_command(params)
        if params.get("stream"):
            return self._stream(cmd, prompt)
        return await self._complete(cmd, prompt)

    async def _events(self, cmd: list[str], prompt: str) -> AsyncIterator[dict]:
        """Run the CLI and yield every JSON line it prints. Always reaps the process."""
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self._workdir,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_LIMIT,
        )
        try:
            assert proc.stdin and proc.stdout and proc.stderr
            proc.stdin.write(prompt.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            result = None
            async for line in proc.stdout:
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug(f"claude-cli: non-JSON output: {line[:200]!r}")
                    continue
                if msg.get("type") == "result":
                    result = msg
                yield msg
            rc = await proc.wait()
            if result is None or result.get("is_error") or rc != 0:
                stderr = (await proc.stderr.read()).decode(errors="replace").strip()
                detail = (result or {}).get("result") or stderr or f"exit code {rc}"
                raise ClaudeCLIError(f"claude CLI failed: {detail}")
        finally:
            if proc.returncode is None:  # cancelled mid-stream (e.g. doctor interrupted)
                proc.kill()
                await proc.wait()

    async def _stream(self, cmd: list[str], prompt: str) -> AsyncIterator[SimpleNamespace]:
        # aclosing: if the consumer stops early, the CLI process is killed now,
        # not whenever the inner generator gets garbage collected.
        async with contextlib.aclosing(self._events(cmd, prompt)) as events:
            async for msg in events:
                if msg.get("type") == "stream_event":
                    yield _event(msg["event"])

    async def _complete(self, cmd: list[str], prompt: str) -> SimpleNamespace:
        text, stop_reason = "", None
        async for msg in self._events(cmd, prompt):
            if msg.get("type") == "result":
                text = msg.get("result") or ""
                stop_reason = msg.get("stop_reason")
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason=stop_reason,
            stop_details=None,
        )
