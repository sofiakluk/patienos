"""The `claude-cli` provider: real Pipecat service + real subprocess, fake `claude`.

The fake CLI replays a stream captured from `claude -p --output-format
stream-json --include-partial-messages` and records its argv, stdin and env.
"""

import json
import stat
import sys
from pathlib import Path

import pytest
from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from patienos.claude_cli import ClaudeCLIClient, ClaudeCLIError, render_messages
from patienos.config import Settings
from patienos.llm import create_llm_service
from patienos.session import build_session

FIXTURE = Path(__file__).parent / "fixtures" / "claude_cli_stream.jsonl"


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    record = tmp_path / "record.json"
    script = tmp_path / "claude"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "argv = sys.argv[1:]\n"
        "sp = argv[argv.index('--system-prompt-file') + 1]\n"
        f"json.dump({{'argv': argv, 'stdin': sys.stdin.read(), 'system': open(sp).read(),"
        f" 'has_api_key': 'ANTHROPIC_API_KEY' in os.environ}}, open({str(record)!r}, 'w'))\n"
        "if os.environ.get('FAKE_CLAUDE_FAIL'):\n"
        "    print(json.dumps({'type': 'result', 'is_error': True, 'result': 'Not logged in'}))\n"
        "    sys.exit(1)\n"
        f"sys.stdout.write(open({str(FIXTURE)!r}).read())\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    return script, record


def _expected_text() -> list[str]:
    chunks = []
    for line in FIXTURE.read_text().splitlines():
        ev = json.loads(line).get("event", {})
        if ev.get("type") == "content_block_delta":
            chunks.append(ev["delta"]["text"])
    return chunks


async def test_streams_cli_tokens_through_pipecat(fake_claude):
    script, record = fake_claude
    settings = Settings(_env_file=None, llm_provider="claude-cli", claude_cli_path=str(script))
    session = build_session(settings)
    llm = create_llm_service(settings, session.system_prompt)

    context = LLMContext()
    context.add_message({"role": "user", "content": "What brings you in today?"})
    down, _ = await run_test(llm, frames_to_send=[LLMContextFrame(context=context)])

    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == _expected_text()

    rec = json.loads(record.read_text())
    assert rec["system"] == session.system_prompt
    assert rec["stdin"] == "What brings you in today?"
    assert not rec["has_api_key"], "CLI must use the claude.ai login, not the API key"
    argv = rec["argv"]
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert argv[argv.index("--effort") + 1] == "low"
    assert argv[argv.index("--tools") + 1] == ""


async def test_run_inference_returns_full_reply(fake_claude):
    script, _ = fake_claude
    settings = Settings(_env_file=None, llm_provider="claude-cli", claude_cli_path=str(script))
    llm = create_llm_service(settings, "You are a patient.")
    context = LLMContext()
    context.add_message({"role": "user", "content": "Hello"})
    assert await llm.run_inference(context) == "".join(_expected_text())


async def test_cli_error_is_raised(fake_claude, monkeypatch):
    script, _ = fake_claude
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", "1")
    client = ClaudeCLIClient(str(script))
    with pytest.raises(ClaudeCLIError, match="Not logged in"):
        await client.create(
            model="m", system="s", stream=False, messages=[{"role": "user", "content": "hi"}]
        )


def test_history_is_rendered_as_transcript():
    prompt = render_messages(
        [
            {"role": "user", "content": "What brings you in?"},
            {"role": "assistant", "content": [{"type": "text", "text": "Chest pain."}]},
            {"role": "user", "content": "Since when?"},
        ]
    )
    assert "Doctor: What brings you in?\n\nPatient: Chest pain." in prompt
    assert prompt.index("Doctor: Since when?") > prompt.index("</conversation_so_far>")


def test_missing_cli_is_reported():
    settings = Settings(
        _env_file=None, llm_provider="claude-cli", claude_cli_path="/nonexistent/claude"
    )
    with pytest.raises(ValueError, match="claude CLI not found"):
        create_llm_service(settings, "x")


@pytest.mark.parametrize("how", ["cancel", "aclose"])
async def test_interrupted_stream_kills_cli(tmp_path, how):
    """Doctor talks over the patient -> the turn is cancelled -> no orphaned CLI."""
    import asyncio
    import os

    pid_file = tmp_path / "pid"
    script = tmp_path / "claude"
    first = FIXTURE.read_text().splitlines()[0]
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        f"print({first!r}, flush=True)\n"
        "time.sleep(30)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    client = ClaudeCLIClient(str(script))
    stream = await client.create(
        model="m", system="s", stream=True, messages=[{"role": "user", "content": "hi"}]
    )

    if how == "aclose":
        await stream.__anext__()
        await stream.aclose()
    else:
        started = asyncio.Event()

        async def consume():
            async for _ in stream:
                started.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
