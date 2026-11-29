"""Tests for OpenAI/Anthropic wire formats, Scripted, Recording/Replay, and LocalRuleGuided providers."""

from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent_v2.models import LLMResponse, Message, TokenUsage, ToolCall, ToolSpec
from coding_agent_v2.providers import (
    AnthropicCompatibleProvider,
    OpenAICompatibleProvider,
    RecordingProvider,
    ReplayProvider,
    ScriptedProvider,
)


def _tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="read_file",
            kind="read_only",
            description="Read file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    ]


def test_openai_compatible_wire_format_roundtrip_offline() -> None:
    captured: dict[str, object] = {}

    def fake_transport(url: str, headers: dict[str, str], payload: dict[str, object]) -> dict[str, object]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "Let me read the file.",
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "app.py"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 11},
        }

    provider = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="test-key",
        base_url="https://example.invalid/v1",
        transport=fake_transport,
    )
    resp = provider.complete(
        system_prompt="Be concise.",
        messages=[Message(role="user", content="Check app.py")],
        tools=_tools(),
    )

    assert captured["url"] == "https://example.invalid/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert resp.content == "Let me read the file."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "app.py"}
    assert resp.usage.prompt_tokens == 42
    assert resp.usage.completion_tokens == 11


def test_anthropic_compatible_wire_format_roundtrip_offline() -> None:
    captured: dict[str, object] = {}

    def fake_transport(url: str, headers: dict[str, str], payload: dict[str, object]) -> dict[str, object]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Inspecting file."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "app.py"},
                },
            ],
            "usage": {"input_tokens": 55, "output_tokens": 19},
        }

    provider = AnthropicCompatibleProvider(
        model="claude-3-5-sonnet-20241022",
        api_key="anth-key",
        base_url="https://example.invalid",
        enable_prompt_cache=True,
        transport=fake_transport,
    )
    resp = provider.complete(
        system_prompt="Static prefix.",
        messages=[
            Message(role="user", content="Inspect app.py"),
            Message(role="tool", content="print(1)", tool_call_id="toolu_0", tool_name="read_file"),
        ],
        tools=_tools(),
    )

    assert captured["url"] == "https://example.invalid/v1/messages"
    assert captured["headers"]["x-api-key"] == "anth-key"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    sys_field = captured["payload"]["system"]
    assert isinstance(sys_field, list)
    assert sys_field[0]["cache_control"] == {"type": "ephemeral"}
    assert resp.tool_calls[0].id == "toolu_1"
    assert resp.tool_calls[0].arguments == {"path": "app.py"}
    assert resp.usage.total_tokens == 74


def test_recording_and_replay_provider_roundtrip(tmp_path: Path) -> None:
    scripted = ScriptedProvider(
        [
            LLMResponse(
                content="Reading file",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
                usage=TokenUsage(prompt_tokens=20, completion_tokens=8),
            ),
            LLMResponse(
                content="Done",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=30, completion_tokens=5),
            ),
        ]
    )
    recorder = RecordingProvider(scripted)
    r1 = recorder.complete(
        system_prompt="sys",
        messages=[Message(role="user", content="hi")],
        tools=_tools(),
        prompt_text="PROMPT-1",
    )
    r2 = recorder.complete(
        system_prompt="sys",
        messages=[Message(role="user", content="hi")],
        tools=_tools(),
        prompt_text="PROMPT-2",
    )
    record_file = tmp_path / "recording.json"
    recorder.save(record_file)

    replayer = ReplayProvider.from_file(record_file, strict_prompt_hash=True)
    rr1 = replayer.complete(
        system_prompt="sys",
        messages=[Message(role="user", content="hi")],
        tools=_tools(),
        prompt_text="PROMPT-1",
    )
    rr2 = replayer.complete(
        system_prompt="sys",
        messages=[Message(role="user", content="hi")],
        tools=_tools(),
        prompt_text="PROMPT-2",
    )
    assert rr1.tool_calls[0].name == r1.tool_calls[0].name
    assert rr2.content == r2.content

    # Hash mismatch should raise when strict_prompt_hash=True
    replayer2 = ReplayProvider.from_file(record_file, strict_prompt_hash=True)
    with pytest.raises(ValueError, match="prompt_hash mismatch"):
        replayer2.complete(
            system_prompt="sys",
            messages=[],
            tools=_tools(),
            prompt_text="DIFFERENT-PROMPT",
        )
