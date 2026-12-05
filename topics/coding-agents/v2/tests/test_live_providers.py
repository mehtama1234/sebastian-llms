"""Unit, adversarial, and cross-layer tests for coding_agent_v2.live_providers."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from coding_agent_v2.live_providers import (
    AnthropicLiveAdapter,
    HTTPTransportResponse,
    LocalOpenAICompatibleAdapter,
    OfflineMockTransport,
    OpenAILiveAdapter,
    ProviderUsageEnvelope,
    create_live_provider,
)
from coding_agent_v2.models import Message, ToolSpec

_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"
_STDLIB_NAMES = set(sys.stdlib_module_names) | {"coding_agent_v2"}


def _top_level_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


def test_live_providers_pure_stdlib_only() -> None:
    imports = _top_level_imports(_SRC_DIR / "live_providers.py")
    third_party = imports - _STDLIB_NAMES
    assert not third_party, f"Non-stdlib imports found in live_providers.py: {third_party}"


def test_openai_live_adapter_parses_cached_tokens_headers_and_payload_bytes() -> None:
    mock_transport = OfflineMockTransport(
        responses=[
            {
                "id": "chatcmpl-1",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Checking file",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "app.py"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 85,
                    "prompt_tokens_details": {"cached_tokens": 900},
                },
            }
        ],
        default_headers={
            "x-request-id": "req_openai_01",
            "x-ratelimit-remaining-tokens": "99000",
        },
    )
    adapter = OpenAILiveAdapter(
        model="gpt-4o-mini",
        api_key="sk-proj-test1234567890abcdef",
        transport=mock_transport,
    )
    tools = [
        ToolSpec(name="read_file", kind="read_only", description="Read a file"),
        ToolSpec(name="run_command", kind="command", description="Run shell command"),
    ]
    resp = adapter.complete(
        system_prompt="You are a careful engineer.",
        messages=[Message(role="user", content="Read app.py")],
        tools=tools,
    )

    assert resp.content == "Checking file"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "app.py"}
    assert resp.usage.prompt_tokens == 1200
    assert resp.usage.completion_tokens == 85
    assert resp.usage.cache_read_tokens == 900
    assert resp.usage.cache_write_tokens == 0
    assert resp.usage.payload_bytes > 0
    assert len(adapter.usage_envelopes) == 1
    env = adapter.usage_envelopes[0]
    assert env.uncached_input_tokens == 300
    assert env.headers["x-request-id"] == "req_openai_01"
    assert mock_transport.captured_requests[0]["headers"]["Authorization"] == "Bearer sk-proj-test1234567890abcdef"


def test_anthropic_live_adapter_sums_uncached_plus_cache_read_plus_cache_write() -> None:
    mock_transport = OfflineMockTransport(
        responses=[
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [
                    {"type": "text", "text": "Patching symbol"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "patch_python_symbol",
                        "input": {"path": "pricing.py", "symbol": "apply_tax"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {
                    "input_tokens": 250,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 150,
                    "output_tokens": 120,
                },
            }
        ],
        default_headers={"anthropic-ratelimit-tokens-remaining": "80000"},
    )
    adapter = AnthropicLiveAdapter(
        model="claude-3-5-sonnet-20241022",
        api_key="sk-ant-test1234567890abcdef",
        enable_prompt_cache=True,
        transport=mock_transport,
    )
    resp = adapter.complete(
        system_prompt="System instructions",
        messages=[Message(role="user", content="Fix pricing.py")],
        tools=[ToolSpec(name="patch_python_symbol", kind="file_edit", description="Patch symbol")],
    )

    # Anthropic input_tokens is uncached; total = 250 + 800 + 150 = 1200
    assert resp.usage.prompt_tokens == 1200
    assert resp.usage.cache_read_tokens == 800
    assert resp.usage.cache_write_tokens == 150
    assert resp.usage.completion_tokens == 120
    assert resp.usage.payload_bytes > 0
    assert resp.usage.to_dict()["cache_read_tokens"] == 800
    assert resp.usage.to_dict()["cache_write_tokens"] == 150
    assert adapter.usage_envelopes[0].uncached_input_tokens == 250

    sent_payload = mock_transport.captured_requests[0]["payload"]
    assert isinstance(sent_payload["system"], list)
    assert sent_payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert mock_transport.captured_requests[0]["headers"]["x-api-key"] == "sk-ant-test1234567890abcdef"


def test_local_ollama_and_vllm_adapters_and_factory() -> None:
    ollama_transport = OfflineMockTransport(
        responses=[
            {
                "id": "ollama-1",
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "prompt_eval_count": 400,
                "eval_count": 40,
                "cached_tokens": 200,
            }
        ]
    )
    ollama = create_live_provider(
        "local_ollama",
        model="qwen2.5-coder:7b",
        api_key="none",
        transport=ollama_transport,
    )
    assert isinstance(ollama, LocalOpenAICompatibleAdapter)
    resp = ollama.complete(
        system_prompt="Local test",
        messages=[Message(role="user", content="Hi")],
        tools=[],
    )
    assert resp.usage.prompt_tokens == 400
    assert resp.usage.completion_tokens == 40
    assert resp.usage.cache_read_tokens == 200
    assert "Authorization" not in ollama_transport.captured_requests[0]["headers"]

    vllm = create_live_provider("local_vllm", model="llama-3.1-8b", transport=OfflineMockTransport([]))
    assert vllm.provider_kind == "local_vllm"
    assert vllm.base_url == "http://127.0.0.1:8000/v1"

    with pytest.raises(ValueError, match="Unsupported live provider kind"):
        create_live_provider("unknown_provider")  # type: ignore[arg-type]


def test_live_adapter_http_error_raises_value_error() -> None:
    err_transport = OfflineMockTransport(
        responses=[
            HTTPTransportResponse(
                status_code=429,
                headers={"retry-after": "2"},
                body={"error": {"message": "Rate limit exceeded"}},
                request_payload_bytes=120,
                response_payload_bytes=45,
            )
        ]
    )
    adapter = OpenAILiveAdapter(model="gpt-4o-mini", transport=err_transport)
    with pytest.raises(ValueError, match="status=429"):
        adapter.complete(
            system_prompt="sys",
            messages=[Message(role="user", content="hi")],
            tools=[],
        )


def test_provider_usage_envelope_invariants_and_harness_tax_tracer_integration() -> None:
    env = ProviderUsageEnvelope(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        input_tokens=1500,
        output_tokens=180,
        cache_read_tokens=1000,
        cache_write_tokens=200,
        payload_bytes=4096,
        response_payload_bytes=512,
        turn_index=0,
    )
    # Even if caller passes oversized unused_tool_schema_tokens, record clamps safely
    rec = env.to_harness_tax_record(
        prefix_tokens=900,
        unused_tool_schema_tokens=5000,
        subagent_calls=1,
    )
    assert rec["unused_tool_schema_tokens"] <= rec["prefix_tokens"]
    assert rec["cache_read_tokens"] + rec["cache_write_tokens"] <= (
        rec["prefix_tokens"] + rec["accumulated_context_tokens"]
    )

    # Cross-layer integration with inference_systems_lab.HarnessTaxTracer
    isl_src = (
        Path(__file__).resolve().parents[3]
        / "inference-systems-lab"
        / "code"
        / "src"
    )
    if isl_src.exists() and str(isl_src) not in sys.path:
        sys.path.insert(0, str(isl_src))

    from inference_systems_lab.harness_tax import HarnessTaxTracer

    mock_transport = OfflineMockTransport(
        responses=[
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [{"type": "text", "text": "Done"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 300,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 100,
                    "output_tokens": 90,
                },
            }
        ]
    )
    adapter = AnthropicLiveAdapter(
        model="claude-3-5-sonnet-20241022",
        api_key="sk-ant-test-cross-layer-99999999",
        transport=mock_transport,
    )
    adapter.complete(
        system_prompt="System prompt",
        messages=[Message(role="user", content="Hello")],
        tools=[ToolSpec(name="read_file", kind="read_only", description="Read file")],
    )

    tracer = HarnessTaxTracer.from_telemetry(adapter.harness_tax_records)
    report = tracer.report()
    assert report.num_calls == 1
    assert report.total_cost_usd > 0.0
    assert report.payload_bytes_total == adapter.usage_envelopes[0].payload_bytes
    assert report.cache_hit_rate > 0.0


def test_live_adapters_handle_malformed_usage_and_ollama_none_fallback() -> None:
    # 1. Non-mapping usage (list) in OpenAI and Anthropic normalizes to 0 without AttributeError
    openai_list_usage = OpenAILiveAdapter(
        model="gpt-4o-mini",
        transport=OfflineMockTransport(
            responses=[
                {
                    "id": "c1",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": [1, 2, 3],
                },
                {
                    "id": "c2",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": float("inf"),
                        "completion_tokens": float("nan"),
                        "prompt_tokens_details": {"cached_tokens": float("inf")},
                    },
                },
            ]
        ),
    )
    r1 = openai_list_usage.complete(
        system_prompt="sys", messages=[Message(role="user", content="hi")], tools=[]
    )
    assert r1.usage.prompt_tokens == 0
    assert r1.usage.completion_tokens == 0

    r2 = openai_list_usage.complete(
        system_prompt="sys", messages=[Message(role="user", content="hi")], tools=[]
    )
    assert r2.usage.prompt_tokens == 0
    assert r2.usage.completion_tokens == 0
    assert r2.usage.cache_read_tokens == 0

    anthropic_list_usage = AnthropicLiveAdapter(
        model="claude-3-5-sonnet-20241022",
        transport=OfflineMockTransport(
            responses=[
                {
                    "id": "m1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-3-5-sonnet-20241022",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": [1, 2, 3],
                }
            ]
        ),
    )
    r3 = anthropic_list_usage.complete(
        system_prompt="sys", messages=[Message(role="user", content="hi")], tools=[]
    )
    assert r3.usage.prompt_tokens == 0
    assert r3.usage.completion_tokens == 0

    # 2. LocalOpenAICompatibleAdapter falls back to Ollama counts when usage is explicitly None
    ollama_none = LocalOpenAICompatibleAdapter(
        model="qwen2.5-coder:7b",
        backend="ollama",
        transport=OfflineMockTransport(
            responses=[
                {
                    "id": "o1",
                    "model": "qwen2.5-coder:7b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": None,
                    "prompt_eval_count": 1200,
                    "eval_count": 300,
                }
            ]
        ),
    )
    r4 = ollama_none.complete(
        system_prompt="sys", messages=[Message(role="user", content="hi")], tools=[]
    )
    assert r4.usage.prompt_tokens == 1200
    assert r4.usage.completion_tokens == 300

