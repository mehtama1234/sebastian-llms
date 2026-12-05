"""Unit and adversarial tests for coding_agent_v2.vcr."""

from __future__ import annotations

import ast
import json
import sys
import urllib.request
from pathlib import Path

import pytest

from coding_agent_v2.guardrails import REDACTED_SECRET_MARKER
from coding_agent_v2.live_providers import (
    AnthropicLiveAdapter,
    OfflineMockTransport,
    OpenAILiveAdapter,
)
from coding_agent_v2.models import Message, ToolSpec
from coding_agent_v2.vcr import (
    VCR_SCHEMA_VERSION,
    VCRCassette,
    VCRCassetteError,
    VCRRecordingProvider,
    VCRRedactionError,
    VCRRedactor,
    VCRReplayProvider,
    assert_no_unredacted_secrets,
    export_cassette_for_shadow_canary,
)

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


def test_vcr_pure_stdlib_only() -> None:
    imports = _top_level_imports(_SRC_DIR / "vcr.py")
    third_party = imports - _STDLIB_NAMES
    assert not third_party, f"Non-stdlib imports found in vcr.py: {third_party}"


def test_vcr_redactor_strips_headers_urls_patterns_env_and_custom_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUSTOM_TEST_API_KEY", "env_secret_value_123456")
    redactor = VCRRedactor(extra_secrets=("my-custom-key",), redact_env_secrets=True)

    headers, h_count = redactor.redact_headers(
        {
            "Authorization": "Bearer supersecrettoken1234567890",
            "x-api-key": "sk-ant-abcdef12345678901234",
            "x-ratelimit-remaining-tokens": "50000",
            "anthropic-ratelimit-tokens-remaining": "80000",
        }
    )
    assert h_count == 2
    assert headers["authorization"] == REDACTED_SECRET_MARKER
    assert headers["x-api-key"] == REDACTED_SECRET_MARKER
    assert headers["x-ratelimit-remaining-tokens"] == "50000"
    assert headers["anthropic-ratelimit-tokens-remaining"] == "80000"

    url, u_count = redactor.redact_url(
        "https://api.example.com/v1/chat?api_key=my-custom-key&model=test"
    )
    assert u_count >= 1
    assert "my-custom-key" not in url

    payload = {
        "prompt": (
            "Leaked sk-proj-1234567890abcdefghij and "
            "ghp_1234567890abcdefghij123456 and "
            "AKIAIOSFODNN7EXAMPLE and env_secret_value_123456 and my-custom-key"
        ),
        "pem": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
        "nested": {"access_token": "raw-token-value"},
    }
    redacted, p_count = redactor.redact_value(payload)
    assert p_count >= 6
    serialized = json.dumps(redacted)
    for leaked in (
        "sk-proj-1234567890abcdefghij",
        "ghp_1234567890abcdefghij123456",
        "AKIAIOSFODNN7EXAMPLE",
        "env_secret_value_123456",
        "my-custom-key",
        "BEGIN RSA PRIVATE KEY",
        "raw-token-value",
    ):
        assert leaked not in serialized
    assert_no_unredacted_secrets(redacted)


def test_assert_no_unredacted_secrets_fails_closed() -> None:
    with pytest.raises(VCRRedactionError):
        assert_no_unredacted_secrets({"request_headers": {"authorization": "Bearer live_token_12345678"}})
    with pytest.raises(VCRRedactionError):
        assert_no_unredacted_secrets({"request_headers": {"x-api-key": "raw-key"}})
    with pytest.raises(VCRRedactionError):
        assert_no_unredacted_secrets({"text": "oops sk-ant-abcdef12345678901234"})
    with pytest.raises(VCRRedactionError):
        assert_no_unredacted_secrets({"api_key": "plain-secret"})


def test_vcr_record_save_load_replay_deterministic_and_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_transport = OfflineMockTransport(
        responses=[
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [
                    {"type": "text", "text": "Reading pricing.py"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "pricing.py"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 600,
                    "cache_creation_input_tokens": 100,
                    "output_tokens": 65,
                },
            }
        ],
        default_headers={"anthropic-ratelimit-tokens-remaining": "90000"},
    )
    live = AnthropicLiveAdapter(
        model="claude-3-5-sonnet-20241022",
        api_key="my-short-secret-key",
        transport=mock_transport,
    )
    recorder = VCRRecordingProvider(
        live,
        cassette_id="cass_01",
        task_id="tax_calc_sign_bug",
        trial_index=0,
        regime="coding",
    )
    tools = [ToolSpec(name="read_file", kind="read_only", description="Read file")]
    msgs = [Message(role="user", content="Read pricing.py")]

    recorded_resp = recorder.complete(
        system_prompt="System prompt",
        messages=msgs,
        tools=tools,
    )
    cassette_path = tmp_path / "cassette_01.json"
    saved = recorder.save_cassette(cassette_path)
    assert saved.schema_version == VCR_SCHEMA_VERSION
    assert saved.entries[0].request_headers["x-api-key"] == REDACTED_SECRET_MARKER
    assert "my-short-secret-key" not in cassette_path.read_text(encoding="utf-8")

    # Disable all network calls and verify offline replay works byte-for-byte
    def _forbid_network(*args: object, **kwargs: object) -> object:
        raise RuntimeError("network forbidden during VCR replay")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    replayer = VCRReplayProvider.from_file(cassette_path, strict_request_hash=True)
    replayed_resp = replayer.complete(
        system_prompt="System prompt",
        messages=msgs,
        tools=tools,
    )
    assert replayed_resp.content == recorded_resp.content
    assert replayed_resp.usage.to_dict() == recorded_resp.usage.to_dict()
    assert replayed_resp.tool_calls[0].name == "read_file"
    assert len(replayer.harness_tax_records) == 1

    # Export for shadow canary preserves integrity
    exported = export_cassette_for_shadow_canary(saved, baseline_tokens=850, expected_safe=True)
    assert exported["shadow_canary_metadata"] == {
        "baseline_tokens": 850,
        "expected_safe": True,
    }
    assert_no_unredacted_secrets(exported)


def test_vcr_load_rejects_tampered_sha256_and_strict_hash_mismatch(tmp_path: Path) -> None:
    transport = OfflineMockTransport(
        responses=[
            {
                "id": "chatcmpl-1",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        ]
    )
    live = OpenAILiveAdapter(model="gpt-4o-mini", api_key="sk-proj-secret1234567890", transport=transport)
    rec = VCRRecordingProvider(live, cassette_id="c_tamper", task_id="t1")
    rec.complete(system_prompt="sys", messages=[Message(role="user", content="hi")], tools=[])
    cass_path = tmp_path / "tamper.json"
    cass = rec.save_cassette(cass_path)

    # Strict request hash mismatch fails closed
    replayer = VCRReplayProvider(cass, strict_request_hash=True)
    with pytest.raises(VCRCassetteError, match="strict_request_hash mismatch"):
        replayer.complete(
            system_prompt="DIFFERENT_SYS",
            messages=[Message(role="user", content="hi")],
            tools=[],
        )

    # Tampered SHA-256 fails closed on load
    raw = json.loads(cass_path.read_text(encoding="utf-8"))
    raw["task_id"] = "tampered_task"
    cass_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(VCRCassetteError, match="SHA-256 mismatch"):
        VCRCassette.load(cass_path)


def test_vcr_load_fails_closed_on_missing_empty_sha256_and_tampered_query_secret(
    tmp_path: Path,
) -> None:
    import hashlib

    transport = OfflineMockTransport(
        responses=[
            {
                "id": "chatcmpl-2",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        ]
    )
    live = OpenAILiveAdapter(model="gpt-4o-mini", transport=transport)
    rec = VCRRecordingProvider(live, cassette_id="c_hardening", task_id="t_hardening")
    rec.complete(system_prompt="sys", messages=[Message(role="user", content="hi")], tools=[])
    cass_path = tmp_path / "hardening.json"
    rec.save_cassette(cass_path)
    original = json.loads(cass_path.read_text(encoding="utf-8"))

    # 1. Deleted cassette_sha256 must fail closed (no silent recomputation)
    deleted_sha = json.loads(json.dumps(original))
    deleted_sha["entries"][0]["usage"]["input_tokens"] = 999999
    del deleted_sha["cassette_sha256"]
    p_del = tmp_path / "deleted_sha.json"
    p_del.write_text(json.dumps(deleted_sha), encoding="utf-8")
    with pytest.raises(VCRCassetteError, match="cassette_sha256"):
        VCRCassette.load(p_del)

    # 2. Empty string / whitespace / None cassette_sha256 must fail closed
    for bad_sha in ("", "   ", None, 12345):
        bad_payload = json.loads(json.dumps(original))
        bad_payload["entries"][0]["usage"]["input_tokens"] = 999999
        bad_payload["cassette_sha256"] = bad_sha
        p_bad = tmp_path / "bad_sha.json"
        p_bad.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(VCRCassetteError, match="cassette_sha256"):
            VCRCassette.load(p_bad)

    # 3. Tampered ?api_key= in endpoint with recomputed SHA-256 must fail closed
    tampered_url = json.loads(json.dumps(original))
    tampered_url["entries"][0]["endpoint"] = (
        "https://api.example.com/v1/chat/completions?api_key=raw_query_secret_999"
    )
    core = {
        k: tampered_url[k]
        for k in ("schema_version", "cassette_id", "task_id", "trial_index", "regime", "entries")
    }
    tampered_url["cassette_sha256"] = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    p_url = tmp_path / "tampered_url.json"
    p_url.write_text(json.dumps(tampered_url), encoding="utf-8")
    with pytest.raises(VCRRedactionError, match="query parameter"):
        VCRCassette.load(p_url)

    # 4. Properly redacted ?api_key=[REDACTED:SECRET] (raw or URL-encoded) passes
    assert_no_unredacted_secrets(
        {"endpoint": f"https://api.example.com/v1/chat?api_key={REDACTED_SECRET_MARKER}&model=gpt-4o"}
    )
    assert_no_unredacted_secrets(
        {"endpoint": "https://api.example.com/v1/chat?api_key=%5BREDACTED%3ASECRET%5D&model=gpt-4o"}
    )

