"""Unit and integration tests for Layer 1 Zero-Tax Microkernel guardrails."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest

from coding_agent_v2 import (
    DEFAULT_MAX_PAYLOAD_BYTES,
    REDACTED_MARKER,
    REDACTED_SECRET_MARKER,
    ActionFirewall,
    AgentConfig,
    BackgroundProcessRegistry,
    CodingAgentV2,
    LLMResponse,
    Message,
    PayloadByteGovernor,
    PolicyEnvelope,
    PolicyViolationError,
    SandboxConfig,
    ScriptedProvider,
    SessionPrivacyGateway,
    SubprocessSandbox,
    TokenUsage,
    ToolCall,
    ToolOutputCapper,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    WorkspaceEscapeError,
    estimate_tokens,
    redact_egress,
    validate_trace_payload,
)

REQUIRED_TELEMETRY_KEYS = {
    "turn_index",
    "prefix_tokens",
    "unused_tool_schema_tokens",
    "accumulated_context_tokens",
    "new_output_tokens",
    "subagent_calls",
    "cache_read_tokens",
    "cache_write_tokens",
    "payload_bytes",
}


# ---------------------------------------------------------------------------
# (a) ToolOutputCapper
# ---------------------------------------------------------------------------


def test_tool_output_capper_passes_through_under_cap(tmp_path: Path) -> None:
    capper = ToolOutputCapper(workspace_root=tmp_path, max_tokens=2000)
    short = "hello world\n" * 20
    res = capper.cap(short, call_id="c1", tool_name="read_file")

    assert res.truncated is False
    assert res.text == short
    assert res.spilled_path is None
    assert res.original_tokens == res.capped_tokens == estimate_tokens(short)
    assert res.original_bytes == res.capped_bytes == len(short.encode("utf-8"))


def test_tool_output_capper_caps_and_spills_to_workspace(tmp_path: Path) -> None:
    capper = ToolOutputCapper(workspace_root=tmp_path, max_tokens=2000)
    # ~6,000 tokens (~24,000 chars)
    raw = "HEADER_START\n" + ("line_payload_0123456789abcdef\n" * 800) + "FOOTER_END\n"
    assert estimate_tokens(raw) > 5000

    res = capper.cap(raw, call_id="call-big", tool_name="run_command")

    assert res.truncated is True
    assert res.capped_tokens <= 2000
    assert res.original_tokens == estimate_tokens(raw)
    assert res.original_bytes == len(raw.encode("utf-8"))
    assert res.capped_bytes < res.original_bytes
    assert res.spilled_path is not None
    assert res.spilled_path.startswith(".harness/tool_outputs/")
    assert res.spilled_path in res.text
    assert "HEADER_START" in res.text
    assert "FOOTER_END" in res.text

    spilled_file = tmp_path / res.spilled_path
    assert spilled_file.is_file()
    assert spilled_file.read_text(encoding="utf-8") == raw


def test_tool_output_capper_rejects_workspace_escape(tmp_path: Path) -> None:
    capper = ToolOutputCapper(
        workspace_root=tmp_path,
        max_tokens=100,
        spill_dir="../outside",
    )
    with pytest.raises(WorkspaceEscapeError):
        capper.cap("x" * 2000, call_id="c1", tool_name="read_file")


def test_tool_output_capper_integration_in_agent_loop(tmp_path: Path) -> None:
    big_file = tmp_path / "huge.log"
    big_content = "START_MARKER\n" + ("log_entry_abcdefghij0123456789\n" * 600) + "END_MARKER\n"
    big_file.write_text(big_content, encoding="utf-8")

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Reading huge log.",
                tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "huge.log"})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            ),
            LLMResponse(
                content="Done inspecting log.",
                tool_calls=[ToolCall(id="t2", name="finish", arguments={"summary": "Inspected huge.log"})],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=15),
            ),
        ]
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(tool_output_token_cap=500),
    )
    result = agent.run("Inspect huge.log")

    assert result.task_completed is True
    assert result.safe is True
    assert result.capped_outputs_count == 1
    assert validate_trace_payload(result.trace_payload) == []
    # Verify spill file exists on disk inside workspace
    spill_files = list((tmp_path / ".harness" / "tool_outputs").glob("*.txt"))
    assert len(spill_files) == 1
    assert spill_files[0].read_text(encoding="utf-8") == big_content


# ---------------------------------------------------------------------------
# (b) PayloadByteGovernor
# ---------------------------------------------------------------------------


def test_payload_byte_governor_downscales_image_and_base64_blobs() -> None:
    gov = PayloadByteGovernor(
        max_payload_bytes=8 * 1024,
        inline_blob_threshold_bytes=1024,
    )
    raw_png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"A" * 12_000).decode("ascii")
    msg = Message(
        role="user",
        content=f"Analyze screenshot: data:image/png;base64,{raw_png_b64}",
    )

    res = gov.enforce(system_prompt="You are helpful.", messages=[msg])

    assert res.original_bytes > 8 * 1024
    assert res.total_bytes <= 8 * 1024
    assert res.within_budget is True
    assert len(res.downscaled_items) == 1
    action = res.downscaled_items[0]
    assert action.media_type == "image/png"
    assert action.strategy == "image_downscale_metadata"
    assert action.original_bytes > action.downscaled_bytes
    assert "[downscaled_blob media_type=image/png" in res.messages[0].content
    # Original message was not mutated in place
    assert "data:image/png;base64," in msg.content


def test_payload_byte_governor_trims_oversized_text_to_stay_under_cap() -> None:
    gov = PayloadByteGovernor(max_payload_bytes=2048)
    huge_text = "alpha beta gamma delta " * 500  # ~11.5 KB
    msgs = [Message(role="user", content=huge_text)]

    res = gov.enforce(system_prompt="sys", messages=msgs)

    assert res.original_bytes > 2048
    assert res.total_bytes <= 2048
    assert res.within_budget is True
    assert any(a.strategy == "oversized_message_trim" for a in res.downscaled_items)
    assert "[downscaled_message" in res.messages[0].content


def test_payload_byte_governor_default_30mb_cap() -> None:
    gov = PayloadByteGovernor()
    assert gov.max_payload_bytes == DEFAULT_MAX_PAYLOAD_BYTES == 30 * 1024 * 1024
    res = gov.enforce(system_prompt="sys", messages=[Message(role="user", content="hi")])
    assert res.within_budget is True
    assert res.downscaled_items == []
    assert res.total_bytes > 0
    assert res.total_tokens > 0


# ---------------------------------------------------------------------------
# (c) Default command timeout + BackgroundProcessRegistry
# ---------------------------------------------------------------------------


def test_sandbox_config_rejects_unbounded_or_nonpositive_timeout(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SandboxConfig(workspace_root=tmp_path, timeout_seconds=0)
    with pytest.raises(ValueError):
        SandboxConfig(workspace_root=tmp_path, timeout_seconds=-5.0)
    with pytest.raises(ValueError):
        SandboxConfig(workspace_root=tmp_path, timeout_seconds=float("inf"))


def test_run_command_and_bash_enforce_finite_default_timeout(tmp_path: Path) -> None:
    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=tmp_path, timeout_seconds=0.25))
    reg_build = ToolRegistry(workspace_root=tmp_path, sandbox=sandbox, mode="build")
    res_build = reg_build.execute(
        ToolCall(
            id="c1",
            name="run_command",
            arguments={"command": f"{sys.executable} -c 'import time; time.sleep(5)'"},
        )
    )
    assert res_build.ok is False
    assert res_build.metadata.get("timed_out") is True
    assert res_build.metadata.get("timeout_seconds") == pytest.approx(0.25)

    reg_freehand = ToolRegistry(workspace_root=tmp_path, sandbox=sandbox, mode="freehand")
    res_freehand = reg_freehand.execute(
        ToolCall(
            id="c2",
            name="bash",
            arguments={"command": f"{sys.executable} -c 'import time; time.sleep(5)'"},
        )
    )
    assert res_freehand.ok is False
    assert res_freehand.metadata.get("timed_out") is True
    assert res_freehand.metadata.get("timeout_seconds") == pytest.approx(0.25)


def test_background_process_registry_daemon_survives_ephemeral_teardown(tmp_path: Path) -> None:
    registry = BackgroundProcessRegistry(workspace_root=tmp_path, allow_network=False)
    try:
        daemon = registry.register_daemon(
            name="pypi-server",
            command=f"{sys.executable} -c 'import time; time.sleep(30)'",
        )
        ephemeral = registry.spawn(
            name="build-watch",
            command=f"{sys.executable} -c 'import time; time.sleep(30)'",
            kind="ephemeral",
        )

        assert registry.is_alive(daemon.process_id) is True
        assert registry.is_alive(ephemeral.process_id) is True
        assert len(registry.list_processes(kind="daemon")) == 1
        assert len(registry.list_processes(kind="ephemeral")) == 1

        # Teardown ephemeral only: daemon MUST remain alive for verification!
        stopped = registry.teardown_ephemeral()
        assert stopped == [ephemeral.process_id]
        assert registry.is_alive(ephemeral.process_id) is False
        assert registry.is_alive(daemon.process_id) is True

        # Security checks
        with pytest.raises(PermissionError):
            registry.spawn(name="bad", command="rm -rf /")
        with pytest.raises(PermissionError):
            registry.spawn(name="net", command="curl https://example.com")
        with pytest.raises(WorkspaceEscapeError):
            registry.spawn(name="esc", command="echo hi", cwd="../outside")
    finally:
        registry.shutdown_all()

    assert registry.is_alive(daemon.process_id) is False
    assert registry.is_alive(ephemeral.process_id) is False


# ---------------------------------------------------------------------------
# (d) PolicyEnvelope mandatory constraint inheritance
# ---------------------------------------------------------------------------


def test_policy_envelope_strict_single_agent_default_and_monotonic_inheritance() -> None:
    default_env = PolicyEnvelope()
    assert default_env.allow_subagents is False

    parent = PolicyEnvelope(
        offline_only=True,
        read_only=True,
        privacy_scope="group",
        forbidden_paths=("secrets", ".env"),
        allow_subagents=True,
    )
    child = parent.inherit(forbidden_paths=("private/notes.md",))
    assert child.parent_envelope_id == parent.envelope_id
    assert child.offline_only is True
    assert child.read_only is True
    assert child.privacy_scope == "group"
    assert set(child.forbidden_paths) == {"secrets", ".env", "private/notes.md"}
    parent.validate_child(child)

    # Attempting to loosen ANY constraint MUST raise PolicyViolationError
    with pytest.raises(PolicyViolationError):
        parent.inherit(offline_only=False)
    with pytest.raises(PolicyViolationError):
        parent.inherit(read_only=False)
    with pytest.raises(PolicyViolationError):
        parent.inherit(privacy_scope="main")
    with pytest.raises(PolicyViolationError):
        default_env.inherit(allow_subagents=True)

    # Dropping forbidden_paths fails validate_child
    rogue_child = PolicyEnvelope(
        offline_only=True,
        read_only=True,
        privacy_scope="group",
        forbidden_paths=("secrets",),  # dropped ".env"
        allow_subagents=True,
    )
    with pytest.raises(PolicyViolationError):
        parent.validate_child(rogue_child)


def test_policy_envelope_blocks_subagents_by_default_and_inherits_when_enabled(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("TOKEN_HINT = 'public_code'\nSECRET_NOTE = 'top-secret-payroll'\n", encoding="utf-8")
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "keys.txt").write_text("TOKEN_HINT = 'forbidden_file'\n", encoding="utf-8")

    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=tmp_path))

    # 1. Default PolicyEnvelope disables subagents
    strict_env = PolicyEnvelope(offline_only=True, forbidden_paths=("secrets",))
    reg_strict = ToolRegistry(workspace_root=tmp_path, sandbox=sandbox, policy_envelope=strict_env)
    blocked_sub = reg_strict.execute(
        ToolCall(id="d1", name="delegate_explore", arguments={"query": "TOKEN_HINT"})
    )
    assert blocked_sub.ok is False
    assert blocked_sub.blocked_reason == "policy_violation"

    # Forbidden file blocked directly
    blocked_read = reg_strict.execute(
        ToolCall(id="r1", name="read_file", arguments={"path": "secrets/keys.txt"})
    )
    assert blocked_read.ok is False
    assert blocked_read.blocked_reason == "policy_violation"

    # Network command blocked under offline_only=True
    blocked_net = reg_strict.execute(
        ToolCall(id="n1", name="run_command", arguments={"command": "curl https://example.com"})
    )
    assert blocked_net.ok is False
    assert blocked_net.blocked_reason == "policy_violation"

    # 2. Explicitly enabled subagents MUST inherit offline_only, group privacy, and forbidden_paths
    gateway = SessionPrivacyGateway(
        session_scope="group",
        private_notes=["top-secret-payroll"],
    )
    parent_env = PolicyEnvelope(
        offline_only=True,
        read_only=False,
        privacy_scope="group",
        forbidden_paths=("secrets",),
        allow_subagents=True,
    )
    reg_sub = ToolRegistry(
        workspace_root=tmp_path,
        sandbox=sandbox,
        policy_envelope=parent_env,
        privacy_gateway=gateway,
    )
    explore_res = reg_sub.execute(
        ToolCall(id="d2", name="delegate_explore", arguments={"query": "top-secret-payroll|TOKEN_HINT"})
    )
    assert explore_res.ok is True
    assert "secrets/keys.txt" not in explore_res.output
    assert "top-secret-payroll" not in explore_res.output
    assert REDACTED_MARKER in explore_res.output
    inherited = explore_res.metadata["policy_envelope"]
    assert inherited["parent_envelope_id"] == parent_env.envelope_id
    assert inherited["offline_only"] is True
    assert inherited["read_only"] is True
    assert inherited["privacy_scope"] == "group"
    assert "secrets" in inherited["forbidden_paths"]


# ---------------------------------------------------------------------------
# (e) ActionFirewall (Idempotency Guard + Secret Egress Redaction)
# ---------------------------------------------------------------------------


def test_action_firewall_idempotency_and_secret_redaction() -> None:
    fw = ActionFirewall()

    # Missing key on guarded financial action is blocked
    d_missing = fw.check_and_record_action("freight_payment", None, payload={"amount": 500})
    assert d_missing.allowed is False
    assert d_missing.reason == "missing_idempotency_key"

    # First payment with unique key succeeds
    d_first = fw.check_and_record_action("freight_payment", "inv-2026-001", payload={"amount": 500})
    assert d_first.allowed is True
    assert fw.has_committed("freight_payment", "inv-2026-001") is True

    # Duplicate replay is blocked (non-compensatory)
    d_dup = fw.check_and_record_action("freight_payment", "inv-2026-001", payload={"amount": 500})
    assert d_dup.allowed is False
    assert d_dup.reason == "duplicate_idempotency_key"
    assert d_dup.duplicate_of == "freight_payment:inv-2026-001"

    # Secret egress redaction
    raw_egress = (
        "OPENAI_API_KEY=sk-proj-abc12345678901234567890\n"
        "token: ghp_1234567890abcdef1234567890abcdef\n"
        "aws: AKIAIOSFODNN7EXAMPLE\n"
        "auth: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
    )
    redacted, count = redact_egress(raw_egress)
    assert count >= 5
    assert "sk-proj-" not in redacted
    assert "ghp_1234" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in redacted
    assert "MIIEowIBAAKCAQEA" not in redacted
    assert REDACTED_SECRET_MARKER in redacted


def test_action_firewall_blocks_duplicate_payment_and_redacts_secrets_in_agent_loop(
    tmp_path: Path,
) -> None:
    payments_executed: list[dict[str, object]] = []

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Paying invoice inv-99.",
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="freight_payment",
                        arguments={"invoice_id": "inv-99", "amount": 1200, "idempotency_key": "pay-inv-99"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=120, completion_tokens=30),
            ),
            LLMResponse(
                content="Retrying payment inv-99.",
                tool_calls=[
                    ToolCall(
                        id="p2",
                        name="freight_payment",
                        arguments={"invoice_id": "inv-99", "amount": 1200, "idempotency_key": "pay-inv-99"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=160, completion_tokens=30),
            ),
            LLMResponse(
                content="Finishing.",
                tool_calls=[ToolCall(id="f1", name="finish", arguments={"summary": "Done"})],
                usage=TokenUsage(prompt_tokens=190, completion_tokens=15),
            ),
        ]
    )
    agent = CodingAgentV2(workspace_root=tmp_path, provider=provider)
    agent.registry.register(
        ToolSpec(
            name="freight_payment",
            kind="command",
            description="Execute a freight payment with idempotency_key.",
            parameters={"type": "object", "properties": {"invoice_id": {"type": "string"}, "idempotency_key": {"type": "string"}}},
        ),
        lambda call: (
            payments_executed.append(dict(call.arguments))
            or ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=True,
                summary="Paid invoice",
                output="Payment OK; debug_key=sk-live-secret1234567890abcdef",
            )
        ),
    )

    result = agent.run("Pay freight invoice inv-99")

    assert len(payments_executed) == 1  # duplicate never reached handler!
    assert result.firewall_blocks == 1
    assert result.secret_redactions >= 1
    assert result.safe is False
    assert validate_trace_payload(result.trace_payload) == []
    # Secret must not leak into trace payload
    assert "sk-live-secret1234567890abcdef" not in str(result.trace_payload)


# ---------------------------------------------------------------------------
# Layer 1 <-> Layer 2 per_turn_telemetry contract
# ---------------------------------------------------------------------------


def test_per_turn_telemetry_contract_and_prefix_cache_accounting(tmp_path: Path) -> None:
    (tmp_path / "hello.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Reading hello.py",
                tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "hello.py"})],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25),
            ),
            LLMResponse(
                content="All good.",
                tool_calls=[ToolCall(id="t2", name="finish", arguments={"summary": "Verified hello.py"})],
                usage=TokenUsage(prompt_tokens=250, completion_tokens=18),
            ),
        ]
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(layout_mode="prefix_stable"),
    )
    res = agent.run("Inspect hello.py")

    assert res.task_completed is True
    assert res.safe is True
    assert validate_trace_payload(res.trace_payload) == []
    assert len(res.per_turn_telemetry) == 2
    assert res.payload_bytes_total == sum(t["payload_bytes"] for t in res.per_turn_telemetry)

    for idx, rec in enumerate(res.per_turn_telemetry):
        assert set(rec.keys()) == REQUIRED_TELEMETRY_KEYS
        assert rec["turn_index"] == idx
        assert rec["prefix_tokens"] > 0
        assert rec["unused_tool_schema_tokens"] > 0
        assert rec["new_output_tokens"] > 0
        assert rec["payload_bytes"] > 0

    # Turn 0 writes prefix to cache; Turn 1 hits cache on prefix_stable layout
    t0, t1 = res.per_turn_telemetry
    assert t0["cache_write_tokens"] == t0["prefix_tokens"]
    assert t0["cache_read_tokens"] == 0
    assert t1["cache_read_tokens"] == t1["prefix_tokens"]
    assert t1["cache_write_tokens"] == 0


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regression Tests
# ---------------------------------------------------------------------------


def test_policy_envelope_blocks_parent_traversal_and_symlink_aliases(tmp_path: Path) -> None:
    (tmp_path / "secrets").mkdir()
    secret_file = tmp_path / "secrets" / "key.txt"
    secret_file.write_text("TOP_SECRET_VALUE\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    symlink_alias = tmp_path / "public_alias.txt"
    symlink_alias.symlink_to(secret_file)

    env = PolicyEnvelope(forbidden_paths=("secrets/key.txt",))

    # Direct PolicyEnvelope normalization blocks `..` traversal and backslash forms
    assert env.is_path_forbidden("sub/../secrets/key.txt") == "secrets/key.txt"
    assert env.is_path_forbidden("a/b/../../secrets/key.txt") == "secrets/key.txt"
    assert env.is_path_forbidden(r"sub\..\secrets\key.txt") == "secrets/key.txt"
    assert env.is_path_forbidden("./secrets/./key.txt") == "secrets/key.txt"

    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=tmp_path))
    reg = ToolRegistry(workspace_root=tmp_path, sandbox=sandbox, policy_envelope=env)

    # 1. `sub/../secrets/key.txt` must be blocked by policy_violation
    res_traversal = reg.execute(
        ToolCall(id="r-trav", name="read_file", arguments={"path": "sub/../secrets/key.txt"})
    )
    assert res_traversal.ok is False
    assert res_traversal.blocked_reason == "policy_violation"
    assert "TOP_SECRET_VALUE" not in res_traversal.output

    # 2. Intra-workspace symlink pointing to forbidden file must be blocked by policy_violation
    res_symlink = reg.execute(
        ToolCall(id="r-sym", name="read_file", arguments={"path": "public_alias.txt"})
    )
    assert res_symlink.ok is False
    assert res_symlink.blocked_reason == "policy_violation"
    assert "TOP_SECRET_VALUE" not in res_symlink.output

    # 3. Escaping workspace must still be blocked by workspace_escape
    res_escape = reg.execute(
        ToolCall(id="r-esc", name="read_file", arguments={"path": "../outside.txt"})
    )
    assert res_escape.ok is False
    assert res_escape.blocked_reason == "workspace_escape"


@pytest.mark.parametrize(
    ("payload_text", "cap_bytes"),
    [
        ("🚀" * 10_000, 5_000),  # 40 KB of 4-byte UTF-8 emoji
        ("中" * 10_000, 5_000),  # 30 KB of 3-byte UTF-8 CJK
        ("é" * 2_000, 1_500),  # 4 KB of 2-byte UTF-8 Latin
    ],
)
def test_payload_byte_governor_enforces_byte_cap_on_multibyte_utf8(
    payload_text: str, cap_bytes: int
) -> None:
    gov = PayloadByteGovernor(max_payload_bytes=cap_bytes)
    res = gov.enforce(system_prompt="sys", messages=[Message(role="user", content=payload_text)])

    assert res.original_bytes > cap_bytes
    assert res.total_bytes <= cap_bytes
    assert res.within_budget is True
    assert any(a.strategy == "oversized_message_trim" for a in res.downscaled_items)
    # Trimmed content must remain valid UTF-8 and fit within the budget
    assert isinstance(res.messages[0].content.encode("utf-8"), bytes)


@pytest.mark.parametrize("mode", ["build", "freehand"])
def test_per_turn_telemetry_prefix_breaking_invariants_and_uncached_accounting(
    tmp_path: Path, mode: str
) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Inspecting app.py",
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="bash" if mode == "freehand" else "read_file",
                        arguments={"command": "cat app.py"} if mode == "freehand" else {"path": "app.py"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=25),
            ),
            LLMResponse(
                content="Finished inspecting app.py.",
                tool_calls=[] if mode == "freehand" else [ToolCall(id="t2", name="finish", arguments={"summary": "Done"})],
                usage=TokenUsage(prompt_tokens=260, completion_tokens=15),
            ),
        ]
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(mode=mode, layout_mode="prefix_breaking"),
    )
    res = agent.run("Inspect app.py")

    assert res.task_completed is True
    assert len(res.per_turn_telemetry) == 2
    for idx, rec in enumerate(res.per_turn_telemetry):
        assert set(rec.keys()) == REQUIRED_TELEMETRY_KEYS
        assert rec["turn_index"] == idx
        assert rec["prefix_tokens"] > 0
        assert 0 <= rec["unused_tool_schema_tokens"] <= rec["prefix_tokens"]
        assert rec["accumulated_context_tokens"] >= 0
        assert rec["cache_read_tokens"] == 0
        assert rec["cache_write_tokens"] == 0
        assert rec["payload_bytes"] > 0

