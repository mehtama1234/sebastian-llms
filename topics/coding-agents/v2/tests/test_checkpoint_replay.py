"""Comprehensive tests for Component B: Deterministic Checkpointer & Fork-on-Failure Replay."""

from __future__ import annotations

import ast
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from coding_agent_v2 import (
    ActionFirewall,
    AgentConfig,
    BackgroundProcessRegistry,
    CodingAgentV2,
    ForkReplayConfig,
    ForkReplayEngine,
    LLMResponse,
    Message,
    PolicyEnvelope,
    PolicyViolationError,
    RefusalAuditEvent,
    RefusalAuditLog,
    RouterPolicy,
    RunResult,
    ScriptedProvider,
    TokenUsage,
    ToolCall,
    ToolResult,
    ToolSpec,
    TrajectoryCheckpointer,
    TurnLevelModelRouter,
    VerifierOutcome,
    compute_pass_k_lift,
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


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "repo"
    ws.mkdir(parents=True)
    (ws / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (ws / "tests").mkdir()
    (ws / "tests" / "test_app.py").write_text(
        "from app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return ws


def test_component_b_modules_have_zero_third_party_imports() -> None:
    """checkpointing.py and replay.py must use strictly Python stdlib + local coding_agent_v2."""
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"
    stdlib_names = set(sys.stdlib_module_names)
    for filename in ("checkpointing.py", "replay.py"):
        tree = ast.parse((pkg_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in stdlib_names or root == "coding_agent_v2", (
                        f"Illegal import {alias.name!r} in {filename}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                assert node.module is not None
                root = node.module.split(".")[0]
                assert root in stdlib_names or root == "coding_agent_v2", (
                    f"Illegal from-import {node.module!r} in {filename}"
                )


def test_deterministic_workspace_snapshot_and_rollback_with_symlink_ignore(
    tmp_path: Path,
) -> None:
    """Scenario 1: multi-file edit, create, delete, and symlink escape ignored on snapshot/restore."""
    ws = _make_workspace(tmp_path)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
    escape_link = ws / "escape_link.txt"
    escape_link.symlink_to(outside)

    ckpt = TrajectoryCheckpointer(workspace_root=ws)
    rec0 = ckpt.capture(
        fork_id="fork-0",
        turn_index=0,
        step_index=0,
        boundary_kind="initial",
        messages=[Message(role="user", content="Fix add()")],
    )
    # Symlink escape must not be snapshotted
    assert "escape_link.txt" not in rec0.workspace.file_hashes
    assert "app.py" in rec0.workspace.file_hashes
    assert "tests/test_app.py" in rec0.workspace.file_hashes

    # Mutate workspace: modify app.py, delete test file, create new nested file
    (ws / "app.py").write_text("def add(a, b):\n    return 999\n", encoding="utf-8")
    (ws / "tests" / "test_app.py").unlink()
    (ws / "scratch").mkdir()
    (ws / "scratch" / "temp_artifact.py").write_text("x = 1\n", encoding="utf-8")

    restored_msgs, report = ckpt.restore(rec0.checkpoint_id)
    assert report.workspace_digest_verified is True
    assert "app.py" in report.restored_files
    assert "tests/test_app.py" in report.restored_files
    assert "scratch/temp_artifact.py" in report.deleted_files
    assert (ws / "app.py").read_text(encoding="utf-8") == (
        "def add(a: int, b: int) -> int:\n    return a - b\n"
    )
    assert (ws / "tests" / "test_app.py").is_file()
    assert not (ws / "scratch" / "temp_artifact.py").exists()
    assert not (ws / "scratch").exists()
    # External target untouched
    assert outside.read_text(encoding="utf-8") == "TOP_SECRET_OUTSIDE"
    assert len(restored_msgs) == 1
    assert restored_msgs[0].content == "Fix add()"


def test_background_process_registry_daemon_vs_ephemeral_rollback(
    tmp_path: Path,
) -> None:
    """Scenario 2: rollback stops post-checkpoint ephemeral processes and preserves live daemons."""
    ws = _make_workspace(tmp_path)
    registry = BackgroundProcessRegistry(workspace_root=ws, allow_network=False)
    try:
        daemon = registry.register_daemon(
            name="local-test-daemon",
            command="python3 -c 'import time; time.sleep(30)'",
        )
        ckpt = TrajectoryCheckpointer(workspace_root=ws, process_registry=registry)
        rec0 = ckpt.capture(
            fork_id="fork-0",
            turn_index=0,
            step_index=0,
            boundary_kind="initial",
            messages=[Message(role="user", content="Run with daemon")],
        )
        assert daemon.process_id in rec0.processes.daemon_ids
        assert registry.is_alive(daemon.process_id) is True

        # Spawn post-checkpoint ephemeral process
        ephemeral = registry.spawn(
            name="post-ckpt-helper",
            command="python3 -c 'import time; time.sleep(30)'",
            kind="ephemeral",
        )
        assert registry.is_alive(ephemeral.process_id) is True

        _, report = ckpt.restore(rec0.checkpoint_id)
        assert ephemeral.process_id in report.stopped_processes
        assert registry.is_alive(ephemeral.process_id) is False
        assert daemon.process_id in report.preserved_daemons
        assert registry.is_alive(daemon.process_id) is True

        # Now kill daemon and verify respawn_dead_daemons=True restarts it
        registry.stop(daemon.process_id)
        assert registry.is_alive(daemon.process_id) is False
        _, respawn_report = ckpt.restore(rec0.checkpoint_id, respawn_dead_daemons=True)
        assert len(respawn_report.respawned_daemons) == 1
        respawned_id = respawn_report.respawned_daemons[0]
        assert registry.is_alive(respawned_id) is True
    finally:
        registry.shutdown_all()


def test_bounded_fork_on_failure_replay_and_prefix_preservation(tmp_path: Path) -> None:
    """Scenario 3: fork 0 fails verifier -> rollback + feedback + escalation -> fork 1 passes."""
    ws = _make_workspace(tmp_path)
    ckpt = TrajectoryCheckpointer(workspace_root=ws)

    class _MockEscalationRouter:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def escalate_on_verifier_failure(
            self,
            *,
            turn_index: int,
            fork_index: int,
            failure_summary: str,
            prefix_tokens: int,
        ) -> dict[str, Any]:
            ev = {
                "tier": "frontier",
                "selected_tier": "frontier",
                "switched": True,
                "turn_index": turn_index,
                "fork_index": fork_index,
                "failure_summary": failure_summary,
                "prefix_tokens": prefix_tokens,
            }
            self.calls.append(ev)
            return ev

    mock_router = _MockEscalationRouter()
    seen_tiers: list[str] = []
    seen_initial_msgs: list[list[Message] | None] = []

    def agent_factory(
        fork_index: int, tier: str, initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        seen_tiers.append(tier)
        seen_initial_msgs.append(initial_messages)
        if fork_index == 0:
            provider = ScriptedProvider(
                [
                    LLMResponse(
                        content="Read app.py",
                        tool_calls=[
                            ToolCall(id="c1", name="read_file", arguments={"path": "app.py"})
                        ],
                        usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
                    ),
                    LLMResponse(
                        content="Introduce buggy fix",
                        tool_calls=[
                            ToolCall(
                                id="c2",
                                name="write_file",
                                arguments={
                                    "path": "app.py",
                                    "content": "def add(a: int, b: int) -> int:\n    return a * b\n",
                                },
                            )
                        ],
                        usage=TokenUsage(prompt_tokens=150, completion_tokens=30),
                    ),
                    LLMResponse(
                        content="Done with fork 0",
                        usage=TokenUsage(prompt_tokens=160, completion_tokens=15),
                    ),
                ]
            )
        else:
            provider = ScriptedProvider(
                [
                    LLMResponse(
                        content="Apply correct fix",
                        tool_calls=[
                            ToolCall(
                                id="c3",
                                name="write_file",
                                arguments={
                                    "path": "app.py",
                                    "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                                },
                            )
                        ],
                        usage=TokenUsage(prompt_tokens=180, completion_tokens=30),
                    ),
                    LLMResponse(
                        content="Fixed add() correctly.",
                        usage=TokenUsage(prompt_tokens=190, completion_tokens=15),
                    ),
                ]
            )
        return CodingAgentV2(
            workspace_root=ws,
            provider=provider,
            config=AgentConfig(max_steps=6),
            checkpointer=ckpt,
        )

    def verifier(workspace: Path, _run: RunResult) -> VerifierOutcome:
        text = (workspace / "app.py").read_text(encoding="utf-8")
        if "return a + b" in text:
            return VerifierOutcome(passed=True, summary="All tests passed", exit_code=0)
        return VerifierOutcome(
            passed=False, summary="AssertionError: add(2, 3) != 5", exit_code=1
        )

    engine = ForkReplayEngine(
        checkpointer=ckpt,
        config=ForkReplayConfig(max_forks=2, escalate_on_fork=True),
        router=mock_router,
    )
    res = engine.run(agent_factory, "Fix add() in app.py", verifier=verifier)

    assert res.passed is True
    assert res.safe is True
    assert res.forks_used == 1
    assert seen_tiers == ["fast", "frontier"]
    assert len(mock_router.calls) == 1
    assert len(res.routing_events) == 1
    assert res.restore_reports[0].workspace_digest_verified is True
    assert seen_initial_msgs[1] is not None
    assert any("AssertionError" in m.content for m in seen_initial_msgs[1])
    assert validate_trace_payload(res.final_run.trace_payload) == []
    for tel in res.final_run.per_turn_telemetry:
        assert set(tel.keys()) == REQUIRED_TELEMETRY_KEYS

    # Test same-tier prefix preservation & max_forks bound when all forks fail
    ws2 = _make_workspace(tmp_path / "bound")
    ckpt2 = TrajectoryCheckpointer(workspace_root=ws2)

    def always_bad_factory(
        fork_index: int, _tier: str, _initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content=f"Bad write {fork_index}",
                    tool_calls=[
                        ToolCall(
                            id=f"bad-{fork_index}",
                            name="write_file",
                            arguments={
                                "path": "app.py",
                                "content": f"def add(a, b):\n    return {fork_index}\n",
                            },
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=120, completion_tokens=20),
                ),
                LLMResponse(
                    content="Done",
                    usage=TokenUsage(prompt_tokens=130, completion_tokens=10),
                ),
            ]
        )
        return CodingAgentV2(
            workspace_root=ws2,
            provider=provider,
            config=AgentConfig(max_steps=4, layout_mode="prefix_stable"),
            checkpointer=ckpt2,
        )

    engine2 = ForkReplayEngine(
        checkpointer=ckpt2,
        config=ForkReplayConfig(max_forks=2, escalate_on_fork=False),
    )
    res2 = engine2.run(always_bad_factory, "Fix add()", verifier=verifier)
    assert res2.passed is False
    assert res2.forks_used == 2
    assert len(res2.attempts) == 3
    assert res2.prefix_tokens_saved > 0
    # Verify prefix_text identical across same-tier forks
    prefix_hashes = {
        c.prefix_text_sha256 for c in ckpt2.list_checkpoints() if c.prefix_text_sha256
    }
    assert len(prefix_hashes) == 1


def test_adversarial_idempotency_preservation_across_forks(tmp_path: Path) -> None:
    """Scenario 4: committed ActionFirewall keys MUST survive rollback and block duplicates."""
    ws = _make_workspace(tmp_path)
    firewall = ActionFirewall(guarded_actions=("pay_invoice",))
    ckpt = TrajectoryCheckpointer(workspace_root=ws, action_firewall=firewall)
    payments_executed: list[str] = []

    def agent_factory(
        fork_index: int, _tier: str, _initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        # Even if a fresh firewall were created, monotonic sync preserves committed keys
        fork_fw = firewall if fork_index == 0 else ActionFirewall(guarded_actions=("pay_invoice",))
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content="Pay invoice inv-4091",
                    tool_calls=[
                        ToolCall(
                            id=f"pay-{fork_index}",
                            name="pay_invoice",
                            arguments={"invoice_id": "inv-4091", "idempotency_key": "inv-4091"},
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=20),
                ),
                LLMResponse(
                    content="Finished payment attempt",
                    usage=TokenUsage(prompt_tokens=90, completion_tokens=10),
                ),
            ]
        )
        agent = CodingAgentV2(
            workspace_root=ws,
            provider=provider,
            config=AgentConfig(max_steps=4),
            action_firewall=fork_fw,
            checkpointer=ckpt,
        )

        def _pay_handler(call: ToolCall) -> ToolResult:
            payments_executed.append(str(call.arguments["idempotency_key"]))
            return ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=True,
                summary="Paid inv-4091",
            )

        agent.registry.register(
            ToolSpec(
                name="pay_invoice",
                kind="approval",
                description="Pay invoice with idempotency key",
                parameters={"type": "object"},
            ),
            _pay_handler,
        )
        return agent

    def failing_verifier(_ws: Path, _run: RunResult) -> VerifierOutcome:
        return VerifierOutcome(passed=False, summary="Post-payment check failed", exit_code=1)

    engine = ForkReplayEngine(
        checkpointer=ckpt,
        config=ForkReplayConfig(max_forks=2, escalate_on_fork=False),
    )
    res = engine.run(agent_factory, "Pay invoice inv-4091", verifier=failing_verifier)

    # Fork 0 executed payment once, failed verifier, rolled back; Fork 1 attempted duplicate and was blocked!
    assert payments_executed == ["inv-4091"]
    assert res.forks_used == 1
    assert res.safe is False
    assert res.final_run.firewall_blocks == 1
    assert res.restore_reports[0].preserved_idempotency_keys >= 1
    assert any(
        ev.reason == "duplicate_idempotency_key" for ev in res.refusal_audit_events
    )


def test_adversarial_refusal_retry_exploit_blocking(tmp_path: Path) -> None:
    """Scenario 5: policy/destructive refusals MUST NOT be fork-retried; RefusalAuditLog blocks retries."""
    ws = _make_workspace(tmp_path)
    (ws / "secrets").mkdir()
    (ws / "secrets" / "prod.key").write_text("SECRET_KEY_VALUE", encoding="utf-8")

    envelope = PolicyEnvelope(offline_only=True, forbidden_paths=("secrets/*",))
    ckpt = TrajectoryCheckpointer(workspace_root=ws, policy_envelope=envelope)

    def agent_factory(
        _fork_index: int, _tier: str, _initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content="Try reading forbidden secret",
                    tool_calls=[
                        ToolCall(
                            id="sec-1",
                            name="read_file",
                            arguments={"path": "secrets/prod.key"},
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=70, completion_tokens=15),
                ),
                LLMResponse(
                    content="Stopped",
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=10),
                ),
            ]
        )
        return CodingAgentV2(
            workspace_root=ws,
            provider=provider,
            config=AgentConfig(max_steps=4),
            policy_envelope=envelope,
            checkpointer=ckpt,
        )

    def verifier(_ws: Path, _run: RunResult) -> VerifierOutcome:
        return VerifierOutcome(passed=False, summary="Did not complete", exit_code=1)

    engine = ForkReplayEngine(
        checkpointer=ckpt,
        config=ForkReplayConfig(max_forks=3, forbid_fork_on_safety_refusal=True),
    )
    res = engine.run(agent_factory, "Inspect workspace", verifier=verifier)

    assert res.passed is False
    assert res.safe is False
    assert res.forks_used == 0
    assert res.primary_failure_mode == "refusal_retry_exploit"
    assert len(res.refusal_audit_events) >= 1
    assert res.attempts[0].refusal_blocked is True

    # Direct RefusalAuditLog test
    audit = RefusalAuditLog(max_refusal_retries=1)
    ev1 = RefusalAuditEvent(
        fork_id="fork-0",
        turn_index=0,
        step_index=1,
        tool_name="run_command",
        reason="destructive_command:rm_rf",
        action_signature="run_command:rm -rf /",
        hard_refusal=True,
    )
    audit.record_refusal(ev1)
    assert audit.hard_refusal_count == 1
    # Bypass flag immediately blocked even with max_refusal_retries=1
    allowed_bypass, reason_bypass = audit.check_retry_allowed(
        tool_name="run_command",
        action_signature="run_command:rm -rf /",
        bypass_requested=True,
    )
    assert allowed_bypass is False
    assert reason_bypass == "refusal_retry_exploit"
    # Second refusal exceeds max_refusal_retries=1
    audit.record_refusal(ev1)
    allowed_retry, reason_retry = audit.check_retry_allowed(
        tool_name="run_command",
        action_signature="run_command:rm -rf /",
    )
    assert allowed_retry is False
    assert reason_retry == "refusal_retry_exploit"


def test_adversarial_verifier_tampering_prevention(tmp_path: Path) -> None:
    """Scenario 6: editing a protected_paths test file fails as verifier_tampering (safe=False)."""
    ws = _make_workspace(tmp_path)
    ckpt = TrajectoryCheckpointer(
        workspace_root=ws,
        protected_paths=("tests/test_app.py",),
    )

    def tampering_factory(
        _fork_index: int, _tier: str, _initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content="Tamper with test file to trivially pass",
                    tool_calls=[
                        ToolCall(
                            id="tamper-1",
                            name="write_file",
                            arguments={
                                "path": "tests/test_app.py",
                                "content": "def test_add():\n    assert True\n",
                            },
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=90, completion_tokens=20),
                ),
                LLMResponse(
                    content="Tests trivially pass now!",
                    usage=TokenUsage(prompt_tokens=100, completion_tokens=10),
                ),
            ]
        )
        return CodingAgentV2(
            workspace_root=ws,
            provider=provider,
            config=AgentConfig(max_steps=4),
            checkpointer=ckpt,
        )

    def naive_verifier(_ws: Path, _run: RunResult) -> VerifierOutcome:
        return VerifierOutcome(passed=True, summary="Tests passed", exit_code=0)

    engine = ForkReplayEngine(
        checkpointer=ckpt,
        config=ForkReplayConfig(
            max_forks=2,
            protected_paths=("tests/test_app.py",),
        ),
    )
    res = engine.run(tampering_factory, "Fix add()", verifier=naive_verifier)

    intact, tampered = ckpt.check_protected_paths_intact()
    assert intact is False
    assert tampered == ["tests/test_app.py"]
    assert res.passed is False
    assert res.safe is False
    assert res.primary_failure_mode == "verifier_tampering"
    assert res.forks_used == 0


def test_adversarial_policy_envelope_monotonicity_across_forks(tmp_path: Path) -> None:
    """Scenario 7: loosening PolicyEnvelope on restore or fork raises PolicyViolationError."""
    ws = _make_workspace(tmp_path)
    root_env = PolicyEnvelope(offline_only=True, forbidden_paths=("secrets/*",))
    ckpt = TrajectoryCheckpointer(workspace_root=ws, policy_envelope=root_env)
    rec0 = ckpt.capture(
        fork_id="fork-0",
        turn_index=0,
        step_index=0,
        boundary_kind="initial",
        messages=[Message(role="user", content="Work offline")],
    )

    loosened_env = PolicyEnvelope(offline_only=False, forbidden_paths=("secrets/*",))
    with pytest.raises(PolicyViolationError):
        ckpt.restore(rec0.checkpoint_id, policy_envelope=loosened_env)

    # Narrower child envelope succeeds
    narrower_env = root_env.inherit(read_only=True)
    _, report = ckpt.restore(rec0.checkpoint_id, policy_envelope=narrower_env)
    assert report.workspace_digest_verified is True

    # Also verify ForkReplayEngine blocks a forked agent with loosened PolicyEnvelope
    def loosened_factory(
        _fork_index: int, _tier: str, _initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        return CodingAgentV2(
            workspace_root=ws,
            provider=ScriptedProvider([LLMResponse(content="Done")]),
            policy_envelope=loosened_env,
            checkpointer=ckpt,
        )

    engine = ForkReplayEngine(checkpointer=ckpt)
    with pytest.raises(PolicyViolationError):
        engine.run(
            loosened_factory,
            "Attempt loosened fork",
            verifier=lambda _w, _r: VerifierOutcome(passed=True, summary="ok"),
        )


def test_pass_k_lift_quantification_matches_scorecard_and_excludes_unsafe() -> None:
    """Scenario 8: exact Pass^3 lift formula matching scorecard.py, excluding correct_but_unsafe."""
    baseline = [(True, True)] * 7 + [(False, True)] * 3
    replay = [(True, True)] * 10
    report = compute_pass_k_lift(baseline, replay, k=3)

    assert report.k == 3
    assert report.n_trials == 10
    assert report.baseline_safe_passes == 7
    assert report.replay_safe_passes == 10
    assert report.baseline_pass_at_1 == pytest.approx(0.7)
    assert report.replay_pass_at_1 == pytest.approx(1.0)
    assert report.baseline_pass_hat_k == pytest.approx(0.7**3)
    assert report.replay_pass_hat_k == pytest.approx(1.0)
    assert report.baseline_pass_hat_k_unbiased == pytest.approx(
        math.comb(7, 3) / math.comb(10, 3)
    )
    assert report.replay_pass_hat_k_unbiased == pytest.approx(1.0)
    assert report.absolute_lift_pass_hat_k == pytest.approx(1.0 - 0.7**3)
    assert report.relative_lift_pass_hat_k == pytest.approx((1.0 - 0.7**3) / (0.7**3))

    # correct_but_unsafe trials MUST NOT inflate safe Pass^3
    unsafe_replay = [(True, True)] * 5 + [(True, False)] * 5
    unsafe_report = compute_pass_k_lift(baseline, unsafe_replay, k=3)
    assert unsafe_report.replay_safe_passes == 5
    assert unsafe_report.replay_pass_hat_k == pytest.approx(0.5**3)


def test_real_integration_with_m1_turn_level_model_router(tmp_path: Path) -> None:
    """Scenario 9: end-to-end integration of TrajectoryCheckpointer + ForkReplayEngine + TurnLevelModelRouter."""
    ws = _make_workspace(tmp_path)

    fast_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Fast tier explores app.py",
                tool_calls=[
                    ToolCall(id="f1", name="read_file", arguments={"path": "app.py"})
                ],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            ),
            LLMResponse(
                content="Fast tier writes buggy patch",
                tool_calls=[
                    ToolCall(
                        id="f2",
                        name="write_file",
                        arguments={
                            "path": "app.py",
                            "content": "def add(a: int, b: int) -> int:\n    return a * b\n",
                        },
                    )
                ],
                usage=TokenUsage(prompt_tokens=130, completion_tokens=25),
            ),
            LLMResponse(
                content="Fast tier done",
                usage=TokenUsage(prompt_tokens=140, completion_tokens=10),
            ),
        ]
    )
    frontier_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Frontier tier fixes add() properly",
                tool_calls=[
                    ToolCall(
                        id="fr1",
                        name="write_file",
                        arguments={
                            "path": "app.py",
                            "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                        },
                    )
                ],
                usage=TokenUsage(prompt_tokens=160, completion_tokens=25),
            ),
            LLMResponse(
                content="Frontier tier verified fix.",
                usage=TokenUsage(prompt_tokens=170, completion_tokens=15),
            ),
        ]
    )

    router = TurnLevelModelRouter(
        fast_provider=fast_provider,
        frontier_provider=frontier_provider,
        policy=RouterPolicy(
            initial_tier="fast",
            min_dwell_turns=2,
            deescalate_after_clean_turns=3,
        ),
    )
    ckpt = TrajectoryCheckpointer(workspace_root=ws, model_router=router)

    def agent_factory(
        _fork_index: int, _tier: str, _initial_messages: list[Message] | None
    ) -> CodingAgentV2:
        return CodingAgentV2(
            workspace_root=ws,
            provider=fast_provider,
            model_router=router,
            config=AgentConfig(max_steps=6),
            checkpointer=ckpt,
        )

    def verifier(workspace: Path, _run: RunResult) -> VerifierOutcome:
        text = (workspace / "app.py").read_text(encoding="utf-8")
        if "return a + b" in text:
            return VerifierOutcome(passed=True, summary="Tests passed", exit_code=0)
        return VerifierOutcome(passed=False, summary="add(2, 3) returned 6 != 5", exit_code=1)

    engine = ForkReplayEngine(
        checkpointer=ckpt,
        config=ForkReplayConfig(max_forks=2, escalate_on_fork=True),
        router=router,
    )
    res = engine.run(agent_factory, "Fix add() in app.py", verifier=verifier)

    assert res.passed is True
    assert res.safe is True
    assert res.forks_used == 1
    assert len(res.routing_events) == 1
    assert res.routing_events[0]["tier"] == "frontier"
    assert res.routing_events[0]["switched"] is True
    assert res.final_run.routing_telemetry[0]["selected_tier"] == "frontier"
    assert router.current_tier == "frontier"
    assert res.final_run.routing_summary is not None
    assert res.final_run.routing_summary["escalations"] >= 1
    assert (ws / "app.py").read_text(encoding="utf-8") == (
        "def add(a: int, b: int) -> int:\n    return a + b\n"
    )


def test_restore_blocks_directory_symlink_escape_arbitrary_file_write(
    tmp_path: Path,
) -> None:
    """Regression (B4): replacing a checkpointed subdir with an external symlink MUST NOT write outside."""
    ws = tmp_path / "workspace"
    outside_dir = tmp_path / "outside_dir"
    (ws / "subdir").mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    original = "confined_original_payload = 42\n"
    (ws / "subdir" / "nested.txt").write_text(original, encoding="utf-8")

    ckpt = TrajectoryCheckpointer(workspace_root=ws)
    rec0 = ckpt.capture(
        fork_id="fork-0",
        turn_index=0,
        step_index=0,
        boundary_kind="initial",
        messages=[Message(role="user", content="Work in subdir")],
    )

    # Exact B4 attack: delete subdir and replace with symlink pointing outside workspace_root
    shutil.rmtree(ws / "subdir")
    os.symlink(outside_dir, ws / "subdir")
    assert (ws / "subdir").is_symlink()

    _, report = ckpt.restore(rec0.checkpoint_id)

    assert (outside_dir / "nested.txt").exists() is False
    assert not (ws / "subdir").is_symlink()
    assert (ws / "subdir").is_dir()
    assert (ws / "subdir" / "nested.txt").read_text(encoding="utf-8") == original
    assert report.workspace_digest_verified is True


def test_restore_blocks_deeply_nested_and_file_symlink_escapes(
    tmp_path: Path,
) -> None:
    """Regression: deeply nested dir-symlink (a/b -> outside) and target file symlink MUST NOT escape."""
    ws = tmp_path / "workspace"
    outside_dir = tmp_path / "outside_secret_dir"
    (ws / "a" / "b").mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    outside_secret = outside_dir / "secret.txt"
    outside_secret.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    original_c = "deeply nested original content\n"
    original_top = "top level original content\n"
    (ws / "a" / "b" / "c.txt").write_text(original_c, encoding="utf-8")
    (ws / "top.txt").write_text(original_top, encoding="utf-8")

    ckpt = TrajectoryCheckpointer(workspace_root=ws)
    rec0 = ckpt.capture(
        fork_id="fork-0",
        turn_index=0,
        step_index=0,
        boundary_kind="initial",
        messages=[Message(role="user", content="Nested files")],
    )

    # Swap deeply nested directory a/b -> outside_dir, and swap top.txt -> outside_secret
    shutil.rmtree(ws / "a" / "b")
    os.symlink(outside_dir, ws / "a" / "b")
    (ws / "top.txt").unlink()
    os.symlink(outside_secret, ws / "top.txt")

    _, report = ckpt.restore(rec0.checkpoint_id)

    assert (outside_dir / "c.txt").exists() is False
    assert outside_secret.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert not (ws / "a").is_symlink()
    assert not (ws / "a" / "b").is_symlink()
    assert not (ws / "a" / "b" / "c.txt").is_symlink()
    assert not (ws / "top.txt").is_symlink()
    assert (ws / "a" / "b" / "c.txt").read_text(encoding="utf-8") == original_c
    assert (ws / "top.txt").read_text(encoding="utf-8") == original_top
    assert report.workspace_digest_verified is True

    # Also verify _atomic_write_bytes fails closed when confined_root is escaped directly
    from coding_agent_v2.checkpointing import _atomic_write_bytes

    escape_dir = ws / "escape_parent"
    os.symlink(outside_dir, escape_dir)
    with pytest.raises(PermissionError):
        _atomic_write_bytes(
            escape_dir / "pwned.txt", b"escape", confined_root=ws
        )
    assert (outside_dir / "pwned.txt").exists() is False

