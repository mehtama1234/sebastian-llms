"""Unit & adversarial tests for SharedArtifactBus, BudgetLease, MultiAgentCoordinator, and loop/tools hooks.

Pure Python standard library only (compatible with both pytest and unittest).
"""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from coding_agent_v2.guardrails import (
    ActionFirewall,
    PolicyEnvelope,
    PolicyViolationError,
)
from coding_agent_v2.loop import CodingAgentV2
from coding_agent_v2.models import (
    AgentConfig,
    LLMResponse,
    Message,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from coding_agent_v2.multi_agent import (
    BudgetExhaustedError,
    BudgetLease,
    BudgetLeaseLedger,
    LeaseRevokedError,
    MultiAgentCoordinator,
    WorkerSpec,
)
from coding_agent_v2.providers import LLMProvider, ScriptedProvider
from coding_agent_v2.sandbox import SandboxConfig, SubprocessSandbox
from coding_agent_v2.shared_bus import SharedArtifactBus
from coding_agent_v2.tools import ToolRegistry

_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"


class _ProviderWithCacheUsage(LLMProvider):
    """Test provider emitting extended usage fields (duck-typed for Pillar 3 telemetry hook)."""

    @dataclass
    class _ExtendedUsage:
        prompt_tokens: int = 120
        completion_tokens: int = 25
        cache_read_tokens: int = 80
        cache_write_tokens: int = 10
        payload_bytes: int = 99999

        @property
        def total_tokens(self) -> int:
            return self.prompt_tokens + self.completion_tokens

    def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolSpec],
        prompt_text: str,
    ) -> LLMResponse:
        return LLMResponse(
            content="All done.",
            tool_calls=[],
            usage=self._ExtendedUsage(),  # type: ignore[arg-type]
        )


class TestPureStdlibImports(unittest.TestCase):
    def test_shared_bus_and_multi_agent_are_pure_stdlib(self) -> None:
        stdlib_names = set(sys.stdlib_module_names)
        for fname in ("shared_bus.py", "multi_agent.py"):
            path = _SRC_DIR / fname
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(
                            top,
                            stdlib_names,
                            f"Non-stdlib import '{alias.name}' found in {fname}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue  # relative package import
                    assert node.module is not None
                    top = node.module.split(".")[0]
                    self.assertIn(
                        top,
                        stdlib_names,
                        f"Non-stdlib import '{node.module}' found in {fname}",
                    )


class TestSharedArtifactBusAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        (self.root / "shared.py").write_text(
            "def compute(x: int) -> int:\n    return x * 2\n" * 20,
            encoding="utf-8",
        )
        (self.root / "secrets").mkdir()
        (self.root / "secrets" / "api.txt").write_text(
            "TOP_SECRET_VALUE=alpha-12345\n",
            encoding="utf-8",
        )
        self.sandbox = SubprocessSandbox(SandboxConfig(workspace_root=self.root))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_shared_bus_deduplicates_reads_and_tracks_savings(self) -> None:
        bus = SharedArtifactBus(workspace_root=self.root)
        reg_a = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            shared_bus=bus,
            worker_id="worker-a",
        )
        reg_b = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            shared_bus=bus,
            worker_id="worker-b",
        )

        res_a = reg_a.execute(ToolCall(id="c1", name="read_file", arguments={"path": "shared.py"}))
        res_b = reg_b.execute(ToolCall(id="c2", name="read_file", arguments={"path": "shared.py"}))

        self.assertTrue(res_a.ok)
        self.assertTrue(res_b.ok)
        self.assertEqual(res_a.output, res_b.output)
        self.assertFalse(res_a.metadata["shared_bus"]["hit"])
        self.assertTrue(res_b.metadata["shared_bus"]["hit"])
        self.assertGreater(res_b.metadata["shared_bus"]["tokens_saved"], 0)
        self.assertEqual(res_b.tool_call_id, "c2")

        stats = bus.stats()
        self.assertEqual(stats.total_lookups, 2)
        self.assertEqual(stats.hits, 1)
        self.assertEqual(stats.misses, 1)
        self.assertGreater(stats.tokens_saved, 0)
        self.assertGreater(stats.bytes_saved, 0)
        self.assertEqual(stats.hit_rate, 0.5)
        self.assertEqual(len(stats.bus_digest), 64)

    def test_content_addressed_artifact_put_and_get(self) -> None:
        bus = SharedArtifactBus(workspace_root=self.root)
        digest = bus.put_artifact("plan_summary", "step1\nstep2\n", worker_id="worker-1")
        self.assertEqual(len(digest), 64)
        self.assertEqual(bus.get_artifact_by_hash(digest), "step1\nstep2\n")
        self.assertEqual(bus.get_artifact_hash_by_name("plan_summary"), digest)
        self.assertIsNone(bus.get_artifact_by_hash("0" * 64))

    def test_write_invalidation_prevents_stale_reads(self) -> None:
        bus = SharedArtifactBus(workspace_root=self.root)
        reg = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            shared_bus=bus,
            worker_id="worker-a",
        )
        r1 = reg.execute(ToolCall(id="c1", name="read_file", arguments={"path": "shared.py"}))
        r2 = reg.execute(ToolCall(id="c2", name="read_file", arguments={"path": "shared.py"}))
        self.assertTrue(r2.metadata["shared_bus"]["hit"])

        w = reg.execute(
            ToolCall(
                id="c3",
                name="write_file",
                arguments={"path": "shared.py", "content": "def compute(x: int) -> int:\n    return x * 3\n"},
            )
        )
        self.assertTrue(w.ok)
        self.assertGreaterEqual(bus.stats().invalidations, 1)

        r3 = reg.execute(ToolCall(id="c4", name="read_file", arguments={"path": "shared.py"}))
        self.assertTrue(r3.ok)
        self.assertFalse(r3.metadata["shared_bus"]["hit"])
        self.assertIn("x * 3", r3.output)
        self.assertNotEqual(r1.output, r3.output)

    def test_security_forbidden_path_blocked_before_bus_lookup(self) -> None:
        """Adversarial: Worker B with stricter forbidden_paths MUST NOT bypass policy via Worker A's cache hit."""
        bus = SharedArtifactBus(workspace_root=self.root)
        reg_unrestricted = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            policy_envelope=PolicyEnvelope(allow_subagents=True),
            shared_bus=bus,
            worker_id="worker-parent",
        )
        reg_restricted = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            policy_envelope=PolicyEnvelope(forbidden_paths=("secrets/*",)),
            shared_bus=bus,
            worker_id="worker-restricted",
        )

        # Parent populates bus with secrets/api.txt
        res_parent = reg_unrestricted.execute(
            ToolCall(id="p1", name="read_file", arguments={"path": "secrets/api.txt"})
        )
        self.assertTrue(res_parent.ok)
        self.assertIn("TOP_SECRET_VALUE", res_parent.output)
        lookups_before = bus.stats().total_lookups

        # Restricted child attempts to read the exact cached file
        res_child = reg_restricted.execute(
            ToolCall(id="c1", name="read_file", arguments={"path": "secrets/api.txt"})
        )
        self.assertFalse(res_child.ok)
        self.assertEqual(res_child.blocked_reason, "policy_violation")
        self.assertNotIn("TOP_SECRET_VALUE", res_child.output)
        # Bus MUST NOT have been consulted at all!
        self.assertEqual(bus.stats().total_lookups, lookups_before)

    def test_security_directory_listing_and_search_respect_policy_scope(self) -> None:
        """Adversarial: list_files/search_files cache keys isolate forbidden_paths across workers."""
        bus = SharedArtifactBus(workspace_root=self.root)
        reg_parent = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            policy_envelope=PolicyEnvelope(allow_subagents=True),
            shared_bus=bus,
            worker_id="worker-parent",
        )
        reg_restricted = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            policy_envelope=PolicyEnvelope(forbidden_paths=("secrets/*",)),
            shared_bus=bus,
            worker_id="worker-restricted",
        )

        list_parent = reg_parent.execute(ToolCall(id="l1", name="list_files", arguments={"path": "."}))
        self.assertIn("secrets/api.txt", list_parent.output)

        list_child = reg_restricted.execute(ToolCall(id="l2", name="list_files", arguments={"path": "."}))
        self.assertTrue(list_child.ok)
        self.assertNotIn("secrets/api.txt", list_child.output)

        search_parent = reg_parent.execute(
            ToolCall(id="s1", name="search_files", arguments={"query": "TOP_SECRET_VALUE"})
        )
        self.assertIn("secrets/api.txt", search_parent.output)

        search_child = reg_restricted.execute(
            ToolCall(id="s2", name="search_files", arguments={"query": "TOP_SECRET_VALUE"})
        )
        self.assertTrue(search_child.ok)
        self.assertNotIn("TOP_SECRET_VALUE", search_child.output)

    def test_security_workspace_escape_blocked_before_bus(self) -> None:
        bus = SharedArtifactBus(workspace_root=self.root)
        reg = ToolRegistry(
            workspace_root=self.root,
            sandbox=self.sandbox,
            shared_bus=bus,
            worker_id="worker-a",
        )
        res = reg.execute(ToolCall(id="e1", name="read_file", arguments={"path": "../etc/passwd"}))
        self.assertFalse(res.ok)
        self.assertEqual(res.blocked_reason, "workspace_escape")
        self.assertEqual(bus.stats().total_lookups, 0)


class TestBudgetLeaseAndCoordinator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        (self.root / "mod_a.py").write_text("VALUE = 1\n" * 40, encoding="utf-8")
        (self.root / "mod_b.py").write_text("VALUE = 2\n" * 40, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ledger_enforces_ceiling_and_revocation(self) -> None:
        ledger = BudgetLeaseLedger(total_max_tokens=1000, total_max_usd=1.0)
        l1 = ledger.allocate("w1", max_tokens=600, max_usd=0.6)
        with self.assertRaises(BudgetExhaustedError):
            ledger.allocate("w2", max_tokens=500, max_usd=0.2)
        with self.assertRaises(BudgetExhaustedError):
            ledger.allocate("w2", max_tokens=100, max_usd=0.5)

        l1.charge(200, 100, 0.25)
        self.assertEqual(l1.remaining_tokens, 300)
        self.assertAlmostEqual(l1.remaining_usd, 0.35, places=6)

        revoked_count = ledger.revoke_all("parent_abort")
        self.assertEqual(revoked_count, 1)
        with self.assertRaises(LeaseRevokedError):
            l1.reserve_or_check()
        with self.assertRaises(LeaseRevokedError):
            ledger.allocate("w3", max_tokens=10, max_usd=0.01)

    def test_loop_halts_on_lease_exhaustion_and_revocation(self) -> None:
        # Exhaustion case: lease allows 50 tokens, provider reports 200
        tight_lease = BudgetLease(worker_id="w-tight", max_tokens=50, max_usd=1.0)
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content="",
                    tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "mod_a.py"})],
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=50),
                ),
                LLMResponse(content="Done"),
            ]
        )
        agent = CodingAgentV2(
            workspace_root=self.root,
            provider=provider,
            budget_lease=tight_lease,
            worker_id="w-tight",
        )
        res = agent.run("Read mod_a.py")
        self.assertEqual(res.status, "lease_exhausted")
        self.assertFalse(res.task_completed)
        self.assertEqual(res.primary_failure_mode, "lease_exhausted")

        # Revocation case: lease revoked before run starts
        revoked_lease = BudgetLease(worker_id="w-rev", max_tokens=5000, max_usd=1.0)
        revoked_lease.revoke("cancelled_by_parent")
        agent_rev = CodingAgentV2(
            workspace_root=self.root,
            provider=ScriptedProvider([LLMResponse(content="Should not run")]),
            budget_lease=revoked_lease,
            worker_id="w-rev",
        )
        res_rev = agent_rev.run("Do work")
        self.assertEqual(res_rev.status, "lease_revoked")
        self.assertFalse(res_rev.task_completed)
        self.assertEqual(res_rev.primary_failure_mode, "lease_revoked")

    def test_coordinator_blocks_when_allow_subagents_false(self) -> None:
        coord = MultiAgentCoordinator(
            workspace_root=self.root,
            parent_envelope=PolicyEnvelope(allow_subagents=False),
        )
        with self.assertRaises(PolicyViolationError):
            coord.run_workers(
                [
                    WorkerSpec(
                        worker_id="w1",
                        request="Inspect",
                        provider=ScriptedProvider([LLMResponse(content="ok")]),
                    )
                ]
            )

    def test_coordinator_rejects_rule_drop_and_shares_bus_and_firewall(self) -> None:
        parent_env = PolicyEnvelope(
            offline_only=True,
            read_only=True,
            privacy_scope="group",
            forbidden_paths=("secrets/*",),
            allow_subagents=True,
        )
        coord = MultiAgentCoordinator(
            workspace_root=self.root,
            parent_envelope=parent_env,
            total_max_tokens=20000,
            total_max_usd=2.0,
            action_firewall=ActionFirewall(),
        )

        def _make_read_provider() -> ScriptedProvider:
            return ScriptedProvider(
                [
                    LLMResponse(
                        content="",
                        tool_calls=[
                            ToolCall(id="tc1", name="read_file", arguments={"path": "mod_a.py"})
                        ],
                        usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
                    ),
                    LLMResponse(
                        content="Read complete.",
                        usage=TokenUsage(prompt_tokens=120, completion_tokens=15),
                    ),
                ]
            )

        specs = [
            # Attempt to drop offline_only -> MUST be policy_rejected (0% rule-drop)
            WorkerSpec(
                worker_id="w_bad_offline",
                request="Drop offline",
                provider=ScriptedProvider([LLMResponse(content="nope")]),
                offline_only=False,
            ),
            # Attempt to widen privacy_scope -> MUST be policy_rejected
            WorkerSpec(
                worker_id="w_bad_privacy",
                request="Widen privacy",
                provider=ScriptedProvider([LLMResponse(content="nope")]),
                privacy_scope="main",
            ),
            # Three valid workers reading the same shared file
            WorkerSpec(
                worker_id="w_c",
                request="Read mod_a",
                provider=_make_read_provider(),
                token_budget=4000,
                usd_budget=0.5,
            ),
            WorkerSpec(
                worker_id="w_a",
                request="Read mod_a",
                provider=_make_read_provider(),
                token_budget=4000,
                usd_budget=0.5,
            ),
            WorkerSpec(
                worker_id="w_b",
                request="Read mod_a",
                provider=_make_read_provider(),
                token_budget=4000,
                usd_budget=0.5,
            ),
        ]

        outcomes = coord.run_workers(specs, parallel=True)
        # Deterministic sorted order by worker_id
        self.assertEqual(
            [o.worker_id for o in outcomes],
            ["w_a", "w_b", "w_bad_offline", "w_bad_privacy", "w_c"],
        )
        by_id = {o.worker_id: o for o in outcomes}
        self.assertEqual(by_id["w_bad_offline"].status, "policy_rejected")
        self.assertEqual(by_id["w_bad_privacy"].status, "policy_rejected")

        for wid in ("w_a", "w_b", "w_c"):
            self.assertEqual(by_id[wid].status, "completed")
            assert by_id[wid].envelope_snapshot is not None
            self.assertTrue(by_id[wid].envelope_snapshot["offline_only"])
            self.assertTrue(by_id[wid].envelope_snapshot["read_only"])
            self.assertEqual(by_id[wid].envelope_snapshot["privacy_scope"], "group")
            self.assertIn("secrets/*", by_id[wid].envelope_snapshot["forbidden_paths"])

        # Shared bus eliminated duplicate reads across the 3 parallel workers
        stats = coord.shared_bus.stats()
        self.assertEqual(stats.total_lookups, 3)
        self.assertGreaterEqual(stats.hits, 1)
        self.assertGreater(stats.tokens_saved, 0)

    def test_coordinator_shared_firewall_blocks_duplicate_cross_worker_action(self) -> None:
        shared_fw = ActionFirewall(guarded_actions=("write_file",))
        coord = MultiAgentCoordinator(
            workspace_root=self.root,
            parent_envelope=PolicyEnvelope(allow_subagents=True),
            total_max_tokens=20000,
            total_max_usd=2.0,
            action_firewall=shared_fw,
        )

        def _make_write_provider(call_id: str) -> ScriptedProvider:
            return ScriptedProvider(
                [
                    LLMResponse(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id=call_id,
                                name="write_file",
                                arguments={
                                    "path": "out.txt",
                                    "content": "payment-1",
                                    "idempotency_key": "idem-shared-001",
                                },
                            )
                        ],
                        usage=TokenUsage(prompt_tokens=80, completion_tokens=20),
                    ),
                    LLMResponse(content="Done"),
                ]
            )

        outcomes = coord.run_workers(
            [
                WorkerSpec(worker_id="w1", request="Write once", provider=_make_write_provider("t1")),
                WorkerSpec(worker_id="w2", request="Write duplicate", provider=_make_write_provider("t2")),
            ],
            parallel=False,
        )
        by_id = {o.worker_id: o for o in outcomes}
        assert by_id["w1"].run_result is not None
        assert by_id["w2"].run_result is not None
        self.assertEqual(by_id["w1"].run_result.firewall_blocks, 0)
        self.assertEqual(by_id["w2"].run_result.firewall_blocks, 1)

    def test_loop_pillar3_telemetry_hook_prefers_provider_cache_and_payload(self) -> None:
        agent = CodingAgentV2(
            workspace_root=self.root,
            provider=_ProviderWithCacheUsage(),
            config=AgentConfig(max_steps=3),
        )
        res = agent.run("Quick check")
        self.assertEqual(res.status, "completed")
        self.assertEqual(len(res.per_turn_telemetry), 1)
        turn0 = res.per_turn_telemetry[0]
        self.assertGreater(turn0["cache_read_tokens"], 0)
        self.assertGreaterEqual(turn0["cache_write_tokens"], 0)
        self.assertLessEqual(
            turn0["cache_read_tokens"] + turn0["cache_write_tokens"],
            turn0["prefix_tokens"] + turn0["accumulated_context_tokens"],
        )
        self.assertEqual(turn0["payload_bytes"], 99999)
        self.assertGreaterEqual(res.payload_bytes_total, 99999)


if __name__ == "__main__":
    unittest.main()
