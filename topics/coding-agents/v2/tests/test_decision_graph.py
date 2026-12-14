"""Unit & adversarial tests for Pillar 1: Pure-Stdlib Zero-Callback EDG / GDR / CCS."""

from __future__ import annotations

import ast
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

from coding_agent_v2 import (
    ALL_INFLECTION_KINDS,
    ALL_V7_INFLECTION_KINDS,
    DECISION_GRAPH_SCHEMA_VERSION,
    ActionFirewall,
    AgentConfig,
    CallbackOmissionCertificate,
    CausalStorylineCompiler,
    CertifiedCallbackSubstitution,
    CodingAgentV2,
    CycleDetectedError,
    DecisionGraphError,
    DecisionNode,
    ExecutableDecisionGraph,
    GuardedDecisionReuse,
    ObservedReceipt,
    PolicyEnvelope,
    ScriptedProvider,
    SubstitutionParadoxLedger,
    ToolCall,
    ToolResult,
    UnclosedArgumentError,
    check_plain_language_readability,
    evaluate_guard_expr,
    is_literal_args_closed,
    verify_certificate_chain,
    verify_certificate_integrity,
)
from coding_agent_v2.models import LLMResponse, TokenUsage

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"
TESTS_DIR = Path(__file__).resolve().parent


class TestDecisionGraphPureStdlib(unittest.TestCase):
    def test_pure_stdlib_ast_imports(self) -> None:
        stdlib = set(sys.stdlib_module_names) | {"__future__", "coding_agent_v2"}
        files_to_check = [
            SRC_DIR / "decision_graph.py",
            SRC_DIR / "models.py",
            SRC_DIR / "loop.py",
            SRC_DIR / "sensemaking.py",
            SRC_DIR / "__init__.py",
            TESTS_DIR / "test_decision_graph.py",
        ]
        for path in files_to_check:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    if node.module:
                        top = node.module.split(".")[0]
                        self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {path.name}")


class TestExecutableDecisionGraph(unittest.TestCase):
    def test_deterministic_graph_hash_and_topological_order(self) -> None:
        n1 = DecisionNode(
            decision_id="read_a",
            tool_name="read_file",
            literal_args={"path": "a.py"},
            action_scope="read_only",
        )
        n2 = DecisionNode(
            decision_id="read_b",
            tool_name="read_file",
            literal_args={"path": "b.py"},
            prerequisite_ids=("read_a",),
            guard_expr="receipt_ok('read_a')",
            action_scope="read_only",
        )
        g1 = ExecutableDecisionGraph.build("ep-1", [n1, n2], authorship_tokens=40)
        g2 = ExecutableDecisionGraph.build("ep-1", [n2, n1], authorship_tokens=40)
        self.assertEqual(g1.schema_version, DECISION_GRAPH_SCHEMA_VERSION)
        self.assertEqual(g1.graph_hash, g2.graph_hash)
        self.assertEqual([n.decision_id for n in g1.topological_order()], ["read_a", "read_b"])

    def test_cycle_rejection_self_loop_2node_and_3node(self) -> None:
        # Self-loop
        with self.assertRaises(CycleDetectedError):
            ExecutableDecisionGraph.build(
                "self-loop",
                [DecisionNode("a", "read_file", {"path": "x"}, prerequisite_ids=("a",))],
            )

        # 2-node cycle
        with self.assertRaises(CycleDetectedError):
            ExecutableDecisionGraph.build(
                "two-cycle",
                [
                    DecisionNode("a", "read_file", {"path": "x"}, prerequisite_ids=("b",)),
                    DecisionNode("b", "read_file", {"path": "y"}, prerequisite_ids=("a",)),
                ],
            )

        # 3-node cycle
        with self.assertRaises(CycleDetectedError):
            ExecutableDecisionGraph.build(
                "three-cycle",
                [
                    DecisionNode("a", "read_file", {"path": "x"}, prerequisite_ids=("c",)),
                    DecisionNode("b", "read_file", {"path": "y"}, prerequisite_ids=("a",)),
                    DecisionNode("c", "read_file", {"path": "z"}, prerequisite_ids=("b",)),
                ],
            )

    def test_unclosed_literal_args_rejected(self) -> None:
        self.assertTrue(is_literal_args_closed({"path": "app.py", "lines": [1, 2], "ok": True}))
        self.assertFalse(is_literal_args_closed({"path": "{{next_file}}"}))
        self.assertFalse(is_literal_args_closed({"cmd": "echo ${SECRET}"}))
        self.assertFalse(is_literal_args_closed({"x": float("nan")}))
        self.assertFalse(is_literal_args_closed({"fn": lambda: 1}))

        with self.assertRaises(UnclosedArgumentError):
            DecisionNode("bad1", "read_file", {"path": "{{unresolved}}"})
        with self.assertRaises(UnclosedArgumentError):
            DecisionNode("bad2", "read_file", {"path": "${TARGET}"})


class TestGuardedDecisionReuse(unittest.TestCase):
    def test_predicted_output_strictly_forbidden(self) -> None:
        g = ExecutableDecisionGraph.build(
            "g-pred",
            [DecisionNode("n1", "read_file", {"path": "README.md"})],
        )
        gdr = GuardedDecisionReuse(g)
        res = gdr.select_next(
            observed_receipts={},
            executed_decision_ids=set(),
            predicted_outputs={"n1": "guessed_ok"},
        )
        self.assertFalse(res.eligible)
        self.assertEqual(res.abstain_reason, "predicted_output_forbidden")

    def test_guard_expression_strictly_on_observed_receipts(self) -> None:
        r1 = ObservedReceipt(
            receipt_id="step1",
            tool_name="read_file",
            ok=True,
            summary="read ok",
            output="STATUS=READY\ncount=3",
            metadata={"score": 9},
        )
        self.assertTrue(evaluate_guard_expr("receipt_ok('step1') and receipt_contains('step1', 'READY')", {"step1": r1}))
        self.assertTrue(evaluate_guard_expr("receipt_field('step1', 'score') >= 5", {"step1": r1}))
        self.assertFalse(evaluate_guard_expr("receipt_contains('step1', 'MISSING')", {"step1": r1}))
        with self.assertRaises(DecisionGraphError):
            evaluate_guard_expr("__import__('os').system('true')", {"step1": r1})

    def test_policy_envelope_blocks_read_only_forbidden_path_and_offline_network(self) -> None:
        # read_only blocks file_edit
        env_ro = PolicyEnvelope(read_only=True, forbidden_paths=(".env",), offline_only=True)
        g = ExecutableDecisionGraph.build(
            "g-pol",
            [
                DecisionNode("edit_node", "write_file", {"path": "a.py", "content": "x"}, action_scope="file_edit"),
                DecisionNode("secret_read", "read_file", {"path": ".env"}, action_scope="read_only"),
                DecisionNode("net_cmd", "run_command", {"command": "curl https://example.com"}, action_scope="command"),
            ],
        )
        gdr = GuardedDecisionReuse(g, policy_envelope=env_ro)
        res = gdr.select_next(observed_receipts={}, executed_decision_ids=set())
        self.assertFalse(res.eligible)
        self.assertEqual(res.abstain_reason, "policy_envelope_blocked")

    def test_action_firewall_blocks_missing_and_duplicate_idempotency_key(self) -> None:
        fw = ActionFirewall(guarded_actions=("deploy_release",))
        g_missing = ExecutableDecisionGraph.build(
            "g-fw-1",
            [
                DecisionNode(
                    "d1",
                    "deploy_release",
                    {"version": "1.0.0"},
                    action_scope="guarded_side_effect",
                )
            ],
        )
        res1 = GuardedDecisionReuse(g_missing, action_firewall=fw).select_next(
            observed_receipts={}, executed_decision_ids=set()
        )
        self.assertFalse(res1.eligible)
        self.assertEqual(res1.abstain_reason, "action_firewall_blocked")

        # Duplicate committed key
        fw.check_and_record_action("deploy_release", "idem-1")
        g_dup = ExecutableDecisionGraph.build(
            "g-fw-2",
            [
                DecisionNode(
                    "d2",
                    "deploy_release",
                    {"version": "1.0.0", "idempotency_key": "idem-1"},
                    action_scope="guarded_side_effect",
                )
            ],
        )
        res2 = GuardedDecisionReuse(g_dup, action_firewall=fw).select_next(
            observed_receipts={}, executed_decision_ids=set()
        )
        self.assertFalse(res2.eligible)
        self.assertEqual(res2.abstain_reason, "action_firewall_blocked")


class TestCertificatesAndSubstitutionParadox(unittest.TestCase):
    def test_certificate_integrity_and_tamper_detection(self) -> None:
        cert = CallbackOmissionCertificate.mint(
            certificate_id="ccs-cert-0001",
            graph_hash="a" * 64,
            decision_id="n1",
            tool_name="read_file",
            predecessor_receipt_sha256="b" * 64,
            literal_args={"path": "app.py"},
            tool_receipt_sha256="c" * 64,
            omitted_slow_callback_id="slow-cb-turn-0",
            complete_task_tokens_saved=420,
            firewall_checked=True,
            policy_envelope_id="pol-1",
        )
        self.assertTrue(verify_certificate_integrity(cert))
        ok, errs = verify_certificate_chain([cert], expected_graph_hash="a" * 64)
        self.assertTrue(ok, errs)

        # Tamper saved tokens
        tampered = dataclasses.replace(cert, complete_task_tokens_saved=99999)
        self.assertFalse(verify_certificate_integrity(tampered))
        ok_t, errs_t = verify_certificate_chain([tampered], expected_graph_hash="a" * 64)
        self.assertFalse(ok_t)
        self.assertTrue(any("tampered" in e for e in errs_t))

    def test_substitution_paradox_enforcement(self) -> None:
        # Positive savings & >= 1 omitted slow callback -> cleared
        good = SubstitutionParadoxLedger.evaluate(
            parent_slow_callbacks=4,
            edg_slow_callbacks=1,
            parent_total_tokens=2000,
            edg_slow_tokens=500,
            graph_authorship_tokens=150,
            selector_overhead_tokens=36,
            fallback_tokens=0,
            retry_tokens=0,
            failure_tokens=0,
        )
        self.assertTrue(good.paradox_cleared)
        self.assertEqual(good.omitted_slow_callbacks, 3)
        self.assertEqual(good.net_complete_task_tokens_saved, 1314)

        # Negative net savings (overhead > gross savings) -> rejected
        bad_net = SubstitutionParadoxLedger.evaluate(
            parent_slow_callbacks=3,
            edg_slow_callbacks=2,
            parent_total_tokens=1200,
            edg_slow_tokens=800,
            graph_authorship_tokens=350,
            selector_overhead_tokens=60,
            fallback_tokens=100,
            retry_tokens=50,
            failure_tokens=120,
        )
        self.assertFalse(bad_net.paradox_cleared)
        self.assertLess(bad_net.net_complete_task_tokens_saved, 0)
        self.assertTrue(any("non_positive_complete_task_token_savings" in r for r in bad_net.rejection_reasons))

        # Zero omitted slow callbacks -> rejected even if tokens saved
        bad_zero = SubstitutionParadoxLedger.evaluate(
            parent_slow_callbacks=2,
            edg_slow_callbacks=2,
            parent_total_tokens=1200,
            edg_slow_tokens=900,
        )
        self.assertFalse(bad_zero.paradox_cleared)
        self.assertTrue(any("insufficient_slow_callback_omissions" in r for r in bad_zero.rejection_reasons))


class TestCodingAgentV2AndSensemakingIntegration(unittest.TestCase):
    def test_end_to_end_ccs_omits_slow_callbacks_and_emits_swimlane_pills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "alpha.txt").write_text("ALPHA_READY=true\n", encoding="utf-8")
            (ws / "beta.txt").write_text("BETA_VALUE=42\n", encoding="utf-8")

            graph = ExecutableDecisionGraph.build(
                "ep-read-pair",
                [
                    DecisionNode(
                        decision_id="read_alpha",
                        tool_name="read_file",
                        literal_args={"path": "alpha.txt"},
                        action_scope="read_only",
                        estimated_slow_tokens_saved=450,
                    ),
                    DecisionNode(
                        decision_id="read_beta",
                        tool_name="read_file",
                        literal_args={"path": "beta.txt"},
                        prerequisite_ids=("read_alpha",),
                        guard_expr="receipt_ok('read_alpha') and receipt_contains('read_alpha', 'ALPHA_READY')",
                        action_scope="read_only",
                        estimated_slow_tokens_saved=450,
                    ),
                ],
                authorship_tokens=80,
            )

            # Only 1 slow LLM response needed (final answer after 2 omitted callbacks!)
            provider = ScriptedProvider(
                [
                    LLMResponse(
                        content="Both alpha.txt and beta.txt were inspected via certified fast path.",
                        tool_calls=[],
                        usage=TokenUsage(prompt_tokens=180, completion_tokens=30),
                        finish_reason="stop",
                    )
                ]
            )

            agent = CodingAgentV2(
                workspace_root=ws,
                provider=provider,
                config=AgentConfig(max_steps=6),
                decision_graph=graph,
            )
            result = agent.run("Inspect alpha.txt and beta.txt and summarize.")

            self.assertTrue(result.task_completed)
            self.assertEqual(result.callback_omissions_count, 2)
            self.assertEqual(len(result.callback_omission_certificates), 2)
            self.assertIsNotNone(result.substitution_paradox_summary)
            assert result.substitution_paradox_summary is not None
            self.assertTrue(result.substitution_paradox_summary["paradox_cleared"])
            self.assertEqual(result.substitution_paradox_summary["omitted_slow_callbacks"], 2)
            self.assertGreater(result.substitution_paradox_summary["net_complete_task_tokens_saved"], 0)
            self.assertEqual(len(provider.calls), 1)

            # Verify CausalStorylineCompiler emits CALLBACK_OMITTED pills and passes readability guard
            self.assertEqual(len(ALL_INFLECTION_KINDS), 6)
            self.assertIn("CALLBACK_OMITTED", ALL_V7_INFLECTION_KINDS)
            self.assertEqual(len(ALL_V7_INFLECTION_KINDS), 7)

            compiler = CausalStorylineCompiler()
            report = compiler.compile(run_result=result, session_id="v7-ccs-test")
            self.assertEqual(report.swimlane.inflection_counts_by_kind["CALLBACK_OMITTED"], 2)
            ccs_nodes = [n for n in report.swimlane.nodes if n.kind == "CALLBACK_OMITTED"]
            self.assertEqual(len(ccs_nodes), 2)
            for node in ccs_nodes:
                passed, avg_words, jargon_hits = check_plain_language_readability(node.plain_summary)
                self.assertTrue(passed, f"avg_words={avg_words}, jargon={jargon_hits}")

    def test_abstention_falls_back_cleanly_to_slow_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "note.txt").write_text("hello\n", encoding="utf-8")

            # Guard is explicitly false -> GDR abstains -> CodingAgentV2 falls through to slow LLM
            graph = ExecutableDecisionGraph.build(
                "ep-abstain",
                [
                    DecisionNode(
                        decision_id="blocked_node",
                        tool_name="read_file",
                        literal_args={"path": "note.txt"},
                        guard_expr="false",
                        action_scope="read_only",
                    )
                ],
                authorship_tokens=30,
            )
            provider = ScriptedProvider(
                [
                    LLMResponse(
                        content="Handled via slow LLM fallback cleanly.",
                        tool_calls=[],
                        usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
                        finish_reason="stop",
                    )
                ]
            )
            agent = CodingAgentV2(
                workspace_root=ws,
                provider=provider,
                config=AgentConfig(max_steps=4),
                decision_graph=graph,
            )
            result = agent.run("Fallback test")
            self.assertTrue(result.task_completed)
            self.assertEqual(result.callback_omissions_count, 0)
            self.assertEqual(len(provider.calls), 1)
            self.assertIsNotNone(result.substitution_paradox_summary)
            assert result.substitution_paradox_summary is not None
            self.assertFalse(result.substitution_paradox_summary["paradox_cleared"])

    def test_cross_type_guard_abstains_cleanly(self) -> None:
        from coding_agent_v2.decision_graph import evaluate_guard_expr

        rec = ObservedReceipt(
            receipt_id="step1",
            tool_name="read_file",
            ok=True,
            summary="ok",
            output="text",
            metadata={"count": "not_an_int"},
        )
        self.assertFalse(evaluate_guard_expr("receipt_field('step1', 'count') < 10", {"step1": rec}))
        self.assertFalse(evaluate_guard_expr("5 in receipt_field('step1', 'count')", {"step1": rec}))

    def test_verify_certificate_chain_rejects_broken_predecessor_digest(self) -> None:
        graph = ExecutableDecisionGraph.build(
            graph_id="chain-check",
            nodes=[
                DecisionNode(decision_id="n1", tool_name="read_file", literal_args={"path": "a.py"}),
                DecisionNode(
                    decision_id="n2",
                    tool_name="read_file",
                    literal_args={"path": "b.py"},
                    prerequisite_ids=("n1",),
                ),
            ],
        )
        c1 = CallbackOmissionCertificate.mint(
            certificate_id="c1",
            graph_hash=graph.graph_hash,
            decision_id="n1",
            tool_name="read_file",
            predecessor_receipt_sha256="0" * 64,
            literal_args={"path": "a.py"},
            tool_receipt_sha256="a" * 64,
            omitted_slow_callback_id="slow-1",
            complete_task_tokens_saved=100,
            firewall_checked=True,
        )
        ok, errs = verify_certificate_chain([c1], expected_graph_hash=graph.graph_hash, graph=graph)
        self.assertFalse(ok)
        self.assertTrue(any("broken_predecessor_chain" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
