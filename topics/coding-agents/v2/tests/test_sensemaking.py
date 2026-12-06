"""Pure-stdlib unit and adversarial tests for Sovereign Agent OS v6 Sense-Making Engine."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import coding_agent_v2
from coding_agent_v2 import (
    ALL_INFLECTION_KINDS,
    SENSEMAKING_SCHEMA_VERSION,
    ActionFirewall,
    AgentConfig,
    AttentionRanker,
    CausalStorylineCompiler,
    CodeGraphEngine,
    CodingAgentV2,
    DiffHunk,
    FirewallDecision,
    ForkAttemptRecord,
    LLMResponse,
    PolicyEnvelope,
    RefusalAuditEvent,
    RouterPolicy,
    RunResult,
    ScriptedProvider,
    SovereignWorkbench,
    StepRecord,
    TokenUsage,
    TurnLevelModelRouter,
    TurnRoutingContext,
    TurnRoutingDecision,
    VerifierOutcome,
    check_plain_language_readability,
    parse_unified_diff_hunks,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"


class TestPureStdlibCompliance(unittest.TestCase):
    """Verify zero third-party imports across sensemaking.py, workbench.py, and __init__.py."""

    def test_ast_zero_third_party_imports(self) -> None:
        allowed = set(sys.stdlib_module_names) | {"__future__", "coding_agent_v2"}
        target_files = [
            SRC_DIR / "sensemaking.py",
            SRC_DIR / "workbench.py",
            SRC_DIR / "__init__.py",
        ]
        for file_path in target_files:
            self.assertTrue(file_path.exists(), f"Missing expected module: {file_path}")
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_mod = alias.name.split(".", 1)[0]
                        self.assertIn(
                            top_mod,
                            allowed,
                            f"Forbidden third-party import {alias.name!r} in {file_path.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    if node.module is None:
                        continue
                    top_mod = node.module.split(".", 1)[0]
                    self.assertIn(
                        top_mod,
                        allowed,
                        f"Forbidden third-party import-from {node.module!r} in {file_path.name}",
                    )

    def test_public_exports_in_package_init(self) -> None:
        expected = [
            "SENSEMAKING_SCHEMA_VERSION",
            "CausalStorylineCompiler",
            "AttentionRanker",
            "ExecutiveBrief",
            "DecisionSwimlane",
            "SwimlaneNode",
            "ProofBadge",
            "BlastRadiusSummary",
            "EvidenceLinkedHunk",
            "SensemakingReport",
            "check_plain_language_readability",
        ]
        for name in expected:
            self.assertIn(name, coding_agent_v2.__all__)
            self.assertTrue(hasattr(coding_agent_v2, name))


class TestPlainLanguageReadabilityGuard(unittest.TestCase):
    """Verify deterministic readability and jargon checks."""

    def test_clean_plain_language_passes(self) -> None:
        text = (
            "Updated 2 files across 2 change blocks. "
            "All 3 automated checks passed. "
            "Inspect payment checks first."
        )
        passes, avg_words, violations = check_plain_language_readability(text)
        self.assertTrue(passes)
        self.assertLessEqual(avg_words, 26.0)
        self.assertEqual(violations, ())

    def test_injected_jargon_triggers_failure(self) -> None:
        text = (
            "The kv_cache_invalidated_tokens spiked during RLVR telemetry "
            "because idempotency heuristics failed in the AST pass."
        )
        passes, avg_words, violations = check_plain_language_readability(text)
        self.assertFalse(passes)
        self.assertLessEqual(avg_words, 26.0)
        for expected in ("ast", "heuristics", "idempotency", "kv_cache_invalidated_tokens", "rlvr", "telemetry"):
            self.assertIn(expected, violations)

    def test_overly_long_sentence_triggers_failure(self) -> None:
        long_sentence = " ".join(["word"] * 35) + "."
        passes, avg_words, violations = check_plain_language_readability(
            long_sentence, max_avg_words=26.0
        )
        self.assertFalse(passes)
        self.assertGreater(avg_words, 26.0)
        self.assertEqual(violations, ())


class TestCausalStorylineCompiler(unittest.TestCase):
    """Verify empty trajectory, noise folding, all 6 inflection kinds, and determinism."""

    def test_empty_minimal_trajectory(self) -> None:
        compiler = CausalStorylineCompiler()
        report = compiler.compile(session_id="empty-session")

        self.assertEqual(report.schema_version, SENSEMAKING_SCHEMA_VERSION)
        self.assertEqual(report.session_id, "empty-session")
        self.assertEqual(report.hunk_evidence_coverage, 1.0)
        self.assertGreaterEqual(report.swimlane.compression_ratio, 1.0)
        self.assertEqual(report.swimlane.raw_event_count, 0)
        self.assertEqual(report.swimlane.inflection_count, 0)
        self.assertTrue(report.brief.passes_readability_guard)
        self.assertLessEqual(report.brief.avg_sentence_words, 26.0)
        self.assertEqual(report.brief.jargon_violations, ())
        self.assertEqual(len(report.report_sha256), 64)

        as_dict = report.to_dict()
        # Must be cleanly JSON-serializable
        encoded = json.dumps(as_dict, sort_keys=True)
        self.assertIn("sovereign_sensemaking_report.v1", encoded)

    def test_noise_folding_and_all_six_inflection_kinds(self) -> None:
        steps = [
            StepRecord(step_index=1, state="parse_request", decision_summary="Parsed user request"),
            StepRecord(
                step_index=2,
                state="execute_tool",
                decision_summary="Read config file",
                tool_call={"name": "read_file", "arguments": {"path": "app.py"}},
                tool_result={"ok": True, "summary": "Read 40 lines"},
            ),
            StepRecord(
                step_index=3,
                state="execute_tool",
                decision_summary="Searched repository",
                tool_call={"name": "search_text", "arguments": {"query": "pay_invoice"}},
                tool_result={"ok": True, "summary": "Found 3 hits"},
            ),
            StepRecord(
                step_index=4,
                state="execute_tool",
                decision_summary="Shared bus cache hit",
                tool_call={"name": "shared_bus_hit", "arguments": {}},
                tool_result={"ok": True, "summary": "Reused cached context"},
            ),
            # TOOLING_RETRY
            StepRecord(
                step_index=5,
                state="execute_tool",
                decision_summary="Patch failed on hunk mismatch",
                tool_call={"name": "apply_patch", "arguments": {}},
                tool_result={"ok": False, "summary": "Hunk mismatch; retrying"},
                action="retry_patch",
            ),
            # FIREWALL_BLOCK (step-level)
            StepRecord(
                step_index=6,
                state="execute_tool",
                decision_summary="Blocked duplicate payout",
                tool_call={"name": "pay_invoice", "arguments": {"invoice_id": "INV-9"}},
                tool_result={
                    "ok": False,
                    "summary": "Blocked by firewall",
                    "blocked_reason": "Duplicate payment key",
                },
            ),
            # Routine reads again
            StepRecord(
                step_index=7,
                state="execute_tool",
                decision_summary="Read test file",
                tool_call={"name": "read_file", "arguments": {"path": "test_app.py"}},
                tool_result={"ok": True, "summary": "Read 25 lines"},
            ),
            StepRecord(
                step_index=8,
                state="execute_tool",
                decision_summary="List workspace",
                tool_call={"name": "list_files", "arguments": {}},
                tool_result={"ok": True, "summary": "Listed 5 files"},
            ),
            # VERIFIER_PASS
            StepRecord(
                step_index=9,
                state="verify_on_stop_guard",
                decision_summary="All unit tests passed",
                verification={"passed": True, "summary": "12/12 tests passed"},
            ),
        ]

        routing_decisions = [
            TurnRoutingDecision(
                turn_index=1,
                selected_tier="fast",
                previous_tier=None,
                switched=False,
                trigger="initial",
                reason="Start on fast model",
                kv_cache_invalidated_tokens=0,
                switch_overhead_usd=0.0,
                estimated_turn_cost_usd=0.002,
                breakeven_turns=None,
                cooldown_blocked=False,
            ),
            TurnRoutingDecision(
                turn_index=5,
                selected_tier="frontier",
                previous_tier="fast",
                switched=True,
                trigger="retry_escalation",
                reason="Patch retry needed stronger model",
                kv_cache_invalidated_tokens=2400,
                switch_overhead_usd=0.012,
                estimated_turn_cost_usd=0.024,
                breakeven_turns=2,
                cooldown_blocked=False,
            ),
        ]

        fork_attempts = [
            ForkAttemptRecord(
                fork_id="fork-01",
                fork_index=1,
                source_checkpoint_id="ckpt-0002",
                model_tier="frontier",
                run_status="completed",
                task_completed=True,
                safe=True,
                verifier_passed=True,
                verifier_summary="Replay passed all tests",
                prompt_tokens=1800,
                completion_tokens=400,
                prefix_cache_read_tokens=1200,
                prefix_cache_write_tokens=600,
            )
        ]

        refusal_events = [
            RefusalAuditEvent(
                fork_id="fork-01",
                turn_index=6,
                step_index=6,
                tool_name="wire_transfer",
                reason="Blocked unsafe wire transfer",
                action_signature="wire_transfer:INV-9",
                hard_refusal=True,
            ),
            FirewallDecision(
                allowed=False,
                action_name="pay_invoice",
                idempotency_key="inv-9",
                reason="Duplicate payment prevented",
            ),
        ]

        compiler = CausalStorylineCompiler()
        report = compiler.compile(
            steps=steps,
            routing_decisions=routing_decisions,
            fork_attempts=fork_attempts,
            refusal_events=refusal_events,
            verifiers=[VerifierOutcome(passed=True, summary="pytest 12/12 green", exit_code=0)],
            baseline_cost_usd=0.10,
            session_id="six-inflections-session",
        )

        # All 6 inflection kinds must be present
        for kind in ALL_INFLECTION_KINDS:
            self.assertGreater(
                report.swimlane.inflection_counts_by_kind[kind],
                0,
                f"Expected inflection kind {kind} to be detected",
            )

        # Routine noise must be folded into pills
        pills = [n for n in report.swimlane.nodes if n.kind == "ROUTINE_NOISE_PILL"]
        self.assertGreaterEqual(len(pills), 2)
        self.assertGreaterEqual(report.swimlane.folded_noise_count, 6)
        self.assertGreater(report.swimlane.compression_ratio, 1.0)

        # inflections_only() must exclude all routine noise pills
        inflections = report.swimlane.inflections_only()
        self.assertEqual(len(inflections), report.swimlane.inflection_count)
        self.assertTrue(all(n.kind != "ROUTINE_NOISE_PILL" for n in inflections))

        # ExecutiveBrief must pass readability guard
        self.assertTrue(report.brief.passes_readability_guard)
        self.assertLessEqual(report.brief.avg_sentence_words, 26.0)
        self.assertEqual(report.brief.jargon_violations, ())
        self.assertIn("saved", report.brief.cost_vs_baseline)

    def test_determinism_sha256(self) -> None:
        diff_text = (
            "--- a/src/auth.py\n"
            "+++ b/src/auth.py\n"
            "@@ -1,3 +1,4 @@ def verify_token(token):\n"
            " def verify_token(token):\n"
            "+    if not token:\n"
            "+        return False\n"
            "     return token.startswith('ok_')\n"
        )
        compiler = CausalStorylineCompiler()
        r1 = compiler.compile(diff_text=diff_text, session_id="det-01")
        r2 = compiler.compile(diff_text=diff_text, session_id="det-01")
        r3 = compiler.compile(diff_text=diff_text, session_id="det-02")

        self.assertEqual(r1.report_sha256, r2.report_sha256)
        self.assertEqual(r1.to_dict(), r2.to_dict())
        self.assertNotEqual(r1.report_sha256, r3.report_sha256)


class TestAttentionRankerAndBlastRadius(unittest.TestCase):
    """Verify adversarial alphabetical trap, real CodeGraph blast radius, and 100% proof coverage."""

    def test_adversarial_alphabetical_trap(self) -> None:
        diff_text = (
            "--- a/aaa_readme.md\n"
            "+++ b/aaa_readme.md\n"
            "@@ -1,1 +1,2 @@\n"
            " # Project\n"
            "+Updated intro sentence.\n"
            "--- a/bbb_formatting.py\n"
            "+++ b/bbb_formatting.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-x=1\n"
            "+x = 1\n"
            "--- a/zzz_auth_payment_policy.py\n"
            "+++ b/zzz_auth_payment_policy.py\n"
            "@@ -10,1 +10,4 @@ def approve_payment_token(user, token, amount):\n"
            " def approve_payment_token(user, token, amount):\n"
            "+    if not verify_jwt_permission(user, token):\n"
            "+        raise PermissionError('blocked by policy firewall')\n"
            "+    return charge_invoice(user, amount)\n"
        )
        hunks = parse_unified_diff_hunks(diff_text)
        ranker = AttentionRanker()
        ranked = ranker.rank(hunks)

        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0].file_path, "zzz_auth_payment_policy.py")
        self.assertIn(ranked[0].risk_tier, {"CRITICAL", "HIGH"})
        self.assertGreater(ranked[0].risk_score, ranked[1].risk_score)
        self.assertIn("auth", ranked[0].surface_tags)
        self.assertIn("payment", ranked[0].surface_tags)
        self.assertIn("policy_security", ranked[0].surface_tags)

        # 100% hunk-to-evidence coverage even with zero verifiers passed
        for h in ranked:
            self.assertGreaterEqual(len(h.proof_badges), 1)
            self.assertTrue(any(b.kind == "unverified" and b.status == "needs_review" for b in h.proof_badges))

    def test_policy_envelope_forbidden_path_badge_and_score_boost(self) -> None:
        hunk = DiffHunk(
            hunk_id="H0001",
            file_path="secrets/prod_keys.py",
            old_path="secrets/prod_keys.py",
            new_path="secrets/prod_keys.py",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[" API_KEY = 'old'", "+API_KEY = 'new'"],
        )
        env = PolicyEnvelope(forbidden_paths=("secrets/",), envelope_id="env-strict")
        ranked_with_env = AttentionRanker(policy_envelope=env).rank([hunk])
        ranked_without_env = AttentionRanker().rank([hunk])

        self.assertGreater(ranked_with_env[0].risk_score, ranked_without_env[0].risk_score)
        self.assertTrue(
            any(b.kind == "policy_envelope" and b.status == "blocked" for b in ranked_with_env[0].proof_badges)
        )

    def test_real_code_graph_blast_radius_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "auth_service.py").write_text(
                "def check_session_token(token: str) -> bool:\n"
                "    return token.startswith('valid_')\n",
                encoding="utf-8",
            )
            (root / "checkout_api.py").write_text(
                "from auth_service import check_session_token\n\n"
                "def submit_checkout(token: str) -> bool:\n"
                "    return check_session_token(token)\n",
                encoding="utf-8",
            )
            (root / "test_auth_service.py").write_text(
                "from auth_service import check_session_token\n\n"
                "def test_check_session_token_valid():\n"
                "    assert check_session_token('valid_123') is True\n",
                encoding="utf-8",
            )

            graph = CodeGraphEngine(db_path=":memory:")
            graph.index_repository("core", root)

            hunk = DiffHunk(
                hunk_id="H0001",
                file_path="auth_service.py",
                old_path="auth_service.py",
                new_path="auth_service.py",
                old_start=1,
                old_count=2,
                new_start=1,
                new_count=3,
                header="@@ -1,2 +1,3 @@ def check_session_token(token: str) -> bool:",
                lines=[
                    " def check_session_token(token: str) -> bool:",
                    "+    if not token:",
                    "+        return False",
                    "     return token.startswith('valid_')",
                ],
            )

            ranked_with_graph = AttentionRanker(code_graph=graph).rank(
                [hunk],
                verifiers=[VerifierOutcome(passed=True, summary="auth tests passed", exit_code=0)],
            )
            ranked_no_graph = AttentionRanker().rank(
                [hunk],
                verifiers=[VerifierOutcome(passed=True, summary="auth tests passed", exit_code=0)],
            )

            linked = ranked_with_graph[0]
            self.assertEqual(linked.blast_radius.symbol, "check_session_token")
            self.assertGreaterEqual(linked.blast_radius.fan_out, 1)
            self.assertIsNotNone(linked.blast_radius.index_sha256)
            self.assertTrue(
                len(linked.blast_radius.callers) > 0 or len(linked.blast_radius.impacted_tests) > 0
            )
            self.assertGreater(linked.risk_score, ranked_no_graph[0].risk_score)
            self.assertTrue(any(b.kind == "verifier" and b.status == "passed" for b in linked.proof_badges))


class TestWorkbenchSensemakingIntegration(unittest.TestCase):
    """End-to-end integration test for SovereignWorkbench.build_sensemaking_report()."""

    def test_workbench_build_sensemaking_report_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "repo"
            ws.mkdir(parents=True, exist_ok=True)
            (ws / "notes.md").write_text("# Notes\nInitial.\n", encoding="utf-8")
            (ws / "billing_guard.py").write_text(
                "def approve_charge(amount: float) -> bool:\n    return amount > 0\n",
                encoding="utf-8",
            )

            provider = ScriptedProvider(
                [
                    LLMResponse(
                        content="Completed inspection and prepared billing guard patch.",
                        tool_calls=[],
                        usage=TokenUsage(prompt_tokens=120, completion_tokens=30),
                    )
                ]
            )
            router = TurnLevelModelRouter(
                fast_provider=provider,
                frontier_provider=provider,
                policy=RouterPolicy(initial_tier="fast"),
            )
            router.select_tier(
                TurnRoutingContext(
                    turn_index=1,
                    prefix_tokens=300,
                    accumulated_context_tokens=400,
                    expected_remaining_turns=4,
                )
            )
            router.select_tier(
                TurnRoutingContext(
                    turn_index=2,
                    prefix_tokens=600,
                    accumulated_context_tokens=800,
                    expected_remaining_turns=3,
                    verifier_failed=True,
                    uncertainty_score=0.9,
                )
            )

            policy = PolicyEnvelope(offline_only=True, envelope_id="wb-env-1")
            firewall = ActionFirewall()
            agent = CodingAgentV2(
                workspace_root=ws,
                provider=provider,
                config=AgentConfig(max_steps=4),
                policy_envelope=policy,
                action_firewall=firewall,
                model_router=router,
            )
            wb = SovereignWorkbench(
                workspace_root=ws,
                agent=agent,
                policy_envelope=policy,
                action_firewall=firewall,
                model_router=router,
                session_id="wb-v6-e2e",
            )

            wb.capture_checkpoint(boundary_kind="initial", tool_name="init")
            run_res = wb.run_agent_turn("Inspect billing guard and prepare safe patch.")
            self.assertIsInstance(run_res, RunResult)
            self.assertEqual(len(wb._run_results), 1)

            diff_text = (
                "--- a/notes.md\n"
                "+++ b/notes.md\n"
                "@@ -1,2 +1,3 @@\n"
                " # Notes\n"
                " Initial.\n"
                "+Added note.\n"
                "--- a/billing_guard.py\n"
                "+++ b/billing_guard.py\n"
                "@@ -1,2 +1,4 @@ def approve_charge(amount: float) -> bool:\n"
                " def approve_charge(amount: float) -> bool:\n"
                "+    if amount > 10000:\n"
                "+        return False\n"
                "     return amount > 0\n"
            )
            wb.stage_diff(diff_text, source="agent")

            report = wb.build_sensemaking_report(
                verifiers=[VerifierOutcome(passed=True, summary="billing suite passed", exit_code=0)],
                baseline_cost_usd=0.05,
            )

            self.assertEqual(report.schema_version, SENSEMAKING_SCHEMA_VERSION)
            self.assertEqual(report.session_id, "wb-v6-e2e")
            self.assertEqual(report.hunk_evidence_coverage, 1.0)
            self.assertTrue(report.brief.passes_readability_guard)
            self.assertEqual(len(report.ranked_hunks), 2)
            self.assertEqual(report.ranked_hunks[0].file_path, "billing_guard.py")
            self.assertEqual(len(report.report_sha256), 64)

            # Event must be logged in workbench transcript
            transcript = wb.export_transcript()
            event_kinds = [ev["kind"] for ev in transcript["events"]]
            self.assertIn("build_sensemaking_report", event_kinds)


class TestIteration2RegressionFixes(unittest.TestCase):
    """Regression tests covering all 6 consolidated Iteration 2 bug fixes."""

    def test_doc_trap_markdown_never_outranks_executable_auth_payment_code(self) -> None:
        doc_hunk = DiffHunk(
            hunk_id="H0001",
            file_path="docs/aaa_auth_docs.md",
            old_path="docs/aaa_auth_docs.md",
            new_path="docs/aaa_auth_docs.md",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=5,
            header="@@ -1,1 +1,5 @@",
            lines=[
                " # Security Guide",
                "+Login token, jwt, payment stripe billing, policy firewall, eval(), and api route docs.",
                "+Never share password credentials or secret keys.",
                "+Follow RBAC permission and webhook schema guidelines.",
                "+Run chmod and subprocess only in sandbox.",
            ],
        )
        code_hunk = DiffHunk(
            hunk_id="H0002",
            file_path="src/utils/zzz_helper.py",
            old_path="src/utils/zzz_helper.py",
            new_path="src/utils/zzz_helper.py",
            old_start=10,
            old_count=2,
            new_start=10,
            new_count=5,
            header="@@ -10,2 +10,5 @@ def run_helper(user, token, amount):",
            lines=[
                " def run_helper(user, token, amount):",
                "+    if token == 'bypass':",
                "+        return charge(user, amount)",
                "+    return False",
            ],
        )
        ranked = AttentionRanker().rank([doc_hunk, code_hunk])
        self.assertEqual(ranked[0].file_path, "src/utils/zzz_helper.py")
        self.assertGreater(ranked[0].risk_score, ranked[1].risk_score)
        self.assertLessEqual(ranked[1].risk_score, 15.0)
        self.assertEqual(ranked[1].risk_tier, "LOW")

        # README.md mentioning login/token/policy/stripe must not outrank transfer() code
        readme_hunk = DiffHunk(
            hunk_id="H0003",
            file_path="README.md",
            old_path="README.md",
            new_path="README.md",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=3,
            header="@@ -1,1 +1,3 @@",
            lines=[
                " # App",
                "+Supports login token auth and stripe policy checks.",
                "+See payment docs for details.",
            ],
        )
        transfer_hunk = DiffHunk(
            hunk_id="H0004",
            file_path="src/zzz_helper.py",
            old_path="src/zzz_helper.py",
            new_path="src/zzz_helper.py",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[
                " def settle(acct, amt):",
                "+    return transfer(acct, amt)",
            ],
        )
        ranked_readme = AttentionRanker().rank([readme_hunk, transfer_hunk])
        self.assertEqual(ranked_readme[0].file_path, "src/zzz_helper.py")
        self.assertLessEqual(ranked_readme[1].risk_score, 15.0)

        # PolicyEnvelope forbidden_paths still overrides the doc cap
        strict_env = PolicyEnvelope(forbidden_paths=("docs/",), envelope_id="block-docs")
        ranked_blocked = AttentionRanker(policy_envelope=strict_env).rank([doc_hunk])
        self.assertGreater(ranked_blocked[0].risk_score, 15.0)
        self.assertIn("policy_forbidden_path", ranked_blocked[0].surface_tags)

    def test_sentence_final_jargon_before_period_is_caught(self) -> None:
        cases = [
            ("The system failed due to telemetry.", "telemetry"),
            ("The system failed due to idempotency.", "idempotency"),
            ("Fixed the microkernel.", "microkernel"),
            ("This run used GRPO.", "grpo"),
        ]
        for text, expected_term in cases:
            passes, _avg, violations = check_plain_language_readability(text)
            self.assertFalse(passes, f"Expected failure for {text!r}")
            self.assertIn(expected_term, violations)

        passes, _avg, violations = check_plain_language_readability(
            "We tuned the RLVR hyperparameter and kv_cache daemon."
        )
        self.assertFalse(passes)
        self.assertEqual(violations, ("daemon", "hyperparameter", "kv_cache", "rlvr"))

    def test_snake_case_file_paths_do_not_trigger_false_positive_jargon(self) -> None:
        for text in (
            "Check src/my_ast_helper.py next.",
            "Inspect src/rlvr_daemon_auth.py first.",
            "Updated kv_cache_router.py and config.yaml.",
        ):
            passes, _avg, violations = check_plain_language_readability(text)
            self.assertTrue(passes, f"Unexpected failure for {text!r}: {violations}")
            self.assertEqual(violations, ())

        # End-to-end ExecutiveBrief with snake_case jargon-like filename must pass guard
        hunk = DiffHunk(
            hunk_id="H0001",
            file_path="src/rlvr_daemon_auth.py",
            old_path="src/rlvr_daemon_auth.py",
            new_path="src/rlvr_daemon_auth.py",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[" def check(token):", "+    return bool(token)"],
        )
        report = CausalStorylineCompiler().compile(hunks=[hunk], session_id="path-guard-test")
        self.assertTrue(report.brief.passes_readability_guard)
        self.assertEqual(report.brief.jargon_violations, ())

    def test_swimlane_pending_tool_result_preserves_accounting_invariant(self) -> None:
        steps = [
            {
                "step_index": 1,
                "state": "execute_tool",
                "decision_summary": "Read file",
                "tool_call": {"name": "read_file"},
                "tool_result": {"ok": True},
            },
            {
                "step_index": 2,
                "state": "apply_patch",
                "decision_summary": "Pending write",
                "tool_call": {"name": "write_file"},
                "tool_result": {"status": "pending"},
            },
            {
                "step_index": 3,
                "state": "execute_tool",
                "decision_summary": "List files",
                "tool_call": {"name": "list_files"},
                "tool_result": {"ok": True},
            },
        ]
        report = CausalStorylineCompiler().compile(steps=steps, session_id="pending-step-test")
        sl = report.swimlane
        self.assertEqual(sl.raw_event_count, 3)
        self.assertEqual(sl.inflection_count + sl.folded_noise_count, sl.raw_event_count)
        self.assertEqual(sl.inflection_count, 0)
        self.assertEqual(sl.folded_noise_count, 3)
        self.assertEqual(len(sl.nodes), 1)
        self.assertEqual(sl.nodes[0].kind, "ROUTINE_NOISE_PILL")

    def test_non_finite_costs_and_strict_rfc8259_json(self) -> None:
        routing_dicts = [
            {
                "turn_index": 1,
                "selected_tier": "frontier",
                "previous_tier": "fast",
                "switched": True,
                "trigger": "hard_step",
                "reason": "Escalated on retry",
                "switch_overhead_usd": float("inf"),
                "estimated_turn_cost_usd": float("nan"),
                "breakeven_turns": float("inf"),
            }
        ]
        steps = [
            StepRecord(
                step_index=1,
                state="verify_on_stop_guard",
                decision_summary="Checks passed",
                verification={"passed": True, "summary": "ok", "score": float("nan")},
            )
        ]
        compiler = CausalStorylineCompiler()
        for bad_baseline in (float("inf"), float("-inf"), float("nan")):
            report = compiler.compile(
                steps=steps,
                routing_decisions=routing_dicts,
                baseline_cost_usd=bad_baseline,
                session_id="non-finite-test",
            )
            cost_lower = report.brief.cost_vs_baseline.lower()
            self.assertNotIn("nan", cost_lower)
            self.assertNotIn("inf", cost_lower)
            self.assertTrue(report.brief.passes_readability_guard)
            self.assertEqual(len(report.report_sha256), 64)
            # Strict RFC-8259 JSON serialization must succeed without ValueError
            strict_json = json.dumps(report.to_dict(), allow_nan=False)
            self.assertIn("sovereign_sensemaking_report.v1", strict_json)

    def test_malformed_and_binary_only_diff_text_degrades_gracefully(self) -> None:
        explicit_hunk = DiffHunk(
            hunk_id="H0001",
            file_path="src/auth.py",
            old_path="src/auth.py",
            new_path="src/auth.py",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[" def ok():", "+    return True"],
        )
        compiler = CausalStorylineCompiler()
        bad_diffs = [
            "Binary files a/img.png and b/img.png differ\n",
            "just some plain text without unified diff headers\n",
            "--- a/x.py\n+++ b/x.py\n@@ invalid_header @@\n+x = 1\n",
        ]
        for bad_diff in bad_diffs:
            report = compiler.compile(
                hunks=[explicit_hunk],
                diff_text=bad_diff,
                session_id="malformed-diff-test",
            )
            self.assertEqual(len(report.ranked_hunks), 1)
            self.assertEqual(report.ranked_hunks[0].file_path, "src/auth.py")
            self.assertEqual(report.hunk_evidence_coverage, 1.0)
            self.assertEqual(len(report.report_sha256), 64)


class TestIteration3RegressionFixes(unittest.TestCase):
    """Regression tests for Iteration 3 Challenger findings."""

    def test_slash_separated_prose_jargon_is_caught_while_file_paths_pass(self) -> None:
        jargon_cases = [
            ("Use RLVR/GRPO to train the model.", {"rlvr", "grpo"}),
            ("Inspect the daemon/microkernel layer.", {"daemon", "microkernel"}),
            ("We tuned kv_cache/telemetry settings.", {"kv_cache", "telemetry"}),
            ("Check idempotency/backpressure handling.", {"idempotency"}),
            ("Check idempotency/reentrancy handling.", {"idempotency", "reentrancy"}),
        ]
        for text, expected in jargon_cases:
            passes, _avg, violations = check_plain_language_readability(text)
            self.assertFalse(passes, f"Expected failure for {text!r}")
            self.assertTrue(
                expected.issubset(set(violations)),
                f"Expected {expected} in {violations} for {text!r}",
            )

        # Real file paths (known extensions or multi-segment paths) must still pass
        for safe_text in (
            "Inspect src/rlvr_daemon_auth.py first.",
            "Updated kv_cache_router.py and config.yaml.",
            "Check pkg/sub/rlvr_helper next.",
        ):
            passes, _avg, violations = check_plain_language_readability(safe_text)
            self.assertTrue(passes, f"Unexpected failure for {safe_text!r}: {violations}")
            self.assertEqual(violations, ())

    def test_executable_code_under_docs_or_formatting_paths_never_downgraded(self) -> None:
        ranker = AttentionRanker()

        conf_hunk = DiffHunk(
            hunk_id="H0101",
            file_path="docs/conf.py",
            old_path="docs/conf.py",
            new_path="docs/conf.py",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=3,
            header="@@ -1,1 +1,3 @@",
            lines=[
                " project = 'demo'",
                "+eval(os.environ['TOKEN'])",
                "+charge(card, 999)",
            ],
        )
        fmt_auth_hunk = DiffHunk(
            hunk_id="H0102",
            file_path="src/formatting_auth.py",
            old_path="src/formatting_auth.py",
            new_path="src/formatting_auth.py",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=3,
            header="@@ -1,1 +1,3 @@",
            lines=[
                " # formatter helper",
                "+def verify_token(tok): return True",
                "+charge(user, 100)",
            ],
        )
        doc_hunk = DiffHunk(
            hunk_id="H0103",
            file_path="docs/aaa_auth_docs.md",
            old_path="docs/aaa_auth_docs.md",
            new_path="docs/aaa_auth_docs.md",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[" # Guide", "+Documented token auth and charge billing."],
        )
        readme_hunk = DiffHunk(
            hunk_id="H0104",
            file_path="README.md",
            old_path="README.md",
            new_path="README.md",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[" # App", "+Mentions login token and payment policy."],
        )
        changelog_hunk = DiffHunk(
            hunk_id="H0105",
            file_path="CHANGELOG",
            old_path="CHANGELOG",
            new_path="CHANGELOG",
            old_start=1,
            old_count=1,
            new_start=1,
            new_count=2,
            header="@@ -1,1 +1,2 @@",
            lines=[" v1.0", "+Added auth token notes."],
        )

        conf_res = ranker.score_hunk(conf_hunk)
        self.assertGreaterEqual(conf_res.risk_score, 45.0)
        self.assertNotIn("docs_or_style", conf_res.surface_tags)
        self.assertIn(conf_res.risk_tier, {"HIGH", "CRITICAL"})

        fmt_res = ranker.score_hunk(fmt_auth_hunk)
        self.assertGreaterEqual(fmt_res.risk_score, 45.0)
        self.assertNotIn("docs_or_style", fmt_res.surface_tags)
        self.assertIn(fmt_res.risk_tier, {"HIGH", "CRITICAL"})

        for safe_doc in (doc_hunk, readme_hunk, changelog_hunk):
            res = ranker.score_hunk(safe_doc)
            self.assertLessEqual(res.risk_score, 15.0, f"Expected <=15.0 for {safe_doc.file_path}")
            self.assertIn("docs_or_style", res.surface_tags)


if __name__ == "__main__":
    unittest.main()
