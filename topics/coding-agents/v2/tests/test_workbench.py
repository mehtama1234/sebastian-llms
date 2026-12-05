"""Pure-stdlib tests for Sovereign Agent OS v5 Pillar 1 Interactive Workbench & TUI."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import coding_agent_v2
from coding_agent_v2 import (
    WORKBENCH_TRANSCRIPT_SCHEMA_VERSION,
    AgentConfig,
    CodingAgentV2,
    LLMResponse,
    PolicyEnvelope,
    RouterPolicy,
    ScriptedProvider,
    SovereignWorkbench,
    TokenUsage,
    ToolCall,
    TurnLevelModelRouter,
    TurnRoutingContext,
    build_unified_diff_from_hunks,
    parse_unified_diff_hunks,
    run_demo_workbench_session,
)


def _third_party_imports(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    allowed = set(sys.stdlib_module_names) | {"__future__", "coding_agent_v2"}
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in allowed:
                    bad.append(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                continue
            if node.module:
                top = node.module.split(".", 1)[0]
                if top not in allowed:
                    bad.append(top)
    return sorted(set(bad))


class TestSovereignWorkbench(unittest.TestCase):
    def test_pure_stdlib_imports_on_workbench_and_init(self) -> None:
        pkg_dir = Path(coding_agent_v2.__file__).resolve().parent
        for name in ("workbench.py", "__init__.py"):
            bad = _third_party_imports(pkg_dir / name)
            self.assertEqual(bad, [], f"Third-party imports found in {name}: {bad}")
        # Verify v5 public symbols are exported from coding_agent_v2.__init__
        for sym in (
            "SovereignWorkbench",
            "SandboxFleetPool",
            "CodeGraphEngine",
            "run_demo_workbench_session",
        ):
            self.assertTrue(hasattr(coding_agent_v2, sym), f"Missing export: {sym}")

    def test_per_hunk_approve_reject_edit_and_atomic_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "app.py").write_text(
                "def alpha(x: int) -> int:\n"
                "    return x + 1\n"
                "\n"
                "def beta(x: int) -> int:\n"
                "    return x * 2\n",
                encoding="utf-8",
            )
            diff_text = (
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1,3 +1,3 @@\n"
                " def alpha(x: int) -> int:\n"
                "-    return x + 1\n"
                "+    return x + 10\n"
                " \n"
                "@@ -4,2 +4,2 @@\n"
                " def beta(x: int) -> int:\n"
                "-    return x * 2\n"
                "+    return x * 999\n"
            )
            wb = SovereignWorkbench(workspace_root=ws, session_id="test-hunks")
            hunks = wb.stage_diff(diff_text)
            self.assertEqual(len(hunks), 2)
            self.assertEqual(wb.status_bar().pending_hunks, 2)

            wb.approve_hunk(hunks[0].hunk_id, note="good")
            wb.reject_hunk(hunks[1].hunk_id, note="skip")
            self.assertEqual(wb.status_bar().pending_hunks, 0)

            rebuilt = build_unified_diff_from_hunks([hunks[0]])
            self.assertIn("+    return x + 10", rebuilt)
            self.assertNotIn("999", rebuilt)

            rep = wb.apply_reviewed_hunks(validate_python_syntax=True)
            self.assertTrue(rep.ok)
            self.assertFalse(rep.rolled_back)
            self.assertEqual(rep.applied_hunk_ids, (hunks[0].hunk_id,))
            self.assertEqual(rep.skipped_hunk_ids, (hunks[1].hunk_id,))
            self.assertEqual(rep.changed_files, ("app.py",))

            updated = (ws / "app.py").read_text(encoding="utf-8")
            self.assertIn("return x + 10", updated)
            self.assertIn("return x * 2", updated)
            self.assertNotIn("999", updated)

            # Edit a new staged hunk and verify edited line is applied
            diff2 = (
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -4,2 +4,2 @@\n"
                " def beta(x: int) -> int:\n"
                "-    return x * 2\n"
                "+    return x * 5\n"
            )
            h2 = wb.stage_diff(diff2)[0]
            wb.edit_hunk(
                h2.hunk_id,
                [" def beta(x: int) -> int:", "-    return x * 2", "+    return x * 3"],
                note="use 3 instead of 5",
            )
            # Clear prior approved hunk by rejecting it so only h2 applies
            wb.reject_hunk(hunks[0].hunk_id)
            rep2 = wb.apply_reviewed_hunks()
            self.assertTrue(rep2.ok)
            self.assertIn("return x * 3", (ws / "app.py").read_text(encoding="utf-8"))

    def test_atomic_rollback_on_syntax_error_and_verify_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            original = "def ok() -> int:\n    return 1\n"
            (ws / "mod.py").write_text(original, encoding="utf-8")

            bad_syntax_diff = (
                "--- a/mod.py\n"
                "+++ b/mod.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def ok() -> int:\n"
                "-    return 1\n"
                "+    return (\n"
            )
            wb = SovereignWorkbench(workspace_root=ws)
            h = wb.stage_diff(bad_syntax_diff)[0]
            wb.approve_hunk(h.hunk_id)
            rep = wb.apply_reviewed_hunks(validate_python_syntax=True)
            self.assertFalse(rep.ok)
            self.assertTrue(rep.rolled_back)
            self.assertEqual((ws / "mod.py").read_text(encoding="utf-8"), original)

            # Valid syntax but failing verify_fn must also roll back atomically
            wb2 = SovereignWorkbench(workspace_root=ws)
            valid_diff = (
                "--- a/mod.py\n"
                "+++ b/mod.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def ok() -> int:\n"
                "-    return 1\n"
                "+    return 2\n"
            )
            h2 = wb2.stage_diff(valid_diff)[0]
            wb2.approve_hunk(h2.hunk_id)
            rep2 = wb2.apply_reviewed_hunks(
                validate_python_syntax=True,
                verify_fn=lambda _root: (False, "unit test failed"),
            )
            self.assertFalse(rep2.ok)
            self.assertTrue(rep2.rolled_back)
            self.assertIn("unit test failed", rep2.error or "")
            self.assertEqual((ws / "mod.py").read_text(encoding="utf-8"), original)

    def test_policy_envelope_and_symlink_escape_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ws = base / "ws"
            ws.mkdir()
            (ws / "safe.py").write_text("X = 1\n", encoding="utf-8")
            (ws / ".env").write_text("SECRET=old\n", encoding="utf-8")
            outside = base / "outside.py"
            outside.write_text("OUT = 1\n", encoding="utf-8")
            os.symlink(outside, ws / "escape_link.py")

            # 1. read_only blocks apply
            wb_ro = SovereignWorkbench(
                workspace_root=ws,
                policy_envelope=PolicyEnvelope(read_only=True),
            )
            h = wb_ro.stage_diff(
                "--- a/safe.py\n+++ b/safe.py\n@@ -1,1 +1,1 @@\n-X = 1\n+X = 2\n"
            )[0]
            wb_ro.approve_hunk(h.hunk_id)
            rep_ro = wb_ro.apply_reviewed_hunks()
            self.assertFalse(rep_ro.ok)
            self.assertEqual(rep_ro.blocked_reason, "policy_envelope_read_only")
            self.assertEqual((ws / "safe.py").read_text(encoding="utf-8"), "X = 1\n")

            # 2. forbidden_paths blocks apply
            wb_forbid = SovereignWorkbench(
                workspace_root=ws,
                policy_envelope=PolicyEnvelope(forbidden_paths=(".env",)),
            )
            hf = wb_forbid.stage_diff(
                "--- a/.env\n+++ b/.env\n@@ -1,1 +1,1 @@\n-SECRET=old\n+SECRET=new\n"
            )[0]
            wb_forbid.approve_hunk(hf.hunk_id)
            rep_f = wb_forbid.apply_reviewed_hunks()
            self.assertFalse(rep_f.ok)
            self.assertIn("policy_envelope_forbidden_path", rep_f.blocked_reason or "")
            self.assertEqual((ws / ".env").read_text(encoding="utf-8"), "SECRET=old\n")

            # 3. symlink escape rejected
            wb_sym = SovereignWorkbench(workspace_root=ws)
            hs = wb_sym.stage_diff(
                "--- a/escape_link.py\n+++ b/escape_link.py\n@@ -1,1 +1,1 @@\n-OUT = 1\n+OUT = 9\n"
            )[0]
            wb_sym.approve_hunk(hs.hunk_id)
            rep_s = wb_sym.apply_reviewed_hunks()
            self.assertFalse(rep_s.ok)
            self.assertEqual(rep_s.blocked_reason, "workspace_escape_or_symlink")
            self.assertEqual(outside.read_text(encoding="utf-8"), "OUT = 1\n")

    def test_live_steering_queue_and_status_bar_with_real_agent_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "hello.py").write_text("VAL = 1\n", encoding="utf-8")

            provider = ScriptedProvider(
                [
                    LLMResponse(
                        content="Inspecting hello.py",
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="read_file",
                                arguments={"path": "hello.py"},
                            )
                        ],
                        usage=TokenUsage(prompt_tokens=400, completion_tokens=40),
                    ),
                    LLMResponse(
                        content="Acknowledged steering and finishing.",
                        tool_calls=[
                            ToolCall(
                                id="c2",
                                name="finish",
                                arguments={"final_answer": "Done with steering."},
                            )
                        ],
                        usage=TokenUsage(prompt_tokens=480, completion_tokens=50),
                    ),
                ]
            )
            router = TurnLevelModelRouter(
                fast_provider=provider,
                frontier_provider=provider,
                policy=RouterPolicy(
                    initial_tier="fast",
                    kv_aware=True,
                    min_dwell_turns=1,
                    escalate_on_verifier_failure=True,
                ),
            )
            router.select_tier(
                TurnRoutingContext(
                    turn_index=0,
                    prefix_tokens=1500,
                    accumulated_context_tokens=500,
                    expected_remaining_turns=3,
                    verifier_failed=False,
                )
            )
            router.select_tier(
                TurnRoutingContext(
                    turn_index=1,
                    prefix_tokens=1500,
                    accumulated_context_tokens=1200,
                    expected_remaining_turns=3,
                    verifier_failed=True,
                    last_tool_ok=False,
                )
            )
            agent = CodingAgentV2(
                workspace_root=ws,
                provider=provider,
                config=AgentConfig(),
                policy_envelope=PolicyEnvelope(offline_only=True),
                model_router=router,
            )
            wb = SovereignWorkbench(workspace_root=ws, agent=agent)
            depth = wb.steer("Prefer minimal diff and verify hello.py")
            self.assertEqual(depth, 1)
            self.assertEqual(wb.status_bar().queued_steering, 1)

            res = wb.run_agent_turn("Inspect hello.py and finish.")
            self.assertTrue(res.task_completed)
            self.assertTrue(res.safe)
            self.assertEqual(res.steering_count, 1)
            self.assertEqual(wb.status_bar().queued_steering, 0)
            bar = wb.status_bar()
            self.assertEqual(bar.active_model_tier, router.current_tier)
            self.assertGreaterEqual(bar.harness_tax_ratio, 1.0)
            self.assertGreater(bar.kv_switch_cost_usd, 0.0)
            self.assertTrue(bar.policy_envelope_flags["offline_only"])

            with self.assertRaises(ValueError):
                wb.steer("   ")

    def test_checkpoint_scrubber_diff_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "calc.py").write_text("VALUE = 10\n", encoding="utf-8")
            wb = SovereignWorkbench(workspace_root=ws)
            c0 = wb.capture_checkpoint(boundary_kind="initial", tool_name="init")

            h = wb.stage_diff(
                "--- a/calc.py\n+++ b/calc.py\n@@ -1,1 +1,1 @@\n-VALUE = 10\n+VALUE = 42\n"
            )[0]
            wb.approve_hunk(h.hunk_id)
            rep = wb.apply_reviewed_hunks()
            self.assertTrue(rep.ok)
            self.assertIsNotNone(rep.checkpoint_id)
            self.assertEqual((ws / "calc.py").read_text(encoding="utf-8"), "VALUE = 42\n")

            ckpts = wb.list_checkpoints()
            self.assertGreaterEqual(len(ckpts), 2)
            diff_map = wb.checkpoint_diff(c0.checkpoint_id, rep.checkpoint_id or "")
            self.assertIn("calc.py", diff_map)
            self.assertIn("-VALUE = 10", diff_map["calc.py"])
            self.assertIn("+VALUE = 42", diff_map["calc.py"])

            restore_rep = wb.rollback_to(c0.checkpoint_id)
            self.assertTrue(restore_rep.workspace_digest_verified)
            self.assertEqual((ws / "calc.py").read_text(encoding="utf-8"), "VALUE = 10\n")
            self.assertEqual(wb.status_bar().active_checkpoint_id, c0.checkpoint_id)

    def test_ansi_tui_headless_loop_and_deterministic_demo_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws1 = Path(tmp) / "demo1"
            ws2 = Path(tmp) / "demo2"
            out1 = Path(tmp) / "t1.json"
            out2 = Path(tmp) / "t2.json"

            wb1, t1 = run_demo_workbench_session(ws1, export_path=out1)
            wb2, t2 = run_demo_workbench_session(ws2, export_path=out2)

            self.assertEqual(t1["schema_version"], WORKBENCH_TRANSCRIPT_SCHEMA_VERSION)
            self.assertEqual(t1["transcript_sha256"], t2["transcript_sha256"])
            self.assertEqual(t1["report_digest"], t1["transcript_sha256"])
            self.assertEqual(json.loads(out1.read_text(encoding="utf-8")), t1)
            self.assertEqual(len(t1["hunks"]), 3)
            self.assertGreaterEqual(len(t1["checkpoints"]), 3)
            self.assertGreater(t1["status_bar"]["kv_switch_cost_usd"], 0.0)

            # ANSI vs plain TUI frames
            ansi_frame = wb1.render_tui_frame(width=96, ansi=True)
            plain_frame = wb1.render_tui_frame(width=96, ansi=False)
            self.assertIn("\x1b[", ansi_frame)
            self.assertNotIn("\x1b[", plain_frame)
            self.assertIn("STATUS |", plain_frame)
            self.assertIn("DIFF-REVIEW HUNK PANE", plain_frame)
            self.assertIn("CHECKPOINT SCRUBBER", plain_frame)

            # Headless interactive loop test
            scripted_inputs = iter(["n", "s check edge cases", "c", "q"])
            outputs: list[str] = []
            loop_res = wb1.run_interactive_loop(
                input_fn=lambda _prompt: next(scripted_inputs),
                output_fn=outputs.append,
                ansi=False,
                width=90,
            )
            self.assertEqual(loop_res["commands_processed"], 4)
            self.assertEqual(wb1.pending_steering(), ("check edge cases",))
            self.assertTrue(any("steer queued" in o for o in outputs))

    def test_verify_fn_exception_rolls_back_workspace_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws_verify_exc"
            ws.mkdir()
            target = ws / "existing.py"
            target.write_text("VAL = 10\n", encoding="utf-8")

            wb = SovereignWorkbench(workspace_root=ws)
            diff_text = (
                "--- a/existing.py\n"
                "+++ b/existing.py\n"
                "@@ -1 +1 @@\n"
                "-VAL = 10\n"
                "+VAL = 99\n"
            )
            hunks = wb.stage_diff(diff_text)
            self.assertEqual(len(hunks), 1)
            wb.approve_hunk(hunks[0].hunk_id)

            def _crashing_verify(_root: Path) -> tuple[bool, str]:
                raise RuntimeError("verifier crashed")

            report = wb.apply_reviewed_hunks(verify_fn=_crashing_verify)
            self.assertFalse(report.ok)
            self.assertTrue(report.rolled_back)
            self.assertEqual(report.error, "verify_fn_exception: verifier crashed")
            self.assertEqual(target.read_text(encoding="utf-8"), "VAL = 10\n")


if __name__ == "__main__":
    unittest.main()
