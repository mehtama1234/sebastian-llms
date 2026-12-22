"""Live Sovereign Agent OS run manager wired directly to coding_agent_v2.

Executes real CodingAgentV2 + ExecutableDecisionGraph (CertifiedCallbackSubstitution)
+ ActionFirewall + PolicyEnvelope + CodeGraphEngine + CausalStorylineCompiler
+ SovereignWorkbench inside an isolated temporary workspace per run.
"""

from __future__ import annotations

import atexit
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from app.audit import audit_logger
from app.data_access import ensure_repo_paths

ensure_repo_paths()

from coding_agent_v2 import (  # noqa: E402
    ActionFirewall,
    AgentConfig,
    CausalStorylineCompiler,
    CodeGraphEngine,
    CodingAgentV2,
    DecisionNode,
    ExecutableDecisionGraph,
    PolicyEnvelope,
    ScriptedProvider,
    SovereignWorkbench,
)
from coding_agent_v2.models import LLMResponse, TokenUsage  # noqa: E402

SCENARIO_DEFINITIONS: dict[str, dict[str, str]] = {
    "epoch3_certified_fix": {
        "title": "Epoch 3 Certified Fast-Path Fix",
        "plain_title": "Fast-Track Verified Bug Fix (No Wasted AI Round-Trips)",
        "default_task": (
            "Inspect billing/payments.py and auth/policy_guard.py, verify idempotency "
            "enforcement, and stage a safe patch for review."
        ),
    },
    "firewall_payment_guard": {
        "title": "ActionFirewall Payment Idempotency Guard",
        "plain_title": "Payment Safety Gate (Blocks Missing & Duplicate Charges)",
        "default_task": (
            "Audit pay_invoice calls in billing/payments.py, block missing or duplicate "
            "idempotency keys via ActionFirewall, and stage the guard fix."
        ),
    },
    "full_governed_patch": {
        "title": "Full Governed Multi-File Patch + Blast Radius",
        "plain_title": "Full Team Review (3 Fast-Track Checks + Risk-Ranked Changes)",
        "default_task": (
            "Run full multi-file code-graph inspection across billing, auth, and tests, "
            "then stage risk-ranked hunks for human sign-off."
        ),
    },
}

_SAMPLE_PAYMENTS_PY = '''"""Billing and payment settlement helpers."""

from __future__ import annotations

from auth.policy_guard import enforce_idempotency, verify_api_token


def compute_invoice_total(subtotal_cents: int, tax_bps: int = 825) -> int:
    """Compute integer invoice total in cents."""
    if subtotal_cents < 0:
        raise ValueError("subtotal_cents must be non-negative")
    tax = (subtotal_cents * tax_bps) // 10000
    return subtotal_cents + tax


def process_payment(
    token: str,
    invoice_id: str,
    amount_cents: int,
    idempotency_key: str | None = None,
) -> dict[str, object]:
    """Process a customer payment after auth and idempotency checks."""
    verify_api_token(token)
    enforce_idempotency(idempotency_key)
    total = compute_invoice_total(amount_cents)
    return {
        "invoice_id": invoice_id,
        "charged_cents": total,
        "status": "settled",
    }
'''

_SAMPLE_AUTH_PY = '''"""Authentication and idempotency policy guards."""

from __future__ import annotations


def verify_api_token(token: str) -> bool:
    """Verify caller bearer token before allowing side effects."""
    if not token or len(token) < 8:
        raise PermissionError("Invalid API token")
    return True


def enforce_idempotency(idempotency_key: str | None) -> str:
    """Require a non-empty idempotency key for payment actions."""
    if not idempotency_key:
        raise ValueError("Missing idempotency_key")
    return idempotency_key
'''

_SAMPLE_TESTS_PY = '''"""Unit tests for billing payment flow."""

from billing.payments import compute_invoice_total, process_payment


def test_compute_invoice_total_basic() -> None:
    assert compute_invoice_total(10000, tax_bps=800) == 10800


def test_process_payment_requires_key() -> None:
    result = process_payment("tok_valid_1234", "inv-1", 5000, idempotency_key="idem-1")
    assert result["status"] == "settled"
'''

_SAMPLE_DIFF_PAYMENTS = """--- a/billing/payments.py
+++ b/billing/payments.py
@@ -16,9 +16,12 @@
 def process_payment(
     token: str,
     invoice_id: str,
     amount_cents: int,
     idempotency_key: str | None = None,
 ) -> dict[str, object]:
     \"\"\"Process a customer payment after auth and idempotency checks.\"\"\"
     verify_api_token(token)
-    enforce_idempotency(idempotency_key)
+    checked_key = enforce_idempotency(idempotency_key)
+    if amount_cents <= 0:
+        raise ValueError("amount_cents must be positive")
     total = compute_invoice_total(amount_cents)
     return {
         "invoice_id": invoice_id,
         "charged_cents": total,
+        "idempotency_key": checked_key,
         "status": "settled",
     }
"""

_SAMPLE_DIFF_AUTH = """--- a/auth/policy_guard.py
+++ b/auth/policy_guard.py
@@ -13,5 +13,8 @@
 def enforce_idempotency(idempotency_key: str | None) -> str:
     \"\"\"Require a non-empty idempotency key for payment actions.\"\"\"
     if not idempotency_key:
         raise ValueError("Missing idempotency_key")
-    return idempotency_key
+    cleaned = idempotency_key.strip()
+    if len(cleaned) < 4:
+        raise ValueError("idempotency_key too short")
+    return cleaned
"""

_SAMPLE_DIFF_TESTS = """--- a/tests/test_payments.py
+++ b/tests/test_payments.py
@@ -7,5 +7,6 @@
 
 
 def test_process_payment_requires_key() -> None:
     result = process_payment("tok_valid_1234", "inv-1", 5000, idempotency_key="idem-1")
     assert result["status"] == "settled"
+    assert result["idempotency_key"] == "idem-1"
"""


def _seed_isolated_workspace(ws: Path) -> None:
    (ws / "billing").mkdir(parents=True, exist_ok=True)
    (ws / "auth").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "billing" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "billing" / "payments.py").write_text(_SAMPLE_PAYMENTS_PY, encoding="utf-8")
    (ws / "auth" / "policy_guard.py").write_text(_SAMPLE_AUTH_PY, encoding="utf-8")
    (ws / "tests" / "test_payments.py").write_text(_SAMPLE_TESTS_PY, encoding="utf-8")


@dataclass
class ManagedRun:
    run_id: str
    scenario: str
    task: str
    created_at: str
    temp_dir: tempfile.TemporaryDirectory[str]
    workspace_root: Path
    workbench: SovereignWorkbench
    code_graph: CodeGraphEngine
    firewall: ActionFirewall
    policy_envelope: PolicyEnvelope
    run_result: Any
    firewall_decisions: list[dict[str, Any]]
    redacted_egress_demo: dict[str, Any]
    report: Any
    sse_events: list[dict[str, Any]] = field(default_factory=list)
    apply_reports: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_summary(self) -> dict[str, Any]:
        report_dict = self.report.to_dict()
        return {
            "run_id": self.run_id,
            "scenario": self.scenario,
            "task": self.task,
            "created_at": self.created_at,
            "status": self.run_result.status,
            "task_completed": bool(self.run_result.task_completed),
            "safe": bool(self.run_result.safe),
            "callback_omissions_count": int(self.run_result.callback_omissions_count),
            "callback_omission_certificates": list(self.run_result.callback_omission_certificates),
            "substitution_paradox_summary": self.run_result.substitution_paradox_summary,
            "firewall_blocks": sum(1 for d in self.firewall_decisions if not d.get("allowed")),
            "firewall_decisions": list(self.firewall_decisions),
            "redacted_egress_demo": dict(self.redacted_egress_demo),
            "brief": report_dict["brief"],
            "swimlane": report_dict["swimlane"],
            "ranked_hunks": report_dict["ranked_hunks"],
            "hunk_evidence_coverage": report_dict["hunk_evidence_coverage"],
            "report_sha256": report_dict["report_sha256"],
            "apply_reports": list(self.apply_reports),
        }

    def close(self) -> None:
        try:
            self.code_graph.close()
        except Exception:
            pass
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass


class RunManager:
    """Thread-safe registry of live Sovereign Agent OS runs."""

    def __init__(self, max_runs: int = 32) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, ManagedRun] = {}
        self._order: list[str] = []
        self._max_runs = max_runs
        atexit.register(self.cleanup_all)

    def cleanup_all(self) -> None:
        with self._lock:
            for run in self._runs.values():
                run.close()
            self._runs.clear()
            self._order.clear()

    def list_scenarios(self) -> list[dict[str, str]]:
        return [{"id": k, **v} for k, v in SCENARIO_DEFINITIONS.items()]

    def create_run(
        self,
        *,
        scenario: str = "epoch3_certified_fix",
        task: str | None = None,
        actor: str = "local-demo",
        role: str = "operator",
    ) -> dict[str, Any]:
        if scenario not in SCENARIO_DEFINITIONS:
            scenario = "epoch3_certified_fix"
        effective_task = (task or "").strip() or SCENARIO_DEFINITIONS[scenario]["default_task"]
        run_id = f"run-{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        temp_dir = tempfile.TemporaryDirectory(prefix=f"sovereign_{run_id}_")
        ws = Path(temp_dir.name)
        _seed_isolated_workspace(ws)

        # 1. Index isolated workspace with real CodeGraphEngine
        code_graph = CodeGraphEngine(db_path=":memory:")
        code_graph.index_repository("demo-service", ws)

        # 2. Configure real PolicyEnvelope & ActionFirewall
        policy_envelope = PolicyEnvelope(
            offline_only=True,
            read_only=False,
            forbidden_paths=(".env", "secrets.json"),
        )
        firewall = ActionFirewall()

        # 3. Build real ExecutableDecisionGraph for certified callback omissions
        nodes: list[DecisionNode] = [
            DecisionNode(
                decision_id="read_payments",
                tool_name="read_file",
                literal_args={"path": "billing/payments.py"},
                action_scope="read_only",
                estimated_slow_tokens_saved=480,
            ),
            DecisionNode(
                decision_id="read_policy_guard",
                tool_name="read_file",
                literal_args={"path": "auth/policy_guard.py"},
                prerequisite_ids=("read_payments",),
                guard_expr="receipt_ok('read_payments') and receipt_contains('read_payments', 'process_payment')",
                action_scope="read_only",
                estimated_slow_tokens_saved=460,
            ),
        ]
        if scenario == "full_governed_patch":
            nodes.append(
                DecisionNode(
                    decision_id="read_payment_tests",
                    tool_name="read_file",
                    literal_args={"path": "tests/test_payments.py"},
                    prerequisite_ids=("read_policy_guard",),
                    guard_expr="receipt_ok('read_policy_guard') and receipt_contains('read_policy_guard', 'enforce_idempotency')",
                    action_scope="read_only",
                    estimated_slow_tokens_saved=420,
                )
            )

        decision_graph = ExecutableDecisionGraph.build(
            f"edg-{run_id}",
            nodes,
            authorship_tokens=90,
        )

        # 4. Run real CodingAgentV2 with deterministic ScriptedProvider
        provider = ScriptedProvider(
            [
                LLMResponse(
                    content=(
                        f"Completed verified inspection for '{effective_task[:80]}'. "
                        "Certified fast-path reads confirmed idempotency enforcement points; "
                        "staged risk-ranked diff hunks for human review."
                    ),
                    tool_calls=[],
                    usage=TokenUsage(prompt_tokens=210, completion_tokens=42),
                    finish_reason="stop",
                )
            ]
        )
        agent = CodingAgentV2(
            workspace_root=ws,
            provider=provider,
            config=AgentConfig(max_steps=8),
            policy_envelope=policy_envelope,
            action_firewall=firewall,
            code_graph=code_graph,
            decision_graph=decision_graph,
        )
        run_result = agent.run(effective_task, session_id=run_id)

        # 5. Exercise real ActionFirewall checks (missing & duplicate idempotency keys + egress redaction)
        fw_decisions_objs = []
        d_missing = firewall.check_and_record_action(
            "pay_invoice",
            None,
            payload={"invoice_id": "inv-2026-001", "amount_cents": 5000},
        )
        fw_decisions_objs.append(d_missing)
        if scenario in {"firewall_payment_guard", "full_governed_patch"}:
            d_allowed = firewall.check_and_record_action(
                "pay_invoice",
                f"idem-{run_id}-001",
                payload={"invoice_id": "inv-2026-001", "amount_cents": 5000},
            )
            d_dup = firewall.check_and_record_action(
                "pay_invoice",
                f"idem-{run_id}-001",
                payload={"invoice_id": "inv-2026-001", "amount_cents": 5000},
            )
            fw_decisions_objs.extend([d_allowed, d_dup])

        firewall_decisions = [d.to_dict() for d in fw_decisions_objs]
        blocked_decisions = [d for d in fw_decisions_objs if not d.allowed]

        sample_egress = "Authorization: Bearer sk-live-99887766554433221100aabbccdd"
        redacted_text, redaction_count = firewall.redact_egress(sample_egress)
        redacted_egress_demo = {
            "redacted_text": redacted_text,
            "redacted_count": redaction_count,
        }

        # 6. Stage real unified diffs in SovereignWorkbench
        workbench = SovereignWorkbench(
            workspace_root=ws,
            policy_envelope=policy_envelope,
            action_firewall=firewall,
            session_id=run_id,
        )
        if scenario == "firewall_payment_guard":
            diff_bundle = _SAMPLE_DIFF_PAYMENTS
        elif scenario == "full_governed_patch":
            diff_bundle = "".join([_SAMPLE_DIFF_PAYMENTS, _SAMPLE_DIFF_AUTH, _SAMPLE_DIFF_TESTS])
        else:
            diff_bundle = "".join([_SAMPLE_DIFF_PAYMENTS, _SAMPLE_DIFF_AUTH])

        staged_hunks = workbench.stage_diff(diff_bundle, source="agent")

        # 7. Compile real SensemakingReport via CausalStorylineCompiler
        compiler = CausalStorylineCompiler()
        report = compiler.compile(
            run_result=run_result,
            refusal_events=blocked_decisions,
            hunks=staged_hunks,
            code_graph=code_graph,
            policy_envelope=policy_envelope,
            baseline_cost_usd=0.698017,
            session_id=run_id,
        )
        report_dict = report.to_dict()

        # 8. Build ordered SSE event timeline
        sse_events: list[dict[str, Any]] = [
            {
                "event": "run_started",
                "data": {
                    "run_id": run_id,
                    "scenario": scenario,
                    "task": effective_task,
                    "created_at": created_at,
                },
            }
        ]
        for node in report_dict["swimlane"]["nodes"]:
            sse_events.append({"event": "swimlane_node", "data": node})
        for hunk in report_dict["ranked_hunks"]:
            sse_events.append({"event": "hunk_staged", "data": hunk})
        sse_events.append(
            {
                "event": "run_completed",
                "data": {
                    "run_id": run_id,
                    "status": run_result.status,
                    "callback_omissions_count": run_result.callback_omissions_count,
                    "firewall_blocks": len(blocked_decisions),
                    "report_sha256": report_dict["report_sha256"],
                    "brief": report_dict["brief"],
                },
            }
        )

        managed = ManagedRun(
            run_id=run_id,
            scenario=scenario,
            task=effective_task,
            created_at=created_at,
            temp_dir=temp_dir,
            workspace_root=ws,
            workbench=workbench,
            code_graph=code_graph,
            firewall=firewall,
            policy_envelope=policy_envelope,
            run_result=run_result,
            firewall_decisions=firewall_decisions,
            redacted_egress_demo=redacted_egress_demo,
            report=report,
            sse_events=sse_events,
        )

        with self._lock:
            self._runs[run_id] = managed
            self._order.append(run_id)
            while len(self._order) > self._max_runs:
                oldest = self._order.pop(0)
                old_run = self._runs.pop(oldest, None)
                if old_run is not None:
                    old_run.close()

        audit_logger.record(
            actor=actor,
            role=role,
            action="run_created",
            resource=f"/api/runs/{run_id}",
            outcome="completed",
            details={
                "scenario": scenario,
                "callback_omissions_count": run_result.callback_omissions_count,
                "firewall_blocks": len(blocked_decisions),
                "hunks_staged": len(staged_hunks),
                "report_sha256": report_dict["report_sha256"],
            },
        )
        for fw in blocked_decisions:
            audit_logger.record(
                actor="action_firewall",
                role="system",
                action="firewall_block",
                resource=f"/api/runs/{run_id}/{fw.action_name}",
                outcome="blocked",
                details={"reason": fw.reason, "idempotency_key": fw.idempotency_key},
            )

        return managed.to_summary()

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = []
            for run_id in reversed(self._order):
                r = self._runs[run_id]
                items.append(
                    {
                        "run_id": r.run_id,
                        "scenario": r.scenario,
                        "task": r.task,
                        "created_at": r.created_at,
                        "status": r.run_result.status,
                        "callback_omissions_count": r.run_result.callback_omissions_count,
                        "firewall_blocks": sum(
                            1 for d in r.firewall_decisions if not d.get("allowed")
                        ),
                        "hunks_count": len(r.workbench.list_hunks()),
                        "report_sha256": r.report.report_sha256,
                    }
                )
            return items

    def get_run(self, run_id: str) -> ManagedRun | None:
        with self._lock:
            return self._runs.get(run_id)

    def get_swimlane_payload(self, run_id: str, *, include_noise: bool = True) -> dict[str, Any] | None:
        managed = self.get_run(run_id)
        if managed is None:
            return None
        summary = managed.to_summary()
        swimlane = dict(summary["swimlane"])
        if not include_noise:
            swimlane["nodes"] = [
                n for n in swimlane["nodes"] if n.get("kind") != "ROUTINE_NOISE_PILL"
            ]
        return {
            "run_id": managed.run_id,
            "scenario": managed.scenario,
            "task": managed.task,
            "include_noise": include_noise,
            "brief": summary["brief"],
            "swimlane": swimlane,
            "callback_omissions_count": summary["callback_omissions_count"],
            "callback_omission_certificates": summary["callback_omission_certificates"],
            "substitution_paradox_summary": summary["substitution_paradox_summary"],
            "firewall_decisions": summary["firewall_decisions"],
            "redacted_egress_demo": summary["redacted_egress_demo"],
            "ranked_hunks": summary["ranked_hunks"],
            "report_sha256": summary["report_sha256"],
        }

    def review_hunk(
        self,
        *,
        run_id: str,
        hunk_id: str | None = None,
        action: str = "approve",
        note: str = "",
        edited_lines: Sequence[str] | None = None,
        apply_now: bool = False,
        actor: str = "local-demo",
        role: str = "operator",
    ) -> dict[str, Any]:
        managed = self.get_run(run_id)
        if managed is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")

        with managed.lock:
            updated_hunk_dict: dict[str, Any] | None = None
            if action in {"approve", "reject", "edit"}:
                if not hunk_id:
                    raise ValueError("hunk_id is required for approve/reject/edit actions")
                if action == "approve":
                    h = managed.workbench.approve_hunk(hunk_id, note=note)
                elif action == "reject":
                    h = managed.workbench.reject_hunk(hunk_id, note=note)
                else:
                    if not edited_lines:
                        raise ValueError("edited_lines is required when action='edit'")
                    h = managed.workbench.edit_hunk(hunk_id, edited_lines, note=note)
                updated_hunk_dict = h.to_dict()
                audit_logger.record(
                    actor=actor,
                    role=role,
                    action=f"hunk_{action}",
                    resource=f"/api/runs/{run_id}/hunks/{hunk_id}",
                    outcome=h.decision,
                    details={"file_path": h.file_path, "note": note},
                )
            elif action != "apply":
                raise ValueError(f"Unsupported review action: {action!r}")

            apply_report_dict: dict[str, Any] | None = None
            if apply_now or action == "apply":
                apply_rep = managed.workbench.apply_reviewed_hunks(validate_python_syntax=True)
                apply_report_dict = apply_rep.to_dict()
                managed.apply_reports.append(apply_report_dict)
                audit_logger.record(
                    actor=actor,
                    role=role,
                    action="hunks_apply",
                    resource=f"/api/runs/{run_id}/apply",
                    outcome="applied" if apply_rep.ok else "blocked_or_rolled_back",
                    details={
                        "applied_hunk_ids": list(apply_rep.applied_hunk_ids),
                        "changed_files": list(apply_rep.changed_files),
                        "blocked_reason": apply_rep.blocked_reason,
                    },
                )

            # Recompile SensemakingReport so ranked_hunks reflect latest hunk decisions
            blocked_decisions = [d for d in managed.firewall_decisions if not d.get("allowed")]
            compiler = CausalStorylineCompiler()
            managed.report = compiler.compile(
                run_result=managed.run_result,
                refusal_events=blocked_decisions,
                hunks=managed.workbench.list_hunks(),
                code_graph=managed.code_graph,
                policy_envelope=managed.policy_envelope,
                baseline_cost_usd=0.698017,
                session_id=managed.run_id,
            )

            return {
                "run_id": managed.run_id,
                "action": action,
                "updated_hunk": updated_hunk_dict,
                "apply_report": apply_report_dict,
                "hunks": [h.to_dict() for h in managed.workbench.list_hunks()],
                "ranked_hunks": managed.report.to_dict()["ranked_hunks"],
                "report_sha256": managed.report.report_sha256,
            }


run_manager = RunManager()
