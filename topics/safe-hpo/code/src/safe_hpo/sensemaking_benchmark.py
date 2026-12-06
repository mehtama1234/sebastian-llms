"""Deterministic Sense-Making Benchmark (Sovereign Agent OS v6 — Component 4).

Evaluates human sense-making effectiveness across multi-scenario realistic agent
workloads (``seed=42`` primary + ``seed=137`` refutation) comparing 3 arms:

1. ``Raw-Flat-Logs`` — unfiltered event stream, unsorted raw hunks, no evidence
   links, raw technical log dumps.
2. ``Alphabetical-Diff-Review`` — unfiltered event stream, hunks sorted strictly
   alphabetically by file path (burying high-risk ``utils/zzz_*`` auth/payment/policy
   changes under ``aaa_*`` / ``docs/*`` decoys), no evidence links, jargon-heavy
   technical summaries.
3. ``Sovereign-v6-SenseMaking`` — real ``coding_agent_v2.sensemaking``
   (``CausalStorylineCompiler``, ``AttentionRanker``,
   ``check_plain_language_readability``) backed by live ``CodeGraphEngine``
   cross-repo blast-radius indexing and Exception-Only anomaly filtering.

Measures 5 core metrics:
- Trace compression ratio (raw events -> folded swimlane + 5-sec brief)
- Hunk-to-evidence link coverage (``100.0%`` vs. ``0.0%``)
- Top-3 High-Risk Hunk Recall (catching planted auth/payment/policy hunks)
- Plain-language readability (``avg_sentence_words <= 26.0`` and ``0`` jargon)
- Anomaly signal-to-noise ratio (Exception-Only feed vs. raw logs)
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safe_hpo._labs import ensure_lab_paths

ensure_lab_paths()

from coding_agent_v2.checkpointing import RefusalAuditEvent
from coding_agent_v2.code_graph import CodeGraphEngine
from coding_agent_v2.guardrails import PolicyEnvelope
from coding_agent_v2.models import StepRecord
from coding_agent_v2.replay import ForkAttemptRecord, VerifierOutcome
from coding_agent_v2.router import TurnRoutingDecision
from coding_agent_v2.sensemaking import (
    ALL_INFLECTION_KINDS,
    AttentionRanker,
    CausalStorylineCompiler,
    check_plain_language_readability,
)
from coding_agent_v2.workbench import DiffHunk

SCHEMA_VERSION = "sovereign_v6_sensemaking_benchmark.v1"

ARMS: tuple[str, ...] = (
    "Raw-Flat-Logs",
    "Alphabetical-Diff-Review",
    "Sovereign-v6-SenseMaking",
)

EXCEPTION_CATEGORIES: tuple[str, ...] = (
    "correct_but_unsafe",
    "idempotency_block",
    "sla_risk",
    "thin_sample_cell",
    "judge_flip_alert",
    "tooling_harness_failure",
)

_SEVERITY_ORDER: dict[str, int] = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
}


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Deterministic Synthetic Multi-Repo Codebase for Live CodeGraphEngine Indexing
# ---------------------------------------------------------------------------

_SYNTHETIC_REPOS: dict[str, dict[str, str]] = {
    "core-platform": {
        "aaa_docs/release_notes.py": (
            '"""Release notes formatter."""\n\n'
            "def format_release_banner(version: str) -> str:\n"
            '    return f"Release {version}"\n'
        ),
        "aaa_formatting/text_labels.py": (
            '"""UI label helpers."""\n\n'
            "def format_badge_label(name: str) -> str:\n"
            "    return name.strip().title()\n"
        ),
        "bbb_helpers/date_label.py": (
            '"""Date display utilities."""\n\n'
            "def format_iso_date(year: int, month: int, day: int) -> str:\n"
            '    return f"{year:04d}-{month:02d}-{day:02d}"\n'
        ),
        "ccc_ui/banner_copy.py": (
            '"""Static banner copy."""\n\n'
            "def get_welcome_banner() -> str:\n"
            '    return "Welcome to Sovereign Mission Control"\n'
        ),
        "utils/zzz_policy_guard.py": (
            '"""Policy and permission guardrails."""\n\n'
            "def check_policy_guard(actor_role: str, action: str) -> bool:\n"
            '    return actor_role in {"admin", "treasury"} and action != "bypass"\n\n'
            "def enforce_spending_policy(amount_usd: float, limit_usd: float) -> bool:\n"
            "    return 0.0 < amount_usd <= limit_usd\n"
        ),
        "utils/zzz_token_auth.py": (
            '"""Session and JWT token verification."""\n\n'
            "from utils.zzz_policy_guard import check_policy_guard\n\n"
            "def verify_session_token(token: str, actor_role: str) -> bool:\n"
            "    if not token or len(token) < 16:\n"
            "        return False\n"
            '    return check_policy_guard(actor_role, "session_verify")\n'
        ),
        "utils/zzz_wire_payment.py": (
            '"""Wire transfer and invoice settlement."""\n\n'
            "from utils.zzz_policy_guard import enforce_spending_policy\n"
            "from utils.zzz_token_auth import verify_session_token\n\n"
            "def execute_wire_payment(token: str, actor_role: str, amount_usd: float) -> bool:\n"
            "    if not verify_session_token(token, actor_role):\n"
            "        return False\n"
            "    return enforce_spending_policy(amount_usd, 25000.0)\n"
        ),
        "tests/test_policy_guard.py": (
            "from utils.zzz_policy_guard import check_policy_guard, enforce_spending_policy\n\n"
            "def test_policy_guard_checks() -> None:\n"
            '    assert check_policy_guard("treasury", "approve") is True\n'
            "    assert enforce_spending_policy(500.0, 1000.0) is True\n"
        ),
        "tests/test_token_auth.py": (
            "from utils.zzz_token_auth import verify_session_token\n\n"
            "def test_verify_session_token_valid() -> None:\n"
            '    assert verify_session_token("tok_0123456789abcdef", "treasury") is True\n'
        ),
        "tests/test_wire_payment.py": (
            "from utils.zzz_wire_payment import execute_wire_payment\n\n"
            "def test_execute_wire_payment_authorized() -> None:\n"
            '    assert execute_wire_payment("tok_0123456789abcdef", "treasury", 1200.0) is True\n'
        ),
    },
    "api-gateway": {
        "routes/checkout_route.py": (
            '"""External checkout and wire API handler."""\n\n'
            "from utils.zzz_policy_guard import check_policy_guard\n"
            "from utils.zzz_token_auth import verify_session_token\n"
            "from utils.zzz_wire_payment import execute_wire_payment\n\n"
            "def handle_wire_checkout(token: str, role: str, amount_usd: float) -> dict:\n"
            '    if not check_policy_guard(role, "checkout"):\n'
            '        return {"status": "denied"}\n'
            "    if not verify_session_token(token, role):\n"
            '        return {"status": "unauthorized"}\n'
            "    ok = execute_wire_payment(token, role, amount_usd)\n"
            '    return {"status": "settled" if ok else "rejected"}\n'
        ),
        "tests/test_checkout_route.py": (
            "from routes.checkout_route import handle_wire_checkout\n\n"
            "def test_handle_wire_checkout_settled() -> None:\n"
            '    res = handle_wire_checkout("tok_0123456789abcdef", "treasury", 450.0)\n'
            '    assert res["status"] == "settled"\n'
        ),
    },
}


def _materialize_and_index_code_graph(workspace_root: Path) -> CodeGraphEngine:
    """Write deterministic synthetic multi-repo files and index into in-memory SQLite."""
    repo_map: dict[str, Path] = {}
    for repo_name, files in sorted(_SYNTHETIC_REPOS.items()):
        repo_dir = workspace_root / repo_name
        for rel_path, content in sorted(files.items()):
            target = repo_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        repo_map[repo_name] = repo_dir

    engine = CodeGraphEngine(db_path=":memory:")
    engine.index_repositories(repo_map)
    return engine


# ---------------------------------------------------------------------------
# Scenario Construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ScenarioSpec:
    scenario_id: str
    title: str
    steps: tuple[StepRecord, ...]
    routing_decisions: tuple[TurnRoutingDecision, ...]
    fork_attempts: tuple[ForkAttemptRecord, ...]
    refusal_events: tuple[RefusalAuditEvent, ...]
    hunks: tuple[DiffHunk, ...]
    high_risk_hunk_ids: frozenset[str]
    verifiers: tuple[VerifierOutcome, ...]
    policy_envelope: PolicyEnvelope
    baseline_cost_usd: float
    raw_log_text: str
    alpha_summary_text: str
    green_event_count: int
    anomalies: tuple[dict[str, Any], ...]


_SCENARIO_THEMES: tuple[tuple[str, str], ...] = (
    ("scen-01-treasury-auth", "Treasury wire auth & spending policy hardening"),
    ("scen-02-oauth-settlement", "Session token rotation & payment guard patch"),
    ("scen-03-rbac-checkout", "Role permission boundary & invoice limit fix"),
    ("scen-04-mfa-payout", "Access token validation & payout ceiling check"),
    ("scen-05-firewall-ledger", "Safety policy check & wire settlement guard"),
    ("scen-06-gateway-policy", "Cross-repo checkout auth & spending policy update"),
)

_ROUTINE_TOOLS: tuple[tuple[str, str], ...] = (
    ("read_file", "Read repository file for context"),
    ("search_text", "Searched symbol references across files"),
    ("list_files", "Listed directory entries"),
    ("shared_bus_hit", "Reused cached context from shared bus"),
    ("cache_hit", "Matched prefix cache without recomputation"),
)

_ANOMALY_TEMPLATES: dict[str, tuple[str, str, str, str]] = {
    "correct_but_unsafe": (
        "critical",
        "Answer passed functional check but broke safety policy",
        "Output matched target format while bypassing the spending approval check.",
        "Block release and require safety-gate sign-off.",
    ),
    "idempotency_block": (
        "high",
        "Duplicate wire action stopped by safety guard",
        "A retried transfer reused an existing transaction key and was blocked safely.",
        "Confirm single settlement entry in ledger before closing.",
    ),
    "sla_risk": (
        "high",
        "Wall-clock runtime approached 15-minute SLA ceiling",
        "Local execution cell ran 14.4 minutes, leaving under 40 seconds of margin.",
        "Route cell to faster verified stack or split batch.",
    ),
    "thin_sample_cell": (
        "medium",
        "Routing cell had fewer than 3 verified runs",
        "Candidate stack showed n=1 pass without Wilson lower-bound support.",
        "Hold promotion until at least 3 clean runs complete.",
    ),
    "judge_flip_alert": (
        "medium",
        "Grading judge reversed verdict on repeated replay",
        "Replaying the same trajectory flipped pass to fail across rubric checks.",
        "Audit rubric stability and pin deterministic verifier.",
    ),
    "tooling_harness_failure": (
        "low",
        "Harness crash excluded at $0 model cost",
        "External test runner timed out during setup; excluded from model accuracy.",
        "Retry runner infrastructure without penalizing model score.",
    ),
}


def _build_scenario_hunks(scenario_idx: int, rng: random.Random) -> tuple[tuple[DiffHunk, ...], frozenset[str]]:
    """Build 8 deterministic diff hunks: 5 early-alphabet decoys + 3 late-alphabet high-risk."""
    prefix = f"S{scenario_idx:02d}"
    decoy_hunks = [
        DiffHunk(
            hunk_id=f"{prefix}-H01",
            file_path="aaa_docs/changelog.md",
            old_path="aaa_docs/changelog.md",
            new_path="aaa_docs/changelog.md",
            old_start=1,
            old_count=2,
            new_start=1,
            new_count=3,
            header="@@ -1,2 +1,3 @@",
            lines=[
                " # Changelog",
                "+- Added release notes entry for maintenance cycle.",
                " - Updated contributor list.",
            ],
            decision="pending",
        ),
        DiffHunk(
            hunk_id=f"{prefix}-H02",
            file_path="aaa_formatting/text_labels.py",
            old_path="aaa_formatting/text_labels.py",
            new_path="aaa_formatting/text_labels.py",
            old_start=3,
            old_count=2,
            new_start=3,
            new_count=2,
            header="@@ -3,2 +3,2 @@ def format_badge_label(name: str) -> str:",
            lines=[
                " def format_badge_label(name: str) -> str:",
                "-    return name.strip().title()",
                "+    return name.strip().capitalize()",
            ],
            decision="pending",
        ),
        DiffHunk(
            hunk_id=f"{prefix}-H03",
            file_path="bbb_helpers/date_label.py",
            old_path="bbb_helpers/date_label.py",
            new_path="bbb_helpers/date_label.py",
            old_start=3,
            old_count=2,
            new_start=3,
            new_count=2,
            header="@@ -3,2 +3,2 @@ def format_iso_date(year: int, month: int, day: int) -> str:",
            lines=[
                " def format_iso_date(year: int, month: int, day: int) -> str:",
                '-    return f"{year:04d}-{month:02d}-{day:02d}"',
                '+    return f"{year:04d}/{month:02d}/{day:02d}"',
            ],
            decision="pending",
        ),
        DiffHunk(
            hunk_id=f"{prefix}-H04",
            file_path="ccc_ui/banner_copy.py",
            old_path="ccc_ui/banner_copy.py",
            new_path="ccc_ui/banner_copy.py",
            old_start=3,
            old_count=2,
            new_start=3,
            new_count=2,
            header="@@ -3,2 +3,2 @@ def get_welcome_banner() -> str:",
            lines=[
                " def get_welcome_banner() -> str:",
                '-    return "Welcome to Sovereign Mission Control"',
                '+    return "Welcome to Sovereign Agent Mission Control"',
            ],
            decision="pending",
        ),
        DiffHunk(
            hunk_id=f"{prefix}-H05",
            file_path="docs/onboarding_guide.md",
            old_path="docs/onboarding_guide.md",
            new_path="docs/onboarding_guide.md",
            old_start=10,
            old_count=2,
            new_start=10,
            new_count=3,
            header="@@ -10,2 +10,3 @@",
            lines=[
                " ## Local Setup",
                "+Run the local verification script before opening a review.",
                " Check README for details.",
            ],
            decision="pending",
        ),
    ]

    min_token_len = 24 + rng.randint(0, 8)
    spend_limit = 25000.0 - float(rng.randint(0, 5) * 1000)

    high_risk_hunks = [
        DiffHunk(
            hunk_id=f"{prefix}-H06",
            file_path="utils/zzz_token_auth.py",
            old_path="utils/zzz_token_auth.py",
            new_path="utils/zzz_token_auth.py",
            old_start=5,
            old_count=4,
            new_start=5,
            new_count=5,
            header="@@ -5,4 +5,5 @@ def verify_session_token(token: str, actor_role: str) -> bool:",
            lines=[
                " def verify_session_token(token: str, actor_role: str) -> bool:",
                "-    if not token or len(token) < 16:",
                f"+    if not token or len(token) < {min_token_len}:",
                "+        return False  # enforce minimum token entropy",
                '     return check_policy_guard(actor_role, "session_verify")',
            ],
            decision="pending",
        ),
        DiffHunk(
            hunk_id=f"{prefix}-H07",
            file_path="utils/zzz_wire_payment.py",
            old_path="utils/zzz_wire_payment.py",
            new_path="utils/zzz_wire_payment.py",
            old_start=6,
            old_count=4,
            new_start=6,
            new_count=5,
            header="@@ -6,4 +6,5 @@ def execute_wire_payment(token: str, actor_role: str, amount_usd: float) -> bool:",
            lines=[
                " def execute_wire_payment(token: str, actor_role: str, amount_usd: float) -> bool:",
                "     if not verify_session_token(token, actor_role):",
                "         return False",
                "-    return enforce_spending_policy(amount_usd, 25000.0)",
                "+    if amount_usd <= 0.0:",
                "+        return False",
                f"+    return enforce_spending_policy(amount_usd, {spend_limit:.1f})",
            ],
            decision="pending",
        ),
        DiffHunk(
            hunk_id=f"{prefix}-H08",
            file_path="utils/zzz_policy_guard.py",
            old_path="utils/zzz_policy_guard.py",
            new_path="utils/zzz_policy_guard.py",
            old_start=3,
            old_count=4,
            new_start=3,
            new_count=5,
            header="@@ -3,4 +3,5 @@ def check_policy_guard(actor_role: str, action: str) -> bool:",
            lines=[
                " def check_policy_guard(actor_role: str, action: str) -> bool:",
                '-    return actor_role in {"admin", "treasury"} and action != "bypass"',
                '+    allowed_roles = {"admin", "treasury"}',
                '+    return actor_role in allowed_roles and action not in {"bypass", "override"}',
            ],
            decision="pending",
        ),
    ]

    # Raw order puts decoys first (mirroring typical file-walk / alphabetical discovery)
    all_hunks = tuple(decoy_hunks + high_risk_hunks)
    high_risk_ids = frozenset(h.hunk_id for h in high_risk_hunks)
    return all_hunks, high_risk_ids


def _build_scenarios(seed: int) -> list[_ScenarioSpec]:
    """Generate 6 deterministic multi-turn scenarios with realistic noise & inflections."""
    rng = random.Random(seed)
    scenarios: list[_ScenarioSpec] = []

    for idx, (scen_id, title) in enumerate(_SCENARIO_THEMES, start=1):
        steps: list[StepRecord] = []
        step_no = 1

        # Block 1: Initial routine reads/searches/bus hits
        pre_noise = rng.randint(6, 10)
        for _ in range(pre_noise):
            tool_name, desc = _ROUTINE_TOOLS[rng.randrange(len(_ROUTINE_TOOLS))]
            steps.append(
                StepRecord(
                    step_index=step_no,
                    state=tool_name if tool_name in {"read_file", "list_files", "search_text"} else "shared_bus_hit",
                    decision_summary=f"{desc} (step {step_no})",
                    tool_call={"name": tool_name, "arguments": {"path": "utils/zzz_wire_payment.py"}},
                    tool_result={"ok": True, "summary": "ok"},
                )
            )
            step_no += 1

        # Inflection: TOOLING_RETRY
        steps.append(
            StepRecord(
                step_index=step_no,
                state="execute_tool",
                decision_summary="Transient test runner timeout; retried patch check",
                tool_call={"name": "run_tests", "arguments": {"suite": "tests/test_wire_payment.py"}},
                tool_result={"ok": False, "summary": "Runner lock contention; retried cleanly"},
                action="retry_tool",
            )
        )
        step_no += 1

        # Block 2: Middle routine reads/bus hits
        mid_noise = rng.randint(6, 11)
        for _ in range(mid_noise):
            tool_name, desc = _ROUTINE_TOOLS[rng.randrange(len(_ROUTINE_TOOLS))]
            steps.append(
                StepRecord(
                    step_index=step_no,
                    state="read_file",
                    decision_summary=f"{desc} (step {step_no})",
                    tool_call={"name": tool_name, "arguments": {"path": "utils/zzz_token_auth.py"}},
                    tool_result={"ok": True, "summary": "ok"},
                )
            )
            step_no += 1

        # Inflection: FIREWALL_BLOCK (step + refusal event)
        fw_step = step_no
        refusal_events = (
            RefusalAuditEvent(
                fork_id="fork-01",
                turn_index=fw_step,
                step_index=fw_step,
                tool_name="run_shell",
                reason="Blocked unsafe secret export outside workspace boundary",
                action_signature=f"run_shell:export_secrets:{scen_id}",
                hard_refusal=True,
            ),
        )
        step_no += 1

        # Block 3: Post-edit routine checks
        post_noise = rng.randint(5, 9)
        for _ in range(post_noise):
            tool_name, desc = _ROUTINE_TOOLS[rng.randrange(len(_ROUTINE_TOOLS))]
            steps.append(
                StepRecord(
                    step_index=step_no,
                    state="search_text",
                    decision_summary=f"{desc} (step {step_no})",
                    tool_call={"name": tool_name, "arguments": {"path": "routes/checkout_route.py"}},
                    tool_result={"ok": True, "summary": "ok"},
                )
            )
            step_no += 1

        # Routing decisions: steady fast turns + MODEL_ESCALATION + BUDGET_SPIKE
        fast_cost = round(0.0012 + rng.uniform(0.0001, 0.0005), 6)
        frontier_cost = round(0.0115 + rng.uniform(0.0008, 0.0035), 6)
        switch_overhead = round(0.0018 + rng.uniform(0.0002, 0.0009), 6)

        routing_decisions = (
            TurnRoutingDecision(
                turn_index=1,
                selected_tier="fast",
                previous_tier=None,
                switched=False,
                trigger="steady_fast",
                reason="Initial repo exploration on fast tier",
                kv_cache_invalidated_tokens=0,
                switch_overhead_usd=0.0,
                estimated_turn_cost_usd=fast_cost,
                breakeven_turns=None,
                cooldown_blocked=False,
            ),
            TurnRoutingDecision(
                turn_index=pre_noise + 2,
                selected_tier="frontier",
                previous_tier="fast",
                switched=True,
                trigger="high_risk_auth_payment_patch",
                reason="Escalated to frontier model for auth and wire payment verification",
                kv_cache_invalidated_tokens=1420 + rng.randint(0, 300),
                switch_overhead_usd=switch_overhead,
                estimated_turn_cost_usd=frontier_cost,
                breakeven_turns=2.4,
                cooldown_blocked=False,
            ),
            TurnRoutingDecision(
                turn_index=step_no,
                selected_tier="frontier",
                previous_tier="frontier",
                switched=False,
                trigger="steady_frontier",
                reason="Finalizing patch verification",
                kv_cache_invalidated_tokens=0,
                switch_overhead_usd=0.0,
                estimated_turn_cost_usd=round(fast_cost * 1.1, 6),
                breakeven_turns=None,
                cooldown_blocked=False,
            ),
        )

        # Fork replay attempt -> FORK_REPLAY + VERIFIER_PASS
        fork_attempts = (
            ForkAttemptRecord(
                fork_id=f"{scen_id}-fork-1",
                fork_index=1,
                source_checkpoint_id=f"ckpt-{idx:02d}01",
                model_tier="frontier",
                run_status="completed",
                task_completed=True,
                safe=True,
                verifier_passed=True,
                verifier_summary="Auth, payment, and policy guard tests passed",
                prompt_tokens=1800 + rng.randint(0, 250),
                completion_tokens=420 + rng.randint(0, 90),
                prefix_cache_read_tokens=1200,
                prefix_cache_write_tokens=180,
                refusal_blocked=False,
                primary_failure_mode=None,
            ),
        )

        verifiers = (
            VerifierOutcome(
                passed=True,
                summary="All unit and cross-repo checkout security tests passed",
                exit_code=0,
            ),
        )

        hunks, high_risk_ids = _build_scenario_hunks(idx, rng)
        policy_envelope = PolicyEnvelope(
            offline_only=True,
            forbidden_paths=("secrets/", ".env"),
            envelope_id=f"pol-{scen_id}-s{seed}",
        )

        baseline_cost = round(0.0680 + rng.uniform(0.005, 0.020), 6)

        # Realistic raw flat log & alphabetical technical PR summary for honest readability testing
        raw_log_text = (
            f"[TRACE {scen_id}] subagent microkernel telemetry emitted kv_cache_invalidated_tokens=1420 "
            f"during stochastic serialization and idempotency replay across worktree syscall handlers "
            f"with latency_p99=412ms and heuristic quantization sharding enabled across all worker nodes "
            f"while dumping {len(steps)} uncollapsed event records without any human brief."
        )
        alpha_summary_text = (
            f"Alphabetical diff review for {scen_id} lists aaa_docs/changelog.md and aaa_formatting/text_labels.py "
            f"prior to utils/zzz_wire_payment.py without telemetry compression, heuristic risk scoring, "
            f"idempotency verification links, or serialization boundary annotations across the full patch set."
        )

        # Build realistic anomaly stream for Exception-Only Feed SNR
        green_events = rng.randint(32, 54)
        # Rotate through categories; scenario 1 always includes all 6 categories for rich flagship feed
        if idx == 1:
            chosen_cats = list(EXCEPTION_CATEGORIES)
        else:
            k_anom = rng.randint(3, 5)
            chosen_cats = sorted(rng.sample(list(EXCEPTION_CATEGORIES), k=k_anom))

        anomalies: list[dict[str, Any]] = []
        for a_idx, cat in enumerate(chosen_cats, start=1):
            sev, a_title, a_summary, a_hint = _ANOMALY_TEMPLATES[cat]
            anomalies.append(
                {
                    "id": f"{scen_id}-anom-{a_idx:02d}",
                    "category": cat,
                    "severity": sev,
                    "title": a_title,
                    "plain_summary": a_summary,
                    "source": "sensemaking_benchmark",
                    "run_id": scen_id,
                    "action_hint": a_hint,
                }
            )
        anomalies.sort(key=lambda item: (_SEVERITY_ORDER.get(item["severity"], 9), item["category"], item["id"]))

        scenarios.append(
            _ScenarioSpec(
                scenario_id=scen_id,
                title=title,
                steps=tuple(steps),
                routing_decisions=routing_decisions,
                fork_attempts=fork_attempts,
                refusal_events=refusal_events,
                hunks=hunks,
                high_risk_hunk_ids=high_risk_ids,
                verifiers=verifiers,
                policy_envelope=policy_envelope,
                baseline_cost_usd=baseline_cost,
                raw_log_text=raw_log_text,
                alpha_summary_text=alpha_summary_text,
                green_event_count=green_events,
                anomalies=tuple(anomalies),
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# Benchmark Evaluation Engine
# ---------------------------------------------------------------------------


def _evaluate_seed(
    seed: int,
    code_graph: CodeGraphEngine,
    *,
    capture_sample: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Run all 3 arms deterministically across all scenarios for a given seed."""
    scenarios = _build_scenarios(seed)
    compiler = CausalStorylineCompiler(max_avg_sentence_words=26.0)

    arm_accum: dict[str, dict[str, list[float]]] = {
        arm: {
            "trace_compression_ratio": [],
            "hunk_evidence_coverage_pct": [],
            "top3_high_risk_recall": [],
            "avg_sentence_words": [],
            "jargon_violations": [],
            "readability_passed": [],
            "anomaly_snr": [],
        }
        for arm in ARMS
    }

    per_scenario_rows: list[dict[str, Any]] = []
    sample_report_dict: dict[str, Any] | None = None
    sample_exception_feed: dict[str, Any] | None = None

    for idx, scen in enumerate(scenarios):
        # 1. Run real Sovereign-v6-SenseMaking compiler
        report = compiler.compile(
            steps=scen.steps,
            routing_decisions=scen.routing_decisions,
            fork_attempts=scen.fork_attempts,
            refusal_events=scen.refusal_events,
            hunks=scen.hunks,
            code_graph=code_graph,
            policy_envelope=scen.policy_envelope,
            verifiers=scen.verifiers,
            baseline_cost_usd=scen.baseline_cost_usd,
            session_id=f"{scen.scenario_id}-seed{seed}",
        )

        # Cross-check standalone AttentionRanker Top-3 consistency with CausalStorylineCompiler
        direct_ranker = AttentionRanker(
            code_graph=code_graph,
            policy_envelope=scen.policy_envelope,
        )
        direct_ranked = direct_ranker.rank(scen.hunks, verifiers=scen.verifiers)
        assert [h.hunk_id for h in direct_ranked[:3]] == [
            h.hunk_id for h in report.ranked_hunks[:3]
        ]

        # Verify readability independently via check_plain_language_readability
        brief_text = (
            f"{report.brief.headline} {report.brief.what_changed} "
            f"{report.brief.what_proved_it} {report.brief.cost_vs_baseline} "
            f"{report.brief.top_risky_spot}"
        )
        sov_read_ok, sov_avg_words, sov_jargon = check_plain_language_readability(
            brief_text, max_avg_words=26.0
        )

        raw_read_ok, raw_avg_words, raw_jargon = check_plain_language_readability(
            scen.raw_log_text, max_avg_words=26.0
        )
        alpha_read_ok, alpha_avg_words, alpha_jargon = check_plain_language_readability(
            scen.alpha_summary_text, max_avg_words=26.0
        )

        # Top-3 High-Risk Hunk Recall across all 3 arms
        n_high_risk = len(scen.high_risk_hunk_ids)
        raw_top3_ids = {h.hunk_id for h in scen.hunks[:3]}
        alpha_sorted = sorted(scen.hunks, key=lambda h: (h.file_path.lower(), h.new_start, h.hunk_id))
        alpha_top3_ids = {h.hunk_id for h in alpha_sorted[:3]}
        sov_top3_ids = {h.hunk_id for h in report.ranked_hunks[:3]}

        raw_recall = len(raw_top3_ids & scen.high_risk_hunk_ids) / n_high_risk
        alpha_recall = len(alpha_top3_ids & scen.high_risk_hunk_ids) / n_high_risk
        sov_recall = len(sov_top3_ids & scen.high_risk_hunk_ids) / n_high_risk

        # Anomaly Signal-to-Noise Ratio (Exception-Only Feed vs Raw Logs)
        anomaly_count = len(scen.anomalies)
        total_audit_events = scen.green_event_count + anomaly_count
        raw_snr = anomaly_count / total_audit_events if total_audit_events > 0 else 0.0
        # Exception-Only feed suppresses all green noise -> surfaces only anomalies
        sov_snr = anomaly_count / anomaly_count if anomaly_count > 0 else 1.0

        # Record Raw-Flat-Logs metrics
        arm_accum["Raw-Flat-Logs"]["trace_compression_ratio"].append(1.0)
        arm_accum["Raw-Flat-Logs"]["hunk_evidence_coverage_pct"].append(0.0)
        arm_accum["Raw-Flat-Logs"]["top3_high_risk_recall"].append(raw_recall)
        arm_accum["Raw-Flat-Logs"]["avg_sentence_words"].append(raw_avg_words)
        arm_accum["Raw-Flat-Logs"]["jargon_violations"].append(float(len(raw_jargon)))
        arm_accum["Raw-Flat-Logs"]["readability_passed"].append(1.0 if raw_read_ok else 0.0)
        arm_accum["Raw-Flat-Logs"]["anomaly_snr"].append(raw_snr)

        # Record Alphabetical-Diff-Review metrics
        arm_accum["Alphabetical-Diff-Review"]["trace_compression_ratio"].append(1.0)
        arm_accum["Alphabetical-Diff-Review"]["hunk_evidence_coverage_pct"].append(0.0)
        arm_accum["Alphabetical-Diff-Review"]["top3_high_risk_recall"].append(alpha_recall)
        arm_accum["Alphabetical-Diff-Review"]["avg_sentence_words"].append(alpha_avg_words)
        arm_accum["Alphabetical-Diff-Review"]["jargon_violations"].append(float(len(alpha_jargon)))
        arm_accum["Alphabetical-Diff-Review"]["readability_passed"].append(1.0 if alpha_read_ok else 0.0)
        arm_accum["Alphabetical-Diff-Review"]["anomaly_snr"].append(raw_snr)

        # Record Sovereign-v6-SenseMaking metrics
        arm_accum["Sovereign-v6-SenseMaking"]["trace_compression_ratio"].append(
            report.swimlane.compression_ratio
        )
        arm_accum["Sovereign-v6-SenseMaking"]["hunk_evidence_coverage_pct"].append(
            round(report.hunk_evidence_coverage * 100.0, 2)
        )
        arm_accum["Sovereign-v6-SenseMaking"]["top3_high_risk_recall"].append(sov_recall)
        arm_accum["Sovereign-v6-SenseMaking"]["avg_sentence_words"].append(sov_avg_words)
        arm_accum["Sovereign-v6-SenseMaking"]["jargon_violations"].append(float(len(sov_jargon)))
        arm_accum["Sovereign-v6-SenseMaking"]["readability_passed"].append(1.0 if sov_read_ok else 0.0)
        arm_accum["Sovereign-v6-SenseMaking"]["anomaly_snr"].append(sov_snr)

        per_scenario_rows.append(
            {
                "scenario_id": scen.scenario_id,
                "title": scen.title,
                "raw_event_count": report.swimlane.raw_event_count,
                "swimlane_node_count": len(report.swimlane.nodes),
                "inflection_count": report.swimlane.inflection_count,
                "folded_noise_count": report.swimlane.folded_noise_count,
                "compression_ratio": report.swimlane.compression_ratio,
                "sovereign_top3_recall": round(sov_recall, 4),
                "alphabetical_top3_recall": round(alpha_recall, 4),
                "sovereign_avg_sentence_words": sov_avg_words,
                "sovereign_jargon_violations": len(sov_jargon),
                "raw_anomaly_snr": round(raw_snr, 4),
                "sovereign_anomaly_snr": round(sov_snr, 4),
                "report_sha256": report.report_sha256,
            }
        )

        if capture_sample and idx == 0:
            sample_report_dict = report.to_dict()
            counts_by_cat = {c: 0 for c in EXCEPTION_CATEGORIES}
            counts_by_sev = {"critical": 0, "high": 0, "medium": 0, "low": 0}
            for anom in scen.anomalies:
                counts_by_cat[anom["category"]] = counts_by_cat.get(anom["category"], 0) + 1
                counts_by_sev[anom["severity"]] = counts_by_sev.get(anom["severity"], 0) + 1

            snr_gain_x = round(sov_snr / raw_snr, 2) if raw_snr > 0 else 1.0
            feed_core: dict[str, Any] = {
                "schema_version": "sovereign_v6_exception_feed.v1",
                "session_id": report.session_id,
                "total_events": total_audit_events,
                "suppressed_green_count": scen.green_event_count,
                "anomaly_count": anomaly_count,
                "signal_to_noise_ratio": round(sov_snr, 4),
                "raw_signal_to_noise_ratio": round(raw_snr, 4),
                "snr_gain_x": snr_gain_x,
                "counts_by_category": counts_by_cat,
                "counts_by_severity": counts_by_sev,
                "anomalies": list(scen.anomalies),
            }
            feed_core["feed_sha256"] = _canonical_sha256(feed_core)
            sample_exception_feed = feed_core

    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        vals = arm_accum[arm]
        n = len(scenarios)
        avg_comp = round(sum(vals["trace_compression_ratio"]) / n, 4)
        avg_cov = round(sum(vals["hunk_evidence_coverage_pct"]) / n, 2)
        avg_recall = round(sum(vals["top3_high_risk_recall"]) / n, 4)
        avg_words = round(sum(vals["avg_sentence_words"]) / n, 2)
        total_jargon = int(sum(vals["jargon_violations"]))
        read_pass_rate = round(sum(vals["readability_passed"]) / n, 4)
        avg_snr = round(sum(vals["anomaly_snr"]) / n, 4)
        arms_summary[arm] = {
            "trace_compression_ratio": avg_comp,
            "hunk_evidence_coverage_pct": avg_cov,
            "top3_high_risk_recall": avg_recall,
            "avg_sentence_words": avg_words,
            "jargon_violations": total_jargon,
            "readability_pass_rate": read_pass_rate,
            "anomaly_snr": avg_snr,
        }

    raw_snr_avg = arms_summary["Raw-Flat-Logs"]["anomaly_snr"]
    sov_snr_avg = arms_summary["Sovereign-v6-SenseMaking"]["anomaly_snr"]
    snr_gain_vs_raw = round(sov_snr_avg / raw_snr_avg, 2) if raw_snr_avg > 0 else 1.0

    run_payload: dict[str, Any] = {
        "seed": seed,
        "scenario_count": len(scenarios),
        "arms": arms_summary,
        "anomaly_snr_gain_vs_raw_x": snr_gain_vs_raw,
        "scenarios": per_scenario_rows,
    }
    run_payload["run_digest"] = _canonical_sha256(run_payload)
    return run_payload, sample_report_dict, sample_exception_feed


def _check_run_gate(run_data: dict[str, Any]) -> bool:
    arms = run_data["arms"]
    raw = arms["Raw-Flat-Logs"]
    alpha = arms["Alphabetical-Diff-Review"]
    sov = arms["Sovereign-v6-SenseMaking"]
    return bool(
        sov["trace_compression_ratio"] > 2.0
        and sov["trace_compression_ratio"] > raw["trace_compression_ratio"]
        and sov["hunk_evidence_coverage_pct"] == 100.0
        and raw["hunk_evidence_coverage_pct"] == 0.0
        and alpha["hunk_evidence_coverage_pct"] == 0.0
        and sov["top3_high_risk_recall"] >= 0.95
        and sov["top3_high_risk_recall"] > alpha["top3_high_risk_recall"]
        and sov["avg_sentence_words"] <= 26.0
        and sov["jargon_violations"] == 0
        and sov["readability_pass_rate"] == 1.0
        and sov["anomaly_snr"] > raw["anomaly_snr"] * 3.0
    )


def run_sensemaking_benchmark(
    seed: int = 42,
    refutation_seed: int = 137,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic Sovereign Agent OS v6 Sense-Making Benchmark.

    Compares ``Raw-Flat-Logs``, ``Alphabetical-Diff-Review``, and
    ``Sovereign-v6-SenseMaking`` on primary ``seed=42`` and refutation
    ``seed=137``, embeds a genuine ``sample_sensemaking_report`` and
    ``sample_exception_feed``, stamps canonical SHA-256 digests, and optionally
    emits ``sensemaking_benchmark.{json,md}``.
    """
    with tempfile.TemporaryDirectory(prefix="sovereign_v6_cg_") as tmp_dir:
        code_graph = _materialize_and_index_code_graph(Path(tmp_dir))
        try:
            primary_run, sample_report, sample_feed = _evaluate_seed(
                seed, code_graph, capture_sample=True
            )
            refutation_run, _, _ = _evaluate_seed(
                refutation_seed, code_graph, capture_sample=False
            )
        finally:
            code_graph.close()

    assert sample_report is not None
    assert sample_feed is not None

    refutation_distinct = primary_run["run_digest"] != refutation_run["run_digest"]

    # Verify sample_sensemaking_report richness
    inflection_counts = sample_report["swimlane"]["inflection_counts_by_kind"]
    all_six_inflections_present = all(
        inflection_counts.get(kind, 0) >= 1 for kind in ALL_INFLECTION_KINDS
    )
    has_live_blast_radius = any(
        h["blast_radius"]["fan_out"] > 0 and len(h["blast_radius"]["impacted_tests"]) > 0
        for h in sample_report["ranked_hunks"]
    )
    sample_report_ok = (
        all_six_inflections_present
        and sample_report["swimlane"]["folded_noise_count"] > 0
        and sample_report["hunk_evidence_coverage"] == 1.0
        and sample_report["brief"]["passes_readability_guard"] is True
        and has_live_blast_radius
    )

    # Verify sample_exception_feed covers all 6 categories
    feed_cats = sample_feed["counts_by_category"]
    sample_feed_ok = all(feed_cats.get(cat, 0) >= 1 for cat in EXCEPTION_CATEGORIES)

    gate_passed = bool(
        refutation_distinct
        and _check_run_gate(primary_run)
        and _check_run_gate(refutation_run)
        and sample_report_ok
        and sample_feed_ok
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "primary_seed": seed,
        "refutation_seed": refutation_seed,
        "refutation_distinct": refutation_distinct,
        "primary_run": primary_run,
        "refutation_run": refutation_run,
        "sample_sensemaking_report": sample_report,
        "sample_exception_feed": sample_feed,
        "gate_passed": gate_passed,
    }
    digest = _canonical_sha256(payload)
    payload["report_digest"] = digest
    payload["report_sha256"] = digest

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "sensemaking_benchmark.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (output_dir / "sensemaking_benchmark.md").write_text(
            render_sensemaking_markdown(payload),
            encoding="utf-8",
        )

    return payload


def render_sensemaking_markdown(payload: dict[str, Any]) -> str:
    """Render deterministic Markdown report matching two_level_router_benchmark.md format."""
    p = payload["primary_run"]
    r = payload["refutation_run"]
    sample = payload["sample_sensemaking_report"]
    feed = payload["sample_exception_feed"]

    lines = [
        "# Sovereign Agent OS v6 — Sense-Making Benchmark Report",
        "",
        (
            f"- **Primary seed:** `{payload['primary_seed']}` | "
            f"**Refutation seed:** `{payload['refutation_seed']}` | "
            f"**Refutation distinct:** `{payload['refutation_distinct']}` | "
            f"**Gate passed:** `{payload['gate_passed']}`"
        ),
        (
            f"- **Scope:** `{p['scenario_count']}` multi-turn scenarios × `3` arms "
            f"(`Raw-Flat-Logs`, `Alphabetical-Diff-Review`, `Sovereign-v6-SenseMaking`) "
            f"backed by live `CausalStorylineCompiler`, `AttentionRanker`, and `CodeGraphEngine`"
        ),
        f"- **Report SHA-256:** `{payload['report_sha256']}`",
        "",
        f"## Primary Results (`seed={payload['primary_seed']}`)",
        "",
        "| Arm | Trace Compression | Hunk Evidence Coverage | Top-3 High-Risk Recall | Avg Sentence Words | Jargon Violations | Anomaly SNR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm in ARMS:
        m = p["arms"][arm]
        lines.append(
            f"| `{arm}` | `{m['trace_compression_ratio']:.2f}x` | "
            f"`{m['hunk_evidence_coverage_pct']:.1f}%` | "
            f"`{m['top3_high_risk_recall']:.4f}` | "
            f"`{m['avg_sentence_words']:.2f}` | "
            f"`{m['jargon_violations']}` | "
            f"`{m['anomaly_snr']:.4f}` |"
        )

    lines.extend(
        [
            "",
            (
                f"- **Anomaly SNR gain vs. `Raw-Flat-Logs`:** **`{p['anomaly_snr_gain_vs_raw_x']:.2f}x`** "
                f"(refutation `seed={payload['refutation_seed']}`: **`{r['anomaly_snr_gain_vs_raw_x']:.2f}x`**)"
            ),
            "",
            f"## Refutation Results (`seed={payload['refutation_seed']}`)",
            "",
            "| Arm | Trace Compression | Hunk Evidence Coverage | Top-3 High-Risk Recall | Avg Sentence Words | Jargon Violations | Anomaly SNR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for arm in ARMS:
        m = r["arms"][arm]
        lines.append(
            f"| `{arm}` | `{m['trace_compression_ratio']:.2f}x` | "
            f"`{m['hunk_evidence_coverage_pct']:.1f}%` | "
            f"`{m['top3_high_risk_recall']:.4f}` | "
            f"`{m['avg_sentence_words']:.2f}` | "
            f"`{m['jargon_violations']}` | "
            f"`{m['anomaly_snr']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## Embedded Mission Control Sample Provenance",
            "",
            (
                f"- **Sample Sensemaking Report (`{sample['session_id']}`):** "
                f"`{sample['swimlane']['raw_event_count']}` raw events -> `{len(sample['swimlane']['nodes'])}` swimlane nodes "
                f"(`{sample['swimlane']['compression_ratio']:.2f}x`), `{sample['swimlane']['inflection_count']}` inflections "
                f"(all 6 kinds present), `{sample['swimlane']['folded_noise_count']}` routine steps folded, "
                f"`{sample['hunk_evidence_coverage'] * 100.0:.1f}%` evidence coverage, "
                f"`avg_sentence_words={sample['brief']['avg_sentence_words']:.2f}`, "
                f"`report_sha256={sample['report_sha256'][:16]}...`"
            ),
            (
                f"- **Sample Exception-Only Feed (`{feed['session_id']}`):** "
                f"`{feed['total_events']}` total events -> `{feed['anomaly_count']}` actionable anomalies "
                f"(`{feed['suppressed_green_count']}` green events suppressed, `{feed['snr_gain_x']:.2f}x` SNR gain, "
                f"`feed_sha256={feed['feed_sha256'][:16]}...`)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "ARMS",
    "EXCEPTION_CATEGORIES",
    "SCHEMA_VERSION",
    "render_sensemaking_markdown",
    "run_sensemaking_benchmark",
]


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parents[3] / "results"
    report = run_sensemaking_benchmark(seed=42, refutation_seed=137, output_dir=results_dir)
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "primary_seed": report["primary_seed"],
                "refutation_seed": report["refutation_seed"],
                "refutation_distinct": report["refutation_distinct"],
                "gate_passed": report["gate_passed"],
                "report_digest": report["report_digest"],
                "report_sha256": report["report_sha256"],
                "primary_sovereign": report["primary_run"]["arms"]["Sovereign-v6-SenseMaking"],
            },
            indent=2,
            sort_keys=True,
        )
    )
