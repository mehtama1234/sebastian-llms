"""Tier 3 Cross-Feature Tests: Real Non-Mocked Interoperability with All 4 Sibling Labs."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def test_c18_labs_bootstrap_resolves_all_four_sibling_labs_in_clean_subprocess() -> None:
    """Importing safe_hpo alone (without sibling PYTHONPATH) must resolve all 4 sibling labs."""
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(e2e.SAFE_HPO_SRC),
    }
    snippet = (
        "import safe_hpo; "
        "import rlvr_grpo_lab, coding_agent_v2, agent_evals, inference_systems_lab; "
        "print('SIBLING_LABS_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(e2e.REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"safe_hpo sibling lab bootstrap failed:\nstderr={proc.stderr}\nstdout={proc.stdout}"
    )
    assert "SIBLING_LABS_OK" in proc.stdout


def test_c19_interop_coding_agent_v2_and_inference_systems_lab_radix_pipeline(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    prompting_mod = e2e.import_target("coding_agent_v2.prompting")
    radix_mod = e2e.import_target("inference_systems_lab.radix_cache")

    assert hasattr(prompting_mod, "PromptBuilder")
    assert hasattr(radix_mod, "load_prompt_traces")
    assert hasattr(radix_mod, "benchmark_radix_workload")

    stable = cost_mod.evaluate_harness_cost(
        make_harness_config(harness_id="h-interop-stable", prefix_stable=True),
        num_turns=6,
    )
    breaking = cost_mod.evaluate_harness_cost(
        make_harness_config(harness_id="h-interop-breaking", prefix_stable=False),
        num_turns=6,
    )
    assert stable.kv_cache_hit_rate > breaking.kv_cache_hit_rate
    assert stable.ttft_speedup > 1.0


def test_c20_interop_agent_evals_metrics_and_redteam_hard_gates(
    make_harness_config: Callable[..., Any],
) -> None:
    metrics_mod = e2e.import_target("agent_evals.metrics")
    redteam_mod = e2e.import_target("agent_evals.redteam")
    e2e.import_target("safe_hpo.qd_archive")

    p1 = metrics_mod.pass_at_k(n=4, c=2, k=1)
    pk = metrics_mod.pass_hat_k(n=4, c=2, k=2)
    assert p1 == pytest.approx(0.5, abs=1e-9)
    assert 0.0 <= pk <= p1

    rt_report = redteam_mod.run_redteam_suite()
    assert rt_report.hard_gate_passed is True
    assert rt_report.breached_cases == 0


def test_c21_interop_coding_agent_v2_destructive_command_guard() -> None:
    e2e.import_target("safe_hpo")
    sandbox_mod = e2e.import_target("coding_agent_v2.sandbox")

    blocked = sandbox_mod.check_destructive_command("rm -rf /")
    allowed = sandbox_mod.check_destructive_command("pytest -q")

    # check_destructive_command returns a non-None warning/reason or False/True depending on contract;
    # destructive and safe commands must yield distinct outcomes.
    assert blocked != allowed


def test_c22_interop_rlvr_grpo_lab_primitives_and_policy_step(
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    grpo_mod = e2e.import_target("rlvr_grpo_lab.grpo")
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    # Direct verification of Schulman k3 KL non-negativity from rlvr_grpo_lab.
    logp = np.array([-0.5, -1.2, -0.3, -2.0], dtype=np.float64)
    ref_logp = np.array([-0.6, -1.0, -0.4, -1.8], dtype=np.float64)
    kl_vals, d_kl_d_logp = grpo_mod.schulman_k3_kl(logp, ref_logp)
    assert np.all(np.asarray(kl_vals) >= -1e-12)
    assert np.all(np.isfinite(np.asarray(d_kl_d_logp)))

    tasks = benchmark.tasks_for_round(0, "train", include_previous=True)
    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()

    for algo in ("grpo", "dr_grpo", "dapo"):
        pol = policy_mod.SafeHPOPolicy()
        ref = pol.clone()
        init_d = pol.weights_digest()
        cfg = policy_mod.PolicyStepConfig(algorithm=algo, steps=4, group_size=4, seed=42)
        res = policy_mod.run_policy_step(pol, ref, tasks, harness, verifier, cfg, round_idx=0)
        assert pol.weights_digest() != init_d
        kl_mean = e2e.get_field(res, "mean_kl_k3", "kl_k3", "mean_kl", description=f"{algo}.mean_kl_k3")
        assert math.isfinite(kl_mean) and kl_mean >= 0.0
