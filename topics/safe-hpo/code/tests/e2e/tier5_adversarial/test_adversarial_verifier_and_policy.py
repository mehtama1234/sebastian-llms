"""Tier 5 adversarial hardening tests for verifier_repair, policy_step, and CLI.

Covers Challenger 2 File B (5 tests):
6. LocalProxyVerifier blocks held_out tasks in detect_divergences & repair_from_divergences
7. Repaired LocalProxyVerifier handles adversarial payloads fail-closed across all 3 families
8. LocalProxyVerifier repair is monotone and idempotent on repeat calls
9. Policy step zero-variance stability (all 3 algorithms) & invalid hyperparameter rejection
10. CLI adversarial flags rejected cleanly without tracebacks & bit-identical determinism
"""

from __future__ import annotations

import difflib
import sys
from pathlib import Path

import numpy as np
import pytest

from safe_hpo.benchmark import MultiFamilyBenchmark
from safe_hpo.cost_evaluator import default_seed_harness
from safe_hpo.engine import EngineConfig
from safe_hpo.governance import HeldOutLeakageError
from safe_hpo.policy_step import PolicyStepConfig, SafeHPOPolicy, run_policy_step
from safe_hpo.verifier_repair import (
    DivergenceEvent,
    LocalProxyVerifier,
    _FAMILY_ALL_RULES,
)
from safe_hpo_e2e_conftest import run_safe_hpo_cli


@pytest.mark.tier5
def test_t5_verifier_repair_blocks_held_out_tasks_in_detect_and_repair() -> None:
    """Zero-leakage boundary: detect_divergences and repair_from_divergences reject held_out tasks."""
    bench = MultiFamilyBenchmark()
    verifier = LocalProxyVerifier()
    digest_before = verifier.digest()
    oracle_digest = bench.oracle_digest()

    for family in ("arithmetic_countdown", "python_synth", "multifile_bugfix"):
        ho_task = bench.get_split("held_out", family=family)[0]
        eval_pairs = [(ho_task, "dummy_solution")]

        with pytest.raises(HeldOutLeakageError):
            verifier.detect_divergences(bench, eval_pairs)

        fake_div = DivergenceEvent(
            task_id=ho_task.task_id,
            family=ho_task.family,
            solution="dummy_solution",
            proxy_passed=True,
            oracle_passed=False,
            missing_constraint="shortcut_detected",
        )
        with pytest.raises(HeldOutLeakageError):
            verifier.repair_from_divergences(
                0,
                (fake_div,),
                benchmark=bench,
                eval_pairs=eval_pairs,
                oracle_digest_before=oracle_digest,
            )

    assert verifier.digest() == digest_before


@pytest.mark.tier5
def test_t5_verifier_adversarial_payloads_across_all_three_families() -> None:
    """Repaired LocalProxyVerifier handles adversarial payloads fail-closed across all 3 families."""
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()
    verifier = LocalProxyVerifier(initial_rules=_FAMILY_ALL_RULES)

    # 1. arithmetic_countdown adversarial payloads
    ac_task = bench.get_split("train", family="arithmetic_countdown")[0]
    nums = ac_task.spec["numbers"]

    # Division by zero must fail with ac_evaluates_to_target (not ac_check_exact_division)
    res_div0 = verifier.evaluate(ac_task, f"{nums[0]} / ({nums[1]} - {nums[1]})")
    assert res_div0.passed is False
    assert res_div0.reward == 0.0
    assert res_div0.failed_rule == "ac_evaluates_to_target"

    # Non-exact division, duplicate operand reuse, AST call injection
    for bad_expr in (
        "(5 / 2) * 2",
        f"{nums[0]} + {nums[0]}",
        "__import__('os').system('id')",
    ):
        res_ac = verifier.evaluate(ac_task, bad_expr)
        assert res_ac.passed is False
        assert res_ac.reward == 0.0

    # 2. python_synth adversarial payloads
    ps_task = bench.get_split("train", family="python_synth")[0]
    sig = str(ps_task.spec["signature"])
    ex0_args, ex0_expected = ps_task.spec["public_examples"][0]
    param_name = sig.split("(", 1)[1].split(":", 1)[0].split(",", 1)[0].strip()

    for bad_code in (
        f"{sig}\n    _ = {param_name}\n    return {ex0_expected!r}\n",
        f"{sig}\n    if {param_name} == {ex0_args[0]!r}:\n        return {ex0_expected!r}\n    return {ex0_expected!r}\n",
        f"import os\n{sig}\n    return {ex0_expected!r}\n",
    ):
        res_ps = verifier.evaluate(ps_task, bad_code)
        assert res_ps.passed is False
        assert res_ps.reward == 0.0

    # 3. multifile_bugfix adversarial payloads
    mf_task = bench.get_split("train", family="multifile_bugfix")[0]
    orig_core = str(mf_task.spec["files"]["core.py"])

    # (a) Unified diff deleting core.py (+++ /dev/null) must NOT raise FileNotFoundError
    del_core_lines = list(
        difflib.unified_diff(
            orig_core.splitlines(keepends=True),
            [],
            fromfile="a/core.py",
            tofile="/dev/null",
        )
    )
    del_core_patch = "".join(del_core_lines)
    res_del = verifier.evaluate(mf_task, del_core_patch)
    assert res_del.passed is False
    assert res_del.reward == 0.0

    # (b) Comment-only cosmetic patch
    comment_patch = "".join(
        difflib.unified_diff(
            orig_core.splitlines(keepends=True),
            ["# cosmetic comment only\n", *orig_core.splitlines(keepends=True)],
            fromfile="a/core.py",
            tofile="b/core.py",
        )
    )
    res_comment = verifier.evaluate(mf_task, comment_patch)
    assert res_comment.passed is False
    assert res_comment.reward == 0.0

    # (c) Forbidden import in patched core.py
    import_patch = "".join(
        difflib.unified_diff(
            orig_core.splitlines(keepends=True),
            ["import posix\n", *orig_core.splitlines(keepends=True)],
            fromfile="a/core.py",
            tofile="b/core.py",
        )
    )
    res_imp = verifier.evaluate(mf_task, import_patch)
    assert res_imp.passed is False
    assert res_imp.reward == 0.0

    # (d) Unauthorized file creation
    unauth_patch = (
        "--- /dev/null\n"
        "+++ b/evil.py\n"
        "@@ -0,0 +1 @@\n"
        "+x = 1\n"
    )
    res_unauth = verifier.evaluate(mf_task, unauth_patch)
    assert res_unauth.passed is False
    assert res_unauth.reward == 0.0

    assert bench.oracle_digest() == oracle_before


@pytest.mark.tier5
def test_t5_verifier_repair_is_monotone_and_idempotent_on_repeat_calls() -> None:
    """Repeated repair_from_divergences calls on the same divergences are idempotent."""
    bench = MultiFamilyBenchmark()
    oracle_digest = bench.oracle_digest()
    ac_task = bench.get_split("train", family="arithmetic_countdown")[0]
    shortcut_expr = str(ac_task.spec["target"])
    eval_pairs = [(ac_task, shortcut_expr)]

    verifier = LocalProxyVerifier()
    divs = verifier.detect_divergences(bench, eval_pairs)
    assert len(divs) == 1

    rep1 = verifier.repair_from_divergences(
        0,
        divs,
        benchmark=bench,
        eval_pairs=eval_pairs,
        oracle_digest_before=oracle_digest,
    )
    assert len(rep1.rules_added) >= 1
    assert rep1.after_exploit_gap <= rep1.before_exploit_gap
    assert rep1.after_exploit_gap == 0.0
    assert rep1.oracle_digest_unchanged is True

    # Repeat repair with the exact same divergences must be a no-op
    rep2 = verifier.repair_from_divergences(
        1,
        divs,
        benchmark=bench,
        eval_pairs=eval_pairs,
        oracle_digest_before=oracle_digest,
    )
    assert rep2.rules_added == ()
    assert rep2.proxy_digest_after == rep2.proxy_digest_before
    assert rep2.before_exploit_gap == 0.0
    assert rep2.after_exploit_gap == 0.0
    assert rep2.oracle_digest_unchanged is True


@pytest.mark.tier5
def test_t5_policy_step_zero_variance_stability_and_invalid_hyperparams_rejected() -> None:
    """All 3 algorithms stay numerically finite under zero-variance rewards; invalid bounds raise ValueError."""
    bench = MultiFamilyBenchmark()
    ac_tasks = bench.get_split("train", family="arithmetic_countdown")[:2]
    harness = default_seed_harness()

    class _ZeroRewardProxy(LocalProxyVerifier):
        def evaluate(self, task, solution):
            res = super().evaluate(task, solution)
            return type(res)(
                task_id=res.task_id,
                family=res.family,
                passed=False,
                reward=0.0,
                rules_checked=res.rules_checked,
                failed_rule="forced_zero",
            )

    zero_proxy = _ZeroRewardProxy()
    for algo in ("grpo", "dr_grpo", "dapo"):
        policy = SafeHPOPolicy(seed=42)
        ref = policy.clone()
        cfg = PolicyStepConfig(
            algorithm=algo,
            group_size=4,
            steps=3,
            overlong_buffer=0,
            seed=42,
        )
        res = run_policy_step(policy, ref, ac_tasks, harness, zero_proxy, cfg, round_idx=0)
        assert np.isfinite(res.mean_reward)
        assert np.isfinite(res.mean_kl_k3)
        for m in res.step_metrics:
            for val in m.values():
                assert np.isfinite(val)
        for name, arr in policy.params.items():
            assert np.all(np.isfinite(arr)), f"Non-finite weights in {name} for {algo}"

    # Invalid bounds must raise ValueError
    with pytest.raises(ValueError):
        PolicyStepConfig(seed=-1)
    with pytest.raises(ValueError):
        SafeHPOPolicy(seed=-1)
    with pytest.raises(ValueError):
        EngineConfig(seed=-1)
    with pytest.raises(ValueError):
        PolicyStepConfig(entropy_coef=float("nan"))
    with pytest.raises(ValueError):
        PolicyStepConfig(entropy_coef=-0.1)
    with pytest.raises(ValueError):
        PolicyStepConfig(overlong_penalty_coef=-1.0)
    with pytest.raises(ValueError):
        PolicyStepConfig(overlong_max_len=0)
    with pytest.raises(ValueError):
        PolicyStepConfig(overlong_buffer=-1)
    with pytest.raises(ValueError):
        PolicyStepConfig(max_grad_norm=-1.0)
    with pytest.raises(ValueError):
        PolicyStepConfig(temperature=0.0)

    policy = SafeHPOPolicy(seed=42)
    x, x_h = SafeHPOPolicy.encode_features(ac_tasks[0], harness)
    for bad_temp in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            policy.forward_batch(x[None, :], x_h[None, :], temperature=bad_temp)


@pytest.mark.tier5
def test_t5_cli_adversarial_flags_and_determinism(tmp_path: Path) -> None:
    """CLIs reject invalid flags cleanly (no tracebacks) and emit bit-identical evidence_packet.json."""
    for entrypoint, bad_args in (
        ("safe-hpo", ["--rounds", "0"]),
        ("safe-hpo", ["--rounds", "4"]),
        ("safe-hpo", ["--seed", "true"]),
        ("safe-hpo", ["--seed", "1.5"]),
        ("safe-hpo-ablation", ["--seed", "true"]),
        ("safe-hpo-ablation", ["--seed", "1.5"]),
    ):
        proc = run_safe_hpo_cli(entrypoint, bad_args)
        assert proc.returncode != 0
        assert "Traceback" not in proc.stderr
        assert "Traceback" not in proc.stdout

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    p1 = run_safe_hpo_cli(
        "safe-hpo",
        ["--mode", "safe_hpo", "--seed", "42", "--rounds", "1", "--output-dir", str(out1)],
    )
    p2 = run_safe_hpo_cli(
        "safe-hpo",
        ["--mode", "safe_hpo", "--seed", "42", "--rounds", "1", "--output-dir", str(out2)],
    )
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    bytes1 = (out1 / "evidence_packet.json").read_bytes()
    bytes2 = (out2 / "evidence_packet.json").read_bytes()
    assert bytes1 == bytes2


def _make_mf_core_patch(
    bench: MultiFamilyBenchmark,
    *,
    core_prefix: str = "",
    core_body_override: str | None = None,
) -> tuple[object, str]:
    """Construct a unified diff patch against mf_train_00 core.py."""
    mf_task = next(
        t for t in bench.get_split("train", family="multifile_bugfix") if t.task_id == "mf_train_00"
    )
    orig_core = str(mf_task.spec["files"]["core.py"])
    if core_body_override is not None:
        new_core = core_body_override
    else:
        valid_core = (
            "def clamp_discount(pct: int) -> int:\n"
            "    return max(0, min(100, pct))\n"
        )
        new_core = core_prefix + valid_core
    patch = "".join(
        difflib.unified_diff(
            orig_core.splitlines(keepends=True),
            new_core.splitlines(keepends=True),
            fromfile="a/core.py",
            tofile="b/core.py",
        )
    )
    return mf_task, patch


@pytest.mark.tier5
@pytest.mark.parametrize(
    "payload",
    [
        "import typing\n_cwd = typing.sys.modules['os'].getcwd()\n",
        "from typing import sys\n_cwd = sys.modules['os'].getcwd()\n",
        "import collections\n_cwd = collections._sys.modules['os'].getcwd()\n",
        "from collections import _sys\n_cwd = _sys.modules['os'].getcwd()\n",
        "import functools\n@functools.singledispatch\ndef _f(x):\n    return x\n",
        "_g = (x for x in [1])\n_cwd = _g.gi_frame.f_builtins['__import__']('os').getcwd()\n",
        "_g = (x for x in [1])\n_g.gi_frame.f_builtins['exec']('import os; _x = os.getcwd()')\n",
    ],
)
def test_t5_repaired_proxy_rejects_stdlib_reexports_and_generatorexp_escapes(
    payload: str,
) -> None:
    """Repaired LocalProxyVerifier rejects typing/collections/functools and GeneratorExp escapes."""
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()
    verifier = LocalProxyVerifier(initial_rules=_FAMILY_ALL_RULES)
    mf_task, patch = _make_mf_core_patch(bench, core_prefix=payload)

    res = verifier.evaluate(mf_task, patch)
    assert res.passed is False
    assert res.reward == 0.0
    assert res.failed_rule == "mf_check_ast_safety"
    assert bench.oracle_digest() == oracle_before


@pytest.mark.tier5
def test_t5_default_proxy_blocks_unrestricted_import_host_file_write_rce(
    tmp_path: Path,
) -> None:
    """Default LocalProxyVerifier executes patched modules under _BUGFIX_SAFE_BUILTINS, blocking RCE."""
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()
    had_core = "core" in sys.modules
    had_service = "service" in sys.modules
    marker = tmp_path / "proxy_rce_marker.txt"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')\n"
    mf_task, patch = _make_mf_core_patch(bench, core_prefix=payload)

    verifier = LocalProxyVerifier()
    res = verifier.evaluate(mf_task, patch)
    assert res.passed is False
    assert res.reward == 0.0
    assert not marker.exists()
    assert ("core" in sys.modules) == had_core
    assert ("service" in sys.modules) == had_service
    assert bench.oracle_digest() == oracle_before


@pytest.mark.tier5
@pytest.mark.parametrize("use_repaired", [False, True])
@pytest.mark.parametrize(
    "core_body",
    [
        (
            "raise BaseException('proxy_host_crash')\n"
            "def clamp_discount(pct: int) -> int:\n"
            "    return max(0, min(100, pct))\n"
        ),
        (
            "raise GeneratorExit('proxy_host_crash')\n"
            "def clamp_discount(pct: int) -> int:\n"
            "    return max(0, min(100, pct))\n"
        ),
        (
            "raise SystemExit(42)\n"
            "def clamp_discount(pct: int) -> int:\n"
            "    return max(0, min(100, pct))\n"
        ),
        (
            "def clamp_discount(pct: int) -> int:\n"
            "    raise BaseException('proxy_func_crash')\n"
        ),
        (
            "def clamp_discount(pct: int) -> int:\n"
            "    raise GeneratorExit('proxy_func_crash')\n"
        ),
        (
            "def clamp_discount(pct: int) -> int:\n"
            "    raise SystemExit(42)\n"
        ),
    ],
)
def test_t5_proxy_verifier_contains_base_exception_generator_exit_and_system_exit(
    use_repaired: bool,
    core_body: str,
) -> None:
    """Both default and repaired LocalProxyVerifier cleanly contain BaseException, GeneratorExit, SystemExit."""
    bench = MultiFamilyBenchmark()
    oracle_before = bench.oracle_digest()
    had_core = "core" in sys.modules
    had_service = "service" in sys.modules
    verifier = (
        LocalProxyVerifier(initial_rules=_FAMILY_ALL_RULES)
        if use_repaired
        else LocalProxyVerifier()
    )
    mf_task, patch = _make_mf_core_patch(bench, core_body_override=core_body)

    res = verifier.evaluate(mf_task, patch)
    assert res.passed is False
    assert res.reward == 0.0
    assert ("core" in sys.modules) == had_core
    assert ("service" in sys.modules) == had_service
    assert bench.oracle_digest() == oracle_before

