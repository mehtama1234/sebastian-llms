"""Tier 4 E2E realistic workloads & CLI subprocess demos for Project 1 (F1–F7).

Executes the runnable CLI demos for ``arch_adv_2026.mla``,
``arch_adv_2026.dsa_indexer``, and ``arch_adv_2026.moe_and_hybrid`` as real
subprocesses, and runs an end-to-end Qwen3-from-scratch generation workload.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier4


@pytest.mark.parametrize(
    "module_name,expected_keywords",
    [
        ("arch_adv_2026.mla", ("mla", "kv")),
        ("arch_adv_2026.dsa_indexer", ("kl", "recall")),
        ("arch_adv_2026.moe_and_hybrid", ("moe", "delta")),
    ],
)
def test_p1_cli_demos_execute_cleanly(
    module_name: str,
    expected_keywords: tuple[str, ...],
    tmp_path: Path,
) -> None:
    """Each P1 architecture micro-lab module runs as a standalone CLI demo."""
    proc = e2e.run_python_cli(module_name, cwd=tmp_path, timeout=90)
    assert proc.returncode == 0, (
        f"CLI `python -m {module_name}` failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert len(proc.stdout.strip()) > 0, f"CLI `python -m {module_name}` produced empty stdout"
    assert any(kw in combined for kw in expected_keywords), (
        f"Expected one of {expected_keywords} in output of {module_name}:\n{proc.stdout[:500]}"
    )


def test_p1_qwen3_end_to_end_generation_workload() -> None:
    """End-to-end Qwen3 tiny config prefill + multi-token KV-cached decode workload."""
    torch = e2e.require_torch()
    cfg_mod = e2e.import_target("qwen3_parity.scratch.config")
    model_mod = e2e.import_target("qwen3_parity.scratch.model")

    torch.manual_seed(2026)
    cfg = cfg_mod.build_tiny_test_config()
    model = model_mod.Qwen3ScratchModel(cfg)
    model.eval()

    generate_fn = e2e.resolve_attr(
        model, ("generate",), description="Qwen3ScratchModel.generate()"
    )
    prompt = torch.tensor([[1, 10, 20, 30, 40]], dtype=torch.long)
    with torch.no_grad():
        seq = e2e.call_with_accepted_kwargs(
            generate_fn,
            prompt,
            max_new_tokens=16,
            temperature=0.0,
            do_sample=False,
            eos_token_id=None,
        )
    assert seq.shape == (1, prompt.shape[1] + 16)
    assert torch.equal(seq[:, : prompt.shape[1]], prompt)
