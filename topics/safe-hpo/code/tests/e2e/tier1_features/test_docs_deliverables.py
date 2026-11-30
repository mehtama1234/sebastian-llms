"""Tier 1 Feature Tests (F1, F2, F13): Frontier Delta Dossier & Principal Architecture Review."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier1


def test_f1_frontier_dossier_synthesizes_required_2026_arxiv_papers(
    frontier_dossier_path: Path,
) -> None:
    assert frontier_dossier_path.is_file(), f"Missing Frontier Dossier: {frontier_dossier_path}"
    text = frontier_dossier_path.read_text(encoding="utf-8")
    assert len(text) >= 4000, f"Frontier Dossier too short ({len(text)} chars)"
    lower = text.lower()

    required_tokens = (
        "2610.22791",
        "self-hpo",
        "2607.03935",
        "hase",
        "2611.03219",
        "2607.13683",
        "2609.38372",
        "2611.22299",
        "2608.03392",
    )
    for token in required_tokens:
        assert token in lower, f"Frontier Dossier missing required 2026 reference token: {token!r}"


def test_f1_frontier_dossier_integrates_surveyed_repos_and_sebastian_labs(
    frontier_dossier_path: Path,
) -> None:
    assert frontier_dossier_path.is_file()
    lower = frontier_dossier_path.read_text(encoding="utf-8").lower()

    for repo_token in ("openhands", "opencode", "aider", "deepseek"):
        assert repo_token in lower, f"Frontier Dossier missing surveyed repo: {repo_token!r}"
    assert "nemo" in lower or "nat" in lower, "Frontier Dossier must reference NVIDIA NAT / NeMo"

    lab_pairs = (
        ("rlvr_grpo_lab", "rlvr-grpo-lab"),
        ("coding_agent_v2", "coding-agents"),
        ("agent_evals", "agent-evals"),
        ("inference_systems_lab", "inference-systems-lab"),
    )
    for slug_a, slug_b in lab_pairs:
        assert slug_a in lower or slug_b in lower, (
            f"Frontier Dossier missing sibling lab reference: {slug_a!r} / {slug_b!r}"
        )


def test_f2_frontier_dossier_contains_invariant_and_threat_model_matrix(
    frontier_dossier_path: Path,
) -> None:
    assert frontier_dossier_path.is_file()
    text = frontier_dossier_path.read_text(encoding="utf-8")
    lower = text.lower()

    assert re.search(r"^\|\s*:?-{2,}", text, re.MULTILINE), (
        "Frontier Dossier must include a Markdown table for the Invariant & Threat Model Matrix"
    )
    table_rows = [line for line in text.splitlines() if line.strip().startswith("|")]
    assert len(table_rows) >= 7, "Invariant & Threat Model Matrix must contain at least 5 data rows"

    assert "reward hacking" in lower
    assert "held-out" in lower or "held_out" in lower
    assert "catastrophic forgetting" in lower
    assert "prefix" in lower and "cache" in lower
    assert "unsafe" in lower


def test_f13_architecture_review_documents_required_adrs(
    architecture_review_path: Path,
) -> None:
    assert architecture_review_path.is_file(), (
        f"Missing Architecture Review: {architecture_review_path}"
    )
    text = architecture_review_path.read_text(encoding="utf-8")
    assert len(text) >= 4000, f"Architecture Review too short ({len(text)} chars)"
    lower = text.lower()

    assert len(re.findall(r"\badr\b", lower)) >= 4, "Architecture Review must document >= 4 ADRs"
    assert "h-step" in lower and "e-step" in lower and "p-step" in lower
    assert ("quality-diversity" in lower or "qd" in lower) and "greedy" in lower
    assert "prefix" in lower
    assert "sha-256" in lower and "evidence packet" in lower


def test_f13_architecture_review_covers_threat_model_and_failure_modes(
    architecture_review_path: Path,
) -> None:
    assert architecture_review_path.is_file()
    lower = architecture_review_path.read_text(encoding="utf-8").lower()

    assert "oscillation" in lower
    assert "goodhart" in lower
    assert "forgetting" in lower
    assert "side channel" in lower or "side-channel" in lower or "timing" in lower
    assert "sandbox escape" in lower
    assert ("kill switch" in lower or "kill-switch" in lower or "killswitch" in lower)
    assert "rollback" in lower


def test_f13_architecture_review_includes_production_scaling_blueprint_and_roofline(
    architecture_review_path: Path,
) -> None:
    assert architecture_review_path.is_file()
    text = architecture_review_path.read_text(encoding="utf-8")
    lower = text.lower()

    assert "qwen3" in lower and "8b" in lower and "35b" in lower
    assert "vllm" in lower and "sglang" in lower
    assert "disaggregated" in lower
    assert "firecracker" in lower and "gvisor" in lower
    assert "roofline" in lower and "ttft" in lower
    assert ("tb/s" in lower or "gb/s" in lower or "hbm" in lower) and "gb" in lower
