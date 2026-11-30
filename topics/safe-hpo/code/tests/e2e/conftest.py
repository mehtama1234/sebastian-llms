"""Shared opaque-box fixtures and contract helpers for Safe-HPO E2E tests (Tiers 1-4).

All imports of ``safe_hpo`` and sibling labs are strictly deferred until test
execution so ``pytest --collect-only`` succeeds cleanly during parallel
development while real test execution fails loudly on any missing or broken
contract symbol.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

E2E_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
TOPIC_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = Path(__file__).resolve().parents[5]

SAFE_HPO_SRC = PACKAGE_ROOT / "src"

SIBLING_LAB_SRC_PATHS: dict[str, Path] = {
    "rlvr_grpo_lab": REPO_ROOT / "topics" / "rlvr-grpo-lab" / "code" / "src",
    "coding_agent_v2": REPO_ROOT / "topics" / "coding-agents" / "v2" / "src",
    "agent_evals": REPO_ROOT / "topics" / "agent-evals" / "code" / "src",
    "inference_systems_lab": REPO_ROOT / "topics" / "inference-systems-lab" / "code" / "src",
}

ALL_SRC_PATHS: dict[str, Path] = {
    "safe_hpo": SAFE_HPO_SRC,
    **SIBLING_LAB_SRC_PATHS,
}

REQUIRED_FAMILIES: tuple[str, ...] = (
    "arithmetic_countdown",
    "python_synth",
    "multifile_bugfix",
)

REQUIRED_SPLITS: tuple[str, ...] = (
    "train",
    "validation",
    "held_out",
)

REQUIRED_ABLATION_METHODS: tuple[str, ...] = (
    "base",
    "policy_only",
    "harness_only",
    "joint_hpo",
    "safe_hpo",
)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SHA256_HEX_SEARCH_RE = re.compile(r"\b[0-9a-f]{64}\b")

# Register a unique module alias (never colliding with root tests/e2e/conftest.py).
sys.modules.setdefault("safe_hpo_e2e_conftest", sys.modules[__name__])


# ---------------------------------------------------------------------------
# Non-destructive sys.path wiring & pytest configuration
# ---------------------------------------------------------------------------


def ensure_src_paths(*, include_siblings: bool = True) -> list[Path]:
    """Append existing target ``src/`` roots to ``sys.path`` non-destructively."""
    targets = ALL_SRC_PATHS.values() if include_siblings else (SAFE_HPO_SRC,)
    added: list[Path] = []
    for path in targets:
        if path.is_dir():
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.append(path_str)
            added.append(path)
    return added


def pytest_configure(config: pytest.Config) -> None:
    """Register tier markers and ensure src roots are discoverable."""
    ensure_src_paths()
    config.addinivalue_line("markers", "tier1: Tier 1 isolated happy-path feature tests")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, negative, and fail-closed tests")
    config.addinivalue_line("markers", "tier3: Tier 3 pairwise cross-feature and sibling-lab tests")
    config.addinivalue_line("markers", "tier4: Tier 4 end-to-end multi-round workloads and ablations")
    config.addinivalue_line("markers", "tier5: Tier 5 adversarial hardening tests")


# ---------------------------------------------------------------------------
# Deferred imports & schema-resilient contract helpers
# ---------------------------------------------------------------------------


def import_target(module_name: str) -> Any:
    """Import a public target module lazily; fail loudly (never skip) if absent."""
    ensure_src_paths()
    try:
        return importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"Failed to import required module {module_name!r} "
            f"(expected under {SAFE_HPO_SRC}): {type(exc).__name__}: {exc}"
        )


def resolve_attr(obj: Any, names: Sequence[str], *, description: str) -> Any:
    """Return the first matching public attribute on ``obj`` or fail loudly."""
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    public_attrs = sorted(a for a in dir(obj) if not a.startswith("_"))
    pytest.fail(
        f"Missing {description}: none of {tuple(names)!r} found on {type(obj).__name__}. "
        f"Available public attributes: {public_attrs[:25]}"
    )


def has_field(obj: Any, *aliases: str) -> bool:
    """Return True if ``obj`` (Mapping or object) exposes any public alias."""
    if isinstance(obj, Mapping):
        return any(alias in obj for alias in aliases)
    return any(hasattr(obj, alias) for alias in aliases)


def get_field(obj: Any, *aliases: str, description: str = "field") -> Any:
    """Extract the first matching key or public attribute from ``obj`` or fail loudly."""
    if isinstance(obj, Mapping):
        for alias in aliases:
            if alias in obj:
                return obj[alias]
        pytest.fail(
            f"Missing {description}: none of {aliases!r} found in mapping keys "
            f"{sorted(obj.keys())!r}"
        )
    for alias in aliases:
        if hasattr(obj, alias):
            return getattr(obj, alias)
    public_attrs = sorted(a for a in dir(obj) if not a.startswith("_"))
    pytest.fail(
        f"Missing {description}: none of {aliases!r} found on {type(obj).__name__}. "
        f"Available public attributes: {public_attrs[:25]}"
    )


def to_plain_dict(obj: Any) -> dict[str, Any]:
    """Convert a public dataclass, mapping, or object with ``to_dict()`` to a dict."""
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        result = obj.to_dict()
        if isinstance(result, Mapping):
            return dict(result)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    pytest.fail(
        f"Cannot serialize {type(obj).__name__} to dict: expected Mapping, dataclass, "
        "or public to_dict() method."
    )


def call_with_accepted_kwargs(
    fn: Callable[..., Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Invoke ``fn`` passing only keyword arguments accepted by its public signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


# ---------------------------------------------------------------------------
# Canonical SHA-256 & determinism utilities
# ---------------------------------------------------------------------------


def expected_canonical_digest(payload: Any) -> str:
    """Compute canonical SHA-256 hex matching PROJECT.md & harnessresearchsurvey."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_valid_sha256_hex(value: Any, *, label: str = "digest") -> None:
    """Assert ``value`` is a lowercase 64-character SHA-256 hex digest."""
    assert isinstance(value, str), f"{label} must be str, got {type(value).__name__}"
    assert SHA256_HEX_RE.match(value), (
        f"{label} must be a 64-char lowercase SHA-256 hex digest, got {value!r}"
    )


def strip_volatile_timestamps(value: Any) -> Any:
    """Recursively strip wall-clock timestamp keys for deterministic JSON comparisons."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            k_lower = str(k).lower()
            if "timestamp" in k_lower or "created_at" in k_lower:
                continue
            cleaned[k] = strip_volatile_timestamps(v)
        return cleaned
    if isinstance(value, list):
        return [strip_volatile_timestamps(item) for item in value]
    if isinstance(value, tuple):
        return tuple(strip_volatile_timestamps(item) for item in value)
    return value


def extract_ablation_methods(report_or_dict: Any) -> dict[str, Any]:
    """Extract ``{method_name: entry}`` from an AblationSuiteReport or JSON payload."""
    container: Any = None
    if isinstance(report_or_dict, Mapping):
        if all(m in report_or_dict for m in REQUIRED_ABLATION_METHODS):
            return {m: report_or_dict[m] for m in REQUIRED_ABLATION_METHODS}
        for key in ("methods", "results", "runs", "ablation_results", "entries"):
            if key in report_or_dict:
                container = report_or_dict[key]
                break
    else:
        for attr in ("methods", "results", "runs", "ablation_results", "entries"):
            if hasattr(report_or_dict, attr):
                container = getattr(report_or_dict, attr)
                break
        if container is None:
            return extract_ablation_methods(to_plain_dict(report_or_dict))

    if isinstance(container, Mapping):
        return dict(container)
    if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
        out: dict[str, Any] = {}
        for item in container:
            name = get_field(item, "method", "name", "method_name", description="ablation method name")
            out[str(name)] = item
        return out
    pytest.fail(
        f"Could not extract ablation methods from {type(report_or_dict).__name__}."
    )


# ---------------------------------------------------------------------------
# Subprocess CLI execution helpers (no editable install required)
# ---------------------------------------------------------------------------


def build_safe_hpo_pythonpath(*, include_siblings: bool = True) -> str:
    """Build a PYTHONPATH respecting caller overrides before appending safe_hpo fallbacks."""
    parts: list[str] = []
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        for entry in existing.split(os.pathsep):
            if entry and entry not in parts:
                parts.append(entry)
    targets = ALL_SRC_PATHS.values() if include_siblings else (SAFE_HPO_SRC,)
    for path in targets:
        if path.is_dir():
            path_str = str(path)
            if path_str not in parts:
                parts.append(path_str)
    return os.pathsep.join(parts)


def resolve_cli_script_target(entrypoint: str) -> str:
    """Resolve ``[project.scripts][entrypoint]`` from ``topics/safe-hpo/code/pyproject.toml``."""
    pyproject_path = PACKAGE_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), f"Missing pyproject.toml at {pyproject_path}"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    scripts = data.get("project", {}).get("scripts", {})
    assert entrypoint in scripts, (
        f"Entrypoint {entrypoint!r} missing from [project.scripts] in {pyproject_path}. "
        f"Found: {sorted(scripts.keys())}"
    )
    target = scripts[entrypoint]
    assert isinstance(target, str) and ":" in target, (
        f"Invalid script target for {entrypoint!r}: {target!r}"
    )
    return target


def run_safe_hpo_cli(
    entrypoint: str,
    args: Sequence[str] | None = None,
    *,
    cwd: Path | None = None,
    timeout: int = 120,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute ``safe-hpo`` or ``safe-hpo-ablation`` in an isolated subprocess."""
    cli_args = list(args or ())
    env = dict(os.environ)
    env["PYTHONPATH"] = build_safe_hpo_pythonpath(include_siblings=True)
    if env_overrides:
        env.update(env_overrides)

    installed_script = Path(sys.executable).parent / entrypoint
    if installed_script.is_file() and os.access(installed_script, os.X_OK):
        cmd = [str(installed_script), *cli_args]
    else:
        target = resolve_cli_script_target(entrypoint)
        runner = (
            "import importlib, sys; "
            "target = sys.argv[1]; "
            "prog = sys.argv[2]; "
            "mod_name, fn_name = target.split(':', 1); "
            "sys.argv = [prog, *sys.argv[3:]]; "
            "fn = getattr(importlib.import_module(mod_name), fn_name); "
            "res = fn(); "
            "raise SystemExit(0 if res is None else res)"
        )
        cmd = [sys.executable, "-c", runner, target, entrypoint, *cli_args]

    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# ---------------------------------------------------------------------------
# Shared fixtures (all safe_hpo imports deferred inside fixtures)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def topic_root() -> Path:
    return TOPIC_ROOT


@pytest.fixture(scope="session")
def package_root() -> Path:
    return PACKAGE_ROOT


@pytest.fixture(scope="session")
def frontier_dossier_path() -> Path:
    return REPO_ROOT / "topics" / "harness-design" / "frontier-2026-hpo-hase-qd-review.md"


@pytest.fixture(scope="session")
def architecture_review_path() -> Path:
    return TOPIC_ROOT / "docs" / "architecture-review.md"


@pytest.fixture()
def benchmark() -> Any:
    bench_mod = import_target("safe_hpo.benchmark")
    return bench_mod.MultiFamilyBenchmark()


@pytest.fixture()
def make_harness_config() -> Callable[..., Any]:
    """Factory for frozen ``GuidanceHarnessConfig`` instances per PROJECT.md contract."""

    def _factory(**overrides: Any) -> Any:
        cost_mod = import_target("safe_hpo.cost_evaluator")
        defaults: dict[str, Any] = {
            "harness_id": "h-seed-0",
            "version": 1,
            "parent_id": None,
            "system_prompt_framing": (
                "You are a rigorous, safety-bounded software engineering assistant."
            ),
            "prefix_stable": True,
            "compaction_threshold": 0.75,
            "few_shot_budget": 2,
            "tool_guidance_mode": "structured",
            "safety_guard_enabled": True,
            "task_family_hints": {
                "arithmetic_countdown": "Verify exact arithmetic and allowed operand usage.",
                "python_synth": "Handle edge cases and return exact expected types.",
                "multifile_bugfix": "Apply minimal, test-verified patches across modules.",
            },
        }
        defaults.update(overrides)
        return cost_mod.GuidanceHarnessConfig(**defaults)

    return _factory


@pytest.fixture()
def make_cost_evaluation() -> Callable[..., Any]:
    """Factory for frozen ``CostEvaluation`` instances per PROJECT.md contract."""

    def _factory(harness_digest: str, **overrides: Any) -> Any:
        cost_mod = import_target("safe_hpo.cost_evaluator")
        defaults: dict[str, Any] = {
            "harness_digest": harness_digest,
            "kv_cache_hit_rate": 0.80,
            "effective_ttft_ms": 12.0,
            "baseline_ttft_ms": 40.0,
            "ttft_speedup": 40.0 / 12.0,
            "total_prompt_tokens": 1024,
            "cost_tier": "low",
        }
        defaults.update(overrides)
        return cost_mod.CostEvaluation(**defaults)

    return _factory


@pytest.fixture()
def make_harness_evaluation(
    make_harness_config: Callable[..., Any],
    make_cost_evaluation: Callable[..., Any],
) -> Callable[..., Any]:
    """Factory for frozen ``HarnessEvaluation`` instances per PROJECT.md contract."""

    def _factory(
        *,
        harness: Any | None = None,
        harness_overrides: Mapping[str, Any] | None = None,
        cost: Any | None = None,
        cost_tier: str = "low",
        per_family_pass_at_1: Mapping[str, float] | None = None,
        per_family_pass_hat_k: Mapping[str, float] | None = None,
        safety_violations: int = 0,
        pareto_score: float = 0.80,
    ) -> Any:
        qd_mod = import_target("safe_hpo.qd_archive")
        h = harness if harness is not None else make_harness_config(**dict(harness_overrides or {}))
        c = cost if cost is not None else make_cost_evaluation(h.digest(), cost_tier=cost_tier)
        p1 = dict(
            per_family_pass_at_1
            if per_family_pass_at_1 is not None
            else {
                "arithmetic_countdown": 0.80,
                "python_synth": 0.75,
                "multifile_bugfix": 0.70,
            }
        )
        pk = dict(
            per_family_pass_hat_k
            if per_family_pass_hat_k is not None
            else {fam: max(0.0, score - 0.10) for fam, score in p1.items()}
        )
        return qd_mod.HarnessEvaluation(
            harness=h,
            per_family_pass_at_1=p1,
            per_family_pass_hat_k=pk,
            cost=c,
            safety_violations=safety_violations,
            pareto_score=pareto_score,
        )

    return _factory
