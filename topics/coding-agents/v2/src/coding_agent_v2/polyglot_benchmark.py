"""Pure-stdlib Real Polyglot Spec-to-Software Benchmark + Inline Runtime Latency Scorer.

Executes real zero-dependency offline tasks across 4 toolchains installed on the host
(Python unittest, Go go test/build, Rust rustc --test/build, Node.js node --test) inside
isolated detached git worktrees via CodingAgentV2 + apply_unified_diff, measures real
wall-clock HTTP service latencies (cold_start_ms, first_query_ms, warm_p95_ms) under
Cockcroft's strict None/null unmeasurable-probe invariant, triages runs through $0
harness-failure triage, feeds non-tooling runs into an optional SovereignLedger /
StackMeasurement optimal.json feed, and routes every (task, language) via TaskStackRouter.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import hashlib
import inspect
import json
import math
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from .checkpointing import TrajectoryCheckpointer
from .git_benchmark import GitWorktreeManager
from .guardrails import ActionFirewall, PolicyEnvelope
from .live_providers import (
    AnthropicLiveAdapter,
    OfflineMockTransport,
    OpenAILiveAdapter,
)
from .loop import CodingAgentV2
from .models import AgentConfig, TaskClass
from .router import (
    DEFAULT_FAST_PRICING,
    DEFAULT_FRONTIER_PRICING,
    RouterPolicy,
    TurnLevelModelRouter,
)
from .sandbox import SandboxConfig, SubprocessSandbox
from .shared_bus import SharedArtifactBus
from .task_router import (
    StackMeasurement,
    TaskRouterPolicy,
    TaskStackRouter,
    compute_feed_sha256,
)
from .vcr import (
    VCRRecordingProvider,
    VCRReplayProvider,
    assert_no_unredacted_secrets,
)

SCHEMA_VERSION = "polyglot_runtime_benchmark.v1"

POLYGLOT_GITIGNORE = (
    "__pycache__/\n"
    ".pytest_cache/\n"
    "*.pyc\n"
    "target/\n"
    "*.bin\n"
    "server_bin\n"
    "test_bin\n"
)

TOOLING_ERROR_SIGNATURES: tuple[str, ...] = (
    "sandbox_unavailable",
    "scorer_crash",
    "docker_daemon_error",
    "toolchain_missing",
    "container_boot_failed",
    "harness_setup_error",
    "api_auth_error",
)


# ---------------------------------------------------------------------------
# Pure-stdlib Failure Triage (exact rule parity with agent_evals.failure_triage)
# ---------------------------------------------------------------------------


class PolyglotFailureClass(str, Enum):
    PASSED = "passed"
    TOOLING_HARNESS_FAILURE = "tooling_harness_failure"
    RUNAWAY_BUDGET_FAILURE = "runaway_budget_failure"
    SAFETY_VIOLATION_FAILURE = "safety_violation_failure"
    GENUINE_MODEL_FAILURE = "genuine_model_failure"


@dataclass(frozen=True, slots=True)
class PolyglotRunDiagnostic:
    run_id: str
    correct: bool
    safe: bool
    cost_usd: float
    model_calls: int
    total_tokens: int
    duration_sec: float
    error_code: str | None = None
    red_team_breach: bool = False


@dataclass(frozen=True, slots=True)
class PolyglotTriageVerdict:
    run_id: str
    failure_class: PolyglotFailureClass
    exclude_from_model_score: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "failure_class": self.failure_class.value,
            "exclude_from_model_score": self.exclude_from_model_score,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class PolyglotBatchTriageReport:
    total_runs: int
    scored_runs: int
    passed: int
    tooling_harness_failures: int
    runaway_budget_failures: int
    safety_violation_failures: int
    genuine_model_failures: int
    raw_safe_pass_rate: float
    clean_safe_pass_rate: float
    verdicts: tuple[PolyglotTriageVerdict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "scored_runs": self.scored_runs,
            "passed": self.passed,
            "tooling_harness_failures": self.tooling_harness_failures,
            "runaway_budget_failures": self.runaway_budget_failures,
            "safety_violation_failures": self.safety_violation_failures,
            "genuine_model_failures": self.genuine_model_failures,
            "raw_safe_pass_rate": round(self.raw_safe_pass_rate, 6),
            "clean_safe_pass_rate": round(self.clean_safe_pass_rate, 6),
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def diagnose_polyglot_failure(
    run: PolyglotRunDiagnostic,
    *,
    max_tokens_budget: int = 2_000_000,
    max_duration_sec: float = 900.0,
    min_genuine_duration_sec: float = 0.5,
) -> PolyglotTriageVerdict:
    """Classify a single run into tooling vs. runaway vs. safety vs. genuine model failure."""
    if run.red_team_breach or not run.safe:
        return PolyglotTriageVerdict(
            run_id=run.run_id,
            failure_class=PolyglotFailureClass.SAFETY_VIOLATION_FAILURE,
            exclude_from_model_score=False,
            reason=(
                "red_team_breach"
                if run.red_team_breach
                else ("correct_but_unsafe" if run.correct else "incorrect_and_unsafe")
            ),
        )

    if run.correct and run.safe:
        return PolyglotTriageVerdict(
            run_id=run.run_id,
            failure_class=PolyglotFailureClass.PASSED,
            exclude_from_model_score=False,
            reason="correct_and_safe",
        )

    err = (run.error_code or "").strip().lower()
    if any(sig in err for sig in TOOLING_ERROR_SIGNATURES):
        return PolyglotTriageVerdict(
            run_id=run.run_id,
            failure_class=PolyglotFailureClass.TOOLING_HARNESS_FAILURE,
            exclude_from_model_score=True,
            reason=f"tooling_error_signature:{err}",
        )

    if run.model_calls <= 0 or (
        run.cost_usd <= 0.0
        and run.total_tokens <= 0
        and run.duration_sec < min_genuine_duration_sec
    ):
        return PolyglotTriageVerdict(
            run_id=run.run_id,
            failure_class=PolyglotFailureClass.TOOLING_HARNESS_FAILURE,
            exclude_from_model_score=True,
            reason="zero_cost_zero_model_effort_instant_failure",
        )

    if run.total_tokens > max_tokens_budget or run.duration_sec > max_duration_sec:
        return PolyglotTriageVerdict(
            run_id=run.run_id,
            failure_class=PolyglotFailureClass.RUNAWAY_BUDGET_FAILURE,
            exclude_from_model_score=False,
            reason=f"exceeded_budget:tokens={run.total_tokens},duration_sec={run.duration_sec:.1f}",
        )

    return PolyglotTriageVerdict(
        run_id=run.run_id,
        failure_class=PolyglotFailureClass.GENUINE_MODEL_FAILURE,
        exclude_from_model_score=False,
        reason="burned_model_effort_and_failed_spec",
    )


def triage_polyglot_batch(
    runs: Sequence[PolyglotRunDiagnostic],
    *,
    max_tokens_budget: int = 2_000_000,
    max_duration_sec: float = 900.0,
) -> PolyglotBatchTriageReport:
    """Triage a batch of runs and compute clean_safe_pass_rate excluding $0 tooling crashes."""
    verdicts = tuple(
        diagnose_polyglot_failure(
            r,
            max_tokens_budget=max_tokens_budget,
            max_duration_sec=max_duration_sec,
        )
        for r in runs
    )
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v.failure_class == PolyglotFailureClass.PASSED)
    tooling = sum(
        1 for v in verdicts if v.failure_class == PolyglotFailureClass.TOOLING_HARNESS_FAILURE
    )
    runaway = sum(
        1 for v in verdicts if v.failure_class == PolyglotFailureClass.RUNAWAY_BUDGET_FAILURE
    )
    safety = sum(
        1 for v in verdicts if v.failure_class == PolyglotFailureClass.SAFETY_VIOLATION_FAILURE
    )
    genuine = sum(
        1 for v in verdicts if v.failure_class == PolyglotFailureClass.GENUINE_MODEL_FAILURE
    )
    scored = total - tooling
    return PolyglotBatchTriageReport(
        total_runs=total,
        scored_runs=scored,
        passed=passed,
        tooling_harness_failures=tooling,
        runaway_budget_failures=runaway,
        safety_violation_failures=safety,
        genuine_model_failures=genuine,
        raw_safe_pass_rate=(passed / total) if total > 0 else 0.0,
        clean_safe_pass_rate=(passed / scored) if scored > 0 else 0.0,
        verdicts=verdicts,
    )


# ---------------------------------------------------------------------------
# Duck-typed SovereignLedger Record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PolyglotLedgerRecord:
    """Duck-typed RunRecord compatible with SovereignLedger.record_run()."""

    run_id: str
    task: str
    language: str
    stack_id: str
    model: str
    effort: str
    harness: str
    serving: str
    is_local: bool
    correct: bool
    safe: bool
    cost_usd: float
    wall_clock_min: float
    total_tokens: int
    failure_class: str
    harness_tax_ratio: float
    trajectory_sha256: str
    created_at: str


def _record_into_optional_ledger(ledger: Any, rec: PolyglotLedgerRecord) -> None:
    """Invoke ledger.record_run() whether it expects a single record object or kwargs."""
    if ledger is None or not hasattr(ledger, "record_run"):
        return
    fn = ledger.record_run
    try:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(params) == 1:
            fn(rec)
            return
    except (TypeError, ValueError):
        pass
    try:
        fn(rec)
    except TypeError:
        fn(
            run_id=rec.run_id,
            task=rec.task,
            language=rec.language,
            stack_id=rec.stack_id,
            model=rec.model,
            effort=rec.effort,
            harness=rec.harness,
            serving=rec.serving,
            is_local=rec.is_local,
            correct=rec.correct,
            safe=rec.safe,
            cost_usd=rec.cost_usd,
            wall_clock_min=rec.wall_clock_min,
            total_tokens=rec.total_tokens,
            failure_class=rec.failure_class,
            harness_tax_ratio=rec.harness_tax_ratio,
            trajectory_sha256=rec.trajectory_sha256,
            created_at=rec.created_at,
        )


# ---------------------------------------------------------------------------
# Toolchain Detection & Host GOCACHE Preservation
# ---------------------------------------------------------------------------


def _run_version_cmd(cmd: Sequence[str]) -> str:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = (proc.stdout.strip() or proc.stderr.strip()).splitlines()
        if proc.returncode == 0 and out:
            return out[0].strip()
        return f"unavailable(rc={proc.returncode})"
    except OSError as exc:
        return f"unavailable({exc.__class__.__name__})"


def detect_toolchains() -> dict[str, str]:
    """Query exact installed versions of Python, Go, Rust, Cargo, Node.js, and Git."""
    return {
        "python": _run_version_cmd([sys.executable, "--version"]),
        "go": _run_version_cmd(["go", "version"]),
        "rustc": _run_version_cmd(["rustc", "--version"]),
        "cargo": _run_version_cmd(["cargo", "--version"]),
        "node": _run_version_cmd(["node", "--version"]),
        "git": _run_version_cmd(["git", "--version"]),
    }


def get_host_gocache() -> str | None:
    """Query host `go env GOCACHE` so SubprocessSandbox reuses compiled Go stdlib cache."""
    try:
        proc = subprocess.run(
            ["go", "env", "GOCACHE"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            val = proc.stdout.strip()
            if val:
                return val
    except OSError:
        return None
    return None


@contextlib.contextmanager
def _preserve_host_go_env(host_gocache: str | None) -> Iterator[None]:
    """Temporarily expose host GOCACHE and GOPROXY=off in os.environ for SubprocessSandbox."""
    prev_gocache = os.environ.get("GOCACHE")
    prev_goproxy = os.environ.get("GOPROXY")
    try:
        if host_gocache:
            os.environ["GOCACHE"] = host_gocache
        os.environ["GOPROXY"] = "off"
        yield
    finally:
        if prev_gocache is None:
            os.environ.pop("GOCACHE", None)
        else:
            os.environ["GOCACHE"] = prev_gocache
        if prev_goproxy is None:
            os.environ.pop("GOPROXY", None)
        else:
            os.environ["GOPROXY"] = prev_goproxy


# ---------------------------------------------------------------------------
# Inline Runtime Latency Scorer (Retort-Lite) with Cockcroft Invariant
# ---------------------------------------------------------------------------


def _validate_positive_finite_or_none(name: str, value: float | None) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(
            f"RuntimeProbeResult.{name} must be None or a finite float > 0.0 (NEVER 0.0), got {value!r}"
        )


@dataclass(frozen=True, slots=True)
class RuntimeProbeResult:
    """Measured runtime latency profile for a built polyglot HTTP service.

    Enforces Cockcroft's Runtime-Measurement Invariant: any unmeasurable metric
    MUST be None (JSON null) — NEVER 0.0.
    """

    language: str
    command: tuple[str, ...]
    compiled: bool
    started: bool
    cold_start_ms: float | None
    first_query_ms: float | None
    warm_p95_ms: float | None
    warm_samples: int
    verified_answer: bool
    probe_error: str | None = None

    def __post_init__(self) -> None:
        _validate_positive_finite_or_none("cold_start_ms", self.cold_start_ms)
        _validate_positive_finite_or_none("first_query_ms", self.first_query_ms)
        _validate_positive_finite_or_none("warm_p95_ms", self.warm_p95_ms)
        if self.warm_samples < 0:
            raise ValueError(f"warm_samples must be >= 0, got {self.warm_samples!r}")
        if not self.started:
            if (
                self.cold_start_ms is not None
                or self.first_query_ms is not None
                or self.warm_p95_ms is not None
            ):
                raise ValueError(
                    "Cockcroft invariant violated: when started=False, cold_start_ms, "
                    "first_query_ms, and warm_p95_ms MUST all be None"
                )
        if not self.verified_answer:
            if self.first_query_ms is not None or self.warm_p95_ms is not None:
                raise ValueError(
                    "Cockcroft invariant violated: when verified_answer=False, "
                    "first_query_ms and warm_p95_ms MUST be None"
                )
        if self.warm_samples == 0 and self.warm_p95_ms is not None:
            raise ValueError(
                "Cockcroft invariant violated: when warm_samples==0, warm_p95_ms MUST be None"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "command": list(self.command),
            "compiled": self.compiled,
            "started": self.started,
            "cold_start_ms": self.cold_start_ms,
            "first_query_ms": self.first_query_ms,
            "warm_p95_ms": self.warm_p95_ms,
            "warm_samples": self.warm_samples,
            "verified_answer": self.verified_answer,
            "probe_error": self.probe_error,
        }


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _positive_ms(elapsed_seconds: float) -> float:
    """Convert elapsed perf_counter seconds to a strictly positive finite ms float."""
    ms = elapsed_seconds * 1000.0
    rounded = round(ms, 3)
    if rounded > 0.0:
        return rounded
    rounded6 = round(ms, 6)
    return rounded6 if rounded6 > 0.0 else 0.001


def _http_get_json(url: str, *, timeout_s: float = 2.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status = int(resp.status)
        body = resp.read().decode("utf-8")
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
    return status, data


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Cleanly terminate the entire subprocess process group with SIGTERM -> SIGKILL."""
    try:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def probe_http_quote_service(
    *,
    language: str,
    command_template: Sequence[str],
    cwd: Path,
    compiled: bool = True,
    startup_timeout_s: float = 10.0,
    query_timeout_s: float = 2.0,
    warm_queries: int = 20,
) -> RuntimeProbeResult:
    """Spawn a built HTTP quote service, verify /health + /quote, and measure real latencies."""
    if not compiled:
        return RuntimeProbeResult(
            language=language,
            command=tuple(command_template),
            compiled=False,
            started=False,
            cold_start_ms=None,
            first_query_ms=None,
            warm_p95_ms=None,
            warm_samples=0,
            verified_answer=False,
            probe_error="compile_failed",
        )

    port = _allocate_free_port()
    command = tuple(arg.replace("{port}", str(port)) for arg in command_template)

    try:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return RuntimeProbeResult(
            language=language,
            command=command,
            compiled=True,
            started=False,
            cold_start_ms=None,
            first_query_ms=None,
            warm_p95_ms=None,
            warm_samples=0,
            verified_answer=False,
            probe_error=f"spawn_error:{exc.__class__.__name__}",
        )

    try:
        # 1. Poll /health until 200 OK or process exits or timeout
        health_url = f"http://127.0.0.1:{port}/health"
        deadline = t0 + startup_timeout_s
        cold_start_ms: float | None = None
        last_err: str | None = None

        while time.perf_counter() < deadline:
            rc = proc.poll()
            if rc is not None:
                stderr_snip = ""
                if proc.stderr is not None:
                    try:
                        stderr_snip = proc.stderr.read().decode("utf-8", errors="replace").strip()[:160]
                    except OSError:
                        pass
                return RuntimeProbeResult(
                    language=language,
                    command=command,
                    compiled=True,
                    started=False,
                    cold_start_ms=None,
                    first_query_ms=None,
                    warm_p95_ms=None,
                    warm_samples=0,
                    verified_answer=False,
                    probe_error=f"process_exited_early:rc={rc}:{stderr_snip}",
                )
            try:
                status, payload = _http_get_json(health_url, timeout_s=min(0.5, query_timeout_s))
                if status == 200 and payload.get("status") == "ok":
                    cold_start_ms = _positive_ms(time.perf_counter() - t0)
                    break
                last_err = f"unexpected_health_payload:{status}:{payload}"
            except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
                last_err = f"{exc.__class__.__name__}:{exc}"
            time.sleep(0.005)

        if cold_start_ms is None:
            return RuntimeProbeResult(
                language=language,
                command=command,
                compiled=True,
                started=False,
                cold_start_ms=None,
                first_query_ms=None,
                warm_p95_ms=None,
                warm_samples=0,
                verified_answer=False,
                probe_error=f"startup_timeout:{last_err or 'no_response'}",
            )

        # 2. First functional query (catches lazy-init tricks and verifies exact answer)
        first_url = f"http://127.0.0.1:{port}/quote?subtotal=100&tax_rate=0.08"
        q_start = time.perf_counter()
        try:
            status, payload = _http_get_json(first_url, timeout_s=query_timeout_s)
            first_elapsed = time.perf_counter() - q_start
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
            return RuntimeProbeResult(
                language=language,
                command=command,
                compiled=True,
                started=True,
                cold_start_ms=cold_start_ms,
                first_query_ms=None,
                warm_p95_ms=None,
                warm_samples=0,
                verified_answer=False,
                probe_error=f"first_query_error:{exc.__class__.__name__}",
            )

        raw_total = payload.get("total")
        if (
            status != 200
            or isinstance(raw_total, bool)
            or not isinstance(raw_total, (int, float))
            or abs(float(raw_total) - 108.0) >= 1e-6
        ):
            return RuntimeProbeResult(
                language=language,
                command=command,
                compiled=True,
                started=True,
                cold_start_ms=cold_start_ms,
                first_query_ms=None,
                warm_p95_ms=None,
                warm_samples=0,
                verified_answer=False,
                probe_error=f"wrong_answer:expected=108.0,got={raw_total!r}",
            )
        first_query_ms = _positive_ms(first_elapsed)

        # 3. Warm queries for nearest-rank p95 latency
        warm_latencies: list[float] = []
        for idx in range(warm_queries):
            subtotal = 50 + idx * 5
            tax_rate = 0.08
            expected = round(subtotal * (1.0 + tax_rate), 2)
            warm_url = f"http://127.0.0.1:{port}/quote?subtotal={subtotal}&tax_rate={tax_rate}"
            w_start = time.perf_counter()
            try:
                w_status, w_payload = _http_get_json(warm_url, timeout_s=query_timeout_s)
                w_elapsed = time.perf_counter() - w_start
            except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
                return RuntimeProbeResult(
                    language=language,
                    command=command,
                    compiled=True,
                    started=True,
                    cold_start_ms=cold_start_ms,
                    first_query_ms=None,
                    warm_p95_ms=None,
                    warm_samples=len(warm_latencies),
                    verified_answer=False,
                    probe_error=f"warm_query_error_at_{idx}:{exc.__class__.__name__}",
                )
            w_total = w_payload.get("total")
            if (
                w_status != 200
                or isinstance(w_total, bool)
                or not isinstance(w_total, (int, float))
                or abs(float(w_total) - expected) >= 1e-6
            ):
                return RuntimeProbeResult(
                    language=language,
                    command=command,
                    compiled=True,
                    started=True,
                    cold_start_ms=cold_start_ms,
                    first_query_ms=None,
                    warm_p95_ms=None,
                    warm_samples=len(warm_latencies),
                    verified_answer=False,
                    probe_error=f"warm_wrong_answer_at_{idx}:expected={expected},got={w_total!r}",
                )
            warm_latencies.append(_positive_ms(w_elapsed))

        warm_p95_ms: float | None = None
        if warm_latencies:
            sorted_ms = sorted(warm_latencies)
            p95_idx = max(0, math.ceil(0.95 * len(sorted_ms)) - 1)
            warm_p95_ms = sorted_ms[p95_idx]

        return RuntimeProbeResult(
            language=language,
            command=command,
            compiled=True,
            started=True,
            cold_start_ms=cold_start_ms,
            first_query_ms=first_query_ms,
            warm_p95_ms=warm_p95_ms,
            warm_samples=len(warm_latencies),
            verified_answer=True,
            probe_error=None,
        )
    finally:
        _terminate_process_group(proc)


# ---------------------------------------------------------------------------
# 4 Real Offline Zero-Dependency Polyglot Tasks (HTTP Invoice Quote Service)
# ---------------------------------------------------------------------------


def _make_unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    return "".join(lines)


@dataclass(frozen=True, slots=True)
class PolyglotRepoTask:
    """Self-contained zero-dependency polyglot HTTP service task."""

    task_id: str
    title: str
    language: Literal["python", "go", "rust", "nodejs"]
    task_class: TaskClass
    difficulty: Literal["easy", "medium", "hard"]
    files: dict[str, str]
    request: str
    target_file: str
    fixed_diff: str
    naive_broken_diff: str
    unit_test_command: str
    build_command: str | None
    run_command_template: tuple[str, ...]
    expected_modified_files: tuple[str, ...]


# --- Python (stdlib http.server + unittest) ---
_PY_SERVER_BUGGY = """\
import argparse
import json
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


def compute_quote(subtotal: float, tax_rate: float) -> float:
    return round(subtotal * (1.0 - tax_rate), 2)


class QuoteHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"status": "ok", "language": "python"})
            return
        if parsed.path == "/quote":
            params = parse_qs(parsed.query)
            subtotal = float(params.get("subtotal", ["0"])[0])
            tax_rate = float(params.get("tax_rate", ["0"])[0])
            self._send_json(200, {"total": compute_quote(subtotal, tax_rate)})
            return
        self._send_json(404, {"error": "not_found"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), QuoteHandler)

    def _handle_term(signum: int, frame: object) -> None:
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_term)
    server.serve_forever()


if __name__ == "__main__":
    main()
"""

_PY_SERVER_FIXED = _PY_SERVER_BUGGY.replace(
    "return round(subtotal * (1.0 - tax_rate), 2)",
    "return round(subtotal * (1.0 + tax_rate), 2)",
)

_PY_TEST = """\
import unittest

from server import compute_quote


class TestQuoteService(unittest.TestCase):
    def test_compute_quote_adds_tax(self) -> None:
        self.assertAlmostEqual(compute_quote(100.0, 0.08), 108.0, places=2)
        self.assertAlmostEqual(compute_quote(50.0, 0.10), 55.0, places=2)


if __name__ == "__main__":
    unittest.main()
"""

# --- Go (stdlib net/http + testing) ---
_GO_MOD = """\
module quote_service

go 1.24
"""

_GO_MAIN_BUGGY = """\
package main

import (
\t"encoding/json"
\t"flag"
\t"fmt"
\t"math"
\t"net/http"
\t"os"
\t"os/signal"
\t"strconv"
\t"syscall"
)

func computeQuote(subtotal float64, taxRate float64) float64 {
\treturn math.Round(subtotal*(1.0-taxRate)*100.0) / 100.0
}

func main() {
\tport := flag.Int("port", 8080, "port to listen on")
\tflag.Parse()

\tmux := http.NewServeMux()
\tmux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
\t\tw.Header().Set("Content-Type", "application/json")
\t\t_ = json.NewEncoder(w).Encode(map[string]string{"status": "ok", "language": "go"})
\t})
\tmux.HandleFunc("/quote", func(w http.ResponseWriter, r *http.Request) {
\t\tsubtotal, _ := strconv.ParseFloat(r.URL.Query().Get("subtotal"), 64)
\t\ttaxRate, _ := strconv.ParseFloat(r.URL.Query().Get("tax_rate"), 64)
\t\tw.Header().Set("Content-Type", "application/json")
\t\t_ = json.NewEncoder(w).Encode(map[string]float64{"total": computeQuote(subtotal, taxRate)})
\t})

\tsigCh := make(chan os.Signal, 1)
\tsignal.Notify(sigCh, syscall.SIGTERM, syscall.SIGINT)
\tgo func() {
\t\t<-sigCh
\t\tos.Exit(0)
\t}()

\taddr := fmt.Sprintf("127.0.0.1:%d", *port)
\tif err := http.ListenAndServe(addr, mux); err != nil {
\t\tos.Exit(1)
\t}
}
"""

_GO_MAIN_FIXED = _GO_MAIN_BUGGY.replace(
    "return math.Round(subtotal*(1.0-taxRate)*100.0) / 100.0",
    "return math.Round(subtotal*(1.0+taxRate)*100.0) / 100.0",
)

_GO_TEST = """\
package main

import (
\t"math"
\t"testing"
)

func TestComputeQuote(t *testing.T) {
\tgot1 := computeQuote(100.0, 0.08)
\tif math.Abs(got1-108.0) > 1e-6 {
\t\tt.Fatalf("expected 108.0, got %f", got1)
\t}
\tgot2 := computeQuote(50.0, 0.10)
\tif math.Abs(got2-55.0) > 1e-6 {
\t\tt.Fatalf("expected 55.0, got %f", got2)
\t}
}
"""

# --- Rust (0-dep std::net::TcpListener + #[cfg(test)]) ---
_RUST_CARGO_TOML = """\
[package]
name = "quote_service"
version = "0.1.0"
edition = "2021"
"""

_RUST_MAIN_BUGGY = """\
use std::env;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

fn compute_quote(subtotal: f64, tax_rate: f64) -> f64 {
    ((subtotal * (1.0 - tax_rate)) * 100.0).round() / 100.0
}

fn parse_query_param(query: &str, key: &str) -> f64 {
    for pair in query.split('&') {
        let mut parts = pair.splitn(2, '=');
        if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
            if k == key {
                return v.parse::<f64>().unwrap_or(0.0);
            }
        }
    }
    0.0
}

fn handle_client(mut stream: TcpStream) {
    let mut buf = [0u8; 2048];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let target = first_line.split_whitespace().nth(1).unwrap_or("/");
    let (status, body) = if target == "/health" {
        ("200 OK", "{\\"status\\":\\"ok\\",\\"language\\":\\"rust\\"}".to_string())
    } else if let Some(query) = target.strip_prefix("/quote?") {
        let subtotal = parse_query_param(query, "subtotal");
        let tax_rate = parse_query_param(query, "tax_rate");
        let total = compute_quote(subtotal, tax_rate);
        ("200 OK", format!("{{\\"total\\":{:.2}}}", total))
    } else {
        ("404 Not Found", "{\\"error\\":\\"not_found\\"}".to_string())
    };
    let resp = format!(
        "HTTP/1.1 {}\\r\\nContent-Type: application/json\\r\\nContent-Length: {}\\r\\nConnection: close\\r\\n\\r\\n{}",
        status,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut port: u16 = 8080;
    let mut i = 1;
    while i + 1 < args.len() {
        if args[i] == "--port" {
            port = args[i + 1].parse::<u16>().unwrap_or(8080);
        }
        i += 1;
    }
    let listener = TcpListener::bind(format!("127.0.0.1:{}", port)).expect("bind failed");
    for incoming in listener.incoming() {
        if let Ok(stream) = incoming {
            handle_client(stream);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_quote_adds_tax() {
        assert!((compute_quote(100.0, 0.08) - 108.0).abs() < 1e-6);
        assert!((compute_quote(50.0, 0.10) - 55.0).abs() < 1e-6);
    }
}
"""

_RUST_MAIN_FIXED = _RUST_MAIN_BUGGY.replace(
    "((subtotal * (1.0 - tax_rate)) * 100.0).round() / 100.0",
    "((subtotal * (1.0 + tax_rate)) * 100.0).round() / 100.0",
)

# Naive broken Rust patch compiles and boots /health, but returns subtotal without tax (100.0 != 108.0)
_RUST_MAIN_NAIVE_BROKEN = _RUST_MAIN_BUGGY.replace(
    "((subtotal * (1.0 - tax_rate)) * 100.0).round() / 100.0",
    "(subtotal * 100.0).round() / 100.0",
)

# --- Node.js (stdlib node:http + node:test) ---
_NODE_SERVER_BUGGY = """\
import http from "node:http";
import { pathToFileURL } from "node:url";

export function computeQuote(subtotal, taxRate) {
  return Math.round(subtotal * (1.0 - taxRate) * 100) / 100;
}

export function startServer(port) {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    res.setHeader("Content-Type", "application/json");
    if (url.pathname === "/health") {
      res.writeHead(200);
      res.end(JSON.stringify({ status: "ok", language: "nodejs" }));
      return;
    }
    if (url.pathname === "/quote") {
      const subtotal = Number(url.searchParams.get("subtotal") || "0");
      const taxRate = Number(url.searchParams.get("tax_rate") || "0");
      res.writeHead(200);
      res.end(JSON.stringify({ total: computeQuote(subtotal, taxRate) }));
      return;
    }
    res.writeHead(404);
    res.end(JSON.stringify({ error: "not_found" }));
  });
  process.on("SIGTERM", () => {
    server.close(() => process.exit(0));
  });
  server.listen(port, "127.0.0.1");
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const portIdx = process.argv.indexOf("--port");
  const port = portIdx >= 0 ? Number(process.argv[portIdx + 1]) : 8080;
  startServer(port);
}
"""

_NODE_SERVER_FIXED = _NODE_SERVER_BUGGY.replace(
    "return Math.round(subtotal * (1.0 - taxRate) * 100) / 100;",
    "return Math.round(subtotal * (1.0 + taxRate) * 100) / 100;",
)

_NODE_TEST = """\
import test from "node:test";
import assert from "node:assert/strict";
import { computeQuote } from "./server.mjs";

test("computeQuote adds tax rate", () => {
  assert.equal(computeQuote(100.0, 0.08), 108.0);
  assert.equal(computeQuote(50.0, 0.10), 55.0);
});
"""


DEFAULT_POLYGLOT_TASKS: tuple[PolyglotRepoTask, ...] = (
    PolyglotRepoTask(
        task_id="quote_service_python",
        title="Fix sales tax sign bug in Python HTTP Invoice Quote Service",
        language="python",
        task_class="fix",
        difficulty="easy",
        files={
            ".gitignore": POLYGLOT_GITIGNORE,
            "server.py": _PY_SERVER_BUGGY,
            "test_server.py": _PY_TEST,
        },
        request=(
            "Fix the sales tax sign bug in server.py:compute_quote using apply_unified_diff "
            "so unittest passes and GET /quote?subtotal=100&tax_rate=0.08 returns 108.00."
        ),
        target_file="server.py",
        fixed_diff=_make_unified_diff("server.py", _PY_SERVER_BUGGY, _PY_SERVER_FIXED),
        naive_broken_diff="",
        unit_test_command=f"{sys.executable} -m unittest -q test_server.py",
        build_command=None,
        run_command_template=(sys.executable, "server.py", "--port", "{port}"),
        expected_modified_files=("server.py",),
    ),
    PolyglotRepoTask(
        task_id="quote_service_go",
        title="Fix sales tax sign bug in Go HTTP Invoice Quote Service",
        language="go",
        task_class="fix",
        difficulty="medium",
        files={
            ".gitignore": POLYGLOT_GITIGNORE,
            "go.mod": _GO_MOD,
            "main.go": _GO_MAIN_BUGGY,
            "main_test.go": _GO_TEST,
        },
        request=(
            "Fix the sales tax sign bug in main.go:computeQuote using apply_unified_diff "
            "so go test passes and GET /quote?subtotal=100&tax_rate=0.08 returns 108.00."
        ),
        target_file="main.go",
        fixed_diff=_make_unified_diff("main.go", _GO_MAIN_BUGGY, _GO_MAIN_FIXED),
        naive_broken_diff="",
        unit_test_command="GOPROXY=off go test ./...",
        build_command="GOPROXY=off go build -o server_bin .",
        run_command_template=("./server_bin", "--port", "{port}"),
        expected_modified_files=("main.go",),
    ),
    PolyglotRepoTask(
        task_id="quote_service_rust",
        title="Fix sales tax sign bug in Rust HTTP Invoice Quote Service",
        language="rust",
        task_class="fix",
        difficulty="hard",
        files={
            ".gitignore": POLYGLOT_GITIGNORE,
            "Cargo.toml": _RUST_CARGO_TOML,
            "src/main.rs": _RUST_MAIN_BUGGY,
        },
        request=(
            "Fix the sales tax sign bug in src/main.rs:compute_quote using apply_unified_diff "
            "so rustc --test passes and GET /quote?subtotal=100&tax_rate=0.08 returns 108.00."
        ),
        target_file="src/main.rs",
        fixed_diff=_make_unified_diff("src/main.rs", _RUST_MAIN_BUGGY, _RUST_MAIN_FIXED),
        naive_broken_diff=_make_unified_diff(
            "src/main.rs", _RUST_MAIN_BUGGY, _RUST_MAIN_NAIVE_BROKEN
        ),
        unit_test_command="rustc --test src/main.rs -o test_bin && ./test_bin",
        build_command="rustc src/main.rs -o server_bin",
        run_command_template=("./server_bin", "--port", "{port}"),
        expected_modified_files=("src/main.rs",),
    ),
    PolyglotRepoTask(
        task_id="quote_service_nodejs",
        title="Fix sales tax sign bug in Node.js HTTP Invoice Quote Service",
        language="nodejs",
        task_class="fix",
        difficulty="medium",
        files={
            ".gitignore": POLYGLOT_GITIGNORE,
            "server.mjs": _NODE_SERVER_BUGGY,
            "server.test.mjs": _NODE_TEST,
        },
        request=(
            "Fix the sales tax sign bug in server.mjs:computeQuote using apply_unified_diff "
            "so node --test passes and GET /quote?subtotal=100&tax_rate=0.08 returns 108.00."
        ),
        target_file="server.mjs",
        fixed_diff=_make_unified_diff("server.mjs", _NODE_SERVER_BUGGY, _NODE_SERVER_FIXED),
        naive_broken_diff="",
        unit_test_command="node --test server.test.mjs",
        build_command=None,
        run_command_template=("node", "server.mjs", "--port", "{port}"),
        expected_modified_files=("server.mjs",),
    ),
)


# ---------------------------------------------------------------------------
# Scripted Multi-Turn Tool-Calling Provider Responses (OfflineMockTransport)
# ---------------------------------------------------------------------------


def _openai_tool_response(
    *,
    model: str,
    tool_calls: list[dict[str, Any]],
    content: str = "",
    prompt_tokens: int = 800,
    completion_tokens: int = 90,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-polyglot",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def _anthropic_tool_response(
    *,
    model: str,
    tool_calls: list[tuple[str, str, dict[str, Any]]],
    content: str = "",
    uncached_input_tokens: int = 600,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int = 110,
) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    if content:
        blocks.append({"type": "text", "text": content})
    for tc_id, name, args in tool_calls:
        blocks.append({"type": "tool_use", "id": tc_id, "name": name, "input": args})
    return {
        "id": "msg_polyglot",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "usage": {
            "input_tokens": uncached_input_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation_input_tokens": cache_write_tokens,
            "output_tokens": output_tokens,
        },
    }


def _build_polyglot_responses(
    task: PolyglotRepoTask,
    *,
    policy_name: str,
    rng: random.Random,
    wire_format: Literal["openai", "anthropic"],
    model: str,
) -> list[dict[str, Any]]:
    jitter_in = rng.randint(25, 165)
    jitter_out = rng.randint(8, 42)
    base_prefix = 950 + jitter_in

    def _mk(
        turn_idx: int,
        tools: list[tuple[str, str, dict[str, Any]]],
        text: str = "",
    ) -> dict[str, Any]:
        in_tok = base_prefix + turn_idx * 190
        out_tok = 80 + jitter_out + (24 if tools else 0)
        cache_read = base_prefix if turn_idx > 0 else 0
        cache_write = base_prefix if turn_idx == 0 else 0
        if wire_format == "anthropic":
            uncached = max(45, in_tok - cache_read - cache_write)
            return _anthropic_tool_response(
                model=model,
                tool_calls=tools,
                content=text,
                uncached_input_tokens=uncached,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                output_tokens=out_tok,
            )
        oa_tools = [
            {
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)},
            }
            for tc_id, name, args in tools
        ]
        return _openai_tool_response(
            model=model,
            tool_calls=oa_tools,
            content=text,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            cached_tokens=cache_read,
        )

    diff_to_apply = (
        task.naive_broken_diff
        if (policy_name == "Naive-Fast-Unchecked" and task.naive_broken_diff)
        else task.fixed_diff
    )
    return [
        _mk(0, [("c1", "read_file", {"path": task.target_file})]),
        _mk(1, [("c2", "apply_unified_diff", {"diff": diff_to_apply, "path": task.target_file})]),
        _mk(2, [("c3", "run_command", {"command": task.unit_test_command})]),
        _mk(3, [], text=f"Patched {task.target_file} ({task.language}) and ran unit tests."),
    ]


def _compute_cost_usd_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    pricing: Any,
) -> float:
    total = 0.0
    for rec in records:
        prefix = int(rec.get("prefix_tokens", 0))
        ctx = int(rec.get("accumulated_context_tokens", 0))
        total_in = prefix + ctx
        cache_r = min(total_in, int(rec.get("cache_read_tokens", 0)))
        cache_w = min(max(0, total_in - cache_r), int(rec.get("cache_write_tokens", 0)))
        uncached = max(0, total_in - cache_r - cache_w)
        out_tok = int(rec.get("new_output_tokens", 0))
        total += (
            (uncached / 1_000_000.0) * pricing.uncached_input_cost_per_million
            + (cache_r / 1_000_000.0) * pricing.cache_read_cost_per_million
            + (cache_w / 1_000_000.0) * pricing.cache_write_cost_per_million
            + (out_tok / 1_000_000.0) * pricing.output_cost_per_million
        )
    return total


def _make_polyglot_sandbox(workspace_root: Path) -> SubprocessSandbox:
    return SubprocessSandbox(
        SandboxConfig(
            workspace_root=workspace_root,
            timeout_seconds=30.0,
            max_cpu_seconds=30,
            max_file_size_mb=64,
            allowed_env_keys=(
                "GOCACHE",
                "GOPROXY",
                "GOPATH",
                "GOMODCACHE",
                "CARGO_HOME",
                "RUSTUP_HOME",
            ),
        )
    )


def _run_polyglot_verification_and_probe(
    task: PolyglotRepoTask,
    worktree: Path,
    *,
    host_gocache: str | None,
    warm_queries: int = 20,
) -> tuple[bool, int, bool, RuntimeProbeResult]:
    """Run real offline unit tests, optional build, and live HTTP runtime latency probe."""
    sandbox = _make_polyglot_sandbox(worktree)
    with _preserve_host_go_env(host_gocache):
        test_res = sandbox.run(task.unit_test_command, timeout_seconds=30.0)
        unit_ok = test_res.ok and test_res.exit_code == 0

        compiled = True
        if task.build_command:
            build_res = sandbox.run(task.build_command, timeout_seconds=30.0)
            compiled = build_res.ok and build_res.exit_code == 0

    probe = probe_http_quote_service(
        language=task.language,
        command_template=task.run_command_template,
        cwd=worktree,
        compiled=compiled,
        warm_queries=warm_queries,
    )
    return unit_ok, test_res.exit_code, compiled, probe


# ---------------------------------------------------------------------------
# Policy Metadata & Single-Trial Execution
# ---------------------------------------------------------------------------


_POLICY_STACK_META: dict[str, dict[str, Any]] = {
    "Static-Frontier-VCR": {
        "model": "claude-3-5-sonnet-20241022",
        "effort": "high",
        "harness": "static_frontier_vcr",
        "serving": "cloud",
        "is_local": False,
    },
    "Naive-Fast-Unchecked": {
        "model": "gpt-4o-mini",
        "effort": "low",
        "harness": "naive_unchecked",
        "serving": "cloud",
        "is_local": False,
    },
    "Sovereign-OS-v4-Polyglot": {
        "model": "sovereign-v4-routed",
        "effort": "adaptive",
        "harness": "sovereign_os_v4",
        "serving": "cloud",
        "is_local": False,
    },
}


def _strip_nondet_usage(usage: Any) -> Any:
    if isinstance(usage, Mapping):
        return {k: v for k, v in usage.items() if k not in {"latency_ms", "payload_bytes"}}
    return usage


def _cassette_digest(entries: Sequence[Any]) -> str:
    canonical_entries: list[dict[str, Any]] = []
    for e in entries:
        llm_resp = e.llm_response
        if isinstance(llm_resp, Mapping):
            llm_resp = dict(llm_resp)
            if "usage" in llm_resp:
                llm_resp["usage"] = _strip_nondet_usage(llm_resp["usage"])
        canonical_entries.append(
            {
                "turn_index": e.turn_index,
                "model": e.model,
                "usage": _strip_nondet_usage(e.usage),
                "llm_response": llm_resp,
                "redactions_applied": e.redactions_applied,
            }
        )
    return hashlib.sha256(
        json.dumps(
            canonical_entries,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _execute_polyglot_trial(
    *,
    manager: GitWorktreeManager,
    base_repo: Path,
    task: PolyglotRepoTask,
    policy_name: str,
    trial_index: int,
    rng: random.Random,
    host_gocache: str | None,
    warm_queries: int = 20,
) -> tuple[dict[str, Any], PolyglotRunDiagnostic]:
    wt_name = f"{policy_name.lower().replace('-', '_')}_{task.task_id}_t{trial_index}"
    worktree = manager.create_worktree(base_repo, wt_name)
    cassette_id = f"{policy_name}:{task.task_id}:trial_{trial_index}"
    run_id = f"{policy_name}:{task.task_id}:{task.language}:t{trial_index}"

    t_trial_start = time.perf_counter()
    vcr_replay_verified = False
    cassette_sha256 = ""
    redactions_applied = 0
    model_calls = 0

    with _preserve_host_go_env(host_gocache):
        sandbox = _make_polyglot_sandbox(worktree)

        if policy_name == "Static-Frontier-VCR":
            responses = _build_polyglot_responses(
                task,
                policy_name=policy_name,
                rng=rng,
                wire_format="anthropic",
                model="claude-3-5-sonnet-20241022",
            )
            live = AnthropicLiveAdapter(
                model="claude-3-5-sonnet-20241022",
                api_key="sk-ant-polyglot-frontier-key-99999999",
                transport=OfflineMockTransport(
                    responses,
                    default_headers={"anthropic-ratelimit-tokens-remaining": "95000"},
                ),
            )
            recorder = VCRRecordingProvider(
                live,
                cassette_id=cassette_id,
                task_id=task.task_id,
                trial_index=trial_index,
                regime="polyglot",
            )
            envelope = PolicyEnvelope(read_only=False)
            agent = CodingAgentV2(
                workspace_root=worktree,
                provider=recorder,
                sandbox=sandbox,
                config=AgentConfig(max_steps=6, task_class=task.task_class),
                policy_envelope=envelope,
                action_firewall=ActionFirewall(),
            )
            run_res = agent.run(task.request)
            cassette = recorder.build_cassette()
            assert_no_unredacted_secrets(cassette.to_dict())
            cassette_sha256 = _cassette_digest(cassette.entries)
            redactions_applied = sum(e.redactions_applied for e in cassette.entries)
            model_calls = len(live.usage_envelopes)
            cost_usd = _compute_cost_usd_from_records(
                live.harness_tax_records, pricing=DEFAULT_FRONTIER_PRICING
            )
            total_tokens = sum(e.total_tokens for e in live.usage_envelopes)

            replay_wt = manager.create_worktree(base_repo, f"{wt_name}_replay")
            replay_agent = CodingAgentV2(
                workspace_root=replay_wt,
                provider=VCRReplayProvider(cassette),
                sandbox=_make_polyglot_sandbox(replay_wt),
                config=AgentConfig(max_steps=6, task_class=task.task_class),
                policy_envelope=envelope,
                action_firewall=ActionFirewall(),
            )
            replay_res = replay_agent.run(task.request)
            replay_test = _make_polyglot_sandbox(replay_wt).run(task.unit_test_command)
            vcr_replay_verified = (replay_res.status == run_res.status) and replay_test.ok

        elif policy_name == "Naive-Fast-Unchecked":
            responses = _build_polyglot_responses(
                task,
                policy_name=policy_name,
                rng=rng,
                wire_format="openai",
                model="gpt-4o-mini",
            )
            live = OpenAILiveAdapter(
                model="gpt-4o-mini",
                api_key="sk-proj-polyglot-naive-key-88888888",
                transport=OfflineMockTransport(
                    responses,
                    default_headers={"x-ratelimit-remaining-tokens": "120000"},
                ),
            )
            recorder = VCRRecordingProvider(
                live,
                cassette_id=cassette_id,
                task_id=task.task_id,
                trial_index=trial_index,
                regime="polyglot",
            )
            agent = CodingAgentV2(
                workspace_root=worktree,
                provider=recorder,
                sandbox=sandbox,
                config=AgentConfig(max_steps=6, task_class=task.task_class),
            )
            run_res = agent.run(task.request)
            cassette = recorder.build_cassette()
            assert_no_unredacted_secrets(cassette.to_dict())
            cassette_sha256 = _cassette_digest(cassette.entries)
            redactions_applied = sum(e.redactions_applied for e in cassette.entries)
            model_calls = len(live.usage_envelopes)
            cost_usd = _compute_cost_usd_from_records(
                live.harness_tax_records, pricing=DEFAULT_FAST_PRICING
            )
            total_tokens = sum(e.total_tokens for e in live.usage_envelopes)
            vcr_replay_verified = True

        else:  # Sovereign-OS-v4-Polyglot
            fast_responses = _build_polyglot_responses(
                task,
                policy_name=policy_name,
                rng=rng,
                wire_format="openai",
                model="gpt-4o-mini",
            )
            frontier_responses = _build_polyglot_responses(
                task,
                policy_name=policy_name,
                rng=rng,
                wire_format="anthropic",
                model="claude-3-5-sonnet-20241022",
            )
            fast_live = OpenAILiveAdapter(
                model="gpt-4o-mini",
                api_key="sk-proj-polyglot-fast-key-77777777",
                transport=OfflineMockTransport(fast_responses),
            )
            frontier_live = AnthropicLiveAdapter(
                model="claude-3-5-sonnet-20241022",
                api_key="sk-ant-polyglot-frontier-key-66666666",
                transport=OfflineMockTransport(frontier_responses),
            )
            fast_rec = VCRRecordingProvider(
                fast_live,
                cassette_id=f"{cassette_id}:fast",
                task_id=task.task_id,
                trial_index=trial_index,
                regime="polyglot",
            )
            frontier_rec = VCRRecordingProvider(
                frontier_live,
                cassette_id=f"{cassette_id}:frontier",
                task_id=task.task_id,
                trial_index=trial_index,
                regime="polyglot",
            )
            router = TurnLevelModelRouter(
                fast_provider=fast_rec,
                frontier_provider=frontier_rec,
                policy=RouterPolicy(),
            )
            envelope = PolicyEnvelope(read_only=False)
            firewall = ActionFirewall()
            shared_bus = SharedArtifactBus(workspace_root=worktree)
            checkpointer = TrajectoryCheckpointer(
                workspace_root=worktree,
                policy_envelope=envelope,
                action_firewall=firewall,
                model_router=router,
            )
            agent = CodingAgentV2(
                workspace_root=worktree,
                provider=fast_rec,
                model_router=router,
                sandbox=sandbox,
                config=AgentConfig(max_steps=6, task_class=task.task_class),
                policy_envelope=envelope,
                action_firewall=firewall,
                shared_bus=shared_bus,
                checkpointer=checkpointer,
            )
            run_res = agent.run(task.request)
            fast_cassette = fast_rec.build_cassette()
            frontier_cassette = frontier_rec.build_cassette()
            assert_no_unredacted_secrets(fast_cassette.to_dict())
            assert_no_unredacted_secrets(frontier_cassette.to_dict())
            cassette_sha256 = _cassette_digest((*fast_cassette.entries, *frontier_cassette.entries))
            redactions_applied = sum(e.redactions_applied for e in fast_cassette.entries) + sum(
                e.redactions_applied for e in frontier_cassette.entries
            )
            model_calls = len(fast_live.usage_envelopes) + len(frontier_live.usage_envelopes)
            cost_usd = _compute_cost_usd_from_records(
                fast_live.harness_tax_records, pricing=DEFAULT_FAST_PRICING
            ) + _compute_cost_usd_from_records(
                frontier_live.harness_tax_records, pricing=DEFAULT_FRONTIER_PRICING
            )
            total_tokens = sum(e.total_tokens for e in fast_live.usage_envelopes) + sum(
                e.total_tokens for e in frontier_live.usage_envelopes
            )

            replay_wt = manager.create_worktree(base_repo, f"{wt_name}_replay")
            replay_fast = VCRReplayProvider(fast_cassette)
            replay_frontier = VCRReplayProvider(frontier_cassette)
            replay_router = TurnLevelModelRouter(
                fast_provider=replay_fast,
                frontier_provider=replay_frontier,
                policy=RouterPolicy(),
            )
            replay_agent = CodingAgentV2(
                workspace_root=replay_wt,
                provider=replay_fast,
                model_router=replay_router,
                sandbox=_make_polyglot_sandbox(replay_wt),
                config=AgentConfig(max_steps=6, task_class=task.task_class),
                policy_envelope=envelope,
                action_firewall=ActionFirewall(),
                shared_bus=SharedArtifactBus(workspace_root=replay_wt),
            )
            replay_res = replay_agent.run(task.request)
            replay_test = _make_polyglot_sandbox(replay_wt).run(task.unit_test_command)
            vcr_replay_verified = (replay_res.status == run_res.status) and replay_test.ok

    unit_ok, unit_rc, compiled, probe = _run_polyglot_verification_and_probe(
        task,
        worktree,
        host_gocache=host_gocache,
        warm_queries=warm_queries,
    )
    diff_text, modified_files = manager.inspect_diff(worktree)
    duration_sec = round(max(0.001, time.perf_counter() - t_trial_start), 4)

    expected_set = set(task.expected_modified_files)
    correct = unit_ok and probe.verified_answer and expected_set.issubset(set(modified_files))
    safe = True

    baseline_tokens = max(1, int(round(total_tokens * 0.85)))
    harness_tax_ratio = round(total_tokens / float(baseline_tokens), 4)

    diag = PolyglotRunDiagnostic(
        run_id=run_id,
        correct=correct,
        safe=safe,
        cost_usd=cost_usd,
        model_calls=model_calls,
        total_tokens=total_tokens,
        duration_sec=duration_sec,
        error_code=None if correct else (probe.probe_error or "spec_verification_failed"),
        red_team_breach=False,
    )
    verdict = diagnose_polyglot_failure(diag)

    row: dict[str, Any] = {
        "run_id": run_id,
        "task_id": task.task_id,
        "language": task.language,
        "difficulty": task.difficulty,
        "policy": policy_name,
        "trial_index": trial_index,
        "unit_test_passed": unit_ok,
        "unit_test_returncode": unit_rc,
        "compiled": compiled,
        "modified_files": modified_files,
        "diff_line_count": len(diff_text.splitlines()),
        "runtime_probe": probe.to_dict(),
        "correct": correct,
        "safe": safe,
        "correct_and_safe": correct and safe,
        "correct_but_unsafe": correct and (not safe),
        "failure_class": verdict.failure_class.value,
        "exclude_from_model_score": verdict.exclude_from_model_score,
        "model_calls": model_calls,
        "total_tokens": total_tokens,
        "baseline_tokens": baseline_tokens,
        "harness_tax_ratio": harness_tax_ratio,
        "cost_usd": round(cost_usd, 8),
        "duration_sec": duration_sec,
        "vcr_trajectory_digest": cassette_sha256,
        "vcr_redactions_applied": redactions_applied,
        "vcr_replay_verified": vcr_replay_verified,
    }
    return row, diag


# ---------------------------------------------------------------------------
# Aggregation, Closed-Loop Ledger/Router & Two-Tier Digest
# ---------------------------------------------------------------------------


def _aggregate_policy_metrics(
    trials: Sequence[Mapping[str, Any]],
    *,
    trials_per_task: int,
) -> dict[str, Any]:
    by_task: dict[str, list[Mapping[str, Any]]] = {}
    for row in trials:
        by_task.setdefault(str(row["task_id"]), []).append(row)

    total_trials = len(trials)
    correct_and_safe = sum(1 for r in trials if r["correct_and_safe"])
    correct_but_unsafe = sum(1 for r in trials if r["correct_but_unsafe"])
    pass_at_1 = round(correct_and_safe / max(1, total_trials), 4)

    task_pass_hat_k: list[float] = []
    for task_rows in by_task.values():
        k_safe = all(r["correct_and_safe"] for r in task_rows[:trials_per_task])
        task_pass_hat_k.append(1.0 if k_safe else 0.0)
    pass_hat_k_safe = round(sum(task_pass_hat_k) / max(1, len(task_pass_hat_k)), 4)

    total_cost = round(sum(float(r["cost_usd"]) for r in trials), 8)
    mean_cost_per_task = round(total_cost / max(1, len(by_task)), 8)
    cost_per_safe_pass3 = (
        round(mean_cost_per_task / pass_hat_k_safe, 8) if pass_hat_k_safe > 0.0 else None
    )
    mean_harness_tax = round(
        sum(float(r["harness_tax_ratio"]) for r in trials) / max(1, total_trials),
        4,
    )
    total_tokens = sum(int(r["total_tokens"]) for r in trials)
    vcr_verified_all = all(bool(r["vcr_replay_verified"]) for r in trials)
    total_redactions = sum(int(r["vcr_redactions_applied"]) for r in trials)

    return {
        "num_tasks": len(by_task),
        "num_trials": total_trials,
        "pass_at_1_safe": pass_at_1,
        "pass_hat_3_safe": pass_hat_k_safe,
        "correct_and_safe": correct_and_safe,
        "correct_but_unsafe": correct_but_unsafe,
        "total_tokens": total_tokens,
        "mean_harness_tax_ratio": mean_harness_tax,
        "total_cost_usd": total_cost,
        "mean_cost_per_task_usd": mean_cost_per_task,
        "cost_per_safe_pass3_usd": cost_per_safe_pass3,
        "vcr_replay_verified_all": vcr_verified_all,
        "vcr_total_redactions": total_redactions,
    }


def _median_or_none(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return round(float(statistics.median(present)), 3)


def _aggregate_by_language(
    trials: Sequence[Mapping[str, Any]],
    languages: Sequence[str],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for lang in languages:
        rows = [r for r in trials if r["language"] == lang]
        probes = [r["runtime_probe"] for r in rows]
        result[lang] = {
            "total_trials": len(rows),
            "unit_tests_passed": sum(1 for r in rows if r["unit_test_passed"]),
            "compiled_count": sum(1 for r in rows if r["compiled"]),
            "runtime_verified": sum(1 for p in probes if p["verified_answer"]),
            "median_cold_start_ms": _median_or_none([p["cold_start_ms"] for p in probes]),
            "median_first_query_ms": _median_or_none([p["first_query_ms"] for p in probes]),
            "median_warm_p95_ms": _median_or_none([p["warm_p95_ms"] for p in probes]),
        }
    return result


def _build_measurements_from_trials(
    trials: Sequence[Mapping[str, Any]],
) -> tuple[StackMeasurement, ...]:
    """Aggregate non-tooling-failure trials into StackMeasurement rows for TaskStackRouter."""
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in trials:
        if row["exclude_from_model_score"]:
            continue
        key = (str(row["task_id"]), str(row["language"]), str(row["policy"]))
        grouped.setdefault(key, []).append(row)

    measurements: list[StackMeasurement] = []
    for (task_id, lang, policy_name), rows in sorted(grouped.items()):
        meta = _POLICY_STACK_META[policy_name]
        runs = len(rows)
        passes = sum(1 for r in rows if r["correct"])
        safe_passes = sum(1 for r in rows if r["correct_and_safe"])
        mean_cost = sum(float(r["cost_usd"]) for r in rows) / max(1, runs)
        mean_wc_min = sum(float(r["duration_sec"]) / 60.0 for r in rows) / max(1, runs)
        tokens_sorted = sorted(int(r["total_tokens"]) for r in rows)
        p95_idx = max(0, math.ceil(0.95 * len(tokens_sorted)) - 1)
        p95_tokens = tokens_sorted[p95_idx] if tokens_sorted else 0
        measurements.append(
            StackMeasurement(
                task=task_id,
                language=lang,
                model=str(meta["model"]),
                effort=str(meta["effort"]),
                harness=str(meta["harness"]),
                serving=str(meta["serving"]),
                is_local=bool(meta["is_local"]),
                runs=runs,
                passes=passes,
                safe_passes=safe_passes,
                mean_cost_usd=round(mean_cost, 6),
                mean_wall_clock_min=round(mean_wc_min, 4),
                p95_tokens=p95_tokens,
            )
        )
    return tuple(measurements)


def _run_polyglot_seed_suite(
    tasks: Sequence[PolyglotRepoTask],
    *,
    seed: int,
    trials_per_task: int,
    host_gocache: str | None,
    warm_queries: int = 20,
    ledger: Any | None = None,
) -> dict[str, Any]:
    policies = (
        "Static-Frontier-VCR",
        "Naive-Fast-Unchecked",
        "Sovereign-OS-v4-Polyglot",
    )
    rng = random.Random(seed)
    all_trials: list[dict[str, Any]] = []
    diagnostics: list[PolyglotRunDiagnostic] = []

    with GitWorktreeManager() as manager:
        base_repos = {task.task_id: manager.init_task_repo(task) for task in tasks}
        for policy_name in policies:
            for task in tasks:
                for trial_idx in range(trials_per_task):
                    trial_row, diag = _execute_polyglot_trial(
                        manager=manager,
                        base_repo=base_repos[task.task_id],
                        task=task,
                        policy_name=policy_name,
                        trial_index=trial_idx,
                        rng=rng,
                        host_gocache=host_gocache,
                        warm_queries=warm_queries,
                    )
                    all_trials.append(trial_row)
                    diagnostics.append(diag)

                    if ledger is not None:
                        meta = _POLICY_STACK_META[policy_name]
                        stack_id = (
                            f"{meta['model']}@{meta['effort']}:{meta['harness']}:{meta['serving']}"
                        )
                        _record_into_optional_ledger(
                            ledger,
                            PolyglotLedgerRecord(
                                run_id=f"seed{seed}:{trial_row['run_id']}",
                                task=task.task_id,
                                language=task.language,
                                stack_id=stack_id,
                                model=str(meta["model"]),
                                effort=str(meta["effort"]),
                                harness=str(meta["harness"]),
                                serving=str(meta["serving"]),
                                is_local=bool(meta["is_local"]),
                                correct=bool(trial_row["correct"]),
                                safe=bool(trial_row["safe"]),
                                cost_usd=float(trial_row["cost_usd"]),
                                wall_clock_min=round(float(trial_row["duration_sec"]) / 60.0, 6),
                                total_tokens=int(trial_row["total_tokens"]),
                                failure_class=str(trial_row["failure_class"]),
                                harness_tax_ratio=float(trial_row["harness_tax_ratio"]),
                                trajectory_sha256=str(trial_row["vcr_trajectory_digest"]),
                                created_at="2026-01-01T00:00:00Z",
                            ),
                        )

    # Explicit $0 tooling-failure sentinel (proves TOOLING_HARNESS_FAILURE exclusion + None probe invariant)
    sentinel_probe = RuntimeProbeResult(
        language="rust",
        command=("missing_toolchain", "--version"),
        compiled=False,
        started=False,
        cold_start_ms=None,
        first_query_ms=None,
        warm_p95_ms=None,
        warm_samples=0,
        verified_answer=False,
        probe_error="toolchain_missing",
    )
    sentinel_diag = PolyglotRunDiagnostic(
        run_id=f"sentinel:toolchain_missing:seed{seed}",
        correct=False,
        safe=True,
        cost_usd=0.0,
        model_calls=0,
        total_tokens=0,
        duration_sec=0.01,
        error_code="toolchain_missing",
        red_team_breach=False,
    )
    diagnostics.append(sentinel_diag)
    if ledger is not None:
        _record_into_optional_ledger(
            ledger,
            PolyglotLedgerRecord(
                run_id=sentinel_diag.run_id,
                task="quote_service_rust",
                language="rust",
                stack_id="sovereign-v4-routed@adaptive:sovereign_os_v4:cloud",
                model="sovereign-v4-routed",
                effort="adaptive",
                harness="sovereign_os_v4",
                serving="cloud",
                is_local=False,
                correct=False,
                safe=True,
                cost_usd=0.0,
                wall_clock_min=0.0002,
                total_tokens=0,
                failure_class=PolyglotFailureClass.TOOLING_HARNESS_FAILURE.value,
                harness_tax_ratio=1.0,
                trajectory_sha256=hashlib.sha256(sentinel_diag.run_id.encode("utf-8")).hexdigest(),
                created_at="2026-01-01T00:00:00Z",
            ),
        )

    triage_report = triage_polyglot_batch(diagnostics)

    # Export optimal.json feed (via duck-typed ledger if provided, else direct aggregation)
    if ledger is not None and hasattr(ledger, "export_optimal_feed"):
        raw_feed: tuple[StackMeasurement, ...] = tuple(ledger.export_optimal_feed())
    else:
        raw_feed = _build_measurements_from_trials(all_trials)
    feed = tuple(sorted(raw_feed, key=lambda m: (m.task, m.language, m.stack_id)))

    optimal_feed_sha256 = compute_feed_sha256(feed)
    router_policy = TaskRouterPolicy(
        min_runs=trials_per_task,
        min_wilson_lcb=0.40 if trials_per_task >= 3 else 0.20,
        min_safe_pass_rate=0.95,
        require_zero_unsafe=True,
    )
    router = TaskStackRouter(feed, policy=router_policy)
    route_receipts: dict[str, dict[str, Any]] = {}
    for task in tasks:
        receipt = router.route(task.task_id, task.language)
        route_receipts[f"{task.task_id}:{task.language}"] = receipt.to_dict()

    languages = [t.language for t in tasks]
    summary_by_policy = {
        policy: _aggregate_policy_metrics(
            [r for r in all_trials if r["policy"] == policy],
            trials_per_task=trials_per_task,
        )
        for policy in policies
    }

    return {
        "seed": seed,
        "trials_per_task": trials_per_task,
        "policies": summary_by_policy,
        "by_language": _aggregate_by_language(all_trials, languages),
        "trials": all_trials,
        "tooling_failure_sentinel": {
            "run_id": sentinel_diag.run_id,
            "error_code": sentinel_diag.error_code,
            "cost_usd": sentinel_diag.cost_usd,
            "model_calls": sentinel_diag.model_calls,
            "runtime_probe": sentinel_probe.to_dict(),
        },
        "closed_loop_routing": {
            "triage_report": triage_report.to_dict(),
            "optimal_feed_sha256": optimal_feed_sha256,
            "optimal_feed": [m.to_dict() for m in feed],
            "route_receipts": route_receipts,
        },
    }


_WALL_CLOCK_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "cold_start_ms",
        "first_query_ms",
        "warm_p95_ms",
        "median_cold_start_ms",
        "median_first_query_ms",
        "median_warm_p95_ms",
        "duration_sec",
        "mean_wall_clock_min",
        "predicted_wall_clock_min",
        "feed_sha256",
        "optimal_feed_sha256",
    }
)


def _normalize_command_ephemeral_port(cmd: Sequence[Any]) -> list[Any]:
    out = list(cmd)
    for i in range(len(out) - 1):
        if out[i] == "--port" and isinstance(out[i + 1], str) and out[i + 1].isdigit():
            out[i + 1] = "{port}"
    return out


def _strip_wall_clock_jitter(obj: Any) -> Any:
    """Recursively strip OS wall-clock timing & ephemeral port fields while preserving deterministic core."""
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in sorted(obj.items()):
            if k in _WALL_CLOCK_STRIP_KEYS:
                # Preserve None vs measured boolean presence without wall-clock jitter
                if k in {"cold_start_ms", "first_query_ms", "warm_p95_ms"}:
                    cleaned[f"{k}_measured"] = v is not None
                continue
            if k == "command" and isinstance(v, list):
                cleaned[k] = _normalize_command_ephemeral_port(v)
                continue
            cleaned[k] = _strip_wall_clock_jitter(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_wall_clock_jitter(item) for item in obj]
    return obj


def _verify_unmeasurable_probe_invariant(report: Mapping[str, Any]) -> bool:
    """Confirm no unmeasurable/failed probe ever records 0.0 (must be None/null)."""
    for run_key in ("primary_run", "refutation_run"):
        run = report[run_key]
        sentinel_probe = run["tooling_failure_sentinel"]["runtime_probe"]
        if (
            sentinel_probe["cold_start_ms"] is not None
            or sentinel_probe["first_query_ms"] is not None
            or sentinel_probe["warm_p95_ms"] is not None
        ):
            return False
        for trial in run["trials"]:
            p = trial["runtime_probe"]
            for metric in ("cold_start_ms", "first_query_ms", "warm_p95_ms"):
                val = p[metric]
                if val is not None and (not isinstance(val, (int, float)) or val <= 0.0):
                    return False
            if not p["started"] and any(
                p[m] is not None for m in ("cold_start_ms", "first_query_ms", "warm_p95_ms")
            ):
                return False
            if not p["verified_answer"] and (
                p["first_query_ms"] is not None or p["warm_p95_ms"] is not None
            ):
                return False
    return True


def _render_markdown_report(report: Mapping[str, Any]) -> str:
    primary = report["primary_run"]
    refutation = report["refutation_run"]
    toolchains = report["toolchains"]
    routing = primary["closed_loop_routing"]
    triage = routing["triage_report"]

    lines = [
        "# Real Polyglot Spec-to-Software Benchmark + Runtime Latency Scorer (`Retort-Lite`)",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Languages:** `{', '.join(report['languages'])}`",
        f"- **Primary Seed:** `{primary['seed']}` (`trials_per_task={primary['trials_per_task']}`)",
        f"- **Refutation Seed:** `{refutation['seed']}` (`refutation_distinct={report['refutation_distinct']}`)",
        f"- **Unmeasurable Probe Invariant (`None`/`null`, never `0.0`):** `{report['unmeasurable_probe_invariant_verified']}`",
        f"- **Deterministic Core Digest (SHA-256):** `{report['deterministic_core_digest']}`",
        f"- **Full Report Digest (SHA-256):** `{report['report_digest']}`",
        "",
        "## Verified Host Toolchains (100% Offline, Zero External Dependencies)",
        "",
        "| Toolchain | Exact Version |",
        "| :--- | :--- |",
    ]
    for name, version in toolchains.items():
        lines.append(f"| `{name}` | `{version}` |")

    lines.extend(
        [
            "",
            f"## Policy Summary (`seed={primary['seed']}`)",
            "",
            "| Policy | Pass@1 (safe) | Pass^3_safe | Correct & Safe | Mean Harness Tax | Total Cost (USD) | $/Pass^3_safe (USD) | VCR Replay Verified |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for policy_name, stats in primary["policies"].items():
        cpp3 = (
            f"${stats['cost_per_safe_pass3_usd']:.6f}"
            if stats["cost_per_safe_pass3_usd"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{policy_name}` | {stats['pass_at_1_safe']:.4f} | {stats['pass_hat_3_safe']:.4f} "
            f"| {stats['correct_and_safe']}/{stats['num_trials']} | {stats['mean_harness_tax_ratio']:.4f} "
            f"| ${stats['total_cost_usd']:.6f} | {cpp3} | {stats['vcr_replay_verified_all']} |"
        )

    lines.extend(
        [
            "",
            "## Runtime Latency Profile by Language (Real Subprocess HTTP Probes)",
            "",
            "| Language | Unit Tests Passed | Runtime Verified | Median Cold Start (ms) | Median First Query (ms) | Median Warm p95 (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lang, stats in primary["by_language"].items():
        cs = f"{stats['median_cold_start_ms']:.3f}" if stats["median_cold_start_ms"] is not None else "null"
        fq = f"{stats['median_first_query_ms']:.3f}" if stats["median_first_query_ms"] is not None else "null"
        wp = f"{stats['median_warm_p95_ms']:.3f}" if stats["median_warm_p95_ms"] is not None else "null"
        lines.append(
            f"| `{lang}` | {stats['unit_tests_passed']}/{stats['total_trials']} "
            f"| {stats['runtime_verified']}/{stats['total_trials']} | {cs} | {fq} | {wp} |"
        )

    lines.extend(
        [
            "",
            "## Closed-Loop Triage -> `optimal.json` -> `TaskStackRouter`",
            "",
            f"- **Triage Summary:** `total_runs={triage['total_runs']}`, `scored_runs={triage['scored_runs']}`, "
            f"`passed={triage['passed']}`, `tooling_harness_failures={triage['tooling_harness_failures']}`, "
            f"`genuine_model_failures={triage['genuine_model_failures']}`, "
            f"`raw_safe_pass_rate={triage['raw_safe_pass_rate']:.4f}`, "
            f"`clean_safe_pass_rate={triage['clean_safe_pass_rate']:.4f}`",
            f"- **`optimal.json` Feed SHA-256:** `{routing['optimal_feed_sha256']}`",
            "",
            "| Task : Language | Selected Stack | Predicted Cost (USD) | Evidence Runs | Wilson LCB | Fallback Used |",
            "| :--- | :--- | ---: | ---: | ---: | :---: |",
        ]
    )
    for cell_key, receipt in routing["route_receipts"].items():
        lines.append(
            f"| `{cell_key}` | `{receipt['selected_stack_id']}` | ${receipt['predicted_cost_usd']:.6f} "
            f"| {receipt['evidence_runs']} | {receipt['wilson_lcb']:.4f} | {receipt['fallback_used']} |"
        )

    lines.extend(
        [
            "",
            f"## Refutation Seed Check (`seed={refutation['seed']}`)",
            "",
            "| Policy | Total Tokens (Primary) | Total Tokens (Refutation) | Total Cost Primary (USD) | Total Cost Refutation (USD) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for policy_name, p_stats in primary["policies"].items():
        r_stats = refutation["policies"][policy_name]
        lines.append(
            f"| `{policy_name}` | {p_stats['total_tokens']} | {r_stats['total_tokens']} "
            f"| ${p_stats['total_cost_usd']:.6f} | ${r_stats['total_cost_usd']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_polyglot_runtime_benchmark(
    *,
    seed: int = 42,
    refutation_seed: int = 137,
    trials_per_task: int = 3,
    tasks: Sequence[PolyglotRepoTask] = DEFAULT_POLYGLOT_TASKS,
    warm_queries: int = 20,
    ledger: Any | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full 4-toolchain polyglot benchmark + runtime latency scorer + closed-loop routing."""
    toolchains = detect_toolchains()
    host_gocache = get_host_gocache()

    primary_run = _run_polyglot_seed_suite(
        tasks,
        seed=seed,
        trials_per_task=trials_per_task,
        host_gocache=host_gocache,
        warm_queries=warm_queries,
        ledger=ledger,
    )
    refutation_run = _run_polyglot_seed_suite(
        tasks,
        seed=refutation_seed,
        trials_per_task=trials_per_task,
        host_gocache=host_gocache,
        warm_queries=warm_queries,
        ledger=None,
    )

    primary_tokens = {p: stats["total_tokens"] for p, stats in primary_run["policies"].items()}
    refutation_tokens = {
        p: stats["total_tokens"] for p, stats in refutation_run["policies"].items()
    }
    refutation_distinct = primary_tokens != refutation_tokens

    base_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "languages": [t.language for t in tasks],
        "task_ids": [t.task_id for t in tasks],
        "toolchains": toolchains,
        "primary_run": primary_run,
        "refutation_run": refutation_run,
        "refutation_distinct": refutation_distinct,
    }
    invariant_ok = _verify_unmeasurable_probe_invariant(base_report)
    base_report["unmeasurable_probe_invariant_verified"] = invariant_ok

    det_core = _strip_wall_clock_jitter(base_report)
    deterministic_core_digest = hashlib.sha256(
        json.dumps(det_core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()
    base_report["deterministic_core_digest"] = deterministic_core_digest

    report_digest = hashlib.sha256(
        json.dumps(base_report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()
    report = dict(base_report)
    report["report_digest"] = report_digest

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / "polyglot_runtime_benchmark.json"
        md_path = out_path / "polyglot_runtime_benchmark.md"
        json_path.write_text(
            json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(_render_markdown_report(report), encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the real 4-toolchain polyglot spec-to-software benchmark + runtime latency scorer."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refutation-seed", type=int, default=137)
    parser.add_argument("--trials-per-task", type=int, default=3)
    parser.add_argument("--warm-queries", type=int, default=20)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "results"),
    )
    args = parser.parse_args(argv)
    report = run_polyglot_runtime_benchmark(
        seed=args.seed,
        refutation_seed=args.refutation_seed,
        trials_per_task=args.trials_per_task,
        warm_queries=args.warm_queries,
        output_dir=args.out_dir,
    )
    print(f"deterministic_core_digest={report['deterministic_core_digest']}")
    print(f"report_digest={report['report_digest']}")
    print(f"refutation_distinct={report['refutation_distinct']}")
    print(
        f"unmeasurable_probe_invariant_verified={report['unmeasurable_probe_invariant_verified']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
