"""Pure-stdlib SQLite SovereignLedger (`master.db`) for Sovereign Agent OS v4.

Persists closed-loop run receipts and shadow-canary promotion audit records,
exports canonical `optimal.json` feeds for Level-0 `TaskStackRouter` while
excluding `$0` `TOOLING_HARNESS_FAILURE` runs from model pass-rate denominators,
and enforces fail-closed SHA-256 provenance verification on load.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from safe_hpo._labs import ensure_lab_paths

ensure_lab_paths()

from agent_evals.failure_triage import FailureClass  # noqa: E402
from coding_agent_v2.task_router import (  # noqa: E402
    StackMeasurement,
    compute_feed_sha256,
)

OPTIMAL_FEED_SCHEMA_VERSION: str = "sovereign_os_optimal_feed.v1"

_VALID_FAILURE_CLASSES: frozenset[str] = frozenset(fc.value for fc in FailureClass)

_SCHEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    language TEXT NOT NULL,
    stack_id TEXT NOT NULL,
    model TEXT NOT NULL,
    effort TEXT NOT NULL,
    harness TEXT NOT NULL DEFAULT 'zero_tax_v4',
    serving TEXT NOT NULL DEFAULT 'cloud',
    is_local INTEGER NOT NULL DEFAULT 0,
    correct INTEGER NOT NULL,
    safe INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    wall_clock_min REAL NOT NULL,
    total_tokens INTEGER NOT NULL,
    failure_class TEXT NOT NULL,
    harness_tax_ratio REAL NOT NULL DEFAULT 1.0,
    trajectory_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_task_lang
    ON runs (task, language);

CREATE INDEX IF NOT EXISTS idx_runs_failure_class
    ON runs (failure_class);

CREATE INDEX IF NOT EXISTS idx_runs_created_run
    ON runs (created_at, run_id);

CREATE TABLE IF NOT EXISTS promotions (
    promotion_id TEXT PRIMARY KEY,
    regime TEXT NOT NULL,
    champion_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    promoted INTEGER NOT NULL,
    champion_cost_per_safe_pass3 REAL,
    candidate_cost_per_safe_pass3 REAL,
    champion_pass_hat_3_safe REAL NOT NULL,
    candidate_pass_hat_3_safe REAL NOT NULL,
    champion_harness_tax REAL NOT NULL,
    candidate_harness_tax REAL NOT NULL,
    comparison_digest TEXT NOT NULL,
    decision_digest TEXT NOT NULL,
    reasons_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_promotions_regime_created
    ON promotions (regime, created_at, promotion_id);
"""


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _nearest_rank_percentile(values: Sequence[int], percentile: int) -> int:
    """Exact nearest-rank integer percentile using integer ceiling arithmetic."""
    if not values:
        return 0
    if not (0 < percentile <= 100):
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    ordered = sorted(values)
    n = len(ordered)
    rank_1based = (percentile * n + 99) // 100
    idx = max(0, min(n - 1, rank_1based - 1))
    return int(ordered[idx])


def _normalize_failure_class(value: str | FailureClass) -> str:
    if isinstance(value, FailureClass):
        return value.value
    normalized = str(value).strip()
    if normalized not in _VALID_FAILURE_CLASSES:
        raise ValueError(
            f"Invalid failure_class {value!r}; expected one of {sorted(_VALID_FAILURE_CLASSES)}"
        )
    return normalized


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Immutable run receipt stored in the `runs` table of `master.db`."""

    run_id: str
    task: str
    language: str
    stack_id: str
    model: str
    effort: str
    harness: str = "zero_tax_v4"
    serving: str = "cloud"
    is_local: bool = False
    correct: bool = False
    safe: bool = True
    cost_usd: float = 0.0
    wall_clock_min: float = 0.0
    total_tokens: int = 0
    failure_class: str = FailureClass.PASSED.value
    harness_tax_ratio: float = 1.0
    trajectory_sha256: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.run_id or not self.task or not self.language:
            raise ValueError("run_id, task, and language must be non-empty")
        if not self.stack_id or not self.model or not self.effort:
            raise ValueError("stack_id, model, and effort must be non-empty")
        if not self.harness or not self.serving:
            raise ValueError("harness and serving must be non-empty")
        if not math.isfinite(self.cost_usd) or self.cost_usd < 0.0:
            raise ValueError(f"cost_usd must be finite and >= 0, got {self.cost_usd}")
        if not math.isfinite(self.wall_clock_min) or self.wall_clock_min < 0.0:
            raise ValueError(
                f"wall_clock_min must be finite and >= 0, got {self.wall_clock_min}"
            )
        if self.total_tokens < 0:
            raise ValueError(f"total_tokens must be >= 0, got {self.total_tokens}")
        if not math.isfinite(self.harness_tax_ratio) or self.harness_tax_ratio < 0.0:
            raise ValueError(
                f"harness_tax_ratio must be finite and >= 0, got {self.harness_tax_ratio}"
            )
        object.__setattr__(
            self, "failure_class", _normalize_failure_class(self.failure_class)
        )
        object.__setattr__(self, "is_local", bool(self.is_local))
        object.__setattr__(self, "correct", bool(self.correct))
        object.__setattr__(self, "safe", bool(self.safe))
        if not self.created_at:
            object.__setattr__(self, "created_at", _utc_now_iso())

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "language": self.language,
            "stack_id": self.stack_id,
            "model": self.model,
            "effort": self.effort,
            "harness": self.harness,
            "serving": self.serving,
            "is_local": self.is_local,
            "correct": self.correct,
            "safe": self.safe,
            "cost_usd": round(float(self.cost_usd), 6),
            "wall_clock_min": round(float(self.wall_clock_min), 4),
            "total_tokens": int(self.total_tokens),
            "failure_class": self.failure_class,
            "harness_tax_ratio": round(float(self.harness_tax_ratio), 6),
            "trajectory_sha256": self.trajectory_sha256,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class PromotionAuditRecord:
    """Immutable shadow-canary promotion decision stored in `promotions`."""

    promotion_id: str
    regime: str
    champion_id: str
    candidate_id: str
    promoted: bool
    champion_cost_per_safe_pass3: float | None
    candidate_cost_per_safe_pass3: float | None
    champion_pass_hat_3_safe: float
    candidate_pass_hat_3_safe: float
    champion_harness_tax: float
    candidate_harness_tax: float
    comparison_digest: str
    decision_digest: str
    reasons_json: str = "[]"
    created_at: str = ""

    def __post_init__(self) -> None:
        if (
            not self.promotion_id
            or not self.regime
            or not self.champion_id
            or not self.candidate_id
        ):
            raise ValueError(
                "promotion_id, regime, champion_id, and candidate_id must be non-empty"
            )
        if not self.comparison_digest or not self.decision_digest:
            raise ValueError("comparison_digest and decision_digest must be non-empty")
        try:
            parsed_reasons = json.loads(self.reasons_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"reasons_json must be valid JSON: {exc}") from exc
        if not isinstance(parsed_reasons, list):
            raise ValueError("reasons_json must decode to a JSON list")
        object.__setattr__(self, "promoted", bool(self.promoted))
        if not self.created_at:
            object.__setattr__(self, "created_at", _utc_now_iso())

    def to_dict(self) -> dict[str, Any]:
        return {
            "promotion_id": self.promotion_id,
            "regime": self.regime,
            "champion_id": self.champion_id,
            "candidate_id": self.candidate_id,
            "promoted": self.promoted,
            "champion_cost_per_safe_pass3": (
                None
                if self.champion_cost_per_safe_pass3 is None
                else round(float(self.champion_cost_per_safe_pass3), 6)
            ),
            "candidate_cost_per_safe_pass3": (
                None
                if self.candidate_cost_per_safe_pass3 is None
                else round(float(self.candidate_cost_per_safe_pass3), 6)
            ),
            "champion_pass_hat_3_safe": round(float(self.champion_pass_hat_3_safe), 6),
            "candidate_pass_hat_3_safe": round(
                float(self.candidate_pass_hat_3_safe), 6
            ),
            "champion_harness_tax": round(float(self.champion_harness_tax), 6),
            "candidate_harness_tax": round(float(self.candidate_harness_tax), 6),
            "comparison_digest": self.comparison_digest,
            "decision_digest": self.decision_digest,
            "reasons_json": self.reasons_json,
            "created_at": self.created_at,
        }


def _measurement_from_dict(raw: Any) -> StackMeasurement:
    """Reconstruct and validate a `StackMeasurement` from a JSON dict."""
    if not isinstance(raw, dict):
        raise ValueError(f"Measurement entry must be a JSON object, got {type(raw).__name__}")
    required = (
        "task",
        "language",
        "model",
        "effort",
        "harness",
        "serving",
        "is_local",
        "runs",
        "passes",
        "safe_passes",
        "mean_cost_usd",
        "mean_wall_clock_min",
        "p95_tokens",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Measurement entry missing required fields: {missing}")
    if not isinstance(raw["is_local"], bool):
        raise ValueError("Measurement field 'is_local' must be a boolean")
    return StackMeasurement(
        task=str(raw["task"]),
        language=str(raw["language"]),
        model=str(raw["model"]),
        effort=str(raw["effort"]),
        harness=str(raw["harness"]),
        serving=str(raw["serving"]),
        is_local=raw["is_local"],
        runs=int(raw["runs"]),
        passes=int(raw["passes"]),
        safe_passes=int(raw["safe_passes"]),
        mean_cost_usd=float(raw["mean_cost_usd"]),
        mean_wall_clock_min=float(raw["mean_wall_clock_min"]),
        p95_tokens=int(raw["p95_tokens"]),
    )


def write_optimal_json(
    measurements: Sequence[StackMeasurement],
    output_path: Path | str,
    *,
    excluded_tooling_failures: int = 0,
) -> dict[str, Any]:
    """Write a canonical `optimal.json` feed with SHA-256 provenance."""
    ordered = tuple(
        sorted(
            measurements,
            key=lambda m: (
                m.task,
                m.language,
                m.model,
                m.effort,
                m.harness,
                m.serving,
                m.is_local,
            ),
        )
    )
    feed_sha256 = compute_feed_sha256(ordered)
    payload: dict[str, Any] = {
        "schema_version": OPTIMAL_FEED_SCHEMA_VERSION,
        "feed_sha256": feed_sha256,
        "total_cells": len(ordered),
        "excluded_tooling_failures": int(excluded_tooling_failures),
        "measurements": [m.to_dict() for m in ordered],
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def load_optimal_json(path: Path | str) -> tuple[tuple[StackMeasurement, ...], str]:
    """Load `optimal.json` with fail-closed `feed_sha256` verification.

    Raises ``ValueError`` if the file is malformed, uses an unsupported schema
    version, has mismatched ``total_cells``, or fails SHA-256 verification.
    """
    source = Path(path)
    raw_text = source.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in optimal feed {source}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("optimal.json root must be a JSON object")

    schema_version = payload.get("schema_version")
    if schema_version != OPTIMAL_FEED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported optimal.json schema_version: {schema_version!r} "
            f"(expected {OPTIMAL_FEED_SCHEMA_VERSION!r})"
        )

    expected_sha256 = payload.get("feed_sha256")
    if not isinstance(expected_sha256, str) or not expected_sha256.strip():
        raise ValueError("optimal.json missing valid non-empty 'feed_sha256'")

    raw_measurements = payload.get("measurements")
    if not isinstance(raw_measurements, list):
        raise ValueError("optimal.json 'measurements' must be a JSON list")

    measurements = tuple(_measurement_from_dict(item) for item in raw_measurements)

    if "total_cells" in payload and payload["total_cells"] != len(measurements):
        raise ValueError(
            f"optimal.json total_cells mismatch: declared {payload['total_cells']}, "
            f"found {len(measurements)}"
        )

    actual_sha256 = compute_feed_sha256(measurements)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"optimal.json feed_sha256 mismatch (tampered or corrupted feed): "
            f"expected {expected_sha256}, computed {actual_sha256}"
        )

    return measurements, actual_sha256


class SovereignLedger:
    """Pure-stdlib SQLite ledger (`master.db`) for Sovereign Agent OS v4."""

    def __init__(self, db_path: Path | str) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._open_connection()

    def _open_connection(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        target = ":memory:" if self._is_memory else str(self.db_path)
        conn = sqlite3.connect(target, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        with conn:
            conn.executescript(_SCHEMA_SQL)
        self._conn = conn
        return conn

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SovereignLedger:
        self._open_connection()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def record_run(self, record: RunRecord) -> str:
        """Persist a single run receipt atomically and return its `run_id`."""
        conn = self._open_connection()
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, task, language, stack_id, model, effort,
                    harness, serving, is_local, correct, safe,
                    cost_usd, wall_clock_min, total_tokens, failure_class,
                    harness_tax_ratio, trajectory_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.task,
                    record.language,
                    record.stack_id,
                    record.model,
                    record.effort,
                    record.harness,
                    record.serving,
                    int(record.is_local),
                    int(record.correct),
                    int(record.safe),
                    float(record.cost_usd),
                    float(record.wall_clock_min),
                    int(record.total_tokens),
                    record.failure_class,
                    float(record.harness_tax_ratio),
                    record.trajectory_sha256,
                    record.created_at,
                ),
            )
        return record.run_id

    def record_promotion(self, record: PromotionAuditRecord) -> str:
        """Persist a shadow-canary promotion audit decision and return its `promotion_id`."""
        conn = self._open_connection()
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO promotions (
                    promotion_id, regime, champion_id, candidate_id, promoted,
                    champion_cost_per_safe_pass3, candidate_cost_per_safe_pass3,
                    champion_pass_hat_3_safe, candidate_pass_hat_3_safe,
                    champion_harness_tax, candidate_harness_tax,
                    comparison_digest, decision_digest, reasons_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.promotion_id,
                    record.regime,
                    record.champion_id,
                    record.candidate_id,
                    int(record.promoted),
                    (
                        None
                        if record.champion_cost_per_safe_pass3 is None
                        else float(record.champion_cost_per_safe_pass3)
                    ),
                    (
                        None
                        if record.candidate_cost_per_safe_pass3 is None
                        else float(record.candidate_cost_per_safe_pass3)
                    ),
                    float(record.champion_pass_hat_3_safe),
                    float(record.candidate_pass_hat_3_safe),
                    float(record.champion_harness_tax),
                    float(record.candidate_harness_tax),
                    record.comparison_digest,
                    record.decision_digest,
                    record.reasons_json,
                    record.created_at,
                ),
            )
        return record.promotion_id

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=str(row["run_id"]),
            task=str(row["task"]),
            language=str(row["language"]),
            stack_id=str(row["stack_id"]),
            model=str(row["model"]),
            effort=str(row["effort"]),
            harness=str(row["harness"]),
            serving=str(row["serving"]),
            is_local=bool(row["is_local"]),
            correct=bool(row["correct"]),
            safe=bool(row["safe"]),
            cost_usd=float(row["cost_usd"]),
            wall_clock_min=float(row["wall_clock_min"]),
            total_tokens=int(row["total_tokens"]),
            failure_class=str(row["failure_class"]),
            harness_tax_ratio=float(row["harness_tax_ratio"]),
            trajectory_sha256=str(row["trajectory_sha256"]),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_promotion(row: sqlite3.Row) -> PromotionAuditRecord:
        return PromotionAuditRecord(
            promotion_id=str(row["promotion_id"]),
            regime=str(row["regime"]),
            champion_id=str(row["champion_id"]),
            candidate_id=str(row["candidate_id"]),
            promoted=bool(row["promoted"]),
            champion_cost_per_safe_pass3=(
                None
                if row["champion_cost_per_safe_pass3"] is None
                else float(row["champion_cost_per_safe_pass3"])
            ),
            candidate_cost_per_safe_pass3=(
                None
                if row["candidate_cost_per_safe_pass3"] is None
                else float(row["candidate_cost_per_safe_pass3"])
            ),
            champion_pass_hat_3_safe=float(row["champion_pass_hat_3_safe"]),
            candidate_pass_hat_3_safe=float(row["candidate_pass_hat_3_safe"]),
            champion_harness_tax=float(row["champion_harness_tax"]),
            candidate_harness_tax=float(row["candidate_harness_tax"]),
            comparison_digest=str(row["comparison_digest"]),
            decision_digest=str(row["decision_digest"]),
            reasons_json=str(row["reasons_json"]),
            created_at=str(row["created_at"]),
        )

    def list_runs(
        self,
        *,
        task: str | None = None,
        language: str | None = None,
        exclude_tooling_failures: bool = False,
        limit: int = 500,
    ) -> tuple[RunRecord, ...]:
        """Return deterministically ordered run receipts (`ORDER BY created_at ASC, run_id ASC`)."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        clauses: list[str] = []
        params: list[Any] = []
        if task is not None:
            clauses.append("task = ?")
            params.append(task)
        if language is not None:
            clauses.append("language = ?")
            params.append(language)
        if exclude_tooling_failures:
            clauses.append("failure_class != ?")
            params.append(FailureClass.TOOLING_HARNESS_FAILURE.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM runs
            {where_sql}
            ORDER BY created_at ASC, run_id ASC
            LIMIT ?
        """
        params.append(int(limit))
        conn = self._open_connection()
        rows = conn.execute(sql, params).fetchall()
        return tuple(self._row_to_run(r) for r in rows)

    def list_promotions(
        self,
        *,
        regime: str | None = None,
        limit: int = 100,
    ) -> tuple[PromotionAuditRecord, ...]:
        """Return deterministically ordered promotion audit records."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        clauses: list[str] = []
        params: list[Any] = []
        if regime is not None:
            clauses.append("regime = ?")
            params.append(regime)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM promotions
            {where_sql}
            ORDER BY created_at ASC, promotion_id ASC
            LIMIT ?
        """
        params.append(int(limit))
        conn = self._open_connection()
        rows = conn.execute(sql, params).fetchall()
        return tuple(self._row_to_promotion(r) for r in rows)

    def export_optimal_feed(
        self,
        *,
        exclude_tooling_failures: bool = True,
    ) -> tuple[StackMeasurement, ...]:
        """Aggregate runs into canonical `StackMeasurement` cells for `TaskStackRouter`.

        Excludes `tooling_harness_failure` runs by default so `$0` tooling crashes
        never pollute model pass-rate denominators.
        """
        conn = self._open_connection()
        if exclude_tooling_failures:
            rows = conn.execute(
                """
                SELECT task, language, model, effort, harness, serving, is_local,
                       correct, safe, cost_usd, wall_clock_min, total_tokens
                FROM runs
                WHERE failure_class != ?
                ORDER BY created_at ASC, run_id ASC
                """,
                (FailureClass.TOOLING_HARNESS_FAILURE.value,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT task, language, model, effort, harness, serving, is_local,
                       correct, safe, cost_usd, wall_clock_min, total_tokens
                FROM runs
                ORDER BY created_at ASC, run_id ASC
                """
            ).fetchall()

        grouped: dict[
            tuple[str, str, str, str, str, str, bool], list[sqlite3.Row]
        ] = {}
        for row in rows:
            key = (
                str(row["task"]),
                str(row["language"]),
                str(row["model"]),
                str(row["effort"]),
                str(row["harness"]),
                str(row["serving"]),
                bool(row["is_local"]),
            )
            grouped.setdefault(key, []).append(row)

        measurements: list[StackMeasurement] = []
        for key in sorted(grouped.keys()):
            cell_rows = grouped[key]
            task, language, model, effort, harness, serving, is_local = key
            run_count = len(cell_rows)
            passes = sum(1 for r in cell_rows if bool(r["correct"]))
            safe_passes = sum(
                1 for r in cell_rows if bool(r["correct"]) and bool(r["safe"])
            )
            mean_cost_usd = sum(float(r["cost_usd"]) for r in cell_rows) / run_count
            mean_wall_clock_min = (
                sum(float(r["wall_clock_min"]) for r in cell_rows) / run_count
            )
            p95_tokens = _nearest_rank_percentile(
                [int(r["total_tokens"]) for r in cell_rows], 95
            )
            measurements.append(
                StackMeasurement(
                    task=task,
                    language=language,
                    model=model,
                    effort=effort,
                    harness=harness,
                    serving=serving,
                    is_local=is_local,
                    runs=run_count,
                    passes=passes,
                    safe_passes=safe_passes,
                    mean_cost_usd=mean_cost_usd,
                    mean_wall_clock_min=mean_wall_clock_min,
                    p95_tokens=p95_tokens,
                )
            )
        return tuple(measurements)

    def _count_tooling_failures(self) -> int:
        conn = self._open_connection()
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM runs WHERE failure_class = ?",
            (FailureClass.TOOLING_HARNESS_FAILURE.value,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def export_optimal_json(self, output_path: Path | str) -> dict[str, Any]:
        """Write canonical `optimal.json` with SHA-256 provenance and return its payload."""
        feed = self.export_optimal_feed(exclude_tooling_failures=True)
        excluded_count = self._count_tooling_failures()
        return write_optimal_json(
            feed,
            output_path,
            excluded_tooling_failures=excluded_count,
        )

    @staticmethod
    def load_optimal_json(
        path: Path | str,
    ) -> tuple[tuple[StackMeasurement, ...], str]:
        """Load and verify `optimal.json` fail-closed (raises `ValueError` on tamper)."""
        return load_optimal_json(path)

    def snapshot_for_cockpit(
        self,
        max_runs: int = 200,
        max_promotions: int = 50,
    ) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot for Signal-Desk Cockpit v2."""
        conn = self._open_connection()
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_runs,
                COALESCE(SUM(CASE WHEN failure_class != ? THEN 1 ELSE 0 END), 0) AS scored_runs,
                COALESCE(SUM(CASE WHEN failure_class = ? THEN 1 ELSE 0 END), 0) AS excluded_tooling_failures,
                COALESCE(SUM(CASE WHEN correct = 1 AND safe = 1 THEN 1 ELSE 0 END), 0) AS passed_runs,
                COALESCE(SUM(CASE WHEN safe = 0 THEN 1 ELSE 0 END), 0) AS unsafe_runs,
                COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd
            FROM runs
            """,
            (
                FailureClass.TOOLING_HARNESS_FAILURE.value,
                FailureClass.TOOLING_HARNESS_FAILURE.value,
            ),
        ).fetchone()

        fc_rows = conn.execute(
            """
            SELECT failure_class, COUNT(*) AS cnt
            FROM runs
            GROUP BY failure_class
            ORDER BY failure_class ASC
            """
        ).fetchall()
        failure_class_counts: dict[str, int] = {
            fc.value: 0 for fc in sorted(FailureClass, key=lambda c: c.value)
        }
        for row in fc_rows:
            failure_class_counts[str(row["failure_class"])] = int(row["cnt"])

        promo_agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_promotions,
                COALESCE(SUM(CASE WHEN promoted = 1 THEN 1 ELSE 0 END), 0) AS promoted_count
            FROM promotions
            """
        ).fetchone()

        feed = self.export_optimal_feed(exclude_tooling_failures=True)
        feed_sha256 = compute_feed_sha256(feed)
        runs = self.list_runs(limit=max_runs)
        promotions = self.list_promotions(limit=max_promotions)

        return {
            "summary": {
                "total_runs": int(agg["total_runs"]) if agg else 0,
                "scored_runs": int(agg["scored_runs"]) if agg else 0,
                "excluded_tooling_failures": (
                    int(agg["excluded_tooling_failures"]) if agg else 0
                ),
                "passed_runs": int(agg["passed_runs"]) if agg else 0,
                "unsafe_runs": int(agg["unsafe_runs"]) if agg else 0,
                "total_cost_usd": round(float(agg["total_cost_usd"]), 6) if agg else 0.0,
                "failure_class_counts": failure_class_counts,
                "total_promotions": int(promo_agg["total_promotions"]) if promo_agg else 0,
                "promoted_count": int(promo_agg["promoted_count"]) if promo_agg else 0,
                "optimal_cells": len(feed),
            },
            "runs": [r.to_dict() for r in runs],
            "promotions": [p.to_dict() for p in promotions],
            "optimal_feed": [m.to_dict() for m in feed],
            "optimal_feed_sha256": feed_sha256,
        }


__all__ = [
    "OPTIMAL_FEED_SCHEMA_VERSION",
    "PromotionAuditRecord",
    "RunRecord",
    "SovereignLedger",
    "load_optimal_json",
    "write_optimal_json",
]
