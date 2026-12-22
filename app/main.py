"""FastAPI backend for Sovereign Agent OS."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.audit import audit_logger
from app.data_access import (
    check_master_db_health,
    evaluate_what_if,
    get_atlas_payload,
    get_ledger_snapshot,
)
from app.run_manager import run_manager
from app.security import Principal, get_auth_mode, require_role

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Sovereign Agent OS",
    version=__version__,
    description=(
        "Full-stack Sovereign Agent OS control plane wired to pure-stdlib coding_agent_v2, "
        "read-only master.db, and verified benchmark artifacts."
    ),
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sanitize_non_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_non_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    _ = request
    sanitized = jsonable_encoder(_sanitize_non_finite(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": sanitized})


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class CreateRunRequest(BaseModel):
    scenario: str = Field(default="epoch3_certified_fix")
    task: str | None = Field(default=None)


class ApproveHunkRequest(BaseModel):
    hunk_id: str | None = Field(default=None)
    action: str = Field(default="approve", description="approve | reject | edit | apply")
    note: str = Field(default="")
    edited_lines: list[str] | None = Field(default=None)
    apply_now: bool = Field(default=False)


class WhatIfRequest(BaseModel):
    max_wall_clock_min: float = Field(default=15.0, ge=0.1, le=240.0)
    min_sample_runs: int = Field(default=1, ge=0, le=1000)
    max_budget_usd: float = Field(default=2.0, ge=0.001, le=100.0)
    strict_safety: bool = Field(default=True)
    monthly_runs: int = Field(default=10000, ge=1, le=100_000_000)
    baseline_arm_id: str | None = Field(default=None)


# ---------------------------------------------------------------------------
# UI & Health
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path), media_type="text/html")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    db_health = check_master_db_health()
    return {
        "status": "ok",
        "version": __version__,
        "auth_mode": get_auth_mode(),
        "master_db_journal_mode": db_health["journal_mode"],
        "wal_sidecars": db_health["wal_sidecars"],
        "read_only_mode": db_health["read_only_mode"],
        "active_runs": len(run_manager.list_runs()),
        "scenarios": run_manager.list_scenarios(),
    }


# ---------------------------------------------------------------------------
# Live Run Studio, Swimlane, SSE Streaming, and Diff Approval Queue
# ---------------------------------------------------------------------------


@app.post("/api/runs")
def api_create_run(
    body: CreateRunRequest,
    principal: Principal = Depends(require_role("operator")),
) -> dict[str, Any]:
    return run_manager.create_run(
        scenario=body.scenario,
        task=body.task,
        actor=principal.actor,
        role=principal.role,
    )


@app.get("/api/runs")
def api_list_runs(
    principal: Principal = Depends(require_role("viewer")),
) -> dict[str, Any]:
    _ = principal
    return {
        "runs": run_manager.list_runs(),
        "scenarios": run_manager.list_scenarios(),
    }


@app.get("/api/runs/{run_id}/swimlane")
def api_get_swimlane(
    run_id: str,
    include_noise: bool = Query(default=True),
    principal: Principal = Depends(require_role("viewer")),
) -> dict[str, Any]:
    _ = principal
    payload = run_manager.get_swimlane_payload(run_id, include_noise=include_noise)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return payload


@app.get("/api/runs/{run_id}/stream")
def api_stream_run(
    run_id: str,
    principal: Principal = Depends(require_role("viewer")),
) -> StreamingResponse:
    _ = principal
    managed = run_manager.get_run(run_id)
    if managed is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    events = list(managed.sse_events)

    def _event_generator() -> Iterator[str]:
        for idx, ev in enumerate(events, start=1):
            ev_name = ev["event"]
            ev_data = json.dumps(ev["data"], separators=(",", ":"))
            yield f"id: {idx}\nevent: {ev_name}\ndata: {ev_data}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs/{run_id}/approve")
def api_approve_hunk(
    run_id: str,
    body: ApproveHunkRequest,
    principal: Principal = Depends(require_role("operator")),
) -> dict[str, Any]:
    try:
        return run_manager.review_hunk(
            run_id=run_id,
            hunk_id=body.hunk_id,
            action=body.action,
            note=body.note,
            edited_lines=body.edited_lines,
            apply_now=body.apply_now,
            actor=principal.actor,
            role=principal.role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Atlas, Read-Only Ledger, What-If ROI, and Audit Export
# ---------------------------------------------------------------------------


@app.get("/api/atlas")
def api_get_atlas(
    principal: Principal = Depends(require_role("viewer")),
) -> dict[str, Any]:
    _ = principal
    return get_atlas_payload()


@app.get("/api/ledger")
def api_get_ledger(
    limit: int = Query(default=50, ge=1, le=500),
    stack_id: str | None = Query(default=None),
    language: str | None = Query(default=None),
    principal: Principal = Depends(require_role("viewer")),
) -> dict[str, Any]:
    _ = principal
    return get_ledger_snapshot(limit=limit, stack_id=stack_id, language=language)


@app.post("/api/what-if")
def api_what_if(
    body: WhatIfRequest,
    principal: Principal = Depends(require_role("operator")),
) -> dict[str, Any]:
    _ = principal
    return evaluate_what_if(body.model_dump())


@app.get("/api/audit/export")
def api_audit_export(
    format: str = Query(default="json", pattern="^(json|csv)$"),
    principal: Principal = Depends(require_role("admin")),
) -> Any:
    _ = principal
    if format == "csv":
        csv_body = audit_logger.export_csv()
        return PlainTextResponse(
            content=csv_body,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="sovereign_audit_chain.csv"'},
        )
    return audit_logger.export_json()
