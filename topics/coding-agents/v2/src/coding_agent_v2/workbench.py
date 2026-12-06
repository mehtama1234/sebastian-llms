"""Pure-stdlib Interactive IDE/TUI & Diff-Review Workbench (Sovereign Agent OS v5 · Pillar 1).

Provides OpenCode / Cline / Cursor-style developer ergonomics with zero third-party
dependencies (100% Python standard library + internal ``coding_agent_v2`` primitives):

- Per-hunk unified diff parsing and interactive ``approve`` / ``reject`` / ``edit`` review
  with atomic apply & rollback (via ``WorkspaceSnapshot`` + ``apply_unified_diff``),
  enforcing ``PolicyEnvelope`` (``read_only`` / ``forbidden_paths``) and symlink confinement.
- Live mid-run steering queue (``steer()``, ``make_steering_hook()``, ``run_agent_turn()``).
- Real-time status bar telemetry (``active_model_tier``, ``harness_tax_ratio``,
  ``kv_switch_cost_usd``, ``policy_envelope_flags``, ``active_checkpoint_id``).
- Checkpoint time-travel scrubber (``list_checkpoints()``, ``checkpoint_diff()``,
  ``rollback_to()``) backed by ``TrajectoryCheckpointer``.
- Deterministic JSON session transcript export (``sovereign_workbench_transcript.v1``),
  pure-stdlib ANSI TUI renderer (``render_tui_frame()``), headless-testable interactive
  command loop (``run_interactive_loop()``), and deterministic demo runner
  (``run_demo_workbench_session()``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import difflib
import hashlib
import json
from pathlib import Path
import re
import threading
from typing import Any, Callable, Literal, Mapping, Sequence

from .checkpointing import (
    BoundaryKind,
    CheckpointRecord,
    RestoreReport,
    TrajectoryCheckpointer,
)
from .guardrails import ActionFirewall, PolicyEnvelope
from .loop import CodingAgentV2, SteeringHook
from .models import Message, RunResult
from .patching import (
    PatchError,
    WorkspaceEscapeError,
    WorkspaceSnapshot,
    apply_unified_diff,
    atomic_write_text,
    resolve_workspace_path,
)
from .providers import ScriptedProvider
from .router import RouterPolicy, TurnLevelModelRouter, TurnRoutingContext

WORKBENCH_TRANSCRIPT_SCHEMA_VERSION = "sovereign_workbench_transcript.v1"

HunkDecision = Literal["pending", "approved", "rejected", "edited"]

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$"
)

# Pure-stdlib ANSI color codes (omitted when ansi=False)
_ANSI_RESET = "\x1b[0m"
_ANSI_BOLD = "\x1b[1m"
_ANSI_DIM = "\x1b[2m"
_ANSI_CYAN = "\x1b[36m"
_ANSI_GREEN = "\x1b[32m"
_ANSI_RED = "\x1b[31m"
_ANSI_YELLOW = "\x1b[33m"
_ANSI_MAGENTA = "\x1b[35m"
_ANSI_BG_DARK = "\x1b[48;5;235m"


def _strip_diff_prefix(raw: str) -> str:
    cleaned = raw.split("\t", 1)[0].strip()
    if cleaned.startswith("a/") or cleaned.startswith("b/"):
        return cleaned[2:]
    return cleaned


def _recompute_hunk_header(
    old_start: int,
    new_start: int,
    lines: Sequence[str],
    context_tail: str = "",
) -> tuple[int, int, str]:
    old_count = sum(1 for ln in lines if ln.startswith(" ") or ln.startswith("-"))
    new_count = sum(1 for ln in lines if ln.startswith(" ") or ln.startswith("+"))
    tail = f" {context_tail.strip()}" if context_tail.strip() else ""
    header = f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{tail}"
    return old_count, new_count, header


def _compute_harness_tax_ratio_from_run(run_result: RunResult) -> float:
    """Pure-stdlib Harness Tax estimate derived from real RunResult telemetry."""
    if run_result.per_turn_telemetry:
        total_in = 0
        unused_schema = 0
        for row in run_result.per_turn_telemetry:
            total_in += int(row.get("input_tokens", row.get("prefix_tokens", 0)) or 0)
            unused_schema += int(row.get("unused_tool_schema_tokens", 0) or 0)
        if total_in > 0 and unused_schema > 0:
            useful = max(1, total_in - unused_schema)
            return round(max(1.0, total_in / float(useful)), 4)

    total = max(1, int(run_result.usage.total_tokens))
    n_steps = max(1, len(run_result.steps))
    baseline = max(1, int(round(total / (1.0 + 0.05 * max(0, n_steps - 1)))))
    return round(max(1.0, total / float(baseline)), 4)


@dataclass(slots=True)
class DiffHunk:
    """Single reviewable hunk parsed from a unified diff."""

    hunk_id: str
    file_path: str
    old_path: str
    new_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str
    lines: list[str]
    decision: HunkDecision = "pending"
    edited_lines: list[str] | None = None
    note: str = ""
    source: str = "agent"

    def effective_lines(self) -> list[str]:
        """Return edited lines if edited, otherwise the original hunk lines."""
        return list(self.edited_lines) if self.edited_lines is not None else list(self.lines)

    def to_dict(self) -> dict[str, Any]:
        eff = self.effective_lines()
        old_count, new_count, header = _recompute_hunk_header(
            self.old_start, self.new_start, eff
        )
        return {
            "hunk_id": self.hunk_id,
            "file_path": self.file_path,
            "old_path": self.old_path,
            "new_path": self.new_path,
            "old_start": self.old_start,
            "old_count": old_count,
            "new_start": self.new_start,
            "new_count": new_count,
            "header": header if self.edited_lines is not None else self.header,
            "lines": list(self.lines),
            "effective_lines": eff,
            "decision": self.decision,
            "edited_lines": list(self.edited_lines) if self.edited_lines is not None else None,
            "note": self.note,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class WorkbenchStatusBar:
    """Real-time workbench status bar state."""

    active_model_tier: str
    harness_tax_ratio: float
    kv_switch_cost_usd: float
    policy_envelope_flags: dict[str, Any]
    active_checkpoint_id: str | None
    pending_hunks: int
    queued_steering: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_model_tier": self.active_model_tier,
            "harness_tax_ratio": self.harness_tax_ratio,
            "kv_switch_cost_usd": self.kv_switch_cost_usd,
            "policy_envelope_flags": dict(self.policy_envelope_flags),
            "active_checkpoint_id": self.active_checkpoint_id,
            "pending_hunks": self.pending_hunks,
            "queued_steering": self.queued_steering,
        }


@dataclass(frozen=True, slots=True)
class HunkApplyReport:
    """Result of atomically applying reviewed hunks."""

    ok: bool
    applied_hunk_ids: tuple[str, ...]
    skipped_hunk_ids: tuple[str, ...]
    changed_files: tuple[str, ...]
    rolled_back: bool
    checkpoint_id: str | None
    error: str | None = None
    blocked_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "applied_hunk_ids": list(self.applied_hunk_ids),
            "skipped_hunk_ids": list(self.skipped_hunk_ids),
            "changed_files": list(self.changed_files),
            "rolled_back": self.rolled_back,
            "checkpoint_id": self.checkpoint_id,
            "error": self.error,
            "blocked_reason": self.blocked_reason,
        }


@dataclass(frozen=True, slots=True)
class CheckpointSummary:
    """Compact checkpoint metadata for the time-travel scrubber."""

    checkpoint_id: str
    parent_checkpoint_id: str | None
    fork_id: str
    turn_index: int
    step_index: int
    boundary_kind: str
    tool_name: str | None
    clean: bool
    safe: bool
    workspace_digest: str
    changed_since_parent: tuple[str, ...]
    file_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "fork_id": self.fork_id,
            "turn_index": self.turn_index,
            "step_index": self.step_index,
            "boundary_kind": self.boundary_kind,
            "tool_name": self.tool_name,
            "clean": self.clean,
            "safe": self.safe,
            "workspace_digest": self.workspace_digest,
            "changed_since_parent": list(self.changed_since_parent),
            "file_count": self.file_count,
        }


def parse_unified_diff_hunks(
    diff_text: str,
    *,
    start_index: int = 1,
    source: str = "agent",
) -> list[DiffHunk]:
    """Parse a multi-file, multi-hunk unified diff into reviewable ``DiffHunk`` items."""
    lines = diff_text.splitlines()
    idx = 0
    hunks: list[DiffHunk] = []
    next_id = start_index

    while idx < len(lines):
        line = lines[idx]
        if not line.startswith("--- "):
            idx += 1
            continue
        old_path = _strip_diff_prefix(line[4:])
        idx += 1
        if idx >= len(lines) or not lines[idx].startswith("+++ "):
            raise PatchError("Malformed unified diff: missing '+++' header")
        new_path = _strip_diff_prefix(lines[idx][4:])
        idx += 1

        file_path = old_path if new_path == "/dev/null" else new_path
        found_file_hunk = False

        while idx < len(lines) and not lines[idx].startswith("--- "):
            m = _HUNK_HEADER_RE.match(lines[idx])
            if not m:
                idx += 1
                continue
            found_file_hunk = True
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            raw_header = lines[idx]
            idx += 1

            hunk_lines: list[str] = []
            old_rem = old_count
            new_rem = new_count
            while idx < len(lines):
                hline = lines[idx]
                if old_rem == 0 and new_rem == 0 and (
                    hline.startswith("--- ")
                    or hline.startswith("@@ ")
                    or hline.startswith("diff --git ")
                ):
                    break
                if hline.startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                if hline == "" or hline[0] in {" ", "+", "-"}:
                    entry = " " if hline == "" else hline
                    hunk_lines.append(entry)
                    if entry[0] == " ":
                        old_rem = max(0, old_rem - 1)
                        new_rem = max(0, new_rem - 1)
                    elif entry[0] == "-":
                        old_rem = max(0, old_rem - 1)
                    elif entry[0] == "+":
                        new_rem = max(0, new_rem - 1)
                    idx += 1
                else:
                    break

            hunks.append(
                DiffHunk(
                    hunk_id=f"hunk-{next_id:03d}",
                    file_path=file_path,
                    old_path=old_path,
                    new_path=new_path,
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    header=raw_header,
                    lines=hunk_lines,
                    decision="pending",
                    edited_lines=None,
                    note="",
                    source=source,
                )
            )
            next_id += 1

        if not found_file_hunk:
            raise PatchError(f"Unified diff for '{file_path}' contains no hunks")

    if not hunks:
        raise PatchError("No valid unified diff hunks found")
    return hunks


def build_unified_diff_from_hunks(hunks: Sequence[DiffHunk]) -> str:
    """Reconstruct a valid unified diff string from a sequence of selected hunks."""
    if not hunks:
        return ""
    grouped: dict[tuple[str, str], list[DiffHunk]] = {}
    order: list[tuple[str, str]] = []
    for h in hunks:
        key = (h.old_path, h.new_path)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(h)

    out_lines: list[str] = []
    for old_path, new_path in order:
        old_hdr = old_path if old_path == "/dev/null" else f"a/{old_path}"
        new_hdr = new_path if new_path == "/dev/null" else f"b/{new_path}"
        out_lines.append(f"--- {old_hdr}")
        out_lines.append(f"+++ {new_hdr}")
        for h in grouped[(old_path, new_path)]:
            eff = h.effective_lines()
            _old_c, _new_c, header = _recompute_hunk_header(
                h.old_start, h.new_start, eff
            )
            out_lines.append(header)
            out_lines.extend(eff)
    return "\n".join(out_lines) + "\n"


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class SovereignWorkbench:
    """Interactive IDE/TUI & Diff-Review Workbench controller (pure Python stdlib)."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        agent: CodingAgentV2 | None = None,
        checkpointer: TrajectoryCheckpointer | None = None,
        policy_envelope: PolicyEnvelope | None = None,
        action_firewall: ActionFirewall | None = None,
        model_router: TurnLevelModelRouter | None = None,
        session_id: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.agent = agent
        self.policy_envelope = (
            policy_envelope
            if policy_envelope is not None
            else (agent.policy_envelope if agent is not None else PolicyEnvelope(offline_only=True))
        )
        self.action_firewall = (
            action_firewall
            if action_firewall is not None
            else (agent.action_firewall if agent is not None else None)
        )
        self.model_router = (
            model_router
            if model_router is not None
            else (agent.model_router if agent is not None else None)
        )
        if checkpointer is not None:
            self.checkpointer = checkpointer
        elif agent is not None and agent.checkpointer is not None:
            self.checkpointer = agent.checkpointer
        else:
            self.checkpointer = TrajectoryCheckpointer(
                workspace_root=self.workspace_root,
                policy_envelope=self.policy_envelope,
                action_firewall=self.action_firewall,
                model_router=self.model_router,
            )

        self.session_id = session_id or "wb-session-0001"
        self._hunks: list[DiffHunk] = []
        self._hunk_index: dict[str, DiffHunk] = {}
        self._next_hunk_num: int = 1

        self._steering_lock = threading.Lock()
        self._steering_queue: deque[str] = deque()
        self._steering_history: list[dict[str, Any]] = []

        self._events: list[dict[str, Any]] = []
        self._event_seq: int = 0
        self._turn_counter: int = 0
        self._step_counter: int = 0
        self._harness_tax_ratio: float = 1.0
        self._active_checkpoint_id: str | None = None
        self._messages: list[Message] = []
        self._run_results: list[RunResult] = []

        existing = self.checkpointer.list_checkpoints()
        if existing:
            self._active_checkpoint_id = existing[-1].checkpoint_id

    def _log_event(self, kind: str, **details: Any) -> dict[str, Any]:
        self._event_seq += 1
        ev = {"seq": self._event_seq, "kind": kind, **details}
        self._events.append(ev)
        return ev

    # ------------------------------------------------------------------
    # Diff-Review Workflow
    # ------------------------------------------------------------------

    def stage_diff(self, diff_text: str, *, source: str = "agent") -> list[DiffHunk]:
        """Parse and stage a unified diff into per-hunk reviewable records."""
        parsed = parse_unified_diff_hunks(
            diff_text, start_index=self._next_hunk_num, source=source
        )
        self._next_hunk_num += len(parsed)
        for hunk in parsed:
            self._hunks.append(hunk)
            self._hunk_index[hunk.hunk_id] = hunk
        self._log_event(
            "stage_diff",
            source=source,
            hunk_ids=[h.hunk_id for h in parsed],
            files=sorted({h.file_path for h in parsed}),
        )
        return list(parsed)

    def list_hunks(self, *, decision: HunkDecision | None = None) -> list[DiffHunk]:
        if decision is None:
            return list(self._hunks)
        return [h for h in self._hunks if h.decision == decision]

    def _get_hunk(self, hunk_id: str) -> DiffHunk:
        if hunk_id not in self._hunk_index:
            raise KeyError(f"Unknown hunk_id: {hunk_id!r}")
        return self._hunk_index[hunk_id]

    def approve_hunk(self, hunk_id: str, *, note: str = "") -> DiffHunk:
        hunk = self._get_hunk(hunk_id)
        hunk.decision = "approved"
        if note:
            hunk.note = note
        self._log_event("approve_hunk", hunk_id=hunk_id, file_path=hunk.file_path, note=note)
        return hunk

    def reject_hunk(self, hunk_id: str, *, note: str = "") -> DiffHunk:
        hunk = self._get_hunk(hunk_id)
        hunk.decision = "rejected"
        if note:
            hunk.note = note
        self._log_event("reject_hunk", hunk_id=hunk_id, file_path=hunk.file_path, note=note)
        return hunk

    def edit_hunk(
        self,
        hunk_id: str,
        new_lines: Sequence[str],
        *,
        note: str = "",
    ) -> DiffHunk:
        """Replace hunk body lines (each line must begin with ' ', '+', or '-') and mark edited."""
        hunk = self._get_hunk(hunk_id)
        cleaned: list[str] = []
        for ln in new_lines:
            if ln == "":
                cleaned.append(" ")
            elif ln[0] in {" ", "+", "-"}:
                cleaned.append(ln)
            else:
                raise ValueError(
                    f"Edited hunk line must start with ' ', '+', or '-': {ln!r}"
                )
        if not cleaned:
            raise ValueError("Edited hunk lines cannot be empty")
        hunk.edited_lines = cleaned
        hunk.decision = "edited"
        if note:
            hunk.note = note
        self._log_event(
            "edit_hunk",
            hunk_id=hunk_id,
            file_path=hunk.file_path,
            edited_line_count=len(cleaned),
            note=note,
        )
        return hunk

    def apply_reviewed_hunks(
        self,
        *,
        validate_python_syntax: bool = True,
        verify_fn: Callable[[Path], tuple[bool, str]] | None = None,
    ) -> HunkApplyReport:
        """Atomically apply all approved/edited hunks with PolicyEnvelope & rollback safety."""
        selected = [h for h in self._hunks if h.decision in {"approved", "edited"}]
        skipped = [h for h in self._hunks if h.decision not in {"approved", "edited"}]
        selected_ids = tuple(h.hunk_id for h in selected)
        skipped_ids = tuple(h.hunk_id for h in skipped)

        if not selected:
            report = HunkApplyReport(
                ok=True,
                applied_hunk_ids=(),
                skipped_hunk_ids=skipped_ids,
                changed_files=(),
                rolled_back=False,
                checkpoint_id=self._active_checkpoint_id,
                error=None,
                blocked_reason=None,
            )
            self._log_event("apply_reviewed_hunks", **report.to_dict())
            return report

        # 1. PolicyEnvelope enforcement (read_only + forbidden_paths) + symlink confinement
        if self.policy_envelope is not None and self.policy_envelope.read_only:
            reason = "policy_envelope_read_only"
            report = HunkApplyReport(
                ok=False,
                applied_hunk_ids=(),
                skipped_hunk_ids=skipped_ids,
                changed_files=(),
                rolled_back=False,
                checkpoint_id=self._active_checkpoint_id,
                error="PolicyEnvelope read_only=True blocks applying hunks",
                blocked_reason=reason,
            )
            self._log_event("apply_blocked", **report.to_dict())
            return report

        target_paths: list[Path] = []
        seen_rel: set[str] = set()
        for h in selected:
            rel = h.file_path
            if self.policy_envelope is not None:
                forbidden = self.policy_envelope.is_path_forbidden(rel)
                if forbidden is not None:
                    reason = f"policy_envelope_forbidden_path:{forbidden}"
                    report = HunkApplyReport(
                        ok=False,
                        applied_hunk_ids=(),
                        skipped_hunk_ids=skipped_ids,
                        changed_files=(),
                        rolled_back=False,
                        checkpoint_id=self._active_checkpoint_id,
                        error=f"Path '{rel}' blocked by PolicyEnvelope ({forbidden})",
                        blocked_reason=reason,
                    )
                    self._log_event("apply_blocked", **report.to_dict())
                    return report
            try:
                resolved = resolve_workspace_path(
                    self.workspace_root, rel, reject_symlinks=True
                )
            except WorkspaceEscapeError as exc:
                report = HunkApplyReport(
                    ok=False,
                    applied_hunk_ids=(),
                    skipped_hunk_ids=skipped_ids,
                    changed_files=(),
                    rolled_back=False,
                    checkpoint_id=self._active_checkpoint_id,
                    error=str(exc),
                    blocked_reason="workspace_escape_or_symlink",
                )
                self._log_event("apply_blocked", **report.to_dict())
                return report
            if rel not in seen_rel:
                seen_rel.add(rel)
                target_paths.append(resolved)

        # 2. Ensure a pre-apply checkpoint exists and capture atomic WorkspaceSnapshot
        if not self.checkpointer.list_checkpoints():
            self.capture_checkpoint(boundary_kind="initial", tool_name="workbench_init")
        pre_ckpt = self.capture_checkpoint(
            boundary_kind="pre_side_effect", tool_name="workbench_apply"
        )
        snapshot = WorkspaceSnapshot(self.workspace_root, target_paths)

        # 3. Reconstruct unified diff and apply atomically
        diff_text = build_unified_diff_from_hunks(selected)
        patch_res = apply_unified_diff(
            self.workspace_root,
            diff_text,
            dry_run=False,
            validate_python_syntax=validate_python_syntax,
        )
        if not patch_res.ok:
            snapshot.restore()
            report = HunkApplyReport(
                ok=False,
                applied_hunk_ids=(),
                skipped_hunk_ids=skipped_ids,
                changed_files=(),
                rolled_back=True,
                checkpoint_id=pre_ckpt.checkpoint_id,
                error=patch_res.error or "Patch apply failed",
                blocked_reason=None,
            )
            self._log_event("apply_rolled_back", **report.to_dict())
            return report

        # 4. Optional post-apply verification gate with automatic rollback
        if verify_fn is not None:
            try:
                ok_verify, verify_msg = verify_fn(self.workspace_root)
            except Exception as exc:
                snapshot.restore()
                report = HunkApplyReport(
                    ok=False,
                    applied_hunk_ids=(),
                    skipped_hunk_ids=skipped_ids,
                    changed_files=(),
                    rolled_back=True,
                    checkpoint_id=pre_ckpt.checkpoint_id,
                    error=f"verify_fn_exception: {exc}",
                    blocked_reason=None,
                )
                self._log_event("apply_verify_exception_rolled_back", **report.to_dict())
                return report
            if not ok_verify:
                snapshot.restore()
                report = HunkApplyReport(
                    ok=False,
                    applied_hunk_ids=(),
                    skipped_hunk_ids=skipped_ids,
                    changed_files=(),
                    rolled_back=True,
                    checkpoint_id=pre_ckpt.checkpoint_id,
                    error=f"Verification failed: {verify_msg}",
                    blocked_reason=None,
                )
                self._log_event("apply_verify_rolled_back", **report.to_dict())
                return report

        # 5. Capture post-apply checkpoint
        post_kind: BoundaryKind = "post_verify" if verify_fn is not None else "post_side_effect"
        post_ckpt = self.capture_checkpoint(
            boundary_kind=post_kind, tool_name="workbench_apply"
        )
        report = HunkApplyReport(
            ok=True,
            applied_hunk_ids=selected_ids,
            skipped_hunk_ids=skipped_ids,
            changed_files=tuple(patch_res.changed_files),
            rolled_back=False,
            checkpoint_id=post_ckpt.checkpoint_id,
            error=None,
            blocked_reason=None,
        )
        self._log_event("apply_reviewed_hunks", **report.to_dict())
        return report

    # ------------------------------------------------------------------
    # Live Mid-Run Steering Queue
    # ------------------------------------------------------------------

    def steer(self, instruction: str) -> int:
        """Enqueue a non-empty live steering instruction for the next agent turn."""
        cleaned = instruction.strip()
        if not cleaned:
            raise ValueError("Steering instruction must be non-empty")
        with self._steering_lock:
            self._steering_queue.append(cleaned)
            depth = len(self._steering_queue)
            self._steering_history.append(
                {
                    "index": len(self._steering_history) + 1,
                    "instruction": cleaned,
                    "status": "queued",
                }
            )
        self._log_event("steer_enqueued", instruction=cleaned, queue_depth=depth)
        return depth

    def pending_steering(self) -> tuple[str, ...]:
        with self._steering_lock:
            return tuple(self._steering_queue)

    def pop_steering_messages(self) -> list[str]:
        """Drain all queued steering instructions in FIFO order."""
        with self._steering_lock:
            drained = list(self._steering_queue)
            self._steering_queue.clear()
            for entry in self._steering_history:
                if entry["status"] == "queued":
                    entry["status"] = "delivered"
        if drained:
            self._log_event("steer_delivered", count=len(drained), messages=drained)
        return drained

    def make_steering_hook(self) -> SteeringHook:
        """Return a ``CodingAgentV2``-compatible ``SteeringHook`` draining this queue."""

        def _hook(_turn_index: int, _messages: list[Message]) -> list[str]:
            return self.pop_steering_messages()

        return _hook

    def run_agent_turn(self, request: str, **run_kwargs: Any) -> RunResult:
        """Execute a real ``CodingAgentV2.run()`` turn wired to this workbench's steering queue."""
        if self.agent is None:
            raise RuntimeError("SovereignWorkbench has no CodingAgentV2 instance attached")
        if "get_steering_messages" not in run_kwargs:
            run_kwargs["get_steering_messages"] = self.make_steering_hook()
        result = self.agent.run(request, **run_kwargs)
        self._run_results.append(result)
        self._turn_counter += max(1, len(result.steps))
        self._harness_tax_ratio = _compute_harness_tax_ratio_from_run(result)
        ckpts = self.checkpointer.list_checkpoints()
        if ckpts:
            self._active_checkpoint_id = ckpts[-1].checkpoint_id
        self._log_event(
            "run_agent_turn",
            request=request,
            task_completed=result.task_completed,
            safe=result.safe,
            steering_count=result.steering_count,
            changed_files=list(result.changed_files),
            harness_tax_ratio=self._harness_tax_ratio,
        )
        return result

    # ------------------------------------------------------------------
    # Real-Time Status Bar
    # ------------------------------------------------------------------

    def status_bar(self) -> WorkbenchStatusBar:
        """Return real-time workbench status bar telemetry."""
        if self.model_router is not None:
            tier = str(self.model_router.current_tier)
            summary = self.model_router.summary()
            kv_switch_cost = round(float(summary.get("total_switch_overhead_usd", 0.0)), 6)
        else:
            tier = "static"
            kv_switch_cost = 0.0

        if self.policy_envelope is not None:
            flags = {
                "offline_only": bool(self.policy_envelope.offline_only),
                "read_only": bool(self.policy_envelope.read_only),
                "privacy_scope": str(self.policy_envelope.privacy_scope),
                "allow_subagents": bool(self.policy_envelope.allow_subagents),
                "forbidden_count": len(self.policy_envelope.forbidden_paths),
            }
        else:
            flags = {
                "offline_only": False,
                "read_only": False,
                "privacy_scope": "main",
                "allow_subagents": False,
                "forbidden_count": 0,
            }

        pending_hunks = sum(1 for h in self._hunks if h.decision == "pending")
        with self._steering_lock:
            queued_steering = len(self._steering_queue)

        return WorkbenchStatusBar(
            active_model_tier=tier,
            harness_tax_ratio=round(float(self._harness_tax_ratio), 4),
            kv_switch_cost_usd=kv_switch_cost,
            policy_envelope_flags=flags,
            active_checkpoint_id=self._active_checkpoint_id,
            pending_hunks=pending_hunks,
            queued_steering=queued_steering,
        )

    # ------------------------------------------------------------------
    # Checkpoint Time-Travel Scrubber
    # ------------------------------------------------------------------

    def capture_checkpoint(
        self,
        *,
        boundary_kind: BoundaryKind = "pre_side_effect",
        tool_name: str | None = "workbench",
        clean: bool = True,
        fork_id: str = "workbench-main",
    ) -> CheckpointRecord:
        self._step_counter += 1
        rec = self.checkpointer.capture(
            fork_id=fork_id,
            turn_index=self._turn_counter,
            step_index=self._step_counter,
            boundary_kind=boundary_kind,
            messages=self._messages,
            tool_name=tool_name,
            clean=clean,
            safe=True,
            policy_envelope=self.policy_envelope,
            action_firewall=self.action_firewall,
            model_router=self.model_router,
        )
        self._active_checkpoint_id = rec.checkpoint_id
        self._log_event(
            "capture_checkpoint",
            checkpoint_id=rec.checkpoint_id,
            boundary_kind=boundary_kind,
            workspace_digest=rec.workspace.workspace_digest,
        )
        return rec

    def list_checkpoints(self) -> list[CheckpointSummary]:
        out: list[CheckpointSummary] = []
        for rec in self.checkpointer.list_checkpoints():
            out.append(
                CheckpointSummary(
                    checkpoint_id=rec.checkpoint_id,
                    parent_checkpoint_id=rec.parent_checkpoint_id,
                    fork_id=rec.fork_id,
                    turn_index=rec.turn_index,
                    step_index=rec.step_index,
                    boundary_kind=rec.boundary_kind,
                    tool_name=rec.tool_name,
                    clean=rec.clean,
                    safe=rec.safe,
                    workspace_digest=rec.workspace.workspace_digest,
                    changed_since_parent=rec.workspace.changed_since_parent,
                    file_count=len(rec.workspace.file_hashes),
                )
            )
        return out

    def _read_checkpoint_blob_text(self, digest: str | None) -> list[str]:
        if digest is None:
            return []
        blob_store = getattr(self.checkpointer, "_blob_store", {})
        raw = blob_store.get(digest)
        if raw is None:
            return []
        return raw.decode("utf-8", errors="replace").splitlines()

    def checkpoint_diff(
        self,
        from_checkpoint_id: str,
        to_checkpoint_id: str,
    ) -> dict[str, str]:
        """Return ``{rel_path: unified_diff_text}`` between two captured checkpoints."""
        rec_a = self.checkpointer.get(from_checkpoint_id)
        rec_b = self.checkpointer.get(to_checkpoint_id)
        hashes_a = rec_a.workspace.file_hashes
        hashes_b = rec_b.workspace.file_hashes
        all_paths = sorted(set(hashes_a.keys()) | set(hashes_b.keys()))

        diffs: dict[str, str] = {}
        for rel in all_paths:
            da = hashes_a.get(rel)
            db = hashes_b.get(rel)
            if da == db:
                continue
            lines_a = self._read_checkpoint_blob_text(da)
            lines_b = self._read_checkpoint_blob_text(db)
            diff_lines = list(
                difflib.unified_diff(
                    lines_a,
                    lines_b,
                    fromfile=f"a/{rel}" if da is not None else "/dev/null",
                    tofile=f"b/{rel}" if db is not None else "/dev/null",
                    lineterm="",
                )
            )
            diffs[rel] = "\n".join(diff_lines) + ("\n" if diff_lines else "")
        return diffs

    def rollback_to(
        self,
        checkpoint_id: str,
        *,
        respawn_dead_daemons: bool = False,
    ) -> RestoreReport:
        """Roll back workspace & router state to ``checkpoint_id`` via ``TrajectoryCheckpointer``."""
        restored_msgs, report = self.checkpointer.restore(
            checkpoint_id,
            respawn_dead_daemons=respawn_dead_daemons,
            policy_envelope=self.policy_envelope,
            action_firewall=self.action_firewall,
            model_router=self.model_router,
        )
        self._messages = list(restored_msgs)
        self._active_checkpoint_id = checkpoint_id
        self._log_event(
            "rollback_to",
            checkpoint_id=checkpoint_id,
            restored_files=list(report.restored_files),
            deleted_files=list(report.deleted_files),
            workspace_digest_verified=report.workspace_digest_verified,
        )
        return report

    # ------------------------------------------------------------------
    # Deterministic JSON Session Transcript
    # ------------------------------------------------------------------

    def export_transcript(self, output_path: Path | None = None) -> dict[str, Any]:
        """Export deterministic canonical JSON transcript (``sovereign_workbench_transcript.v1``)."""
        ckpts = self.list_checkpoints()
        ckpt_diffs: list[dict[str, Any]] = []
        for idx in range(1, len(ckpts)):
            prev_id = ckpts[idx - 1].checkpoint_id
            curr_id = ckpts[idx].checkpoint_id
            ckpt_diffs.append(
                {
                    "from_checkpoint_id": prev_id,
                    "to_checkpoint_id": curr_id,
                    "files": self.checkpoint_diff(prev_id, curr_id),
                }
            )

        with self._steering_lock:
            steering_copy = [dict(item) for item in self._steering_history]

        core_payload: dict[str, Any] = {
            "schema_version": WORKBENCH_TRANSCRIPT_SCHEMA_VERSION,
            "session_id": self.session_id,
            "status_bar": self.status_bar().to_dict(),
            "hunks": [h.to_dict() for h in self._hunks],
            "checkpoints": [c.to_dict() for c in ckpts],
            "checkpoint_diffs": ckpt_diffs,
            "steering_history": steering_copy,
            "events": [dict(ev) for ev in self._events],
        }
        canonical_bytes = json.dumps(
            core_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(canonical_bytes).hexdigest()
        payload = {
            **core_payload,
            "transcript_sha256": digest,
            "report_digest": digest,
        }

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                out,
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
            )
        return payload

    # ------------------------------------------------------------------
    # Sovereign Agent OS v6 — Human Sense-Making Report
    # ------------------------------------------------------------------

    def build_sensemaking_report(
        self,
        *,
        run_result: RunResult | None = None,
        routing_decisions: Sequence[Any] = (),
        fork_attempts: Sequence[Any] = (),
        refusal_events: Sequence[Any] = (),
        code_graph: Any | None = None,
        verifiers: Sequence[Any] = (),
        baseline_cost_usd: float | None = None,
    ) -> Any:
        """Compile a deterministic v6 ``SensemakingReport`` from workbench state."""
        from .sensemaking import CausalStorylineCompiler

        effective_run = run_result
        if effective_run is None and self._run_results:
            effective_run = self._run_results[-1]

        effective_routing: Sequence[Any] = routing_decisions
        if not effective_routing and self.model_router is not None:
            effective_routing = self.model_router.decisions

        compiler = CausalStorylineCompiler()
        report = compiler.compile(
            run_result=effective_run,
            routing_decisions=effective_routing,
            fork_attempts=fork_attempts,
            refusal_events=refusal_events,
            hunks=self._hunks,
            code_graph=code_graph,
            policy_envelope=self.policy_envelope,
            verifiers=verifiers,
            baseline_cost_usd=baseline_cost_usd,
            session_id=self.session_id,
        )
        self._log_event(
            "build_sensemaking_report",
            report_sha256=report.report_sha256,
            ranked_hunk_count=len(report.ranked_hunks),
            inflection_count=report.swimlane.inflection_count,
            passes_readability_guard=report.brief.passes_readability_guard,
        )
        return report

    # ------------------------------------------------------------------
    # Pure-Stdlib ANSI TUI Renderer & Headless Interactive Loop
    # ------------------------------------------------------------------

    def render_tui_frame(
        self,
        *,
        width: int = 100,
        ansi: bool = True,
        selected_hunk_index: int = 0,
    ) -> str:
        """Render a deterministic pure-stdlib ANSI (or plain-text) TUI frame."""
        w = max(60, int(width))

        def c(code: str, text: str) -> str:
            return f"{code}{text}{_ANSI_RESET}" if ansi else text

        bar = self.status_bar()
        flags = bar.policy_envelope_flags
        flag_str = (
            f"offline={int(flags['offline_only'])} "
            f"ro={int(flags['read_only'])} "
            f"scope={flags['privacy_scope']} "
            f"forbid={flags['forbidden_count']}"
        )

        hr = "=" * w
        sep = "-" * w
        lines: list[str] = [
            c(_ANSI_BOLD + _ANSI_CYAN, hr),
            c(
                _ANSI_BOLD + _ANSI_CYAN,
                f" SOVEREIGN AGENT OS v5 · INTERACTIVE DIFF-REVIEW WORKBENCH  [session={self.session_id}]",
            ),
            c(_ANSI_BOLD + _ANSI_CYAN, hr),
            c(
                _ANSI_BG_DARK + _ANSI_BOLD,
                f" STATUS | tier={bar.active_model_tier} | tax={bar.harness_tax_ratio:.4f}x "
                f"| kv_switch=${bar.kv_switch_cost_usd:.6f} | ckpt={bar.active_checkpoint_id or 'none'} "
                f"| pending={bar.pending_hunks} | steer_q={bar.queued_steering}",
            ),
            c(_ANSI_DIM, f" POLICY | {flag_str}"),
            sep,
            c(_ANSI_BOLD, f" DIFF-REVIEW HUNK PANE ({len(self._hunks)} hunks)"),
        ]

        if not self._hunks:
            lines.append("  (no staged diff hunks)")
        else:
            sel_idx = max(0, min(selected_hunk_index, len(self._hunks) - 1))
            for idx, h in enumerate(self._hunks):
                marker = ">" if idx == sel_idx else " "
                badge_color = {
                    "approved": _ANSI_GREEN,
                    "edited": _ANSI_MAGENTA,
                    "rejected": _ANSI_RED,
                    "pending": _ANSI_YELLOW,
                }[h.decision]
                badge = c(badge_color + _ANSI_BOLD, f"[{h.decision.upper()}]")
                lines.append(
                    f" {marker} {h.hunk_id}  {h.file_path}  {badge}"
                    + (f"  ({h.note})" if h.note else "")
                )
            active = self._hunks[sel_idx]
            lines.append(c(_ANSI_CYAN, f"   {active.header}"))
            for hline in active.effective_lines()[:18]:
                if hline.startswith("+"):
                    lines.append("   " + c(_ANSI_GREEN, hline))
                elif hline.startswith("-"):
                    lines.append("   " + c(_ANSI_RED, hline))
                else:
                    lines.append("   " + hline)

        lines.append(sep)
        ckpts = self.list_checkpoints()
        lines.append(c(_ANSI_BOLD, f" CHECKPOINT SCRUBBER ({len(ckpts)} checkpoints)"))
        if not ckpts:
            lines.append("  (no checkpoints captured)")
        else:
            for ck in ckpts[-6:]:
                cur = "*" if ck.checkpoint_id == bar.active_checkpoint_id else " "
                changed = ",".join(ck.changed_since_parent[:3]) or "none"
                lines.append(
                    f" {cur} {ck.checkpoint_id} ({ck.boundary_kind}) "
                    f"digest={ck.workspace_digest[:12]} files={ck.file_count} changed=[{changed}]"
                )

        lines.append(sep)
        pending_steer = self.pending_steering()
        lines.append(c(_ANSI_BOLD, f" LIVE STEERING QUEUE ({len(pending_steer)} pending)"))
        if not pending_steer:
            lines.append("  (queue empty)")
        else:
            for idx, msg in enumerate(pending_steer[:5], start=1):
                lines.append(f"  {idx}. {msg}")

        lines.append(sep)
        lines.append(
            c(
                _ANSI_DIM,
                " KEYS: [a]pprove [r]eject [e]dit [x]apply [s]teer <msg> "
                "[c]heckpoints [u]ndo/rollback <ckpt> [n]ext [p]rev [q]uit",
            )
        )
        lines.append(c(_ANSI_BOLD + _ANSI_CYAN, hr))

        frame = "\n".join(lines) + "\n"
        return frame if ansi else _strip_ansi(frame)

    def run_interactive_loop(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        ansi: bool = True,
        width: int = 100,
    ) -> dict[str, Any]:
        """Headless-testable interactive TUI command loop (exits cleanly on ``q`` or EOF)."""
        selected = 0
        commands_processed = 0
        while True:
            output_fn(
                self.render_tui_frame(
                    width=width, ansi=ansi, selected_hunk_index=selected
                )
            )
            try:
                raw = input_fn("sovereign-tui> ")
            except EOFError:
                break
            cmd = raw.strip()
            if not cmd:
                continue
            commands_processed += 1
            parts = cmd.split(maxsplit=1)
            verb = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if verb in {"q", "quit", "exit"}:
                break
            if verb in {"n", "next"} and self._hunks:
                selected = (selected + 1) % len(self._hunks)
                continue
            if verb in {"p", "prev"} and self._hunks:
                selected = (selected - 1) % len(self._hunks)
                continue
            if verb in {"a", "approve"} and self._hunks:
                target_id = arg if arg in self._hunk_index else self._hunks[selected].hunk_id
                self.approve_hunk(target_id)
                continue
            if verb in {"r", "reject"} and self._hunks:
                target_id = arg if arg in self._hunk_index else self._hunks[selected].hunk_id
                self.reject_hunk(target_id)
                continue
            if verb in {"e", "edit"} and self._hunks:
                target = self._hunks[selected]
                if arg:
                    edited = [ln for ln in arg.split("\\n") if ln != ""]
                    self.edit_hunk(target.hunk_id, edited)
                continue
            if verb in {"x", "apply"}:
                rep = self.apply_reviewed_hunks()
                output_fn(f"apply: ok={rep.ok} applied={list(rep.applied_hunk_ids)} rolled_back={rep.rolled_back}")
                continue
            if verb in {"s", "steer"} and arg:
                depth = self.steer(arg)
                output_fn(f"steer queued (depth={depth})")
                continue
            if verb in {"c", "checkpoints"}:
                for ck in self.list_checkpoints():
                    output_fn(f"{ck.checkpoint_id} {ck.boundary_kind} {ck.workspace_digest[:12]}")
                continue
            if verb in {"u", "undo", "rollback"}:
                ckpts = self.list_checkpoints()
                target_ckpt = arg or (ckpts[0].checkpoint_id if ckpts else "")
                if target_ckpt:
                    rep = self.rollback_to(target_ckpt)
                    output_fn(f"rollback: {rep.checkpoint_id} verified={rep.workspace_digest_verified}")
                continue
            output_fn(f"unknown command: {cmd}")

        return {
            "session_id": self.session_id,
            "commands_processed": commands_processed,
            "status_bar": self.status_bar().to_dict(),
        }


def run_demo_workbench_session(
    workspace_root: Path,
    *,
    export_path: Path | None = None,
) -> tuple[SovereignWorkbench, dict[str, Any]]:
    """Run a deterministic end-to-end demo workbench session on a real workspace.

    Demonstrates:
    1. Initial workspace creation + ``ckpt-0000`` capture.
    2. Real ``TurnLevelModelRouter`` escalation decision (genuine KV-cache switch cost).
    3. Staging a 3-hunk unified diff across 2 files: approving hunk 1, rejecting hunk 2,
       editing hunk 3.
    4. Live mid-run steering queue enqueue & delivery.
    5. Atomic hunk application (``ckpt-0001`` pre-apply, ``ckpt-0002`` post-verify).
    6. Checkpoint time-travel diff & rollback verification, followed by deterministic
       transcript export (``sovereign_workbench_transcript.v1``).
    """
    ws = Path(workspace_root).resolve()
    ws.mkdir(parents=True, exist_ok=True)

    # Create deterministic initial workspace files
    atomic_write_text(
        ws / "pricing.py",
        (
            "def compute_fee(amount: float, rate: float = 0.02) -> float:\n"
            "    return round(amount * rate, 4)\n"
            "\n"
            "\n"
            "def format_receipt(order_id: str, fee: float) -> str:\n"
            "    return f'{order_id}:{fee:.4f}'\n"
        ),
    )
    atomic_write_text(
        ws / "policy.py",
        (
            "MAX_RETRIES = 3\n"
            "TIMEOUT_SECONDS = 15\n"
        ),
    )

    router = TurnLevelModelRouter(
        fast_provider=ScriptedProvider([]),
        frontier_provider=ScriptedProvider([]),
        policy=RouterPolicy(
            initial_tier="fast",
            kv_aware=True,
            min_dwell_turns=1,
            escalate_on_verifier_failure=True,
        ),
    )
    # Exercise genuine fast -> frontier escalation so kv_switch_cost_usd is real
    router.select_tier(
        TurnRoutingContext(
            turn_index=0,
            prefix_tokens=1800,
            accumulated_context_tokens=600,
            expected_remaining_turns=4,
            verifier_failed=False,
        )
    )
    router.select_tier(
        TurnRoutingContext(
            turn_index=1,
            prefix_tokens=1800,
            accumulated_context_tokens=1400,
            expected_remaining_turns=3,
            verifier_failed=True,
            last_tool_ok=False,
        )
    )

    policy = PolicyEnvelope(
        offline_only=True,
        read_only=False,
        privacy_scope="main",
        forbidden_paths=(".git/hooks", ".env"),
        allow_subagents=False,
    )

    wb = SovereignWorkbench(
        workspace_root=ws,
        policy_envelope=policy,
        model_router=router,
        session_id="sovereign-v5-demo-session",
    )
    wb._harness_tax_ratio = 1.125
    wb.capture_checkpoint(boundary_kind="initial", tool_name="demo_init")

    demo_diff = (
        "--- a/pricing.py\n"
        "+++ b/pricing.py\n"
        "@@ -1,3 +1,5 @@\n"
        " def compute_fee(amount: float, rate: float = 0.02) -> float:\n"
        "+    if amount < 0:\n"
        "+        raise ValueError('amount must be non-negative')\n"
        "     return round(amount * rate, 4)\n"
        " \n"
        "@@ -4,3 +6,3 @@\n"
        " \n"
        " def format_receipt(order_id: str, fee: float) -> str:\n"
        "-    return f'{order_id}:{fee:.4f}'\n"
        "+    return f'DEBUG:{order_id}:{fee:.4f}'\n"
        "--- a/policy.py\n"
        "+++ b/policy.py\n"
        "@@ -1,2 +1,2 @@\n"
        " MAX_RETRIES = 3\n"
        "-TIMEOUT_SECONDS = 15\n"
        "+TIMEOUT_SECONDS = 60\n"
    )
    hunks = wb.stage_diff(demo_diff, source="sovereign-v5-demo-agent")
    wb.approve_hunk(hunks[0].hunk_id, note="Validate negative amounts cleanly")
    wb.reject_hunk(hunks[1].hunk_id, note="Reject DEBUG prefix in production receipt")
    wb.edit_hunk(
        hunks[2].hunk_id,
        [
            " MAX_RETRIES = 3",
            "-TIMEOUT_SECONDS = 15",
            "+TIMEOUT_SECONDS = 30",
        ],
        note="Cap timeout at 30s instead of 60s",
    )

    wb.steer("Keep receipt format backward compatible; cap timeout at 30s.")
    wb.pop_steering_messages()

    def _verify_demo(root: Path) -> tuple[bool, str]:
        pricing_src = (root / "pricing.py").read_text(encoding="utf-8")
        policy_src = (root / "policy.py").read_text(encoding="utf-8")
        if "DEBUG:" in pricing_src:
            return False, "DEBUG prefix leaked"
        if "TIMEOUT_SECONDS = 30" not in policy_src:
            return False, "Edited timeout not applied"
        return True, "ok"

    apply_report = wb.apply_reviewed_hunks(
        validate_python_syntax=True,
        verify_fn=_verify_demo,
    )
    if not apply_report.ok:
        raise RuntimeError(f"Demo workbench apply failed: {apply_report.error}")

    # Verify rollback & re-capture time-travel round trip
    ckpts = wb.list_checkpoints()
    initial_id = ckpts[0].checkpoint_id
    post_id = apply_report.checkpoint_id
    assert post_id is not None
    wb.rollback_to(initial_id)
    wb.rollback_to(post_id)

    transcript = wb.export_transcript(output_path=export_path)
    return wb, transcript


__all__ = [
    "WORKBENCH_TRANSCRIPT_SCHEMA_VERSION",
    "HunkDecision",
    "DiffHunk",
    "WorkbenchStatusBar",
    "HunkApplyReport",
    "CheckpointSummary",
    "SovereignWorkbench",
    "parse_unified_diff_hunks",
    "build_unified_diff_from_hunks",
    "run_demo_workbench_session",
]
