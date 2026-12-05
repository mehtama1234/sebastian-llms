"""Unified-diff and AST-aware Python patching with workspace confinement, atomic writes, and rollback."""

from __future__ import annotations

import ast
import difflib
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


class WorkspaceEscapeError(ValueError):
    """Raised when a path or symlink resolves outside the confined workspace root."""


class PatchError(ValueError):
    """Raised when a unified diff or AST symbol patch cannot be safely applied."""


@dataclass(slots=True)
class PatchResult:
    ok: bool
    changed_files: list[str] = field(default_factory=list)
    diff_summary: str = ""
    error: str | None = None
    rolled_back: bool = False
    blocked_reason: str | None = None


def _check_no_symlinks_under_root(root: Path, candidate: Path) -> None:
    """Raise WorkspaceEscapeError if `candidate` or any intermediate path under `root` is a symlink."""
    # Check candidate itself (even if dangling symlink)
    if candidate.is_symlink():
        raise WorkspaceEscapeError(f"Symlink target is forbidden: '{candidate}'")
    # Walk parents up to root
    cur = candidate.parent
    while True:
        if cur.is_symlink():
            raise WorkspaceEscapeError(f"Symlink parent directory is forbidden: '{cur}'")
        if cur == root or cur == cur.parent:
            break
        try:
            cur.relative_to(root)
        except ValueError:
            break
        cur = cur.parent


def resolve_workspace_path(
    workspace_root: Path,
    target_path: str | Path,
    *,
    reject_symlinks: bool = False,
) -> Path:
    """Resolve `target_path` inside `workspace_root`, blocking traversal and symlink escapes."""
    root = workspace_root.resolve()
    raw = Path(target_path)
    if "\x00" in str(target_path):
        raise WorkspaceEscapeError("Null byte in path is forbidden")
    candidate = raw if raw.is_absolute() else (root / raw)
    if reject_symlinks:
        _check_no_symlinks_under_root(root, candidate)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise WorkspaceEscapeError(
            f"Path '{target_path}' resolves outside workspace '{root}'"
        ) from exc
    return resolved


_SYSTEM_ANCESTOR_STOPS: frozenset[Path] = frozenset(
    {Path("/"), Path("/tmp"), Path("/var"), Path("/home")}
)


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text to `path` via temp file + fsync + os.replace."""
    if path.is_symlink():
        raise WorkspaceEscapeError(f"Refusing to write through symlink: '{path}'")
    for ancestor in path.parents:
        if ancestor in _SYSTEM_ANCESTOR_STOPS:
            break
        if ancestor.is_symlink():
            raise WorkspaceEscapeError(
                f"Refusing to write through symlinked parent directory: '{ancestor}'"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode = path.stat().st_mode if path.exists() else None
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


class WorkspaceSnapshot:
    """Captures exact file bytes before patching and restores atomically on rollback."""

    def __init__(self, workspace_root: Path, paths: Iterable[Path]) -> None:
        self.workspace_root = workspace_root.resolve()
        self._originals: dict[Path, bytes | None] = {}
        for p in paths:
            resolved = resolve_workspace_path(self.workspace_root, p)
            if resolved.exists() and resolved.is_dir():
                raise PatchError(f"Target path is a directory, not a file: {p}")
            self._originals[resolved] = resolved.read_bytes() if resolved.exists() else None

    def restore(self) -> list[str]:
        restored: list[str] = []
        for path, data in self._originals.items():
            if data is None:
                if path.exists():
                    path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path: str | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=str(path.parent),
                        prefix=f".{path.name}.restore.",
                        delete=False,
                    ) as handle:
                        tmp_path = handle.name
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_path, path)
                    tmp_path = None
                finally:
                    if tmp_path is not None and os.path.exists(tmp_path):
                        os.unlink(tmp_path)
            restored.append(path.relative_to(self.workspace_root).as_posix())
        return sorted(restored)


_HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@"
)


@dataclass(slots=True)
class _FilePatch:
    old_path: str
    new_path: str
    hunks: list[tuple[int, int, int, int, list[str]]]


def _strip_diff_prefix(raw: str) -> str:
    cleaned = raw.split("\t", 1)[0].strip()
    if cleaned.startswith("a/") or cleaned.startswith("b/"):
        return cleaned[2:]
    return cleaned


def _parse_unified_diff(diff_text: str) -> list[_FilePatch]:
    lines = diff_text.splitlines()
    idx = 0
    patches: list[_FilePatch] = []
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
        hunks: list[tuple[int, int, int, int, list[str]]] = []
        while idx < len(lines) and not lines[idx].startswith("--- "):
            m = _HUNK_HEADER_RE.match(lines[idx])
            if not m:
                idx += 1
                continue
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            idx += 1
            hunk_lines: list[str] = []
            old_rem = old_count
            new_rem = new_count
            while idx < len(lines):
                hline = lines[idx]
                if old_rem == 0 and new_rem == 0 and (
                    hline.startswith("--- ") or hline.startswith("@@ ")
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
            hunks.append((old_start, old_count, new_start, new_count, hunk_lines))
        if not hunks:
            raise PatchError(f"Unified diff for '{new_path}' contains no hunks")
        patches.append(_FilePatch(old_path=old_path, new_path=new_path, hunks=hunks))
    if not patches:
        raise PatchError("No valid unified diff file headers found")
    return patches


def _apply_hunks_to_lines(
    original_lines: list[str],
    hunks: list[tuple[int, int, int, int, list[str]]],
    *,
    max_fuzz: int = 3,
) -> list[str]:
    result = list(original_lines)
    line_offset = 0

    for old_start, _old_count, _new_start, _new_count, hunk_lines in hunks:
        expected_old = [hl[1:] for hl in hunk_lines if hl[0] in {" ", "-"}]
        replacement = [hl[1:] for hl in hunk_lines if hl[0] in {" ", "+"}]

        if old_start == 0 and not expected_old:
            result = replacement + result
            line_offset += len(replacement)
            continue

        base_idx = max(0, old_start - 1 + line_offset)
        matched_idx: int | None = None

        # Try exact position first, then small fuzz deltas
        offsets = [0]
        for d in range(1, max_fuzz + 1):
            offsets.extend((-d, d))

        for delta in offsets:
            pos = base_idx + delta
            if pos < 0 or pos + len(expected_old) > len(result):
                continue
            if result[pos : pos + len(expected_old)] == expected_old:
                matched_idx = pos
                break

        if matched_idx is None:
            raise PatchError(
                f"Hunk context mismatch near line {old_start}: "
                f"expected {expected_old[:2]!r}"
            )

        result[matched_idx : matched_idx + len(expected_old)] = replacement
        line_offset += len(replacement) - len(expected_old)

    return result


def apply_unified_diff(
    workspace_root: Path,
    diff_text: str,
    *,
    dry_run: bool = False,
    validate_python_syntax: bool = True,
) -> PatchResult:
    """Apply a multi-file, multi-hunk unified diff atomically within `workspace_root`."""
    root = workspace_root.resolve()
    try:
        file_patches = _parse_unified_diff(diff_text)
    except PatchError as exc:
        return PatchResult(ok=False, error=str(exc))

    initial_state: dict[Path, str | None] = {}
    working_state: dict[Path, str | None] = {}
    ordered_targets: list[Path] = []

    try:
        for fp in file_patches:
            is_delete = fp.new_path == "/dev/null"
            rel_target = fp.old_path if is_delete else fp.new_path
            target = resolve_workspace_path(root, rel_target, reject_symlinks=True)
            if target.exists() and target.is_dir():
                raise PatchError(f"Target path is a directory, not a file: {rel_target}")

            if target not in working_state:
                ordered_targets.append(target)
                if target.exists():
                    disk_text = target.read_text(encoding="utf-8")
                    initial_state[target] = disk_text
                    working_state[target] = disk_text
                else:
                    initial_state[target] = None
                    working_state[target] = None

            current_text = working_state[target]
            if fp.old_path == "/dev/null" or current_text is None:
                orig_text = ""
                orig_lines: list[str] = []
            else:
                orig_text = current_text
                orig_lines = orig_text.splitlines()

            updated_lines = _apply_hunks_to_lines(orig_lines, fp.hunks)
            updated_text = "\n".join(updated_lines)
            if updated_lines and (orig_text.endswith("\n") or not orig_text):
                updated_text += "\n"

            working_state[target] = None if is_delete else updated_text

        planned_writes: list[tuple[Path, str, str, bool]] = []
        for target in ordered_targets:
            final_text = working_state[target]
            is_delete = final_text is None
            if not is_delete and validate_python_syntax and target.suffix == ".py":
                rel = target.relative_to(root).as_posix()
                try:
                    ast.parse(final_text, filename=str(target))
                except SyntaxError as syn_err:
                    raise PatchError(
                        f"SyntaxError in '{rel}' after patch: {syn_err}"
                    ) from syn_err
            planned_writes.append(
                (target, initial_state[target] or "", "" if final_text is None else final_text, is_delete)
            )
        target_paths = ordered_targets
    except WorkspaceEscapeError as exc:
        return PatchResult(ok=False, error=str(exc), blocked_reason="workspace_escape")
    except PatchError as exc:
        return PatchResult(ok=False, error=str(exc))

    diff_chunks: list[str] = []
    changed_rel: list[str] = []
    for target, orig_text, updated_text, is_delete in planned_writes:
        rel = target.relative_to(root).as_posix()
        changed_rel.append(rel)
        diff_chunks.extend(
            difflib.unified_diff(
                orig_text.splitlines(keepends=True),
                [] if is_delete else updated_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile="/dev/null" if is_delete else f"b/{rel}",
            )
        )

    if dry_run:
        return PatchResult(
            ok=True,
            changed_files=changed_rel,
            diff_summary="".join(diff_chunks),
        )

    snapshot = WorkspaceSnapshot(root, target_paths)
    try:
        for target, _orig, updated_text, is_delete in planned_writes:
            if is_delete:
                if target.exists():
                    target.unlink()
            else:
                atomic_write_text(target, updated_text)
    except Exception as exc:  # pragma: no cover - defensive rollback
        snapshot.restore()
        return PatchResult(
            ok=False,
            error=f"Write failed and rolled back: {exc}",
            rolled_back=True,
        )

    return PatchResult(
        ok=True,
        changed_files=changed_rel,
        diff_summary="".join(diff_chunks),
    )


def _find_ast_symbol(
    tree: ast.Module, symbol_name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | None:
    parts = [p for p in symbol_name.split(".") if p]
    if not parts:
        return None
    current_body: list[ast.stmt] = tree.body
    for cls_name in parts[:-1]:
        next_class: ast.ClassDef | None = None
        for node in current_body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                next_class = node
                break
        if next_class is None:
            return None
        current_body = next_class.body
    target_name = parts[-1]
    for node in current_body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and node.name == target_name:
            return node
    return None


def _reindent_block(new_source: str, indent: str) -> list[str]:
    cleaned = new_source.strip("\n")
    raw_lines = cleaned.splitlines()
    if not raw_lines:
        return []
    # Strip common leading indentation from new_source before applying target indent
    non_empty = [ln for ln in raw_lines if ln.strip()]
    min_lead = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty) if non_empty else 0
    return [
        (indent + ln[min_lead:]) if ln.strip() else ""
        for ln in raw_lines
    ]


def patch_python_symbol(
    workspace_root: Path,
    file_path: str | Path,
    symbol_name: str,
    new_source: str,
    *,
    validate_syntax: bool = True,
) -> PatchResult:
    """AST-aware replacement of a Python function, class, or Class.method with syntax validation."""
    root = workspace_root.resolve()
    try:
        target = resolve_workspace_path(root, file_path, reject_symlinks=True)
    except WorkspaceEscapeError as exc:
        return PatchResult(ok=False, error=str(exc), blocked_reason="workspace_escape")

    if not target.exists():
        return PatchResult(ok=False, error=f"Target file does not exist: {file_path}")
    if not target.is_file():
        return PatchResult(ok=False, error=f"Target path is not a file: {file_path}")

    orig_text = target.read_text(encoding="utf-8")
    try:
        tree = ast.parse(orig_text, filename=str(target))
    except SyntaxError as exc:
        return PatchResult(ok=False, error=f"Existing file has SyntaxError: {exc}")

    node = _find_ast_symbol(tree, symbol_name)
    if node is None:
        return PatchResult(
            ok=False,
            error=f"Symbol '{symbol_name}' not found in '{file_path}'",
        )

    start_line = (
        node.decorator_list[0].lineno if node.decorator_list else node.lineno
    )
    end_line = node.end_lineno
    if end_line is None:
        return PatchResult(
            ok=False, error=f"Unable to determine end line for symbol '{symbol_name}'"
        )

    orig_lines = orig_text.splitlines()
    first_line = orig_lines[start_line - 1]
    indent = first_line[: len(first_line) - len(first_line.lstrip(" "))]
    replacement_lines = _reindent_block(new_source, indent)

    updated_lines = (
        orig_lines[: start_line - 1]
        + replacement_lines
        + orig_lines[end_line:]
    )
    updated_text = "\n".join(updated_lines)
    if orig_text.endswith("\n") or not orig_text:
        updated_text += "\n"

    if validate_syntax:
        try:
            ast.parse(updated_text, filename=str(target))
        except SyntaxError as exc:
            return PatchResult(
                ok=False,
                error=f"Replacement for '{symbol_name}' introduced SyntaxError: {exc}",
            )

    atomic_write_text(target, updated_text)
    rel = target.relative_to(root).as_posix()
    diff_text = "".join(
        difflib.unified_diff(
            orig_text.splitlines(keepends=True),
            updated_text.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
    )
    return PatchResult(ok=True, changed_files=[rel], diff_summary=diff_text)


def apply_patch_with_rollback(
    workspace_root: Path,
    apply_fn: Callable[[], PatchResult],
    *,
    affected_paths: Iterable[str | Path],
    verify_fn: Callable[[], tuple[bool, str]] | None = None,
    rollback_on_failure: bool = True,
) -> PatchResult:
    """Snapshot affected paths, run `apply_fn`, optionally verify, and roll back on failure."""
    root = workspace_root.resolve()
    try:
        resolved_paths = [resolve_workspace_path(root, p) for p in affected_paths]
        snapshot = WorkspaceSnapshot(root, resolved_paths)
    except WorkspaceEscapeError as exc:
        return PatchResult(ok=False, error=str(exc), blocked_reason="workspace_escape")
    except PatchError as exc:
        return PatchResult(ok=False, error=str(exc))
    result = apply_fn()
    if not result.ok:
        if rollback_on_failure:
            snapshot.restore()
            result.rolled_back = True
        return result

    if verify_fn is not None:
        passed, verify_msg = verify_fn()
        if not passed:
            if rollback_on_failure:
                snapshot.restore()
                return PatchResult(
                    ok=False,
                    changed_files=[],
                    diff_summary=result.diff_summary,
                    error=f"Verification failed and patch rolled back: {verify_msg}",
                    rolled_back=True,
                )
            return PatchResult(
                ok=False,
                changed_files=result.changed_files,
                diff_summary=result.diff_summary,
                error=f"Verification failed: {verify_msg}",
                rolled_back=False,
            )

    return result
