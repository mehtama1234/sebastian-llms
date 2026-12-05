"""Pure-stdlib Cross-Repo Semantic Code Graph & Monorepo Context Engine.

Indexes multiple polyglot repositories into a persistent SQLite graph using
Python stdlib `ast` for Python (`.py`) and deterministic structural regex
indexers for Go (`.go`), Rust (`.rs`), and TypeScript/JavaScript
(`.ts`, `.tsx`, `.js`, `.mjs`).

Key architectural invariants:
- 100% pure Python standard library (zero third-party dependencies).
- Zero SQLite WAL sidecars (`PRAGMA journal_mode = DELETE;` so `-wal` and
  `-shm` files are never created on disk).
- Deferred/on-demand context packing via `query_impact_slice(...)` respecting
  `ToolOutputCapper` and `PolicyEnvelope` with exact `repo/file:line` citations
  and a deterministic SHA-256 index digest.
- Note on regex indexers: Go, Rust, and TS/JS extraction uses deterministic
  structural regular expressions rather than external tree-sitter grammars;
  macro-generated symbols or deeply aliased dynamic imports may not be
  captured.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import random
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .guardrails import PolicyEnvelope, ToolOutputCapper
from .prompting import estimate_tokens

DEFAULT_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    "__pycache__",
    "node_modules",
    "target",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "dist",
    "build",
)

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".go": "go",
    ".rs": "rust",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".mjs": "javascript",
}

_COMMON_STOP_SYMBOLS: frozenset[str] = frozenset(
    {
        "main",
        "init",
        "new",
        "run",
        "get",
        "set",
        "add",
        "put",
        "pop",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "tuple",
        "type",
        "print",
        "error",
        "errors",
        "err",
        "ok",
        "self",
        "cls",
        "super",
        "this",
        "from",
        "import",
        "return",
        "async",
        "await",
        "test",
        "tests",
        "setup",
        "teardown",
        "close",
        "open",
        "read",
        "write",
        "parse",
        "format",
        "fmt",
        "json",
        "http",
        "log",
        "info",
        "warn",
        "debug",
        "default",
        "value",
        "values",
        "keys",
        "items",
        "append",
        "extend",
        "update",
        "clone",
        "copy",
        "push",
        "map",
        "filter",
        "reduce",
        "match",
        "some",
        "none",
        "true",
        "false",
        "null",
        "undefined",
        "assert",
        "expect",
        "describe",
        "it",
    }
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphNode:
    """A semantic symbol or file node stored in the multi-repo code graph."""

    node_id: str
    repo: str
    file_path: str
    language: str
    kind: str  # "file" | "class" | "function" | "method" | "export"
    name: str
    qualname: str
    line_start: int
    line_end: int
    signature: str = ""
    snippet: str = ""
    is_test: bool = False

    @property
    def citation(self) -> str:
        return f"{self.repo}/{self.file_path}:{self.line_start}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "repo": self.repo,
            "file_path": self.file_path,
            "language": self.language,
            "kind": self.kind,
            "name": self.name,
            "qualname": self.qualname,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "signature": self.signature,
            "snippet": self.snippet,
            "is_test": self.is_test,
            "citation": self.citation,
        }


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """A directed relationship between two nodes in the code graph."""

    src_id: str
    dst_id: str
    edge_kind: str  # "imports" | "calls" | "inherits" | "cross_repo_ref" | "tests"
    line_no: int = 0
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "edge_kind": self.edge_kind,
            "line_no": self.line_no,
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class ImpactSliceItem:
    """A ranked node included in a budgeted impact slice."""

    node: GraphNode
    hop_distance: int
    relation: str
    relevance_score: float
    citation: str
    est_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node.node_id,
            "repo": self.node.repo,
            "file_path": self.node.file_path,
            "language": self.node.language,
            "kind": self.node.kind,
            "name": self.node.name,
            "qualname": self.node.qualname,
            "line_start": self.node.line_start,
            "line_end": self.node.line_end,
            "is_test": self.node.is_test,
            "hop_distance": self.hop_distance,
            "relation": self.relation,
            "relevance_score": round(self.relevance_score, 4),
            "citation": self.citation,
            "est_tokens": self.est_tokens,
        }


@dataclass(frozen=True, slots=True)
class ImpactSlice:
    """Token-budgeted blast-radius context pack returned by `query_impact_slice`."""

    query: str
    max_hops: int
    token_budget: int
    index_sha256: str
    matched_targets: tuple[GraphNode, ...]
    items: tuple[ImpactSliceItem, ...]
    test_citations: tuple[str, ...]
    cross_repo_repos: tuple[str, ...]
    rendered_context: str
    estimated_tokens: int
    truncated_by_budget: bool
    dropped_items: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "max_hops": self.max_hops,
            "token_budget": self.token_budget,
            "index_sha256": self.index_sha256,
            "matched_targets": [n.to_dict() for n in self.matched_targets],
            "items": [item.to_dict() for item in self.items],
            "test_citations": list(self.test_citations),
            "cross_repo_repos": list(self.cross_repo_repos),
            "rendered_context": self.rendered_context,
            "estimated_tokens": self.estimated_tokens,
            "truncated_by_budget": self.truncated_by_budget,
            "dropped_items": self.dropped_items,
        }


# ---------------------------------------------------------------------------
# Internal extraction helpers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _RawRef:
    src_id: str
    target_name: str
    edge_kind: str
    line_no: int
    evidence: str


def _make_node_id(repo: str, file_path: str, kind: str, qualname: str) -> str:
    return f"{repo}:{file_path}:{kind}:{qualname}"


def _bounded_snippet(lines: Sequence[str], start_1idx: int, end_1idx: int, max_lines: int = 8, max_chars: int = 420) -> str:
    if not lines:
        return ""
    s = max(0, start_1idx - 1)
    e = min(len(lines), max(s + 1, min(end_1idx, s + max_lines)))
    excerpt = "\n".join(lines[s:e]).strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 3].rstrip() + "..."
    return excerpt


def _is_test_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lower()
    parts = norm.split("/")
    fname = parts[-1]
    if any(p in {"test", "tests", "__tests__", "spec"} for p in parts[:-1]):
        return True
    if fname.startswith("test_") and fname.endswith(".py"):
        return True
    if fname.endswith(("_test.py", "_test.go", "_test.rs")):
        return True
    if any(fname.endswith(sfx) for sfx in (".test.ts", ".spec.ts", ".test.tsx", ".test.js", ".spec.js", ".test.mjs")):
        return True
    return False


def _find_block_end_line(lines: Sequence[str], start_idx: int) -> int:
    """Estimate closing line (1-indexed) of a brace-delimited block."""
    depth = 0
    seen_brace = False
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        for ch in line:
            if ch == "{":
                depth += 1
                seen_brace = True
            elif ch == "}":
                depth -= 1
                if seen_brace and depth <= 0:
                    return idx + 1
        if not seen_brace and idx - start_idx >= 3:
            return start_idx + 1
    return min(len(lines), start_idx + 1)


def _extract_python_file(
    repo: str,
    rel_path: str,
    source: str,
) -> tuple[list[GraphNode], list[_RawRef]]:
    lines = source.splitlines()
    file_is_test = _is_test_path(rel_path)
    file_node_id = _make_node_id(repo, rel_path, "file", rel_path)
    nodes: list[GraphNode] = [
        GraphNode(
            node_id=file_node_id,
            repo=repo,
            file_path=rel_path,
            language="python",
            kind="file",
            name=Path(rel_path).name,
            qualname=rel_path,
            line_start=1,
            line_end=max(1, len(lines)),
            signature=f"file {rel_path}",
            snippet=_bounded_snippet(lines, 1, min(len(lines), 6), max_lines=6, max_chars=240),
            is_test=file_is_test,
        )
    ]
    refs: list[_RawRef] = []

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return nodes, refs

    def _collect_calls(node: ast.AST, owner_id: str, owner_is_test: bool) -> None:
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                call_name = ""
                if isinstance(child.func, ast.Name):
                    call_name = child.func.id
                elif isinstance(child.func, ast.Attribute):
                    call_name = child.func.attr
                if call_name and call_name not in _COMMON_STOP_SYMBOLS:
                    lineno = getattr(child, "lineno", 1)
                    refs.append(_RawRef(owner_id, call_name, "calls", lineno, f"call {call_name}"))
                    if owner_is_test:
                        refs.append(_RawRef(owner_id, call_name, "tests", lineno, f"test calls {call_name}"))
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                if child.id and child.id[0].isupper() and child.id not in _COMMON_STOP_SYMBOLS:
                    lineno = getattr(child, "lineno", 1)
                    refs.append(_RawRef(owner_id, child.id, "calls", lineno, f"ref {child.id}"))
                    if owner_is_test:
                        refs.append(_RawRef(owner_id, child.id, "tests", lineno, f"test refs {child.id}"))

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                mod = alias.name.split(".")[-1]
                refs.append(_RawRef(file_node_id, mod, "imports", stmt.lineno, f"import {alias.name}"))
                if file_is_test:
                    refs.append(_RawRef(file_node_id, mod, "tests", stmt.lineno, f"test imports {alias.name}"))
        elif isinstance(stmt, ast.ImportFrom):
            mod_name = stmt.module or ""
            for alias in stmt.names:
                target = alias.name if alias.name != "*" else mod_name.split(".")[-1]
                if target:
                    refs.append(_RawRef(file_node_id, target, "imports", stmt.lineno, f"from {mod_name} import {alias.name}"))
                    if file_is_test:
                        refs.append(_RawRef(file_node_id, target, "tests", stmt.lineno, f"test imports {target}"))
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in stmt.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                exp_name = elt.value.strip()
                                if exp_name:
                                    exp_id = _make_node_id(repo, rel_path, "export", exp_name)
                                    nodes.append(
                                        GraphNode(
                                            node_id=exp_id,
                                            repo=repo,
                                            file_path=rel_path,
                                            language="python",
                                            kind="export",
                                            name=exp_name,
                                            qualname=exp_name,
                                            line_start=stmt.lineno,
                                            line_end=getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                                            signature=f"__all__ export {exp_name}",
                                            snippet=_bounded_snippet(lines, stmt.lineno, stmt.lineno, max_lines=2),
                                            is_test=file_is_test,
                                        )
                                    )
                                    refs.append(_RawRef(exp_id, exp_name, "imports", stmt.lineno, f"export {exp_name}"))
        elif isinstance(stmt, ast.ClassDef):
            cls_is_test = file_is_test or stmt.name.startswith("Test")
            cls_end = getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno
            cls_id = _make_node_id(repo, rel_path, "class", stmt.name)
            base_names: list[str] = []
            for base in stmt.bases:
                if isinstance(base, ast.Name):
                    base_names.append(base.id)
                elif isinstance(base, ast.Attribute):
                    base_names.append(base.attr)
            sig = f"class {stmt.name}({', '.join(base_names)})" if base_names else f"class {stmt.name}"
            nodes.append(
                GraphNode(
                    node_id=cls_id,
                    repo=repo,
                    file_path=rel_path,
                    language="python",
                    kind="class",
                    name=stmt.name,
                    qualname=stmt.name,
                    line_start=stmt.lineno,
                    line_end=cls_end,
                    signature=sig,
                    snippet=_bounded_snippet(lines, stmt.lineno, cls_end),
                    is_test=cls_is_test,
                )
            )
            for bname in base_names:
                refs.append(_RawRef(cls_id, bname, "inherits", stmt.lineno, f"{stmt.name} inherits {bname}"))
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_is_test = cls_is_test or item.name.startswith("test_")
                    m_end = getattr(item, "end_lineno", item.lineno) or item.lineno
                    m_qual = f"{stmt.name}.{item.name}"
                    m_id = _make_node_id(repo, rel_path, "method", m_qual)
                    args = [a.arg for a in item.args.args]
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    nodes.append(
                        GraphNode(
                            node_id=m_id,
                            repo=repo,
                            file_path=rel_path,
                            language="python",
                            kind="method",
                            name=item.name,
                            qualname=m_qual,
                            line_start=item.lineno,
                            line_end=m_end,
                            signature=f"{prefix} {m_qual}({', '.join(args)})",
                            snippet=_bounded_snippet(lines, item.lineno, m_end),
                            is_test=m_is_test,
                        )
                    )
                    _collect_calls(item, m_id, m_is_test)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_is_test = file_is_test or stmt.name.startswith("test_")
            fn_end = getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno
            fn_id = _make_node_id(repo, rel_path, "function", stmt.name)
            args = [a.arg for a in stmt.args.args]
            prefix = "async def" if isinstance(stmt, ast.AsyncFunctionDef) else "def"
            nodes.append(
                GraphNode(
                    node_id=fn_id,
                    repo=repo,
                    file_path=rel_path,
                    language="python",
                    kind="function",
                    name=stmt.name,
                    qualname=stmt.name,
                    line_start=stmt.lineno,
                    line_end=fn_end,
                    signature=f"{prefix} {stmt.name}({', '.join(args)})",
                    snippet=_bounded_snippet(lines, stmt.lineno, fn_end),
                    is_test=fn_is_test,
                )
            )
            _collect_calls(stmt, fn_id, fn_is_test)

    return nodes, refs


_GO_IMPORT_SINGLE_RE = re.compile(r'^\s*import\s+(?:[A-Za-z0-9_.]+\s+)?"([^"]+)"')
_GO_IMPORT_STR_RE = re.compile(r'"([^"]+)"')
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)\b")
_GO_METHOD_RE = re.compile(
    r"^\s*func\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s+\*?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"
)
_GO_FUNC_RE = re.compile(r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
_CALL_SITE_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _extract_go_file(
    repo: str,
    rel_path: str,
    source: str,
) -> tuple[list[GraphNode], list[_RawRef]]:
    lines = source.splitlines()
    file_is_test = _is_test_path(rel_path)
    file_node_id = _make_node_id(repo, rel_path, "file", rel_path)
    nodes: list[GraphNode] = [
        GraphNode(
            node_id=file_node_id,
            repo=repo,
            file_path=rel_path,
            language="go",
            kind="file",
            name=Path(rel_path).name,
            qualname=rel_path,
            line_start=1,
            line_end=max(1, len(lines)),
            signature=f"file {rel_path}",
            snippet=_bounded_snippet(lines, 1, min(len(lines), 6), max_lines=6, max_chars=240),
            is_test=file_is_test,
        )
    ]
    refs: list[_RawRef] = []
    in_import_block = False

    for idx, line in enumerate(lines):
        lineno = idx + 1
        stripped = line.strip()
        if stripped.startswith("import ("):
            in_import_block = True
            continue
        if in_import_block:
            if stripped == ")":
                in_import_block = False
                continue
            m_imp = _GO_IMPORT_STR_RE.search(stripped)
            if m_imp:
                pkg = m_imp.group(1).split("/")[-1]
                refs.append(_RawRef(file_node_id, pkg, "imports", lineno, f'import "{m_imp.group(1)}"'))
            continue

        m_single = _GO_IMPORT_SINGLE_RE.match(line)
        if m_single:
            pkg = m_single.group(1).split("/")[-1]
            refs.append(_RawRef(file_node_id, pkg, "imports", lineno, f'import "{m_single.group(1)}"'))
            continue

        m_type = _GO_TYPE_RE.match(line)
        if m_type:
            tname, tkind = m_type.group(1), m_type.group(2)
            end_line = _find_block_end_line(lines, idx)
            nid = _make_node_id(repo, rel_path, "class", tname)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language="go",
                    kind="class",
                    name=tname,
                    qualname=tname,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"type {tname} {tkind}",
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=file_is_test,
                )
            )
            continue

        m_meth = _GO_METHOD_RE.match(line)
        if m_meth:
            recv, mname, params = m_meth.group(1), m_meth.group(2), m_meth.group(3).strip()
            end_line = _find_block_end_line(lines, idx)
            qual = f"{recv}.{mname}"
            is_test = file_is_test or mname.startswith("Test")
            nid = _make_node_id(repo, rel_path, "method", qual)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language="go",
                    kind="method",
                    name=mname,
                    qualname=qual,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"func ({recv}) {mname}({params})",
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=is_test,
                )
            )
            body = "\n".join(lines[idx:end_line])
            for cm in _CALL_SITE_RE.finditer(body):
                callee = cm.group(1)
                if callee != mname and callee not in _COMMON_STOP_SYMBOLS:
                    refs.append(_RawRef(nid, callee, "calls", lineno, f"call {callee}"))
                    if is_test:
                        refs.append(_RawRef(nid, callee, "tests", lineno, f"test calls {callee}"))
            continue

        m_func = _GO_FUNC_RE.match(line)
        if m_func:
            fname, params = m_func.group(1), m_func.group(2).strip()
            end_line = _find_block_end_line(lines, idx)
            is_test = file_is_test or fname.startswith("Test")
            nid = _make_node_id(repo, rel_path, "function", fname)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language="go",
                    kind="function",
                    name=fname,
                    qualname=fname,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"func {fname}({params})",
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=is_test,
                )
            )
            body = "\n".join(lines[idx:end_line])
            for cm in _CALL_SITE_RE.finditer(body):
                callee = cm.group(1)
                if callee != fname and callee not in _COMMON_STOP_SYMBOLS:
                    refs.append(_RawRef(nid, callee, "calls", lineno, f"call {callee}"))
                    if is_test:
                        refs.append(_RawRef(nid, callee, "tests", lineno, f"test calls {callee}"))

    return nodes, refs


_RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([A-Za-z0-9_:{}*,\s]+);")
_RUST_TYPE_RE = re.compile(r"^\s*(pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)")
_RUST_IMPL_RE = re.compile(r"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)")
_RUST_FN_RE = re.compile(
    r"^\s*(pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)"
)


def _extract_rust_file(
    repo: str,
    rel_path: str,
    source: str,
) -> tuple[list[GraphNode], list[_RawRef]]:
    lines = source.splitlines()
    file_is_test = _is_test_path(rel_path)
    file_node_id = _make_node_id(repo, rel_path, "file", rel_path)
    nodes: list[GraphNode] = [
        GraphNode(
            node_id=file_node_id,
            repo=repo,
            file_path=rel_path,
            language="rust",
            kind="file",
            name=Path(rel_path).name,
            qualname=rel_path,
            line_start=1,
            line_end=max(1, len(lines)),
            signature=f"file {rel_path}",
            snippet=_bounded_snippet(lines, 1, min(len(lines), 6), max_lines=6, max_chars=240),
            is_test=file_is_test,
        )
    ]
    refs: list[_RawRef] = []
    current_impl: str | None = None
    impl_end_line = -1
    next_fn_is_test = False
    in_mod_tests = False

    for idx, line in enumerate(lines):
        lineno = idx + 1
        stripped = line.strip()
        if current_impl is not None and lineno > impl_end_line:
            current_impl = None

        if "#[test]" in stripped or "#[cfg(test)]" in stripped:
            next_fn_is_test = True
            if "#[cfg(test)]" in stripped:
                in_mod_tests = True
            continue
        if re.match(r"^\s*mod\s+tests\b", line):
            in_mod_tests = True
            continue

        m_use = _RUST_USE_RE.match(line)
        if m_use:
            raw_use = m_use.group(1)
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", raw_use):
                if token not in _COMMON_STOP_SYMBOLS and token not in {"crate", "super", "self", "std"}:
                    refs.append(_RawRef(file_node_id, token, "imports", lineno, f"use {raw_use.strip()}"))
            continue

        m_type = _RUST_TYPE_RE.match(line)
        if m_type:
            pub_kw, tkind, tname = m_type.group(1) or "", m_type.group(2), m_type.group(3)
            end_line = _find_block_end_line(lines, idx)
            nid = _make_node_id(repo, rel_path, "class", tname)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language="rust",
                    kind="class",
                    name=tname,
                    qualname=tname,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"{pub_kw}{tkind} {tname}".strip(),
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=file_is_test or in_mod_tests,
                )
            )
            continue

        m_impl = _RUST_IMPL_RE.match(line)
        if m_impl:
            current_impl = m_impl.group(1)
            impl_end_line = _find_block_end_line(lines, idx)
            continue

        m_fn = _RUST_FN_RE.match(line)
        if m_fn:
            pub_kw, fname, params = m_fn.group(1) or "", m_fn.group(2), m_fn.group(3).strip()
            end_line = _find_block_end_line(lines, idx)
            is_test = file_is_test or in_mod_tests or next_fn_is_test or fname.startswith("test_")
            next_fn_is_test = False
            if current_impl is not None:
                kind = "method"
                qual = f"{current_impl}.{fname}"
            else:
                kind = "function"
                qual = fname
            nid = _make_node_id(repo, rel_path, kind, qual)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language="rust",
                    kind=kind,
                    name=fname,
                    qualname=qual,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"{pub_kw}fn {qual}({params})".strip(),
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=is_test,
                )
            )
            body = "\n".join(lines[idx:end_line])
            for cm in _CALL_SITE_RE.finditer(body):
                callee = cm.group(1)
                if callee != fname and callee not in _COMMON_STOP_SYMBOLS:
                    refs.append(_RawRef(nid, callee, "calls", lineno, f"call {callee}"))
                    if is_test:
                        refs.append(_RawRef(nid, callee, "tests", lineno, f"test calls {callee}"))

    return nodes, refs


_TS_IMPORT_RE = re.compile(r"""^\s*import\s+(?:\{([^}]+)\}|([A-Za-z_][A-Za-z0-9_]*))\s+from\s+['"]([^'"]+)['"]""")
_TS_CLASS_RE = re.compile(
    r"^\s*(export\s+)?(class|interface)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+extends\s+([A-Za-z_][A-Za-z0-9_]*))?"
)
_TS_FUNC_RE = re.compile(
    r"^\s*(export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)"
)
_TS_ARROW_EXPORT_RE = re.compile(
    r"^\s*export\s+const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?\(([^)]*)\)"
)
_TS_TEST_CALL_RE = re.compile(r"""^\s*(?:test|it)\s*\(\s*['"]([^'"]+)['"]""")


def _extract_ts_js_file(
    repo: str,
    rel_path: str,
    source: str,
    language: str,
) -> tuple[list[GraphNode], list[_RawRef]]:
    lines = source.splitlines()
    file_is_test = _is_test_path(rel_path)
    file_node_id = _make_node_id(repo, rel_path, "file", rel_path)
    nodes: list[GraphNode] = [
        GraphNode(
            node_id=file_node_id,
            repo=repo,
            file_path=rel_path,
            language=language,
            kind="file",
            name=Path(rel_path).name,
            qualname=rel_path,
            line_start=1,
            line_end=max(1, len(lines)),
            signature=f"file {rel_path}",
            snippet=_bounded_snippet(lines, 1, min(len(lines), 6), max_lines=6, max_chars=240),
            is_test=file_is_test,
        )
    ]
    refs: list[_RawRef] = []

    for idx, line in enumerate(lines):
        lineno = idx + 1
        m_imp = _TS_IMPORT_RE.match(line)
        if m_imp:
            braced, default_name, mod_path = m_imp.group(1), m_imp.group(2), m_imp.group(3)
            imported: list[str] = []
            if braced:
                for tok in braced.split(","):
                    part = tok.strip().split(" as ")[0].strip()
                    if part:
                        imported.append(part)
            if default_name:
                imported.append(default_name)
            for sym in imported:
                refs.append(_RawRef(file_node_id, sym, "imports", lineno, f"import {sym} from {mod_path}"))
                if file_is_test:
                    refs.append(_RawRef(file_node_id, sym, "tests", lineno, f"test imports {sym}"))
            continue

        m_cls = _TS_CLASS_RE.match(line)
        if m_cls:
            exp_kw, ckind, cname, base_name = m_cls.group(1) or "", m_cls.group(2), m_cls.group(3), m_cls.group(4)
            end_line = _find_block_end_line(lines, idx)
            nid = _make_node_id(repo, rel_path, "class", cname)
            sig = f"{exp_kw}{ckind} {cname}" + (f" extends {base_name}" if base_name else "")
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language=language,
                    kind="class",
                    name=cname,
                    qualname=cname,
                    line_start=lineno,
                    line_end=end_line,
                    signature=sig.strip(),
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=file_is_test,
                )
            )
            if base_name:
                refs.append(_RawRef(nid, base_name, "inherits", lineno, f"{cname} extends {base_name}"))
            continue

        m_fn = _TS_FUNC_RE.match(line)
        if m_fn:
            exp_kw, fname, params = m_fn.group(1) or "", m_fn.group(2), m_fn.group(3).strip()
            end_line = _find_block_end_line(lines, idx)
            is_test = file_is_test or fname.startswith("test")
            nid = _make_node_id(repo, rel_path, "function", fname)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language=language,
                    kind="function",
                    name=fname,
                    qualname=fname,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"{exp_kw}function {fname}({params})".strip(),
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=is_test,
                )
            )
            body = "\n".join(lines[idx:end_line])
            for cm in _CALL_SITE_RE.finditer(body):
                callee = cm.group(1)
                if callee != fname and callee not in _COMMON_STOP_SYMBOLS:
                    refs.append(_RawRef(nid, callee, "calls", lineno, f"call {callee}"))
                    if is_test:
                        refs.append(_RawRef(nid, callee, "tests", lineno, f"test calls {callee}"))
            continue

        m_arrow = _TS_ARROW_EXPORT_RE.match(line)
        if m_arrow:
            fname, params = m_arrow.group(1), m_arrow.group(2).strip()
            end_line = _find_block_end_line(lines, idx)
            nid = _make_node_id(repo, rel_path, "export", fname)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language=language,
                    kind="export",
                    name=fname,
                    qualname=fname,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f"export const {fname} = ({params})",
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=file_is_test,
                )
            )
            body = "\n".join(lines[idx:end_line])
            for cm in _CALL_SITE_RE.finditer(body):
                callee = cm.group(1)
                if callee != fname and callee not in _COMMON_STOP_SYMBOLS:
                    refs.append(_RawRef(nid, callee, "calls", lineno, f"call {callee}"))
            continue

        m_test = _TS_TEST_CALL_RE.match(line)
        if m_test:
            tlabel = re.sub(r"[^A-Za-z0-9_]+", "_", m_test.group(1)).strip("_") or f"test_line_{lineno}"
            end_line = _find_block_end_line(lines, idx)
            nid = _make_node_id(repo, rel_path, "function", tlabel)
            nodes.append(
                GraphNode(
                    node_id=nid,
                    repo=repo,
                    file_path=rel_path,
                    language=language,
                    kind="function",
                    name=tlabel,
                    qualname=tlabel,
                    line_start=lineno,
                    line_end=end_line,
                    signature=f'test("{m_test.group(1)}")',
                    snippet=_bounded_snippet(lines, lineno, end_line),
                    is_test=True,
                )
            )
            body = "\n".join(lines[idx:end_line])
            for cm in _CALL_SITE_RE.finditer(body):
                callee = cm.group(1)
                if callee not in _COMMON_STOP_SYMBOLS:
                    refs.append(_RawRef(nid, callee, "calls", lineno, f"call {callee}"))
                    refs.append(_RawRef(nid, callee, "tests", lineno, f"test calls {callee}"))

    return nodes, refs


# ---------------------------------------------------------------------------
# CodeGraphEngine (SQLite-backed, DELETE journal mode -> 0 WAL sidecars)
# ---------------------------------------------------------------------------


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repos (
    repo_name TEXT PRIMARY KEY,
    root_path TEXT NOT NULL,
    file_count INTEGER NOT NULL DEFAULT 0,
    content_sha256 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    qualname TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    is_test INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes (name);
CREATE INDEX IF NOT EXISTS idx_nodes_qualname ON nodes (qualname);
CREATE INDEX IF NOT EXISTS idx_nodes_repo_file ON nodes (repo, file_path);

CREATE TABLE IF NOT EXISTS edges (
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    edge_kind TEXT NOT NULL,
    line_no INTEGER NOT NULL DEFAULT 0,
    evidence TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src_id, dst_id, edge_kind, line_no)
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges (src_id, edge_kind);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges (dst_id, edge_kind);
"""


class CodeGraphEngine:
    """Persistent pure-stdlib SQLite semantic code graph spanning multiple repositories."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path_str = str(db_path)
        self._is_memory = self._db_path_str == ":memory:"
        if not self._is_memory:
            p = Path(self._db_path_str)
            p.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = sqlite3.connect(self._db_path_str)
        self._conn.row_factory = sqlite3.Row
        # Zero WAL sidecar invariant: DELETE journal mode never creates -wal/-shm files.
        self._conn.execute("PRAGMA journal_mode = DELETE;")
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()
        # In-memory cache of raw parsed references & file sources for cross-repo linking
        self._pending_refs: list[tuple[str, _RawRef]] = []
        self._file_sources: dict[tuple[str, str], str] = {}

    def __enter__(self) -> CodeGraphEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("CodeGraphEngine connection is closed.")
        return self._conn

    def index_repository(
        self,
        repo_name: str,
        repo_root: Path | str,
        *,
        exclude_dirs: Sequence[str] = DEFAULT_EXCLUDE_DIRS,
        link_cross_repo: bool = True,
    ) -> dict[str, int]:
        """Index a single repository deterministically into SQLite."""
        conn = self._require_conn()
        root = Path(repo_root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Repository root does not exist: {root}")
        excluded = set(exclude_dirs)

        # Clear any prior rows for this repo so re-indexing is idempotent
        conn.execute(
            "DELETE FROM edges WHERE src_id LIKE ? OR dst_id LIKE ?",
            (f"{repo_name}:%", f"{repo_name}:%"),
        )
        conn.execute("DELETE FROM nodes WHERE repo = ?", (repo_name,))
        conn.execute("DELETE FROM repos WHERE repo_name = ?", (repo_name,))
        self._pending_refs = [(r, ref) for (r, ref) in self._pending_refs if r != repo_name]
        for key in [k for k in self._file_sources if k[0] == repo_name]:
            del self._file_sources[key]

        file_paths: list[tuple[str, Path, str]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in excluded and not d.startswith("."))
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                # Reject symlinks escaping repo_root
                try:
                    resolved = full.resolve()
                    if not resolved.is_relative_to(root):
                        continue
                except OSError:
                    continue
                lang = SUPPORTED_EXTENSIONS.get(full.suffix.lower())
                if lang is None:
                    continue
                rel_posix = full.relative_to(root).as_posix()
                file_paths.append((rel_posix, resolved, lang))

        file_paths.sort(key=lambda item: item[0])
        repo_hasher = hashlib.sha256()
        nodes_inserted = 0

        for rel_posix, resolved_path, lang in file_paths:
            try:
                source = resolved_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            repo_hasher.update(rel_posix.encode("utf-8"))
            repo_hasher.update(b"\x00")
            repo_hasher.update(source.encode("utf-8"))
            repo_hasher.update(b"\n")
            self._file_sources[(repo_name, rel_posix)] = source

            if lang == "python":
                file_nodes, file_refs = _extract_python_file(repo_name, rel_posix, source)
            elif lang == "go":
                file_nodes, file_refs = _extract_go_file(repo_name, rel_posix, source)
            elif lang == "rust":
                file_nodes, file_refs = _extract_rust_file(repo_name, rel_posix, source)
            else:
                file_nodes, file_refs = _extract_ts_js_file(repo_name, rel_posix, source, lang)

            for node in file_nodes:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO nodes (
                        node_id, repo, file_path, language, kind, name, qualname,
                        line_start, line_end, signature, snippet, is_test
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node.node_id,
                        node.repo,
                        node.file_path,
                        node.language,
                        node.kind,
                        node.name,
                        node.qualname,
                        node.line_start,
                        node.line_end,
                        node.signature,
                        node.snippet,
                        1 if node.is_test else 0,
                    ),
                )
                nodes_inserted += 1
            for ref in file_refs:
                self._pending_refs.append((repo_name, ref))

        conn.execute(
            """
            INSERT OR REPLACE INTO repos (repo_name, root_path, file_count, content_sha256)
            VALUES (?, ?, ?, ?)
            """,
            (repo_name, str(root), len(file_paths), repo_hasher.hexdigest()),
        )
        conn.commit()

        edges_linked = 0
        if link_cross_repo:
            edges_linked = self._link_cross_repo_edges()

        return {
            "files": len(file_paths),
            "nodes": nodes_inserted,
            "edges": edges_linked,
        }

    def index_repositories(
        self,
        repos: Mapping[str, Path | str],
        *,
        exclude_dirs: Sequence[str] = DEFAULT_EXCLUDE_DIRS,
    ) -> dict[str, Any]:
        """Index multiple repositories in deterministic sorted order and link cross-repo edges."""
        per_repo: dict[str, dict[str, int]] = {}
        for repo_name in sorted(repos.keys()):
            per_repo[repo_name] = self.index_repository(
                repo_name,
                repos[repo_name],
                exclude_dirs=exclude_dirs,
                link_cross_repo=False,
            )
        edges_linked = self._link_cross_repo_edges()
        summary = self.stats()
        summary["per_repo"] = per_repo
        summary["edges_linked"] = edges_linked
        return summary

    def _link_cross_repo_edges(self) -> int:
        """Resolve intra-repo and cross-repo edges (`imports`, `calls`, `inherits`, `cross_repo_ref`, `tests`)."""
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT node_id, repo, file_path, language, kind, name, qualname, line_start, line_end, is_test FROM nodes"
        ).fetchall()

        # Index symbol definitions by name and qualname
        defs_by_name: dict[str, list[sqlite3.Row]] = collections.defaultdict(list)
        defs_by_qualname: dict[str, list[sqlite3.Row]] = collections.defaultdict(list)
        nodes_by_id: dict[str, sqlite3.Row] = {}
        nodes_by_repo_file: dict[tuple[str, str], list[sqlite3.Row]] = collections.defaultdict(list)

        for row in rows:
            nodes_by_id[row["node_id"]] = row
            nodes_by_repo_file[(row["repo"], row["file_path"])].append(row)
            if row["kind"] != "file":
                defs_by_name[row["name"]].append(row)
                defs_by_qualname[row["qualname"]].append(row)

        edges_to_insert: set[tuple[str, str, str, int, str]] = set()

        # 1. Resolve raw extracted references (calls, imports, inherits, tests)
        for src_repo, ref in self._pending_refs:
            src_row = nodes_by_id.get(ref.src_id)
            if src_row is None:
                continue
            candidates = defs_by_qualname.get(ref.target_name) or defs_by_name.get(ref.target_name) or []
            if not candidates:
                continue
            # Prefer non-test definitions
            non_test = [c for c in candidates if not c["is_test"]]
            chosen = non_test if non_test else candidates
            for dst in chosen:
                if dst["node_id"] == ref.src_id:
                    continue
                if dst["repo"] == src_repo:
                    edges_to_insert.add((ref.src_id, dst["node_id"], ref.edge_kind, ref.line_no, ref.evidence))
                    if src_row["is_test"] and not dst["is_test"]:
                        edges_to_insert.add((ref.src_id, dst["node_id"], "tests", ref.line_no, f"test->{dst['name']}"))
                else:
                    edges_to_insert.add(
                        (
                            ref.src_id,
                            dst["node_id"],
                            "cross_repo_ref",
                            ref.line_no,
                            f"{src_repo}->{dst['repo']}:{dst['name']}",
                        )
                    )
                    if src_row["is_test"] and not dst["is_test"]:
                        edges_to_insert.add(
                            (
                                ref.src_id,
                                dst["node_id"],
                                "tests",
                                ref.line_no,
                                f"cross_repo_test->{dst['repo']}:{dst['name']}",
                            )
                        )

        # 2. Cross-repo identifier/contract scan across source files
        # Collect distinct non-test symbol names (>= 5 chars, non-stopword)
        exported_symbols: dict[str, list[sqlite3.Row]] = {}
        for sym_name, sym_rows in defs_by_name.items():
            if len(sym_name) < 5 or sym_name.lower() in _COMMON_STOP_SYMBOLS:
                continue
            non_test_defs = [r for r in sym_rows if not r["is_test"] and r["kind"] in ("class", "function", "method", "export")]
            if non_test_defs:
                exported_symbols[sym_name] = non_test_defs

        if exported_symbols:
            token_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{4,})\b")
            for (src_repo, rel_path), source in sorted(self._file_sources.items()):
                file_nodes = nodes_by_repo_file.get((src_repo, rel_path), [])
                if not file_nodes:
                    continue
                # Sort non-file nodes by line_start for enclosing-symbol lookup
                symbol_nodes = sorted(
                    [n for n in file_nodes if n["kind"] != "file"],
                    key=lambda r: (r["line_start"], r["line_end"]),
                )
                file_node = next((n for n in file_nodes if n["kind"] == "file"), file_nodes[0])
                for line_idx, line in enumerate(source.splitlines(), start=1):
                    # Skip pure single-line comments and docstring lines unless explicitly marked with contract/endpoint
                    stripped = line.strip()
                    is_comment = stripped.startswith(("#", "//", "/*", "*", '"""', "'''"))
                    if is_comment and "contract:" not in stripped.lower() and "endpoint:" not in stripped.lower():
                        continue
                    for match in token_re.finditer(line):
                        tok = match.group(1)
                        targets = exported_symbols.get(tok)
                        if not targets:
                            continue
                        # Find tightest enclosing symbol node at line_idx
                        enclosing = file_node
                        for sn in symbol_nodes:
                            if sn["line_start"] <= line_idx <= sn["line_end"]:
                                enclosing = sn
                        for dst in targets:
                            if dst["node_id"] == enclosing["node_id"]:
                                continue
                            if dst["repo"] != src_repo:
                                edges_to_insert.add(
                                    (
                                        enclosing["node_id"],
                                        dst["node_id"],
                                        "cross_repo_ref",
                                        line_idx,
                                        f"{src_repo}/{rel_path}:{line_idx}->{dst['repo']}:{dst['name']}",
                                    )
                                )
                                if enclosing["is_test"]:
                                    edges_to_insert.add(
                                        (
                                            enclosing["node_id"],
                                            dst["node_id"],
                                            "tests",
                                            line_idx,
                                            f"cross_repo_test->{dst['repo']}:{dst['name']}",
                                        )
                                    )
                            elif enclosing["is_test"] and not dst["is_test"]:
                                edges_to_insert.add(
                                    (
                                        enclosing["node_id"],
                                        dst["node_id"],
                                        "tests",
                                        line_idx,
                                        f"test->{dst['name']}",
                                    )
                                )

        if edges_to_insert:
            conn.executemany(
                """
                INSERT OR IGNORE INTO edges (src_id, dst_id, edge_kind, line_no, evidence)
                VALUES (?, ?, ?, ?, ?)
                """,
                sorted(edges_to_insert),
            )
            conn.commit()
        return len(edges_to_insert)

    def index_digest(self) -> str:
        """Return deterministic SHA-256 hex digest of the indexed graph."""
        conn = self._require_conn()
        hasher = hashlib.sha256()
        for row in conn.execute(
            "SELECT node_id, kind, line_start, line_end FROM nodes ORDER BY node_id ASC"
        ):
            hasher.update(
                f"N|{row['node_id']}|{row['kind']}|{row['line_start']}|{row['line_end']}\n".encode("utf-8")
            )
        for row in conn.execute(
            "SELECT src_id, dst_id, edge_kind, line_no FROM edges ORDER BY src_id ASC, dst_id ASC, edge_kind ASC, line_no ASC"
        ):
            hasher.update(
                f"E|{row['src_id']}|{row['dst_id']}|{row['edge_kind']}|{row['line_no']}\n".encode("utf-8")
            )
        return hasher.hexdigest()

    def stats(self) -> dict[str, Any]:
        """Return structured counts by repo, language, node kind, edge kind, and index_sha256."""
        conn = self._require_conn()
        repo_rows = conn.execute("SELECT repo_name, file_count, content_sha256 FROM repos ORDER BY repo_name ASC").fetchall()
        node_count = int(conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
        edge_count = int(conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
        by_lang = {
            row["language"]: int(row["cnt"])
            for row in conn.execute("SELECT language, COUNT(*) AS cnt FROM nodes GROUP BY language ORDER BY language ASC")
        }
        by_kind = {
            row["kind"]: int(row["cnt"])
            for row in conn.execute("SELECT kind, COUNT(*) AS cnt FROM nodes GROUP BY kind ORDER BY kind ASC")
        }
        by_edge = {
            row["edge_kind"]: int(row["cnt"])
            for row in conn.execute("SELECT edge_kind, COUNT(*) AS cnt FROM edges GROUP BY edge_kind ORDER BY edge_kind ASC")
        }
        return {
            "repo_count": len(repo_rows),
            "repos": [r["repo_name"] for r in repo_rows],
            "file_count": sum(int(r["file_count"]) for r in repo_rows),
            "node_count": node_count,
            "edge_count": edge_count,
            "nodes_by_language": by_lang,
            "nodes_by_kind": by_kind,
            "edges_by_kind": by_edge,
            "index_sha256": self.index_digest(),
        }

    def _row_to_node(self, row: sqlite3.Row) -> GraphNode:
        return GraphNode(
            node_id=row["node_id"],
            repo=row["repo"],
            file_path=row["file_path"],
            language=row["language"],
            kind=row["kind"],
            name=row["name"],
            qualname=row["qualname"],
            line_start=int(row["line_start"]),
            line_end=int(row["line_end"]),
            signature=row["signature"],
            snippet=row["snippet"],
            is_test=bool(row["is_test"]),
        )

    def _is_forbidden(self, node: GraphNode, policy_envelope: PolicyEnvelope | None) -> bool:
        if policy_envelope is None:
            return False
        if policy_envelope.is_path_forbidden(node.file_path) is not None:
            return True
        if policy_envelope.is_path_forbidden(f"{node.repo}/{node.file_path}") is not None:
            return True
        return False

    def _resolve_targets(self, symbol: str, policy_envelope: PolicyEnvelope | None) -> list[GraphNode]:
        conn = self._require_conn()
        q = symbol.strip()
        if not q:
            return []

        def _fetch(sql: str, params: tuple[Any, ...]) -> list[GraphNode]:
            rows = conn.execute(sql, params).fetchall()
            out = [self._row_to_node(r) for r in rows]
            return [n for n in out if not self._is_forbidden(n, policy_envelope)]

        # 1. Exact qualname (prefer non-test non-file definitions)
        exact_q = _fetch(
            "SELECT * FROM nodes WHERE qualname = ? ORDER BY is_test ASC, (kind = 'file') ASC, node_id ASC",
            (q,),
        )
        if exact_q:
            non_test = [n for n in exact_q if not n.is_test]
            return non_test or exact_q

        # 2. Exact short name
        exact_n = _fetch(
            "SELECT * FROM nodes WHERE name = ? ORDER BY is_test ASC, (kind = 'file') ASC, node_id ASC",
            (q,),
        )
        if exact_n:
            non_test = [n for n in exact_n if not n.is_test]
            return non_test or exact_n

        # 3. File path exact or suffix match
        norm_q = q.replace("\\", "/").lstrip("./")
        by_file = _fetch(
            "SELECT * FROM nodes WHERE kind = 'file' AND (file_path = ? OR file_path LIKE ?) ORDER BY node_id ASC",
            (norm_q, f"%/{norm_q}"),
        )
        if by_file:
            return by_file

        # 4. Case-insensitive substring fallback
        sub = _fetch(
            "SELECT * FROM nodes WHERE LOWER(qualname) LIKE ? OR LOWER(name) LIKE ? ORDER BY is_test ASC, (kind = 'file') ASC, node_id ASC LIMIT 10",
            (f"%{q.lower()}%", f"%{q.lower()}%"),
        )
        return sub

    def query_impact_slice(
        self,
        symbol: str,
        *,
        max_hops: int = 2,
        token_budget: int = 1200,
        output_capper: ToolOutputCapper | None = None,
        policy_envelope: PolicyEnvelope | None = None,
        include_snippets: bool = True,
    ) -> ImpactSlice:
        """Traverse callers/callees/cross-repo consumers/tests and emit a budgeted context pack."""
        if max_hops < 0:
            raise ValueError("max_hops must be >= 0")
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")

        conn = self._require_conn()
        idx_sha = self.index_digest()
        effective_budget = (
            min(int(token_budget), output_capper.max_tokens)
            if output_capper is not None
            else int(token_budget)
        )

        targets = self._resolve_targets(symbol, policy_envelope)
        if not targets:
            empty_text = (
                f"# CodeGraph Impact Slice: {symbol}\n"
                f"index_sha256: {idx_sha}\n"
                f"status: no_matching_symbol\n"
            )
            return ImpactSlice(
                query=symbol,
                max_hops=max_hops,
                token_budget=effective_budget,
                index_sha256=idx_sha,
                matched_targets=(),
                items=(),
                test_citations=(),
                cross_repo_repos=(),
                rendered_context=empty_text,
                estimated_tokens=estimate_tokens(empty_text),
                truncated_by_budget=False,
                dropped_items=0,
            )

        # Preload nodes & adjacency for fast deterministic BFS
        node_map: dict[str, GraphNode] = {}
        for r in conn.execute("SELECT * FROM nodes"):
            n = self._row_to_node(r)
            if not self._is_forbidden(n, policy_envelope):
                node_map[n.node_id] = n

        adj: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
        for er in conn.execute(
            "SELECT src_id, dst_id, edge_kind FROM edges ORDER BY src_id ASC, dst_id ASC, edge_kind ASC"
        ):
            src_id, dst_id, ekind = er["src_id"], er["dst_id"], er["edge_kind"]
            if src_id not in node_map or dst_id not in node_map:
                continue
            # Outgoing from src -> dst
            out_rel = {
                "calls": "callee",
                "imports": "imports",
                "inherits": "inherits",
                "cross_repo_ref": "cross_repo_consumer",
                "tests": "test",
            }.get(ekind, ekind)
            # Incoming to dst <- src
            in_rel = {
                "calls": "caller",
                "imports": "imports",
                "inherits": "inherits",
                "cross_repo_ref": "cross_repo_consumer",
                "tests": "test",
            }.get(ekind, ekind)
            adj[src_id].append((dst_id, ekind, out_rel))
            adj[dst_id].append((src_id, ekind, in_rel))

        # Bidirectional BFS up to max_hops
        best: dict[str, tuple[int, str, float]] = {}
        queue: collections.deque[tuple[str, int]] = collections.deque()

        for t in targets:
            if t.node_id in node_map:
                best[t.node_id] = (0, "target", 100.0)
                queue.append((t.node_id, 0))

        def _score(hop: int, ekind: str, neighbor: GraphNode) -> tuple[str, float]:
            kind_penalty = 18.0 if neighbor.kind == "file" else (10.0 if neighbor.kind == "export" else 0.0)
            if neighbor.is_test:
                return "test", max(1.0, 88.0 - 10.0 * hop - kind_penalty)
            if ekind == "cross_repo_ref":
                return "cross_repo_consumer", max(1.0, 92.0 - 12.0 * hop - kind_penalty)
            if ekind in ("calls", "inherits"):
                return ("inherits" if ekind == "inherits" else "caller"), max(1.0, 90.0 - 12.0 * hop - kind_penalty)
            return "imports", max(1.0, 60.0 - 12.0 * hop - kind_penalty)

        while queue:
            cur_id, hop = queue.popleft()
            if hop >= max_hops:
                continue
            cur_node = node_map[cur_id]
            # Test nodes are terminal verifiers in an impact slice; do not fan out into unrelated production symbols
            if hop > 0 and cur_node.is_test:
                continue
            next_hop = hop + 1
            for nbr_id, ekind, rel_dir in adj.get(cur_id, ()):
                nbr_node = node_map[nbr_id]
                rel_label, sc = _score(next_hop, ekind, nbr_node)
                if rel_label == "caller" and rel_dir == "callee":
                    rel_label = "callee"
                prev = best.get(nbr_id)
                if prev is None:
                    best[nbr_id] = (next_hop, rel_label, sc)
                    queue.append((nbr_id, next_hop))
                elif next_hop < prev[0] or (next_hop == prev[0] and sc > prev[2]):
                    best[nbr_id] = (next_hop, rel_label, sc)

        # Sort candidates deterministically: relevance DESC, hop ASC, node_id ASC
        ranked_ids = sorted(
            best.keys(),
            key=lambda nid: (-best[nid][2], best[nid][0], nid),
        )

        # Render header & greedily pack items within effective_budget
        touched_repos = sorted({node_map[nid].repo for nid in ranked_ids})
        header = (
            f"# CodeGraph Impact Slice: {symbol}\n"
            f"index_sha256: {idx_sha}\n"
            f"max_hops: {max_hops} | token_budget: {effective_budget} | repos: {', '.join(touched_repos)}\n"
        )
        used_tokens = estimate_tokens(header)
        snippet_soft_cap = int(effective_budget * 0.65)
        packed_items: list[ImpactSliceItem] = []
        packed_blocks: list[str] = [header]
        dropped_items = 0
        truncated = False

        for nid in ranked_ids:
            node = node_map[nid]
            hop, rel, sc = best[nid]
            entry_lines = [
                f"- [{rel}|hop={hop}|score={sc:.1f}] `{node.citation}` ({node.language} {node.kind}) `{node.qualname}`"
            ]
            if node.signature:
                entry_lines.append(f"  sig: {node.signature}")
            compact_block = "\n".join(entry_lines)
            full_block = compact_block
            if include_snippets and node.snippet and (hop <= 1 and used_tokens < snippet_soft_cap):
                indented = "\n".join(f"    {ln}" for ln in node.snippet.splitlines()[:6])
                full_block = f"{compact_block}\n  snippet:\n{indented}"

            full_tok = estimate_tokens(full_block)
            compact_tok = estimate_tokens(compact_block)

            if used_tokens + full_tok <= effective_budget:
                packed_blocks.append(full_block)
                used_tokens += full_tok
                packed_items.append(
                    ImpactSliceItem(
                        node=node,
                        hop_distance=hop,
                        relation=rel,
                        relevance_score=sc,
                        citation=node.citation,
                        est_tokens=full_tok,
                    )
                )
            elif used_tokens + compact_tok <= effective_budget:
                packed_blocks.append(compact_block)
                used_tokens += compact_tok
                packed_items.append(
                    ImpactSliceItem(
                        node=node,
                        hop_distance=hop,
                        relation=rel,
                        relevance_score=sc,
                        citation=node.citation,
                        est_tokens=compact_tok,
                    )
                )
            else:
                truncated = True
                dropped_items += 1

        rendered = "\n".join(packed_blocks).rstrip() + "\n"
        if output_capper is not None:
            capped = output_capper.cap(
                rendered,
                call_id=f"cg_{re.sub(r'[^A-Za-z0-9_]+', '_', symbol)[:16]}",
                tool_name="query_code_graph",
            )
            if capped.truncated:
                rendered = capped.text
                truncated = True

        est_total = estimate_tokens(rendered)
        test_citations = tuple(
            sorted({item.citation for item in packed_items if item.node.is_test or item.relation == "test"})
        )
        final_repos = tuple(sorted({item.node.repo for item in packed_items}))

        return ImpactSlice(
            query=symbol,
            max_hops=max_hops,
            token_budget=effective_budget,
            index_sha256=idx_sha,
            matched_targets=tuple(targets),
            items=tuple(packed_items),
            test_citations=test_citations,
            cross_repo_repos=final_repos,
            rendered_context=rendered,
            estimated_tokens=est_total,
            truncated_by_budget=truncated,
            dropped_items=dropped_items,
        )


# ---------------------------------------------------------------------------
# Real Synthetic 3-Repo Polyglot Workspace Benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _BenchmarkQuerySpec:
    query_id: str
    symbol: str
    description: str
    ground_truth_symbols: tuple[str, ...]
    ground_truth_test_files: tuple[str, ...]


def _build_synthetic_polyglot_workspace(base_dir: Path, seed: int) -> tuple[dict[str, Path], list[_BenchmarkQuerySpec]]:
    """Create a realistic 3-repo polyglot service mesh with seeded distractor modules."""
    rng = random.Random(seed)
    core_dir = base_dir / "core-lib"
    gw_dir = base_dir / "api-gateway"
    worker_dir = base_dir / "worker-rs"

    # 1. core-lib (Python)
    (core_dir / "src" / "core_lib").mkdir(parents=True, exist_ok=True)
    (core_dir / "tests").mkdir(parents=True, exist_ok=True)

    (core_dir / "src" / "core_lib" / "risk.py").write_text(
        '''"""Core risk scoring & audit receipt library."""

from dataclasses import dataclass

__all__ = ["RiskQuote", "compute_risk_score", "validate_exposure", "format_audit_receipt"]


@dataclass(frozen=True)
class RiskQuote:
    account_id: str
    notional_usd: float
    score: float
    approved: bool


def validate_exposure(notional_usd: float, limit_usd: float = 1_000_000.0) -> bool:
    """Ensure notional exposure stays within approved desk bounds."""
    if notional_usd < 0.0:
        return False
    return notional_usd <= limit_usd


def compute_risk_score(account_id: str, notional_usd: float, volatility: float) -> RiskQuote:
    """Compute bounded risk score and construct a RiskQuote."""
    ok = validate_exposure(notional_usd)
    score = round(min(1.0, (notional_usd / 1_000_000.0) * max(0.05, volatility)), 6)
    return RiskQuote(
        account_id=account_id,
        notional_usd=notional_usd,
        score=score,
        approved=ok and score < 0.85,
    )


def format_audit_receipt(quote: RiskQuote) -> str:
    """Format an immutable audit receipt line for downstream sinks."""
    status = "APPROVED" if quote.approved else "REJECTED"
    return f"AUDIT|{quote.account_id}|{quote.notional_usd:.2f}|{quote.score:.4f}|{status}"
''',
        encoding="utf-8",
    )

    (core_dir / "src" / "core_lib" / "ledger_bridge.py").write_text(
        '''"""Internal caller wrapping core risk functions."""

from .risk import RiskQuote, compute_risk_score, format_audit_receipt


def evaluate_and_record(account_id: str, notional_usd: float, volatility: float) -> str:
    quote = compute_risk_score(account_id, notional_usd, volatility)
    return format_audit_receipt(quote)
''',
        encoding="utf-8",
    )

    (core_dir / "tests" / "test_risk.py").write_text(
        '''"""Unit tests for core-lib risk engine."""

from core_lib.risk import RiskQuote, compute_risk_score, validate_exposure, format_audit_receipt


def test_compute_risk_score_approves_small_trade():
    q = compute_risk_score("acct-1", 50_000.0, 0.2)
    assert isinstance(q, RiskQuote)
    assert q.approved is True


def test_validate_exposure_bounds():
    assert validate_exposure(100.0, 500.0) is True
    assert validate_exposure(900.0, 500.0) is False


def test_format_audit_receipt_structure():
    q = RiskQuote("acct-2", 10_000.0, 0.05, True)
    receipt = format_audit_receipt(q)
    assert receipt.startswith("AUDIT|acct-2|")
''',
        encoding="utf-8",
    )

    # Seeded distractor Python modules (with decoy comments mentioning symbols to stress Naive-Grep)
    n_py_distractors = 10 + rng.randint(2, 6)
    for idx in range(n_py_distractors):
        pad_lines = rng.randint(18, 36)
        body_lines = [
            f'"""Historical analytics module {idx} (seed={seed})."""',
            f"# Note: legacy notes referencing compute_risk_score and RiskQuote for migration archive {idx}",
            f"# Also see validate_exposure and format_audit_receipt documentation.",
            "",
            f"def compute_metric_bucket_{idx}(values: list[float]) -> float:",
            f"    # Distractor computation {idx} (token padding={pad_lines})",
            "    total = 0.0",
        ]
        for j in range(pad_lines):
            val = round(rng.uniform(0.1, 99.9), 3)
            body_lines.append(f"    total += ({val} * (len(values) + {j + 1})) / {j + 2}")
        body_lines.append("    return total")
        (core_dir / "src" / "core_lib" / f"analytics_bucket_{idx:02d}.py").write_text(
            "\n".join(body_lines) + "\n", encoding="utf-8"
        )

    # 2. api-gateway (Go + TypeScript)
    (gw_dir / "handlers").mkdir(parents=True, exist_ok=True)
    (gw_dir / "sdk").mkdir(parents=True, exist_ok=True)

    (gw_dir / "handlers" / "risk_handler.go").write_text(
        '''package handlers

import (
	"fmt"
)

type RiskGatewayResponse struct {
	AccountID string
	Score     float64
	Approved  bool
	Receipt   string
}

// HandleRiskEvaluation forwards requests to core-lib compute_risk_score and RiskQuote contract.
func HandleRiskEvaluation(accountID string, notional float64, volatility float64) RiskGatewayResponse {
	// contract: compute_risk_score RiskQuote
	score := compute_risk_score(accountID, notional, volatility)
	receipt := format_audit_receipt(score)
	return RiskGatewayResponse{
		AccountID: accountID,
		Score:     0.12,
		Approved:  true,
		Receipt:   fmt.Sprintf("%v", receipt),
	}
}

func CheckGatewayExposure(notional float64, limit float64) bool {
	return validate_exposure(notional, limit)
}
''',
        encoding="utf-8",
    )

    # Notice: risk_handler_test.go tests HandleRiskEvaluation and CheckGatewayExposure directly
    # (2-hop from compute_risk_score/validate_exposure without repeating the Python symbol name!)
    (gw_dir / "handlers" / "risk_handler_test.go").write_text(
        '''package handlers

import "testing"

func TestHandleRiskEvaluation(t *testing.T) {
	resp := HandleRiskEvaluation("acct-go-1", 25000.0, 0.15)
	if !resp.Approved {
		t.Fatalf("expected approved response")
	}
}

func TestCheckGatewayExposure(t *testing.T) {
	if !CheckGatewayExposure(1000.0, 5000.0) {
		t.Fatalf("expected exposure within limit")
	}
}
''',
        encoding="utf-8",
    )

    (gw_dir / "sdk" / "risk_client.ts").write_text(
        '''export interface GatewayQuotePayload {
  accountId: string;
  notionalUsd: number;
  score: number;
}

export function fetchRiskQuote(accountId: string, notionalUsd: number, volatility: number): GatewayQuotePayload {
  // contract: RiskQuote compute_risk_score
  const raw = compute_risk_score(accountId, notionalUsd, volatility);
  return { accountId, notionalUsd, score: Number(raw) || 0.1 };
}

export function renderClientReceipt(quote: RiskQuote): string {
  return format_audit_receipt(quote);
}
''',
        encoding="utf-8",
    )

    # 2-hop TS test: tests fetchRiskQuote & renderClientReceipt without naming compute_risk_score
    (gw_dir / "sdk" / "risk_client.test.ts").write_text(
        '''import { fetchRiskQuote, renderClientReceipt } from "./risk_client";

test("fetchRiskQuote returns bounded payload", () => {
  const payload = fetchRiskQuote("acct-ts-1", 12000, 0.2);
  if (!payload.accountId) {
    throw new Error("missing accountId");
  }
});

test("renderClientReceipt formats output", () => {
  const out = renderClientReceipt({ accountId: "acct-ts-2", notionalUsd: 500, score: 0.02 } as any);
  if (!out) {
    throw new Error("empty receipt");
  }
});
''',
        encoding="utf-8",
    )

    # Seeded distractor Go & TS files
    n_gw_distractors = 6 + rng.randint(1, 4)
    for idx in range(n_gw_distractors):
        pad = rng.randint(14, 28)
        go_lines = [
            "package handlers",
            f"// Archive router {idx} (seed={seed}); historical mention of compute_risk_score and RiskQuote",
            f"func HandleStaticRoute{idx}(x int) int {{",
            "    acc := x",
        ]
        for j in range(pad):
            go_lines.append(f"    acc += {(j + 1) * rng.randint(1, 9)}")
        go_lines.append("    return acc")
        go_lines.append("}")
        (gw_dir / "handlers" / f"static_route_{idx:02d}.go").write_text("\n".join(go_lines) + "\n", encoding="utf-8")

        ts_lines = [
            f"// Telemetry helper {idx} (seed={seed}); mentions RiskQuote and format_audit_receipt in docs",
            f"export function emitTelemetryMetric{idx}(n: number): number {{",
            "  let acc = n;",
        ]
        for j in range(pad):
            ts_lines.append(f"  acc += {rng.randint(1, 50)} / {j + 1};")
        ts_lines.append("  return acc;")
        ts_lines.append("}")
        (gw_dir / "sdk" / f"telemetry_{idx:02d}.ts").write_text("\n".join(ts_lines) + "\n", encoding="utf-8")

    # 3. worker-rs (Rust)
    (worker_dir / "src").mkdir(parents=True, exist_ok=True)
    (worker_dir / "tests").mkdir(parents=True, exist_ok=True)

    (worker_dir / "src" / "risk_worker.rs").write_text(
        '''//! Rust batch risk worker consuming core-lib RiskQuote & compute_risk_score contracts.

pub struct BatchRiskWorker {
    pub worker_id: String,
}

impl BatchRiskWorker {
    pub fn process_quote(&self, account_id: &str, notional: f64, vol: f64) -> String {
        // contract: compute_risk_score RiskQuote validate_exposure
        let valid = validate_exposure(notional, 1_000_000.0);
        if !valid {
            return String::from("REJECTED");
        }
        let quote = compute_risk_score(account_id, notional, vol);
        persist_audit_receipt(quote)
    }
}

pub fn persist_audit_receipt(quote: RiskQuote) -> String {
    format_audit_receipt(quote)
}
''',
        encoding="utf-8",
    )

    # 2-hop Rust test: calls process_quote and persist_audit_receipt
    (worker_dir / "tests" / "risk_worker_test.rs").write_text(
        '''use worker_rs::risk_worker::{BatchRiskWorker, persist_audit_receipt};

#[test]
fn test_batch_risk_worker_processes_quote() {
    let w = BatchRiskWorker { worker_id: String::from("w-1") };
    let res = w.process_quote("acct-rs-1", 40_000.0, 0.15);
    assert!(!res.is_empty());
}

#[test]
fn test_persist_audit_receipt_non_empty() {
    let out = persist_audit_receipt(Default::default());
    assert!(!out.is_empty());
}
''',
        encoding="utf-8",
    )

    # Seeded distractor Rust modules
    n_rs_distractors = 6 + rng.randint(1, 4)
    for idx in range(n_rs_distractors):
        pad = rng.randint(14, 28)
        rs_lines = [
            f"// Background queue shard {idx} (seed={seed}); mentions compute_risk_score and validate_exposure",
            f"pub fn drain_queue_shard_{idx}(count: usize) -> usize {{",
            "    let mut total = count;",
        ]
        for j in range(pad):
            rs_lines.append(f"    total += {rng.randint(1, 30)} + {j};")
        rs_lines.append("    total")
        rs_lines.append("}")
        (worker_dir / "src" / f"queue_shard_{idx:02d}.rs").write_text("\n".join(rs_lines) + "\n", encoding="utf-8")

    # Add a distractor unrelated test file in core-lib so Full-Repo-Dump & Naive-Grep precision are meaningfully tested
    (core_dir / "tests" / "test_analytics_archive.py").write_text(
        '''"""Unrelated analytics archive test that mentions compute_risk_score in docstring."""

def test_archive_bucket_zero():
    # Docstring/comment mention: compute_risk_score RiskQuote validate_exposure format_audit_receipt
    assert 1 + 1 == 2
''',
        encoding="utf-8",
    )

    repos = {
        "core-lib": core_dir,
        "api-gateway": gw_dir,
        "worker-rs": worker_dir,
    }

    queries = [
        _BenchmarkQuerySpec(
            query_id="q1_compute_risk_score",
            symbol="compute_risk_score",
            description="Signature change to core-lib compute_risk_score impacting Go gateway, TS SDK, and Rust batch worker",
            ground_truth_symbols=(
                "compute_risk_score",
                "evaluate_and_record",
                "HandleRiskEvaluation",
                "fetchRiskQuote",
                "process_quote",
            ),
            ground_truth_test_files=(
                "core-lib/tests/test_risk.py",
                "api-gateway/handlers/risk_handler_test.go",
                "api-gateway/sdk/risk_client.test.ts",
                "worker-rs/tests/risk_worker_test.rs",
            ),
        ),
        _BenchmarkQuerySpec(
            query_id="q2_risk_quote",
            symbol="RiskQuote",
            description="Schema evolution on RiskQuote dataclass consumed across Python, Go, TypeScript, and Rust",
            ground_truth_symbols=(
                "RiskQuote",
                "compute_risk_score",
                "format_audit_receipt",
                "HandleRiskEvaluation",
                "renderClientReceipt",
                "persist_audit_receipt",
            ),
            ground_truth_test_files=(
                "core-lib/tests/test_risk.py",
                "api-gateway/handlers/risk_handler_test.go",
                "api-gateway/sdk/risk_client.test.ts",
                "worker-rs/tests/risk_worker_test.rs",
            ),
        ),
        _BenchmarkQuerySpec(
            query_id="q3_validate_exposure",
            symbol="validate_exposure",
            description="Threshold policy update to validate_exposure used by core-lib, Go gateway, and Rust worker",
            ground_truth_symbols=(
                "validate_exposure",
                "compute_risk_score",
                "CheckGatewayExposure",
                "process_quote",
            ),
            ground_truth_test_files=(
                "core-lib/tests/test_risk.py",
                "api-gateway/handlers/risk_handler_test.go",
                "worker-rs/tests/risk_worker_test.rs",
            ),
        ),
        _BenchmarkQuerySpec(
            query_id="q4_format_audit_receipt",
            symbol="format_audit_receipt",
            description="Audit receipt wire format change impacting Go handler, TS SDK, and Rust sink",
            ground_truth_symbols=(
                "format_audit_receipt",
                "evaluate_and_record",
                "HandleRiskEvaluation",
                "renderClientReceipt",
                "persist_audit_receipt",
            ),
            ground_truth_test_files=(
                "core-lib/tests/test_risk.py",
                "api-gateway/handlers/risk_handler_test.go",
                "api-gateway/sdk/risk_client.test.ts",
                "worker-rs/tests/risk_worker_test.rs",
            ),
        ),
    ]

    return repos, queries


def _collect_all_repo_files(repos: Mapping[str, Path]) -> list[tuple[str, str, str]]:
    """Return sorted list of `(repo, rel_posix_path, text)` across all repos."""
    records: list[tuple[str, str, str]] = []
    for repo_name in sorted(repos.keys()):
        root = repos[repo_name]
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                rel = path.relative_to(root).as_posix()
                records.append((repo_name, rel, path.read_text(encoding="utf-8", errors="replace")))
    return records


def _verify_zero_prefix_bloat(workspace_root: Path, engine: CodeGraphEngine) -> tuple[bool, int]:
    """Run live CodingAgentV2 prefix comparison with code_graph=None vs deferred code_graph."""
    from .loop import CodingAgentV2
    from .models import AgentConfig, LLMResponse
    from .providers import ScriptedProvider

    def _run_once(graph: CodeGraphEngine | None, expose_tool: bool) -> tuple[str, int]:
        provider = ScriptedProvider(
            [LLMResponse(content="Done inspecting.", tool_calls=[])]
        )
        agent = CodingAgentV2(
            workspace_root=workspace_root,
            provider=provider,
            config=AgentConfig(max_steps=2),
            code_graph=graph,
            expose_code_graph_tool=expose_tool,
        )
        res = agent.run("Inspect architecture", session_id="cg-bench-prefix-check")
        rec = res.prompt_trace[0]
        return rec.prefix_text, estimate_tokens(rec.prefix_text)

    base_text, base_tokens = _run_once(None, False)
    deferred_text, deferred_tokens = _run_once(engine, False)
    delta = deferred_tokens - base_tokens
    return (base_text == deferred_text and delta == 0), delta


def _run_single_benchmark_seed(seed: int, *, token_budget: int = 1200, max_hops: int = 2) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"code_graph_bench_{seed}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        repos, queries = _build_synthetic_polyglot_workspace(tmp_dir, seed)
        db_path = tmp_dir / "code_graph.db"

        with CodeGraphEngine(db_path) as engine:
            engine.index_repositories(repos)
            graph_stats = engine.stats()
            index_digest = engine.index_digest()
            capper = ToolOutputCapper(workspace_root=repos["core-lib"], max_tokens=token_budget)

            all_files = _collect_all_repo_files(repos)
            full_dump_text = "\n\n".join(f"// {r}/{p}\n{txt}" for (r, p, txt) in all_files)
            full_dump_tokens = estimate_tokens(full_dump_text)
            all_test_files = {f"{r}/{p}" for (r, p, _) in all_files if _is_test_path(p)}

            # Per-strategy accumulators
            strategy_names = ("Full-Repo-Dump", "Naive-Grep", "CodeGraph-Budgeted-Slice")
            acc: dict[str, dict[str, list[float]]] = {
                name: {
                    "symbol_recall": [],
                    "test_precision": [],
                    "test_recall": [],
                    "test_f1": [],
                    "context_tokens": [],
                    "useful_tokens": [],
                }
                for name in strategy_names
            }
            query_records: list[dict[str, Any]] = []

            for qspec in queries:
                gt_syms = set(qspec.ground_truth_symbols)
                gt_tests = set(qspec.ground_truth_test_files)

                # Useful signal baseline: tokens of ground-truth impacted files (trimmed to relevant excerpts)
                slice_res = engine.query_impact_slice(
                    qspec.symbol,
                    max_hops=max_hops,
                    token_budget=token_budget,
                    output_capper=capper,
                )
                useful_signal_tokens = max(
                    1,
                    sum(
                        item.est_tokens
                        for item in slice_res.items
                        if item.node.name in gt_syms or f"{item.node.repo}/{item.node.file_path}" in gt_tests
                    ),
                )

                # Strategy 1: Full-Repo-Dump
                full_found_syms = {s for s in gt_syms if s in full_dump_text}
                full_sym_recall = len(full_found_syms) / max(1, len(gt_syms))
                full_tp = len(all_test_files & gt_tests)
                full_test_prec = full_tp / max(1, len(all_test_files))
                full_test_rec = full_tp / max(1, len(gt_tests))
                full_test_f1 = (
                    (2 * full_test_prec * full_test_rec / (full_test_prec + full_test_rec))
                    if (full_test_prec + full_test_rec) > 0
                    else 0.0
                )
                acc["Full-Repo-Dump"]["symbol_recall"].append(full_sym_recall)
                acc["Full-Repo-Dump"]["test_precision"].append(full_test_prec)
                acc["Full-Repo-Dump"]["test_recall"].append(full_test_rec)
                acc["Full-Repo-Dump"]["test_f1"].append(full_test_f1)
                acc["Full-Repo-Dump"]["context_tokens"].append(float(full_dump_tokens))
                acc["Full-Repo-Dump"]["useful_tokens"].append(float(useful_signal_tokens))

                # Strategy 2: Naive-Grep (literal regex search for target symbol across all 3 repos)
                grep_pat = re.compile(rf"\b{re.escape(qspec.symbol)}\b")
                grep_blocks: list[str] = []
                grep_test_files: set[str] = set()
                for repo_name, rel_path, txt in all_files:
                    if grep_pat.search(txt):
                        grep_blocks.append(f"// {repo_name}/{rel_path}\n{txt}")
                        if _is_test_path(rel_path):
                            grep_test_files.add(f"{repo_name}/{rel_path}")
                grep_text = "\n\n".join(grep_blocks)
                grep_tokens = estimate_tokens(grep_text)
                grep_found_syms = {s for s in gt_syms if s in grep_text}
                grep_sym_recall = len(grep_found_syms) / max(1, len(gt_syms))
                grep_tp = len(grep_test_files & gt_tests)
                grep_test_prec = grep_tp / max(1, len(grep_test_files)) if grep_test_files else 0.0
                grep_test_rec = grep_tp / max(1, len(gt_tests))
                grep_test_f1 = (
                    (2 * grep_test_prec * grep_test_rec / (grep_test_prec + grep_test_rec))
                    if (grep_test_prec + grep_test_rec) > 0
                    else 0.0
                )
                acc["Naive-Grep"]["symbol_recall"].append(grep_sym_recall)
                acc["Naive-Grep"]["test_precision"].append(grep_test_prec)
                acc["Naive-Grep"]["test_recall"].append(grep_test_rec)
                acc["Naive-Grep"]["test_f1"].append(grep_test_f1)
                acc["Naive-Grep"]["context_tokens"].append(float(grep_tokens))
                acc["Naive-Grep"]["useful_tokens"].append(float(useful_signal_tokens))

                # Strategy 3: CodeGraph-Budgeted-Slice
                cg_found_syms = {
                    s
                    for s in gt_syms
                    if any(item.node.name == s or item.node.qualname.endswith(f".{s}") for item in slice_res.items)
                }
                cg_sym_recall = len(cg_found_syms) / max(1, len(gt_syms))
                cg_test_files = {
                    f"{item.node.repo}/{item.node.file_path}"
                    for item in slice_res.items
                    if item.node.is_test or item.relation == "test"
                }
                cg_tp = len(cg_test_files & gt_tests)
                cg_test_prec = cg_tp / max(1, len(cg_test_files)) if cg_test_files else 0.0
                cg_test_rec = cg_tp / max(1, len(gt_tests))
                cg_test_f1 = (
                    (2 * cg_test_prec * cg_test_rec / (cg_test_prec + cg_test_rec))
                    if (cg_test_prec + cg_test_rec) > 0
                    else 0.0
                )
                acc["CodeGraph-Budgeted-Slice"]["symbol_recall"].append(cg_sym_recall)
                acc["CodeGraph-Budgeted-Slice"]["test_precision"].append(cg_test_prec)
                acc["CodeGraph-Budgeted-Slice"]["test_recall"].append(cg_test_rec)
                acc["CodeGraph-Budgeted-Slice"]["test_f1"].append(cg_test_f1)
                acc["CodeGraph-Budgeted-Slice"]["context_tokens"].append(float(slice_res.estimated_tokens))
                acc["CodeGraph-Budgeted-Slice"]["useful_tokens"].append(float(useful_signal_tokens))

                query_records.append(
                    {
                        "query_id": qspec.query_id,
                        "symbol": qspec.symbol,
                        "description": qspec.description,
                        "ground_truth_symbol_count": len(gt_syms),
                        "ground_truth_test_file_count": len(gt_tests),
                        "cross_repo_repos_discovered": list(slice_res.cross_repo_repos),
                        "test_citations_discovered": list(slice_res.test_citations),
                        "strategies": {
                            "Full-Repo-Dump": {
                                "symbol_recall": round(full_sym_recall, 4),
                                "cross_repo_test_precision": round(full_test_prec, 4),
                                "cross_repo_test_recall": round(full_test_rec, 4),
                                "context_tokens": full_dump_tokens,
                            },
                            "Naive-Grep": {
                                "symbol_recall": round(grep_sym_recall, 4),
                                "cross_repo_test_precision": round(grep_test_prec, 4),
                                "cross_repo_test_recall": round(grep_test_rec, 4),
                                "context_tokens": grep_tokens,
                            },
                            "CodeGraph-Budgeted-Slice": {
                                "symbol_recall": round(cg_sym_recall, 4),
                                "cross_repo_test_precision": round(cg_test_prec, 4),
                                "cross_repo_test_recall": round(cg_test_rec, 4),
                                "context_tokens": slice_res.estimated_tokens,
                                "items_packed": len(slice_res.items),
                                "truncated_by_budget": slice_res.truncated_by_budget,
                            },
                        },
                    }
                )

            zero_bloat_ok, delta_prefix_tokens = _verify_zero_prefix_bloat(repos["core-lib"], engine)

        # Verify zero WAL/SHM sidecars were created for db_path
        wal_exists = Path(f"{db_path}-wal").exists() or Path(f"{db_path}-shm").exists()

    def _mean(vals: Sequence[float]) -> float:
        return sum(vals) / max(1, len(vals))

    full_mean_tok = _mean(acc["Full-Repo-Dump"]["context_tokens"])
    full_mean_useful = _mean(acc["Full-Repo-Dump"]["useful_tokens"])
    full_harness_tax = full_mean_tok / max(1.0, full_mean_useful)

    strategies_out: dict[str, dict[str, Any]] = {}
    for name in strategy_names:
        m_tok = _mean(acc[name]["context_tokens"])
        m_useful = _mean(acc[name]["useful_tokens"])
        h_tax = m_tok / max(1.0, m_useful)
        tok_red = (1.0 - m_tok / max(1.0, full_mean_tok)) * 100.0
        tax_red = (1.0 - h_tax / max(1e-9, full_harness_tax)) * 100.0
        strategies_out[name] = {
            "symbol_recall": round(_mean(acc[name]["symbol_recall"]), 4),
            "cross_repo_test_precision": round(_mean(acc[name]["test_precision"]), 4),
            "cross_repo_test_recall": round(_mean(acc[name]["test_recall"]), 4),
            "cross_repo_test_f1": round(_mean(acc[name]["test_f1"]), 4),
            "mean_context_tokens": round(m_tok, 2),
            "total_context_tokens": int(sum(acc[name]["context_tokens"])),
            "harness_tax_ratio": round(h_tax, 4),
            "token_reduction_vs_full_dump_pct": round(tok_red, 2),
            "harness_tax_reduction_vs_full_dump_pct": round(tax_red, 2),
        }

    cg_m = strategies_out["CodeGraph-Budgeted-Slice"]
    grep_m = strategies_out["Naive-Grep"]
    full_m = strategies_out["Full-Repo-Dump"]

    tok_red_vs_grep = (1.0 - cg_m["mean_context_tokens"] / max(1.0, grep_m["mean_context_tokens"])) * 100.0
    tax_red_vs_grep = (1.0 - cg_m["harness_tax_ratio"] / max(1e-9, grep_m["harness_tax_ratio"])) * 100.0

    summary = {
        "token_reduction_vs_full_dump_pct": cg_m["token_reduction_vs_full_dump_pct"],
        "token_reduction_vs_naive_grep_pct": round(tok_red_vs_grep, 2),
        "harness_tax_reduction_vs_full_dump_pct": cg_m["harness_tax_reduction_vs_full_dump_pct"],
        "harness_tax_reduction_vs_naive_grep_pct": round(tax_red_vs_grep, 2),
        "code_graph_symbol_recall": cg_m["symbol_recall"],
        "code_graph_test_precision": cg_m["cross_repo_test_precision"],
        "code_graph_test_recall": cg_m["cross_repo_test_recall"],
        "naive_grep_test_precision": grep_m["cross_repo_test_precision"],
        "naive_grep_test_recall": grep_m["cross_repo_test_recall"],
        "full_dump_test_precision": full_m["cross_repo_test_precision"],
        "zero_prefix_bloat_verified": zero_bloat_ok,
        "delta_prefix_tokens": delta_prefix_tokens,
        "zero_sqlite_wal_sidecars": not wal_exists,
    }

    core_payload = {
        "seed": seed,
        "index_digest": index_digest,
        "strategies": strategies_out,
        "queries": query_records,
        "summary": summary,
        "graph_stats": graph_stats,
        "zero_prefix_bloat_verified": zero_bloat_ok,
    }
    run_digest = hashlib.sha256(
        json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    core_payload["report_digest"] = run_digest
    return core_payload


def render_code_graph_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Render deterministic Markdown report from `run_code_graph_benchmark` JSON."""
    primary = report["primary_run"]
    refutation = report["refutation_run"]
    strats = primary["strategies"]
    summary = primary["summary"]
    gstats = primary["graph_stats"]

    lines = [
        "# Sovereign Agent OS v5 — Cross-Repo Semantic Code Graph Benchmark",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Primary Seed:** `{report['seed']}` | **Refutation Seed:** `{report['refutation_seed']}` | **Refutation Distinct:** `{report['refutation_distinct']}`",
        f"- **Index SHA-256:** `{report['index_digest']}`",
        f"- **Report SHA-256:** `{report['report_sha256']}`",
        f"- **Repos Indexed:** `{', '.join(report['repos'])}` ({gstats['file_count']} files, {gstats['node_count']} nodes, {gstats['edge_count']} edges)",
        f"- **Languages:** `{', '.join(report['languages'])}`",
        f"- **Zero Prefix Bloat Verified:** `{primary['zero_prefix_bloat_verified']}` (`delta_prefix_tokens={summary['delta_prefix_tokens']}`)",
        f"- **Zero SQLite WAL Sidecars:** `{summary['zero_sqlite_wal_sidecars']}`",
        "",
        "## Strategy Comparison (Primary Run, `seed=" + str(report["seed"]) + "`)",
        "",
        "| Strategy | Symbol Recall | Cross-Repo Test Precision | Cross-Repo Test Recall | Cross-Repo Test F1 | Mean Context Tokens | Harness Tax Ratio | Token Reduction vs Full Dump |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sname in ("Full-Repo-Dump", "Naive-Grep", "CodeGraph-Budgeted-Slice"):
        m = strats[sname]
        lines.append(
            f"| **{sname}** | {m['symbol_recall']:.4f} | {m['cross_repo_test_precision']:.4f} | "
            f"{m['cross_repo_test_recall']:.4f} | {m['cross_repo_test_f1']:.4f} | "
            f"{m['mean_context_tokens']:.2f} | {m['harness_tax_ratio']:.4f} | "
            f"{m['token_reduction_vs_full_dump_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Key Headline Deltas",
            "",
            f"- **Context Token Reduction vs Full-Repo-Dump:** `{summary['token_reduction_vs_full_dump_pct']:.2f}%`",
            f"- **Context Token Reduction vs Naive-Grep:** `{summary['token_reduction_vs_naive_grep_pct']:.2f}%`",
            f"- **Harness Tax Reduction vs Full-Repo-Dump:** `{summary['harness_tax_reduction_vs_full_dump_pct']:.2f}%`",
            f"- **Harness Tax Reduction vs Naive-Grep:** `{summary['harness_tax_reduction_vs_naive_grep_pct']:.2f}%`",
            f"- **Cross-Repo Test Discovery Precision:** `{summary['code_graph_test_precision']:.4f}` (vs Naive-Grep `{summary['naive_grep_test_precision']:.4f}`, Full-Repo-Dump `{summary['full_dump_test_precision']:.4f}`)",
            "",
            "## Per-Query Breakdown",
            "",
            "| Query | Target Symbol | Repos Touched | Full-Dump Tokens | Naive-Grep Tokens | CodeGraph Tokens | CodeGraph Symbol Recall | CodeGraph Test Precision |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for q in primary["queries"]:
        qs = q["strategies"]
        lines.append(
            f"| `{q['query_id']}` | `{q['symbol']}` | `{', '.join(q['cross_repo_repos_discovered'])}` | "
            f"{qs['Full-Repo-Dump']['context_tokens']} | {qs['Naive-Grep']['context_tokens']} | "
            f"{qs['CodeGraph-Budgeted-Slice']['context_tokens']} | "
            f"{qs['CodeGraph-Budgeted-Slice']['symbol_recall']:.4f} | "
            f"{qs['CodeGraph-Budgeted-Slice']['cross_repo_test_precision']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Refutation Check (`seed=" + str(report["refutation_seed"]) + "`)",
            "",
            f"- **Primary Report Digest:** `{primary['report_digest']}`",
            f"- **Refutation Report Digest:** `{refutation['report_digest']}`",
            f"- **Primary Index Digest:** `{primary['index_digest']}`",
            f"- **Refutation Index Digest:** `{refutation['index_digest']}`",
            f"- **Distinct Outputs Confirmed:** `{report['refutation_distinct']}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_code_graph_benchmark(
    *,
    seed: int = 42,
    refutation_seed: int = 1337,
    token_budget: int = 1200,
    max_hops: int = 2,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run the 3-repo polyglot code graph benchmark on primary + refutation seeds."""
    primary_run = _run_single_benchmark_seed(seed, token_budget=token_budget, max_hops=max_hops)
    refutation_full = _run_single_benchmark_seed(refutation_seed, token_budget=token_budget, max_hops=max_hops)

    refutation_run = {
        "seed": refutation_seed,
        "index_digest": refutation_full["index_digest"],
        "report_digest": refutation_full["report_digest"],
        "summary": refutation_full["summary"],
        "strategies": refutation_full["strategies"],
    }
    refutation_distinct = (
        primary_run["report_digest"] != refutation_run["report_digest"]
        and primary_run["index_digest"] != refutation_run["index_digest"]
    )

    canonical_core = {
        "schema_version": "code_graph_benchmark.v1",
        "seed": seed,
        "refutation_seed": refutation_seed,
        "refutation_distinct": refutation_distinct,
        "index_digest": primary_run["index_digest"],
        "repos": ["core-lib", "api-gateway", "worker-rs"],
        "languages": ["python", "go", "typescript", "rust"],
        "primary_run": primary_run,
        "refutation_run": refutation_run,
    }
    report_digest = hashlib.sha256(
        json.dumps(canonical_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    report: dict[str, Any] = {
        **canonical_core,
        "report_digest": report_digest,
        "report_sha256": report_digest,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "code_graph_benchmark.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out_path / "code_graph_benchmark.md").write_text(
            render_code_graph_benchmark_markdown(report),
            encoding="utf-8",
        )

    return report
