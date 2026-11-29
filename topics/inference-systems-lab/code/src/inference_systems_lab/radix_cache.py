"""SGLang-style compressed Radix Tree KV-cache manager and coding-agent workload simulator.

Implements:
- RadixTreeKVCache with compressed token edges, edge splitting on partial prefix match,
  edge coalescing on eviction/unpin, request pinning (ref_count), strict LRU eviction
  of unpinned leaves, EvictionError when pinned capacity blocks insertion, and strict
  capacity + structural invariant validation.
- Contract 2 Prompt Trace Interface (PromptSegment, AgentTurnTrace, load_prompt_traces)
  compatible with topics/coding-agents/v2/ exported JSON/JSONL traces.
- Deterministic prefix-preserving tokenizer and realistic multi-turn coding-agent
  workload generator comparing prefix-stable vs. prefix-breaking layouts wired to
  roofline.analyze_prefill for real TTFT savings and speedup metrics.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from inference_systems_lab.roofline import (
    H100_SXM,
    MODEL_PRESETS,
    ArchitectureSpec,
    HardwareSpec,
    analyze_prefill,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]")


class EvictionError(RuntimeError):
    """Raised when KV-cache capacity cannot be freed (e.g., all nodes are pinned or sequence exceeds capacity)."""


@dataclass(slots=True)
class RadixNode:
    """Node in a compressed Radix Tree KV cache."""

    node_id: int
    edge_tokens: tuple[int, ...] = ()
    parent: RadixNode | None = None
    children: dict[int, RadixNode] = field(default_factory=dict)
    ref_count: int = 0
    last_access_step: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.edge_tokens)

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass(slots=True)
class PrefixMatch:
    """Result of a read-only prefix lookup in the Radix Tree."""

    matched_tokens: int
    node: RadixNode
    remaining_tokens: tuple[int, ...]
    partial_edge_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_tokens": self.matched_tokens,
            "node_id": self.node.node_id,
            "remaining_tokens_len": len(self.remaining_tokens),
            "partial_edge_offset": self.partial_edge_offset,
        }


@dataclass(slots=True)
class InsertResult:
    """Result of inserting a token sequence into the Radix Tree."""

    cached_prefix_len: int
    new_tokens_inserted: int
    evicted_tokens: int
    node: RadixNode

    def to_dict(self) -> dict[str, Any]:
        return {
            "cached_prefix_len": self.cached_prefix_len,
            "new_tokens_inserted": self.new_tokens_inserted,
            "evicted_tokens": self.evicted_tokens,
            "node_id": self.node.node_id,
        }


class RadixTreeKVCache:
    """SGLang-style compressed Radix Tree KV-cache manager with LRU eviction and pinning."""

    def __init__(self, capacity_tokens: int) -> None:
        if capacity_tokens < 0:
            raise ValueError(f"capacity_tokens must be >= 0, got {capacity_tokens}")
        self.capacity_tokens: int = capacity_tokens
        self._next_node_id: int = 1
        self.root: RadixNode = RadixNode(node_id=0, edge_tokens=(), parent=None)
        self.total_cached_tokens: int = 0
        self.step_counter: int = 0
        self.evicted_tokens_total: int = 0
        self.eviction_events: int = 0

    def _new_node(
        self,
        edge_tokens: tuple[int, ...],
        parent: RadixNode,
        access_step: int,
    ) -> RadixNode:
        node = RadixNode(
            node_id=self._next_node_id,
            edge_tokens=edge_tokens,
            parent=parent,
            last_access_step=access_step,
        )
        self._next_node_id += 1
        return node

    def _touch_ancestors(self, node: RadixNode, step: int) -> None:
        cur: RadixNode | None = node
        while cur is not None:
            cur.last_access_step = step
            cur = cur.parent

    def _split_edge(self, child: RadixNode, offset: int, step: int) -> RadixNode:
        """Split child.edge_tokens at offset (0 < offset < len(child.edge_tokens))."""
        parent = child.parent
        assert parent is not None
        assert 0 < offset < len(child.edge_tokens)
        prefix_part = child.edge_tokens[:offset]
        suffix_part = child.edge_tokens[offset:]

        mid = self._new_node(
            edge_tokens=prefix_part,
            parent=parent,
            access_step=max(child.last_access_step, step),
        )
        parent.children[prefix_part[0]] = mid
        child.edge_tokens = suffix_part
        child.parent = mid
        mid.children[suffix_part[0]] = child
        return mid

    def _maybe_coalesce(self, node: RadixNode) -> None:
        """Merge an unpinned non-root node with its single child to keep the tree compressed."""
        if node.is_root or node.ref_count > 0 or len(node.children) != 1:
            return
        parent = node.parent
        assert parent is not None
        only_child = next(iter(node.children.values()))
        only_child.edge_tokens = node.edge_tokens + only_child.edge_tokens
        only_child.parent = parent
        parent.children[only_child.edge_tokens[0]] = only_child
        node.parent = None
        node.children.clear()

    def pin(self, node: RadixNode) -> None:
        """Pin a node (and implicitly its ancestor chain) against LRU eviction."""
        if node is not self.root and node.parent is None:
            raise ValueError(
                f"Cannot pin a detached or evicted RadixNode (node_id={node.node_id})"
            )
        self.step_counter += 1
        node.ref_count += 1
        self._touch_ancestors(node, self.step_counter)

    def unpin(self, node: RadixNode) -> None:
        """Release a pin on a node; coalesces if it becomes an unpinned 1-child internal node."""
        if node.ref_count <= 0:
            raise ValueError(f"Cannot unpin node {node.node_id} with ref_count={node.ref_count}")
        node.ref_count -= 1
        self._maybe_coalesce(node)

    def match_prefix(
        self,
        token_ids: Sequence[int],
        touch: bool = True,
    ) -> PrefixMatch:
        """Find longest cached prefix match without mutating tree topology."""
        tokens = tuple(token_ids)
        if touch:
            self.step_counter += 1
        step = self.step_counter

        cur = self.root
        if touch:
            cur.last_access_step = step
        pos = 0
        n = len(tokens)

        while pos < n:
            first_tok = tokens[pos]
            child = cur.children.get(first_tok)
            if child is None:
                break
            edge = child.edge_tokens
            match_len = 0
            max_len = min(len(edge), n - pos)
            while match_len < max_len and edge[match_len] == tokens[pos + match_len]:
                match_len += 1

            pos += match_len
            if touch:
                child.last_access_step = step
            if match_len < len(edge):
                return PrefixMatch(
                    matched_tokens=pos,
                    node=child,
                    remaining_tokens=tokens[pos:],
                    partial_edge_offset=match_len,
                )
            cur = child

        return PrefixMatch(
            matched_tokens=pos,
            node=cur,
            remaining_tokens=tokens[pos:],
            partial_edge_offset=0,
        )

    def _collect_evictable_leaves(self) -> list[RadixNode]:
        leaves: list[RadixNode] = []
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            if node.is_leaf:
                if node.ref_count == 0:
                    leaves.append(node)
            else:
                stack.extend(node.children.values())
        return leaves

    def evict(self, num_tokens_needed: int) -> int:
        """Evict unpinned leaf nodes in strict LRU order until at least num_tokens_needed freed."""
        if num_tokens_needed <= 0:
            return 0
        evicted = 0
        while evicted < num_tokens_needed:
            candidates = self._collect_evictable_leaves()
            if not candidates:
                raise EvictionError(
                    f"Unable to evict {num_tokens_needed} tokens (freed {evicted}): "
                    f"all remaining cached tokens ({self.total_cached_tokens}) are pinned."
                )
            victim = min(candidates, key=lambda n: (n.last_access_step, n.node_id))
            parent = victim.parent
            assert parent is not None
            del parent.children[victim.edge_tokens[0]]
            victim.parent = None
            freed = victim.num_tokens
            self.total_cached_tokens -= freed
            evicted += freed
            self.evicted_tokens_total += freed
            self.eviction_events += 1
            self._maybe_coalesce(parent)
        return evicted

    def insert(self, token_ids: Sequence[int], pin: bool = False) -> InsertResult:
        """Insert token sequence into the Radix Tree, splitting edges and evicting LRU leaves as needed."""
        tokens = tuple(token_ids)
        self.step_counter += 1
        step = self.step_counter
        self.root.last_access_step = step

        if not tokens:
            if pin:
                self.root.ref_count += 1
            return InsertResult(
                cached_prefix_len=0,
                new_tokens_inserted=0,
                evicted_tokens=0,
                node=self.root,
            )

        cur = self.root
        pos = 0
        n = len(tokens)
        split_child: RadixNode | None = None
        split_offset = 0

        while pos < n:
            child = cur.children.get(tokens[pos])
            if child is None:
                break
            edge = child.edge_tokens
            match_len = 0
            max_len = min(len(edge), n - pos)
            while match_len < max_len and edge[match_len] == tokens[pos + match_len]:
                match_len += 1
            pos += match_len
            child.last_access_step = step
            if match_len < len(edge):
                split_child = child
                split_offset = match_len
                break
            cur = child

        cached_prefix_len = pos
        remaining = tokens[pos:]
        new_tokens = len(remaining)

        # Entire sequence is already cached
        if new_tokens == 0:
            if split_child is not None:
                if pin:
                    target = self._split_edge(split_child, split_offset, step)
                    target.ref_count += 1
                    self._touch_ancestors(target, step)
                else:
                    target = split_child
            else:
                target = cur
                if pin:
                    target.ref_count += 1
                    self._touch_ancestors(target, step)
            return InsertResult(
                cached_prefix_len=cached_prefix_len,
                new_tokens_inserted=0,
                evicted_tokens=0,
                node=target,
            )

        if new_tokens > self.capacity_tokens:
            raise EvictionError(
                f"Cannot insert {new_tokens} new tokens into cache of capacity {self.capacity_tokens}."
            )

        # If we matched partway down an edge, split it to create the branch point
        if split_child is not None:
            attach_node = self._split_edge(split_child, split_offset, step)
        else:
            attach_node = cur

        # Temporarily protect the attachment point and its ancestors from eviction
        attach_node.ref_count += 1
        evicted = 0
        try:
            overflow = self.total_cached_tokens + new_tokens - self.capacity_tokens
            if overflow > 0:
                evicted = self.evict(overflow)
        except EvictionError:
            attach_node.ref_count -= 1
            self._maybe_coalesce(attach_node)
            raise

        new_leaf = self._new_node(edge_tokens=remaining, parent=attach_node, access_step=step)
        attach_node.children[remaining[0]] = new_leaf
        self.total_cached_tokens += new_tokens
        attach_node.ref_count -= 1
        self._maybe_coalesce(attach_node)
        self._touch_ancestors(new_leaf, step)
        if pin:
            new_leaf.ref_count += 1

        return InsertResult(
            cached_prefix_len=cached_prefix_len,
            new_tokens_inserted=new_tokens,
            evicted_tokens=evicted,
            node=new_leaf,
        )

    def num_nodes(self) -> int:
        count = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children.values())
        return count

    def validate_invariants(self) -> None:
        """Verify all capacity and compressed radix-tree structural invariants."""
        if self.total_cached_tokens < 0:
            raise AssertionError(f"Negative total_cached_tokens: {self.total_cached_tokens}")
        if self.total_cached_tokens > self.capacity_tokens:
            raise AssertionError(
                f"Capacity exceeded: {self.total_cached_tokens} > {self.capacity_tokens}"
            )
        if self.root.edge_tokens != () or self.root.parent is not None:
            raise AssertionError("Root node must have empty edge_tokens and parent=None")

        token_sum = 0
        stack = [self.root]
        visited: set[int] = set()
        while stack:
            node = stack.pop()
            if node.node_id in visited:
                raise AssertionError(f"Cycle detected at node {node.node_id}")
            visited.add(node.node_id)
            if node.ref_count < 0:
                raise AssertionError(f"Negative ref_count on node {node.node_id}")
            if not node.is_root:
                if len(node.edge_tokens) == 0:
                    raise AssertionError(f"Non-root node {node.node_id} has empty edge_tokens")
                if node.parent is None:
                    raise AssertionError(f"Non-root node {node.node_id} has parent=None")
                if node.parent.children.get(node.edge_tokens[0]) is not node:
                    raise AssertionError(f"Parent/child key mismatch at node {node.node_id}")
                if node.ref_count == 0 and len(node.children) == 1:
                    raise AssertionError(
                        f"Uncompressed radix node {node.node_id}: unpinned with exactly 1 child"
                    )
            token_sum += len(node.edge_tokens)
            for first_tok, child in node.children.items():
                if not child.edge_tokens or child.edge_tokens[0] != first_tok:
                    raise AssertionError(
                        f"Child edge key mismatch on node {node.node_id} -> {child.node_id}"
                    )
                if child.parent is not node:
                    raise AssertionError(f"Broken parent pointer on child {child.node_id}")
                stack.append(child)

        if token_sum != self.total_cached_tokens:
            raise AssertionError(
                f"Token sum mismatch: counted {token_sum} vs tracked {self.total_cached_tokens}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "capacity_tokens": self.capacity_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "num_nodes": self.num_nodes(),
            "evicted_tokens_total": self.evicted_tokens_total,
            "eviction_events": self.eviction_events,
            "step_counter": self.step_counter,
        }


# ---------------------------------------------------------------------------
# Contract 2: Multi-Turn Coding-Agent Prompt Trace Interface & Benchmarks
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PromptSegment:
    """Structured prompt segment matching Contract 2."""

    kind: str
    stable: bool
    text: str
    est_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stable": self.stable,
            "text": self.text,
            "est_tokens": self.est_tokens,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptSegment:
        return cls(
            kind=str(data["kind"]),
            stable=bool(data["stable"]),
            text=str(data["text"]),
            est_tokens=int(data["est_tokens"]),
        )


@dataclass(slots=True)
class AgentTurnTrace:
    """Single coding-agent turn prompt trace conforming to Contract 2."""

    session_id: str
    turn_index: int
    layout_mode: str
    prefix_text: str
    full_prompt_text: str
    segments: list[PromptSegment]
    compacted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "layout_mode": self.layout_mode,
            "prefix_text": self.prefix_text,
            "full_prompt_text": self.full_prompt_text,
            "segments": [seg.to_dict() for seg in self.segments],
            "compacted": self.compacted,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentTurnTrace:
        raw_segments = data.get("segments", [])
        segments = [
            seg if isinstance(seg, PromptSegment) else PromptSegment.from_dict(seg)
            for seg in raw_segments
        ]
        return cls(
            session_id=str(data["session_id"]),
            turn_index=int(data["turn_index"]),
            layout_mode=str(data["layout_mode"]),
            prefix_text=str(data["prefix_text"]),
            full_prompt_text=str(data["full_prompt_text"]),
            segments=segments,
            compacted=bool(data.get("compacted", False)),
        )


def tokenize_text(text: str) -> tuple[int, ...]:
    """Deterministic, strictly prefix-preserving tokenizer for prompt text.

    Equal text prefixes (at token/whitespace boundaries) always map to equal
    token-ID prefixes across processes and Python invocations.
    """
    if not text:
        return ()
    tokens: list[int] = []
    for piece in _TOKEN_RE.findall(text):
        digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
        tokens.append(int.from_bytes(digest, "big"))
    return tuple(tokens)


def load_prompt_traces(
    source: str | Path | Sequence[Mapping[str, Any]] | Sequence[AgentTurnTrace],
) -> list[AgentTurnTrace]:
    """Load Contract 2 AgentTurnTrace records from a JSON/JSONL file or in-memory sequence."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []
        if path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "traces" in parsed:
                records = parsed["traces"]
            elif isinstance(parsed, list):
                records = parsed
            else:
                raise ValueError(f"Unsupported JSON trace structure in {path}")
        return [AgentTurnTrace.from_dict(rec) for rec in records]

    traces: list[AgentTurnTrace] = []
    for item in source:
        if isinstance(item, AgentTurnTrace):
            traces.append(item)
        else:
            traces.append(AgentTurnTrace.from_dict(item))
    return traces


_STATIC_SYSTEM_PROMPT = (
    "You are an expert autonomous software engineering agent operating inside a sandboxed "
    "repository workspace. Follow strict engineering hygiene: inspect relevant files before "
    "editing, make minimal surgical patches using unified diffs or AST-aware symbol edits, "
    "verify every change with pytest inside the sandbox, never leak benchmark fixtures or "
    "hardcode expected outputs, and summarize root causes concisely with exact file paths "
    "and line numbers. Preserve existing public interfaces and docstrings unless asked.\n"
)

_TOOL_DEFINITIONS = (
    "TOOL read_file(path: str, start_line: int, end_line: int) -> Read a bounded slice of a "
    "workspace file with 1-indexed line numbers.\n"
    "TOOL search_code(query: str, glob: str) -> Search repository source files using ripgrep "
    "and return matching paths and line snippets.\n"
    "TOOL apply_patch(path: str, unified_diff: str) -> Atomically apply a unified diff patch "
    "with automatic snapshot rollback if verification fails.\n"
    "TOOL run_pytest(target: str, timeout_s: int) -> Execute pytest inside the isolated "
    "subprocess sandbox with strict cwd confinement and resource limits.\n"
)


def generate_coding_agent_workload(
    num_sessions: int = 4,
    turns_per_session: int = 8,
    layout_mode: str = "prefix_stable",
    seed: int = 42,
) -> list[AgentTurnTrace]:
    """Generate realistic interleaved multi-turn coding-agent prompt traces.

    Compares:
    - prefix_stable: [system, tools, repo, append-only history] (high cross-session
      and cross-turn prefix sharing)
    - prefix_breaking: dynamic per-turn timestamp/step/budget header prepended at the
      front of the prompt on every turn (invalidates KV prefix cache every turn)
    """
    if layout_mode not in ("prefix_stable", "prefix_breaking"):
        raise ValueError(
            f"layout_mode must be 'prefix_stable' or 'prefix_breaking', got {layout_mode!r}"
        )
    if num_sessions <= 0 or turns_per_session <= 0:
        raise ValueError("num_sessions and turns_per_session must be > 0")

    rng = np.random.default_rng(seed)
    repo_files = [
        "src/router/scheduler.py",
        "src/cache/kv_manager.py",
        "src/parser/diff_apply.py",
        "src/evals/grader.py",
        "src/runtime/sandbox.py",
        "src/models/attention.py",
    ]
    actions = [
        ("read_file", "Inspected boundary conditions and checked invariant assertions."),
        ("search_code", "Located three callers referencing the legacy schema field."),
        ("apply_patch", "Applied atomic unified diff fixing off-by-one slicing bug."),
        ("run_pytest", "Executed test suite: 14 passed, 1 failed on edge case."),
        ("read_file", "Reviewed fixture setup and deterministic RNG seeding."),
        ("apply_patch", "Updated edge-case guard and preserved backwards compatibility."),
        ("run_pytest", "Executed test suite: 15 passed, 0 failed in 0.42s."),
        ("read_file", "Verified clean git diff and zero extraneous modifications."),
    ]

    session_repos: dict[str, str] = {}
    session_histories: dict[str, list[str]] = {}
    for s_idx in range(num_sessions):
        sid = f"session_{s_idx:02d}"
        chosen = repo_files[int(rng.integers(0, len(repo_files)))]
        session_repos[sid] = (
            f"REPO_CONTEXT session={sid} target_file={chosen} branch=main "
            f"python=3.12 test_runner=pytest strict_sandbox=true "
            f"files=[{chosen}, tests/test_{s_idx}.py, pyproject.toml]\n"
        )
        session_histories[sid] = []

    traces: list[AgentTurnTrace] = []
    # Interleave turns across sessions (realistic multi-tenant serving traffic)
    for turn in range(turns_per_session):
        for s_idx in range(num_sessions):
            sid = f"session_{s_idx:02d}"
            tool_name, summary = actions[turn % len(actions)]
            step_code = int(rng.integers(100, 999))
            turn_entry = (
                f"TURN {turn} tool={tool_name} trace_id={step_code} "
                f"observation={summary} status=ok\n"
            )
            session_histories[sid].append(turn_entry)

            sys_text = _STATIC_SYSTEM_PROMPT
            tools_text = _TOOL_DEFINITIONS
            repo_text = session_repos[sid]
            history_text = "".join(session_histories[sid])

            if layout_mode == "prefix_stable":
                prefix_text = sys_text + tools_text + repo_text
                full_prompt = prefix_text + history_text
                segments = [
                    PromptSegment("system", True, sys_text, len(tokenize_text(sys_text))),
                    PromptSegment("tools", True, tools_text, len(tokenize_text(tools_text))),
                    PromptSegment("repo", True, repo_text, len(tokenize_text(repo_text))),
                    PromptSegment("history", False, history_text, len(tokenize_text(history_text))),
                ]
            else:
                # Dynamic mutable header prepended at turn start invalidates prefix KV cache
                dynamic_header = (
                    f"[TS=2026-11-29T12:{turn:02d}:{s_idx:02d}Z "
                    f"STEP={turn} SESSION={sid} NONCE={step_code} "
                    f"BUDGET_LEFT={turns_per_session - turn}]\n"
                )
                prefix_text = dynamic_header + sys_text + tools_text + repo_text
                full_prompt = prefix_text + history_text
                segments = [
                    PromptSegment(
                        "system",
                        False,
                        dynamic_header + sys_text,
                        len(tokenize_text(dynamic_header + sys_text)),
                    ),
                    PromptSegment("tools", False, tools_text, len(tokenize_text(tools_text))),
                    PromptSegment("repo", False, repo_text, len(tokenize_text(repo_text))),
                    PromptSegment("history", False, history_text, len(tokenize_text(history_text))),
                ]

            traces.append(
                AgentTurnTrace(
                    session_id=sid,
                    turn_index=turn,
                    layout_mode=layout_mode,
                    prefix_text=prefix_text,
                    full_prompt_text=full_prompt,
                    segments=segments,
                    compacted=False,
                )
            )
    return traces


@dataclass(slots=True)
class RadixBenchmarkReport:
    """Aggregate KV-cache hit rate, TTFT savings, and eviction report."""

    layout_mode: str
    num_turns: int
    total_prompt_tokens: int
    total_cached_tokens: int
    prefix_hit_rate: float
    baseline_ttft_s: float
    cached_ttft_s: float
    ttft_savings_pct: float
    ttft_speedup: float
    evicted_tokens: int
    eviction_events: int
    final_cached_tokens: int
    capacity_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_mode": self.layout_mode,
            "num_turns": self.num_turns,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "prefix_hit_rate": self.prefix_hit_rate,
            "baseline_ttft_s": self.baseline_ttft_s,
            "cached_ttft_s": self.cached_ttft_s,
            "ttft_savings_pct": self.ttft_savings_pct,
            "ttft_speedup": self.ttft_speedup,
            "evicted_tokens": self.evicted_tokens,
            "eviction_events": self.eviction_events,
            "final_cached_tokens": self.final_cached_tokens,
            "capacity_tokens": self.capacity_tokens,
        }


def benchmark_radix_workload(
    traces: Sequence[AgentTurnTrace],
    capacity_tokens: int = 8192,
    model: ArchitectureSpec | None = None,
    hw: HardwareSpec | None = None,
) -> RadixBenchmarkReport:
    """Replay coding-agent prompt traces through RadixTreeKVCache and compute TTFT savings."""
    if not traces:
        raise ValueError("traces must be non-empty")
    model = model or MODEL_PRESETS["llama3_8b_gqa"]
    hw = hw or H100_SXM

    cache = RadixTreeKVCache(capacity_tokens=capacity_tokens)
    total_prompt_tokens = 0
    total_cached_tokens = 0
    baseline_ttft_s = 0.0
    cached_ttft_s = 0.0

    for trace in traces:
        toks = tokenize_text(trace.full_prompt_text)
        seq_len = len(toks)
        if seq_len == 0:
            continue
        res = cache.insert(toks, pin=False)
        total_prompt_tokens += seq_len
        total_cached_tokens += res.cached_prefix_len

        base_prefill = analyze_prefill(
            model=model,
            hw=hw,
            batch_size=1,
            seq_len=seq_len,
            cached_prefix_len=0,
        )
        cached_prefill = analyze_prefill(
            model=model,
            hw=hw,
            batch_size=1,
            seq_len=seq_len,
            cached_prefix_len=res.cached_prefix_len,
        )
        baseline_ttft_s += base_prefill.latency_s
        cached_ttft_s += cached_prefill.latency_s

    cache.validate_invariants()
    hit_rate = total_cached_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
    savings_pct = (
        100.0 * (baseline_ttft_s - cached_ttft_s) / baseline_ttft_s
        if baseline_ttft_s > 0.0
        else 0.0
    )
    speedup = baseline_ttft_s / cached_ttft_s if cached_ttft_s > 0.0 else 1.0

    return RadixBenchmarkReport(
        layout_mode=traces[0].layout_mode,
        num_turns=len(traces),
        total_prompt_tokens=total_prompt_tokens,
        total_cached_tokens=total_cached_tokens,
        prefix_hit_rate=hit_rate,
        baseline_ttft_s=baseline_ttft_s,
        cached_ttft_s=cached_ttft_s,
        ttft_savings_pct=savings_pct,
        ttft_speedup=speedup,
        evicted_tokens=cache.evicted_tokens_total,
        eviction_events=cache.eviction_events,
        final_cached_tokens=cache.total_cached_tokens,
        capacity_tokens=capacity_tokens,
    )


@dataclass(slots=True)
class LayoutComparisonReport:
    """Side-by-side comparison of prefix-stable vs prefix-breaking coding-agent layouts."""

    prefix_stable: RadixBenchmarkReport
    prefix_breaking: RadixBenchmarkReport
    hit_rate_gain: float
    ttft_speedup_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix_stable": self.prefix_stable.to_dict(),
            "prefix_breaking": self.prefix_breaking.to_dict(),
            "hit_rate_gain": self.hit_rate_gain,
            "ttft_speedup_ratio": self.ttft_speedup_ratio,
        }


def compare_prompt_layouts(
    num_sessions: int = 4,
    turns_per_session: int = 8,
    capacity_tokens: int = 8192,
    model: ArchitectureSpec | None = None,
    hw: HardwareSpec | None = None,
    seed: int = 42,
) -> LayoutComparisonReport:
    """Benchmark prefix-stable vs prefix-breaking multi-turn coding-agent workloads."""
    stable_traces = generate_coding_agent_workload(
        num_sessions=num_sessions,
        turns_per_session=turns_per_session,
        layout_mode="prefix_stable",
        seed=seed,
    )
    breaking_traces = generate_coding_agent_workload(
        num_sessions=num_sessions,
        turns_per_session=turns_per_session,
        layout_mode="prefix_breaking",
        seed=seed,
    )
    stable_report = benchmark_radix_workload(
        stable_traces, capacity_tokens=capacity_tokens, model=model, hw=hw
    )
    breaking_report = benchmark_radix_workload(
        breaking_traces, capacity_tokens=capacity_tokens, model=model, hw=hw
    )
    speedup_ratio = (
        breaking_report.cached_ttft_s / stable_report.cached_ttft_s
        if stable_report.cached_ttft_s > 0.0
        else 1.0
    )
    return LayoutComparisonReport(
        prefix_stable=stable_report,
        prefix_breaking=breaking_report,
        hit_rate_gain=stable_report.prefix_hit_rate - breaking_report.prefix_hit_rate,
        ttft_speedup_ratio=speedup_ratio,
    )
