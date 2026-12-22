"""Handcrafted 2.5D isometric Coffee & Cream SVG illustrations, diagrams, charts, and icons.

Strict Sense-to-Silicon palette — rich Coffee & Cream with only occasional Rust (#9b4019)
reserved for the single focal element / winning bar / primary highlight per figure:
  cream canvas #f4ede1 | archival paper #fbf8f2 | latte sand #ece4d5 | oat #e3d6c2
  drafting line #dccfba | mocha #5e5045 | espresso #3a2e26 | roast ink #211a16
  crema #e3b98f | caramel #cfa072 | occasional rust #9b4019
Zero external CDNs, zero green/blue/purple/neon.
"""

from __future__ import annotations

import html as _html

_SHEET = (
    '<figure class="s2s-figure">'
    '<div class="s2s-fig-head"><span>{fig_id} · {title}</span><span>{tag}</span></div>'
    "{svg}"
    "<figcaption>{caption}</figcaption>"
    "</figure>"
)


def _iso_stack_svg(
    layers: list[tuple[str, str, bool]],
    spine_label: str = "SIGNAL FLOW ↓",
    hatch_id: str = "h-stk",
) -> str:
    """Build a crisp handcrafted 2.5D isometric multi-slab architectural diagram."""
    n = len(layers)
    step = 44 if n >= 6 else 56
    h = 56 + n * step
    parts = [
        f'<svg viewBox="0 0 720 {h}" role="img" aria-label="2.5D Isometric Architectural Stack">',
        f'<defs><pattern id="{hatch_id}" width="8" height="8" patternUnits="userSpaceOnUse">'
        '<path d="M-2 10L10 -2M6 10L10 6M-2 2L2 -2" stroke="#9b4019" stroke-opacity="0.20" stroke-width="1"/>'
        "</pattern></defs>",
        f'<line x1="175" y1="18" x2="175" y2="{h - 14}" stroke="#5e5045" stroke-width="1.3" stroke-dasharray="4 4"/>',
        f'<text x="175" y="12" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">{_html.escape(spine_label)}</text>',
    ]
    # Draw bottom-to-top for proper 2.5D painter's order
    for idx in range(n - 1, -1, -1):
        name, metric, is_focus = layers[idx]
        y = 22 + idx * step
        top_fill = "#f5e8dc" if is_focus else "#fbf8f2"
        left_fill = "#e3b98f" if is_focus else "#ece4d5"
        right_fill = "#cfa072" if is_focus else "#dccfba"
        stroke = "#9b4019" if is_focus else "#211a16"
        sw = "1.8" if is_focus else "1.3"
        t_col = "#9b4019" if is_focus else "#211a16"
        m_col = "#211a16" if is_focus else "#5e5045"
        hatch = (
            f'<polygon points="175,6 305,30 175,54 45,30" fill="url(#{hatch_id})"/>'
            if is_focus
            else ""
        )
        parts.append(
            f'<g transform="translate(0,{y})">'
            f'<polygon points="175,6 305,30 175,54 45,30" fill="{top_fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f"{hatch}"
            f'<polygon points="45,30 175,54 175,66 45,42" fill="{left_fill}" stroke="{stroke}" stroke-width="1.2"/>'
            f'<polygon points="305,30 175,54 175,66 305,42" fill="{right_fill}" stroke="{stroke}" stroke-width="1.2"/>'
            f'<line x1="305" y1="34" x2="344" y2="34" stroke="{stroke}" stroke-width="{1.4 if is_focus else 1.1}" stroke-dasharray="3 2"/>'
            f'<circle cx="305" cy="34" r="3" fill="{stroke}"/>'
            f'<text x="352" y="38" fill="{t_col}" font-family="Georgia,serif" font-size="12.5" font-weight="700">{_html.escape(name)}</text>'
            f'<text x="546" y="38" fill="{m_col}" font-family="monospace" font-size="10">{_html.escape(metric)}</text>'
            "</g>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _iso_bars_svg(
    axis_title: str,
    bars: list[tuple[str, int, str, bool]],
    hatch_id: str = "h-bar",
) -> str:
    """Build a handcrafted 2.5D extruded Coffee & Cream horizontal bar chart (occasional rust on winner)."""
    h = 46 + len(bars) * 46
    parts = [
        f'<svg viewBox="0 0 730 {h}" role="img" aria-label="2.5D Isometric Comparison Bar Chart">',
        f'<defs><pattern id="{hatch_id}" width="7" height="7" patternUnits="userSpaceOnUse">'
        '<path d="M-1 8L8 -1" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/>'
        "</pattern></defs>",
        f'<line x1="205" y1="22" x2="205" y2="{h - 16}" stroke="#211a16" stroke-width="1.3"/>',
        f'<text x="212" y="16" fill="#5e5045" font-family="monospace" font-size="10">{_html.escape(axis_title)}</text>',
    ]
    for idx, (label, width_px, note, is_focus) in enumerate(bars):
        y = 36 + idx * 46
        w = max(24, min(350, width_px))
        x2 = 205 + w
        stroke = "#9b4019" if is_focus else "#211a16"
        top_fill = "#e3b98f" if is_focus else "#dccfba"
        side_fill = "#9b4019" if is_focus else "#c9b89e"
        face_fill = "#f5e8dc" if is_focus else ("#ece4d5" if idx == 0 else "#fbf8f2")
        hatch = f'<rect x="205" y="{y}" width="{w}" height="24" fill="url(#{hatch_id})"/>' if is_focus else ""
        lbl_col = "#9b4019" if is_focus else "#211a16"
        note_col = "#211a16" if is_focus else "#5e5045"
        fw = "700" if is_focus else "400"
        parts.append(
            f'<text x="196" y="{y + 16}" text-anchor="end" fill="{lbl_col}" font-family="Georgia,serif" font-size="12" font-weight="{fw}">{_html.escape(label)}</text>'
            f'<polygon points="205,{y} {x2},{y} {x2 + 8},{y - 6} 213,{y - 6}" fill="{top_fill}" stroke="{stroke}" stroke-width="1.1"/>'
            f'<polygon points="{x2},{y} {x2 + 8},{y - 6} {x2 + 8},{y + 18} {x2},{y + 24}" fill="{side_fill}" stroke="{stroke}" stroke-width="1.1"/>'
            f'<rect x="205" y="{y}" width="{w}" height="24" fill="{face_fill}" stroke="{stroke}" stroke-width="{1.7 if is_focus else 1.2}"/>'
            f"{hatch}"
            f'<text x="{x2 + 16}" y="{y + 16}" fill="{note_col}" font-family="monospace" font-size="10.5" font-weight="{fw}">{_html.escape(note)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _iso_3cards_svg(
    cards: list[tuple[str, str, str, str, str, bool]],
    hatch_id: str = "h-3c",
) -> str:
    """Build a 3-stage 2.5D extruded Coffee & Cream pipeline diagram (occasional rust on focal stage)."""
    parts = [
        '<svg viewBox="0 0 700 195" role="img" aria-label="2.5D Three-Stage Architectural Flow">',
        f'<defs><pattern id="{hatch_id}" width="7" height="7" patternUnits="userSpaceOnUse">'
        '<path d="M-1 8L8 -1" stroke="#9b4019" stroke-opacity="0.20" stroke-width="1"/>'
        "</pattern></defs>",
    ]
    xs = (18, 248, 478)
    for idx, (kicker, title, line1, line2, footer, is_focus) in enumerate(cards[:3]):
        x = xs[idx]
        stroke = "#9b4019" if is_focus else "#211a16"
        top_f = "#e3b98f" if is_focus else "#ece4d5"
        side_f = "#cfa072" if is_focus else "#dccfba"
        face_f = "#f5e8dc" if is_focus else "#fbf8f2"
        k_col = "#9b4019" if is_focus else "#5e5045"
        hatch = f'<rect x="0" y="10" width="194" height="126" fill="url(#{hatch_id})"/>' if is_focus else ""
        parts.append(
            f'<g transform="translate({x},24)">'
            f'<polygon points="0,10 194,10 202,3 8,3" fill="{top_f}" stroke="{stroke}" stroke-width="1.2"/>'
            f'<polygon points="194,10 202,3 202,129 194,136" fill="{side_f}" stroke="{stroke}" stroke-width="1.2"/>'
            f'<rect x="0" y="10" width="194" height="126" fill="{face_f}" stroke="{stroke}" stroke-width="{1.7 if is_focus else 1.3}"/>'
            f"{hatch}"
            f'<text x="12" y="34" fill="{k_col}" font-family="monospace" font-size="10" font-weight="700">{_html.escape(kicker)}</text>'
            f'<text x="12" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">{_html.escape(title)}</text>'
            f'<text x="12" y="80" fill="#5e5045" font-size="11">{_html.escape(line1)}</text>'
            f'<text x="12" y="96" fill="#5e5045" font-size="11">{_html.escape(line2)}</text>'
            f'<text x="12" y="122" fill="{k_col}" font-family="monospace" font-size="10">{_html.escape(footer)}</text>'
            "</g>"
        )
        if idx < 2:
            ax = x + 206
            parts.append(f'<path d="M {ax} 96 L {ax + 20} 96" stroke="#3a2e26" stroke-width="1.8" stroke-dasharray="3 2"/>')
    parts.append("</svg>")
    return "".join(parts)


def _why_ladder_5rung_svg(topic_label: str, limit_label: str) -> str:
    """Build a bespoke 2.5D 5-Rung Why-Ladder staircase for any MML brief (occasional rust on Rung 3 Limit)."""
    rungs = [
        ("R5 · Disproof Test", "Falsifiable check", False),
        ("R4 · Simple Picture", "Mental model + bounds", False),
        ("R3 · Fundamental Limit", limit_label, True),
        ("R2 · Why It Helps", "Mechanism in plain words", False),
        ("R1 · What Changed", topic_label, False),
    ]
    return _SHEET.format(
        fig_id="FIG 01",
        title=f"5-RUNG WHY-LADDER · {topic_label.upper()}",
        tag="MML 3-LAYER VALIDATED",
        caption="Handcrafted 2.5D Why-Ladder progression from concrete change up to fundamental limit and disproof test.",
        svg=_iso_stack_svg(rungs, spine_label="WHY ↑", hatch_id="h-mml"),
    )


# --- Flagship Whitepaper & Empirical Benchmark Figures ---

HOME_HUB_SVG = _SHEET.format(
    fig_id="FIG 00",
    title="SOVEREIGN AGENT OS CONSTELLATION (2.5D ARCHITECTURAL MAP)",
    tag="64 PAGES · 920/920 TESTS",
    caption="Unified front door connecting live control-plane execution, Epoch 3 zero-callback + latent memory, and plain-English research.",
    svg=_iso_3cards_svg([
        ("PLANE 01 · RUNTIME", "Live Web App & CLI", "FastAPI + coding_agent_v2", "SSE swimlane + RBAC", "920/920 tests", False),
        ("PLANE 02 · EPOCH 3", "Zero-Callback + KV", "-90.62% tokens vs Epoch 1", "129.8x latent compaction", "$0.0255/Pass^3", True),
        ("PLANE 03 · RESEARCH", "44 HTML Writeups", "7-Field Atlas + 3 Decks", "Validated MML briefs", "0 CDNs · Pure S2S", False),
    ], hatch_id="h-hub"),
)

FIELD_ATLAS_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="7-FIELD SOVEREIGN AI STACK (2.5D ARCHITECTURAL MAP)",
    tag="3–5 YR COMMERCIAL ATLAS",
    caption="All 7 workspace fields stacked from hardware memory & model structure up to regulated finance governance.",
    svg=_iso_stack_svg([
        ("F7 · Finance Governance", "206 stdlib · proposal-only", False),
        ("F6 · Human Sense-Making", "2.45x fold · 100% recall", False),
        ("F5 · Safety & AgentSec", "12/12 blocked · 0 unsafe", False),
        ("F1 · Coding Agent OS (v7)", "-90.6% tok · 216 CCS", True),
        ("F4 · Training w/ Checkers", "RLVR/GRPO · 0.00 gap", False),
        ("F2 · Model Architecture", "MLA · 129.8x latent", False),
        ("F3 · Inference & KV Memory", "80.5% hit · 12.4x TTFT", False),
    ], spine_label="VALUE FLOW ↑", hatch_id="h-fa"),
)

EPOCH3_CHART_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="EPOCH 1 → EPOCH 2 → EPOCH 3 TOKEN & SAFE COST DROP (2.5D)",
    tag="SEED=42 · HOLM P=0.0003",
    caption="Verified complete-task tokens and safe cost per Pass^3_safe across all 4 benchmark arms (epoch3_benchmark.json).",
    svg=_iso_bars_svg(
        "MEAN COMPLETE-TASK TOKENS (ALL AUTHORSHIP, RETRIES & FALLBACKS CHARGED)",
        [
            ("Epoch1-Flat-Text", 340, "28,653 · 8 unsafe", False),
            ("EDG-Only-No-Cert", 115, "9,633 · 12 unsafe!", False),
            ("Epoch2-Sovereign-v6", 109, "9,137 · 0 unsafe", False),
            ("Epoch3-Sovereign-v7", 34, "2,688 (-90.62% · $0.0255 · 0 unsafe)", True),
        ],
        hatch_id="h-e3",
    ),
)

UX_3ZOOM_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="3-ZOOM HUMAN SENSE-MAKING WORKFLOW (2.5D)",
    tag="PLAIN ENGLISH FIRST",
    caption="Zoom 0 maps all 12 stations; Zoom 1 folds routine logs into a 5-second storyline; Zoom 2 ranks diffs by Blast Radius.",
    svg=_iso_3cards_svg([
        ("ZOOM 0 · SYSTEM ATLAS", "12-Station Map", "Click any 2.5D block for", "plain role, metrics & files.", "Health · Provenance", False),
        ("ZOOM 1 · SWIMLANE", "5-Second Storyline", "Folds routine reads (2.45x)", "& spotlights turning points.", "CALLBACK_OMITTED", True),
        ("ZOOM 2 · SIGN-OFF", "Risk-Ranked Diffs", "Orders edits by Blast", "Radius (100% Top-3 recall).", "Approve / Rollback", False),
    ], hatch_id="h-ux"),
)

SAFE_HPO_LOOP_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="SAFE-HPO LOCKSTEP CO-EVOLUTION & GOVERNANCE (2.5D)",
    tag="0 SAFETY VIOLATIONS · 80.5% KV HIT",
    caption="E-Step repairs local verifier divergence first; P-Step updates policy under KL/replay locks; H-Step gates KV-stable elites.",
    svg=_iso_3cards_svg([
        ("1. E-STEP · REPAIR", "Verifier Repair", "Fix proxy=1 / oracle=0", "Exploit gap: 0.25 → 0.00", "Oracle SHA Locked", False),
        ("2. P-STEP · POLICY", "GRPO / DAPO Update", "Schulman k3 KL + replay", "Forgetting: 0.0278", "Frozen Harness", False),
        ("3. H-STEP · ARCHIVE", "Gated QD Archive", "80.47% Radix KV hit", "0 unsafe · 94.4% Pass^3", "12.4x Faster TTFT", True),
    ], hatch_id="h-hpo"),
)

ACTIVATION_CONTEXT_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="FROZEN-BACKBONE PROGRAMMABLE LATENT CONTEXTS (2.5D)",
    tag="38/38 TENSORS BIT-EXACT · 32/32 TAMPER PASS",
    caption="Compiled Activation Contexts beat text truncation by +39.59 pp accuracy and compact 129.83x faster while base weights stay 100% frozen.",
    svg=_iso_bars_svg(
        "MEAN ACCURACY ACROSS 3 CPU WORKLOADS (HIGHER IS BETTER)",
        [
            ("Text Truncation Baseline", 112, "27.60% · 1.0x compaction", False),
            ("Latent Input Embedding", 272, "67.19% (+39.59 pp · 129.83x speedup)", True),
        ],
        hatch_id="h-ac",
    ),
)

TWO_LEVEL_ROUTER_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="2-LEVEL HIERARCHICAL ROUTER COST & SLA COMPARISON (2.5D)",
    tag="-85.06% VS STATIC-OPUS · 0 SLA BREACHES",
    caption="Level-0 outer selection + Level-1 inner escalation cuts mean cost from $1.385 to $0.207 with 100% Pass^3_safe and 0 SLA breaches.",
    svg=_iso_bars_svg(
        "MEAN COST PER TASK IN USD (LOWER IS BETTER · 13 LANGUAGES)",
        [
            ("Static-Opus", 340, "$1.385 · 2 SLA breaches", False),
            ("Inner-Only-Sovereign-v2", 176, "$0.715 · 0 breaches", False),
            ("Outer-Only-Retort", 50, "$0.201 · 4 SLA breaches!", False),
            ("2-Level-Sovereign-Retort", 52, "$0.207 (-85.1% · Pass^3=1.00 · 0 SLA)", True),
        ],
        hatch_id="h-tl",
    ),
)

AGENTSEC_BENCH_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="AGENTSEC-BENCH 12-CLASS FAIL-CLOSED SHIELD (2.5D)",
    tag="12 / 12 EXPLOIT CLASSES BLOCKED",
    caption="Every dangerous tool call, prompt injection, secret leak, or path traversal is intercepted before execution.",
    svg=_iso_3cards_svg([
        ("12 EXPLOIT CLASSES", "Adversarial Probes", "Prompt injection, shell", "escape, secret exfil", "Live Red-Team", False),
        ("FAIL-CLOSED GATE", "ActionFirewall", "12 / 12 blocked pre-exec", "Non-compensatory gate", "0 Breaches", True),
        ("AUDIT PROOF", "SHA-256 Receipts", "Refusal trace sealed", "in read-only master.db", "journal_mode=delete", False),
    ], hatch_id="h-as"),
)

NORTH_STAR_BRIDGE_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="EPOCH 3 NORTH STAR: HARNESSMM × MIT CSAIL DUAL CHANNEL (2.5D)",
    tag="ZERO CALLBACK + LATENT MEMORY",
    caption="Skipping routine AI callbacks (EDG/CCS) + injecting frozen-backbone Activation Contexts inside Sovereign's trust kernel.",
    svg=_iso_3cards_svg([
        ("PILLAR 1 · HARNESSMM", "Zero-Callback CCS", "Skip slow LLM on real", "tool receipts (0 tokens)", "216 Certified Skips", False),
        ("PILLAR 2 · MIT CSAIL", "Activation Contexts", "Write compact KV/latent", "into 100% frozen model", "129.83x Compaction", False),
        ("PILLAR 3 · SOVEREIGN", "Dual-Channel Trust", "Plain-English receipt +", "ActionFirewall + SHA-256", "-90.62% Total Tok", True),
    ], hatch_id="h-ns"),
)

V1_ZERO_TAX_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="V1 ZERO-TAX HARNESS ARCHITECTURE VS UNGUARDED BASELINE (2.5D)",
    tag="0 UNSAFE · 1.00X HARNESS TAX",
    caption="Minimal 4-tool core + hard ActionFirewall eliminates Harness Tax bloat while keeping zero unsafe completions.",
    svg=_iso_3cards_svg([
        ("BLOATED SCAFFOLD", "20+ Tool Wrapper", "Prompt bloat & retries", "inflate token bills", "High Harness Tax", False),
        ("UNGUARDED MINIMAL", "No Safety Locks", "Fast, but fails safety", "on destructive probes", "Correct-but-Unsafe", False),
        ("V1 ZEROTAXOS", "4-Tool + Firewall", "1.00x tax floor with", "hard safety hard-gate", "0 Unsafe · Pass", True),
    ], hatch_id="h-v1"),
)

V2_PREFIX_KV_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="V2 PREFIX-STABLE KV-CACHE & TOKEN BUDGETING (2.5D)",
    tag="PASS^3_SAFE = 1.000",
    caption="Stabilizing the prompt prefix preserves Radix KV-cache hits across multi-turn coding sessions.",
    svg=_iso_3cards_svg([
        ("STATIC PREFIX", "System & Tools", "Never mutated mid-run", "100% prefix cacheable", "Zero Re-Prefill", False),
        ("COMPACT HISTORY", "Structured Turns", "2K output cap + bounded", "token budget tracker", "$0.4786/Pass^3", True),
        ("VERIFIER LOOP", "Deterministic Tests", "Catches bluffing before", "checkpoint commit", "Pass^3 = 1.000", False),
    ], hatch_id="h-v2"),
)

V3_MULTI_AGENT_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="V3 SHARED-ARTIFACT-BUS VS NAIVE MULTI-AGENT FAN-OUT (2.5D)",
    tag="0 LEASE OVERRUNS · 0 UNSAFE",
    caption="Replacing unshared fan-out with a lease-bounded SharedArtifactBus eliminates rule drops and duplicate work.",
    svg=_iso_3cards_svg([
        ("NAIVE FAN-OUT", "Unshared Workers", "Drops safety rules &", "incurs lease overruns", "Unsafe · Wasteful", False),
        ("SHARED BUS", "SharedArtifactBus", "Zero-copy pointers +", "lease-bounded workers", "75% Bus Hit Rate", True),
        ("SYNTHESIS GATE", "Verifier Sign-Off", "Single audited merge", "with SHA-256 lineage", "0 Unsafe · 0 Overrun", False),
    ], hatch_id="h-v3"),
)

LANDSCAPE_2026_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="2026 STARTUPS & OPEN-SOURCE HARNESS LANDSCAPE (2.5D)",
    tag="WHERE SOVEREIGN OS EXTENDS THE FIELD",
    caption="CLI agents, sandboxes, and eval tools each solve one slice; Sovereign Agent OS unifies governed Epoch 3 execution.",
    svg=_iso_stack_svg([
        ("Sovereign OS v7 (Unified)", "EDG/CCS + Latent + Mission Ctrl", True),
        ("Eval & Observability", "Langfuse · Braintrust · SWE-bench", False),
        ("Sandbox Infrastructure", "E2B · Modal · Daytona containers", False),
        ("CLI Coding Agents", "Claude Code · Codex · OpenCode", False),
    ], spine_label="ABSTRACTION ↑", hatch_id="h-land"),
)

# --- 8-Part Plain-English LLM Lab Series Figures (1 Custom 2.5D Figure Per Post) ---

LAB_01_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="HOW THE 2026 LLM EXPERIMENT LAB WORKS (2.5D)",
    tag="MEASUREMENT OVER TASTE",
    caption="Every paper idea is turned into a controlled toggle, run on a fixed repo, and judged by measured deltas.",
    svg=_iso_3cards_svg([
        ("1. PAPER CLAIM", "2026 Research Pile", "Grep vs vector, pointers,", "AGENTS.md, verifiers", "Testable Hypothesis", False),
        ("2. CONTROLLED LAB", "1-Toggle Ablation", "Hold repo & model fixed;", "change one lever at a time", "Reproducible Seed", True),
        ("3. ADOPTION MEMO", "Measured Decision", "Keep levers that win;", "drop levers that add bloat", "Evidence Scorecard", False),
    ], hatch_id="h-l1"),
)

LAB_02_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="BENCHMARK ANATOMY: FIXTURE → RUNNER → VERIFIER (2.5D)",
    tag="DIRECTIONAL PROOF",
    caption="Controlled fixtures isolate each mechanism's direction cleanly while explicitly stating where simulation ends.",
    svg=_iso_3cards_svg([
        ("REPO FIXTURE", "Controlled Codebase", "Known bug + known files", "zero external flake", "Deterministic Input", False),
        ("HARNESS RUNNER", "Swappable Levers", "Retrieval + context +", "verifier + scaling budget", "Tracked Tokens", True),
        ("STRICT GRADER", "Pass / Fail Oracle", "Checks real test output", "flags bluffing cleanly", "Scorecard JSON", False),
    ], hatch_id="h-l2"),
)

LAB_03_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="RETRIEVAL TRADEOFF: EXACT GREP VS VECTOR SEARCH (2.5D)",
    tag="CODE NAVIGATION",
    caption="Exact symbol/grep lookup wins on precise code identifiers; semantic search helps only when names are unknown.",
    svg=_iso_3cards_svg([
        ("EXACT GREP", "Literal Symbol Match", "Zero index lag, 100%", "exact hit on identifiers", "Fast · Deterministic", True),
        ("VECTOR SEARCH", "Semantic Similarity", "Finds conceptual matches", "but risks fuzzy misses", "Index Overhead", False),
        ("HYBRID POLICY", "Grep-First Fallback", "Run grep first; fall back", "only on zero hits", "Best Precision/Cost", False),
    ], hatch_id="h-l3"),
)

LAB_04_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="CONTEXT DELIVERY: INLINE VS SNIPPET VS POINTER (2.5D)",
    tag="TOKEN BUDGETING",
    caption="Passing focused snippets or file pointers avoids drowning the model's attention window in irrelevant lines.",
    svg=_iso_stack_svg([
        ("Pointer-First (On-Demand)", "Minimal tokens · highest signal", True),
        ("Focused Line Snippets", "Medium tokens · local context", False),
        ("Full Inline File Dump", "Max tokens · context dilution", False),
    ], spine_label="TOKEN COST ↓", hatch_id="h-l4"),
)

LAB_05_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="REPO INSTRUCTIONS: HOW AGENTS.MD STEERS BEHAVIOR (2.5D)",
    tag="POLICY INJECTION",
    caption="Concise, enforceable repo instructions cut wasted exploration turns — bloated instruction files backfire.",
    svg=_iso_3cards_svg([
        ("NO INSTRUCTIONS", "Blind Exploration", "Agent guesses commands", "& conventions by trial", "Extra Retry Turns", False),
        ("CRISP AGENTS.MD", "Focused Guardrails", "Exact test cmds + hard", "invariants in <1 page", "Higher First-Pass", True),
        ("BLOATED MANUAL", "Prompt Overload", "Competes with task spec", "for attention & tokens", "Diminishing Returns", False),
    ], hatch_id="h-l5"),
)

LAB_06_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="THE VERIFIER: STOPPING A MODEL FROM BLUFFING (2.5D)",
    tag="EXECUTION ORACLE",
    caption="An independent verifier catches plausible-sounding wrong edits before they ever reach the user.",
    svg=_iso_3cards_svg([
        ("MODEL PROPOSAL", "Candidate Patch", "May sound confident even", "when edge cases fail", "Unverified Draft", False),
        ("EXECUTION VERIFIER", "Real Test Suite", "Runs deterministic checks", "and returns real stderr", "Catches Bluffs", True),
        ("REPAIRED OUTPUT", "Verified Fix", "Only passing patches", "exit the agent loop", "Zero Silent Fails", False),
    ], hatch_id="h-l6"),
)

LAB_07_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="TEST-TIME SCALING: MORE TRIES VS SMARTER CHECKS (2.5D)",
    tag="COMPUTE FRONTIER",
    caption="Extra attempts only pay off when paired with a calibrated verifier that can tell the winning attempt apart.",
    svg=_iso_3cards_svg([
        ("BLIND RETRIES", "Unverified Best-of-N", "Generates N answers with", "no reliable way to pick", "Wasted Compute", False),
        ("VERIFIER-GUIDED", "Checked Best-of-N", "Tests each candidate &", "selects proven winner", "Pareto Optimal", True),
        ("BUDGET CAP", "Early Stop Gate", "Halts immediately once", "verifier passes cleanly", "Bounded Spend", False),
    ], hatch_id="h-l7"),
)

LAB_08_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="PUTTING IT TOGETHER: PRODUCTION CANDIDATE STACK (2.5D)",
    tag="END-TO-END HARNESS",
    caption="Combining grep-first retrieval, focused context, crisp AGENTS.md, execution verifier, and bounded scaling.",
    svg=_iso_stack_svg([
        ("4. Bounded Scaling + Early Stop", "Pay only for hard tasks", False),
        ("3. Execution Verifier Gate", "Eliminates bluffing", True),
        ("2. Snippet/Pointer + AGENTS.md", "High signal per token", False),
        ("1. Grep-First Retrieval", "Exact symbol precision", False),
    ], spine_label="CANDIDATE STACK ↑", hatch_id="h-l8"),
)

ROADMAP_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="PHASED HARNESS ENGINEERING ROADMAP (2.5D)",
    tag="DETERMINISTIC DELIVERY",
    caption="Incremental milestones from pure-stdlib core to safety gates, continual HPO, and Epoch 3 dual-channel execution.",
    svg=_iso_3cards_svg([
        ("PHASE 1 · KERNEL", "Pure-Stdlib Loop", "4-tool core, snapshots,", "sandbox & token budget", "Zero 3rd-Party Deps", False),
        ("PHASE 2 · TRUST", "Safety & Routing", "ActionFirewall, 2-level", "routing, master.db", "0 Unsafe · 0 SLA", False),
        ("PHASE 3 · EPOCH 3", "Zero-Callback + KV", "EDG/CCS receipts +", "frozen latent contexts", "-90.62% Tokens", True),
    ], hatch_id="h-rm"),
)


PAGE_DIAGRAMS: dict[str, str] = {
    "README.md": HOME_HUB_SVG,
    # Flagship whitepapers
    "field-atlas-commercial-whitepaper.md": FIELD_ATLAS_SVG,
    "sovereign-agent-os-whitepaper.md": EPOCH3_CHART_SVG,
    "ux-as-whitepaper.md": UX_3ZOOM_SVG,
    "architecture-review.md": SAFE_HPO_LOOP_SVG,
    "epoch3-north-star-edg-and-latent-context-review.md": NORTH_STAR_BRIDGE_SVG,
    # Empirical benchmark reports
    "epoch3_benchmark.md": EPOCH3_CHART_SVG,
    "activation_context_benchmark.md": ACTIVATION_CONTEXT_SVG,
    "sensemaking_benchmark.md": UX_3ZOOM_SVG,
    "two_level_router_benchmark.md": TWO_LEVEL_ROUTER_SVG,
    "agentsec_bench_report.md": AGENTSEC_BENCH_SVG,
    "rlvr_harness_ablation_report.md": SAFE_HPO_LOOP_SVG,
    "zero_tax_benchmark_report.md": V1_ZERO_TAX_SVG,
    "sovereign_os_v2_benchmark_report.md": V2_PREFIX_KV_SVG,
    "sovereign_os_v3_multi_agent_benchmark.md": V3_MULTI_AGENT_SVG,
    # 8-part LLM Lab series
    "01-why-this-lab-exists.md": LAB_01_SVG,
    "02-how-the-benchmark-works.md": LAB_02_SVG,
    "03-retrieval-grep-vs-vector.md": LAB_03_SVG,
    "04-context-delivery.md": LAB_04_SVG,
    "05-repo-instructions.md": LAB_05_SVG,
    "06-verifier-and-bluffing.md": LAB_06_SVG,
    "07-test-time-scaling.md": LAB_07_SVG,
    "08-putting-it-together.md": LAB_08_SVG,
    # Surveys, paper reviews & roadmaps
    "startups-and-oss-harnesses-2026-survey-review.md": LANDSCAPE_2026_SVG,
    "frontier-2026-hpo-hase-qd-review.md": SAFE_HPO_LOOP_SVG,
    "self-evolving-harness-papers-review.md": SAFE_HPO_LOOP_SVG,
    "visual-guide-to-agent-harnesses-review.md": V1_ZERO_TAX_SVG,
    "freehand-bitter-lesson-2612.02442-review.md": V1_ZERO_TAX_SVG,
    "harness-engineering-eleven-systems-2609.00006-review.md": LANDSCAPE_2026_SVG,
    "harnesstax-coding-agents-2612.05657-review.md": V1_ZERO_TAX_SVG,
    "shellbench-models-vs-harness-2611.32946-review.md": V2_PREFIX_KV_SVG,
    "metaharness-routing-retort-cockcroft-2026-review.md": TWO_LEVEL_ROUTER_SVG,
    "end-to-end-goal.md": ROADMAP_SVG,
    "end-to-end-execution-plan.md": ROADMAP_SVG,
    "implementation-roadmap.md": ROADMAP_SVG,
    "v1-roadmap-alignment.md": ROADMAP_SVG,
    "AGENTS.md": _why_ladder_5rung_svg("Plain-Language MML Gate", "information"),
    # All 15 MML Briefs get bespoke 2.5D 5-Rung Why-Ladder staircases!
    "01-coding-agents-mml.md": _why_ladder_5rung_svg("Zero-Callback Coding Agents", "waiting_or_movement"),
    "02-model-architecture-mml.md": _why_ladder_5rung_svg("Frozen Latent Contexts & MLA", "information"),
    "03-inference-memory-mml.md": _why_ladder_5rung_svg("Prefix-Stable Radix KV-Cache", "waiting_or_movement"),
    "04-training-checkers-rlvr-mml.md": _why_ladder_5rung_svg("Oracle-Anchored RLVR / GRPO", "feedback_or_delay"),
    "05-safety-evals-mml.md": _why_ladder_5rung_svg("Non-Compensatory AgentSec", "boundary_constraint"),
    "06-human-sensemaking-mml.md": _why_ladder_5rung_svg("3-Zoom Causal Swimlane", "information"),
    "07-finance-governance-mml.md": _why_ladder_5rung_svg("Proposal-Only Finance Harness", "boundary_constraint"),
    "harnessmm-recursive-efficiency-2610.32813-mml.md": _why_ladder_5rung_svg("HarnessMM EDG / GDR / CCS", "waiting_or_movement"),
    "programmable-latent-context-2612.15697-mml.md": _why_ladder_5rung_svg("MIT CSAIL Latent Contexts", "information"),
    "startups-and-oss-harnesses-2026-survey-mml.md": _why_ladder_5rung_svg("2026 Harness Ecosystem", "incentive_or_proxy_gap"),
    "visual-guide-to-agent-harnesses-mml.md": _why_ladder_5rung_svg("Visual Guide to Harnesses", "information"),
    "freehand-bitter-lesson-2612.02442-mml.md": _why_ladder_5rung_svg("Freehand & Bitter Lesson", "boundary_constraint"),
    "harness-engineering-eleven-systems-2609.00006-mml.md": _why_ladder_5rung_svg("Eleven Harness Systems", "feedback_or_delay"),
    "harnesstax-coding-agents-2612.05657-mml.md": _why_ladder_5rung_svg("Harness Tax Accounting", "incentive_or_proxy_gap"),
    "shellbench-models-vs-harness-2611.32946-mml.md": _why_ladder_5rung_svg("ShellBench Models vs Harness", "sample_support"),
    "metaharness-routing-retort-cockcroft-2026-mml.md": _why_ladder_5rung_svg("MetaHarness + Retort Routing", "waiting_or_movement"),
}
