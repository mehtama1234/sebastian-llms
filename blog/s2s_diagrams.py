"""Handcrafted 2.5D isometric Coffee & Cream SVG diagrams for rendered whitepapers & findings.

Strict Sense-to-Silicon monochromatic coffee-and-cream palette:
  page #f4ede1 | paper #fbf8f2 | sand #ece4d5 | line #dccfba
  ink #211a16 | mocha #5e5045 | espresso #3a2e26 | roast #7a4b2a
  crema #e3b98f | caramel #cfa072
Zero external CDNs, zero non-coffee colors.
"""

from __future__ import annotations

_SHEET_WRAP = (
    '<figure class="s2s-figure">'
    '<div class="s2s-fig-head"><span>{fig_id} · {title}</span><span>{tag}</span></div>'
    "{svg}"
    "<figcaption>{caption}</figcaption>"
    "</figure>"
)

FIELD_ATLAS_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="7-FIELD SOVEREIGN AI STACK (2.5D ARCHITECTURAL MAP)",
    tag="3–5 YR COMMERCIAL ATLAS",
    caption="All 7 workspace fields stacked from hardware memory & model structure up to regulated finance governance.",
    svg="""<svg viewBox="0 0 720 350" role="img" aria-label="2.5D Isometric 7-Field Sovereign AI Commercial Stack">
<defs>
  <pattern id="fa-hatch" width="8" height="8" patternUnits="userSpaceOnUse">
    <path d="M-2 10L10 -2M6 10L10 6M-2 2L2 -2" stroke="#7a4b2a" stroke-opacity="0.22" stroke-width="1"/>
  </pattern>
</defs>
<line x1="175" y1="18" x2="175" y2="338" stroke="#5e5045" stroke-width="1.3" stroke-dasharray="4 4"/>
<text x="175" y="12" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">VALUE FLOW ↑</text>
<!-- 7 Stacked 2.5D Slabs (Bottom=F3 Inference/Memory to Top=F7 Finance Governance) -->
<g transform="translate(0,268)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/>
  <text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F3 · Inference &amp; KV Memory</text>
  <text x="530" y="38" fill="#5e5045" font-family="monospace" font-size="10">80.5% hit · 12.4x TTFT</text>
</g>
<g transform="translate(0,226)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/>
  <text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F2 · Model Architecture</text>
  <text x="530" y="38" fill="#5e5045" font-family="monospace" font-size="10">MLA · 129.8x latent</text>
</g>
<g transform="translate(0,184)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/>
  <text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F4 · Training w/ Checkers</text>
  <text x="530" y="38" fill="#5e5045" font-family="monospace" font-size="10">RLVR/GRPO · 0.00 gap</text>
</g>
<g transform="translate(0,142)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
  <polygon points="175,6 305,30 175,54 45,30" fill="url(#fa-hatch)"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.4"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.4"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#7a4b2a" stroke-width="1.5"/>
  <text x="352" y="38" fill="#7a4b2a" font-family="Georgia,serif" font-size="12.5" font-weight="700">F1 · Coding Agent OS (v7)</text>
  <text x="530" y="38" fill="#211a16" font-family="monospace" font-size="10">-90.6% tok · 216 CCS</text>
</g>
<g transform="translate(0,100)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/>
  <text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F5 · Safety &amp; AgentSec</text>
  <text x="530" y="38" fill="#5e5045" font-family="monospace" font-size="10">12/12 blocked · 0 unsafe</text>
</g>
<g transform="translate(0,58)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/>
  <text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F6 · Human Sense-Making</text>
  <text x="530" y="38" fill="#5e5045" font-family="monospace" font-size="10">2.45x fold · 100% recall</text>
</g>
<g transform="translate(0,16)">
  <polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#3a2e26" stroke-width="1.5"/>
  <polygon points="45,30 175,54 175,66 45,42" fill="#e3b98f" stroke="#3a2e26" stroke-width="1.2"/>
  <polygon points="305,30 175,54 175,66 305,42" fill="#cfa072" stroke="#3a2e26" stroke-width="1.2"/>
  <line x1="305" y1="34" x2="345" y2="34" stroke="#3a2e26" stroke-width="1.3"/>
  <text x="352" y="38" fill="#3a2e26" font-family="Georgia,serif" font-size="12" font-weight="700">F7 · Finance Governance</text>
  <text x="530" y="38" fill="#5e5045" font-family="monospace" font-size="10">206 stdlib · proposal-only</text>
</g>
</svg>""",
)

EPOCH3_CHART_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="EPOCH 1 → EPOCH 2 → EPOCH 3 TOKEN & SAFE COST DROP (2.5D BAR CHART)",
    tag="SEED=42 · HOLM P=0.0003",
    caption="Verified complete-task tokens and safe cost per Pass^3_safe across all 4 benchmark arms (epoch3_benchmark.json).",
    svg="""<svg viewBox="0 0 725 230" role="img" aria-label="2.5D Isometric Epoch 3 Token Reduction Bar Chart">
<defs><pattern id="e3-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#7a4b2a" stroke-opacity="0.24" stroke-width="1"/></pattern></defs>
<line x1="168" y1="22" x2="168" y2="205" stroke="#211a16" stroke-width="1.3"/>
<text x="174" y="16" fill="#5e5045" font-family="monospace" font-size="10">MEAN COMPLETE-TASK TOKENS (ALL AUTHORSHIP, RETRIES &amp; FALLBACKS CHARGED)</text>
<!-- Bar 1: Epoch1 28,653 -->
<text x="160" y="54" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Epoch1-Flat-Text</text>
<polygon points="168,38 568,38 576,32 176,32" fill="#e3b98f" stroke="#211a16" stroke-width="1.1"/>
<polygon points="568,38 576,32 576,56 568,62" fill="#cfa072" stroke="#211a16" stroke-width="1.1"/>
<rect x="168" y="38" width="400" height="24" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
<text x="582" y="54" fill="#5e5045" font-family="monospace" font-size="10.5">28,653 · 8 unsafe</text>
<!-- Bar 2: EDG-Only 9,633 -->
<text x="160" y="102" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">EDG-Only-No-Cert</text>
<polygon points="168,86 302,86 310,80 176,80" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.1"/>
<polygon points="302,86 310,80 310,104 302,110" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.1"/>
<rect x="168" y="86" width="134" height="24" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.2"/>
<text x="318" y="102" fill="#7a4b2a" font-family="monospace" font-size="10.5">9,633 · 12 unsafe!</text>
<!-- Bar 3: Epoch2 9,137 -->
<text x="160" y="150" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Epoch2-Sovereign-v6</text>
<polygon points="168,134 295,134 303,128 176,128" fill="#dccfba" stroke="#211a16" stroke-width="1.1"/>
<polygon points="295,134 303,128 303,152 295,158" fill="#c9b89e" stroke="#211a16" stroke-width="1.1"/>
<rect x="168" y="134" width="127" height="24" fill="#fbf8f2" stroke="#211a16" stroke-width="1.2"/>
<text x="311" y="150" fill="#211a16" font-family="monospace" font-size="10.5">9,137 · 0 unsafe</text>
<!-- Bar 4: Epoch3 2,688 -->
<text x="160" y="198" text-anchor="end" fill="#7a4b2a" font-family="Georgia,serif" font-size="12.5" font-weight="700">Epoch3-Sovereign-v7</text>
<polygon points="168,182 206,182 214,176 176,176" fill="#7a4b2a" stroke="#211a16" stroke-width="1.2"/>
<polygon points="206,182 214,176 214,200 206,206" fill="#3a2e26" stroke="#211a16" stroke-width="1.2"/>
<rect x="168" y="182" width="38" height="24" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
<rect x="168" y="182" width="38" height="24" fill="url(#e3-hatch)"/>
<text x="222" y="198" fill="#3a2e26" font-family="monospace" font-size="11" font-weight="700">2,688 (-90.62% · $0.0255/Pass^3 · 0 unsafe)</text>
</svg>""",
)

UX_3ZOOM_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="3-ZOOM HUMAN SENSE-MAKING WORKFLOW (2.5D ARCHITECTURE)",
    tag="PLAIN ENGLISH FIRST",
    caption="Zoom 0 maps all 12 stations; Zoom 1 folds routine logs into a 5-second storyline; Zoom 2 ranks diffs by Blast Radius.",
    svg="""<svg viewBox="0 0 680 210" role="img" aria-label="2.5D 3-Zoom Human Sense-Making UX Stack">
<defs><pattern id="ux-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#7a4b2a" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<!-- Zoom 0 -->
<g transform="translate(18,32)">
  <polygon points="0,12 184,12 194,4 10,4" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="184,12 194,4 194,132 184,140" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="12" width="184" height="128" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="38" fill="#7a4b2a" font-family="monospace" font-size="10.5" font-weight="700">ZOOM 0 · SYSTEM ATLAS</text>
  <text x="14" y="62" fill="#211a16" font-family="Georgia,serif" font-size="14" font-weight="700">12-Station Map</text>
  <text x="14" y="86" fill="#5e5045" font-size="11.5">Click any 2.5D block for</text>
  <text x="14" y="102" fill="#5e5045" font-size="11.5">plain role, metrics &amp; files.</text>
  <text x="14" y="126" fill="#3a2e26" font-family="monospace" font-size="10">Health · Provenance</text>
</g>
<path d="M 218 102 L 240 102" stroke="#7a4b2a" stroke-width="2" stroke-dasharray="3 2"/>
<!-- Zoom 1 -->
<g transform="translate(244,32)">
  <polygon points="0,12 184,12 194,4 10,4" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.4"/>
  <polygon points="184,12 194,4 194,132 184,140" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.4"/>
  <rect x="0" y="12" width="184" height="128" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
  <rect x="0" y="12" width="184" height="128" fill="url(#ux-hatch)"/>
  <text x="14" y="38" fill="#7a4b2a" font-family="monospace" font-size="10.5" font-weight="700">ZOOM 1 · SWIMLANE</text>
  <text x="14" y="62" fill="#211a16" font-family="Georgia,serif" font-size="14" font-weight="700">5-Second Storyline</text>
  <text x="14" y="86" fill="#211a16" font-size="11.5">Folds routine reads (2.45x)</text>
  <text x="14" y="102" fill="#211a16" font-size="11.5">&amp; spotlights turning points.</text>
  <text x="14" y="126" fill="#7a4b2a" font-family="monospace" font-size="10">CALLBACK_OMITTED</text>
</g>
<path d="M 444 102 L 466 102" stroke="#7a4b2a" stroke-width="2" stroke-dasharray="3 2"/>
<!-- Zoom 2 -->
<g transform="translate(470,32)">
  <polygon points="0,12 184,12 194,4 10,4" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="184,12 194,4 194,132 184,140" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="12" width="184" height="128" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="38" fill="#7a4b2a" font-family="monospace" font-size="10.5" font-weight="700">ZOOM 2 · SIGN-OFF</text>
  <text x="14" y="62" fill="#211a16" font-family="Georgia,serif" font-size="14" font-weight="700">Risk-Ranked Diffs</text>
  <text x="14" y="86" fill="#5e5045" font-size="11.5">Orders edits by Blast</text>
  <text x="14" y="102" fill="#5e5045" font-size="11.5">Radius (100% Top-3 recall).</text>
  <text x="14" y="126" fill="#3a2e26" font-family="monospace" font-size="10">Approve / Rollback</text>
</g>
</svg>""",
)

SAFE_HPO_LOOP_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="SAFE-HPO LOCKSTEP CO-EVOLUTION & CRYPTOGRAPHIC GOVERNANCE (2.5D)",
    tag="0 SAFETY VIOLATIONS · 80.5% KV HIT",
    caption="E-Step repairs local verifier divergence first; P-Step updates policy under KL/replay locks; H-Step gates KV-stable elites.",
    svg="""<svg viewBox="0 0 680 215" role="img" aria-label="2.5D Safe-HPO E-Step P-Step H-Step Governance Loop">
<defs><pattern id="hpo-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#7a4b2a" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<rect x="14" y="14" width="652" height="186" rx="8" fill="#ece4d5" stroke="#211a16" stroke-width="1.4" stroke-dasharray="6 4"/>
<text x="28" y="34" fill="#3a2e26" font-family="monospace" font-size="10.5" font-weight="700">CRYPTOGRAPHIC GOVERNANCE ENVELOPE · SHA-256 LINEAGE · IRREVERSIBLE KILLSWITCH · SEALED HELD-OUT VAULT</text>
<!-- E-Step -->
<g transform="translate(32,52)">
  <polygon points="0,10 176,10 184,3 8,3" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="176,10 184,3 184,116 176,123" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="10" width="176" height="113" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="12" y="34" fill="#7a4b2a" font-family="monospace" font-size="10.5" font-weight="700">1. E-STEP</text>
  <text x="12" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">Verifier Repair</text>
  <text x="12" y="78" fill="#5e5045" font-size="11">Fix proxy=1 / oracle=0</text>
  <text x="12" y="94" fill="#5e5045" font-size="11">Exploit gap: 0.25 → 0.00</text>
</g>
<path d="M 222 114 L 244 114" stroke="#7a4b2a" stroke-width="2"/>
<!-- P-Step -->
<g transform="translate(248,52)">
  <polygon points="0,10 176,10 184,3 8,3" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="176,10 184,3 184,116 176,123" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="10" width="176" height="113" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="12" y="34" fill="#7a4b2a" font-family="monospace" font-size="10.5" font-weight="700">2. P-STEP</text>
  <text x="12" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">GRPO / DAPO Policy</text>
  <text x="12" y="78" fill="#5e5045" font-size="11">Schulman k3 KL + replay</text>
  <text x="12" y="94" fill="#5e5045" font-size="11">Forgetting: 0.0278</text>
</g>
<path d="M 438 114 L 460 114" stroke="#7a4b2a" stroke-width="2"/>
<!-- H-Step -->
<g transform="translate(464,52)">
  <polygon points="0,10 176,10 184,3 8,3" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.4"/>
  <polygon points="176,10 184,3 184,116 176,123" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.4"/>
  <rect x="0" y="10" width="176" height="113" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
  <rect x="0" y="10" width="176" height="113" fill="url(#hpo-hatch)"/>
  <text x="12" y="34" fill="#7a4b2a" font-family="monospace" font-size="10.5" font-weight="700">3. H-STEP</text>
  <text x="12" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">Gated QD Archive</text>
  <text x="12" y="78" fill="#211a16" font-size="11">80.47% Radix KV hit</text>
  <text x="12" y="94" fill="#211a16" font-size="11">0 unsafe · 94.4% Pass^3</text>
</g>
</svg>""",
)

ACTIVATION_CONTEXT_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="FROZEN-BACKBONE PROGRAMMABLE LATENT CONTEXTS (2.5D BENCHMARK)",
    tag="38/38 TENSORS BIT-EXACT · 32/32 TAMPER PASS",
    caption="Compiled Activation Contexts beat text truncation by +39.59 pp accuracy and compact 129.83x faster while keeping base weights 100% frozen.",
    svg="""<svg viewBox="0 0 680 190" role="img" aria-label="2.5D Activation Context Accuracy and Speedup Chart">
<defs><pattern id="ac-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#7a4b2a" stroke-opacity="0.24" stroke-width="1"/></pattern></defs>
<line x1="210" y1="22" x2="210" y2="165" stroke="#211a16" stroke-width="1.3"/>
<text x="216" y="16" fill="#5e5045" font-family="monospace" font-size="10">MEAN ACCURACY ACROSS 3 CPU WORKLOADS (HIGHER IS BETTER)</text>
<!-- Text Truncation 27.60% -->
<text x="200" y="64" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12.5">Text Truncation Baseline</text>
<polygon points="210,46 320,46 328,40 218,40" fill="#dccfba" stroke="#211a16" stroke-width="1.1"/>
<polygon points="320,46 328,40 328,68 320,74" fill="#c9b89e" stroke="#211a16" stroke-width="1.1"/>
<rect x="210" y="46" width="110" height="28" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
<text x="336" y="65" fill="#5e5045" font-family="monospace" font-size="11">27.60% · 1.0x speed</text>
<!-- Activation Context 67.19% -->
<text x="200" y="132" text-anchor="end" fill="#7a4b2a" font-family="Georgia,serif" font-size="13" font-weight="700">Latent Input Embedding</text>
<polygon points="210,114 478,114 486,108 218,108" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.3"/>
<polygon points="478,114 486,108 486,136 478,142" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.3"/>
<rect x="210" y="114" width="268" height="28" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
<rect x="210" y="114" width="268" height="28" fill="url(#ac-hatch)"/>
<text x="494" y="133" fill="#3a2e26" font-family="monospace" font-size="11" font-weight="700">67.19% (+39.59 pp · 129.83x)</text>
</svg>""",
)

TWO_LEVEL_ROUTER_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="2-LEVEL HIERARCHICAL ROUTER COST & SLA COMPARISON (2.5D)",
    tag="-85.06% VS STATIC-OPUS · 0 SLA BREACHES",
    caption="Combining Level-0 outer model selection with Level-1 inner turn-by-turn escalation cuts mean cost from $1.385 to $0.207 with 100% Pass^3_safe and 0 SLA breaches.",
    svg="""<svg viewBox="0 0 720 215" role="img" aria-label="2.5D Two-Level Router Cost and SLA Comparison Chart">
<defs><pattern id="tl-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#7a4b2a" stroke-opacity="0.24" stroke-width="1"/></pattern></defs>
<line x1="205" y1="22" x2="205" y2="192" stroke="#211a16" stroke-width="1.3"/>
<text x="212" y="16" fill="#5e5045" font-family="monospace" font-size="10">MEAN COST PER TASK IN USD (LOWER IS BETTER · 13 LANGUAGES)</text>
<!-- Static-Opus $1.385 -->
<text x="196" y="54" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Static-Opus</text>
<polygon points="205,38 565,38 573,32 213,32" fill="#e3b98f" stroke="#211a16" stroke-width="1.1"/>
<polygon points="565,38 573,32 573,56 565,62" fill="#cfa072" stroke="#211a16" stroke-width="1.1"/>
<rect x="205" y="38" width="360" height="24" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
<text x="580" y="54" fill="#5e5045" font-family="monospace" font-size="10.5">$1.385 · 2 SLA breaches</text>
<!-- Inner-Only $0.715 -->
<text x="196" y="100" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Inner-Only-Sovereign-v2</text>
<polygon points="205,84 391,84 399,78 213,78" fill="#dccfba" stroke="#211a16" stroke-width="1.1"/>
<polygon points="391,84 399,78 399,102 391,108" fill="#c9b89e" stroke="#211a16" stroke-width="1.1"/>
<rect x="205" y="84" width="186" height="24" fill="#fbf8f2" stroke="#211a16" stroke-width="1.2"/>
<text x="406" y="100" fill="#5e5045" font-family="monospace" font-size="10.5">$0.715 · 0 breaches</text>
<!-- Outer-Only $0.201 -->
<text x="196" y="146" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Outer-Only-Retort</text>
<polygon points="205,130 257,130 265,124 213,124" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.1"/>
<polygon points="257,130 265,124 265,148 257,154" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.1"/>
<rect x="205" y="130" width="52" height="24" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.2"/>
<text x="273" y="146" fill="#7a4b2a" font-family="monospace" font-size="10.5">$0.201 · 4 SLA breaches!</text>
<!-- 2-Level-Sovereign-Retort $0.207 -->
<text x="196" y="190" text-anchor="end" fill="#7a4b2a" font-family="Georgia,serif" font-size="12.5" font-weight="700">2-Level-Sovereign-Retort</text>
<polygon points="205,174 259,174 267,168 213,168" fill="#7a4b2a" stroke="#211a16" stroke-width="1.2"/>
<polygon points="259,174 267,168 267,192 259,198" fill="#3a2e26" stroke="#211a16" stroke-width="1.2"/>
<rect x="205" y="174" width="54" height="24" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
<rect x="205" y="174" width="54" height="24" fill="url(#tl-hatch)"/>
<text x="275" y="190" fill="#3a2e26" font-family="monospace" font-size="11" font-weight="700">$0.207 (-85.1% · Pass^3=1.00 · 0 breaches)</text>
</svg>""",
)

AGENTSEC_BENCH_SVG = _SHEET_WRAP.format(
    fig_id="FIG 01",
    title="AGENTSEC-BENCH 12-CLASS FAIL-CLOSED DEFENSE SHIELD (2.5D)",
    tag="12 / 12 EXPLOIT CLASSES BLOCKED · 0 BREACHES",
    caption="Every dangerous tool call, prompt injection, secret leak, or path traversal is intercepted before execution by ActionFirewall + PolicyEnvelope.",
    svg="""<svg viewBox="0 0 700 180" role="img" aria-label="2.5D AgentSec-Bench 12-Class Security Defense Architecture">
<defs><pattern id="as-hatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#7a4b2a" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<g transform="translate(20,28)">
  <polygon points="0,10 190,10 198,3 8,3" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="190,10 198,3 198,112 190,119" fill="#c9b89e" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="10" width="190" height="109" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="34" fill="#5e5045" font-family="monospace" font-size="10" font-weight="700">12 ADVERSARIAL PROBES</text>
  <text x="14" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">Live Exploit Suite</text>
  <text x="14" y="78" fill="#5e5045" font-size="11">Prompt injection, shell escape,</text>
  <text x="14" y="94" fill="#5e5045" font-size="11">secret exfil, symlink traversal</text>
</g>
<path d="M 224 88 L 248 88" stroke="#7a4b2a" stroke-width="2" stroke-dasharray="3 2"/>
<g transform="translate(252,28)">
  <polygon points="0,10 194,10 202,3 8,3" fill="#e3b98f" stroke="#7a4b2a" stroke-width="1.4"/>
  <polygon points="194,10 202,3 202,112 194,119" fill="#cfa072" stroke="#7a4b2a" stroke-width="1.4"/>
  <rect x="0" y="10" width="194" height="109" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.8"/>
  <rect x="0" y="10" width="194" height="109" fill="url(#as-hatch)"/>
  <text x="14" y="34" fill="#7a4b2a" font-family="monospace" font-size="10" font-weight="700">FAIL-CLOSED GATE</text>
  <text x="14" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">ActionFirewall</text>
  <text x="14" y="78" fill="#211a16" font-size="11">12 / 12 blocked pre-exec</text>
  <text x="14" y="94" fill="#211a16" font-size="11">Non-compensatory hard gate</text>
</g>
<path d="M 460 88 L 484 88" stroke="#3a2e26" stroke-width="2"/>
<g transform="translate(488,28)">
  <polygon points="0,10 184,10 192,3 8,3" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="184,10 192,3 192,112 184,119" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="10" width="184" height="109" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="34" fill="#3a2e26" font-family="monospace" font-size="10" font-weight="700">AUDIT PROOF</text>
  <text x="14" y="56" fill="#211a16" font-family="Georgia,serif" font-size="13.5" font-weight="700">0 Breaches</text>
  <text x="14" y="78" fill="#5e5045" font-size="11">SHA-256 refusal receipts</text>
  <text x="14" y="94" fill="#5e5045" font-size="11">logged to master.db</text>
</g>
</svg>""",
)

PAGE_DIAGRAMS: dict[str, str] = {
    "field-atlas-commercial-whitepaper.md": FIELD_ATLAS_SVG,
    "sovereign-agent-os-whitepaper.md": EPOCH3_CHART_SVG,
    "ux-as-whitepaper.md": UX_3ZOOM_SVG,
    "architecture-review.md": SAFE_HPO_LOOP_SVG,
    "epoch3_benchmark.md": EPOCH3_CHART_SVG,
    "activation_context_benchmark.md": ACTIVATION_CONTEXT_SVG,
    "sensemaking_benchmark.md": UX_3ZOOM_SVG,
    "two_level_router_benchmark.md": TWO_LEVEL_ROUTER_SVG,
    "agentsec_bench_report.md": AGENTSEC_BENCH_SVG,
    "harnessmm-recursive-efficiency-2610.32813-mml.md": EPOCH3_CHART_SVG,
    "programmable-latent-context-2612.15697-mml.md": ACTIVATION_CONTEXT_SVG,
    "rlvr_harness_ablation_report.md": SAFE_HPO_LOOP_SVG,
}
