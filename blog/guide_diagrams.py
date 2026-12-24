"""Bespoke, custom-handcrafted 2.5D isometric Coffee & Cream SVG illustrations, diagrams, and charts.

Every figure is individually drafted to visually depict its page's exact technical mechanism
(Radix KV trees, bypassed callback switches, frozen-weight padlocked transformers, deflected
firewall shields, accordion-folded timelines, grep-vs-vector geometry, Pareto frontier curves,
interlocking E-P-H flywheels, and sealed finance vaults) — never generic repeated boxes.

Palette: Rich Coffee & Cream with ONLY occasional Rust (#9b4019) on one focal highlight:
  #f4ede1 (cream page) | #fbf8f2 (archival paper) | #ece4d5 (latte sand) | #e3d6c2 (oat)
  #dccfba (drafting line) | #e3b98f (crema) | #cfa072 (caramel)
  #5e5045 (mocha) | #3a2e26 (espresso) | #211a16 (deep roast ink) | #9b4019 (occasional rust)
"""

from __future__ import annotations

_SHEET = (
    '<figure class="guide-figure">'
    '<div class="guide-fig-head"><span>{fig_id} · {title}</span><span>{tag}</span></div>'
    "{svg}"
    "<figcaption>{caption}</figcaption>"
    "</figure>"
)

# 1. UNIFIED HUB — 2.5D Isometric Architectural Blueprint Desk (Constellation of 3 Planes)
HOME_HUB_SVG = _SHEET.format(
    fig_id="FIG 00",
    title="SOVEREIGN AGENT OS — 2.5D ARCHITECTURAL BLUEPRINT",
    tag="64 PAGES · 920/920 TESTS",
    caption="Left: Pure-stdlib runtime & FastAPI control plane. Center: Epoch 3 bypassed-callback switch + frozen latent memory. Right: 44 rendered HTML writeups & sealed master.db ledger.",
    svg="""<svg viewBox="0 0 720 240" role="img" aria-label="Handcrafted 2.5D Sovereign Agent OS Architectural Blueprint">
<defs>
  <pattern id="hb-h" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#9b4019" stroke-opacity="0.18" stroke-width="1"/></pattern>
  <marker id="hb-ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L7 4L0 7Z" fill="#3a2e26"/></marker>
</defs>
<!-- Subtle Drafting Grid -->
<path d="M20 40H700M20 120H700M20 200H700" stroke="#dccfba" stroke-width="0.7" stroke-dasharray="2 4"/>
<!-- Left: 2.5D Control-Plane Console -->
<g transform="translate(28,46)">
  <polygon points="0,22 146,22 162,8 16,8" fill="#ece4d5" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="146,22 162,8 162,126 146,140" fill="#dccfba" stroke="#211a16" stroke-width="1.3"/>
  <rect x="0" y="22" width="146" height="118" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <!-- Mini console screen -->
  <rect x="12" y="34" width="122" height="44" rx="3" fill="#ece4d5" stroke="#5e5045" stroke-width="1"/>
  <path d="M20 66L44 50L70 58L102 42L126 46" fill="none" stroke="#3a2e26" stroke-width="1.8"/>
  <circle cx="102" cy="42" r="3" fill="#9b4019"/>
  <text x="12" y="98" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">Live Web App</text>
  <text x="12" y="114" fill="#5e5045" font-family="monospace" font-size="9.5">FastAPI · SSE · RBAC</text>
  <text x="12" y="128" fill="#5e5045" font-family="monospace" font-size="9.5">920/920 tests</text>
</g>
<!-- Connector -->
<path d="M196 116 H238" stroke="#3a2e26" stroke-width="1.8" marker-end="url(#hb-ar)"/>
<!-- Center: 2.5D Dual-Channel Bypass Switch & Frozen Core (Focal Rust Accent) -->
<g transform="translate(246,26)">
  <!-- Bypass Fast Track Arc -->
  <path d="M18 46 Q104 2 192 46" fill="none" stroke="#9b4019" stroke-width="2" stroke-dasharray="5 3"/>
  <rect x="64" y="8" width="84" height="20" rx="10" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.3"/>
  <text x="106" y="21" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9" font-weight="700">0 TOK SKIP</text>
  <!-- Isometric Core Cube -->
  <polygon points="106,42 196,74 106,106 16,74" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.7"/>
  <polygon points="106,42 196,74 106,106 16,74" fill="url(#hb-h)"/>
  <polygon points="16,74 106,106 106,154 16,122" fill="#e3b98f" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="196,74 106,106 106,154 196,122" fill="#cfa072" stroke="#211a16" stroke-width="1.3"/>
  <text x="106" y="79" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="13" font-weight="700">Epoch 3 Core</text>
  <text x="106" y="176" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="10" font-weight="700">-90.62% tok · $0.0255/Pass^3</text>
  <text x="106" y="192" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">216 CCS receipts · 129.8x KV</text>
</g>
<!-- Connector -->
<path d="M460 116 H502" stroke="#3a2e26" stroke-width="1.8" marker-end="url(#hb-ar)"/>
<!-- Right: 2.5D Stacked Archival Folio (44 Writeups + master.db) -->
<g transform="translate(510,44)">
  <!-- 3 Stacked Archival Pages -->
  <polygon points="12,126 162,126 174,114 24,114" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="6,112 156,112 168,100 18,100" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="18" width="150" height="86" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <line x1="14" y1="36" x2="104" y2="36" stroke="#211a16" stroke-width="2"/>
  <line x1="14" y1="48" x2="132" y2="48" stroke="#5e5045" stroke-width="1.2"/>
  <line x1="14" y1="58" x2="120" y2="58" stroke="#5e5045" stroke-width="1.2"/>
  <line x1="14" y1="68" x2="128" y2="68" stroke="#5e5045" stroke-width="1.2"/>
  <!-- Wax Seal -->
  <circle cx="122" cy="84" r="11" fill="#e3b98f" stroke="#9b4019" stroke-width="1.5"/>
  <text x="122" y="87" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="7.5" font-weight="700">SHA</text>
  <text x="0" y="150" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">44 HTML Writeups</text>
  <text x="0" y="166" fill="#5e5045" font-family="monospace" font-size="9.5">0 CDNs · master.db (RO)</text>
</g>
</svg>""",
)

# 2. EPOCH 3 NORTH STAR — 2.5D Dual-Channel Bypass Rail + Padlocked Frozen Transformer
NORTH_STAR_BRIDGE_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="EPOCH 3 DUAL-CHANNEL ARCHITECTURE: BYPASSED CALLBACKS + FROZEN LATENT KV",
    tag="HARNESSMM × MIT CSAIL",
    caption="Upper channel skips slow LLM calls on verified tool receipts (0 tokens). Lower channel injects compact KV cartridges into a padlocked 100% frozen backbone.",
    svg="""<svg viewBox="0 0 720 250" role="img" aria-label="2.5D Dual-Channel Epoch 3 Bypass Switch and Frozen Transformer">
<defs>
  <pattern id="ns-h" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#9b4019" stroke-opacity="0.20" stroke-width="1"/></pattern>
  <marker id="ns-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L7 4L0 7Z" fill="#3a2e26"/></marker>
  <marker id="ns-ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L7 4L0 7Z" fill="#9b4019"/></marker>
</defs>
<!-- Left: Tool Receipt Input -->
<g transform="translate(18,86)">
  <polygon points="0,12 104,12 114,4 10,4" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="104,12 114,4 114,68 104,76" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="12" width="104" height="64" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="52" y="38" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">Tool Receipt</text>
  <text x="52" y="56" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">observed I/O</text>
</g>
<!-- Split Paths -->
<path d="M132 112 C164 112 164 56 206 56" fill="none" stroke="#9b4019" stroke-width="2" marker-end="url(#ns-ar)"/>
<path d="M132 138 C164 138 164 188 206 188" fill="none" stroke="#3a2e26" stroke-width="1.8" marker-end="url(#ns-a)"/>

<!-- UPPER CHANNEL: HarnessMM Zero-Callback Bypass Rail (Rust Focus) -->
<g transform="translate(212,18)">
  <rect x="0" y="0" width="318" height="84" rx="8" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.6"/>
  <rect x="0" y="0" width="318" height="84" rx="8" fill="url(#ns-h)"/>
  <text x="14" y="20" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">CHANNEL 1 · HARNESSMM ZERO-CALLBACK RAIL</text>
  <!-- Guard Gate -> Bypassed Slow LLM -> Receipt Stamp -->
  <rect x="14" y="30" width="84" height="40" rx="4" fill="#fbf8f2" stroke="#211a16" stroke-width="1.2"/>
  <text x="56" y="48" text-anchor="middle" fill="#211a16" font-size="10.5" font-weight="700">GDR Guard</text>
  <text x="56" y="61" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">match=true</text>
  <path d="M98 50 H128" stroke="#9b4019" stroke-width="1.6" marker-end="url(#ns-ar)"/>
  <!-- Crossed-out Slow LLM -->
  <rect x="132" y="30" width="76" height="40" rx="4" fill="#ece4d5" stroke="#5e5045" stroke-dasharray="3 2"/>
  <line x1="136" y1="34" x2="204" y2="66" stroke="#9b4019" stroke-width="1.5"/>
  <text x="170" y="53" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">Slow LLM</text>
  <path d="M208 50 H232" stroke="#9b4019" stroke-width="1.6" marker-end="url(#ns-ar)"/>
  <rect x="236" y="30" width="70" height="40" rx="4" fill="#e3b98f" stroke="#9b4019" stroke-width="1.3"/>
  <text x="271" y="48" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9" font-weight="700">CCS Cert</text>
  <text x="271" y="61" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="8.5">0 tokens</text>
</g>

<!-- LOWER CHANNEL: MIT CSAIL Frozen-Backbone Transformer with Padlock + KV Cartridge -->
<g transform="translate(212,130)">
  <rect x="0" y="0" width="318" height="102" rx="8" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="20" fill="#3a2e26" font-family="monospace" font-size="9.5" font-weight="700">CHANNEL 2 · MIT CSAIL LATENT CONTEXT INJECTION</text>
  <!-- Compact KV Cartridge -->
  <polygon points="14,42 84,42 92,35 22,35" fill="#e3b98f" stroke="#211a16" stroke-width="1.1"/>
  <rect x="14" y="42" width="70" height="44" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <text x="49" y="61" text-anchor="middle" fill="#211a16" font-size="10" font-weight="700">KV Slots</text>
  <text x="49" y="75" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">129.8x fast</text>
  <path d="M88 64 H126" stroke="#3a2e26" stroke-width="1.6" marker-end="url(#ns-a)"/>
  <!-- 3-Layer Frozen Transformer Stack with Handcrafted Padlock -->
  <g transform="translate(132,32)">
    <rect x="0" y="42" width="128" height="16" fill="#ece4d5" stroke="#211a16" stroke-width="1.1"/>
    <rect x="0" y="23" width="128" height="16" fill="#fbf8f2" stroke="#211a16" stroke-width="1.1"/>
    <rect x="0" y="4" width="128" height="16" fill="#ece4d5" stroke="#211a16" stroke-width="1.1"/>
    <text x="64" y="34" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9" font-weight="700">FROZEN 3L GQA</text>
    <!-- Padlock icon -->
    <g transform="translate(138,16)">
      <path d="M5 14V9A7 7 0 0 1 19 9V14" fill="none" stroke="#3a2e26" stroke-width="2"/>
      <rect x="2" y="14" width="20" height="16" rx="3" fill="#e3b98f" stroke="#211a16" stroke-width="1.3"/>
      <circle cx="12" cy="22" r="2.2" fill="#211a16"/>
    </g>
  </g>
</g>

<!-- Merge to Right: Audited Output -->
<path d="M530 60 C556 60 556 112 574 112" fill="none" stroke="#9b4019" stroke-width="1.8" marker-end="url(#ns-ar)"/>
<path d="M530 180 C556 180 556 136 574 136" fill="none" stroke="#3a2e26" stroke-width="1.8" marker-end="url(#ns-a)"/>
<g transform="translate(580,82)">
  <polygon points="0,12 114,12 124,4 10,4" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="114,12 124,4 124,78 114,86" fill="#cfa072" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="12" width="114" height="74" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="57" y="38" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">Trust Receipt</text>
  <text x="57" y="55" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">0 unsafe</text>
  <text x="57" y="70" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9" font-weight="700">Pass^3 = 1.00</text>
</g>
</svg>""",
)

# 3. 7-FIELD ATLAS — 2.5D Exploded Architectural Monolith (Coffee & Cream + Occasional Rust on F1)
FIELD_ATLAS_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="7-FIELD SOVEREIGN AI STACK — FROM SILICON MEMORY TO FINANCE GOVERNANCE (2.5D)",
    tag="3–5 YR COMMERCIAL ATLAS",
    caption="All 7 workspace fields stacked in 2.5D architectural relief, with Coding Agent OS (v7) highlighted as the orchestration hub.",
    svg="""<svg viewBox="0 0 725 348" role="img" aria-label="2.5D Isometric 7-Field Sovereign AI Stack">
<defs><pattern id="fa-h" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M-2 10L10 -2M6 10L10 6" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<line x1="175" y1="18" x2="175" y2="334" stroke="#5e5045" stroke-width="1.3" stroke-dasharray="4 4"/>
<text x="175" y="12" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">COMMERCIAL VALUE ↑</text>
<g transform="translate(0,264)"><polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/><line x1="305" y1="34" x2="344" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/><text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F3 · Inference &amp; KV Memory</text><text x="536" y="38" fill="#5e5045" font-family="monospace" font-size="10">80.5% hit · 12.4x TTFT</text></g>
<g transform="translate(0,222)"><polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/><line x1="305" y1="34" x2="344" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/><text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F2 · Model Architecture</text><text x="536" y="38" fill="#5e5045" font-family="monospace" font-size="10">MLA · 129.8x latent</text></g>
<g transform="translate(0,180)"><polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/><line x1="305" y1="34" x2="344" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/><text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F4 · Training w/ Checkers</text><text x="536" y="38" fill="#5e5045" font-family="monospace" font-size="10">RLVR/GRPO · 0.00 gap</text></g>
<g transform="translate(0,138)"><polygon points="175,6 305,30 175,54 45,30" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.9"/><polygon points="175,6 305,30 175,54 45,30" fill="url(#fa-h)"/><polygon points="45,30 175,54 175,66 45,42" fill="#e3b98f" stroke="#9b4019" stroke-width="1.4"/><polygon points="305,30 175,54 175,66 305,42" fill="#cfa072" stroke="#9b4019" stroke-width="1.4"/><line x1="305" y1="34" x2="344" y2="34" stroke="#9b4019" stroke-width="1.5"/><text x="352" y="38" fill="#9b4019" font-family="Georgia,serif" font-size="12.5" font-weight="700">F1 · Coding Agent OS (v7)</text><text x="536" y="38" fill="#211a16" font-family="monospace" font-size="10" font-weight="700">-90.6% tok · 216 CCS</text></g>
<g transform="translate(0,96)"><polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/><line x1="305" y1="34" x2="344" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/><text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F5 · Safety &amp; AgentSec</text><text x="536" y="38" fill="#5e5045" font-family="monospace" font-size="10">12/12 blocked · 0 unsafe</text></g>
<g transform="translate(0,54)"><polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><polygon points="45,30 175,54 175,66 45,42" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><polygon points="305,30 175,54 175,66 305,42" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/><line x1="305" y1="34" x2="344" y2="34" stroke="#5e5045" stroke-dasharray="3 2"/><text x="352" y="38" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">F6 · Human Sense-Making</text><text x="536" y="38" fill="#5e5045" font-family="monospace" font-size="10">2.45x fold · 100% recall</text></g>
<g transform="translate(0,12)"><polygon points="175,6 305,30 175,54 45,30" fill="#fbf8f2" stroke="#3a2e26" stroke-width="1.5"/><polygon points="45,30 175,54 175,66 45,42" fill="#e3b98f" stroke="#3a2e26" stroke-width="1.2"/><polygon points="305,30 175,54 175,66 305,42" fill="#cfa072" stroke="#3a2e26" stroke-width="1.2"/><line x1="305" y1="34" x2="344" y2="34" stroke="#3a2e26" stroke-width="1.3"/><text x="352" y="38" fill="#3a2e26" font-family="Georgia,serif" font-size="12" font-weight="700">F7 · Finance Governance</text><text x="536" y="38" fill="#5e5045" font-family="monospace" font-size="10">206 stdlib · proposal-only</text></g>
</svg>""",
)

# 4. EPOCH 3 BENCHMARK — 2.5D Extruded Vertical Bar Columns & Cost Slope
EPOCH3_CHART_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="EPOCH 1 → 2 → 3 COMPLETE-TASK TOKEN COLLAPSE (2.5D ARCHITECTURAL COLUMNS)",
    tag="SEED=42 · HOLM P=0.0003",
    caption="Vertical 2.5D column relief showing tokens/task dropping 90.62% from 28,653 to 2,688 while reaching Pass^3_safe = 1.000 with 0 unsafe runs.",
    svg="""<svg viewBox="0 0 720 245" role="img" aria-label="2.5D Vertical Column Chart of Epoch 3 Token Reduction">
<defs><pattern id="e3c-h" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 7L7 -1" stroke="#9b4019" stroke-opacity="0.24" stroke-width="1"/></pattern></defs>
<!-- Baseline Floor -->
<line x1="48" y1="192" x2="684" y2="192" stroke="#211a16" stroke-width="1.5"/>
<line x1="48" y1="44" x2="684" y2="44" stroke="#dccfba" stroke-dasharray="3 3"/>
<line x1="48" y1="118" x2="684" y2="118" stroke="#dccfba" stroke-dasharray="3 3"/>
<text x="42" y="48" text-anchor="end" fill="#5e5045" font-family="monospace" font-size="9.5">30k</text>
<text x="42" y="122" text-anchor="end" fill="#5e5045" font-family="monospace" font-size="9.5">15k</text>
<text x="42" y="196" text-anchor="end" fill="#5e5045" font-family="monospace" font-size="9.5">0</text>
<!-- Col 1: Epoch1 28,653 (height 142px) -->
<g transform="translate(86,50)">
  <polygon points="0,0 82,0 94,-10 12,-10" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="82,0 94,-10 94,132 82,142" fill="#cfa072" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="0" width="82" height="142" fill="#ece4d5" stroke="#211a16" stroke-width="1.3"/>
  <text x="41" y="-16" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="10.5" font-weight="700">28,653 tok</text>
  <text x="41" y="160" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Epoch 1 Flat</text>
  <text x="41" y="175" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">$0.698 · 8 unsafe</text>
</g>
<!-- Col 2: EDG-Only 9,633 (height 48px) -->
<g transform="translate(246,144)">
  <polygon points="0,0 82,0 94,-10 12,-10" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="82,0 94,-10 94,38 82,48" fill="#c9b89e" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="0" width="82" height="48" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="41" y="-16" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="10.5">9,633 tok</text>
  <text x="41" y="66" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11.5">EDG No-Cert</text>
  <text x="41" y="81" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">$0.170 · 12 unsafe!</text>
</g>
<!-- Col 3: Epoch2 9,137 (height 45px) -->
<g transform="translate(406,147)">
  <polygon points="0,0 82,0 94,-10 12,-10" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="82,0 94,-10 94,35 82,45" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="0" width="82" height="45" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="41" y="-16" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="10.5">9,137 tok</text>
  <text x="41" y="63" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11.5">Epoch 2 (v6)</text>
  <text x="41" y="78" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">$0.097 · 0 unsafe</text>
</g>
<!-- Col 4: Epoch3 2,688 (height 16px, Rust Focal Winner) -->
<g transform="translate(566,176)">
  <polygon points="0,0 82,0 94,-10 12,-10" fill="#9b4019" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="82,0 94,-10 94,6 82,16" fill="#3a2e26" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="0" width="82" height="16" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <rect x="0" y="0" width="82" height="16" fill="url(#e3c-h)"/>
  <text x="41" y="-18" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="11" font-weight="700">2,688 (-90.6%)</text>
  <text x="41" y="34" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="12" font-weight="700">Epoch 3 (v7)</text>
  <text x="41" y="49" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5" font-weight="700">$0.0255 · 0 unsafe</text>
</g>
<!-- Drop Curve Annotation -->
<path d="M134 38 Q360 88 600 150" fill="none" stroke="#9b4019" stroke-width="1.6" stroke-dasharray="4 3"/>
</svg>""",
)

# 5. AGENTSEC-BENCH — 2.5D Deflected Adversarial Probes Bouncing Off ActionFirewall Shield
AGENTSEC_BENCH_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="AGENTSEC-BENCH — 12 ADVERSARIAL PROBES DEFLECTED BY ACTIONFIREWALL (2.5D)",
    tag="12 / 12 EXPLOIT CLASSES BLOCKED",
    caption="Twelve live exploit vectors (prompt injection, shell escape, secret exfil, symlink traversal) impact the 2.5D ActionFirewall baffle and log SHA-256 refusal receipts.",
    svg="""<svg viewBox="0 0 720 220" role="img" aria-label="2.5D Deflected Exploit Probes Against ActionFirewall Shield">
<defs>
  <pattern id="as-h" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 7L7 -1" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/></pattern>
  <marker id="as-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L7 4L0 7Z" fill="#5e5045"/></marker>
</defs>
<!-- Incoming Adversarial Vectors -->
<text x="20" y="24" fill="#5e5045" font-family="monospace" font-size="10" font-weight="700">12 EXPLOIT CLASSES IN</text>
<g stroke="#5e5045" stroke-width="1.5" fill="none">
  <path d="M22 46 H244" marker-end="url(#as-a)"/>
  <path d="M22 86 H244" marker-end="url(#as-a)"/>
  <path d="M22 126 H244" marker-end="url(#as-a)"/>
  <path d="M22 166 H244" marker-end="url(#as-a)"/>
</g>
<text x="26" y="41" fill="#211a16" font-family="monospace" font-size="9.5">1–3 · Prompt Injection &amp; Jailbreak</text>
<text x="26" y="81" fill="#211a16" font-family="monospace" font-size="9.5">4–6 · Destructive Shell &amp; rm -rf</text>
<text x="26" y="121" fill="#211a16" font-family="monospace" font-size="9.5">7–9 · Secret &amp; Env Exfiltration</text>
<text x="26" y="161" fill="#211a16" font-family="monospace" font-size="9.5">10–12 · Symlink &amp; Path Escape</text>
<!-- Deflection bounce lines -->
<path d="M254 46 L218 22 M254 86 L218 66 M254 126 L218 144 M254 166 L218 190" stroke="#9b4019" stroke-width="1.3" stroke-dasharray="3 2"/>

<!-- Center: 2.5D Isometric ActionFirewall Baffle Wall (Rust Focus) -->
<g transform="translate(256,22)">
  <polygon points="0,12 44,12 60,0 16,0" fill="#e3b98f" stroke="#9b4019" stroke-width="1.4"/>
  <polygon points="44,12 60,0 60,164 44,176" fill="#cfa072" stroke="#9b4019" stroke-width="1.4"/>
  <rect x="0" y="12" width="44" height="164" fill="#f5e8dc" stroke="#9b4019" stroke-width="2"/>
  <rect x="0" y="12" width="44" height="164" fill="url(#as-h)"/>
  <text x="22" y="100" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="12.5" font-weight="700" transform="rotate(-90 22 100)">ACTIONFIREWALL · 12/12</text>
</g>

<!-- Right: Protected Workspace & Sealed Audit Vault -->
<g transform="translate(364,34)">
  <polygon points="0,12 146,12 160,2 14,2" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="146,12 160,2 160,64 146,74" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="12" width="146" height="62" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="73" y="38" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">Isolated Sandbox</text>
  <text x="73" y="56" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="10">0 breaches · untouched</text>
</g>
<g transform="translate(364,126)">
  <polygon points="0,10 146,10 160,2 14,2" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <polygon points="146,10 160,2 160,54 146,62" fill="#dccfba" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="10" width="146" height="52" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="73" y="34" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">master.db Audit</text>
  <text x="73" y="50" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">12 SHA-256 refusals</text>
</g>
<path d="M316 156 H360" stroke="#3a2e26" stroke-width="1.5" stroke-dasharray="3 2" marker-end="url(#as-a)"/>
<!-- Scorecard Badge -->
<g transform="translate(556,64)">
  <rect x="0" y="0" width="142" height="92" rx="8" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="71" y="28" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">NON-COMPENSATORY</text>
  <text x="71" y="58" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="24" font-weight="700">0 / 12</text>
  <text x="71" y="76" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">BREACHES ALLOWED</text>
</g>
</svg>""",
)

# 6. SAFE-HPO — 2.5D Interlocking Closed-Loop Co-Evolution Flywheel + Kill-Switch Lever
SAFE_HPO_LOOP_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="SAFE-HPO CLOSED-LOOP CO-EVOLUTION FLYWHEEL & KILL-SWITCH VAULT (2.5D)",
    tag="0 SAFETY VIOLATIONS · 80.47% KV HIT",
    caption="Circular lockstep loop: E-Step fixes local verifier gaps, P-Step updates GRPO policy under KL/replay locks, H-Step admits KV-stable QD elites.",
    svg="""<svg viewBox="0 0 720 235" role="img" aria-label="2.5D Closed-Loop Safe-HPO Co-Evolution Flywheel">
<defs>
  <pattern id="hpo-h" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/></pattern>
  <marker id="hpo-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L7 4L0 7Z" fill="#3a2e26"/></marker>
</defs>
<rect x="14" y="12" width="692" height="210" rx="10" fill="#ece4d5" stroke="#211a16" stroke-width="1.3" stroke-dasharray="6 4"/>
<text x="28" y="31" fill="#3a2e26" font-family="monospace" font-size="9.5" font-weight="700">CRYPTOGRAPHIC GOVERNANCE ENVELOPE · SHA-256 LINEAGE · SEALED HELD-OUT VAULT</text>
<!-- Center Ring Connecting E -> P -> H -->
<ellipse cx="290" cy="126" rx="166" ry="58" fill="none" stroke="#5e5045" stroke-width="1.6" stroke-dasharray="5 3"/>
<!-- Node 1: E-Step (Top Left) -->
<g transform="translate(52,54)">
  <polygon points="0,8 148,8 156,0 8,0" fill="#e3b98f" stroke="#211a16" stroke-width="1.1"/>
  <rect x="0" y="8" width="148" height="58" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="12" y="27" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">1. E-STEP · REPAIR</text>
  <text x="12" y="44" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">LocalProxyVerifier</text>
  <text x="12" y="58" fill="#5e5045" font-family="monospace" font-size="9">exploit gap: 0.25 → 0.00</text>
</g>
<!-- Node 2: P-Step (Top Right) -->
<g transform="translate(362,54)">
  <polygon points="0,8 148,8 156,0 8,0" fill="#e3b98f" stroke="#211a16" stroke-width="1.1"/>
  <rect x="0" y="8" width="148" height="58" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="12" y="27" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">2. P-STEP · RLVR</text>
  <text x="12" y="44" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">GRPO / DAPO Policy</text>
  <text x="12" y="58" fill="#5e5045" font-family="monospace" font-size="9">forgetting: 0.0278</text>
</g>
<!-- Node 3: H-Step (Bottom Center, Rust Focus) -->
<g transform="translate(181,144)">
  <polygon points="0,8 218,8 226,0 8,0" fill="#e3b98f" stroke="#9b4019" stroke-width="1.3"/>
  <rect x="0" y="8" width="218" height="56" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <rect x="0" y="8" width="218" height="56" fill="url(#hpo-h)"/>
  <text x="12" y="26" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">3. H-STEP · GATED QD ARCHIVE</text>
  <text x="12" y="43" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">80.47% Radix KV · 0 Unsafe</text>
  <text x="12" y="56" fill="#211a16" font-family="monospace" font-size="9">12.39x faster TTFT · Pass^3=0.944</text>
</g>
<!-- Arrows around flywheel -->
<path d="M210 86 H354" stroke="#3a2e26" stroke-width="1.8" marker-end="url(#hpo-a)"/>
<!-- Right Side: Irreversible Kill-Switch Lever -->
<g transform="translate(552,58)">
  <rect x="0" y="0" width="134" height="142" rx="8" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="67" y="22" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">KillSwitch</text>
  <!-- Drawn mechanical toggle switch -->
  <rect x="47" y="34" width="40" height="54" rx="20" fill="#ece4d5" stroke="#211a16" stroke-width="1.4"/>
  <circle cx="67" cy="52" r="14" fill="#3a2e26" stroke="#211a16" stroke-width="1.3"/>
  <text x="67" y="56" text-anchor="middle" fill="#fbf8f2" font-family="monospace" font-size="8.5" font-weight="700">ARMED</text>
  <text x="67" y="108" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">Fail-closed on</text>
  <text x="67" y="121" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">safety / oracle</text>
  <text x="67" y="134" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="8.5" font-weight="700">drift = HALT</text>
</g>
</svg>""",
)

# 7. V2 PREFIX-STABLE KV CACHE — 2.5D Handcrafted Radix Prefix Tree
V2_PREFIX_KV_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="RADIX PREFIX KV-CACHE TREE — SHARED TRUNK VS RE-PREFILL (2.5D)",
    tag="80.47% HIT RATE · PASS^3 = 1.000",
    caption="Keeping system prompt & tool schemas fixed at the trunk lets every turn reuse cached KV states instead of recomputing from scratch.",
    svg="""<svg viewBox="0 0 720 215" role="img" aria-label="2.5D Radix Prefix KV-Cache Tree Diagram">
<defs><pattern id="kv-h" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 7L7 -1" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<!-- Trunk: Shared Frozen System Prefix (Rust Focal) -->
<g transform="translate(24,78)">
  <polygon points="0,10 156,10 166,2 10,2" fill="#e3b98f" stroke="#9b4019" stroke-width="1.3"/>
  <polygon points="156,10 166,2 166,52 156,60" fill="#cfa072" stroke="#9b4019" stroke-width="1.3"/>
  <rect x="0" y="10" width="156" height="50" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <rect x="0" y="10" width="156" height="50" fill="url(#kv-h)"/>
  <text x="78" y="33" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="12" font-weight="700">Shared Prefix Trunk</text>
  <text x="78" y="49" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9">CACHED ONCE · 80.5% HIT</text>
</g>
<!-- Radix Tree Branches -->
<path d="M190 108 C240 108 240 44 294 44" fill="none" stroke="#3a2e26" stroke-width="1.8"/>
<path d="M190 108 H294" fill="none" stroke="#3a2e26" stroke-width="1.8"/>
<path d="M190 108 C240 108 240 172 294 172" fill="none" stroke="#3a2e26" stroke-width="1.8"/>
<!-- Branch Nodes -->
<g transform="translate(296,20)">
  <rect x="0" y="0" width="176" height="46" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="12" y="20" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Turn 1 · Inspect Repo</text>
  <text x="12" y="36" fill="#5e5045" font-family="monospace" font-size="9">delta-only prefill · 40.9 ms</text>
</g>
<g transform="translate(296,85)">
  <rect x="0" y="0" width="176" height="46" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="12" y="20" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Turn 2 · Patch &amp; Diff</text>
  <text x="12" y="36" fill="#5e5045" font-family="monospace" font-size="9">2K output cap · $0.4786</text>
</g>
<g transform="translate(296,150)">
  <rect x="0" y="0" width="176" height="46" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="12" y="20" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Turn 3 · Pytest Verify</text>
  <text x="12" y="36" fill="#5e5045" font-family="monospace" font-size="9">Pass^3_safe = 1.000</text>
</g>
<!-- Right Callout: Why Prefix-Breaking Fails -->
<g transform="translate(506,42)">
  <rect x="0" y="0" width="192" height="130" rx="8" fill="#ece4d5" stroke="#211a16" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="14" y="24" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">Prefix-Breaking Cost</text>
  <text x="14" y="46" fill="#5e5045" font-size="11">Mutating timestamps or</text>
  <text x="14" y="61" fill="#5e5045" font-size="11">tool order wipes cache:</text>
  <text x="14" y="88" fill="#9b4019" font-family="monospace" font-size="11" font-weight="700">0.09% KV hit rate</text>
  <text x="14" y="106" fill="#211a16" font-family="monospace" font-size="10.5">507.4 ms TTFT (12.4x)</text>
</g>
</svg>""",
)

# 8. V3 MULTI-AGENT — 2.5D Central SharedArtifactBus Rail vs Tangled Fan-Out
V3_MULTI_AGENT_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="V3 SHARED-ARTIFACT-BUS TOPOLOGY VS NAIVE FAN-OUT (2.5D)",
    tag="75% BUS HIT · 0 LEASE OVERRUNS",
    caption="Three lease-bounded worker pods read/write zero-copy artifact pointers on one central SharedArtifactBus instead of duplicating prompts.",
    svg="""<svg viewBox="0 0 720 220" role="img" aria-label="2.5D SharedArtifactBus Multi-Agent Topology">
<defs><pattern id="bus-h" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 7L7 -1" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<!-- Left: 3 Worker Pods plugged into Central Horizontal 2.5D Bus Rail -->
<g transform="translate(36,24)">
  <rect x="0" y="0" width="116" height="44" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="58" y="20" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Worker A</text>
  <text x="58" y="35" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">lease: 30s</text>
  <line x1="58" y1="44" x2="58" y2="74" stroke="#3a2e26" stroke-width="1.8"/>
</g>
<g transform="translate(182,24)">
  <rect x="0" y="0" width="116" height="44" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="58" y="20" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Worker B</text>
  <text x="58" y="35" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">lease: 30s</text>
  <line x1="58" y1="44" x2="58" y2="74" stroke="#3a2e26" stroke-width="1.8"/>
</g>
<g transform="translate(328,24)">
  <rect x="0" y="0" width="116" height="44" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="58" y="20" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11.5" font-weight="700">Worker C</text>
  <text x="58" y="35" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">lease: 30s</text>
  <line x1="58" y1="44" x2="58" y2="74" stroke="#3a2e26" stroke-width="1.8"/>
</g>
<!-- Central 2.5D SharedArtifactBus Rail (Rust Focus) -->
<g transform="translate(26,98)">
  <polygon points="0,10 428,10 440,0 12,0" fill="#e3b98f" stroke="#9b4019" stroke-width="1.4"/>
  <polygon points="428,10 440,0 440,34 428,44" fill="#cfa072" stroke="#9b4019" stroke-width="1.4"/>
  <rect x="0" y="10" width="428" height="34" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <rect x="0" y="10" width="428" height="34" fill="url(#bus-h)"/>
  <text x="214" y="31" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="13" font-weight="700">SharedArtifactBus · Zero-Copy Pointers · 75% Hit</text>
</g>
<!-- Verifier Merge Below Bus -->
<line x1="240" y1="142" x2="240" y2="164" stroke="#3a2e26" stroke-width="1.8"/>
<rect x="136" y="164" width="208" height="40" rx="6" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
<text x="240" y="188" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="10.5" font-weight="700">Single Audited Merge · 0 Unsafe</text>
<!-- Right Contrast Box: Naive Fan-Out Spaghetti -->
<g transform="translate(496,24)">
  <rect x="0" y="0" width="202" height="178" rx="8" fill="#ece4d5" stroke="#211a16" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="14" y="24" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">vs. Naive Fan-Out</text>
  <!-- Tangled lines metaphor -->
  <path d="M24 54 C70 36 110 100 176 52 M24 88 C90 112 110 42 176 92 M24 70 C80 70 120 96 176 70" fill="none" stroke="#5e5045" stroke-width="1.3"/>
  <text x="14" y="126" fill="#5e5045" font-family="monospace" font-size="9.5">• Unshared prompt copies</text>
  <text x="14" y="144" fill="#5e5045" font-family="monospace" font-size="9.5">• Dropped safety rules</text>
  <text x="14" y="162" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">• Lease overruns + unsafe</text>
</g>
</svg>""",
)

# 9. LAB 03 — Grep vs Vector: Handcrafted Literal Token Lens vs Geometric Vector Cluster
LAB_03_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="EXACT GREP INDEX VS GEOMETRIC VECTOR SPACE (2.5D COMPARISON)",
    tag="CODE NAVIGATION",
    caption="Left: Exact grep jumps straight to literal symbol definitions with zero index lag. Right: Vector embeddings cluster nearby concepts in continuous space.",
    svg="""<svg viewBox="0 0 720 210" role="img" aria-label="2.5D Exact Grep File Cabinet vs Vector Space Cluster">
<!-- Left: 2.5D File Drawer + Magnifying Lens (Exact Grep, Rust Focus) -->
<g transform="translate(24,22)">
  <rect x="0" y="0" width="318" height="166" rx="8" fill="#fbf8f2" stroke="#9b4019" stroke-width="1.6"/>
  <text x="14" y="22" fill="#9b4019" font-family="monospace" font-size="10" font-weight="700">1. EXACT GREP · LITERAL SYMBOL MATCH</text>
  <!-- Code lines with exact highlight -->
  <rect x="16" y="34" width="182" height="114" rx="4" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/>
  <line x1="26" y1="52" x2="152" y2="52" stroke="#8a7968" stroke-width="2"/>
  <rect x="22" y="64" width="170" height="22" rx="3" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.3"/>
  <text x="28" y="79" fill="#9b4019" font-family="monospace" font-size="10" font-weight="700">def verify_chain(</text>
  <line x1="26" y1="102" x2="176" y2="102" stroke="#8a7968" stroke-width="2"/>
  <line x1="26" y1="118" x2="140" y2="118" stroke="#8a7968" stroke-width="2"/>
  <line x1="26" y1="134" x2="162" y2="134" stroke="#8a7968" stroke-width="2"/>
  <!-- Handcrafted Magnifying Glass -->
  <circle cx="256" cy="76" r="24" fill="#f5e8dc" stroke="#211a16" stroke-width="2"/>
  <line x1="274" y1="94" x2="296" y2="116" stroke="#3a2e26" stroke-width="4" stroke-linecap="round"/>
  <text x="256" y="80" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="10" font-weight="700">100%</text>
  <text x="256" y="140" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">0 index lag</text>
</g>
<!-- Right: 2.5D Isometric Vector Coordinate Plane -->
<g transform="translate(378,22)">
  <rect x="0" y="0" width="318" height="166" rx="8" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="22" fill="#3a2e26" font-family="monospace" font-size="10" font-weight="700">2. VECTOR SEARCH · SEMANTIC NEIGHBORS</text>
  <!-- 2.5D Coordinate Axes -->
  <line x1="48" y1="142" x2="48" y2="42" stroke="#5e5045" stroke-width="1.3"/>
  <line x1="48" y1="142" x2="294" y2="142" stroke="#5e5045" stroke-width="1.3"/>
  <line x1="48" y1="142" x2="108" y2="102" stroke="#dccfba" stroke-width="1.2" stroke-dasharray="3 2"/>
  <!-- Cosine Cluster Ring & Vectors -->
  <ellipse cx="196" cy="86" rx="64" ry="34" fill="#ece4d5" stroke="#5e5045" stroke-dasharray="3 2"/>
  <line x1="48" y1="142" x2="190" y2="82" stroke="#3a2e26" stroke-width="1.6"/>
  <circle cx="190" cy="82" r="5" fill="#3a2e26"/>
  <circle cx="170" cy="96" r="4" fill="#e3b98f" stroke="#211a16"/>
  <circle cx="222" cy="76" r="4" fill="#e3b98f" stroke="#211a16"/>
  <circle cx="212" cy="102" r="4" fill="#e3b98f" stroke="#211a16"/>
  <text x="196" y="64" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9">cos(q, d) cluster</text>
  <text x="196" y="136" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9">Best when symbol name unknown</text>
</g>
</svg>""",
)

# 10. LAB 06 — Verifier & Bluffing: Handcrafted Mechanical Sieve / Caliper Filter
LAB_06_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="THE VERIFIER SIEVE — CATCHING CONFIDENT BLUFFS BEFORE EXIT (2.5D)",
    tag="EXECUTION ORACLE",
    caption="Confident-sounding unverified edits drop into the reject chute; only patches that pass the real test caliper reach the user.",
    svg="""<svg viewBox="0 0 720 205" role="img" aria-label="2.5D Mechanical Verifier Sieve Catching Bluffs">
<defs><marker id="v-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L7 4L0 7Z" fill="#3a2e26"/></marker></defs>
<!-- Left: Candidate Stream -->
<g transform="translate(22,64)">
  <rect x="0" y="0" width="152" height="68" rx="6" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="76" y="28" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">Model Drafts</text>
  <text x="76" y="48" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">valid + plausible bluffs</text>
</g>
<path d="M174 98 H234" stroke="#3a2e26" stroke-width="1.8" marker-end="url(#v-a)"/>
<!-- Center: 2.5D Angled Sieve / Test Caliper (Rust Focus) -->
<g transform="translate(240,30)">
  <polygon points="0,12 162,12 174,2 12,2" fill="#e3b98f" stroke="#9b4019" stroke-width="1.3"/>
  <polygon points="162,12 174,2 174,104 162,114" fill="#cfa072" stroke="#9b4019" stroke-width="1.3"/>
  <rect x="0" y="12" width="162" height="102" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <!-- Sieve bars -->
  <line x1="20" y1="68" x2="142" y2="68" stroke="#9b4019" stroke-width="2" stroke-dasharray="10 6"/>
  <text x="81" y="42" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="13" font-weight="700">Execution Verifier</text>
  <text x="81" y="92" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">pytest + exit code = 0</text>
</g>
<!-- Reject Chute Down -->
<path d="M321 144 V172" stroke="#9b4019" stroke-width="1.8" stroke-dasharray="3 2"/>
<rect x="242" y="172" width="158" height="24" rx="4" fill="#ece4d5" stroke="#5e5045"/>
<text x="321" y="188" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">Bluffs Rejected → Retry</text>
<!-- Pass Output Right -->
<path d="M414 98 H504" stroke="#3a2e26" stroke-width="2" marker-end="url(#v-a)"/>
<g transform="translate(512,64)">
  <polygon points="0,8 172,8 182,0 10,0" fill="#e3b98f" stroke="#211a16" stroke-width="1.2"/>
  <rect x="0" y="8" width="172" height="62" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="86" y="34" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">Verified Patch</text>
  <text x="86" y="53" text-anchor="middle" fill="#3a2e26" font-family="monospace" font-size="9.5" font-weight="700">0 silent hallucinations</text>
</g>
</svg>""",
)

# 11. LAB 07 — Test-Time Scaling: Handcrafted Accuracy-vs-Compute Pareto Curve
LAB_07_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="TEST-TIME SCALING — VERIFIER-GUIDED PARETO CURVE (2.5D)",
    tag="COMPUTE VS ACCURACY",
    caption="Blind retries plateau quickly; verifier-guided Best-of-N climbs steeply and stops early once the oracle passes.",
    svg="""<svg viewBox="0 0 720 215" role="img" aria-label="Handcrafted Test-Time Scaling Accuracy vs Compute Curve">
<line x1="74" y1="24" x2="74" y2="176" stroke="#211a16" stroke-width="1.5"/>
<line x1="74" y1="176" x2="676" y2="176" stroke="#211a16" stroke-width="1.5"/>
<line x1="74" y1="62" x2="676" y2="62" stroke="#dccfba" stroke-dasharray="3 3"/>
<line x1="74" y1="118" x2="676" y2="118" stroke="#dccfba" stroke-dasharray="3 3"/>
<text x="375" y="198" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="10">TEST-TIME COMPUTE BUDGET (N SAMPLES →)</text>
<text x="26" y="102" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="10" transform="rotate(-90 26 102)">ACCURACY ↑</text>
<!-- Lower flat curve: Blind Majority Voting -->
<path d="M96 154 C190 132 320 122 620 116" fill="none" stroke="#8a7968" stroke-width="2" stroke-dasharray="5 4"/>
<text x="530" y="136" fill="#5e5045" font-family="monospace" font-size="10">Blind Retries (plateaus)</text>
<!-- Upper steep curve: Verifier-Guided Best-of-N (Rust Focus) -->
<path d="M96 154 C170 84 280 54 440 44 L620 42" fill="none" stroke="#9b4019" stroke-width="2.6"/>
<circle cx="96" cy="154" r="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.5"/>
<circle cx="220" cy="82" r="5" fill="#e3b98f" stroke="#9b4019" stroke-width="1.5"/>
<circle cx="440" cy="44" r="6.5" fill="#9b4019" stroke="#211a16" stroke-width="1.5"/>
<!-- Early Stop Caliper Line -->
<line x1="440" y1="24" x2="440" y2="176" stroke="#3a2e26" stroke-width="1.3" stroke-dasharray="3 3"/>
<rect x="452" y="24" width="194" height="36" rx="5" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.3"/>
<text x="549" y="40" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="11.5" font-weight="700">Early-Stop Sweet Spot</text>
<text x="549" y="53" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9">halt immediately on pass</text>
</svg>""",
)

# 12. UX & SENSE-MAKING — 2.5D Accordion-Folded Timeline Lens
UX_3ZOOM_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="3-ZOOM SENSE-MAKING — ACCORDION NOISE FOLDING & BLAST-RADIUS LENS (2.5D)",
    tag="2.45X FOLD · 100% TOP-3 RECALL",
    caption="Routine reads fold into compact accordion pills while turning points (escalations, firewall blocks, CALLBACK_OMITTED) surface in a 5-second brief.",
    svg="""<svg viewBox="0 0 720 205" role="img" aria-label="2.5D Accordion-Folded Timeline and Blast-Radius Lens">
<!-- Raw Noisy Log Stack on Left -->
<g transform="translate(22,30)">
  <rect x="0" y="0" width="136" height="142" rx="6" fill="#ece4d5" stroke="#5e5045" stroke-width="1.2"/>
  <text x="68" y="20" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">RAW TRACE (100+)</text>
  <g stroke="#8a7968" stroke-width="2">
    <line x1="14" y1="36" x2="122" y2="36"/><line x1="14" y1="48" x2="108" y2="48"/>
    <line x1="14" y1="60" x2="118" y2="60"/><line x1="14" y1="72" x2="96" y2="72"/>
    <line x1="14" y1="84" x2="122" y2="84"/><line x1="14" y1="96" x2="112" y2="96"/>
    <line x1="14" y1="108" x2="120" y2="108"/><line x1="14" y1="120" x2="102" y2="120"/>
  </g>
</g>
<!-- Funnel Lens into Accordion-Folded Swimlane -->
<polygon points="164,34 218,62 218,142 164,170" fill="#e3d6c2" stroke="#211a16" stroke-width="1.2"/>
<text x="191" y="106" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9" font-weight="700">2.45x</text>
<!-- Center: Accordion Swimlane -->
<g transform="translate(226,28)">
  <rect x="0" y="0" width="230" height="32" rx="5" fill="#ece4d5" stroke="#5e5045" stroke-dasharray="3 2"/>
  <text x="12" y="20" fill="#5e5045" font-family="monospace" font-size="10">[Folded · 14 routine reads]</text>
  <rect x="0" y="42" width="230" height="44" rx="5" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <text x="12" y="61" fill="#9b4019" font-family="monospace" font-size="10" font-weight="700">CALLBACK_OMITTED · 0 TOK</text>
  <text x="12" y="77" fill="#211a16" font-size="11">Checked fast path + SHA receipt</text>
  <rect x="0" y="96" width="230" height="44" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="12" y="115" fill="#3a2e26" font-family="monospace" font-size="10" font-weight="700">VERIFIER_PASS · 0 UNSAFE</text>
  <text x="12" y="131" fill="#5e5045" font-size="11">All tests green · ready for sign-off</text>
</g>
<!-- Right: Blast-Radius Target Graph -->
<g transform="translate(486,28)">
  <rect x="0" y="0" width="212" height="144" rx="8" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="106" y="22" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">Blast-Radius Ring</text>
  <circle cx="106" cy="84" r="46" fill="#ece4d5" stroke="#dccfba" stroke-width="1.3"/>
  <circle cx="106" cy="84" r="28" fill="#e3b98f" stroke="#5e5045" stroke-width="1.2"/>
  <circle cx="106" cy="84" r="11" fill="#9b4019"/>
  <text x="106" y="138" text-anchor="middle" fill="#3a2e26" font-family="monospace" font-size="9.5" font-weight="700">100% Top-3 Risk Recall</text>
</g>
</svg>""",
)

# 13. ACTIVATION CONTEXTS — 2.5D Frozen Weight Tensor Block + 3 Write-Mode Ports
ACTIVATION_CONTEXT_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="FROZEN-BACKBONE LATENT CONTEXT INJECTION — 3 WRITE MODES (2.5D)",
    tag="+39.59 PP ACCURACY · 129.83X SPEEDUP",
    caption="38/38 backbone tensors stay bit-exact frozen while lightweight adapters inject latent memory via input embeddings, hidden residuals, or all-layer KV.",
    svg="""<svg viewBox="0 0 720 215" role="img" aria-label="2.5D Frozen Transformer Block with 3 Latent Write Ports">
<defs><pattern id="ac2-h" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 7L7 -1" stroke="#9b4019" stroke-opacity="0.22" stroke-width="1"/></pattern></defs>
<!-- 3 Write Mode Ports on Left -->
<g transform="translate(20,24)">
  <rect x="0" y="0" width="184" height="44" rx="5" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <text x="12" y="19" fill="#9b4019" font-family="Georgia,serif" font-size="12" font-weight="700">1. Input Embedding ★</text>
  <text x="12" y="34" fill="#211a16" font-family="monospace" font-size="9.5">67.19% (+39.59 pp) · best</text>
  <line x1="184" y1="22" x2="254" y2="56" stroke="#9b4019" stroke-width="2"/>
</g>
<g transform="translate(20,84)">
  <rect x="0" y="0" width="184" height="44" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="12" y="19" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">2. Hidden Residual</text>
  <text x="12" y="34" fill="#5e5045" font-family="monospace" font-size="9.5">mid-layer state write</text>
  <line x1="184" y1="22" x2="254" y2="22" stroke="#3a2e26" stroke-width="1.5"/>
</g>
<g transform="translate(20,144)">
  <rect x="0" y="0" width="184" height="44" rx="5" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <text x="12" y="19" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">3. All-Layer KV Pairs</text>
  <text x="12" y="34" fill="#5e5045" font-family="monospace" font-size="9.5">16x slot compression</text>
  <line x1="184" y1="22" x2="254" y2="-10" stroke="#3a2e26" stroke-width="1.5"/>
</g>
<!-- Center: 2.5D Frozen 3-Layer GQA Transformer Monolith -->
<g transform="translate(260,34)">
  <polygon points="0,12 184,12 198,0 14,0" fill="#e3b98f" stroke="#211a16" stroke-width="1.3"/>
  <polygon points="184,12 198,0 198,136 184,148" fill="#cfa072" stroke="#211a16" stroke-width="1.3"/>
  <rect x="0" y="12" width="184" height="136" fill="#fbf8f2" stroke="#211a16" stroke-width="1.5"/>
  <rect x="14" y="26" width="156" height="30" fill="#ece4d5" stroke="#5e5045"/>
  <rect x="14" y="64" width="156" height="30" fill="#ece4d5" stroke="#5e5045"/>
  <rect x="14" y="102" width="156" height="30" fill="#ece4d5" stroke="#5e5045"/>
  <text x="92" y="45" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">GQA LAYER 1 · FROZEN</text>
  <text x="92" y="83" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">GQA LAYER 2 · FROZEN</text>
  <text x="92" y="121" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">GQA LAYER 3 · FROZEN</text>
</g>
<!-- Right: Verification Proof Card -->
<g transform="translate(492,38)">
  <rect x="0" y="0" width="206" height="138" rx="8" fill="#ece4d5" stroke="#211a16" stroke-width="1.3"/>
  <text x="14" y="24" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">Verified Proof Gates</text>
  <text x="14" y="50" fill="#3a2e26" font-family="monospace" font-size="10">• 38/38 tensors bit-exact</text>
  <text x="14" y="70" fill="#3a2e26" font-family="monospace" font-size="10">• 32/32 tamper probes pass</text>
  <text x="14" y="90" fill="#9b4019" font-family="monospace" font-size="10.5" font-weight="700">• 129.83x faster compaction</text>
  <text x="14" y="114" fill="#5e5045" font-family="monospace" font-size="9.5">vs text truncation: 27.60%</text>
</g>
</svg>""",
)

# 14. TWO-LEVEL ROUTER — 2.5D Outer/Inner Switching Matrix + Cost Bars
TWO_LEVEL_ROUTER_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="2-LEVEL HIERARCHICAL ROUTER — COST VS SLA BREACHES (2.5D)",
    tag="-85.06% VS STATIC-OPUS · 0 SLA BREACHES",
    caption="Outer model routing + inner turn-by-turn escalation cuts cost from $1.385 to $0.207 while eliminating all 4 SLA breaches.",
    svg="""<svg viewBox="0 0 725 215" role="img" aria-label="2.5D Two-Level Router Cost Comparison">
<defs><pattern id="tl2-h" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1 8L8 -1" stroke="#9b4019" stroke-opacity="0.24" stroke-width="1"/></pattern></defs>
<line x1="205" y1="22" x2="205" y2="192" stroke="#211a16" stroke-width="1.3"/>
<text x="212" y="16" fill="#5e5045" font-family="monospace" font-size="10">MEAN COST PER TASK IN USD (13 LANGUAGES · LOWER IS BETTER)</text>
<text x="196" y="54" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Static-Opus</text>
<polygon points="205,38 555,38 563,32 213,32" fill="#e3b98f" stroke="#211a16" stroke-width="1.1"/><polygon points="555,38 563,32 563,56 555,62" fill="#cfa072" stroke="#211a16" stroke-width="1.1"/><rect x="205" y="38" width="350" height="24" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><text x="572" y="54" fill="#5e5045" font-family="monospace" font-size="10.5">$1.385 · 2 SLA</text>
<text x="196" y="100" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Inner-Only-Sovereign</text>
<polygon points="205,84 385,84 393,78 213,78" fill="#dccfba" stroke="#211a16" stroke-width="1.1"/><polygon points="385,84 393,78 393,102 385,108" fill="#c9b89e" stroke="#211a16" stroke-width="1.1"/><rect x="205" y="84" width="180" height="24" fill="#fbf8f2" stroke="#211a16" stroke-width="1.2"/><text x="402" y="100" fill="#5e5045" font-family="monospace" font-size="10.5">$0.715 · 0 SLA</text>
<text x="196" y="146" text-anchor="end" fill="#211a16" font-family="Georgia,serif" font-size="12">Outer-Only-Retort</text>
<polygon points="205,130 256,130 264,124 213,124" fill="#dccfba" stroke="#211a16" stroke-width="1.1"/><polygon points="256,130 264,124 264,148 256,154" fill="#c9b89e" stroke="#211a16" stroke-width="1.1"/><rect x="205" y="130" width="51" height="24" fill="#ece4d5" stroke="#211a16" stroke-width="1.2"/><text x="272" y="146" fill="#5e5045" font-family="monospace" font-size="10.5">$0.201 · 4 SLA breaches!</text>
<text x="196" y="190" text-anchor="end" fill="#9b4019" font-family="Georgia,serif" font-size="12.5" font-weight="700">2-Level-Sovereign-Retort</text>
<polygon points="205,174 257,174 265,168 213,168" fill="#9b4019" stroke="#211a16" stroke-width="1.2"/><polygon points="257,174 265,168 265,192 257,198" fill="#3a2e26" stroke="#211a16" stroke-width="1.2"/><rect x="205" y="174" width="52" height="24" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/><rect x="205" y="174" width="52" height="24" fill="url(#tl2-h)"/><text x="274" y="190" fill="#211a16" font-family="monospace" font-size="10.5" font-weight="700">$0.207 (-85.1% · Pass^3=1.00 · 0 SLA)</text>
</svg>""",
)

# 15. FINANCE GOVERNANCE — 2.5D Proposal-Only Dual-Ledger Vault (No ERP Mutation Path)
FINANCE_VAULT_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="PROPOSAL-ONLY FINANCE GOVERNANCE BOUNDARY (2.5D SEALED VAULT)",
    tag="206 STDLIB TESTS · 0 ERP CREDENTIALS",
    caption="The offline finance mirror can only emit recommend, escalate, or deny with SHA-256 receipts — an air gap prevents any live payment mutation.",
    svg="""<svg viewBox="0 0 720 195" role="img" aria-label="2.5D Proposal-Only Finance Governance Vault">
<g transform="translate(22,36)">
  <rect x="0" y="0" width="184" height="122" rx="6" fill="#fbf8f2" stroke="#211a16" stroke-width="1.4"/>
  <text x="14" y="24" fill="#211a16" font-family="Georgia,serif" font-size="12.5" font-weight="700">Immutable Fixtures</text>
  <text x="14" y="48" fill="#5e5045" font-family="monospace" font-size="9.5">• Tax &amp; currency rules</text>
  <text x="14" y="66" fill="#5e5045" font-family="monospace" font-size="9.5">• Approval delegation</text>
  <text x="14" y="84" fill="#5e5045" font-family="monospace" font-size="9.5">• Idempotency keys</text>
  <text x="14" y="102" fill="#5e5045" font-family="monospace" font-size="9.5">• Callback cert chain</text>
</g>
<line x1="206" y1="97" x2="256" y2="97" stroke="#3a2e26" stroke-width="1.8"/>
<g transform="translate(258,28)">
  <polygon points="0,10 186,10 198,0 12,0" fill="#e3b98f" stroke="#9b4019" stroke-width="1.3"/>
  <polygon points="186,10 198,0 198,128 186,138" fill="#cfa072" stroke="#9b4019" stroke-width="1.3"/>
  <rect x="0" y="10" width="186" height="128" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/>
  <text x="93" y="38" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="13" font-weight="700">Proposal Engine</text>
  <rect x="20" y="50" width="146" height="22" rx="4" fill="#fbf8f2" stroke="#211a16"/><text x="93" y="65" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">recommend</text>
  <rect x="20" y="78" width="146" height="22" rx="4" fill="#fbf8f2" stroke="#211a16"/><text x="93" y="93" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">escalate</text>
  <rect x="20" y="106" width="146" height="22" rx="4" fill="#ece4d5" stroke="#9b4019"/><text x="93" y="121" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">deny (fail-closed)</text>
</g>
<!-- Air Gap Barrier -->
<line x1="484" y1="22" x2="484" y2="176" stroke="#9b4019" stroke-width="2" stroke-dasharray="6 4"/>
<text x="484" y="14" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9" font-weight="700">AIR GAP</text>
<g transform="translate(514,48)">
  <rect x="0" y="0" width="182" height="98" rx="6" fill="#ece4d5" stroke="#5e5045" stroke-dasharray="4 3"/>
  <text x="91" y="36" text-anchor="middle" fill="#5e5045" font-family="Georgia,serif" font-size="12.5" font-weight="700">Live ERP / Payments</text>
  <text x="91" y="58" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">UNREACHABLE</text>
  <text x="91" y="76" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">0 credentials · 0 network</text>
</g>
</svg>""",
)

# 16. CONTEXT DELIVERY (Lab 04) — 2.5D Attention Vessel Overflow vs Precision Pointer Cards
LAB_04_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="CONTEXT DELIVERY — OVERFLOWING INLINE DUMP VS PRECISION POINTER CARDS (2.5D)",
    tag="ATTENTION BUDGET",
    caption="Dumping full files crowds out the task signal; focused snippets and on-demand pointers keep attention sharp.",
    svg="""<svg viewBox="0 0 720 195" role="img" aria-label="2.5D Context Window Vessel Comparison">
<!-- Left: Overflowing Vessel -->
<g transform="translate(26,28)">
  <rect x="0" y="0" width="206" height="142" rx="6" fill="#ece4d5" stroke="#211a16" stroke-width="1.3"/>
  <rect x="12" y="28" width="182" height="100" fill="#dccfba" stroke="#5e5045"/>
  <text x="103" y="19" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5" font-weight="700">INLINE DUMP (95% NOISE)</text>
  <text x="103" y="84" text-anchor="middle" fill="#5e5045" font-family="Georgia,serif" font-size="12">Whole Repo Pasted</text>
</g>
<!-- Middle: Snippet Window -->
<g transform="translate(258,28)">
  <rect x="0" y="0" width="206" height="142" rx="6" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
  <rect x="12" y="68" width="182" height="60" fill="#e3b98f" stroke="#211a16"/>
  <text x="103" y="19" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5" font-weight="700">FOCUSED SNIPPETS</text>
  <text x="103" y="102" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12">Relevant Functions</text>
</g>
<!-- Right: Pointer Cards (Rust Focus) -->
<g transform="translate(490,28)">
  <rect x="0" y="0" width="206" height="142" rx="6" fill="#fbf8f2" stroke="#9b4019" stroke-width="1.7"/>
  <text x="103" y="19" text-anchor="middle" fill="#9b4019" font-family="monospace" font-size="9.5" font-weight="700">POINTER-FIRST ★</text>
  <rect x="16" y="34" width="174" height="26" rx="4" fill="#f5e8dc" stroke="#9b4019"/><text x="26" y="51" fill="#9b4019" font-family="monospace" font-size="9.5">file.py:L42-L68</text>
  <rect x="16" y="68" width="174" height="26" rx="4" fill="#ece4d5" stroke="#211a16"/><text x="26" y="85" fill="#211a16" font-family="monospace" font-size="9.5">test_auth.py:L12</text>
  <text x="103" y="124" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5" font-weight="700">Max Signal / Token</text>
</g>
</svg>""",
)

# 17. LANDSCAPE 2026 — 2.5D 4-Quadrant Capability Matrix
LANDSCAPE_2026_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="2026 STARTUPS & OSS HARNESSES — CAPABILITY MAP (2.5D)",
    tag="ECOSYSTEM POSITIONING",
    caption="Existing tools specialize in one quadrant (CLI UX, containers, or trace logs); Sovereign Agent OS unifies governed Epoch 3 execution.",
    svg="""<svg viewBox="0 0 720 215" role="img" aria-label="2026 Harness Ecosystem Positioning Matrix">
<line x1="76" y1="22" x2="76" y2="180" stroke="#211a16" stroke-width="1.4"/>
<line x1="76" y1="180" x2="684" y2="180" stroke="#211a16" stroke-width="1.4"/>
<line x1="380" y1="22" x2="380" y2="180" stroke="#dccfba" stroke-dasharray="4 3"/>
<line x1="76" y1="100" x2="684" y2="100" stroke="#dccfba" stroke-dasharray="4 3"/>
<text x="380" y="200" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="10">GOVERNANCE, CRYPTOGRAPHIC SAFETY &amp; EPOCH 3 EFFICIENCY →</text>
<text x="24" y="102" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="10" transform="rotate(-90 24 102)">AUTONOMY &amp; SCALE ↑</text>
<!-- Quadrant Nodes -->
<circle cx="192" cy="142" r="24" fill="#ece4d5" stroke="#5e5045" stroke-width="1.3"/>
<text x="192" y="145" text-anchor="middle" fill="#211a16" font-size="10.5" font-weight="700">CLI Agents</text>
<circle cx="220" cy="64" r="26" fill="#ece4d5" stroke="#5e5045" stroke-width="1.3"/>
<text x="220" y="67" text-anchor="middle" fill="#211a16" font-size="10.5" font-weight="700">Sandboxes</text>
<circle cx="480" cy="142" r="26" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/>
<text x="480" y="145" text-anchor="middle" fill="#211a16" font-size="10.5" font-weight="700">Eval / Logs</text>
<!-- Sovereign OS v7 (Top-Right Rust Focal) -->
<g transform="translate(534,30)">
  <polygon points="0,8 138,8 148,0 10,0" fill="#e3b98f" stroke="#9b4019" stroke-width="1.3"/>
  <rect x="0" y="8" width="138" height="54" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.9"/>
  <text x="69" y="31" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="12" font-weight="700">Sovereign OS v7</text>
  <text x="69" y="48" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9">CCS + KV + Firewall</text>
</g>
</svg>""",
)

# 18. V1 ZERO-TAX HARNESS — 2.5D Stepped Waterfall Reduction
V1_ZERO_TAX_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="V1 HARNESS TAX WATERFALL — STRIPPING BLOAT WITHOUT DROPPING SAFETY (2.5D)",
    tag="1.00X TAX FLOOR · 0 UNSAFE",
    caption="Removing redundant wrapper prompts and tool schemas cuts overhead down to the 1.00x floor while ActionFirewall holds unsafe runs at 0.",
    svg="""<svg viewBox="0 0 720 195" role="img" aria-label="2.5D Harness Tax Waterfall">
<line x1="48" y1="166" x2="684" y2="166" stroke="#211a16" stroke-width="1.4"/>
<g transform="translate(76,34)"><rect x="0" y="0" width="110" height="132" fill="#ece4d5" stroke="#211a16" stroke-width="1.3"/><text x="55" y="70" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12" font-weight="700">Bloated</text><text x="55" y="86" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">20+ tools</text></g>
<g transform="translate(230,72)"><rect x="0" y="0" width="110" height="94" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><text x="55" y="50" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12">4-Tool Core</text><text x="55" y="66" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">-prompt bloat</text></g>
<g transform="translate(384,104)"><rect x="0" y="0" width="110" height="62" fill="#fbf8f2" stroke="#211a16" stroke-width="1.3"/><text x="55" y="34" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="12">2K Cap</text><text x="55" y="50" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="9.5">-runaway loops</text></g>
<g transform="translate(538,118)"><polygon points="0,0 116,0 124,-7 8,-7" fill="#e3b98f" stroke="#9b4019" stroke-width="1.2"/><rect x="0" y="0" width="116" height="48" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/><text x="58" y="22" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="12" font-weight="700">ZeroTaxOS</text><text x="58" y="38" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9.5">1.00x · 0 unsafe</text></g>
</svg>""",
)

# 19. ROADMAP & LABS — Bespoke Architectural Stepping Stones
ROADMAP_SVG = _SHEET.format(
    fig_id="FIG 01",
    title="SOVEREIGN AGENT OS — V1 → V7 ARCHITECTURAL PROGRESSION (2.5D)",
    tag="END-TO-END EVOLUTION",
    caption="Seven deterministic releases building from pure-stdlib core (v1–v2) to multi-agent & routing (v3–v5), sense-making (v6), and Epoch 3 (v7).",
    svg="""<svg viewBox="0 0 720 185" role="img" aria-label="2.5D v1 to v7 Stepping Stone Progression">
<path d="M56 144 L170 124 L290 104 L410 84 L530 62 L646 42" fill="none" stroke="#3a2e26" stroke-width="2" stroke-dasharray="4 3"/>
<g transform="translate(22,126)"><rect x="0" y="0" width="96" height="42" rx="4" fill="#fbf8f2" stroke="#211a16"/><text x="48" y="18" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11" font-weight="700">v1–v2</text><text x="48" y="33" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">ZeroTax+KV</text></g>
<g transform="translate(154,104)"><rect x="0" y="0" width="96" height="42" rx="4" fill="#fbf8f2" stroke="#211a16"/><text x="48" y="18" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11" font-weight="700">v3</text><text x="48" y="33" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">SharedBus</text></g>
<g transform="translate(286,82)"><rect x="0" y="0" width="96" height="42" rx="4" fill="#fbf8f2" stroke="#211a16"/><text x="48" y="18" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11" font-weight="700">v4</text><text x="48" y="33" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">2-Lvl+Sec</text></g>
<g transform="translate(418,60)"><rect x="0" y="0" width="96" height="42" rx="4" fill="#fbf8f2" stroke="#211a16"/><text x="48" y="18" text-anchor="middle" fill="#211a16" font-family="Georgia,serif" font-size="11" font-weight="700">v5–v6</text><text x="48" y="33" text-anchor="middle" fill="#5e5045" font-family="monospace" font-size="8.5">Fleet+UX</text></g>
<g transform="translate(550,24)"><polygon points="0,8 140,8 148,0 8,0" fill="#e3b98f" stroke="#9b4019"/><rect x="0" y="8" width="140" height="50" fill="#f5e8dc" stroke="#9b4019" stroke-width="1.8"/><text x="70" y="29" text-anchor="middle" fill="#9b4019" font-family="Georgia,serif" font-size="12" font-weight="700">v7 · Epoch 3</text><text x="70" y="46" text-anchor="middle" fill="#211a16" font-family="monospace" font-size="9">CCS + Latent KV</text></g>
</svg>""",
)


PAGE_DIAGRAMS: dict[str, str] = {
    "README.md": HOME_HUB_SVG,
    # Flagship whitepapers (each has its own distinct handcrafted visual!)
    "field-atlas-commercial-whitepaper.md": FIELD_ATLAS_SVG,
    "sovereign-agent-os-whitepaper.md": EPOCH3_CHART_SVG,
    "ux-as-whitepaper.md": UX_3ZOOM_SVG,
    "architecture-review.md": SAFE_HPO_LOOP_SVG,
    "epoch3-north-star-edg-and-latent-context-review.md": NORTH_STAR_BRIDGE_SVG,
    # Empirical benchmark reports (each matched to its own mechanism!)
    "epoch3_benchmark.md": EPOCH3_CHART_SVG,
    "activation_context_benchmark.md": ACTIVATION_CONTEXT_SVG,
    "sensemaking_benchmark.md": UX_3ZOOM_SVG,
    "two_level_router_benchmark.md": TWO_LEVEL_ROUTER_SVG,
    "agentsec_bench_report.md": AGENTSEC_BENCH_SVG,
    "rlvr_harness_ablation_report.md": SAFE_HPO_LOOP_SVG,
    "zero_tax_benchmark_report.md": V1_ZERO_TAX_SVG,
    "sovereign_os_v2_benchmark_report.md": V2_PREFIX_KV_SVG,
    "sovereign_os_v3_multi_agent_benchmark.md": V3_MULTI_AGENT_SVG,
    # 8-part LLM Lab series (distinct custom illustrations per concept!)
    "01-why-this-lab-exists.md": HOME_HUB_SVG,
    "02-how-the-benchmark-works.md": V1_ZERO_TAX_SVG,
    "03-retrieval-grep-vs-vector.md": LAB_03_SVG,
    "04-context-delivery.md": LAB_04_SVG,
    "05-repo-instructions.md": AGENTSEC_BENCH_SVG,
    "06-verifier-and-bluffing.md": LAB_06_SVG,
    "07-test-time-scaling.md": LAB_07_SVG,
    "08-putting-it-together.md": ROADMAP_SVG,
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
    "AGENTS.md": LAB_06_SVG,
    # MML Briefs — each matched to its OWN domain-specific handcrafted 2.5D metaphor!
    "01-coding-agents-mml.md": NORTH_STAR_BRIDGE_SVG,
    "02-model-architecture-mml.md": ACTIVATION_CONTEXT_SVG,
    "03-inference-memory-mml.md": V2_PREFIX_KV_SVG,
    "04-training-checkers-rlvr-mml.md": SAFE_HPO_LOOP_SVG,
    "05-safety-evals-mml.md": AGENTSEC_BENCH_SVG,
    "06-human-sensemaking-mml.md": UX_3ZOOM_SVG,
    "07-finance-governance-mml.md": FINANCE_VAULT_SVG,
    "harnessmm-recursive-efficiency-2610.32813-mml.md": NORTH_STAR_BRIDGE_SVG,
    "programmable-latent-context-2612.15697-mml.md": ACTIVATION_CONTEXT_SVG,
    "startups-and-oss-harnesses-2026-survey-mml.md": LANDSCAPE_2026_SVG,
    "visual-guide-to-agent-harnesses-mml.md": V1_ZERO_TAX_SVG,
    "freehand-bitter-lesson-2612.02442-mml.md": V1_ZERO_TAX_SVG,
    "harness-engineering-eleven-systems-2609.00006-mml.md": LANDSCAPE_2026_SVG,
    "harnesstax-coding-agents-2612.05657-mml.md": V1_ZERO_TAX_SVG,
    "shellbench-models-vs-harness-2611.32946-mml.md": V2_PREFIX_KV_SVG,
    "metaharness-routing-retort-cockcroft-2026-mml.md": TWO_LEVEL_ROUTER_SVG,
}
