#!/usr/bin/env python3
"""Render the blog markdown into a small, self-contained static site.

No third-party dependencies. Handles the markdown subset the posts use:
headings, paragraphs, bold, inline code, fenced code, tables, bullet and
numbered lists, blockquotes, and links. Intra-series `.md` links are rewritten
to the generated `.html` pages.

Usage:
    python build_site.py            # build into ./site
    python build_site.py --serve    # build, then serve on http://localhost:8000
"""

from __future__ import annotations

import argparse
import html
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BLOG_DIR = Path(__file__).resolve().parent
SITE_DIR = BLOG_DIR / "site"

# Page order and titles for the nav rail.
PAGES: list[tuple[str, str]] = [
    ("README.md", "Home"),
    ("field-atlas-commercial-whitepaper.md", "Field Atlas & Commercial Whitepaper"),
    ("ux-as-whitepaper.md", "UX as Whitepaper (Day-to-Day Guide)"),
    ("sovereign-agent-os-whitepaper.md", "Sovereign OS Whitepaper (v1→v7)"),
    ("01-why-this-lab-exists.md", "1. Why this lab exists"),
    ("02-how-the-benchmark-works.md", "2. How the benchmark works"),
    ("03-retrieval-grep-vs-vector.md", "3. Retrieval: grep vs vector"),
    ("04-context-delivery.md", "4. Context delivery"),
    ("05-repo-instructions.md", "5. Repo instructions"),
    ("06-verifier-and-bluffing.md", "6. The verifier"),
    ("07-test-time-scaling.md", "7. Test-time scaling"),
    ("08-putting-it-together.md", "8. Putting it together"),
]

# Hand-authored rich HTML pages (with inline SVG) copied verbatim into the site
# and linked in the nav. These are not markdown — they carry their own styling.
EXTRA_HTML: list[tuple[str, str]] = [
    ("landing-page.html", "Product Landing Page"),
    ("investor-pitch-deck.html", "Investor Pitch Deck (12 Slides)"),
    ("enterprise-product-deck.html", "Enterprise Product Deck"),
    ("sovereign-os-deck.html", "Sovereign OS · 12-Slide Deck"),
    ("sovereign_mission_control.html", "Bird's-Eye Mission Control"),
    ("sovereign_os_cockpit.html", "Telemetry Cockpit (14 Tabs)"),
    ("deepseek-illustrated.html", "DeepSeek V3 → V3.2 · illustrated"),
    ("deepseek-deeper.html", "DeepSeek deeper · training internals"),
    ("writeups-index.html", "All Writeups & Reports"),
]

AUX_ASSETS: tuple[str, ...] = (
    "harnessmm-recursive-efficiency-2610.32813.packet.json",
    "programmable-latent-context-2612.15697.packet.json",
    "startups-and-oss-harnesses-2026-survey.packet.json",
    "visual-guide-to-agent-harnesses.packet.json",
    "freehand-bitter-lesson-2612.02442.packet.json",
    "harness-engineering-eleven-systems-2609.00006.packet.json",
    "harnesstax-coding-agents-2612.05657.packet.json",
    "shellbench-models-vs-harness-2611.32946.packet.json",
    "metaharness-routing-retort-cockcroft-2026.packet.json",
)

_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_CODE_RE = re.compile(r"`([^`]+)`")


def out_name(md_name: str) -> str:
    return "index.html" if md_name == "README.md" else md_name.replace(".md", ".html")


from s2s_diagrams import PAGE_DIAGRAMS

# Companion markdown docs linked from the whitepapers & empirical findings (rendered into site/)
AUX_PAGES: list[tuple[str, str]] = [
    ("architecture-review.md", "Safe-HPO Architecture Review & ADR"),
    ("epoch3-north-star-edg-and-latent-context-review.md", "Epoch 3 North Star Synthesis"),
    ("frontier-2026-hpo-hase-qd-review.md", "Frontier 2026 HPO/HASE/QD Review"),
    ("startups-and-oss-harnesses-2026-survey-review.md", "2026 Startups & OSS Harnesses Survey"),
    ("startups-and-oss-harnesses-2026-survey-mml.md", "MML · 2026 Startups & OSS Survey"),
    ("visual-guide-to-agent-harnesses-review.md", "Review · Visual Guide to Agent Harnesses"),
    ("freehand-bitter-lesson-2612.02442-review.md", "Review · Freehand & Bitter Lesson (2612.02442)"),
    ("harness-engineering-eleven-systems-2609.00006-review.md", "Review · Eleven Harness Systems (2609.00006)"),
    ("harnesstax-coding-agents-2612.05657-review.md", "Review · Harness Tax (2612.05657)"),
    ("shellbench-models-vs-harness-2611.32946-review.md", "Review · ShellBench Models vs Harness (2611.32946)"),
    ("metaharness-routing-retort-cockcroft-2026-review.md", "Review · MetaHarness Routing + Retort"),
    ("visual-guide-to-agent-harnesses-mml.md", "MML · Visual Guide to Agent Harnesses"),
    ("freehand-bitter-lesson-2612.02442-mml.md", "MML · Freehand & Bitter Lesson"),
    ("harness-engineering-eleven-systems-2609.00006-mml.md", "MML · Eleven Harness Systems"),
    ("harnesstax-coding-agents-2612.05657-mml.md", "MML · Harness Tax"),
    ("shellbench-models-vs-harness-2611.32946-mml.md", "MML · ShellBench"),
    ("metaharness-routing-retort-cockcroft-2026-mml.md", "MML · MetaHarness Routing + Retort"),
    ("AGENTS.md", "Repository Plain-Language Standard (AGENTS.md)"),
    ("epoch3_benchmark.md", "Findings · Epoch 3 Dual-Channel Benchmark"),
    ("activation_context_benchmark.md", "Findings · Frozen-Backbone Activation Contexts"),
    ("sensemaking_benchmark.md", "Findings · Human Sense-Making Benchmark"),
    ("zero_tax_benchmark_report.md", "Findings · v1 Zero-Tax Benchmark"),
    ("sovereign_os_v2_benchmark_report.md", "Findings · v2 Sovereign OS Benchmark"),
    ("sovereign_os_v3_multi_agent_benchmark.md", "Findings · v3 Multi-Agent Shared-Bus Benchmark"),
    ("two_level_router_benchmark.md", "Findings · v4 2-Level Hierarchical Router"),
    ("agentsec_bench_report.md", "Findings · AgentSec-Bench (12-Class Security)"),
    ("rlvr_harness_ablation_report.md", "Findings · RLVR / GRPO Harness Ablation"),
    ("harnessmm-recursive-efficiency-2610.32813-mml.md", "MML · HarnessMM Zero-Callback (2610.32813)"),
    ("programmable-latent-context-2612.15697-mml.md", "MML · Programmable Latent Context (2612.15697)"),
    ("self-evolving-harness-papers-review.md", "Review · Self-Evolving Harness Papers"),
    ("end-to-end-goal.md", "Design · End-to-End Harness Goal"),
    ("end-to-end-execution-plan.md", "Design · End-to-End Execution Plan"),
    ("implementation-roadmap.md", "Design · Harness Implementation Roadmap"),
    ("v1-roadmap-alignment.md", "Design · v1 Roadmap Alignment"),
    ("01-coding-agents-mml.md", "MML Brief 01 · Coding Agents"),
    ("02-model-architecture-mml.md", "MML Brief 02 · Model Architecture"),
    ("03-inference-memory-mml.md", "MML Brief 03 · Inference & Memory"),
    ("04-training-checkers-rlvr-mml.md", "MML Brief 04 · Training with Checkers"),
    ("05-safety-evals-mml.md", "MML Brief 05 · Safety & Evals"),
    ("06-human-sensemaking-mml.md", "MML Brief 06 · Human Sense-Making"),
    ("07-finance-governance-mml.md", "MML Brief 07 · Finance Governance"),
]

# Sources are grouped topically (blog/llm-lab, blog/deepseek, safe-hpo, harness-design, arch-adv);
# the rendered site stays flat, so pages are referenced by basename everywhere.
_SRC_DIRS = (
    "",
    "llm-lab",
    "deepseek",
    "../topics/safe-hpo/results",
    "../topics/safe-hpo/docs",
    "../topics/safe-hpo/docs/mml-packets",
    "../topics/harness-design",
    "../topics/architecture-advances-2026/results",
    "../topics/agent-evals/results",
    "../topics/rlvr-grpo-lab/results",
    "..",
)


def _src(name: str):
    for sub in _SRC_DIRS:
        p = (BLOG_DIR / sub / name).resolve()
        if p.exists():
            return p
    return BLOG_DIR / name


_NAME_MAP = {md: out_name(md) for md, _ in (*PAGES, *AUX_PAGES)}
_EXTRA_SET = {name for name, _ in EXTRA_HTML} | set(AUX_ASSETS)


def render_inline(text: str) -> str:
    """Escape HTML then apply inline code, bold, and links. Code spans are
    protected with a placeholder so their contents are never re-parsed."""
    spans: list[str] = []

    def stash(match: re.Match) -> str:
        spans.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00{len(spans) - 1}\x00"

    text = _CODE_RE.sub(stash, text)
    text = html.escape(text)

    def link(match: re.Match) -> str:
        label, href = match.group(1), match.group(2)
        if not href.startswith(("http://", "https://", "#")):
            base_part, sep, frag = href.partition("#")
            basename = Path(base_part).name
            if base_part in _NAME_MAP:
                href = _NAME_MAP[base_part] + (sep + frag if sep else "")
            elif basename in _NAME_MAP:
                href = _NAME_MAP[basename] + (sep + frag if sep else "")
            elif basename in _EXTRA_SET:
                href = basename + (sep + frag if sep else "")
            elif base_part in ("./", "."):
                href = "index.html"
        return f'<a href="{href}">{label}</a>'

    # `label`/`href` were escaped above; unescape the couple of entities links use.
    text = _LINK_RE.sub(link, text)
    text = _BOLD_RE.sub(r"<strong>\1</strong>", text)
    text = re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], text)
    return text


def render_table(rows: list[str]) -> str:
    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    header = cells(rows[0])
    body = [cells(r) for r in rows[2:]]  # rows[1] is the |---| separator
    out = ["<table>", "<thead><tr>"]
    out += [f"<th>{render_inline(c)}</th>" for c in header]
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def markdown_to_html(md: str, diagram_html: str = "") -> str:
    lines = md.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    diagram_placed = False
    while i < n:
        line = lines[i]

        # Fenced code block (replace ```mermaid with handcrafted 2.5D SVG when available).
        if line.startswith("```"):
            lang = line[3:].strip().lower()
            code: list[str] = []
            i += 1
            while i < n and not lines[i].startswith("```"):
                code.append(html.escape(lines[i]))
                i += 1
            i += 1  # skip closing fence
            if lang == "mermaid" and diagram_html:
                if not diagram_placed:
                    out.append(diagram_html)
                    diagram_placed = True
                else:
                    out.append('<blockquote class="s2s-fig-ref"><strong>Architecture Plate:</strong> Illustrated in the handcrafted 2.5D Figure 01 above.</blockquote>')
            else:
                out.append(f"<pre><code>{chr(10).join(code)}</code></pre>")
            continue

        # Table: a header row followed by a |---| separator.
        if line.strip().startswith("|") and i + 1 < n and set(lines[i + 1].strip()) <= set("|-: "):
            table: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                table.append(lines[i])
                i += 1
            out.append(render_table(table))
            continue

        # Heading.
        m = re.match(r"(#{1,6})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            out.append(f"<h{level}>{render_inline(m.group(2))}</h{level}>")
            if level == 1 and diagram_html and not diagram_placed:
                out.append(diagram_html)
                diagram_placed = True
            i += 1
            continue

        # Blockquote (possibly multi-line).
        if line.startswith(">"):
            quote: list[str] = []
            while i < n and lines[i].startswith(">"):
                quote.append(lines[i].lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{render_inline(' '.join(quote))}</blockquote>")
            continue

        # Unordered list.
        if re.match(r"\s*-\s+", line):
            items: list[str] = []
            while i < n and re.match(r"\s*-\s+", lines[i]):
                items.append(render_inline(re.sub(r"\s*-\s+", "", lines[i], count=1)))
                i += 1
            out.append("<ul>" + "".join(f"<li>{it}</li>" for it in items) + "</ul>")
            continue

        # Ordered list.
        if re.match(r"\s*\d+\.\s+", line):
            items = []
            while i < n and re.match(r"\s*\d+\.\s+", lines[i]):
                items.append(render_inline(re.sub(r"\s*\d+\.\s+", "", lines[i], count=1)))
                i += 1
            out.append("<ol>" + "".join(f"<li>{it}</li>" for it in items) + "</ol>")
            continue

        # Blank line.
        if not line.strip():
            i += 1
            continue

        # Paragraph: gather until a blank line or a block starter.
        para: list[str] = []
        while i < n and lines[i].strip() and not re.match(r"(#{1,6}\s|```|>|\s*-\s|\s*\d+\.\s)", lines[i]) and not lines[i].strip().startswith("|"):
            para.append(lines[i].strip())
            i += 1
        if para:
            out.append(f"<p>{render_inline(' '.join(para))}</p>")

    return "\n".join(out)


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --ink:#211a16; --muted:#5e5045; --line:#dccfba; --accent:#7a4b2a; --espresso:#3a2e26; --bg:#f4ede1; --card:#fbf8f2; --code:#ece4d5; }}
* {{ box-sizing: border-box; accent-color: #3a2e26; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }}
.wrap {{ display:flex; gap:0; max-width:1180px; margin:0 auto; }}
nav {{ width:268px; flex:none; padding:28px 18px; border-right:1px solid var(--line);
  background:var(--bg); position:sticky; top:0; align-self:flex-start; height:100vh; overflow:auto; }}
nav h2 {{ font-size:12px; font-family:ui-monospace,Menlo,Consolas,monospace; text-transform:uppercase;
  letter-spacing:.08em; color:var(--muted); margin:0 0 14px; display:flex; align-items:center; gap:8px; }}
nav a {{ display:block; padding:6px 10px; margin:2px 0; border-radius:7px; color:var(--ink);
  text-decoration:none; font-size:13.5px; }}
nav a:hover {{ background:var(--code); }}
nav a.active {{ background:var(--espresso); color:var(--card); font-weight:600; }}
main {{ flex:1; min-width:0; padding:32px 40px 80px; }}
article {{ max-width:800px; background:var(--card); border:1.5px solid var(--ink);
  border-radius:10px; padding:34px 40px 42px; box-shadow:7px 7px 0 var(--line); }}
h1,h2,h3 {{ font-family:Georgia,"Times New Roman",serif; color:var(--ink); }}
h1 {{ font-size:30px; line-height:1.2; margin:0 0 20px; }}
h2 {{ font-size:22px; margin:34px 0 12px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
h3 {{ font-size:17px; margin:24px 0 8px; color:var(--espresso); }}
p {{ margin:13px 0; }}
a {{ color:var(--accent); text-decoration:underline; text-underline-offset:2px; }}
code {{ background:var(--code); color:var(--ink); padding:2px 6px; border-radius:5px; font-size:13.5px;
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
pre {{ background:var(--code); color:var(--ink); border:1px solid var(--line); padding:14px 16px; border-radius:8px; overflow:auto; font-size:13px; }}
pre code {{ background:none; color:inherit; padding:0; }}
blockquote {{ margin:18px 0; padding:12px 18px; border-left:4px solid var(--accent);
  background:var(--bg); color:var(--muted); border-radius:0 8px 8px 0; }}
table {{ border-collapse:collapse; width:100%; margin:18px 0; font-size:14px; display:block; overflow-x:auto; }}
th,td {{ border:1px solid var(--line); padding:8px 11px; text-align:left; }}
thead th {{ background:var(--code); color:var(--ink); font-weight:600; }}
ul,ol {{ padding-left:22px; }}
li {{ margin:5px 0; }}
figure.s2s-figure {{ margin:22px 0; padding:14px 16px; background:var(--bg); border:1.4px solid var(--ink);
  border-radius:8px; box-shadow:5px 5px 0 var(--line); }}
figure.s2s-figure svg {{ width:100%; height:auto; display:block; }}
.s2s-fig-head {{ display:flex; justify-content:space-between; align-items:baseline; gap:16px;
  font-family:ui-monospace,Menlo,Consolas,monospace; font-size:10.5px; letter-spacing:.07em;
  color:var(--muted); padding-bottom:8px; margin-bottom:8px; border-bottom:1px solid var(--line);
  text-transform:uppercase; }}
.s2s-fig-head span:last-child {{ flex-shrink:0; white-space:nowrap; }}
figure.s2s-figure figcaption {{ margin-top:10px; font-size:13px; color:var(--muted); }}
.pager {{ display:flex; justify-content:space-between; margin-top:44px; padding-top:18px;
  border-top:1px solid var(--line); font-size:14px; }}
.pager a {{ text-decoration:none; font-weight:600; }}
.pager span {{ color:var(--muted); }}
@media (max-width:860px) {{ .wrap {{ flex-direction:column; }} nav {{ width:auto; height:auto; position:static;
  border-right:none; border-bottom:1px solid var(--line); }} main {{ padding:20px 16px 56px; }} article {{ padding:22px 18px; }} }}
</style>
</head>
<body>
<div class="wrap">
<nav>
<h2><svg viewBox="0 0 22 22" width="16" height="16" fill="none" aria-hidden="true"><polygon points="11,2 20,6.5 11,11 2,6.5" fill="#f3e7d5" stroke="#7a4b2a" stroke-width="1.5"/><polygon points="2,6.5 11,11 11,19.5 2,15" fill="#ece4d5" stroke="#211a16" stroke-width="1.3"/><polygon points="20,6.5 11,11 11,19.5 20,15" fill="#e3b98f" stroke="#211a16" stroke-width="1.3"/></svg>Sovereign OS Hub</h2>
{navlinks}
</nav>
<main><article>
{body}
<div class="pager">{prev}{next}</div>
</article></main>
</div>
</body>
</html>
"""


def _navlinks(active: str) -> str:
    """Nav order: Home, the illustrated extra pages, then the numbered series."""
    links = [f'<a href="index.html" class="{"active" if active == "README.md" else ""}">Home</a>']
    for name, title in EXTRA_HTML:
        links.append(f'<a href="{name}" class="{"active" if active == name else ""}">{title}</a>')
    for md, title in PAGES[1:]:
        links.append(f'<a href="{out_name(md)}" class="{"active" if md == active else ""}">{title}</a>')
    return "\n".join(links)


def build() -> None:
    SITE_DIR.mkdir(exist_ok=True)
    # Copy hand-authored rich HTML pages & companion JSON packets verbatim.
    for name in [n for n, _ in EXTRA_HTML] + list(AUX_ASSETS):
        src = _src(name)
        if src.exists():
            (SITE_DIR / name).write_text(src.read_text())
    navlinks_for = _navlinks
    for idx, (md, title) in enumerate(PAGES):
        src = _src(md)
        if not src.exists():
            continue
        body = markdown_to_html(src.read_text(), diagram_html=PAGE_DIAGRAMS.get(md, ""))
        prev_html = ""
        next_html = ""
        if idx > 0:
            pmd, ptitle = PAGES[idx - 1]
            prev_html = f'<a href="{out_name(pmd)}">&larr; {ptitle}</a>'
        else:
            prev_html = "<span></span>"
        if idx < len(PAGES) - 1:
            nmd, ntitle = PAGES[idx + 1]
            next_html = f'<a href="{out_name(nmd)}">{ntitle} &rarr;</a>'
        else:
            next_html = "<span></span>"
        page = PAGE_TEMPLATE.format(
            title=title if md != "README.md" else "Unified Hub: Sovereign Agent OS (v1 → v7) & 2026 LLM Lab",
            navlinks=navlinks_for(md),
            body=body,
            prev=prev_html,
            next=next_html,
        )
        (SITE_DIR / out_name(md)).write_text(page)
    aux_built = 0
    for md, title in AUX_PAGES:
        src = _src(md)
        if not src.exists():
            continue
        body = markdown_to_html(src.read_text(), diagram_html=PAGE_DIAGRAMS.get(md, ""))
        page = PAGE_TEMPLATE.format(
            title=title,
            navlinks=navlinks_for(md),
            body=body,
            prev='<a href="index.html">&larr; Back to Hub</a>',
            next="<span></span>",
        )
        (SITE_DIR / out_name(md)).write_text(page)
        aux_built += 1
    # Generate complete categorized Writeups & Reports directory page
    groups = [
        ("Flagship Whitepapers & UX Guides", [
            ("field-atlas-commercial-whitepaper.md", "7-Field Atlas & 3–5 Year Commercial Whitepaper"),
            ("ux-as-whitepaper.md", "UX as Whitepaper (Day-to-Day Guide)"),
            ("sovereign-agent-os-whitepaper.md", "Sovereign Agent OS Unified Whitepaper (v1 → v7)"),
            ("architecture-review.md", "Safe-HPO Architecture Review & ADRs"),
            ("epoch3-north-star-edg-and-latent-context-review.md", "Epoch 3 North Star Synthesis (HarnessMM × MIT CSAIL)"),
        ]),
        ("Empirical Benchmark Reports (v1 → v7 + Security + RLVR + Latent Context)", [
            ("epoch3_benchmark.md", "Epoch 3 Dual-Channel Benchmark (-90.62% tokens, $0.0255/Pass^3_safe)"),
            ("activation_context_benchmark.md", "Frozen-Backbone Activation Contexts (+39.59 pp, 129.83x speedup)"),
            ("sensemaking_benchmark.md", "Human Sense-Making Benchmark (2.45x fold, 100% Top-3 recall)"),
            ("two_level_router_benchmark.md", "v4 2-Level Hierarchical Router (-85.06% cost, 0 SLA breaches)"),
            ("agentsec_bench_report.md", "AgentSec-Bench 12-Class Security Benchmark (12/12 blocked)"),
            ("rlvr_harness_ablation_report.md", "RLVR / GRPO Harness Ablation Report"),
            ("sovereign_os_v3_multi_agent_benchmark.md", "v3 Multi-Agent Shared-Bus Benchmark"),
            ("sovereign_os_v2_benchmark_report.md", "v2 Sovereign OS Benchmark"),
            ("zero_tax_benchmark_report.md", "v1 Zero-Tax Harness Benchmark"),
        ]),
        ("2026 Frontier Paper Reviews, Surveys & Validated MML Briefs", [
            ("startups-and-oss-harnesses-2026-survey-review.md", "2026 Startups & Open-Source Harnesses Survey"),
            ("frontier-2026-hpo-hase-qd-review.md", "Frontier 2026 HPO / HASE / QD Review"),
            ("self-evolving-harness-papers-review.md", "Self-Evolving Harness Papers Review"),
            ("visual-guide-to-agent-harnesses-review.md", "Review · Visual Guide to Agent Harnesses"),
            ("freehand-bitter-lesson-2612.02442-review.md", "Review · Freehand & Bitter Lesson (2612.02442)"),
            ("harness-engineering-eleven-systems-2609.00006-review.md", "Review · Eleven Harness Systems (2609.00006)"),
            ("harnesstax-coding-agents-2612.05657-review.md", "Review · Harness Tax (2612.05657)"),
            ("shellbench-models-vs-harness-2611.32946-review.md", "Review · ShellBench Models vs Harness (2611.32946)"),
            ("metaharness-routing-retort-cockcroft-2026-review.md", "Review · MetaHarness Routing + Retort"),
            ("harnessmm-recursive-efficiency-2610.32813-mml.md", "MML Brief · HarnessMM Zero-Callback (2610.32813)"),
            ("programmable-latent-context-2612.15697-mml.md", "MML Brief · Programmable Latent Context (2612.15697)"),
            ("01-coding-agents-mml.md", "MML Brief 01 · Coding Agents"),
            ("02-model-architecture-mml.md", "MML Brief 02 · Model Architecture"),
            ("03-inference-memory-mml.md", "MML Brief 03 · Inference & Memory"),
            ("04-training-checkers-rlvr-mml.md", "MML Brief 04 · Training with Checkers"),
            ("05-safety-evals-mml.md", "MML Brief 05 · Safety & Evals"),
            ("06-human-sensemaking-mml.md", "MML Brief 06 · Human Sense-Making"),
            ("07-finance-governance-mml.md", "MML Brief 07 · Finance Governance"),
        ]),
        ("Design Roadmaps & 8-Part Plain-English LLM Lab Series", [
            ("end-to-end-goal.md", "Design · End-to-End Harness Goal"),
            ("end-to-end-execution-plan.md", "Design · End-to-End Execution Plan"),
            ("implementation-roadmap.md", "Design · Implementation Roadmap"),
            ("v1-roadmap-alignment.md", "Design · v1 Roadmap Alignment"),
            ("01-why-this-lab-exists.md", "Lab 01 · Why This Lab Exists"),
            ("02-how-the-benchmark-works.md", "Lab 02 · How the Benchmark Works"),
            ("03-retrieval-grep-vs-vector.md", "Lab 03 · Retrieval: Grep vs Vector"),
            ("04-context-delivery.md", "Lab 04 · Context Delivery"),
            ("05-repo-instructions.md", "Lab 05 · Repo Instructions"),
            ("06-verifier-and-bluffing.md", "Lab 06 · The Verifier"),
            ("07-test-time-scaling.md", "Lab 07 · Test-Time Scaling"),
            ("08-putting-it-together.md", "Lab 08 · Putting It Together"),
        ]),
    ]
    idx_parts = [
        "<h1>Complete Writeups &amp; Research Archive</h1>",
        "<p>Every whitepaper, empirical benchmark report, frontier survey, MML brief, and lab essay in this repository — rendered end-to-end in the same <strong>Sense-to-Silicon Coffee &amp; Cream</strong> architectural sheet style with handcrafted 2.5D SVG diagrams.</p>",
    ]
    for heading, items in groups:
        idx_parts.append(f"<h2>{html.escape(heading)}</h2><ul>")
        for md, label in items:
            idx_parts.append(f'<li><a href="{out_name(md)}">{html.escape(label)}</a></li>')
        idx_parts.append("</ul>")
    (SITE_DIR / "writeups-index.html").write_text(
        PAGE_TEMPLATE.format(
            title="All Writeups & Research Reports — Sovereign Agent OS",
            navlinks=navlinks_for("writeups-index.html"),
            body="\n".join(idx_parts),
            prev='<a href="index.html">&larr; Back to Hub</a>',
            next="<span></span>",
        )
    )
    print(f"built {len(PAGES)} primary + {aux_built} companion pages + writeups-index.html into {SITE_DIR}")


def serve(port: int = 8000) -> None:
    handler = partial(SimpleHTTPRequestHandler, directory=str(SITE_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"serving blog at http://localhost:{port}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="serve after building")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    build()
    if args.serve:
        serve(args.port)
