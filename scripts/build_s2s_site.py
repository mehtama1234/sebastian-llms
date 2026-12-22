#!/usr/bin/env python3
"""Build the Sense-to-Silicon Coffee-Cream Editorial HTML Site for sebastian-llms.

Converts all LLM Lab blog chapters, Harness Design MML briefs & deep reviews,
9 measured benchmark result reports, and topic architecture docs into CSP-safe,
zero-inline-style coffee-cream HTML pages with bundled Fraunces / Source Serif 4 /
IBM Plex Sans Condensed fonts and custom 2.5D isometric architectural plates on
EVERY page.

Run from sebastian-llms root:
    python3 scripts/build_s2s_site.py
"""
from __future__ import annotations

import datetime as dt
import html
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
RS_ASSETS = Path("/home/antigravity/mehtama1234/research-signals/portal")


def esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def git_info() -> tuple[str, str]:
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    return sha, dt.date.today().isoformat()


def _inline_md(text: str) -> str:
    s = esc(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*\n]+?)\*", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
    # Strip any stray unmatched double asterisks
    s = s.replace("**", "")
    return s


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    in_ul = False
    in_ol = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < n:
        line = lines[i].strip()
        if line.startswith("```"):
            close_lists()
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(esc(lines[i]))
                i += 1
            out.append("<pre><code>" + "\n".join(buf) + "</code></pre>")
            i += 1
            continue
        if line.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append("<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in cells) + "</tr>")
                i += 1
            th = "".join(f"<th>{_inline_md(h)}</th>" for h in headers)
            out.append(f'<div class="table-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
            continue
        if not line:
            close_lists()
            i += 1
            continue
        if line.startswith("# "):
            close_lists()
            i += 1
            continue
        if line.startswith("##### "):
            close_lists()
            out.append(f"<h4>{_inline_md(line[6:].strip())}</h4>")
            i += 1
            continue
        if line.startswith("#### "):
            close_lists()
            out.append(f"<h4>{_inline_md(line[5:].strip())}</h4>")
            i += 1
            continue
        if line.startswith("### "):
            close_lists()
            out.append(f"<h3>{_inline_md(line[4:].strip())}</h3>")
            i += 1
            continue
        if line.startswith("## "):
            close_lists()
            out.append(f"<h2>{_inline_md(line[3:].strip())}</h2>")
            i += 1
            continue
        if line.startswith("> "):
            close_lists()
            out.append(f'<div class="caveat-box">{_inline_md(line[2:].strip())}</div>')
            i += 1
            continue
        if re.match(r"^[-*]\s+", line):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline_md(re.sub(r'^[-*]\s+', '', line))}</li>")
            i += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline_md(re.sub(r'^\d+\.\s+', '', line))}</li>")
            i += 1
            continue
        if line in ("---", "***"):
            close_lists()
            out.append("<hr>")
            i += 1
            continue
        close_lists()
        out.append(f"<p>{_inline_md(line)}</p>")
        i += 1
    close_lists()
    return "\n".join(out)


def first_heading(md_path: Path) -> str:
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return md_path.stem.replace("-", " ").replace("_", " ").title()


def _iso(x: float, y: float, z: float) -> tuple[float, float]:
    cos, sin = math.cos(math.pi / 6), math.sin(math.pi / 6)
    return (x - y) * cos, (x + y) * sin - z


def _pts(ps: list[tuple[float, float]]) -> str:
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in ps)


def svg_25d_pillars(blog_n: int, harness_n: int, bench_n: int, labs_n: int, sha: str, today: str) -> str:
    items = [
        ("Harness Briefs & Reviews", harness_n, "iso-focus"),
        ("Measured Benchmark Reports", bench_n, "iso-warm"),
        ("LLM Lab Blog Chapters", blog_n, "iso-warm"),
        ("Engineering Labs & Docs", labs_n, "iso-sand"),
    ]
    top = max(c for _, c, _ in items) or 1
    w = d = 50.0
    step = 74.0
    shapes: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    leaders: list[tuple[int, bool, float, float]] = []
    for i, (lbl, cnt, cls) in reversed(list(enumerate(items))):
        y0 = -i * step
        h = 26.0 + 115.0 * math.sqrt(cnt / top)
        corners = [(0.0, y0), (w, y0), (w, y0 + d), (0.0, y0 + d)]
        xs += [_iso(x, y, z)[0] for x, y in corners for z in (0.0, h)]
        ys += [_iso(x, y, z)[1] for x, y in corners for z in (0.0, h)]
        shapes.append(
            f'<g class="iso {cls}"><title>{esc(lbl)}: {cnt} pages</title>'
            f'<polygon class="iso-l" points="{_pts([_iso(0,y0+d,0),_iso(w,y0+d,0),_iso(w,y0+d,h),_iso(0,y0+d,h)])}"/>'
            f'<polygon class="iso-r" points="{_pts([_iso(w,y0,0),_iso(w,y0+d,0),_iso(w,y0+d,h),_iso(w,y0,h)])}"/>'
            f'<polygon class="iso-t" points="{_pts([_iso(0,y0,h),_iso(w,y0,h),_iso(w,y0+d,h),_iso(0,y0+d,h)])}"/></g>'
        )
        fx, fy = _iso(w, y0 + d, 0.0)
        leaders.append((i + 1, i == 0, fx, fy))
    key_y = max(ys) + 48.0
    for num, focus, fx, fy in leaders:
        shapes.append(
            f'<line class="iso-leader" x1="{fx:.1f}" y1="{fy+4:.1f}" x2="{fx:.1f}" y2="{key_y-21:.1f}"/>'
            f'<circle class="iso-key{" iso-key-focus" if focus else ""}" cx="{fx:.1f}" cy="{key_y:.1f}" r="21"/>'
            f'<text class="iso-keyt{" iso-keyt-focus" if focus else ""}" x="{fx:.1f}" y="{key_y+10:.1f}" text-anchor="middle">{num}</text>'
        )
    x0, y0 = min(xs) - 28.0, min(ys) - 20.0
    vw, vh = max(xs) + 28.0 - x0, key_y + 30.0 - y0
    total = blog_n + harness_n + bench_n + labs_n
    return (
        '<figure class="s2s-plate">'
        f'<table class="s2s-titleblock" aria-label="Sebastian-LLMs drawing plate">'
        f'<tr><th>DWG</th><td>SLLM-ATLAS-2.5D</td><th>REV</th><td>{esc(sha)}</td></tr>'
        f'<tr><th>SCALE</th><td>height ∝ √pages ({total} docs)</td><th>DATE</th><td>{esc(today)}</td></tr></table>'
        f'<svg class="iso-plate-svg" viewBox="{x0:.0f} {y0:.0f} {vw:.0f} {vh:.0f}" role="img" aria-label="2.5D isometric model of sebastian-llms editorial pages">'
        + "".join(shapes)
        + "</svg>"
        f'<figcaption class="s2s-caption">FIG. 1 — 2.5D scale model: #1 Rust = Harness Briefs ({harness_n}) · #2 Latte = Benchmark Findings ({bench_n}) · #3 Latte = LLM Lab Blog ({blog_n}) · #4 Cream = Labs &amp; Guides ({labs_n}).</figcaption>'
        "</figure>"
    )


def svg_25d_tier_plate(dwg_id: str, title: str, caption: str, focus_idx: int = 0) -> str:
    """Content-matched handcrafted 2.5D coffee-cream architectural illustration (rare rust focal accent)."""
    def box(x0: float, y0: float, z0: float, w: float, d: float, h: float, cls: str, tip: str) -> str:
        left = [_iso(x0, y0 + d, z0), _iso(x0 + w, y0 + d, z0), _iso(x0 + w, y0 + d, z0 + h), _iso(x0, y0 + d, z0 + h)]
        right = [_iso(x0 + w, y0, z0), _iso(x0 + w, y0 + d, z0), _iso(x0 + w, y0 + d, z0 + h), _iso(x0 + w, y0, z0 + h)]
        top = [_iso(x0, y0, z0 + h), _iso(x0 + w, y0, z0 + h), _iso(x0 + w, y0 + d, z0 + h), _iso(x0, y0 + d, z0 + h)]
        return (
            f'<g class="iso {cls}"><title>{esc(tip)}</title>'
            f'<polygon class="iso-l" points="{_pts(left)}"/>'
            f'<polygon class="iso-r" points="{_pts(right)}"/>'
            f'<polygon class="iso-t" points="{_pts(top)}"/></g>'
        )

    low = (dwg_id + " " + title).lower()
    if dwg_id.startswith("SLLM-WP"):
        # 5-Rung Why-Ladder staircase (cream -> latte -> rust limit -> espresso -> warm)
        body = (
            box(0, 18, 0, 26, 36, 22, "iso-sand", "Rung 1: What Changed")
            + box(32, 18, 0, 26, 36, 42, "iso-warm", "Rung 2: Immediate Cause")
            + box(64, 18, 0, 26, 36, 68, "iso-focus", "Rung 3: Fundamental Limit")
            + box(96, 18, 0, 26, 36, 86, "iso-espresso", "Rung 4: Simple Picture")
            + box(128, 18, 0, 26, 36, 102, "iso-warm", "Rung 5: Disproof Test")
        )
    elif dwg_id.startswith("SLLM-CH"):
        # 8-chapter progressive track highlighting active chapter
        ch_num = int(re.sub(r"[^0-9]", "", dwg_id[7:9]) or "1")
        body = ""
        for k in range(1, 9):
            cls = "iso-focus" if k == ch_num else ("iso-espresso" if k < ch_num else "iso-sand")
            body += box((k - 1) * 22, 20, 0, 18, 38, 22 + k * 9, cls, f"Chapter {k}")
    elif dwg_id.startswith("SLLM-BM"):
        # Measured ablation twin-column prism (baseline cream vs verified espresso/rust)
        body = (
            box(0, 0, 0, 166, 88, 10, "iso-sand", "Deterministic benchmark bed")
            + box(22, 22, 10, 44, 44, 44, "iso-warm", "Baseline configuration")
            + box(94, 22, 10, 44, 44, 88, "iso-focus", "Verified harness / candidate")
        )
    elif any(k in low for k in ("attention", "kv", "deepseek", "qwen", "inference", "latent", "activation")):
        # 2.5D stacked memory + tiled compute silicon package
        body = (
            box(0, 0, 0, 166, 92, 12, "iso-sand", "Silicon substrate")
            + box(14, 18, 12, 30, 56, 54, "iso-warm", "KV / HBM memory stack")
            + box(56, 18, 12, 54, 56, 30, "iso-espresso", "Frozen backbone compute")
            + box(66, 26, 42, 34, 40, 18, "iso-focus", "Tiled SRAM / latent context")
            + box(122, 18, 12, 30, 56, 54, "iso-warm", "KV / HBM memory stack")
        )
    elif any(k in low for k in ("sandbox", "safe", "eval", "sec", "coding")):
        # 2.5D sandboxed containment vault with outer policy wall & inner verified core
        body = (
            box(10, 10, 0, 140, 82, 12, "iso-sand", "Isolated container floor")
            + box(18, 18, 12, 124, 12, 54, "iso-espresso", "Policy containment wall")
            + box(52, 36, 12, 56, 38, 42, "iso-warm", "Sandboxed agent workspace")
            + box(68, 44, 54, 24, 22, 22, "iso-focus", "Hard-gated verifier")
        )
    else:
        # 2.5D harness verification gate pipeline
        body = (
            box(0, 20, 0, 38, 44, 40, "iso-sand", "Model proposal")
            + box(46, 26, 0, 14, 32, 72, "iso-espresso", "Policy & schema gate")
            + box(68, 20, 0, 38, 44, 54, "iso-warm", "Bounded repair step")
            + box(114, 26, 0, 14, 32, 82, "iso-focus", "Deterministic replay check")
            + box(136, 20, 0, 34, 44, 64, "iso-sand", "Audited output")
        )

    return (
        '<figure class="s2s-plate">'
        f'<table class="s2s-titleblock" aria-label="{esc(title)} plate">'
        f'<tr><th>DWG</th><td>{esc(dwg_id)}</td><th>SUBJECT</th><td>{esc(title[:48])}</td></tr></table>'
        '<svg class="iso-plate-svg" viewBox="-98 -116 286 218" role="img" aria-label="Handcrafted 2.5D architectural diagram">'
        f"{body}</svg>"
        f'<figcaption class="s2s-caption">{esc(caption)}</figcaption>'
        "</figure>"
    )


def shell(title: str, body: str, active: str, sha: str, today: str) -> str:
    nav = [
        ("index.html", "Overview", "index"),
        ("blog-01-why-this-lab-exists.html", "LLM Lab Blog", "blog"),
        ("index.html#benchmarks", "Benchmarks (9)", "bench"),
        ("index.html#harness", "Harness Briefs", "harness"),
        ("index.html#labs", "Labs", "labs"),
    ]
    links = "".join(
        f'<a href="{href}"{" class=\"active\"" if key == active else ""}>{esc(lbl)}</a>'
        for href, lbl, key in nav
    )
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:;">
  <title>{esc(title)} — Sebastian LLMs</title>
  <link rel="icon" href="data:,">
  <link rel="stylesheet" href="signal-desk-ui/fonts.css">
  <link rel="stylesheet" href="portal.css">
</head>
<body>
  <a class="skip-link" href="#main">Skip to content</a>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="index.html">Sebastian LLMs · Signal Desk</a>
      <nav class="nav-links" aria-label="Primary">
        {links}
        <button id="theme-toggle" class="theme-toggle" type="button" aria-pressed="false">Theme</button>
      </nav>
    </div>
  </header>
  <main id="main">{body}</main>
  <footer class="site-footer">
    <div class="container">
      <p>Generated from mehtama1234/sebastian-llms at commit {esc(sha)} on {esc(today)}.</p>
      <p>Sense-to-Silicon coffee-cream editorial edition. Drafts follow the 5-Rung Why-Ladder + MML plain-language standard.</p>
    </div>
  </footer>
  <script src="portal.js"></script>
</body>
</html>
"""


def build_all() -> int:
    sha, today = git_info()
    SITE.mkdir(parents=True, exist_ok=True)

    if (RS_ASSETS / "portal.css").is_file():
        shutil.copy2(RS_ASSETS / "portal.css", SITE / "portal.css")
        shutil.copy2(RS_ASSETS / "portal.js", SITE / "portal.js")
        src_ui = RS_ASSETS / "dist" / "signal-desk-ui"
        dst_ui = SITE / "signal-desk-ui"
        if dst_ui.exists():
            shutil.rmtree(dst_ui)
        shutil.copytree(src_ui, dst_ui)

    blog_files = sorted((ROOT / "blog" / "llm-lab").glob("*.md"))
    whitepaper_files = sorted(
        p for p in [
            ROOT / "topics" / "safe-hpo" / "docs" / "sovereign-agent-os-whitepaper.md",
            ROOT / "topics" / "safe-hpo" / "docs" / "field-atlas-commercial-whitepaper.md",
            ROOT / "topics" / "safe-hpo" / "docs" / "ux-as-whitepaper.md",
            *sorted((ROOT / "topics" / "safe-hpo" / "docs" / "mml-packets").glob("*.md")),
        ]
        if p.is_file()
    )
    harness_files = sorted((ROOT / "topics" / "harness-design").glob("*.md"))
    bench_files = sorted(
        list(ROOT.glob("topics/*/results/*.md"))
        + list((ROOT / "topics" / "coding-agents" / "v2" / "results").glob("*.md"))
    )
    lab_files = [
        p for p in [
            ROOT / "topics" / "safe-hpo" / "docs" / "architecture-review.md",
            ROOT / "topics" / "safe-hpo" / "README.md",
            ROOT / "topics" / "inference-systems-lab" / "README.md",
            ROOT / "topics" / "rlvr-grpo-lab" / "README.md",
            ROOT / "topics" / "qwen3-from-scratch" / "README.md",
            ROOT / "topics" / "qwen3-from-scratch" / "notes" / "qwen3-from-scratch-summary.md",
            ROOT / "topics" / "architecture-advances-2026" / "README.md",
            *sorted((ROOT / "topics" / "architecture-advances-2026" / "docs").glob("*.md")),
            *sorted((ROOT / "topics" / "coding-agents" / "notes").glob("*.md")),
            ROOT / "topics" / "llm-developments-2026" / "notes" / "llm-developments-2026-implementation-review.md",
            ROOT / "topics" / "llm-developments-2026" / "projects" / "experiment-findings.md",
        ]
        if p.is_file()
    ]

    wp_cards: list[str] = []
    for idx, p in enumerate(whitepaper_files):
        out_name = f"whitepaper-{p.stem}.html"
        title = first_heading(p)
        kind = "MML Plain-Language Packet" if "mml-packets" in p.parts else "Flagship Whitepaper"
        plate = svg_25d_tier_plate(
            f"SLLM-WP{idx+1:02d}-2.5D",
            title,
            f"FIG. — {kind} from {p.relative_to(ROOT)}: pinned evidence (cream) → 5-Rung Why-Ladder & MML gate (latte) → plain-English whitepaper (rust).",
            focus_idx=0,
        )
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">{kind} · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions"><a class="btn btn-primary" href="index.html#whitepapers">All Whitepapers &amp; MML Packets</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container">{plate}<article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "index", sha, today), encoding="utf-8", newline="\n")
        wp_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">{kind}</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Read Whitepaper</a></div></article>'
        )

    blog_cards: list[str] = []
    for idx, p in enumerate(blog_files):
        out_name = f"blog-{p.stem}.html"
        title = first_heading(p)
        prev_link = f'<a class="btn btn-secondary" href="blog-{blog_files[idx-1].stem}.html">← Previous Chapter</a>' if idx > 0 else ""
        next_link = f'<a class="btn btn-primary" href="blog-{blog_files[idx+1].stem}.html">Next Chapter →</a>' if idx + 1 < len(blog_files) else ""
        plate = svg_25d_tier_plate(
            f"SLLM-CH{idx+1:02d}-2.5D",
            title,
            f"FIG. — LLM Lab Chapter {idx+1} of {len(blog_files)}: pinned benchmark inputs (cream) → reproducible lab checks (latte) → plain-English takeaway (rust).",
            focus_idx=0,
        )
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">LLM Lab Blog · Chapter {idx + 1} of {len(blog_files)} · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions">{prev_link}{next_link}<a class="btn btn-secondary" href="index.html">Back to Hub</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container">{plate}<article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "blog", sha, today), encoding="utf-8", newline="\n")
        blog_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">Chapter {idx+1:02d}</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Read Chapter</a></div></article>'
        )

    bench_cards: list[str] = []
    for idx, p in enumerate(bench_files):
        parent_tag = "-".join(p.relative_to(ROOT).parts[1:-2]) or p.parent.parent.name
        out_name = f"bench-{parent_tag}-{p.stem}.html"
        title = first_heading(p)
        plate = svg_25d_tier_plate(
            f"SLLM-BM{idx+1:02d}-2.5D",
            title,
            f"FIG. — Measured benchmark finding from {p.relative_to(ROOT)} (Rust tier highlights the deterministic verifier & ablation check).",
            focus_idx=1,
        )
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">Measured Benchmark Report · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions"><a class="btn btn-primary" href="index.html#benchmarks">All {len(bench_files)} Benchmark Reports</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container">{plate}<article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "bench", sha, today), encoding="utf-8", newline="\n")
        bench_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">Benchmark Finding · {esc(parent_tag)}</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Inspect Report</a></div></article>'
        )

    harness_cards: list[str] = []
    for idx, p in enumerate(harness_files):
        out_name = f"harness-{p.stem}.html"
        title = first_heading(p)
        kind = "MML Plain-Language Brief" if p.name.endswith("-mml.md") else ("Deep Technical Review" if p.name.endswith("-review.md") else "Roadmap & Execution Spec")
        plate = svg_25d_tier_plate(
            f"SLLM-HD{idx+1:02d}-2.5D",
            title,
            f"FIG. — {kind} from {p.relative_to(ROOT)}: source paper (cream) → 5-Rung Why-Ladder & harness gate (latte) → plain-English synthesis (rust).",
            focus_idx=0,
        )
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">Harness Design · {kind} · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions"><a class="btn btn-primary" href="index.html#harness">All Harness Briefs</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container">{plate}<article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "harness", sha, today), encoding="utf-8", newline="\n")
        harness_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">{kind}</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Read Brief</a></div></article>'
        )

    lab_cards: list[str] = []
    for idx, p in enumerate(lab_files):
        slug = re.sub(r"[^a-z0-9]+", "-", str(p.relative_to(ROOT)).replace(".md", "").lower()).strip("-")
        out_name = f"lab-{slug}.html"
        title = first_heading(p)
        plate = svg_25d_tier_plate(
            f"SLLM-LB{idx+1:02d}-2.5D",
            title,
            f"FIG. — Engineering Lab & Deep Note for {p.relative_to(ROOT)} (Base: reproducible code & tests · Middle: deterministic harness · Top: findings).",
            focus_idx=2,
        )
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">Engineering Lab &amp; Deep Note · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions"><a class="btn btn-primary" href="index.html#labs">All Labs &amp; Notes</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container">{plate}<article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "labs", sha, today), encoding="utf-8", newline="\n")
        lab_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">Lab &amp; Deep Note</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Open Writeup</a></div></article>'
        )

    total_pages = 1 + len(whitepaper_files) + len(blog_files) + len(bench_files) + len(harness_files) + len(lab_files)
    index_body = f"""
    <section class="hero-espresso"><div class="container">
      <p class="eyebrow">Sebastian LLMs · Sense-to-Silicon Editorial Reader ({total_pages} Pages)</p>
      <h1>Every whitepaper, MML packet, benchmark report, blog chapter, and deep note — in one coffee-cream library.</h1>
      <p class="lead">End-to-end HTML conversion of all flagship writeups across Sovereign Agent OS, Harness Design, LLM Lab, Qwen3, RLVR, and 2026 Architecture Advances — with custom 2.5D architectural plates.</p>
      <div class="hero-actions">
        <a class="btn btn-primary" href="#whitepapers">Whitepapers &amp; 7 MML Packets ({len(whitepaper_files)})</a>
        <a class="btn btn-secondary" href="#benchmarks">Measured Benchmarks ({len(bench_files)})</a>
        <a class="btn btn-secondary" href="blog-01-why-this-lab-exists.html">8-Part LLM Lab Blog</a>
        <a class="btn btn-secondary" href="#harness">Harness Briefs ({len(harness_files)})</a>
      </div>
    </div></section>
    <section class="section"><div class="container">
      {svg_25d_pillars(len(blog_files), len(harness_files), len(bench_files), len(lab_files) + len(whitepaper_files), sha, today)}
      <h2 id="whitepapers">Flagship Whitepapers &amp; 7 MML Packets ({len(whitepaper_files)})</h2>
      <div class="domain-grid">{"".join(wp_cards)}</div>
      <h2 id="benchmarks">Measured Benchmark Findings ({len(bench_files)})</h2>
      <div class="domain-grid">{"".join(bench_cards)}</div>
      <h2 id="blog">8-Part LLM Lab Blog Series</h2>
      <div class="domain-grid">{"".join(blog_cards)}</div>
      <h2 id="harness">Harness Design Briefs, Reviews &amp; Roadmaps ({len(harness_files)})</h2>
      <div class="domain-grid">{"".join(harness_cards)}</div>
      <h2 id="labs">Engineering Labs &amp; Deep Architecture Notes ({len(lab_files)})</h2>
      <div class="domain-grid">{"".join(lab_cards)}</div>
    </div></section>
    """
    (SITE / "index.html").write_text(shell("Editorial Reader Hub", index_body, "index", sha, today), encoding="utf-8", newline="\n")
    print(f"Built {total_pages} coffee-cream 2.5D HTML pages in sebastian-llms/site/.")
    return 0


if __name__ == "__main__":
    sys.exit(build_all())
