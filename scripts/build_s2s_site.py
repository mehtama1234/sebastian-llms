#!/usr/bin/env python3
"""Build the Sense-to-Silicon Coffee-Cream Editorial HTML Site for sebastian-llms.

Converts all key Markdown blog chapters, harness-design MML briefs & deep reviews,
and topic architecture docs into CSP-safe, zero-inline-style coffee-cream HTML pages
with bundled Fraunces / Source Serif 4 / IBM Plex Sans Condensed fonts and a 2.5D
isometric architectural plate on site/index.html.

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
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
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
        if line.startswith("## "):
            close_lists()
            out.append(f"<h2>{_inline_md(line[3:].strip())}</h2>")
            i += 1
            continue
        if line.startswith("### "):
            close_lists()
            out.append(f"<h3>{_inline_md(line[4:].strip())}</h3>")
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
    return md_path.stem.replace("-", " ").title()


def svg_25d_pillars(blog_n: int, harness_n: int, labs_n: int, sha: str, today: str) -> str:
    cos, sin = math.cos(math.pi / 6), math.sin(math.pi / 6)

    def iso(x: float, y: float, z: float) -> tuple[float, float]:
        return (x - y) * cos, (x + y) * sin - z

    def pts(ps: list[tuple[float, float]]) -> str:
        return " ".join(f"{a:.1f},{b:.1f}" for a, b in ps)

    items = [
        ("Harness Briefs & Reviews", harness_n, "iso-focus"),
        ("LLM Lab Blog Chapters", blog_n, "iso-warm"),
        ("Engineering Labs & Docs", labs_n, "iso-sand"),
    ]
    top = max(c for _, c, _ in items) or 1
    w = d = 54.0
    step = 82.0
    shapes: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    leaders: list[tuple[int, bool, float, float]] = []
    for i, (lbl, cnt, cls) in reversed(list(enumerate(items))):
        y0 = -i * step
        h = 26.0 + 115.0 * math.sqrt(cnt / top)
        corners = [(0.0, y0), (w, y0), (w, y0 + d), (0.0, y0 + d)]
        xs += [iso(x, y, z)[0] for x, y in corners for z in (0.0, h)]
        ys += [iso(x, y, z)[1] for x, y in corners for z in (0.0, h)]
        shapes.append(
            f'<g class="iso {cls}"><title>{esc(lbl)}: {cnt} pages</title>'
            f'<polygon class="iso-l" points="{pts([iso(0,y0+d,0),iso(w,y0+d,0),iso(w,y0+d,h),iso(0,y0+d,h)])}"/>'
            f'<polygon class="iso-r" points="{pts([iso(w,y0,0),iso(w,y0+d,0),iso(w,y0+d,h),iso(w,y0,h)])}"/>'
            f'<polygon class="iso-t" points="{pts([iso(0,y0,h),iso(w,y0,h),iso(w,y0+d,h),iso(0,y0+d,h)])}"/></g>'
        )
        fx, fy = iso(w, y0 + d, 0.0)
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
    return (
        '<figure class="s2s-plate">'
        f'<table class="s2s-titleblock" aria-label="Sebastian-LLMs drawing plate">'
        f'<tr><th>DWG</th><td>SLLM-READER-2.5D</td><th>REV</th><td>{esc(sha)}</td></tr>'
        f'<tr><th>SCALE</th><td>height ∝ √docs ({blog_n + harness_n + labs_n} pages)</td><th>DATE</th><td>{esc(today)}</td></tr></table>'
        f'<svg class="iso-plate-svg" viewBox="{x0:.0f} {y0:.0f} {vw:.0f} {vh:.0f}" role="img" aria-label="2.5D isometric model of sebastian-llms editorial pages">'
        + "".join(shapes)
        + "</svg>"
        f'<figcaption class="s2s-caption">FIG. 1 — 2.5D scale model of converted editorial pages: #1 Rust = Harness Design Briefs &amp; Reviews ({harness_n}) · #2 Latte = LLM Lab Blog ({blog_n}) · #3 Cream = Engineering Labs &amp; Reviews ({labs_n}).</figcaption>'
        "</figure>"
    )


def shell(title: str, body: str, active: str, sha: str, today: str) -> str:
    nav = [
        ("index.html", "Overview", "index"),
        ("blog-01-why-this-lab-exists.html", "LLM Lab Blog", "blog"),
        ("#harness", "Harness Briefs", "harness"),
        ("#labs", "Labs & Dashboards", "labs"),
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

    # Copy exact Sense-to-Silicon coffee-cream CSS, JS, and bundled fonts
    if (RS_ASSETS / "portal.css").is_file():
        shutil.copy2(RS_ASSETS / "portal.css", SITE / "portal.css")
        shutil.copy2(RS_ASSETS / "portal.js", SITE / "portal.js")
        src_ui = RS_ASSETS / "dist" / "signal-desk-ui"
        dst_ui = SITE / "signal-desk-ui"
        if dst_ui.exists():
            shutil.rmtree(dst_ui)
        shutil.copytree(src_ui, dst_ui)

    blog_files = sorted((ROOT / "blog" / "llm-lab").glob("*.md"))
    harness_files = sorted(
        p for p in (ROOT / "topics" / "harness-design").glob("*.md")
        if p.name.endswith("-mml.md") or p.name.endswith("-review.md")
    )
    lab_files = [
        ROOT / "topics" / "safe-hpo" / "docs" / "architecture-review.md",
        ROOT / "topics" / "safe-hpo" / "README.md",
        ROOT / "topics" / "inference-systems-lab" / "README.md",
        ROOT / "topics" / "rlvr-grpo-lab" / "README.md",
        ROOT / "topics" / "qwen3-from-scratch" / "README.md",
        ROOT / "topics" / "architecture-advances-2026" / "README.md",
    ]
    lab_files = [p for p in lab_files if p.is_file()]

    blog_cards: list[str] = []
    for idx, p in enumerate(blog_files):
        out_name = f"blog-{p.stem}.html"
        title = first_heading(p)
        prev_link = f'<a class="btn btn-secondary" href="blog-{blog_files[idx-1].stem}.html">← Previous Chapter</a>' if idx > 0 else ""
        next_link = f'<a class="btn btn-primary" href="blog-{blog_files[idx+1].stem}.html">Next Chapter →</a>' if idx + 1 < len(blog_files) else ""
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">LLM Lab Blog · Chapter {idx + 1} of {len(blog_files)} · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions">{prev_link}{next_link}<a class="btn btn-secondary" href="index.html">Back to Hub</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container"><article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "blog", sha, today), encoding="utf-8", newline="\n")
        blog_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">Chapter {idx+1:02d}</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Read Chapter</a></div></article>'
        )

    harness_cards: list[str] = []
    for p in harness_files:
        out_name = f"harness-{p.stem}.html"
        title = first_heading(p)
        kind = "MML Plain-Language Brief" if p.name.endswith("-mml.md") else "Deep Technical Review"
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">Harness Design · {kind} · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions"><a class="btn btn-primary" href="index.html#harness">All Harness Briefs</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container"><article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "harness", sha, today), encoding="utf-8", newline="\n")
        harness_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">{kind}</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Read Brief</a></div></article>'
        )

    lab_cards: list[str] = []
    for p in lab_files:
        slug = str(p.relative_to(ROOT)).replace("/", "-").replace(".md", "").lower()
        out_name = f"lab-{slug}.html"
        title = first_heading(p)
        body = f"""
        <section class="hero-paper"><div class="container">
          <p class="eyebrow">Engineering Lab &amp; Architecture · <code>{esc(p.relative_to(ROOT))}</code></p>
          <h1>{esc(title)}</h1>
          <div class="hero-actions"><a class="btn btn-primary" href="index.html#labs">All Labs</a><button id="wp-print-btn" type="button" class="btn btn-secondary">Print / PDF</button></div>
        </div></section>
        <section class="section"><div class="container"><article class="wp-chapter">{md_to_html(p.read_text(encoding='utf-8'))}</article></div></section>
        """
        (SITE / out_name).write_text(shell(title, body, "labs", sha, today), encoding="utf-8", newline="\n")
        lab_cards.append(
            f'<article class="domain-card"><div><p class="eyebrow">Lab &amp; Spec</p><h3><a href="{esc(out_name)}">{esc(title)}</a></h3><p class="domain-meta"><code>{esc(p.relative_to(ROOT))}</code></p></div>'
            f'<div class="hero-actions"><a class="btn btn-primary" href="{esc(out_name)}">Open Guide</a></div></article>'
        )

    total_pages = 1 + len(blog_files) + len(harness_files) + len(lab_files)
    index_body = f"""
    <section class="hero-espresso"><div class="container">
      <p class="eyebrow">Sebastian LLMs · Sense-to-Silicon Editorial Reader</p>
      <h1>From-scratch LLM systems, agent harnesses, and verifiable labs — in plain coffee-cream prose.</h1>
      <p class="lead">Every Markdown blog chapter, Harness Design MML brief, deep paper review, and Sovereign OS architecture note rendered into one clean, printable editorial library.</p>
      <div class="hero-actions">
        <a class="btn btn-primary" href="blog-01-why-this-lab-exists.html">Start 8-Part LLM Lab Blog</a>
        <a class="btn btn-secondary" href="#harness">Browse {len(harness_files)} Harness Briefs</a>
        <a class="btn btn-secondary" href="#labs">Labs &amp; Interactive Dashboards</a>
      </div>
    </div></section>
    <section class="section"><div class="container">
      {svg_25d_pillars(len(blog_files), len(harness_files), len(lab_files), sha, today)}
      <h2 id="blog">8-Part LLM Lab Blog Series</h2>
      <div class="domain-grid">{"".join(blog_cards)}</div>
      <h2 id="harness">Harness Design MML Briefs &amp; Deep Reviews ({len(harness_files)})</h2>
      <div class="domain-grid">{"".join(harness_cards)}</div>
      <h2 id="labs">Engineering Labs &amp; Architecture Guides ({len(lab_files)})</h2>
      <div class="domain-grid">{"".join(lab_cards)}</div>
    </div></section>
    """
    (SITE / "index.html").write_text(shell("Editorial Reader Hub", index_body, "index", sha, today), encoding="utf-8", newline="\n")
    print(f"Built {total_pages} coffee-cream HTML pages in sebastian-llms/site/.")
    return 0


if __name__ == "__main__":
    sys.exit(build_all())
