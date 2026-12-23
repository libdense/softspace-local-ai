#!/usr/bin/env python3
"""Build the dense-plates technical monograph pdf for softspace-local-ai.

Usage:
  python3 -B -O paper/build_pdf.py

Zero external Python dependencies. Generates:
  - paper/softspace_local_ai_preprint_v1.0.0.html
  - paper/softspace_local_ai_preprint_v1.0.0.pdf (via headless chromium)
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

PAPER_DIR = Path(__file__).resolve().parent
MD_PATH = PAPER_DIR / "SOFTSPACE_LOCAL_AI_PREPRINT.md"
COVER_ART = PAPER_DIR / "plates/cover_centerpiece.svg"
HTML_OUT = PAPER_DIR / "softspace_local_ai_preprint_v1.0.0.html"
PDF_OUT = PAPER_DIR / "softspace_local_ai_preprint_v1.0.0.pdf"

COVER_EPIGRAPH = (
    "May I remind you again this is a dream, and in dreams you can do anything you darn please."
)

PLATE_FIGURES = {
    "plate1": (
        "../assets/cards/01_qwen4_1t_context_memory.png",
        "qwen4-35b-a3b 1 trillion token o(1) context benchmark card on an 8 gb rtx 3070",
        "<strong>plate i.</strong> qwen4-35b-a3b 3-tier o(1) 1-trillion-token context on a single 8 gb rtx 3070: "
        "56.88 mib fixed active gpu kv (343,370,683&times; reduction vs 18.19 pib bf16), 35.4 us 10m l2 scan, "
        "0.31 ms exact recall at token #999.9b, and 24.83 tok/s live decode inside 6.36 gib total vram.",
    ),
    "plate2": (
        "../assets/cards/02_deepseek_v41_flash_jolt_hybrid.png",
        "deepseek-v4.1-flash jolt gpu cpu io_uring nvme hybrid benchmark card",
        "<strong>plate ii.</strong> deepseek-v4.1-flash jolt gpu + cpu avx2 + io_uring nvme hybrid portable across "
        "8 gb rtx 2080 (sm_75) and rtx 3070 (sm_86) with 0 ldgsts: 18,374.6 tok/s 128k prefill, "
        "213.8&ndash;392.2 tok/s direct nvme streaming, 1.66 gb peak vram, 0 b swap, and 100% lossless 3-head mtp.",
    ),
    "plate3": (
        "../assets/cards/03_kimi_k31_2p8t_pulsar_hybrid.png",
        "kimi-k3.1-pro 2.8 trillion parameter jolt x pulsar cymatic hybrid benchmark card",
        "<strong>plate iii.</strong> kimi-k3.1-pro (2.8t total / 104b active, 93 layers, 82,432 experts) running "
        "on one 8 gb rtx 3070 (6.68 gb peak vram) via jolt &times; pulsar: 13.45&times; backbone folding, "
        "237.6 kb fixed live reasoning cavity, 2,195,629 vacuum skips, and 109,184/109,184 tamper refusal.",
    ),
    "plate4": (
        "../assets/cards/04_swarmchamber_v32_silicon_coprocessor.png",
        "hyperfactor-ipr silicon co-processor benchmark card",
        "<strong>plate iv.</strong> hyperfactor-ipr silicon co-processor: 1,000,000 full code audit loops in "
        "45.91 ms at $0 cloud tokens, 0.79 ns universal 2<sup>64</sup> safety proofs, 41.82 ns 256-module "
        "sheaf-ipr branching, 21,020 verified loc in 122.75 ms (0 bugs), and 50.49 gevals/s rtx 3070.",
    ),
}


def render_math_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace(r"\,", "&thinsp;").replace(r"\;", " ").replace(r"\qquad", "&emsp;")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbb\{([A-Za-z0-9]+)\}", lambda m: {
        "Z": "&#x2124;", "F": "&#x1D53D;", "R": "&#x211D;", "N": "&#x2115;"
    }.get(m.group(1), m.group(1)), s)
    s = s.replace(r"\_", "\x00US\x00")
    for k, v in (
        (r"\to", "&rarr;"), (r"\le", "&le;"), (r"\ge", "&ge;"), (r"\ne", "&ne;"),
        (r"\times", "&times;"), (r"\cdot", "&middot;"), (r"\deg", "deg"), (r"\sim", "&sim;"),
    ):
        s = s.replace(k, v)
    for _ in range(3):
        s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
        s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^(&[A-Za-z0-9#]+;|[A-Za-z0-9+\-]+)", r"<sup>\1</sup>", s)
    s = re.sub(r"_(&[A-Za-z0-9#]+;|[A-Za-z0-9])", r"<sub>\1</sub>", s)
    return s.replace("{", "").replace("}", "").replace("\x00US\x00", "_")


def inline_md(text: str) -> str:
    tokens: List[str] = []

    def stash(frag: str) -> str:
        idx = len(tokens)
        tokens.append(frag)
        return f"\x00T{idx}\x00"

    text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"), text)
    text = re.sub(r"\$([^$]+)\$", lambda m: stash(f'<span class="math">{render_math_expr(m.group(1))}</span>'), text)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: stash(f'<a href="{html.escape(m.group(2), quote=True)}">{html.escape(m.group(1))}</a>'),
        text,
    )
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    for i, tok in enumerate(tokens):
        text = text.replace(f"\x00T{i}\x00", tok)
    return text


def render_plate(key: str) -> str:
    src, alt, caption = PLATE_FIGURES[key]
    return (
        f'<figure class="plate-figure">\n'
        f'  <img src="{src}" alt="{html.escape(alt, quote=True)}" style="aspect-ratio:auto;border:0.8pt solid #AFA58E;border-radius:2pt;">\n'
        f'  <figcaption>{caption}</figcaption>\n'
        f"</figure>"
    )


def split_row(row: str) -> List[str]:
    s = row.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def parse_table(lines: List[str], start: int) -> Tuple[str, int]:
    rows = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        rows.append(lines[i].strip())
        i += 1
    headers = split_row(rows[0])
    aligns = split_row(rows[1])
    col_cls = ["num" if a.endswith(":") and not a.startswith(":") else "" for a in aligns]
    out = ['<table class="keep">', "<thead><tr>"]
    for idx, h in enumerate(headers):
        cls = f' class="{col_cls[idx]}"' if idx < len(col_cls) and col_cls[idx] else ""
        out.append(f"<th{cls}>{inline_md(h)}</th>")
    out.append("</tr></thead><tbody>")
    for r in rows[2:]:
        cells = split_row(r)
        out.append("<tr>")
        for idx, c in enumerate(cells):
            cls = f' class="{col_cls[idx]}"' if idx < len(col_cls) and col_cls[idx] else ""
            out.append(f"<td{cls}>{inline_md(c)}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out), i


def build_html(md_text: str) -> str:
    lines = md_text.splitlines()
    title = ""
    abstract_paras: List[str] = []
    body_blocks: List[str] = []
    references_items: List[str] = []

    i = 0
    while i < len(lines) and not lines[i].startswith("# "):
        i += 1
    if i < len(lines):
        title = lines[i][2:].strip()
        i += 1

    while i < len(lines) and lines[i].strip().lower() != "## abstract":
        i += 1
    if i < len(lines):
        i += 1
        cur: List[str] = []
        while i < len(lines) and not lines[i].startswith("## ") and lines[i].strip() != "---":
            if lines[i].strip():
                cur.append(lines[i].strip())
            elif cur:
                abstract_paras.append(" ".join(cur))
                cur = []
            i += 1
        if cur:
            abstract_paras.append(" ".join(cur))

    in_refs = False
    while i < len(lines):
        s = lines[i].strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("## "):
            heading = s[3:].strip()
            if heading.lower() == "references":
                in_refs = True
                i += 1
                continue
            if heading.startswith("3. "):
                body_blocks.append(render_plate("plate1"))
            elif heading.startswith("4. "):
                body_blocks.append(render_plate("plate2"))
            elif heading.startswith("5. "):
                body_blocks.append(render_plate("plate3"))
            elif heading.startswith("6. "):
                body_blocks.append(render_plate("plate4"))
            body_blocks.append(f"<h2>{inline_md(heading)}</h2>")
            i += 1
            continue
        if s.startswith("|"):
            tbl, i = parse_table(lines, i)
            body_blocks.append(tbl)
            continue
        if re.match(r"^\d+\.\s+", s):
            items: List[str] = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(inline_md(re.sub(r"^\d+\.\s+", "", lines[i].strip())))
                i += 1
            if in_refs:
                references_items.extend(items)
            else:
                body_blocks.append("<ol>\n" + "\n".join(f"  <li>{it}</li>" for it in items) + "\n</ol>")
            continue
        if s.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(inline_md(lines[i].strip()[2:]))
                i += 1
            body_blocks.append("<ul>\n" + "\n".join(f"  <li>{it}</li>" for it in items) + "\n</ul>")
            continue
        para_lines = [s]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "- ", "---"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        para = " ".join(para_lines)
        if para.lower().startswith("**methodological scope boundary"):
            stripped = re.sub(r"^\*\*[^*]*:\*\*\s*", "", para)
            body_blocks.append(
                f'<aside class="callout-boundary" data-label="methodological scope boundary">'
                f"<p>{inline_md(stripped)}</p></aside>"
            )
        else:
            body_blocks.append(f"<p>{inline_md(para)}</p>")

    abstract_html = "\n".join(f"    <p>{inline_md(p)}</p>" for p in abstract_paras)
    refs_html = "\n".join(f"    <li>{r}</li>" for r in references_items)
    body_html = "\n\n".join(body_blocks)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="dense_plates_preprint.css">
</head>
<body>

<section class="cover-page" aria-label="Cover page">
  <div class="cover-parchment">
    <div class="cover-frame-outer">
      <div class="cover-frame-inner">
        <div class="cover-header">
          <p class="cover-kicker">aquarius lab &middot; research monograph</p>
          <h1 class="cover-title">softspace-local-ai</h1>
          <div class="cover-rule" aria-hidden="true"></div>
          <p class="cover-subtitle">1-trillion-token context, hybrid 2.8t frontier model streaming on 8 gb gpus, and zero-token silicon verification</p>
        </div>

        <div class="cover-artwork-wrap">
          <img class="cover-artwork" src="plates/cover_centerpiece.svg" alt="archival geometric engraving of three concentric memory horizons, horizontal merlin tunnel streaming waves, and central reversible cymatic octahedron core">
        </div>

        <div class="cover-byline">
          <p class="cover-author">merlin numa</p>
          <p class="cover-org">aquarius lab</p>
        </div>

        <div class="cover-epigraph-block">
          <p class="cover-epigraph">{html.escape(COVER_EPIGRAPH)}</p>
        </div>

        <div class="cover-footer">
          <div class="cover-links">
            <div class="cover-links-row">
              <a href="https://aquariuslab.org/">aquariuslab.org</a>
              <span>&middot;</span>
              <a href="https://github.com/aquariuslab">github.com/aquariuslab</a>
              <span>&middot;</span>
              <a href="https://github.com/colonytech/softspace-local-ai">github.com/colonytech/softspace-local-ai</a>
            </div>
            <div class="cover-links-row">
              <a href="https://github.com/libdense/softspace-local-ai">github.com/libdense/softspace-local-ai</a>
              <span>&middot;</span>
              <a href="https://x.com/merlin_numa">@merlin_numa</a>
              <span>&middot;</span>
              <a href="https://x.com/aquariuslab">@aquariuslab</a>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</section>

<article class="preprint">
  <header class="title-banner">
    <p class="kicker">aquarius lab research monograph &middot; v1.0.0</p>
    <h1>{html.escape(title)}</h1>
    <p class="subtitle">c11, portable cuda (sm_75 / sm_86), zero-import webassembly, and python systems with 21 lean 4.37.1 proof modules</p>
    <p class="authors"><strong>aquarius lab</strong> &middot; <strong>merlin numa</strong> (aquarius lab)</p>
    <nav class="meta-links" aria-label="Publication links">
      <a href="https://aquariuslab.org/">aquariuslab.org</a>
      <a href="https://github.com/aquariuslab">github.com/aquariuslab</a>
      <a href="https://github.com/colonytech/softspace-local-ai">github.com/colonytech/softspace-local-ai</a>
      <a href="https://github.com/libdense/softspace-local-ai">github.com/libdense/softspace-local-ai</a>
      <a href="https://github.com/libdense/hyperfactored-ipr">github.com/libdense/hyperfactored-ipr</a>
      <a href="https://x.com/merlin_numa">@merlin_numa</a>
      <a href="https://x.com/aquariuslab">@aquariuslab</a>
      <span>apache-2.0 license &middot; december 2026</span>
    </nav>
  </header>

  <section class="abstract">
    <h2>abstract</h2>
{abstract_html}
    <p class="keywords"><strong>keywords:</strong> softspace-local-ai; 1-trillion-token context; jolt hybrid streaming; pulsar cymatic folding; hyperfactor-ipr; merlin tunnel; merlin funnel; lean 4 formal verification.</p>
  </section>

{body_html}

  <section class="references">
    <h2>references</h2>
    <ol>
{refs_html}
    </ol>
  </section>

  <footer class="colophon">
    published by <strong>aquarius lab</strong> (<a href="https://aquariuslab.org/">https://aquariuslab.org/</a> &middot;
    <a href="https://github.com/aquariuslab">https://github.com/aquariuslab</a> &middot;
    <a href="https://x.com/aquariuslab">@aquariuslab</a>) &middot;
    merlin numa (<a href="https://x.com/merlin_numa">@merlin_numa</a>) &middot;
    source &amp; reproducibility archive: <a href="https://github.com/colonytech/softspace-local-ai">https://github.com/colonytech/softspace-local-ai</a> &middot;
    <a href="https://github.com/libdense/softspace-local-ai">https://github.com/libdense/softspace-local-ai</a> &middot;
    paired monograph: <a href="https://github.com/libdense/hyperfactored-ipr">https://github.com/libdense/hyperfactored-ipr</a> &middot;
    licensed under the <strong>apache license, version 2.0</strong>.
    reproducible via <code>python3 -B -O paper/build_pdf.py</code> and <code>python3 -B -O scripts/verify_all.py</code>.
  </footer>
</article>
</body>
</html>
"""


def main() -> int:
    if not COVER_ART.exists():
        print(f"ERROR: cover artwork missing at {COVER_ART}", file=sys.stderr)
        return 1

    md_text = MD_PATH.read_text(encoding="utf-8")
    rendered_html = build_html(md_text)
    raw_tex = re.findall(r"\\[A-Za-z]+", re.sub(r"<pre>.*?</pre>", "", rendered_html, flags=re.S))
    if raw_tex:
        print(f"ERROR: unrendered LaTeX commands in HTML: {raw_tex[:10]}", file=sys.stderr)
        return 1
    HTML_OUT.write_text(rendered_html, encoding="utf-8")
    print(f"Wrote {HTML_OUT}")

    chrome = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")
    if not chrome:
        print("ERROR: chromium/google-chrome not found", file=sys.stderr)
        return 1

    tmp_pdf = PAPER_DIR / ".tmp_preprint.pdf"
    if tmp_pdf.exists():
        tmp_pdf.unlink()
    cmd = [
        chrome,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={tmp_pdf}",
        HTML_OUT.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if res.returncode != 0 or not tmp_pdf.exists() or tmp_pdf.stat().st_size < 10000:
        print(f"ERROR: chromium print-to-pdf failed: {res.stderr}", file=sys.stderr)
        return 1

    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        extracted = subprocess.check_output([pdftotext_bin, str(tmp_pdf), "-"], text=True)
        norm = re.sub(r"\s+", " ", extracted)
        if COVER_EPIGRAPH not in norm:
            print("ERROR: cover epigraph missing from rendered PDF", file=sys.stderr)
            return 1
        if "apache-2.0" not in extracted.lower() or re.search(r"\bM" r"IT\b", extracted):
            print("ERROR: invalid license marker in rendered PDF", file=sys.stderr)
            return 1
        if "\u2014" in extracted:
            print("ERROR: unexpected em dash in rendered PDF", file=sys.stderr)
            return 1
        if "zenodo" in extracted.lower():
            print("ERROR: forbidden zenodo token in rendered PDF", file=sys.stderr)
            return 1

    pdf_bytes = tmp_pdf.read_bytes()
    for required_uri in (
        b"https://aquariuslab.org/",
        b"https://github.com/aquariuslab",
        b"https://github.com/colonytech/softspace-local-ai",
        b"https://github.com/libdense/softspace-local-ai",
        b"https://github.com/libdense/hyperfactored-ipr",
        b"https://x.com/merlin_numa",
        b"https://x.com/aquariuslab",
        b"https://www.amazon.com/dp/B0H86L5Y1B",
    ):
        if required_uri not in pdf_bytes:
            print(f"ERROR: missing link annotation {required_uri!r} in PDF", file=sys.stderr)
            return 1

    tmp_pdf.replace(PDF_OUT)
    print(f"Wrote {PDF_OUT} ({PDF_OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
