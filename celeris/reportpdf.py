# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The publication report as one PDF (report/report.pdf): what the Report page shows, on A4 pages for reading, printing
and sending - the final results (key numbers, an existing map picture, the FSC curve, the half-set record), the
summary, the processing route as a vector figure (report.flowchart_figure), Table 1 with the job behind each value,
the methods paragraphs with numbered references, and the reference list. Built from report.report_data (catalog rows,
summaries and small files; nothing is computed) with matplotlib's PDF backend in the light theme; text stays text."""
from __future__ import annotations

import os
import re
import textwrap

from . import pathmap
from .project import Project

A4 = (8.27, 11.69)          # inches
M = 0.7                     # page margin, inches
CHAR_EM = 0.56              # mean DejaVu Sans character width in em, for wrapping (wide enough not to overflow)
MODEL_LABELS = {"map_model_masked_0.5_a": ("Map-model FSC 0.5, masked", " Å"), "map_model_0.5_a": ("Map-model FSC 0.5", " Å"),
                "cc_mask": ("CC mask", ""), "cc": ("CC", ""), "q_mean": ("Q-score, mean", ""),
                "q_expected": ("Q-score, expected", ""), "rama_favoured_pct": ("Ramachandran favoured", " %"),
                "rama_outliers_pct": ("Ramachandran outliers", " %"), "rotamer_outliers_pct": ("Rotamer outliers", " %"),
                "clashscore": ("Clashscore (all-atom)", ""), "clash_score": ("Clash score (heavy atoms)", ""), "bond_rmsd": ("Bond RMSD", " Å"),
                "angle_rmsd": ("Angle RMSD", "°"), "atoms": ("Atoms", ""), "chains": ("Chains", ""),
                "protein_residues": ("Protein residues", ""), "waters": ("Waters", ""), "confidence": ("Fit confidence", "")}
VALUE_AT = 1.7              # inches from a card's numbers column to its values


def _plain(md: str) -> str:
    """Markdown inline markup taken out (links keep their text; a bare <url> its address)."""
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", str(md or ""))
    s = re.sub(r"<(https?://[^>]+)>", r"\1", s)
    return s.replace("**", "").replace("`", "").replace("*", "")


def _num(v, nd: int = 2) -> str:
    if isinstance(v, bool) or v is None:
        return ""
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.{nd}f}".rstrip("0").rstrip(".") if abs(v) < 1e5 else f"{v:,.0f}"
    return str(v)


class _Pages:
    """A4 pages written top to bottom: y is the distance from the page's top in inches."""

    def __init__(self, pdf, T, footer: str):
        self.pdf, self.T, self.footer = pdf, T, footer
        self.fig, self.n, self.y = None, 0, M

    def new(self):
        import matplotlib.pyplot as plt
        self.close()
        self.fig = plt.figure(figsize=A4)
        self.n += 1
        self.y = M
        self.fig.text(M / A4[0], 0.4 / A4[1], self.footer, fontsize=7, color=self.T.ink3, va="baseline")
        self.fig.text(1 - M / A4[0], 0.4 / A4[1], str(self.n), fontsize=7, color=self.T.ink3, va="baseline", ha="right")

    def close(self):
        import matplotlib.pyplot as plt
        if self.fig is not None:
            self.pdf.savefig(self.fig, facecolor=self.T.surface)
            plt.close(self.fig)
            self.fig = None

    def need(self, h: float):
        if self.fig is None or self.y + h > A4[1] - M:
            self.new()

    def at(self, x: float, y: float) -> tuple[float, float]:
        return x / A4[0], 1 - y / A4[1]

    def text(self, s: str, size: float = 9.0, weight: str = "normal", color=None, indent: float = 0.0,
             gap: float = 0.06, width: float | None = None, keep: float = 0.0):
        """Wrapped text; keep = inches that must fit on the page with its first line (a heading and what follows)."""
        w = (width or (A4[0] - 2 * M)) - indent
        chars = max(20, int(w * 72 / (size * CHAR_EM * (1.1 if weight == "bold" else 1.0))))   # (bold: 0.60 em)
        lh = size * 1.36 / 72
        lines = []
        for para in str(s).split("\n"):
            lines += textwrap.wrap(para, chars, break_long_words=True, break_on_hyphens=False) or [""]
        for k, ln in enumerate(lines):
            self.need(lh + (keep if k == 0 else 0))
            self.fig.text(*self.at(M + indent, self.y + lh * 0.78), ln, fontsize=size, weight=weight,
                          color=color or self.T.ink, va="baseline")
            self.y += lh
        self.y += gap

    def heading(self, s: str, size: float = 12.5):
        self.need(0.9)
        if self.y > M + 0.01:
            self.y += 0.14
        self.text(s, size=size, weight="bold", gap=0.08, keep=0.5)

    def rule(self, color=None, gap: float = 0.06):
        self.need(0.05)
        self.fig.add_artist(_line(self.fig, self.at(M, self.y), self.at(A4[0] - M, self.y), color or self.T.grid))
        self.y += gap


def _line(fig, a, b, color, lw: float = 0.6):
    from matplotlib.lines import Line2D
    return Line2D([a[0], b[0]], [a[1], b[1]], transform=fig.transFigure, color=color, lw=lw)


def _final_card(P: _Pages, project: Project, c: dict):
    """One final result: picture | key numbers | FSC curve, the half-set record and the note under them."""
    T = P.T
    H = 2.05
    P.need(H + 0.45)
    top = P.y
    head = f"{c.get('title', c.get('type', ''))}  {c.get('n', '')}" + (f"  {c['label']}" if c.get("label") else "")
    P.text(head, size=10.5, weight="bold", gap=0.04)
    y0 = P.y
    x = M
    pic = c.get("picture") or ""
    if pic:
        try:
            import matplotlib.image as mpimg
            img = mpimg.imread(project.abs(pic))
            s = 1.5
            ax = P.fig.add_axes([x / A4[0], 1 - (y0 + s) / A4[1], s / A4[0], s / A4[1]])
            ax.imshow(img)
            ax.set_axis_off()
            x += s + 0.2
        except (OSError, ValueError, SyntaxError):
            pass
    rows = []
    if c.get("resolution_a"):
        rows.append(("Resolution (FSC 0.143)", f"{_num(c['resolution_a'])} Å"))
    for k, label, unit in (("resolution_unmasked_a", "Unmasked", " Å"), ("resolution_fsc05_a", "FSC 0.5", " Å"),
                           ("particles", "Particles", ""), ("sym", "Symmetry", ""), ("b_factor", "B factor", " Å²"),
                           ("cfar", "cFAR", ""), ("classes", "Classes", "")):
        if c.get(k) not in (None, "", 0):
            rows.append((label, f"{_num(c[k])}{unit}"))
    if c.get("apix") and c.get("box"):
        rows.append(("Pixel / box", f"{_num(c['apix'], 4)} Å · {_num(c['box'])} px"))
    lr = c.get("local_res")
    if isinstance(lr, dict) and lr.get("median"):
        rows.append(("Local res., median (5–95 %)", f"{_num(lr['median'])} Å ({_num(lr.get('p05'))}–{_num(lr.get('p95'))})"))
    for k, v in (c.get("model") or {}).items():
        if len(rows) >= 11:
            break
        if k == "clash_score" and (c.get("model") or {}).get("clashscore") is not None:
            continue                               # (the all-atom clashscore is stated: not the same number twice)
        label, unit = MODEL_LABELS.get(k, (k.replace("_", " ").capitalize(), ""))
        rows.append((label, f"{_num(v, 3)}{unit}"))
    yy = y0
    for label, v in rows[:11]:
        P.fig.text(*P.at(x, yy + 0.13), label, fontsize=8, color=T.ink2, va="baseline")
        P.fig.text(*P.at(x + VALUE_AT, yy + 0.13), v, fontsize=8.5, color=T.ink, va="baseline", weight="bold")
        yy += 0.17
    fsc = c.get("fsc")
    plot_end = 0.0                                 # the FSC plot's lowest point, its tick labels and axis title included
    if isinstance(fsc, dict) and fsc.get("x"):
        w, h = 1.75, 1.3
        fsc_top = 0.25                             # room for the plot's title below the card heading
        plot_end = y0 + h + fsc_top + 0.32
        ax = P.fig.add_axes([(A4[0] - M - w) / A4[0], 1 - (y0 + h + fsc_top) / A4[1], w / A4[0], h / A4[1]])
        xs = [a for a, b in zip(fsc["x"], fsc["y"]) if b is not None]
        ys = [b for b in fsc["y"] if b is not None]
        ax.plot(xs, ys, color=T.accent, lw=1.4)
        ax.axhline(0.143, color=T.ink3, lw=0.6, ls=(0, (3, 2)))
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0, max(xs) if xs else 1)
        ax.tick_params(labelsize=6.5, length=2)
        ax.set_xlabel("1 / resolution (1/Å)", fontsize=6.5)
        ax.set_title(f"FSC ({fsc.get('curve', 'corrected')})", fontsize=7.5, loc="left")
    P.y = max(yy, y0 + (1.5 if pic else 0), y0 + 1.45, plot_end) + 0.08
    v = c.get("validation")
    if isinstance(v, dict) and v.get("headline"):
        P.text(f"Half-set record: {v['headline']}" + (f" ({v['summary']})" if v.get("summary") else ""),
               size=8, color=T.ink2, gap=0.02)
    if c.get("note"):
        P.text(f"Note: {c['note']}", size=8, color=T.ink2, gap=0.02)
    for w_ in c.get("warnings") or []:
        P.text(f"Warning: {_plain(w_)}", size=7.5, color=T.ink3, gap=0.0)
    P.y = max(P.y, top) + 0.12
    P.rule()


def _table1(P: _Pages, t: dict):
    T = P.T
    cols = t.get("columns") or []
    if not cols:
        return
    lw = 2.5
    cw = (A4[0] - 2 * M - lw) / len(cols)
    size = 8 if len(cols) <= 2 else 7
    chars = max(8, int(cw * 72 / (size * CHAR_EM)) - 1)
    lh = 0.18

    def row(label, cells, weight="normal", color=None):
        P.need(lh)
        yb = P.y + lh * 0.75
        P.fig.text(*P.at(M, yb), textwrap.shorten(label, int(lw * 72 / (size * CHAR_EM)) - 1, placeholder="…"),
                   fontsize=size, weight=weight, color=color or T.ink, va="baseline")
        for k, v in enumerate(cells):
            P.fig.text(*P.at(M + lw + k * cw, yb), textwrap.shorten(str(v), chars, placeholder="…") if v else "",
                       fontsize=size, weight=weight, color=color or T.ink, va="baseline")
        P.y += lh

    row("", [c.get("head", "") for c in cols], weight="bold")
    if any(c.get("title") for c in cols):
        row("", [c.get("title", "") for c in cols], color=T.ink2)
    P.rule(color=T.axis, gap=0.02)
    for sec in t.get("sections") or []:
        P.need(lh * 3)
        P.y += 0.04
        row(sec.get("title", ""), [], weight="bold", color=T.accent)
        for r in sec.get("rows") or []:
            cells = []
            for x in r.get("cells") or []:
                if not x:
                    cells.append("–")
                else:
                    cells.append(f"{x.get('v', '')}" + (f"  ({x['src']})" if x.get("src") else ""))
            row(r.get("label", ""), cells)
    P.y += 0.06
    for n in t.get("notes") or []:
        P.text(_plain(n), size=7, color=T.ink2, gap=0.01)


def write(project: Project, finals: list[int] | None = None, out_dir: str | None = None, classes: str = "") -> str:
    """report.pdf of the final jobs' chain (all final jobs, or finals) in out_dir (default <project>/report); its path.
    classes: "preview" / "high" adds a page per class job of the chain after the route (reportclasses.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from . import plotstyle as ps
    from . import report as rp
    d = rp.report_data(project, finals)
    ids, _ = rp._finals_of(project, finals)
    out_dir = out_dir or os.path.join(project.root, "report")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "report.pdf")
    tmp = f"{out}.{os.getpid()}.tmp"
    title = f"Processing report: {d['project']}"
    meta = {"Title": title, "Creator": f"Celeris {d['version']}", "Subject": "cryo-EM processing report"}
    with ps._lock:
        try:
            ps.apply("light")
            T = ps.T
            with project.batch(), PdfPages(tmp, metadata=meta) as pdf:
                P = _Pages(pdf, T, f"{title} · Celeris {d['version']} · {d['date']}")
                P.new()
                P.text(title, size=17, weight="bold", gap=0.04)
                hours = (d.get("seconds") or 0) / 3600
                P.text(f"Celeris {d['version']} · {d['date']} · {len(d['steps'])} jobs lead to {len(d['finals'])} "
                       f"final result{'s' if len(d['finals']) != 1 else ''}"
                       + (f" · {hours:.1f} h of processing" if hours >= 0.1 else ""), size=9, color=T.ink2, gap=0.04)
                if d.get("sample"):
                    P.text(f"Sample: {d['sample'].get('line') or d['sample'].get('name')}", size=9, color=T.ink2)
                P.rule(color=T.axis, gap=0.1)
                if d.get("summary"):
                    P.heading("Summary")
                    for s in d["summary"]:
                        P.text(_plain(s), size=9.5, gap=0.08)
                P.heading("Final results")
                if not d["finals"]:
                    P.text("No job is marked final (a job page's menu: Mark final).", size=9, color=T.ink2)
                for c in d["finals"]:
                    _final_card(P, project, c)
                P.close()
                jobs = rp.chain(project, ids)
                if jobs:
                    fig = rp.flowchart_figure(project, jobs, ids, "Processing route")
                    pdf.savefig(fig, facecolor=T.surface)
                    plt.close(fig)
                    P.n += 1                            # (its own page: the footer numbers count it)
                if classes in ("preview", "high") and jobs:    # the route's classes (reportclasses.py), a page each
                    from .reportclasses import class_jobs, figure as class_figure
                    for c in class_jobs(project, jobs):
                        try:
                            fig = class_figure(project, c["id"], classes, route=jobs)
                        except (ValueError, OSError, KeyError):
                            continue
                        pdf.savefig(fig, facecolor=T.surface, dpi=300 if classes == "high" else 150)
                        plt.close(fig)
                        P.n += 1
                if d["table1"].get("columns"):
                    P.new()
                    P.heading("Table 1. Data collection, processing, model refinement and validation")
                    P.text("Each value is followed by the number of the job it comes from; – = not held by the project.",
                           size=7.5, color=T.ink2, gap=0.1)
                    _table1(P, d["table1"])
                    P.close()
                P.new()
                P.heading("Methods")
                for p in d["methods"]:
                    from_ = ", ".join(p["inputs"])
                    P.text(f"{p['n']}. {p['title']} ({p['type']}, job {p['id']:03d}"
                           + (f", from {from_}" if from_ else "") + ")", size=9, weight="bold", gap=0.01, keep=0.3)
                    body = rp.paragraph_markdown(p)
                    body = body.split(".** ", 1)[1] if ".** " in body else body
                    P.text(_plain(body), size=8.6, gap=0.1)
                if d.get("references_md"):
                    P.heading("References")
                    for ln in d["references_md"].splitlines():
                        if ln.strip():
                            P.text(_plain(ln), size=8, indent=0.0, gap=0.03)
                P.close()
            pathmap.replace(tmp, out)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
            ps.apply(ps.DEFAULT)
    return out
