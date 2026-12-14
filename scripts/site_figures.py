# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the README and the website (docs/assets/fig/), made from recorded measurements so they can be redrawn.

    python scripts/site_figures.py charts                         # SVG charts, light and dark, from DATA below
    python scripts/site_figures.py screens CONFIG.json            # dashboard screenshots with playwright
    python scripts/site_figures.py all CONFIG.json                # both

charts: every number is in DATA with the document it was taken from; nothing is computed here but the drawing. Each
chart is written twice, NAME.light.svg and NAME.dark.svg (transparent background, text as text), and the pages pick one
by the reader's theme (<picture> on GitHub, a class on the website).

Map and model pictures (docs/assets/fig/map_*.webp, model_*.webp) are drawn by the dashboard viewer's own path tracer,
not by this script.

screens: CONFIG lists dashboard pages of a running dashboard (start one view-only on a public project):
    {"url": "http://127.0.0.1:8901", "project": "/path/to/project", "out": "docs/assets/fig", "width": 1600,
     "height": 1000, "theme": "dark",
     "pages": [{"name": "dash_class2d", "hash": "#job=13", "wait_ms": 4000, "click": ["text=Open 3D view"]}]}
  Each page is written as NAME.webp (quality 82). Public data only: no screenshot of our own data sets.

Requirements: matplotlib (charts), Pillow with WebP (screens), playwright with Chromium (screens:
`pip install playwright && python -m playwright install chromium`).
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "assets", "fig")

# ---------------------------------------------------------------------------------------------------------------- data
# Every value below is a recorded measurement; "source" names the document (and table) it comes from.
DATA = {
    # Map-model FSC against the deposited model, mean over the top band, all maps of a data set in one common mask;
    # cryoSPARC v5.0.6 and Celeris on the same particles and the same starting map, one RTX PRO 4000 Blackwell each.
    "refine": {
        "source": "docs/benchmark-vs-cryosparc.md, 'Re-run with version 3', table 'Time and "
                  "quality from the same run' (idle repeats: median of three runs, the median run "
                  "scored with the row's cryoSPARC map in one common mask; records/data/csbench-rerun.json); "
                  "CB1-Gi: 'CB1-Gi, Membrane or flexible, version 3' (quality: records/data/csbench-cb1-rerun.json; "
                  "time: median of three runs on an idle machine, records/data/csbench-cb1-idle.json); "
                  "Celeris map-model values: one run per set at the frozen benchmark version of the code (records/benchmarks/benchmark-tag.md); "
                  "cryoSPARC times: medians of random_seed 1-3 on an idle machine (records/benchmarks/program-compare.md, 'Window 1'; records/data/program-compare.json)",
        "sets": [
            # name, band, Celeris arm, Celeris, cryoSPARC NU, t Celeris, t NU (s)
            ("β-gal, 4,452", "4.0–3.0 Å", "High resolution", 0.660, 0.651, 52.7, 199.0),
            ("T20S, 10,113", "3.6–2.9 Å", "High resolution", 0.390, 0.386, 100.0, 349.9),
            ("HCN1, 39,352", "4.5–3.6 Å", "Membrane or flexible", 0.698, 0.680, 220.6, 412.2),
            ("CB1-Gi, 90,992", "4.5–3.6 Å", "Membrane or flexible", 0.640, 0.486, 378.7, 361.9),
        ],
    },
    # Wall time of the same task on the same particles, one RTX PRO 4000 Blackwell each (job start to end).
    "speed": {
        "source": "docs/benchmark-vs-cryosparc.md: 'Repeats on an idle machine' (medians of three runs); "
                  "2D of 348,241: the same table (median of three runs on an idle machine); Motion + CTF: the "
                  "MotionCtf repeats on an idle machine; β-gal 153,345: 'Large set on one card' (median of three on an idle "
                  "machine, with large_set, the default); CB1-Gi: 'CB1-Gi, Membrane or flexible, version 3' and 'CB1-Gi, defaults, version 3' "
                  "(medians of three runs on an idle machine, records/data/csbench-cb1-idle.json); ab initio: Celeris Class2D then "
                  "InitialModel, one run each at the benchmark tag (records/benchmarks/program-compare.md); cryoSPARC "
                  "times except the 153,345 and Motion + CTF rows: medians of random_seed 1-3 on an idle machine "
                  "(records/benchmarks/program-compare.md, 'Window 1'; records/data/program-compare.json)",
        "rows": [
            # task, Celeris s, cryoSPARC s
            ("2D, β-gal 4,452, K 20", 33.1, 125.7),
            ("2D, HCN1 39,352, K 50", 106.2, 146.2),
            ("2D, T20S 10,113, K 50", 136.1, 138.0),
            ("2D, β-gal 348,241, K 100", 441.1, 442.2),
            ("Ab initio, β-gal, D2 (Class2D first; one run)", 120.0, 207.2),
            ("Ab initio, HCN1, C4 (Class2D first; one run)", 239.3, 238.9),
            ("Ab initio, T20S, D7 (Class2D first; one run)", 284.8, 569.1),
            ("Refinement, β-gal 4,452 (best arms)", 52.7, 199.0),
            ("Refinement, T20S (best arms)", 100.0, 349.9),
            ("Refinement, HCN1 (best arms)", 220.6, 412.2),
            ("Refinement, CB1-Gi 90,992 (best arms)", 378.7, 361.9),
            ("Refinement, CB1-Gi 90,992 (defaults)", 190.9, 209.2),
            ("Refinement, β-gal 153,345 (defaults)", 406.7, 374),
            ("Motion + CTF, 20 T20S movies", 75.6, 235),
        ],
    },
    # Several GPUs in one job: identical outputs to the one-GPU run.
    "multigpu": {
        "source": "docs/results.md ('Movie processing on several GPUs'); Polish on 4x RTX A5000: our "
                  "measurement (no shipped record)",
        "movies": [(1, 363, 373), (2, 220, 220), (4, 148, 160)],     # GPUs, s low, s high (192 EMPIAR-10204 movies)
        "polish": [(1, 400, 400), (2, 220, 220), (4, 162, 162)],     # 4,604 particles, 24 movies, box 450
    },
    # RefineModel against phenix.real_space_refine 1.21.2 on a draw of 36 EMDB / PDB pairs made before any run; medians
    # per resolution bin of the runs both programs finished, rerun at defaults tuned afterwards on the same pairs (a
    # development result; the frozen-default test is the first run of the same document).
    "phenix": {
        "source": "docs/model-refine-benchmark.md, 'Benchmark rerun', table 'By bin, now (before), ours / Phenix'",
        "bins": [
            # bin, runs, CC_mask ours, Phenix, MolProbity ours, Phenix
            ("1.8–2.5 Å", 14, 0.868, 0.874, 0.88, 1.58),
            ("2.5–3.2 Å", 11, 0.835, 0.788, 1.35, 1.95),
            ("3.2–4.0 Å", 17, 0.850, 0.808, 1.58, 2.22),
            ("4.0–4.5 Å", 16, 0.779, 0.731, 1.61, 1.97),
        ],
    },
    # Subtomogram averaging of the HIV capsid lattice (RELION 5 tutorial, EMPIAR-10164), the bin-1 chain of jobs
    # (21,346 particles, each job's automatic mask; the steps of the preprint's Fig. S-sta).
    "hiv": {
        "source": "docs/guide-sta.md, 'Tutorial at bin 1' (corrected masked FSC 0.143, each job's automatic mask)",
        "steps": [
            ("Bin-2 refinement\n(Nyquist 5.4 Å)", 5.40),
            ("+ per-tilt CTF\nand shift fits", 4.47),
            ("+ refinement", 4.25),
            ("+ second round of\ntilt fits, refinement", 4.11),
            ("+ local motion", 3.99),
            ("+ worst 20 %\nexcluded", 3.93),
        ],
    },
}

# ------------------------------------------------------------------------------------------------------------- theming
# Categorical slots 1-3 of one validated palette (light / dark steps), recessive ink and grid per theme.
THEMES = {
    "light": dict(ink="#171A20", ink2="#4A515E", ink3="#6B7280", grid="#DDE1E7", axis="#B9C0CA",
                  s1="#2a78d6", s2="#eb6834", s3="#1baf7a"),
    "dark": dict(ink="#ECEEF1", ink2="#A3A9B5", ink3="#7C8390", grid="#2C313B", axis="#3A404C",
                 s1="#3987e5", s2="#d95926", s3="#199e70"),
}
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                         "xtick.major.size": 0, "ytick.major.size": 0, "svg.hashsalt": "celeris"})
    return plt


def _style(ax, t, grid="x"):
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9.5)
    ax.xaxis.label.set_color(t["ink2"])
    ax.yaxis.label.set_color(t["ink2"])
    ax.title.set_color(t["ink"])
    if grid:
        ax.grid(axis=grid, color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)


def _save(fig, name: str, theme: str, out: str):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}.{theme}.svg")
    fig.savefig(path, format="svg", transparent=True, bbox_inches="tight", pad_inches=0.08, metadata={"Date": None})
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"font-family:\s*'?DejaVu Sans'?", f"font-family: {FONT}", text)
    text = re.sub(r'font-family="[^"]*"', f'font-family="{FONT}"', text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _legend(ax, t, handles, labels, loc="lower right", **kw):
    lg = ax.legend(handles, labels, loc=loc, frameon=False, fontsize=9.5, handlelength=1.2, **kw)
    for tx in lg.get_texts():
        tx.set_color(t["ink2"])
    return lg


def _head(fig, t, title: str, subtitle=None):
    """Title and subtitle flush with the left edge of everything drawn (tick labels included), above it."""
    from matplotlib.transforms import offset_copy
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    x0, y1 = bb.x0 / fig.get_figwidth(), bb.y1 / fig.get_figheight()
    gap = 8
    if subtitle:
        fig.text(x0, y1, subtitle, color=t["ink2"], fontsize=9.5, va="bottom",
                 transform=offset_copy(fig.transFigure, fig=fig, y=gap, units="points"))
        gap += 16
    fig.text(x0, y1, title, color=t["ink"], fontsize=12, fontweight="bold", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=gap, units="points"))


def chart_refine(theme: str, out: str):
    plt = _mpl()
    t = THEMES[theme]
    sets = DATA["refine"]["sets"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.1), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.06))
    n = len(sets)
    h = 0.27
    ys = list(range(n))[::-1]
    series = [("Celeris (the preset under the data set's name)", 3, t["s1"], "o"),
              ("cryoSPARC NU refinement", 4, t["s2"], "o")]
    for y in ys:
        a1.axhline(y, color=t["grid"], linewidth=0.8, zorder=0)
    for k, (lab, col, c, mk) in enumerate(series):
        a1.scatter([s[col] for s in sets], [y + (0.5 - k) * h for y in ys], s=52, color=c, marker=mk, zorder=3,
                   edgecolors="none")
        for y, s in zip(ys, sets):
            a1.text(s[col] + 0.007, y + (0.5 - k) * h, f"{s[col]:.3f}", va="center", fontsize=8.5, color=t["ink2"])
    a1.set_yticks(ys)
    a1.set_yticklabels([f"{s[0]}\n{s[2]}, {s[1]}" for s in sets], fontsize=9)
    a1.set_xlim(0.36, 0.73)
    a1.set_ylim(-0.6, n - 0.4)
    a1.set_xlabel("Map-model FSC, mean over the top band (higher is better)")
    _style(a1, t)
    a1.tick_params(axis="y", colors=t["ink"])
    hs = [plt.Line2D([], [], marker=mk, linestyle="", color=c) for _, _, c, mk in series]
    _legend(a1, t, hs, [s[0] for s in series], loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=1)
    for k, (lab, col, c, mk) in enumerate(series):
        tc = 5 + k
        for y, s in zip(ys, sets):
            yk = y + (0.5 - k) * h
            a2.barh([yk], [s[tc]], height=h * 0.9, color=c)
            a2.text(s[tc] + 6, yk, f"{s[tc]:g} s", va="center", fontsize=8.5, color=t["ink2"])
    a2.set_yticks(ys)
    a2.set_yticklabels([])
    a2.set_ylim(-0.6, n - 0.4)
    a2.set_xlim(0, 520)
    a2.set_xlabel("Refinement time, s (lower is better)")
    _style(a2, t)
    _head(fig, t, "3D refinement on the same particles, from the same starting map",
          "cryoSPARC v5.0.6 and Celeris on one RTX PRO 4000 Blackwell each; deposited models "
             "6CVM, 3J9I, 5U6O, 6N4B; one common mask per data set (CB1-Gi: the model mask)")
    p = _save(fig, "refine_vs_cryosparc", theme, out)
    plt.close(fig)
    return p


def chart_speed(theme: str, out: str):
    plt = _mpl()
    t = THEMES[theme]
    rows = DATA["speed"]["rows"]
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, c, s) in zip(ys, rows):
        ax.plot([c, s], [y, y], color=t["axis"], linewidth=2, zorder=1, solid_capstyle="round")
        ax.scatter([s], [y], s=46, color=t["s2"], zorder=2, edgecolors="none")
        ax.scatter([c], [y], s=46, color=t["s1"], zorder=3, edgecolors="none")
        r = s / c
        txt = "equal" if abs(r - 1) < 0.02 else (f"{r:.1f}× faster" if r >= 1.1 else f"{r:.2f}× faster" if r > 1
                                                  else f"{1 / r:.2f}× slower")
        ax.text(1.12 * max(c, s), y, txt, va="center", fontsize=8.8, color=t["ink2"])
    ax.set_xscale("log")
    ax.set_xlim(12, 9000)
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1000", "2000"])
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.2)
    ax.set_xlabel("Wall time of the job, s (log scale)")
    _style(ax, t)
    ax.tick_params(axis="y", colors=t["ink"])
    hs = [plt.Line2D([], [], marker="o", linestyle="", color=t["s1"]),
          plt.Line2D([], [], marker="o", linestyle="", color=t["s2"])]
    _legend(ax, t, hs, ["Celeris", "cryoSPARC v5.0.6"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    _head(fig, t, "Time on the same particles, one RTX PRO 4000 Blackwell each",
          "Each program's defaults (refinement: best arms, or defaults where stated); medians of three runs "
             "except rows marked one run (cryoSPARC: the 153,345 and Motion + CTF rows); ratios relative to cryoSPARC")
    p = _save(fig, "speed_vs_cryosparc", theme, out)
    plt.close(fig)
    return p


def chart_multigpu(theme: str, out: str):
    plt = _mpl()
    t = THEMES[theme]
    d = DATA["multigpu"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=0.35))
    for ax, key, title in ((axs[0], "movies", "Motion, CTF, picking and extraction\n192 EMPIAR-10204 movies, "
                                              "4× RTX PRO 4500 Blackwell"),
                           (axs[1], "polish", "Bayesian polishing\n4,604 β-gal particles, 24 movies, 4× RTX A5000")):
        rows = d[key]
        xs = range(len(rows))
        mids = [(lo + hi) / 2 for _, lo, hi in rows]
        ax.bar(xs, mids, width=0.55, color=t["s1"])
        for x, (g, lo, hi) in zip(xs, rows):
            if hi > lo:
                ax.plot([x, x], [lo, hi], color=t["ink"], linewidth=1.2)
            lab = f"{lo}–{hi} s" if hi > lo else f"{lo} s"
            ax.text(x, hi + 12, lab, ha="center", fontsize=9, color=t["ink2"])
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"{g} GPU" + ("s" if g > 1 else "") for g, _, _ in rows])
        ax.set_ylim(0, 470)
        ax.set_ylabel("Wall time, s")
        ax.set_title(title, fontsize=10, loc="left", color=t["ink"])
        _style(ax, t, grid="y")
    _head(fig, t, "Several GPUs in one job (outputs identical to the one-GPU run)")
    p = _save(fig, "multigpu", theme, out)
    plt.close(fig)
    return p


def chart_phenix(theme: str, out: str):
    plt = _mpl()
    t = THEMES[theme]
    bins = DATA["phenix"]["bins"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=0.08))
    ys = list(range(len(bins)))[::-1]
    for ax, (ic, ip), lim, lab, fmt in ((a1, (2, 3), (0.69, 0.91), "CC_mask, median (higher is better)", "{:.3f}"),
                                        (a2, (4, 5), (0.5, 2.6), "MolProbity score, median (lower is better)",
                                         "{:.2f}")):
        for y, b in zip(ys, bins):
            ax.plot([b[ic], b[ip]], [y, y], color=t["axis"], linewidth=2, zorder=1, solid_capstyle="round")
            ax.scatter([b[ip]], [y], s=50, color=t["s2"], zorder=2, edgecolors="none")
            ax.scatter([b[ic]], [y], s=50, color=t["s1"], zorder=3, edgecolors="none")
            lo, hi = sorted((b[ic], b[ip]))
            pad = (lim[1] - lim[0]) * 0.018
            ax.text(lo - pad, y, fmt.format(lo), ha="right", va="center", fontsize=8.3, color=t["ink2"])
            ax.text(hi + pad, y, fmt.format(hi), ha="left", va="center", fontsize=8.3, color=t["ink2"])
        ax.set_xlim(*lim)
        ax.set_ylim(-0.6, len(bins) - 0.3)
        ax.set_yticks(ys)
        ax.set_title(lab, fontsize=10, loc="left", color=t["ink"])
        _style(ax, t)
    a1.set_yticklabels([f"{b[0]} ({b[1]} runs)" for b in bins], fontsize=9)
    a1.tick_params(axis="y", colors=t["ink"])
    a2.set_yticklabels([])
    hs = [plt.Line2D([], [], marker="o", linestyle="", color=t["s1"]),
          plt.Line2D([], [], marker="o", linestyle="", color=t["s2"])]
    _legend(a1, t, hs, ["Celeris RefineModel", "Phenix 1.21.2 real_space_refine"], loc="upper left",
            bbox_to_anchor=(0.0, -0.08), ncol=2)
    _head(fig, t, "Model refinement in the map: 36 EMDB / PDB pairs drawn before any run",
          "Medians of the 58 runs both finished, by resolution; defaults tuned on these pairs (a development "
             "result); Celeris on one GPU")
    p = _save(fig, "model_vs_phenix", theme, out)
    plt.close(fig)
    return p


def chart_hiv(theme: str, out: str):
    plt = _mpl()
    t = THEMES[theme]
    steps = DATA["hiv"]["steps"]
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    xs = list(range(len(steps)))
    ys = [s[1] for s in steps]
    ax.plot(xs, ys, color=t["s1"], linewidth=2, marker="o", markersize=7, zorder=3)
    for i, (x, y) in enumerate(zip(xs, ys)):
        if i == 0:                                    # below the first point: the steep first segment runs above it
            ax.text(x + 0.08, y + 0.04, f"{y:.2f} Å", ha="left", va="top", fontsize=9, color=t["ink"])
        elif i == len(xs) - 1:                        # left of the last point, inside the axes
            ax.text(x - 0.08, y - 0.06, f"{y:.2f} Å", ha="right", va="bottom", fontsize=9, color=t["ink"])
        else:
            ax.text(x + 0.08, y - 0.06, f"{y:.2f} Å", ha="left", va="bottom", fontsize=9, color=t["ink"])
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in steps], fontsize=8.8)
    ax.set_ylim(3.7, 5.6)
    ax.invert_yaxis()
    ax.set_ylabel("Resolution, Å")
    _style(ax, t, grid="y")
    _head(fig, t, "Subtomogram averaging, HIV capsid (RELION 5 tutorial, EMPIAR-10164), the bin-1 chain",
          "Corrected masked FSC 0.143 in each job's automatic mask after each step of the chain, 21,346 particles "
             "(RELION's mask reads about 0.4 Å finer)")
    p = _save(fig, "hiv_ca_steps", theme, out)
    plt.close(fig)
    return p


CHARTS = [chart_refine, chart_speed, chart_multigpu, chart_phenix, chart_hiv]


def charts(out: str = OUT):
    paths = [f(theme, out) for f in CHARTS for theme in THEMES]
    for p in paths:
        print(f"{os.path.relpath(p, ROOT)}  {os.path.getsize(p) / 1024:.1f} kB")
    return paths


# ----------------------------------------------------------------------------------------------------------- screens
def screens(config: str):
    from playwright.sync_api import sync_playwright
    from PIL import Image
    cfg = json.load(open(config, encoding="utf-8"))
    out = os.path.join(ROOT, cfg.get("out", "docs/assets/fig"))
    os.makedirs(out, exist_ok=True)
    url = cfg["url"].rstrip("/")
    w, h = int(cfg.get("width", 1600)), int(cfg.get("height", 1000))
    tmp = tempfile.mkdtemp(prefix="site_screens_", dir=cfg.get("tmp"))
    with sync_playwright() as pw:
        br = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        ctx = br.new_context(viewport=dict(width=w, height=h), device_scale_factor=float(cfg.get("scale", 1.25)),
                             color_scheme=cfg.get("theme", "dark"))
        store = dict(cfg.get("storage", {}))                   # localStorage before the page's scripts run
        ctx.add_init_script("(() => { try { const s = " + json.dumps(store) + "; for (const k in s) "
                            "localStorage.setItem(k, s[k]); } catch (e) {} })()")
        page = ctx.new_page()
        for p in cfg["pages"]:
            target = url + p.get("path", "/project") + p.get("hash", "")
            page.goto(target, wait_until="networkidle")
            page.wait_for_timeout(800)
            ok = page.query_selector("#terms-ok")                  # the licence dialog (once per browser)
            if ok:
                ok.click()
            for sel in p.get("click", []):
                page.click(sel, timeout=15000)
                page.wait_for_timeout(int(p.get("click_wait_ms", 1500)))
            for js in p.get("eval", []):
                page.evaluate(js)
            page.wait_for_timeout(int(p.get("wait_ms", 3000)))
            png = os.path.join(tmp, p["name"] + ".png")
            page.screenshot(path=png, full_page=False)
            im = Image.open(png).convert("RGB")
            im.thumbnail((int(cfg.get("max_width", 1800)), 10000), Image.LANCZOS)
            dst = os.path.join(out, p["name"] + ".webp")
            im.save(dst, "WEBP", quality=int(cfg.get("quality", 82)), method=6)
            print(f"{os.path.relpath(dst, ROOT)}  {os.path.getsize(dst) / 1024:.1f} kB")
        br.close()


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    what = a[0] if a else "charts"
    if what in ("charts", "all"):
        charts()
    if what in ("screens", "all"):
        screens(a[1])


if __name__ == "__main__":
    main()
