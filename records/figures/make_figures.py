# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of the Celeris preprint, drawn from the repository's records (nothing is measured or computed here but
summaries of recorded values).

    python records/figures/make_figures.py          # writes the figures into FIG (+ copies)

FIG, the folder of the figure files: $CELERIS_FIGURES if set, else records/figures/out. The rendered panels the figures
compose (gallery/*.png, sta_hiv_map.png, dashboard_*.png / .jpg) are read from FIG; renders/ holds the scripts and
notes that made them.

Each figure function names the record(s) it reads. Values typed in below are copied from the named table of the named
record; values read from files are read at run time. Requirements: numpy, matplotlib (whose image reader opens the
WebP / JPEG files through Pillow, a matplotlib dependency). Colours: the light theme of celeris/plotstyle.py, so the
plots match the dashboard (imported from the repository; no GPU backend is started).
"""
from __future__ import annotations

import csv
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.environ.get("CELERIS_FIGURES") or os.path.join(HERE, "out")
os.makedirs(FIG, exist_ok=True)


def rec(path: str) -> str:
    return os.path.join(ROOT, path)


import sys  # noqa: E402

sys.path.insert(0, ROOT)
from celeris import plotstyle  # noqa: E402  (the dashboard's figure theme; imports no GPU backend)

# Celeris colours: the dashboard's (celeris/web/project.html :root, icon.svg) - ice cyan --data for Celeris, amber
# --you for a highlight, the job-kind colours --k-* for categories, neutral greys for other programs; ink from the
# light plot theme (celeris/plotstyle.py) for a white page
plotstyle.apply("light")
T = plotstyle.T
ICE, ICE_LIGHT, ICE_DARK = "#3CCFE0", "#A6EBF2", "#0F8E9D"
AMBER = "#F2B33D"
KIND = dict(mic="#2fb8a8", ptc="#a2c548", d2="#4d8ff0", d3="#9d7ff2", map="#de6fb6", x="#8a8f9c")
C = dict(blue=ICE, sky=ICE_LIGHT, navy=ICE_DARK, orange="#8A919E", grey="#C3C7CE", yellow=AMBER,
         green=KIND["ptc"], purple=KIND["d3"], pink=KIND["map"], red="#EE6267", ink=T.ink)
CEL, REF, REF2 = ICE, "#8A919E", "#C3C7CE"

plt.rcParams.update({            # sizes for a printed page (the theme's colours kept); white page background
    "font.family": ["Celeris Figure Sans", "DejaVu Sans"],   # DejaVu for the glyphs Atkinson lacks (Greek)
    "font.sans-serif": ["Celeris Figure Sans", "DejaVu Sans", "Arial"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.labelcolor": T.ink, "xtick.labelcolor": T.ink, "ytick.labelcolor": T.ink, "axes.edgecolor": T.ink2,
    "xtick.color": T.ink2, "ytick.color": T.ink2, "patch.linewidth": 0.0,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
W = 6.5  # text width, inches
# the dashboard's typeface, Atkinson Hyperlegible Next (SIL Open Font License, fonts/OFL.txt), with a plain zero
# (make_font.py): the slashed zero reads as an empty-set sign at figure sizes
_FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "CelerisFigureSans.ttf")
if not os.path.exists(_FONT.replace(".ttf", "-Bold.ttf")):
    import subprocess
    subprocess.run([sys.executable, os.path.join(HERE, "make_font.py")], check=True)
from matplotlib import font_manager as _fm  # noqa: E402
for _f in (_FONT, _FONT.replace(".ttf", "-Bold.ttf")):
    _fm.fontManager.addfont(_f)


def renders_missing(name: str, files: list) -> bool:
    """True (and says so) when rendered panels a figure composes are not in FIG: they are made by the scripts in
    renders/ and are not kept in the repository, so a clean clone draws every other figure and skips this one."""
    missing = [f for f in files if not os.path.exists(os.path.join(FIG, f))]
    if missing:
        print(f"skipped {name}: rendered panels missing from {FIG}: {', '.join(missing)} (made by renders/)")
    return bool(missing)


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.02)
    if os.environ.get("FIG_PREVIEW"):  # a folder for PNG previews of the figures
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], name[:-4] + ".png"), bbox_inches="tight", dpi=int(os.environ.get("FIG_PREVIEW_DPI", 110)))
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------------------------------------------------ figures
def fig_maps():
    """Maps made by Celeris from public data, drawn by the dashboard viewer's path tracer. Record: gallery/<short>.png
    (rendered by renders/viewshot.py; maps, levels and settings in renders/NOTES_gallery.md; captions and particle counts
    from the maps gallery caption, docs/screenshots.md). One row, the panels at one height, a label under each."""
    from PIL import Image
    panels = [("cb1", "CB1–Gi\nEMPIAR-10288"), ("t20s", "20S proteasome\nEMPIAR-10025"),
              ("mavs", "MAVS filament\nEMPIAR-10031"), ("hiv", "HIV-1 capsid (STA)\nEMPIAR-10164"),
              ("ribo", "70S ribosome (STA)\nEMPIAR-11983")]
    if renders_missing("maps", [os.path.join("gallery", k + ".png") for k, _ in panels]):
        return
    def load(k, height=800):                                  # ~700 dpi at the printed height (the PNGs are larger)
        im = Image.open(os.path.join(FIG, "gallery", k + ".png")).convert("RGB")
        return np.asarray(im.resize((round(im.width * height / im.height), height), Image.LANCZOS))
    imgs = [load(k) for k, _ in panels]
    gap, lab_h = 0.10, 0.36                                   # inches between panels, label band under them
    asp = [im.shape[1] / im.shape[0] for im in imgs]
    h = (W - gap * (len(imgs) - 1)) / sum(asp)                # common panel height filling the text width
    fig = plt.figure(figsize=(W, h + lab_h))
    x = 0.0
    for im, a, (_, lab) in zip(imgs, asp, panels):
        ax = fig.add_axes([x / W, lab_h / (h + lab_h), a * h / W, h / (h + lab_h)])
        ax.imshow(im, interpolation="none")          # embedded at full resolution in the PDF
        ax.axis("off")
        fig.text((x + a * h / 2) / W, (lab_h - 0.04) / (h + lab_h), lab, ha="center", va="top", fontsize=7.5)
        x += a * h + gap
    save(fig, "maps.pdf")


def fig_screens():
    """Dashboard screenshots, both made in place: the project page (dashboard_project.jpg, renders/dashshot.py) and the
    Refine3D page (dashboard_refine3d.png, path traced, renders/dash3b.py); renders/NOTES_dash3b.md says what each
    shows. Nothing is copied over them: docs/assets/dashboard_project.jpg is another project's page, used only when the
    figure file is missing."""
    dst = os.path.join(FIG, "dashboard_project.jpg")
    if not os.path.exists(dst):
        shutil.copyfile(rec("docs/assets/dashboard_project.jpg"), dst)
        print("copied dashboard_project.jpg (the figure file was missing)")


def fig_template_matching():
    """(a) 2D template matching on 30 lamella images of EMPIAR-11544 (60S template), RTX 5090. Record:
    records/benchmarks/tm2d-audit.md, table 'The whole cascade, all 30 images' and the exhaustive estimate (~4.4 h per image,
    section on the audit's timing claim).
    (b) template matching in a tomogram, EMPIAR-10988 TS_027, 13.48 Å voxels, 7 degrees; F1 at the erfc cut-off (open)
    and best F1 over thresholds (filled). Record:
    records/benchmarks/tomo-template-matching.md, table '13.48 Å voxels (500 x 928 x 960, the deposited tomogram), 7°'."""
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.55))
    ax = axs[0]
    # one whole image (113, not used for tuning), both searches on one RTX 5090: records/benchmarks/tm2d-audit.md,
    # section of 2026-11-18 (artifact tm2d-exhaustive-whole-image.json)
    names = ["Exhaustive search", "Cascade"]
    t = [44207, 18.9]
    ax.barh([1, 0], t, color=[REF2, CEL], height=0.55)
    ax.set_yticks([1, 0], names)
    ax.set_xscale("log")
    ax.set_xlim(5, 1e5)
    ax.set_xlabel("Time per image, s (log scale)")
    for yy, v, s in [(1, t[0], "12.3 h; 262 picks"), (0, t[1], "18.9 s; 251 picks,\n94 % of the exhaustive")]:
        ax.text(v * 1.25, yy, s, va="center", fontsize=7)
    panel(ax, "a", x=-0.62)

    ax = axs[1]
    # (time, F1 at the search's own cut-off, chosen without the labels; best F1 over thresholds, chosen with them)
    casc = [(73.8, 0.717, 0.748), (182, 0.714, 0.751), (118, 0.715, 0.749), (42.6, 0.716, 0.729)]
    main = [(87.0, 0.723, 0.751, CEL, "o", "Cascade, defaults"), (1196, 0.721, 0.761, ICE_DARK, "s", "Exhaustive (Celeris)"),
            (2012, 0.752, 0.753, REF, "D", "pytom-match-pick 0.14")]
    for tt, f_cut, f_best in casc:
        ax.plot([tt, tt], [f_cut, f_best], color=ICE_LIGHT, lw=0.6, zorder=1)
        ax.scatter([tt], [f_best], s=14, facecolors=ICE_LIGHT, edgecolors="none", zorder=2)
        ax.scatter([tt], [f_cut], s=14, facecolors="white", edgecolors=ICE_LIGHT, lw=0.8, zorder=2)
    for tt, f_cut, f_best, col, mk, lab in main:
        ax.plot([tt, tt], [f_cut, f_best], color=col, lw=0.7, zorder=2)
        ax.scatter([tt], [f_best], s=30, color=col, marker=mk, label=lab, zorder=3)
        ax.scatter([tt], [f_cut], s=30, facecolors="white", edgecolors=col, lw=1.0, marker=mk, zorder=3)
    ax.scatter([], [], s=14, color=ICE_LIGHT, label="Cascade, other sieves")
    ax.scatter([], [], s=24, facecolors="white", edgecolors=T.ink2, lw=0.8, label="open: F1 at the cut-off")
    ax.set_xscale("log")
    ax.set_xlim(25, 4000)
    ax.set_ylim(0.70, 0.78)
    ax.set_xlabel("Search time, s (log scale)")
    ax.set_ylabel("F1 against annotations")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.3, handletextpad=0.3, borderaxespad=0.0, ncol=1,
              frameon=False)   # outside the axes: the points fill the panel
    panel(ax, "b", x=-0.3)
    save(fig, "template_matching.pdf")


def fig_picking():
    """Average precision of particle pickers on the test halves of four sets, (a) published general models with their
    released weights and DeepPick's general network, (b) pickers trained per data set on 1,000 truth picks of the even
    micrographs. Record: docs/picking-benchmark.md, section 'Results (test halves: bgal 12 micrographs / 2,245 truth,
    ...)', first value of each cell (AP); DeepPick general: the leave-one-dataset-out copy where one exists (bgal,
    in-house D2), else the shipped model. Topaz trained on the same 1,000 picks: section 'Pick level (AP; ...)',
    column 'Topaz 1000 picks', held-out rows (an earlier run of the same benchmark, two decimals)."""
    sets = ["β-gal\n(EMPIAR-10204)", "in-house D2", "HCN1\n(EMPIAR-10081)", "EMPIAR-10345"]
    general = [
        ("CryoTransformer", [0.282, 0.167, 0.426, 0.193], C["purple"], [0, 0, 0, 0]),
        ("CryoSegNet", [0.386, 0.016, 0.330, 0.165], C["yellow"], [0, 0, 0, 0]),
        ("crYOLO general", [0.756, 0.635, 0.740, 0.303], C["red"], [1, 0, 1, 0]),
        ("Topaz pretrained", [0.476, 0.529, 0.563, 0.438], C["green"], [0, 0, 0, 0]),
        ("DeepPick general", [0.745, 0.419, 0.695, 0.274], C["sky"], [0, 0, 0, 0]),
    ]
    trained = [
        ("Topaz, 1,000 picks", [0.71, 0.69, 0.58, 0.67], C["green"], [0, 0, 0, 0]),
        ("DeepPick, 1,000 picks", [0.782, 0.728, 0.670, 0.729], C["blue"], [0, 0, 0, 0]),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.12))
    from matplotlib.patches import Patch
    for ax, rows, letter, title in [(axs[0], general, "a", "General models (released weights)"),
                                    (axs[1], trained, "b", "Trained on 1,000 picks of each set")]:
        n = len(rows)
        wbar = 0.8 / n
        x = np.arange(len(sets))
        for i, (name, ap, col, seen) in enumerate(rows):
            xs = x - 0.4 + wbar * (i + 0.5)
            bars = ax.bar(xs, ap, width=wbar * 0.92, color=col, edgecolor=C["ink"], linewidth=0.3)
            for bb, sn in zip(bars, seen):
                if sn:
                    bb.set_hatch("////")
                    bb.set_edgecolor("white")
        ax.set_xticks(x, sets if letter == "a" else ["β-gal", "in-house\nD2", "HCN1", "10345"], fontsize=6.5)
        ax.set_ylim(0, 0.85)
        ax.set_title(title, fontsize=7.5, loc="left")
        hand = [Patch(facecolor=r[2], edgecolor=C["ink"], linewidth=0.3, label=r[0]) for r in rows]
        if letter == "a":
            hand.append(Patch(facecolor=C["red"], edgecolor="white", hatch="////", label="set or protein in training"))
            ax.set_ylabel("Average precision")
        else:
            ax.set_yticklabels([])
        ax.legend(handles=hand, ncol=2 if letter == "a" else 1, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                  fontsize=6.5)
        panel(ax, letter, x=-0.1 if letter == "a" else -0.05, y=1.08)
    save(fig, "picking.pdf")


def fig_refinement():
    """(a) Local regularisation, a test written before it was run: Refine3D with local_reg off and with the current
    defaults, three paired starts each, on five development and five held-out data sets; mean map-model FSC over each
    set's band. (b) DensityModify and Phenix resolve_cryo_em on the held-out sets' half maps, mean map-model FSC from
    the input's resolution to 0.6 A finer. Records: (a) records/data/localreg-heldout-bench.json (the protocol
    at tag bench-2026-11-27, 348ada74), (b) records/data/localreg-heldout.json (its maps' DensityModify / Phenix runs; not rerun)
    (records/benchmarks/localreg-heldout.md, records/benchmarks/benchmark-tag.md)."""
    cases = {c["case"]: c for c in json.load(open(rec("records/data/localreg-heldout-bench.json")))["cases"]}
    d = json.load(open(rec("records/data/localreg-heldout.json")))
    dm_cases = {c["case"]: c for c in d["cases"]}
    names = dict(D1="HCN1", D2="CB1-Gi", D3="β-gal", D4="T20S", D5="INX-6",
                 H1="TRPV1", H2="GLP-1R–Gs", H3="tri-snRNP", H4="Pf80S", H5="apoferritin")
    dev, held = ["D1", "D2", "D3", "D4", "D5"], ["H1", "H2", "H3", "H4", "H5"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw=dict(wspace=0.32, width_ratios=[1.45, 1]))
    ax = axs[0]
    xs = list(range(5)) + [x + 6 for x in range(5)]
    for x, k in zip(xs, dev + held):
        c = cases[k]
        off = [v["band"] for v in c["arms"]["off"].values() if v.get("ok")]
        on = [v["band"] for v in c["arms"]["on"].values() if v.get("ok")]
        ax.plot([x - 0.15, x + 0.15], [np.mean(off), np.mean(on)], color=REF2, lw=0.8, zorder=1)
        ax.scatter([x - 0.15] * len(off), off, s=9, color=REF, zorder=2, edgecolors="none")
        ax.scatter([x + 0.15] * len(on), on, s=9, color=CEL, zorder=3, edgecolors="none")
    ax.set_xticks(xs, [names[k] for k in dev + held], rotation=40, ha="right", rotation_mode="anchor", fontsize=6.6)
    ax.axvline(5, color=REF2, lw=0.6, ls=":")
    yl = ax.get_ylim()
    ax.text(2, 0.72, "development", ha="center", fontsize=7, color=T.ink2)
    ax.text(8, 0.72, "held out", ha="center", fontsize=7, color=T.ink2)
    ax.set_ylim(0.2, 0.75)
    ax.set_ylabel("Mean map-model FSC")
    ax.scatter([], [], s=12, color=REF, label="local_reg off")
    ax.scatter([], [], s=12, color=CEL, label="defaults (local_reg on)")
    ax.legend(loc="lower left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.2)
    panel(ax, "a", x=-0.13, y=1.02)
    ax = axs[1]
    for i, k in enumerate(held):
        sc = dm_cases[k]["denmod"]["scores"]
        vals = [sc[a]["band_res_to_res06"] for a in ("input", "celeris", "phenix")]
        ax.plot([i, i], [min(vals), max(vals)], color=REF2, lw=0.8, zorder=1)
        for v, col, mk in zip(vals, [REF2, CEL, REF], ["o", "o", "D"]):
            ax.scatter([i], [v], s=16, color=col, marker=mk, zorder=3, edgecolors="none")
    ax.set_xticks(range(5), [names[k] for k in held], rotation=40, ha="right", rotation_mode="anchor", fontsize=6.6)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylabel("Mean map-model FSC (finest 0.6 Å)")
    ax.scatter([], [], s=14, color=REF2, label="input half maps")
    ax.scatter([], [], s=14, color=CEL, label="Celeris DensityModify")
    ax.scatter([], [], s=14, color=REF, marker="D", label="Phenix resolve_cryo_em")
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.2)
    ax.set_ylim(0.05, 0.42)
    panel(ax, "b", x=-0.2, y=1.02)
    save(fig, "refinement.pdf")

def fig_sta():
    """(a) HIV-1 capsid, the bin-1 chain of jobs (21,346 particles, each job's automatic mask): bin-2 refinement,
    tilt fits, refinement, second round, local motion, 20 % excluded. Record: docs/guide-sta.md, 'Tutorial at bin 1'.
    (b) the map of TomoRefine3D 094 (21,346 particles, C6), drawn by the viewer's path tracer: sta_hiv_map.png
    (renders/NOTES_gallery.md, "sta_hiv_map.png")."""
    steps = [("Bin-2 refinement\n(Nyquist 5.4 Å)", 5.40), ("+ per-tilt CTF\nand shift fits", 4.47),
             ("+ refinement", 4.25), ("+ second round of\ntilt fits, refinement", 4.11), ("+ local motion", 3.99),
             ("+ worst 20 %\nexcluded", 3.93)]
    if renders_missing("sta", ["sta_hiv_map.png"]):
        return
    fig = plt.figure(figsize=(W, 2.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.05)
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(steps))[::-1]
    ax.barh(y, [s[1] for s in steps], color=[ICE_LIGHT] + [CEL] * 5, height=0.6)
    ax.set_yticks(y, [s[0] for s in steps], fontsize=7)
    ax.set_xlim(3.5, 5.7)
    ax.set_xlabel("Resolution, Å (corrected masked FSC 0.143)")
    for yy, (_, v) in zip(y, steps):
        ax.text(v + 0.03, yy, f"{v:.2f} Å", va="center", fontsize=7)
    panel(ax, "a", x=-0.36)
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(plt.imread(os.path.join(FIG, "sta_hiv_map.png")))
    ax2.axis("off")
    panel(ax2, "b", x=0.0, y=0.97)
    save(fig, "sta_hiv.pdf")


def _md_table(path, heading):
    """Rows of the first markdown table after `heading` in a record, as lists of cell strings."""
    t = open(rec(path), encoding="utf-8").read().split(heading, 1)[1]
    rows = []
    for line in t.splitlines():
        if line.startswith("|"):
            cells = [c.strip().replace("*", "") for c in line.strip().strip("|").split("|")]
            if not set(cells[0]) <= set("-: "):
                rows.append(cells)
        elif rows:
            break
    return rows[1:]                               # without the header row


def _pair(cell):
    a, b = [c.strip() for c in cell.split("/")[:2]]
    return (float(a) if a not in ("-", "") else None, float(b) if b not in ("-", "") else None)


def paired_by_entry(cases, ours, theirs, n_boot=4000, seed=0):
    """Per-entry mean of the paired differences (ours - theirs) and the median of those means with a 95 % bootstrap
    interval that resamples entries (the deposited and perturbed starts of one entry are not independent)."""
    ent = {}
    for c, o, t in zip(cases, ours, theirs):
        ent.setdefault(c.split("_")[0], []).append(o - t)
    keys = list(ent)
    means = np.array([np.mean(ent[k]) for k in keys])
    rng = np.random.default_rng(seed)
    boot = np.median(means[rng.integers(0, len(means), (n_boot, len(means)))], axis=1)
    return keys, ent, float(np.median(means)), np.percentile(boot, [2.5, 97.5])


def fig_models():
    """(a-c) RefineModel against phenix.real_space_refine 1.21.2, paired per entry, at the defaults frozen before the
    benchmark (its first run: the test). Record: docs/model-refine-benchmark.md, '### Per-case table' (72 full-map runs,
    each cell ours / Phenix; the 58 runs Phenix finished are paired) and '### Half-map runs' (refined against half 1,
    FSC to the unused half 2; 26 paired). The rerun after the defaults changed has medians only in the record
    ('Benchmark rerun'); it is quoted in the text as a development result, not plotted.
    (d) all-atom clashscore against phenix.molprobity 2.1 on 1,050 EM entries, each program with its own hydrogens.
    Record: records/data/hydrogen-check-em.json (models[].full_clashscore, phenix_clashscore).
    (e) ModelValidate against Phenix 1.21.2 and wwPDB reports on 150 EMDB / PDB pairs. Record:
    docs/figures/validation-agreement/agreement.csv (set 'main', group 'all', column within_tol)."""
    rec_md = "docs/model-refine-benchmark.md"
    full = _md_table(rec_md, "### Per-case table")
    cols = {"cc": 3, "mp": 12}
    runs = [r for r in full if _pair(r[3])[1] is not None]
    half = _md_table(rec_md, "### Half-map runs")
    hruns = [r for r in half if _pair(r[1])[1] is not None]
    bins = ["1.8-2.5", "2.5-3.2", "3.2-4.0", "4.0-4.5"]
    fig = plt.figure(figsize=(W, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62, wspace=0.42)
    spec = [("Δ CC$_\\mathrm{mask}$", runs, 3, "a"), ("Δ MolProbity score", runs, 12, "b"),
            ("Δ FSC to the unused half", hruns, 1, "c")]
    for k, (name, rows, col, letter) in enumerate(spec):
        ax = fig.add_subplot(gs[0, k])
        cases = [r[0] for r in rows]
        o = [_pair(r[col])[0] for r in rows]
        t = [_pair(r[col])[1] for r in rows]
        keys, ent, med, ci = paired_by_entry(cases, o, t)
        binof = {r[0].split("_")[0]: r[1] for r in full}
        keys.sort(key=lambda e: (bins.index(binof.get(e, bins[0])), np.mean(ent[e])))
        for i, e in enumerate(keys):
            for c, oo, tt in zip(cases, o, t):
                if c.split("_")[0] == e:
                    filled = not c.endswith("p1.0")
                    ax.scatter([i], [oo - tt], s=9, lw=0.7, zorder=3,
                               facecolors=CEL if filled else "none", edgecolors=CEL)
        ax.axhline(0, color=REF2, lw=0.6, zorder=0)
        ax.axhline(med, color=AMBER, lw=0.9, zorder=1)
        edges = [sum(1 for e in keys if binof.get(e) == b) for b in bins]
        x0 = 0
        for n in edges[:-1]:
            x0 += n
            ax.axvline(x0 - 0.5, color=REF2, lw=0.4, ls=":")
        ax.set_xticks([])
        ax.set_xlabel("Entries, by map resolution →", fontsize=6.8)
        ax.set_ylabel(name, fontsize=7)
        ax.set_title(f"median {med:+.3f}; {len(keys)} entries, {len(rows)} runs\n95 % CI {ci[0]:+.3f} to "
                     f"{ci[1]:+.3f}", fontsize=6.3, loc="left", pad=3, fontweight="normal")
        print(f"  models {letter}: median of entry means {med:+.4f}, CI {ci[0]:+.4f} {ci[1]:+.4f}, "
              f"{len(keys)} entries, {len(rows)} runs")
        panel(ax, letter, x=-0.42, y=1.2)
    h = json.load(open(rec("records/data/hydrogen-check-em.json")))
    pairs = np.array([(m["phenix_clashscore"], m["full_clashscore"]) for m in h["models"]
                      if m.get("phenix_clashscore") is not None and m.get("full_clashscore") is not None], float)
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(pairs[:, 0], pairs[:, 1] - pairs[:, 0], s=4, color=CEL, lw=0, alpha=0.6)
    ax.axhline(0, color=REF2, lw=0.6, zorder=0)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 150)
    ax.set_ylim(-2, 2)
    ax.set_xlabel("phenix.molprobity clashscore")
    ax.set_ylabel("Celeris − Phenix")
    print("  clashscore: n = %d, mean diff %.3f, sd %.3f" % (len(pairs), (pairs[:, 1] - pairs[:, 0]).mean(),
                                                            (pairs[:, 1] - pairs[:, 0]).std()))
    panel(ax, "d", x=-0.42, y=1.02)

    # the 17 metric-reference comparisons of the text (16 metrics; rotamer outliers against two references)
    show = [("cc_mask", "CC$_\\mathrm{mask}$"), ("cc_volume", "CC$_\\mathrm{volume}$"), ("cc_peaks", "CC$_\\mathrm{peaks}$"),
            ("cc_box", "CC$_\\mathrm{box}$"), ("q_mean", "mean Q-score"), ("atom_inclusion", "atom inclusion"),
            ("backbone_inclusion_noH", "backbone inclusion"), ("emringer", "EMRinger"),
            ("rama_favoured", "Rama. favoured"), ("rama_outliers", "Rama. outliers"), ("rama_z", "Rama-Z"),
            ("rotamer_outliers", "rotamer outl. (Phenix)"), ("rotamer_outliers_wwpdb", "rotamer outl. (wwPDB)"),
            ("cbeta", "C$\\beta$ deviations"), ("cablam_outliers", "CaBLAM outliers"),
            ("cablam_disfavored", "CaBLAM disfavoured"), ("cablam_ca", "CaBLAM C$\\alpha$")]
    rows = {r["metric"]: r for r in csv.DictReader(open(rec("docs/figures/validation-agreement/agreement.csv")))
            if r["set"] == "main" and r["group"] == "all"}
    ax = fig.add_subplot(gs[1, 1:])
    vals = [100 * float(rows[m]["within_tol"]) for m, _ in show]
    xs = np.arange(len(show))
    ax.bar(xs, vals, color=[CEL if v >= 90 else C["sky"] for v in vals], width=0.7)
    for xx, v in zip(xs, vals):
        ax.text(xx, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(xs, [s for _, s in show], rotation=50, ha="right", fontsize=6.3)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Pairs within tolerance, %")
    panel(ax, "e", x=-0.12, y=1.02)
    save(fig, "models.pdf")


def fig_speed():
    """Job times against cryoSPARC v5.0.6, both programs on one RTX PRO 4000 Blackwell, from the start of each job's
    process to its finish. Celeris: docs/benchmark-vs-cryosparc.md, 'Re-run with version 3', 'Repeats on an
    idle machine' (median of three runs under the idle gate; the run with the median time is the one scored in 'Time
    and quality from the same run'; artifact csbench-rerun, idle_repeats_2026_11_19); 348,241-particle 2D: the same table
    (median of three runs on an idle machine, data file csbench-cb1-idle); 153,345-particle refinement: 'Large set on one card' (median of three); motion
    correction: 'Motion correction and CTF, 20 T20S movies' (median of three, motionctf_2026_11_19). cryoSPARC:
    'Matched wall times' (records/data/csbench-walltime.json). CB1-Gi: 'CB1-Gi, Membrane or flexible,
    version 3' and 'CB1-Gi, defaults, version 3' (median of three runs on an idle machine,
    records/data/csbench-cb1-idle.json). cryoSPARC, except the 153,345-particle and motion rows: medians of
    random_seed 1-3 on an idle machine (records/benchmarks/program-compare.md, 'Window 1'; data file
    records/data/program-compare.json). Shown as the ratio
    of the times, with both times."""
    rows = [("2D classification", "β-gal, 4,452 particles, K 20", 33.1, 125.7),
            ("2D classification", "HCN1, 39,352, K 50", 106.2, 146.2),
            ("2D classification", "T20S, 10,113, K 50", 136.1, 138.0),
            ("2D classification", "β-gal, 348,241 at 64 px, K 100", 441.1, 442.2),
            ("Ab initio, from the particles", "β-gal, D2", 87.6, 207.2),
            ("Ab initio, from the particles", "HCN1, C4", 136.9, 238.9),
            ("Ab initio, from the particles", "T20S, D7", 153.2, 569.1),
            ("Refinement, preset vs NU", "β-gal, 4,452", 52.7, 199.0),
            ("Refinement, preset vs NU", "T20S, 10,113", 100.0, 349.9),
            ("Refinement, preset vs NU", "HCN1, 39,352", 220.6, 412.2),
            ("Refinement, preset vs NU", "CB1-Gi, 90,992", 378.7, 361.9),
            ("Refinement, defaults vs homogeneous", "β-gal, 4,452", 44.5, 109.5),
            ("Refinement, defaults vs homogeneous", "T20S, 10,113", 67.5, 127.1),
            ("Refinement, defaults vs homogeneous", "HCN1, 39,352", 108.1, 203.4),
            ("Refinement, defaults vs homogeneous", "CB1-Gi, 90,992", 190.9, 209.2),
            ("Refinement, defaults vs homogeneous", "β-gal, 153,345 at 320 px", 406.7, 373.8),
            ("Motion correction and CTF", "T20S, 20 movies", 75.6, 235.4)]
    fig, ax = plt.subplots(figsize=(W, 4.2))
    y = np.arange(len(rows))[::-1].astype(float)
    groups = []
    for i, r in enumerate(rows):            # a small gap between groups
        if i and r[0] != rows[i - 1][0]:
            y[i:] -= 1.0
        if not i or r[0] != rows[i - 1][0]:
            groups.append((r[0], y[i]))
    ratio = np.array([r[3] / r[2] for r in rows])
    ax.axvline(1.0, color=T.ink2, lw=0.6, zorder=0)
    ax.hlines(y, 1.0, ratio, color=ICE_LIGHT, lw=2.2, zorder=1)
    ax.scatter(ratio, y, s=26, color=[CEL if v >= 1 else REF for v in ratio], zorder=3, edgecolors="none")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 60)
    ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_yticks(y, [r[1] for r in rows], fontsize=7)
    ax.tick_params(axis="y", length=0)
    for yy, r, v in zip(y, rows, ratio):
        cs = f"{r[3]:,.1f}" if isinstance(r[3], float) else f"{r[3]:,d}"     # cryoSPARC as recorded
        ax.text(58, yy, f"{r[2]:,.1f} s vs {cs} s", va="center", ha="right", fontsize=6.5, color=T.ink2)
    for name, yy in groups:
        ax.text(-0.02, yy + 0.8, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                fontweight="bold", color=T.ink)
    ax.set_ylim(y.min() - 0.7, y.max() + 1.1)
    ax.set_xlabel("cryoSPARC time / Celeris time (log scale); right: Celeris vs cryoSPARC, process start to finish")
    ax.spines["left"].set_visible(False)
    save(fig, "speed.pdf")


def _rsr_runs(d, starts):
    out = []
    for r in d["flow"]:
        if r["start"] in starts and r.get("ours_scored") and r.get("phenix_scored"):
            out.append(r)
    return out


def fig_rsr_heldout():
    """Real-space refinement on 36 structures released after the code was frozen (protocol written first): Celeris
    RefineModel and phenix.real_space_refine 2.1, both at their defaults, scored by the same Phenix 2.1 validators.
    Record: records/data/model-refine-heldout-v040.json ('flow' per run, 'summary', 'by_bin'; Celeris 0.4.0, Phenix
    arm of model-refine-heldout); records/benchmarks/model-refine-heldout-v040.md."""
    d = json.load(open(rec("records/data/model-refine-heldout-v040.json")))
    bins = ["1.8-2.5", "2.5-3.2", "3.2-4.0", "4.0-4.5"]
    bcol = dict(zip(bins, [ICE_DARK, ICE, KIND["d2"], KIND["d3"]]))
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(wspace=0.6, width_ratios=[1, 1, 1.1]))
    for ax in axs:
        ax.set_box_aspect(1)
    # (a) free FSC against half map 2, models refined against half map 1 from AlphaFold DB starts
    ax = axs[0]
    for b in bins:
        rr = [r for r in _rsr_runs(d, {"half1_af"}) if r["bin"] == b and r["ours"]["fsc_h2"] is not None
              and r["phenix"]["fsc_h2"] is not None]
        ax.scatter([r["phenix"]["fsc_h2"] for r in rr], [r["ours"]["fsc_h2"] for r in rr], s=12, color=bcol[b],
                   edgecolors="none", label=f"{b.replace('-', '–')} Å", zorder=3)
    ax.plot([0, 1], [0, 1], color=T.ink2, lw=0.6, zorder=1)
    ax.set_xlim(0.2, 0.8); ax.set_ylim(0.2, 0.8)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8]); ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Phenix: FSC to unused half map")
    ax.set_ylabel("Celeris: FSC to unused half map")
    # (b) MolProbity score, every paired run (sets A, B and C)
    ax = axs[1]
    for b in bins:
        rr = [r for r in _rsr_runs(d, {"half1_af", "half1_dep", "half1_p1.0", "dep", "p1.0"}) if r["bin"] == b]
        ax.scatter([r["phenix"]["molprobity"] for r in rr], [r["ours"]["molprobity"] for r in rr], s=7,
                   color=bcol[b], edgecolors="none", alpha=0.85, zorder=3)
    ax.plot([0, 4], [0, 4], color=T.ink2, lw=0.6, zorder=1)
    ax.set_xlim(0.5, 3.5); ax.set_ylim(0.5, 3.5)
    ax.set_xticks([1, 2, 3]); ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Phenix: MolProbity score")
    ax.set_ylabel("Celeris: MolProbity score")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.33, -0.1), ncol=4,
               fontsize=6.5, handletextpad=0.1, columnspacing=1.0, title="Resolution bin", title_fontsize=6.5)
    # (c) paired median difference of the free FSC per resolution bin, with the 95 % interval clustered by entry
    ax = axs[2]
    sets = [("A: half 1, AlphaFold DB start", "AlphaFold DB start", CEL, -0.12),
            ("B: half 1, deposited / perturbed", "deposited / perturbed", REF, 0.12)]
    for key, lab, col, off in sets:
        for i, b in enumerate(bins):
            m = d["by_bin"].get(b, {}).get(key, {}).get("fsc_h2")
            if not m:
                continue
            lo, hi = m["ci95"]
            ax.plot([i + off, i + off], [lo, hi], color=col, lw=1.2)
            ax.scatter([i + off], [m["median_diff"]], s=18, color=col, zorder=3, label=lab if i == 0 else None)
        allm = d["summary"][key]["metrics"]["fsc_h2"]
        ax.plot([4 + off, 4 + off], allm["ci95"], color=col, lw=1.2)
        ax.scatter([4 + off], [allm["median_diff"]], s=24, color=col, marker="D", zorder=3)
    ax.axhline(0, color=T.ink2, lw=0.6)
    ax.set_xticks(range(5), ["1.8–\n2.5", "2.5–\n3.2", "3.2–\n4.0", "4.0–\n4.5", "all"], fontsize=6.5)
    ax.set_xlabel("Resolution bin (Å)")
    ax.set_ylabel("Free FSC, Celeris − Phenix")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.2, handletextpad=0.1, ncol=2, frameon=False,
              borderaxespad=0.2)   # above the axes, where a title was: the 3.2-4.0 A interval reaches the top
    fig.canvas.draw()
    for ax, letter in zip(axs, "abc"):
        p = ax.get_position()
        fig.text(p.x0 - 0.1, p.y1 + 0.03, letter, fontsize=9, fontweight="bold", va="bottom")
    save(fig, "rsr_heldout.pdf")


def fig_particle_format():
    """Compact particle stacks against float16 MRC stacks. Record records/data/particle-format.json
    (sets, families, per-draw scores, cold loads); the public rows are copied there from the design study's record
    particle-store-round2. (a) Refine3D: each draw's score minus the mean of the null
    family (float16 and float16 + rounding-sized noise), map-model band where the set has a model, else half-map band.
    (b) Cold reads of whole extractions, seconds relative to float16. (c) In-house Refine3D per iteration: the 8-bit
    family's mean FSC over the band minus the null family's, with the 8-bit range (bars) and the null range (shade)."""
    d = json.load(open(rec("records/data/particle-format.json")))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.9), gridspec_kw=dict(width_ratios=[1.2, 0.95, 1.15]))
    sets = [s for s in d["sets"] if s.get("refine3d")]
    for i, s in enumerate(sets):
        runs = s["refine3d"]
        key = "mm_band" if all(r.get("mm_band") is not None for r in runs) else "half_band"
        null = np.array([r[key] for r in runs if r["family"] == "null"])
        mu = null.mean()
        for fam, col, dy in (("null", REF, -0.13), ("int8", CEL, 0.13)):
            v = np.array([r[key] for r in runs if r["family"] == fam]) - mu
            jit = np.linspace(-0.05, 0.05, len(v)) if len(v) > 1 else np.zeros(1)
            a.scatter(v * 1e3, np.full(len(v), -i + dy) + jit, s=9, color=col, edgecolors="none", zorder=3,
                      label=("float16 and float16 + noise" if fam == "null" else "8-bit and its replicates") if i == 0
                      else None)
        a.text(1.02, -i, "map-model" if key == "mm_band" else "half-map", transform=a.get_yaxis_transform(),
               fontsize=6.5, color=T.ink2, va="center")
    a.axvline(0, color=T.ink2, lw=0.6, zorder=0)
    a.set_yticks([-i for i in range(len(sets))], [s["short"] for s in sets], fontsize=7)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Refine3D: FSC in band minus\nthe null mean ($\\times10^{-3}$)")
    a.legend(loc="lower center", bbox_to_anchor=(0.4, 1.02), ncol=1, fontsize=6.5, handletextpad=0.2, columnspacing=1.0)
    a.spines["left"].set_visible(False)
    panel(a, "a", x=-0.42, y=1.2)
    rows = d["cold_loads"]
    y = np.arange(len(rows))[::-1].astype(float)
    for yy, r in zip(y, rows):
        f16 = r["seconds"]["float16"]
        for k, (fmt, col) in enumerate((("int8", CEL), ("int8-zstd", ICE_DARK))):
            if r["seconds"].get(fmt):
                v = f16 / r["seconds"][fmt]
                b.barh(yy + (0.18 if k == 0 else -0.18), v, height=0.34, color=col,
                       label=("8-bit" if k == 0 else "8-bit + zstd") if yy == y[0] else None)
                b.text(v + 0.04, yy + (0.18 if k == 0 else -0.18), f"{v:.2f}", va="center", fontsize=6, color=T.ink2)
    b.axvline(1, color=T.ink2, lw=0.6)
    b.set_yticks(y, [r["short"] for r in rows], fontsize=6.5)
    b.tick_params(axis="y", length=0)
    b.set_xlabel("cold read:\nfloat16 time / format time")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=6.5, handlelength=1.0, columnspacing=1.0)
    b.spines["left"].set_visible(False)
    panel(b, "b", x=-0.75, y=1.2)
    rsets = [s for s in d["sets"] if s.get("refine3d_rounds")]
    for k, (s, ls, mk) in enumerate(zip(rsets, ("-", "--"), ("o", "s"))):
        its, dm, lo, hi, nlo, nhi = [], [], [], [], [], []
        for row in s["refine3d_rounds"]:
            n_, b_ = row.get("null", {}).get("fsc_band"), row.get("int8", {}).get("fsc_band")
            if not n_ or not b_:
                continue
            its.append(row["it"] + (k - 0.5) * 0.18)
            dm.append((b_["mean"] - n_["mean"]) * 1e3)
            lo.append((b_["mean"] - b_["min"]) * 1e3)
            hi.append((b_["max"] - b_["mean"]) * 1e3)
            nlo.append((n_["min"] - n_["mean"]) * 1e3)
            nhi.append((n_["max"] - n_["mean"]) * 1e3)
        c.fill_between(its, nlo, nhi, color=REF, alpha=0.25, lw=0, label="null range" if k == 0 else None)
        c.errorbar(its, dm, yerr=[lo, hi], color=CEL, ls=ls, marker=mk, ms=2.5, lw=0.8, elinewidth=0.6, capsize=0,
                   label=f"8-bit, {s['short']}")
    c.axhline(0, color=T.ink2, lw=0.6, zorder=0)
    c.set_xlabel("Refine3D iteration")
    c.set_ylabel("FSC in band, 8-bit minus null ($\\times10^{-3}$)", fontsize=6.5)
    c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=6, handlelength=1.6)
    panel(c, "c", x=-0.3, y=1.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "particle_format.pdf")


def fig_gain_estimate():
    """Gain reference estimated from the movies vs the deposited gain vs none, part 2 (200 micrographs per set). Record:
    records/benchmarks/gain-estimate.md, part 2 (records/data/gain-estimate-part2.json and .npz:
    gain crops). Values are read; differences are against each set's reference arm (deposited gain; none where the
    session's gain did not describe the movies)."""
    d = json.load(open(rec("records/data/gain-estimate-part2.json")))
    z = np.load(rec("records/data/gain-estimate-part2.npz"))
    cases = {c["case"]: c for c in d["cases"] if c.get("verdicts")}
    det = dict(bgal="K2", cb1="K2", t20s="K2 s.-res.", calhm1="K3", cgrp="K3", apof_k3="K3 CDS s.-res.",
               bgal_k3="K3 s.-res.", p1="K3 s.-res.", p2="K3 s.-res.", p3="K3 s.-res.", apof_eer="Falcon 4 EER",
               apof_f4="Falcon 4 EER")
    name = dict(bgal="β-gal 10204", cb1="CB1–Gi 10288", t20s="T20S 10025", calhm1="CALHM1 10444",
                cgrp="CGRP rec. 10671", apof_k3="apoferritin 10559", bgal_k3="β-gal 10446", p1="in-house 1",
                p2="in-house 2", p3="in-house 3", apof_eer="apoferritin 10424", apof_f4="apoferritin 10568")
    order = [k for k in ("bgal", "cb1", "t20s", "calhm1", "cgrp", "apof_k3", "bgal_k3", "p1", "p2", "p3",
                         "apof_eer", "apof_f4") if k in cases]
    col = {"no gain": REF, "deposited gain": AMBER, "gain estimate": CEL, "estimate many": ICE_DARK}
    lab = {"no gain": "no gain", "deposited gain": "deposited gain", "gain estimate": "estimate (the 200 movies)",
           "estimate many": "estimate (≤ 500 movies)"}
    fig = plt.figure(figsize=(W, 6.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 2.3], hspace=0.16)
    # a: gains, central crops (sensitivity deviation), three detectors
    show = [k for k in ("bgal", "calhm1", "apof_eer") if f"{k}__crop_estimate" in z.files] or \
        [k for k in order if f"{k}__crop_estimate" in z.files][:3]
    ga = gs[0].subgridspec(1, 3 * len(show) + len(show) - 1, wspace=0.06,
                           width_ratios=sum(([1, 1, 1, 0.55] for _ in show), [])[:-1])
    j = 0
    for k in show:
        ref = z[f"{k}__crop_deposited"] if f"{k}__crop_deposited" in z.files else z[f"{k}__crop_estimate"]
        sd = 3 * float(np.std(ref.astype(float)))
        for nm, t in (("deposited", "deposited"), ("estimate", "est. 200"), ("estimate_many", "est. ≤500")):
            ax = fig.add_subplot(ga[0, j])
            j += 1
            key = f"{k}__crop_{nm}"
            if key in z.files:
                ax.imshow(z[key].astype(float), cmap="gray", vmin=-sd, vmax=sd, interpolation="nearest")
            else:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.text(0.5, 0.5, "no usable\ngain file", ha="center", va="center", fontsize=6, color=T.ink2)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(t, fontsize=5.5, pad=2)
            if nm == "deposited":
                ax.set_ylabel(f"{name[k].split(' ')[0]}\n{det[k]}", fontsize=6)
                if k == show[0]:
                    panel(ax, "a", x=-0.55, y=1.12)
            if nm == "estimate":
                r = ((cases[k].get("gain_agreement") or {}).get("frame_px_box129") or {}).get("r")
                if r is not None:
                    ax.set_xlabel(f"r {r:.2f}", fontsize=6)
        j += 1
    # b - d: one row per set
    gb = gs[1].subgridspec(1, 3, wspace=0.12, width_ratios=[1.0, 1.0, 1.0])
    y = np.arange(len(order))[::-1].astype(float)
    axs = [fig.add_subplot(gb[0, i]) for i in range(3)]
    for ax in axs:
        ax.set_ylim(-0.7, len(order) - 0.3)
        for i in range(len(order)):
            if i % 2 == 0:
                ax.axhspan(y[i] - 0.5, y[i] + 0.5, color=T.grid, lw=0, zorder=0, alpha=0.5)
    axs[0].set_yticks(y, [f"{name[k]} · {det[k]} · {cases[k]['verdicts']['r0']:.2f} Å" for k in order], fontsize=6.3)
    for ax in axs[1:]:
        ax.set_yticks(y, [""] * len(order))
    # b: fixed pattern of the held-out movies
    ax = axs[0]
    var = (("as read", "no gain"), ("deposited gain", "deposited gain"), ("gain estimate", "gain estimate"),
           ("estimate many", "estimate many"))
    h = 0.2
    for i, (v, arm) in enumerate(var):
        for yy, k in zip(y, order):
            st = cases[k]["heldout_pattern"]["variants"].get(v)
            if st is not None:
                ax.barh(yy + (1.5 - i) * h, st["rms_pct"], height=h, color=col[arm], lw=0)
    ax.set_xlabel("Held-out fixed pattern (% rms)")
    panel(ax, "b", x=-0.62, y=1.0)
    # c, d: each arm minus the reference arm
    for ax, what, xl, shade in ((axs[1], "d_res_a", "Δ FSC 0.143 resolution (Å)\n← worse   better →", (-1, 0.05)),
                                (axs[2], "d_primary", "Δ primary-band FSC\n← worse   better →", (-0.01, 1))):
        ax.axvline(0, color=T.ink2, lw=0.6, zorder=1)
        lo, hi = shade
        for i, arm in enumerate(("no gain", "deposited gain", "gain estimate", "estimate many")):
            for yy, k in zip(y, order):
                v = cases[k]["verdicts"]["arms"].get(arm)
                if v is None or v.get(what) is None:
                    continue
                if arm == cases[k]["verdicts"]["reference"]:
                    ax.scatter([0], [yy], s=14, marker="|", color=col[arm], zorder=3, lw=1.2)
                    continue
                x = v[what]
                lim = 0.3 if what == "d_res_a" else 0.08
                if abs(x) > lim:                    # off the scale: at the edge, the value written beside it
                    xe = lim * (1 if x > 0 else -1)
                    right = (x > 0) != (what == "d_res_a")        # (panel c's axis runs right to left)
                    ax.scatter([xe], [yy + (1.5 - i) * 0.2], s=18, color=col[arm], zorder=3, lw=0,
                               marker=">" if right else "<")
                    if arm == "gain estimate":
                        ax.text(xe * 0.82, yy + 0.25, f"{x:+.2f}", ha="right" if right else "left", va="center",
                                fontsize=5.5, color=T.ink2)
                    continue
                ax.scatter([x], [yy + (1.5 - i) * 0.2], s=16, color=col[arm], zorder=3, lw=0)
        ax.set_xlabel(xl)
    axs[1].axvspan(-0.05, 0.05, color=T.grid, lw=0, zorder=0)
    axs[2].axvspan(-0.01, 0.01, color=T.grid, lw=0, zorder=0)
    axs[1].set_xlim(0.33, -0.33)
    axs[2].set_xlim(-0.09, 0.09)
    panel(axs[1], "c", x=-0.05, y=1.0)
    panel(axs[2], "d", x=-0.05, y=1.0)
    handles = [plt.Line2D([], [], marker="s", ls="", color=col[a], markersize=5, label=lab[a]) for a in col]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=6.5,
               handletextpad=0.3, columnspacing=1.2)
    save(fig, "gain_estimate.pdf")


def fig_soft_insertion():
    """Soft insertion after a converged refinement. (a) Schematic (not data): one particle's pose posterior on a cut
    through Refine3D's local grid (3 x 3 rotations about two axes, one step apart) and what each rule inserts into the
    half map's Fourier volume (central sections drawn as lines, angles exaggerated). (b) Eleven public data sets:
    soft_final 1 minus the plain refinement, map-model FSC band mean in the model's mask and in the solvent mask, and
    the plain refinement's repeat minus itself (run-to-run noise); job time ratio at the right. (c) Simulated sets with
    a known true map: FSC with the truth at 4 - 3.4 A, soft insertion in every iteration and soft_final 1, each minus
    the plain refinement. Record: records/data/soft-insertion.json."""
    from matplotlib.patches import Circle
    d = json.load(open(rec("records/data/soft-insertion.json")))
    from matplotlib.colors import LinearSegmentedColormap
    fig = plt.figure(figsize=(W, 4.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], width_ratios=[1.5, 1], hspace=0.62, wspace=0.62)
    # (a) schematic: the same posterior, two insertion rules
    sub = gs[0, :].subgridspec(1, 5, width_ratios=[1, 1, 0.35, 1, 1], wspace=0.25)
    g = np.array([-1.0, 0.0, 1.0])
    cx, cy, sd = 0.35, -0.2, 0.62                     # an illustrative posterior, wider than the grid spacing
    gx, gy = np.meshgrid(g, g)
    w = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * sd ** 2)); w /= w.sum()
    order = np.argsort(w.ravel())[::-1]
    keep = np.zeros(w.size, bool); keep[order[:np.searchsorted(np.cumsum(w.ravel()[order]), 0.99) + 1]] = True
    keep = keep.reshape(w.shape)
    fx = np.linspace(-1.6, 1.6, 161); FX, FY = np.meshgrid(fx, fx)
    dens = np.exp(-((FX - cx) ** 2 + (FY - cy) ** 2) / (2 * sd ** 2))
    deg = 9.0                                        # drawn angle per grid step (exaggerated)
    ib = np.unravel_index(np.argmax(w), w.shape)
    for col, (name, soft) in enumerate((("Best pose", False), ("Soft insertion", True))):
        ax = fig.add_subplot(sub[0, 3 * col])
        ax.contourf(FX, FY, dens, levels=np.linspace(0.1, 1, 6),
                    cmap=LinearSegmentedColormap.from_list("ice", ["white", ICE_LIGHT]))
        for i in range(3):
            for j in range(3):
                if soft:
                    ax.add_patch(Circle((gx[i, j], gy[i, j]), 0.42 * np.sqrt(w[i, j] / w.max()),
                                        color=ICE_DARK if keep[i, j] else REF2, zorder=3))
                else:
                    on = (i, j) == ib
                    ax.add_patch(Circle((gx[i, j], gy[i, j]), 0.42 if on else 0.07, color=ICE_DARK if on else REF2,
                                        zorder=3))
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.tick_params(labelsize=6.5, length=2)
        ax.set_xlabel("rotation offset (steps)", fontsize=6.5, labelpad=1)
        if col == 0:
            ax.set_ylabel("rotation offset (steps)", fontsize=6.5, labelpad=1)
        ax.set_title("pose weights", fontsize=6.8, loc="left")
        ax.text(-0.3, 1.32, name, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
        ax = fig.add_subplot(sub[0, 3 * col + 1])
        ax.add_patch(Circle((0, 0), 1.0, fill=False, color=T.ink2, lw=0.6))
        for i in range(3):
            for j in range(3):
                wt = (1.0 if (i, j) == ib else 0.0) if not soft else (w[i, j] if keep[i, j] else 0.0)
                if wt <= 0:
                    continue
                a = np.deg2rad(20 + deg * gx[i, j] + 0.45 * deg * gy[i, j])
                ax.plot([-np.cos(a), np.cos(a)], [-np.sin(a), np.sin(a)], color=ICE_DARK,
                        lw=0.5 + 2.2 * wt / (w.max() if soft else 1.0), alpha=min(1.0, 0.25 + wt / w.max() * 0.75),
                        solid_capstyle="butt")
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title("sections into the half map", fontsize=6.8, loc="left")
        ax.text(0, -1.32, "one section, weight 1" if not soft else
                f"{int(keep.sum())} sections, weights sum to 1", ha="center", va="top", fontsize=6.3)
    fig.text(0.07, 0.985, "a", fontsize=9, fontweight="bold", va="top")
    # (b) eleven real data sets
    ax = fig.add_subplot(gs[1, 0])
    rows = d["real"]["workstation"]["sets"] + d["real"]["cluster"]["sets"]
    for r in rows:
        r["_g"] = r["model_mask"]["soft_final_1"] - r["model_mask"]["plain"]
        r["_s"] = r["solvent_mask"]["soft_final_1"] - r["solvent_mask"]["plain"]
        r["_n"] = r["model_mask"]["plain_repeat"] - r["model_mask"]["plain"]
        r["_t"] = r["job_s"]["soft_final_1"] / r["job_s"]["plain"]
    rows.sort(key=lambda r: r["_g"])
    y = np.arange(len(rows))
    ax.axvline(0, color=T.ink2, lw=0.6)
    ax.scatter([r["_n"] for r in rows], y, s=14, marker="|", color=T.ink2, linewidths=1.0, label="repeat − plain",
               zorder=3)
    ax.scatter([r["_s"] for r in rows], y, s=16, facecolors="white", edgecolors=ICE_DARK, linewidths=0.9,
               label="soft − plain, solvent mask", zorder=3)
    ax.scatter([r["_g"] for r in rows], y, s=16, color=ICE_DARK, label="soft − plain, model mask", zorder=4)
    labs = [r["name"].replace("beta-gal", "β-gal").replace("CB1-Gi", "CB1–Gi") + f" ({r['sym']})" for r in rows]
    ax.set_yticks(y, labs, fontsize=6.5)
    ax.set_xlim(-0.004, 0.036); ax.set_xticks([0, 0.01, 0.02, 0.03])
    ax.set_xlabel("Δ map-model FSC (band mean)")
    for yy, r in zip(y, rows):
        ax.text(1.02, yy, f"{r['_t']:.2f}×", transform=ax.get_yaxis_transform(), va="center", fontsize=6.3,
                color=T.ink2)
    ax.text(1.02, len(rows) - 0.45, "job time", transform=ax.get_yaxis_transform(), va="bottom", fontsize=6.3,
            color=T.ink2)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.07), ncol=3, fontsize=6.2, handletextpad=0.1,
              columnspacing=0.8, borderaxespad=0.2)
    fig.text(0.07, 0.555, "b", fontsize=9, fontweight="bold", va="top")
    # (c) simulated sets: every iteration against the final iteration only
    ax = fig.add_subplot(gs[1, 1])
    sets = ["n1", "n2", "n4", "n4c"]
    lab = dict(n1="noise 1", n2="noise 2", n4="noise 4", n4c="noise 4,\nno model\nerrors")
    xs = np.arange(len(sets))
    ev = [d["synthetic"]["sets"][s]["soft_every_iteration"] - d["synthetic"]["sets"][s]["plain"] for s in sets]
    fi = [d["synthetic"]["sets"][s]["soft_final_1"] - d["synthetic"]["sets"][s]["plain"] for s in sets]
    ax.bar(xs - 0.19, ev, width=0.36, color=REF, label="soft in every iteration")
    ax.bar(xs + 0.19, fi, width=0.36, color=ICE_DARK, label="one soft final iteration")
    ax.axhline(0, color=T.ink2, lw=0.6)
    ax.set_xticks(xs, [lab[s] for s in sets], fontsize=6.3)
    ax.set_ylim(-0.012, 0.005); ax.set_yticks([-0.01, -0.005, 0, 0.005], ["−0.010", "−0.005", "0", "0.005"])
    ax.set_ylabel("Δ FSC with the true map")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.2, handletextpad=0.3, borderaxespad=0.2)
    fig.text(0.635, 0.555, "c", fontsize=9, fontweight="bold", va="top")
    save(fig, "soft_insertion.pdf")


if __name__ == "__main__":
    if sys.argv[1:]:                  # only the named figures, e.g. make_figures.py gain_estimate
        for name in sys.argv[1:]:
            globals()["fig_" + name]()
        raise SystemExit(0)
    fig_maps()
    fig_screens()
    fig_speed()
    fig_rsr_heldout()
    fig_template_matching()
    fig_picking()
    fig_refinement()
    fig_sta()
    fig_models()
    fig_gain_estimate()
    fig_particle_format()
    fig_soft_insertion()
