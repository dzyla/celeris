# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figure "localreg" of the preprint: local regularisation on a real half map (a CB1-Gi refinement made without it),
every panel computed by celeris.localreg (localreg_fig_data.py writes localreg_fig.npz on the machine holding the maps).
Row (a), Fourier space, global: one Fourier transform of the whole half map, its band filters (a partition of unity)
and one noise level per band from the FSC. Row (b), real space, local: for two bands, the band component, its local
power in a window of one wavelength, the gain and the weighted band; then the reference with one weight per shell and
the locally regularised reference (the sum of the weighted bands), on the same plane.
Labels inside the gain panels: localreg_fig_labels.txt, lines "text, row, column" in plane pixels.

    python records/figures/localreg_schematic.py      # reads FIG/localreg_fig.npz, writes FIG/localreg_schematic.pdf

FIG: make_figures.py's figure folder.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_figures as mf  # noqa: E402  (style, colours, font)

plt = mf.plt
DATA = os.environ.get("LOCALREG_FIG_DATA", os.path.join(mf.FIG, "localreg_fig.npz"))
CROP = float(os.environ.get("LOCALREG_FIG_CROP", "0.8"))     # the central share of the plane shown in (b)


def crop(a):
    h, w = a.shape
    dh, dw = int(h * (1 - CROP) / 2), int(w * (1 - CROP) / 2)
    return a[dh:h - dh, dw:w - dw]


def _clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    d = np.load(DATA)
    n, apix = int(d["n"]), float(d["apix"])
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle
    ice = LinearSegmentedColormap.from_list("ice", ["#FFFFFF", mf.ICE_LIGHT, mf.ICE, mf.ICE_DARK])
    bands = sorted({k.split("_")[0] for k in d.files if k.startswith("b") and k.endswith("_h")},
                   key=lambda t: -float(d[t + "_res_a"]))
    shown_a = [float(d[b + "_res_a"]) for b in bands]
    labels = []
    lab_path = os.path.join(HERE, "localreg_fig_labels.txt")
    if os.path.exists(lab_path):
        for line in open(lab_path, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                parts = [x.strip() for x in line.split(",")]
                t, r, c = parts[0], float(parts[1]), float(parts[2])
                dr, dc = (float(parts[3]), float(parts[4])) if len(parts) > 4 else (0.0, 0.0)
                labels.append((t, r, c, dr, dc))

    fig = plt.figure(figsize=(mf.W, 6.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.1], hspace=0.3)
    top = outer[0].subgridspec(1, 2, wspace=0.35, width_ratios=[1, 1.7])
    # (a) the half map's central Fourier section with the band centres as rings
    ax = fig.add_subplot(top[0])
    sec = d["section"]
    c = sec.shape[0] // 2
    ax.imshow(sec, cmap="gray_r", vmin=np.percentile(sec, 5), vmax=np.percentile(sec, 99.7),
              extent=(-c, sec.shape[1] - c, sec.shape[0] - c, -c))
    ks, band_a = d["ks"], d["band_a"]
    for j in range(1, len(ks)):
        hl = any(abs(band_a[j] - s) < 1e-3 for s in shown_a)
        ax.add_patch(Circle((0, 0), ks[j], fill=False, lw=1.0 if hl else 0.35, color=mf.AMBER if hl else mf.ICE,
                            alpha=1.0 if hl else 0.7))
        if hl:
            ax.text(ks[j] * 0.74, -ks[j] * 0.74, f"{band_a[j]:.1f} Å", fontsize=6, color=mf.AMBER, ha="left",
                    va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85))
    lim = min(c, 1.15 * n * apix / max(float(d["res_a"]) * 0.8, 2.2 * apix))
    ax.set_xlim(-lim, lim); ax.set_ylim(lim, -lim)
    _clean(ax)
    ax.set_title("Fourier transform of the whole half map", fontsize=7, pad=3, fontweight="normal")
    ax.text(-0.04, 1.1, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    # band filters against resolution, their sum, the FSC and the noise share
    ax = fig.add_subplot(top[1])
    kl = d["kline"] / (n * apix)
    phis = d["phis"]
    for j in range(1, len(ks)):
        hl = any(abs(band_a[j] - s) < 1e-3 for s in shown_a)
        ax.plot(kl, phis[j], color=mf.AMBER if hl else mf.ICE_LIGHT, lw=1.2 if hl else 0.6, zorder=3 if hl else 2)
    ax.plot(kl, phis[0], color=mf.REF2, lw=0.6)
    ax.plot(kl, phis.sum(0), color=mf.T.ink2, lw=0.7, ls="--")
    f = d["fsc"]
    kf = np.arange(len(f)) / (n * apix)
    ax.plot(kf, f, color=mf.ICE_DARK, lw=1.0)
    ax.plot(kf, np.sqrt(np.clip(1 - f, 0, 1)), color=mf.REF, lw=0.8, ls=":")
    xmax = 1 / max(2.2 * apix, float(d["res_a"]) * 0.8)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.12)
    tk = [t for t in (20, 10, 6, 4.5, 3.5) if 1 / t <= xmax]
    ax.set_xticks([1 / t for t in tk], [f"{t:g}" for t in tk])
    ax.set_xlabel("Resolution (Å)")
    ax.set_yticks([0, 0.5, 1])
    ax.text(0.995, 1.04, "sum of the band filters = 1", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
            color=mf.T.ink2)
    i5 = int(np.argmin(np.abs(f - 0.5)))
    ax.annotate("FSC of the half maps", (kf[i5], f[i5]), (kf[i5] * 0.35, 0.3), fontsize=6.2, color=mf.ICE_DARK,
                arrowprops=dict(arrowstyle="-", color=mf.ICE_DARK, lw=0.5))
    ax.annotate("noise share √(1−FSC):\none noise level per band", (kf[i5], np.sqrt(1 - f[i5])),
                (xmax * 0.62, 0.42), fontsize=6.2, color=mf.REF,
                arrowprops=dict(arrowstyle="-", color=mf.REF, lw=0.5))
    ax.set_title("Bands a quarter octave apart", fontsize=7, pad=12, fontweight="normal")

    # (b) real space, local
    low = outer[1].subgridspec(len(bands), 5, wspace=0.07, hspace=0.12, width_ratios=[1, 1, 1, 1, 1.15])
    heads = ["Band component", "Local power (window)", "Gain, 0 to 1", "Weighted band"]
    ops = ["square, blur", "÷ noise, shrink", "× band"]
    grid = []
    for r, b in enumerate(bands):
        h, P, g, gh = (crop(d[b + k]) for k in ("_h", "_P", "_g", "_gh"))
        v = np.percentile(np.abs(h), 99.5)
        row = []
        for k, (im, cm, lo, hi) in enumerate([(h, "gray_r", -v, v), (P, ice, 0, np.percentile(P, 99.5)),
                                              (g, ice, 0, 1), (gh, "gray_r", -v, v)]):
            ax = fig.add_subplot(low[r, k])
            ax.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            _clean(ax)
            if r == 0:
                ax.set_title(heads[k], fontsize=7, pad=3, fontweight="normal")
            if k == 0:
                ax.text(-0.05, 0.5, f"{float(d[b + '_res_a']):.1f} Å band", transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=7)
            if k == 1:                               # the window: sigma = one wavelength of the band
                s_ = float(d[b + "_sigma_px"])
                ax.add_patch(Circle((im.shape[1] - s_ - 4, s_ + 4), s_, fill=False, color=mf.AMBER, lw=1.2))
                if r == 0:
                    ax.text(im.shape[1] - 2 * s_ - 8, s_ + 4, "window", fontsize=5.5, color=mf.AMBER, ha="right",
                            va="center")
            if k == 2:
                off = int(d[b + "_h"].shape[0] * (1 - CROP) / 2)
                for t, rr, cc, dr, dc in labels:
                    y, x = rr - off, cc - off
                    ax.plot([x], [y], marker="o", ms=2.2, color=mf.T.ink, zorder=4)
                    ax.annotate(t, (x, y), (x + dc, y + dr), fontsize=5.6, color=mf.T.ink, ha="center", va="center",
                                arrowprops=dict(arrowstyle="-", lw=0.5, color=mf.T.ink),
                                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.9),
                                annotation_clip=False)
            row.append(ax)
        grid.append(row)
    right = low[:, 4].subgridspec(2, 1, hspace=0.12)
    lo_ = np.percentile(np.abs(d["local"]), 99.5)
    for k, (key, t) in enumerate([("uniform", "Reference: one weight per shell"),
                                  ("local", "Reference: sum of weighted bands")]):
        ax = fig.add_subplot(right[k])
        ax.imshow(crop(d[key]), cmap="gray_r", vmin=-lo_, vmax=lo_, interpolation="nearest")
        _clean(ax)
        ax.set_title(t, fontsize=6.6, pad=3, fontweight="normal")
    fig.canvas.draw()
    p0 = grid[0][0].get_position()
    fig.text(p0.x0 - 0.045, p0.y1 + 0.03, "b", fontsize=9, fontweight="bold", va="bottom")
    for r, row in enumerate(grid):                   # the operation between the columns, in each row
        for k in range(3):
            p, q = row[k].get_position(), row[k + 1].get_position()
            fig.text((p.x1 + q.x0) / 2, (p.y0 + p.y1) / 2, "›", ha="center", va="center", fontsize=11,
                     color=mf.T.ink2)
            if r == len(grid) - 1:
                fig.text((p.x0 + p.x1) / 2 + (q.x0 - p.x0) / 2, p.y0 - 0.012, ops[k], ha="center", va="top",
                         fontsize=6, color=mf.T.ink2)
    out = os.path.join(mf.FIG, "localreg_schematic.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], "localreg_schematic.png"), bbox_inches="tight", dpi=160)
    print("wrote", out)


if __name__ == "__main__":
    main()
