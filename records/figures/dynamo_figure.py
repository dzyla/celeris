# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figure "dynamo" of the preprint: subtomogram averaging with Dynamo's conventions against Dynamo 1.1.582 on
EMPIAR-10045 (seven tomograms, 2,959-3,014 ribosomes), drawn from two records:

    records/data/dynamo-compare.json   (scripts/dynamo_compare.py: maps, FSC, times)
    records/data/dynamo-paper.json     (scripts/dynamo_paper.py: per-particle pose errors)

    python records/figures/dynamo_figure.py        # writes dynamo.pdf into make_figures.FIG

(a) The corrected masked FSC of each arm's half maps at bin 2 (4.34 A/px, box 128), all in ONE mask (the automatic
mask of the 4V88 model map; 4.47 % of the box), from eval_bin2_celeris / eval_bin2_dynamo, `one_mask.corrected.curve`.
The grey bands mark where the CTF of the seven tomograms crosses zero: for each zero, the range over the tomograms'
0-degree defoci (record meta.real.ctf; 300 kV, Cs 2.7 mm, amplitude contrast 0.07 as in the CTF arm's settings). The
bands are computed here from those recorded values, not measured.
(b) Orientation differences from RELION's poses after one common frame rotation: the share of particles further than x
degrees, from the 1-degree histogram of the record (dynamo-paper, poses.arms); global search arms, at bin 4.
Run times are not drawn: no run of either program was timed under the preprint's idle protocol
(record dynamo-referee, corrections).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402  (style, colours, font)

plt = mf.plt
CMP = mf.rec("records/data/dynamo-compare.json")
PAP = mf.rec("records/data/dynamo-paper.json")


def ctf_zero_bands(defoci_a, kv=300.0, cs_mm=2.7, amp=0.07, kmax=1 / 8.0, nzero=4):
    """For zero n = 1..nzero, the (min, max) spatial frequency over the given defoci (A) where
    chi(k) + asin(amp) = n pi, chi = pi lambda dF k^2 - pi/2 Cs lambda^3 k^4 (underfocus positive)."""
    lam = 12.2639 / np.sqrt(kv * 1e3 * (1 + 0.97845e-6 * kv * 1e3))
    cs = cs_mm * 1e7
    k = np.linspace(1e-4, kmax, 20000)
    out = []
    for n in range(1, nzero + 1):
        ks = []
        for df in defoci_a:
            ph = np.pi * lam * df * k ** 2 - 0.5 * np.pi * cs * lam ** 3 * k ** 4 + np.arcsin(amp)
            i = np.argmax(ph >= n * np.pi)
            if ph[i] >= n * np.pi:
                ks.append(k[i])
        if ks:
            out.append((min(ks), max(ks)))
    return out


def main():
    cmp_ = json.load(open(CMP))
    pap = json.load(open(PAP))
    fig = plt.figure(figsize=(mf.W, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.05], wspace=0.30)

    # (a) one-mask FSC curves
    ax = fig.add_subplot(gs[0])
    cel = cmp_["eval_bin2_celeris"]["arms"]
    dyn = cmp_["eval_bin2_dynamo"]["arms"]
    defoci = [float(x.split(":")[0]) for x in cmp_["eval_bin2_celeris"]["defocus_a"].split(",")]
    for lo, hi in ctf_zero_bands(defoci):
        ax.axvspan(lo, hi, color=mf.T.grid, lw=0, zorder=0)
    arms = [(cel["A_relion_b2"], "RELION poses", mf.REF2, (0, (3, 1.5))),
            (dyn["D_local_b2"], "Dynamo", mf.REF, "-"),
            (cel["C_local_off"], "Celeris", mf.CEL, "-"),
            (cel["C_local_raw"], "Celeris + CTF", mf.ICE_DARK, "-")]
    for a, lab, col, ls in arms:
        c = np.asarray(a["one_mask"]["corrected"]["curve"])
        k = np.arange(len(c)) / (a["box"] * a["apix"])
        ax.plot(k[1:], c[1:], color=col, ls=ls, lw=1.0, label=lab)
    ax.axhline(0.143, color=mf.T.ink2, lw=0.5, ls=":")
    ticks = [40, 25, 18, 14, 11, 9]
    ax.set_xticks([1 / t for t in ticks], [str(t) for t in ticks])
    ax.set_xlim(1 / 60, 1 / 8.68)
    ax.set_ylim(-0.1, 1.02)
    ax.set_xlabel("Resolution (Å)")
    ax.set_ylabel("FSC, one mask")
    ax.legend(loc="upper right", fontsize=6.2, handlelength=1.6, borderaxespad=0.0, bbox_to_anchor=(1.03, 1.03))
    mf.panel(ax, "a", x=-0.2)

    # (b) orientation differences from RELION's poses
    ax = fig.add_subplot(gs[1])
    P = pap["poses"]["arms"]
    for key, lab, col in (("D_global", "Dynamo", mf.REF), ("C_global", "Celeris", mf.CEL)):
        h = np.asarray(P[key]["hist"], float)          # 1-degree bins, 0-180
        surv = 1 - np.cumsum(h) / P[key]["n"]          # share further than x degrees, x = 1..180
        x = np.arange(1, 181)
        ax.step(x, np.maximum(surv, 1e-4), where="post", color=col, lw=1.0,
                label=f"{lab}: {100 * P[key]['within_10deg']:.1f} % < 10°")
    ax.axvline(10, color=mf.T.ink2, lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1, 180)
    ax.set_xticks([1, 3, 10, 30, 180], ["1", "3", "10", "30", "180"])
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("Angle from RELION's pose, x (°)")
    ax.set_ylabel("Share of particles > x")
    ax.legend(loc="upper right", fontsize=6.2, handlelength=1.2, borderaxespad=0.1)
    mf.panel(ax, "b", x=-0.3)

    mf.save(fig, "dynamo.pdf")


if __name__ == "__main__":
    main()
