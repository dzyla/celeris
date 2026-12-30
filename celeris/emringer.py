# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EMRinger (Barad et al. 2015, Nat. Methods 12:943): side-chain chi1 scans of a map at the model's backbone.

    e = emringer.score(vol, model, apix, origin_a)       # dict: score, threshold, per-residue peaks, the cutoff scan

Written from the paper's Methods ("EMRinger Map Sampling and Analysis", "Global EMRinger Score Calculation"); no
code of Phenix or of the EMRinger repository is used.

Scan. Every non-gamma-branched, non-proline amino acid with a non-H gamma atom (Arg, Asn, Asp, Cys SG, Gln, Glu, His,
Leu, Lys, Met, Phe, Ser OG, Trp, Tyr; MSE as Met) - Gly, Ala, Pro, Ile, Val, Thr are not scanned - has its gamma atom
turned about the CA-CB bond to chi1 = N-CA-CB-G = 0, 5, ..., 355 deg (0 = eclipsed with the amide nitrogen), keeping
the model's CB-G bond length and CA-CB-G angle, and the map is read at each position by trilinear interpolation (the
paper's "eight-point interpolation"). Per residue the peak map value and its chi1 are kept. Map values are used as
they are (no normalisation, sharpening or filtering), so the score does not change when the map is scaled.

Rotameric. The Methods text: a peak within 30 deg (inclusive) of 60, 180 or 300 deg, 39 of the 72 angles, which sets
the null fraction p = 39/72. The paper's published scores, and phenix.emringer's (1.21.2), classify differently: each
sample is labelled 5 deg below the chi1 at which the map is read, and labels in [30, 90) (+ 120, + 240) are rotameric,
i.e. chi1 35 .. 90 deg (36 angles), with p = 39/72 in Z all the same. This was measured from Phenix's output (its
per-residue scans equal ours to 3e-4 r.m.s. one step apart; its code was not read), and with it this module gives
Phenix's scores to the third decimal on six model / map pairs: TRPV1 3J5P / EMD-5778 0.564 (paper 0.56), its
transmembrane part 1.299, 3J9J / EMD-5778 2.567 (paper 2.58), T20S 3J9I / EMD-5623 3.078, beta-galactosidase 6CVM /
EMD-7770 7.660, the mitoribosome 6YWE / EMD-10965 4.080. `score` is that published convention, so it can be compared
with EMRinger scores in the literature; `score_symmetric` is the Methods text's window at the true chi1, higher by
0.3 - 0.9 on those pairs (1.03, 1.56, 3.17, 3.98, 7.94, 4.77).

Score. Cutoffs c_i = mean + i (max - mean) / 20, i = 0 .. 19, from the mean map value over every scanned position of
every residue to the largest one (Phenix's cutoffs to every digit printed). At each cutoff, of the n peaks above it,
k are rotameric: Z = (k - p n) / sqrt(p (1 - p) n), and the EMRinger score = 10 Z / sqrt(L), L = the number of
residues scanned (independent of the cutoff), so copies of a symmetric model and map do not change it. The score is
the largest over the cutoffs (the paper: not a Z-score for statistical use), up to the first cutoff with no rotameric
peak above it, where phenix.emringer ends its scan (best_cutoff). The paper reads ~1 as a goal for a model
in a 3.2-3.5 A map and > 2 for very good models at high resolution; random side-chain directions give ~0.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# residue -> its gamma atom (non-gamma-branched, non-proline, with a non-H gamma atom)
GAMMA = {"ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG", "GLU": "CG", "HIS": "CG", "LEU": "CG",
         "LYS": "CG", "MET": "CG", "MSE": "CG", "PHE": "CG", "SER": "OG", "TRP": "CG", "TYR": "CG"}
STEP_DEG = 5
ROTAMERIC_DEG = (60.0, 180.0, 300.0)
HALF_WIDTH_DEG = 30.0
N_CUTOFFS = 20
ANGLES = np.arange(0, 360, STEP_DEG, dtype=np.float64)


def is_rotameric_symmetric(chi_deg) -> np.ndarray:
    """The Methods text's rule: chi1 (deg) within HALF_WIDTH_DEG (inclusive) of 60, 180 or 300 deg (39 of 72)."""
    c = np.mod(np.asarray(chi_deg, np.float64), 360.0)
    d = np.min([np.abs((c - r + 180.0) % 360.0 - 180.0) for r in ROTAMERIC_DEG], axis=0)
    return d <= HALF_WIDTH_DEG + 1e-9


P_ROTAMERIC = float(is_rotameric_symmetric(ANGLES).mean())    # 39 / 72


def is_rotameric(chi_deg) -> np.ndarray:
    """The published rule (Barad 2015's scores, phenix.emringer; module docstring): chi1 of the map peak in 35 .. 90,
    155 .. 210 or 275 .. 330 deg - its label chi1 - 5 in [30, 90) + 120 k."""
    lab = np.mod(np.asarray(chi_deg, np.float64) - STEP_DEG, 360.0)
    x = np.mod(lab - 30.0, 120.0)
    return x < 60.0 - 1e-9


def scan_atoms(m, rr: dict | None = None) -> dict:
    """The residues EMRinger scans: residue index (into modelgeom.residues) and atom indices N, CA, CB, G (the first
    atom of each name in the residue: the first conformer)."""
    from . import modelgeom
    rr = rr if rr is not None else modelgeom.residues(m)
    names = np.asarray(rr["name"]).astype(str)
    at = modelgeom._atoms(m, rr, ("N", "CA", "CB"))
    nm = np.asarray(m.name).astype(str)
    g = np.full(len(names), -1, int)
    for res, gname in GAMMA.items():
        sel = np.flatnonzero(names == res)
        for i in sel:
            j = np.flatnonzero(nm[rr["start"][i]:rr["end"][i]] == gname)
            if len(j):
                g[i] = rr["start"][i] + j[0]
    ok = (g >= 0) & (at["N"] >= 0) & (at["CA"] >= 0) & (at["CB"] >= 0)
    idx = np.flatnonzero(ok)
    return dict(residue=idx, N=at["N"][idx], CA=at["CA"][idx], CB=at["CB"][idx], G=g[idx])


def scan_positions(n, ca, cb, g, angles_deg=ANGLES) -> np.ndarray:
    """Gamma positions (k, len(angles), 3) at chi1 = angles_deg, turned about the CA-CB axis from the model's gamma
    (bond length and angle kept). n, ca, cb, g: (k, 3) A."""
    from .modelgeom import dihedral
    n, ca, cb, g = (np.asarray(x, np.float64) for x in (n, ca, cb, g))
    u = cb - ca
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    chi0 = dihedral(n, ca, cb, g)                                         # (k,) deg
    d = np.radians(np.asarray(angles_deg, np.float64)[None] - chi0[:, None])  # (k, a)
    v = g - cb                                                            # Rodrigues about u through CB
    c, s = np.cos(d)[..., None], np.sin(d)[..., None]
    uv = (u * v).sum(1)[:, None, None] * u[:, None]
    rot = v[:, None] * c + np.cross(u, v)[:, None] * s + uv * (1 - c)
    return cb[:, None] + rot


def _sample(vol, xyz_vox: np.ndarray) -> np.ndarray:
    """Trilinear values of vol (n^3, z y x) at voxel coordinates (..., 3: x, y, z; voxel i at i), 0 outside."""
    v = torch.as_tensor(vol) if not torch.is_tensor(vol) else vol
    v = v.float()
    n = v.shape[0]
    p = torch.as_tensor(np.asarray(xyz_vox, np.float32).reshape(-1, 3), device=v.device)
    grid = ((p + 0.5) / n * 2 - 1).reshape(1, 1, 1, -1, 3)
    out = F.grid_sample(v[None, None], grid, align_corners=False, padding_mode="zeros")
    return out.reshape(np.asarray(xyz_vox).shape[:-1]).cpu().numpy().astype(np.float64)


def cutoff_scan(peak_value: np.ndarray, rotameric: np.ndarray, mean_value: float, length: int | None = None,
                n_cutoffs: int = N_CUTOFFS) -> dict:
    """The paper's statistic at n_cutoffs cutoffs from mean_value to the largest peak: per cutoff the peaks above it,
    the rotameric ones (rotameric: bool per peak), Z (normal approximation to the binomial, p = 39/72) and the score
    10 Z / sqrt(length)."""
    pv = np.asarray(peak_value, np.float64)
    rot = np.asarray(rotameric, bool)
    length = len(pv) if length is None else int(length)
    top = float(pv.max()) if len(pv) else mean_value
    cut = mean_value + np.arange(n_cutoffs) * (top - mean_value) / n_cutoffs
    above = pv[None] > cut[:, None]
    n_above = above.sum(1)
    n_rot = (above & rot[None]).sum(1)
    p = P_ROTAMERIC
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(n_above > 0, (n_rot - p * n_above) / np.sqrt(p * (1 - p) * np.maximum(n_above, 1)), np.nan)
    sc = 10.0 * z / math.sqrt(max(length, 1))
    return dict(cutoffs=cut, n_above=n_above, n_rotameric=n_rot, z=z, scores=sc)


def best_cutoff(sc: dict) -> int:
    """The cutoff of a scan (cutoff_scan) with the largest score, among the cutoffs before the first one with no
    rotameric peak above it: phenix.emringer ends its scan there (measured from its log and score on 9DG1 in
    EMD-46821, the one pair of eleven with such a cutoff: its last cutoff has 10 peaks, 1 rotameric; the next has 7,
    none rotameric). A cutoff with no rotameric peak scores -10 sqrt(n p / ((1 - p) L)), which rises towards 0 as the
    peaks n above it get fewer: without the stop, a scan that is negative throughout returns the score of its single
    highest peak (9DG1: -0.550 from 1 peak; Phenix -1.003 from 54)."""
    s = np.asarray(sc["scores"], np.float64)
    stop = np.flatnonzero((np.asarray(sc["n_rotameric"]) == 0) & (np.asarray(sc["n_above"]) > 0))
    end = int(stop[0]) if len(stop) and stop[0] > 0 else len(s)
    return int(np.nanargmax(s[:end])) if np.isfinite(s[:end]).any() else 0


def score(vol, m, apix: float, origin_a=(0.0, 0.0, 0.0), rr: dict | None = None, n_cutoffs: int = N_CUTOFFS,
          dev=None) -> dict:
    """EMRinger of model m in map vol (n^3, arrays z y x; x (A) along the last axis, voxel = (x - origin) / apix).
    Returns score (None without scanned residues; the published convention), score_symmetric (the Methods text's
    window), threshold, the cutoff scan, and per scanned residue its index into
    modelgeom.residues (residue), key, peak chi1 (deg), peak value, the model's chi1, rotameric (peak) and above
    (peak above the best cutoff); per_residue_chi1 / per_residue_above: arrays over all residues (NaN / None)."""
    from . import modelgeom
    rr = rr if rr is not None else modelgeom.residues(m)
    nres = len(rr["start"])
    sa = scan_atoms(m, rr)
    k = len(sa["residue"])
    out = dict(method="EMRinger (Barad et al. 2015)", residues_scanned=k, step_deg=STEP_DEG, p_null=P_ROTAMERIC,
               score=None, threshold=None)
    chi_all = np.full(nres, np.nan)
    above_all = np.full(nres, np.nan)
    if k == 0:
        out.update(per_residue_chi1=chi_all, per_residue_above=above_all, residue=np.zeros(0, int))
        return out
    xyz = np.asarray(m.xyz, np.float64)
    pos = scan_positions(xyz[sa["N"]], xyz[sa["CA"]], xyz[sa["CB"]], xyz[sa["G"]])       # (k, 72, 3)
    v = vol if torch.is_tensor(vol) else torch.as_tensor(np.asarray(vol, np.float32), device=dev or "cpu")
    vals = _sample(v, (pos - np.asarray(origin_a, np.float64)[None, None]) / apix)       # (k, 72)
    j = np.argmax(vals, axis=1)
    peak_val = vals[np.arange(k), j]
    peak_chi = ANGLES[j]
    rot = is_rotameric(peak_chi)
    sc = cutoff_scan(peak_val, rot, float(vals.mean()), k, n_cutoffs)
    sp = cutoff_scan(peak_val, is_rotameric_symmetric(peak_chi), float(vals.mean()), k, n_cutoffs)
    best = best_cutoff(sc)
    above = peak_val > sc["cutoffs"][best]
    bp = best_cutoff(sp)
    model_chi = np.mod(modelgeom.dihedral(xyz[sa["N"]], xyz[sa["CA"]], xyz[sa["CB"]], xyz[sa["G"]]), 360.0)
    chi_all[sa["residue"]] = peak_chi
    above_all[sa["residue"]] = above.astype(float)
    n_ab = int(sc["n_above"][best])
    out.update(score=round(float(sc["scores"][best]), 3), threshold=float(sc["cutoffs"][best]), best=best,
               n_above=n_ab, n_rotameric=int(sc["n_rotameric"][best]),
               rotameric_fraction=round(float(sc["n_rotameric"][best]) / max(n_ab, 1), 4),
               rotameric_fraction_all=round(float(rot.mean()), 4), map_mean=float(vals.mean()),
               cutoffs=sc["cutoffs"], n_above_scan=sc["n_above"], n_rotameric_scan=sc["n_rotameric"],
               z_scan=sc["z"], scores=sc["scores"], score_symmetric=round(float(sp["scores"][bp]), 3),
               threshold_symmetric=float(sp["cutoffs"][bp]), scores_symmetric=sp["scores"], residue=sa["residue"],
               key=np.asarray(rr["key"])[sa["residue"]], peak_chi1=peak_chi, peak_value=peak_val,
               model_chi1=model_chi, rotameric=rot, above=above, per_residue_chi1=chi_all,
               per_residue_above=above_all)
    return out


def summary(e: dict) -> dict:
    """The summary keys a report adds (score, cutoff, counts)."""
    if e.get("score") is None:
        return dict(emringer_score=None, emringer_residues=e.get("residues_scanned", 0))
    return dict(emringer_score=e["score"], emringer_score_symmetric=e.get("score_symmetric"),
                emringer_threshold=round(e["threshold"], 5),
                emringer_residues=e["residues_scanned"], emringer_above=e["n_above"],
                emringer_rotameric_pct=round(100 * e["rotameric_fraction"], 1))


def payload(e: dict) -> dict:
    """report.json's "emringer": the score, the cutoff scan and the peak-chi1 histogram above the best cutoff."""
    out = {k: e.get(k) for k in ("method", "score", "score_symmetric", "threshold", "threshold_symmetric",
                                 "residues_scanned", "n_above", "n_rotameric",
                                 "rotameric_fraction", "rotameric_fraction_all", "map_mean", "step_deg", "p_null")}
    if e.get("score") is None:
        return out
    r4 = (lambda a: [None if not np.isfinite(x) else round(float(x), 4) for x in np.asarray(a, np.float64)])
    out.update(scan=dict(cutoff=r4(e["cutoffs"]), n_above=[int(x) for x in e["n_above_scan"]],
                         n_rotameric=[int(x) for x in e["n_rotameric_scan"]], score=r4(e["scores"]),
                         score_symmetric=r4(e["scores_symmetric"])),
               histogram=dict(chi1=ANGLES.tolist(),
                              above=np.bincount((e["peak_chi1"][e["above"]] // STEP_DEG).astype(int),
                                                minlength=len(ANGLES)).tolist(),
                              all=np.bincount((e["peak_chi1"] // STEP_DEG).astype(int),
                                              minlength=len(ANGLES)).tolist()))
    return out


# --------------------------------------------------------------------------------------------- figure
def _draw(path, e, title_):
    from .plotstyle import STATUS, T, grid_y, plt, title, top
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))
    fig.subplots_adjust(left=0.07, right=0.985, top=top(fig, 0.75), bottom=0.15, wspace=0.28)
    ax = axs[0]
    for r in ROTAMERIC_DEG:                     # the published rule's bins (is_rotameric): bars at [a, a + 5)
        ax.axvspan(r - HALF_WIDTH_DEG + STEP_DEG, r + HALF_WIDTH_DEG + STEP_DEG, color=T.ink3, alpha=0.15, lw=0)
    h_all = np.bincount((e["peak_chi1"] // STEP_DEG).astype(int), minlength=len(ANGLES))
    h_ab = np.bincount((e["peak_chi1"][e["above"]] // STEP_DEG).astype(int), minlength=len(ANGLES))
    ax.bar(ANGLES + STEP_DEG / 2, h_all, width=STEP_DEG, color=T.ink3, alpha=0.5, label="all peaks")
    ax.bar(ANGLES + STEP_DEG / 2, h_ab, width=STEP_DEG, color=T.series[0], label="above the cutoff")
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_xlabel("χ1 of the map peak (°)")
    ax.set_ylabel("residues")
    grid_y(ax)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax = axs[1]
    ax.plot(e["cutoffs"], e["scores"], "-o", ms=3, color=T.series[0], label="EMRinger score")
    ax.axvline(e["threshold"], color=STATUS["serious"], lw=1, ls=(0, (4, 3)))
    ax.axhline(0, color=T.ink3, lw=1)
    ax.set_xlabel("map value cutoff")
    ax.set_ylabel("EMRinger score")
    grid_y(ax)
    title(fig, "EMRinger", f"{title_} · score {e['score']:.2f} at cutoff {e['threshold']:.3g} · "
          f"{100 * e['rotameric_fraction']:.0f} % of {e['n_above']} peaks rotameric · {e['residues_scanned']} "
          f"residues scanned · window of the Methods text {e['score_symmetric']:.2f}")
    fig.savefig(path)
    plt.close(fig)


def figure(path, e: dict, title_: str = ""):
    """Peak-chi1 histogram (rotameric windows shaded) and score against the cutoff."""
    if e.get("score") is None:
        return None
    from .plotstyle import themed
    return themed(_draw)(path, e, title_)
