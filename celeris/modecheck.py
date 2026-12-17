# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Is a mode an artefact? Each mode of a Modes3D job (and each cluster of a ModeMaps job) against what the particles
carry besides their images: defocus, astigmatism, ice, micrograph, collection order, beam-tilt and optics groups, the
viewing direction, pose confidence, contrast scale, pick score, 2D class and half set. A real conformational mode has
no reason to follow any of them; a mode made by a mis-modelled CTF follows defocus, one made by anisotropic sampling
follows the view, one made by ice or normalisation follows the micrograph. Half-set reproducibility (modes.py) does
not catch these: an artefact present in every particle reproduces between halves as well as a real motion.

    check(Z, covariates, mic=...)  -> per (mode, covariate) the share of the mode's variance the covariate explains,
                                      a p-value and a verdict per mode (pure arrays: tests, scripts)
    gather(project, job)           -> the coordinates and covariates of a Modes3D / ModeMaps job
    run(project, job)              -> both, the full table written to the job (artefact_check.json) and the compact
                                      summary returned (summary key `artefact_check`)
    cached(project, job)           -> for jobs made before this existed: computed on request, kept in data/NNN/

Statistics. Each mode's coordinates are turned into normal scores (ranks -> normal quantiles: a few far particles do
not decide anything). A covariate is a grouping of the particles: categories as they are (micrograph, optics group,
2D class, half set), continuous values in deciles (so a U-shaped dependence counts as well as a straight one), the
viewing direction in Fibonacci bins of the sphere where opposite and symmetry-related directions are one view (the
symmetry is the one the poses were refined with - the user's choice, never applied unless the user states it). The effect is the share of the
mode's variance between the groups, less what chance gives (its permutation mean): eps2 = (SSB - E0[SSB]) / SST, one
scale for every covariate (0: nothing; 1: the mode is the covariate). Continuous covariates also give Spearman's r
with a Fisher 95 % interval.

Particles of one micrograph share their micrograph's defocus, ice and group, and a mode may vary between micrographs
for any reason; a particle-level test of a per-micrograph value would then count each micrograph's particles as
independent evidence. So a covariate that is constant within micrographs is tested at the micrograph level (its values
permuted among the micrographs, the mode's own micrograph structure kept), one that is per particle at the particle
level (one-way ANOVA F on the normal scores), and one that varies both ways (CtfRefine's or TemplateMatch's per-particle
defocus) is split into its between-micrograph part (micrograph level) and its within-micrograph part (particle level,
both the mode and the covariate taken about their micrograph means). The micrograph itself is the particle-level test
of no micrograph structure. Permutation p-values beyond the permutations' reach come from a gamma fitted to the null's
mean and variance. All tests of a job together (modes x covariates) are corrected by Holm's step-down procedure, so a
job with many tests does not find associations by multiplicity.

Verdicts: a covariate that is significant (Holm p < ALPHA) and explains >= STRONG of a mode's variance makes it "likely
an artefact"; >= WEAK "partly tracks"; otherwise "no association found". Association with the 2D classes, the contrast
scale or the pose confidence is reported but not counted (a real state shows in 2D, moves density away from the mean the
scale is fitted against, aligns worse) and with the half set says the halves differ. An artefact and a motion of
similar size come out mixed over two modes: per flagged covariate `combined` gives the combination of all the modes it
explains most (the largest eigenvalue of T^-1/2 (B - E0) T^-1/2) and its share.

Calibration cases (scripts/modecheck_eval.py; blob particle, box 64, 60 micrographs, 20,000 particles): a domain
motion alone, an unmodelled defocus-dependent envelope, density present only in top views, motion + envelope, and
scrambled metadata. Per-micrograph values are permuted among micrographs: with every test at the particle level, a mode
that only varies between micrographs would be "explained" by any per-micrograph value, a permuted defocus included.
Measured at version 0.4.1 (3 seeds each): motion clear 3 / 3; envelope (B up to 2000 A^2) "tracks defocus" 3 / 3,
|r| 0.78-0.83 (B up to 5000 A^2: |r| 0.96); top-view density "tracks the viewing direction" 3 / 3, 71-72 %, and the two
signal-free modes (sd 2.4 % of the mean) flagged with it in 3 / 3 (25-28 %); motion + envelope (B 5000) motion clear,
envelope flagged 3 / 3 (|r| 0.95; at B 2000 the envelope forms no mode, nothing flagged); motion + top-view density
motion clear, density flagged 3 / 3 (71-73 %); scrambled metadata (300 runs x 15 sets x 2 schemes, 27,000 modes) 1 flagged, runs
with any significant test 0 - 1.7 % (Holm, ALPHA 1 %). One RTX 4500 Ada; the scrambled sets on one RTX A5000.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import numpy as np
from . import pathmap

VERSION = 1
ALPHA = 0.01                    # Holm-corrected significance
STRONG = 0.10                   # share of a mode's variance: likely an artefact
WEAK = 0.03                     # partly tracks
MOSTLY = 0.5                    # above: the mode is mostly the artefact; below, partly (mixed with a motion)
N_PERM = 999                    # permutations of micrograph-level tests
SPLIT_MIN = 0.05                # a continuous value varying both within and between micrographs (each >= this share of
                                # its variance) is tested in both parts

# what each covariate says when a mode follows it: role "artefact" (counts toward an artefact verdict), "state" / "context"
# (a real state follows it too: 2D classes, the contrast scale, pose confidence; reported, never flagged), "split" (half
# sets: the halves differ)
ROLES = {"class2d": "state", "half": "split", "scale": "context", "fit": "context"}
ADVICE = {
    "defocus": "a CTF that is not modelled exactly (envelope, defocus) varies with defocus",
    "astigmatism": "astigmatism that is not modelled exactly",
    "ice_a": "ice thickness changes the particles' contrast and noise",
    "ice_ring": "ice (the water ring) changes the particles' contrast and noise",
    "ctf_fit_res": "micrographs whose CTF fit is poor",
    "micrograph": "something per micrograph: ice, defocus, normalisation, drift",
    "order": "something drifting during collection",
    "beam_tilt_group": "optics that differ between beam-tilt groups",
    "optics_group": "optics that differ between optics groups",
    "view": "sampling or alignment that depends on the viewing direction (preferred orientation, anisotropy)",
    "tilt": "sampling or alignment that depends on the viewing direction (preferred orientation, anisotropy)",
    "fit": "a state that aligns worse fits worse, and so does misalignment",
    "scale": "a real motion changes it too (the scale is fitted against the mean map)",
    "score": "pick quality: junk or overlapping particles",
    "motion": "beam-induced motion",
    "class2d": "a real state can show in 2D, so can junk",
    "half": "the half sets differ: a split that is not random",
    # subtomograms (tomo_modes)
    "tilt_series": "something per tilt series: its alignment, ice, defocus or dose",
    "depth": "the particle's depth: defocus and ice differ with it, and so does the tilt alignment's error",
    "n_images": "particles seen in fewer tilt images (cut off at the field's edge, or left out) are sampled less",
    "wedge": "the missing wedge: each particle lacks the views past the highest tilt, about a direction fixed in the "
             "tomogram, so in its own frame the gap follows its orientation",
}


# ------------------------------------------------------------------------------------------------- statistics
def normal_scores(y: np.ndarray) -> np.ndarray:
    """Ranks -> standard normal quantiles, column by column (ties averaged); NaN stays NaN."""
    from scipy.stats import norm, rankdata
    y = np.asarray(y, np.float64)
    out = np.full(y.shape, np.nan)
    for k in range(y.shape[1]):
        ok = np.isfinite(y[:, k])
        n = int(ok.sum())
        if n:
            out[ok, k] = norm.ppf((rankdata(y[ok, k]) - 0.5) / n)
    return out


def _codes(values, kind: str, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Group codes (0..G-1; -1 = missing) and, for continuous values, the decile edges."""
    v = np.asarray(values)
    if kind == "category":
        f = np.asarray(v, np.float64)
        ok = np.isfinite(f)
        codes = np.full(len(v), -1, np.int64)
        if ok.any():
            _, codes[ok] = np.unique(f[ok], return_inverse=True)
        return codes, np.zeros(0)
    f = np.asarray(v, np.float64)
    ok = np.isfinite(f)
    codes = np.full(len(f), -1, np.int64)
    if not ok.any():
        return codes, np.zeros(0)
    u = np.unique(f[ok])
    if len(u) <= n_bins:                             # few distinct values: each is a group
        codes[ok] = np.searchsorted(u, f[ok])
        return codes, u
    edges = np.unique(np.quantile(f[ok], np.linspace(0, 1, n_bins + 1)[1:-1]))
    codes[ok] = np.searchsorted(edges, f[ok], side="right")
    return codes, edges


def _ssb(codes: np.ndarray, Y: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray]:
    """Between-group sums of squares and products of the columns of Y (centred): (K, K), and the group counts."""
    cnt = np.bincount(codes, minlength=G).astype(np.float64)
    S = np.stack([np.bincount(codes, weights=Y[:, k], minlength=G) for k in range(Y.shape[1])])
    tot = Y.sum(0)
    return (S / np.maximum(cnt, 1)[None]) @ S.T - np.outer(tot, tot) / max(len(Y), 1), cnt


def combined(Bm: np.ndarray, E0: np.ndarray, T: np.ndarray) -> tuple[float, np.ndarray]:
    """The combination of the modes (unit weights w) whose variance the covariate explains most: the largest
    eigenvalue of T^-1/2 (B - E0) T^-1/2 (B: between-group products, E0 their chance mean, T the total products)."""
    w_, V = np.linalg.eigh(T)
    Ti = V @ np.diag(1 / np.sqrt(np.maximum(w_, 1e-300))) @ V.T
    lam, U = np.linalg.eigh(Ti @ (Bm - E0) @ Ti)
    w = Ti @ U[:, -1]
    w = w / max(np.linalg.norm(w), 1e-300)
    return float(lam[-1]), w * (np.sign(w[np.argmax(np.abs(w))]) or 1)


def _particle_test(codes: np.ndarray, Y: np.ndarray, extra_df: int = 0) -> dict:
    """One-way ANOVA of each column of Y (rows with codes >= 0) across the groups: eps2 (chance-corrected share) and
    the F test's p. extra_df: degrees of freedom already used (micrograph means removed)."""
    from scipy.stats import f as fdist
    ok = codes >= 0
    c, y = codes[ok], Y[ok]
    y = y - y.mean(0)
    n = len(y)
    _, c = np.unique(c, return_inverse=True)
    G = int(c.max()) + 1 if n else 0
    K = Y.shape[1]
    if n < 10 or G < 2:
        return dict(n=n, groups=G, eps2=np.full(K, np.nan), p=np.full(K, np.nan), level="particle")
    Bm, _ = _ssb(c, y, G)
    T = y.T @ y
    ssb, sst = np.diag(Bm), np.diag(T)
    df1, df2 = G - 1, max(n - G - extra_df, 1)
    E0 = df1 * T / max(n - 1 - extra_df, 1)
    eps2 = (ssb - np.diag(E0)) / np.maximum(sst, 1e-300)
    F = (ssb / df1) / np.maximum((sst - ssb) / df2, 1e-300)
    p = fdist.sf(F, df1, df2)
    return dict(n=n, groups=G, eps2=eps2, p=p, level="particle", mats=(Bm, E0, T))


def _gamma_p(obs: float, null: np.ndarray) -> float:
    """P(null >= obs): the permutations' share, or beyond their reach a gamma fitted to their mean and variance."""
    from scipy.stats import gamma
    B = len(null)
    hits = int((null >= obs).sum())
    if hits >= 10:
        return (hits + 1) / (B + 1)
    m, v = float(null.mean()), float(null.var())
    if m <= 0 or v <= 0:
        return (hits + 1) / (B + 1)
    return float(min((hits + 1) / (B + 1), max(gamma.sf(obs, m * m / v, scale=v / m), 1e-300)))


def _micrograph_test(mic: np.ndarray, gm: np.ndarray, Y: np.ndarray, n_perm: int, rng) -> dict:
    """A per-micrograph covariate (group gm[m] of micrograph m; -1 missing) against Y (rows: particles of micrograph
    mic): the between-group SS, its null by permuting the groups among the micrographs (the mode's micrograph structure
    kept), eps2 = (SSB - null mean) / SST."""
    ok = (mic >= 0) & (gm[np.maximum(mic, 0)] >= 0)
    m_ok, y = mic[ok], Y[ok]
    y = y - y.mean(0)
    n, K = y.shape
    used = np.unique(m_ok)
    if n < 10 or len(used) < 3:
        return dict(n=n, groups=0, eps2=np.full(K, np.nan), p=np.full(K, np.nan), level="micrograph", micrographs=len(used))
    _, mi = np.unique(m_ok, return_inverse=True)
    M = len(used)
    nm = np.bincount(mi, minlength=M).astype(np.float64)
    Sm = np.stack([np.bincount(mi, weights=y[:, k], minlength=M) for k in range(K)], 1)     # (M, K)
    g = gm[used]
    _, g = np.unique(g, return_inverse=True)
    G = int(g.max()) + 1
    if G < 2:
        return dict(n=n, groups=G, eps2=np.full(K, np.nan), p=np.full(K, np.nan), level="micrograph", micrographs=M)
    T = y.T @ y
    sst = np.diag(T)
    tot = y.sum(0)

    def ssb_of(gg):
        cnt = np.bincount(gg, weights=nm, minlength=G)
        S = np.stack([np.bincount(gg, weights=Sm[:, k], minlength=G) for k in range(K)])
        return (S / np.maximum(cnt, 1)[None]) @ S.T - np.outer(tot, tot) / n
    Bm = ssb_of(g)
    nullm = np.stack([ssb_of(g[rng.permutation(M)]) for _ in range(n_perm)])     # (B, K, K)
    null = np.diagonal(nullm, axis1=1, axis2=2)
    E0 = nullm.mean(0)
    obs = np.diag(Bm)
    eps2 = (obs - np.diag(E0)) / np.maximum(sst, 1e-300)
    p = np.array([_gamma_p(obs[k], null[:, k]) for k in range(K)])
    return dict(n=n, groups=G, eps2=eps2, p=p, level="micrograph", micrographs=M, mats=(Bm, E0, T))


def spearman_ci(x: np.ndarray, y: np.ndarray, n_eff: int | None = None) -> tuple[float, float, float]:
    """Spearman's r and a Fisher 95 % interval (n_eff: the number of independent units, e.g. micrographs)."""
    from scipy.stats import rankdata
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return float("nan"), float("nan"), float("nan")
    a, b = rankdata(x[ok]), rankdata(y[ok])
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    n = int(n_eff or ok.sum())
    if not np.isfinite(r) or n < 5:
        return r, float("nan"), float("nan")
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), math.sqrt(1.06 / (n - 3))
    return r, math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm's step-down adjusted p-values (NaN left out)."""
    p = np.asarray(p, np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return out
    o = ok[np.argsort(p[ok])]
    m = len(o)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out[o] = np.minimum(adj, 1.0)
    return out


def _view_codes(values, sym: str, bin_deg: float) -> np.ndarray:
    from .rebalance import directions, view_bins
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v).all(1)
    out = np.full(len(v), -1, np.int64)
    if ok.any():
        out[ok] = view_bins(directions(v[ok, 0], v[ok, 1]), bin_deg, sym or "C1")[0]
    return out


def _within_between(values: np.ndarray, mic: np.ndarray) -> tuple[float, float]:
    """Shares of a value's variance within and between micrographs."""
    ok = np.isfinite(values) & (mic >= 0)
    if ok.sum() < 3:
        return 0.0, 0.0
    v, m = values[ok], mic[ok]
    _, mi = np.unique(m, return_inverse=True)
    cnt = np.bincount(mi)
    mean = np.bincount(mi, weights=v) / cnt
    tot = float(((v - v.mean()) ** 2).sum())
    if tot <= 0:
        return 0.0, 0.0
    within = float(((v - mean[mi]) ** 2).sum()) / tot
    return within, 1.0 - within


def check(Z, covariates: dict, mic=None, names=None, n_perm: int = N_PERM, seed: int = 0, raw=False,
          alpha: float = ALPHA, strong: float = STRONG, weak: float = WEAK) -> dict:
    """Z (n, K): coordinates (a column per mode, or 0/1 cluster memberships with raw=True); covariates: key -> dict(
    values (n,) or (n, 2) for a direction (rot, tilt in degrees), kind "continuous" | "category" | "direction", label,
    sym (direction: the poses' symmetry), level "auto" | "particle" | "micrograph"); mic (n,): micrograph index per
    particle (-1 unknown; None: everything at the particle level). names: the columns' names (default "mode k").
    Returns {tests: [...], modes: [{name, verdict, level, top, ...}], alpha, strong, weak, n}."""
    Z = np.asarray(Z, np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    n, K = Z.shape
    names = list(names or [f"mode {k + 1}" for k in range(K)])
    Y = Z - np.nanmean(Z, 0) if raw else normal_scores(Z)
    Y = np.nan_to_num(Y)
    rng = np.random.default_rng(seed)
    mic = None if mic is None else np.asarray(mic, np.int64)
    tests = []

    mats = {}

    def add(key, label, part, res, cov, r=None):
        if "mats" in res and K > 1:
            mats[(key, part)] = (label, res["mats"])
        for k in range(K):
            tests.append(dict(column=k, key=key, label=label, part=part, level=res["level"], n=int(res["n"]),
                              groups=int(res["groups"]), eps2=float(res["eps2"][k]), p=float(res["p"][k]),
                              role=ROLES.get(key, "artefact"), kind=cov["kind"],
                              **({"micrographs": res["micrographs"]} if "micrographs" in res else {}),
                              **({"r": r[k][0], "r_lo": r[k][1], "r_hi": r[k][2]} if r is not None else {})))

    for key, cov in covariates.items():
        kind, label = cov["kind"], cov.get("label", key)
        vals = np.asarray(cov["values"])
        if kind == "direction":
            nb = max(20, n // 40)                        # ~40 particles per view bin on average (opposites merged)
            bin_deg = float(np.clip(math.degrees(math.sqrt(4 * math.pi / (2 * nb))), 8.0, 30.0))
            codes = _view_codes(vals, cov.get("sym", "C1"), cov.get("bin_deg", bin_deg))
            add(key, label, "", _particle_test(codes, Y), cov)
            continue
        f = np.asarray(vals, np.float64)
        level = cov.get("level", "auto")
        within = between = 0.0
        if mic is not None and level == "auto":
            within, between = _within_between(f, mic)
            level = ("micrograph" if within < 1e-6 or within < SPLIT_MIN * 0.2 else
                     "both" if within >= SPLIT_MIN and between >= SPLIT_MIN else "particle")
            if kind == "category" and level == "both":
                level = "particle"
            if kind == "category" and level == "micrograph":     # one group per micrograph (the micrograph itself):
                ok = np.isfinite(f) & (mic >= 0)                  # the particle-level test of micrograph structure
                if len(np.unique(f[ok])) >= 0.5 * len(np.unique(mic[ok])):
                    level = "particle"
        elif level == "auto":
            level = "particle"
        if level in ("micrograph", "both"):
            ok = np.isfinite(f) & (mic >= 0)
            M = int(mic.max()) + 1 if len(mic) else 0
            fm = np.full(M, np.nan)
            if ok.any():
                s = np.bincount(mic[ok], weights=f[ok], minlength=M)
                c = np.bincount(mic[ok], minlength=M)
                fm = np.where(c > 0, s / np.maximum(c, 1), np.nan)
            mb = int(np.clip(np.isfinite(fm).sum() // 5, 2, 10))     # >= ~5 micrographs a bin: few micrographs in
            gm, _ = _codes(fm, kind, n_bins=mb)                       # many bins leave nothing above chance
            res = _micrograph_test(mic, gm, Y, n_perm, rng)
            r = None
            if kind == "continuous":
                r = [spearman_ci(f, Z[:, k], res.get("micrographs")) for k in range(K)]
            add(key, label + (" (between micrographs)" if level == "both" else ""), "between" if level == "both" else "",
                res, cov, r)
        if level in ("particle", "both"):
            if level == "both":                          # the part within micrographs: both about their micrograph means
                ok = np.isfinite(f) & (mic >= 0)
                fw = np.full(n, np.nan)
                Yw = np.zeros_like(Y)
                if ok.any():
                    _, mi = np.unique(mic[ok], return_inverse=True)
                    cnt = np.bincount(mi)
                    fw[ok] = f[ok] - (np.bincount(mi, weights=f[ok]) / cnt)[mi]
                    for k in range(K):
                        Yw[ok, k] = Y[ok, k] - (np.bincount(mi, weights=Y[ok, k]) / cnt)[mi]
                codes, _ = _codes(fw, kind)
                res = _particle_test(codes, Yw, extra_df=int(len(np.unique(mic[ok]))) if ok.any() else 0)
                r = [spearman_ci(fw, Yw[:, k]) for k in range(K)] if kind == "continuous" else None
                add(key, label + " (within micrographs)", "within", res, cov, r)
            else:
                codes, _ = _codes(f, kind)
                res = _particle_test(codes, Y)
                r = [spearman_ci(f, Z[:, k]) for k in range(K)] if kind == "continuous" else None
                add(key, label, "", res, cov, r)
    padj = holm(np.array([t["p"] for t in tests])) if tests else np.zeros(0)
    for t, q in zip(tests, padj):
        t["p_adj"] = float(q)
    modes = [verdict(names[k], [t for t in tests if t["column"] == k], alpha, strong, weak) for k in range(K)]
    # artefact covariates that some mode follows: the combination of all the modes that follows each most (a motion and
    # an artefact of similar size come out mixed over two modes; this direction is the artefact's)
    combos = []
    for (key, part), (label, (Bm, E0, T)) in mats.items():
        hit = [t for t in tests if t["key"] == key and t["part"] == part and np.isfinite(t["p_adj"])
               and t["p_adj"] < alpha and t["eps2"] >= weak and t["role"] == "artefact"]
        if hit:
            share, w = combined(Bm, E0, T)
            combos.append(dict(key=key, label=label, eps2=round(share, 4), weights=[round(float(x), 3) for x in w],
                               best_single=round(max(t["eps2"] for t in hit), 4)))
    combos.sort(key=lambda c: -c["eps2"])
    return dict(version=VERSION, n=int(n), tests=tests, modes=modes, combined=combos, alpha=alpha, strong=strong, weak=weak,
                n_perm=n_perm, method="normal scores; eps2 = (SSB - chance) / SST; particle level: ANOVA F, micrograph "
                                      "level: groups permuted among micrographs; Holm over every test")


def _r_text(t: dict) -> str:
    r = t.get("r")
    return f"r = {r:+.2f}, " if r is not None and np.isfinite(r) else ""


def verdict(name: str, tests: list, alpha: float = ALPHA, strong: float = STRONG, weak: float = WEAK) -> dict:
    """One mode's (or cluster's) verdict from its tests: level "artefact" | "check" | "note" | "clear"; `verdict` the
    sentence, `short` a few words for the side panel."""
    sig = sorted([t for t in tests if np.isfinite(t.get("p_adj", np.nan)) and t["p_adj"] < alpha
                  and np.isfinite(t["eps2"]) and t["eps2"] >= weak], key=lambda t: -t["eps2"])
    largest = max((t for t in tests if np.isfinite(t["eps2"])), key=lambda t: t["eps2"], default=None)
    top = [dict(key=t["key"], label=t["label"], eps2=round(t["eps2"], 4), p_adj=float(f"{t['p_adj']:.3g}"),
                **({"r": round(t["r"], 3)} if t.get("r") is not None and np.isfinite(t["r"]) else {}), role=t["role"])
           for t in sig[:4]]
    if not sig:
        txt = "no association found"
        if largest is not None:
            txt += f" (largest: {largest['label']}, {max(largest['eps2'], 0) * 100:.1f} % of its variance)"
        return dict(name=name, level="clear", verdict=txt, short="no association found", top=top,
                    largest=None if largest is None else dict(
            key=largest["key"], label=largest["label"], eps2=round(largest["eps2"], 4),
            p_adj=float(f"{largest.get('p_adj', float('nan')):.3g}")))
    art = [t for t in sig if t["role"] == "artefact"]
    split = [t for t in sig if t["role"] == "split"]
    head = art[0] if art else split[0] if split else sig[0]
    if head["key"] in ("micrograph", "tilt_series"):    # name a per-micrograph value that explains most of it instead
        alt = [t for t in art if t["key"] != head["key"] and t["eps2"] >= 0.6 * head["eps2"]]
        if alt:
            head = alt[0]
    share = f"{head['eps2'] * 100:.0f} % of its variance"
    pc = f"{head['eps2'] * 100:.0f} %"
    short = {"artefact": f"tracks {head['label']} ({pc})", "check": f"partly tracks {head['label']} ({pc})",
             "split": f"the half sets differ ({pc})", "note": f"no artefact link (follows {head['label']}, {pc})"}
    if head["role"] == "artefact" and head["eps2"] >= strong:
        level, txt = "artefact", (f"tracks {head['label']}: {_r_text(head)}{share} - "
                                  + ("likely an artefact" if head["eps2"] >= MOSTLY else "part of it is likely an artefact"))
    elif head["role"] == "artefact":
        level, txt = "check", f"partly tracks {head['label']}: {_r_text(head)}{share} - check"
    elif head["role"] == "split":
        level, txt = "check", f"differs between the half sets: {share} - check the split"
    else:                                            # 2D class, contrast scale, pose confidence: a real state moves
        level, txt = "note", f"no artefact link; follows {head['label']} ({share}): {ADVICE.get(head['key'], '')}"
    others = [t for t in sig if t is not head][:2]
    if others:
        txt += "; also " + ", ".join(f"{t['label']} ({t['eps2'] * 100:.0f} %)" for t in others)
    sh = short["split" if head["role"] == "split" else level]
    return dict(name=name, level=level, verdict=txt, short=sh, top=top, advice=ADVICE.get(head["key"], ""),
                strongest=dict(key=head["key"], label=head["label"], eps2=round(head["eps2"], 4),
                               p_adj=float(f"{head['p_adj']:.3g}"),
                               **({"r": round(head["r"], 3)} if head.get("r") is not None and np.isfinite(head["r"]) else {})))


# ------------------------------------------------------------------------------------------------- a job's covariates
def _by_uid(uid_from: np.ndarray, vals: np.ndarray, uid_to: np.ndarray, fill=np.nan) -> np.ndarray:
    """vals (rows of uid_from) placed at the rows of uid_to (first row of a uid; fill where none)."""
    uid_from = np.asarray(uid_from, np.int64)
    vals = np.asarray(vals)
    out = np.full((len(uid_to),) + vals.shape[1:], fill, np.float64)
    if not len(uid_from):
        return out
    u, first = np.unique(uid_from, return_index=True)
    pos = np.searchsorted(u, uid_to).clip(0, len(u) - 1)
    ok = u[pos] == uid_to
    out[ok] = vals[first[pos[ok]]]
    return out


def _by_row(uid_from, copy_from, vals, uid_to, copy_to, fill=np.nan) -> np.ndarray:
    """vals placed at the rows of (uid_to, copy_to) by (uid, copy) when both sides have symmetry copies (a pose, a scale
    or a coordinate of one copy - each copy has its own view), else by uid (_by_uid)."""
    if copy_from is None or copy_to is None:
        return _by_uid(uid_from, vals, uid_to, fill)
    key = lambda u, c: np.rec.fromarrays([np.asarray(u, np.int64), np.asarray(c, np.int64)], names="u,c")  # noqa: E731
    kf, kt = key(uid_from, copy_from), key(uid_to, copy_to)
    vals = np.asarray(vals)
    out = np.full((len(kt),) + vals.shape[1:], fill, np.float64)
    if not len(kf):
        return out
    u, first = np.unique(kf, return_index=True)
    pos = np.searchsorted(u, kt).clip(0, len(u) - 1)
    ok = u[pos] == kt
    out[ok] = vals[first[pos[ok]]]
    return out


def _particle_values(project, job, prov, pts, uid, n, put, skipped, copy=None) -> np.ndarray:
    """gather's covariates of single particles: their own values (defocus, ice, micrograph, order, groups) and their
    poses' (view, tilt, fit, half; by (uid, copy) for symmetry-expanded rows: copy = each point's copy number);
    returns each particle's micrograph index (-1 none)."""
    from .filtersel import Values
    # the particles' own values (filtersel.Values of the Modes3D job: its extraction's, its micrographs', its own)
    mic = np.full(n, -1, np.int64)
    movie = np.full(n, np.nan)
    try:
        V = Values(project, prov.values_source(project, job))
        vu = np.asarray(V.uids, np.int64)
        rows = np.repeat(np.asarray(V.movies, np.int64), V.counts)
        if V._rows is not None:
            rows = rows[V._rows]
        movie = _by_uid(vu, rows.astype(np.float64), uid)
        for col, key, label in (("defocus", "defocus", "defocus"), ("astigmatism", "astigmatism", "astigmatism"),
                                ("ice_ring", "ice_ring", "the water ring (ice)"), ("ctf_fit_res", "ctf_fit_res",
                                                                                   "the CTF fit resolution"),
                                ("score", "score", "the pick score"), ("motion_path_a", "motion", "the drift")):
            if V.has(col):
                put(key, label, "continuous", _by_uid(vu, np.asarray(V[col], np.float64), uid))
            else:
                skipped.append(f"{label}: not in this project")
        if V.has("exposure_e_a2"):                   # relative ice thickness from each micrograph's exposure
            from .preprocess import ICE_MFP_A, relative_thickness
            ex = V.ex
            mfp = ICE_MFP_A
            try:
                mfp = project.job(ex.params["micrographs"]).params.get("ice_mfp_a", ICE_MFP_A)
            except (KeyError, ValueError, TypeError):
                pass
            e = np.asarray(V["exposure_e_a2"], np.float64)
            put("ice_a", "ice thickness", "continuous", _by_uid(vu, relative_thickness(e, mfp), uid))
        else:
            skipped.append("ice thickness: no exposures")
        if V.has("optics_group"):
            put("optics_group", "the optics group", "category", _by_uid(vu, np.asarray(V["optics_group"], np.float64), uid))
    except (ValueError, KeyError, OSError) as e:
        skipped.append("micrograph values: none for these particles" if isinstance(e, KeyError) else f"micrograph values: {e}")
    if np.isfinite(movie).any():
        ok = np.isfinite(movie)
        _, mic[ok] = np.unique(movie[ok].astype(np.int64), return_inverse=True)
        if len(np.unique(mic[ok])) >= 2:
            put("micrograph", "the micrograph", "category", np.where(ok, mic, np.nan).astype(np.float64), level="particle")
            order = np.full(n, np.nan)
            order[ok] = movie[ok]                    # movie ids are in import (collection) order
            put("order", "the collection order", "continuous", order)
        try:
            from .beamtilt import movie_groups
            um = np.unique(movie[ok].astype(np.int64))
            g = movie_groups(project, um)
            if g is not None and len(g["names"]) > 1:
                gi = dict(zip(um.tolist(), g["group"].tolist()))
                put("beam_tilt_group", "the beam-tilt group", "category",
                    np.array([gi.get(int(m), np.nan) if np.isfinite(m) else np.nan for m in movie]))
            else:
                skipped.append("beam-tilt group: one group or none")
        except (ValueError, KeyError, OSError, TypeError) as e:
            skipped.append(f"beam-tilt group: {e}")
    else:
        skipped.append("micrograph: particles without micrographs")
    # the poses: viewing direction, tilt, pose confidence, half set
    q = prov.poses_job(project, job)
    if q is not None:
        try:
            tq = project.table(q, "particles").read()
            qu = np.asarray(tq["uid"], np.int64)
            qc = np.asarray(tq["copy"], np.int64) if "copy" in tq else None
            if "rot" in tq and "tilt" in tq:
                d = _by_row(qu, qc, np.stack([np.asarray(tq["rot"], np.float64), np.asarray(tq["tilt"], np.float64)], 1),
                            uid, copy)
                from .symalign import applied_sym
                sym = applied_sym(project, q)
                put("view", "the viewing direction", "direction", d, sym=sym)
                put("tilt", "the tilt angle", "continuous", d[:, 1])
            for col, label in (("fit", "pose confidence (fit)"), ("maxprob", "pose confidence (probability)")):
                if col in tq:
                    put("fit", label, "continuous", _by_row(qu, qc, np.asarray(tq[col], np.float64), uid, copy))
                    break
            else:
                skipped.append("pose confidence: not in the poses")
            if "half" in tq and "half" not in pts:
                put("half", "the half set", "category", _by_row(qu, qc, np.asarray(tq["half"], np.float64), uid, copy))
        except (KeyError, OSError, ValueError) as e:
            skipped.append(f"poses: {e}")
    else:
        skipped.append("viewing direction: no poses job")
    return mic


def gather(project, job, log=print) -> dict:
    """The coordinates (Z, names), the covariates and the micrograph per particle of a Modes3D / ModeMaps job, in
    the order of latent.points; `skipped`: the covariates this project has no values for, and why."""
    from . import latent as lt
    job = project.job(job)
    prov = lt.provider_of(job)
    if not hasattr(prov, "modes_job"):
        raise ValueError(f"{job.name} ({job.type}): the artefact check reads Modes3D / ModeMaps coordinates")
    v = prov.modes_job(project, job)
    pts = lt.points(project, job)
    uid = np.asarray(pts["uid"], np.int64)
    copy = prov.copies(project, job) if hasattr(prov, "copies") else None     # symmetry copies: rows (uid, copy)
    if copy is not None and len(copy) != len(uid):
        copy = None
    n = len(uid)
    K = sum(1 for k in pts if re.fullmatch(r"mode_\d+", k))       # (not mode_k_sd / mode_k_half, which Modes3D also writes)
    Z = np.stack([np.asarray(pts[f"mode_{k}"], np.float64) for k in range(1, K + 1)], 1) if K else np.zeros((n, 0))
    covs, skipped = {}, []

    def put(key, label, kind, values, **kw):
        a = np.asarray(values, np.float64)
        fin = np.isfinite(a).all(1) if a.ndim == 2 else np.isfinite(a)
        if fin.sum() < max(10, 0.05 * n):
            skipped.append(f"{label}: no values")
            return
        uniq = np.unique(a[fin] if a.ndim == 1 else a[fin][:, 0])
        if len(uniq) < 2:
            skipped.append(f"{label}: one value only")
            return
        covs[key] = dict(values=a, kind=kind, label=label, **kw)

    from .tomo_modes import is_tomo
    if is_tomo(project, v):                         # subtomograms: the tilt series in place of the micrograph, depth,
        from .tomo_modes import covariates          # tilt images, the missing wedge's orientation (tomo_modes)
        mic = covariates(project, v, uid, put, skipped)
    else:
        mic = _particle_values(project, job, prov, pts, uid, n, put, skipped, copy=copy)
    if "half" in pts and "half" not in covs:
        put("half", "the half set", "category", np.asarray(pts["half"], np.float64))
    if "scale" not in pts and v.id != job.id:       # a ModeMaps table: the Modes3D job's fitted scales
        pv = lt.points(project, v)
        if "scale" in pv:
            pts = dict(pts, scale=_by_row(pv["uid"], lt.provider_of(v).copies(project, v), np.asarray(pv["scale"], np.float64),
                                          uid, copy))
    if "scale" in pts:
        put("scale", "the contrast scale", "continuous", np.asarray(pts["scale"], np.float64))
    else:
        skipped.append("contrast scale: not fitted")
    # the nearest Class2D the particles descend from
    try:
        c2 = project.ancestor(prov.particles_job(project, job), "Class2D")
        if c2 is not None:
            t2 = project.table(c2, "particles").read(["uid", "cls"])
            put("class2d", f"the 2D class ({c2.name})", "category", _by_uid(np.asarray(t2["uid"]), np.asarray(t2["cls"], np.float64), uid))
        else:
            skipped.append("2D class: no Class2D in the particles' history")
    except (KeyError, OSError, ValueError) as e:
        skipped.append(f"2D class: {e}")
    names = [f"mode {k}" for k in range(1, K + 1)]
    out = dict(uid=uid, Z=Z, names=names, covariates=covs, mic=mic if (mic >= 0).any() else None, skipped=skipped,
               modes_job=v.name)
    if "cls" in pts and project.summary_of(job).get("kind") in ("clusters", "bins"):
        out["cls"] = np.asarray(pts["cls"], np.float64)
    return out


def compact(res: dict, skipped=None) -> dict:
    """The summary's part of a check: per mode (cluster) its level, verdict and strongest association."""
    rows = []
    for m in res["modes"]:
        r = dict(name=m["name"], level=m["level"], verdict=m["verdict"], short=m.get("short", m["verdict"]))
        if m.get("strongest"):
            r["strongest"] = m["strongest"]
        elif m.get("largest"):
            r["largest"] = m["largest"]
        rows.append(r)
    comb = [c for c in res.get("combined") or [] if c["eps2"] >= res["strong"] and c["eps2"] >= c["best_single"] + 0.1][:3]   # a real mix, not a rounding
    return dict(version=VERSION, rows=rows, tests=len(res["tests"]), alpha=res["alpha"], strong=res["strong"],
                **({"combined": comb} if comb else {}),
                weak=res["weak"], flagged=sum(r["level"] in ("artefact", "check") for r in rows),
                **({"skipped": list(skipped)} if skipped else {}))


def run(project, job, out=None, log=print, n_perm: int = N_PERM, seed: int = 0) -> dict:
    """gather + check for a job; the full result written to out("artefact_check.json") (out: job.out, or a path
    function of a cache folder). Returns the summary's `artefact_check` (modes, and for clusters / bins `clusters`)."""
    t0 = time.perf_counter()
    job = project.job(job)
    g = gather(project, job, log=log)
    if not g["covariates"]:
        return dict(version=VERSION, rows=[], tests=0, flagged=0, skipped=g["skipped"], note="no particle values to test")
    res = check(g["Z"], g["covariates"], g["mic"], g["names"], n_perm=n_perm, seed=seed)
    summ = compact(res, g["skipped"])
    full = dict(job=job.name, modes=res, covariates={k: dict(label=c["label"], kind=c["kind"]) for k, c in g["covariates"].items()},
                skipped=g["skipped"])
    if "cls" in g:                                   # clusters / bins: membership of each against the covariates
        cl = g["cls"]
        ks = sorted(int(x) for x in np.unique(cl[np.isfinite(cl)]))
        if len(ks) >= 2:
            M = np.stack([(cl == k).astype(np.float64) for k in ks], 1)
            rc = check(M, g["covariates"], g["mic"], [f"{'cluster' if project.summary_of(job).get('kind') == 'clusters' else 'bin'} {k}" for k in ks],
                       n_perm=n_perm, seed=seed, raw=True)
            summ["clusters"] = compact(rc)["rows"]
            summ["flagged"] += sum(r["level"] in ("artefact", "check") for r in summ["clusters"])
            full["clusters"] = rc
    summ["seconds"] = round(time.perf_counter() - t0, 1)
    if out is not None:
        _write_json(out("artefact_check.json"), _jsonable(full))
        summ["file"] = "artefact_check.json"
    for r in summ["rows"] + summ.get("clusters", []):
        log(f"[modes] artefact check, {r['name']}: {r['verdict']}")
    return summ


def attach(project, job, summ: dict, log=print):
    """At the end of a Modes3D / ModeMaps run: summ["artefact_check"]. A failure is logged and never fails the job
    (the check only reads tables)."""
    try:
        if job.type == "ModeMaps":                   # the latent providers read the kind (clusters / bins) from it
            project.write_summary(job, summ)
        summ["artefact_check"] = _jsonable(run(project, job, out=job.out, log=log))
    except Exception as e:                           # noqa: BLE001 - an extra report, not the job's result
        log(f"[modes] artefact check skipped: {type(e).__name__}: {e}")


def _write_json(path: str, obj) -> None:
    """Write a JSON file whole or not at all: a staging name of this process and thread, then a rename (two requests
    for one job shared one .tmp name: one renamed it away under the other, and a reader could see half a file)."""
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        pathmap.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


_LOCKS: dict = {}
_LOCKS_LOCK = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_LOCK:
        return _LOCKS.setdefault(key, threading.Lock())


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ------------------------------------------------------------------------------------------------- on request
def _cache_dir(project, job) -> str:
    return os.path.join(project.root, "data", f"{project.job(job).id:03d}", "modecheck")


def full_result(project, job) -> dict | None:
    """The full table of a job's check: its own artefact_check.json, else the cached one; None when there is none."""
    j = project.job(job)
    for p in (j.find("artefact_check.json"), os.path.join(_cache_dir(project, j), "artefact_check.json")):
        if p and os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError):
                continue
    return None


def _key(project, j) -> str:
    from .latent import _table_sig, provider_of
    prov = provider_of(j)
    v = prov.modes_job(project, j) if hasattr(prov, "modes_job") else j
    return f"{VERSION}|{_table_sig(project, j)}|{_table_sig(project, v) if v.id != j.id else ''}"


def peek(project, job) -> dict | None:
    """The check if one exists (the job's summary, else a current cache), never computed: for pages that only show it."""
    j = project.job(job)
    s = project.summary_of(j) or {}
    if isinstance(s.get("artefact_check"), dict) and s["artefact_check"].get("version") == VERSION:
        return dict(s["artefact_check"], source="job")
    try:
        with open(os.path.join(_cache_dir(project, j), "summary.json"), encoding="utf-8") as f:
            got = json.load(f)
        if got.get("key") == _key(project, j):
            return dict(got["summary"], source="request")
    except (OSError, ValueError, KeyError):
        pass
    return None


def cached(project, job, log=lambda *a: None, gate=None) -> dict:
    """The check of a finished job: its summary's (made by the job), else computed now and kept in data/NNN/modecheck/
    (with the full table), keyed by the job's particle table and this module's VERSION. gate(): called before it is
    computed (a request's right to write: webapp.guard_write_branch)."""
    j = project.job(job)
    got = peek(project, j)
    if got is not None:
        return got
    if gate is not None:
        gate()
    d = _cache_dir(project, j)
    with _lock_for(d):                  # one computation per job at a time; a request that waited reads its result
        got = peek(project, j)
        if got is not None:
            return got
        key = _key(project, j)          # (the table the check is computed from: taken before it)
        os.makedirs(d, exist_ok=True)
        summ = run(project, j, out=lambda name: os.path.join(d, name), log=log)
        _write_json(os.path.join(d, "summary.json"), _jsonable(dict(key=key, summary=summ)))
    return dict(_jsonable(summ), source="request")


def table(full: dict | None, part: str = "modes") -> list:
    """The page's table from a full result: per mode (cluster) every test, largest share first - label, share,
    Holm p, Spearman r with its interval, the test's level (particle / micrograph) and the covariate's role."""
    if not full or part not in full:
        return []
    res = full[part]
    out = []
    for k, m in enumerate(res["modes"]):
        ts = sorted((t for t in res["tests"] if t["column"] == k and t.get("eps2") is not None),
                    key=lambda t: -(t["eps2"] if t["eps2"] is not None else -1))
        out.append(dict(name=m["name"], level=m["level"], verdict=m["verdict"],
                        tests=[{x: t.get(x) for x in ("key", "label", "eps2", "p_adj", "r", "r_lo", "r_hi", "level",
                                                      "role", "groups", "micrographs")} for t in ts]))
    return out


def mark(s: dict) -> str:
    """The job list's flag: ' · ⚑ mode 2 tracks defocus' (the first flagged mode), '' when nothing is flagged."""
    a = s.get("artefact_check") if isinstance(s, dict) else None
    if not isinstance(a, dict):
        return ""
    for r in list(a.get("rows") or []) + list(a.get("clusters") or []):
        if r.get("level") in ("artefact", "check") and r.get("strongest"):
            word = "tracks" if r["level"] == "artefact" else "partly tracks"
            return f" · ⚑ {r['name']} {word} {r['strongest']['label']}"
    return ""
