# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Automatic choice of good 2D classes (a Select job with mode "auto"): each class scores by its resolution (1 / res,
from the classification) plus the contrast of its average inside the particle against the ring outside it
(log variance ratio), each as a robust z-score among the classes holding >= max(20, 0.2 %) of the particles (>= 20
for a Class2D run with preserve_rare: a rare view's class is small by design); the
classes above Otsu's split of those scores (weighted by particles) are kept - when the split separates two groups
that differ in absolute terms (`separation`: the low group's resolution worse by x exp(0.15) counts 1, its contrast
lower by 0.5 counts 1; >= 4 in all, less when the upper group holds a minority of the particles: `split_needed`),
else every eligible class is kept. Classes below the split that lie nearer the kept group in (resolution, contrast)
join it (`join_below`).

Overpicking (docs/picking-benchmark.md "Autoselect's split"): with the blob picker keeping 3 - 8 x the
expected particles, junk holds most particles and the split failed two ways. EMPIAR-10081 / 10345 kept 48 - 50 of
50 classes (junk only 2.6 - 3.8 apart from the views: worse resolution, same contrast, below 4), and beta-gal at
6 - 8 x kept 3 - 4 of 15 - 19 classes (Otsu put a few outstanding classes alone above it; good views at the junk's
resolution but the top classes' contrast below it). The minority rule (upper share u: SEP_MIN x (0.4 + 0.6 u), >= 3
classes above) and the join, on the picking benchmark's 30 Class2D runs (6 sets x 5 blob thresholds; F1 of the kept
particles vs the oracle's = classes >= 50 % truth; tuned on 10017, our tuning set and 10081, held out
beta-gal, our hold-out set and 10345):
    round 1 (picks)       tune 0.792 -> 0.889   held out 0.755 -> 0.937 (worst run 0.48 -> 0.76)
    round 2 (oracle set)  tune 0.990 -> 0.989   held out 0.997 -> 0.996 (clean rounds: unchanged)
    round 2 (auto set)    tune 0.799 -> 0.894   held out 0.819 -> 0.959
Refine3D on the automatic route (round-1 auto -> Class2D -> round-2 auto), map-model FSC mean in the band: beta-gal
6 x 0.782 -> 0.830 (oracle 0.851), 8 x 0.669 -> 0.817 (oracle 0.844); EMPIAR-10081 3 x 0.490 -> 0.560, 4 x
0.433 -> 0.636, 6 x 0.368 -> 0.636 (oracle 0.665 / 0.658; its ratio rule 0.545, unchanged). Of 17 Select
jobs with classes chosen by hand, mean F1 0.924 -> 0.930, worst 0.735 both; the INX-6 and beta-gal
Selects below were not on disk to re-check.

Otsu always cuts: a robust z-score is relative to the spread among the classes, so on an already-clean round it
stretched small differences into a split (a fresh beta-gal run kept 3,978 of 5,802 particles of a clean round and
left out good 16-17 A views). Simulated clean rounds - the classes the user kept alone - kept (particles):
    set (as below)              before           after (separation)
    INX-6 K80                   0.777 (18 / 25)  1.000 (2.27)
    beta-gal K50                0.899 (17 / 19)  1.000 (2.65)
    beta-gal K30                0.684 (9 / 15)   1.000 (3.20)
    beta-gal K20                0.742 (7 / 12)   0.742 (5.75: the user kept low-contrast classes the full run's
                                                 split leaves out too, P 0.92 R 0.74 there)
    INX-6, three older runs     0.874 / 0.915 / 0.916   1.000 / 1.000 / 1.000 (1.51 / 3.02 / 1.34)
The full runs below split at separation 4.71 - 8.99 and keep exactly the classes they kept before (P / R unchanged);
an INX-6 Class2D (101k particles re-extracted from a selected set, no Select by the user) still splits (4.97: its
lower group has contrast 4.8-5.3 against 5.6-6.7) and keeps 86 %. The 1 / resolution scale is floored at 5 % of
its median: with most classes at Nyquist its MAD was 0 and any class a shell below it scored -1e9.

Measured against curated particle sets (F1 of the kept particles; "best" = the best any choice of the run's classes
reaches, adding classes by their share of curated particles):
    one of our cryo sets (vs its curated set; 20 runs)       0.498, best 0.519 (P 0.35, R 0.86)
    another set (cryo, vs its curated set; 3 runs, held out)  0.405, best 0.444 (P 0.41, R 0.41)
    a negative-stain set (vs its curated set; 20 runs) 0.177, best 0.449 - no better than keeping particles at random
The earlier proposal (deep2d.split_two_clusters on confidence / resolution) scored 0.428 / 0.376 / 0.211 and kept
too many classes (precision 0.29 / 0.36 / 0.12). Resolution alone (Otsu or 2-means) 0.427 / 0.376; contrast alone
kept nearly every class. So: usable on cryo-EM data, not on negative stain - the user decides per Select job.

Against the user's own Select jobs (particles kept; P = precision, R = recall of the user's kept particles):
    INX-6 Class2D (230k, K80) vs its Select (25 kept)          P 0.983  R 0.980
    beta-gal Class2D (8.7k, K50) vs its Select (19 kept)       P 1.000  R 0.954
    beta-gal Class2D (K30, older project) vs its Select        P 1.000  R 0.963
    beta-gal Class2D (K20) vs its Select                       P 0.920  R 0.742
    INX-6 (older project), three Class2D runs vs their Selects ("single hemichannels only")
                                                               P 0.76 / 0.58 / 0.87  R 0.87 / 0.92 / 1.00
The INX-6 "speckled grey" and honeycomb classes (bright textured disc, conf 0.90-0.93, 10-12 A) fall below the
split by their low contrast (2.8-3.5 vs 4.0-4.9 for kept views). Tried as further z-scored terms and kept out:
mean confidence (mean F1 over the 7 sets 0.887 -> 0.874), compactness / off-centre mass (0.85 / 0.79: neighbouring
particles and nanodisc side views look like junk), the radial power spectrum's peak (band-edge texture of noise
attractors; 0.874-0.876), Fourier anisotropy (0.84: side views of channels are line-like).

Straight edges and lines (carbon edges, stripes, ice steps): the outer part of the class disc (0.5-0.95 of the mask
radius, 25 A low-pass) explained by a function of one straight coordinate (the mean along lines, best of 36
directions). A class with >= 80 % of that variance explained and a profile amplitude of at least half the core's
standard deviation is left out whatever its score (reason "edge"). User-chosen classes on 8 sets (the 7 above and
a 2D job of ours, 816k particles, 14 good of K50) reach at most 0.64; flagged: that job's line class 40 (0.90, confidence 0.99), beta-gal
K50 class 16 (gradient, 0.88), INX-6 classes 43 and 80 of two runs (0.80, 0.81) - all user-rejected and all already
below the split, so P / R stay the same (that job: P 0.927 R 1.000). A guard for line classes that score well otherwise.
Assumes one particle per class: a membrane crossing the whole mask would be flagged. Classes of filament segments (a
filament picking job upstream) are bands through the centre: there only a line whose profile across it is mostly odd
about the centre (a step, an off-centre line) is an edge.
"""
from __future__ import annotations

import builtins
import numpy as np

from .jobrules import PICK2D_JOB_TYPES
from .maputil import read_mrc
from .project import Project, class_table


def _robust_z(a: np.ndarray, ok: np.ndarray, floor: float = 0.0) -> np.ndarray:
    med = np.median(a[ok])
    mad = max(1.4826 * np.median(np.abs(a[ok] - med)), floor)
    return (a - med) / (mad + 1e-9)


# The split is made only when its two groups differ in absolute terms: the low group's (particle-weighted) mean
# resolution worse by a factor exp(SEP_RES) counts 1, its contrast lower by SEP_CONTRAST counts 1; below SEP_MIN in
# all, every eligible class is kept (an already-clean classification has no junk group to split off)
SEP_RES, SEP_CONTRAST, SEP_MIN = 0.15, 0.5, 4.0
RES_MAD_FLOOR = 0.05            # the 1 / resolution scale is at least 5 % of its median (resolutions at Nyquist)
# A split whose upper group is a minority of the particles (share u) needs less: SEP_MIN x (SEP_MINOR + (1 -
# SEP_MINOR) u), with >= MINOR_CLASSES classes above it. A clean round's weak classes are a tail below Otsu's split
# (upper share 0.88 - 0.96 on the clean second rounds of the picking benchmark); overpicked rounds have most particles
# in junk (upper share 0.13 - 0.45) and junk that differs by only 2.6 - 3.8 (EMPIAR-10081: higher resolution, the same
# contrast), so a rule of SEP_MIN alone kept all 50 classes. Tuned on 10017, our tuning set and 10081:
# SEP_MINOR 0.2 - 0.45 and MINOR_CLASSES 3 - 6 measure the same there.
SEP_MINOR, MINOR_CLASSES = 0.4, 3
# After the split, classes below it may join the kept group (never the reverse), up to JOIN_ITERS passes: a class joins
# when it lies nearer the kept group than the rest in (log resolution / SEP_RES, contrast / SEP_CONTRAST) by more than
# JOIN_MARGIN - a linear discriminant (pooled within-group variances, the groups' particle shares as priors), or, while
# the kept group has <= HANDFUL classes (too few to estimate its spread), plain distances in those units with equal
# weights. Otsu on the score puts a few outstanding classes alone above the split (beta-gal at 1.7 - 2.2 x the truth:
# 3 - 4 of 15 - 19 classes kept, other good views one resolution shell lower with the same contrast left out).
JOIN_MARGIN, JOIN_ITERS, HANDFUL = 0.5, 3, 5


def _log_res(res: np.ndarray) -> np.ndarray:
    r = np.where(np.isfinite(res) & (res > 0), res, np.nan)
    return np.log(np.where(np.isfinite(r), r, np.nanmax(r) if np.isfinite(r).any() else 1.0))


def separation(res: np.ndarray, contrast: np.ndarray, n: np.ndarray, hi: np.ndarray) -> float:
    """How far apart the classes above (hi) and below a split are: log resolution gap / SEP_RES + contrast gap /
    SEP_CONTRAST, from particle-weighted means (a class without a resolution counts at the worst one)."""
    if hi.all() or not hi.any():
        return 0.0
    lr = _log_res(res)
    w = np.maximum(np.asarray(n, float), 1e-9)

    def m(a, s):
        return np.average(a[s], weights=w[s])
    return float((m(lr, ~hi) - m(lr, hi)) / SEP_RES + (m(contrast, hi) - m(contrast, ~hi)) / SEP_CONTRAST)


def split_needed(upper_share: float, n_upper: int) -> float:
    """The separation a split must reach: SEP_MIN, less when its upper group holds a minority of the particles."""
    if n_upper < MINOR_CLASSES:
        return SEP_MIN
    return SEP_MIN * min(1.0, SEP_MINOR + (1.0 - SEP_MINOR) * upper_share)


def join_below(score: np.ndarray, res: np.ndarray, contrast: np.ndarray, n: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """hi plus the classes below the split that lie nearer the kept group (see JOIN_MARGIN); stops when the kept group's
    mean score would fall below the rest's."""
    w = np.maximum(np.asarray(n, float), 1e-9)
    F = np.stack([_log_res(res) / SEP_RES, np.asarray(contrast, float) / SEP_CONTRAST], 1)
    hi = hi.copy()
    for _ in range(JOIN_ITERS):
        if hi.all() or not hi.any():
            break
        ch = np.average(F[hi], axis=0, weights=w[hi])
        cl = np.average(F[~hi], axis=0, weights=w[~hi])
        if hi.sum() <= HANDFUL:
            dh, dl = np.abs(F - ch).sum(1), np.abs(F - cl).sum(1)
        else:
            u = w[hi].sum() / w.sum()
            v = (np.average((F[hi] - ch) ** 2, axis=0, weights=w[hi]) * w[hi].sum()
                 + np.average((F[~hi] - cl) ** 2, axis=0, weights=w[~hi]) * w[~hi].sum()) / w.sum() + 1e-6
            dh = (((F - ch) ** 2) / v).sum(1) - 2 * np.log(u)
            dl = (((F - cl) ** 2) / v).sum(1) - 2 * np.log(1 - u)
        new = hi | (dh + JOIN_MARGIN < dl)
        if (new == hi).all() or new.all() or \
                np.average(score[new], weights=w[new]) < np.average(score[~new], weights=w[~new]):
            break
        hi = new
    return hi


def split_classes(score: np.ndarray, res: np.ndarray, contrast: np.ndarray, n: np.ndarray) -> tuple:
    """(keep, separation, split) for the eligible classes: Otsu's split of the score (weighted by particles), made when
    its groups are far enough apart (split_needed), then widened by join_below; no split = every class kept."""
    n = np.asarray(n, float)
    hi = _otsu(score, n)
    sep = separation(res, contrast, n, hi)
    split = sep >= split_needed(n[hi].sum() / n.sum(), int(hi.sum()))
    if not split:
        return np.ones(len(score), bool), sep, False
    return join_below(score, res, contrast, n, hi), sep, True


def split_margins(score: np.ndarray, res: np.ndarray, contrast: np.ndarray, n: np.ndarray) -> dict:
    """The numbers split_classes decided on, for the record (no decision of its own): the separation reached and the one
    needed, the Otsu cut of the score and the class score nearest it on either side (indices into these arrays)."""
    n = np.asarray(n, float)
    score = np.asarray(score, float)
    hi = _otsu(score, n)
    sep = separation(res, contrast, n, hi)
    out = dict(separation=round(float(sep), 3),
               separation_needed=round(float(split_needed(n[hi].sum() / n.sum(), int(hi.sum()))), 3))
    if hi.any() and (~hi).any():
        lo_i = int(np.flatnonzero(~hi)[np.argmax(score[~hi])])
        hi_i = int(np.flatnonzero(hi)[np.argmin(score[hi])])
        out.update(score_cut=round(float((score[lo_i] + score[hi_i]) / 2), 3), above=hi_i, below=lo_i,
                   score_gap=round(float(score[hi_i] - score[lo_i]), 3))
    return out


def resolution_rule_margins(rows, max_res_a: float, min_share: float) -> dict:
    """The classes nearest the resolution rule's two limits (Live select rule resolution: res_a <= max_res_a and a share
    >= min_share), for the record: class number, its value and its distance to the limit (positive = inside).
    rows: the Class2D table (cls 1-based, res_a or resolution_a, particles)."""
    tot = sum(int(r.get("particles") or 0) for r in rows) or 1
    out = {}
    res_d, share_d = [], []
    for r in rows:
        v = r.get("res_a") or r.get("resolution_a")
        if v is not None and np.isfinite(float(v)):
            res_d.append((abs(max_res_a - float(v)), int(r["cls"]), float(v), max_res_a - float(v)))
        sh = int(r.get("particles") or 0) / tot
        share_d.append((abs(sh - min_share), int(r["cls"]), sh, sh - min_share))
    if res_d:
        _, k, v, d = min(res_d)
        out["nearest_resolution"] = dict(cls=k, res_a=round(v, 2), margin_a=round(d, 2))
    if share_d:
        _, k, v, d = min(share_d)
        out["nearest_share"] = dict(cls=k, share=round(v, 4), margin=round(d, 4))
    return out


def _otsu(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """v above the split that maximises the between-class variance (weights w)."""
    o = np.argsort(v)
    vs, ws = v[o], w[o]
    best, th = -1.0, vs[0]
    for i in range(1, len(vs)):
        w0, w1 = ws[:i].sum(), ws[i:].sum()
        if w0 <= 0 or w1 <= 0:
            continue
        b = w0 * w1 * (np.average(vs[:i], weights=ws[:i]) - np.average(vs[i:], weights=ws[i:])) ** 2
        if b > best:
            best, th = b, (vs[i - 1] + vs[i]) / 2
    return v > th


def _lowpass(im: np.ndarray, apix: float, res_a: float) -> np.ndarray:
    b = im.shape[-1]
    f = np.fft.fftfreq(b)
    k = np.hypot(f[:, None], f[None, :]) / apix
    return np.real(np.fft.ifft2(np.fft.fft2(im) * np.exp(-0.5 * (k * res_a) ** 2)))


def edge_step(images: np.ndarray, apix: float, diameter_a: float, n_angles: int = 36,
              odd: bool = False) -> tuple[np.ndarray, ...]:
    """Per class: (share of the outer annulus' variance (0.5-0.95 of the mask radius) explained by a function of one
    straight coordinate - the mean along lines of the best direction -, the amplitude of that profile / standard
    deviation of the core (< 0.5 of the radius)), on the class low-passed to 25 A. A carbon edge, a stripe or an ice
    step runs straight across the whole disc; particles, their neighbours and membrane belts do not. odd: also the
    share of that profile's variance in its odd part about the class centre (a step or an off-centre line: high; a
    band through the centre - a filament segment centred on its axis - low)."""
    K, b = images.shape[0], images.shape[-1]
    y, x = np.mgrid[:b, :b] - b // 2
    r = np.hypot(x, y) * apix
    R = diameter_a / 2
    core, ann = r < 0.5 * R, (r >= 0.5 * R) & (r < 0.95 * R)
    r2, h, od = np.zeros(K), np.zeros(K), np.zeros(K)
    if ann.sum() < 20:
        return (r2, h, od) if odd else (r2, h)
    bins = []
    for t in np.linspace(0, np.pi, n_angles, endpoint=False):
        s = np.round((x * np.cos(t) + y * np.sin(t))[ann]).astype(int)
        s0 = -s.min()                                   # s0: the bin of the line through the centre
        bins.append((s + s0, np.bincount(s + s0), s0))
    for c, im in enumerate(images):
        v = _lowpass(np.asarray(im, np.float64), apix, 25.0)
        va = v[ann]
        tot = ((va - va.mean()) ** 2).sum()
        if tot <= 0:
            continue
        for s, n, s0 in bins:
            m = np.bincount(s, va) / np.maximum(n, 1)
            ex = (n * (m - va.mean()) ** 2).sum() / tot
            if ex > r2[c]:
                ok = n >= 3
                r2[c], h[c] = ex, (m[ok].max() - m[ok].min()) / (v[core].std() + 1e-12)
                if odd:
                    u = np.arange(len(m)) - s0          # the coordinate across the line, 0 at the centre
                    mir = s0 - u                        # the bin of -u
                    both = ok & (mir >= 0) & (mir < len(m))
                    both[both] &= ok[mir[both]]
                    if both.any():
                        d = m - np.average(m[both], weights=n[both])
                        o = 0.5 * (d - d[np.where(both, mir, 0)])
                        od[c] = float((n[both] * o[both] ** 2).sum() / max((n[both] * d[both] ** 2).sum(), 1e-12))
    return (r2, h, od) if odd else (r2, h)


def dot_concentration(images: np.ndarray, apix: float, diameter_a: float, res_a: float = 15.0) -> np.ndarray:
    """Per class: the share of the class's signal energy inside the mask ((v - median)^2 after a res_a low-pass) that
    lies within max(0.09 x the mask diameter, 15 A) of its brightest point. A particle spreads its density over the
    mask (good classes of the sets below: <= 0.56); a single small bright object - a contaminant or ice speck the
    picker took - puts nearly all of it in one spot (0.86 - 0.94)."""
    b = images.shape[-1]
    y, x = np.mgrid[:b, :b] - b // 2
    inside = np.hypot(x, y) * apix < diameter_a / 2
    rad = max(0.09 * diameter_a, 15.0)
    out = np.zeros(len(images))
    for c, im in enumerate(images):
        v = _lowpass(np.asarray(im, np.float64), apix, res_a)
        e = np.where(inside, (v - np.median(v[inside])) ** 2, 0.0)
        if e.sum() <= 0:
            continue
        iy, ix = np.unravel_index(np.argmax(np.where(inside, v, -np.inf)), v.shape)
        near = np.hypot(np.arange(b)[:, None] - iy, np.arange(b)[None, :] - ix) * apix < rad
        out[c] = float(e[near].sum() / e.sum())
    return out


# A class whose energy sits in one small bright spot is left out ("dot"). T20S tutorial subset (EMPIAR-10025, 20
# movies, blob picks, K50 at 64 px): a dot class (247 particles, concentration 0.94; 0.91 / 0.86 in the second
# round) scored high on contrast and resolution and was kept by the split, then by the second round's "one group,
# keep all"; in the D7 refinement the dots became a disc on the axis (a wrong map at a 3.9 A FSC). Good classes of
# T20S and of beta-galactosidase (K50; K100 of 348k particles): at most 0.56; T20S classes of a particle beside a
# contaminant 0.62 - 0.70, junk of a template-matched probe of an icosahedral set up to 0.79 (both stay to the split).
DOT_CONC = 0.82

EDGE_R2, EDGE_HEIGHT = 0.8, 0.5
EDGE_ODD = 0.5                  # filament segments: a straight line is an edge only when its profile is mostly odd


# The evidence rule (auto_rule "evidence"): a class's score is
# the sum of robust z-scores (median and MAD over the eligible classes) of what Class2D and the particle positions
# measured - the class's signal (Class2D's signal_nats), 1 / resolution and contrast, minus the share of its
# particles with another pick within NEAR_PICK x the diameter and its edge fit R^2 - and a class is proposed when its
# score is at least EVIDENCE_FLOOR. Each term is shown with the class. Against the deposited particles of the
# 7 particle entries of the EMPIAR panel (class good = its deposited match rate at least half the 90th percentile's)
# the ranking by this score has AUC .95 against .92 for the split's score; the floor 1 is inside the plateau 0 - 1
# of the two sets it was tuned on and was fixed before the held-out set was scored.
EVIDENCE_FLOOR = 1.0
EVIDENCE_MIN_SEP = 2.0          # the classes under the floor must stand apart (separation(): the split's measure) from the ones
                                # over it; otherwise no junk group exists and every eligible class is proposed. On the 7 panel
                                # entries the separations were 2.5 - 8.7 (any guard 0 - 2 is the same there)
EVIDENCE_MIN_CLASSES = 3        # fewer proposed: the best-scored eligible classes up to this many (as the Live rule relaxes)
EVIDENCE_TERMS = ("signal", "resolution", "contrast", "neighbours", "edge")


def evidence_terms(res: np.ndarray, contrast: np.ndarray, signal, near, edge_r2: np.ndarray, ok: np.ndarray) -> dict:
    """{term: z per class (0 where not measured)} of the evidence score: signal, resolution, contrast count for a class,
    neighbours (picks within NEAR_PICK x the diameter) and edge against it. `signal` and `near` may be None
    (not measured: the term is left out)."""
    K = len(res)
    zero = np.zeros(K)

    def z(a, floor_abs):
        """Robust z with a floor on the scale (a share of the median, at least floor_abs) and clipped to +-5, so one
        class off a flat column (neighbour share 0 for all but one) cannot outweigh the other terms."""
        a = np.asarray(a, float)
        good = ok & np.isfinite(a)
        if good.sum() < 2:
            return zero
        floor = max(0.05 * abs(float(np.median(a[good]))), floor_abs)
        return np.where(np.isfinite(a), np.clip(_robust_z(np.nan_to_num(a), good, floor), -5, 5), 0.0)
    ires = np.where(np.isfinite(res) & (res > 0), 1.0 / np.where(res > 0, res, 1.0), 0.0)
    out = {"resolution": z(ires, 1e-6), "contrast": z(contrast, 0.05)}
    out["signal"] = zero if signal is None else z(signal, 1.0)           # (a class without it: 0)
    out["neighbours"] = zero if near is None else -z(near, 0.05)
    out["edge"] = -z(edge_r2, 0.05)
    return {t: out[t] for t in EVIDENCE_TERMS}


def class_scores(images: np.ndarray, apix: float, diameter_a: float, particles, res_a, filament: bool = False,
                 min_particles: int = 20, min_frac: float = 0.002, rule: str = "split", signal=None, near=None) -> dict:
    """Per class: score (z of 1 / resolution + z of contrast), eligible (big enough to judge), keep (Otsu, no straight
    edge or line), edge (line R^2, amplitude) and the reason a class is left out. filament: the classes are filament
    segments (centred on their axis, a band across the whole disc): a straight line counts as an edge only when its
    profile across it is mostly odd about the centre (a carbon edge or ice step, an off-centre line), not a band
    through the centre - every class of MAVS CARD segments (EMPIAR-10031) was a "line": 3 of 30 classes were kept."""
    n = np.asarray(particles, float)
    res = np.asarray([np.nan if r is None else float(r) for r in res_a], float)
    K, b = len(n), images.shape[-1]
    y, x = np.mgrid[:b, :b] - b // 2
    r = np.hypot(x, y) * apix
    inside = r < diameter_a / 2
    ring = (r >= diameter_a / 2) & (r < min(0.75 * diameter_a, b // 2 * apix))
    if not ring.any():                                      # a box barely wider than the particle: its outer corners
        ring = r >= diameter_a / 2
    contrast = np.array([np.log(im[inside].var() / (im[ring].var() + 1e-12) + 1e-12) for im in images])
    ires = np.where(np.isfinite(res) & (res > 0), 1.0 / np.where(res > 0, res, 1.0), 0.0)
    # min_frac 0 (a Class2D with preserve_rare): absolute support only - unrelated particles elsewhere in the stack
    # must not make a supported rare view ineligible, and a small class is marked for review, not called junk.
    # Default: the share of the particles as well, as before.
    rare = min_frac <= 0
    ok = (n >= max(1.0, float(min_particles), min_frac * n.sum())) & np.isfinite(contrast)
    review = (n > 0) & ~ok if rare else np.zeros(K, bool)
    score = np.full(K, -np.inf)
    keep = np.zeros(K, bool)
    sep, split, margins = 0.0, False, {}
    if ok.sum() >= 2:
        score = _robust_z(ires, ok, RES_MAD_FLOOR * np.median(ires[ok])) + _robust_z(contrast, ok)
        keep[ok], sep, split = split_classes(score[ok], res[ok], contrast[ok], n[ok])
        okk = np.flatnonzero(ok)
        margins = split_margins(score[ok], res[ok], contrast[ok], n[ok])
        for key in ("above", "below"):                      # (class numbers, 1-based, of the whole table)
            if key in margins:
                margins[key] = int(okk[margins[key]]) + 1
    elif ok.sum() == 1:
        keep = ok.copy()
    r2, height, odd = edge_step(images, apix, diameter_a, odd=True)
    edge = (r2 >= EDGE_R2) & (height >= EDGE_HEIGHT)
    if filament:
        edge &= odd >= EDGE_ODD
    conc = dot_concentration(images, apix, diameter_a)
    dot = conc >= DOT_CONC
    terms, how = None, ""
    if rule == "evidence" and ok.sum() >= 2 and not filament:
        terms = evidence_terms(res, contrast, signal, near, r2, ok)
        score = np.where(ok, sum(terms.values()), -np.inf)
        keep = ok & (score >= EVIDENCE_FLOOR)
        guard = separation(res[ok], contrast[ok], n[ok], keep[ok])
        how = "floor"                       # (which of the three ways chose the classes: auto_classes' rule says it)
        if guard < EVIDENCE_MIN_SEP:
            keep, how = ok.copy(), "all"
        if keep.sum() < min(EVIDENCE_MIN_CLASSES, ok.sum()):
            how = "best"
            keep = np.zeros(K, bool)
            cand = np.where(ok & ~edge & ~dot, score, -np.inf)
            keep[np.argsort(-cand)[:min(EVIDENCE_MIN_CLASSES, int(np.isfinite(cand).sum()))]] = True
        sep, split = guard, False
    reason = ["" if keep[k] and not edge[k] and not dot[k] else "insufficient support: review" if review[k]
              else ("empty" if rare else "few particles") if not ok[k] else "edge" if edge[k]
              else "dot" if dot[k] else "below the split" for k in range(K)]
    keep &= ~edge & ~dot
    if terms is not None:                   # the evidence rule: the weakest term says why a class is left out
        for k in range(K):
            if not keep[k] and ok[k] and not edge[k] and not dot[k]:
                w = min(terms, key=lambda t: terms[t][k])
                reason[k] = f"evidence {score[k]:.1f} below {EVIDENCE_FLOOR:g}: weakest {w} ({terms[w][k]:+.1f})"
    return dict(terms=terms, evidence=how, score=score, eligible=ok, review=review, keep=keep, contrast=contrast, edge_r2=r2, edge_height=height, edge_odd=odd,
                dot=conc, reason=reason, separation=round(sep, 2), split=split, margins=margins)


# Particles at one micrograph position in most micrographs are a detector artefact (a gain defect line or spot the
# picker picked along), not a particle. EMPIAR-10345 panel run (its K2 gain's bad row pairs left in the
# micrographs): 2,357 of 2,362 particles of three classes within 40 A of one micrograph row in all 99 micrographs -
# rows of dots at 9 - 10 A class resolution, so the Live rule (<= 10 A) kept only them and the map was a sheet of rods.
# Measured on a panel run's default-arm Class2D jobs (9 jobs, 8 entries, 444 classes on >= 10 micrographs;
# band +-0.25 x the mask, 37 - 114 A): 10345 classes 4 / 19 / 43 hold 0.9989 / 1.0 / 1.0 of their particles in one
# row band, in all 47 / 34 / 36 of their micrographs; every other class <= 0.24 (10028, a 21-particle class: 5 of 19
# micrographs), and <= 0.124 with >= 100 particles. A 142-particle class of 10031 on 5 micrographs had 0.68 in 2 of them: too few to judge.
FIXED_SHARE = 0.5           # fixed_position: at least this share of a class's particles in one band (row / column) ...
FIXED_MICS = 0.5            # ... from at least this share of the micrographs the class has particles on
FIXED_MIN_MICS = 10         # ... and at least this many (fewer micrographs: not judged)
FIXED_HALF = 0.25           # the band's half width: this share of the particle diameter, at least FIXED_HALF_MIN_A
FIXED_HALF_MIN_A = 20.0


def _densest(v: np.ndarray, half: float) -> float:
    """The centre of the densest window of width 2 half among values v: the midpoint of its extreme values, so the
    band +-half around it holds the whole window (the window's median could sit at its edge: 310 values at 0 and
    290 at 70 with half 40 - the median 0 kept 31 %, the midpoint 35 keeps both)."""
    s = np.sort(v)
    hi = np.searchsorted(s, s + 2 * half, side="right")
    i = int(np.argmax(hi - np.arange(len(s))))
    return 0.5 * float(s[i] + s[hi[i] - 1])


def fixed_position(xy: np.ndarray, movie: np.ndarray, half_a: float) -> dict | None:
    """Whether a class's particles (positions xy (n, 2) A in their micrographs, micrograph ids `movie`) concentrate on
    one micrograph row, column or spot across micrographs: per axis the densest band 2 half_a wide; flagged when it
    holds >= FIXED_SHARE of the particles, from >= FIXED_MICS of the class's micrographs and >= FIXED_MIN_MICS of them
    (real particles: a 80 A band of a ~4,000 A micrograph holds a few %). None: fewer than FIXED_MIN_MICS micrographs.
    Returns dict(flag, kind "row" / "column" / "spot", share, n_in, n, mics_in, mics, at_a (x, y; None on the free
    axis), message)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    movie = np.asarray(movie)
    mics = int(len(np.unique(movie)))
    if mics < FIXED_MIN_MICS:
        return None
    best = None
    for ax, kind in ((1, "row"), (0, "column")):
        c = _densest(xy[:, ax], half_a)
        inb = np.abs(xy[:, ax] - c) <= half_a
        if best is None or inb.sum() > best[2].sum():
            best = (kind, ax, inb, c)
    kind, ax, inb, c = best
    at = [None, None]
    at[ax] = c
    n = len(xy)

    def passes(m):
        return int(m.sum()) >= FIXED_SHARE * n and len(np.unique(movie[m])) >= max(FIXED_MIN_MICS, FIXED_MICS * mics)
    o = 1 - ax                                       # one spot: the band's particles in one window along it too -
    if inb.any():                                    # only when the spot passes by itself (a spot in a few
        c2 = _densest(xy[inb, o], half_a)            # micrographs must not hide the row it lies on)
        spot = inb & (np.abs(xy[:, o] - c2) <= half_a)
        if passes(spot):
            kind, inb, at[o] = "spot", spot, c2
    n_in = int(inb.sum())
    mics_in = int(len(np.unique(movie[inb])))
    flag = passes(inb)
    for a in (0, 1):                                 # (where it is, as said: the median of the band's particles)
        if at[a] is not None and n_in:
            at[a] = float(np.median(xy[inb, a]))
    where = (f"y = {at[1]:,.0f} Å" if kind == "row" else f"x = {at[0]:,.0f} Å" if kind == "column"
             else f"x, y = {at[0]:,.0f}, {at[1]:,.0f} Å")
    return dict(flag=bool(flag), kind=kind, share=round(n_in / max(n, 1), 4), n_in=n_in, n=n, mics_in=mics_in,
                mics=mics, at_a=[None if v is None else round(v, 1) for v in at],
                message=(f"particles lie on one detector {kind} in {mics_in} of {mics} micrographs ({n_in:,} of "
                         f"{n:,} within {half_a:.0f} Å of {where}): a detector or gain defect, not a particle"))


def _stand_in(x: np.ndarray, y: np.ndarray, mv: np.ndarray) -> np.ndarray:
    """Per particle: on a micrograph whose particles all sit on importparticles._stack_micrographs' grid (a stack
    standing in for a micrograph: (k + 0.5) x step on both axes, step = twice the smallest x) - imports made before
    the Extract recorded it (stand_in_positions)."""
    import pandas as pd
    d = pd.DataFrame(dict(x=x, y=y, m=mv))
    step = 2.0 * d.groupby("m")["x"].transform("min").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        fx, fy = x / step - 0.5, y / step - 0.5
        off = np.maximum(np.abs(fx - np.round(fx)), np.abs(fy - np.round(fy)))
    grid = (step > 0) & np.isfinite(off) & (off < 1e-3)
    return pd.Series(grid).groupby(mv).transform("all").to_numpy()


def _measured_positions(project: Project, job):
    """(uid, xy (n, 2) A) of the particles a job's images come from, positions measured on a micrograph (picks, or
    an import's coordinates) only; None without any. An import without micrograph coordinates puts each stack's
    particles on a made-up grid (importparticles._stack_micrographs): 12 stacks of 100 particles all on one row
    of it would flag every class."""
    from .jobinputs import images_of
    from .project import PARTICLE_JOBS
    im = images_of(project, job)
    ex = im if im.type in PARTICLE_JOBS else project.ancestor(im, PARTICLE_JOBS)
    if ex is None or ex.params.get("stand_in_positions"):
        return None
    t = project.table(ex, "particles")
    if not {"uid", "x_a", "y_a"} <= set(t.columns):
        return None
    e = t.read(["uid", "x_a", "y_a"])
    x, y = np.asarray(e["x_a"], np.float64), np.asarray(e["y_a"], np.float64)
    keep = ~_stand_in(x, y, np.asarray(e["movie"]))
    if not keep.any():
        return None
    return np.asarray(e["uid"], np.int64)[keep], np.stack([x[keep], y[keep]], 1)


NEAR_PICK = 0.6                 # a pick is "near" another when closer than this x the particle diameter


def neighbour_overlap(project: Project, c, diameter_a: float, n_classes: int, kept: dict | None = None):
    """Per class (0-based array): the share of its particles with another particle of the job within NEAR_PICK x the
    diameter on the same micrograph (overlapping picks: an aggregate, a carbon edge or a doubled pick; NaN for a class
    without a particle at a measured position); None when the particles have no measured positions. kept: a
    continuous Class2D's kept round (live_round) whose labels are judged, not the job's table (as detector_classes)."""
    from scipy.spatial import cKDTree
    from .classavg import _lookup
    pos = _measured_positions(project, c)
    if pos is None or diameter_a <= 0:
        return None
    if kept is not None and kept.get("movie") is not None:
        z = dict(uid=kept["uid"], cls=kept["cls"], movie=kept["movie"])
    else:
        t = project.table(c, "particles")
        if "cls" not in t.columns:
            return None
        z = t.read(["uid", "cls"])
    uid0, xy0 = pos
    row = _lookup(uid0, np.asarray(z["uid"], np.int64))
    ok = row >= 0
    cls, mv, xy = np.asarray(z["cls"])[ok], np.asarray(z["movie"])[ok], xy0[row[ok]]
    close = np.zeros(len(cls), bool)
    order = np.argsort(mv, kind="stable")           # the particles of each micrograph, grouped once (a mask per
    for s in np.split(order, np.flatnonzero(np.diff(mv[order])) + 1):   # micrograph: 12.7 s for 3 M on 10,000, 1.7 s so)
        if len(s) > 1:
            close[s] = cKDTree(xy[s]).query(xy[s], k=2)[0][:, 1] < NEAR_PICK * diameter_a
    out = np.full(n_classes, np.nan)                # (NaN: a class none of whose particles has a measured position)
    for k in range(n_classes):
        m = cls == k
        if m.any():
            out[k] = close[m].mean()
    return out


def detector_classes(project: Project, class_job, every: bool = False, round: int | None = None,
                     kept: dict | None = None) -> dict:
    """{class number (1-based): fixed_position result} of a 2D classification's classes whose particles sit at one
    micrograph position across micrographs (only the flagged ones; every=True: every judged class). {} when its
    particles have no positions (an imported stack). Band half width FIXED_HALF x the particle diameter (the job's
    mask, else its diameter_a). Only positions on a micrograph are judged (_measured_positions). round: a continuous
    Class2D's kept round (jobs_class2d.live_round) whose labels are judged, not its table; refused when it is no longer
    kept. kept: that round already read (live_round) - judged as read, whatever happened to its file since."""
    from .classavg import _lookup
    c = project.job(class_job)
    snap = kept
    if snap is None and round is not None:
        from .jobs_class2d import live_round
        snap = live_round(c, int(round))
        if snap is None:                             # (not the job's table: the next round may be writing it)
            raise ValueError(f"{c.name} round {int(round)} is no longer kept")
    pos = _measured_positions(project, c)
    if pos is None:
        return {}
    uid0, xy0 = pos
    if snap is not None and snap["movie"] is not None:
        z = dict(uid=snap["uid"], cls=snap["cls"], movie=snap["movie"])
    else:
        t = project.table(c, "particles")
        if "cls" not in t.columns:
            return {}
        z = t.read(["uid", "cls"])
    row = _lookup(uid0, np.asarray(z["uid"], np.int64))
    ok = row >= 0
    cls, mv, xy = np.asarray(z["cls"])[ok], np.asarray(z["movie"])[ok], xy0[row[ok]]
    d = float((project.summary_of(c) or {}).get("mask_a") or c.params.get("diameter_a") or 0)
    half = max(FIXED_HALF * d, FIXED_HALF_MIN_A)
    out = {}
    for k in np.unique(cls):
        m = cls == k
        r = fixed_position(xy[m], mv[m], half)
        if r is not None and (every or r["flag"]):
            out[int(k) + 1] = r
    return out


# An automatic selection (the Live select rule, a Select of mode auto) that keeps very few of the classified particles
# says the picks or the picker are likely wrong for the data set
# (EMPIAR-10345's DeepPick picks, the Live rule kept 3 classes = 5.5 % -> a 32.5 A map,
# while the blob's kept 66 %; a panel run's blob picks of 10345, 6.4 % -> a wrong map). The blob arms of the
# panel today keep 26 - 84 % (10444 .26, 10216 .41, 10671 .46, 10028 .60, 10097 .65, 10345 .66, 10025 .84): no warning
# there. A warning only - the selection stands, nothing is switched.
SMALL_SELECTION_SHARE = 0.10
LARGE_SELECTION_SHARE = 0.90    # a Live selection keeping this share of the classified particles or more notes that most
                                # picks may not be the particle. Live panel sessions (records/benchmarks/live-false-
                                # resolution.md, last selection of each session with a map-model score): 18 sessions at
                                # >= 0.90 (two small particles, 50 / 60 A, and one 130 A), all wrong maps; the 8 right
                                # sessions kept 0.18 - 0.87. On the 50 A particle unattended re-picks (templates from
                                # the session's 2D classes, DeepPick) stayed wrong; templates from hand picks gave a
                                # right map (46 % kept)
PICKER_TYPES = PICK2D_JOB_TYPES


def picker_name(job, project: Project | None = None) -> str:
    """How the picks were made, for a message: blob / templates / filaments / LoG Pick, the DeepPick general model or
    a trained network, TemplateMatch, hand picks, imported picks. A Pick that re-thresholds another picks job
    (pipeline.rethreshold: params rethreshold_of; learned = a DeepPick's) is named after that job. DeepPick: the
    summary's model says which network ran ("general": the general model, also when `network` reuses a job that
    ran it); without a summary, positives = trained, `network` alone = not known."""
    if job is None:
        return ""
    p = job.params
    if job.type == "Pick" and p.get("rethreshold_of") and project is not None:
        try:
            return picker_name(project.job(int(p["rethreshold_of"])), project)
        except (KeyError, ValueError, TypeError):
            pass
    if job.type == "Pick" and p.get("learned"):
        return "DeepPick (re-thresholded)"
    if job.type == "Pick":
        if float(p.get("filament_width_a") or 0) > 0:
            return "the filament Pick"
        if p.get("templates") or p.get("template_file"):
            return "the template Pick"
        return "the LoG Pick" if p.get("blob_shape") == "log" else "the blob Pick"
    if job.type == "DeepPick":
        model = ((project.summary_of(job) or {}).get("model") if project is not None else None) or ""
        if model == "general":
            return "DeepPick (general model)"
        if model or p.get("positives"):
            return "DeepPick (a trained network)"
        return "DeepPick" if p.get("network") else "DeepPick (general model)"
    return dict(TemplateMatch="TemplateMatch", ManualPick="hand picks", ReviewPicks="reviewed picks",
                ImportPicks="imported picks", FilamentNet="FilamentNet", FilamentPick="filaments picked by hand").get(
        job.type, job.type)


def other_picker(name: str) -> str:
    """The picker to try instead (a suggestion in the warning)."""
    if name.startswith("DeepPick"):
        return "the blob Pick"
    if name in ("the blob Pick", "the LoG Pick", "the template Pick"):
        return "DeepPick (general model)"
    return "the blob Pick or DeepPick (general model)"


def small_selection_message(kept: int, total: int, picker: str = "", rule: str = "") -> str:
    """'' or the warning for an automatic selection keeping < SMALL_SELECTION_SHARE of the classified particles; rule:
    the rule that chose (a Live session's "resolution rule"), named in the text ("the automatic selection" without)."""
    if total <= 0 or kept / total >= SMALL_SELECTION_SHARE:
        return ""
    by = f" picked by {picker}" if picker else ""
    who = f"the selection by the {rule}" if rule else "the automatic selection"
    return (f"{who} keeps {100 * kept / total:.1f} % of the classified particles ({kept:,} of "
            f"{total:,}): the particles{by} are likely mostly not the particle, or the picker does not suit this data "
            f"set - try {other_picker(picker)} on the same micrographs and compare its 2D classes (nothing was changed)")


def large_selection_message(kept: int, total: int, rule: str = "") -> str:
    """'' or the note for a selection keeping >= LARGE_SELECTION_SHARE of the classified particles; rule as in
    small_selection_message."""
    if total <= 0 or kept / total < LARGE_SELECTION_SHARE:
        return ""
    who = f"the selection by the {rule}" if rule else "the automatic selection"
    return (f"{who} keeps {100 * kept / total:.1f} % of all {total:,} classified particles: nearly every class "
            "was kept, so most picks may not be the particle - pick again with templates from particles picked by "
            "hand (ManualPick) and compare the 2D classes before trusting a map (nothing was changed)")


def small_selection_warning(project: Project, class_job, kept: int, total: int, rule: str = "") -> str:
    """small_selection_message with the picker the classification's particles descend from."""
    c = project.job(class_job)
    pj = project.ancestor(c, PICKER_TYPES)
    return small_selection_message(int(kept), int(total), picker_name(pj, project), rule)


def add_warning(project: Project, job, warning: str):
    """A warning into a job's summary (shown on its page), once."""
    if not warning:
        return
    j = project.job(job)
    sm = project.summary_of(j) or {}
    w = list(sm.get("warnings") or [])
    if warning not in w:
        sm["warnings"] = w + [warning]
        project.write_summary(project.job(j.id), sm)


def auto_classes_3d(project: Project, class_job, res_margin_a: float = 1.0, min_share: float = 0.05) -> dict:
    """The classes of a finished 3D classification kept by a rule on its class table: at most res_margin_a worse than
    the best class (corrected masked FSC 0.143, as the table reports it) and holding at least min_share of the
    particles. {classes: 1-based numbers, particles kept, of, rule}; at least the best class (by resolution, then
    size) is kept when any class has a resolution."""
    from .project import class_table
    c = project.job(class_job)
    rows = class_table(project.summary_of(c))
    if not rows:
        raise ValueError(f"{c.name} reports no per-class resolution: choose its classes yourself")
    res = lambda r: r.get("resolution_solvent_mask_a") or r.get("resolution_a")
    tot = sum(int(r.get("particles") or 0) for r in rows) or 1
    known = [r for r in rows if res(r)]
    if not known:
        raise ValueError(f"no class of {c.name} has a resolution: choose its classes yourself")
    best = min(float(res(r)) for r in known)
    keep = [int(r["cls"]) for r in known if float(res(r)) <= best + res_margin_a
            and int(r.get("particles") or 0) / tot >= min_share]
    if not keep:
        top = min(known, key=lambda r: (float(res(r)), -int(r.get("particles") or 0)))
        keep = [int(top["cls"])]
    kept = sum(int(r.get("particles") or 0) for r in rows if int(r["cls"]) in keep)
    return dict(classes=sorted(keep), particles=kept, of=tot,
                rule=f"within {res_margin_a:g} Å of the best class ({best:.2f} Å), at least {min_share * 100:g} %")


AUTO_RULES = ("split", "evidence")


def auto_classes(project: Project, class_job, round: int | None = None, kept: dict | None = None,
                 rule: str = "split") -> dict:
    """The good classes of a finished Class2D job: {classes: 1-based numbers, particles kept, of, rule}. round: a
    continuous Class2D's kept round (jobs_class2d.live_classes): its class images, table and labels - the job's own
    files are a round apart while the next round is written. kept: that round already read (live_round, with its
    class images) - judged as read, whatever happened to its file since.
    rule "split" (the default): resolution + contrast, Otsu split; "evidence": the evidence score (EVIDENCE_FLOOR),
    with every term of each class in `terms` ({class number: {term: z}}) and the measured facts in `facts`."""
    if rule not in AUTO_RULES:
        raise ValueError(f"rule {rule!r}: {' or '.join(AUTO_RULES)}")
    c = project.job(class_job)
    if c.type != "Class2D":
        raise ValueError(f"automatic selection works on 2D classes; {c.name} is a {c.type} job: choose its classes")
    summ = project.summary_of(c)
    snap = kept
    if snap is None and round is not None:
        from .jobs_class2d import live_classes
        snap = live_classes(c, int(round))
        if snap is None:
            raise ValueError(f"{c.name} round {int(round)} is no longer kept with its class images: look at the "
                             "gallery again")
    if snap is not None:
        if snap["images"] is None:
            raise ValueError(f"{c.name} round {snap['round']} is kept without its class images")
        imgs, apix = snap["images"], snap["apix"]
        tab = {int(r["cls"]): r for r in snap["table"]}
    else:
        p = c.find("classes.mrcs")
        if p is None:
            raise ValueError(f"{c.name} has no class images")
        imgs, apix = read_mrc(p)
        tab = {int(r["cls"]): r for r in (summ.get("table") or class_table(summ))}
    K = len(imgs)
    pops = np.array([float((tab.get(k + 1) or {}).get("particles") or 0) for k in range(K)])
    res = [(tab.get(k + 1) or {}).get("res_a") for k in range(K)]
    d = float(summ.get("mask_a") or c.params.get("diameter_a") or 0) or 0.8 * imgs.shape[-1] * apix   # the mask used
    from .filament import FILAMENT_JOBS, is_filament_job
    signal = near = None
    if rule == "evidence":
        signal = [(tab.get(k + 1) or {}).get("signal_nats") for k in range(K)]
        signal = None if all(v is None for v in signal) else [np.nan if v is None else float(v) for v in signal]
        try:
            near = neighbour_overlap(project, c, d, K, kept=snap)
        except (OSError, ValueError, KeyError) as e:       # (a check never stops the choice)
            print(f"[autoselect] neighbour check skipped ({e!r})")
    sc = class_scores(imgs, apix, d, pops, res, filament=is_filament_job(project.ancestor(c, FILAMENT_JOBS)),
                      min_frac=0.0 if c.params.get("preserve_rare") else 0.002,      # (rare profile: 20 particles)
                      rule=rule, signal=signal, near=near)
    try:
        det = detector_classes(project, c, kept=snap)
    except (OSError, ValueError, KeyError) as e:     # (a check never stops the choice)
        print(f"[autoselect] detector position check skipped ({e!r})")
        det = {}
    for k in det:
        if 1 <= k <= K:
            sc["keep"][k - 1] = False
            sc["reason"][k - 1] = "detector: " + det[k]["message"]
    classes = [int(k) + 1 for k in np.nonzero(sc["keep"])[0]]
    if not classes:
        raise ValueError(f"no class of {c.name} stands out: choose the classes yourself")
    warn = [f"class {k}: {r['message']} - left out" for k, r in sorted(det.items())]
    if rule == "evidence" and sc.get("terms") is None:
        warn.append("the evidence rule needs two or more classes with enough particles and is not used on filament "
                    "classes: the split rule was applied")
    review_classes = [int(k) + 1 for k in np.nonzero(sc["review"])[0]]
    if review_classes:
        warn.append("classes with insufficient support need review: " + ", ".join(map(str, review_classes)))
    if (summ.get("noise_null") or {}).get("all_near"):         # jobs.class_noise_null: every class at the noise null
        from .jobs import NOISE_NULL_WARNING
        warn.append(f"{c.name}: {NOISE_NULL_WARNING}")
    extra = {}
    if sc.get("terms") is not None:
        def num(v, nd):                     # (a fact not measured for a class - no signal, a flat image: None, never NaN)
            return builtins.round(float(v), nd) if v is not None and np.isfinite(v) else None
        extra = dict(terms={str(k + 1): {t: builtins.round(float(v[k]), 2) for t, v in sc["terms"].items()} for k in range(K) if sc["eligible"][k]},
                     facts={str(k + 1): dict(res_a=num(res[k], 4), signal_nats=None if signal is None else num(signal[k], 1),
                                             near_pick_share=None if near is None else num(near[k], 3),
                                             edge_r2=num(sc["edge_r2"][k], 2), contrast=num(sc["contrast"][k], 2))
                            for k in range(K)})
    decision = dict(sc.get("margins") or {}) if sc.get("terms") is None else {}
    return dict(**extra, decision=decision, classes=classes, review_classes=review_classes, particles=int(pops[sc["keep"]].sum()), of=int(pops.sum()), warnings=warn,
                rule=((f"evidence score (Class2D signal, resolution, contrast; neighbouring picks and edges against) at least {EVIDENCE_FLOOR:g}"
                       if sc["evidence"] == "floor" else
                       "evidence score: the classes under the floor do not stand apart from the rest, all classes kept"
                       if sc["evidence"] == "all" else
                       f"evidence score: fewer than {EVIDENCE_MIN_CLASSES} classes reach the floor {EVIDENCE_FLOOR:g}, the best-scored kept")
                      if sc.get("terms") is not None else "resolution + contrast, Otsu split widened to classes nearer the kept group" if sc["split"] else
                      "resolution + contrast: one group (no junk group stands apart), all classes kept") +
                     "; straight edges, lines, dots and classes at one detector position out", separation=sc["separation"], scores=[
                    None if not np.isfinite(v) else builtins.round(float(v), 2) for v in sc["score"]],
                reasons={str(k + 1): r for k, r in enumerate(sc["reason"]) if r})
