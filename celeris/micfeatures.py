# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which micrograph features go with a high yield of good particles (the Best micrographs page's "Where the good
particles come from"): numbers only, no plots, no project (bestmics.py hands it one row per micrograph).

    rep = report(df, y="good")            # df: one row per micrograph with feature columns; y: good particles each

Per feature (FEATURES: ice, water ring, CTF fit, defocus, astigmatism, CTF tilt, drift, local motion, picks, pick score,
P(ice) of the picks, acquisition order; groups: exposure / beam-tilt group, grid square, shot position in the hole):
    bins       quantile bins with each bin's micrographs, median and quartiles of the yield, good particles in it
    rho        Spearman rank correlation with the yield
    range80    where 80 % of the good particles are (10th - 90th percentile of the feature weighted by the yield)
    r2_cv      how much of the yield the feature's binned means predict on held-out micrographs (5 folds by
               micrograph; 0 = no better than the mean, negative = worse): a feature fitted to noise scores ~0 here,
               not its in-sample R^2
Together: a depth-2 regression tree on the numeric features, cross-validated the same way, its leaves in words.
verdict: "none" (best r2_cv < 0.05: nothing here predicts the yield), "weak" (< 0.2), "moderate" (< 0.5), "strong".

Suggested limits (suggest): for the features that predict (r2_cv >= MIN_R2) and that a Curate job or the Live gate can
limit, a side is cut where it loses at most LOSS of the good particles and the micrographs it drops have under half the
yield of those it keeps; every limit is checked together on the table (micrographs kept, good particles kept).
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# key: (plain name, unit, Curate statistic or None, Live gate column (filtersel) or None)
FEATURES = {
    "ice_a": ("ice thickness above the thinnest", "Å", "ice_a", None),
    "ice_ring": ("water ring at 3.7 Å", "%", "ice_ring", "ice_ring"),
    "ctf_fit_a": ("CTF fit resolution", "Å", "ctf_fit_a", "ctf_fit_res"),
    "defocus_a": ("defocus", "Å", "defocus_a", "defocus"),
    "astigmatism_a": ("astigmatism", "Å", "astigmatism_a", "astigmatism"),
    "ctf_tilt_deg": ("tilt of the local-defocus plane", "°", "ctf_tilt_deg", "ctf_tilt_deg"),
    "ctf_score": ("CTF fit score", "", "ctf_score", "ctf_score"),
    "drift_a": ("total drift", "Å", "drift_a", "motion_path_a"),
    "early_drift_a": ("drift in the first frames", "Å", None, None),
    "local_rms_a": ("local motion residual", "Å", "local_rms_a", "local_rms_a"),
    "picks": ("picks on the micrograph", "", None, None),
    "pick_score": ("mean pick score", "", None, None),
    "region_ice": ("P(ice) of the picks, mean", "", None, None),
    "order": ("acquisition order (movie number)", "", None, None),
}
GROUPS = {"group": "exposure / beam-tilt group", "square": "grid square", "shot": "shot position in the hole (EPU Data_<n>)"}
MIN_R2 = 0.05                   # a feature predicting less of the yield on held-out micrographs is not used for limits
LOSS = 0.05                     # a suggested side may lose at most this share of the good particles
FOLDS = 5
N_BINS = 8
TAUTOLOGY = ("picks",)          # shown, but never the verdict, a limit or the tree: the good particles are picks
MIN_MICS = 30                   # fewer micrographs with a value: the feature is left out (too few to say anything)

_SQUARE = re.compile(r"GridSquare_(\d+)")
_HOLE = re.compile(r"FoilHole_(\d+)")
_SHOT = re.compile(r"FoilHole_\d+_Data_(\d+)_")


def grid_names(path: str) -> dict:
    """EPU's grid square, foil hole and shot template from a movie's path (GridSquare_<n> folders,
    FoilHole_<hole>_Data_<template>_<n>_<date>_<time> names; beamtilt.py reads the same names): {} when not EPU's."""
    p = str(path or "")
    out = {}
    for k, rx in (("square", _SQUARE), ("hole", _HOLE), ("shot", _SHOT)):
        m = rx.findall(p)
        if m:
            out[k] = m[-1]
    return out


def _folds(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed + 101).permutation(n) % FOLDS


def _edges(x: np.ndarray, k: int = N_BINS) -> np.ndarray:
    e = np.unique(np.quantile(x, np.linspace(0, 1, k + 1)))
    return e if len(e) >= 2 else np.array([x.min(), x.max() + 1e-9])


def _bin(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)


def _r2(y, pred, base) -> float:
    sst = float(((y - base) ** 2).sum())
    return 1 - float(((y - pred) ** 2).sum()) / sst if sst > 0 else 0.0


def cv_binned(x: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    """Held-out R^2 of the yield predicted by the feature's quantile-bin means (edges and means from the other folds;
    a micrograph without the value gets the mean)."""
    f = _folds(len(y), seed)
    pred = np.zeros(len(y))
    base = np.zeros(len(y))
    for k in range(FOLDS):
        tr, te = f != k, f == k
        if not te.any() or tr.sum() < 10:
            continue
        mu = float(y[tr].mean())
        base[te] = mu
        ok = tr & np.isfinite(x)
        pred[te] = mu
        if ok.sum() < 10:
            continue
        e = _edges(x[ok])
        b = _bin(x[ok], e)
        means = np.array([y[ok][b == i].mean() if (b == i).any() else mu for i in range(len(e) - 1)])
        t = te & np.isfinite(x)
        pred[t] = means[_bin(x[t], e)]
    return _r2(y, pred, base)


def cv_groups(g: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    """Held-out R^2 of the yield predicted by its group's mean (a group not in the training folds: the mean)."""
    f = _folds(len(y), seed)
    pred, base = np.zeros(len(y)), np.zeros(len(y))
    for k in range(FOLDS):
        tr, te = f != k, f == k
        if not te.any():
            continue
        mu = float(y[tr].mean())
        base[te] = mu
        m = pd.Series(y[tr]).groupby(g[tr]).mean()
        pred[te] = pd.Series(g[te]).map(m).fillna(mu).to_numpy(float)
    return _r2(y, pred, base)


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return None
    a = pd.Series(x[ok]).rank().to_numpy()
    b = pd.Series(y[ok]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def wquantile(x: np.ndarray, w: np.ndarray, q) -> np.ndarray:
    """Quantiles of x weighted by w (w >= 0)."""
    o = np.argsort(x)
    c = np.cumsum(w[o])
    if not len(c) or c[-1] <= 0:
        return np.full(len(np.atleast_1d(q)), np.nan)
    return np.interp(np.atleast_1d(q) * c[-1], c, x[o])


def _feature(key: str, x: np.ndarray, y: np.ndarray, seed: int) -> dict | None:
    ok = np.isfinite(x)
    if ok.sum() < MIN_MICS or np.nanstd(x) <= 1e-6 * max(1.0, float(np.nanmax(np.abs(x[ok])))):    # (constant)
        return None
    name, unit, cur, gate = FEATURES[key]
    e = _edges(x[ok])
    b = _bin(x[ok], e)
    yy = y[ok]
    bins = []
    for i in range(len(e) - 1):
        v = yy[b == i]
        if not len(v):
            continue
        bins.append(dict(lo=float(e[i]), hi=float(e[i + 1]), n=int(len(v)), median=float(np.median(v)),
                         q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)), mean=float(v.mean()),
                         good=float(v.sum())))
    r80 = wquantile(x[ok], np.maximum(yy, 0), [0.1, 0.9])
    r90 = wquantile(x[ok], np.maximum(yy, 0), [0.05, 0.95])
    return dict(key=key, name=name, unit=unit, curate=cur, gate=gate, n=int(ok.sum()), rho=spearman(x, y),
                r2_cv=round(cv_binned(x, y, seed), 4), bins=bins, range80=[float(r80[0]), float(r80[1])],
                range90=[float(r90[0]), float(r90[1])], all_range=[float(np.nanmin(x)), float(np.nanmax(x))])


# --------------------------------------------------------------------------------------------- a shallow tree
def _best_split(X: np.ndarray, y: np.ndarray, min_leaf: int):
    """(feature, threshold, SSE) of the best split of y on one column of X (NaN imputed beforehand), or None."""
    best = None
    for j in range(X.shape[1]):
        x = X[:, j]
        for t in np.unique(np.quantile(x, np.linspace(0.05, 0.95, 19))):
            left = x <= t
            nl = int(left.sum())
            if nl < min_leaf or len(y) - nl < min_leaf:
                continue
            sse = float(((y[left] - y[left].mean()) ** 2).sum() + ((y[~left] - y[~left].mean()) ** 2).sum())
            if best is None or sse < best[2]:
                best = (j, float(t), sse)
    return best


def _grow(X, y, depth: int, min_leaf: int):
    node = dict(value=float(y.mean()), n=int(len(y)))
    if depth == 0:
        return node
    s = _best_split(X, y, min_leaf)
    if s is None or s[2] >= float(((y - y.mean()) ** 2).sum()) * 0.999:
        return node
    j, t, _ = s
    left = X[:, j] <= t
    node.update(feature=j, threshold=t, left=_grow(X[left], y[left], depth - 1, min_leaf),
                right=_grow(X[~left], y[~left], depth - 1, min_leaf))
    return node


def _predict(node, X):
    out = np.empty(len(X))
    for i in range(len(X)):
        n = node
        while "feature" in n:
            n = n["left"] if X[i, n["feature"]] <= n["threshold"] else n["right"]
        out[i] = n["value"]
    return out


def _leaves(node, keys, path=()):
    if "feature" not in node:
        return [dict(rules=list(path), mean=node["value"], n=node["n"])]
    k = keys[node["feature"]]
    t = node["threshold"]
    return (_leaves(node["left"], keys, path + ((k, "<=", t),))
            + _leaves(node["right"], keys, path + ((k, ">", t),)))


def tree(df: pd.DataFrame, keys: list, y: np.ndarray, seed: int = 0, depth: int = 2) -> dict | None:
    """A depth-2 regression tree of the yield on these features (a missing value: the feature's median), its held-out
    R^2 (5 folds) and its leaves fitted on every micrograph."""
    if not keys or len(y) < 4 * MIN_MICS:
        return None
    X = np.column_stack([df[k].to_numpy(float) for k in keys])
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, med)
    min_leaf = max(10, len(y) // 20)
    f = _folds(len(y), seed)
    pred, base = np.zeros(len(y)), np.zeros(len(y))
    for k in range(FOLDS):
        tr, te = f != k, f == k
        if not te.any():
            continue
        base[te] = y[tr].mean()
        pred[te] = _predict(_grow(X[tr], y[tr], depth, min_leaf), X[te])
    root = _grow(X, y, depth, min_leaf)
    return dict(r2_cv=round(_r2(y, pred, base), 4), leaves=_leaves(root, keys), features=list(keys))


def verdict(r2: float | None) -> str:
    if r2 is None or r2 < MIN_R2:
        return "none"
    return "weak" if r2 < 0.2 else "moderate" if r2 < 0.5 else "strong"


def _fmt(v: float, unit: str) -> str:
    a = abs(v)
    s = f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}" if a >= 0.1 else f"{v:.3g}"
    return s + (f" {unit}" if unit and unit not in ("%", "°") else unit)


def report(df: pd.DataFrame, y: str = "good", seed: int = 0) -> dict:
    """Every feature present against the yield, ranked by held-out R^2; the tree; groups; a sentence of where most
    good particles come from; the verdict."""
    yy = df[y].to_numpy(float)
    feats = []
    for k in FEATURES:
        if k in df:
            r = _feature(k, df[k].to_numpy(float), yy, seed)
            if r is not None:
                feats.append(r)
    feats.sort(key=lambda r: -r["r2_cv"])
    groups = []
    for k, name in GROUPS.items():
        if k not in df:
            continue
        g = df[k].astype(object).where(df[k].notna(), None).to_numpy()
        have = np.array([v not in (None, "") for v in g])
        if have.sum() < MIN_MICS:
            continue
        s = pd.DataFrame(dict(g=g[have], y=yy[have])).groupby("g")["y"]
        tab = pd.DataFrame(dict(n=s.size(), mean=s.mean(), median=s.median(), good=s.sum())).sort_values("good", ascending=False)
        if len(tab) < 2 or len(tab) > max(2000, have.sum() // 2):
            continue                                  # one group, or about one micrograph per group: says nothing
        groups.append(dict(key=k, name=name, n=int(have.sum()), groups=int(len(tab)),
                           r2_cv=round(cv_groups(g[have].astype(str), yy[have], seed), 4),
                           rows=[dict(name=str(i), n=int(r["n"]), mean=float(r["mean"]), median=float(r["median"]), good=float(r["good"]))
                                 for i, r in tab.head(400).iterrows()]))
    info = [r for r in feats if r["key"] not in TAUTOLOGY]  # (picks: the good particles are some of them)
    num = [r["key"] for r in info][:6]
    tr = tree(df, num, yy, seed)
    best = max([r["r2_cv"] for r in info] + [g["r2_cv"] for g in groups] + ([tr["r2_cv"]] if tr else []), default=None)
    top = [r for r in info if r["r2_cv"] >= MIN_R2][:3]
    where = ""
    if top:
        where = "80 % of the good particles are on micrographs with " + " and ".join(
            f"{r['name']} {_fmt(r['range80'][0], r['unit'])} – {_fmt(r['range80'][1], r['unit'])}" for r in top)
    v = verdict(best)
    if v == "none":
        say = ("Nothing here predicts the yield of good particles: the best feature explains "
               f"{100 * max(best or 0, 0):.0f} % of it on held-out micrographs. Rank the micrographs by what they gave "
               "(the table) rather than by limits on these numbers.")
    else:
        lead = max(info + groups, key=lambda r: r["r2_cv"]) if (info or groups) else None
        say = (f"The yield is {v}ly predicted ({100 * best:.0f} % of its spread explained on held-out micrographs"
               + (f"; the best single feature: {lead['name']}, {100 * lead['r2_cv']:.0f} %" if lead else "") + ").")
    return dict(features=feats, groups=groups, tree=tr, best_r2_cv=best, verdict=v, says=say, where=where,
                micrographs=int(len(df)), target=y)


def suggest(df: pd.DataFrame, rep: dict, y: str = "good") -> dict:
    """Limits from the features that predict the yield and that a Curate job / the Live gate can apply: per feature
    a side is kept when cutting there loses <= LOSS of the good particles and the micrographs it drops have under half
    the yield of those it keeps. {limits: {key: [lo, hi]}, curate: {Curate statistic: [lo, hi]}, gate: [{col, min,
    max}], kept_micrographs, kept_good, of_micrographs, of_good, lines (plain words)}; empty limits when none."""
    yy = df[y].to_numpy(float)
    total = float(yy.sum())
    keep = np.ones(len(df), bool)
    lim: dict = {}
    lines = []
    for r in rep.get("features", []):
        if r["r2_cv"] < MIN_R2 or not (r["curate"] or r["gate"]):
            continue
        x = df[r["key"]].to_numpy(float)
        ok = np.isfinite(x)
        lo, hi = wquantile(x[ok], np.maximum(yy[ok], 0), [LOSS, 1 - LOSS]) if ok.any() else (np.nan, np.nan)
        side = [None, None]
        for i, (t, drop) in enumerate(((lo, ok & (x < lo)), (hi, ok & (x > hi)))):
            if not np.isfinite(t) or drop.sum() < 3:
                continue
            kept = ok & ~drop
            if yy[drop].mean() < 0.5 * yy[kept].mean():
                side[i] = float(t)
        if side == [None, None]:
            continue
        lim[r["key"]] = side
        f = np.ones(len(df), bool)
        if side[0] is not None:
            f &= ~(ok & (x < side[0]))
        if side[1] is not None:
            f &= ~(ok & (x > side[1]))
        keep &= f
        both = (f"{_fmt(side[0], r['unit'])} – {_fmt(side[1], r['unit'])}" if None not in side else
                f"≥ {_fmt(side[0], r['unit'])}" if side[0] is not None else f"≤ {_fmt(side[1], r['unit'])}")
        lines.append(f"{r['name']} {both}")
    curate = {FEATURES[k][2]: v for k, v in lim.items() if FEATURES[k][2]}
    gate = [dict(col=FEATURES[k][3], min=v[0], max=v[1]) for k, v in lim.items() if FEATURES[k][3]]
    return dict(limits=lim, curate=curate, gate=gate, lines=lines, kept_micrographs=int(keep.sum()),
                kept_good=float(yy[keep].sum()), of_micrographs=int(len(df)), of_good=total,
                kept_ids=[int(m) for m in df["movie_id"].to_numpy()[keep]] if "movie_id" in df and lim else [])


def nan_to_none(v):
    """JSON-safe numbers (NaN / inf -> None), recursively."""
    if isinstance(v, dict):
        return {k: nan_to_none(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [nan_to_none(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v
