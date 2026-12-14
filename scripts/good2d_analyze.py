# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The analysis of scripts/good2d_eval.py's per-run feature files (truth rule and feature list as fixed
there): per-feature AUCs per data-set group, small models (L2 logistic regression, boosted stumps; numpy only)
left out one group at a time, and the F1 of their kept particles against autoselect.auto_classes'.

    good2d_eval.py analyze out/*.npz --json OUT.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from good2d_eval import FEATURES, GOOD_FRAC  # noqa: E402

GROUPS = ("class", "image", "meta", "xtalk")
MODEL_SETS = {                                  # fixed with the protocol
    "class+image": ("class", "image"),
    "+meta": ("class", "image", "meta"),
    "+xtalk": ("class", "image", "xtalk"),
    "+meta+xtalk": ("class", "image", "meta", "xtalk"),
}
LAMBDA, ROUNDS, SHRINK, CLIP = 1.0, 100, 0.1, 5.0
TGRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


# ------------------------------------------------------------------------------------------------ data
def _rz(v, ok):
    v = np.asarray(v, np.float64)
    m = ok & np.isfinite(v)
    out = np.full(len(v), np.nan)
    if m.sum() < 3:
        return out
    med = np.median(v[m])
    mad = 1.4826 * np.median(np.abs(v[m] - med))
    if mad <= 0:
        mad = v[m].std()
    if mad <= 0:
        return np.where(np.isfinite(v), 0.0, np.nan)
    return (v - med) / mad


def _p90_cut(rate, n):
    ok = np.isfinite(rate) & (n > 0)
    if not ok.any():
        return np.nan
    r, w = rate[ok], n[ok]
    o = np.argsort(r)
    cw = np.cumsum(w[o]) / w.sum()
    return GOOD_FRAC * float(r[o][min(np.searchsorted(cw, 0.9), len(o) - 1)])


def ref_run(run, names=()):
    """The reference run whose class rates set a run's good cut (panel runs carry their cut): a pooled set's pool
    run; a benchmark project's blob own run (runs are named <project>_<arm>_<op>); else the run itself."""
    if run.startswith("pool_"):
        return f"pool_{run.split('_')[1]}_pool"
    parts = run.split("_")
    for i in range(len(parts) - 1, 0, -1):
        cand = "_".join(parts[:i]) + "_blob_own"
        if cand in names:
            return cand
    return run


def load(files, page_labels=None, page_truth=None, groups=None):
    """groups: {set: group} merges sets into one leave-out group (one sample in several projects)."""
    gmap = json.load(open(groups)) if groups else {}
    runs = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        d = {k: z[k] for k in z.files if k not in ("images", "sim")}
        for k in ("set", "run", "user_select", "project", "job", "pick", "pick_type", "extract"):
            if k in d:
                d[k] = str(d[k])
        for k in ("has_pair", "has_user"):
            d[k] = bool(d[k]) if k in d else False
        d["source"] = os.path.basename(f).split("_")[0]
        d["set"] = gmap.get(d["set"], d["set"])
        runs.append(d)
    by = {r["run"]: r for r in runs}
    for r in runs:
        c = float(r["cut"]) if np.isfinite(float(r["cut"])) else np.nan
        if not np.isfinite(c) and int(r.get("refs", 0)) > 0:
            ref = by.get(ref_run(r["run"], by), r)
            c = _p90_cut(ref["rate"], ref["n"])
            r["cut_from"] = ref["run"]
        r["cut_used"] = c
        r["good"] = np.isfinite(r["rate"]) & (r["rate"] >= c) if np.isfinite(c) else np.zeros(len(r["n"]), bool)
        r["has_ref"] = bool(np.isfinite(c) and int(r.get("refs", 0)) > 0 and r["particles_on"] > 0)
        el = r["eligible"].astype(bool)
        r["Z"] = {k: _rz(r["f_" + k], el) for k in FEATURES}
    if page_labels:                                        # our labels on the labelling page
        src = {}                                           # page run -> collected run (anonymous ids: the same)
        for t in (page_truth or "").split(","):
            if t:
                src.update({k: v["source_run"] for k, v in json.load(open(t))["runs"].items() if "source_run" in v})
        for x in json.load(open(page_labels)):
            r = by.get(src.get(x["run"], x["run"]))
            if r is None:
                continue
            if "page_good" not in r:
                r["page_good"], r["page_mask"] = np.zeros(len(r["n"]), bool), np.zeros(len(r["n"]), bool)
                r["page_label"] = np.array(["none"] * len(r["n"]), object)
            k = int(x["cls"]) - 1
            r["page_label"][k] = x["label"]
            r["page_good"][k] = x["label"] == "good"
            r["page_mask"][k] = x["label"] in ("good", "bad")
    return runs


# ------------------------------------------------------------------------------------------------ AUC
def auc(score, y):
    ok = np.isfinite(score)
    s, y = score[ok], y[ok].astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 < 1 or n0 < 1:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def label_of(r, src):
    """ref: the reference truth; user: our Select; page: our labels on the labelling page."""
    if src == "ref":
        return r["good"]
    if src == "page":
        return r["page_good"]
    return r["user_keep"].astype(bool)


def has_label(r, src):
    if src == "ref":
        return r["has_ref"]
    if src == "page":
        return "page_good" in r
    return r["has_user"]


def lmask(r, src):
    """The classes a label source judges (page: good or bad; unsure and unlabelled classes are left out)."""
    if src == "page":
        return r["page_mask"]
    return np.ones(len(r["n"]), bool)


def feature_aucs(runs, src):
    groups = sorted({r["set"] for r in runs if has_label(r, src)})
    out = {}
    for k in FEATURES:
        row = {}
        for g in groups:
            rs = [r for r in runs if r["set"] == g and has_label(r, src)]
            ms = [r["eligible"].astype(bool) & lmask(r, src) for r in rs]
            y = np.concatenate([label_of(r, src)[m] for r, m in zip(rs, ms)])
            if y.sum() < 3 or (~y).sum() < 3:
                continue
            z = np.concatenate([r["Z"][k][m] for r, m in zip(rs, ms)])
            a = np.concatenate([r["f_" + k][m] for r, m in zip(rs, ms)])
            if np.isfinite(z).sum() < 6:
                continue
            row[g] = dict(z=round(auc(z, y), 3), abs=round(auc(a, y), 3) if np.isfinite(a).sum() >= 6 else None)
        v = np.array([x["z"] for x in row.values() if x["z"] is not None and np.isfinite(x["z"])])
        if not len(v):
            out[k] = dict(group=FEATURES[k], groups=0)
            continue
        med = float(np.median(v))
        same = float(np.mean(np.sign(v - 0.5) == np.sign(med - 0.5))) if med != 0.5 else 0.0
        va = np.array([x["abs"] for x in row.values() if x["abs"] is not None and np.isfinite(x["abs"])])
        out[k] = dict(group=FEATURES[k], groups=len(v), median_auc=round(med, 3), consistent=round(same, 3),
                      min=round(float(v.min()), 3), max=round(float(v.max()), 3),
                      median_auc_abs=round(float(np.median(va)), 3) if len(va) else None, per_group=row)
    return out


# ------------------------------------------------------------------------------------------------ models
def design(runs, feats, src):
    X, y, w, rid, g = [], [], [], [], []
    for i, r in enumerate(runs):
        if not has_label(r, src):
            continue
        el = r["eligible"].astype(bool) & lmask(r, src)
        if el.sum() < 2:
            continue
        M = np.stack([r["Z"][k][el] for k in feats], 1)
        X.append(np.clip(np.nan_to_num(M, nan=0.0), -CLIP, CLIP))
        y.append(label_of(r, src)[el])
        rid.append(np.full(el.sum(), i))
        g.append(np.array([r["set"]] * el.sum()))
    X, y, rid, g = np.concatenate(X), np.concatenate(y).astype(float), np.concatenate(rid), np.concatenate(g)
    # groups equal, runs equal within a group, classes equal within a run; mean weight 1
    for gg in np.unique(g):
        m = g == gg
        runs_g = np.unique(rid[m])
        for rr in runs_g:
            mr = rid == rr
            w.append((mr, 1.0 / (len(runs_g) * mr.sum())))
    W = np.zeros(len(y))
    for mr, v in w:
        W[mr] = v
    W *= len(y) / W.sum()
    return X, y, W, rid, g


def logreg_fit(X, y, W, lam=LAMBDA, iters=50):
    Xb = np.c_[X, np.ones(len(X))]
    b = np.zeros(Xb.shape[1])
    P = np.eye(Xb.shape[1]) * lam
    P[-1, -1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ b, -30, 30)))
        gr = Xb.T @ (W * (p - y)) + P @ b
        H = (Xb * (W * p * (1 - p))[:, None]).T @ Xb + P + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, gr)
        b -= step
        if np.abs(step).max() < 1e-7:
            break
    return b


def logreg_pred(b, X):
    return 1 / (1 + np.exp(-np.clip(np.c_[X, np.ones(len(X))] @ b, -30, 30)))


def stumps_fit(X, y, W, rounds=ROUNDS, shrink=SHRINK, nq=16):
    f0 = np.log((np.sum(W * y) + 1) / (np.sum(W * (1 - y)) + 1))
    F = np.full(len(y), f0)
    qs = [np.unique(np.quantile(X[:, j], np.linspace(0.05, 0.95, nq))) for j in range(X.shape[1])]
    model = []
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-F))
        g, h = W * (y - p), W * p * (1 - p) + 1e-12
        best = None
        for j in range(X.shape[1]):
            for t in qs[j]:
                L = X[:, j] <= t
                gl, hl, gr, hr = g[L].sum(), h[L].sum(), g[~L].sum(), h[~L].sum()
                gain = gl * gl / (hl + 1) + gr * gr / (hr + 1)
                if best is None or gain > best[0]:
                    best = (gain, j, t, gl / (hl + 1), gr / (hr + 1))
        _, j, t, vl, vr = best
        model.append((j, t, shrink * vl, shrink * vr))
        F += np.where(X[:, j] <= t, shrink * vl, shrink * vr)
    return f0, model


def stumps_pred(m, X):
    f0, model = m
    F = np.full(len(X), f0)
    for j, t, vl, vr in model:
        F += np.where(X[:, j] <= t, vl, vr)
    return 1 / (1 + np.exp(-F))


def run_f1(r, keep_el, src):
    """F1 of the kept particles (eligible classes kept) against the label-good classes' particles."""
    el = r["eligible"].astype(bool)
    lm = lmask(r, src)                                     # (page labels: unsure classes count on neither side)
    if len(keep_el) != el.sum() and len(keep_el) == (el & lm).sum():
        el = el & lm                                       # (a decision on the labelled eligible classes only)
    keep = np.zeros(len(el), bool)
    keep[el] = keep_el
    good = label_of(r, src) & lm
    keep = keep & lm
    n = r["n"].astype(float)
    tp = n[keep & good].sum()
    if n[good].sum() <= 0:
        return np.nan
    p = tp / max(n[keep].sum(), 1e-9)
    rc = tp / n[good].sum()
    return 0.0 if tp <= 0 else float(2 * p * rc / (p + rc))


def mean_group_f1(runs, idx, probs, t, src):
    by = {}
    for i, p in zip(idx, probs):
        f = run_f1(runs[i], p >= t, src)
        if np.isfinite(f):
            by.setdefault(runs[i]["set"], []).append(f)
    return float(np.mean([np.mean(v) for v in by.values()])) if by else np.nan


def loso(runs, feats, src, kind, train_src=None, eval_runs=None):
    """Leave one group out: per held-out group, mean F1 over its runs (model and auto_classes)."""
    train_src = train_src or src
    X, y, W, rid, g = design(runs, feats, train_src)
    target = eval_runs if eval_runs is not None else sorted({r["set"] for r in runs if has_label(r, src)})
    out = {}
    for gg in target:
        tr = g != gg
        if tr.sum() < 20 or len(np.unique(y[tr])) < 2:
            continue
        if kind == "logreg":
            m = logreg_fit(X[tr], y[tr], W[tr])
            pred = lambda A: logreg_pred(m, A)  # noqa: E731
        else:
            m = stumps_fit(X[tr], y[tr], W[tr])
            pred = lambda A: stumps_pred(m, A)  # noqa: E731
        # threshold on the training groups
        ptr = pred(X[tr])
        per_run = {}
        for i in np.unique(rid[tr]):
            per_run[i] = ptr[rid[tr] == i]
        best_t, best_f = 0.5, -1
        for t in TGRID:
            by = {}
            for i, p in per_run.items():
                f = run_f1(runs[i], p >= t, train_src)
                if np.isfinite(f):
                    by.setdefault(runs[i]["set"], []).append(f)
            f = np.mean([np.mean(v) for v in by.values()]) if by else -1
            if f > best_f:
                best_f, best_t = f, t
        fm, fa, nr, am, aa = [], [], 0, [], []
        for i, r in enumerate(runs):
            if r["set"] != gg or not has_label(r, src):
                continue
            el = r["eligible"].astype(bool)
            if el.sum() < 2:
                continue
            M = np.clip(np.nan_to_num(np.stack([r["Z"][k][el] for k in feats], 1), nan=0.0), -CLIP, CLIP)
            pm = pred(M)
            f1m = run_f1(r, pm >= best_t, src)
            f1a = run_f1(r, r["auto_keep"].astype(bool)[el], src)
            lm = lmask(r, src)[el]                       # ranking alone (post hoc): AUC of P(good) / auto's score
            yl = label_of(r, src)[el][lm]
            if 0 < yl.sum() < len(yl):
                am.append(auc(pm[lm], yl))
                sa = r["auto_score"][el][lm]
                aa.append(auc(np.where(np.isfinite(sa), sa, -1e9), yl))
            if np.isfinite(f1m) and np.isfinite(f1a):
                fm.append(f1m)
                fa.append(f1a)
                nr += 1
        if nr:
            out[gg] = dict(model=round(float(np.mean(fm)), 4), auto=round(float(np.mean(fa)), 4),
                           diff=round(float(np.mean(fm) - np.mean(fa)), 4), runs=nr, threshold=float(best_t),
                           rank_auc_model=round(float(np.mean(am)), 3) if am else None,
                           rank_auc_auto=round(float(np.mean(aa)), 3) if aa else None)
    d = np.array([v["diff"] for v in out.values()])
    ra = [(v["rank_auc_model"], v["rank_auc_auto"]) for v in out.values() if v.get("rank_auc_model") is not None]
    verdict = dict(rank_auc_model=round(float(np.median([x[0] for x in ra])), 3) if ra else None,
                   rank_auc_auto=round(float(np.median([x[1] for x in ra])), 3) if ra else None,
                   rank_better=int(sum(x[0] > x[1] for x in ra)), rank_groups=len(ra),groups=len(d), better=int((d > 0).sum()), worse_by_more_than_02=int((d < -0.02).sum()),
                   worst=round(float(d.min()), 4) if len(d) else None, mean_diff=round(float(d.mean()), 4) if len(d) else None,
                   passes=bool(len(d) and (d >= -0.02).all() and (d > 0).sum() > len(d) / 2))
    return dict(per_group=out, verdict=verdict)


# ------------------------------------------------------------------------------------------------ cut rules
CUT_RULES = ("auto", "fixed", "otsu", "anchor", "prior", "fewshot", "fewshot_user")
FEW_K, FEW_REPS, FEW_SIGMA = 6, 20, 2.0          # few-shot: classes the user labels, repeats, prior sd of the offset
ANCHOR_Q = 0.25                                  # anchor: cut at this quantile of P over auto_classes' kept classes


def _otsu_keep(v, w):
    o = np.argsort(v)
    vs, ws = v[o], w[o]
    best, th = -1.0, vs[0] - 1
    for i in range(1, len(vs)):
        w0, w1 = ws[:i].sum(), ws[i:].sum()
        if w0 <= 0 or w1 <= 0:
            continue
        b = w0 * w1 * (np.average(vs[:i], weights=ws[:i]) - np.average(vs[i:], weights=ws[i:])) ** 2
        if b > best:
            best, th = b, (vs[i - 1] + vs[i]) / 2
    return v > th


def _prior_adjust(p, pi_tr, iters=100):
    """Saerens et al. (2002): the run's own prior by EM on the posteriors; posteriors re-weighted to it."""
    pi = pi_tr
    for _ in range(iters):
        a, b = pi / pi_tr * p, (1 - pi) / (1 - pi_tr) * (1 - p)
        q = a / np.maximum(a + b, 1e-12)
        new = float(np.clip(q.mean(), 1e-3, 1 - 1e-3))
        if abs(new - pi) < 1e-6:
            break
        pi = new
    return q


def _offset_fit(l, y, sigma=FEW_SIGMA):
    d = 0.0
    for _ in range(30):
        p = 1 / (1 + np.exp(-(l + d)))
        g = (y - p).sum() - d / sigma ** 2
        h = (p * (1 - p)).sum() + 1 / sigma ** 2
        d += g / h
    return d


def cut_rules(runs, feats, src, train_src="ref", seed=0):
    """Per held-out group: F1 of each cut rule on the logistic model's P(good) (trained on train_src labels of the
    other groups), against the src labels; auto = autoselect.auto_classes."""
    X, y, W, rid, g = design(runs, feats, train_src)
    rng = np.random.default_rng(seed)
    out, detail = {}, []
    for gg in sorted({r["set"] for r in runs if has_label(r, src)}):
        tr = g != gg
        if tr.sum() < 20 or len(np.unique(y[tr])) < 2:
            continue
        b = logreg_fit(X[tr], y[tr], W[tr])
        ptr = logreg_pred(b, X[tr])
        best_t, best_f = 0.5, -1
        for t in TGRID:
            by = {}
            for i in np.unique(rid[tr]):
                f = run_f1(runs[i], ptr[rid[tr] == i] >= t, train_src)
                if np.isfinite(f):
                    by.setdefault(runs[i]["set"], []).append(f)
            f = np.mean([np.mean(v) for v in by.values()]) if by else -1
            if f > best_f:
                best_f, best_t = f, t
        pi_tr = float(np.average(y[tr], weights=W[tr]))
        f1 = {k: [] for k in CUT_RULES}
        for r in runs:
            if r["set"] != gg or not has_label(r, src):
                continue
            el = r["eligible"].astype(bool)
            if el.sum() < 2 or not label_of(r, src)[lmask(r, src)].any():
                continue
            M = np.clip(np.nan_to_num(np.stack([r["Z"][k][el] for k in feats], 1), nan=0.0), -CLIP, CLIP)
            p = logreg_pred(b, M)
            lg = np.log(np.maximum(p, 1e-9) / np.maximum(1 - p, 1e-9))
            auto = r["auto_keep"].astype(bool)[el]
            keeps = dict(auto=auto, fixed=p >= best_t, otsu=_otsu_keep(lg, r["n"][el].astype(float)),
                         anchor=(p >= np.quantile(p[auto], ANCHOR_Q)) if auto.any() else p >= best_t,
                         prior=_prior_adjust(p, pi_tr) >= 0.5)
            for k, v in keeps.items():
                f1[k].append(run_f1(r, v, src))
            lab = (lmask(r, src) & np.ones(len(el), bool))[el]
            yy = label_of(r, src)[el]
            cand = np.flatnonzero(lab)
            fs = []
            for _ in range(FEW_REPS):                      # the user labels FEW_K classes at random
                pick = rng.choice(cand, size=min(FEW_K, len(cand)), replace=False)
                d = _offset_fit(lg[pick], yy[pick].astype(float))
                kp = (lg + d) >= 0
                kp[pick] = yy[pick]
                fs.append(run_f1(r, kp, src))
            f1["fewshot"].append(float(np.mean(fs)))
            # as a user would: the 3 largest classes we labelled good and the 3 largest we labelled bad
            n_el = r["n"][el].astype(float)
            gi = [i for i in cand[np.argsort(-n_el[cand])] if yy[i]][:FEW_K // 2]
            bi = [i for i in cand[np.argsort(-n_el[cand])] if not yy[i]][:FEW_K // 2]
            pick = np.array(gi + bi, int)
            d = _offset_fit(lg[pick], yy[pick].astype(float)) if len(pick) else 0.0
            kp = (lg + d) >= 0
            kp[pick] = yy[pick]
            f1["fewshot_user"].append(run_f1(r, kp, src))
            detail.append(dict(run=r["run"], group=gg, classes=int(el.sum()), labelled=int(lab.sum()),
                               good=int((yy & lab).sum()),
                               **{k: round(float(f1[k][-1]), 4) for k in CUT_RULES}))
        if f1["auto"]:
            out[gg] = {k: round(float(np.mean(v)), 4) for k, v in f1.items()}
            out[gg]["runs"] = len(f1["auto"])
    verdict = {}
    for k in CUT_RULES[1:]:
        d = np.array([v[k] - v["auto"] for v in out.values()])
        verdict[k] = dict(groups=len(d), better=int((d > 0).sum()), worse_by_more_than_02=int((d < -0.02).sum()),
                          worst=round(float(d.min()), 4) if len(d) else None,
                          mean_f1=round(float(np.mean([v[k] for v in out.values()])), 4) if out else None,
                          mean_diff=round(float(d.mean()), 4) if len(d) else None,
                          passes=bool(len(d) and (d >= -0.02).all() and (d > 0).sum() > len(d) / 2))
    verdict["auto_mean_f1"] = round(float(np.mean([v["auto"] for v in out.values()])), 4) if out else None
    for k in ("fewshot", "fewshot_user"):                      # per run (amendment 3: <= 10 % worse by > .05)
        dr = np.array([x[k] - x["auto"] for x in detail if np.isfinite(x[k]) and np.isfinite(x["auto"])])
        if len(dr):
            verdict[k].update(runs=len(dr), runs_better=int((dr > 0).sum()),
                              runs_worse_by_more_than_05=int((dr < -0.05).sum()),
                              runs_ok=bool((dr < -0.05).mean() <= 0.10))
            if src == "page":                                  # amendment 3's acceptance: groups and runs both
                verdict[k]["passes"] = bool(verdict[k]["passes"] and verdict[k]["runs_ok"])
    return dict(per_group=out, verdict=verdict, per_run=detail)


# ------------------------------------------------------------------------------------------------ amendment 4
NONE_P = 0.1                                      # keep none: the run's largest P(good) below this


def _gallery_labels(r, el_idx, k=FEW_K):
    """The first k eligible classes by particle count that we labelled good or bad (unsure skipped)."""
    o = el_idx[np.argsort(-r["n"][el_idx], kind="stable")]
    pick = [i for i in o if r["page_mask"][i]][:k]
    return np.array(pick, int)


def _hybrid(auto, lg, pick, ylab):
    """auto's choice, changed only as far as the labelled contradictions require (indices within the eligible set)."""
    keep = auto.copy()
    good_dropped = [i for i, y in zip(pick, ylab) if y and not auto[i]]
    bad_kept = [i for i, y in zip(pick, ylab) if not y and auto[i]]
    if bad_kept:
        hi = max(lg[i] for i in bad_kept)
        keep &= ~(auto & (lg <= hi))
    if good_dropped:
        lo = min(lg[i] for i in good_dropped)
        keep |= (~auto) & (lg >= lo)
    keep[pick] = ylab
    return keep


def _offset_keep(lg, pick, ylab):
    d = _offset_fit(lg[pick], ylab.astype(float)) if len(pick) else 0.0
    kp = (lg + d) >= 0
    kp[pick] = ylab
    return kp


def _edits_topk(lg, y):
    """Fewest flips (over labelled classes) from 'keep the top k by score' to the labels y, over k; and that k."""
    o = np.argsort(-lg, kind="stable")
    ys = y[o]
    best = (len(y) + 1, 0)
    for k in range(len(y) + 1):
        e = int((~ys[:k]).sum() + ys[k:].sum())
        if e < best[0]:
            best = (e, k)
    return best


def amend4(runs, feats, src="page"):
    """Per held-out group (model trained on src labels of the other groups): hybrid / fewshot-real with keep-none,
    the 3 + 3 hybrid, auto; F1 per run on runs with good classes, keep-none correctness on runs without; edits."""
    X, y, W, rid, g = design(runs, feats, src)
    rules = ("auto", "hybrid_real", "hybrid_33", "fewshot_real", "hybrid_real_none", "fewshot_real_none")
    per_run, none_runs, edits = [], [], []
    for gg in sorted({r["set"] for r in runs if has_label(r, src)}):
        tr = g != gg
        if tr.sum() < 20 or len(np.unique(y[tr])) < 2:
            continue
        b = logreg_fit(X[tr], y[tr], W[tr])
        for r in runs:
            if r["set"] != gg or not has_label(r, src):
                continue
            el = r["eligible"].astype(bool)
            eli = np.flatnonzero(el)
            if len(eli) < 2:
                continue
            M = np.clip(np.nan_to_num(np.stack([r["Z"][k][el] for k in feats], 1), nan=0.0), -CLIP, CLIP)
            p = logreg_pred(b, M)
            lg = np.log(np.maximum(p, 1e-9) / np.maximum(1 - p, 1e-9))
            auto = r["auto_keep"].astype(bool)[el]
            yy = r["page_good"][el]
            lab = r["page_mask"][el]
            pos = {c: j for j, c in enumerate(eli)}
            pick_real = np.array([pos[c] for c in _gallery_labels(r, eli)], int)
            n_el = r["n"][el].astype(float)
            cand = np.flatnonzero(lab)
            gi = [i for i in cand[np.argsort(-n_el[cand])] if yy[i]][:FEW_K // 2]
            bi = [i for i in cand[np.argsort(-n_el[cand])] if not yy[i]][:FEW_K // 2]
            pick33 = np.array(gi + bi, int)
            yr = yy[pick_real]
            none = (len(pick_real) and not yr.any()) or p.max() < NONE_P
            keeps = dict(auto=auto, hybrid_real=_hybrid(auto, lg, pick_real, yr),
                         hybrid_33=_hybrid(auto, lg, pick33, yy[pick33]), fewshot_real=_offset_keep(lg, pick_real, yr))
            keeps["hybrid_real_none"] = np.zeros_like(auto) if none else keeps["hybrid_real"]
            keeps["fewshot_real_none"] = np.zeros_like(auto) if none else keeps["fewshot_real"]
            if not yy[lab].any():                         # we rejected the whole run
                none_runs.append(dict(run=r["run"], group=gg, proposes_none=bool(none),
                                      auto_keeps=int(auto.sum()),
                                      auto_share=round(float(n_el[auto].sum() / max(n_el.sum(), 1)), 3)))
                continue
            row = dict(run=r["run"], group=gg, labelled=int(lab.sum()), good=int((yy & lab).sum()),
                       none_proposed=bool(none),
                       contradictions=int((yr != auto[pick_real]).sum()) if len(pick_real) else 0)
            for k in rules:
                row[k] = round(float(run_f1(r, keeps[k], src)), 4)
            per_run.append(row)
            # ranking only: edits over the labelled classes
            e_top, k_top = _edits_topk(lg[lab], yy[lab])
            edits.append(dict(run=r["run"], group=gg, labelled=int(lab.sum()), good=int((yy & lab).sum()),
                              edits_topk=e_top, k=k_top, edits_auto=int((auto[lab] != yy[lab]).sum())))
    groups = {}
    for x in per_run:
        groups.setdefault(x["group"], []).append(x)
    per_group = {gg: {k: round(float(np.mean([x[k] for x in xs])), 4) for k in rules} | {"runs": len(xs)}
                 for gg, xs in groups.items()}
    verdict = {}
    for k in rules[1:]:
        d = np.array([v[k] - v["auto"] for v in per_group.values()])
        dr = np.array([x[k] - x["auto"] for x in per_run])
        verdict[k] = dict(groups=len(d), better=int((d > 0).sum()), worse_by_more_than_02=int((d < -0.02).sum()),
                          worst=round(float(d.min()), 4), mean_f1=round(float(np.mean([v[k] for v in per_group.values()])), 4),
                          runs=len(dr), runs_better=int((dr > 0).sum()), runs_equal=int((dr == 0).sum()),
                          runs_worse_by_more_than_05=int((dr < -0.05).sum()),
                          passes=bool((d >= -0.02).all() and (d > 0).sum() > len(d) / 2 and (dr < -0.05).mean() <= 0.10))
    verdict["auto_mean_f1"] = round(float(np.mean([v["auto"] for v in per_group.values()])), 4)
    ed = dict(runs=len(edits), median_edits_topk=float(np.median([x["edits_topk"] for x in edits])),
              median_edits_auto=float(np.median([x["edits_auto"] for x in edits])),
              mean_edits_topk=round(float(np.mean([x["edits_topk"] for x in edits])), 2),
              mean_edits_auto=round(float(np.mean([x["edits_auto"] for x in edits])), 2),
              runs_topk_fewer=int(sum(x["edits_topk"] < x["edits_auto"] for x in edits)),
              runs_auto_fewer=int(sum(x["edits_topk"] > x["edits_auto"] for x in edits)))
    nn = dict(runs=len(none_runs), proposes_none=int(sum(x["proposes_none"] for x in none_runs)),
              auto_keeps_none=int(sum(x["auto_keeps"] == 0 for x in none_runs)),
              false_none_on_good_runs=int(sum(x["none_proposed"] for x in per_run)))
    return dict(per_group=per_group, per_run=per_run, verdict=verdict, keep_none=nn, none_runs=none_runs,
                edits=edits, edits_summary=ed)


def train_shipped(runs, out_path):
    """The shipped class-quality model (celeris/data/class_quality.json): the class+image logistic model trained on
    every reference label and every one of our page labels (each source half the weight)."""
    feats = [k for k in FEATURES if FEATURES[k] in ("class", "image")]
    Xr, yr, Wr, _, gr = design(runs, feats, "ref")
    Xp, yp, Wp, _, gp = design(runs, feats, "page")
    X, y = np.concatenate([Xr, Xp]), np.concatenate([yr, yp])
    W = np.concatenate([Wr / Wr.sum(), Wp / Wp.sum()])
    W *= len(y) / W.sum()
    b = logreg_fit(X, y, W)
    model = dict(version=1, kind="logistic regression on per-run robust z-scores of class features",
                 features=feats, weights={k: round(float(v), 6) for k, v in zip(feats, b[:-1])},
                 intercept=round(float(b[-1]), 6), clip=CLIP, lam=LAMBDA,
                 trained=dict(reference_labels=dict(groups=int(len(np.unique(gr))), classes=int(len(yr)),
                                                    good=int(yr.sum())),
                              expert_labels=dict(groups=int(len(np.unique(gp))), classes=int(len(yp)), good=int(yp.sum())),
                              record="Class-quality classifier calibration"))
    with open(out_path, "w") as f:
        json.dump(model, f, indent=1)
    return model


def eval_shipped(runs):
    """The shipped recipe (train_shipped: reference + our labels, half the weight each) left out one sample group
    at a time, judged by our page labels: per run the AUC of P(good) over the eligible classes we labelled, and
    the edits to our selection from the best top-k by score and from auto_classes' set."""
    feats = [k for k in FEATURES if FEATURES[k] in ("class", "image")]
    Xr, yr, Wr, _, gr = design(runs, feats, "ref")
    Xp, yp, Wp, _, gp = design(runs, feats, "page")
    rows, per_group = [], {}
    for gg in sorted(set(gp)):
        tr_r, tr_p = gr != gg, gp != gg
        X = np.concatenate([Xr[tr_r], Xp[tr_p]])
        y = np.concatenate([yr[tr_r], yp[tr_p]])
        W = np.concatenate([Wr[tr_r] / Wr[tr_r].sum(), Wp[tr_p] / Wp[tr_p].sum()])
        b = logreg_fit(X, y, W * len(y) / W.sum())
        for r in runs:
            if r["set"] != gg or not has_label(r, "page"):
                continue
            el = r["eligible"].astype(bool)
            lab = (r["page_mask"] & el)
            if lab.sum() < 2:
                continue
            M = np.clip(np.nan_to_num(np.stack([r["Z"][k][lab] for k in feats], 1), nan=0.0), -CLIP, CLIP)
            p = logreg_pred(b, M)
            yy = r["page_good"][lab]
            row = dict(run=r["run"], group=gg, labelled=int(lab.sum()), good=int(yy.sum()))
            if 0 < yy.sum() < len(yy):
                row["auc"] = round(auc(p, yy), 4)
            if yy.any():
                lg = np.log(np.maximum(p, 1e-9) / np.maximum(1 - p, 1e-9))
                row["edits_topk"] = _edits_topk(lg, yy)[0]
                row["edits_auto"] = int((r["auto_keep"].astype(bool)[lab] != yy).sum())
            rows.append(row)
            per_group.setdefault(gg, []).append(row)
    ga = [np.mean([x["auc"] for x in v if "auc" in x]) for v in per_group.values() if any("auc" in x for x in v)]
    e = [x for x in rows if "edits_topk" in x]
    t, a_ = np.array([x["edits_topk"] for x in e]), np.array([x["edits_auto"] for x in e])
    return dict(recipe="reference + our page labels, half the weight each; each sample group left out of both",
                groups_with_auc=len(ga), median_group_mean_auc=round(float(np.median(ga)), 4),
                runs_with_good=len(e), edits_topk=dict(median=float(np.median(t)), p90=float(np.percentile(t, 90)),
                                                       mean=round(float(t.mean()), 2)),
                edits_auto=dict(median=float(np.median(a_)), p90=float(np.percentile(a_, 90)),
                                mean=round(float(a_.mean()), 2)),
                topk_fewer=int((t < a_).sum()), topk_more=int((t > a_).sum()), per_run=rows)


def _agree(a, b):
    po = float((a == b).mean())
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return round(po, 3), (round((po - pe) / (1 - pe), 3) if pe < 1 else None)


def consistency(runs, other="user"):
    """Our page labels (now) against another label of the same classes (our earlier Select, or the
    reference): per run agreement / kappa / particle F1 of now against then, and per feature the AUC of "now good"
    among the classes the other label kept and among those it left out."""
    rows, pooled = [], {"kept": [], "left": []}
    for r in runs:
        if not has_label(r, "page") or not has_label(r, other):
            continue
        m = r["eligible"].astype(bool) & r["page_mask"]
        if m.sum() < 3:
            continue
        now, then = r["page_good"][m], label_of(r, other)[m]
        n = r["n"][m].astype(float)
        ag, ka = _agree(now, then)
        tp = n[now & then].sum()
        f1 = 0.0 if tp <= 0 else 2 * tp / (n[now].sum() + n[then].sum())
        rows.append(dict(run=r["run"], group=r["set"], classes=int(m.sum()), now_good=int(now.sum()),
                         then_good=int(then.sum()), agree=ag, kappa=ka, f1_particles=round(float(f1), 3),
                         now_good_then_not=int((now & ~then).sum()), then_good_now_not=int((then & ~now).sum())))
        for key, sel in (("kept", then), ("left", ~then)):
            pooled[key].append((r, np.flatnonzero(m)[sel], now[sel]))
    feats = {}
    for key, items in pooled.items():
        y = np.concatenate([x[2] for x in items]) if items else np.zeros(0, bool)
        if y.sum() < 3 or (~y).sum() < 3:
            continue
        for k in FEATURES:
            z = np.concatenate([x[0]["Z"][k][x[1]] for x in items])
            if np.isfinite(z).sum() >= 6:
                feats.setdefault(k, {})[key] = round(auc(z, y), 3)
        feats.setdefault("_n", {})[key] = dict(now_good=int(y.sum()), now_bad=int((~y).sum()))
    a = np.array([x["agree"] for x in rows])
    return dict(per_run=rows, median_agree=round(float(np.median(a)), 3) if len(a) else None,
                pooled_agree=round(float(np.mean(np.concatenate([np.full(x["classes"], x["agree"]) for x in rows]))), 3)
                if rows else None, feature_auc_now_good=feats)


def amend3(a, runs):
    """Amendment 3: our labels on every page run as the label source."""
    from public_record import public_arguments
    rec = dict(arguments=public_arguments(a), amendment=3, inventory={})
    for r in runs:
        if not has_label(r, "page"):
            continue
        g = rec["inventory"].setdefault(r["set"], dict(runs=0, good=0, bad=0))
        g["runs"] += 1
        g["good"] += int(r["page_good"].sum())
        g["bad"] += int((r["page_mask"] & ~r["page_good"]).sum())
    rec["auc"] = feature_aucs(runs, "page")
    feats_all = {name: [k for k in FEATURES if FEATURES[k] in grp and k != "stability"]
                 for name, grp in MODEL_SETS.items()}
    rec["models"], rec["cut_rules"] = {}, {}
    for name in ("class+image", "+meta+xtalk"):
        print("amend3", name, flush=True)
        rec["models"][f"page:{name}:logreg"] = loso(runs, feats_all[name], "page", "logreg")
        rec["cut_rules"][f"page:{name}"] = cut_rules(runs, feats_all[name], "page", train_src="page")
    rec["coefficients"] = coefficients(runs, feats_all["+meta+xtalk"], "page")
    rec["consistency_select"] = consistency(runs, "user")
    rec["consistency_reference"] = consistency(runs, "ref")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1, default=float)
    print(json.dumps(dict(inventory=rec["inventory"], models={k: v["verdict"] for k, v in rec["models"].items()},
                          cut={k: v["verdict"] for k, v in rec["cut_rules"].items()},
                          sel=dict(median=rec["consistency_select"]["median_agree"],
                                   pooled=rec["consistency_select"]["pooled_agree"]),
                          ref=dict(median=rec["consistency_reference"]["median_agree"],
                                   pooled=rec["consistency_reference"]["pooled_agree"])), indent=1, default=float))
    return rec


def coefficients(runs, feats, src):
    X, y, W, _, _ = design(runs, feats, src)
    b = logreg_fit(X, y, W)
    return {k: round(float(v), 3) for k, v in sorted(zip(feats, b[:-1]), key=lambda kv: -abs(kv[1]))}


# ------------------------------------------------------------------------------------------------ report
def analyze(a):
    runs = load(a.files, getattr(a, "page_labels", None), getattr(a, "page_truth", None), getattr(a, "groups", None))
    if getattr(a, "amend3", False):
        return amend3(a, runs)
    if getattr(a, "eval_shipped", None):
        rec = eval_shipped(runs)
        with open(a.eval_shipped, "w") as f:
            json.dump(rec, f, indent=1, default=float)
        print(json.dumps({k: v for k, v in rec.items() if k != "per_run"}, indent=1, default=float))
        return rec
    if getattr(a, "train", None):
        m = train_shipped(runs, a.train)
        print(json.dumps(m, indent=1))
        return m
    if getattr(a, "amend4", False):
        from public_record import public_arguments
        feats_all = {name: [k for k in FEATURES if FEATURES[k] in grp and k != "stability"]
                     for name, grp in MODEL_SETS.items()}
        rec = dict(arguments=public_arguments(a), amendment=4,
                   **{name: amend4(runs, feats_all[name]) for name in ("class+image", "+meta+xtalk")})
        if a.json:
            with open(a.json, "w") as f:
                json.dump(rec, f, indent=1, default=float)
        print(json.dumps({k: (dict(verdict=v["verdict"], keep_none=v["keep_none"], edits=v["edits_summary"])
                              if isinstance(v, dict) and "verdict" in v else None) for k, v in rec.items()},
                         indent=1, default=float))
        return rec
    if getattr(a, "page_only", False):
        rec = dict(page_labels=page_labels(runs, a.page_labels, a.page_truth))
        print(json.dumps(rec, indent=1))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(rec, f, indent=1, default=float)
        return rec
    from public_record import public_arguments
    rec = dict(arguments=public_arguments(a), runs=len(runs), features=FEATURES, model_sets={k: list(v) for k, v in MODEL_SETS.items()})
    rec["inventory"] = {}
    for r in runs:
        g = rec["inventory"].setdefault(r["set"], dict(runs=0, classes=0, eligible=0, ref_runs=0, user_runs=0,
                                                       good=0, sources=[]))
        el = r["eligible"].astype(bool)
        g["runs"] += 1
        g["classes"] += int((r["n"] > 0).sum())
        g["eligible"] += int(el.sum())
        g["ref_runs"] += int(r["has_ref"])
        g["user_runs"] += int(r["has_user"])
        g["good"] += int((r["good"] & el).sum()) if r["has_ref"] else 0
        if r["source"] not in g["sources"]:
            g["sources"].append(r["source"])
    # real particles below the cut: particle-weighted rate of the good and the bad classes per group
    rec["rates"] = {}
    for gg in sorted({r["set"] for r in runs if r["has_ref"]}):
        rs = [r for r in runs if r["set"] == gg and r["has_ref"]]
        th = sum(float(r["truth_hits"][r["good"]].sum()) for r in rs)
        tn = sum(float(r["truth_n"][r["good"]].sum()) for r in rs)
        bh = sum(float(r["truth_hits"][~r["good"]].sum()) for r in rs)
        bn = sum(float(r["truth_n"][~r["good"]].sum()) for r in rs)
        rec["rates"][gg] = dict(good_rate=round(th / max(tn, 1), 3), bad_rate=round(bh / max(bn, 1), 3),
                                bad_share_of_matched=round(bh / max(bh + th, 1), 3),
                                cut=round(float(np.median([r["cut_used"] for r in rs])), 3))
    rec["auc"] = {src: feature_aucs(runs, src) for src in ("ref", "user", "page")}
    # post hoc: the picker runs alone (panel and benchmark projects; the pooled sets hold every reference particle)
    rec["auc"]["ref_picker_runs"] = feature_aucs([r for r in runs if r["source"] != "pool"], "ref")
    rec["auc"]["ref_pool_runs"] = feature_aucs([r for r in runs if r["source"] == "pool"], "ref")
    feats_all = {name: [k for k in FEATURES if FEATURES[k] in grp and k != "stability"]
                 for name, grp in MODEL_SETS.items()}
    rec["models"] = {}
    for src in ("ref", "user", "page"):
        if not any(has_label(r, src) for r in runs):
            continue
        for name, feats in feats_all.items():
            for kind in ("logreg", "stumps"):
                if src != "ref" and kind == "stumps":
                    continue
                key = f"{src}:{name}:{kind}"
                print("model", key, flush=True)
                rec["models"][key] = loso(runs, feats, src, kind)
        rec["models"][f"{src}:coefficients"] = coefficients(runs, feats_all["+meta+xtalk"], src)
    # trained on the reference labels, judged by our choices (the runs we labelled held out by group)
    owner = sorted({r["set"] for r in runs if r["has_user"]})
    for name in ("class+image", "+meta+xtalk"):
        rec["models"][f"ref->user:{name}:logreg"] = loso(runs, feats_all[name], "user", "logreg", train_src="ref",
                                                          eval_runs=owner)
        page = sorted({r["set"] for r in runs if has_label(r, "page")})
        if page:
            rec["models"][f"ref->page:{name}:logreg"] = loso(runs, feats_all[name], "page", "logreg",
                                                              train_src="ref", eval_runs=page)
    # the cut (protocol amendment 2): rules on the reference-trained model's P(good), judged by each label source
    rec["cut_rules"] = {}
    for src in ("ref", "page", "user"):
        if not any(has_label(r, src) for r in runs):
            continue
        for name in ("class+image", "+meta+xtalk"):
            print("cut rules", src, name, flush=True)
            rec["cut_rules"][f"{src}:{name}"] = cut_rules(runs, feats_all[name], src, train_src="ref")
    # stability: runs with a seed repeat only
    pr = [r for r in runs if r["has_pair"] and r["has_ref"]]
    if pr:
        base = feats_all["class+image"]
        rec["stability"] = dict(runs=len(pr), groups=len({r["set"] for r in pr}),
                                auc=feature_aucs(pr, "ref").get("stability"),
                                without=loso(pr, base, "ref", "logreg"),
                                with_=loso(pr, base + ["stability"], "ref", "logreg"))
    # our choice against the reference where both exist
    both = [r for r in runs if r["has_user"] and r["has_ref"]]
    if both:
        ag = []
        for i, r in enumerate(both):
            el = r["eligible"].astype(bool)
            u, gd = r["user_keep"].astype(bool)[el], r["good"][el]
            po = float((u == gd).mean())
            pe = u.mean() * gd.mean() + (1 - u.mean()) * (1 - gd.mean())
            ag.append(dict(run=f"{r['set']} run {i + 1}", classes=int(el.sum()), agree=round(po, 3),
                           kappa=round((po - pe) / (1 - pe), 3) if pe < 1 else None,
                           user_f1_vs_ref=round(run_f1(r, u, "ref"), 3),
                           auto_f1_vs_ref=round(run_f1(r, r["auto_keep"].astype(bool)[el], "ref"), 3),
                           auto_f1_vs_user=round(run_f1(r, r["auto_keep"].astype(bool)[el], "user"), 3)))
        rec["owner_vs_reference"] = ag
    if getattr(a, "page_labels", None):
        rec["page_labels"] = page_labels(runs, a.page_labels, a.page_truth)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1, default=float)
    _print(rec)
    return rec


def page_labels(runs, labels_path, truth_path):
    """Our labels from the labelling page (good / bad / unsure per class of an anonymous run): per run, our
    agreement with the reference truth and with auto_classes, and per feature the AUC of the classes we labelled good against those we labelled bad
    (unsure left out), absolute and as a robust z."""
    labels = json.load(open(labels_path))
    src = {k: v["source_run"] for k, v in json.load(open(truth_path))["runs"].items()}
    by = {r["run"]: r for r in runs}
    out = {}
    for run in sorted({x["run"] for x in labels}):
        r = by.get(src.get(run))
        if r is None:
            continue
        K = len(r["n"])
        lab = np.array(["none"] * K, object)
        reason = {}
        for x in labels:
            if x["run"] == run:
                lab[int(x["cls"]) - 1] = x["label"]
                if x.get("reason"):
                    reason[x["reason"]] = reason.get(x["reason"], 0) + 1
        el = r["eligible"].astype(bool)
        g, b = (lab == "good"), (lab == "bad")
        m = (g | b) & el
        ref = r["good"]
        auto = r["auto_keep"].astype(bool)
        n = r["n"].astype(float)

        def f1(keep, good):                                # over the classes we labelled good or bad (as run_f1)
            keep, good = keep & r["page_mask"], good & r["page_mask"]
            tp = n[keep & good].sum()
            if tp <= 0:
                return 0.0
            p, rc = tp / n[keep].sum(), tp / n[good].sum()
            return round(float(2 * p * rc / (p + rc)), 3)
        feats = {}
        for k in FEATURES:
            v, z = r["f_" + k][m], r["Z"][k][m]
            if np.isfinite(v).sum() >= 6:
                feats[k] = dict(abs=round(auc(v, g[m]), 3), z=round(auc(z, g[m]), 3))
        out[run] = dict(source_run=r["run"], set=r["set"], good=int(g.sum()), bad=int(b.sum()),
                        unsure=int((lab == "unsure").sum()), reasons=reason,
                        owner_good_truth_good=int((g & ref).sum()), truth_good_owner_not=int((ref & ~g).sum()),
                        truth_good_owner_bad=int((ref & b).sum()),
                        f1_owner_vs_truth=f1(g, ref), f1_auto_vs_truth=f1(auto, ref), f1_auto_vs_owner=f1(auto, g),
                        auto_keeps_owner_bad=[int(k) + 1 for k in np.flatnonzero(auto & b)],
                        auto_misses_owner_good=[int(k) + 1 for k in np.flatnonzero(~auto & g)],
                        auc_truth_rate_vs_owner=round(auc(np.nan_to_num(r["rate"][m], nan=0.0), g[m]), 3),
                        feature_auc=dict(sorted(feats.items(), key=lambda kv: -abs((kv[1]["abs"] or .5) - .5))))
    return out


def _print(rec):
    print("\ninventory:", json.dumps(rec["inventory"]))
    for src in ("ref", "user", "page"):
        print(f"\n== AUC ({src} labels): feature, group, groups, median AUC (z), consistent, range, median AUC (abs)")
        rows = sorted(((k, v) for k, v in rec["auc"][src].items() if v.get("groups")),
                      key=lambda kv: -abs(kv[1]["median_auc"] - 0.5))
        for k, v in rows:
            print(f"{k:16s} {v['group']:6s} {v['groups']:3d} {v['median_auc']:.3f} {v['consistent']:.2f} "
                  f"[{v['min']:.2f}, {v['max']:.2f}] {v['median_auc_abs']}")
    print("\n== models (leave one group out): verdict")
    for k, v in rec["models"].items():
        if "verdict" in v:
            print(k, json.dumps(v["verdict"]))
    print("\n== cut rules: per label source and feature set, each rule against auto_classes")
    for k, v in rec.get("cut_rules", {}).items():
        print(k, json.dumps(v["verdict"]))
