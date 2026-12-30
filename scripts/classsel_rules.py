# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rules for proposing classes, scored against the deposited particles (tables from `classsel_eval.py dump`).

A class is "good" (truth) when its share of particles matching a deposited particle reaches the entry's cut (half the
particle-weighted 90th percentile of the class rates). A rule's kept set is judged by
  particle precision  = kept particles in good classes / kept particles,
  particle recall     = kept particles in good classes / particles in good classes,
  hit precision       = deposited-matching share of the kept particles (a lower bound: the deposited set is partial),
  deposited recall    = deposited particles matched by the kept particles / deposited particles on those micrographs
and their F1 (particle precision, deposited recall is not used in F1).
"""
from __future__ import annotations

import numpy as np


def live_rule(c, steps=(10.0, 15.0, 20.0), min_share=0.005, min_classes=3):
    tot = sum(r["particles"] for r in c) or 1
    keep = []
    for lim in steps:
        keep = [r["cls"] for r in c if r["res_a"] is not None and r["res_a"] <= lim and r["particles"] / tot >= min_share]
        if len(keep) >= min_classes:
            break
    return keep


FLOOR_ABS = 0.05


def zscore(v, ok, floor=0.0):
    v = np.asarray(v, float)
    med = np.median(v[ok])
    mad = max(1.4826 * np.median(np.abs(v[ok] - med)), floor, 0.05 * abs(med), FLOOR_ABS) + 1e-9
    return np.clip((v - med) / mad, -5, 5)             # (as autoselect.evidence_terms)


def evidence_score(c, feats=("signal", "ires", "contrast"), neg=("nn_close", "edge_r2")):
    """Transparent additive score: robust z of each evidence column (+) minus robust z of each artefact column (-),
    over the classes with enough particles. Returns score, eligible, and the per-class contributions."""
    n = np.array([r["particles"] for r in c], float)
    ok = n >= max(20.0, 0.002 * n.sum())
    cols = {}
    for f in feats:
        if f == "ires":
            v = np.array([1.0 / r["res_a"] if r["res_a"] else 0.0 for r in c])
            cols[f] = zscore(v, ok, 0.05 * np.median(v[ok]))
            continue
        v = np.array([np.nan if r.get(f) is None else r[f] for r in c], float)
        cols[f] = np.where(np.isfinite(v), zscore(np.nan_to_num(v), ok), 0.0)
    for f in neg:
        v = np.array([r[f] for r in c], float)
        cols["-" + f] = -zscore(v, ok)
    S = sum(cols.values())
    return np.where(ok, S, -np.inf), ok, cols


def split_keep(score, ok, c):
    from celeris import autoselect as au
    res = np.array([r["res_a"] if r["res_a"] else 99.0 for r in c], float)
    contrast = np.array([r["contrast"] for r in c], float)
    n = np.array([r["particles"] for r in c], float)
    keep = np.zeros(len(c), bool)
    if ok.sum() >= 2:
        keep[ok], _, _ = au.split_classes(score[ok], res[ok], contrast[ok], n[ok])
    elif ok.sum() == 1:
        keep = ok.copy()
    return keep


def judge(d, keep_cls):
    c = d["classes"]
    n = np.array([r["particles"] for r in c], float)
    rate = np.array([r["rate"] for r in c], float)
    good = rate >= d["cut"]
    kp = np.isin([r["cls"] for r in c], list(keep_cls))
    tp = n[kp & good].sum()
    prec = tp / max(n[kp].sum(), 1)
    rec = tp / max(n[good].sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    hp = (rate * n)[kp].sum() / max(n[kp].sum(), 1)
    dr = (rate * n)[kp].sum() / max(d["deposited"], 1)
    return dict(prec=prec, rec=rec, f1=f1, hit_prec=hp, dep_rec=dr, classes=int(kp.sum()), share=n[kp].sum() / n.sum())


def evidence_rule(c, floor=1.0, min_sep=2.0, min_classes=3, **kw):
    """autoselect's evidence rule on a dump's class table (the same terms, floor, separation guard and minimum)."""
    from celeris import autoselect as au
    s, ok, _ = evidence_score(c, **kw)
    n = np.array([r["particles"] for r in c], float)
    res = np.array([r["res_a"] if r["res_a"] else 99.0 for r in c], float)
    con = np.array([r["contrast"] for r in c], float)
    keep = ok & (s >= floor)
    if au.separation(res[ok], con[ok], n[ok], keep[ok]) < min_sep:
        keep = ok.copy()
    if keep.sum() < min(min_classes, ok.sum()):
        keep = np.zeros(len(c), bool)
        keep[np.argsort(-s)[:min(min_classes, int(ok.sum()))]] = True
    keep &= ~np.array([r["detector"] or r["dot"] >= au.DOT_CONC or (r["edge_r2"] >= au.EDGE_R2 and r["edge_h"] >= au.EDGE_HEIGHT)
                       for r in c])
    return [r["cls"] for r, k in zip(c, keep) if k]


def rules_for(d):
    c = d["classes"]
    return {"live": live_rule(c), "auto": [r["cls"] for r in c if r["auto_final"]],
            "evidence": evidence_rule(c),
            "evidence_nosig": evidence_rule(c, feats=("ires", "contrast"))}


def rule_table(dumps):
    names = None
    tab = {}
    for d in dumps:
        rs = rules_for(d)
        names = list(rs)
        for k, v in rs.items():
            tab.setdefault(k, []).append((d["entry"], judge(d, v)))
    for k in names:
        print(f"== {k}")
        for e, j in tab[k]:
            print(f"  {e}: prec {j['prec']:.2f} rec {j['rec']:.2f} F1 {j['f1']:.2f}  hit {j['hit_prec']:.2f} depRec {j['dep_rec']:.2f}  "
                  f"classes {j['classes']} share {j['share']:.2f}")
        print("  mean F1 %.3f  mean prec %.3f  mean rec %.3f  min F1 %.2f" % (
            np.mean([j["f1"] for _, j in tab[k]]), np.mean([j["prec"] for _, j in tab[k]]),
            np.mean([j["rec"] for _, j in tab[k]]), min(j["f1"] for _, j in tab[k])))
