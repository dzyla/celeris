# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Precision against coverage for Structor and ModelAngelo on the sealed test's stored models (post-hoc analysis;
plan in records/benchmarks/structor-precision-coverage.md, committed before computation).

    python scripts/structor_precision_coverage.py score --harness DIR --benchmark LIST.json --cache DIR \
        --runs DIR --ma DIR --out counts.json [--workers 4]
    python scripts/structor_precision_coverage.py analyse counts.json --out records/data/structor-precision-coverage.json \
        --figure FIG.png [--draws 2000]

score: per map, per builder and confidence field, per cut-off: the kept residues scored again from scratch with the
sealed test's frozen harness (DIR = a checkout of the development code the sealed-test record used; not part of
this repository). Fields: structor (keep score = trace B / 100), ma_b (B column of
ModelAngelo's scored model), ma_entropy (B column of its entropy_scores/ model, same residues), ma_raw (its model before
post-processing, by that file's B column). Cut-offs: values dropping 0, 2, ..., 98 % of the pooled model residues.
analyse: pooled curves, the matched-coverage numbers with paired bootstrap over maps (the record's draws), per band,
per map, leave-one-map-out, and the figure (PNG and PDF). The data file keeps no paths (public_record).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FIELDS = ("structor", "ma_b", "ma_entropy", "ma_raw")
BANDS = ["<3", "3-3.5", "3.5-4", "4-5", ">5"]
LOW = [2, 3, 4]                                 # bands from 3.5 A ("low" in the record)
# `--bands extended` (low-resolution arms): the old band ">5" is split into 5-6 and ">6"; every older band is unchanged
BANDS_EXT = ["<3", "3-3.5", "3.5-4", "4-5", "5-6", ">6"]
EDGES = {5: ((0, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 99)),
         6: ((0, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 99))}


def use_bands(n):
    """Select the 5 (record) or 6 (extended) local-resolution bands for this process; the pooled "low" (from 3.5 A) and
    "all" columns follow the bands."""
    global BANDS, LOW
    assert n in EDGES, n
    BANDS = list(BANDS_EXT) if n == 6 else ["<3", "3-3.5", "3.5-4", "4-5", ">5"]
    LOW = list(range(2, n))
    if H:
        H["S"].LRES_BANDS = EDGES[n]


def _all():
    """Index of the "all bands" column (after the bands and "low")."""
    return len(BANDS) + 1


QUANTS = np.arange(0, 100, 2) / 100.0           # share of pooled model residues dropped at each cut-off
H = {}                                          # the harness modules (per process)


# ------------------------------------------------------------------------------------------------------------- score
def _harness(root):
    if H:
        return H
    sys.path.insert(0, os.path.join(root, "internal", "builder"))
    sys.path.insert(0, os.path.join(root, "internal", "tracer"))
    import score as S                           # noqa: E402
    import fetch                                # noqa: E402
    import register as RG                       # noqa: E402
    ns = dict(np=np, RG=RG, LINK_CN_A=2.5)      # run_build.LINK_CN_A; its two functions without its torch imports
    tree = ast.parse(open(os.path.join(root, "internal", "builder", "run_build.py")).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "LINK_CN_A" for t in node.targets):
            ns["LINK_CN_A"] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in ("chain_register", "relink"):
            exec(compile(ast.Module([node], []), "run_build", "exec"), ns)
    S.LRES_BANDS = EDGES[len(BANDS)]            # the harness's own band edges when 5 (identical to its definition)
    H.update(S=S, fetch=fetch, relink=ns["relink"], chain_register=ns["chain_register"])
    return H


def _cache(path):
    z = np.load(path)
    cc = {k: z[k] for k in z.files if k.startswith("t_") or k in ("heavy_prot", "res", "sp")}
    cc["seqs"] = {k[4:]: str(z[k]) for k in z.files if k.startswith("seq_")}
    return cc


def _subset(mm, keep):
    out = dict(mm)
    for k in ("ca", "n", "c", "aa", "chain", "seqnum", "b"):
        out[k] = np.asarray(mm[k])[keep]
    return out


def _models(a, e, rows):
    """{field: (model dict in the grid frame, confidence per residue, check note)} for one map."""
    fetch = H["fetch"]
    d = os.path.join(a.runs, "layout", e, "seq")
    out = {}
    mm = fetch.read_model(os.path.join(d, e + ".cif"), need_backbone=False)
    tr = fetch.read_model(os.path.join(d, e + ".trace.cif"), need_backbone=False)
    note = dict(n_model=len(mm["ca"]), n_trace=len(tr["ca"]))
    if len(tr["ca"]) == len(mm["ca"]) and len(mm["ca"]):
        dist = np.linalg.norm(np.asarray(tr["ca"]) - np.asarray(mm["ca"]), axis=1)
        note["median_pair_a"] = round(float(np.median(dist)), 3)
    if len(tr["ca"]) == len(mm["ca"]) and note.get("median_pair_a", 99) < 1.5:
        conf = np.asarray(tr["b"], float) / 100.0
        note["pairing"] = "index"
    else:                                       # planned fallback: nearest trace C-alpha
        from scipy.spatial import cKDTree
        conf = np.asarray(tr["b"], float)[cKDTree(np.asarray(tr["ca"])).query(np.asarray(mm["ca"]))[1]] / 100.0
        note["pairing"] = "nearest"
    out["structor"] = (mm, conf, note)
    r = rows.get("ma_seq") or {}
    shift = r.get("shift") or (rows.get("ma_noseq") or {}).get("shift")
    s_seq, s_noseq = r.get("shift"), (rows.get("ma_noseq") or {}).get("shift")
    note_ma = dict(shift_from="ma_seq" if s_seq else "ma_noseq",
                   shifts_agree=bool(s_seq and s_noseq and np.allclose(s_seq, s_noseq, atol=1e-3)))
    shift = np.asarray(shift, float)
    base = os.path.join(a.ma, e, "seq")

    def read(f):
        m = fetch.read_model(f, need_backbone=False)
        if len(m["ca"]):
            m["ca"] = np.asarray(m["ca"], float) - shift[None]
        return m
    f = os.path.join(base, "seq.cif")
    ma = read(f) if os.path.exists(f) else None
    if ma is not None and len(ma["ca"]):
        out["ma_b"] = (ma, np.asarray(ma["b"], float), dict(note_ma))
        es = read(os.path.join(base, "entropy_scores", "seq.cif"))
        same = len(es["ca"]) == len(ma["ca"]) and np.allclose(es["ca"], ma["ca"], atol=1e-3)
        out["ma_entropy"] = (ma, np.asarray(es["b"], float) if same else np.full(len(ma["ca"]), np.nan),
                             dict(note_ma, same_residues=bool(same)))
    else:
        out["ma_b"] = out["ma_entropy"] = (None, np.zeros(0), dict(note_ma, empty=True))
    raw = read(os.path.join(base, "seq_raw.cif"))
    out["ma_raw"] = (raw if len(raw["ca"]) else None, np.asarray(raw["b"], float), dict(note_ma))
    return out


def _counts(cc, mm, keep):
    """Per band numerator / denominator pairs of one kept set (the frozen score_trace)."""
    S = H["S"]
    band = S.band_of(cc)
    nb = len(BANDS)
    n_dep = np.bincount(band, minlength=nb).astype(int)
    n_lab = np.bincount(band[np.asarray(cc["t_label_seq"]) > 0], minlength=nb).astype(int)
    if mm is None or not keep.any():
        z = [0] * nb
        return dict(rec=[z, n_dep.tolist()], prec=[z, z], scov=[z, n_lab.tolist()], pin=[0, 0], n_pred=0)
    sub = _subset(mm, keep)
    r = S.score_trace(cc, sub["ca"], H["relink"](sub), H["chain_register"](sub, cc["seqs"]))
    bd, pb, sb = (np.asarray(r[k], int) for k in ("bands", "pred_bands", "seq_bands"))
    near = 0
    if len(cc["heavy_prot"]):
        from scipy.spatial import cKDTree
        near = int((cKDTree(cc["heavy_prot"]).query(sub["ca"])[0] < 5.0).sum())
    return dict(rec=[bd[:, 2].tolist(), bd[:, 0].tolist()], prec=[pb[:, 1].tolist(), pb[:, 0].tolist()],
                scov=[sb[:, 3].tolist(), sb[:, 1].tolist()],
                pin=[int(round(r["prec_in"] * max(near, 1))) if near else 0, near], n_pred=int(r["n_pred"]))


def _score_map(job):
    a, e, cuts = job
    use_bands(6 if getattr(a, "bands", "record") == "extended" else 5)   # (a spawned worker starts with the record's five)
    _harness(a.harness)
    cc = _cache(os.path.join(a.cache, e + ".npz"))
    rows = {r["emdb"]: r for r in json.load(open(os.path.join(a.runs, "layout", e, "seq", "rows.json")))}[e]
    models = _models(a, e, rows)
    out = dict(emdb=e, notes={}, fields={})
    for f in FIELDS:
        mm, conf, note = models[f]
        out["notes"][f] = note
        if cuts is None:                        # first pass: the confidences only
            out["fields"][f] = conf[np.isfinite(conf)].tolist()
            continue
        out["fields"][f] = [_counts(cc, mm, (conf >= c) if mm is not None else np.zeros(0, bool))
                            for c in cuts[f]]
    if cuts is not None:
        rec = rows["model"]                     # the full model reproduces the record's counts
        full = out["fields"]["structor"][0]
        out["notes"]["structor"]["reproduces_record"] = bool(
            full["rec"][0] == [x[2] for x in rec["bands"]] and full["prec"][0] == [x[1] for x in rec["pred_bands"]])
        m = (rows.get("ma_seq") or {}).get("model")
        if m and m.get("n_pred"):
            full = out["fields"]["ma_b"][0]
            out["notes"]["ma_b"]["reproduces_record"] = bool(
                full["rec"][0] == [x[2] for x in m["bands"]] and full["prec"][0] == [x[1] for x in m["pred_bands"]])
    print(e, "done" if cuts is not None else "read", flush=True)
    return out


def cmd_score(a):
    from public_record import public_arguments
    use_bands(6 if a.bands == "extended" else 5)
    bm = json.load(open(a.benchmark))
    maps = [x["emdb"] for x in bm["A"] + bm["B"]]          # the record's order (bench_table: sets A then B)
    res = {x["emdb"]: float(x["res"]) for x in bm["A"] + bm["B"]}
    with ProcessPoolExecutor(a.workers) as ex:
        first = list(ex.map(_score_map, [(a, e, None) for e in maps]))
    cuts = {}
    for f in FIELDS:
        pooled = np.concatenate([np.asarray(r["fields"][f], float) for r in first])
        q = np.quantile(pooled, QUANTS, method="inverted_cdf") if len(pooled) else np.zeros(1)
        q[0] = -np.inf                                          # 0 % dropped: the full model
        cuts[f] = sorted(set(float(x) for x in q))
    with ProcessPoolExecutor(a.workers) as ex:
        per = list(ex.map(_score_map, [(a, e, cuts) for e in sorted(maps, key=lambda m: -len(first[maps.index(m)]["fields"]["structor"]))]))
    per = sorted(per, key=lambda r: maps.index(r["emdb"]))
    out = dict(maps=maps, res=[res[e] for e in maps], cuts={f: [c if np.isfinite(c) else None for c in v]
                                                           for f, v in cuts.items()},
               per_map=per, arguments=public_arguments(a))
    json.dump(out, open(a.out, "w"))
    print("wrote", a.out)


# ----------------------------------------------------------------------------------------------------------- analyse
def _arr(C, f, key):
    """(maps, cut-offs, bands + low + all, 2) counts of one metric; pin: (maps, cut-offs, 1, 2)."""
    rows = []
    for r in C["per_map"]:
        m = []
        for c in r["fields"][f]:
            if key == "pin":
                m.append([c["pin"]])
            else:
                num, den = np.asarray(c[key][0], float), np.asarray(c[key][1], float)
                v = np.stack([num, den], 1)
                m.append(np.vstack([v, v[LOW].sum(0, keepdims=True), v.sum(0, keepdims=True)]))
        rows.append(m)
    return np.asarray(rows, float)


def _ratio(x):
    with np.errstate(invalid="ignore", divide="ignore"):
        return x[..., 0] / x[..., 1]


def at_coverage(cov, prec, target):
    """Precision where the curve (cut-offs in rising order, coverage falling) has coverage `target` (linear in
    coverage between the two cut-offs around it); (value, full) - full: target above the full model's coverage."""
    if not np.isfinite(target):
        return np.nan, False
    if target >= cov[0]:
        return float(prec[0]), target > cov[0]
    for k in range(len(cov) - 1):
        c0, c1 = cov[k], cov[k + 1]
        if c0 >= target >= c1:
            if c0 == c1 or not np.isfinite(prec[k + 1]):
                return float(prec[k]), False
            w = (c0 - target) / (c0 - c1)
            return float(prec[k] + w * (prec[k + 1] - prec[k])), False
    return np.nan, False


def at_precision(cov, prec, target):
    """Highest coverage at which the curve reaches precision `target` (interpolated), or NaN."""
    for k in range(len(cov)):
        if np.isfinite(prec[k]) and prec[k] >= target:
            if k == 0:
                return float(cov[0])
            p0, p1 = prec[k - 1], prec[k]
            w = (target - p0) / (p1 - p0) if p1 != p0 else 1.0
            return float(cov[k - 1] + w * (cov[k] - cov[k - 1]))
    return np.nan


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)] if len(x) else [None, None]


def matched(cS, cM, idx, cov_key, prec_key, band):
    """Primary and reverse numbers for one coverage / precision definition and band, with the paired bootstrap."""
    def one(sel):
        s_cov = _ratio(cS[cov_key][sel, :, band].sum(0))
        s_prec = _ratio(cS[prec_key][sel, :, band if prec_key != "pin" else 0].sum(0))
        m_cov = float(_ratio(cM[cov_key][sel, 0, band].sum(0)))
        m_prec = float(_ratio(cM[prec_key][sel, 0, band if prec_key != "pin" else 0].sum(0)))
        p, full = at_coverage(s_cov, s_prec, m_cov)
        c = at_precision(s_cov, s_prec, m_prec)
        return dict(ma_cov=m_cov, ma_prec=m_prec, s_prec=p, d_prec=p - m_prec, s_cov=c, d_cov=c - m_cov,
                    full=full, s_prec_max=float(np.nanmax(s_prec)), s_cov_full=float(s_cov[0]))
    allm = np.arange(cS["rec"].shape[0])
    v = one(allm)
    bs = [one(i) for i in idx]
    reached = np.array([np.isfinite(b["s_cov"]) for b in bs])
    r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
    return dict(ma_coverage=r4(v["ma_cov"]), ma_precision=r4(v["ma_prec"]),
                structor_precision_at_ma_coverage=r4(v["s_prec"]), ci=_ci([b["s_prec"] for b in bs]),
                difference=r4(v["d_prec"]), difference_ci=_ci([b["d_prec"] for b in bs]),
                structor_full_coverage=r4(v["s_cov_full"]), above_full_coverage=bool(v["full"]),
                draws_above_full_coverage=int(sum(b["full"] for b in bs)),
                structor_coverage_at_ma_precision=r4(v["s_cov"]), coverage_difference=r4(v["d_cov"]),
                coverage_difference_ci=_ci([b["d_cov"] for b in bs]) if reached.any() else [None, None],
                draws_reaching_ma_precision=round(float(reached.mean()), 4),
                structor_max_precision=r4(v["s_prec_max"]))


def curve(c, idx, cov_key="rec", prec_key="prec", band=None):
    band = _all() if band is None else band
    s_cov = _ratio(c[cov_key][:, :, band].sum(0))
    pb = band if prec_key != "pin" else 0
    s_prec = _ratio(c[prec_key][:, :, pb].sum(0))
    bc = np.array([_ratio(c[cov_key][i, :, band].sum(0)) for i in idx])
    bp = np.array([_ratio(c[prec_key][i, :, pb].sum(0)) for i in idx])
    lo = lambda x: np.nanpercentile(x, 2.5, axis=0)
    hi = lambda x: np.nanpercentile(x, 97.5, axis=0)
    n_pred = c["prec"][:, :, _all(), 1].sum(0)
    rnd = lambda x: [None if not np.isfinite(v) else round(float(v), 4) for v in x]
    return dict(coverage=rnd(s_cov), precision=rnd(s_prec), coverage_lo=rnd(lo(bc)), coverage_hi=rnd(hi(bc)),
                precision_lo=rnd(lo(bp)), precision_hi=rnd(hi(bp)), model_residues=[int(x) for x in n_pred])


def per_map(cS, cM, maps, idx):
    d, notes = [], dict(left_out=[], structor_full_model=[])
    for i, e in enumerate(maps):
        m_cov = float(_ratio(cM["rec"][i, 0, _all()]))
        m_prec = float(_ratio(cM["prec"][i, 0, _all()]))
        if not m_cov > 0:
            notes["left_out"].append(e)
            d.append(np.nan)
            continue
        s_cov, s_prec = _ratio(cS["rec"][i, :, _all()]), _ratio(cS["prec"][i, :, _all()])
        p, full = at_coverage(s_cov, s_prec, m_cov)
        if full:
            notes["structor_full_model"].append(e)
        d.append(p - m_prec)
    d = np.asarray(d)
    bs = [np.nanmean(d[i]) for i in idx]
    return dict(mean_difference=round(float(np.nanmean(d)), 4), ci=_ci(bs), n_maps=int(np.isfinite(d).sum()),
                maps_structor_higher=int((d > 0).sum()), maps_structor_lower=int((d < 0).sum()),
                per_map={e: (None if not np.isfinite(x) else round(float(x), 4)) for e, x in zip(maps, d)}, **notes)


def cmd_analyse(a):
    from public_record import public_arguments
    C = json.load(open(a.counts))
    use_bands(len(C["per_map"][0]["fields"]["structor"][0]["rec"][0]))      # 5 bands (the record) or 6 (extended)
    maps = C["maps"]
    rng = np.random.default_rng(0)                          # the record's draws (bench_table.table)
    idx = rng.integers(0, len(maps), size=(a.draws, len(maps)))
    cnt = {f: {k: _arr(C, f, k) for k in ("rec", "prec", "scov", "pin")} for f in FIELDS}
    S, M = cnt["structor"], cnt["ma_b"]
    out = dict(record="structor-precision-coverage", source_record="structor-sealed-test",
               plan_commit=a.plan_commit, bootstrap=dict(draws=a.draws, seed=0, interval="95 % percentile over maps"),
               maps=maps, resolution_a=C["res"], cutoffs=C["cuts"], quantiles_dropped=QUANTS.round(2).tolist(),
               checks={f: {r["emdb"]: r["notes"][f] for r in C["per_map"]} for f in FIELDS})
    out["primary"] = matched(S, M, idx, "rec", "prec", _all())
    out["secondary"] = dict(seq_cov_any=matched(S, M, idx, "scov", "prec", _all()),
                            prec_in=matched(S, M, idx, "rec", "pin", _all()))
    names = BANDS + ["low", "all"]
    out["bands"] = {names[b]: matched(S, M, idx, "rec", "prec", b) for b in range(len(names))}
    out["per_map"] = per_map(S, M, maps, idx)
    loo = []
    for i in range(len(maps)):
        keep = np.array([j for j in range(len(maps)) if j != i])
        sub = lambda c: {k: v[keep] for k, v in c.items()}
        loo.append(matched(sub(S), sub(M), idx[:1] % len(keep), "rec", "prec", _all())["difference"])
    loo = np.asarray(loo, float)
    out["leave_one_out"] = dict(min=round(float(np.nanmin(loo)), 4), min_map=maps[int(np.nanargmin(loo))],
                                max=round(float(np.nanmax(loo)), 4), max_map=maps[int(np.nanargmax(loo))],
                                per_map={e: (None if not np.isfinite(x) else round(float(x), 4)) for e, x in zip(maps, loo)})
    out["curves"] = {f: {nm: curve(cnt[f], idx, band=b) for b, nm in ((_all(), "all"), (0, "<3"), (1, "3-3.5"), (len(BANDS), "low"))}
                     for f in FIELDS}
    out["curves_secondary"] = {f: dict(seq_cov_any=curve(cnt[f], idx, cov_key="scov"),
                                       prec_in=curve(cnt[f], idx, prec_key="pin")) for f in FIELDS}
    out["arguments"] = dict(score=C["arguments"], analyse=public_arguments(a))
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    if a.figure:
        figure(a.figure, out)
    p = out["primary"]
    print(json.dumps({k: p[k] for k in p}, indent=1))


# ------------------------------------------------------------------------------------------------------------ figure
def figure(path, D):
    """Precision against coverage (a-d: pooled, by local resolution; e: precision among residues within 5 A of the
    deposited model), f: per map, Structor minus ModelAngelo at ModelAngelo's coverage on that map."""
    from celeris import plotstyle
    import matplotlib.pyplot as plt

    @plotstyle.themed
    def draw(path, D):
        T = plotstyle.T
        plt.rcParams["pdf.fonttype"] = 42            # text kept as text in the PDF
        cS, cM = T.kind["mic"], T.ink2
        fig, axs = plt.subplots(2, 3, figsize=(7.0, 5.0))
        axs = axs.ravel()
        xlab = "Coverage"
        panels = [("all", "a  All residues", "prec"), ("<3", "b  Local resolution < 3 Å", "prec"),
                  ("3-3.5", "c  Local resolution 3–3.5 Å", "prec"), ("low", "d  Local resolution ≥ 3.5 Å", "prec"),
                  ("all", "e  Near the deposited model", "pin")]

        def line(ax, c, colour, ls, lab, band):
            x, y = np.asarray(c["coverage"], float), np.asarray(c["precision"], float)
            ok = np.isfinite(x) & np.isfinite(y)
            if band:
                ax.fill_between(x[ok], np.asarray(c["precision_lo"], float)[ok], np.asarray(c["precision_hi"], float)[ok],
                                color=colour, alpha=0.13, linewidth=0)
            ax.plot(x[ok], y[ok], color=colour, linestyle=ls, linewidth=1.3, label=lab)
        for ax, (key, title, pk) in zip(axs, panels):
            src = (lambda f: D["curves"][f][key]) if pk == "prec" else (lambda f: D["curves_secondary"][f]["prec_in"])
            line(ax, src("ma_raw"), cM, (0, (3, 2)), "ModelAngelo before its post-processing, ranked by its B column", False)
            line(ax, src("structor"), cS, "-", "Structor, ranked by its keep score", True)
            line(ax, src("ma_b"), cM, "-", "ModelAngelo, ranked by the B column of its model", True)
            b = D["bands"][key] if pk == "prec" else D["secondary"]["prec_in"]
            ax.plot([b["ma_coverage"]], [b["ma_precision"]], "o", color=cM, markersize=4.5, zorder=5,
                    label="ModelAngelo's model as written")
            if b["structor_precision_at_ma_coverage"] is not None:
                ax.plot([b["ma_coverage"]] * 2, [b["ma_precision"], b["structor_precision_at_ma_coverage"]],
                        color=T.ink3, linewidth=0.8, zorder=4)
                ax.plot([b["ma_coverage"]], [b["structor_precision_at_ma_coverage"]], "D", color=cS, markersize=4,
                        zorder=5, label="Structor at ModelAngelo's coverage")
            ax.set_title(title, fontsize=8.5)
            ax.tick_params(labelsize=7.5)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(xlab, fontsize=8)
            ax.set_ylabel("Precision", fontsize=8)
            ax.grid(True)
        ax = axs[5]
        pm = D["per_map"]["per_map"]
        res = dict(zip(D["maps"], D["resolution_a"]))
        xs = [res[e] for e, v in pm.items() if v is not None]
        ys = [v for v in pm.values() if v is not None]
        ax.axhline(0, color=T.ink3, linewidth=0.8)
        ax.plot(xs, ys, "o", color=cS, markersize=3, alpha=0.9)
        for e, v in pm.items():
            if v is not None and v < -0.1:
                ax.annotate(e, (res[e], v), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                            fontsize=7, color=T.ink2)
        ax.set_xlim(2.0, 4.6)
        ax.set_ylim(-0.55, 0.1)
        ax.set_xlabel("Map resolution (Å)", fontsize=8)
        ax.set_ylabel("Difference in precision", fontsize=8)
        ax.set_title("f  Per map", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(True)
        h, lab = axs[0].get_legend_handles_labels()
        order = [1, 2, 0, 3, 4]
        fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=2, fontsize=7.5,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.12, 1, 1), h_pad=1.0, w_pad=0.8)
        fig.savefig(path, dpi=300)
        if path.endswith(".png"):
            fig.savefig(path[:-4] + ".pdf")
        plt.close(fig)
    draw(path, D)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    for k in ("harness", "benchmark", "cache", "runs", "ma", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--bands", choices=("record", "extended"), default="record",
                   help="extended: local-resolution bands 5-6 and >6 A instead of >5 (older bands unchanged)")
    s2 = sp.add_parser("analyse")
    s2.add_argument("counts")
    s2.add_argument("--out", required=True)
    s2.add_argument("--figure", default="")
    s2.add_argument("--draws", type=int, default=2000)
    s2.add_argument("--plan_commit", default="bd56511bf0a2346aebcb34265318678235af2f7b")
    a = ap.parse_args(argv)
    (cmd_score if a.cmd == "score" else cmd_analyse)(a)


if __name__ == "__main__":
    main()
