# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Addendum to the precision-against-coverage record: what are the model residues that match no deposited residue?
(post-hoc check, records/benchmarks/structor-precision-coverage.md, section "Addendum").

    python scripts/structor_unmatched_density.py classify --harness DIR --benchmark LIST.json --cache DIR --runs DIR \
        --ma DIR --raw DIR --counts COUNTS.json --out classes.json [--workers 4]
    python scripts/structor_unmatched_density.py analyse classes.json --counts COUNTS.json --out ADDENDUM.json \
        [--figure FIG.png]

classify, per map and builder (Structor with sequence: its written model; ModelAngelo with sequence: its written model
moved by the stored shift): residues not matched one to one within 3 A to a deposited C-alpha (the sealed test's
matching) are put in one class each, by rules fixed before this script was run:
  at_model    C-alpha within 5 A of a deposited C-alpha: duplicates, overlaps or residues displaced from modelled chains
  supported   further than 5 A, and the mean map value at its N, CA and C (trilinear, in standard deviations of the whole
              map) at least the 10th percentile of the same value over the deposited model's residues on that map
  low         further than 5 A and below that threshold
Also per map: the density distributions (histograms), segments (runs of consecutive unmatched residues linked as in the
scorer), for "supported" residues the share in model chains that superpose onto a deposited chain of the same entity by
the assigned residue numbers (C-alpha RMSD < 3 A over >= 20 residues), and, with the author contour level when given,
the share of N / CA / C above it. Structor's per-cut-off "supported" counts (keep score >= each cut-off of the record)
feed the sensitivity rows of analyse.
analyse: residue counts per class and map, and Structor's precision at ModelAngelo's coverage with "supported" residues
counted as right: (A) Structor's on EMD-67098 and EMD-56390 only, (B) both builders on all 40 maps; the record's
paired bootstrap (2,000 draws, seed 0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import structor_precision_coverage as SPC      # noqa: E402  (the harness loader, cache reader, interpolation)

CLASSES = ("at_model", "supported", "low")
D_MODEL = 5.0
PCT = 10.0
BINS = np.arange(-5.0, 60.01, 0.5)
AUTHOR_CONTOUR = {"EMD-67098": 0.2, "EMD-56390": 0.06}    # EMDB entry headers (map contour, source AUTHOR)
FOCUS = ("EMD-67098", "EMD-56390")


def _density(vol, mean, sd, apix, xyz):
    from scipy.ndimage import map_coordinates
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    out = np.full(len(xyz), np.nan)
    ok = np.isfinite(xyz).all(1)
    if ok.any():
        v = xyz[ok] / apix                                         # grid frame: voxel 0 at 0 A; vol is (z, y, x)
        out[ok] = map_coordinates(vol, [v[:, 2], v[:, 1], v[:, 0]], order=1, mode="constant", cval=mean)
    return (out - mean) / sd, out


def _bb(vol, mean, sd, apix, mm):
    """Per residue: mean sigma value over its N, CA, C (CA only where N / C are missing) and the raw values."""
    ca, n, c = (np.asarray(mm[k], float) for k in ("ca", "n", "c"))
    s = np.stack([_density(vol, mean, sd, apix, x)[0] for x in (n, ca, c)], 1)
    r = np.stack([_density(vol, mean, sd, apix, x)[1] for x in (n, ca, c)], 1)
    return np.nanmean(s, 1), r


def _kabsch_rmsd(a, b):
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a0.T @ b0)
    dd = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, dd]) @ vt
    return float(np.sqrt(((a0 @ r - b0) ** 2).sum(1).mean()))


def _one(job):
    a, e, pdb, cuts = job
    H = SPC._harness(a.harness)
    fetch, S = H["fetch"], H["S"]
    import evaluate as E
    from scipy.spatial import cKDTree
    cc = SPC._cache(os.path.join(a.cache, e + ".npz"))
    z = np.load(os.path.join(a.cache, e + ".npz"))
    shift = np.asarray(z["shift"], float)
    vol, vs, _ = fetch.read_map(os.path.join(a.raw, f"emd_{e[4:]}.map"))
    apix = float(vs[0])
    mean, sd = float(vol.mean()), float(vol.std())
    dep = fetch.read_model(os.path.join(a.raw, pdb.lower() + ".cif"), need_backbone=False)
    for k in ("ca", "n", "c"):
        dep[k] = np.asarray(dep[k], float) - shift[None]
    t_ca = np.asarray(cc["t_ca"], float)
    d_chk = cKDTree(dep["ca"]).query(t_ca)[0] if len(dep["ca"]) else np.full(len(t_ca), np.inf)
    dep_bb, dep_raw = _bb(vol, mean, sd, apix, dep)
    thr = float(np.nanpercentile(dep_bb, PCT))
    rows = {r["emdb"]: r for r in json.load(open(os.path.join(a.runs, "layout", e, "seq", "rows.json")))}[e]
    out = dict(emdb=e, apix=apix, threshold_sigma=round(thr, 3), n_deposited=int(len(t_ca)),
               deposited_frame_check_median_a=round(float(np.median(d_chk)), 3),
               hist_deposited=np.histogram(np.clip(dep_bb, BINS[0], BINS[-1]), BINS)[0].tolist(), builders={})
    lev = AUTHOR_CONTOUR.get(e)
    if lev is not None:
        out["author_contour"] = lev
        out["deposited_above_contour"] = round(float(np.nanmean(dep_raw >= lev)), 4)
    models = SPC._models(a, e, rows)
    for b, f in (("structor", "structor"), ("modelangelo", "ma_b")):
        mm, conf, _ = models[f]
        if mm is None or not len(mm["ca"]):
            out["builders"][b] = dict(n_model=0, counts={k: 0 for k in CLASSES}, matched=0)
            continue
        ca = np.asarray(mm["ca"], float)
        ti, pi = E.match(t_ca, ca, 3.0)
        matched = np.zeros(len(ca), bool)
        matched[pi] = True
        dca = cKDTree(t_ca).query(ca)[0]
        bb, raw = _bb(vol, mean, sd, apix, mm)
        cls = np.full(len(ca), "", dtype=object)
        um = ~matched
        cls[um & (dca < D_MODEL)] = "at_model"
        cls[um & (dca >= D_MODEL) & (bb >= thr)] = "supported"
        cls[um & (dca >= D_MODEL) & ~(bb >= thr)] = "low"
        succ = H["relink"](mm)
        segs = {k: [] for k in CLASSES}                   # runs of consecutive unmatched residues, majority class
        seen = np.zeros(len(ca), bool)
        prev = -np.ones(len(ca), int)
        prev[succ[succ >= 0]] = np.flatnonzero(succ >= 0)
        for i in np.flatnonzero(um):
            if seen[i] or (prev[i] >= 0 and um[prev[i]]):
                continue
            run, j = [], i
            while j >= 0 and um[j] and not seen[j]:
                run.append(j)
                seen[j] = True
                j = succ[j]
            vals, cnt = np.unique(cls[run].astype(str), return_counts=True)
            segs[str(vals[cnt.argmax()])].append(len(run))
        for i in np.flatnonzero(um & ~seen):              # (a cycle-free model leaves none)
            segs[str(cls[i])].append(1)
        ent, cop, lab = H["chain_register"](mm, cc["seqs"])
        sup = cls == "supported"
        copy_res = 0
        te, tl, tc = (np.asarray(cc[k]) for k in ("t_entity", "t_label_seq", "t_chain"))
        for ch in np.unique(np.asarray(cop)[sup]) if sup.any() else []:
            rr = np.flatnonzero((np.asarray(cop) == ch) & (lab > 0))
            if len(rr) < 20:
                continue
            best = np.inf
            for dch in np.unique(tc):
                dd = {(str(te[t]), int(tl[t])): t for t in np.flatnonzero((tc == dch) & (tl > 0))}
                pairs = [(r, dd[(str(ent[r]), int(lab[r]))]) for r in rr if (str(ent[r]), int(lab[r])) in dd]
                if len(pairs) >= 20:
                    p = np.asarray(pairs)
                    best = min(best, _kabsch_rmsd(ca[p[:, 0]], t_ca[p[:, 1]]))
            if best < 3.0:
                copy_res += int(((np.asarray(cop) == ch) & sup).sum())
        o = dict(n_model=int(len(ca)), matched=int(matched.sum()),
                 counts={k: int((cls == k).sum()) for k in CLASSES},
                 segments={k: dict(n=len(v), residues=int(sum(v)), median_length=float(np.median(v)) if v else 0.0,
                                   longest=int(max(v)) if v else 0) for k, v in segs.items()},
                 supported_labelled=int((sup & (lab > 0)).sum()), supported_in_copies=int(copy_res),
                 median_sigma={k: (round(float(np.nanmedian(bb[cls == k])), 3) if (cls == k).any() else None)
                               for k in CLASSES},
                 median_sigma_matched=round(float(np.nanmedian(bb[matched])), 3) if matched.any() else None,
                 median_distance_a={k: (round(float(np.median(dca[cls == k])), 2) if (cls == k).any() else None)
                                    for k in CLASSES})
        if lev is not None:
            o["above_contour"] = {k: (round(float(np.nanmean(raw[cls == k] >= lev)), 4) if (cls == k).any() else None)
                                  for k in CLASSES}
            o["above_contour_matched"] = round(float(np.nanmean(raw[matched] >= lev)), 4)
        if e in FOCUS:
            o["hist"] = {k: np.histogram(np.clip(bb[cls == k], BINS[0], BINS[-1]), BINS)[0].tolist() for k in CLASSES}
            o["hist_matched"] = np.histogram(np.clip(bb[matched], BINS[0], BINS[-1]), BINS)[0].tolist()
        if b == "structor":
            o["supported_at_cuts"] = [int((sup & (conf >= c)).sum()) for c in cuts]
        out["builders"][b] = o
    print(e, {b: v["counts"] for b, v in out["builders"].items()}, flush=True)
    return out


def cmd_classify(a):
    from public_record import public_arguments
    bm = json.load(open(a.benchmark))
    ents = bm["A"] + bm["B"]
    C = json.load(open(a.counts))
    cuts = [(-np.inf if c is None else c) for c in C["cuts"]["structor"]]
    with ProcessPoolExecutor(a.workers) as ex:
        per = list(ex.map(_one, [(a, x["emdb"], x["pdb"], cuts) for x in ents]))
    json.dump(dict(maps=[x["emdb"] for x in ents], rules=dict(d_model_a=D_MODEL, percentile=PCT,
                                                                bins=BINS.round(2).tolist()),
                   per_map=per, arguments=public_arguments(a)), open(a.out, "w"))
    print("wrote", a.out)


def cmd_analyse(a):
    from public_record import public_arguments
    K = json.load(open(a.classes))
    C = json.load(open(a.counts))
    maps = C["maps"]
    assert maps == K["maps"]
    per = {r["emdb"]: r for r in K["per_map"]}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(maps), size=(2000, len(maps)))
    S = {k: SPC._arr(C, "structor", k) for k in ("rec", "prec")}
    M = {k: SPC._arr(C, "ma_b", k) for k in ("rec", "prec")}
    out = dict(record="structor-precision-coverage (addendum)", rules=K["rules"], per_map={}, totals={})
    for e in maps:
        r = per[e]
        out["per_map"][e] = dict(threshold_sigma=r["threshold_sigma"],
                                 **{b: dict(n_model=v["n_model"], matched=v["matched"], **v["counts"])
                                    for b, v in r["builders"].items()})
    for b in ("structor", "modelangelo"):
        out["totals"][b] = {k: int(sum(per[e]["builders"][b]["counts"][k] for e in maps)) for k in CLASSES}
    out["focus"] = {e: per[e] for e in FOCUS}

    def sens(which_maps, ma_too):
        s, m = {k: v.copy() for k, v in S.items()}, {k: v.copy() for k, v in M.items()}
        for i, e in enumerate(maps):
            if e not in which_maps:
                continue
            add = np.asarray(per[e]["builders"]["structor"]["supported_at_cuts"], float)
            s["prec"][i, :, 6, 0] += add                    # band "all": numerator only (model residues unchanged)
            if ma_too:
                m["prec"][i, 0, 6, 0] += per[e]["builders"]["modelangelo"]["counts"]["supported"]
        return SPC.matched(s, m, idx, "rec", "prec", 6)
    out["sensitivity"] = dict(
        as_registered=SPC.matched(S, M, idx, "rec", "prec", 6),
        A_structor_two_maps=sens(set(FOCUS), False),
        B_both_builders_all_maps=sens(set(maps), True))
    out["arguments"] = public_arguments(a)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    for k, v in out["sensitivity"].items():
        print(k, v["structor_precision_at_ma_coverage"], v["ci"], v["ma_precision"], v["difference"], v["difference_ci"])
    if a.figure:
        figure(a.figure, out)


def figure(path, D):
    from celeris import plotstyle
    import matplotlib.pyplot as plt

    @plotstyle.themed
    def draw(path, D):
        T = plotstyle.T
        plt.rcParams["pdf.fonttype"] = 42
        bins = np.asarray(D["rules"]["bins"])
        mid = (bins[:-1] + bins[1:]) / 2
        col = dict(deposited=T.ink2, matched=T.kind["mic"], supported=T.kind["d2"], at_model=T.accent, low=T.kind["map"])
        lab = dict(deposited="Deposited model", matched="Structor, matched", supported="Structor, unmatched: supported",
                   at_model="Structor, unmatched: at modelled chains", low="Structor, unmatched: low density")
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
        for ax, e in zip(axs, FOCUS):
            r = D["focus"][e]
            b = r["builders"]["structor"]
            series = [("deposited", r["hist_deposited"]), ("matched", b["hist_matched"])] + \
                [(k, b["hist"][k]) for k in ("supported", "at_model", "low")]
            for k, h in series:
                h = np.asarray(h, float)
                if h.sum() == 0:
                    continue
                ax.plot(mid, h / h.sum() / np.diff(bins)[0], color=col[k], linewidth=1.3,
                        linestyle="--" if k == "deposited" else "-", label=lab[k])
            ax.axvline(r["threshold_sigma"], color=T.ink3, linewidth=0.8, linestyle=":")
            ax.set_title(f"{e}", fontsize=8.5)
            ax.set_xlabel("Map value at N, CA, C (standard deviations)", fontsize=8)
            ax.set_ylabel("Share of residues per σ", fontsize=8)
            ax.tick_params(labelsize=7.5)
            cum = np.cumsum(r["hist_deposited"]) / max(sum(r["hist_deposited"]), 1)
            ax.set_xlim(0.0, float(bins[1:][np.searchsorted(cum, 0.995)]))
            ax.set_ylim(bottom=0)
            ax.grid(True)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=1.2)
        fig.savefig(path, dpi=300)
        if path.endswith(".png"):
            fig.savefig(path[:-4] + ".pdf")
        plt.close(fig)
    draw(path, D)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("classify")
    for k in ("harness", "benchmark", "cache", "runs", "ma", "raw", "counts", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--workers", type=int, default=4)
    s2 = sp.add_parser("analyse")
    s2.add_argument("classes")
    s2.add_argument("--counts", required=True)
    s2.add_argument("--out", required=True)
    s2.add_argument("--figure", default="")
    a = ap.parse_args(argv)
    (cmd_classify if a.cmd == "classify" else cmd_analyse)(a)


if __name__ == "__main__":
    main()
