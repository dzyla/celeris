# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The development harness's run_build.py with six local-resolution bands and per-band precision / sequence counts.

    python scripts/structor_lowres_eval.py HARNESS_BUILDER_DIR -- DATA CACHE STAGE2.pt OUT --settings S.json \
        --split test --ckpt DETECTOR.pt [--trace_only] [--only EMD-1,EMD-2]
    python scripts/structor_lowres_eval.py compare OUT_A:shipped OUT_B:armA ... [--draws 2000]

Run mode: imports the harness's score.py (HARNESS_BUILDER_DIR = the builder folder of the development code the sealed
test used; not part of this repository), sets its bands to (< 3, 3-3.5, 3.5-4, 4-5, 5-6, > 6 A) and adds to every
score_trace result `pred_bands` (per band: model residues, of them matched within 3 A; binned by the nearest deposited
C-alpha) and `seq_bands` (per band: deposited residues with a sequence label, of them right in entity, residue number
and copy), then runs the harness's run_build main with the remaining arguments. Without local-resolution files in the
cache the band is the map's reported resolution (score.band_of).

compare mode: per band and pooled, from the OUT/rows.json of each run (trace rows): recall within 3 A, precision,
sequence coverage (any copy is not available from the rows: the strict, right-copy coverage the harness scores),
chained completeness, with 95 % percentile intervals over maps (2,000 draws, seed 0) and paired differences to the first
run; failed maps (no row) count as zero; their deposited residues are taken from another run that has the map.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BANDS6 = ((0, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 99))
NAMES = ["<3", "3-3.5", "3.5-4", "4-5", "5-6", ">6"]
MAPBINS = {"4.5-5.5": (4.5, 5.5), "5.5-6.5": (5.5, 6.5), "6.5-8": (6.5, 8.01)}


def patch(S):
    from scipy.spatial import cKDTree
    S.LRES_BANDS = BANDS6
    orig = S.score_trace

    def score_trace(c, pos, succ=None, pos_seq=None, aa=None):
        out = orig(c, pos, succ, pos_seq, aa)
        band = S.band_of(c)
        nb = len(BANDS6)
        pos = np.asarray(pos, float)
        pb = np.zeros((nb, 2), int)
        if len(pos) and len(c["t_ca"]):
            ti3, pi3 = S.E.match(c["t_ca"], pos, 3.0)
            near = cKDTree(np.asarray(c["t_ca"], float)).query(pos)[1]
            np.add.at(pb[:, 0], band[near], 1)
            np.add.at(pb[:, 1], band[near[pi3]], 1)
        out["pred_bands"] = pb.tolist()
        sb = np.zeros((nb, 2), int)
        tl = np.asarray(c["t_label_seq"])
        np.add.at(sb[:, 0], band[tl > 0], 1)
        if pos_seq is not None and succ is not None and len(pos):
            ent, cop, lab = pos_seq
            ti3, pi3 = S.E.match(c["t_ca"], pos, 3.0)
            lab = np.asarray(lab)
            te, tc = np.asarray(c["t_entity"]), np.asarray(c["t_chain"])
            t2p = dict(zip(np.asarray(ti3).tolist(), np.asarray(pi3).tolist()))
            keys = sorted({(str(ent[p]), int(cop[p])) for t, p in t2p.items() if lab[p] > 0})
            chs = sorted({str(x) for x in tc})
            ki, chi = {k: i for i, k in enumerate(keys)}, {x: i for i, x in enumerate(chs)}
            m = np.zeros((len(keys), max(len(chs), 1)))
            for t, p in t2p.items():
                if lab[p] > 0 and str(ent[p]) == str(te[t]):
                    m[ki[(str(ent[p]), int(cop[p]))], chi[str(tc[t])]] += 1
            from scipy.optimize import linear_sum_assignment
            rr, cc = linear_sum_assignment(-m) if len(keys) else ([], [])
            cmap = {keys[a]: chs[b] for a, b in zip(rr, cc) if m[a, b] > 0}
            right = [t for t, p in t2p.items() if lab[p] > 0 and tl[t] > 0 and str(ent[p]) == str(te[t])
                     and int(lab[p]) == int(tl[t]) and cmap.get((str(ent[p]), int(cop[p]))) == str(tc[t])]
            np.add.at(sb[:, 1], band[right] if right else np.zeros(0, int), 1)
        out["seq_bands"] = sb.tolist()
        return out
    S.score_trace = score_trace


def run(argv):
    builder = argv[0]
    rest = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    sys.path.insert(0, builder)
    sys.path.insert(0, os.path.join(builder, "..", "tracer"))
    repo_train = os.environ.get("STRUCTOR_REPO_TRAIN", "")
    if repo_train:           # the repo's detector classes and candidate code in the harness run (a resolution input, TTA)
        import importlib
        sys.path.insert(0, repo_train)
        for n in ("net", "predict", "mkcache"):
            sys.modules.pop(n, None)
            importlib.import_module(n)
        sys.path.remove(repo_train)
        mk = sys.modules["mkcache"]
        orig = mk.candidates
        tta = os.environ.get("TTA", "0") == "1"
        mk.candidates = lambda vol, sp, model, thr, dev, halo: orig(vol, sp, model, thr, dev, halo, tta)
    import score as S                                  # noqa: E402
    patch(S)
    path = os.path.join(builder, "run_build.py")
    src = open(path).read()
    if repo_train:           # the map's resolution to a detector that takes it
        assert "cand, _ = MK.candidates(" in src
        src = src.replace("cand, _ = MK.candidates(", "P.set_res(det, e['res']); cand, _ = MK.candidates(", 1)
    sys.argv = [path] + rest
    exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})


def _load(spec, entries):
    path, name = spec.rsplit(":", 1)                # (a Windows path has its own colon: C:\...)
    rows = {r["emdb"]: r for r in json.load(open(os.path.join(path, "rows.json")))}
    return name, rows


def _counts(rows, e, key="trace"):
    """(nb, 6): deposited n, recall hits, pred n, pred hits, label n, seq right, chained."""
    r = rows.get(e["emdb"])
    z = np.zeros((6, 7))
    if r is None or key not in r:
        return z, False
    t = r[key]
    b = np.asarray(t["bands"], float)
    z[:, 0], z[:, 1], z[:, 6] = b[:, 0], b[:, 2], b[:, 3]
    z[:, 2:4] = np.asarray(t.get("pred_bands", z[:, 2:4]), float)
    z[:, 4:6] = np.asarray(t.get("seq_bands", z[:, 4:6]), float)
    return z, True


def compare(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="OUT_DIR:name, the first is the baseline")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--list", required=True, help="the split's list of maps (json with the list under --key)")
    ap.add_argument("--key", default="test")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    ents = json.load(open(a.list))[a.key]
    res = {e["emdb"]: float(e["res"]) for e in ents}
    runs = [_load(s, ents) for s in a.runs]
    assert len({n for n, _ in runs}) == len(runs), 'run names must differ'
    C = {n: np.stack([_counts(rows, e)[0] for e in ents]) for n, rows in runs}           # (maps, bands, 7)
    for n, rows in runs:             # a failed map keeps the deposited counts (the same for every run), nothing predicted
        for i, e in enumerate(ents):
            if not _counts(rows, e)[1]:              # no row, or a row without a trace (a build that stopped)
                other = [C[o][i] for o, orows in runs if _counts(orows, e)[1]]
                if other:
                    C[n][i][:, 0], C[n][i][:, 4] = other[0][:, 0], other[0][:, 4]
    fail = {n: [e["emdb"] for e in ents if not _counts(rows, e)[1]] for n, rows in runs}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ents), size=(a.draws, len(ents)))
    sel = {"all": np.ones(len(ents), bool)}

    def draws_of(k):                 # (draws, k) map indices of a selection of k maps, each map equally likely
        if k and len(ents) % k == 0:             # the first columns of the shared table: uniform after the modulo
            return idx[:, :k] % k
        return np.random.default_rng((0, k)).integers(0, max(k, 1), size=(a.draws, k))   # (a modulo would favour the first maps)
    for k, (lo, hi) in MAPBINS.items():
        sel[f"map {k}"] = np.array([lo < res[e["emdb"]] <= hi for e in ents])

    def metric(x, bands, m):                                    # x (maps, bands, 7) pooled over bands, maps in m
        v = x[m][:, bands].sum((0, 1))
        return dict(recall=v[1] / max(v[0], 1), precision=v[3] / max(v[2], 1), seq_cov=v[5] / max(v[4], 1),
                    chained=v[6] / max(v[0], 1))

    def ci(vals):
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
    groups = {n: [i] for i, n in enumerate(NAMES)}
    groups.update({">=3.5": [2, 3, 4, 5], "5-8 (>=5)": [4, 5], "all bands": list(range(6))})
    out = {}
    base = runs[0][0]
    for sname, m in sel.items():
        if not m.any():
            continue
        for gname, bands in groups.items():
            for nm, _ in runs:
                row = out.setdefault(f"{sname} | {gname}", {})
                pt = metric(C[nm], bands, m)
                row[nm] = {k: round(float(v), 4) for k, v in pt.items()}
            # paired bootstrap: draws over maps; masked by the selection
            for nm, _ in runs[1:]:
                diffs = {k: [] for k in ("recall", "precision", "seq_cov", "chained")}
                ix = np.flatnonzero(m)
                for d in draws_of(len(ix)):
                    mm = ix[d]
                    a_ = C[nm][mm][:, bands].sum((0, 1))
                    b_ = C[base][mm][:, bands].sum((0, 1))
                    for k, (num, den) in dict(recall=(1, 0), precision=(3, 2), seq_cov=(5, 4), chained=(6, 0)).items():
                        diffs[k].append(a_[num] / max(a_[den], 1) - b_[num] / max(b_[den], 1))
                out[f"{sname} | {gname}"][f"{nm} minus {base}"] = {
                    k: dict(diff=round(float(np.mean(v)), 4), ci=ci(v)) for k, v in diffs.items()}
    out["failures"] = fail
    out["n_maps"] = len(ents)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict) and k not in ("failures",):
            print(k, json.dumps(v)[:400])
    print("failed maps:", fail)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare(sys.argv[2:])
    else:
        run(sys.argv[1:])
