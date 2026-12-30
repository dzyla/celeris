# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the detector's candidates vs the deposited models (and, optionally, ModelAngelo's models scored
the same way).

    python evaluate.py DATA CKPT OUT.json [--split test] [--thr 0.3 | --thr_from VAL.json] [--ma]

CKPT is a train.py checkpoint or a packed weight file (scripts/structor_weights.py; its detector is scored). DATA holds
split.json and raw/ (fetch.py get keeps the raw maps and models of the val and test entries). --ma also scores
ModelAngelo models placed as DATA/ma/<EMDB>/noseq.cif and seq.cif (or noseq/*.cif, seq/*.cif), with an optional
DATA/ma/<EMDB>/times.jsonl of {"mode": ..., "rc": ..., "wall_s": ...} lines for the run times.

Frames (nothing is fitted to a prediction): every model is put in the map's grid frame (voxel 0 at 0 A, x y z).
  deposited model  its offset is the header candidate (fetch.read_map) that puts its C-alphas in the strongest density
                   - a property of the deposition, decided from the map and the deposited model alone;
                   `truth_frame_is_celeris_rule` says whether it is Celeris' rule (origin record, else n?start x voxel).
  detector ("ours") predict.py's `local` coordinates (the grid frame by construction).
  ModelAngelo      1.0.13 build outputs use the padded grid. Remove leading padding only.
                   `ma_frame_is_deposition` says whether that frame matches the deposition's.
Truth = the deposited model's protein residues with a C-alpha (fetch.read_model, chosen conformer) inside the map's box.
Per map:
  recall_d       share of truth C-alphas matched within d A (maximum one-to-one matching), d = 1, 1.5, 3
  precision_3    share of candidates matched within 3 A
  precision_in   the same over candidates within 5 A of a modelled protein heavy atom (density the deposited model
                 does not explain as protein left out: unmodelled parts, nucleic acids, ligands)
  aa_acc         residue type right among the matches within 1.5 A (truth residues of the 20 types)
  link_recall    truth peptide links whose two residues are both matched (3 A) and joined by a predicted link
  link_prec      predicted links whose two ends are both matched (3 A) and are bonded in the truth
  detector: a link joins a candidate and the candidate nearest its predicted next (or previous) C-alpha within 2 A;
  ModelAngelo: consecutive residues of its chains (fetch.read_model's rule, as for the truth). Links are undirected.
Every map gives a row for every method scored: a run that failed or built nothing scores 0 with `failed` / `empty`.
The detector's threshold: --thr, or --thr_from a validation output (the threshold with the best mean F1 of recall_1.5 and
precision_in there); never chosen on the test set.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching, min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch              # noqa: E402

AA = fetch.AA
THRS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7)


def match(truth, pred, d):
    """Maximum one-to-one matching of points within d (the most pairs; greedy nearest-first could leave a truth
    unmatched that another pairing would match), and among those the least total distance (an arbitrary maximum
    matching could pair 1.8 A apart where an exact pair exists): arrays (ti, pi)."""
    if len(pred) == 0 or len(truth) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    pairs = cKDTree(pred).query_ball_point(truth, d)
    rows = np.repeat(np.arange(len(truth)), [len(p) for p in pairs])
    cols = np.fromiter((j for p in pairs for j in p), int, count=len(rows))
    if not len(rows):
        return np.zeros(0, int), np.zeros(0, int)
    nt = len(truth)
    dist = np.linalg.norm(np.asarray(truth)[rows] - np.asarray(pred)[cols], axis=1)
    # components of the bipartite graph (truth 0..nt-1, predictions nt..): solved one by one
    g = csr_matrix((np.ones(len(rows)), (rows, nt + cols)), shape=(nt + len(pred),) * 2)
    _, comp = connected_components(g, directed=False)
    ec = comp[rows]
    order = np.argsort(ec, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(ec[order]) != 0])
    ti, pi = [], []
    for s0, s1 in zip(starts, np.r_[starts[1:], len(order)]):
        idx = order[s0:s1]
        if len(idx) == 1:
            ti.append(rows[idx[0]]); pi.append(cols[idx[0]])
            continue
        tu, tr = np.unique(rows[idx], return_inverse=True)
        pu, pc = np.unique(cols[idx], return_inverse=True)
        a, b, m = len(tu), len(pu), len(idx)
        big = d * (min(a, b) + 1) + 1.0                       # one more pair outweighs any distance saving
        # doubled graph: rows truth a + dummies b, cols predictions b + dummies a
        r = np.concatenate([tr, np.arange(a), a + np.arange(b), a + pc])
        k = np.concatenate([pc, b + np.arange(a), np.arange(b), b + tr])
        w = np.concatenate([dist[idx] - big, np.zeros(a + b + m)])
        w = w - w.min() + 1.0
        rr, cc = min_weight_full_bipartite_matching(csr_matrix((w, (r, k)), shape=(a + b, a + b)))
        sel = (rr < a) & (cc < b)
        ti.extend(tu[rr[sel]]); pi.extend(pu[cc[sel]])
    ti, pi = np.asarray(ti, int), np.asarray(pi, int)
    o = np.argsort(ti)
    return ti[o], pi[o]


def edges_from_vectors(ca, nxt, prv, r=2.0):
    """Undirected links of the detector's candidates: each to the candidate nearest its predicted next / previous C-alpha."""
    if len(ca) < 2:
        return set()
    tree = cKDTree(ca)
    out = set()
    for vec in (nxt, prv):
        d, j = tree.query(vec, k=2)
        for i in range(len(ca)):
            for dd, jj in zip(d[i], j[i]):
                if jj != i and dd < r:
                    out.add((min(i, int(jj)), max(i, int(jj))))
                    break
    return out


def edges_from_chain(nxt):
    return {(min(i, int(j)), max(i, int(j))) for i, j in enumerate(nxt) if j >= 0}


def score(truth, pred_ca, pred_aa=None, edges=None):
    out = {}
    for d in (1.0, 1.5, 3.0):
        ti, pi = match(truth["ca"], pred_ca, d)
        out[f"recall_{d:g}"] = len(ti) / max(len(truth["ca"]), 1)
        if d == 3.0:
            out["precision_3"] = len(pi) / max(len(pred_ca), 1)
            if len(pred_ca) and len(truth["heavy_prot"]):
                near = cKDTree(truth["heavy_prot"]).query(pred_ca)[0] < 5.0
                hit = np.zeros(len(pred_ca), bool)
                hit[pi] = True
                out["precision_in"] = float((hit & near).sum() / max(near.sum(), 1))
                out["n_pred_in"] = int(near.sum())
            else:
                out["precision_in"] = 0.0
                out["n_pred_in"] = 0
            t3, p3 = ti, pi
    ti, pi = match(truth["ca"], pred_ca, 1.5)
    if pred_aa is not None and len(ti):
        ok = truth["aa"][ti] < 20
        out["aa_acc"] = float((pred_aa[pi][ok] == truth["aa"][ti][ok]).mean()) if ok.any() else None
    if edges is not None:
        t2p = dict(zip(t3.tolist(), p3.tolist()))
        p2t = dict(zip(p3.tolist(), t3.tolist()))
        tb = [(t, int(tn)) for t, tn in enumerate(truth["nxt"]) if tn >= 0 and t in t2p and int(tn) in t2p]
        hit = sum(1 for t, tn in tb if (min(t2p[t], t2p[tn]), max(t2p[t], t2p[tn])) in edges)
        out["link_recall"] = hit / max(len(tb), 1)
        bonded = {(min(t, int(tn)), max(t, int(tn))) for t, tn in enumerate(truth["nxt"]) if tn >= 0}
        pe = [(p2t[a], p2t[b]) for a, b in edges if a in p2t and b in p2t]
        out["link_prec"] = sum(1 for a, b in pe if (min(a, b), max(a, b)) in bonded) / max(len(pe), 1)
        out["n_links"] = len(edges)
    out["n_truth"] = int(len(truth["ca"]))
    out["n_pred"] = int(len(pred_ca))
    return out


def zero_row(truth, why):
    r = {k: 0.0 for k in ("recall_1", "recall_1.5", "recall_3", "precision_3", "precision_in", "aa_acc",
                          "link_recall", "link_prec")}
    r.update(n_truth=int(len(truth["ca"])), n_pred=0, **{why: True})
    return r


def ma_origin(map_path):
    """XYZ position in Å of the first input voxel in ModelAngelo 1.0.13 build output.

    c_alpha/inference writes grid-relative positions. Both GNN paths zero
    global_origin, so the header offset from load_mrc never reaches the CIF.
    utils/grid.make_cubic centres the input in an even cube before resampling.
    """
    import mrcfile
    with mrcfile.open(map_path, permissive=True, header_only=True) as m:
        h = m.header
        axes = (int(h.mapc), int(h.mapr), int(h.maps))
        if axes not in ((1, 2, 3), (3, 2, 1), (2, 1, 3)):
            raise ValueError("Unsupported ModelAngelo map axis order")
        xyz = np.array([h.nx, h.ny, h.nz])[np.argsort(axes)]
        side = max(128, int(xyz.max()))
        side += side % 2
        return (side // 2 - xyz // 2) * float(m.voxel_size.x)


def truth_frame(d, vs, cands, ca):
    """The header candidate putting the deposited C-alphas in the strongest density (as fetch.preprocess), its mean
    density, and whether it is Celeris' rule."""
    best = None
    sd = float(d.std()) or 1.0
    for o in cands:
        q = np.rint((ca - np.array(o)) / np.array(vs)).astype(int)[:, ::-1]          # (z, y, x) voxels
        ok = np.all((q >= 0) & (q < np.array(d.shape)), 1)
        s = float(d[tuple(q[ok].T)].mean() / sd) if ok.mean() > 0.9 else -9.0
        if best is None or s > best[0]:
            best = (s, np.array(o, float))
    start, origin = np.array(cands[0]), np.array(cands[1])
    celeris = origin if np.any(origin != 0) else start
    return best[1], best[0], bool(np.allclose(best[1], celeris))


def inside_box(truth, extent):
    keep = np.all((truth["ca"] >= 0) & (truth["ca"] < extent), 1)
    idx = -np.ones(len(keep), int)
    idx[keep] = np.arange(keep.sum())
    t = {k: truth[k][keep] for k in ("ca", "aa", "chain", "seqnum")}
    t["nxt"] = np.array([idx[j] if j >= 0 else -1 for j in truth["nxt"][keep]], int)
    t["heavy_prot"] = truth["heavy_prot"]
    return t


def find_cif(data, emdb, mode):
    """ModelAngelo's model of one mode (noseq / seq) and its run time, if times.jsonl records one. A run recorded with
    a non-zero exit code counts as failed even when a file is there."""
    d = os.path.join(data, "ma", emdb)
    try:
        runs = [json.loads(line) for line in open(os.path.join(d, "times.jsonl"))]
    except OSError:
        runs = []
    runs = [r for r in runs if r.get("mode") == mode]
    wall = runs[-1].get("wall_s") if runs else None
    if runs and runs[-1].get("rc", 0) != 0:
        return None, wall
    for pat in (f"{mode}.cif", f"{mode}/{mode}.cif", f"{mode}/*.cif"):
        g = sorted(glob.glob(os.path.join(d, pat)))
        g = [x for x in g if "raw" not in os.path.basename(x) and "hmm" not in x]
        if g:
            return g[0], wall
    return None, wall


def thr_from(path):
    rows = [r for r in json.load(open(path)) if "ours_curve" in r]     # (a missing_input row has no curve)
    if not rows:
        raise SystemExit(f"{path}: no validation row with a threshold curve")
    best = None
    for t in THRS:
        f1 = []
        for r in rows:
            c = [x for x in r["ours_curve"] if abs(x["thr"] - t) < 1e-9][0]
            a, b = c["recall_1_5"], c["precision_in"]
            f1.append(2 * a * b / max(a + b, 1e-9))
        m = float(np.mean(f1))
        if best is None or m > best[0]:
            best = (m, t)
    return best[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--thr_from", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ma", action="store_true", help="also score ModelAngelo's models under DATA/ma/")
    a = ap.parse_args(argv)
    thr = thr_from(a.thr_from) if a.thr_from else a.thr
    print("threshold", thr, "from", a.thr_from or "--thr", flush=True)
    import predict as P
    model = P.load_model(a.ckpt)
    sp = json.load(open(os.path.join(a.data, "split.json")))[a.split]
    if a.limit:
        sp = sp[: a.limit]
    rows = []
    for e in sp:
        num = e["emdb"].split("-")[1]
        mp = os.path.join(a.data, "raw", f"emd_{num}.map")
        cp = os.path.join(a.data, "raw", f"{e['pdb']}.cif")
        P.set_res(model, e["res"])
        row = dict(emdb=e["emdb"], pdb=e["pdb"], res=e["res"], thr=thr)
        if not (os.path.exists(mp) and os.path.exists(cp)):
            row["missing_input"] = True
            rows.append(row)
            continue
        truth0 = fetch.read_model(cp, need_backbone=False)
        d, vs, cands = fetch.read_map(mp)
        org, fit, rule_ok = truth_frame(d, vs, cands, truth0["ca"])
        row.update(truth_fit=round(fit, 3), truth_frame_is_celeris_rule=rule_ok)
        extent = np.array([d.shape[2] * vs[0], d.shape[1] * vs[1], d.shape[0] * vs[2]])
        for k in ("ca", "heavy_prot"):
            truth0[k] = truth0[k] - org
        truth = inside_box(truth0, extent)
        row["n_truth_outside_box"] = int(len(truth0["ca"]) - len(truth["ca"]))
        r = P.predict_map(mp, model, thr=min(THRS))
        row["ours_seconds"] = r["seconds"]
        L = r["local"]
        sel = r["score"] >= thr
        row["ours"] = score(truth, L["ca"][sel], r["aa_prob"][sel].argmax(1),
                            edges_from_vectors(L["ca"][sel], L["nxt"][sel], L["prv"][sel]))
        row["ours_curve"] = []
        for t in THRS:
            m = r["score"] >= t
            sc = score(truth, L["ca"][m])
            row["ours_curve"].append(dict(thr=t, recall_1_5=sc["recall_1.5"], recall_3=sc["recall_3"],
                                          precision_3=sc["precision_3"], precision_in=sc["precision_in"]))
        if a.ma:
            mo = ma_origin(mp)
            row["ma_frame_is_deposition"] = bool(np.allclose(mo, org, atol=0.5))
            for mode in ("noseq", "seq"):
                cif, wall = find_cif(a.data, e["emdb"], mode)
                if cif is None:
                    row[f"ma_{mode}"] = zero_row(truth, "failed")
                    continue
                mm = fetch.read_model(cif, need_backbone=False)
                if not len(mm["ca"]):
                    row[f"ma_{mode}"] = zero_row(truth, "empty")
                    row[f"ma_{mode}"]["seconds"] = wall
                    continue
                ca = mm["ca"] - mo
                row[f"ma_{mode}"] = score(truth, ca, mm["aa"], edges_from_chain(mm["nxt"]))
                row[f"ma_{mode}"]["seconds"] = wall
        rows.append(row)
        print(row["emdb"], row["res"], json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                                   for k, v in row["ours"].items()}),
              {k: round(v.get("recall_1.5", 0), 3) for k, v in row.items() if k.startswith("ma_") and
               isinstance(v, dict)}, flush=True)
        json.dump(rows, open(a.out, "w"), indent=1, default=float)
    json.dump(rows, open(a.out, "w"), indent=1, default=float)
    print("mean over", summary(rows), flush=True)
    return rows


def summary(rows):
    """Means of the detector's scores over the maps scored (a map without input files is left out and counted)."""
    got = [r["ours"] for r in rows if "ours" in r]
    keys = ("recall_1", "recall_1.5", "recall_3", "precision_3", "precision_in", "aa_acc", "link_recall", "link_prec")
    out = dict(maps=len(got), missing=len(rows) - len(got))
    for k in keys:
        v = [g[k] for g in got if g.get(k) is not None]
        out[k] = round(float(np.mean(v)), 4) if v else None
    return out


if __name__ == "__main__":
    main()
