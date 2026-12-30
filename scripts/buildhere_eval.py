# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Delete-and-rebuild evaluation of Exemplar's Build here (celeris/modelgrow.py) on a deposited model in its EMDB map: stretches of 5 / 10 / 20 / 40 residues and 10-residue chain ends are
deleted and built again by

  a   Fill gap (stretches) / Extend (ends): the residue-by-residue growth of modelstretch (types from the sequence)
  b   Build here: Continue chain from the residue before the stretch (or the end's neighbour) with the chain's sequence,
      5 residues per step, at most the deleted number (modelgrow.grow_step)
  b2  Build missing parts on the stretch (compare off): Structor's path of the gap's length between its anchors, Fill
      gap only when that path is not found (modelgrow.build_part)
  d   Structor on the gap's density corridor alone (modelgrow.corridor_gap, partial on): the corridor from the map and
      the kept model only; the whole gap kept when a chain joins the anchors in its length, else the runs from the
      anchors whose register fits (stretches only)
  c   the Structor pipeline (structor.build: detector, builder, register on the chain's sequence, backbone, refinement,
      side chains) on the region of the deleted residues (Region of the voxels within 5 A of their atoms)

and compared with the deposited residues: fraction built, C-alpha rmsd (by residue number; Structor's residues paired with
the nearest deposited C-alpha within 3 A), register correct (the nearest deposited C-alpha is the residue's own; for
Structor its number is the residue's place in the sequence), clashes touching the rebuilt residues (all-atom, MolProbity's
rule, in the model around them), Ramachandran outliers, seconds per residue. Then a null test: Build here at points of the complete deposited model (C-alphas with 8 linked residues either side) must add
nothing - residues added counted.

    python scripts/buildhere_eval.py --map MAP --model MODEL.cif --res 3.0 --case case_bh30 --work DIR --out result.json \
        [--half1 H1 --half2 H2] [--lengths 5,10,20,40] [--per-length 2] [--ends 10] [--null 20] [--methods a,b,b2,d,c]

The record holds no paths (scripts/public_record.public_arguments): --case names the data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rebuild_eval import _keyed, chain_sequence, undo_to  # noqa: E402


def _say(*a):
    print(*a, flush=True)


def _ca_table(m):
    """{(chain, number): CA xyz} and residue names."""
    at, rn = _keyed(m)
    return {k: v["CA"] for k, v in at.items() if "CA" in v}, rn


def protein_runs(ed, min_len=30):
    """Per chain the runs of peptide-linked amino acids with consecutive numbers: [(chain, [residue indices])]."""
    from celeris import modelbuild as mb
    eng = ed.eng
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    names = np.asarray(eng.T.res_name).astype(str)
    runs, cur = [], []
    for r in range(eng.nres):
        ok = names[r] in mb.AMINO and {"N", "CA", "C"} <= set(eng.T.res_atoms[r])
        if ok and cur and ch[r] == ch[cur[-1]] and mb._bonded(eng, cur[-1], +1) and \
                mb._num_split(str(eng.model.resseq[eng.res_start[r]]))[0] == mb._num_split(str(eng.model.resseq[eng.res_start[cur[-1]]]))[0] + 1:
            cur.append(r)
            continue
        if len(cur) >= min_len:
            runs.append((str(ch[cur[0]]), cur))
        cur = [r] if ok else []
    if len(cur) >= min_len:
        runs.append((str(ch[cur[0]]), cur))
    return runs


def pick_stretches(ed, lengths, per_length, ends, seed=0):
    """Deterministic draw (seed) of internal stretches with clear density (median backbone z >= 1.0, every residue's >=
    0.3) and 2 + residues on either side in the same run, non-overlapping; and the 10-residue ends of the longest runs
    whose ends are real chain ends with density."""
    from celeris import modelbuild as mb
    from celeris.modelstretch import backbone_z
    eng = ed.eng
    g = np.random.default_rng(seed)
    runs = protein_runs(ed)
    z = {}

    def zz(r):
        if r not in z:
            z[r] = backbone_z(eng, r)
        return z[r]
    taken, out = set(), []
    num = lambda r: mb._num_split(str(eng.model.resseq[eng.res_start[r]]))[0]   # noqa: E731
    for L in lengths:
        cands = [(ch, run[k:k + L]) for ch, run in runs for k in range(3, len(run) - L - 3, max(1, L // 2))]
        order = g.permutation(len(cands))
        got = 0
        for i in order:
            ch, rr = cands[int(i)]
            span = set(range(rr[0] - 3, rr[-1] + 4))
            if span & taken:
                continue
            zs = [zz(r) for r in rr]
            if np.median(zs) < 1.0 or min(zs) < 0.3:
                continue
            taken |= span
            out.append(dict(kind="stretch", n=L, chain=ch, lo=num(rr[0]), hi=num(rr[-1]), z_median=round(float(np.median(zs)), 2)))
            got += 1
            if got >= per_length:
                break
    if ends:
        for ch, run in sorted(runs, key=lambda t: -len(t[1]))[:3]:
            for side in ("n", "c"):
                rr = run[:ends] if side == "n" else run[-ends:]
                end = rr[0] if side == "n" else rr[-1]
                if mb.terminus(eng, end) == 0 or set(rr) & taken:
                    continue
                zs = [zz(r) for r in rr]
                if np.median(zs) < 1.0:
                    continue
                taken |= set(rr)
                out.append(dict(kind=f"{side}_end", n=len(rr), chain=ch, lo=num(rr[0]), hi=num(rr[-1]),
                                z_median=round(float(np.median(zs)), 2)))
            if sum(1 for o in out if o["kind"].endswith("_end")) >= 2:
                break
    return out


def score_keyed(truth_ca, truth_rn, m, keys):
    """Built residues of keys (chain, number) in model m: fraction, C-alpha rmsd (same number), register correct (the
    nearest deposited C-alpha among keys is the residue's own), types equal."""
    got, _ = _ca_table(m)
    _, rn = _keyed(m)
    T = np.array([truth_ca[k] for k in keys])
    d, reg, same = [], [], []
    for k in keys:
        if k not in got:
            continue
        d.append(np.linalg.norm(got[k] - truth_ca[k]))
        reg.append(keys[int(np.argmin(np.linalg.norm(T - got[k], axis=1)))] == k)
        same.append(str(rn.get(k, "")).strip() == str(truth_rn.get(k, "")).strip())
    n = len(keys)
    if not d:
        return dict(built=0, fraction=0.0)
    d = np.asarray(d)
    return dict(built=len(d), fraction=round(len(d) / n, 3), ca_rmsd=round(float(np.sqrt((d ** 2).mean())), 2),
                within_1a=round(float((d <= 1.0).mean()), 2), register=round(float(np.mean(reg)), 3),
                types=round(float(np.mean(same)), 3))


def quality(m, chain_keys, around=None, radius=10.0):
    """Clashes touching the residues chain_keys (all-atom, MolProbity's rule) and their Ramachandran outliers, in the
    model's residues within radius of them."""
    from scipy.spatial import cKDTree
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    try:
        ch = np.asarray(m.chain).astype(str)
        nu = np.char.strip(np.asarray(m.resseq).astype(str))
        key = np.array([f"{a}:{b}" for a, b in zip(ch, nu)])
        want = {f"{a}:{b}" for a, b in chain_keys}
        mine = np.isin(key, list(want))
        if not mine.any():
            return dict(clashes=None, rama_outliers=None)
        X = np.asarray(m.xyz, float)
        near = cKDTree(X[mine]).query(X, distance_upper_bound=radius)[0] <= radius
        keep_keys = set(key[near])
        sub = mv.subset(m, np.flatnonzero(np.isin(key, list(keep_keys))))
        g = mg.geometry(sub, clash="all-atom")
        rk = np.array([f"{c}:{str(n).strip()}" for c, n in zip(g["chain"], g["num"])])
        sel = np.isin(rk, list(want))
        return dict(clashes=int(np.asarray(g["clashes"])[sel].sum()), rama_outliers=int((np.asarray(g["rama"])[sel] == 0).sum()),
                    rama_rated=int((np.asarray(g["rama"])[sel] >= 0).sum()))
    except Exception as e:                                           # noqa: BLE001
        return dict(clashes=None, rama_outliers=None, quality_error=f"{type(e).__name__}: {e}")


def structor_region(ed, truth_model, keys, seq_chain, chain, pos, log=_say):
    """The Structor pipeline on the region of the deleted residues; its residues paired with the deposited C-alphas."""
    from scipy.spatial import cKDTree
    from celeris import structor as so
    from celeris import modelval as mv
    from celeris.modelzone import cat_models
    eng = ed.eng
    at, _ = _keyed(truth_model)
    P = np.concatenate([np.array(list(at[k].values())) for k in keys])
    vol = eng.vol.detach().float().cpu().numpy()
    shape = np.asarray(vol.shape)
    lo = np.maximum(np.floor(((P.min(0) - 8 - eng.origin) / eng.apix)[::-1]).astype(int), 0)
    hi = np.minimum(np.ceil(((P.max(0) + 8 - eng.origin) / eng.apix)[::-1]).astype(int) + 1, shape)
    zz, yy, xx = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
    G = np.stack([xx, yy, zz], -1).reshape(-1, 3) * eng.apix + eng.origin
    d = cKDTree(P).query(G)[0].reshape(zz.shape)
    mask = np.zeros(vol.shape, np.float32)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = (d <= 5.0)
    t = time.perf_counter()
    r = so.build(vol, eng.apix, eng.res, seqs={"S": seq_chain}, dev=eng.dev, region=so.Region(mask, eng.apix),
                 log=lambda *a: None)
    sec = time.perf_counter() - t
    m = r["refined"] if r.get("refined") is not None else r["built"]
    if m is None or not len(m):
        return dict(built=0, fraction=0.0, seconds=round(sec, 1), structor_residues=0)
    from dataclasses import replace
    m = replace(m, xyz=np.asarray(m.xyz, float) + np.asarray(eng.origin, float))
    nm = np.char.strip(np.asarray(m.name).astype(str))
    ca = np.flatnonzero(nm == "CA")
    sch = np.asarray(m.chain).astype(str)
    snu = np.char.strip(np.asarray(m.resseq).astype(str))
    T = np.array([at[k]["CA"] for k in keys])
    tree = cKDTree(np.asarray(m.xyz, float)[ca])
    pairs = {}
    for i, k in enumerate(keys):
        dd, j = tree.query(T[i])
        if dd <= 3.0:
            a = ca[j]
            if (sch[a], snu[a]) not in [v[1] for v in pairs.values()]:
                pairs[k] = (float(dd), (sch[a], snu[a]))
    rows = {r_["chain"] + ":" + str(r_["number"]): r_ for r_ in r["rows"]}
    if not pairs:
        return dict(built=0, fraction=0.0, seconds=round(sec, 1), structor_residues=int(len(ca)))
    dd = np.array([v[0] for v in pairs.values()])
    reg = [rows.get(f"{v[1][0]}:{v[1][1]}", {}).get("named_by") == "sequence" and int(v[1][1]) == pos[k] + 1
           for k, v in pairs.items()]
    # quality in the deposited model around with the stretch replaced by Structor's paired residues
    keep = np.flatnonzero(~np.isin(np.array([f"{a}:{b}" for a, b in zip(np.asarray(truth_model.chain).astype(str),
                                                                          np.char.strip(np.asarray(truth_model.resseq).astype(str)))]),
                                   [f"{a}:{b}" for a, b in keys]))
    ctx = mv.subset(truth_model, keep)
    sres = {v[1] for v in pairs.values()}
    srows = np.flatnonzero([(a, b) in sres for a, b in zip(sch, snu)])
    sm = mv.subset(m, srows)
    sm = replace(sm, chain=np.array(["~" + str(c)[:3] for c in np.asarray(sm.chain).astype(str)]))
    q = quality(cat_models([ctx, sm]), [("~" + a[:3], b) for a, b in sres])
    return dict(built=len(pairs), fraction=round(len(pairs) / len(keys), 3), ca_rmsd=round(float(np.sqrt((dd ** 2).mean())), 2),
                within_1a=round(float((dd <= 1.0).mean()), 2), register=round(float(np.mean(reg)), 3),
                seconds=round(sec, 1), structor_residues=int(len(ca)), **q)


def run_case(a) -> dict:
    import torch
    from celeris import api, exemplar, gpu, gpulock
    from celeris import modelval as mv
    from celeris.modeledit_api import ModelEditor
    from celeris.modelbuild import AMINO
    t0 = time.time()
    m0 = mv.read_model(a.model)
    m1 = mv.one_conformer(m0)
    if m1 is not m0:
        os.makedirs(a.work, exist_ok=True)
        one = os.path.join(a.work, f"{a.case}_one_conformer.cif")
        mv.write_cif(one, m1)
        a.model = one
    hold = None
    if a.device.startswith("cuda"):
        hold = gpulock.process_hold(uuids=[gpu.uuid(0)], label="Build here evaluation", log=_say)
    try:
        d = exemplar.start(a.map, a.model, a.half1, a.half2, resolution=a.res, name=a.case, base=a.work, place="none",
                           log=_say)
        prj = api.open(d["root"])
        ed = ModelEditor(prj.store, d["jobs"]["edit"], device=torch.device(a.device), log=lambda *x: None)
        truth_model = ed.model()
        truth_ca, truth_rn = _ca_table(truth_model)
        segs = pick_stretches(ed, [int(x) for x in a.lengths.split(",") if x], a.per_length, a.ends, a.seed)
        _say(f"{len(segs)} stretches: " + ", ".join(f"{s['kind']} {s['n']} {s['chain']}{s['lo']}-{s['hi']}" for s in segs))
        methods = set(a.methods.split(","))
        rows = []
        for s in segs:
            ch, lo, hi = s["chain"], int(s["lo"]), int(s["hi"])
            keys = [(ch, str(k)) for k in range(lo, hi + 1)]
            base_n = len(ed.eng.history)
            ckeys, seq = chain_sequence(ed, ch)
            # the chain's amino acids only: ions and glycans filed under a protein chain's ID read as X, which Build
            # missing parts refuses and Build here answers with the network's types
            aa = [i for i, k in enumerate(ckeys) if str(truth_rn.get(k, "")).strip() in AMINO]
            ckeys, seq = [ckeys[i] for i in aa], "".join(seq[i] for i in aa)
            pos = {k: i for i, k in enumerate(ckeys)}
            seg = "".join(seq[pos[k]] for k in keys)
            rr = [ed.residue(f"{ch}:{k}") for k in range(lo, hi + 1)]
            end_res = f"{ch}:{lo - 1}" if s["kind"] != "n_end" else f"{ch}:{hi + 1}"
            side = -1 if s["kind"] == "n_end" else +1

            def deleted():
                undo_to(ed, base_n)
                ed.delete(rr)

            def finish(method, t, extra):
                m = ed.model()
                row = dict(s, method=method, seconds=round(time.perf_counter() - t, 1), **extra,
                           **score_keyed(truth_ca, truth_rn, m, keys))
                if row.get("built"):
                    row.update(quality(m, [k for k in keys if k in _ca_table(m)[0]]))
                    row["s_per_residue"] = round(row["seconds"] / row["built"], 2)
                rows.append(row)
                _say(json.dumps(row))

            if "a" in methods:
                deleted()
                t = time.perf_counter()
                try:
                    if s["kind"] == "stretch":
                        out = ed.fill_gap(f"{ch}:{lo - 1}", types=seg)
                        ex = dict(tool="fill_gap", closed=out["closed"], c_n_a=out["c_n_a"], remaining=out["remaining"])
                    else:
                        out = ed.extend(end_res, types=seg if side > 0 else seg[::-1], side=side)
                        ex = dict(tool="extend", stopped=out["stopped"])
                    finish("a", t, ex)
                except Exception as e:                              # noqa: BLE001
                    rows.append(dict(s, method="a", error=f"{type(e).__name__}: {e}"))
                    _say(rows[-1])
            if "b" in methods:
                deleted()
                t = time.perf_counter()
                try:
                    out = ed.build_here(residue=end_res, sequence=seq, max_residues=len(keys), step=a.step)
                    scans = [x["scan"] for x in out["steps"] if x.get("scan")]
                    finish("b", t, dict(tool="build_here", steps=len(out["steps"]), stopped=out["stopped"],
                                        joined=out["steps"][-1].get("joined") if out["steps"] else None,
                                        c_n_a=out["steps"][-1].get("c_n_a") if out["steps"] else None,
                                        scan_seconds=[x["seconds"] for x in scans], tiles_run=[x["tiles_run"] for x in scans],
                                        dropped_built=[x["dropped_built"] for x in scans]))
                except Exception as e:                              # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    rows.append(dict(s, method="b", error=f"{type(e).__name__}: {e}"))
                    _say(rows[-1])
            if "b2" in methods and s["kind"] == "stretch":
                deleted()
                t = time.perf_counter()
                try:
                    out = ed.build_missing(seq, which=f"{ch}:gap:{lo}-{hi}", compare=False, step=a.step)
                    dn = out["done"][0] if out["done"] else {}
                    finish("b2", t, dict(tool="build_missing", how=dn.get("how"), stopped=dn.get("stopped"),
                                         structor_why=(dn.get("structor") or {}).get("why"),
                                         closed=(dn.get("measure") or {}).get("closed")))
                except Exception as e:                              # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    rows.append(dict(s, method="b2", error=f"{type(e).__name__}: {e}"))
                    _say(rows[-1])
            if "d" in methods and s["kind"] == "stretch":
                deleted()
                t = time.perf_counter()
                try:
                    from celeris import modelgrow as mgw
                    from celeris import modelstretch as mst
                    G = mst.gap_ends(ed.eng, ed.residue(f"{ch}:{lo - 1}"))
                    part = dict(residue=G["a"], b=G["b"], m=G["m"], chain=ch, types=seg)
                    out = mgw.corridor_gap(ed.project, ed.job, ed.eng, part, partial=True)
                    ed._stamp = ed._state_stamp()                  # (called directly, not through an editor op)
                    finish("d", t, dict(tool="corridor", ok=out["ok"], how=out.get("how"), why=out.get("why"),
                                        closed=(out.get("measure") or {}).get("closed")))
                except Exception as e:                              # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    rows.append(dict(s, method="d", error=f"{type(e).__name__}: {e}"))
                    _say(rows[-1])
            undo_to(ed, base_n)
            if "c" in methods:
                try:
                    r = structor_region(ed, truth_model, keys, seq, ch, pos)
                    row = dict(s, method="c", tool="structor", **r)
                    if row.get("built"):
                        row["s_per_residue"] = round(row["seconds"] / row["built"], 2)
                    rows.append(row)
                    _say(json.dumps(row))
                except Exception as e:                              # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    rows.append(dict(s, method="c", error=f"{type(e).__name__}: {e}"))
                    _say(rows[-1])
        # the null test: Build here inside the complete deposited model
        null = []
        if a.null:
            g = np.random.default_rng(a.seed + 1)
            inner = [r for ch, run in protein_runs(ed) for r in run[8:-8]]
            for r in g.choice(inner, size=min(a.null, len(inner)), replace=False):
                base_n = len(ed.eng.history)
                p = ed.eng.x[ed.eng.T.res_atoms[int(r)]["CA"]].tolist()
                t = time.perf_counter()
                try:
                    out = ed.build_here(point=p, max_residues=10, step=a.step)
                    null.append(dict(built=out["built"], stopped=out["stopped"], seconds=round(time.perf_counter() - t, 2)))
                except Exception as e:                              # noqa: BLE001
                    null.append(dict(built=0, error=f"{type(e).__name__}: {e}"))
                _say(json.dumps(dict(null=null[-1])))
                undo_to(ed, base_n)
        return dict(case=a.case, resolution_a=a.res, stretches=len(segs), rows=rows, null=null,
                    null_added=int(sum(x.get("built", 0) for x in null)), null_points=len(null),
                    seconds=round(time.time() - t0, 1))
    finally:
        if hold is not None:
            gpulock.release_process_holds(hold)


def main(argv=None):
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", required=True)
    ap.add_argument("--half1", default="")
    ap.add_argument("--half2", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--res", type=float, required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="5,10,20,40")
    ap.add_argument("--per-length", type=int, default=2)
    ap.add_argument("--ends", type=int, default=10)
    ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="a,b,b2,d,c")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.device == "auto":
        from celeris import gpu
        a.device = gpu.default()
    r = run_case(a)
    r["arguments"] = public_arguments(a)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "null")}))


if __name__ == "__main__":
    main()
