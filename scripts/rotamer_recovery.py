# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Side-chain rotamer recovery on the half-map cases: turned side chains, refined against half map 1.

    python scripts/rotamer_recovery.py prep  --list L.json --data DATA --out OUT [--n 40] [--seed S] CASE ...
        OUT/starts/<id>_turn.pdb (the deposited model, `OUT/starts/<id>_dep.pdb`, with up to n (at most 40 % of the eligible) favoured side chains
        of side-chain Q >= 0.6 turned about chi1 by +-120 deg) and OUT/rotgt/<id>.json (the turned and the control
        residues, their deposited chi angles)
    python scripts/rotamer_recovery.py score --out OUT TAG/CASE ...      # TAG/CASE: OUT/TAG/<id>_half1_turn.pdb
        OUT/rotscore/<TAG>__<id>.json: share of the turned residues whose chi angles come back within 30 deg of the
        deposited ones, share of the control residues (favoured, Q >= 0.6, not turned) that stay within 30 deg
    python scripts/rotamer_recovery.py table --out OUT TAG ...           # medians over the cases, pooled counts

The truth is the deposited model's side chain where its Q-score is >= 0.6 in the full map: the refinement sees half map 1
only. Terminal chi of PHE TYR ASP GLU and the amide / ring flips of ASN GLN HIS count modulo 180 deg."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import modelrefine_benchmark as bm  # noqa: E402

TOL = 30.0
MOD180 = ("PHE", "TYR", "ASP", "GLU", "ASN", "GLN", "HIS")


def _chis(m, r, i, name):
    """The residue's chi angles (deg) from its atoms, None where an atom is missing."""
    ch = bm._chi_mover(name)
    if not ch:
        return None, None
    names = m.name.astype(str)
    idx = {names[k]: k for k in range(r["start"][i], r["end"][i])}
    out = []
    for p, b, c, d, _ in ch:
        if not all(q in idx for q in (p, b, c, d)):
            return None, None
        out.append(bm._dihedral(m.xyz[idx[p]], m.xyz[idx[b]], m.xyz[idx[c]], m.xyz[idx[d]]))
    return out, ch


def _diff(a, b, name):
    """Largest chi difference (deg), the last chi modulo 180 for the symmetric residues."""
    worst = 0.0
    for k, (u, v) in enumerate(zip(a, b)):
        d = abs((u - v + 180.0) % 360.0 - 180.0)
        if k == len(a) - 1 and name in MOD180:
            d = min(d, abs(d - 180.0))
        worst = max(worst, d)
    return worst


def _favoured(name, chis, lib):
    rows = lib["rotamers"].get(name, [])
    for row in rows:
        if row[1] < 0.03:
            continue
        if _diff(chis, row[2], name) <= TOL:
            return True
    return False


def prep(a):
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    from celeris import restraints as rs
    L = bm.load_list(a)
    vp = bm.install(L)
    import torch
    lib = rs.library()
    os.makedirs(f"{a.out}/rotgt", exist_ok=True)
    for pid in a.cases:
        e = next(x for x in L["entries"] if x["pdb"] == pid)
        dep = f"{a.out}/starts/{pid}_dep.pdb"
        if not os.path.exists(dep):                    # the deposited model as the case uses it (all atoms but H)
            mv.write_pdb(dep, vp.deposited(a.data, pid))
        m = mv.read_model(dep)
        r = mg.residues(m)
        v, ap, o = vp.load_map(a.data, e["emd"])
        q = mv.q_scores(torch.as_tensor(v, dtype=torch.float32), m, ap, o)
        names = m.name.astype(str)
        g = np.random.default_rng(a.seed + e["emd"])
        y = m.xyz.copy()
        eligible = []
        for i in range(len(r["key"])):
            nm = r["name"][i]
            if r["kind"][i] != "protein" or nm in ("GLY", "ALA", "PRO"):
                continue
            chis, ch = _chis(m, r, i, nm)
            if chis is None or not _favoured(nm, chis, lib):
                continue
            sc = [k for k in range(r["start"][i], r["end"][i]) if names[k] not in bm.BB and names[k] != "CB"]
            if not sc or not np.isfinite(q[sc]).any() or float(np.nanmean(q[sc])) < 0.6:
                continue
            eligible.append((i, chis, ch))
        used = np.zeros(len(r["key"]), bool)
        turned, control = [], []
        for j in g.permutation(len(eligible)):
            i, chis, ch = eligible[j]
            if len(turned) >= min(a.n, int(0.4 * len(eligible))):
                break
            if used[max(0, i - 2):i + 3].any():
                continue
            idx = {names[k]: k for k in range(r["start"][i], r["end"][i])}
            p, b, c, d, moved = ch[0]
            mv_ = [idx[t] for t in moved if t in idx]
            sign = float(g.choice((-120.0, 120.0)))
            y[mv_] = bm._rotate(y[mv_], y[idx[b]], y[idx[c]] - y[idx[b]], sign)
            used[i] = True
            turned.append(dict(i=int(i), key=str(r["key"][i]), chi=[round(x, 1) for x in chis], turn=sign))
        tset = {t["i"] for t in turned}
        for i, chis, ch in eligible:
            if i in tset:
                continue
            control.append(dict(i=int(i), key=str(r["key"][i]), chi=[round(x, 1) for x in chis]))
        fm = mv.subset(m, np.arange(len(m)))
        fm.xyz = y
        mv.write_pdb(f"{a.out}/starts/{pid}_turn.pdb", fm)
        json.dump(dict(pdb=pid, turned=turned, control=control), open(f"{a.out}/rotgt/{pid}.json", "w"))
        print(pid, "eligible", len(eligible), "turned", len(turned), "control", len(control), flush=True)


def score(a):
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    os.makedirs(f"{a.out}/rotscore", exist_ok=True)
    for item in a.items:
        tag, case = item.split("/", 1)
        pid = case.split("_")[0]
        sp = f"{a.out}/rotscore/{tag}__{pid}.json"
        gt = json.load(open(f"{a.out}/rotgt/{pid}.json"))
        path = f"{a.out}/{tag}/{case}.pdb"
        if not os.path.exists(path):
            continue
        m = mv.read_model(path)
        r = mg.residues(m)
        where = {k: i for i, k in enumerate(r["key"])}
        res = dict(tag=tag, pdb=pid)
        for kind in ("turned", "control"):
            ok = n = 0
            for t in gt[kind]:
                i = where.get(t["key"])
                if i is None:
                    continue
                chis, _ = _chis(m, r, i, r["name"][i])
                if chis is None:
                    continue
                n += 1
                ok += _diff(chis, t["chi"], r["name"][i]) <= TOL
            res[kind] = [int(ok), int(n)]
        json.dump(res, open(sp, "w"))
        print(tag, pid, res["turned"], res["control"], flush=True)


def table(a):
    import glob
    for tag in a.items:
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{a.out}/rotscore/{tag}__*.json"))]
        if not rows:
            continue
        t = np.array([r["turned"] for r in rows]).sum(0)
        c = np.array([r["control"] for r in rows]).sum(0)
        print(f"{tag}: cases {len(rows)} turned restored {t[0]}/{t[1]} = {100 * t[0] / max(1, t[1]):.1f} %; "
              f"controls kept {c[0]}/{c[1]} = {100 * c[0] / max(1, c[1]):.1f} %")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prep", prep), ("score", score), ("table", table)):
        p = sub.add_parser(name)
        p.add_argument("--list")
        p.add_argument("--data")
        p.add_argument("--out", required=True)
        p.add_argument("--n", type=int, default=40)
        p.add_argument("--seed", type=int, default=20261220)
        p.add_argument("items", nargs="*")
        p.set_defaults(fn=fn)
    a = ap.parse_args()
    a.cases = a.items
    a.fn(a)


if __name__ == "__main__":
    main()
