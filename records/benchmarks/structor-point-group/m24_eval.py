# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""M24 (Table S1 row 19) at the 0.4.4 commit: Structor with and without a stated point group on the validation maps
whose deposited model is symmetric about the box centre (map choice: symfind.py, fixed before any Structor run).

    python m24_eval.py run   --case C --map M --half1 H1 --half2 H2 --fasta F --res R --group G --work DIR [--extra G2]
    python m24_eval.py score --case C --map M --truth T --fasta F --res R --group G --work DIR --out R.json [--extra G2]
    python m24_eval.py table --groups SYMFIND.json R1.json ... --out TABLE.json

Arms (one project per map; ImportMap of the deposited map with its half maps and stated resolution, sym C1; the
deposited entities' RCSB FASTA as the sample, copies = its chain counts; Structor at its defaults except symmetry):
  c1     Structor, symmetry C1 (copies by the junction test)
  grp    Structor, symmetry = the group symfind.py found (copies as operator images)
  extra  Structor, symmetry = another group (the EMDB-stated one where it differs)
Scores against the deposited model (protein residues aligned to the sample's entities):
  right_copy  deposited residues matched one-to-one (3 A, maximum matching) by a model residue of the same entity and
              number whose model chain is the one assigned one-to-one to that deposited chain (assignment by the most
              matched residues, per entity) / deposited residues
  any_copy    the same without the chain condition (same entity and number at that place)
  coverage, register, matched, rmsd: structor_start_eval.score; cc_mask, Q: modelval.report
The record holds no paths (public_record.public_arguments); --case names the data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

CODE = os.environ["M24_CODE"]
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))
sys.path.insert(0, os.path.join(CODE, "training", "structor"))
import structor_start_eval as SE  # noqa: E402
from public_record import public_arguments  # noqa: E402


def arms(a):
    out = dict(c1=("Structor", lambda ids: dict(map=ids["map"]), dict(symmetry="C1")),
               grp=("Structor", lambda ids: dict(map=ids["map"]), dict(symmetry=a.group)))
    if a.extra:
        out["extra"] = ("Structor", lambda ids: dict(map=ids["map"]), dict(symmetry=a.extra))
    return out


def run(a):
    SE.ARMS.clear()
    SE.ARMS.update(arms(a))
    a.sym = "C1"
    a.arms = ",".join(SE.ARMS)
    SE.run(a)


def right_copy(model, dep_rows, comps):
    from scipy.optimize import linear_sum_assignment
    from celeris import fragments as fg
    import evaluate as E
    res = fg.residues(model)
    cc = SE.chain_comps(model, comps)
    if not res or not dep_rows:
        return dict(right_copy=0.0, any_copy=0.0)
    X = np.array([model.xyz[r["ca"]] for r in res], np.float64).reshape(-1, 3)
    D = np.array([d[3] for d in dep_rows]).reshape(-1, 3)
    ti, pi = E.match(D, X, 3.0)
    pairs = [(int(t), int(p)) for t, p in zip(ti, pi) if cc.get(res[int(p)]["chain"]) is not None]
    keys = sorted({(cc[res[p]["chain"]], res[p]["chain"]) for t, p in pairs})
    chs = sorted({d[1] for d in dep_rows})
    ki, chi = {k: i for i, k in enumerate(keys)}, {c: i for i, c in enumerate(chs)}
    m = np.zeros((max(len(keys), 1), max(len(chs), 1)))
    for t, p in pairs:
        e = cc[res[p]["chain"]]
        if e == dep_rows[t][0]:
            m[ki[(e, res[p]["chain"])], chi[dep_rows[t][1]]] += 1
    rr, cl = linear_sum_assignment(-m) if keys else ([], [])
    cmap = {keys[i]: chs[j] for i, j in zip(rr, cl) if m[i, j] > 0}
    anyc = [t for t, p in pairs if cc[res[p]["chain"]] == dep_rows[t][0] and int(res[p]["num"]) == dep_rows[t][2]]
    right = [t for t in anyc for p in [dict(pairs)[t]] if cmap.get((cc[res[p]["chain"]], res[p]["chain"])) == dep_rows[t][1]]
    n = len(dep_rows)
    return dict(right_copy=round(len(right) / n, 4), any_copy=round(len(anyc) / n, 4), n_right=len(right),
                n_any=len(anyc), n_deposited=n, model_chains=len({r["chain"] for r in res}))


def score(a):
    import celeris as cel
    from celeris import modelval as mv
    from celeris.maputil import read_mrc, mrc_origin
    SE.ARMS.clear()
    SE.ARMS.update(arms(a))
    prj = cel.open(os.path.abspath(os.path.join(a.work, "project")))
    ids = SE._ids(a.work)
    comps = SE._comps(a.fasta)
    dep = mv.read_model(a.truth)
    dep = mv.subset(dep, ~np.isin(np.char.upper(np.char.strip(dep.element.astype(str))), ("H", "D")))
    dep = mv.one_conformer(dep)
    rows = SE.deposited(dep, comps)
    vol, apix = read_mrc(a.map)
    origin = mrc_origin(a.map, apix)
    import torch
    out = dict(case=a.case, commit=os.environ.get("M24_COMMIT"), torch=torch.__version__, card=torch.cuda.get_device_name(0),
               res=float(a.res), group=a.group, extra=a.extra or None,
               arguments=public_arguments(a, case=a.case), arms={})
    for arm in SE.ARMS:
        st = ids.get(f"{arm}_status")
        row = dict(status=st, wall_s=ids.get(f"{arm}_wall"))
        if st != "finished":
            out["arms"][arm] = row
            continue
        j = prj.job(ids[arm])
        S = j.summary or {}
        row["seconds"] = S.get("seconds")
        sy = S.get("symmetry") or (S.get("stats") or {}).get("symmetry")
        row["symmetry"] = sy
        row["warnings"] = S.get("warnings")
        if S.get("hand_flipped"):
            row["note"] = "built in the mirrored map: not scored"
            out["arms"][arm] = row
            continue
        m = mv.read_model(j.file("fitted.cif"))
        m = mv.subset(m, ~np.isin(np.char.upper(np.char.strip(m.element.astype(str))), ("H", "D")))
        row.update(SE.score(m, rows, comps))
        row.update(right_copy(m, rows, comps))
        t0 = time.time()
        rep = mv.report(np.asarray(vol, np.float32), m, apix, origin, res_a=float(a.res), q=True, geometry=True,
                        log=lambda *x, **k: None)["summary"]
        row.update({k: rep.get(k) for k in ("cc_mask", "q_mean", "map_model_0.5_a", "clashscore", "rama_outliers_pct")})
        row["report_s"] = round(time.time() - t0, 1)
        out["arms"][arm] = row
        print(a.case, arm, json.dumps({k: row.get(k) for k in ("right_copy", "any_copy", "coverage", "cc_mask", "q_mean",
                                                                "seconds", "model_chains")}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=str)


BANDS = ((0, 3.0, "<3"), (3.0, 3.5, "3-3.5"), (3.5, 4.0, "3.5-4"), (4.0, 5.0, "4-5"))


def table(a):
    rs = [json.load(open(f)) for f in a.results]
    rng = np.random.default_rng(0)
    out = dict(commit=os.environ.get("M24_COMMIT"), arguments=public_arguments(a), per_map=[], bands={})
    for r in rs:
        c1, g = r["arms"].get("c1", {}), r["arms"].get("grp", {})
        out["per_map"].append(dict(case=r["case"], res=r["res"], group=r["group"],
                                   **{f"{k}_{arm}": r["arms"].get(arm, {}).get(k) for arm in ("c1", "grp", "extra")
                                      for k in ("right_copy", "any_copy", "cc_mask", "q_mean", "seconds", "n_deposited")}))
    for lo, hi, nm in BANDS:
        sel = [r for r in rs if lo <= r["res"] < hi and r["arms"].get("c1", {}).get("n_deposited")]
        if not sel:
            continue
        n = np.array([r["arms"]["c1"]["n_deposited"] for r in sel], float)
        d = {}
        for k in ("right_copy", "any_copy"):
            v1 = np.array([r["arms"]["c1"].get(k) or 0 for r in sel]) * n
            v2 = np.array([r["arms"]["grp"].get(k) or 0 for r in sel]) * n
            p1, p2 = v1.sum() / n.sum(), v2.sum() / n.sum()
            bs = []
            for _ in range(2000):
                ix = rng.integers(0, len(sel), len(sel))
                bs.append(v2[ix].sum() / n[ix].sum() - v1[ix].sum() / n[ix].sum())
            d[k] = dict(c1=round(p1, 3), grp=round(p2, 3), diff=round(p2 - p1, 3),
                        ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])
        for k in ("cc_mask", "q_mean"):
            dd = [(r["arms"]["grp"].get(k) or 0) - (r["arms"]["c1"].get(k) or 0) for r in sel]
            d[k + "_diff_mean"] = round(float(np.mean(dd)), 4)
            d[k + "_diff_min"] = round(float(np.min(dd)), 4)
        d["maps"] = len(sel)
        d["cases"] = [r["case"] for r in sel]
        out["bands"][nm] = d
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["bands"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score"):
        p = sp.add_parser(name)
        p.add_argument("--case", required=True)
        p.add_argument("--map", required=True)
        p.add_argument("--half1", default="")
        p.add_argument("--half2", default="")
        p.add_argument("--truth", default="")
        p.add_argument("--fasta", required=True)
        p.add_argument("--res", required=True)
        p.add_argument("--group", required=True)
        p.add_argument("--extra", default="")
        p.add_argument("--work", required=True)
        p.add_argument("--gpus", default="")
        p.add_argument("--timeout", type=float, default=0.0)
        p.add_argument("--rerun", default="")
        p.add_argument("--out", default="")
    t = sp.add_parser("table")
    t.add_argument("results", nargs="+")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(run=run, score=score, table=table)[a.cmd](a)


main()
