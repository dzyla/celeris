# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""compare_defaults.py VARIANT_DIR... --base LABEL=ROOT... : paired medians of RefineModel B-fit variants
(records/benchmarks/refinemodel-adp-shells.md, "Flat shells and no neighbour pull as the job default").

Row 67 (record model-benchmark), starts half1_af and p1.0: Phenix 2.1-6048 scores (modelrefine_heldout.py score) of each
arm's models, out/scores/celeris__<entry>_<start>.json - free FSC fsc_h2, free CC_mask cc_mask_h2, cc_mask_full, work - free
fsc_work_minus_free, MolProbity, clashscore - and the median B of the model file (out/celeris/<case>.pdb).
M23 (record structor-start) arm A = RefineModel of the ModelFromSequence model (mfs_ref): structor_start_eval.py score
(cc_mask, clashscore, coverage, Ramachandran outliers), the job summary's q_mean and the model's median B (arm A refines
against the full map: no work - free).
Roots: a variant dir <run root>/<variant> holds r67/ (scripts/model_benchmark.py refine with the variant's settings added
by settings_run.py) and sstart/work/ (scripts/structor_start_eval.py run --arms mfs_ref, then score); a base is
LABEL=R67ROOT,SSTARTROOT (R67ROOT holds out/scores and out/celeris, SSTARTROOT the case folders of an SSTART run).
Prints per pair: n, median of (variant - base), [min, max], up / down; writes --json.
"""
import argparse
import glob
import json
import os
import statistics as st

R67_KEYS = ("fsc_h2", "cc_mask_h2", "cc_mask_full", "fsc_work_minus_free", "molprobity", "clash", "median_b")
M23_KEYS = ("cc_mask", "q_mean", "clashscore", "coverage", "rama_outliers_pct", "median_b")


def median_b(pdb):
    bs = [float(l[60:66]) for l in open(pdb) if l.startswith(("ATOM", "HETATM")) and len(l) > 66 and l[60:66].strip()]
    return round(st.median(bs), 2) if bs else None


def r67(root, starts=("half1_af", "p1.0")):
    out = {}
    for f in glob.glob(f"{root}/out/scores/celeris__*.json"):
        case = os.path.basename(f)[len("celeris__"):-5]
        if not case.endswith(tuple("_" + s for s in starts)) or case.endswith("half1_p1.0"):
            continue
        d = json.load(open(f))
        row = {k: d.get(k) for k in R67_KEYS if k != "median_b"}
        p = f"{root}/out/celeris/{case}.pdb"
        row["median_b"] = median_b(p) if os.path.exists(p) else None
        out[case] = row
    return out


def m23(root):
    out = {}
    for c in sorted(glob.glob(f"{root}/case_ss*")):
        case = os.path.basename(c)
        rp = f"{c}/result.json"
        if not os.path.exists(rp):
            continue
        arm = json.load(open(rp))["arms"].get("mfs_ref") or {}
        ids = json.load(open(f"{c}/eval_jobs.json"))
        jid = ids.get("mfs_ref")
        jd = glob.glob(f"{c}/project/jobs/{int(jid):03d}_refinemodel_*") if jid is not None else []
        s = json.load(open(f"{jd[0]}/summary.json")) if jd and os.path.exists(f"{jd[0]}/summary.json") else {}
        pdb = (glob.glob(f"{jd[0]}/models/*fitted.pdb") or [""])[0] if jd else ""
        row = {k: arm.get(k) for k in M23_KEYS if k not in ("q_mean", "median_b")}
        row["q_mean"] = s.get("q_mean")
        row["median_b"] = median_b(pdb) if pdb and os.path.exists(pdb) else None
        row["seconds"] = arm.get("seconds")
        out[case] = row
    return out


def paired(a, b, keys):
    res = {}
    for k in keys:
        d = [a[c][k] - b[c][k] for c in sorted(set(a) & set(b))
             if isinstance(a[c].get(k), (int, float)) and isinstance(b[c].get(k), (int, float))]
        if d:
            res[k] = dict(n=len(d), median=round(st.median(d), 4), min=round(min(d), 4), max=round(max(d), 4),
                          up=sum(x > 0 for x in d), down=sum(x < 0 for x in d))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="+")
    p.add_argument("--base", action="append", default=[], help="LABEL=R67ROOT,SSTARTROOT")
    p.add_argument("--json", default="")
    a = p.parse_args()
    arms = {}
    for v in a.variants:
        arms[os.path.basename(v.rstrip("/"))] = (r67(f"{v}/r67"), m23(f"{v}/sstart/work"))
    for b in a.base:
        lab, roots = b.split("=", 1)
        r, s = roots.split(",")
        arms[lab] = (r67(r), m23(s))
    out = {"arms": {k: {"r67": v[0], "m23": v[1]} for k, v in arms.items()}, "pairs": {}}
    labs = list(arms)
    for i, x in enumerate(labs):
        for y in labs[i + 1:]:
            key = f"{x} - {y}"
            out["pairs"][key] = dict(r67=paired(arms[x][0], arms[y][0], R67_KEYS),
                                     m23=paired(arms[x][1], arms[y][1], M23_KEYS))
            print(f"== {key}")
            for part in ("r67", "m23"):
                for k, v in out["pairs"][key][part].items():
                    print(f"  {part} {k:22s} n {v['n']:2d}  median {v['median']:+.4f}  [{v['min']:+.4f}, {v['max']:+.4f}]  "
                          f"{v['up']} up / {v['down']} down")
    for lab, (r, s) in arms.items():
        for part, d, keys in (("r67", r, R67_KEYS), ("m23", s, M23_KEYS)):
            meds = {k: round(st.median([x[k] for x in d.values() if isinstance(x.get(k), (int, float))]), 4)
                    for k in keys if any(isinstance(x.get(k), (int, float)) for x in d.values())}
            print(f"medians {lab} {part} (n {len(d)}): {meds}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
