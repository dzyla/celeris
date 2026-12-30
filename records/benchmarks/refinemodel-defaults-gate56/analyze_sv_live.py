# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""analyze_sv_live.py STUDY RECORD.json OUT.json (MR_BUNDLE = the folder holding analyze_sv.py) : record e4-servalcat-matched-geometry with BOTH arms from this study's runs.

The MR bundle's analyze_sv.py (same statistics, matching rule and layout) with the Servalcat arm read from this study's own
Servalcat runs (servalcat_job.sh: out/scores/servalcat_<arm>__<case>.json, run records out/servalcat_<arm>/<case>.json)
instead of the record's rows. Adds the Celeris-geometry point (Servalcat at the largest tested weight within Celeris's
default geometry; the record found none), Servalcat's default weight per case (per cycle, from its log) and the runs' provenance.
"""
import json
import os
import sys

sys.path.insert(0, os.environ["MR_BUNDLE"])
from analyze_sv import WEIGHTS, MEAS, SEED, BOOT, stat, within, summarize   # noqa: E402

SV_W = ("0.00001", "0.002", "0.02", "0.06", "0.2", "0.45", "0.8")


def rows_live(study, record):
    ids = json.load(open(f"{study}/ids.json"))
    rec = {r["case_id"]: r for r in record["rows"]}
    rows = []

    def sc(tag, case):
        p = f"{study}/out/scores/{tag}__{case}.json"
        return json.load(open(p)) if os.path.exists(p) else None

    def run(tag, case):
        p = f"{study}/out/{tag}/{case}.json"
        return json.load(open(p)) if os.path.exists(p) else None

    for pid, cid in sorted(ids.items(), key=lambda kv: kv[1]):
        if cid not in rec:
            continue
        case = f"{pid}_{rec[cid]['start']}"
        d, sv = sc("cw0", case), sc("servalcat_default", case)
        if not d or not sv:
            continue
        row = dict(case_id=cid, case=case, start=rec[cid]["start"], defaults=dict(celeris=d, servalcat=sv),
                   servalcat_run=run("servalcat_default", case))
        pick = None
        for w in WEIGHTS:
            s = sc(f"cw{w}", case)
            if s and within(s, sv):
                pick = (w, s)
        if pick:
            row["servalcat_geometry"] = dict(celeris=pick[1], celeris_weight=pick[0], servalcat=sv)
        pick = None
        for w in SV_W:
            s = sc(f"servalcat_w{w}", case)
            if s and within(s, d):
                pick = (w, s)
        excess = {}
        for w in SV_W:
            s = sc(f"servalcat_w{w}", case)
            if s:
                excess[w] = round(max(s["bond"] - d["bond"] - 0.001, s["angle"] - d["angle"] - 0.10,
                                      s["rama_out"] - d["rama_out"] - 0.10, s["clash"] - d["clash"]), 4)
        row["celeris_geometry_excess"] = excess
        if pick:
            row["celeris_geometry"] = dict(celeris=d, servalcat=pick[1], servalcat_weight=float(pick[0]))
        if excess:
            w = min(excess, key=excess.get)
            row["celeris_geometry_nearest"] = dict(celeris=d, servalcat=sc(f"servalcat_w{w}", case), servalcat_weight=float(w))
        rows.append(row)
    return rows


def main():
    study, recp, outp = sys.argv[1:4]
    rec = json.load(open(recp))
    rows = rows_live(study, rec)
    summ = summarize(rows)
    cg = [r for r in rows if r.get("celeris_geometry")]
    summ["celeris_geometry"] = dict(cases=len(cg), **({m: stat([r["celeris_geometry"]["celeris"][m] for r in cg],
                                                              [r["celeris_geometry"]["servalcat"][m] for r in cg]) for m in MEAS} if cg else {}))
    cn = [r for r in rows if r.get("celeris_geometry_nearest")]
    summ["celeris_geometry_nearest"] = dict(cases=len(cn), **{m: stat([r["celeris_geometry_nearest"]["celeris"][m] for r in cn],
                                                                     [r["celeris_geometry_nearest"]["servalcat"][m] for r in cn]) for m in MEAS})
    runs = [r["servalcat_run"] for r in rows if r.get("servalcat_run")]
    prov = dict(program="servalcat", version=sorted({x.get("version") for x in runs if x.get("version")}),
                command="servalcat refine_spa_norefmac --map <half map 1> --model <start> -d <d> --monlib <CCP4 7.1 monomers> -o m "
                        "(scan: --weight w --no_weight_adjust)", monomer_library="CCP4 7.1", threads_per_run=2,
                scan_weights=[float(w) for w in SV_W],
                default_weight_per_case={r["case_id"]: (r["servalcat_run"] or {}).get("weight_per_cycle") for r in rows},
                seconds_median=sorted(x["seconds"] for x in runs)[len(runs) // 2] if runs else None)
    res = dict(record="e4-servalcat-matched-geometry (both arms rerun)", celeris_commit=open(f"{study}/COMMIT").read().strip(),
               servalcat=prov, statistics=dict(seed=SEED, boot=BOOT), summary=summ, rows=rows)
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps({p: summ[p].get("fsc_h2") for p in ("defaults", "servalcat_geometry", "celeris_geometry")}, indent=1))
    print(json.dumps({p: summ[p].get("fsc_work_minus_free") for p in ("defaults", "servalcat_geometry")}, indent=1))


if __name__ == "__main__":
    main()
