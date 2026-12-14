# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Record of records/benchmarks/tilt-alignment-progressive-vs-imod.md: the subtomogram chain of
scripts/tomo_align_engines.py per series (OUT.json of each), the split held-out test's per-fold scores (a levers JSON:
{series: {arm: {score, folds: [{q: {score, score_se}}]}}}) and the gold-series check (engine jobs of an
--relion-star run: each arm's geometry against auto's), judged by the protocol's rules.

    python scripts/tomo_progressive_record.py OUT.json --sta TS_026=out_TS_026.json,TS_027=out_TS_027.json \
        --split lev.json --split-arms auto=of_autoC,auto_prog=of_autopC \
        --gold with_input=PROJECT=out_hiv.json,without_input=PROJECT2=out_hiv2.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from public_record import public_arguments  # noqa: E402

BAND_NOISE = 0.03                     # protocol: band-mean FSC differences within this are noise
ARMS = ("imod", "imod_mag", "auto", "progressive", "progressive_at", "auto_prog", "auto_v4", "auto_v4b")
BOX, BIN2_APIX = 96, 6.7404           # the bin-2 refinement: its Fourier shells are k / (BOX x BIN2_APIX)


def shell_index(res_a, box=BOX, apix=BIN2_APIX) -> int:
    """The Fourier shell (an integer) a reported resolution lies on: the refinement reports box x apix / k (RELION's
    shell rule), rounded to 0.01 Å in the summary, so the index is recovered by rounding."""
    return int(round(box * apix / float(res_a)))


def shell_a(res_a, box=BOX, apix=BIN2_APIX):
    """One Fourier shell of the bin-2 refinement near res_a (Å), for the record's prose."""
    k = shell_index(res_a, box, apix)
    if k <= 1:                                   # the first shell (no signal): no coarser shell to step to
        return None
    return box * apix / (k - 1) - box * apix / k


def pairs(s):
    return dict(x.split("=", 1) for x in s.split(",") if x)


def sta_rows(out_json, prj=None):
    d = json.load(open(out_json))
    rows = {}
    for arm in ARMS:
        dn = d.get(f"down_{arm}") or {}
        al = d.get(f"align_{arm}") or {}
        ser = (al.get("series") or [{}])[0]
        rows[arm] = dict(resolution_a=dn.get("resolution_a"), band_fsc=dn.get("band_fsc"), particles=dn.get("particles"),
                         shell=None if dn.get("resolution_a") is None else shell_index(dn["resolution_a"]),
                         align_seconds=al.get("seconds"), engine=ser.get("engine"), error=dn.get("error") or al.get("error"),
                         referee=ser.get("engines"), engine_errors=ser.get("engine_errors"),
                         quality=(d.get(f"quality_{arm}") or {}))
    rows["_picks"] = (d.get("picks") or {}).get("summary", {}).get("picks")
    return rows


def judge_sta(r, arm, against):
    a, b = r[arm], r[against]
    if a["band_fsc"] is None or b["band_fsc"] is None:
        return None
    d_shell = a["shell"] - b["shell"]                 # shells finer (+) or coarser (-) than `against`
    return dict(d_band=round(a["band_fsc"] - b["band_fsc"], 4), d_res_a=round(a["resolution_a"] - b["resolution_a"], 2),
                d_shells=d_shell, shell_a=None if shell_a(b["resolution_a"]) is None else round(shell_a(b["resolution_a"]), 2),
                worse=bool(a["band_fsc"] < b["band_fsc"] - BAND_NOISE or d_shell < -1),
                better=bool(a["band_fsc"] > b["band_fsc"] + BAND_NOISE))


def fold_choices(outs, logs):
    """{series: [fold 0, fold 1] = {engine, referee {engine: feature hold-out}}} of a split arm, from its harness
    files: the .out lines (series fold psi ... engine method seconds) and, in the same order, the run log's
    'engine X chosen (a 0.1, b 0.2)' lines (folds that failed have neither)."""
    import re
    rows = []
    for f in outs:
        rows += [ln.split() for ln in open(f) if re.match(r"\S+ [01] psi .* \d+ s$", ln.strip())]
    chosen = []
    for f in logs:
        chosen += [m for m in re.finditer(r"engine (\S+) chosen \((.*)\)", open(f).read())]
    if len(rows) != len(chosen):
        raise ValueError(f"{len(rows)} folds but {len(chosen)} referee lines")
    out = {}
    for r, m in zip(rows, chosen):
        ref = {k: (None if v == "-" else float(v)) for k, v in (x.rsplit(" ", 1) for x in m.group(2).split(", "))}
        out.setdefault(r[0], [None, None])[int(r[1])] = dict(engine=m.group(1), seconds=int(r[-2]), referee=ref)
    return out


def split_table(lev, arms, choices=None):
    """per series: each arm's score, folds, fold SEs (and, with choices {arm: fold_choices}, each fold's engine and
    referee table)."""
    out = {}
    for name, r in sorted(lev.items()):
        row = {}
        for lab, key in arms.items():
            v = r.get(key) or {}
            folds = v.get("folds") or []
            q = [f.get("q") or {} for f in folds]
            if v.get("score") is None or len(q) != 2:
                row[lab] = None
                continue
            row[lab] = dict(score=round(v["score"], 5), folds=[x.get("score") for x in q],
                            se=[x.get("score_se") for x in q])
            if choices and lab in choices and name in choices[lab]:
                row[lab]["fold_engines"] = choices[lab][name]
        out[name] = row
    return out


def compare_split(tab, a, b):
    worse, better, diffs, names = [], [], [], []
    for name, row in tab.items():
        x, y = row.get(a), row.get(b)
        if not x or not y:
            continue
        d = x["score"] - y["score"]
        se = lambda r: math.sqrt(r["se"][0] ** 2 + r["se"][1] ** 2) / 2
        sd = math.sqrt(se(x) ** 2 + se(y) ** 2)
        both_lower = all(fa < fb for fa, fb in zip(x["folds"], y["folds"]))
        both_higher = all(fa > fb for fa, fb in zip(x["folds"], y["folds"]))
        diffs.append(d)
        names.append(name)
        if both_lower and d < -2 * sd:
            worse.append(dict(series=name, a=x["score"], b=y["score"], diff=round(d, 5), se_diff=round(sd, 5)))
        if both_higher and d > 2 * sd:
            better.append(dict(series=name, a=x["score"], b=y["score"], diff=round(d, 5), se_diff=round(sd, 5)))
    diffs = np.asarray(diffs)
    from scipy.stats import wilcoxon
    p = float(wilcoxon(diffs).pvalue) if len(diffs) and np.any(diffs != 0) else None
    return dict(a=a, b=b, n=len(diffs), a_higher=int((diffs > 0).sum()), a_lower=int((diffs < 0).sum()),
                median_a=round(float(np.median([tab[n][a]["score"] for n in names])), 4),
                median_b=round(float(np.median([tab[n][b]["score"] for n in names])), 4),
                wilcoxon_p=None if p is None else float(f"{p:.3g}"),
                worse_beyond_noise=worse, better_beyond_noise=better)


def gold_check(prj_dir, out_json, base="auto"):
    """each engine job's per-tilt shifts against base's (same project, same tilts): max |difference| (Å) and the
    engine the job reports."""
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    P = Project(prj_dir)
    d = json.load(open(out_json))
    jobs = {k[6:]: v["job"] for k, v in d.items() if k.startswith("align_") and isinstance(v, dict) and v.get("job")}
    def geo(j):
        s = TiltSeriesSet.load(P, P.job(j))
        return {s.series[i]["name"]: np.c_[np.asarray(s.tilts["x_shift_a"])[s.rows(i)],
                                           np.asarray(s.tilts["y_shift_a"])[s.rows(i)]].astype(float)
                for i in range(len(s.series))}
    g0 = geo(jobs[base])
    out = {}
    for arm, j in jobs.items():
        g = geo(j)
        eng = {x.get("name"): x.get("engine") for x in (d[f"align_{arm}"].get("series") or [])}
        out[arm] = {n: dict(engine=eng.get(n), max_shift_diff_a=round(float(np.nanmax(np.abs(g[n] - g0[n]))), 4))
                    for n in g0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sta", default="")
    ap.add_argument("--split", default="")
    ap.add_argument("--split-arms", default="")
    ap.add_argument("--split-runs", default="", help="ARM=OUT1+OUT2;LOG1+LOG2,...: each split arm's harness .out and "
                    "run logs (fold engines and referee tables)")
    ap.add_argument("--gold", default="", help="NAME=PROJECT=OUT.json,...: engine jobs of a --relion-star run (gold series)")
    ap.add_argument("--case", default="")
    a = ap.parse_args()
    rec = dict(record="Tilt-series alignment: progressive engine against IMOD on EMPIAR-10988 lamellae; default for "
                      "bead-free series", arguments=public_arguments(a), rules=dict(
        band_noise=BAND_NOISE, shell="one Fourier shell of the bin-2 refinement (96 px, 6.74 A per px)",
        split_worse="lower on both folds and two-fold mean difference beyond 2 SE (feature hold-out score_se)"))
    sta = {}
    for name, path in pairs(a.sta).items():
        if not os.path.isfile(path):
            continue
        r = sta_rows(path)
        sta[name] = dict(arms=r, judged={f"{x}_vs_{y}": judge_sta(r, x, y) for x, y in (
            ("progressive_at", "imod_mag"), ("progressive", "imod_mag"), ("auto", "imod_mag"), ("imod", "imod_mag"),
            ("progressive_at", "auto"), ("progressive", "auto"), ("auto_prog", "auto"), ("auto_v4", "auto"),
            ("auto_v4b", "auto"))})
    rec["sta"] = sta
    if a.split:
        arms = pairs(a.split_arms)
        choices = {}
        for item in [x for x in a.split_runs.split(",") if x]:
            lab, files = item.split("=", 1)
            outs, logs = files.split(";")
            choices[lab] = fold_choices(outs.split("+"), logs.split("+"))
        tab = split_table(json.load(open(a.split)), arms, choices)
        rec["split"] = dict(series=tab, comparisons=[compare_split(tab, x, "auto") for x in arms if x != "auto"])
    rec["gold"] = {}
    for item in [x for x in a.gold.split(",") if x]:
        name, prj, out = item.split("=", 2)
        rec["gold"][name] = gold_check(prj, out)
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("split",)}, default=str)[:4000])
    for c in (rec.get("split") or {}).get("comparisons", []):
        print(json.dumps(c))


if __name__ == "__main__":
    main()
