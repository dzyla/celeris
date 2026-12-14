# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Equivalence test (TOST, Welch) of the 8-bit particle format against float16, from the particle-format record.

Usage: python scripts/pstore_tost.py [--record records/data/particle-format.json]
                                     [--out records/data/pstore-equivalence.json]

Pre-registration: records/benchmarks/pstore-equivalence.md. Families as the record labels them (null =
float16 and float16 + rounding-sized noise; 8-bit = int8 stacks + offset replicates; 'repeat' left out). Endpoints:
band score (map-model where the set has a model, else half-map) and fsc143_a. Margins +-0.005 and +-0.05 A. The 90 %
Welch interval of mean(8-bit) - mean(null) inside the margin = equivalent; wholly outside = not equivalent; else
inconclusive. Pooled: inverse-variance mean of the per-set differences (public sets; all sets), 90 % normal interval.
"""
import argparse
import json
import math

from scipy import stats

MARGIN = {"score": 0.005, "fsc143_a": 0.05}
FLOOR = {"score": 0.0001 / math.sqrt(12), "fsc143_a": 0.001 / math.sqrt(12)}  # the record's rounding
PUBLIC = ("bgal153k", "bgal450", "hcn1", "cb1", "stain")


def _value(row, endpoint):
    if endpoint == "fsc143_a":
        return row["fsc143_a"]
    return row["mm_band"] if row.get("mm_band") is not None else row["half_band"]


def _mean_var(xs, floor):
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, max(v, floor ** 2)


def welch(a, b, floor, margin):
    """a = 8-bit values, b = null values: difference, 90 % interval, TOST p, verdict."""
    ma, va = _mean_var(a, floor)
    mb, vb = _mean_var(b, floor)
    se2 = va / len(a) + vb / len(b)
    se = math.sqrt(se2)
    df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    d = ma - mb
    t = stats.t.ppf(0.95, df)
    lo, hi = d - t * se, d + t * se
    p_lower = 1 - stats.t.cdf((d + margin) / se, df)   # H0: d <= -margin
    p_upper = stats.t.cdf((d - margin) / se, df)       # H0: d >= +margin
    if -margin < lo and hi < margin:
        verdict = "equivalent"
    elif hi < -margin or lo > margin:
        verdict = "not equivalent"
    else:
        verdict = "inconclusive"
    return {"n_int8": len(a), "n_null": len(b), "mean_int8": ma, "mean_null": mb, "diff": d, "se": se, "df": df,
            "ci90": [lo, hi], "p_tost": max(p_lower, p_upper), "margin": margin, "verdict": verdict}


def pooled(rows, margin):
    w = [1 / r["se"] ** 2 for r in rows]
    d = sum(wi * r["diff"] for wi, r in zip(w, rows)) / sum(w)
    se = math.sqrt(1 / sum(w))
    z = stats.norm.ppf(0.95)
    lo, hi = d - z * se, d + z * se
    ok = -margin < lo and hi < margin
    q = sum(wi * (r["diff"] - d) ** 2 for wi, r in zip(w, rows))   # Cochran's Q, heterogeneity
    return {"sets": len(rows), "diff": d, "se": se, "ci90": [lo, hi], "margin": margin,
            "verdict": "equivalent" if ok else ("not equivalent" if hi < -margin or lo > margin else "inconclusive"),
            "cochran_q": q, "q_df": len(rows) - 1, "q_p": 1 - stats.chi2.cdf(q, len(rows) - 1) if len(rows) > 1 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="records/data/particle-format.json")
    ap.add_argument("--out", default="records/data/pstore-equivalence.json")
    a = ap.parse_args()
    rec = json.load(open(a.record))
    out = {"what": "E5: TOST (Welch) of the 8-bit particle format against float16",
           "protocol": "records/benchmarks/pstore-equivalence.md",
           "source": "records/data/particle-format.json (Celeris 792fb11b)",
           "margins": MARGIN, "alpha_each_side": 0.05, "tests": [], "pooled": []}
    for s in rec["sets"]:
        for job in ("reconstruct", "refine3d"):
            rows = s.get(job) or []
            for ep in MARGIN:
                a8 = [_value(r, ep) for r in rows if r["family"] == "int8"]
                nl = [_value(r, ep) for r in rows if r["family"] == "null"]
                res = welch(a8, nl, FLOOR[ep], MARGIN[ep])
                res.update(set=s["key"], job=job, endpoint=ep,
                           score_kind="map-model" if ep == "score" and rows[0].get("mm_band") is not None
                           else ("half-map" if ep == "score" else "fsc143_a"))
                out["tests"].append(res)
    for job in ("reconstruct", "refine3d"):
        for ep in MARGIN:
            for name, keep in (("public", PUBLIC), ("all", None)):
                rows = [t for t in out["tests"] if t["job"] == job and t["endpoint"] == ep
                        and (keep is None or t["set"] in keep)]
                p = pooled(rows, MARGIN[ep])
                p.update(job=job, endpoint=ep, group=name, sets_in=[t["set"] for t in rows])
                out["pooled"].append(p)
    n_bad = [t for t in out["tests"] if t["verdict"] != "equivalent"]
    out["overall"] = ("equivalent" if not n_bad else
                      "not shown: " + ", ".join(f"{t['set']} {t['job']} {t['endpoint']} {t['verdict']}" for t in n_bad))
    json.dump(out, open(a.out, "w"), indent=1)
    for t in out["tests"]:
        print(f"{t['set']:11s} {t['job']:11s} {t['endpoint']:8s} n={t['n_int8']}/{t['n_null']:<2d} "
              f"diff={t['diff']:+.5f} ci90=[{t['ci90'][0]:+.5f},{t['ci90'][1]:+.5f}] p={t['p_tost']:.2g} {t['verdict']}")
    for p in out["pooled"]:
        print(f"POOLED {p['group']:6s} {p['job']:11s} {p['endpoint']:8s} k={p['sets']} diff={p['diff']:+.5f} "
              f"ci90=[{p['ci90'][0]:+.5f},{p['ci90'][1]:+.5f}] Q p={p['q_p']} {p['verdict']}")
    print("OVERALL", out["overall"])


if __name__ == "__main__":
    main()
