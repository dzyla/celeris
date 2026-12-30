# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The layer-line index with predicted lines counted by position (helindex.IndexSettings.distinct_lines) against the
default count, on stored helical spectra with a known symmetry and on synthetic helices: where the true lattice ranks
among the families and the candidates under each.

    python scripts/helindex_distinct_eval.py --synthetic \\
        --case tmv --spectra /path/data/NNN/helspectra/res3.65.npz --truth 1.3985,22.04,1 [--width 180] \\
        [--case ... --spectra ... --truth ...] --out helindex-distinct-lines.json

--truth rise_A,twist_deg,cn (|twist|; a candidate matches within 1 % rise and 0.5 deg). --width: the filament width (A)
the Pick job gave, when known (else the class averages' edge). The record holds case IDs, no paths.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import helindex as hi                      # noqa: E402
from public_record import public_arguments              # noqa: E402

SYNTHETIC = [   # (id, rise, twist, cn, units (radius A, phi deg, z A), box, apix, radius)
    ("synthetic-c3-12A-30deg", 12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], 160, 2.0, 64.0),
    ("synthetic-c1-5.06A-101.2deg", 5.06, 101.21, 1, [(28.0, 0, 0), (15.0, 40, 1.5)], 150, 1.4, 32.0),
    ("synthetic-c1-4.8A-65deg", 4.8, 65.0, 1, [(30.0, 0, 0), (16.0, 40, 1.5)], 150, 1.4, 34.0),
    ("synthetic-c2-8A-47deg", 8.0, 47.0, 2, [(45.0, 0, 0), (25.0, 35, 3)], 160, 2.0, 50.0),
]


def match(c, truth):
    r, t, cn = truth
    return abs(c["rise_a"] - r) < 0.01 * r and abs(c["twist_deg"] - abs(t)) < 0.5 and int(c["cn"]) == int(cn)


def ranks(res, truth):
    """(family rank holding the truth as generator or member, candidate rank, the first family's generator)."""
    fam = next((f["rank"] for f in res["families"]
                if match(f["generator"], truth) or any(match(m, truth) for m in f["members"])), None)
    gen = next((f["rank"] for f in res["families"] if match(f["generator"], truth)), None)
    cand = next((i + 1 for i, c in enumerate(res["candidates"]) if match(c, truth)), None)
    g = res["families"][0]["generator"] if res["families"] else None
    return dict(family=fam, generator=gen, candidate=cand, families=len(res["families"]),
                first=None if g is None else [g["rise_a"], g["twist_deg"], g["cn"]],
                first_score=None if g is None else g["rank_score"], warnings=len(res.get("warnings") or []))


def run(index, truth):
    out = {}
    for name, flag in (("default", False), ("distinct", True)):
        t0 = time.perf_counter()
        r = index(flag)
        out[name] = dict(ranks(r, truth), seconds=round(time.perf_counter() - t0, 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--spectra", action="append", default=[])
    ap.add_argument("--truth", action="append", default=[])
    ap.add_argument("--width", action="append", default=[])
    ap.add_argument("--rise-max", type=float, default=30.0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not len(a.case) == len(a.spectra) == len(a.truth):
        ap.error("one --spectra and one --truth per --case")
    rows = []
    for k, (case, path, truth) in enumerate(zip(a.case, a.spectra, a.truth)):
        from celeris import helspectra as hs
        tr = tuple(float(x) for x in truth.split(","))
        d = hs.load(path)
        width = float(a.width[k]) if k < len(a.width) and float(a.width[k]) > 0 else None
        for label, group in (("consensus", None), ("all segments", 0)):
            if d["meta"].get("kind") == "map" and group is None:
                continue
            res = run(lambda flag: hi.index_spectra(d, group, hi.IndexSettings(rise_max_a=a.rise_max,
                                                                                distinct_lines=flag), width), tr)
            rows.append(dict(case=case, kind="stored spectra", lines_from=label, truth=list(tr), **res))
    if a.synthetic:
        import test_helindex as th
        for case, rise, twist, cn, units, box, apix, radius in SYNTHETIC:
            lg, dk = th._sum_ps(th._segments(rise, twist, cn, units, 60, box, apix, 3.0, 1.0), apix)
            lines = hi.observed_lines(lg, dk, radius)
            res = run(lambda flag: hi.index_lines(lines, dk, hi.IndexSettings(rise_max_a=a.rise_max,
                                                                              distinct_lines=flag), 8.0, radius),
                      (rise, twist, cn))
            rows.append(dict(case=case, kind="synthetic", lines_from=f"{len(lines)} lines", truth=[rise, twist, cn],
                             **res))
    print(f"{'case':30s} {'lines':13s} | default: family gen cand first | distinct: family gen cand first")
    for r in rows:
        d0, d1 = r["default"], r["distinct"]
        print(f"{r['case']:30s} {r['lines_from']:13s} | {d0['family']!s:>4} {d0['generator']!s:>4} {d0['candidate']!s:>4} "
              f"{d0['first']} | {d1['family']!s:>4} {d1['generator']!s:>4} {d1['candidate']!s:>4} {d1['first']}")
    rec = dict(arguments=public_arguments(a), rows=rows,
               note="rank of the true lattice: family (as generator or member), generator, candidate list; None = absent")
    if a.out:
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
