# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Merge picks (celeris/mergepicks.py) on the picking head to head's pick sets: two or three pickers' kept picks merged
per micrograph by mergepicks.merge, scored as each picker alone is, against the sets' reference particles.

    python scripts/picking/merge_eval.py SET [SET ...] [--pairs blob+dpgen,tmpl+dpgen,...] [--json FILE]
                                        [--private NAME ...] [--save]

$PICKBENCH = the head to head's work root (scripts/picking/h2h.py): arms/<set>/h2h_<arm>.npz (the picks as each
picker kept them on the set's odd micrographs) are read, nothing is written there. Arms: blob (Pick, automatic blob),
tmpl (Pick with the even half's templates), dpgen (DeepPick, the shipped general model), topaz (Topaz, for reference).
Per pair: the kept picks of each arm -> merge(rule, min_sources) at 0.5 x the set's diameter (MergePicks' default
min_distance_a) -> kept precision / recall at 0.25 x diameter (pb.score_arm, one-to-one greedy) on the odd micrographs,
the same scoring as h2h.py's pick_curve. Arms alone are scored by the same call. Pick level only: no Extract / 2D.
--save: the blob + dpgen merges (rank, min_sources 1 and 2) written as arms h2h_mrg_bd1 / h2h_mrg_agree (new files only), so
`h2h.py chain SET mrg_bd1 own` takes them through Extract -> Class2D -> the selection rule as it took each picker.
Set names in the record: pick_threshold_eval.public_name.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import pb  # noqa: E402
from h2h import _load_npz, halves  # noqa: E402
from pick_threshold_eval import public_name  # noqa: E402
from public_record import public_arguments  # noqa: E402
from celeris.mergepicks import merge  # noqa: E402

ARMS = ("blob", "tmpl", "dpgen", "topaz")
PAIRS = ("blob+dpgen", "tmpl+dpgen", "blob+tmpl", "blob+tmpl+dpgen")
VARIANTS = (("rank", 1), ("rank", 2), ("first", 1))


def kept(rows: dict) -> dict:
    out = {}
    for st, r in rows.items():
        k = np.asarray(r["keep"]) > 0
        out[st] = dict(xy_a=np.asarray(r["xy_a"], np.float64)[k], score=np.asarray(r["score"], np.float64)[k])
    return out


def merged(arms: list, stems: list, dist: float, rule: str, need: int) -> dict:
    out = {}
    for st in stems:
        ins = [a.get(st, dict(xy_a=np.zeros((0, 2)), score=np.zeros(0))) for a in arms]
        m = merge([z["xy_a"] for z in ins], [z["score"] for z in ins], dist, rule, need)
        out[st] = dict(xy_a=m["xy"], score=m["score"], keep=np.ones(len(m["xy"]), bool),
                       source=np.asarray(m["source"]))
    return out


def per_source(rows: dict, n: int) -> list:
    c = np.zeros(n, np.int64)
    for r in rows.values():
        c += np.bincount(r["source"], minlength=n)
    return [int(x) for x in c]


def score(rows, s, stems):
    sc = pb.score_arm(rows, s.truth, stems, s.diameter)
    keys = ("n_truth", "kept", "kept_precision", "kept_recall", "kept_per_truth")
    out = {k: sc.get(k) for k in keys}
    p, r = out["kept_precision"] or 0.0, out["kept_recall"] or 0.0
    out["f1"] = round(2 * p * r / (p + r), 3) if p + r else 0.0
    return out


SAVE = {"mrg_bd1": ("blob+dpgen", "rank", 1), "mrg_agree": ("blob+dpgen", "rank", 2)}


def run_set(name: str, pairs: list, save: bool = False) -> dict:
    s = pb.BenchSet(name)
    _, odd = halves(s)
    have = {a: kept(_load_npz(pb.arm_path(name, f"h2h_{a}"))) for a in ARMS
            if os.path.exists(pb.arm_path(name, f"h2h_{a}"))}
    stems = [st for st in odd if st in s.truth or any(st in a for a in have.values())]
    rec = dict(diameter_a=s.diameter, micrographs=len(stems), alone={}, merged={})
    for a, rows in have.items():
        rec["alone"][a] = score({k: dict(v, keep=np.ones(len(v["score"]), bool)) for k, v in rows.items()}, s, stems)
    dist = 0.5 * s.diameter
    for pair in pairs:
        names = pair.split("+")
        if not all(n in have for n in names):
            continue
        for rule, need in VARIANTS:
            if need > len(names):
                continue
            rows = merged([have[n] for n in names], stems, dist, rule, need)
            r = score(rows, s, stems)
            r["per_source"] = dict(zip(names, per_source(rows, len(names))))
            rec["merged"][f"{pair}:{rule}:{need}"] = r
    for arm, (pair, rule, need) in SAVE.items() if save else ():
        names = pair.split("+")
        if all(n in have for n in names) and not os.path.exists(pb.arm_path(name, f"h2h_{arm}")):
            rows = merged([have[n] for n in names], stems, dist, rule, need)
            pb.save_arm(name, f"h2h_{arm}", {k: dict(xy_a=v["xy_a"], score=v["score"], keep=v["keep"])
                                              for k, v in rows.items()}, pair=pair, rule=rule, min_sources=need)
    return rec


def table(record: dict) -> str:
    lines = []
    for sname, rec in record["sets"].items():
        lines.append(f"\n{sname} (diameter {rec['diameter_a']:.0f} A, {rec['micrographs']} micrographs, "
                     f"{next(iter(rec['alone'].values()))['n_truth']} reference particles)")
        lines.append(f"  {'arm':28s} {'kept':>7s} {'P':>6s} {'R':>6s} {'F1':>6s} {'/ref':>5s}")
        for a, r in list(rec["alone"].items()) + list(rec["merged"].items()):
            lines.append(f"  {a:28s} {r['kept']:7d} {r['kept_precision']:6.3f} {r['kept_recall']:6.3f} "
                         f"{r['f1']:6.3f} {r['kept_per_truth']:5.2f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--json", default="")
    ap.add_argument("--private", nargs="*", default=[])
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    record = dict(arguments=dict(public_arguments(a), sets=[public_name(n, a.private) for n in a.sets], private=None),
                  sets={})
    for name in a.sets:
        record["sets"][public_name(name, a.private)] = run_set(name, a.pairs.split(","), a.save)
    print(table(record))
    if a.json:
        with open(a.json + ".tmp", "w") as f:
            json.dump(record, f, indent=1)
        os.replace(a.json + ".tmp", a.json)


if __name__ == "__main__":
    main()
