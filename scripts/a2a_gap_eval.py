# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out reading of the a2a-gap change (records/benchmarks/a2a-gap.md, section 3).

    python scripts/a2a_gap_eval.py record STUDY_ROOT OUT.json     # rows + E1-scorer results of the study, no paths
    python scripts/a2a_gap_eval.py read OUT.json [--md OUT.md]      # the pre-registered verdicts and tables

STUDY_ROOT is a heldout_refine.py folder (HELDOUT_ROOT) whose rows.jsonl started as a copy of the E1 addendum's rows
and holds the two arms "Celeris base" and "Celeris fix" (heldout_refine.py celeris SET SEED --arm base|fix
--split-seed), scored with heldout_relion_mask.py score SET (E1's scorer, the protocol maps' common mask and
placement). Readings:
1. a2a / rool: Celeris fix vs RELION best configured (the addendum's choice: a2a RELION mask, rool RELION mask Blush),
   the addendum's rule 2 (heldout_relion_mask._verdict). Pass: not "RELION best configured ahead".
2. Each held-out E1 set: fix vs base; "fix worse" when both median differences (docked once, per map) are below -F,
   F = max(2 x the larger seed spread, FLOOR_MIN). Pass: no set "fix worse".
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEV = ("a2a", "rool")
HELD_OUT = ("fas", "trpv5", "cnga1", "sir", "p26s", "iswi", "rnap0")
RELION_BEST = {"a2a": "RELION mask", "rool": "RELION mask Blush"}      # the addendum's best configured arm
ARMS = ("Celeris base", "Celeris fix")
FLOOR_MIN = 0.002


def record(a):
    import heldout_refine as H
    root = os.path.abspath(a.root)
    out = dict(what="a2a-gap held-out test: Celeris baseline vs Celeris with the fix, E1 sets, E1 scorer",
               protocol="records/benchmarks/a2a-gap.md", made_by="scripts/a2a_gap_eval.py (record)",
               rows=[], scores={})
    for line in open(os.path.join(root, "rows.jsonl")):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("program") not in ARMS or r.get("superseded"):
            continue
        keep = {k: r.get(k) for k in ("set", "program", "seed", "status", "job_seconds", "wall_s", "resolution_own_a",
                                      "particles", "commit", "split_seed") if r.get(k) is not None}
        keep["gpu"] = H._card(r.get("gpus"))
        out["rows"].append(keep)
    for f in sorted(glob.glob(os.path.join(root, "score", "*", "csbench_score.json"))):
        name = os.path.basename(os.path.dirname(f))
        cs = json.load(open(f))
        per = {}
        for nm, m in cs["maps"].items():
            do = m.get("dock_once") or {}
            per[nm] = dict(b1_once=do.get("map_model_band_mean_common_mask"),
                           b1_per_map=m.get("map_model_band_mean_common_mask"),
                           b2_once=do.get("map_model_band2_mean_common_mask"),
                           mm05_once=do.get("map_model_masked_05_a"), res_0143_a=m.get("res_0143_a"))
        out["scores"][name] = dict(maps=per, dock_once=cs.get("dock_once"), mask=cs.get("mask"),
                                   mask_from=cs.get("mask_from"), finished=cs.get("finished"))
    txt = json.dumps(out, indent=1, default=str).replace(root, "<run dir>")
    txt = re.sub(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", "GPU", txt)
    from public_record import leftovers
    left = [(w, v) for w, v in leftovers(json.loads(txt)) if not (isinstance(v, str) and v.startswith(("internal/", "records/", "scripts/")))]
    if left:
        raise SystemExit(f"record: path-like values left: {left[:5]}")
    open(a.out, "w").write(txt)
    print("wrote", a.out)


def _arm(maps, prog):
    """The arm's seeds 1-3 with both placements scored (fewer: the reading is incomplete)."""
    xs = []
    for nm, m in maps.items():
        p, _, seed = nm.rpartition(" seed ")
        if p == prog and m.get("b1_once") is not None and m.get("b1_per_map") is not None and int(seed) in (1, 2, 3):
            xs.append(dict(seed=int(seed), b1c=m["b1_once"], b1p=m["b1_per_map"], b2=m.get("b2_once")))
    return sorted(xs, key=lambda x: x["seed"])


def _spread(xs):
    v = [x["b1c"] for x in xs]
    return max(v) - min(v) if v else None


def fix_vs_base(F_, B_):
    """Reading 2: (verdict, median diff once, per map, floor)."""
    floor = max(2 * max(_spread(F_), _spread(B_)), FLOOR_MIN)
    d1 = st.median(x["b1c"] for x in F_) - st.median(x["b1c"] for x in B_)
    d2 = st.median(x["b1p"] for x in F_) - st.median(x["b1p"] for x in B_)
    v = "fix worse" if (d1 < -floor and d2 < -floor) else "fix better" if (d1 > floor and d2 > floor) else "within"
    return v, round(d1, 4), round(d2, 4), round(floor, 4)


def read(a):
    import heldout_relion_mask as R
    rec = json.load(open(a.json))
    lines, ok1, ok2 = [], True, True
    lines.append("| Set | Celeris base (seeds 1 / 2 / 3) | Celeris fix | RELION best configured | Reading |")
    lines.append("|---|---|---|---|---|")
    for s in DEV + HELD_OUT:
        sc = rec["scores"].get(s)
        if not sc:
            lines.append(f"| {s} | not scored | | | |")
            ok1 = ok1 and s not in DEV
            ok2 = ok2 and s not in HELD_OUT
            continue
        B_, F_ = _arm(sc["maps"], "Celeris base"), _arm(sc["maps"], "Celeris fix")
        fmt = lambda xs: " / ".join(f"{x['b1c']:.3f}" for x in xs) + (f" (median {st.median(x['b1c'] for x in xs):.3f})" if xs else "")  # noqa: E731
        rb = ""
        if len(B_) < 3 or len(F_) < 3:
            reading = "fix vs base: incomplete"
            ok2 = False if s in HELD_OUT else ok2
        else:
            v, d1, d2, fl = fix_vs_base(F_, B_)
            reading = f"fix vs base: {v} ({d1:+.4f} once, {d2:+.4f} per map, floor {fl:.4f})"
            if s in HELD_OUT and v == "fix worse":
                ok2 = False
        if s in DEV:
            Q = [dict(seed=x["seed"], b1c=x["b1c"], b1p=x["b1p"]) for x in _arm(sc["maps"], RELION_BEST[s])]
            rb = fmt(Q)
            vd = R._verdict(F_, Q, "Celeris fix", "RELION best configured") if len(F_) >= 3 and len(Q) >= 3 else None
            if vd is not None:
                reading += (f"; fix vs RELION best configured ({RELION_BEST[s]}): {vd['with_floor']} (rule 1 "
                            f"{vd['frozen']}; {vd['median_diff']:+.4f} once, {vd['median_diff_per_map']:+.4f} per map, "
                            f"floor {vd['floor']:.4f})")
                if vd["with_floor"] == "RELION best configured ahead":
                    ok1 = False
            else:
                ok1 = False
        lines.append(f"| {s} | {fmt(B_)} | {fmt(F_)} | {rb} | {reading} |")
    lines.append("")
    lines.append(f"Reading 1 (a2a, rool not behind RELION best configured): {'pass' if ok1 else 'FAIL'}")
    lines.append(f"Reading 2 (no held-out set fix worse): {'pass' if ok2 else 'FAIL'}")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record")
    p.add_argument("root")
    p.add_argument("out")
    p = sub.add_parser("read")
    p.add_argument("json")
    p.add_argument("--md")
    a = ap.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
