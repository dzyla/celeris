# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map-model FSC crossings of ModelValidate on validation_benchmark.py's pairs, without the rest of the report: the map
read and padded as validation_benchmark.py `ours` reads it (importmap._header, _cube), the model's first conformer
(modelval.one_conformer, as modelval.report), modelval.validate without half maps or Q-scores. The unmasked and masked
map-model FSC 0.5 / 0.143 crossings are those modelval.report puts in its summary (they depend only on the map, the
model and the model mask). Used to recompute the `fsc05_unmasked` side table of records/data/model-benchmark.json
(script and arguments written into the record's `recomputed` block).

    python scripts/validation_fsc_unmasked.py --pairs PAIRS.csv --data DATA --out OUT.json [--threads 8]
    python scripts/validation_fsc_unmasked.py --apply OUT.json --record records/data/model-benchmark.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

KEYS = ("map_model_0.5_a", "map_model_0.143_a", "map_model_masked_0.5_a", "map_model_masked_0.143_a")


def measure(a):
    import torch
    import validation_benchmark as vb
    from celeris import modelval as mv
    from celeris.importmap import _cube, _header
    from public_record import public_arguments
    torch.set_num_threads(a.threads)
    commit = subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short=9", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    rows = []
    for r in vb.read_pairs(a.pairs):
        _d, mp, cif, _x = vb._files(r, a.data)
        t0 = time.perf_counter()
        v, apix, o = _header(mp)
        v, o, _padded = _cube(v, o, apix)
        m = mv.one_conformer(mv.read_model(cif))
        s = mv.validate(v, m, apix, None, None, o, q=False, log=lambda *x: None)["summary"]
        row = dict(entry=r["pdb"].lower(), **{k: s.get(k) for k in KEYS}, seconds=round(time.perf_counter() - t0, 1))
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = dict(script="scripts/validation_fsc_unmasked.py",
               script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               celeris_commit=commit, date=time.strftime("%Y-%m-%d"), device="cpu", threads=a.threads,
               arguments=public_arguments(a), entries=rows)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


def apply(a):
    """Write the recomputed unmasked map-model FSC 0.5 into the record's validate arm (ours, within, agreement)."""
    res = json.load(open(a.apply))
    rec = json.load(open(a.record))
    got = {e["entry"]: e["map_model_0.5_a"] for e in res["entries"]}
    xs = []
    for row in rec["validate"]["per_entry"]:
        m = row["metrics"].get("fsc05_unmasked")
        if not m:
            continue
        m["ours"] = got[row["entry"]]
        m["within"] = abs(m["ours"] - m["reference"]) <= m["tol"] + 1e-9
        xs.append(m)
    g = rec["validate"]["agreement"]["fsc05_unmasked"]
    d = np.array([x["ours"] - x["reference"] for x in xs], float)
    g.update(n=len(xs), within=int(sum(x["within"] for x in xs)), share=float(np.mean([x["within"] for x in xs])),
             mean_diff=float(d.mean()), sd_diff=float(d.std(ddof=1)), max_abs_diff=float(np.abs(d).max()))
    rec["validate"].setdefault("recomputed", {})["fsc05_unmasked"] = {k: res[k] for k in
        ("script", "script_sha256", "celeris_commit", "date", "device", "threads", "arguments")}
    with open(a.record, "w") as f:
        json.dump(rec, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", default=os.path.join(HERE, "data", "validation_pairs.csv"))
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--apply", default="", help="a result file of this script, written into --record")
    p.add_argument("--record", default="")
    a = p.parse_args()
    apply(a) if a.apply else measure(a)


if __name__ == "__main__":
    main()
