# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ImportParticles' automatic contrast decision (importparticles._flip_sign, rule proteincontrast.decide) on real
particle sets with a known answer: each set as stored and negated, with its particle size given and unknown. CPU.

    CELERIS_DEVICE=cpu python scripts/import_contrast_eval.py CASES.json --out RESULT.json

CASES.json (private: it names the data):

    [{"case": "c01", "kind": "large icosahedral virus, dense core", "source": "/path/particles.star",
      "radius_a": 475, "apix": 1.31, "project_dir": "", "truth": "white", "previous": "dark"}, ...]

source: a .star / .cs / .csg (read as ImportParticles reads it; apix and project_dir as its settings) or an Extract job
folder of a project (export.job_source: a project's own stack, white as written). truth: the protein contrast as
stored ("white" / "dark"). previous: what the earlier rule decided (copied into the record). The result
keeps case IDs, kinds and numbers only (scripts/public_record.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from celeris import importparticles as ip          # noqa: E402
from public_record import public_arguments          # noqa: E402

KEEP = ("decision", "rule", "edge_ratio", "edge_white_a", "edge_dark_a", "subsets", "subset_ratio_min",
        "subset_ratio_max", "profile_max", "profile_min", "centre", "images", "background", "reason")


def open_case(c: dict):
    if os.path.isdir(c["source"]):
        from celeris.export import job_source
        return job_source(c["source"])
    return ip.open_input(c["source"], c.get("project_dir") or None, float(c.get("apix") or 0.0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cases")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cases = json.load(open(a.cases))
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        src = open_case(c)
        sample = ip._contrast_sample(src)
        base = getattr(src, "sign", None)
        one = dict(case=c["case"], kind=c.get("kind", ""), truth=c["truth"], previous=c.get("previous"),
                   box_a=round(float(src.box * src.apix)), radius_a=c.get("radius_a"),
                   defocus_median_a=round(float(np.median(np.asarray(src.ctf)[:, 0]))), kv=float(src.optics.voltage_kv))
        for neg in (False, True):
            src.sign = None if base is None and not neg else (
                (np.ones(src.N, np.float32) if base is None else np.asarray(base, np.float32)) * (-1.0 if neg else 1.0))
            want = c["truth"] if not neg else {"white": "dark", "dark": "white"}[c["truth"]]
            for given in (True, False):
                info = {}
                ip._flip_sign(src, sample, float(c["radius_a"]) if given else None, info)
                r = {k: info.get(k) for k in KEEP if info.get(k) is not None}
                r["right"] = r.get("decision") == want
                one[("negated" if neg else "stored") + ("_size_given" if given else "_size_unknown")] = r
        src.sign = base
        one["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(one)
        print(json.dumps({k: (v if not isinstance(v, dict) else {x: v[x] for x in ("decision", "edge_ratio",
                         "subset_ratio_min", "right") if x in v}) for k, v in one.items()}), flush=True)
    wrong = [(r["case"], k) for r in rows for k, v in r.items() if isinstance(v, dict) and not v["right"]]
    out = dict(script="scripts/import_contrast_eval.py", arguments=public_arguments(a), date=time.strftime("%Y-%m-%d"),
               cases=rows, decisions=4 * len(rows), wrong_or_undetermined=wrong)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{4 * len(rows)} decisions, {len(wrong)} not right: {wrong}")


if __name__ == "__main__":
    main()
