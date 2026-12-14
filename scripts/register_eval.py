# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Register-scan evaluation on deposited models in their maps: stretches of 16
residues with clear density are retyped by a known shift (shift_register) and scanned; the scan should report the
inverse shift, and nothing on the stretches as deposited. Methods compared: "profile" (density reach in a cone) and
"rotamer" (built library rotamers per type, modelstretch.side_fit).

    python scripts/register_eval.py --session DIR --case case_r22 --out result.json [--n 8] [--device cuda]

DIR: an Exemplar session of the case (exemplar.start). The record keeps no paths.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def stretches(ed, n: int, length: int = 16) -> list:
    from celeris import modelbuild as mb
    eng = ed.eng
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    names = np.asarray(eng.T.res_name).astype(str)
    first = ch[np.flatnonzero(np.isin(names, mb.AMINO))[0]]
    rr = [r for r in range(eng.nres) if ch[r] == first and names[r] in mb.AMINO]
    ca = np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in rr])
    z = mb._density(eng, ca)
    out, k = [], 4
    while k + length + 4 < len(rr) and len(out) < n:
        w = rr[k:k + length]
        if w == list(range(w[0], w[0] + length)) and np.median(z[k:k + length]) >= 1.0:
            out.append(w)
            k += length + 6
        else:
            k += 3
    return out


def main(argv=None):
    import torch
    from celeris import api, exemplar
    from celeris.modeledit_api import ModelEditor
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    d = exemplar.read_session(a.session)
    prj = api.open(a.session)
    ed = ModelEditor(prj.store, d["jobs"]["edit"], device=torch.device(a.device), log=lambda *x: None)
    rows = []
    for w in stretches(ed, a.n):
        base = len(ed.eng.history)
        for sft in (0, 1, 2, -3):
            if sft:
                ed.shift_register(w, sft)
            for method in ("profile", "rotamer"):
                t = time.perf_counter()
                s = ed.register_scan(residues=w, method=method)
                rows.append(dict(start=int(w[0]), applied=sft, expect=-sft, method=method, best=s["best"], z=s["z"],
                                 margin=s["margin"], level=s["level"], seconds=round(time.perf_counter() - t, 2)))
                print(rows[-1], flush=True)
            while len(ed.eng.history) > base:
                ed.undo()
    summ = {}
    for m in ("profile", "rotamer"):
        R = [r for r in rows if r["method"] == m]
        sh = [r for r in R if r["applied"]]
        tr = [r for r in R if not r["applied"]]
        summ[m] = dict(shifted=len(sh), found_best=sum(r["best"] == r["expect"] for r in sh),
                       flagged=sum(r["best"] == r["expect"] and r["level"] in ("shifted", "possible") for r in sh),
                       true=len(tr), true_flagged=sum(r["level"] in ("shifted", "possible") for r in tr),
                       z_found=[r["z"] for r in sh if r["best"] == r["expect"]], z_true=[r["z"] for r in tr])
    out = dict(case=a.case, rows=rows, summary=summ, arguments=public_arguments(a))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps({m: {k: v for k, v in s.items() if not k.startswith("z_")} for m, s in summ.items()}))


if __name__ == "__main__":
    main()
