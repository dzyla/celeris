# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""NCS copy matching (modelncs.find / compare) on models with known copies: which chains come out as one group, with the
identity, the worst differing stretch and the local structural agreement of every pair the page would show.

    python scripts/ncs_eval.py --hzh 1HZH.cif --herceptin 1N8Z.cif [--more 6CVM.cif 6KFH.cif ...] [--out result.json]

Cases:
  fabs          1HZH (intact IgG b12: heavy chains H, K; light L, M) with 1N8Z's Herceptin Fab (light A, heavy B; humanised
                IgG1 / kappa: the same constant domains) moved 150 A away as chains P (light) and Q (heavy). Right: {H, K},
                {L, M}, P and Q alone.
  cdr_h3        + a third Herceptin Fab heavy chain (R) with five residues of CDR-H3 changed (a different antibody of the
                same germline: identity ~0.98): R alone; + a point mutant (S, one residue changed): S with Q.
  --more        any model: its groups as found (6CVM: one group of 4, 6KFH: one of 8 before and after the change).
Measured: modelncs.py's docstring has the numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import modelncs as mn  # noqa: E402
from celeris import modelval as mv  # noqa: E402


class Model:
    def __init__(self, m):
        keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D")) & ~np.asarray(m.het, bool)
        self.model = mv.subset(m, np.flatnonzero(keep))
        self.x = np.asarray(self.model.xyz, np.float64)
        self.topo, self.ncs, self.edit_path = ("eval", id(self)), None, None


def cat(parts):
    return mv.Model(*[np.concatenate([getattr(p, f) for p in parts]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het", "altloc")])


def chain(m, c, new, shift=(0.0, 0.0, 0.0)):
    y = mv.subset(m, np.flatnonzero(np.asarray(m.chain).astype(str) == c))
    y.xyz = np.asarray(y.xyz, np.float64) + np.asarray(shift)
    y.chain = np.full(len(y), new, dtype=object).astype(str)
    return y


def mutate(m, nums, to="ALA"):
    y = mv.subset(m, np.arange(len(m)))
    rn = y.resname.astype(object)
    hit = np.isin(y.resseq.astype(str), [str(n) for n in nums])
    rn[hit] = to
    keep = ~hit | np.isin(y.name.astype(str), ("N", "CA", "C", "O", "CB"))
    y.resname = rn.astype(str)
    return mv.subset(y, np.flatnonzero(keep))


def report(name, m):
    N = mn.find(Model(m))
    groups = [g["chains"] for g in N["groups"]]
    rows = dict(case=name, groups=groups, members={}, near=[])
    print(f"== {name}: groups {groups}")
    for g in N["groups"]:
        for c, v in g["members"].items():
            rows["members"][f"{c} vs {g['chains'][0]}"] = v
            print(f"   {c} with {g['chains'][0]}: identity {v['identity']}, {v['differences']} differences (worst {v['worst']} "
                  f"in {mn.WINDOW}), local {v['local']}, rmsd {v['rmsd']} A ({v['by']})")
        for v in g["near"]:
            rows["near"].append(v)
            print(f"   not a copy: {v['chain']} vs {v['of']}: {v['why']} (identity {v['identity']}, local {v['local']})")
    for v in N["near"]:
        rows["near"].append(v)
        print(f"   not a copy: {v['chain']} vs {v['of']}: {v['why']} (identity {v['identity']}, local {v['local']})")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hzh", required=True)
    ap.add_argument("--herceptin", required=True)
    ap.add_argument("--more", nargs="*", default=[])
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    hzh, her = mv.read_model(a.hzh), mv.read_model(a.herceptin)
    far = (150.0, 0.0, 0.0)
    base = [chain(hzh, c, c) for c in ("H", "K", "L", "M")] + [chain(her, "A", "P", far), chain(her, "B", "Q", far)]
    out = [report("fabs", cat(base))]
    h3 = [n for n in range(99, 104)]                       # Herceptin heavy chain CDR-H3 (WGGDGFYAMDY: 99-108)
    R = mutate(chain(her, "B", "R", (0.0, 150.0, 0.0)), h3)
    S = mutate(chain(her, "B", "S", (0.0, -150.0, 0.0)), [60])
    out.append(report("cdr_h3", cat(base + [R, S])))
    for p in a.more:
        out.append(report(os.path.basename(p), mv.read_model(p)))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
