# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build celeris/restraint_data/cdl.npz, the conformation-dependent library of backbone geometry (CDL v1.2; Berkholz
et al. 2009, Moriarty et al. 2014), from cctbx's table (mmtbx/conformation_dependent_library/cdl_database.py, BSD
licence, see restraint_data/LICENSE.cctbx.txt). The file is read as data (ast.literal_eval), never executed.

    python scripts/build_cdl.py cdl_database.py LICENSE.txt [--commit SHA]

cdl.npz: table (8 classes, 36 phi bins, 36 psi bins, 12 terms, 2: mean, esd), NaN where the table has none; bins at
-180, -170, ..., 170 deg; classes and terms as listed in the file (CLASSES, TERMS)."""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil

import numpy as np

CLASSES = ("NonPGIV_nonxpro", "NonPGIV_xpro", "IleVal_nonxpro", "IleVal_xpro", "Gly_nonxpro", "Gly_xpro", "Pro_nonxpro", "Pro_xpro")
# the table's twelve (mean, esd) pairs, in its order: angles C(i-1)-N-CA, N-CA-CB, N-CA-C, CB-CA-C, CA-C-O, CA-C-N(i+1),
# O-C-N(i+1); bonds C(i-1)-N, N-CA, CA-CB, CA-C, C-O
TERMS = ("CNA", "NAB", "NAC", "BAC", "ACO", "ACN", "OCN", "CN", "NA", "AB", "AC", "CO")
OUT = os.path.join(os.path.dirname(__file__), "..", "celeris", "restraint_data")


def read_table(path: str) -> dict:
    """The dictionary literal, then the file's own fill-ins, interpreted statement by statement with the same sharing
    as Python's: `X = cdl_database['X']`, `X[phi, psi] = X[phi2, psi2]` (the same list) and `X[phi, psi][k] = value`."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    db, alias = None, {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tg, v = node.targets[0], node.value
        if isinstance(tg, ast.Name) and tg.id == "cdl_database" and db is None and isinstance(v, ast.Dict):
            db = ast.literal_eval(v)
        elif db is None:
            continue
        elif isinstance(tg, ast.Name) and isinstance(v, ast.Subscript) and getattr(v.value, "id", "") == "cdl_database":
            alias[tg.id] = db[ast.literal_eval(v.slice)]
        elif isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Name) and isinstance(v, ast.Subscript):
            alias[tg.value.id][ast.literal_eval(tg.slice)] = alias[v.value.id][ast.literal_eval(v.slice)]
        elif isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Subscript) and isinstance(v, ast.Constant):
            alias[tg.value.value.id][ast.literal_eval(tg.value.slice)][ast.literal_eval(tg.slice)] = v.value
    if db is None:
        raise SystemExit(f"{path}: no cdl_database dictionary")
    return db


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table")
    p.add_argument("licence")
    p.add_argument("--commit", default="")
    a = p.parse_args()
    db = read_table(a.table)
    out = np.full((len(CLASSES), 36, 36, len(TERMS), 2), np.nan, np.float32)
    n = 0
    for c, name in enumerate(CLASSES):
        for (phi, psi), row in db[name].items():
            v = np.asarray(row[2:], np.float64).reshape(len(TERMS), 2)
            v[v[:, 0] < 0] = np.nan
            out[c, (phi + 180) // 10 % 36, (psi + 180) // 10 % 36] = v
            n += 1
    np.savez_compressed(os.path.join(OUT, "cdl.npz"), table=out, classes=np.asarray(CLASSES), terms=np.asarray(TERMS))
    shutil.copy(a.licence, os.path.join(OUT, "LICENSE.cctbx.txt"))
    src = os.path.join(OUT, "SOURCES.json")
    S = json.load(open(src))
    S["cdl"] = dict(url="https://github.com/cctbx/cctbx_project (mmtbx/conformation_dependent_library/cdl_database.py)",
                    licence="BSD-style (LBNL), see LICENSE.cctbx.txt", version="CDL v1.2",
                    attribution="Conformation-dependent library of backbone geometry, Berkholz, Shapovalov, Dunbrack & Karplus "
                                "2009 (Structure 17, 1316), Moriarty, Tronrud, Adams & Karplus 2014; table from cctbx, "
                                "The Regents of the University of California, through Lawrence Berkeley National Laboratory",
                    commit=a.commit, command="python scripts/build_cdl.py cdl_database.py LICENSE.txt --commit SHA")
    json.dump(S, open(src, "w"), indent=1)
    print(f"{n} bins of {len(CLASSES)} classes -> cdl.npz")


if __name__ == "__main__":
    main()
