# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The moving protein of the wiki's figure on local refinement: celeris/web/wikispike.js from PDB 7A94 (SARS-CoV-2 spike with
one ACE2 bound; Benton et al. 2020, public domain), every second C-alpha seen from the side.

    python scripts/wiki_figures/demo_spike.py 7a94.cif        # https://files.rcsb.org/download/7A94.cif

The view has the trimer's axis upright and the bound receptor in the plane of the picture. Three lists in whole Å, x y per
residue (y down): the body, the receptor-binding domain (RBD, residues 333-527) that holds the receptor, and the receptor.
The origin is the hinge, where the RBD's two ends leave the body.
"""
from __future__ import annotations

import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "celeris", "web", "wikispike.js")
FIRST, LAST = 333, 527


def chains(path: str) -> dict[str, dict[int, np.ndarray]]:
    """{author chain: {author residue number: C-alpha xyz, Å}} of an mmCIF file's protein."""
    cols, out = [], {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("_atom_site."):
                cols.append(ln.strip().split(".")[1])
            elif ln.startswith("ATOM") and cols:
                v = dict(zip(cols, ln.split()))
                if v["label_atom_id"] == "CA" and v["label_alt_id"] in (".", "A"):
                    out.setdefault(v["auth_asym_id"], {})[int(v["auth_seq_id"])] = np.array([float(v[f"Cartn_{c}"]) for c in "xyz"])
    return out


def main(path: str):
    c = chains(path)
    ace2 = np.array(list(c.pop("D").values()))
    rbds = {k: np.array([p for r, p in v.items() if FIRST <= r <= LAST]) for k, v in c.items()}
    near = {k: np.linalg.norm(v[:, None] - ace2[None], axis=2).min() for k, v in rbds.items()}
    up = min(near, key=near.get)
    print("closest approach to the receptor, Å:", {k: round(float(v), 1) for k, v in near.items()}, "-> chain", up)
    hinge = np.mean([c[up][r] for r in (FIRST - 3, FIRST - 2, FIRST - 1, LAST + 1, LAST + 2, LAST + 3) if r in c[up]], 0)
    body = np.array([p for k, v in c.items() for r, p in v.items() if k != up or not FIRST <= r <= LAST])
    # the trimer's axis: the direction normal to the triangle of equal residues in the stalk (S2), all three chains alike
    same = [r for r in range(700, 1140) if all(r in v for v in c.values())]
    tri = np.array([[v[r] for v in c.values()] for r in same])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    _, _, vt = np.linalg.svd(n, full_matrices=False)
    up_ax = vt[0] * np.sign((ace2.mean(0) - body.mean(0)) @ vt[0])
    across = (ace2.mean(0) - tri.mean((0, 1)))
    across -= (across @ up_ax) * up_ax
    across /= np.linalg.norm(across)
    flat = [np.round((x[::2] - hinge) @ np.array([across, -up_ax]).T).astype(int) for x in (body, rbds[up], ace2)]
    for name, v in zip(("body", "RBD", "receptor"), flat):
        print(f"{name}: {len(v)} points, x {v[:, 0].min()} .. {v[:, 0].max()}, y {v[:, 1].min()} .. {v[:, 1].max()}, centre {v.mean(0).round()}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("// SARS-CoV-2 spike with one ACE2 bound, PDB 7A94, from the side: every second C-alpha in Å, x y per residue (y down), the\n"
                 "// hinge of the receptor-binding domain at 0 0. Written by scripts/wiki_figures/demo_spike.py; used by wikidemo.js.\n"
                 "'use strict';\nvar CELERIS_WIKI_SPIKE = {\n")
        for name, v in zip(("body", "rbd", "ace2"), flat):
            q = v.ravel().tolist()
            fh.write(f"{name}: [\n" + "".join(",".join(map(str, q[i:i + 28])) + ",\n" for i in range(0, len(q), 28)) + "],\n")
        fh.write("};\n")
    print(f"{os.path.getsize(OUT) / 1024:.1f} KB")


if __name__ == "__main__":
    main(sys.argv[1])
