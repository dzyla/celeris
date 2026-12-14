# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The example protein of the wiki's interactive figures: celeris/web/wikimodel.js from PDB 5A1A (beta-galactosidase,
public domain), the C-alpha positions of chain A in the frame of the tetramer's three two-fold axes.

    python scripts/wiki_figures/demo_model.py 5a1a.cif        # https://files.rcsb.org/download/5A1A.cif

The D2 tetramer is (x, y, z), (x, -y, -z), (-x, y, -z), (-x, -y, z) of the chain; the script checks that against the
file's chains B, C and D. Stored as whole tenths of an Å.
"""
from __future__ import annotations

import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "celeris", "web", "wikimodel.js")


def chains(path: str) -> dict[str, np.ndarray]:
    """{chain: C-alpha xyz (n, 3), Å, in residue order} of an mmCIF file's protein chains (author chain names)."""
    cols, out = [], {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("_atom_site."):
                cols.append(ln.strip().split(".")[1])
            elif ln.startswith("ATOM") and cols:
                v = dict(zip(cols, ln.split()))
                if v["label_atom_id"] == "CA" and v["label_alt_id"] in (".", "A"):
                    out.setdefault(v["auth_asym_id"], []).append([float(v[f"Cartn_{c}"]) for c in "xyz"])
    return {k: np.asarray(v) for k, v in out.items()}


def rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation R with b ~ a R^T (both centred on the tetramer), least squares."""
    u, _, vt = np.linalg.svd(a.T @ b)
    return (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt).T


def main(path: str):
    c = chains(path)
    if len({len(v) for v in c.values()}) != 1 or len(c) != 4:
        raise SystemExit(f"expected four equal chains, got { {k: len(v) for k, v in c.items()} }")
    mid = np.concatenate(list(c.values())).mean(0)
    a, *rest = (v - mid for _, v in sorted(c.items()))
    axes = []
    for b in rest:                                  # the two-fold axis: the eigenvector of R with eigenvalue 1
        w, v = np.linalg.eigh((lambda r: r + r.T)(rotation(a, b)))
        axes.append(v[:, -1])
    u, _, vt = np.linalg.svd(np.asarray(axes))      # the nearest orthogonal frame
    frame = u @ vt
    if np.linalg.det(frame) < 0:                    # a right-handed frame: the protein keeps its hand
        frame[2] *= -1
    p, rest = a @ frame.T, [b @ frame.T for b in rest]
    for b, s in zip(rest, ((1, -1, -1), (-1, 1, -1), (-1, -1, 1))):
        rms = np.sqrt(((p * s - b) ** 2).sum(1).mean())
        print(f"two-fold {s}: rms {rms:.3f} Å")
        if rms > 0.5:
            raise SystemExit("the chains are not the D2 copies of chain A")
    v = np.round(p * 10).astype(int)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("// Beta-galactosidase, PDB 5A1A: C-alpha positions of one chain in 0.1 Å, x y z per residue, in the frame of the\n"
                 "// tetramer's two-fold axes. Written by scripts/wiki_figures/demo_model.py; used by wikidemo.js.\n"
                 "'use strict';\nvar CELERIS_WIKI_MODEL = [\n")
        flat = v.ravel().tolist()
        for i in range(0, len(flat), 24):
            fh.write(",".join(map(str, flat[i:i + 24])) + ",\n")
        fh.write("];\n")
    ext = np.ptp(np.concatenate([p * s for s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]), 0)
    print(f"{len(v)} residues, tetramer {ext.round()} Å, {os.path.getsize(OUT) / 1024:.1f} KB")


if __name__ == "__main__":
    main(sys.argv[1])
