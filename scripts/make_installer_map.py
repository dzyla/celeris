# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The atoms of the protein the installer's window draws (celeris/web/installmap.bin): the potassium channel KcsA of
Streptomyces lividans, PDB entry 1BL8 (four chains, residues 23-119; X-ray, 3.2 Å; Doyle et al. 1998, Science 280:69).
PDB entries are free of copyright (CC0 1.0). The page (celeris/web/installmap.js) computes the map from the atoms.

    python scripts/make_installer_map.py 1BL8.cif.gz        # from https://files.rcsb.org/download/1BL8.cif.gz

The protein's heavy atoms (first alternate position; no water, no ions), centred and turned so that the longest axis
(here the channel's four-fold axis) is vertical (y), the chains' C-terminal ends down. The file, little-endian: the
number of atoms (uint16); x, y, z of each (int16, 1/50 Å); then one byte per atom: its chain (0-3) times 16 plus how far
from the main chain it is (0 N, CA, C, O; 1 CB, 2 CG, ... from the atom's name)."""
from __future__ import annotations

import gzip
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web", "installmap.bin")
DEPTH = {"A": 0, "B": 1, "G": 2, "D": 3, "E": 4, "Z": 5, "H": 6}


def atoms(path: str) -> list[tuple]:
    """x, y, z, residue number, atom name and chain of the protein's heavy atoms."""
    names, out = [], []
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            if line.startswith("_atom_site."):
                names.append(line.split(".")[1].strip())
            elif line.startswith("ATOM "):
                col = dict(zip(names, line.split()))
                if col["label_alt_id"] in ".A?" and col["type_symbol"] != "H" and col.get("pdbx_PDB_model_num", "1") == "1":
                    out.append((float(col["Cartn_x"]), float(col["Cartn_y"]), float(col["Cartn_z"]), int(col["auth_seq_id"]),
                                col["label_atom_id"].strip('"'), col["auth_asym_id"]))
    return out


def main():
    rows = atoms(sys.argv[1])
    chains = sorted({r[5] for r in rows})
    assert len(chains) <= 4, "the page colours at most four chains"
    xyz = np.array([r[:3] for r in rows], np.float64)
    xyz -= xyz.mean(0)
    _, vec = np.linalg.eigh(np.cov(xyz.T))                  # (ascending: the last is the longest axis)
    axes = np.stack([vec[:, 1], vec[:, 2], vec[:, 0]], 1)      # x: second longest, y: longest, z: shortest
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1                                       # a turn, never a mirror
    xyz = xyz @ axes
    last = max(r[3] for r in rows)
    if xyz[[i for i, r in enumerate(rows) if r[3] > last - 10], 1].mean() > 0:
        xyz[:, :2] *= -1                                       # (half a turn about z: the C-terminal ends down)
    q = np.round(xyz * 50).astype("<i2")
    flags = np.array([16 * chains.index(r[5]) + (0 if r[4] in ("N", "C", "O", "OXT") else DEPTH.get(r[4][1:2], 6))
                      for r in rows], np.uint8)
    data = np.array([len(rows)], "<u2").tobytes() + q.tobytes() + flags.tobytes()
    with open(OUT, "wb") as f:
        f.write(data)
    print(len(rows), "atoms in", len(chains), "chains, extent", np.ptp(xyz, 0).round(1), "A,", len(data), "bytes")


if __name__ == "__main__":
    main()
