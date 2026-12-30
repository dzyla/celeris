# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""M24 map choice: which validation maps' deposited models are symmetric about the box centre (RELION frames).

python -I symfind.py VAL.txt DATA OUT.json   (DATA/models/<pdb>.cif.gz, DATA/headers/<EMD>.xml)
Rule (fixed before any Structor run): C-alphas of the deposited protein (first model, first conformer); centre =
voxel n // 2 of the deposited map grid in the model frame ((origin + n // 2) x voxel); a group holds when, for every
non-identity operator, >= 0.9 of the C-alphas have another C-alpha within 2 A of their image; the largest group that
holds (by order) is taken.
"""
import json
import re
import sys

import gemmi
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, sys.argv[4]) if len(sys.argv) > 4 else None
from celeris.abinitio import symmetry_ops  # noqa: E402

GROUPS = [f"C{n}" for n in range(2, 13)] + [f"D{n}" for n in range(2, 13)] + ["T", "O", "I"]


def hdr(path):
    t = open(path).read()
    m = t[t.index("<map "):]
    m = m[:m.index("</map>")]
    g = lambda tag: [float(x) for x in re.findall(rf"<{tag}>\s*<col>([-\d.]+)</col>\s*<row>([-\d.]+)</row>\s*<sec>([-\d.]+)</sec>", m, re.S)[0]]
    dims, org = g("dimensions"), g("origin")
    sp = [float(x) for x in re.findall(r'<pixel_spacing>\s*<x[^>]*>([\d.]+)</x>\s*<y[^>]*>([\d.]+)</y>\s*<z[^>]*>([\d.]+)</z>', m, re.S)[0]]
    pg = re.findall(r"<point_group>([^<]*)", t)
    return dims, org, sp, (pg[0] if pg else "")


def cas(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    out, chains = [], []
    for ch in st[0]:
        for r in ch:
            if gemmi.find_tabulated_residue(r.name) is None or not gemmi.find_tabulated_residue(r.name).is_amino_acid():
                continue
            a = r.find_atom("CA", "*")
            if a:
                out.append(a.pos.tolist())
                chains.append(ch.name)
    return np.asarray(out), chains


def share(x, c, ops):
    tree = cKDTree(x)
    sh = []
    for S in ops[1:]:
        y = (x - c) @ S.T + c
        d, _ = tree.query(y)
        sh.append(float((d < 2.0).mean()))
    return sh


def main():
    rows = []
    for line in open(sys.argv[1]):
        emd, pdb, res = line.split()
        dims, org, sp, pg = hdr(f"{sys.argv[2]}/headers/{emd}.xml")
        x, chains = cas(f"{sys.argv[2]}/models/{pdb}.cif.gz")
        # map axes col,row,sec = x,y,z assumed (checked: mapc/mapr/maps 1 2 3 for every val map below is not in the
        # XML; the run itself uses the job's own frame and refines the centre by <= 3 A)
        c = np.array([(org[i] + dims[i] // 2) * sp[i] for i in range(3)])
        best, held = "C1", {}
        for gname in GROUPS:
            ops = symmetry_ops(gname).double().numpy()
            k = int(np.argmin([np.abs(S - np.eye(3)).sum() for S in ops]))
            ops = np.concatenate([ops[k:k + 1], np.delete(ops, k, 0)])
            sh = share(x, c, ops)
            if min(sh) >= 0.9:
                held[gname] = round(min(sh), 3)
                if len(ops) > len(symmetry_ops(best)) if best != "C1" else True:
                    best = gname
        rows.append(dict(emdb=emd, pdb=pdb, res=float(res), stated=pg, n_ca=len(x), n_chains=len(set(chains)),
                         held=held, group=best, centre=c.round(2).tolist()))
        print(emd, pdb, res, "stated", pg or "-", "chains", len(set(chains)), "group", best, held, flush=True)
    json.dump(rows, open(sys.argv[3], "w"), indent=1)


main()
