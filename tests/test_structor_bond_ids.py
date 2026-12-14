# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import numpy as np

from celeris import modelbuild as mb
from celeris import modelval as mv
from celeris import structor_start as ss
from celeris.modelzone import cat_models


def _residue(name, number, x, het=False):
    atoms = ["N", "CA", "C", "CB"]
    coords = [[x - 1, 0, 0], [x, 0, 0], [x + 1, 0, 0], [x, 1, 0]]
    if name == "CYS":
        atoms.append("SG")
        coords.append([x, 3, 0])
    return mb._make(atoms, [a[0] for a in atoms], coords, name, "A", number, 20, het=het)


def test_renumbered_cysteine_bonds_survive_a_ligand_at_the_destination(tmp_path):
    protein = [_residue("ALA", 1, 0), _residue("CYS", "2A", 4), _residue("CYS", 3, 8)]
    free = _residue("CYS", 2, 25, het=True)
    partner = mb._make(["C1"], ["C"], [[4, 5, 0]], "LIG", "B", 1, 20, het=True)
    m = cat_models([*protein, free, partner])
    m.links = [["A:2A:SG", "B:1:C1", "covale", None], ["A:2:SG", "B:1:C1", "covale", None]]
    m.ss = [("A:2A", "A:3")]

    out, _ = ss.merge(ss.Start(m, {"P": "ACC"}).model, None)
    path = str(tmp_path / "renumbered.cif")
    mv.write_cif(path, out)
    saved = mv.read_model(path)
    ligand_id = np.unique(saved.resseq[saved.het & (saved.resname == "CYS")]).item()
    assert ligand_id != "2"
    assert saved.links == [["A:2:SG", "B:1:C1", "covale", None], [f"A:{ligand_id}:SG", "B:1:C1", "covale", None]]
    assert saved.ss == [("A:2", "A:3")]
