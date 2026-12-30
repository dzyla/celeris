# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EMRinger on synthetic models with a known answer (CPU, a few seconds).

Residues are built one by one on a lattice 12 A apart (backbone N, CA, C, O, CB and a side chain to the delta atom),
each turned at random; a map is made from them by modelval.model_map and low-passed to 3 A. Then:
    - the gamma positions of the scan sit at the asked chi1, at the model's CB-G bond length and CA-CB-G angle;
    - side chains placed in their rotamers (chi1 60 / 180 / 300) give a high score, at random chi1 ~0, all off-rotamer
      (chi1 0 / 120 / 240) a negative one - the backbone and CB are the same in all three models;
    - Gly / Ala / Pro and the gamma-branched Val / Thr / Ile, and residues without a gamma atom, are not scanned;
    - the paper's statistic: 1,547 rotameric of 2,102 peaks over 3,439 residues gives 3.05 (its T20S example);
      the rotameric bins of the published rule (phenix.emringer's) and of the Methods text.

    pytest -q tests/test_emringer.py
"""
import math

import numpy as np
import torch

from celeris import emringer as er
from celeris import modelval as mv
from celeris.modelgeom import dihedral

APIX = 1.0


def _place(a, b, c, bond, angle, tors):
    """NeRF: the point d with |cd| = bond, angle bcd, dihedral abcd (deg)."""
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = math.radians(angle), math.radians(tors)
    d2 = np.array([-bond * math.cos(th), bond * math.sin(th) * math.cos(ph), bond * math.sin(th) * math.sin(ph)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def _rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _model(chi1, names=None, seed=0, spacing=12.0):
    """One residue per chi1 value on a cubic lattice; names: residue names (default MET: CB CG SD CE)."""
    rng = np.random.default_rng(seed)
    k = len(chi1)
    side = int(math.ceil(k ** (1 / 3)))
    rows = []
    for i, chi in enumerate(chi1):
        rn = names[i] if names is not None else "MET"
        n = np.array([1.458, 0.0, 0.0])
        ca = np.zeros(3)
        c = 1.525 * np.array([math.cos(math.radians(111.0)), math.sin(math.radians(111.0)), 0.0])
        o = _place(n, ca, c, 1.231, 120.5, 0.0)
        cb = _place(c, n, ca, 1.530, 110.5, -122.6)                       # L-amino acid C-beta
        atoms = [("N", "N", n), ("CA", "C", ca), ("C", "C", c), ("O", "O", o)]
        if rn != "GLY":
            atoms.append(("CB", "C", cb))
        g = _place(n, ca, cb, 1.52, 114.0, chi)
        d = _place(ca, cb, g, 1.81, 112.7, 180.0)
        side_atoms = {"MET": [("CG", "C", g), ("SD", "S", d)], "SER": [("OG", "O", g)], "CYS": [("SG", "S", g)],
                      "VAL": [("CG1", "C", g)], "THR": [("OG1", "O", g)], "ILE": [("CG1", "C", g), ("CD1", "C", d)],
                      "PRO": [("CG", "C", g)], "ALA": [], "GLY": []}
        atoms += side_atoms.get(rn, [("CG", "C", g), ("CD", "C", d)])
        R = _rot(rng)
        cen = (np.array([i % side, (i // side) % side, i // side ** 2]) + 1.0) * spacing
        for nm, el, x in atoms:
            rows.append((cen + R @ x, el, nm, rn, str(i + 1)))
    xyz = np.array([r[0] for r in rows])
    na = len(rows)
    return mv.Model(xyz=xyz, element=np.array([r[1] for r in rows]), b=np.full(na, 20.0, np.float32),
                    occ=np.ones(na, np.float32), name=np.array([r[2] for r in rows]),
                    resname=np.array([r[3] for r in rows]), chain=np.array(["A"] * na),
                    resseq=np.array([r[4] for r in rows]), het=np.zeros(na, bool)), int((side + 1) * spacing / APIX)


def _map(m, n):
    from celeris.modelfit import lowpass
    v = mv.model_map(m, n, APIX, dev=torch.device("cpu"))
    return lowpass(v, APIX, 3.0)


def test_scan_geometry():
    m, _ = _model([60.0, 200.0, 290.0])
    sa = er.scan_atoms(m)
    x = m.xyz
    pos = er.scan_positions(x[sa["N"]], x[sa["CA"]], x[sa["CB"]], x[sa["G"]])
    assert pos.shape == (3, 72, 3)
    chi = np.mod(dihedral(x[sa["N"]][:, None], x[sa["CA"]][:, None], x[sa["CB"]][:, None], pos), 360)
    d = np.abs((chi - er.ANGLES[None] + 180) % 360 - 180)
    assert d.max() < 1e-6
    bond = np.linalg.norm(pos - x[sa["CB"]][:, None], axis=-1)
    assert np.abs(bond - 1.52).max() < 1e-6
    assert er.is_rotameric_symmetric(er.ANGLES).sum() == 39 and abs(er.P_ROTAMERIC - 39 / 72) < 1e-12
    # the published rule (phenix.emringer's): chi1 35 .. 90 deg and its +120 / +240 copies, 36 of 72
    on = er.ANGLES[er.is_rotameric(er.ANGLES)]
    assert len(on) == 36 and on.min() == 35 and 90 in on and 95 not in on and 30 not in on


def test_rotameric_random_off():
    rng = np.random.default_rng(1)
    k = 343
    rot = rng.choice([60.0, 180.0, 300.0], k) + rng.normal(0, 8, k)        # rotamers with a spread
    rnd = rng.uniform(0, 360, k)
    off = rng.choice([0.0, 120.0, 240.0], k) + rng.normal(0, 8, k)
    scores = {}
    for name, chi in (("rotameric", rot), ("random", rnd), ("off", off)):
        m, n = _model(chi)
        e = er.score(_map(m, n), m, APIX)
        assert e["residues_scanned"] == k
        # the peak follows the side chain that made the map (pulled by up to ~20 deg by the backbone at 3 A)
        dev = np.abs((e["peak_chi1"] - np.mod(chi, 360) + 180) % 360 - 180)
        assert np.median(dev) <= 15, (name, np.median(dev))
        scores[name] = e["score"]
    assert scores["rotameric"] > 6, scores
    assert abs(scores["random"]) < 1.0, scores
    assert scores["off"] < -3, scores
    # the model's own side chains are not read: the same backbone with other chi1 gives the same score
    m1, n = _model(rot)
    m2, _ = _model(off)
    v = _map(m1, n)
    assert er.score(v, m1, APIX)["score"] == er.score(v, m2, APIX)["score"]
    # nor the map's scale
    assert abs(er.score(3.7 * v, m1, APIX)["score"] - er.score(v, m1, APIX)["score"]) < 1e-9


def test_residues_scanned():
    names = ["MET", "GLY", "ALA", "PRO", "VAL", "THR", "ILE", "SER", "CYS", "LYS", "GLU"]
    m, n = _model([180.0] * len(names), names)
    e = er.score(_map(m, n), m, APIX)
    from celeris.modelgeom import residues
    rr = residues(m)
    scanned = set(np.asarray(rr["name"])[e["residue"]])
    assert scanned == {"MET", "SER", "CYS", "LYS", "GLU"}
    assert e["residues_scanned"] == 5
    chi = e["per_residue_chi1"]
    assert np.isnan(chi[[1, 2, 3, 4, 5, 6]]).all() and np.isfinite(chi[[0, 7, 8, 9, 10]]).all()
    # a residue without its gamma atom is skipped
    keep = ~((m.resname == "LYS") & (m.name == "CG"))
    e2 = er.score(_map(m, n), mv.subset(m, keep), APIX)
    assert e2["residues_scanned"] == 4
    # no residue to scan: no score
    gly = mv.subset(m, m.resname == "GLY")
    assert er.score(_map(m, n), gly, APIX)["score"] is None


def test_paper_statistic():
    # Barad et al. 2015, T20S (EMD-5623): 1,547 rotameric and 555 non-rotameric peaks above the best cutoff, 3,439
    # residues scanned, EMRinger score 3.05 (the repository's table of the paper's Fig. 2d)
    p = er.P_ROTAMERIC
    n, k, L = 1547 + 555, 1547, 3439
    z = (k - p * n) / math.sqrt(p * (1 - p) * n)
    assert abs(10 * z / math.sqrt(L) - 3.05) < 0.01
    pv = np.r_[np.full(k, 2.0), np.full(555, 2.0), np.full(L - n, 0.5)]
    pc = np.r_[np.full(k, 180.0), np.full(555, 120.0), np.full(L - n, 0.0)]
    s = er.cutoff_scan(pv, er.is_rotameric(pc), 1.0, L)
    assert abs(np.nanmax(s["scores"]) - 3.05) < 0.01


def test_report_keys():
    m, n = _model(np.random.default_rng(3).choice([60.0, 180.0, 300.0], 64))
    v = _map(m, n).numpy()
    r = mv.report(v, m, APIX, res_a=3.0, q=False, geometry=False, log=lambda *a: None)
    s = r["summary"]
    assert s["emringer_score"] > 3 and s["emringer_residues"] == 64
    assert "emringer_chi1" in r["residues"] and len(r["residues"]["emringer_chi1"]) == 64
    # CaBLAM rides along (isolated residues: nothing to measure)
    assert s["cablam_residues"] == 0 and len(r["residues"]["cablam"]) == 64 and r["cablam"]["flagged"] == []
    pay = er.payload(r["emringer"])
    assert len(pay["scan"]["score"]) == er.N_CUTOFFS and sum(pay["histogram"]["all"]) == 64


def test_scan_ends_at_the_first_cutoff_without_a_rotameric_peak():
    """The score is the largest over the cutoffs before the first one with no rotameric peak above it, where
    phenix.emringer ends its scan. The counts are 9DG1's in EMD-46821 (390 residues scanned, 5.2 A): Phenix 1.21.2
    reports -1.002656 at its 9th cutoff (54 peaks, 22 rotameric); the cutoffs with 1 - 7 peaks and none rotameric
    score -0.55 to -1.46, and the last three (one peak) were returned as the score before."""
    n = np.array([284, 245, 219, 189, 147, 119, 89, 70, 54, 38, 26, 12, 10, 7, 6, 2, 2, 1, 1, 1])
    k = np.array([137, 117, 102, 86, 63, 53, 35, 28, 22, 13, 8, 2, 1, 0, 0, 0, 0, 0, 0, 0])
    p = er.P_ROTAMERIC
    sc = dict(n_above=n, n_rotameric=k, scores=10 * (k - p * n) / np.sqrt(p * (1 - p) * n) / np.sqrt(390))
    assert int(np.nanargmax(sc["scores"])) >= 17 and abs(np.nanmax(sc["scores"]) + 0.550) < 1e-3
    b = er.best_cutoff(sc)
    assert b == 8 and abs(sc["scores"][b] + 1.002656) < 5e-4
    # every peak rotameric down to the last cutoff (7A4M in EMD-11638: 27 .. 1 peaks, all rotameric): the scan runs on
    n2, k2 = np.array([132, 61, 27, 6, 1]), np.array([110, 58, 27, 6, 1])
    s2 = dict(n_above=n2, n_rotameric=k2, scores=10 * (k2 - p * n2) / np.sqrt(p * (1 - p) * n2) / np.sqrt(150))
    assert er.best_cutoff(s2) == int(np.argmax(s2["scores"]))
