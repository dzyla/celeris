# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CaBLAM on ideal backbones built from phi / psi (CPU, < 1 s).

    - an alpha helix and a beta strand: every measured residue is in the reference's favoured region (no outlier,
      none disfavoured), high in the helix / strand reference respectively, and the first and last two residues of a
      chain have no values;
    - mu_in / mu_out / nu / theta are the dihedrals and angle of their definition (Williams et al. 2018);
    - a flipped peptide in the helix (its O turned 180 deg about the C-alpha - C-alpha line, the C-alpha trace
      unchanged) is a CaBLAM outlier at the residues whose nu it enters, and nowhere else;
    - a chain break (C-alphas > 4.5 A apart) leaves the residues within two of it unmeasured;
    - ModelValidate's report has the summary keys and the per-residue level.

    pytest -q tests/test_cablam.py
"""
import math

import numpy as np

from celeris import cablam
from celeris import modelval as mv
from celeris.modelgeom import dihedral, residues


def _place(a, b, c, bond, angle, tors):
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = math.radians(angle), math.radians(tors)
    d2 = np.array([-bond * math.cos(th), bond * math.sin(th) * math.cos(ph), bond * math.sin(th) * math.sin(ph)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def _chain(phi, psi, name="ALA", chain="A", start=1, shift=None):
    """N, CA, C, O per residue from phi / psi (deg), ideal bonds and angles, trans peptides."""
    k = len(phi)
    N = [np.array([0.0, 1.4, 0.3])]
    CA = [np.array([0.0, 0.0, 0.0])]
    C = [_place(np.array([1.0, 2.0, 0.0]), N[0], CA[0], 1.525, 111.2, -60.0)]
    for i in range(1, k):
        N.append(_place(N[i - 1], CA[i - 1], C[i - 1], 1.329, 116.2, psi[i - 1]))
        CA.append(_place(CA[i - 1], C[i - 1], N[i], 1.458, 121.7, 180.0))
        C.append(_place(C[i - 1], N[i], CA[i], 1.525, 111.2, phi[i]))
    O = [_place(N[i], CA[i], C[i], 1.231, 120.5, psi[i] + 180.0) for i in range(k)]
    rows = []
    for i in range(k):
        for nm, x in (("N", N[i]), ("CA", CA[i]), ("C", C[i]), ("O", O[i])):
            rows.append((x + (shift if shift is not None else 0), nm, name if isinstance(name, str) else name[i],
                         str(start + i)))
    na = len(rows)
    return mv.Model(xyz=np.array([r[0] for r in rows]), element=np.array([r[1][0] for r in rows]),
                    b=np.full(na, 20.0, np.float32), occ=np.ones(na, np.float32), name=np.array([r[1] for r in rows]),
                    resname=np.array([r[2] for r in rows]), chain=np.array([chain] * na),
                    resseq=np.array([r[3] for r in rows]), het=np.zeros(na, bool))


def _cat(*ms):
    return mv.Model(*(np.concatenate([getattr(m, f) for m in ms]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))


def test_helix_strand_ends():
    k = 20
    for phi, psi, ss in ((-57.0, -47.0, "alpha"), (-120.0, 130.0, "beta")):
        m = _chain([phi] * k, [psi] * k)
        c = cablam.validate(m)
        meas = np.isfinite(c["cablam"])
        assert meas.tolist() == [False] * 2 + [True] * (k - 4) + [False] * 2
        assert np.all(c["cablam"][meas] > cablam.DISFAVORED), (ss, c["cablam"][meas].min())
        assert np.all(c["ca_level"][meas] > cablam.CA_OUTLIER)
        assert c["summary"]["cablam_outliers_pct"] == 0 and c["summary"]["cablam_residues"] == k - 4
        other = "beta" if ss == "alpha" else "alpha"
        assert np.median(c[ss][meas]) > 0.3 and np.median(c[ss][meas]) > np.median(c[other][meas]), (ss, c[ss][meas])


def test_definitions():
    rng = np.random.default_rng(0)
    m = _chain(rng.uniform(-150, -50, 12), rng.uniform(-60, 160, 12))
    me = cablam.measures(m)
    ca = m.xyz[m.name == "CA"]
    o = m.xyz[m.name == "O"]
    i = 5
    assert abs(me["mu_in"][i] - dihedral(ca[i - 2], ca[i - 1], ca[i], ca[i + 1])) < 1e-9
    assert abs(me["mu_out"][i] - dihedral(ca[i - 1], ca[i], ca[i + 1], ca[i + 2])) < 1e-9
    u, v = ca[i - 1] - ca[i], ca[i + 1] - ca[i]
    assert abs(me["theta"][i] - math.degrees(math.acos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))) < 1e-9

    def foot(a, b, p):
        d = (b - a) / np.linalg.norm(b - a)
        return a + ((p - a) @ d) * d
    x1, x2 = foot(ca[i - 1], ca[i], o[i - 1]), foot(ca[i], ca[i + 1], o[i])
    assert abs(me["nu"][i] - dihedral(o[i - 1], x1, x2, o[i])) < 1e-9


def test_flipped_peptide_and_break():
    k = 24
    m = _chain([-57.0] * k, [-47.0] * k)
    j = 11                                               # the carbonyl O of residue j (peptide j - j+1) flipped
    ca = m.xyz[m.name == "CA"]
    io = np.flatnonzero(m.name == "O")[j]
    axis = (ca[j + 1] - ca[j]) / np.linalg.norm(ca[j + 1] - ca[j])
    p = m.xyz[io] - ca[j]
    m.xyz[io] = ca[j] + 2 * (p @ axis) * axis - p        # 180 deg about the C-alpha - C-alpha line
    c = cablam.validate(m)
    out = set(np.flatnonzero(c["cablam"] < cablam.OUTLIER).tolist())
    assert out and out <= {j, j + 1}, out                # nu(j) uses O(j-1), O(j); nu(j+1) uses O(j), O(j+1)
    assert np.all(c["ca_level"][np.isfinite(c["ca_level"])] > cablam.CA_OUTLIER)   # the C-alpha trace is unchanged
    # a break: a second piece far away in the same chain
    a = _chain([-57.0] * 10, [-47.0] * 10, start=1)
    b = _chain([-57.0] * 10, [-47.0] * 10, start=11, shift=np.array([30.0, 0, 0]))
    c2 = cablam.validate(_cat(a, b))
    assert np.isfinite(c2["cablam"]).tolist() == ([False] * 2 + [True] * 6 + [False] * 2) * 2


def test_report_keys():
    m = _chain([-57.0] * 30, [-47.0] * 30, name="ALA")
    rr = residues(m)
    out = cablam.for_report(m, rr, log=lambda *a: None)
    s = out["summary"]
    assert s["cablam_residues"] == 26 and s["cablam_outliers_pct"] == 0
    assert len(out["per_residue"]) == 30 and out["flagged"] == []
    g = cablam.grids()
    assert {(sp, c) for sp in ("co", "ca") for c in cablam.CLASSES} <= set(g)
    # classes: Gly and Pro have their own references
    assert cablam.residue_class(["GLY", "PRO", "ALA", "MSE"]).tolist() == ["gly", "pro", "general", "general"]
