# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""cryoSPARC's fitted optics (ctf/tilt_A, trefoil_A, tetra_A, anisomag, a per-group cs_mm) on import and export
(optics.CS_OPTICS / relion_row_from_cryosparc / cryosparc_odd / cryosparc_even, export.cryosparc_even_fields /
_cryosparc_odd_fields). The phases are compared with cryoSPARC's CTF model written out here (its own basis, not our
cos / sin form): the import's odd phase at k and the reader's k^4 phase at q = M k are cryoSPARC's at q, M = I +
anisomag, with Cs and without (coma then in RELION's Zernike terms); our fit written as cryoSPARC's fields gives the
same phases back; an ImportParticles job of a .cs with them applies them (images corrected per exposure group, CTF at
q as cryoSPARC's) and the .cs export of that job writes the input's values back. CPU, a few seconds. The GPU check on
simulated images (a CtfRefine's fit = the imported one, the same map) is tests/test_cryosparc_optics_gpu.py.

The model functions here (_cs_odd, _cs_quartic, _cs_chi) are the field model of optics.py's note (the standard
aberration expansion; signs, factors and component order measured on cryoSPARC's own outputs by
scripts/cryosparc_optics_blackbox.py; ctf/anisomag's M = I + A at q = M k, projection and CTF, by
scripts/cryosparc_anisomag_blackbox.py); these tests check the mapping against that model and our
reader against itself. The magnification matrices are not symmetric (a transposed matrix would fail).

    pytest -q tests/test_cryosparc_optics.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

from celeris import export as ex
from celeris import optics as op
from celeris.engine import Optics, quartic_phase

sys.path.insert(0, os.path.dirname(__file__))

TILT = {1: (3.0e3, -1.6e3), 2: (-2.2e3, 0.9e3)}          # ctf/tilt_A (A): Cs x 1.1 / 0.6 / 0.8 / 0.3 mrad at 2.7 mm
TREFOIL = {1: (1.5e3, -2.0e3), 2: (-0.8e3, 1.1e3)}        # ctf/trefoil_A (A)
TETRA = {1: (2.0e5, -1.5e5, 3.0e5, -2.0e5), 2: (-1.0e5, 2.5e5, -2.0e5, 1.5e5)}   # ctf/tetra_A (A)
ANISO = (0.006, 0.003, -0.001, -0.004)                     # ctf/anisomag (M - I, row by row; not symmetric)


def _cs_odd(tilt, tref, qx, qy, lam):
    """cryoSPARC's odd phase (rad) at q (1/A; numpy arrays or torch tensors, as the model functions here) of tilt_A,
    trefoil_A, without its shift term: axial coma B2 = tilt_A and threefold astigmatism A2 = trefoil_A of the wave
    aberration (2 pi / lambda) Re{B2 w conj(w)^2 + 1/3 A2 conj(w)^3}, w = lambda (qx + i qy) (optics.py's note on the
    fields; factors and signs pinned by tests/data/cleanroom)."""
    q2 = qx * qx + qy * qy
    c = 2 * math.pi * lam ** 2
    return c * (q2 * (tilt[0] * qx + tilt[1] * qy)
                + (tref[0] * (qx ** 3 - 3 * qx * qy * qy) + tref[1] * (3 * qx * qx * qy - qy ** 3)) / 3)


def _cs_quartic(cs_mm, tetra, qx, qy, lam):
    """cryoSPARC's k^4 phase (rad) at q (1/A) of ctf/cs_mm and ctf/tetra_A, in our chi's sign (-(2 pi / lambda) W):
    C3 = Cs, then tetra_A = star aberration S3 (|w|^2 Re{S3 conj(w)^2}) and fourfold astigmatism A3 (1/4 Re{A3
    conj(w)^4})."""
    q2 = qx * qx + qy * qy
    c = math.pi * lam ** 3
    return -c * (0.5 * cs_mm * 1e7 * q2 * q2
                 + 2 * q2 * (tetra[0] * (qx * qx - qy * qy) + tetra[1] * 2 * qx * qy)
                 + 0.5 * (tetra[2] * (qx ** 4 - 6 * qx * qx * qy * qy + qy ** 4)
                          + tetra[3] * 4 * qx * qy * (qx * qx - qy * qy)))


def _cs_chi(df1, df2, ang_rad, cs_mm, tetra, q0, qx, qy, lam):
    """cryoSPARC's even CTF phase at q (1/A) written as our chi (rad): defocus df1 along ang_rad, df2 across it
    (pi lambda df(t) |q|^2, df(t) = (df1 + df2) / 2 + (df1 - df2) / 2 cos 2 (t - ang)), the k^4 phase (_cs_quartic) and
    the amplitude contrast as the phase arcsin(q0)."""
    # df(t) |q|^2 in plain arithmetic (numpy arrays or torch tensors on any device): |q|^2 cos 2 (t - a) =
    # (qx^2 - qy^2) cos 2a + 2 qx qy sin 2a
    c2, s2 = math.cos(2 * ang_rad), math.sin(2 * ang_rad)
    dfq2 = 0.5 * (df1 + df2) * (qx * qx + qy * qy) + 0.5 * (df1 - df2) * ((qx * qx - qy * qy) * c2 + 2 * qx * qy * s2)
    return (math.pi * lam * dfq2 + _cs_quartic(cs_mm, tetra, qx, qy, lam)
            + math.asin(q0))


def _grid(s_max):
    r, t = np.meshgrid(np.linspace(0.05, 1.0, 20) * s_max, np.linspace(0, 2 * np.pi, 60, endpoint=False))
    return (r * np.cos(t)).ravel(), (r * np.sin(t)).ravel()


def _odd_at(fit, g, x, y):
    s = np.hypot(x, y)
    return fit.odd_phase(torch.as_tensor(s / fit.s_max, dtype=torch.float32),
                         torch.as_tensor(np.arctan2(y, x), dtype=torch.float32), g).double().numpy()


@pytest.mark.parametrize("cs_mm", [2.7, 0.0])
def test_import_reproduces_cryosparc_phases(cs_mm):
    """relion_row_from_cryosparc -> relion_import: our odd phase at k is cryoSPARC's at q = M k, the magnification is
    I + anisomag, and the reader's k^4 phase at q is cryoSPARC's (the group's own Cs and tetra_A); nothing left for the
    defocus or the phase shift. Cs = 0 (a corrected microscope): no beam tilt in mrad, the coma still applied."""
    O = Optics(300.0, cs_mm, 0.07)
    lam, sm = O.wavelength, 1 / 2.4
    cs_g = cs_mm + 0.04 if cs_mm else 0.0
    row = op.relion_row_from_cryosparc(TILT[1], TREFOIL[1], TETRA[1], ANISO, cs_g, O)
    assert ("rlnBeamTiltX" in row) == (cs_mm > 0)
    imp = op.relion_import({0: row}, O, sm)
    fit = imp["fit"]
    M = np.eye(2) + np.reshape(ANISO, (2, 2))
    np.testing.assert_allclose(fit.mag, M, atol=1e-12)
    assert imp["mag_applied"]
    kx, ky = _grid(sm)
    qx, qy = M[0, 0] * kx + M[0, 1] * ky, M[1, 0] * kx + M[1, 1] * ky
    want = _cs_odd(TILT[1], TREFOIL[1], qx, qy, lam)
    assert np.abs(want).max() > 0.3
    assert np.abs(_odd_at(fit, 0, kx, ky) - want).max() < 1e-4
    if cs_mm:                       # tilt_A / Cs in mrad at q (the fit's sign; RELION's is the other; the fit's own
        d, _ = ex.odd_at_q(fit, 0)  # beam_tilt_mrad is at k: within the magnification's 1 %)
        f = 2 * math.pi * cs_mm * 1e7 * lam ** 2 * sm ** 3
        np.testing.assert_allclose(d[:2] / f * 1e3, np.asarray(TILT[1]) / (cs_mm * 1e7) * 1e3, rtol=1e-6)
        np.testing.assert_allclose(fit.beam_tilt_mrad[0], np.asarray(TILT[1]) / (cs_mm * 1e7) * 1e3, rtol=0.02)
    opt = Optics(300.0, cs_mm, 0.07, even_u4=tuple(imp["even_u4"]), even_s_max=imp["even_s_max"])
    mine = quartic_phase(opt, torch.as_tensor(qx), torch.as_tensor(qy)).numpy()
    theirs = _cs_quartic(cs_g, TETRA[1], qx, qy, lam)
    assert np.abs(mine - theirs).max() < 1e-4
    g = imp["groups"][0]
    assert max(abs(v) for v in g["s2"]) < 1e-9 and abs(g["phase"]) < 1e-9


def test_nothing_fitted_gives_nothing():
    O = Optics(300.0, 2.7, 0.07)
    assert op.relion_row_from_cryosparc((0, 0), (0, 0), (0, 0, 0, 0), (0, 0, 0, 0), 2.7, O) == {}


def test_export_fields_reproduce_our_phases():
    """Our fit (odd phase at k, magnification, k^4 terms at the corrected frequency) as cryoSPARC's fields
    (odd_at_q + cryosparc_odd, cryosparc_even_fields): cryoSPARC's phases at q = M k are ours; back through the import
    the same fields again."""
    O = Optics(300.0, 2.7, 0.07)
    lam, sm = O.wavelength, 1 / 3.0
    coma = 2 * math.pi * O.cs_mm * 1e7 * lam ** 2 * sm ** 3
    M = np.array([[1.004, 0.0025], [-0.001, 0.997]])
    fit = op.OpticsFit(mag=M.tolist(), odd=[[0.1, -0.2, coma * 0.6e-3, coma * -0.4e-3, 0.35, -0.25]], even=[0.0] * 8,
                       s_max=sm)
    u4 = [0.8, -0.3, 0.2, 0.5, -0.4]
    po = dict(fit=fit, group=None, even=(u4, sm), ctf_mag=None)
    cs_mm, tetra = ex.cryosparc_even_fields(po, O)
    d, rest = ex.odd_at_q(fit, 0)
    assert rest < 1e-9
    tilt, tref = op.cryosparc_odd(d, sm, O)
    qx, qy = _grid(sm)
    Mi = np.linalg.inv(M)
    kx, ky = Mi[0, 0] * qx + Mi[0, 1] * qy, Mi[1, 0] * qx + Mi[1, 1] * qy
    assert np.abs(_cs_odd(tilt, tref, qx, qy, lam) - _odd_at(fit, 0, kx, ky)).max() < 1e-4
    opt = Optics(300.0, 2.7, 0.07, even_u4=tuple(u4), even_s_max=sm)
    mine = quartic_phase(opt, torch.as_tensor(qx), torch.as_tensor(qy)).numpy()
    assert np.abs(_cs_quartic(cs_mm, tetra, qx, qy, lam) - mine).max() < 1e-4
    assert abs(cs_mm - 2.7) > 1e-3                              # (u4[0] is a Cs error)
    # back in: the same fields
    row = op.relion_row_from_cryosparc(tilt, tref, tetra, (M - np.eye(2)).ravel(), cs_mm, O)
    imp = op.relion_import({0: row}, O, sm)
    d2, _ = ex.odd_at_q(imp["fit"], 0)
    np.testing.assert_allclose(op.cryosparc_odd(d2, sm, O), (tilt, tref), rtol=1e-6, atol=1e-6)
    cs2, tetra2 = ex.cryosparc_even_fields(dict(fit=imp["fit"], group=None,
                                                even=(imp["even_u4"], imp["even_s_max"]), ctf_mag=None), O)
    assert cs2 == pytest.approx(cs_mm, abs=1e-9)
    np.testing.assert_allclose(tetra2, tetra, rtol=1e-6, atol=1e-3)


def test_ctf_mag_quartic_written_exactly():
    """cryosparc_even_fields with a CTF magnification N (a CtfRefine's images resampled on the fly: the k^4 terms at
    N q): cryoSPARC's Cs + tetra_A at q give -pi/2 Cs lambda^3 |N q|^4 exactly (no even terms of our own)."""
    O = Optics(300.0, 2.7, 0.07)
    N = np.array([[0.996, -0.002], [0.001, 1.003]])
    cs_mm, tetra = ex.cryosparc_even_fields(dict(fit=None, group=None, even=None, ctf_mag=tuple(N.ravel())), O)
    qx, qy = _grid(1 / 3.0)
    nx, ny = N[0, 0] * qx + N[0, 1] * qy, N[1, 0] * qx + N[1, 1] * qy
    want = -0.5 * math.pi * O.cs_mm * 1e7 * O.wavelength ** 3 * (nx * nx + ny * ny) ** 2
    assert np.abs(_cs_quartic(cs_mm, tetra, qx, qy, O.wavelength) - want).max() < 1e-6
    assert np.abs(tetra).max() > 1e3                            # (an anisotropic N makes tetra_A terms)


def test_higher_odd_orders_report_what_is_left_out():
    """A 5th-order odd fit (odd_zernike 5) has no cryoSPARC field: odd_at_q gives its cubic part and the rest's size."""
    sm = 1 / 3.0
    c = [0.0] * op.n_odd(5)
    c[2], c[6] = 0.5, 0.3                                       # coma x; a 5th-order term
    _, rest = ex.odd_at_q(op.OpticsFit(mag=np.eye(2).tolist(), odd=[c], even=[0.0] * 8, s_max=sm), 0)
    assert rest > 0.02
    c[6] = 0.0
    _, rest = ex.odd_at_q(op.OpticsFit(mag=np.eye(2).tolist(), odd=[c], even=[0.0] * 8, s_max=sm), 0)
    assert rest < 1e-9


# ------------------------------------------------------------------------------------------- the import job
FIELDS = [("ctf/shift_A", "<f4", (2,)), ("ctf/tilt_A", "<f4", (2,)), ("ctf/trefoil_A", "<f4", (2,)),
          ("ctf/tetra_A", "<f4", (4,)), ("ctf/anisomag", "<f4", (4,))]


def _cs_with_optics(tmp_path, cs_mm=2.7, per_group_even=False, first_group=1):
    """A synthetic cryoSPARC set (test_import_formats._cs_set: two exposure groups, numbered from first_group) with
    fitted optics per group; per_group_even: each group its own tetra_A and Cs (cs_mm + -0.03), else TETRA[1] and
    cs_mm for both."""
    from test_import_formats import _cs_set
    root = str(tmp_path / "CS-proj")
    path, imgs, a, ctf = _cs_set(root)
    names = [d[0] for d in a.dtype.descr]
    b = np.zeros(len(a), a.dtype.descr + [f for f in FIELDS if f[0] not in names])
    for n in a.dtype.names:
        b[n] = a[n]
    b["ctf/exp_group_id"] = b["ctf/exp_group_id"] - 1 + first_group
    for g in (1, 2):
        sel = b["ctf/exp_group_id"] == g - 1 + first_group
        b["ctf/tilt_A"][sel], b["ctf/trefoil_A"][sel], b["ctf/anisomag"][sel] = TILT[g], TREFOIL[g], ANISO
        b["ctf/tetra_A"][sel] = TETRA[g] if per_group_even else TETRA[1]
        b["ctf/cs_mm"][sel] = cs_mm + (0.03 * (2 * g - 3) if per_group_even and cs_mm else 0.0)
    with open(path, "wb") as f:
        np.save(f, b)
    return path, imgs, b


def _group_of(a, j):
    return int(a["ctf/exp_group_id"][j] - a["ctf/exp_group_id"].min()) + 1


@pytest.mark.parametrize("cs_mm", [2.7, 0.0])
def test_import_applies_them_and_export_writes_them_back(tmp_path, cs_mm):
    """With Cs and without (a corrected microscope: the coma in RELION's Z(3, +-1), on import and on RELION export);
    exposure groups numbered from 2 (the particles' optics groups are the optics table's, numbered from 1)."""
    from celeris.importparticles import import_particles
    from celeris.project import Project
    from test_import_formats import _check_images
    path, imgs, a = _cs_with_optics(tmp_path, cs_mm, first_group=2)
    from celeris.sources import open_source
    s0 = open_source(path)
    assert sorted(set(s0.parts["rlnOpticsGroup"])) == sorted(set(s0.blocks["optics"]["rlnOpticsGroup"])) == [1, 2]
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, log=lambda *x: None))
    ro = exj.params["relion_optics"]
    assert ro["applied"] and ro["mag_applied"] and ro["even_u4"]
    if cs_mm:          # (the fit's coma is at k, cryoSPARC's at q = M k: the same within the magnification's 1 %)
        np.testing.assert_allclose(ro["fit"]["beam_tilt_mrad"], [np.asarray(TILT[g]) / (cs_mm * 1e7) * 1e3
                                                                 for g in (1, 2)], rtol=0.02)
    else:
        assert not ro["fit"]["beam_tilt_mrad"]                  # (not measurable in mrad at Cs = 0; still applied)
    assert len(exj.params["optics_groups"]) == 2               # (kept for a RELION export and CtfRefine's start)
    # every reader: images corrected per exposure group, its CTF at q = cryoSPARC's
    src, i = _check_images(prj, exj, imgs, sign=-1.0, atol=1e-3)
    assert src.optics_fix is not None and len(src.optics_fix.odd) == 2
    np.testing.assert_array_equal(src.optics_fix_group, [_group_of(a, j) - 1 for j in i])
    O = src.optics
    lam = O.wavelength
    sm = 1 / (2 * src.apix)
    qx, qy = _grid(sm)
    M = np.eye(2) + np.reshape(ANISO, (2, 2))
    Mi = np.linalg.inv(M)
    kx, ky = Mi[0, 0] * qx + Mi[0, 1] * qy, Mi[1, 0] * qx + Mi[1, 1] * qy
    for g in (1, 2):                                            # the odd phase each group's images lose
        want = _cs_odd(TILT[g], TREFOIL[g], qx, qy, lam)
        assert np.abs(_odd_at(src.optics_fix, g - 1, kx, ky) - want).max() < 1e-4
    for r in range(src.N):
        j = int(i[r])
        theirs = _cs_chi(float(a["ctf/df1_A"][j]), float(a["ctf/df2_A"][j]), float(a["ctf/df_angle_rad"][j]),
                         float(a["ctf/cs_mm"][j]), TETRA[1], O.q0, qx, qy, lam)
        box_a = 100.0
        chi, _ = op.ctf_phase(torch.tensor([[float(v) for v in src.ctf[r, :6]]], dtype=torch.float64), O,
                              torch.as_tensor(qx * box_a), torch.as_tensor(qy * box_a), box_a)
        assert np.abs(chi[0].numpy() - theirs).max() < 2e-4
    # the .cs export: the input's fields back, per particle (rows matched by their defocus: 100 A apart)
    out = ex.cryosparc_array(prj, exj)
    k = np.argmin(np.abs(out["ctf/df1_A"][:, None] - a["ctf/df1_A"][None]), 1)
    assert len(np.unique(k)) == len(a)
    for f, tol in (("ctf/df1_A", 0.05), ("ctf/df2_A", 0.05), ("ctf/df_angle_rad", 1e-5), ("ctf/tilt_A", 0.05),
                   ("ctf/trefoil_A", 0.05), ("ctf/anisomag", 1e-6), ("ctf/cs_mm", 1e-6)):
        np.testing.assert_allclose(out[f], a[f][k], atol=tol, err_msg=f)
    np.testing.assert_allclose(out["ctf/tetra_A"], a["ctf/tetra_A"][k], rtol=1e-4, atol=1.0)
    assert len(np.unique(out["ctf/exp_group_id"])) == 2
    # ExportParticles' .cs (images corrected): no odd fields or magnification, the same even ones
    cor = ex.cryosparc_array(prj, exj, images_corrected=True)
    for f in ("ctf/tilt_A", "ctf/trefoil_A", "ctf/anisomag"):
        assert (cor[f] == 0).all(), f
    np.testing.assert_allclose(cor["ctf/tetra_A"], out["ctf/tetra_A"], rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(cor["ctf/cs_mm"], out["ctf/cs_mm"], atol=1e-9)
    # the RELION export of the same job: each group's odd phase at q (beam tilt -tilt_A / Cs, or at Cs = 0 the coma in
    # rlnOddZernike), the same as cryoSPARC's
    b, _ = ex.relion_export_blocks(prj, exj)
    rows = b["optics"].to_dict("records")
    assert len(rows) == 2
    got = []
    for r in rows:
        assert abs(float(r["rlnMagMat01"]) - M[0, 1]) < 1e-9 and abs(float(r["rlnMagMat10"]) - M[1, 0]) < 1e-9
        c = op.odd_from_relion(r, O, sm)
        c[0] = c[1] = 0.0
        got.append(op.basis_np(qx, qy, sm, op.odd_order(len(c)), True) @ np.asarray(c))
    for g in (1, 2):
        want = _cs_odd(TILT[g], TREFOIL[g], qx, qy, lam)
        assert min(np.abs(x - want).max() for x in got) < 1e-4, g


def test_per_group_even_terms_and_notes(tmp_path):
    """Each group's own Cs and tetra_A: one set applied for the data set (our model has one), the groups'
    particle-weighted mean of cryoSPARC's k^4 phase, and the import says so."""
    from celeris.importparticles import import_particles
    from celeris.project import Project
    path, imgs, a = _cs_with_optics(tmp_path, per_group_even=True)
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, log=lambda *x: None))
    ro = exj.params["relion_optics"]
    O = Optics(300.0, float(np.median(a["ctf/cs_mm"])), 0.07, even_u4=tuple(ro["even_u4"]), even_s_max=ro["even_s_max"])
    qx, qy = _grid(ro["even_s_max"])
    g = a["ctf/exp_group_id"].astype(int)
    w = np.array([(g == 1).sum(), (g == 2).sum()], float)
    want = sum(w_ * _cs_quartic(float(a["ctf/cs_mm"][g == k][0]), TETRA[k], qx, qy, O.wavelength)
               for w_, k in zip(w, (1, 2))) / w.sum()
    mine = quartic_phase(O, torch.as_tensor(qx), torch.as_tensor(qy)).numpy()
    assert np.abs(mine - want).max() < 1e-4
    warns = prj.summary_of(exj).get("warnings") or []
    assert any("ctf/cs_mm differs between exposure groups" in x for x in warns), warns


def test_source_notes_nan_varied_shift(tmp_path):
    """Non-finite rows are left out of their group's value (not NaN for the group), a value varying within a group is
    its median, a ctf/shift_A is not applied: each said once in the source's notes, nothing printed."""
    from celeris.sources import open_source
    path, imgs, a = _cs_with_optics(tmp_path)
    g1 = np.flatnonzero(a["ctf/exp_group_id"] == 1)
    a["ctf/tilt_A"][g1[0]] = np.nan
    a["ctf/trefoil_A"][g1[1]] = (TREFOIL[1][0] + 50.0, TREFOIL[1][1])
    a["ctf/shift_A"][:] = (0.5, -0.2)
    with open(path, "wb") as f:
        np.save(f, a)
    src = open_source(path)
    opt = src.blocks["optics"]
    assert np.isfinite(opt["rlnBeamTiltX"].to_numpy(float)).all()
    r1 = opt[opt["rlnOpticsGroup"] == 1].iloc[0]
    assert float(r1["rlnBeamTiltX"]) == pytest.approx(-TILT[1][0] / 2.7e7 * 1e3, rel=1e-5)
    notes = " | ".join(src.optics_notes)
    assert "ctf/tilt_A hold non-finite values" in notes and "ctf/trefoil_A vary within" in notes
    assert "ctf/shift_A" in notes and "cs_mm" not in notes


def test_keep_applies_nothing(tmp_path):
    from celeris.importparticles import import_particles
    from celeris.project import Project
    path, imgs, a = _cs_with_optics(tmp_path)
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, relion_optics="keep", log=lambda *x: None))
    assert "relion_optics" not in exj.params
    rows = exj.params["optics_groups"]
    assert len(rows) == 2 and all("rlnBeamTiltX" in r and "rlnMagMat00" in r for r in rows)
    src = ex.job_source(exj.path)
    assert getattr(src, "optics_fix", None) is None and not src.optics.even_u4
    np.testing.assert_allclose(np.sort(src.ctf[:, 0]), np.sort(a["ctf/df1_A"].astype(float)), atol=0.01)


def test_set_without_fitted_optics_is_as_before(tmp_path):
    from test_import_formats import _cs_set
    from celeris.importparticles import import_particles
    from celeris.project import Project
    path, imgs, a, ctf = _cs_set(str(tmp_path / "CS-proj"))
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, log=lambda *x: None))
    assert "relion_optics" not in exj.params and not exj.params.get("optics_groups")
    out = ex.cryosparc_array(prj, exj)
    for f in ("ctf/tilt_A", "ctf/trefoil_A", "ctf/tetra_A", "ctf/anisomag"):
        assert (out[f] == 0).all(), f
    assert np.allclose(out["ctf/cs_mm"], 2.7)
