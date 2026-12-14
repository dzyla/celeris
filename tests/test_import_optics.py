# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Imported RELION optics applied (ImportParticles relion_optics apply; optics.relion_import / even_from_relion /
defocus_rows; polish.pending_optics / chain_even): RELION's even Zernike set (all 9 terms) and defocus at q = M k give
the same CTF phase as our reader's (defocus in the detector's frame taken back by M, u^4 terms in Optics.even_u4, s^2
and constant parts in the defocus / phase shift); the odd phase and magnification round-trip with export's
relion_odd_values (whose signs relion_reconstruct checked: scripts/export_optics_check.py); an import job applies them
in job_source and its RELION export writes them back as they came; keep leaves everything as before. The end-to-end
check against relion_reconstruct is scripts/import_optics_check.py. CPU, a few seconds.

    pytest -q tests/test_import_optics.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from celeris import export as ex
from celeris import optics as op
from celeris.engine import Optics
from celeris.star import read_star, write_star

sys.path.insert(0, os.path.dirname(__file__))

O = Optics(300.0, 2.7, 0.1)
M = np.array([[1.008, 0.004], [-0.003, 0.995]])


def _zernike_even(z, sx, sy):
    """The rlnEvenZernike sum at (sx, sy) in 1/A: the order Z(0,0) Z(2,-2) Z(2,0) Z(2,2) Z(4,-4) Z(4,-2) Z(4,0) Z(4,2)
    Z(4,4), polynomials unnormalised, radius in 1/A (RELION's documented conventions for the column)."""
    s2 = sx * sx + sy * sy
    t = np.arctan2(sy, sx)
    Z = [np.ones_like(s2), s2 * np.sin(2 * t), 2 * s2 - 1, s2 * np.cos(2 * t), s2 * s2 * np.sin(4 * t),
         (4 * s2 * s2 - 3 * s2) * np.sin(2 * t), 6 * s2 * s2 - 6 * s2 + 1, (4 * s2 * s2 - 3 * s2) * np.cos(2 * t),
         s2 * s2 * np.cos(4 * t)]
    return sum(float(c) * zz for c, zz in zip(z, Z))


def _relion_chi(du, dv, an, ph, z, sx, sy):
    """The CTF phase at q = (sx, sy) of a RELION optics group, as our chi: defocus with astigmatism, Cs, amplitude
    contrast and phase shift as CTFFIND4 defines them (Rohou & Grigorieff 2015, Eqs. 4-5; RELION's documentation
    defines its CTF parameters so), minus the even Zernike sum (the sign relion_reconstruct reads the column with:
    scripts/export_optics_check.py, right against wrong-sign columns)."""
    lam, cs = O.wavelength, O.cs_mm * 1e7
    s2 = sx * sx + sy * sy
    t = np.arctan2(sy, sx)
    df = 0.5 * (du + dv) + 0.5 * (du - dv) * np.cos(2 * (t - np.radians(an)))
    k3 = math.atan(O.q0 / math.sqrt(1 - O.q0 ** 2))
    return math.pi * lam * df * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2 + k3 + np.radians(ph) - _zernike_even(z, sx, sy)


def _our_chi(p, optics, sx, sy, box_a=100.0):
    chi, _ = op.ctf_phase(torch.tensor([p], dtype=torch.float64), optics, torch.as_tensor(sx * box_a),
                          torch.as_tensor(sy * box_a), box_a)
    return chi[0].numpy()


def _grid(s_max=1 / 2.5):
    r, t = np.meshgrid(np.linspace(0.02, 1.0, 25) * s_max, np.linspace(0, 2 * np.pi, 72, endpoint=False))
    return (r * np.cos(t)).ravel(), (r * np.sin(t)).ravel()


def test_even_from_relion_inverts_export():
    a = [0.7, -0.3, 0.25, 0.4, -0.15]
    u4, s2, c = op.even_from_relion(ex.relion_even_zernike(*a))
    np.testing.assert_allclose(u4, [-v for v in a], atol=1e-12)          # chi = -gamma
    np.testing.assert_allclose(s2, 0, atol=1e-12)
    assert c == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("mag", [False, True])
def test_relion_ctf_phase_reproduced(mag):
    """A RELION group with every even term, its defocus at q: our reader's CTF phase at q (defocus_rows, then
    transform_defocus by the import's M, even_u4 in the Optics) equals RELION's to 1e-4 rad out to 2.5 A."""
    z = [0.3, 0.8, -0.6, 0.5, 0.0004, -0.002, 0.003, 0.0025, -0.0015]
    Mg = M if mag else np.eye(2)
    row = dict(rlnEvenZernike=ex._vector(z), rlnMagMat00=Mg[0, 0], rlnMagMat01=Mg[0, 1], rlnMagMat10=Mg[1, 0],
               rlnMagMat11=Mg[1, 1])
    imp = op.relion_import({0: row}, O, 1 / 2.4)
    assert imp is not None and imp["mag_applied"] == mag
    ctf = np.array([[21000.0, 19500.0, 37.0, 12.0, 0.0, 1.0]])
    stored = op.defocus_rows(ctf, np.zeros(1, np.int64), imp, O)
    du, dv, an = op.transform_defocus(stored[:, 0], stored[:, 1], stored[:, 2], imp["fit"].mag)   # the reader's
    p = [float(du[0]), float(dv[0]), float(an[0]), float(stored[0, 3]), 0.0, 1.0]
    rd = Optics(O.voltage_kv, O.cs_mm, O.q0, even_u4=tuple(imp["even_u4"]), even_s_max=imp["even_s_max"])
    sx, sy = _grid()
    ours = _our_chi(p, rd, sx, sy)
    theirs = _relion_chi(21000.0, 19500.0, 37.0, 12.0, z, sx, sy)
    assert np.abs(ours - theirs).max() < 1e-4, np.abs(ours - theirs).max()
    # (and without the import the phases differ: the test sees them)
    plain = _our_chi([21000.0, 19500.0, 37.0, 12.0, 0.0, 1.0], O, sx, sy)
    assert np.abs(plain - theirs).max() > 0.3


def test_odd_and_magnification_round_trip_export():
    """Our odd phase and M -> export's RELION values (relion_reconstruct-checked signs) -> relion_import: the same
    applied odd terms and M back."""
    s_max = 1 / 3.0
    for odd in ([0, 0, 0.9, -0.6, 0, 0], [0, 0, 0, 0, 1.2, -0.7], [0, 0, 0.5, 0.3, -0.8, 0.4]):
        F = op.OpticsFit(mag=M.tolist(), odd=[odd], even=[0.0] * 8, s_max=s_max)
        tx, ty, tc, ts = ex.relion_odd_values(F, 0, O)
        row = dict(rlnBeamTiltX=tx, rlnBeamTiltY=ty, rlnOddZernike=ex._vector([0, 0, ts, 0, 0, tc]),
                   rlnMagMat00=M[0, 0], rlnMagMat01=M[0, 1], rlnMagMat10=M[1, 0], rlnMagMat11=M[1, 1])
        imp = op.relion_import({0: row}, O, s_max)
        np.testing.assert_allclose(imp["fit"].mag, M, atol=1e-12)
        np.testing.assert_allclose(imp["fit"].odd[0][2:], odd[2:], atol=1e-6)


def test_groups_with_different_magnification_are_not_resampled():
    rows = {0: dict(rlnBeamTiltX=0.3, rlnMagMat00=1.01, rlnMagMat01=0.0, rlnMagMat10=0.0, rlnMagMat11=0.99),
            1: dict(rlnBeamTiltX=-0.2, rlnMagMat00=1.0, rlnMagMat01=0.0, rlnMagMat10=0.0, rlnMagMat11=1.0)}
    imp = op.relion_import(rows, O, 1 / 3.0)
    assert not imp["mag_applied"] and np.allclose(imp["fit"].mag, np.eye(2)) and imp["notes"]
    assert op.relion_import({0: dict(rlnOpticsGroupName="g")}, O, 1 / 3.0) is None      # nothing given


# ------------------------------------------------------------------------------------------- the import job
TILT = {1: (0.35, -0.2), 2: (-0.25, 0.3)}           # mrad, RELION's sign
Z = [0.2, 0.5, -0.4, 0.3, 0.3, -0.25, 0.35, 0.3, -0.2]     # (these 2 A/px images: u^4 terms ~0.01 rad at Nyquist)


def _key(name: str) -> tuple:
    """(slice, file name) of a RELION image name, whatever folder it is written from."""
    i, f = str(name).split("@", 1)
    return int(i), os.path.basename(f)


def _optics_star(tmp_path, groups=2, n_mic=4, per=5):
    from test_import_formats import _relion_set
    root = str(tmp_path / "relion")
    path, imgs, parts = _relion_set(root, n_mic=n_mic, per=per, groups=groups)
    b = read_star(path)
    opt = b["optics"].copy()
    opt["rlnBeamTiltX"] = [TILT[int(g)][0] for g in opt["rlnOpticsGroup"]]
    opt["rlnBeamTiltY"] = [TILT[int(g)][1] for g in opt["rlnOpticsGroup"]]
    opt["rlnOddZernike"] = ex._vector([0, 0, 0.004, 0, 0, -0.003])
    opt["rlnEvenZernike"] = ex._vector(Z)
    for k, v in (("rlnMagMat00", M[0, 0]), ("rlnMagMat01", M[0, 1]), ("rlnMagMat10", M[1, 0]), ("rlnMagMat11", M[1, 1])):
        opt[k] = v
    write_star(path, dict(optics=opt, particles=b["particles"]))
    return path, b["particles"]


def test_import_applies_them_and_export_writes_them_back(tmp_path):
    from celeris.importparticles import import_particles
    from celeris.project import Project
    path, parts = _optics_star(tmp_path)
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, log=lambda *a: None))
    ro = exj.params["relion_optics"]
    assert ro["applied"] and ro["mag_applied"] and ro["even_u4"]
    np.testing.assert_allclose(ro["fit"]["beam_tilt_mrad"], [[-TILT[1][0], -TILT[1][1]], [-TILT[2][0], -TILT[2][1]]],
                               atol=0.01)            # (the fit's sign: RELION's beam tilt has the other one)
    # every reader: images corrected (the fit, each particle's group), the defocus back at q, even phase in the CTF
    src = ex.job_source(exj.path)
    assert src.optics_fix is not None and len(src.optics_fix.odd) == 2
    og = src.parts["rlnOpticsGroup"].to_numpy(np.int64)
    np.testing.assert_array_equal(src.optics_fix_group, og - 1)
    assert src.optics.even_u4 and not src.optics.ctf_mag
    # RELION's CTF phase at q is what the reader's CTF gives, particle by particle
    by = {_key(n_): i for i, n_ in enumerate(parts["rlnImageName"])}
    sx, sy = _grid(1 / (2 * src.apix))
    for i in range(0, src.N, 7):
        r = parts.iloc[by[_key(src.parts["rlnImageName"].iloc[i])]]
        theirs = _relion_chi(float(r["rlnDefocusU"]), float(r["rlnDefocusV"]), float(r["rlnDefocusAngle"]), 0.0, Z, sx, sy)
        ours = _our_chi([float(v) for v in src.ctf[i, :6]], src.optics, sx, sy)
        assert np.abs(ours - theirs).max() < 2e-4
    # the export: the optics as they came (beam tilt per group, M) and the same CTF phase
    b, notes = ex.relion_export_blocks(prj, exj)
    opt = b["optics"].set_index("rlnOpticsGroup")
    assert len(opt) == 2
    for g, (tx, ty) in TILT.items():
        assert opt.at[g, "rlnBeamTiltX"] == pytest.approx(tx, abs=1e-3)
        assert opt.at[g, "rlnBeamTiltY"] == pytest.approx(ty, abs=1e-3)
        assert opt.at[g, "rlnMagMat00"] == pytest.approx(M[0, 0], abs=1e-9)
        assert opt.at[g, "rlnMagMat01"] == pytest.approx(M[0, 1], abs=1e-9)
    p = b["particles"]
    assert "rlnEvenZernike" in opt
    ze = op._vector(opt.iloc[0]["rlnEvenZernike"])
    for i in range(0, len(p), 7):
        r = parts.iloc[by[_key(p["rlnImageName"].iloc[i])]]
        theirs = _relion_chi(float(r["rlnDefocusU"]), float(r["rlnDefocusV"]), float(r["rlnDefocusAngle"]), 0.0, Z, sx, sy)
        back = _relion_chi(float(p["rlnDefocusU"].iloc[i]), float(p["rlnDefocusV"].iloc[i]),
                           float(p["rlnDefocusAngle"].iloc[i]),
                           float(p["rlnPhaseShift"].iloc[i]) if "rlnPhaseShift" in p else 0.0, ze, sx, sy)
        assert np.abs(back - theirs).max() < 2e-4


def test_keep_is_as_before(tmp_path):
    from celeris.importparticles import import_particles
    from celeris.project import Project
    path, parts = _optics_star(tmp_path)
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, relion_optics="keep", log=lambda *a: None))
    assert "relion_optics" not in exj.params
    src = ex.job_source(exj.path)
    assert getattr(src, "optics_fix", None) is None and not src.optics.even_u4
    np.testing.assert_allclose(np.sort(src.ctf[:, 0]), np.sort(parts["rlnDefocusU"].to_numpy(float)), atol=0.01)
    b, _ = ex.relion_export_blocks(prj, exj)
    opt = b["optics"].set_index("rlnOpticsGroup")
    for g, (tx, ty) in TILT.items():
        assert opt.at[g, "rlnBeamTiltX"] == pytest.approx(tx)


@pytest.mark.parametrize("mode", ["keep", "apply"])
def test_one_optics_group_round_trip(tmp_path, mode):
    """A set with ONE optics group keeps its optics table: the Extract job holds it (params optics_groups) and the RELION
    export writes its beam tilt, odd / even Zernike and magnification matrix back (keep: as given; apply: from the
    applied fit, as for several groups). Keeping only tables of several groups would export six particles of one
    group with beam tilt (0.35, -0.20) mrad with none of it while their images still hold the aberrations."""
    from celeris.importparticles import import_particles
    from celeris.project import Project
    path, parts = _optics_star(tmp_path, groups=1, n_mic=2, per=3)
    assert len(parts) == 6
    prj = Project(str(tmp_path / "prj"))
    exj = prj.job(import_particles(prj, path, particle_a=40, relion_optics=mode, log=lambda *a: None))
    assert len(exj.params.get("optics_groups") or []) == 1
    if mode == "apply":
        assert exj.params["relion_optics"]["applied"] and exj.params["relion_optics"]["mag_applied"]
    else:
        assert "relion_optics" not in exj.params
    b, _ = ex.relion_export_blocks(prj, exj)
    opt = b["optics"]
    assert len(opt) == 1 and (b["particles"]["rlnOpticsGroup"] == int(opt["rlnOpticsGroup"].iloc[0])).all()
    r = opt.iloc[0]
    tol = 1e-9 if mode == "keep" else 1e-3
    assert float(r["rlnBeamTiltX"]) == pytest.approx(TILT[1][0], abs=tol)
    assert float(r["rlnBeamTiltY"]) == pytest.approx(TILT[1][1], abs=tol)
    np.testing.assert_allclose(op._vector(r["rlnOddZernike"]), [0, 0, 0.004, 0, 0, -0.003], atol=tol)
    for k, v in (("rlnMagMat00", M[0, 0]), ("rlnMagMat01", M[0, 1]), ("rlnMagMat10", M[1, 0]), ("rlnMagMat11", M[1, 1])):
        assert float(r[k]) == pytest.approx(v, abs=1e-9), k
    assert "rlnEvenZernike" in opt
    if mode == "keep":                                   # (apply: the even phase written back as the CTF reads it)
        np.testing.assert_allclose(op._vector(r["rlnEvenZernike"]), Z, atol=1e-9)
    # CtfRefine's start from the given tilt (groups_from particles): the one group carries it
    from celeris.beamtilt import particle_groups
    uid = prj.table(exj, "particles").read(["uid"])["uid"]
    g = particle_groups(prj, exj, uid, np.zeros(len(uid), np.int64), mode="particles", log=lambda *a: None)
    assert g["optics"][0].get("rlnBeamTiltX") == pytest.approx(TILT[1][0])


@pytest.mark.parametrize("mag", [[[1.002, 0.001], [-0.001, 0.999]], [[1.05, 0.03], [-0.02, 0.97]],
                                 [[0.96, 0.0], [0.0, 1.03]]])
def test_correct_images_resamples_exactly(mag):
    """optics.correct_images' Y(k) = X(M^-1 k) against the direct transform at the moved frequencies (about the box
    centre), inside the particle: a CtfRefine's small M and a RELION star's large one (5 % moves Nyquist by > 0.5 px,
    where the series about k diverged: the import's magnification test reconstructed worse than leaving M out)."""
    B = 64
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(B) - B // 2, torch.arange(B) - B // 2, indexing="ij")
    img = torch.zeros(B, B)
    for _ in range(30):
        c = (torch.rand(2, generator=g) - 0.5) * 0.5 * B
        img += torch.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * 1.5 ** 2))
    Mm = np.asarray(mag)
    fit = op.OpticsFit(mag=Mm.tolist(), odd=[[0.0] * 6], even=[0.0] * 8, s_max=0.2)
    y = op.correct_images(img[None], fit, float(B), odd=False)[0].double().numpy()
    Mi = np.linalg.inv(Mm)
    kx, ky = np.meshgrid(np.arange(B // 2 + 1), np.fft.fftfreq(B, 1 / B))
    qx, qy = Mi[0, 0] * kx + Mi[0, 1] * ky, Mi[1, 0] * kx + Mi[1, 1] * ky
    r = np.arange(B) - B // 2
    ex_ = np.exp(-2j * np.pi * np.outer(qx.ravel(), r) / B)
    ey_ = np.exp(-2j * np.pi * np.outer(qy.ravel(), r) / B)
    X = np.einsum("kx,yx,ky->k", ex_, img.double().numpy(), ey_) / B / B * np.exp(-1j * np.pi * (kx + ky).ravel())
    e = np.fft.irfft2(X.reshape(B, B // 2 + 1), s=(B, B), norm="forward")
    inside = (xx ** 2 + yy ** 2).numpy() < (0.35 * B) ** 2
    assert np.abs(y - e)[inside].max() < 1e-4 * np.abs(e).max()
