# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Behaviour records of the functions being rewritten clean-room (tests/data/cleanroom/README.md): each fixture holds
inputs and the outputs of the implementation they replace; a rewrite must reproduce them. CPU, a few seconds.

    pytest -q tests/test_cleanroom_fixtures.py
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "cleanroom")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
CPU = torch.device("cpu")


def _npz(name):
    return np.load(os.path.join(DATA, name), allow_pickle=False)


def _val(z, key):
    v = z[key]
    return v.item() if v.ndim == 0 else v


# ------------------------------------------------------------------------------------------ tilt-stack extraction
def test_extract_tilt():
    from celeris import tomo_extract as te
    from celeris.engine import Optics
    z = _npz("tomo_extract_tilt.npz")
    for i in range(int(z["n_cases"])):
        p = lambda k: _val(z, f"c{i}.{k}")                                  # noqa: E731
        g = te.ExtractGeometry(bin=float(p("bin")), box=int(p("box")), crop=int(p("crop")), invert=bool(p("invert")),
                               premultiply=bool(p("premultiply")), circle_crop=bool(p("circle_crop")),
                               ctf=str(p("ctf_mode")))
        opt = Optics(voltage_kv=float(p("voltage_kv")), cs_mm=float(p("cs_mm")), q0=float(p("q0")))
        img = torch.as_tensor(z[f"c{i}.img"].astype(np.float32))
        out = te.extract_tilt(img, z[f"c{i}.xy_px"], float(p("apix")), g, ctf=z[f"c{i}.ctf"], optics=opt,
                              dose=float(p("dose")))
        want = z[f"c{i}.out"]
        assert tuple(out.shape) == want.shape, i
        scale = float(np.abs(want).max())
        np.testing.assert_allclose(out.numpy(), want, rtol=0, atol=2e-5 * scale, err_msg=f"case {i}")


def test_soft_circle():
    from celeris import tomo_extract as te
    z = _npz("tomo_soft_circle.npz")
    for i in range(int(z["n_cases"])):
        c, outside = te.soft_circle(int(z[f"c{i}.n"]), float(z[f"c{i}.radius"]), float(z[f"c{i}.falloff"]), CPU)
        np.testing.assert_allclose(c.numpy(), z[f"c{i}.weights"], atol=1e-6, err_msg=f"case {i}")
        assert np.array_equal(outside.numpy(), z[f"c{i}.outside"]), i


def test_visible():
    from celeris import tomo_extract as te
    z = _npz("tomo_visible.npz")
    for i in range(3):
        v = te.visible(z[f"c{i}.xy_px"], tuple(int(s) for s in z[f"c{i}.shape"]), float(z[f"c{i}.radius_px"]),
                       z[f"c{i}.pre_exposure"], float(z[f"c{i}.max_dose"]))
        assert np.array_equal(np.asarray(v), z[f"c{i}.visible"]), i


# ------------------------------------------------------------------------------------------ cryoSPARC optics fields
def _optics(d):
    from celeris.engine import Optics
    return Optics(voltage_kv=float(d["voltage_kv"]), cs_mm=float(d["cs_mm"]), q0=float(d["q0"]))


def test_relion_row_from_cryosparc():
    from celeris import optics as op
    with open(os.path.join(DATA, "cryosparc_optics.json")) as fh:
        cases = json.load(fh)["relion_row_from_cryosparc"]
    for c in cases:
        row = op.relion_row_from_cryosparc(tuple(c["tilt_A"]), tuple(c["trefoil_A"]), tuple(c["tetra_A"]),
                                           tuple(c["anisomag"]), c["group_cs_mm"], _optics(c))
        assert set(row) == set(c["row"]), c["case"]
        for k, v in c["row"].items():
            np.testing.assert_allclose(np.asarray(row[k], np.float64), np.asarray(v, np.float64), rtol=1e-7,
                                       atol=1e-9, err_msg=f"case {c['case']} {k}")


def test_cryosparc_odd():
    from celeris import optics as op
    with open(os.path.join(DATA, "cryosparc_optics.json")) as fh:
        cases = json.load(fh)["cryosparc_odd"]
    for c in cases:
        t, r = op.cryosparc_odd(c["d"], c["s_max"], _optics(c))
        np.testing.assert_allclose(t, c["tilt_A"], rtol=1e-9)
        np.testing.assert_allclose(r, c["trefoil_A"], rtol=1e-9)


def test_cryosparc_even():
    from celeris import optics as op
    z = _npz("cryosparc_even.npz")
    for i in range(int(z["n_cases"])):
        d = dict(voltage_kv=z[f"c{i}.voltage_kv"], cs_mm=z[f"c{i}.cs_mm"], q0=z[f"c{i}.q0"])
        cs, tetra = op.cryosparc_even(z[f"c{i}.phase"], z["sx"], z["sy"], _optics(d))
        np.testing.assert_allclose(cs, float(z[f"c{i}.out_cs_mm"]), rtol=1e-6, atol=1e-9, err_msg=f"case {i}")
        np.testing.assert_allclose(tetra, z[f"c{i}.out_tetra_A"], rtol=1e-6, atol=1e-3, err_msg=f"case {i}")


def test_cryosparc_test_model():
    import test_cryosparc_optics as tco
    z = _npz("cryosparc_test_model.npz")
    qx, qy = z["qx"], z["qy"]
    for j, lam in enumerate(z["lams"]):
        for t in range(3):
            np.testing.assert_allclose(tco._cs_odd(z[f"odd{j}{t}.tilt"], z[f"odd{j}{t}.tref"], qx, qy, lam),
                                       z[f"odd{j}{t}.out"], rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(tco._cs_quartic(float(z[f"quartic{j}{t}.cs_mm"]), z[f"quartic{j}{t}.tetra"], qx,
                                                       qy, lam), z[f"quartic{j}{t}.out"], rtol=1e-9, atol=1e-12)
            df1, df2, ang, cs, q0 = (float(v) for v in z[f"chi{j}{t}.args"])
            np.testing.assert_allclose(tco._cs_chi(df1, df2, ang, cs, z[f"chi{j}{t}.tetra"], q0, qx, qy, lam),
                                       z[f"chi{j}{t}.out"], rtol=1e-9, atol=1e-12)


# ------------------------------------------------------------------------------------------ interop oracle (script)
def test_interop_oracle():
    import interop_roundtrip as ir
    z = _npz("interop_oracle.npz")
    A = ir.relion_matrix(z["rot"], z["tilt"], z["psi"])
    np.testing.assert_allclose(A, z["matrix"], atol=1e-12)
    rot, tilt, psi = ir.relion_angles(z["matrix"])
    for got, want in ((rot, z["angles_rot"]), (tilt, z["angles_tilt"]), (psi, z["angles_psi"])):
        d = (np.asarray(got) - want + 180.0) % 360.0 - 180.0                # the same angle modulo 360
        np.testing.assert_allclose(d, 0.0, atol=1e-6)
    for j in range(3):
        kv, cs, q0, ph = (float(v) for v in z[f"ctf{j}.params"])
        c = ir.relion_ctf(z["kx"], z["ky"], z["dfu"], z["dfv"], z["ang_deg"], kv=kv, cs_mm=cs, q0=q0, phase_deg=ph)
        np.testing.assert_allclose(c, z[f"ctf{j}.out"], atol=1e-9)


def test_euler_to_matrix_convention():
    """abinitio.euler_to_matrix (the engine's own) gives the same matrices as the interop oracle's records."""
    from celeris.abinitio import euler_to_matrix
    z = _npz("interop_oracle.npz")
    A = euler_to_matrix(*(torch.as_tensor(z[k]) for k in ("rot", "tilt", "psi"))).double().numpy()
    np.testing.assert_allclose(A, z["matrix"], atol=2e-6)


# ------------------------------------------------------------------------------------ Warp projection (records)
def test_warp_px():
    """The removed test helper's Warp projection records (points already in Warp's frame, no grids) agree with
    celeris.warp_geometry (written from the black-box specification records/benchmarks/warp-blackbox-spec.md),
    positions by spec 2.3 and pixels by spec 1.3."""
    from celeris import warp_geometry as wg
    z = _npz("warp_px.npz")
    image_px, apix = (int(z["NX"]), int(z["NY"])), float(z["APIX"])
    for j in range(3):
        s = wg.TiltSeries(angles=z["angles"], axis=z["axis"], offset_x=z["offx"], offset_y=z["offy"],
                          level_x=float(z[f"c{j}.lx"]), level_y=float(z[f"c{j}.ly"]),
                          image_dims_a=(image_px[0] * apix, image_px[1] * apix), volume_dims_a=(1.0, 1.0, 1.0))
        got = np.moveaxis(wg.pixel_from_centered(wg.project(s, z["X"]), image_px, apix), 0, 1)
        np.testing.assert_allclose(got, z[f"c{j}.out"], atol=1e-8)


# ------------------------------------------------------------------------------------------ masked FSC, RELION mode
def test_relion_randomised_and_corrected_from():
    from celeris.abinitio import relion_corrected_from, relion_randomised
    z = _npz("masked_fsc_relion.npz")
    for nn in (8, 9, 16):
        for kr in (1, 3, 5):
            assert np.array_equal(relion_randomised(nn, kr, CPU).numpy(), z[f"rand{nn}_{kr}"]), (nn, kr)
    for kr, first in z["corrected_from"]:
        assert relion_corrected_from(int(kr)) == int(first)


def test_corrected_masked_fsc_relion():
    from celeris.abinitio import corrected_masked_fsc
    z = _npz("masked_fsc_relion.npz")
    for j in range(int(z["n_cases"])):
        h1, h2, m = (torch.as_tensor(z[f"c{j}.{k}"].astype(np.float32)) for k in ("h1", "h2", "mask"))
        f, fm, fr, fu, kr = corrected_masked_fsc(h1, h2, m, seed=0, parts=True, leakage=0, note=False, relion=True)
        assert int(kr) == int(z[f"c{j}.k_r"])
        np.testing.assert_allclose(np.asarray(f), z[f"c{j}.fsc"], atol=1e-5, err_msg=f"case {j}")


# ------------------------------------------------------------------------------------------ sharpening, "relion" fit
def test_relion_fit_fsc():
    from celeris.sharpen import relion_fit_fsc
    z = _npz("sharpen_relion_weights.npz")
    for j in range(int(z["n_cases"])):
        np.testing.assert_allclose(relion_fit_fsc(z[f"c{j}.fsc"]), z[f"c{j}.out"], atol=0, err_msg=f"case {j}")


# ------------------------------------------------------------------------------------------ Volume.symmetrize
def test_volume_symmetrize():
    from celeris.abinitio import Volume
    z = _npz("volume_symmetrize.npz")
    for j in range(int(z["n_cases"])):
        v = Volume(int(z[f"c{j}.b"]), CPU, pad=int(z[f"c{j}.pad"]))
        assert v.G == int(z[f"c{j}.G"])
        v.acc, v._open = torch.as_tensor(z[f"c{j}.acc_in"]).clone(), True
        v.symmetrize(torch.as_tensor(z[f"c{j}.ops"]))
        want = z[f"c{j}.acc_out"]
        np.testing.assert_allclose(v.acc.numpy(), want, atol=1e-5 * float(np.abs(want).max()),
                                   err_msg=str(z[f"c{j}.group"]))


# ------------------------------------------------------------------------------------------ tomogram deconvolution
def test_deconv_filter():
    from celeris.tomo_reconstruct import deconv_filter
    z = _npz("deconv_filter.npz")
    k, ctf = torch.as_tensor(z["k"]), torch.as_tensor(z["ctf"])
    for j in range(3):
        apix, st, fo, hp = (float(v) for v in z[f"c{j}.params"])
        got = deconv_filter(k, ctf, apix, st, fo, hp).numpy()
        want = z[f"c{j}.out"]
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6 * float(np.abs(want).max()))


def test_fixture_sizes_stay_small():
    total = sum(os.path.getsize(os.path.join(DATA, f)) for f in os.listdir(DATA))
    assert total < 600_000, total
    assert math.isfinite(total)
