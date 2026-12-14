# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's `ewald` setting (the fits on the curved Ewald sphere: optics.Particles(ewald=), the defocus search's
two side bands) on particles simulated on the Ewald sphere - each image x = env (sin chi S - i cos chi D), S, D the
half sum / difference of the map's projections +-lambda k^2 / 2 off the central plane, the convention of
reconstruct.backproject(ewald=):

  - the model with the right sign scores the particles better than the flat one, and the wrong sign worse;
  - the odd (beam tilt) fit on the Ewald sphere recovers a planted tilt;
  - CtfRefine with the right sign measures the per-particle defocus closer to the truth than flat, the wrong sign
    farther; auto takes the sign of the job's own Ewald check (made before the fits), never the wrong one.

80 kV and a 48 A particle at 3 A: the side bands' phase difference pi lambda T / d^2 reaches ~0.7 rad.

    pytest -q tests/test_ctf_ewald.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import optics as op
from celeris.engine import TWO_PI, Optics

sys.path.insert(0, os.path.dirname(__file__))

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 96, 1.2, 2400
OPTICS = Optics(80.0, 0.01, 0.1)            # (a small Cs: its delocalisation stays in the box)
DEFOCUS = (1500.0, 2000.0, 2500.0, 3000.0)
RES = 3.0
SIGN = 1.0
SPREAD_A = 120.0                    # the true per-particle defocus about the micrograph's (sd)


def _atoms(n=400, seed=3):
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 20
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def _grid(dev):
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    zeta = OPTICS.wavelength * (fy[:, None] ** 2 + fx[None, :] ** 2) / (2.0 * box_a)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    return box_a, fy, fx, zeta, kx, ky


def _images(V, A, t, ctfp, sign, odd=None, dev=None):
    """Clean spectra (n, B * (B//2+1)) on the Ewald sphere (sign; 0: flat) with an optional odd phase (F,)."""
    box_a, fy, fx, zeta, kx, ky = _grid(dev)
    out = []
    for i in range(0, len(A), 256):
        j = min(i + 256, len(A))
        AA = A[i:j].to(dev)
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), OPTICS, kx, ky, box_a)
        if sign:
            pp = V.project(AA, kz=sign * zeta).reshape(j - i, -1)
            pm = V.project(AA, kz=-sign * zeta).reshape(j - i, -1)
            X = env * (torch.sin(chi) * 0.5 * (pp + pm) - 1j * torch.cos(chi) * 0.5 * (pp - pm))
        else:
            X = env * torch.sin(chi) * V.project(AA).reshape(j - i, -1)
        tt = t[i:j].to(dev)
        X = X * torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        out.append(X if odd is None else X * odd)
    return torch.cat(out)


def _poses(n, g):
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 2 * APIX
    return A, t


# ------------------------------------------------------------------------------------- the model (optics.Particles)
@pytest.fixture(scope="module")
def parts():
    dev = gpu.default()
    g = torch.Generator().manual_seed(2)
    n = 1500
    V = ab.Volume(B, dev)
    V.set_real(_atoms().to(dev))
    vols = [V, V]
    A, t = _poses(n, g)
    df = torch.tensor(DEFOCUS)[torch.arange(n) % len(DEFOCUS)]
    ctfp = torch.stack([df + 100, df - 100, torch.full((n,), 30.0), torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    box_a, fy, fx, zeta, kx, ky = _grid(dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / 20) & (kr <= box_a / RES)
    s_max = float(kr[band].max()) / box_a
    tau = np.array([0.8, -0.5, 0.3, -0.2])                           # coma and trefoil (rad at s_max)
    truth = op.OpticsFit(mag=np.eye(2).tolist(), odd=[[0.0, 0.0] + tau.tolist()], even=[0.0] * 8, s_max=s_max)
    s_ = torch.sqrt(kx ** 2 + ky ** 2) / box_a
    odd = torch.exp(1j * truth.odd_phase(s_ / s_max, torch.atan2(ky, kx), 0, applied=True))
    clean = _images(V, A, t, ctfp, SIGN, odd=odd, dev=dev)
    sig = float(clean.abs().pow(2).mean().sqrt())
    data = (clean + 0.8 * sig * torch.complex(torch.randn(clean.shape, generator=g),
                                              torch.randn(clean.shape, generator=g)).to(dev)).reshape(n, B, -1)

    def make(sign):
        return op.Particles(lambda r: data[r.to(dev)], A, t, torch.arange(n) % 2, ctfp, torch.zeros(n, dtype=torch.long),
                            vols, band, box_a, OPTICS, ewald=sign)
    return make, truth, tau


def test_right_sign_fits_best(parts):
    make, truth, _ = parts
    sc = {}
    for sg in (0.0, SIGN, -SIGN):
        d = make(sg)
        d.noise_weights(truth)
        sc[sg] = d.score(truth)
    print(f"\n[ewald] score right {sc[SIGN]:.5f}, flat {sc[0.0]:.5f}, wrong {sc[-SIGN]:.5f}")
    # the flat model leaves D out of the residual, the wrong sign puts in -D: residual |D|^2 vs |2 D|^2, so the wrong
    # sign loses about three times what the right one gains (measured 0.0009 / 0.0028)
    up, down = sc[SIGN] - sc[0.0], sc[0.0] - sc[-SIGN]
    assert up > 2e-4 and down > 2e-4, sc
    assert 1.5 < down / up < 5.0, (up, down)


def test_odd_fit_on_the_sphere(parts):
    make, truth, tau = parts
    d = make(SIGN)
    fit = op.refine_optics(d, ("odd",), log=lambda *a: None)
    print(f"\n[ewald] coma / trefoil {np.round(fit.odd[0][2:6], 3).tolist()} (truth {tau.tolist()})")
    assert np.allclose(fit.odd[0][2:6], tau, atol=0.05), (fit.odd, tau)


def test_flat_model_is_the_old_one(parts):
    """ewald 0: projections (n, F) as before, signal = env P sin chi (the S / D path not taken)."""
    make, truth, _ = parts
    d = make(0.0)
    P, chi, env = d.predict(0, 8, truth)
    assert P.dim() == 2 and d.zeta is None
    assert torch.allclose(d.signal(P, chi, env), env * P * torch.sin(chi))
    de = make(SIGN)
    Pe, chi_e, env_e = de.predict(0, 8, truth)
    assert Pe.shape == (2,) + P.shape
    U, V_ = de.uv(Pe, chi_e, env_e)
    e = 0.3                                     # m(chi + e) = U cos e + V sin e
    assert torch.allclose(de.signal(Pe, chi_e + e, env_e), U * math.cos(e) + V_ * math.sin(e), atol=1e-4)


# ------------------------------------------------------------------------------------- CtfRefine end to end
@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("ewald")
    g = torch.Generator().manual_seed(4)
    vol = _atoms(400).to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A, t = _poses(N, g)
    mic = torch.arange(N) % len(DEFOCUS)
    off = torch.randn(N, generator=g) * SPREAD_A                      # the truth CtfRefine should find
    ctfp = torch.zeros(N, 6)
    base = torch.tensor(DEFOCUS)[mic]
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2] = base + 150 + off, base - 150 + off, 30.0
    ctfp[:, 5] = 1.0
    X = _images(V, A, t, ctfp, SIGN, dev=dev).reshape(N, B, -1)
    x = torch.fft.irfft2(X, s=(B, B), norm="forward").cpu()
    x = x / float(x.std())
    x = (x + 1.0 * torch.randn(x.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none", kv=80.0, cs_mm=0.01))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i] + 150, DEFOCUS[i] - 150, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B, out_apix=APIX, box_a_used=B * APIX, particle_a=60.0,
                                     dark=False), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(rj, "particles").write(dict(uid=uid, rot=rr, tilt=tt_, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 24) / 4).clamp(0, 1)))
    for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                  ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), v.cpu(), APIX)
    prj.set_status(rj, "finished", dict(resolution_a=RES, fsc_solvent=[1.0] * (B // 2 + 1), box=B, apix=APIX))
    return dict(prj=prj, ex=ex, rj=rj, uid=uid, off=off.numpy())


def _run(sim, ewald, check=False):
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    j = cr.ctf_refine_job(prj, sim["rj"], cr.CtfRefineSettings(
        range_a=500.0, step_a=10.0, shrink=False, fit_tilt=False, fit_trefoil=False, fit_mag=False, ewald=ewald,
        ewald_check=check), label=f"agent_ewald_{ewald}")
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    tab = prj.table(prj.job(j.id), "particles").read()
    o = np.argsort(tab["uid"])
    k = np.searchsorted(np.asarray(tab["uid"])[o], sim["uid"])
    d = np.asarray(tab["ctf_delta_a"], np.float64)[o[k]]
    err = d - sim["off"]
    return prj.summary_of(j), float(np.sqrt(np.mean((err - np.median(err)) ** 2)))


def test_ctfrefine_defocus_on_the_sphere(sim):
    s_off, e_off = _run(sim, "off")
    s_ok, e_ok = _run(sim, "+1")
    s_bad, e_bad = _run(sim, "-1")
    print(f"\n[ewald] per-particle defocus rms error: right {e_ok:.1f} A, flat {e_off:.1f} A, wrong {e_bad:.1f} A "
          f"(cc gain {s_ok['cc_gain_mean']:.5f} / {s_off['cc_gain_mean']:.5f} / {s_bad['cc_gain_mean']:.5f})")
    assert s_ok["ewald_fit"]["sign"] == 1.0 and s_off["ewald_fit"]["sign"] == 0.0
    assert e_ok < e_off < e_bad, (e_ok, e_off, e_bad)
    assert s_ok["cc_gain_mean"] > s_off["cc_gain_mean"] > s_bad["cc_gain_mean"]


def test_ctfrefine_auto_takes_the_checked_sign(sim):
    s_auto, e_auto = _run(sim, "auto", check=True)
    ef, ec = s_auto["ewald_fit"], s_auto.get("ewald") or {}
    print(f"\n[ewald] auto: {ef['model']} ({ef['why']}); check at {ec.get('at')}: use_sign {ec.get('use_sign')}, "
          f"best {ec.get('best')}, gain {ec.get('gain')}, z {ec.get('z')}, hand_z {ec.get('hand_z')}, "
          f"defocus rms error {e_auto:.1f} A")
    assert ec.get("at") == "start"
    assert ef["sign"] in (0.0, SIGN) and ef["sign"] == float(ec.get("use_sign") or 0.0)


def test_auto_sign_from_the_refinement(sim):
    """auto: the sign the refinement behind the poses reconstructed with comes first (no check needed); a fixed
    setting is taken as it is; both is refused (a reconstruction's choice, not a model)."""
    from celeris import ctfrefine as cr
    prj, rj, ex = sim["prj"], sim["rj"], sim["ex"]
    s = cr.CtfRefineSettings(ewald="auto")
    sg, why, pre = cr._ewald_sign(prj, s, rj, ex, {"ewald": {"applied": "-1"}}, lambda *a: None)
    assert (sg, pre) == (-1.0, False) and rj.name in why
    sg, _, pre = cr._ewald_sign(prj, s, rj, ex, {"ewald": {"applied": "flat"}}, lambda *a: None)
    assert (sg, pre) == (0.0, True)                          # nothing measured: this job's own check decides
    sg, _, pre = cr._ewald_sign(prj, cr.CtfRefineSettings(ewald="auto", ewald_check=False), rj, ex, {},
                                lambda *a: None)
    assert (sg, pre) == (0.0, False)
    assert cr._ewald_sign(prj, cr.CtfRefineSettings(ewald="-1"), rj, ex, {}, lambda *a: None)[0] == -1.0
    with pytest.raises(ValueError):
        cr._ewald_sign(prj, cr.CtfRefineSettings(ewald="both"), rj, ex, {}, lambda *a: None)
