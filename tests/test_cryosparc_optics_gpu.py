# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""cryoSPARC's fitted optics on simulated images, end to end - needs a GPU (or CELERIS_DEVICE=cpu, slowly).

Particles are simulated with cryoSPARC's CTF model as tests/test_cryosparc_optics.py writes it out (_cs_odd,
_cs_quartic) with a
beam tilt of (0.5, -0.3) mrad, trefoil, 4th-order astigmatism and tetrafoil and a 0.8 % anisotropic magnification (not
symmetric), and written as a cryoSPARC .cs with those fields and the true poses. What is checked is that the import
applies the model of tests/test_cryosparc_optics.py and that our own CtfRefine
finds the same values in such images, not that cryoSPARC's refinement would. Then:
  - the import (relion_optics apply) carries them: a CtfRefine of the same particles imported without them
    (relion_optics keep) fits the same beam tilt, trefoil, magnification and 4th-order terms;
  - maps at the true poses (Reconstruct) and refinements from them (Refine3D) are as good with the imported optics as
    with the CtfRefine's, and better than without either;
  - the CtfRefine's fit written as a .cs (export.cryosparc_array, images as they are) and imported again gives that
    fit back.

    pytest -q -s tests/test_cryosparc_optics_gpu.py
"""
import math
import os
import sys

import mrcfile
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import export as ex
from celeris import optics as op
from celeris.engine import TWO_PI, Optics

sys.path.insert(0, os.path.dirname(__file__))
from test_cryosparc_optics import _cs_odd, _cs_quartic  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 96, 1.2, 6000
NOISE = 3.0                                                # noise sd / signal sd
OPTICS = Optics(300.0, 2.7, 0.1)
CS_A = OPTICS.cs_mm * 1e7
TILT_A = (CS_A * 0.5e-3, CS_A * -0.3e-3)                   # 0.5, -0.3 mrad (cryoSPARC's tilt_A = Cs x tilt)
TREFOIL_A = (1.2e4, -0.8e4)                                # 0.43 rad at 3 A
ANISO = (0.004, 0.0025, -0.0005, -0.003)                   # (not symmetric: a transposed M would show)
TETRA_A = (6e5, -4e5, 1.2e6, -8e5)                         # 4th-order astigmatism 0.43, tetrafoil 0.21 rad at 3 A
DEFOCUS = (1500.0, 2000.0, 2500.0, 3000.0)                 # (small: the delocalised signal stays in the box)
RES = 3.0
BAND = (4.0, 2.6)                                          # A: the maps compared in this band
quiet = dict(log=lambda *a: None)


def _atoms(n=400, seed=3):
    """A map with high-resolution detail: small Gaussians (sigma 0.8 px) in a sphere of radius 20 px."""
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 20
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def _simulate(root):
    """Stacks (one per micrograph, white protein) and a cryoSPARC .cs with the optics fields and the true poses."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(4)
    vol = _atoms().to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * APIX
    mic = torch.arange(N) % len(DEFOCUS)
    ctfp = torch.zeros(N, 6, dtype=torch.float64)
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2] = torch.tensor(DEFOCUS)[mic] + 150, torch.tensor(DEFOCUS)[mic] - 150, 30.0
    ctfp[:, 5] = 1.0
    M = np.eye(2) + np.reshape(ANISO, (2, 2))
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    qx, qy = M[0, 0] * kx + M[0, 1] * ky, M[1, 0] * kx + M[1, 1] * ky          # cycles / box
    qx64, qy64 = gpu.exact(qx) / box_a, gpu.exact(qy) / box_a                       # (float64; on the host for MPS)
    odd = torch.exp(1j * _cs_odd(TILT_A, TREFOIL_A, qx64, qy64, OPTICS.wavelength).float()).to(dev)
    tetra = _cs_quartic(0.0, TETRA_A, qx64, qy64, OPTICS.wavelength).float().to(dev)
    imgs = []
    for i in range(0, N, 256):
        j = min(i + 256, N)
        V.mag = torch.tensor(M, device=dev, dtype=torch.float32)               # V(A^T q)
        P = V.project(A[i:j].to(dev)).reshape(j - i, -1)
        V.mag = None
        chi, env = op.ctf_phase(ctfp[i:j].float().to(dev), OPTICS, qx, qy, box_a)    # the CTF at q
        chi = chi + tetra
        tt = t[i:j].to(dev)
        e = torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        X = (P * env * torch.sin(chi) * odd * e).reshape(j - i, B, -1)
        imgs.append(torch.fft.irfft2(X, s=(B, B), norm="forward").cpu())
    x = torch.cat(imgs)
    x = x / float(x.std())
    x = (x + NOISE * torch.randn(x.shape, generator=g)).numpy().astype(np.float32)
    os.makedirs(os.path.join(root, "J9", "extract"), exist_ok=True)
    n_mic = len(DEFOCUS)
    k = np.zeros(N, np.int64)
    for m in range(n_mic):
        sel = np.flatnonzero(mic.numpy() == m)
        k[sel] = np.arange(len(sel))
        with mrcfile.new(os.path.join(root, "J9", "extract", f"mic{m:03d}_particles.mrc"), overwrite=True) as f:
            f.set_data(x[sel])
            f.voxel_size = APIX
    from scipy.spatial.transform import Rotation
    f_ = [("uid", "<u8"), ("blob/path", "S40"), ("blob/idx", "<u4"), ("blob/shape", "<u4", (2,)),
          ("blob/psize_A", "<f4"), ("blob/sign", "<f4"), ("location/micrograph_uid", "<u8"),
          ("location/micrograph_path", "S64"), ("location/micrograph_shape", "<u4", (2,)),
          ("location/micrograph_psize_A", "<f4"), ("location/center_x_frac", "<f4"), ("location/center_y_frac", "<f4"),
          ("ctf/accel_kv", "<f4"), ("ctf/cs_mm", "<f4"), ("ctf/amp_contrast", "<f4"), ("ctf/df1_A", "<f4"),
          ("ctf/df2_A", "<f4"), ("ctf/df_angle_rad", "<f4"), ("ctf/phase_shift_rad", "<f4"), ("ctf/scale", "<f4"),
          ("ctf/bfactor", "<f4"), ("ctf/exp_group_id", "<u4"), ("ctf/tilt_A", "<f4", (2,)), ("ctf/trefoil_A", "<f4", (2,)),
          ("ctf/tetra_A", "<f4", (4,)), ("ctf/anisomag", "<f4", (4,)), ("alignments3D/pose", "<f4", (3,)),
          ("alignments3D/shift", "<f4", (2,)), ("alignments3D/psize_A", "<f4"), ("alignments3D/split", "<u4")]
    a = np.zeros(N, f_)
    a["uid"] = np.arange(N) + 10 ** 12
    a["blob/path"] = [f"J9/extract/mic{m:03d}_particles.mrc".encode() for m in mic.numpy()]
    a["blob/idx"], a["blob/shape"], a["blob/psize_A"], a["blob/sign"] = k, B, APIX, -1
    a["location/micrograph_uid"] = mic.numpy() + 1000
    a["location/micrograph_path"] = [f"S1/motioncorrected/mic{m:03d}.mrc".encode() for m in mic.numpy()]
    a["location/micrograph_shape"], a["location/micrograph_psize_A"] = (4096, 4096), APIX
    a["location/center_x_frac"] = (200.0 + 90.0 * (k % 40)) / 4096
    a["location/center_y_frac"] = (200.0 + 90.0 * (k // 40)) / 4096
    a["ctf/accel_kv"], a["ctf/cs_mm"], a["ctf/amp_contrast"] = OPTICS.voltage_kv, OPTICS.cs_mm, OPTICS.q0
    a["ctf/df1_A"], a["ctf/df2_A"] = ctfp[:, 0].numpy(), ctfp[:, 1].numpy()
    a["ctf/df_angle_rad"], a["ctf/scale"], a["ctf/exp_group_id"] = math.radians(30.0), 1.0, 1
    a["ctf/tilt_A"], a["ctf/trefoil_A"], a["ctf/anisomag"], a["ctf/tetra_A"] = TILT_A, TREFOIL_A, ANISO, TETRA_A
    a["alignments3D/pose"] = Rotation.from_matrix(A.double().numpy().transpose(0, 2, 1)).as_rotvec()
    a["alignments3D/shift"] = -t.numpy() / APIX
    a["alignments3D/psize_A"] = APIX
    a["alignments3D/split"] = (torch.randperm(N, generator=g) % 2).numpy()
    path = os.path.join(root, "J9", "J9_particles.cs")
    with open(path, "wb") as f:
        np.save(f, a)
    return path, vol.cpu()


def _import(prj, path, mode, label):
    """(Extract job, ImportParticles job with the poses) of an import with relion_optics mode."""
    from celeris.scheduler import queue_job, run_job
    j = queue_job(prj, "ImportParticles", {}, dict(path=path, particle_a=60.0, invert="no", relion_optics=mode), label)
    run_job(prj, j, **quiet)
    s = prj.summary_of(j)
    assert s["poses"], s
    return prj.job(s["particles_job"]), prj.job(j.id)


def _truth_refinement(prj, ext, imp, vol, label):
    """A "refinement" of the Extract job's particles at the imported (true) poses whose maps are the truth: what a
    CtfRefine fits against and the start of a Refine3D."""
    t = prj.table(imp, "particles").read()
    p = prj.particles(ext)
    mv = dict(zip(p["uid"].to_numpy(np.int64), p["movie_id"].to_numpy(np.int64)))
    uid = np.asarray(t["uid"], np.int64)
    rj = prj.new_job("Refine3D", dict(particles=ext.id, sym="C1"), [ext], label)
    prj.table(rj, "particles").write(dict(uid=uid, rot=t["rot"], tilt=t["tilt"], psi=t["psi"], shift_x_a=t["shift_x_a"],
                                          shift_y_a=t["shift_y_a"], half=np.asarray(t["half"]).astype(np.uint8),
                                          fit=np.ones(len(uid), np.float32), used=np.ones(len(uid), bool)),
                                     np.array([mv[u] for u in uid]))
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 24) / 4).clamp(0, 1)))
    for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                  ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), v, APIX)
    prj.set_status(rj, "finished", dict(resolution_a=RES, fsc_solvent=[1.0] * (B // 2 + 1), box=B, apix=APIX))
    return prj.job(rj.id)


def _fsc_truth(prj, j, vol, name="map_nomask.mrc"):
    from celeris.abinitio import fsc_maps
    from celeris.maputil import read_mrc
    m, _ = read_mrc(prj.job(j.id).find(name))
    f = fsc_maps(torch.as_tensor(m), vol).numpy()
    lo, hi = (int(round(B * APIX / r)) for r in BAND)
    return float(np.mean(f[lo:hi + 1]))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from celeris import ctfrefine as cr
    from celeris import jobs
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("csopt")
    path, vol = _simulate(str(tmp / "CS-proj"))
    prj = Project(str(tmp / "prj"))
    e_a, i_a = _import(prj, path, "apply", "applied")
    e_k, i_k = _import(prj, path, "keep", "kept")
    r_a = _truth_refinement(prj, e_a, i_a, vol, "truth_a")
    r_k = _truth_refinement(prj, e_k, i_k, vol, "truth_k")
    c = cr.ctf_refine_job(prj, r_k, cr.CtfRefineSettings(optics_apply="threshold", fit_spherical=False, fit_astig4=True,
                                                         fit_tetrafoil=True, range_a=300.0,
                                                         optics_particles=N, optics_images="on_the_fly",
                                                         given_tilt="ignore"), label="fit")
    cr.run_ctf_refine(prj, c, **quiet)
    c = prj.job(c.id)
    out = dict(prj=prj, vol=vol, path=path, e_a=e_a, e_k=e_k, r_a=r_a, r_k=r_k, c=c, rec={}, ref={})
    for nm, (parts, poses) in dict(imported=(e_a, r_a), fitted=(c, r_k), none=(e_k, r_k)).items():
        r = jobs.new_job(prj, "Reconstruct", {"particles": parts.id, "poses": poses.id},
                         dict(mask="none", sharpen=False, diameter_a=60.0), label=f"rec_{nm}")
        jobs.registry()["Reconstruct"].run(prj, r)
        out["rec"][nm] = _fsc_truth(prj, r, vol)
        r3 = jobs.new_job(prj, "Refine3D", {"particles": parts.id, "poses": poses.id},
                          dict(n_iter=4, diameter_a=60.0, rescue_iters=(), local_res=False), label=f"ref_{nm}")
        jobs.registry()["Refine3D"].run(prj, r3)
        s = prj.summary_of(r3)
        out["ref"][nm] = (float(s["resolution_a"]), _fsc_truth(prj, r3, vol))
    print(f"\n[cryoSPARC optics] map vs truth, mean FSC {BAND[0]}-{BAND[1]} A at the true poses: "
          + ", ".join(f"{k} {v:.4f}" for k, v in out["rec"].items())
          + "; Refine3D (resolution A, FSC to the truth): "
          + ", ".join(f"{k} {v[0]:.2f} / {v[1]:.4f}" for k, v in out["ref"].items()))
    return out


def _fit_of(prj, j):
    """The odd / magnification fit a reader of job j applies (the chain's composed fit)."""
    from celeris.polish import particle_optics
    uid = prj.particles(j, ["uid"])["uid"].to_numpy(np.int64)
    return particle_optics(prj, j, uid)


def test_ctfrefine_fits_what_was_imported(runs):
    """The CtfRefine (particles imported without their optics) finds cryoSPARC's beam tilt, trefoil and magnification;
    the imported fit is them exactly."""
    prj = runs["prj"]
    M = np.eye(2) + np.reshape(ANISO, (2, 2))
    aniso = lambda m: np.asarray(m) / math.sqrt(abs(np.linalg.det(m)))       # (the overall scale trades with defocus)
    # (imported: exact; fitted: within the noise of 2,400 particles at 3 A)
    for j, tol_mrad, tol_tref, tol_m, tol_tetra in ((runs["e_a"], 1e-4, 1.0, 1e-6, 1e-4),
                                                    (runs["c"], 0.03, 0.1 * 1.2e4, 6e-4, 0.25)):
        fit = _fit_of(prj, j)["fit"]
        d, _ = ex.odd_at_q(fit, 0)
        tilt, tref = op.cryosparc_odd(d, fit.s_max, OPTICS)
        print(f"[cryoSPARC optics] {j.name}: tilt_A {tilt[0]:.0f}, {tilt[1]:.0f} (truth {TILT_A[0]:.0f}, "
              f"{TILT_A[1]:.0f}), trefoil_A {tref[0]:.0f}, {tref[1]:.0f} (truth {TREFOIL_A[0]:.0f}, "
              f"{TREFOIL_A[1]:.0f}), mag {np.round(np.asarray(fit.mag).ravel(), 5).tolist()}")
        np.testing.assert_allclose(np.asarray(tilt) / CS_A * 1e3, np.asarray(TILT_A) / CS_A * 1e3, atol=tol_mrad)
        np.testing.assert_allclose(tref, TREFOIL_A, atol=tol_tref)
        np.testing.assert_allclose(aniso(fit.mag), aniso(M), atol=tol_m)
        # the k^4 phase beyond Cs at q, to 3 A (the CtfRefine's 4th-order astigmatism trades a little with the
        # particles' defocus astigmatism over the band: first run 0.17 rad off at 3 A; the maps equal, see below)
        cs_mm, tetra = ex.cryosparc_even_fields(_fit_of(prj, j), OPTICS)
        r_, t_ = np.meshgrid(np.linspace(0.05, 1.0, 20) / RES, np.linspace(0, 2 * np.pi, 60, endpoint=False))
        sx, sy = (r_ * np.cos(t_)).ravel(), (r_ * np.sin(t_)).ravel()
        err = np.abs(_cs_quartic(cs_mm, tetra, sx, sy, OPTICS.wavelength)
                     - _cs_quartic(OPTICS.cs_mm, TETRA_A, sx, sy, OPTICS.wavelength)).max()
        print(f"[cryoSPARC optics] {j.name}: tetra_A {np.round(tetra, -3).tolist()} (truth {list(TETRA_A)}), cs_mm "
              f"{cs_mm:.4f}; k^4 phase off by up to {err:.3f} rad at {RES} A")
        assert err < tol_tetra


def test_maps_are_as_good_imported_as_fitted(runs):
    """Map vs truth (mean FSC 4-2.6 A), at the true poses and after a Refine3D from them; first run (6,000 particles,
    noise sd 3 x signal sd, odd and 4th-order terms, an RTX PRO 6000): Reconstruct imported 0.8987, fitted 0.8980,
    none 0.7348; Refine3D 2.45 / 2.45 / 2.56 A, 0.8982 / 0.8975 / 0.8167."""
    rec, ref = runs["rec"], runs["ref"]
    assert rec["imported"] > rec["none"] + 0.1 and rec["fitted"] > rec["none"] + 0.1, rec
    assert abs(rec["imported"] - rec["fitted"]) < 0.005, rec
    assert ref["imported"][1] > ref["none"][1] + 0.04 and abs(ref["imported"][1] - ref["fitted"][1]) < 0.005, ref
    assert abs(ref["imported"][0] - ref["fitted"][0]) < 0.05 and ref["imported"][0] < ref["none"][0], ref


def test_fit_exported_as_cs_imports_back(runs, tmp_path):
    """The CtfRefine's on-the-fly fit as a .cs of the images as they are (tilt_A, trefoil_A, anisomag, defocus at q),
    imported into another project: the same odd phase at q and magnification."""
    from celeris.project import Project
    prj, c = runs["prj"], runs["c"]
    a = ex.cryosparc_array(prj, c)
    assert np.abs(a["ctf/tilt_A"]).max() > 0 and np.abs(a["ctf/anisomag"]).max() > 0
    p = os.path.join(str(tmp_path), "fit.cs")
    ex.write_cs(p, a)
    prj2 = Project(str(tmp_path / "prj2"))
    from celeris.importparticles import import_particles
    e2 = prj2.job(import_particles(prj2, p, particle_a=60.0, invert="no", **quiet))
    f1, f2 = _fit_of(prj, c)["fit"], _fit_of(prj2, e2)["fit"]
    t1, t2 = (np.concatenate(op.cryosparc_odd(ex.odd_at_q(f, 0)[0], f.s_max, OPTICS)) for f in (f1, f2))
    np.testing.assert_allclose(t2, t1, rtol=1e-4, atol=1.0)               # (A; the fits' own s_max differ)
    np.testing.assert_allclose(f2.mag, f1.mag, atol=1e-6)
