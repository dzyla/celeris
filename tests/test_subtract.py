# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle subtraction, symmetry expansion and focused local refinement on a simulated two-domain particle with a
known answer (needs a CUDA GPU; ~30 s). The tests after "remove inside / pad / revert" below use a simulation of their
own without a refinement and run on the CPU too (CELERIS_DEVICE=cpu, ~1 min; in CI's cpu list).

Domain A (large) is rigid; domain B (small) turns about a hinge between them by a different random rotation in every
particle (up to 12 deg), so a consensus refinement (dominated by A) blurs B. The particles are written into a project
(Extract job with CTF from four micrographs of different defocus), refined (Refine3D), then:
  - Subtract keeps B (a mask on B): the subtracted, re-centred images must match B's clean projections (A gone),
    and the job keeps uids, halves and poses (shifts follow the re-centring);
  - LocalRefine on the subtracted particles, focus mask on B: B's resolution in the mask must beat the consensus
    half maps' in the same mask, and B's poses must be closer to the truth than the consensus poses;
  - symmetry expansion: C2 copies keep the particle's uid and half, carry their own pose and region centre, and a
    poses job with one pose per particle is refused for them.

    pytest -q tests/test_subtract.py
"""

import os
import json

import numpy as np
import pytest
from celeris import particlestore
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 64, 3.0, 2000, 1.5
C_A, C_B, HINGE = np.array([-8.0, 0, 0]), np.array([14.0, 0, 0]), np.array([0.0, 0, 0])   # voxels (x, y, z)
_r = np.random.default_rng(3)
BLOBS_A = [tuple(C_A + _r.uniform(-7.0, 7.0, 3)) + (_r.uniform(0.8, 1.6), _r.uniform(0.6, 1.2)) for _ in range(20)]
BLOBS_B = [tuple(_r.uniform(-5.0, 5.0, 3)) + (_r.uniform(0.7, 1.1), _r.uniform(0.8, 1.3)) for _ in range(16)]  # B-centred
MAX_TURN, ENVELOPE_B = 25.0, 200.0             # B turns up to this (deg) about the hinge; data envelope (A^2)
DEFOCUS = (9000.0, 14000.0, 19000.0, 24000.0)


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _rand_rot(n, max_deg, g):
    ax = torch.randn(n, 3, generator=g)
    ax = ax / ax.norm(dim=1, keepdim=True)
    ang = torch.deg2rad(torch.rand(n, generator=g) * max_deg)
    K = torch.zeros(n, 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    s, c = ang.sin()[:, None, None], ang.cos()[:, None, None]
    return torch.eye(3)[None] + s * K + (1 - c) * (K @ K)


def _rel_err(A_est, A_true):
    """Median angle (deg) between estimated and true orientations after removing their mean offset (the map's frame
    is defined only up to a small common rotation)."""
    G = A_est.transpose(1, 2).double() @ A_true.double()
    U, _, V = torch.linalg.svd(G.sum(0))
    M = U @ V
    if torch.det(M) < 0:
        U[:, -1] *= -1
        M = U @ V
    tr = (M.T[None] @ G).diagonal(dim1=-2, dim2=-1).sum(-1)
    return float(torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))).median())


def _band_corr(x, y, kmax):
    """Correlation of image stacks x, y (n, b, b) over frequencies up to kmax (cycles/box), pooled."""
    b = x.shape[-1]
    fy, fx = freqs(b, "cpu")
    keep = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) <= kmax
    X, Y = torch.fft.rfft2(torch.as_tensor(x)), torch.fft.rfft2(torch.as_tensor(y))
    X, Y = X[:, keep], Y[:, keep]
    return float((X.conj() * Y).real.sum() / ((X.abs() ** 2).sum() * (Y.abs() ** 2).sum()).sqrt())


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("subtract")
    g = torch.Generator().manual_seed(5)
    VA, VB = ab.Volume(BOX, dev), ab.Volume(BOX, dev)
    VA.set_real(_volume(BLOBS_A).to(dev))
    VB.set_real(_volume(BLOBS_B).to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    R = _rand_rot(N, MAX_TURN, g)                                  # B about the hinge, per particle
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0            # A
    h, cB = torch.tensor(HINGE, dtype=torch.float32) * APIX, torch.tensor(C_B, dtype=torch.float32) * APIX
    A_B = A @ R
    t_B = t + (A @ (h[None, :, None] + R @ (cB - h)[None, :, None]))[:, :2, 0]
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 5] = 1
    ctf_p[:, 4] = ENVELOPE_B                                   # signal envelope (unknown to the jobs, as in real data)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)

    def img(V, A_, t_):
        c = ctf_2d(ctf_p.to(dev), optics, fy, fx, BOX * APIX)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t_[:, 0, None, None].to(dev) + fy[None, :, None] * t_[:, 1, None, None].to(dev)))
        return torch.fft.irfft2(V.project(A_.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    a, b_ = img(VA, A, t), img(VB, A_B, t_B)
    sc = float((a + b_).std())
    a, b_ = a / sc, b_ / sc
    noise = NOISE * torch.randn(a.shape, generator=g)
    x = (a + b_ + noise).numpy()

    # a project: 4 micrographs (defocus), one Extract job holding the particles, a start poses job
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")      # (the images are read back with mrcfile below)
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=120.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 300.0 * (k % 40), 300.0 + 300.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    st = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth_A")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(st, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    ab._save_mrc(st.out("map_nomask.mrc"), _volume(BLOBS_A) + _volume([(bx + C_B[0], by, bz, s, w) for bx, by, bz, s, w in BLOBS_B]), APIX)
    prj.set_status(st, "finished", dict(resolution_a=12.0))
    # consensus refinement (global poses, dominated by A)
    cons = jobs.refine3d_job(prj, ex, st, st, jobs.Refine3DSettings(n_iter=4, res_start_a=12.0, drop_frac=0.0,
                                                                  save_iterations=True, insertion="best"))
    jobs.run_refine3d(prj, cons, log=lambda *a: None)
    # the mask on B (a MaskCreate job holding a soft sphere about B's rest position)
    mj = prj.new_job("MaskCreate", dict(map=cons.id), [cons], "B")
    rgrid = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z_, y_, x_ = torch.meshgrid(rgrid, rgrid, rgrid, indexing="ij")
    d = torch.sqrt((x_ - C_B[0]) ** 2 + y_ ** 2 + z_ ** 2)
    mask = torch.clamp((11.5 - d) / 2.5, 0, 1)
    mask = 0.5 - 0.5 * torch.cos(np.pi * mask)
    ab._save_mrc(mj.out("mask.mrc"), mask, APIX)
    prj.set_status(mj, "finished", {})
    return dict(prj=prj, ex=ex, cons=cons, mask=mj, mask_vol=mask, uid=uid, a=a.numpy(), b=b_.numpy(), noise=noise.numpy(), A=A,
                A_B=A_B, t_B=t_B, half=half, mids=mids)


def _recentred(stack, d_px, nb):
    """Images moved by -d (px, the job's re-centring) and cut to nb (as Subtract does)."""
    b = stack.shape[-1]
    fy, fx = freqs(b, "cpu")
    X = torch.fft.rfft2(torch.as_tensor(stack), norm="forward")
    d = torch.as_tensor(d_px, dtype=torch.float32)
    X = X * torch.exp(2j * np.pi / b * (fx[None, None, :] * d[:, 0, None, None] + fy[None, :, None] * d[:, 1, None, None]))
    o = b // 2 - nb // 2
    return torch.fft.irfft2(X, s=(b, b), norm="forward")[:, o:o + nb, o:o + nb].numpy()


def test_subtract_keeps_domain_b(sim):
    import mrcfile
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = sim["prj"]
    sj = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(box=40))
    summ = run_subtract(prj, sj, log=lambda *a: None)
    sim["sub"] = sj
    assert summ["images"] == summ["particles"] == N and summ["box"] == 40 and not summ["warnings"], summ
    assert 0.7 < summ["scale_median"] < 1.4, summ["scale_median"]
    assert sj.find("subtract.png")
    P = prj.particles(sj)
    assert set(P.columns) >= {"uid", "x_a", "y_a", "rot", "tilt", "psi", "shift_x_a", "shift_y_a", "half", "sub_scale"}
    assert int(P["box"].iloc[0]) == 40 and np.all(P["stack"].str.startswith(f"data/{sj.id:03d}/"))
    order = np.argsort(sim["uid"])
    i = order[np.searchsorted(sim["uid"][order], P["uid"].to_numpy())]            # simulated particle of each row
    assert np.array_equal(np.sort(P["uid"]), np.sort(sim["uid"]))
    assert np.array_equal(P["half"].to_numpy().astype(int), sim["half"][i])     # halves of the refinement kept
    E = prj.particles(sim["ex"]).set_index("uid").loc[P["uid"]]
    d = np.stack([P["x_a"].to_numpy() - E["x_a"].to_numpy(), P["y_a"].to_numpy() - E["y_a"].to_numpy()], 1)
    # the re-centred box holds B's centre: its projected position is the new box centre (within the pose error)
    cB = torch.tensor(C_B * APIX, dtype=torch.float32)
    A_c = ab.euler_to_matrix(torch.tensor(P["rot"].to_numpy()), torch.tensor(P["tilt"].to_numpy()), torch.tensor(P["psi"].to_numpy()))
    pos = (A_c @ cB)[:, :2].numpy() + np.stack([P["shift_x_a"], P["shift_y_a"]], 1)
    assert np.median(np.linalg.norm(pos, axis=1)) < 1.0, np.median(np.linalg.norm(pos, axis=1))
    # images: subtracted minus the (known) noise, against B's and A's clean images moved and cut the same way
    y = np.concatenate([mrcfile.open(prj.abs(s), permissive=True).data[P["slice"].to_numpy()[P["stack"].to_numpy() == s]]
                        for s in P["stack"].unique()]).astype(np.float32)
    y_rows = np.concatenate([np.flatnonzero(P["stack"].to_numpy() == s) for s in P["stack"].unique()])
    y = y[np.argsort(y_rows)]
    nb = 40
    dpx = d / APIX
    a_c, b_c, n_c = (_recentred(sim[k][i], dpx, nb) for k in ("a", "b", "noise"))
    x_c = a_c + b_c + n_c
    kmax = nb * APIX / 8.0                                           # to 8 A (the consensus map is at ~6-8 A)
    cb_sub, ca_sub = _band_corr(y - n_c, b_c, kmax), _band_corr(y - n_c, a_c, kmax)
    cb_raw = _band_corr(x_c - n_c, b_c, kmax)
    print(f"\n[test] subtracted - noise vs B: {cb_sub:.3f} (before: {cb_raw:.3f}); vs A: {ca_sub:.3f}; "
          f"scale median {summ['scale_median']}, {summ['seconds']} s")
    assert cb_sub > 0.9 and cb_sub > cb_raw + 0.2 and abs(ca_sub) < 0.25, (cb_sub, cb_raw, ca_sub)


def test_local_refine_improves_domain_b(sim):
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    if "sub" not in sim:
        pytest.skip("needs the subtraction test's job")
    lj = local_refine_job(prj, sim["sub"], sim["cons"], sim["mask"], None,
                          LocalRefineSettings(n_iter=8, drop_frac=0.0, max_angle_deg=30.0, prior_angle_deg=10.0,
                                              prior_shift_a=3.3))
    summ = run_local_refine(prj, lj, log=lambda *a: None)
    for f in ("map.mrc", "half1_unfil.mrc", "mask.mrc", "focus_fsc.png", "fsc.png"):
        assert lj.find(f), f
    uid = sim["uid"]
    o = np.argsort(uid)

    cB = torch.tensor(C_B * APIX, dtype=torch.float32)

    def err(job):
        """Median orientation error vs B's true pose (deg) and error of B's projected centre (A) in the micrograph:
        the job's box centre (aligned_particles) + its shift + (A c_B)_xy vs the extraction centre + B's true one."""
        t = prj.table(job, "particles").read()
        i = o[np.searchsorted(uid[o], t["uid"])]
        A_est = ab.euler_to_matrix(torch.tensor(t["rot"]), torch.tensor(t["tilt"]), torch.tensor(t["psi"]))
        box_c = prj.particles(prj.aligned_particles(job)).set_index("uid").loc[t["uid"], ["x_a", "y_a"]].to_numpy()
        ex_c = prj.particles(sim["ex"]).set_index("uid").loc[t["uid"], ["x_a", "y_a"]].to_numpy()
        est = box_c + np.stack([t["shift_x_a"], t["shift_y_a"]], 1) + (A_est @ cB)[:, :2].numpy()
        d = np.linalg.norm(est - (ex_c + sim["t_B"][i].numpy()), axis=1)
        return _rel_err(A_est, sim["A_B"][i]), t, i, float(np.median(d))
    e_cons, _, _, d_cons = err(sim["cons"])
    e_loc, t, i, d_loc = err(lj)
    assert d_loc < 0.6 * d_cons and d_loc < 2.0, (d_loc, d_cons)       # shifts back in the consensus frame
    assert np.array_equal(t["half"].astype(int), sim["half"][i])             # gold-standard halves kept
    # B's signal kept in the maps (unfiltered half-map average vs the truth, B at rest, in the B mask): per shell
    # the regression of the map on the truth relative to low resolution (blurring by pose errors attenuates it)
    import mrcfile
    B = torch.as_tensor(_volume([(x + C_B[0], y, z, s, w) for x, y, z, s, w in BLOBS_B]))
    m = sim["mask_vol"]
    k = torch.fft.fftfreq(BOX) * BOX
    sh = torch.round(torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + torch.arange(BOX // 2 + 1.0)[None, None] ** 2))
    sh = sh.long().clamp(max=BOX // 2).reshape(-1)
    FB = torch.fft.rfftn(B * m).reshape(-1)
    kept = {}
    for nm, j in (("local", lj), ("consensus", sim["cons"])):
        v = 0
        for h in (1, 2):
            with mrcfile.open(j.find(f"half{h}_unfil.mrc"), permissive=True) as f:
                v = v + 0.5 * torch.as_tensor(np.asarray(f.data, np.float32))
        FV = torch.fft.rfftn(v * m).reshape(-1)
        beta = torch.zeros(BOX // 2 + 1).index_add_(0, sh, (FV * FB.conj()).real) / \
            torch.zeros(BOX // 2 + 1).index_add_(0, sh, FB.abs() ** 2).clamp_min(1e-12)
        band = slice(int(BOX * APIX / 12), int(BOX * APIX / 8) + 1)             # 12-8 A
        kept[nm] = float(beta[band].mean() / beta[2:5].mean())
    print(f"\n[test] domain B: half-map resolution {summ['resolution_a']} A local vs {summ['consensus_region_resolution_a']} "
          f"A consensus (same mask); signal kept at 12-8 A {kept['local']:.2f} vs {kept['consensus']:.2f}; "
          f"pose error median {e_loc:.2f} vs {e_cons:.2f} deg, centre {d_loc:.2f} vs {d_cons:.2f} A; {summ['seconds']} s")
    # <=: the consensus refinement reaches this simulation's floor too (6.67 A since the Refine3D step schedule of
    # abinitio.FAST_STEPS; 7.06 A before); the signal kept and the pose error below show the local refinement's gain
    assert summ["resolution_a"] <= summ["consensus_region_resolution_a"], summ
    assert kept["local"] > 1.3 * kept["consensus"], kept
    assert e_loc < 0.6 * e_cons, (e_loc, e_cons)


def _pose_err(sim, job):
    """Median orientation error vs B's true pose (deg, after the frame's common rotation) and median error of B's
    projected centre (A) of a job's poses."""
    prj, uid = sim["prj"], sim["uid"]
    o = np.argsort(uid)
    cB = torch.tensor(C_B * APIX, dtype=torch.float32)
    t = prj.table(job, "particles").read()
    i = o[np.searchsorted(uid[o], t["uid"])]
    A_est = ab.euler_to_matrix(torch.tensor(t["rot"]), torch.tensor(t["tilt"]), torch.tensor(t["psi"]))
    box_c = prj.particles(prj.aligned_particles(job)).set_index("uid").loc[t["uid"], ["x_a", "y_a"]].to_numpy()
    ex_c = prj.particles(sim["ex"]).set_index("uid").loc[t["uid"], ["x_a", "y_a"]].to_numpy()
    est = box_c + np.stack([t["shift_x_a"], t["shift_y_a"]], 1) + (A_est @ cB)[:, :2].numpy()
    d = np.linalg.norm(est - (ex_c + sim["t_B"][i].numpy()), axis=1)
    return _rel_err(A_est, sim["A_B"][i]), float(np.median(d))


def test_local_refine_on_the_fly_subtraction(sim):
    """LocalRefine subtract=True on the original particles (no Subtract job): domain A's projection at the consensus
    poses is subtracted in memory, then B is refined about its mask centre - B's poses as close to the truth as from a
    Subtract job's particles."""
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    lj = local_refine_job(prj, sim["ex"], sim["cons"], sim["mask"], None,
                          LocalRefineSettings(n_iter=8, drop_frac=0.0, max_angle_deg=30.0, subtract=True,
                                              prior_angle_deg=10.0, prior_shift_a=3.3),
                          label="otf")
    summ = run_local_refine(prj, lj, log=lambda *a: None)
    e_cons, d_cons = _pose_err(sim, sim["cons"])
    e_loc, d_loc = _pose_err(sim, lj)
    print(f"\n[test] on-the-fly subtraction: pose error {e_loc:.2f} vs {e_cons:.2f} deg, centre {d_loc:.2f} vs "
          f"{d_cons:.2f} A, {summ['resolution_a']} vs {summ['consensus_region_resolution_a']} A, scale "
          f"{summ['subtracted']['scale_median']}")
    assert 0.7 < summ["subtracted"]["scale_median"] < 1.4, summ["subtracted"]
    # per-shell scale in the images' units (subtract_loaded: x bmax / B_full; it was the working box's projection
    # units - Modes3D at box 116 read 4.13 where LocalRefine at 450 read 1.07 for the same subtraction)
    assert 0.8 < summ["subtracted"]["shell_scale"][0] < 1.25, summ["subtracted"]
    # Modes3D at these poses repeats the subtraction on its own, smaller working box (12 A: box 36 of 64): the same
    # per-shell scale at 40 A (before it was reported in the working box's projection units: x 64 / 36)
    from celeris.modes import run_modes3d
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, filter_res_a=12.0, n_iter=3, sym="C1", particles=lj.id,
                                     poses=lj.id, mask=None), [lj], "otf_modes")
    sm = run_modes3d(prj, mj, log=lambda *a: None)["subtracted"]
    print(f"[test] per-shell scale at {summ['subtracted']['shell_scale_a'][0]} A: LocalRefine "
          f"{summ['subtracted']['shell_scale'][0]}, Modes3D {sm['shell_scale'][0]} (at {sm['shell_scale_a'][0]} A)")
    assert abs(sm["shell_scale"][0] / summ["subtracted"]["shell_scale"][0] - 1) < 0.15, (sm, summ["subtracted"])
    assert e_loc < 0.6 * e_cons and d_loc < 0.6 * d_cons, (e_loc, e_cons, d_loc, d_cons)
    assert summ["resolution_a"] <= summ["consensus_region_resolution_a"], summ
    sim["otf"] = (e_loc, d_loc)


def test_local_refine_ref_denmod(sim):
    """ref_denmod in LocalRefine: the region's references density-modified in the focus mask every iteration (here from
    the first: ref_denmod_from_a 30), recorded in the summary; B's poses still beat the consensus poses as with the
    plain references, and the map's FSC is the images' (not the modified references')."""
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    lj = local_refine_job(prj, sim["ex"], sim["cons"], sim["mask"], None,
                          LocalRefineSettings(n_iter=6, drop_frac=0.0, max_angle_deg=30.0, subtract=True,
                                              prior_angle_deg=10.0, prior_shift_a=3.3, ref_denmod=True,
                                              ref_denmod_from_a=30.0),
                          label="denmod")
    summ = run_local_refine(prj, lj, log=lambda *a: None)
    e_cons, d_cons = _pose_err(sim, sim["cons"])
    e_loc, d_loc = _pose_err(sim, lj)
    print(f"\n[test] ref_denmod: {len(summ['ref_denmod'])} modified iterations, pose error {e_loc:.2f} vs {e_cons:.2f} "
          f"deg, {summ['resolution_a']} vs {summ['consensus_region_resolution_a']} A")
    assert len(summ["ref_denmod"]) >= 3, summ.get("ref_denmod")
    assert all(r["estimator"] == "within-half (fscadd)" and any(h["applied"] for h in r["halves"])
               for r in summ["ref_denmod"])
    assert all(h.get("noise_level_window") == "focus" for r in summ["ref_denmod"] for h in r["halves"] if h["applied"])
    assert e_loc < 0.6 * e_cons and d_loc < 0.6 * d_cons, (e_loc, e_cons, d_loc, d_cons)


def test_local_refine_hinge_fulcrum(sim):
    """Starting from domain A's true poses, B is off by its turn about the hinge (box centre here; B's centre moves
    ~5 A in the image). With the fulcrum on the hinge ("x, y, z" from the map's corner) the turn needs no shift, so a
    shift limit of 1 A still recovers B; about B's mask centre the same limit cannot follow B's centre, and its
    position stays off."""
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    truth = prj.job(next(int(i) for i in prj.jobs("Refine3D").id if prj.job(int(i)).label == "truth_A"))
    corner = tuple((HINGE + BOX // 2) * APIX)                      # the hinge in A from the map's corner
    out = {}
    for name, f in (("hinge", ", ".join(f"{v:g}" for v in corner)), ("mask", "mask")):
        lj = local_refine_job(prj, sim["ex"], truth, sim["mask"], sim["cons"],
                              LocalRefineSettings(n_iter=8, drop_frac=0.0, max_angle_deg=30.0, max_shift_a=1.0, step_deg=3.0,
                                                  prior_angle_deg=10.0, prior_shift_a=3.3, subtract=True, fulcrum=f),
                              label=f"fulcrum_{name}")
        summ = run_local_refine(prj, lj, log=lambda *a: None)
        out[name] = _pose_err(sim, lj) + (summ["resolution_a"],)
        if name == "hinge":
            assert np.allclose(summ["fulcrum_a"], HINGE * APIX) and np.allclose(summ["fulcrum_from_corner_a"], corner)
    e_in, d_in = _pose_err(sim, truth)
    print(f"\n[test] fulcrum, shift limit 1 A, from A's true poses: hinge {out['hinge'][0]:.2f} deg / "
          f"{out['hinge'][1]:.2f} A / {out['hinge'][2]} A, mask centre {out['mask'][0]:.2f} deg / {out['mask'][1]:.2f} "
          f"A / {out['mask'][2]} A, input {e_in:.2f} deg / {d_in:.2f} A")
    assert out["hinge"][0] < 0.4 * e_in and out["hinge"][1] < 0.4 * d_in, (out, e_in, d_in)
    assert out["hinge"][1] < 0.5 * out["mask"][1], out


def test_local_refine_prior(sim):
    """A tight rotation / shift prior about the input poses holds them near the consensus (B barely moves); the
    default prior (a third of the limits) lets B move as without one."""
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    out = {}
    for name, kw in (("tight", dict(prior_angle_deg=0.5, prior_shift_a=0.3)), ("none", dict(prior=False))):
        lj = local_refine_job(prj, sim["ex"], sim["cons"], sim["mask"], None,
                              LocalRefineSettings(n_iter=4, drop_frac=0.0, max_angle_deg=30.0, subtract=True, **kw),
                              label=f"prior_{name}")
        out[name] = run_local_refine(prj, lj, log=lambda *a: None)["angle_change_deg_median"]
    print(f"\n[test] median orientation change: tight prior {out['tight']} deg, no prior {out['none']} deg")
    assert out["tight"] < 0.3 * out["none"], out


def test_symmetry_expansion_copies(sim):
    from celeris import jobs
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = sim["prj"]
    sj = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(sym_expand="C2", subtract=False, box=40))
    summ = run_subtract(prj, sj, log=lambda *a: None)
    assert summ["images"] == 2 * N and summ["copies"] == 2
    t = prj.table(sj, "particles").read()
    assert sorted(set(t["copy"].astype(int))) == [0, 1] and len(np.unique(t["uid"])) == N
    for k in ("half",):                                              # copies of a particle stay in its half set
        u0, u1 = (t["copy"] == 0), (t["copy"] == 1)
        o0, o1 = np.argsort(t["uid"][u0]), np.argsort(t["uid"][u1])
        assert np.array_equal(t[k][u0][o0], t[k][u1][o1])
    # copy 1 = pose x the 2-fold: the same particle, its other symmetry position
    A0 = ab.euler_to_matrix(torch.tensor(t["rot"][u0][o0]), torch.tensor(t["tilt"][u0][o0]), torch.tensor(t["psi"][u0][o0]))
    A1 = ab.euler_to_matrix(torch.tensor(t["rot"][u1][o1]), torch.tensor(t["tilt"][u1][o1]), torch.tensor(t["psi"][u1][o1]))
    assert torch.allclose(A0 @ ab.symmetry_ops("C2")[1], A1, atol=1e-4)
    with pytest.raises(ValueError, match="symmetry-expanded"):        # one pose per particle cannot start the copies
        jobs._posed_particles(prj, sj, sj, sim["cons"])
    src, poses, t_start, half, n_dup, _ = jobs._posed_particles(prj, sj, sj, sj)
    assert src.N == 2 * N and n_dup == 0 and np.allclose(t_start, np.stack([poses["shift_x_a"], poses["shift_y_a"]], 1), atol=1e-3)


def _b_corr(job, name):
    """Correlation of a job's map with domain B at the box centre (B's frame after a re-centring Subtract), on the
    map's grid, up to 12 A."""
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc
    v, ap = read_mrc(job.find(name))
    n = v.shape[0]
    t = map_to_box(_volume(BLOBS_B, b=int(round(n * ap / APIX / 2)) * 2), APIX, n, ap)
    k = torch.as_tensor(np.sqrt(sum(g ** 2 for g in np.meshgrid(*([np.fft.fftfreq(n) * n] * 2 + [np.arange(n // 2 + 1)]),
                                                                  indexing="ij"))))
    keep = (k <= n * ap / 12.0).float()
    V, T = torch.fft.rfftn(torch.as_tensor(v)) * keep, torch.fft.rfftn(t) * keep
    return float((V.conj() * T).real.sum() / ((V.abs() ** 2).sum() * (T.abs() ** 2).sum()).sqrt())


def test_refine_and_classify_recentred_subtraction(sim):
    """Refine3D and Class3D on a re-centring Subtract job's particles (box 64 -> 40, B 42 A off the consensus centre)
    at its poses, reference = the consensus: the jobs move the consensus map and the focus mask to the region's centre
    before cutting them to the smaller box and shift the poses with them (LocalRefine's frame), so their maps hold B
    at the box centre - not the consensus box's middle, B cut at the edge, the reconstruction wrapped - and Refine3D
    brings B's orientations closer to the truth than the consensus."""
    from celeris import jobs
    from celeris.class3d import Class3DSettings, class3d_job, run_class3d
    prj = sim["prj"]
    if "sub" not in sim:
        pytest.skip("needs the subtraction test's job")
    sj, cons, mj = sim["sub"], sim["cons"], sim["mask"]
    rj = jobs.refine3d_job(prj, sj, sj, cons, jobs.Refine3DSettings(n_iter=4, res_start_a=12.0, drop_frac=0.0,
                                                                  mask=str(mj.id), sharpen=False), label="sub_refine")
    jobs.run_refine3d(prj, rj, log=lambda *a: None)
    cj = class3d_job(prj, sj, sj, cons, Class3DSettings(n_classes=1, n_iter=3, res_a=10.0, init="consensus",
                                                        mask=str(mj.id), subtract=False, sharpen=False),
                     label="sub_class")
    run_class3d(prj, cj, log=lambda *a: None)
    sim["sub_refine"], sim["sub_class"] = prj.job(rj.id), prj.job(cj.id)
    c_ref, c_cls = _b_corr(prj.job(rj.id), "map_nomask.mrc"), _b_corr(prj.job(cj.id), "class01_map_nomask.mrc")
    e_cons, _ = _pose_err(sim, cons)
    t = prj.table(rj, "particles").read()
    o = np.argsort(sim["uid"])
    i = o[np.searchsorted(sim["uid"][o], t["uid"])]
    e_ref = _rel_err(ab.euler_to_matrix(*(torch.as_tensor(t[k]) for k in ("rot", "tilt", "psi"))), sim["A_B"][i])
    shift = float(np.median(np.hypot(t["shift_x_a"], t["shift_y_a"])))
    print(f"\n[test] re-centred Subtract: map vs B to 12 A: Refine3D {c_ref:.3f}, Class3D {c_cls:.3f}; B pose error "
          f"{e_ref:.2f} vs consensus {e_cons:.2f} deg; shifts median {shift:.2f} A")
    assert c_ref > 0.8 and c_cls > 0.8, (c_ref, c_cls)
    assert e_ref < 0.8 * e_cons, (e_ref, e_cons)
    assert shift < 5.0, shift                   # about B's centre (the box centre), not 42 A away


def test_classify_at_local_refine_poses_of_recentred_subtraction(sim):
    """Class3D on a re-centring Subtract job's particles at a LocalRefine's poses of them (reference = that
    LocalRefine): LocalRefine writes its poses back in the consensus frame about the re-centred boxes, so the class
    map must be made in the Subtract's frame (B at the box centre). A consensus box cut about its own centre puts B 42 A
    off it, clipped by the 40 px box."""
    from celeris.class3d import Class3DSettings, class3d_job, run_class3d
    from celeris.subtract import LocalRefineSettings, local_refine_job, recentred_frame, run_local_refine
    prj = sim["prj"]
    if "sub" not in sim:
        pytest.skip("needs the subtraction test's job")
    sj, mj = sim["sub"], sim["mask"]
    lj = local_refine_job(prj, sj, sj, mj, None, LocalRefineSettings(n_iter=2, drop_frac=0.0, max_angle_deg=30.0,
                                                                     prior_angle_deg=10.0, sharpen=False),
                          label="sub_local_for_class")
    run_local_refine(prj, lj, log=lambda *a: None)
    rf_s, rf_l = recentred_frame(prj, sj, APIX, 40), recentred_frame(prj, lj, APIX, 40)
    assert rf_l is not None and rf_l.c_vox == rf_s.c_vox, (rf_s and rf_s.c_vox, rf_l and rf_l.c_vox)
    cj = class3d_job(prj, sj, lj, lj, Class3DSettings(n_classes=1, n_iter=3, res_a=10.0, init="consensus",
                                                      mask=str(mj.id), subtract=False, sharpen=False),
                     label="sub_class_at_local")
    run_class3d(prj, cj, log=lambda *a: None)
    c_cls = _b_corr(prj.job(cj.id), "class01_map_nomask.mrc")
    print(f"\n[test] Class3D at LocalRefine's poses of re-centred images: class map vs B to 12 A {c_cls:.3f}")
    assert c_cls > 0.8, c_cls


def test_reconstruct_sieve_and_curve_at_recentred_poses_work_in_the_region_frame(sim):
    """Reconstruct, Sieve and ParticleCurve on a re-centring Subtract job's images at its poses, or at a LocalRefine's
    poses of them (both describe the consensus map about its own centre, 42 A from the images' box centre): the
    region's frame, as Refine3D and Class3D - B at the box centre, the frame recorded, the poses written about it.
    Before, they reconstructed in the consensus frame cut to the 40 px box: B 14 px off the centre at the box edge
    (map vs B at the centre 0.11; with a 28 px box the wrapped map read 6.0 A, Nyquist, where the same images in
    the region's frame read 7.0 A). At a region-frame job's poses (Refine3D on the Subtract) the maps were in that
    frame already but carried no frame record: a mask made on them was read 42 A away."""
    import mrcfile
    from celeris import jobs, particlecurve as pc, sieve as sv
    from celeris.reconstruct import run_reconstruct
    from celeris.subtract import LocalRefineSettings, local_refine_job, recentred_frame, run_local_refine
    prj = sim["prj"]
    if "sub" not in sim or "sub_refine" not in sim:
        pytest.skip("needs the subtraction and the re-centred refinement tests' jobs")
    sj, mj = sim["sub"], sim["mask"]
    lj = local_refine_job(prj, sj, sj, mj, None, LocalRefineSettings(n_iter=2, drop_frac=0.0, max_angle_deg=30.0,
                                                                     prior_angle_deg=10.0, sharpen=False),
                          label="sub_local_for_reconstruct")
    run_local_refine(prj, lj, log=lambda *a: None)
    lj = prj.job(lj.id)
    c_want = [round(float(x), 3) for x in recentred_frame(prj, sj, APIX, 40).c_xyz]
    got = {}
    for name, poses in (("at the Subtract's poses", sj), ("at the LocalRefine's poses", lj)):
        j = jobs.new_job(prj, "Reconstruct", dict(particles=sj.id, poses=poses.id), dict(sharpen=False))
        summ = run_reconstruct(prj, j, log=lambda *a: None)
        j = prj.job(j.id)
        t = prj.table(j, "particles").read()
        got[name] = (_b_corr(j, "map_nomask.mrc"), float(np.median(np.hypot(t["shift_x_a"], t["shift_y_a"]))))
        assert summ["frame"]["kind"] == "region" and summ["frame"]["centre_a"] == c_want, summ.get("frame")
        with mrcfile.open(j.find("map_nomask.mrc"), permissive=True, header_only=True) as m:
            assert abs(float(m.header.origin.x) - ((BOX // 2) * APIX + c_want[0] - 20 * APIX)) < 1e-2
    # the same images at a region-frame job's poses: in its frame already, and now said so
    rr = sim["sub_refine"]
    j = jobs.new_job(prj, "Reconstruct", dict(particles=sj.id, poses=rr.id), dict(sharpen=False))
    summ = run_reconstruct(prj, j, log=lambda *a: None)
    got["at the region refinement's poses"] = (_b_corr(prj.job(j.id), "map_nomask.mrc"), 0.0)
    assert summ["frame"] == prj.summary_of(rr)["frame"], summ.get("frame")
    # the original images at the LocalRefine's poses stay in the consensus frame (their box holds the whole particle)
    j = jobs.new_job(prj, "Reconstruct", dict(particles=sim["ex"].id, poses=lj.id), dict(sharpen=False))
    assert not run_reconstruct(prj, j, log=lambda *a: None).get("frame")
    sv_j = jobs.registry()["Sieve"].make(prj, lj.id, sv.SieveSettings(remove_share=0.1, max_rounds=1, patience=1,
                                                                     min_particles=500, sharpen=False))
    s_s = jobs.registry()["Sieve"].run(prj, sv_j, log=lambda *a: None)
    got["Sieve"] = (_b_corr(prj.job(sv_j.id), "map_nomask.mrc"), 0.0)
    cv = pc.particle_curve_job(prj, sj, lj, pc.ParticleCurveSettings(n_counts=3, min_particles=500, draws=1))
    s_c = pc.run_particle_curve(prj, cv, log=lambda *a: None)
    with mrcfile.open(prj.job(cv.id).find("mask.mrc"), permissive=True) as m:
        mk = np.asarray(m.data, np.float64)
    g = np.arange(mk.shape[0]) - mk.shape[0] // 2
    com = [float((mk.sum(tuple(a for a in range(3) if a != ax)) * g).sum() / mk.sum()) for ax in range(3)]
    print("\n[test] images of a re-centring Subtract, map vs B at the box centre to 12 A / median shift (A): "
          + "; ".join(f"{k} {v[0]:.3f} / {v[1]:.1f}" for k, v in got.items())
          + f"; ParticleCurve mask centre of mass (z, y, x px) {[round(x, 1) for x in com]}")
    assert all(v[0] > 0.8 for v in got.values()), got
    assert all(v[1] < 5.0 for v in got.values()), got                # about B's centre, not 42 A away
    assert s_s["frame"]["centre_a"] == c_want and s_c["frame"]["centre_a"] == c_want
    assert max(abs(x) for x in com) < 3.0, com                       # (the mask of the map: B at the centre; 14 px off)


def test_region_frame_follows_the_images_and_the_frame_of_the_poses(sim):
    """Which poses of a re-centring Subtract's images are moved to the region (subtract.recentred_frame): those in the
    consensus frame - also the consensus refinement's own, matched by uid (before: taken as they were, Refine3D and
    Class3D maps against B 0.11) - and not those already in the region's frame: a LocalRefine started from a Refine3D
    of the re-centred images writes its poses back in that refinement's frame, and Class3D at them moved them a second
    time (0.10; the LocalRefine's own map 0.99). HeteroRefine does not use poses of such images (every
    particle searches every map, placed in the images' region)."""
    from celeris import jobs
    from celeris.class3d import Class3DSettings, class3d_job, run_class3d
    from celeris.subtract import LocalRefineSettings, local_refine_job, recentred_frame, run_local_refine
    prj = sim["prj"]
    if "sub" not in sim or "sub_refine" not in sim:
        pytest.skip("needs the subtraction and the re-centred refinement tests' jobs")
    sj, cons, mj, rr = sim["sub"], sim["cons"], sim["mask"], sim["sub_refine"]
    cs = Class3DSettings(n_classes=1, n_iter=2, res_a=10.0, init="consensus", mask=str(mj.id), subtract=False,
                         sharpen=False)
    # the consensus refinement's poses (and map) for the re-centred images
    assert recentred_frame(prj, cons, APIX, 40) is None and recentred_frame(prj, cons, APIX, 40, particles=sj) is not None
    assert recentred_frame(prj, cons, APIX, 40, particles=sim["ex"]) is None        # the original images: as they are
    assert recentred_frame(prj, rr, APIX, 40, particles=sj) is None                 # region-frame poses: as they are
    rj = jobs.refine3d_job(prj, sj, cons, cons, jobs.Refine3DSettings(n_iter=2, res_start_a=12.0, drop_frac=0.0,
                                                                    mask=str(mj.id), sharpen=False), label="sub_at_cons")
    jobs.run_refine3d(prj, rj, log=lambda *a: None)
    cj = class3d_job(prj, sj, cons, cons, cs, label="sub_class_at_cons")
    run_class3d(prj, cj, log=lambda *a: None)
    c_ref, c_cls = _b_corr(prj.job(rj.id), "map_nomask.mrc"), _b_corr(prj.job(cj.id), "class01_map_nomask.mrc")
    # a LocalRefine from the region-frame refinement: its poses are in that frame, and stay
    lj = local_refine_job(prj, sj, rr, mj, None, LocalRefineSettings(n_iter=2, drop_frac=0.0, max_angle_deg=30.0,
                                                                     prior_angle_deg=10.0, sharpen=False),
                          label="local_from_region")
    run_local_refine(prj, lj, log=lambda *a: None)
    lj = prj.job(lj.id)
    assert prj.summary_of(lj)["frame"]["kind"] == "region" and recentred_frame(prj, lj, APIX, 40, particles=sj) is None
    cj2 = class3d_job(prj, sj, lj, lj, cs, label="class_at_local_from_region")
    run_class3d(prj, cj2, log=lambda *a: None)
    c_loc, c_cls2 = _b_corr(lj, "map_nomask.mrc"), _b_corr(prj.job(cj2.id), "class01_map_nomask.mrc")
    print(f"\n[test] re-centred images, map vs B to 12 A: at the consensus refinement's poses Refine3D {c_ref:.3f}, "
          f"Class3D {c_cls:.3f}; LocalRefine from the region refinement {c_loc:.3f}, Class3D at its poses {c_cls2:.3f}")
    assert min(c_ref, c_cls, c_loc, c_cls2) > 0.8, (c_ref, c_cls, c_loc, c_cls2)
    for poses in (sj, cons):        # (HeteroRefine keeps no poses: every particle searches every map in the region)
        jobs.hetero_refine_job(prj, sj, poses, jobs.HeteroRefineSettings(references=(str(cons.id), "decoy"), n_iter=2))
    assert jobs.region_frame_refusal(prj, rr, sj) is None and jobs.region_frame_refusal(prj, cons, sim["ex"]) is None


def test_ctf_refine_of_recentred_images_projects_the_region(sim):
    """CtfRefine on a LocalRefine of a re-centring Subtract's images (28 px box, the region 14 px off the consensus
    centre): the half maps are moved to the region's centre with the shifts (subtract.images_frame). Before, they were
    cut about the consensus centre - half the region outside the box - and the optics stage fitted a beam tilt of
    0.84 mrad and a Cs error of 4.2 mm with a 6.0 % gain to images simulated without aberrations (45 % of the
    per-particle defocus searches at their edge); with a Refine3D of the same images in the region's frame as the
    reference: 0.01 %."""
    from celeris.ctfrefine import CtfRefineSettings, ctf_refine_job, run_ctf_refine
    from celeris.subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, run_local_refine,
                                  run_subtract, subtract_job)
    prj = sim["prj"]
    sj = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(box=28), label="B_box28")
    run_subtract(prj, sj, log=lambda *a: None)
    lj = local_refine_job(prj, sj, sj, sim["mask"], None, LocalRefineSettings(n_iter=3, drop_frac=0.0, max_angle_deg=30.0,
                                                                              prior_angle_deg=10.0, sharpen=False),
                          label="local_box28")
    run_local_refine(prj, lj, log=lambda *a: None)
    s = run_ctf_refine(prj, ctf_refine_job(prj, lj, CtfRefineSettings()), log=lambda *a: None)
    print(f"\n[test] CtfRefine on a LocalRefine of re-centred images: optics fit gain {s['optics_fit_gain_pct']} %, "
          f"beam tilt {s['beam_tilt_mrad']} mrad, {100 * s['at_search_edge']:.0f} % of the defocus searches at the edge")
    assert s["optics_fit_gain_pct"] < 1.0 and s["at_search_edge"] < 0.3, s


def _region_jobs(sim):
    if "sub" not in sim or "sub_refine" not in sim:
        pytest.skip("needs the subtraction and the re-centred refinement tests' jobs")
    return sim["prj"], sim["sub"], sim["cons"], sim["mask"], sim["sub_refine"]


def test_modes_of_recentred_images_at_the_consensus_poses(sim):
    """Check that Modes3D uses the region frame for re-centred images with poses from Subtract, consensus refinement
    or region refinement. Compare the mean map in each case with domain B at the box centre."""
    from celeris.modes import Modes3DSettings, modes3d_job, run_modes3d
    prj, sj, cons, mj, rr = _region_jobs(sim)
    got = {}
    for name, poses in (("the Subtract's", sj), ("the consensus refinement's", cons), ("the region refinement's", rr)):
        j = modes3d_job(prj, sj, poses, None, Modes3DSettings(n_modes=2, filter_res_a=12.0, n_iter=6, half_check=False))
        summ = run_modes3d(prj, j, log=lambda *a: None)
        got[name] = (_b_corr(prj.job(j.id), "mean.mrc"), (summ.get("frame") or {}).get("kind"))
    print("\n[test] Modes3D of re-centred images, mean vs B at the box centre to 12 A / frame, at the poses of: "
          + "; ".join(f"{k} {v[0]:.3f} / {v[1]}" for k, v in got.items()))
    assert all(v[0] > 0.8 and v[1] == "region" for v in got.values()), got


def test_multibody_of_recentred_images_works_in_the_region_frame(sim):
    """MultiBody on a re-centring Subtract's images at consensus-frame poses (the Subtract's own, the consensus
    refinement's), two bodies = the two halves of the region's mask (made on the consensus map): the body masks are
    moved to the region's centre and the shifts with them (subtract.images_frame), the frame is recorded. Before, the
    masks were cut about the consensus centre - 14 px from the region in a 40 px box - and the whole-particle map of
    the job read 0.12 against B at the box centre (0.99 at a region-frame refinement's poses)."""
    from celeris.maputil import read_mrc
    from celeris.multibody import MultiBodySettings, multibody_job, run_multibody
    from celeris.subtract import recentred_frame
    prj, sj, cons, mj, rr = _region_jobs(sim)
    halves = []
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    y_ = torch.meshgrid(r, r, r, indexing="ij")[1]
    for k, sgn in enumerate((1, -1)):
        m = prj.new_job("MaskCreate", dict(map=cons.id), [cons], f"B_half{k}")
        ab._save_mrc(m.out("mask.mrc"), sim["mask_vol"] * torch.clamp(0.5 + sgn * y_ / 4.0, 0, 1), APIX)
        prj.set_status(m, "finished", {})
        halves.append(m.id)
    c_want = [round(float(x), 3) for x in recentred_frame(prj, sj, APIX, 40).c_xyz]
    got = {}
    for name, poses in (("the Subtract's", sj), ("the consensus refinement's", cons), ("the region refinement's", rr)):
        j = multibody_job(prj, sj, poses, MultiBodySettings(body_masks=tuple(halves), n_iter=1, motion_check=False,
                                                            accept="always"))
        summ = run_multibody(prj, j, log=lambda *a: None)
        j = prj.job(j.id)
        mk = np.asarray(read_mrc(j.find("body01_mask.mrc"))[0], np.float64)
        g = np.arange(mk.shape[0]) - mk.shape[0] // 2
        com = [float((mk.sum(tuple(a for a in range(3) if a != ax)) * g).sum() / mk.sum()) for ax in range(3)]
        got[name] = (_b_corr(j, "consensus_map.mrc"), max(abs(x) for x in com), summ.get("frame"))
    print("\n[test] MultiBody of re-centred images, its whole map vs B at the box centre to 12 A / body 1's mask centre "
          "of mass (px from the box centre), at the poses of: " + "; ".join(f"{k} {v[0]:.3f} / {v[1]:.1f}" for k, v in got.items()))
    assert all(v[0] > 0.8 and v[1] < 6.0 for v in got.values()), got
    assert all(v[2] and v[2]["kind"] == "region" and v[2]["centre_a"] == c_want for v in got.values()), got


def test_best_micrographs_ladder_of_recentred_images(sim):
    """BestMicrographs' fixed-pose ladder (bestmics._measure, ParticleCurve's reconstruction) on a re-centring
    Subtract's images at its poses: the region's frame (subtract.images_frame). Before, the full set's mask - the one
    mask of every point - had its centre of mass 12 px from the box centre along x."""
    from celeris import bestmics as bm
    from celeris.jobspec import params_of
    from celeris.maputil import read_mrc
    prj, sj, cons, mj, rr = _region_jobs(sim)
    s = bm.BestMicrographsSettings(mask="auto", n_counts=2, random_draws=0)
    j = prj.new_job("BestMicrographs", dict(params_of(s), sym="C1", particles=sj.id, poses=sj.id), [sj], "ladder")
    r = bm._measure(prj, j, s, np.asarray(sim["mids"], np.int64), 0, log=lambda *a: None)
    mk = np.asarray(read_mrc(prj.job(j.id).find("mask.mrc"))[0], np.float64)
    g = np.arange(mk.shape[0]) - mk.shape[0] // 2
    com = [float((mk.sum(tuple(a for a in range(3) if a != ax)) * g).sum() / mk.sum()) for ax in range(3)]
    print(f"\n[test] BestMicrographs ladder of re-centred images: all particles {r['full_a']} A, mask centre of mass "
          f"(z, y, x px) {[round(x, 1) for x in com]}")
    assert max(abs(x) for x in com) < 3.0, com


def test_mapscore_of_recentred_images_scores_the_region(sim):
    """MapScore of a re-centring Subtract's images against the consensus map: the map's region - moved to its centre,
    inside the mask the Subtract kept, cut to the images' box (subtract.map_frame / region_map) - not the middle of the
    consensus map cut to that box. Before, 60 % of these particles fitted (every one of the original images does, and
    99.6 % of the re-centred ones against a map refined from them)."""
    from celeris import jobs
    prj, sj, cons, mj, rr = _region_jobs(sim)
    fit = {}
    for name, m in (("the consensus map", cons), ("the region refinement's map", rr)):
        j = jobs.new_job(prj, "MapScore", dict(particles=sj.id, map=m.id), dict(res_a=15.0, n_dirs=100))
        fit[name] = jobs.registry()["MapScore"].run(prj, j, log=lambda *a: None)["fit"]
    print("\n[test] MapScore of re-centred images, share that fits: " + "; ".join(f"{k} {v:.3f}" for k, v in fit.items()))
    assert min(fit.values()) > 0.9, fit


def test_class_averages_of_recentred_images_at_3d_poses(sim):
    """ClassAverages from 3D poses (view bins) of a re-centring Subtract's images at its consensus-frame poses: the
    shifts taken about the region's centre (subtract.images_frame), so each view's average holds the region at its
    centre. Before, the averages were centred on the consensus centre: the region (A c)_xy away - 31 % of the
    positive density within 8 px of the centre, centre of mass 8 px off (95 % and 0.9 px at region-frame poses)."""
    import mrcfile
    from celeris import jobs
    from celeris.classavg import run_classavg
    prj, sj, cons, mj, rr = _region_jobs(sim)
    got = {}
    for name, src_ in (("the Subtract's", sj), ("the region refinement's", rr)):
        j = jobs.new_job(prj, "ClassAverages", dict(particles=sj.id, class2d=src_.id), dict(view_deg=30.0, max_classes=20))
        run_classavg(prj, j, log=lambda *a: None)
        with mrcfile.open(prj.job(j.id).find("classes.mrcs"), permissive=True) as m:
            im = np.asarray(m.data, np.float64)
        g = np.arange(im.shape[-1]) - im.shape[-1] // 2
        rad = np.hypot(*np.meshgrid(g, g, indexing="ij"))
        p = np.clip(im - np.median(im, axis=(1, 2), keepdims=True), 0, None)
        got[name] = float((p * (rad <= 8)).sum() / p.sum())
    print("\n[test] ClassAverages of re-centred images from 3D poses, positive density within 8 px of the centre, at "
          "the poses of: " + "; ".join(f"{k} {v:.3f}" for k, v in got.items()))
    assert min(got.values()) > 0.8, got


def _overlay(path_a, path_b, weight_b=None):
    """Correlation of map a with map b where they overlap, each placed by its header origin and pixel size (as ChimeraX
    opens them): a sampled at b's voxel positions (linear), weighted by weight_b (b's grid) inside a's box."""
    import mrcfile
    from scipy.ndimage import map_coordinates

    def rd(p):
        with mrcfile.open(p, permissive=True) as m:
            return (np.asarray(m.data, np.float64), float(m.voxel_size.x),
                    np.array([m.header.origin.z, m.header.origin.y, m.header.origin.x], np.float64))
    a, apa, oa = rd(path_a)
    b, apb, ob = rd(path_b)
    g = np.stack(np.meshgrid(*[np.arange(n) for n in b.shape], indexing="ij")).reshape(3, -1).astype(np.float64)
    pa = ((g * apb + ob[:, None]) - oa[:, None]) / apa                  # b's voxels in a's voxel coordinates (z, y, x)
    inside = np.all((pa >= 0) & (pa <= np.array(a.shape)[:, None] - 1), 0)
    va = map_coordinates(a, pa, order=1, mode="constant").reshape(b.shape)
    w = inside.reshape(b.shape) * (1.0 if weight_b is None else np.asarray(weight_b, np.float64))
    x, y = va - (va * w).sum() / w.sum(), b - (b * w).sum() / w.sum()
    return float((w * x * y).sum() / np.sqrt((w * x * x).sum() * (w * y * y).sum()))


def test_region_frame_maps_open_on_the_consensus(sim, tmp_path):
    """Refine3D / Class3D in a re-centring Subtract's frame write their maps with the header origin of the region on
    the consensus map (summary frame), so a viewer opening both at their origins sees B where the consensus has it; a
    mask made on such a map is moved back to the consensus frame where a consensus-frame job reads it (LocalRefine,
    Subtract: jobs.load_mask(frame=)); Modes3D at the region refinement's poses writes its maps in the same place.
    Before, the region maps had origin 0 (B drawn at the consensus box's corner) and the mask was read about the
    consensus centre, 42 A from B."""
    import mrcfile
    from celeris import frames, jobs
    from celeris.modes import run_modes3d
    prj = sim["prj"]
    if "sub_refine" not in sim:
        pytest.skip("needs the re-centred refinement test's jobs")
    rj, cj, cons = sim["sub_refine"], sim["sub_class"], sim["cons"]
    f = prj.summary_of(rj)["frame"]
    assert f["kind"] == "region" and abs(f["centre_a"][0] - C_B[0] * APIX) < APIX, f
    with mrcfile.open(rj.find("map_nomask.mrc"), permissive=True, header_only=True) as m:
        o = [float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z)]
        n, ap = int(m.header.nx), float(m.voxel_size.x)
    want = [(BOX // 2) * APIX + f["centre_a"][i] - (n // 2) * ap for i in range(3)]
    assert np.allclose(o, want, atol=1e-3), (o, want)
    wB = sim["mask_vol"].numpy()                                        # B's region on the consensus grid
    c_ref = _overlay(rj.find("map_nomask.mrc"), cons.find("map_nomask.mrc"), wB)
    c_cls = _overlay(cj.find("class01_map_nomask.mrc"), cons.find("map_nomask.mrc"), wB)
    p0 = str(tmp_path / "origin0.mrc")                                  # the same map at origin 0 (as before)
    with mrcfile.open(rj.find("map_nomask.mrc"), permissive=True) as m:
        mrcfile.write(p0, np.asarray(m.data), voxel_size=ap, overwrite=True)
    c_0 = _overlay(p0, cons.find("map_nomask.mrc"), wB)                  # (nan: its box does not reach B at all)
    c_0all = _overlay(p0, cons.find("map_nomask.mrc"))
    # a mask made on the region map (MaskCreate: a sphere about its box centre = B) read by a consensus-frame job
    mk = prj.new_job("MaskCreate", dict(map=rj.id), [rj], "on_region")
    r = np.arange(n) - n // 2
    z_, y_, x_ = np.meshgrid(r, r, r, indexing="ij")
    sph = np.clip((11.5 - np.sqrt(x_ ** 2 + y_ ** 2 + z_ ** 2)) / 2.5, 0, 1).astype(np.float32)
    prj.write_mrc(mk.out("mask.mrc"), 0.5 - 0.5 * np.cos(np.pi * sph), ap)
    prj.set_status(mk, "finished", {})
    assert frames.frame_of(prj, mk) == f and frames.after_run(prj, prj.job(mk.id)) >= 1
    m_c = jobs.load_mask(prj, mk.id, BOX, APIX, frame=None)            # LocalRefine / Subtract on the consensus
    m_old = jobs.load_mask(prj, mk.id, BOX, APIX)                       # as stored (before: every reader)
    dice = lambda u, v: float(2 * (u * v).sum() / (u.sum() + v.sum()))  # noqa: E731
    d_new, d_old = dice(m_c, wB), dice(m_old, wB)
    # Modes3D at the region refinement's poses: its maps in the same frame and place
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, filter_res_a=12.0, n_iter=3, sym="C1", particles=rj.id, poses=rj.id,
                                     mask=None), [rj], "region_modes")
    sm = run_modes3d(prj, mj, log=lambda *a: None)
    c_mod = _overlay(prj.job(mj.id).find("mean.mrc"), cons.find("map_nomask.mrc"), wB)
    print(f"\n[test] region maps on the consensus at B (cc in the overlap): Refine3D {c_ref:.3f}, Class3D {c_cls:.3f}, "
          f"Modes3D mean {c_mod:.3f}; the Refine3D map at origin 0 {c_0:.3f} (over all its overlap {c_0all:.3f}). Region-frame mask on the consensus vs B's "
          f"mask: dice {d_new:.3f} (as stored {d_old:.3f})")
    assert sm["frame"]["kind"] == "region" and sm["frame"]["centre_a"] == f["centre_a"], sm["frame"]
    assert c_ref > 0.8 and c_cls > 0.8 and c_mod > 0.8 and not c_0 > 0.5 and c_0all < 0.5, (c_ref, c_cls, c_mod, c_0,
                                                                                            c_0all)
    assert d_new > 0.9 and d_old < 0.2, (d_new, d_old)


def test_refine_writes_sharpened_map(sim):
    """Refine3D sharpen=True (default): the refinement sharpens its own half maps with its own mask (no separate job):
    sharpened map, post-processing figure and local resolution in the job, the numbers in its summary."""
    prj, cons = sim["prj"], sim["cons"]
    rj = prj.job(cons.id)
    summ = prj.summary_of(rj)
    assert summ["sharpened"]["resolution_a"] > 0 and "b_factor" in summ["sharpened"]
    assert rj.find("sharpened.mrc") and rj.find("postprocess.png")
    from celeris.sharpen import localres_measurable                # local resolution, unless the FSC never crosses
    with open(rj.find("sharpen_fsc.json"), encoding="utf-8") as f:     # (the job's summary keeps no curves)
        fc = [0.0 if v is None else v for v in json.load(f)["curves"]["corrected"]]
    if localres_measurable(fc):
        assert rj.find("localres.mrc")
    else:
        assert not rj.find("localres.mrc") and "local resolution skipped" in open(rj.log_path, encoding="utf-8").read()
    assert not [i for i in prj.jobs("Sharpen").id if prj.job(int(i)).params.get("refine") == cons.id]

def test_refine_saves_iterations(sim):
    """save_iterations=True: each iteration's FSC curve (data/..._iterations.json) and every particle's angle / shift
    change and fit per iteration (particle table columns); poses settle, so the last iteration moves particles less
    than the first. Off by default: no such columns."""
    import json
    prj, cons = sim["prj"], sim["cons"]
    rj = prj.job(cons.id)
    it = json.load(open(rj.find("iterations.json"), encoding="utf-8"))
    assert len(it["fsc"]) == 4 and len(it["fsc"][0]) == 1 and len(it["shell_res_a"]) == len(it["fsc"][0][0])
    t = prj.table(rj, "particles").read()
    for k in range(1, 5):
        assert {f"d_angle_it{k:02d}", f"d_shift_it{k:02d}", f"fit_it{k:02d}"} <= set(t), sorted(t)
    a1, a4 = (np.median(t[f"d_angle_it{k:02d}"].astype(np.float32)) for k in (1, 4))
    assert a4 < a1, (a1, a4)
    from celeris.jobs import Refine3DSettings
    assert not Refine3DSettings().save_iterations


def test_refine_marginalized(sim):
    """marginalize=5: each particle inserted at its 5 best local poses with posterior weights; the refinement runs and
    reaches the resolution of the same refinement at the best pose only (within two shells), logging the weights."""
    from celeris import jobs
    prj, cons = sim["prj"], sim["cons"]
    ex, st = cons.params["particles"], cons.params["reference"]
    lines = []
    mj = jobs.refine3d_job(prj, ex, st, st, jobs.Refine3DSettings(n_iter=4, res_start_a=12.0, drop_frac=0.0, marginalize=5),
                           label="marg")
    jobs.run_refine3d(prj, mj, log=lines.append)
    r0, r1 = prj.summary_of(cons)["resolution_a"], prj.summary_of(mj)["resolution_a"]
    assert r1 <= r0 * 1.15, (r0, r1)
    assert any("marginalisation: weight of the best" in str(x) for x in lines)


def test_refine_rescue(sim):
    """rescue_frac: the worst-fitting particles searched again over all orientations and +-rescue_shift_a; the
    refinement runs, logs how many took a new pose, and keeps the consensus resolution (within 15 %)."""
    from celeris import jobs
    prj, cons = sim["prj"], sim["cons"]
    ex, st = cons.params["particles"], cons.params["reference"]
    lines = []
    rj = jobs.refine3d_job(prj, ex, st, st, jobs.Refine3DSettings(n_iter=4, res_start_a=12.0, drop_frac=0.0, rescue_frac=0.2,
                                                                  rescue_iters=(2,), rescue_shift_a=9.0), label="rescue")
    jobs.run_refine3d(prj, rj, log=lines.append)
    r0, r1 = prj.summary_of(cons)["resolution_a"], prj.summary_of(rj)["resolution_a"]
    assert r1 <= r0 * 1.15, (r0, r1)
    assert any("rescue: the worst-fitting 20%" in str(x) for x in lines)


def test_refine_rescue_topk(sim):
    """rescue_topk: the rescue keeps several (orientation, shift) hypotheses and polishes them (coarse to fine); runs,
    logs, keeps the consensus resolution."""
    from celeris import jobs
    prj, cons = sim["prj"], sim["cons"]
    ex, st = cons.params["particles"], cons.params["reference"]
    lines = []
    rj = jobs.refine3d_job(prj, ex, st, st, jobs.Refine3DSettings(n_iter=4, res_start_a=12.0, drop_frac=0.0, rescue_frac=0.2,
                                                                  rescue_iters=(2,), rescue_shift_a=9.0, rescue_topk=8),
                           label="rescue_topk")
    jobs.run_refine3d(prj, rj, log=lines.append)
    r0, r1 = prj.summary_of(cons)["resolution_a"], prj.summary_of(rj)["resolution_a"]
    assert r1 <= r0 * 1.15, (r0, r1)
    assert any("best 8 polished" in str(x) for x in lines)


def test_refine_from_map_alone(sim):
    """Refine3D without a poses job: from the map alone, low-passed to 30 A, every particle searches all orientations
    and shifts, then the usual local refinement. The orientations must come out as those of a refinement started at
    the true poses (median error after the frame's common rotation; 5.0 vs 4.6 deg), the resolution as good (7.38 A
    both)."""
    from celeris import jobs
    prj, ex, cons = sim["prj"], sim["ex"], sim["cons"]
    truth = next(int(i) for i in prj.jobs("Refine3D").id if prj.job(int(i)).label == "truth_A")
    j = jobs.new_job(prj, "Refine3D", dict(particles=ex.id, reference=truth),
                              dict(n_iter=6, res_start_a=30.0, drop_frac=0.0))
    summ = jobs.run_refine3d(prj, j, log=print)
    t = prj.table(j, "particles").read()
    A = ab.euler_to_matrix(*(torch.as_tensor(t[k]) for k in ("rot", "tilt", "psi")))
    order = np.argsort(t["uid"])
    uid = sim["uid"]
    A_true = sim["A"][np.argsort(uid)]
    err = _rel_err(A[order], A_true)
    r_cons = prj.summary_of(prj.job(cons.id))["resolution_a"]
    tc = prj.table(prj.job(cons.id), "particles").read()
    Ac = ab.euler_to_matrix(*(torch.as_tensor(tc[k]) for k in ("rot", "tilt", "psi")))
    err_cons = _rel_err(Ac[np.argsort(tc["uid"])], A_true)      # B moves: ~4.6 deg from the true poses too
    assert err < err_cons + 1.0, (err, err_cons)
    assert summ["resolution_a"] <= r_cons * 1.1, (summ["resolution_a"], r_cons)


def test_refine_from_other_map_jobs(sim, tmp_path):
    """Refine3D from the consensus poses with its reference from other map jobs: a DensityModify job of the consensus
    half maps (its sharpened, modified map) and an ImportMap of the true map written at another pixel size (2.4 A/px,
    another box: resampled to the refinement's grid). Each starts at max(8 A, the reference's resolution) (the
    ImportMap knows none: 8 A), its map catalogued in the project, and must reach the consensus resolution."""
    from celeris import jobs, voltools
    prj, cons = sim["prj"], sim["cons"]
    r_cons = prj.summary_of(prj.job(cons.id))["resolution_a"]
    reg = jobs.registry()
    dm = jobs.new_job(prj, "DensityModify", {"maps": cons.id}, {})
    s_dm = reg["DensityModify"].run(prj, dm, log=lambda *a: None)
    truth = next(int(i) for i in prj.jobs("Refine3D").id if prj.job(int(i)).label == "truth_A")
    v, ap = voltools._read(prj.job(truth).find("map_nomask.mrc"))
    v2, ap2 = voltools.resample(v, ap, 2.4, dev="cpu")
    f = str(tmp_path / "truth_2.4A.mrc")
    ab._save_mrc(f, v2, ap2)
    im = jobs.new_job(prj, "ImportMap", {}, dict(path=f))
    s_im = reg["ImportMap"].run(prj, im, log=lambda *a: None)
    assert s_im["apix"] == pytest.approx(2.4, rel=1e-3) and s_im["box"] != BOX
    for ref, start in ((dm, max(8.0, s_dm["resolution_a"])), (im, 8.0)):
        lines = []
        j = jobs.new_job(prj, "Refine3D", {"particles": cons.id, "reference": ref.id}, dict(n_iter=3, drop_frac=0.0))
        summ = jobs.run_refine3d(prj, j, log=lines.append)
        assert summ["res_start_a"] == pytest.approx(start, abs=0.05), (ref.type, summ["res_start_a"], start)
        assert any(f"reference {ref.name}" in str(x) for x in lines), ref.type
        assert summ["resolution_a"] <= r_cons * 1.15, (ref.type, summ["resolution_a"], r_cons)
    kinds = {(r.job_id, r.kind) for r in prj.maps().itertuples()}
    assert (dm.id, "map") in kinds and (im.id, "imported") in kinds and (cons.id, "half1") in kinds


# ------------------------------------------------------------------------------------------ remove inside / pad / revert
# A second simulation, without a refinement (CPU: CELERIS_DEVICE=cpu, ~1 min): a two-domain particle (domain K kept,
# domain R removed - a stand-in for a micelle or a Fab) at known poses, each image cut from a field 4x the box (the
# CTF's spread and the shift run past the box edge, as in a micrograph), a per-particle contrast, noise; the "refinement"
# is a Refine3D job holding the true poses, the true map as its half maps and its solvent mask.
B2, APIX2, N2, NOISE2, SIM_PAD = 64, 1.5, 480, 2.0, 4
C_K, C_R = np.array([-7.0, 1.0, 0.0]), np.array([11.0, -1.0, 2.0])       # domain centres (voxels from the box centre)
_r2 = np.random.default_rng(11)
BLOBS_K = [tuple(C_K + _r2.uniform(-6.0, 6.0, 3)) + (_r2.uniform(1.0, 1.6), _r2.uniform(0.6, 1.2)) for _ in range(24)]
BLOBS_R = [tuple(C_R + _r2.uniform(-4.0, 4.0, 3)) + (_r2.uniform(1.0, 1.5), _r2.uniform(0.6, 1.2)) for _ in range(12)]
DEFOCUS2 = (12000.0, 17000.0, 22000.0, 27000.0)
RES2 = 3.6                                     # the "refinement's" resolution (A)


def _soft_sphere(b, c, r, edge):
    g = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    d = torch.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
    m = torch.clamp((r + edge - d) / max(edge, 1e-6), 0, 1)
    return 0.5 - 0.5 * torch.cos(np.pi * m) if edge > 0 else (d <= r).float()


def _cut_from_field(V, A, t, ctf_p, optics, dev, pad=SIM_PAD):
    """Images (n, B2, B2): the projection placed in a field pad x the box, CTF and shift applied there, cut to the
    box (the test's own model of an image cut from a micrograph)."""
    b, bp = B2, pad * B2
    fy, fx = freqs(bp, dev)
    c = ctf_2d(ctf_p.to(dev), optics, fy, fx, bp * APIX2)
    e = torch.exp(-1j * TWO_PI / (bp * APIX2) * (fx[None, None, :] * t[:, 0, None, None].to(dev)
                                                  + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    p = torch.fft.irfft2(V.project(A.to(dev)), s=(b, b), norm="forward")
    o = bp // 2 - b // 2
    q = torch.zeros((len(p), bp, bp), device=dev)
    q[:, o:o + b, o:o + b] = p
    q = torch.fft.irfft2(torch.fft.rfft2(q, norm="forward") * c * e, s=(bp, bp), norm="forward")
    return q[:, o:o + b, o:o + b].cpu()


@pytest.fixture(scope="module")
def two_dom(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("subtract2")
    g = torch.Generator().manual_seed(7)
    VK, VR = ab.Volume(B2, dev), ab.Volume(B2, dev)
    vk, vr = _volume(BLOBS_K, B2), _volume(BLOBS_R, B2)
    VK.set_real(vk.to(dev))
    VR.set_real(vr.to(dev))
    rot, psi = torch.rand(N2, generator=g) * 360 - 180, torch.rand(N2, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N2, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N2, 2, generator=g) - 0.5) * 8.0
    mic = torch.arange(N2) % len(DEFOCUS2)
    ctf_p = torch.zeros(N2, 6)
    ctf_p[:, 0] = torch.tensor(DEFOCUS2)[mic] + 250.0
    ctf_p[:, 1] = torch.tensor(DEFOCUS2)[mic] - 250.0
    ctf_p[:, 2] = 30.0
    ctf_p[:, 4], ctf_p[:, 5] = 60.0, 1.0                        # signal envelope (unknown to the job)
    optics = Optics(300.0, 2.7, 0.1)
    k_img, r_img = _cut_from_field(VK, A, t, ctf_p, optics, dev), _cut_from_field(VR, A, t, ctf_p, optics, dev)
    sc = float((k_img + r_img).std())
    contrast = 0.8 + 0.4 * torch.rand(N2, generator=g)          # per-particle contrast (ice, ...)
    k_img, r_img = k_img / sc * contrast[:, None, None], r_img / sc * contrast[:, None, None]
    noise = NOISE2 * torch.randn(k_img.shape, generator=g)
    x = (k_img + r_img + noise).numpy()
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")
    movies = []
    for i in range(len(DEFOCUS2)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(100 + i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX2 / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX2, (4096, 4096),
                           pp.CTFFit(DEFOCUS2[i] + 250.0, DEFOCUS2[i] - 250.0, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B2, out_apix=APIX2, box_a_used=B2 * APIX2,
                                     particle_a=70.0, dark=True), [mc], "sim2")
    uid = np.zeros(N2, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([400.0 + 150.0 * (k % 20), 400.0 + 150.0 * (k // 20)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX2, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N2, box=B2))
    half = (torch.randperm(N2, generator=g) % 2).numpy()
    # the "refinement": true poses, the true map as both half maps, a solvent mask about both domains
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(rj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N2, np.float32), used=np.ones(N2, bool),
                                          scale=contrast.numpy().astype(np.float32)),     # (Refine3D particle_scale)
                                     mic.numpy() + mids[0])
    v = vk + vr
    solvent = _soft_sphere(B2, (0.0, 0.0, 0.0), 24.0, 4.0)
    for f in ("map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc"):
        ab._save_mrc(rj.out(f), v, APIX2)
    ab._save_mrc(rj.out("map.mrc"), v * solvent, APIX2)
    ab._save_mrc(rj.out("mask.mrc"), solvent, APIX2)
    k_res = int(B2 * APIX2 / RES2)
    prj.set_status(rj, "finished", dict(resolution_a=RES2, resolution_solvent_mask_a=RES2, box=B2, apix=APIX2,
                                        fsc_box_a=B2 * APIX2,
                                        fsc_solvent=[1.0 if k <= k_res else 0.0 for k in range(B2 // 2 + 1)]))

    def mask_job(name, m):
        mj = prj.new_job("MaskCreate", dict(map=rj.id), [rj], name)
        ab._save_mrc(mj.out("mask.mrc"), m, APIX2)
        prj.set_status(mj, "finished", {})
        return mj
    masks = {e: mask_job(f"R_edge{e}", _soft_sphere(B2, C_R, 7.5 if e else 9.0, float(e))) for e in (0, 3)}
    masks["K"] = mask_job("K", _soft_sphere(B2, C_K, 10.0, 3.0))
    cut = {e: _soft_sphere(B2, C_R, 3.0 if e else 4.0, float(e)) for e in (0, 2)}      # through domain R's density
    masks.update({f"cut{e}": mask_job(f"R_cut{e}", m) for e, m in cut.items()})

    def image_of(vol):          # images of a part of the map, as the particles were made (contrast, scale)
        V_ = ab.Volume(B2, dev)
        V_.set_real(vol.to(dev))
        return (_cut_from_field(V_, A, t, ctf_p, optics, dev) / sc * contrast[:, None, None]).numpy()
    return dict(prj=prj, ex=ex, rj=rj, masks=masks, uid=uid, k=k_img.numpy(), r=r_img.numpy(), noise=noise.numpy(),
                A=A, t=t, half=half, contrast=contrast.numpy(), mids=mids,
                cut_images={e: image_of(v * solvent * m) for e, m in cut.items()})


def _images(prj, job):
    """A particle job's images (float32), its rows in table order (Project.particles)."""
    P = prj.particles(job)
    return P, particlestore.read_rows(P["stack"].to_numpy(), P["slice"].to_numpy(),
                                      P["sign"].to_numpy(np.float32) if "sign" in P else None, None,
                                      int(P["box"].iloc[0]), prj.abs)


def _band_energy(x, kmax):
    """Energy of images x (n, b, b) up to kmax (cycles / box), pooled."""
    b = x.shape[-1]
    fy, fx = freqs(b, "cpu")
    keep = (torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) <= kmax).float()
    w = torch.where(fx > 0, 2.0, 1.0)[None, :] * keep
    return float((torch.fft.rfft2(torch.as_tensor(x)).abs() ** 2 * w).sum())


def _removed(two_dom, mask, pad, recentre=False, label=""):
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    sj = subtract_job(prj, two_dom["ex"], two_dom["rj"], mask, SubtractSettings(mask_marks="remove", pad=pad,
                                                                                    recentre=recentre), label=label)
    summ = run_subtract(prj, sj, log=lambda *a: None)
    P, y = _images(prj, sj)
    o = np.argsort(two_dom["uid"])
    i = o[np.searchsorted(two_dom["uid"][o], P["uid"].to_numpy())]
    kmax = B2 * APIX2 / RES2
    res = y - two_dom["noise"][i] - two_dom["k"][i]                   # what is left of the removed domain
    out = dict(left=_band_energy(res, kmax) / _band_energy(two_dom["r"][i], kmax),
               vs_noise=_band_energy(res, kmax) / _band_energy(two_dom["noise"][i], kmax),
               kept_cc=_band_corr(y - two_dom["noise"][i] - res, two_dom["k"][i], kmax),
               kept_after=_band_corr(y - two_dom["noise"][i], two_dom["k"][i], kmax),
               kept_before=_band_corr(two_dom["k"][i] + two_dom["r"][i], two_dom["k"][i], kmax))
    return sj, summ, out


def test_remove_inside_mask(two_dom):
    """mask_marks remove: the map INSIDE the mask (domain R) is subtracted, domain K kept. Residual of R in the band to
    the map's resolution against R's own energy and the noise's; K unchanged; the region kept is K's side."""
    sj, summ, m = _removed(two_dom, two_dom["masks"][3], 2.0, label="remove_pad2")
    print(f"\n[test] remove inside: R left {m['left']:.4f} of its energy (residual / noise {m['vs_noise']:.4f}); "
          f"image vs K {m['kept_before']:.3f} before, {m['kept_after']:.3f} after (noise removed); scale median "
          f"{summ['scale_median']}, mask edge {summ['mask_edge_a']} A, {summ['seconds']} s")
    assert summ["mask_marks"] == "remove" and summ["subtracted"] and not summ["warnings"], summ
    assert m["left"] < 0.02 and m["vs_noise"] < 0.01, m
    assert m["kept_after"] > 0.995 and m["kept_after"] > m["kept_before"] + 0.05, m
    assert summ["mask_centre_a"][0] < 0, summ["mask_centre_a"]       # the region kept: K's side (x < 0)
    two_dom["remove_pad2"] = m


def test_model_box_past_the_edge(two_dom):
    """The image model made in a box 2x the particles' (pad 2) against the particles' own box (pad 1): images cut from
    a larger field (CTF spread and shift past the edge) leave less of the removed domain."""
    _, s1, m1 = _removed(two_dom, two_dom["masks"][3], 1.0, label="remove_pad1")
    m2 = two_dom.get("remove_pad2") or _removed(two_dom, two_dom["masks"][3], 2.0, label="remove_pad2b")[2]
    print(f"\n[test] removed domain left (energy share): pad 1 {m1['left']:.4f}, pad 2 {m2['left']:.4f}; K cc after "
          f"{m1['kept_after']:.4f} / {m2['kept_after']:.4f}; {s1['seconds']} s at pad 1")
    assert m2["left"] < 0.5 * m1["left"], (m1, m2)


def test_mask_edge(two_dom):
    """A remove mask that cuts through density, hard-edged (0 A) or soft (a 3 A raised cosine): what is left of the
    masked part's image (the target: the image of the map times the mask), in the band to the map's resolution and to
    Nyquist (where the map's sharp edge is not subtracted); the edge is reported (mask_edge_a). Measured (this
    simulation, the map at 3.6 A): hard 0.0017 / 0.0021, soft 0.0015 / 0.0018; with res_a 6 A 0.0020 / 0.0074 against
    0.0018 / 0.0059 - a soft edge leaves less, the difference is small."""
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    o = np.argsort(two_dom["uid"])
    out = {}
    for e in (0, 2):
        sj = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"][f"cut{e}"],
                          SubtractSettings(mask_marks="remove", recentre=False), label=f"cut{e}")
        summ = run_subtract(prj, sj, log=lambda *a: None)
        P, y = _images(prj, sj)
        i = o[np.searchsorted(two_dom["uid"][o], P["uid"].to_numpy())]
        target = two_dom["cut_images"][e][i]
        res = y - two_dom["noise"][i] - (two_dom["k"][i] + two_dom["r"][i] - target)
        out[e] = dict(edge=summ["mask_edge_a"], warnings=summ["warnings"],
                      band=_band_energy(res, B2 * APIX2 / RES2) / _band_energy(target, B2 * APIX2 / RES2),
                      all=_band_energy(res, B2) / _band_energy(target, B2))
    print(f"\n[test] mask cutting through density: left of the masked part, to {RES2} A / to Nyquist: hard edge "
          f"({out[0]['edge']} A) {out[0]['band']:.4f} / {out[0]['all']:.4f}, soft ({out[2]['edge']} A) "
          f"{out[2]['band']:.4f} / {out[2]['all']:.4f}")
    assert out[0]["edge"] < 1.0 < out[2]["edge"] and not out[0]["warnings"] and not out[2]["warnings"]
    assert out[2]["all"] <= out[0]["all"] and max(out[0]["band"], out[2]["band"]) < 0.01, out


def test_revert_gives_back_the_originals(two_dom):
    """revert of a re-centring, re-boxing subtraction: the original images bit for bit, poses and halves of the
    subtraction carried back to the original boxes (= the poses it used), no image written; a downstream job reads
    them at those poses."""
    from celeris import jobs
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    sj = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"]["K"], SubtractSettings(box=40),
                      label="keepK")
    run_subtract(prj, sj, log=lambda *a: None)
    assert prj.particles(sj)["box"].iloc[0] == 40
    rv = jobs.new_job(prj, "Subtract", {"particles": sj.id}, {"revert": True})
    from celeris.scheduler import cpu_only, light
    assert light(rv) and cpu_only(rv) and not light(sj)                   # a table's work: on the CPU, no GPU slot
    summ = run_subtract(prj, rv, log=lambda *a: None)
    assert summ["reverted"] and summ["particles"] == N2 and summ["box"] == B2, summ
    assert not any(f.endswith((".mrcs", ".npy", ".i8z")) for f in _files(prj, rv))       # no image written
    P0, x0 = _images(prj, two_dom["ex"])
    P1, x1 = _images(prj, rv)
    o0 = np.argsort(P0["uid"].to_numpy())
    i0 = o0[np.searchsorted(P0["uid"].to_numpy()[o0], P1["uid"].to_numpy())]
    assert np.array_equal(x1, x0[i0])                                         # bit for bit
    assert np.allclose(P1[["x_a", "y_a"]].to_numpy(), P0[["x_a", "y_a"]].to_numpy()[i0])
    t = prj.table(rv, "particles").read()
    o = np.argsort(two_dom["uid"])
    i = o[np.searchsorted(two_dom["uid"][o], t["uid"])]
    A1 = ab.euler_to_matrix(torch.tensor(t["rot"]), torch.tensor(t["tilt"]), torch.tensor(t["psi"]))
    dA = float((A1 - two_dom["A"][i]).abs().max())
    dt = float(np.abs(np.stack([t["shift_x_a"], t["shift_y_a"]], 1) - two_dom["t"][i].numpy()).max())
    print(f"\n[test] revert: images identical, pose matrices within {dA:.2e}, shifts within {dt:.4f} A")
    assert dA < 1e-4 and dt < 0.01 and np.array_equal(t["half"].astype(int), two_dom["half"][i])
    assert np.allclose(t["scale"], two_dom["contrast"][i], atol=1e-6)        # the poses' per-particle columns too
    # downstream: the loader of every 3D job takes the revert as particles and poses (its map: the subtraction's)
    assert jobs.map_job(prj, rv).id == two_dom["rj"].id
    src, poses, t_start, half, n_dup, _ = jobs._posed_particles(prj, rv, rv, rv)
    assert src.N == N2 and n_dup == 0
    assert np.allclose(t_start, np.stack([poses["shift_x_a"], poses["shift_y_a"]], 1), atol=1e-3)
    two_dom["keepK"] = sj
    # the round trip: a reconstruction of the reverted particles at their carried poses is the one of the originals
    # at the poses the subtraction used
    from celeris.maputil import read_mrc
    from celeris.reconstruct import run_reconstruct
    maps = {}
    for name, ins in (("orig", {"particles": two_dom["ex"].id, "poses": two_dom["rj"].id}), ("rv", {"particles": rv.id})):
        j = jobs.new_job(prj, "Reconstruct", ins, dict(sharpen=False), label=f"rec_{name}")
        s_ = run_reconstruct(prj, j, log=lambda *a: None)
        maps[name] = (read_mrc(j.find("half1_unfil.mrc"))[0], s_["resolution_a"])
    d = float(np.abs(maps["rv"][0] - maps["orig"][0]).max() / np.abs(maps["orig"][0]).max())
    print(f"[test] revert round trip: Reconstruct {maps['rv'][1]} A vs {maps['orig'][1]} A, half map max difference "
          f"{d:.2e} of its peak")
    assert maps["rv"][1] == maps["orig"][1] and d < 1e-3


def _keep_k(two_dom):
    """The re-centring, re-boxing subtraction keeping domain K (made once per module; any test can run alone)."""
    if "keepK" not in two_dom:
        from celeris.subtract import SubtractSettings, run_subtract, subtract_job
        sj = subtract_job(two_dom["prj"], two_dom["ex"], two_dom["rj"], two_dom["masks"]["K"], SubtractSettings(box=40),
                          label="keepK")
        run_subtract(two_dom["prj"], sj, log=lambda *a: None)
        two_dom["keepK"] = sj
    return two_dom["keepK"]


def _files(prj, job):
    import os
    out = []
    for d in (job.path, prj.abs(f"data/{job.id:03d}")):
        for r, _, fs in os.walk(d):
            out += [os.path.join(r, f) for f in fs]
    return out


def test_recentred_map_matches_the_masks_fractional_frame_shift(tmp_path):
    from celeris.project import Project
    from celeris.subtract import RecentredFrame

    project = Project(str(tmp_path / "project"))
    source = project.new_job("MaskCreate", {})
    source_frame = {"kind": "region", "centre_a": [0.5, 0.0, 0.0]}
    impulse = np.zeros((16,) * 3, np.float32)
    impulse[8, 8, 8] = 1.0
    project.write_mrc(source.out("mask.mrc"), impulse, 1.0)
    project.set_status(source, "finished", {"frame": source_frame})

    target = RecentredFrame([3.0, 0.0, 0.0], 1.0, 16)
    mask = target.mask(project, source.id)
    vol = target.map(impulse, 1.0, frame=source_frame)
    assert float(mask[8, 8] @ torch.arange(16, dtype=mask.dtype)) == pytest.approx(5.5)
    assert float(vol[8, 8] @ torch.arange(16, dtype=vol.dtype)) == pytest.approx(5.5)
    assert torch.equal(vol, mask)


def test_revert_from_a_region_frame(two_dom):
    """Poses of a refinement of re-centred subtracted images (a region frame: the map moved by -c, shifts t + (A c)_xy,
    frames.region) are carried back to the consensus frame and the original boxes; a selection of the particles is
    reverted alone."""
    from celeris import jobs
    from celeris.frames import region
    from celeris.subtract import RecentredFrame, SubtractSettings, run_subtract
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    sm = prj.summary_of(sj)
    rf = RecentredFrame(sm["mask_centre_a"], APIX2, 40)
    tab = prj.table(sj, "particles").read()
    A = ab.euler_to_matrix(torch.tensor(tab["rot"]), torch.tensor(tab["tilt"]), torch.tensor(tab["psi"]))
    tr = rf.shifts(A, torch.as_tensor(np.stack([tab["shift_x_a"], tab["shift_y_a"]], 1)).float()).numpy()
    q = prj.new_job("Refine3D", dict(particles=sj.id, sym="C1"), [sj], "region_poses")
    prj.table(q, "particles").write(dict({k: v for k, v in tab.items() if k != "movie"}, shift_x_a=tr[:, 0],
                                         shift_y_a=tr[:, 1]), tab["movie"])
    rf.consensus_job = two_dom["rj"]
    prj.set_status(q, "finished", dict(frame=region(prj, rf, two_dom["rj"]), resolution_a=RES2))
    keep = np.sort(tab["uid"])[::3]
    sel = prj.select(q, keep, label="third")
    rv = jobs.new_job(prj, "Subtract", {"particles": sel.id}, {"revert": True})
    assert int(rv.params["poses"]) == q.id
    summ = run_subtract(prj, rv, log=lambda *a: None)
    t = prj.table(rv, "particles").read()
    assert summ["particles"] == len(keep) and np.array_equal(np.sort(t["uid"]), keep)
    o = np.argsort(two_dom["uid"])
    i = o[np.searchsorted(two_dom["uid"][o], t["uid"])]
    dt = float(np.abs(np.stack([t["shift_x_a"], t["shift_y_a"]], 1) - two_dom["t"][i].numpy()).max())
    print(f"\n[test] revert from a region frame (centre {summ['frame_centre_a']} A): shifts within {dt:.4f} A")
    assert summ["frame_centre_a"] is not None and dt < 0.01


def test_revert_symmetry_copies(two_dom):
    """A C2-expanded subtraction (one image per copy) reverted: copies "best" gives one pose per particle, the copy's
    operator undone (= the pose it was expanded from); copies "all" keeps every copy as a pose of the one original
    image (A S_k)."""
    from celeris import jobs
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    sx = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"]["K"],
                      SubtractSettings(sym_expand="C2", subtract=False, box=40), label="c2")
    run_subtract(prj, sx, log=lambda *a: None)
    o = np.argsort(two_dom["uid"])
    for mode in ("best", "all"):
        rv = jobs.new_job(prj, "Subtract", {"particles": sx.id}, {"revert": True, "copies": mode})
        summ = run_subtract(prj, rv, log=lambda *a: None)
        t = prj.table(rv, "particles").read()
        i = o[np.searchsorted(two_dom["uid"][o], t["uid"])]
        A1 = ab.euler_to_matrix(torch.tensor(t["rot"]), torch.tensor(t["tilt"]), torch.tensor(t["psi"]))
        dt = float(np.abs(np.stack([t["shift_x_a"], t["shift_y_a"]], 1) - two_dom["t"][i].numpy()).max())
        if mode == "best":
            assert summ["rows"] == N2 and "copy" not in t
            assert float((A1 - two_dom["A"][i]).abs().max()) < 1e-4 and dt < 0.01
        else:
            assert summ["rows"] == 2 * N2 and summ["copies"] == 2 and sorted(set(t["copy"].astype(int))) == [0, 1]
            S = ab.symmetry_ops("C2")[torch.as_tensor(t["copy"].astype(np.int64))]
            assert float((A1 - two_dom["A"][i] @ S).abs().max()) < 1e-4 and dt < 0.01
            src, poses, t_start, half, n_dup, _ = jobs._posed_particles(prj, rv, rv, rv)
            assert src.N == 2 * N2 and n_dup == 0        # (copies of one particle are kept together)


def test_revert_refusals(two_dom):
    from celeris import jobs
    prj = two_dom["prj"]
    with pytest.raises(ValueError, match="never subtracted"):
        jobs.new_job(prj, "Subtract", {"particles": two_dom["rj"].id}, {"revert": True})
    with pytest.raises(ValueError, match="mask input is required"):   # a subtraction needs its mask
        jobs.new_job(prj, "Subtract", {"particles": two_dom["rj"].id}, {})
    with pytest.raises(ValueError, match="revert"):                  # copies: a revert setting
        jobs.new_job(prj, "Subtract", {"particles": two_dom["rj"].id, "mask": two_dom["masks"]["K"].id},
                     {"copies": "all"})


def test_local_refine_on_removed_particles(two_dom):
    """LocalRefine of domain K on particles a Subtract removed domain R from (mask_marks remove): the in-memory
    subtraction of the rest outside K's focus mask runs (a Subtract's keep-mode images skip it) and leaves R out - it
    is gone from the images already. The map subtracted: R's share of its energy inside R's mask with and without
    the removed mask (_band_volumes removed_ref)."""
    from celeris.subtract import LocalRefineSettings, _band_volumes, local_refine_job, run_local_refine
    prj = two_dom["prj"]
    sj, _, _ = _removed(two_dom, two_dom["masks"][3], 2.0, label="remove_for_lr")
    msgs = []
    lj = local_refine_job(prj, sj, sj, two_dom["masks"]["K"], two_dom["rj"],
                          LocalRefineSettings(n_iter=2, drop_frac=0.0, sharpen=False), label="lr_on_removed")
    summ = run_local_refine(prj, lj, log=lambda *a: msgs.append(" ".join(map(str, a))))
    assert summ["subtracted"] is not None and any("without it" in m for m in msgs)
    assert summ["subtracted"]["removed_mask"] == two_dom["masks"][3].id      # (Modes3D at these poses: the same)
    dev = gpu.default()
    mR = _soft_sphere(B2, C_R, 7.5, 3.0).to(dev)
    share = {}
    for name, rem in (("without", None), ("with", two_dom["masks"][3].id)):
        vols, _, _ = _band_volumes(prj, two_dom["rj"], [0], two_dom["masks"]["K"].id, B2, APIX2, None, dev,
                                   log=lambda *a: None, removed_ref=rem)
        from celeris.jobs import map_to_box
        v = vols[0][0][1].vol.real()                    # half 1, the map subtracted (outside K's mask), band box
        v = map_to_box(v.cpu().numpy(), B2 * APIX2 / v.shape[0], B2, APIX2).to(dev)
        share[name] = float(((v * mR) ** 2).sum() / (v ** 2).sum())
    print(f"\n[test] LocalRefine on removed particles: R's share of the subtracted map {share['without']:.3f} without the "
          f"removed mask, {share['with']:.4f} with it; scale median {summ['subtracted']['scale_median']}")
    assert share["with"] < 0.05 and share["without"] > 0.9, share      # (measured 0.031 / 0.999: edge and low-pass leakage)


def test_revert_symexpand_refinement_c3(two_dom):
    """Revert of a refinement of SymExpand copies on (unexpanded) subtracted particles: the group comes from the
    poses' history (a C3 SymExpand), and copies "best" turns back the best-fitting copy - most of them copy 1 or 2,
    whose C3 operators are not their own inverse - to the pose the copies were expanded from."""
    from celeris import jobs
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    from celeris.symexpand import SymExpandSettings, run_symexpand, symexpand_job
    prj = two_dom["prj"]
    sj = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"]["K"], SubtractSettings(recentre=False),
                      label="k_norc")
    run_subtract(prj, sj, log=lambda *a: None)
    sx = symexpand_job(prj, two_dom["rj"], two_dom["ex"], SymExpandSettings(sym="C3"))
    run_symexpand(prj, sx, log=lambda *a: None)
    t = prj.table(sx, "particles").read()
    fit = np.random.default_rng(4).random(len(t["uid"])).astype(np.float32)      # the best copy: random, mostly 1 / 2
    q = prj.new_job("LocalRefine", dict(particles=sj.id, poses=sx.id, mask=two_dom["masks"]["K"].id, sym="C1"),
                    [sj, sx], "copies_c3")
    prj.table(q, "particles").write(dict({k: v for k, v in t.items() if k not in ("movie", "fit")}, fit=fit),
                                    t["movie"])
    prj.set_status(q, "finished", dict(resolution_a=RES2))
    rv = jobs.new_job(prj, "Subtract", {"particles": q.id}, {"revert": True})
    summ = run_subtract(prj, rv, log=lambda *a: None)
    r = prj.table(rv, "particles").read()
    o = np.argsort(two_dom["uid"])
    i = o[np.searchsorted(two_dom["uid"][o], r["uid"])]
    best = {}
    for u, c, f in zip(t["uid"], t["copy"], fit):
        if u not in best or f > best[u][1]:
            best[u] = (int(c), f)
    share = float(np.mean([best[u][0] > 0 for u in r["uid"]]))
    A1 = ab.euler_to_matrix(torch.tensor(r["rot"]), torch.tensor(r["tilt"]), torch.tensor(r["psi"]))
    dA = float((A1 - two_dom["A"][i]).abs().max())
    print(f"\n[test] revert of C3 copies: {share * 100:.0f} % from copy 1 / 2, pose matrices within {dA:.1e}")
    assert summ["rows"] == N2 and share > 0.5 and dA < 1e-4, (summ, share, dA)
    rv2 = jobs.new_job(prj, "Subtract", {"particles": q.id}, {"revert": True, "copies": "all"})
    s2 = run_subtract(prj, rv2, log=lambda *a: None)
    assert s2["rows"] == 3 * N2 and s2["copies"] == 3 and s2["sym_expand"] == "C3", s2


def test_revert_half_sets_of_another_split(two_dom):
    """Poses whose half sets are not those of the map they go with (a refinement that split the particles anew): the
    revert says so (halves_match_map), a refinement of it starts both halves from one map (half_maps_start), and a
    subtraction at its poses is refused - each particle's own half map would come from the other split."""
    from celeris import jobs
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    rv_ok = jobs.new_job(prj, "Subtract", {"particles": sj.id}, {"revert": True})
    assert run_subtract(prj, rv_ok, log=lambda *a: None)["halves_match_map"]
    tab = prj.table(sj, "particles").read()
    q = prj.new_job("Refine3D", dict(particles=sj.id, sym="C1"), [sj], "new_split")
    prj.table(q, "particles").write(dict({k: v for k, v in tab.items() if k != "movie"},
                                         half=(1 - tab["half"]).astype(np.uint8)), tab["movie"])
    prj.set_status(q, "finished", dict(resolution_a=RES2))
    rv = jobs.new_job(prj, "Subtract", {"particles": q.id}, {"revert": True})
    assert not run_subtract(prj, rv, log=lambda *a: None)["halves_match_map"]
    t = prj.table(rv, "particles").read()
    assert jobs.half_maps_start(prj, two_dom["rj"], rv, t["half"], load=False) is None
    assert jobs.half_maps_start(prj, two_dom["rj"], rv_ok, prj.table(rv_ok, "particles").read()["half"],
                                load=False) is not None
    with pytest.raises(ValueError, match="half sets"):
        subtract_job(prj, rv, rv, two_dom["masks"]["K"], SubtractSettings())


def test_revert_reads_and_schedules_as_the_original(two_dom):
    """A revert in the middle of a particle chain: a CtfRefine (on the fly) of its particles still applies the optics
    of the images behind it (an imported set's, here); the queue never asks a GPU for a revert; a refinement of
    reverted particles is not a focused one; revert is not switched on or off on a made job."""
    from celeris import jobs, scheduler
    from celeris.jobinputs import _reg, _special
    from celeris.polish import pending_optics
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    rv = jobs.new_job(prj, "Subtract", {"particles": sj.id}, {"revert": True})
    fit = dict(mag=[[1.0, 0.0], [0.0, 1.0]], odd=[[0.0] * 6], even=[0.0] * 8, s_max=0.3)
    cj = prj.new_job("CtfRefine", dict(particles=rv.id), [rv], "otf")
    prj.set_status(cj, "finished", dict(optics=dict(fit, corrected=True, images="on_the_fly")))
    ex = two_dom["ex"]
    prj.update_params(ex, relion_optics=dict(applied=True, fit=fit))
    try:
        pend = pending_optics(prj, prj.job(cj.id))
    finally:
        prj.update_params(ex, relion_optics={})
    assert [j.id for j, _ in pend] == [ex.id, cj.id], [(j.name, f) for j, f in pend]
    assert scheduler.can_ever_start(rv, {}) and scheduler.claim_job(prj, rv, []) is None
    r3 = prj.new_job("Refine3D", dict(particles=rv.id, poses=rv.id, sym="C1"), [rv], "on_originals")
    assert not _special(prj, r3, _reg())
    queued = jobs.new_job(prj, "Subtract", {"particles": two_dom["ex"].id, "poses": two_dom["rj"].id,
                                            "mask": two_dom["masks"]["K"].id}, {})
    prj.set_status(queued, "queued")
    with pytest.raises(ValueError, match="revert"):
        scheduler.change_settings(prj, queued, {"revert": True})


def test_subtract_reads_each_particles_own_half_map(two_dom):
    """Half maps that differ (half 2 lacks domain R): with mask_marks remove, particles of half 1 lose R, particles of
    half 2 keep it (their half map has none to subtract) - each particle is subtracted with its own half's map."""
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    rj2 = prj.new_job("Refine3D", dict(particles=two_dom["ex"].id, sym="C1"), [two_dom["ex"]], "two_halves")
    prj.table(rj2, "particles").write({k: v for k, v in prj.table(two_dom["rj"], "particles").read().items()
                                       if k != "movie"}, prj.table(two_dom["rj"], "particles").read()["movie"])
    from celeris.maputil import read_mrc
    for f in ("map_nomask.mrc", "half1_unfil.mrc", "map.mrc", "mask.mrc"):
        ab._save_mrc(rj2.out(f), torch.as_tensor(read_mrc(two_dom["rj"].find(f))[0]), APIX2)
    ab._save_mrc(rj2.out("half2_unfil.mrc"), _volume(BLOBS_K, B2), APIX2)
    prj.set_status(rj2, "finished", prj.summary_of(two_dom["rj"]))
    sj = subtract_job(prj, two_dom["ex"], rj2, two_dom["masks"][3], SubtractSettings(mask_marks="remove",
                                                                                     recentre=False), label="halves")
    run_subtract(prj, sj, log=lambda *a: None)
    P, y = _images(prj, sj)
    o = np.argsort(two_dom["uid"])
    i = o[np.searchsorted(two_dom["uid"][o], P["uid"].to_numpy())]
    h = prj.table(sj, "particles").read(["uid", "half"])
    hh = dict(zip(h["uid"], h["half"]))
    half = np.array([hh[u] for u in P["uid"].to_numpy()])
    kmax = B2 * APIX2 / RES2
    res = y - two_dom["noise"][i] - two_dom["k"][i]
    left = [_band_energy(res[half == k], kmax) / _band_energy(two_dom["r"][i][half == k], kmax) for k in (0, 1)]
    print(f"\n[test] removed domain left: half 1 {left[0]:.3f}, half 2 {left[1]:.3f}")
    assert left[0] < 0.05 and left[1] > 0.5, left


def _mismatched_revert(two_dom):
    """A revert whose poses (a refinement that split the particles anew) carry another half split than its map's."""
    from celeris import jobs
    from celeris.subtract import run_subtract
    if "rv_mis" not in two_dom:
        prj, sj = two_dom["prj"], _keep_k(two_dom)
        tab = prj.table(sj, "particles").read()
        q = prj.new_job("Refine3D", dict(particles=sj.id, sym="C1"), [sj], "other_split")
        prj.table(q, "particles").write(dict({k: v for k, v in tab.items() if k != "movie"},
                                             half=(1 - tab["half"]).astype(np.uint8)), tab["movie"])
        prj.set_status(q, "finished", dict(resolution_a=RES2))
        rv = jobs.new_job(prj, "Subtract", {"particles": q.id}, {"revert": True})
        assert not run_subtract(prj, rv, log=lambda *a: None)["halves_match_map"]
        two_dom["rv_mis"] = rv
    return two_dom["rv_mis"]


def test_no_subtraction_across_the_half_split(two_dom):
    """A revert of poses of another half split: LocalRefine's in-memory subtraction is refused when made and, for a
    job made while the revert was queued, when it runs; a Subtract made on it while it was queued is refused when it
    runs (each particle would meet a half map of the other half's particles)."""
    from celeris.subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, run_local_refine,
                                  run_subtract, subtract_job)
    prj = two_dom["prj"]
    rv = _mismatched_revert(two_dom)
    st = LocalRefineSettings(n_iter=1, drop_frac=0.0, sharpen=False)
    with pytest.raises(ValueError, match="half set"):
        local_refine_job(prj, rv, rv, two_dom["masks"]["K"], two_dom["rj"], st)
    prj.set_status(rv, "queued")                       # (made while the revert was queued: the refusals at run time)
    try:
        lj = local_refine_job(prj, rv, rv, two_dom["masks"]["K"], two_dom["rj"], st, label="lr_queued_rv")
        sj = subtract_job(prj, rv, rv, two_dom["masks"]["K"], SubtractSettings(), label="sub_queued_rv")
    finally:
        prj.set_status(rv, "finished", prj.summary_of(rv))
    with pytest.raises(ValueError, match="half set"):
        run_local_refine(prj, lj, log=lambda *a: None)
    with pytest.raises(ValueError, match="half sets"):
        run_subtract(prj, sj, log=lambda *a: None)
    # LocalRefine without the in-memory subtraction: allowed (nothing crosses)
    local_refine_job(prj, rv, rv, two_dom["masks"]["K"], two_dom["rj"], LocalRefineSettings(subtract=False))


def test_modes3d_repeats_the_subtraction_without_the_removed_part(two_dom):
    """Modes3D at a LocalRefine's poses of remove-mode particles subtracts as the LocalRefine did: without the removed
    part (its summary's subtracted.removed_mask)."""
    from celeris.modes import run_modes3d
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = two_dom["prj"]
    sj, _, _ = _removed(two_dom, two_dom["masks"][3], 2.0, label="remove_for_modes")
    lj = local_refine_job(prj, sj, sj, two_dom["masks"]["K"], two_dom["rj"],
                          LocalRefineSettings(n_iter=2, drop_frac=0.0, sharpen=False), label="lr_for_modes")
    run_local_refine(prj, lj, log=lambda *a: None)
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, filter_res_a=12.0, n_iter=2, sym="C1", particles=lj.id, poses=lj.id,
                                     mask=None), [lj], "modes_on_removed")
    sm = run_modes3d(prj, mj, log=lambda *a: None)["subtracted"]
    assert sm["removed_mask"] == two_dom["masks"][3].id, sm


def test_writers_rows_in_micrograph_order_and_errors(two_dom, monkeypatch):
    """Stacks written on several threads: the table's rows in micrograph order whichever writer ends first (a slow
    first micrograph), the same as an in-line run; a writer's error stops the job with that error, every thread
    drained (no hang)."""
    import time as time_
    from celeris import particlestore as ps_, project as project_
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = two_dom["prj"]
    st = SubtractSettings(mask_marks="remove", recentre=False, particle_format="int8-zstd")
    ref = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"][3], st, label="order_ref")
    run_subtract(prj, ref, log=lambda *a: None)
    real = ps_.write_stack
    calls = []

    def slow_first(path, *a, **k):
        calls.append(path)
        if len(calls) == 1:
            time_.sleep(1.5)                         # (the first micrograph's writer ends last)
        return real(path, *a, **k)
    monkeypatch.setattr(ps_, "write_stack", slow_first)
    sj = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"][3], st, label="order_slow")
    run_subtract(prj, sj, log=lambda *a: None)
    a, b = prj.table(ref, "particles").read(), prj.table(sj, "particles").read()
    assert len(np.unique(a["movie"])) >= 4
    assert np.array_equal(a["uid"], b["uid"]) and np.array_equal(a["movie"], b["movie"])
    assert np.array_equal(a["movie"], np.sort(a["movie"]))
    monkeypatch.setattr(ps_, "write_stack", real)
    orig = project_.Project.add_particles

    def fail_second(self, job, movie_id, *a, **k):
        if movie_id == two_dom["mids"][1]:
            raise OSError("disk full (test)")
        return orig(self, job, movie_id, *a, **k)
    monkeypatch.setattr(project_.Project, "add_particles", fail_second)
    bad = subtract_job(prj, two_dom["ex"], two_dom["rj"], two_dom["masks"][3], st, label="writer_error")
    t0 = time_.time()
    with pytest.raises(OSError, match="disk full"):
        run_subtract(prj, bad, log=lambda *a: None)
    assert time_.time() - t0 < 60


@pytest.mark.skipif(os.name == "nt", reason="device numbers of /sys/dev/block")
def test_rotational_disks(monkeypatch, tmp_path):
    """MRC writers: one on a rotating disk, a device without a block queue (major 0: ZFS, btrfs, NFS) counted as
    rotating, False where nothing can be told."""
    import os
    from celeris.subtract import _rotational
    # a folder not made yet (a new job's data folder): its nearest existing parent tells the disk
    assert _rotational(str(tmp_path / "missing" / "data" / "001")) == _rotational(str(tmp_path))

    class St:
        st_dev = os.makedev(0, 42)
    monkeypatch.setattr(os, "stat", lambda p: St())
    assert _rotational("/anything") is True


def test_half_split_owner_behind_a_sharpened_map(two_dom):
    """The half split checked against the refinement behind a map made from its half maps: LocalRefine with a Sharpen
    of the refinement as reference and subtract on is made and runs; poses refined on a revert (their own split, their
    own map) may start a LocalRefine that subtracts; poses of another split than the map's are refused."""
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine, split_refusal
    from celeris.maputil import read_mrc
    prj, rj = two_dom["prj"], two_dom["rj"]
    sh = prj.new_job("Sharpen", dict(refine=rj.id), [rj], "sharpened")
    ab._save_mrc(sh.out("sharpened.mrc"), torch.as_tensor(read_mrc(rj.find("map_nomask.mrc"))[0]), APIX2)
    prj.set_status(sh, "finished", dict(resolution_a=RES2))
    t = prj.table(rj, "particles").read(["uid", "half"])
    assert split_refusal(prj, sh, t["uid"], t["half"]) is None
    assert "other half set" in split_refusal(prj, sh, t["uid"], 1 - np.asarray(t["half"]))
    st = LocalRefineSettings(n_iter=1, drop_frac=0.0, sharpen=False)
    lj = local_refine_job(prj, two_dom["ex"], rj, two_dom["masks"]["K"], sh, st, label="lr_ref_sharpen")
    assert run_local_refine(prj, lj, log=lambda *a: None)["subtracted"] is not None
    # the recommended route after a revert of another split: refine on it (its split, its map), then focus
    rv = _mismatched_revert(two_dom)
    tab = prj.table(rv, "particles").read()
    q = prj.new_job("Refine3D", dict(particles=rv.id, poses=rv.id, sym="C1"), [rv], "on_revert")
    prj.table(q, "particles").write({k: v for k, v in tab.items() if k != "movie"}, tab["movie"])
    for f in ("map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "mask.mrc"):
        ab._save_mrc(q.out(f), torch.as_tensor(read_mrc(rj.find(f))[0]), APIX2)
    prj.set_status(q, "finished", prj.summary_of(rj))
    local_refine_job(prj, rv, q, two_dom["masks"]["K"], None, st, label="lr_on_revert_refined")
    with pytest.raises(ValueError, match="half set"):
        local_refine_job(prj, rv, rv, two_dom["masks"]["K"], rj, st, label="lr_on_revert_map")


def test_recentred_refine_places_its_mask_against_reference_map(two_dom, tmp_path, monkeypatch):
    """Refine3D on a re-centring Subtract's images at its poses with reference_map = an off-centre crop of the
    consensus map (origin at the crop) and a mask file on that crop's grid (same origin): the reference goes on the
    grid centre on centre and is then cut about the region, so the mask must too - placed against reference_map, not
    reloaded against the consensus job's map (which read the crop's origin as a move of the crop's centre). Runs the
    job to the refinement's call and compares the solvent mask it gets."""
    from celeris import jobs
    from celeris.subtract import _roll_crop, recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    v, ap = jobs.read_mrc(two_dom["rj"].find("map_nomask.mrc"))
    lo = np.array([6, 10, 4])                                   # z, y, x voxels: a 48^3 crop, off the box centre
    crop = tuple(slice(int(a), int(a) + 48) for a in lo)
    o = tuple(float(x) * ap for x in lo[::-1])                  # its origin (x, y, z A): the consensus map's is 0
    ref = tmp_path / "crop_ref.mrc"
    kp = tmp_path / "crop_mask.mrc"
    import mrcfile
    for path, a in ((ref, v[crop]), (kp, _soft_sphere(B2, C_K, 10.0, 3.0).numpy()[crop])):
        with mrcfile.new(str(path), overwrite=True) as f:
            f.set_data(np.ascontiguousarray(a, np.float32))
            f.voxel_size = ap
            f.header.origin.x, f.header.origin.y, f.header.origin.z = o
    got = {}

    class Stop(Exception):
        pass

    def capture(clf, idx, A, t, vols, *a, solvent_mask=None, box=None, **k):
        got["mask"], got["box"] = solvent_mask, box
        raise Stop
    monkeypatch.setattr(ab, "refine_particles", capture)
    rj = jobs.refine3d_job(prj, sj, sj, two_dom["rj"], jobs.Refine3DSettings(
        n_iter=2, res_start_a=12.0, drop_frac=0.0, mask=str(kp), reference_map=str(ref), sharpen=False),
        label="sub_refine_refmap")
    with pytest.raises(Stop):
        jobs.run_refine3d(prj, rj, log=lambda *a: None)
    sm, b = got["mask"], int(got["box"])
    assert torch.is_tensor(sm) and tuple(sm.shape) == (b,) * 3
    apix = 40 * APIX2 / b                                       # (the Subtract's 40 px box at APIX2)
    rf = recentred_frame(prj, sj, apix, b)
    assert rf is not None
    # the mask shares the crop's box and origin: centre on centre, as the crop itself goes, then cut about the region
    want = _roll_crop(torch.as_tensor(jobs.load_mask(prj, str(kp), rf.n_big, apix)), rf.c_vox, b)
    wrong = rf.mask(prj, str(kp))                               # against the consensus job's map
    assert float((want - wrong.to(want)).abs().max()) > 0.5     # (the two placements differ here)
    assert torch.allclose(sm.float().cpu(), want.float(), atol=1e-6)


def test_recentred_refine_takes_a_small_mask_off_the_consensus_box(two_dom, tmp_path, monkeypatch):
    """Refine3D on a re-centring Subtract's images (region K, 10.5 A along -x) with a small mask file whose origin puts
    it 35 A along -x from the consensus centre: inside the region's box, mostly outside a box of the same size about
    the consensus centre. The mask is placed once, about the region's centre (RecentredFrame.mask); an earlier load on
    the consensus-centred grid refused it before that placement ran."""
    import mrcfile
    from celeris import jobs
    from celeris.subtract import recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    kp = tmp_path / "small_mask.mrc"
    with mrcfile.new(str(kp), overwrite=True) as f:
        f.set_data(np.ascontiguousarray(_soft_sphere(16, (0.0, 0.0, 0.0), 2.0, 2.0).numpy(), np.float32))
        f.voxel_size = APIX2
        f.header.origin.x, f.header.origin.y, f.header.origin.z = (B2 // 2 * APIX2 - 35.0 - 8 * APIX2,
                                                                   B2 // 2 * APIX2 - 8 * APIX2,
                                                                   B2 // 2 * APIX2 - 8 * APIX2)
    got = {}

    class Stop(Exception):
        pass

    def capture(clf, idx, A, t, vols, *a, solvent_mask=None, box=None, **k):
        got["mask"], got["box"] = solvent_mask, box
        raise Stop
    monkeypatch.setattr(ab, "refine_particles", capture)
    rj = jobs.refine3d_job(prj, sj, sj, two_dom["rj"], jobs.Refine3DSettings(
        n_iter=2, res_start_a=12.0, drop_frac=0.0, mask=str(kp), sharpen=False), label="sub_refine_small_mask")
    with pytest.raises(Stop):
        jobs.run_refine3d(prj, rj, log=lambda *a: None)
    sm, b = got["mask"], int(got["box"])
    rf = recentred_frame(prj, sj, 40 * APIX2 / b, b)
    want = rf.mask(prj, str(kp))
    assert float(want.sum()) > 0 and torch.allclose(sm.float().cpu(), want.float().cpu(), atol=1e-6)
    i = (want > 0.5).nonzero().float().mean(0)                  # (z, y, x) voxels: 35 - 10.5 A along -x of the centre
    assert abs(float(i[2]) - (b // 2 - 24.5 / (40 * APIX2 / b))) < 1.0, i.tolist()


def test_local_refine_places_a_crop_mask_in_its_full_reference(two_dom, tmp_path, monkeypatch):
    """LocalRefine with a full reference that carries an origin (an imported map) and a MaskCreate mask made on an
    imported off-centre crop of it (MaskCreate keeps the crop's origin): the mask goes to the crop's place in the
    reference (by coordinates: both carry origins), not to the reference's centre."""
    from celeris import jobs
    from celeris.subtract import LocalRefineSettings, local_refine_job
    prj = two_dom["prj"]
    v, ap = jobs.read_mrc(two_dom["rj"].find("map_nomask.mrc"))
    o = np.array([-40.0, 12.0, 7.5])                              # the imported map's origin (x, y, z A)
    imp = prj.new_job("ImportMap", {}, [], "full_with_origin")
    prj.write_mrc(imp.out("map.mrc"), v, ap, origin_a=tuple(o))
    prj.set_status(imp, "finished", {"apix": ap, "box": B2})
    full_mask = _soft_sphere(B2, C_K, 10.0, 3.0).numpy()
    lo = np.array([8, 12, 4])                                     # z, y, x voxels: a 44^3 crop off the centre
    crop = tuple(slice(int(a), int(a) + 44) for a in lo)
    mj = prj.new_job("MaskCreate", {}, [], "on_crop")
    prj.write_mrc(mj.out("mask.mrc"), full_mask[crop], ap, origin_a=tuple(o + lo[::-1] * ap))
    prj.set_status(mj, "finished", {})
    got = {}
    real = jobs.load_mask

    class Stop(Exception):
        pass

    def spy(project, ref, b, apix, *a, **k):
        out = real(project, ref, b, apix, *a, **k)
        if str(ref) == str(mj.id):
            got.update(mask=out, b=b, apix=apix)
            raise Stop
        return out
    monkeypatch.setattr(jobs, "load_mask", spy)
    lj = local_refine_job(prj, two_dom["ex"], two_dom["rj"], mj, imp,
                          LocalRefineSettings(n_iter=2, drop_frac=0.0, sharpen=False), label="lr_crop_mask")
    with pytest.raises(Stop):
        from celeris.subtract import run_local_refine
        run_local_refine(prj, lj, log=lambda *a: None)
    want = jobs.mask_to_box(_crop_back(full_mask, crop), ap, got["b"], got["apix"])   # the crop back in its place
    assert np.allclose(got["mask"], want, atol=1e-5)
    assert not np.allclose(got["mask"], real(prj, str(mj.id), got["b"], got["apix"]), atol=0.1)   # (centre on centre)


def _crop_back(full, crop):
    out = np.zeros_like(full)
    out[crop] = full[crop]
    return out


def test_recentred_refine_places_its_mask_against_its_reference_job(two_dom, tmp_path, monkeypatch):
    """As the reference_map case, with the off-centre crop imported as a job and chosen as the reference: the start
    map follows that job's map (rf.map, centre on centre), so the mask made on the crop must be placed against it, not
    against the Subtract's consensus map."""
    from celeris import jobs
    from celeris.subtract import _roll_crop, recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    v, ap = jobs.read_mrc(two_dom["rj"].find("map_nomask.mrc"))
    lo = np.array([6, 10, 4])
    crop = tuple(slice(int(a), int(a) + 48) for a in lo)
    o = tuple(float(x) * ap for x in lo[::-1])
    imp = prj.new_job("ImportMap", {}, [], "crop_ref_job")
    prj.write_mrc(imp.out("map.mrc"), v[crop], ap, origin_a=o)
    prj.set_status(imp, "finished", {"apix": ap, "box": 48})
    kp = tmp_path / "crop_job_mask.mrc"
    prj.write_mrc(str(kp), _soft_sphere(B2, C_K, 10.0, 3.0).numpy()[crop], ap, origin_a=o)
    got = {}

    class Stop(Exception):
        pass

    def capture(clf, idx, A, t, vols, *a, solvent_mask=None, box=None, **k):
        got["mask"], got["box"] = solvent_mask, box
        raise Stop
    monkeypatch.setattr(ab, "refine_particles", capture)
    rj = jobs.refine3d_job(prj, sj, sj, prj.job(imp.id), jobs.Refine3DSettings(
        n_iter=2, res_start_a=12.0, drop_frac=0.0, mask=str(kp), sharpen=False), label="sub_refine_refjob")
    with pytest.raises(Stop):
        jobs.run_refine3d(prj, rj, log=lambda *a: None)
    sm, b = got["mask"], int(got["box"])
    apix = 40 * APIX2 / b
    rf = recentred_frame(prj, sj, apix, b)
    want = _roll_crop(torch.as_tensor(jobs.load_mask(prj, str(kp), rf.n_big, apix)), rf.c_vox, b)
    assert float(want.sum()) > 0 and torch.allclose(sm.float().cpu(), want.float(), atol=1e-6)


def test_recentred_refine_from_a_region_frame_reference(two_dom, tmp_path, monkeypatch):
    """Refine3D on a re-centring Subtract's images at its poses with a reference that is already in the region's frame
    (its map holds the region at the box centre, its summary records the frame, its header the stamped origin) and a
    mask made on that map: the start map goes on the grid as it is - not cut about the region's centre a second time -
    and the mask lands on it. Cut again, the start map's region sat 7 voxels (10.5 A) from the mask's."""
    from celeris import jobs
    from celeris.frames import origin_for
    from celeris.subtract import _roll_crop, recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    v, ap = jobs.read_mrc(two_dom["rj"].find("map_nomask.mrc"))
    rf0 = recentred_frame(prj, sj, ap, 40)
    rec = rf0.record(prj)
    region = _roll_crop(torch.as_tensor(v), rf0.c_vox, 40).numpy()
    o = origin_for(rec, 40, ap)
    imp = prj.new_job("ImportMap", {}, [], "region_ref_job")
    prj.write_mrc(imp.out("map.mrc"), region, ap, origin_a=o)
    prj.set_status(imp, "finished", {"apix": ap, "box": 40, "frame": rec})
    kp = tmp_path / "region_frame_mask.mrc"
    prj.write_mrc(str(kp), _roll_crop(_soft_sphere(B2, C_K, 10.0, 3.0), rf0.c_vox, 40).numpy(), ap, origin_a=o)
    got = {}

    class Stop(Exception):
        pass

    def capture(clf, idx, A, t, vols, *a, solvent_mask=None, box=None, **k):
        got["mask"], got["box"], got["vol"] = solvent_mask, box, vols[0]
        raise Stop
    monkeypatch.setattr(ab, "refine_particles", capture)
    rj = jobs.refine3d_job(prj, sj, sj, prj.job(imp.id), jobs.Refine3DSettings(
        n_iter=2, res_start_a=12.0, drop_frac=0.0, mask=str(kp), sharpen=False), label="sub_refine_region_ref")
    with pytest.raises(Stop):
        jobs.run_refine3d(prj, rj, log=lambda *a: None)
    sm, b, vol = got["mask"], int(got["box"]), got["vol"]
    vol = (vol[0] if isinstance(vol, (list, tuple)) else vol).float().cpu()
    apix = 40 * APIX2 / b
    rf = recentred_frame(prj, sj, apix, b)

    def cc(x, y):
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30))
    right = rf.map(torch.as_tensor(v), ap).float().cpu()           # the consensus map cut about the region: the region
    wrong = rf.map(torch.as_tensor(region), ap).float().cpu()     # the region map cut about the region's centre again
    assert cc(vol, right) > 0.95 and cc(vol, right) > cc(vol, wrong) + 0.2, (cc(vol, right), cc(vol, wrong))
    want = _roll_crop(_soft_sphere(B2, C_K, 10.0, 3.0), rf.c_vox, b) if b == 40 else None
    if want is not None:
        assert torch.allclose(sm.float().cpu(), want.float(), atol=1e-3)
    i = (sm.float().cpu() > 0.5).nonzero().float().mean(0)       # the mask on the start map's region (its centre)
    assert float((i - b // 2).abs().max()) < 1.5, i.tolist()


def _region_reference(two_dom, label, origin=None, extra=None):
    """An imported map in the keepK Subtract's region frame (the consensus map cut about the region, its summary
    recording the frame, its header the stamped origin or the one given) and the region frame's record."""
    from celeris import jobs
    from celeris.frames import origin_for
    from celeris.subtract import _roll_crop, recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    v, ap = jobs.read_mrc(two_dom["rj"].find("map_nomask.mrc"))
    rf0 = recentred_frame(prj, sj, ap, 40)
    rec = rf0.record(prj)
    imp = prj.new_job("ImportMap", {}, [], label)
    prj.write_mrc(imp.out("map.mrc"), _roll_crop(torch.as_tensor(v), rf0.c_vox, 40).numpy(), ap,
                  origin_a=origin_for(rec, 40, ap) if origin is None else origin)
    prj.set_status(imp, "finished", dict({"apix": ap, "box": 40, "frame": rec}, **(extra or {})))
    return prj.job(imp.id), rec


class _Stop(Exception):
    pass


def test_recentred_class3d_places_its_focus_mask_against_its_reference(two_dom, tmp_path, monkeypatch):
    """Class3D on a re-centring Subtract's images at its poses with an explicit reference in the region's frame whose
    stamp happens to be 0, and a focus mask exported on that reference's grid without an origin: the mask goes with the
    reference (the start and the subtracted consensus come from it), so it stays on the region at the box centre.
    Placed against the Subtract's consensus map instead, it was read in the consensus frame and cut about the region's
    centre: off the reference by the region's offset (7 voxels)."""
    from celeris import class3d as c3
    from celeris.subtract import recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    imp, _ = _region_reference(two_dom, "region_ref_zero_stamp", origin=(0.0, 0.0, 0.0))
    kp = tmp_path / "focus_on_region_ref.mrc"
    prj.write_mrc(str(kp), _soft_sphere(40, (0.0, 0.0, 0.0), 8.0, 2.0).numpy(), APIX2, origin_a=(0.0, 0.0, 0.0))
    got = {}

    def capture(clf, idx, A, t, K, res_a, *a, focus=None, final_box=None, **k):
        got["focus"], got["box"] = focus, final_box
        raise _Stop
    monkeypatch.setattr(c3, "classify", capture)
    cj = c3.class3d_job(prj, sj, sj, imp, c3.Class3DSettings(n_classes=2, n_iter=2, res_a=10.0, init="consensus",
                                                            mask=str(kp)), label="class_focus_region_ref")
    with pytest.raises(_Stop):
        c3.run_class3d(prj, cj, log=lambda *a: None)
    fm, b = got["focus"].float().cpu(), int(got["box"])
    rf = recentred_frame(prj, sj, 40 * APIX2 / b, b)
    assert torch.allclose(fm, rf.mask(prj, str(kp), like=imp.id).float().cpu(), atol=1e-6)
    i = (fm > 0.5).nonzero().float().mean(0)                      # on the region at the box centre
    assert float((i - b // 2).abs().max()) < 1.0, i.tolist()
    wrong = rf.mask(prj, str(kp)).float().cpu()                   # (against the consensus map: off by the region)
    j = (wrong > 0.5).nonzero().float().mean(0)
    assert float((j - b // 2).abs().max()) > 4.0, j.tolist()


def test_recentred_class3d_symmetry_copies_get_their_own_region_shift(two_dom, monkeypatch):
    """Class3D with sym_expand on a re-centring Subtract's images at its poses: copy k (pose A S_k) of the map moved by
    the region's centre c needs the shift t + (A S_k c)_xy, not the unexpanded t + (A c)_xy repeated for every copy
    (a C2 copy off the axis was then (A c - A S_k c)_xy away from its image)."""
    from celeris import class3d as c3
    from celeris.subtract import recentred_frame
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    got = {}

    def capture(clf, idx, A, t, K, res_a, *a, rows=None, final_box=None, **k):
        got.update(A=A, t=t, rows=rows, box=final_box)
        raise _Stop
    monkeypatch.setattr(c3, "classify", capture)
    cj = c3.class3d_job(prj, sj, sj, sj, c3.Class3DSettings(n_classes=2, n_iter=2, res_a=10.0, sym_expand="C2"),
                        label="class_c2_region")
    with pytest.raises(_Stop):
        c3.run_class3d(prj, cj, log=lambda *a: None)
    A, t, b = got["A"].float().cpu(), got["t"].float().cpu(), int(got["box"])
    rf = recentred_frame(prj, sj, 40 * APIX2 / b, b)
    base = t - (A @ rf.c_xyz.float())[:, :2]                       # the pose's own shift, the same for both copies
    assert len(A) % 2 == 0 and torch.allclose(base[0::2], base[1::2], atol=1e-3), (base[0::2] - base[1::2]).abs().max()
    assert float((t[0::2] - t[1::2]).abs().max()) > 1.0           # (the copies' shifts differ: c is off the C2 axis)


def test_recentred_refine_refuses_a_reference_turned_into_its_symmetry_frame(two_dom, monkeypatch):
    """A region-frame reference that its refinement turned into a symmetry frame (summary symmetry_frame: 90 deg) as
    the start of a Refine3D or Class3D at the Subtract's poses: the poses are not turned, so the map's axes and the
    poses disagree. Refused at the run's start, saying to use that refinement's own poses; before, the start ran
    turned against unturned poses."""
    from celeris import class3d as c3
    from celeris import jobs
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    turned = dict(symmetry_frame={"sym": "C2", "kept_frame": False, "rotation_deg": 90.0,
                                  "rotation": [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]})
    imp, _ = _region_reference(two_dom, "region_ref_turned", extra=turned)

    def capture(*a, **k):
        raise _Stop
    monkeypatch.setattr(ab, "refine_particles", capture)
    monkeypatch.setattr(c3, "classify", capture)
    rj = jobs.refine3d_job(prj, sj, sj, imp, jobs.Refine3DSettings(n_iter=2, res_start_a=12.0, drop_frac=0.0,
                                                                  sharpen=False), label="sub_refine_turned_ref")
    with pytest.raises(ValueError, match="symmetry frame"):
        jobs.run_refine3d(prj, rj, log=lambda *a: None)
    cj = c3.class3d_job(prj, sj, sj, imp, c3.Class3DSettings(n_classes=2, n_iter=2, res_a=10.0, init="consensus"),
                        label="class_turned_ref")
    with pytest.raises(ValueError, match="symmetry frame"):
        c3.run_class3d(prj, cj, log=lambda *a: None)


def test_refine_from_a_region_reference_alone_keeps_the_mask_in_its_frame(two_dom, tmp_path, monkeypatch):
    """Refine3D without poses from a reference in a region's frame, with a mask made on that reference (same stamped
    origin): the start is the reference as stored and the poses are found against it, so the maps are in its frame and
    the mask stays on it (and the job records that frame). Put into the consensus frame (frame None), the mask was
    moved by the region's centre (7 voxels) off the start map's region."""
    from celeris import jobs
    from celeris import jobs_refine3d as jr
    from celeris.frames import origin_for
    from celeris.subtract import _roll_crop
    prj = two_dom["prj"]
    sj = _keep_k(two_dom)
    imp, rec = _region_reference(two_dom, "region_ref_no_poses")
    kp = tmp_path / "mask_on_region_ref.mrc"
    prj.write_mrc(str(kp), _soft_sphere(40, (0.0, 0.0, 0.0), 8.0, 2.0).numpy(), APIX2,
                  origin_a=origin_for(rec, 40, APIX2))
    got = {}

    def no_search(clf, idx, t, vol, b, res0, s, log=print, sigma2=None, check_sign=True):
        n = len(idx)
        return torch.eye(3).expand(n, 3, 3).clone(), torch.zeros(n, 2), vol

    def capture(clf, idx, A, t, vols, *a, solvent_mask=None, box=None, **k):
        got["mask"], got["box"] = solvent_mask, box
        raise _Stop
    monkeypatch.setattr(jr, "_search_from_map", no_search)
    monkeypatch.setattr(ab, "refine_particles", capture)
    rj = jobs.refine3d_job(prj, sj, None, imp, jobs.Refine3DSettings(n_iter=2, res_start_a=12.0, drop_frac=0.0,
                                                                    mask=str(kp), sharpen=False),
                           label="refine_region_ref_alone")
    with pytest.raises(_Stop):
        jobs.run_refine3d(prj, rj, log=lambda *a: None)
    sm, b = got["mask"].float().cpu(), int(got["box"])
    i = (sm > 0.5).nonzero().float().mean(0)                      # on the start map's region: the box centre
    assert float((i - b // 2).abs().max()) < 1.0, i.tolist()


def test_subtract_refuses_poses_of_another_half_split(two_dom):
    """Subtract at the poses of a LocalRefine (subtract off) whose reference is another refinement of the same
    particles with another half split: the map subtracted is the reference's, the halves are the poses' - every
    particle would meet the half map that holds it. Refused as LocalRefine and Modes3D refuse it (the job ran, with no
    warning)."""
    from celeris.maputil import read_mrc
    from celeris.subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, run_local_refine,
                                  run_subtract, subtract_job)
    prj, rj = two_dom["prj"], two_dom["rj"]
    tab = prj.table(rj, "particles").read()
    r2 = prj.new_job("Refine3D", dict(particles=two_dom["ex"].id, sym="C1"), [two_dom["ex"]], "other_split")
    prj.table(r2, "particles").write(dict({k: v for k, v in tab.items() if k != "movie"},
                                          half=(1 - tab["half"]).astype(np.uint8)), tab["movie"])
    for f in ("map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "mask.mrc"):
        ab._save_mrc(r2.out(f), torch.as_tensor(read_mrc(rj.find(f))[0]), APIX2)
    prj.set_status(r2, "finished", prj.summary_of(rj))
    st = LocalRefineSettings(n_iter=1, drop_frac=0.0, sharpen=False, subtract=False)
    lj = local_refine_job(prj, two_dom["ex"], rj, two_dom["masks"]["K"], r2, st, label="other_split_local")
    run_local_refine(prj, lj, log=lambda *a: None)
    sj = subtract_job(prj, two_dom["ex"], lj, two_dom["masks"]["K"], SubtractSettings(recentre=False))
    with pytest.raises(ValueError, match="other half set"):
        run_subtract(prj, sj, log=lambda *a: None)


def test_subtract_at_a_local_refine_whose_reference_is_a_sharpen_job(two_dom):
    """A LocalRefine whose reference is a Sharpen job of the consensus runs (its subtraction reads the half maps of
    the refinement behind the Sharpen job); a Subtract at its poses reads the same half maps (it failed: "... has no
    half maps")."""
    from celeris.maputil import read_mrc
    from celeris.subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, run_local_refine,
                                  run_subtract, subtract_job)
    prj, rj = two_dom["prj"], two_dom["rj"]
    sh = prj.new_job("Sharpen", dict(refine=rj.id), [rj], "sharpened")
    ab._save_mrc(sh.out("sharpened.mrc"), torch.as_tensor(read_mrc(rj.find("map_nomask.mrc"))[0]), APIX2)
    prj.set_status(sh, "finished", dict(resolution_a=RES2))
    lj = local_refine_job(prj, two_dom["ex"], rj, two_dom["masks"]["K"], sh,
                          LocalRefineSettings(n_iter=1, drop_frac=0.0, sharpen=False), label="sharpen_ref_local")
    run_local_refine(prj, lj, log=lambda *a: None)
    sj = subtract_job(prj, two_dom["ex"], lj, two_dom["masks"]["K"], SubtractSettings())
    summ = run_subtract(prj, sj, log=lambda *a: None)
    assert summ["map"] == rj.name and summ["particles"] > 0


def test_subtract_refuses_to_subtract_twice(two_dom):
    """Images a Subtract job already subtracted from take no second subtraction of the map made before it: the part
    removed would come back as its negative (Subtract keep K -> LocalRefine -> Next: Subtract left 0.41 of the removed
    part's energy, correlation -0.99, with no warning). Refused when made and when run; a map made from the subtracted
    images themselves is taken."""
    from celeris import jobs
    from celeris.subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, resubtraction_refusal,
                                  run_local_refine, run_subtract, subtract_job)
    prj, rj, ex = two_dom["prj"], two_dom["rj"], two_dom["ex"]
    s1 = _keep_k(two_dom)
    with pytest.raises(ValueError, match="subtracted a second time"):
        subtract_job(prj, s1, rj, two_dom["masks"]["K"], SubtractSettings())
    lj = local_refine_job(prj, s1, rj, two_dom["masks"]["K"], None,
                          LocalRefineSettings(n_iter=1, drop_frac=0.0, sharpen=False), label="twice_local")
    run_local_refine(prj, lj, log=lambda *a: None)
    with pytest.raises(ValueError, match="subtracted a second time"):       # the Next route
        jobs.new_job(prj, "Subtract", {"particles": lj.id, "mask": two_dom["masks"]["K"].id}, {})
    # a job made before the rule (or with a map job still queued) is refused when it runs
    s2 = prj.new_job("Subtract", dict(s1.params, particles=lj.id, poses=lj.id, source=s1.id), [lj], "twice")
    with pytest.raises(ValueError, match="subtracted a second time"):
        run_subtract(prj, s2, log=lambda *a: None)
    why = resubtraction_refusal(prj, s1, rj)
    assert ex.name in why and s1.name in why
    assert resubtraction_refusal(prj, ex, rj) is None                       # never subtracted
    r2 = prj.new_job("Refine3D", dict(particles=s1.id, sym="C1"), [s1], "of_the_subtracted")
    assert resubtraction_refusal(prj, s1, r2) is None                       # the subtracted images' own map
    # without subtraction (re-box only) the images are taken
    assert subtract_job(prj, s1, rj, two_dom["masks"]["K"], SubtractSettings(subtract=False)).type == "Subtract"


def test_subtract_at_local_refine_poses_models_the_rest_at_its_starting_poses(sim):
    """Subtract keeping body B at the poses of a LocalRefine of B: the rest of the particle (A, rigid) is in the images
    at the poses the LocalRefine started from, not at B's refined ones. Projected at the refined poses 0.38 of A's
    energy stayed in the images (0.04 at the consensus poses); the rows keep the LocalRefine's poses."""
    from celeris.subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, run_local_refine,
                                  run_subtract, subtract_job)
    prj = sim["prj"]

    def left(sj):
        P, y = _images(prj, sj)
        o = np.argsort(sim["uid"])
        i = o[np.searchsorted(sim["uid"][o], P["uid"].to_numpy())]
        kmax = BOX * APIX / 8.0
        return _band_energy(y - sim["noise"][i] - sim["b"][i], kmax) / _band_energy(sim["a"][i], kmax)
    s0 = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(recentre=False), label="rest_cons")
    run_subtract(prj, s0, log=lambda *a: None)
    lj = local_refine_job(prj, sim["ex"], sim["cons"], sim["mask"], None, LocalRefineSettings(
        n_iter=8, drop_frac=0.0, max_angle_deg=30.0, prior_angle_deg=10.0, prior_shift_a=3.3), label="rest_local")
    run_local_refine(prj, lj, log=lambda *a: None)
    lines = []
    s1 = subtract_job(prj, sim["ex"], lj, sim["mask"], SubtractSettings(recentre=False), label="rest_at_local")
    run_subtract(prj, s1, log=lines.append)
    a0, a1 = left(s0), left(s1)
    assert a1 < 1.5 * a0 + 0.02, (a0, a1)
    assert any("started from" in str(x) for x in lines)
    t1, tl = prj.table(s1, "particles").read(), prj.table(lj, "particles").read()
    o = np.argsort(tl["uid"])
    j = o[np.searchsorted(tl["uid"][o], t1["uid"])]
    for k in ("rot", "tilt", "psi"):                    # the rows carry the region's refined poses
        assert np.allclose(t1[k], tl[k][j], atol=1e-3), k


def test_symexpand_keeps_the_particle_scale(two_dom):
    """SymExpand hands on the refinement's per-particle contrast scale, one value for every copy of a particle, as a
    Subtract job's own expansion does (the column was dropped: a reconstruction at SymExpand poses inserted without
    it)."""
    from celeris.symexpand import SymExpandSettings, run_symexpand, symexpand_job
    prj, rj = two_dom["prj"], two_dom["rj"]
    src = prj.table(rj, "particles").read()
    if "scale" not in src:
        pytest.skip("the fixture's refinement fitted no particle scales")
    xj = symexpand_job(prj, rj, None, SymExpandSettings(sym="C2"))
    run_symexpand(prj, xj, log=lambda *a: None)
    t = prj.table(xj, "particles").read()
    assert "scale" in t
    want = dict(zip(src["uid"], src["scale"]))
    assert np.allclose(t["scale"], [want[u] for u in t["uid"]])
