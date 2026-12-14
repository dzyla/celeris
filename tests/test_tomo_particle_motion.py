# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle motion over a tilt series (tomo_motion, TomoPolish `motion`; CPU-capable).

- the fit alone, on correlation surfaces made from known trajectories (Gaussian bowls about each image's true
  displacement, their centres scattered by the image's own noise): held-out tilts choose a motion prior, the
  trajectories come back far closer than the single images say; on still particles held-out tilts choose none and
  nothing moves;
- the job on simulated tilt series whose particles drift by a smooth 3D field growing with dose: TomoPolish with motion
  finds where each particle sits in each tilt (within a stated tolerance of the truth), TomoExtract with tilts = that
  job cuts there, and the map at fixed poses improves; still particles: no motion fitted, the cut positions as before.

    pytest -q tests/test_tomo_particle_motion.py
"""
import math

import mrcfile
import numpy as np
import pytest
import torch

import test_tomo_refine as tr
from celeris import tomo_motion as tm
from celeris import tomojobs
from celeris.tomo_extract import TomoParticles
from celeris.tomo_io import TiltSeriesSet, tilt_matrices


def _drift(amp_a, L_a=2000.0, pre0=0.0):
    """A displacement (Å) linear in dose, amp_a per 60 e/Å^2, zero at pre-exposure pre0 (the mean of the tilts': the
    particles' given centres are then their mean positions, as a refinement finds them), its direction a smooth
    function of the particle's position (neighbours move alike, particles L_a apart differently)."""
    def f(X, pre):
        X = np.asarray(X, np.float64)
        u = np.c_[np.cos(2 * np.pi * X[:, 0] / L_a + 0.5), np.sin(2 * np.pi * X[:, 1] / L_a), 0.4 * np.ones(len(X))]
        return amp_a * ((pre - pre0) / 60.0) * u
    return f


def _synthetic(drift, n=240, seed=0, sigma_a=1.5):
    """MotionData from known trajectories: one series of 21 tilts (+-60 deg, 3 e/Å^2 each, in dose order), particles
    in a 3000 x 3000 x 300 Å slab (two half sets by x), each image's surface -|g - (d_true + e)|^2 / (4 a sigma^2)
    (log-likelihood 2 a S: the image measures its displacement with sd sigma_a; e its noise)."""
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-1500, 1500, n), rng.uniform(-1500, 1500, n), rng.uniform(-150, 150, n)]
    tilts = np.arange(-60, 61, 6.0)
    order = np.argsort(np.abs(tilts), kind="stable")
    pre = np.empty(len(tilts))
    pre[order] = 3.0 * np.arange(len(tilts))
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), 85.0))
    frame = np.empty(len(tilts), np.int64)
    frame[order] = np.arange(len(tilts))
    g = tm.offset_grid(8.0, 0.5, "cpu")
    P = len(g)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    a = 0.5
    p_i, t_i, S, truth = [], [], [], []
    for t in range(len(tilts)):
        D = drift(X, pre[t])
        d = (A[t, :2] @ D.T).T                                                  # (n, 2) true image displacements
        e = d + rng.normal(0, sigma_a, d.shape)
        S.append(-((gx[None] - torch.as_tensor(e[:, 0, None, None], dtype=torch.float32)) ** 2 +
                   (gy[None] - torch.as_tensor(e[:, 1, None, None], dtype=torch.float32)) ** 2) / (4 * a * sigma_a ** 2))
        p_i.append(np.arange(n))
        t_i.append(np.full(n, t))
        truth.append(d)
    p, t = np.concatenate(p_i), np.concatenate(t_i)
    S = torch.cat(S)
    S = S - S[:, P // 2, P // 2][:, None, None]
    md = tm.MotionData(S, g, p, frame[t], t, np.full(len(p), a), A[t, :2], np.zeros((len(p), 9)), X,
                       (X[:, 0] > 0).astype(np.int64), np.zeros(n, np.int64), {0: np.sort(pre)},
                       np.zeros(len(tilts), np.int64), "cpu")
    return md, np.concatenate(truth)


def test_motion_fit_recovers_trajectories_and_leaves_still_particles():
    md, truth = _synthetic(_drift(6.0, pre0=30.0))          # 21 tilts at 3 e/Å^2: mean pre-exposure 30
    ch = tm.choose(md, log=lambda *a: None, iters=150)
    assert ch["s_vel"] > 0 and ch["gain"] > 0, ch
    out = tm.fit(md, ch["s_vel"], ch["s_div"], ch["s_acc"], fields=False, iters=300)
    d = tm.image_displacements(md, out["D"]).numpy()
    rms = lambda x: float(np.sqrt((x ** 2).sum(1).mean()))
    err, single = rms(d - truth), 1.5 * math.sqrt(2)                           # one image alone: sd 1.5 per axis
    assert err < 0.35 * rms(truth) and err < 0.4 * single, (err, rms(truth), ch)
    # still particles: no prior strength gains on held-out tilts, nothing moves
    md0, truth0 = _synthetic(lambda X, pre: np.zeros((len(X), 3)), seed=1)
    ch0 = tm.choose(md0, log=lambda *a: None, iters=150)
    assert ch0["s_vel"] == 0 and ch0["gain"] == 0, ch0
    # strengths given by the user are used whatever the held-out tilts say (their gain reported)
    chg = tm.choose(md0, s_vel=0.05, s_div=1000.0, log=lambda *a: None, iters=100)
    assert chg["given"] and chg["s_vel"] == 0.05 and chg["gain"] < 0, chg
    # a motion forced on them stays small next to the real one
    out0 = tm.fit(md0, 0.05, 1000.0, fields=False, iters=200)
    moved = tm.image_displacements(md0, out0["D"]).numpy()
    assert rms(moved) < 0.15 * rms(truth), (rms(moved), rms(truth))


def _cut_errors(P, j_ext, motion, A_of, sh_of, apix, im):
    """|cut position - true position| (Å) of every image of an extraction whose picks sit at the particles' true
    first-tilt positions; A_of, sh_of: the true tilt geometry."""
    tp = TomoParticles.load(P, j_ext.id)
    ts_set = tp.ts_set
    rows, A, sh = ts_set.geometry(0)
    pre = np.asarray(ts_set.tilts["pre_exposure"])[rows]
    uid_row = {int(u): i for i, u in enumerate(np.asarray(tp.particles["uid"]))}
    Xs = np.c_[tp.particles["x_a"], tp.particles["y_a"], tp.particles["z_a"]].astype(np.float64)   # (= the truth here)
    tu = np.asarray(ts_set.tilts["tilt_uid"])[rows]
    trow = {int(u): k for k, u in enumerate(tu)}
    errs = []
    for i in range(len(tp.tilts["uid"])):
        p = uid_row[int(tp.tilts["uid"][i])]
        k = trow[int(tp.tilts["tilt_uid"][i])]
        Xp = Xs[p]
        D = motion(Xp[None], pre[k])[0]
        true = A_of[k][:2] @ (Xp + D) + sh_of[k]
        cut = (np.array([tp.tilts["x_px"][i], tp.tilts["y_px"][i]]) - im // 2) * apix
        errs.append(np.hypot(*(cut - true)))
    return np.asarray(errs)


def test_polish_motion_job(tmp_path, monkeypatch):
    """Particles drifting 7 Å per 60 e/Å^2 (+-5.25 Å about their mean at the first and the last of 31 tilts), in a
    direction that
    turns over 1200 Å across the 1600 Å tomogram: TomoPolish with motion puts the cut positions within 1.2 Å (median)
    of the truth and within 0.6 x the plain polish's error (one shift per tilt: it leaves the per-particle part); the
    map at fixed poses from the re-extraction agrees better with the particle."""
    monkeypatch.setattr(tr, "APIX", 4.0)
    motion = _drift(7.0, L_a=1200.0, pre0=45.0)              # 31 tilts at 3 e/Å^2: mean pre-exposure 45
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=6, noise=0.4, spacing=44, size=400, motion=motion)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, ((X[:, 0] > 0).astype(int) + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    sett = dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series", dtype="float32")
    out = {}
    for name, extra in (("plain", dict(motion=False)), ("motion", dict(motion=True, motion_range_a=12.0))):
        j5 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10, **extra))
        s5 = reg["TomoPolish"].run(P, j5)
        j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j5.id), sett)
        reg["TomoExtract"].run(P, j6)
        j7 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j6.id), dict(sym="C1", diameter_a=150.0))
        reg["TomoReconstructParticle"].run(P, j7)
        A0, sh0 = TiltSeriesSet.load(P, j3.id).geometry(0)[1:]
        h = 0
        for f in ("half1_unfil.mrc", "half2_unfil.mrc"):
            with mrcfile.open(P.job(j7.id).find(f)) as m:
                h = h + np.array(m.data)
        out[name] = dict(summ=s5, err=_cut_errors(P, P.job(j6.id), motion, A0, sh0, 4.0, 400 + 32),
                         cc=tr.map_cc(h, vmap, 9.0, 30.0))
    m = out["motion"]["summ"]["motion"]
    assert m["sigma_vel"] > 0 and m["heldout_gain"] > 0, m
    e_m, e_p = np.median(out["motion"]["err"]), np.median(out["plain"]["err"])
    assert e_m < 1.2 and e_m < 0.6 * e_p, (e_m, e_p, m)
    assert out["motion"]["cc"] > out["plain"]["cc"], {k: v["cc"] for k, v in out.items()}


def test_polish_motion_still_particles(tmp_path, monkeypatch):
    """No motion in the images: held-out tilts choose none, the job's per-image positions are the start (zero), and an
    extraction with tilts = the job cuts where the plain polish's does."""
    monkeypatch.setattr(tr, "APIX", 4.0)
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=7, noise=0.4, spacing=44, size=400)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, ((X[:, 0] > 0).astype(int) + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10, motion=True,
                                                                     motion_range_a=12.0))
    s5 = reg["TomoPolish"].run(P, j5)
    assert s5["motion"]["sigma_vel"] == 0, s5["motion"]
    z = P.table(P.job(j5.id), "ishifts").read()
    assert np.abs(np.c_[z["dx_a"], z["dy_a"], z["mx_a"], z["my_a"], z["mz_a"]]).max() == 0


# ------------------------------------------------------------------------------------------------ memory, statistics
def test_kernel_basis_and_surfaces_sized_from_free_memory(monkeypatch):
    """kernel_basis and band_surfaces size their work from the free memory (an n^2 float64 kernel of up to
    MAX_BLOCK^2 and fixed 1 GB chunks): the same numbers as before, the surfaces in more chunks when memory is short,
    the kernel on the CPU when the GPU is full, refused when neither has room."""
    from celeris import engine, gpu
    rng = np.random.default_rng(0)
    X = rng.uniform(-1000, 1000, (60, 3))
    Xt = torch.as_tensor(X, dtype=torch.float64)
    lam, U = torch.linalg.eigh(torch.exp(-torch.cdist(Xt, Xt) / 500.0))           # the formula as it was
    keep = lam >= tm.MODE_FLOOR * float(lam.max())
    ref = (U[:, keep] * lam[keep].clamp_min(0).sqrt()[None]).float()
    assert torch.equal(tm.kernel_basis(X, 500.0, "cpu"), ref)
    if gpu.count() and gpu.is_gpu(gpu.default()):
        monkeypatch.setattr(engine, "gpu_free", lambda dev: 0)
        L = tm.kernel_basis(X, 500.0, gpu.default())
        assert L.device.type == torch.device(gpu.default()).type and torch.equal(L.cpu(), ref)
    monkeypatch.setattr(engine, "_host_available", lambda: 1e3)
    with pytest.raises(MemoryError):
        tm.kernel_basis(X, 500.0, "cpu")

    n, Fn = 30, 40
    G = torch.polar(torch.as_tensor(rng.uniform(0.5, 1, (n, Fn)), dtype=torch.float32),
                    torch.as_tensor(rng.uniform(-3, 3, (n, Fn)), dtype=torch.float32))
    kx, ky = (torch.as_tensor(rng.uniform(-0.1, 0.1, Fn), dtype=torch.float32) for _ in range(2))
    c = torch.as_tensor(rng.uniform(-3, 3, (n, 2)), dtype=torch.float32)
    g = tm.offset_grid(4.0, 1.0, "cpu")
    S0, c0 = tm.band_surfaces(G, kx, ky, c, g, max_bytes=1e9)           # the fixed chunk as it was
    monkeypatch.undo()
    S, c_ = tm.band_surfaces(G, kx, ky, c, g)                            # room enough: the same chunks, the same numbers
    assert torch.equal(S, S0) and torch.equal(c_, c0)
    monkeypatch.setattr(engine, "_host_available", lambda: 1e3)
    calls, mm = [], torch.matmul
    monkeypatch.setattr(torch, "matmul", lambda a, b: (calls.append(len(a)), mm(a, b))[1])
    S1, c1 = tm.band_surfaces(G, kx, ky, c, g)          # the host "has" 1 kB: one particle per chunk
    assert len(calls) == n and torch.equal(c0, c1)
    assert torch.allclose(S0, S1, rtol=0, atol=1e-6 * float(S0.abs().max()))   # (batched GEMMs of another size: the
    #                                                                             last float32 bit may differ)


def test_displacement_stats_only_frames_with_an_image():
    """A particle's trajectory statistics count the frames it has an image in only (frames of the series it
    is not seen in were averaged in)."""
    D = np.zeros((2, 3, 3))
    D[0, :2] = [[1.0, 0, 0], [-1.0, 0, 0]]
    D[0, 2] = [100.0, 0, 0]                              # no image in frame 2: not counted
    D[1, 1:] = [[0, 2.0, 0], [0, -2.0, 0]]
    D[1, 0] = [0, 100.0, 0]                              # no image in frame 0
    img_p, img_f = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2])
    B = np.tile(np.eye(3)[:2], (4, 1, 1))
    st = tm.displacement_stats(D, np.array([0.0, 3.0, 3.0, 6.0]), img_p, img_f, np.array([0, 1, 1, 2]), B)
    assert st["trajectory_rms_a"] == pytest.approx(math.sqrt((1 + 1 + 4 + 4) / 4), abs=1e-3)
    assert st["first_frame_rms_a"] == pytest.approx(math.sqrt((1 + 4) / 2), abs=1e-3)
