# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Volume warp over a tilt series (tomo_volwarp, TomoPolish `volume_warp`; CPU-capable).

- the fit alone, on correlation surfaces made from a known deformation (Gaussian bowls about each image's true
  displacement, their centres scattered by the image's own noise): a field that depends on depth and grows with dose
  is recovered (image displacements within a fraction of the single images' error), held-out particles choose a grid
  with depth nodes; no deformation, or a rigid drift of the whole sample (the tilts' shifts and angles), gives no
  field; each half set's field comes from its own images only;
- the job on simulated tilt series whose sample shears with depth as the dose grows: TomoPolish with volume_warp
  puts the cut positions closer to the truth than the per-tilt warp alone, and the map at fixed poses improves; still
  particles: no field, the cut positions as before.

    pytest -q tests/test_tomo_volume_warp.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import tomo_motion as tm
from celeris import tomo_volwarp as tv
from celeris.tomo_io import tilt_matrices


def _shear(amp_a, H=150.0, L=1500.0):
    """A deformation growing linearly with dose (amp_a per 60 e/Å^2): the top of the slab moving in +x against its
    bottom (a shear with depth), a dome in z over x and y, and an in-plane stretch in y that depends on x."""
    def f(X, pre):
        X = np.asarray(X, np.float64)
        s = amp_a * pre / 60.0
        return s * np.c_[X[:, 2] / H, 0.5 * (X[:, 0] / L) ** 2 * np.sign(X[:, 1]),
                         0.6 * np.cos(np.pi * X[:, 0] / (2 * L)) * np.cos(np.pi * X[:, 1] / (2 * L))]
    return f


def _gauge(D, X, half, frames_seen=None):
    """The truth in the field's gauge: per half set, each frame's rigid motion over the half's particles removed, then
    each particle's mean over its frames."""
    D = np.array(D, np.float64)
    for h in np.unique(half):
        k = np.flatnonzero(half == h)
        Xc = X[k].mean(0)
        R = tv.rigid_basis(X[k], Xc)
        Q = tv.rigid_projector(R)
        for f in range(D.shape[1]):
            c = Q @ D[k, f].reshape(-1)
            D[k, f] -= (R @ c)
    return D - D.mean(1, keepdims=True)


def _synthetic(field, n=300, seed=0, sigma_a=1.5, gauge=True, still=(), drop=0.0):
    """MotionData of one series of 21 tilts (+-60 deg, 3 e/Å^2 each, dose-symmetric order), particles in a
    3000 x 3000 x 300 Å slab (two half sets at random), each image's surface -|g - (d_true + e)|^2 / (4 a sigma^2):
    the image measures its displacement with sd sigma_a. field(X, pre) -> (n, 3) Å; gauge: the truth put in the
    field's gauge first (what a fit can recover). still: sizes of further series (1, 2, ...) whose particles do not
    move, after the first series' n; drop: that share of the images left out at random (uneven frame sets).
    Returns (md, true image displacements (N, 2), true D (n_all, F, 3))."""
    rng = np.random.default_rng(seed)
    n0, n = n, n + int(sum(still))
    X = np.c_[rng.uniform(-1500, 1500, n), rng.uniform(-1500, 1500, n), rng.uniform(-150, 150, n)]
    series = np.repeat(np.arange(1 + len(still)), [n0, *still]).astype(np.int64)
    half = np.zeros(n, np.int64)
    for k in np.unique(series):
        i = np.flatnonzero(series == k)
        half[i] = rng.permutation(np.arange(len(i)) % 2)
    tilts = np.arange(-60, 61, 6.0)
    order = np.argsort(np.abs(tilts), kind="stable")
    pre = np.empty(len(tilts))
    pre[order] = 3.0 * np.arange(len(tilts))
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), 85.0))
    frame = np.empty(len(tilts), np.int64)
    frame[order] = np.arange(len(tilts))
    doses = np.sort(pre)
    Dt = np.stack([field(X, e) for e in doses], 1)                         # (n, F, 3) in dose order
    Dt[n0:] = 0.0
    if gauge:
        Dt[:n0] = _gauge(Dt[:n0], X[:n0], half[:n0])
    g = tm.offset_grid(8.0, 0.5, "cpu")
    P = len(g)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    a = 0.5
    p_i, t_i, S, truth = [], [], [], []
    for t in range(len(tilts)):
        d = (A[t, :2] @ Dt[:, frame[t]].T).T                               # (n, 2) true image displacements
        e = d + rng.normal(0, sigma_a, d.shape)
        S.append(-((gx[None] - torch.as_tensor(e[:, 0, None, None], dtype=torch.float32)) ** 2 +
                   (gy[None] - torch.as_tensor(e[:, 1, None, None], dtype=torch.float32)) ** 2) / (4 * a * sigma_a ** 2))
        p_i.append(np.arange(n))
        t_i.append(np.full(n, t))
        truth.append(d)
    p, t = np.concatenate(p_i), np.concatenate(t_i)
    S = torch.cat(S)
    S = S - S[:, P // 2, P // 2][:, None, None]
    truth = np.concatenate(truth)
    if drop:
        k = rng.random(len(p)) >= drop
        p, t, S, truth = p[k], t[k], S[torch.as_tensor(k)], truth[k]
    md = tm.MotionData(S, g, p, frame[t], t, np.full(len(p), a), A[t, :2], np.zeros((len(p), 9)), X, half,
                       series, {int(k): doses for k in np.unique(series)}, np.zeros(len(tilts), np.int64), "cpu")
    return md, truth, Dt


rms = lambda x: float(np.sqrt((np.asarray(x) ** 2).sum(-1).mean()))
quiet = lambda *a: None


def test_grid_spec_and_ladder():
    assert tv.parse_grid("") is None and tv.parse_grid("off") is None and tv.parse_grid(None) is None
    assert tv.parse_grid("auto") == tv.AUTO == (5, 5, 3, 6)
    assert tv.parse_grid("4x4x3x5") == (4, 4, 3, 5)
    for bad in ("3x3x2", "3x3x2x1", "1x1x1x4", "axbxcxd", "9x9x9x9"):
        with pytest.raises(ValueError):
            tv.parse_grid(bad)
    assert tv.ladder((3, 3, 2, 4)) == [(2, 2, 1, 2), (2, 2, 2, 2), (3, 3, 2, 2), (3, 3, 2, 3), (3, 3, 2, 4)]
    assert tv.ladder((2, 2, 1, 3))[-1] == (2, 2, 1, 3)
    # natural cubic splines reproduce a linear function: the rigid basis lies in the field's span on any grid >= 2
    X = np.random.default_rng(0).uniform(-100, 100, (50, 3))
    W = tv.spatial_weights(X, X.min(0), X.max(0), (2, 3, 2))
    nodes = np.stack(np.meshgrid(*(np.linspace(lo, hi, n) for lo, hi, n in
                                   zip(X.min(0)[::-1], X.max(0)[::-1], (2, 3, 2))), indexing="ij"), -1)
    lin = nodes[..., 0].reshape(-1)                                         # z at the nodes (row-major z, y, x)
    assert np.allclose(W @ lin, X[:, 2])


def test_volume_warp_recovers_a_depth_dependent_field():
    md, truth, Dt = _synthetic(_shear(10.0))
    ch = tv.choose(md, (3, 3, 2, 4), log=quiet, iters=150)
    assert len(ch["grids"]) == 2 and all(g[2] >= 2 for g in ch["grids"].values()) and ch["z"] >= tv.MIN_Z, ch
    out = tv.fit(md, ch["grids"], iters=200)                               # (depth nodes chosen in both half sets)
    d = tm.image_displacements(md, out["D"]).numpy()
    err, single = rms(d - truth), 1.5 * math.sqrt(2)                     # one image alone: sd 1.5 per axis
    assert err < 0.3 * rms(truth) and err < 0.2 * single, (err, rms(truth), ch)
    D = out["D"].numpy()
    assert rms(D - Dt) < 0.3 * rms(Dt), (rms(D - Dt), rms(Dt))
    # the depth shear itself: particles above and below the middle move apart in x late in the exposure
    top, bot = md.X[:, 2] > 75, md.X[:, 2] < -75
    assert D[top, -1, 0].mean() - D[bot, -1, 0].mean() > 0.5 * (Dt[top, -1, 0].mean() - Dt[bot, -1, 0].mean()) > 0
    # without depth nodes the same data are explained worse on held-out particles
    for b in ch["blocks"]:
        flat = [r for r in b["table"] if r[0] == "2x2x1x2"][0][1]
        assert max(r[1] for r in b["table"]) > flat, b


def test_no_field_when_nothing_deforms_or_the_sample_moves_rigidly():
    md, truth, _ = _synthetic(lambda X, pre: np.zeros((len(X), 3)), seed=1)
    ch = tv.choose(md, (3, 3, 2, 4), log=quiet, iters=120)
    assert not ch["grids"] and ch["gain"] == 0, ch
    # a drift and a rotation of the whole sample growing with dose: the tilts' shifts and angles, not a deformation
    def rigid(X, pre):
        w = np.radians(0.3) * pre / 60.0 * np.array([0.3, 1.0, 0.5])
        return 4.0 * pre / 60.0 * np.array([1.0, -0.5, 0.3]) + np.cross(w, X)
    md, truth, _ = _synthetic(rigid, seed=2, gauge=False)
    ch = tv.choose(md, (3, 3, 2, 4), log=quiet, iters=120)
    if ch["grids"]:                                                       # a field, if any, is no rigid motion
        out = tv.fit(md, ch["grids"], iters=120)
        assert rms(tm.image_displacements(md, out["D"]).numpy()) < 0.1 * rms(truth), ch
    D, _, summ = tv.polish_volume_warp(md, "auto", log=quiet)
    assert summ["requested"] == "5x5x3x6"


def test_small_still_series_beside_a_deforming_one():
    """Each block (a series' half set) is judged by its own held-out particles: series that do not move get no field
    beside a large deforming one - 10 particles (below MIN_BLOCK: not fitted) and 150 (75 per half set: fitted on the
    ladder, rejected by its own held-out particles). A grid chosen for all series together gave the 10-particle
    series 0.42 Å rms of noise here (1.1 Å at 5x5x3x6)."""
    md, truth, _ = _synthetic(_shear(10.0), seed=4, still=(10, 150))
    D, out, summ = tv.polish_volume_warp(md, "auto", log=quiet)
    img = tm.image_displacements(md, torch.as_tensor(D, dtype=torch.float32)).numpy()
    ser = md.series[md.p_np]
    blk = {(b["series"], b["half"]): b for b in summ["blocks"]}
    for h in (0, 1):
        assert blk[(1, h)]["grid"] == "none" and "skipped" in blk[(1, h)], blk[(1, h)]
        assert blk[(2, h)]["grid"] == "none" and blk[(2, h)]["table"] and "skipped" not in blk[(2, h)], blk[(2, h)]
        assert blk[(0, h)]["grid"] != "none" and blk[(0, h)]["z"] >= tv.MIN_Z, blk[(0, h)]
    for k in (1, 2):
        assert rms(img[ser == k]) == 0.0, (k, rms(img[ser == k]))
    assert rms(img[ser == 0] - truth[ser == 0]) < 0.35 * rms(truth[ser == 0]), summ
    assert summ["particles_with_field"] == int((md.series == 0).sum()), summ


def test_gauge_with_uneven_frame_sets():
    """The field holds no rigid motion of the sample in any frame (over the fitted particles seen there) and no
    constant per particle (over its own frames), also when the particles are seen in different frames; with every
    particle in every frame it is the rigid fit per frame followed by the time mean."""
    for drop in (0.3, 0.0):
        md, _, _ = _synthetic(_shear(6.0), n=200, seed=5, drop=drop)
        fit_p = np.random.default_rng(1).random(md.n) > 0.2
        seen_all = (tm.gauge_weights(md) > 0).numpy()
        for b in tv.make_blocks(md, (3, 3, 2, 4), fit_p):
            V = torch.as_tensor(np.random.default_rng(b.half).normal(0, 5, (4, b.J, 3)), dtype=torch.float32)
            D = b.displacements(V)[0].double().numpy()
            seen = seen_all[b.idx_np, :b.Fs]
            m = (D * seen[..., None]).sum(1) / seen.sum(1)[:, None]
            assert np.abs(m).max() < 1e-4 * np.abs(D).max(), (drop, np.abs(m).max())
            R = tv.rigid_basis(md.X[b.idx_np], b.Xc)
            fit = fit_p[b.idx_np]
            for f in range(b.Fs):
                k = fit & seen[:, f]
                A, y = R[k].reshape(-1, 6), D[k, f].reshape(-1)
                left = A @ np.linalg.lstsq(A, y, rcond=None)[0]
                assert np.linalg.norm(left) < 1e-3 * np.linalg.norm(y), (drop, f, np.linalg.norm(left) / np.linalg.norm(y))
            if drop == 0.0:                                           # = the two steps one after the other
                Fv = torch.einsum("pj,fjd->pfd", b.Ws, torch.einsum("fk,kjd->fjd", b.Wt, V)).double().numpy()
                Q = tv.rigid_projector(R[fit])
                G = Fv - np.einsum("pdq,fq->pfd", R, np.stack([Q @ Fv[fit, f].reshape(-1) for f in range(b.Fs)]))
                assert np.abs(D - (G - G.mean(1, keepdims=True))).max() < 1e-4 * np.abs(D).max()


def test_field_for_the_motion_test_never_sees_held_out_frames():
    """The field behind motion's held-out test (heldout_frames_field) comes from the training frames only: what the
    held-out frames' images say does not change it."""
    md, _, _ = _synthetic(_shear(6.0), n=200, seed=6)
    out = tv.fit(md, (2, 2, 2, 2), iters=40)
    tr = tm.heldout_frames(md)
    a = tv.heldout_frames_field(md, out, tr)
    te = torch.as_tensor(~tr)
    md.S[te] = torch.flip(md.S[te], (1, 2))
    b = tv.heldout_frames_field(md, out, tr)
    assert torch.equal(a, b)
    assert not torch.allclose(tv.fit(md, (2, 2, 2, 2), iters=40)["D"], out["D"])


def test_each_half_set_by_its_own_images():
    """Half set 0's field is the same, bit for bit, whatever half set 1's images say."""
    md, _, _ = _synthetic(_shear(6.0), seed=3)
    out = tv.fit(md, (2, 2, 2, 2), iters=60)
    h1 = torch.as_tensor(md.half[md.p_np] == 1)
    md.S[h1] = torch.flip(md.S[h1], (1, 2))                               # half set 1's images now say the opposite
    out2 = tv.fit(md, (2, 2, 2, 2), iters=60)
    h0 = md.half == 0
    assert torch.equal(out["D"][h0], out2["D"][h0])
    assert not torch.allclose(out["D"][~h0], out2["D"][~h0])


def test_motion_on_top_of_the_field():
    """With the field as md.base, the per-particle tracks fit what the field left: the sum explains the images better
    than either alone (held-out tilts)."""
    md, truth, _ = _synthetic(_shear(6.0), seed=4)
    D, out, summ = tv.polish_volume_warp(md, "2x2x2x3", log=quiet)
    assert out is not None and summ["grid"] != "none", summ
    d_vw = tm.image_displacements(md, out["D"]).numpy()
    md.base = tm.image_displacements(md, out["D"])
    ll_field = tv.particle_ll(md, torch.zeros_like(out["D"]), np.ones(md.n, bool)).sum()
    md.base = None
    ll_none = tv.particle_ll(md, torch.zeros_like(out["D"]), np.ones(md.n, bool)).sum()
    assert ll_field > ll_none
    assert rms(d_vw - truth) < 0.5 * rms(truth)
    st = tv.displacement_summary(md, D, np.repeat(np.sort(md.doses[0]), 1)[md.f_np])
    assert st["rms_3d_a"] > 0 and len(st["by_depth"]) == 3 and len(st["image_by_dose"]) >= 2


# ------------------------------------------------------------------------------------------------ the job
def _swell(amp_a, H=80.0, L=620.0, pre0=45.0):
    """The top of the slab expanding in x and y while its bottom contracts, growing linearly with dose (amp_a per 60
    e/Å^2 at |z| = H, |x| = L), zero at pre-exposure pre0 (the mean of the tilts': the given centres are the mean
    positions). No translation or rotation of the whole sample (the field's gauge), and in each tilt particles at
    the same image position but other depths move differently: no field over the tilt image can follow it."""
    def f(X, pre):
        X = np.asarray(X, np.float64)
        s = amp_a * (pre - pre0) / 60.0 * X[:, 2] / H
        return np.c_[s * X[:, 0] / L, s * X[:, 1] / L, np.zeros(len(X))]
    return f


def _job_run(tmp_path, monkeypatch, motion, seed, arms):
    """Simulated tilt series (31 tilts, 100 particles within +-80 Å of the middle plane), a reconstruction at the true
    poses, then per arm (name, TomoPolish settings): TomoPolish, TomoExtract (tilts = it), TomoReconstructParticle.
    Returns {arm: dict(summ, err (cut position errors, Å), cc (map vs the particle))}."""
    import mrcfile
    import test_tomo_refine as tr
    from test_tomo_particle_motion import _cut_errors
    from celeris import tomojobs
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(tr, "APIX", 4.0)
    monkeypatch.setattr(tr, "SHAPE", (72, 192, 192))
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=seed, noise=0.4, spacing=36, size=400, motion=motion,
                                           depth=20)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, ((X[:, 0] > 0).astype(int) + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    sett = dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series", dtype="float32")
    out = {}
    for name, extra in arms:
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
        still = lambda X_, pre: np.zeros((len(X_), 3))
        out[name] = dict(summ=s5, err=_cut_errors(P, P.job(j6.id), motion or still, A0, sh0, 4.0, 400 + 32),
                         cc=tr.map_cc(h, vmap, 9.0, 30.0), job=P.job(j5.id), P=P)
    return out


def test_polish_volume_warp_job(tmp_path, monkeypatch):
    """The sample swelling at the top and shrinking at the bottom (up to ~10 Å at the slab's corners late in the
    exposure): TomoPolish with volume_warp chooses a grid with depth nodes, puts the cut positions within 0.6 x the
    error of per-tilt shifts alone, and the map at fixed poses agrees better with the particle; the field's file,
    figure and per-image positions are written."""
    motion = _swell(15.0)
    warp = dict(max_grid=1, motion_range_a=12.0, motion=False)
    out = _job_run(tmp_path, monkeypatch, motion, 8, (("warp", warp), ("volume", dict(warp, volume_warp="auto"))))
    v = out["volume"]["summ"]["volume_warp"]
    assert v["grid"] != "none" and int(v["grid"].split("x")[2]) >= 2 and v["heldout_z"] >= tv.MIN_Z, v
    e_v, e_w = np.median(out["volume"]["err"]), np.median(out["warp"]["err"])
    assert e_v < 0.6 * e_w, (e_v, e_w, v)
    assert out["volume"]["cc"] > out["warp"]["cc"], {k: o["cc"] for k, o in out.items()}
    j = out["volume"]["job"]
    assert j.find("volume_warp.npz") and j.find("volume_warp.png")
    z = out["volume"]["P"].table(j, "ishifts").read()
    assert np.abs(np.c_[z["vx_a"], z["vy_a"]]).max() > 1.0


def test_polish_volume_warp_still_particles(tmp_path, monkeypatch):
    """No deformation: held-out particles choose no grid in any block, and the job is as one with volume_warp off: no
    per-image positions (an extraction from it takes the refinement's own shifts, not zeros), the cuts where the
    same polish without it puts them (both through the per-tilt warp fit, max_grid 2: with max_grid 1 and nothing
    else on, TomoPolish takes the shift-peak path instead, 0.03 Å apart)."""
    import os
    from celeris.tomo_warp import motion_job
    plain = dict(max_grid=2, motion_range_a=12.0, motion=False)
    out = _job_run(tmp_path, monkeypatch, None, 9, (("plain", plain), ("volume", dict(plain, volume_warp="auto"))))
    v = out["volume"]["summ"]["volume_warp"]
    assert v["grid"] == "none" and not v["grids"] and all(b["grid"] == "none" for b in v["blocks"]), v
    j, P = out["volume"]["job"], out["volume"]["P"]
    assert not os.path.isdir(os.path.join(j.path, "ishifts"))
    assert motion_job(P, j.id, j.params["stacks"]) is None
    # the same per-tilt fit twice: equal up to the device's arithmetic. On a GPU two identical runs of the plain job
    # choose the same grid in all 31 tilts and differ by up to 5e-4 A in a tilt's shift and 7e-4 A in a cut position
    # (float32 sums in another order; RTX 4500 Ada), this pair by 1.2e-3 A; on the CPU by < 1e-4. Repeated runs of this
    # pair reached 5.3e-3 A (RTX 2080 Ti) and 6.2e-3 A (RTX 4500 Ada). The other path (max_grid 1: the shift peak) is
    # 0.03 A away, so 1e-2 still tells the two apart.
    assert np.abs(out["volume"]["err"] - out["plain"]["err"]).max() < 1e-2
