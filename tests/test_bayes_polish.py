# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish's Bayesian motion model (bayesmotion.py) on synthetic particle frames (runs on the CPU): per-frame trajectories
drawn from a known spatially correlated, smooth motion plus each particle's own noise; the frames are the particles'
spectra moved along them plus white noise, tabulated as Polish's correlation surfaces. Checks: the GP model recovers the
trajectories better than Polish's independent quadratic tracks and than particles on their own; the cross-validated search
(low band against the own reference, high band against the other half's) finds the correlation distance's scale; a half
set's trajectories do not depend on the other half's data; the eigenbasis reproduces its kernel. End to end: Polish
(run_polish) on synthetic movies - particles projected from a map at random poses, pasted into every frame along a known
motion, plus noise - with motion tracks and bayesian."""
import math
import os

import numpy as np
import pytest
import torch

from celeris import bayesmotion as bm
from celeris import framewarp as fw
from celeris import gpu

BOX, APIX = 48, 1.5
BOX_A = BOX * APIX
WIDTH = 3000.0                                                     # micrograph edge (Å); positions in Å


def _dev():
    return torch.device(gpu.default())


def gp_motion(xy, n, s_v=0.35, div=1000.0, rho=0.8, s0=0.4, own=0.0, seed=0):
    """Displacements (N, n, 2) Å: velocities with spatial covariance s_v^2 exp(-d / div), AR(1) in time (rho: smooth,
    a finite acceleration), plus `own` Å/frame of independent per-particle velocity, a mean offset N(0, s0^2)."""
    rng = np.random.default_rng(seed)
    N = len(xy)
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    Lc = np.linalg.cholesky(np.exp(-d / div) + 1e-8 * np.eye(N))
    v = np.zeros((N, n - 1, 2))
    e = Lc @ rng.normal(size=(N, 2))
    for f in range(n - 1):
        e = rho * e + math.sqrt(1 - rho * rho) * (Lc @ rng.normal(size=(N, 2)))
        v[:, f] = s_v * e + own * rng.normal(size=(N, 2))
    Q = np.concatenate([np.zeros((N, 1, 2)), np.cumsum(v, 1)], 1)
    return Q - Q.mean(1, keepdims=True) + rng.normal(0, s0, (N, 1, 2))


def prior_motion(xy, n, h, s0=0.4, seed=0):
    """Displacements drawn from the model's own prior (hyperparameters h, dose 1 per frame): per eigenmode d of the
    kernel the coefficients over the n - 1 intervals ~ N(0, (I + L_d (s_v / s_a)^2 D'D)^-1), D the first difference."""
    rng = np.random.default_rng(seed)
    N = len(xy)
    B, L = bm.gp_basis(xy, h.sigma_div, tol=1e-6)
    Dm = np.diff(np.eye(n - 1), axis=0)
    C = np.zeros((n - 1, B.shape[1], 2))
    for k in range(B.shape[1]):
        Pk = np.eye(n - 1) + L[k] * (h.sigma_vel / h.sigma_acc) ** 2 * Dm.T @ Dm
        Lc = np.linalg.cholesky(Pk)
        C[:, k] = np.linalg.solve(Lc.T, rng.normal(size=(n - 1, 2)))
    v = h.sigma_vel * np.einsum("md,fdx->mfx", B, C)
    Q = np.concatenate([np.zeros((N, 1, 2)), np.cumsum(v, 1)], 1)
    return Q - Q.mean(1, keepdims=True) + rng.normal(0, s0, (N, 1, 2))


def frames(d, noise=3.0, seed=0, res_lo=None, res_hi=4.0, ref=None, grid_step=0.5):
    """Surfaces of particles whose frames are their reference shifted by d (N, n, 2) Å plus noise, using the frequencies
    in res_lo..res_hi Å (res_lo None: from 0). Returns (FrameTerms with the full band, its reference)."""
    dev = _dev()
    N, n = d.shape[:2]
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows, cols, ky, kx = fw.rectangle(BOX, BOX_A, res_hi, dev)
    kk = ky[:, None] ** 2 + kx[None] ** 2
    band = kk <= (1 / res_hi) ** 2
    if res_lo:
        band &= kk > (1 / res_lo) ** 2
    Ky, Kx = len(ky), len(kx)
    if ref is None:
        ref = (torch.randn((N, Ky, Kx), generator=g) + 1j * torch.randn((N, Ky, Kx), generator=g)).to(dev)
    r = ref * band[None]
    dt = torch.as_tensor(d, dtype=torch.float32, device=dev)
    ph = 2 * math.pi * (dt[..., 0, None, None] * kx[None, None, None] + dt[..., 1, None, None] * ky[None, None, :, None])
    X = r[:, None] * torch.exp(-1j * ph)
    X = X + noise * (torch.randn(X.shape, generator=g) + 1j * torch.randn(X.shape, generator=g)).to(dev) * band[None, None]
    wl = 2.0 / (2 * noise * noise)
    G = X * r.conj()[:, None] * wl
    gr = fw.surface_grid(5.0, grid_step, dev)
    S = fw.surfaces(G, ky, kx, gr)
    P = (r.abs() ** 2).sum((1, 2)) * n * wl
    return S, gr, P, ref


def _terms(S, gr, P, xy, half):
    return fw.FrameTerms(S, gr, xy, (WIDTH, WIDTH), half, P)


def _setup(N=160, n=12, noise=3.0, div=1000.0, seed=0, own=0.0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, WIDTH, (N, 2))
    d = gp_motion(xy, n, div=div, seed=seed, own=own)
    S, gr, P, ref = frames(d, noise=noise, seed=seed)
    half = np.arange(N) % 2
    return _terms(S, gr, P, xy, half), xy, d, half


def _rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def _solve_halves(tt, xy, half, h, dpf=1.0, **kw):
    out = np.zeros((tt.N, tt.n, 2), np.float32)
    for k in (0, 1):
        sel = np.flatnonzero(half == k)
        grp = bm.Groups([(tt, sel, xy[sel])])
        out[sel] = bm.solve(grp, h, dpf, **kw)
    return out


def test_basis_reproduces_the_kernel():
    xy = np.random.default_rng(0).uniform(0, WIDTH, (60, 2))
    B, L = bm.gp_basis(xy, 800.0, tol=1e-9)
    K = np.exp(-np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) / 800.0)
    assert np.abs(B @ B.T - K).max() < 1e-4
    assert np.allclose(B.T @ B, np.diag(L), atol=1e-4)
    Bt, Lt = bm.gp_basis(xy, 1e5, tol=1e-3)                    # near-rigid: a handful of modes
    assert Bt.shape[1] <= 5


def test_gp_beats_independent_tracks():
    """Weak particles with spatially correlated motion: the GP trajectories are much closer to the truth than Polish's
    quadratic tracks (default priors) and than the same model with every particle on its own (tiny sigma_div)."""
    tt, xy, d, half = _setup(N=200, n=12, noise=6.0, seed=1)
    h = bm.Hyper(sigma_vel=0.35, sigma_div=1000.0, sigma_acc=0.3)
    got = _solve_halves(tt, xy, half, h)
    Bs = fw.basis(tt.n, "cpu").numpy()
    trk = np.einsum("nk,bkx->bnx", Bs, fw.fit_tracks(tt, np.zeros((tt.N, tt.n, 2)), [1.0, 2.0, 4.0]).numpy())
    alone = _solve_halves(tt, xy, half, bm.Hyper(sigma_vel=0.35, sigma_div=1.0, sigma_acc=0.3))
    e_gp, e_trk, e_alone, size = _rms(got, d), _rms(trk, d), _rms(alone, d), _rms(d, 0 * d)
    assert e_gp < 0.75 * e_trk, (e_gp, e_trk, e_alone, size)
    assert e_gp < 0.8 * e_alone, (e_gp, e_trk, e_alone, size)
    assert e_gp < 0.5 * size


def test_strong_particles_keep_their_own_motion():
    """Strong particles each moving on their own (no spatial correlation): a large sigma_div would force them together;
    the model with a short one follows each particle (error well below the motion's size)."""
    tt, xy, d, half = _setup(N=80, n=10, noise=1.0, div=1.0, seed=2)
    got = _solve_halves(tt, xy, half, bm.Hyper(sigma_vel=0.4, sigma_div=50.0, sigma_acc=0.4))
    rigid = _solve_halves(tt, xy, half, bm.Hyper(sigma_vel=0.4, sigma_div=1e5, sigma_acc=0.4))
    assert _rms(got, d) < 0.3 * _rms(d, 0 * d)
    assert _rms(got, d) < 0.6 * _rms(rigid, d)


def _cv(div, seed, N=240, n=10, noise=5.0, vel=0.35, acc=0.3):
    """Fit terms: frequencies below 1/6 Å; eval terms: 1/5.5 - 1/4 Å with noise of their own (another band)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, WIDTH, (N, 2))
    d = prior_motion(xy, n, bm.Hyper(vel, div, acc), seed=seed)
    half = np.arange(N) % 2
    S_f, gr, P_f, ref = frames(d, noise=noise, seed=seed, res_hi=6.0)
    S_e, gr_e, P_e, _ = frames(d, noise=noise, seed=seed + 100, res_lo=5.5, res_hi=4.0, ref=None)
    fit_t, ev_t = _terms(S_f, gr, P_f, xy, half), _terms(S_e, gr_e, P_e, xy, half)
    items_f = [(fit_t, np.flatnonzero(half == k), xy[half == k]) for k in (0, 1)]
    items_e = [(ev_t, np.flatnonzero(half == k), xy[half == k]) for k in (0, 1)]
    return bm.Groups(items_f), bm.Groups(items_e)


@pytest.mark.parametrize("div", [150.0, 1500.0])
def test_search_finds_the_correlation_distance(div):
    """Data drawn from the model's prior with sigma_div = div: the cross-validated search lands within a factor 3 of it
    from a start 10x off (and sigma_vel within a factor 2), and its score beats no motion and the start's."""
    fit, ev = _cv(div, seed=3)
    start = bm.Hyper(sigma_vel=0.35, sigma_div=div * 10 if div < 1000 else div / 10, sigma_acc=0.3)
    h, rows = bm.search(fit, ev, 1.0, start=start, max_evals=40)
    assert div / 3 <= h.sigma_div <= div * 3, (h, rows)
    assert 0.35 / 2 <= h.sigma_vel <= 0.35 * 2, (h, rows)
    assert max(r["score"] for r in rows) > rows[0]["score"] > 0


def test_halves_independent():
    """Half 0's trajectories are the same to the last bit whatever half 1's frames hold."""
    tt, xy, d, half = _setup(N=100, n=8, noise=4.0, seed=4)
    h = bm.Hyper(0.35, 1000.0, 0.3)
    a = _solve_halves(tt, xy, half, h)
    S2 = tt.S.clone()
    other = torch.as_tensor(half == 1, device=tt.S.device)
    S2[other] = torch.flip(S2[other], (2, 3)) * 0.3
    b = _solve_halves(_terms(S2, tt.g, tt.P, xy, half), xy, half, h)
    assert np.array_equal(a[half == 0], b[half == 0])
    assert not np.allclose(a[half == 1], b[half == 1])


def test_joint_groups_match_separate_solves():
    """The search solves many groups in one L-BFGS (a separable sum): the same optimum as solving them one by one."""
    tt, xy, d, half = _setup(N=120, n=8, noise=4.0, seed=5)
    h = bm.Hyper(0.35, 1000.0, 0.3)
    sep = _solve_halves(tt, xy, half, h, iters=(40, 80))
    grp = bm.Groups([(tt, np.flatnonzero(half == k), xy[half == k]) for k in (0, 1)])
    joint = grp.gather(grp.split(bm.solve(grp, h, 1.0, iters=(40, 80))))
    order = np.concatenate([np.flatnonzero(half == k) for k in (0, 1)])
    assert _rms(joint, sep[order]) < 0.03


def test_quadratic_projection_exact_on_quadratics():
    n = 9
    t = np.linspace(0, 1, n) - 0.5
    c = np.random.default_rng(0).normal(size=(5, 3, 2))
    Bs = np.stack([np.ones_like(t), t, t * t - 1.0 / 12], 1)
    d = np.einsum("nk,bkx->bnx", Bs, c)
    assert np.allclose(bm.project_quadratic(d), c, atol=1e-9)


# ------------------------------------------------------------------------------------------------ run_polish end to end
def _synthetic_project(tmp_path, n_mov=4, n=10, mic_px=384, bi=32, apix=2.0, div=800.0, noise=2.5, seed=0):
    """A project whose Polish reads synthetic movies: particles = projections of one random smooth map at random poses,
    pasted into every frame at their centre plus a known per-frame displacement (drawn from the bayesian model's prior)
    plus white noise. Returns (project, Polish params, truth {movie id: (N, n, 2) Å}, patches for polish, particles)."""
    import mrcfile
    from celeris import polish as po
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import Optics
    from celeris.project import Project
    dev = _dev()
    rng = np.random.default_rng(seed)
    p = Project(str(tmp_path / "prj"))
    paths = []
    for k in range(n_mov):
        f = str(tmp_path / f"m{k}.mrc")
        with mrcfile.new(f) as m:
            m.set_data(np.full((n, 8, 8), k, np.uint8))
        paths.append(f)
    imp = p.import_movies(paths)
    mids = [int(x) for x in p.movies(imp)["id"]]
    mc = p.new_job("MotionCtf", dict(apix=apix, bin=1.0, dose_total=float(n), patches=0), [imp])
    g = torch.Generator().manual_seed(seed)                       # the map: smooth random density in a sphere
    v = torch.randn((bi, bi, bi), generator=g)
    k = torch.fft.fftfreq(bi)
    kk = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    v = torch.fft.ifftn(torch.fft.fftn(v) * torch.exp(-kk / (2 * 0.12 ** 2))).real
    zz = torch.arange(bi) - bi // 2
    r = torch.sqrt(zz[:, None, None] ** 2 + zz[None, :, None] ** 2 + zz[None, None, :] ** 2)
    v = (v * (r < bi * 0.35)).float()
    vol = Volume(bi, dev)
    vol.set_real(v.to(dev))
    bv = po._BandVolume(vol, bi)
    step = 64                                                     # particles on a jittered grid
    cs = np.arange(step // 2 + 8, mic_px - step // 2, step)
    rows = dict(uid=[], movie=[], centre=[], rot=[], tilt=[], psi=[], half=[])
    truth, frames = {}, {}
    uid0 = 1000
    fy = torch.fft.fftfreq(bi, d=1.0 / bi, device=dev)[:, None] / (bi * apix)
    fx = torch.arange(bi // 2 + 1, device=dev)[None] / (bi * apix)
    for mid in mids:
        xy_px = np.round(np.stack(np.meshgrid(cs, cs), -1).reshape(-1, 2) + rng.uniform(-6, 6, (len(cs) ** 2, 2)))
        N = len(xy_px)
        xy_a = xy_px * apix
        d = prior_motion(xy_a, n, bm.Hyper(0.3, div, 0.25), s0=0.3, seed=seed + mid)
        truth[mid] = d
        rot, tilt, psi = rng.uniform(-180, 180, N), np.degrees(np.arccos(rng.uniform(-1, 1, N))), rng.uniform(-180, 180, N)
        A = euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi)).float().to(dev)
        Pj = bv.project(A)                                                               # (N, bi, bh)
        fr = torch.zeros((n, mic_px, mic_px), device=dev)
        for f in range(n):
            dt = torch.as_tensor(d[:, f], dtype=torch.float32, device=dev)
            ph = torch.exp(-2j * math.pi * (fx * dt[:, 0, None, None] + fy * dt[:, 1, None, None]))
            im = torch.fft.irfft2(Pj * ph, s=(bi, bi), norm="forward")                  # centred at bi // 2, moved by d
            for q in range(N):
                x0, y0 = int(xy_px[q, 0]) - bi // 2, int(xy_px[q, 1]) - bi // 2
                fr[f, y0:y0 + bi, x0:x0 + bi] += im[q]
        fr += noise * torch.randn(fr.shape, generator=torch.Generator().manual_seed(seed + 7 * mid)).to(dev)
        frames[mid] = torch.fft.rfft2(fr, norm="forward")
        rows["uid"] += list(range(uid0, uid0 + N))
        uid0 += N
        rows["movie"] += [mid] * N
        rows["centre"].append(xy_a)
        rows["rot"].append(rot)
        rows["tilt"].append(tilt)
        rows["psi"].append(psi)
        rows["half"].append(np.arange(N) % 2)
    rot, tilt, psi = (np.concatenate(rows[k_]) for k_ in ("rot", "tilt", "psi"))
    cen = np.concatenate(rows["centre"])
    Pd = dict(particles_job="x", uid=np.asarray(rows["uid"], np.int64), movie=np.asarray(rows["movie"], np.int64),
              centre=cen, pick=cen.copy(), half=np.concatenate(rows["half"]), ctf=torch.zeros((len(cen), 6)),
              A=euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi)).float(),
              optics=Optics(300.0, 2.7, 0.1, no_ctf=True), per_particle_ctf=False, optics_fit=None,
              pose=(rot, tilt, psi), xy_ex=cen.copy())
    rj = p.new_job("Refine3D", dict(), [])
    ex = p.new_job("Extract", dict(), [])
    patches = dict(_particles=lambda project, job, log=None: {k_: (v_.clone() if torch.is_tensor(v_) else v_)
                                                              for k_, v_ in Pd.items()},
                   _half_maps=lambda *a, **kw: [bv, bv],
                   _movie_frames=lambda project, mc_, mid, fr=None, job=None, log=None, **kw: po._Frames(
                       frames[int(mid)].clone(), np.zeros((n, 2), np.float32), None, apix),
                   tracks_figure=lambda *a, **kw: None)
    params = dict(refine=rj.id, particles=ex.id, micrographs=mc.id, box=bi, out_apix=apix, particle_a=0.7 * bi * apix,
                  dark=False, max_res_a=5.0, min_resolution_a=0.0)
    return p, params, truth, patches, Pd


def test_run_polish_bayesian_end_to_end(tmp_path, monkeypatch):
    """Polish on synthetic movies, motion tracks vs bayesian (hyperparameters fitted): the bayesian trajectories written
    per particle are closer to the known motion than the tracks; the summary holds the fitted hyperparameters, the
    held-out scores and the stage times; the polished particles are written."""
    from celeris import polish as po
    p, params, truth, patches, Pd = _synthetic_project(tmp_path)
    for k, v in patches.items():
        monkeypatch.setattr(po, k, v)
    err = {}
    for motion in ("tracks", "bayesian"):
        j = p.new_job("Polish", dict(params, motion=motion, stats_movies=10, batch=16, bayes_refit_weights=True), [])
        summ = po.run_polish(p, j, log=lambda *a: None)
        t = p.table(j, "particles").read()
        assert len(t["uid"]) == len(Pd["uid"])
        e = []
        for mid, d in truth.items():
            sel = np.flatnonzero(np.asarray(t["movie"]) == mid)
            o = sel[np.argsort(np.asarray(t["uid"])[sel])]                # uid order = the synthetic rows' order
            C = np.stack([np.stack([np.asarray(t[f"track_c{k}{ax}"])[o] for ax in "xy"], -1) for k in range(3)], 1)
            got = np.einsum("nk,pkx->pnx", fw.basis(d.shape[1], "cpu").numpy(), C)
            if motion == "bayesian":
                z = np.load(os.path.join(j.data_path, "tracks", p.movie(mid)["stem"] + ".npz"))
                oz = np.argsort(z["uid"])
                assert np.array_equal(z["uid"][oz], np.asarray(t["uid"])[o])
                got = z["d"][oz]
            e.append(got - d)
        e = np.concatenate(e)
        err[motion] = float(np.sqrt((e ** 2).sum(-1).mean()))
        assert summ["motion"] == motion and summ["seconds"] > 0
    b = summ["bayes"]
    assert b["fitted"] and b["chosen"] == "search" and set(b["hyper"]) == {"sigma_vel", "sigma_div", "sigma_acc"}
    assert b["cv_gain"]["best"] >= b["cv_gain"]["start"] and len(b["frame_B_rel_aligned"]) == len(b["frame_scale_aligned"])
    assert os.path.isfile(j.out("bayes.png"))
    size = float(np.sqrt((np.concatenate(list(truth.values())) ** 2).sum(-1).mean()))
    print("end to end rms error (A):", err, "motion", round(size, 3), "fitted", b["hyper"], b["chosen"])
    assert err["bayesian"] < 0.9 * err["tracks"] and err["bayesian"] < 0.8 * size, (err, size, b["hyper"])
