# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The covariance solver of Modes3D (celeris/covmodes.py) on small simulated particles, on the CPU in seconds
(CELERIS_DEVICE=cpu; a GPU is used when there is one).

Checks: the differentiable spectrum of a stack equals abinitio.Volume.set_real's; the line search's quartic at alpha = 0
equals the loss of the gradient pass, and the gradient matches a finite difference of that quartic; a domain moving
with a uniform parameter is found (|r(z_1, u)| > 0.9) with the modes.solve output contract; particles without motion
give modes that do not reproduce between halves.

    CELERIS_DEVICE=cpu pytest -q tests/test_covmodes.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import covmodes as cm
from celeris import gpu
from celeris import modes as md
from celeris.engine import Optics, ctf_2d, freqs, ft_resize

BOX, APIX = 32, 8.0
_r = np.random.default_rng(3)
BASE = [tuple(_r.uniform(-6.5, 6.5, 3)) + (_r.uniform(1.0, 1.8), _r.uniform(0.6, 1.2)) for _ in range(10)]
DOMAIN = [(8.5, 1.0, 0.0, 1.5, 1.2), (7.5, -2.0, 1.5, 1.3, 1.0)]
MOVE = torch.tensor([0.0, 3.0, 0.0])          # px at u = 1 (24 A)


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _simulate(u: torch.Tensor, seed: int = 4, noise: float = 1.0):
    dev, n = gpu.default(), len(u)
    g = torch.Generator().manual_seed(seed)
    Vb, Vd = ab.Volume(BOX, dev), ab.Volume(BOX, dev)
    Vb.set_real(_volume(BASE).to(dev))
    Vd.set_real(_volume(DOMAIN).to(dev))
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 8.0
    df = 10000 + 15000 * torch.rand(n, generator=g)
    ctf_p = torch.stack([df, df * 1.02, torch.rand(n, generator=g) * 180, torch.zeros(n), torch.zeros(n),
                         torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    AA, tt = A.to(dev), t.to(dev)
    e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
    dd = ((A @ MOVE)[:, :2] * u[:, None]).to(dev)
    ramp = torch.exp(-2j * np.pi / BOX * (fx[None, None, :] * dd[:, 0, None, None] + fy[None, :, None] * dd[:, 1, None, None]))
    data = (Vb.project(AA) + Vd.project(AA) * ramp) * ctf_2d(ctf_p.to(dev), optics, fy, fx, box_a) * e_t
    img = torch.fft.irfft2(data, s=(BOX, BOX), norm="forward")
    img = img / img.std() + noise * torch.randn(img.shape, generator=g).to(dev)
    data = torch.fft.rfft2(img, norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, optics=optics, ctf_p=ctf_p, bmax=BOX, N=n,
                          p=SimpleNamespace(diameter_a=200.0))
    clf._fetch = lambda j, dv, b: ft_resize(data[j.to(dv)], b)
    return clf, A, t


def test_spectrum_matches_volume():
    dev = gpu.default()
    v = torch.randn(2, 16, 16, 16, device=dev)
    for pad, gc in ((2, True), (1, False)):
        st = cm.ft_stack(v, 16 * pad, gc)
        for c in range(2):
            V = ab.Volume(16, dev, pad=pad, grid_correct=gc)
            V.set_real(v[c])
            assert torch.allclose(st[2 * c:2 * c + 2], V.ft, atol=1e-4 * float(V.ft.abs().max())), (pad, gc)


def test_half_grid_slices_match_full_grid():
    """The solver's half-grid spectra (ft_half) and their slices (slices / slices_adjoint) give the full grid's
    numbers: ft_stack's spectra sampled by grid_sample at Volume._coords, values and gradients with respect to the
    maps."""
    import torch.nn.functional as F
    dev = gpu.default()
    b, C, n = 16, 3, 5
    torch.manual_seed(0)
    U = torch.randn(C, b, b, b, device=dev)
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    for pad, gc in ((2, True), (1, True)):
        V0 = ab.Volume(b, dev, pad=pad, grid_correct=gc)
        G = V0.G
        fy, fx = freqs(b, dev)
        band = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) <= b / 2 - 2
        band &= ~((fx[None, :] == 0) & (fy[:, None] < 0))
        P = int(band.sum())
        kx = fx[None, :].expand(b, -1)[band].float() * pad
        ky = fy[:, None].expand(-1, len(fx))[band].float() * pad
        w = torch.rand(n, P, device=dev)
        R = torch.randn(n, C, 2 * P, device=dev)
        U1 = U.clone().requires_grad_(True)
        ft = cm.ft_stack(U1, G, gc)
        q = V0._coords(A, band)
        g = ((q + G // 2 + 0.5) / G * 2 - 1).reshape(1, n, P, 1, 3)
        s = F.grid_sample(ft[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        s = s.reshape(C, 2, n, P).permute(2, 0, 3, 1) * w[:, None, :, None]          # (n, C, P, 2)
        ref = s.reshape(n, C, 2 * P)
        (ref * R).sum().backward()
        U2 = U.clone().requires_grad_(True)
        fth = cm.ft_half(U2, G, gc)
        out = cm.slices(fth.detach(), A, kx, ky, w)
        assert float((out - ref.detach()).abs().max()) < 1e-4 * float(ref.abs().max()), pad
        gh = cm.slices_adjoint(torch.zeros_like(fth), R, A, kx, ky, w)
        fth.backward(gh)
        assert torch.allclose(U2.grad, U1.grad, atol=1e-4 * float(U1.grad.abs().max())), pad


def test_quartic_min():
    c = np.array([3.0, -4.0, 0.5, 0.0, 1.0])        # 3 - 4 a + 0.5 a^2 + a^4
    a = cm.quartic_min(c)
    grid = np.linspace(0, 3, 30001)
    assert abs(a - grid[np.argmin(np.polyval(c[::-1], grid))]) < 1e-3


def test_continuous_motion_and_contract():
    n = 1500
    u = torch.rand(n, generator=torch.Generator().manual_seed(1)) * 2 - 1
    clf, A, t = _simulate(u)
    res = md.solve(clf, torch.arange(n), A, t, n_comp=2, filter_res_a=20.0, n_iter=6, log=lambda *a: None,
                   method="covariance")
    for k in ("mean", "basis", "sd", "z", "z_var", "scale", "mask", "b", "apix", "box_a", "mean_norm", "history",
              "sigma2", "band_a", "seconds"):
        assert k in res, k
    assert res["basis"].shape == (2, BOX, BOX, BOX) and res["z"].shape == (n, 2) and res["z_var"].shape == (n, 2)
    nrm = res["basis"].reshape(2, -1).norm(dim=1)
    assert torch.allclose(nrm.cpu(), torch.ones(2), atol=1e-4)
    assert float(res["sd"][0]) >= float(res["sd"][1]) > 0
    # each step lowers the loss, and in the plain stage (its objective does not depend on the noise estimate) the line
    # search's polynomial after a step is the next gradient pass's loss at the same point
    h = res["history"]
    assert h and all(e["loss_after"] <= e["loss"] + 1e-6 * abs(e["loss"]) for e in h), h
    pl = [e for e in h if e["stage"] == "plain"]
    assert all(abs(pl[i + 1]["loss"] - pl[i]["loss_after"]) < 1e-3 * abs(pl[i]["loss"]) for i in range(len(pl) - 1)), pl
    z = res["z"].numpy()
    r = abs(np.corrcoef(z[:, 0], u.numpy())[0, 1])
    print(f"covariance, continuous: |r(z1, u)| {r:.3f}, z sd {z.std(0).round(3)}, steps {len(h)}")
    assert r > 0.9, r
    assert z[:, 0].std() < 1.1                    # posterior means under N(0, 1): var(E[z]) <= 1


def test_noise_only_halves():
    n = 1500
    clf, A, t = _simulate(torch.zeros(n), seed=6)
    h0, h1 = torch.arange(0, n, 2), torch.arange(1, n, 2)
    kw = dict(n_comp=2, filter_res_a=20.0, n_iter=6, log=lambda *a: None, method="covariance")
    r0 = md.solve(clf, h0, A[h0], t[h0], seed=1, **kw)
    r1 = md.solve(clf, h1, A[h1], t[h1], seed=2, mask=r0["mask"], **kw)
    c = md.compare_bases(r0["basis"], r1["basis"])
    print(f"covariance, no motion: halves |cc| {c['cc']}")
    assert max(c["cc"]) < 0.4, c


if __name__ == "__main__":
    pytest.main([__file__, "-q", "-s"])


def test_modes3d_job_contract(tmp_path):
    """A whole Modes3D job with method covariance on a small project (noise particles at random poses, as
    tests/test_modecheck.py builds it): the job finishes and writes what ModeMaps, the explorer and StatePathway
    read - mean / mask / mode maps, per-mode summary with half |cc|, per-particle mode_k, mode_k_sd, mode_k_half(_sd)."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    rng = np.random.default_rng(5)
    nm, per = 20, 15
    files = []
    for i in range(nm):
        f = tmp_path / "mov" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mcj = pl.motion_job(prj, imp, pl.MotionSettings(apix=2.0, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mcj, mid, mcj.per_movie("Micrographs", prj.movie(mid), ".mrc"), 2.0, (1024, 1024),
                           pp.CTFFit(15000.0, 14000.0, 30.0, 4.0, 1.0, {}))
    prj.set_status(mcj, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mcj.id, box=24, out_apix=4.0, box_a_used=96.0, particle_a=60.0,
                                     dark=False, picks=0), [mcj], "ex")
    vol = torch.as_tensor(_volume([(0.0, 0.0, 0.0, 2.0, 1.0), (3.0, 1.0, 0.0, 1.5, 0.8)], 24))
    uids, movie = [], []
    for k, mid in enumerate(mids):
        xy = np.stack([np.arange(per) * 30.0 + 50, np.full(per, 400.0)], 1)
        img = (vol.sum(0)[None].numpy() + rng.normal(size=(per, 24, 24))).astype(np.float32)
        uids.append(prj.add_particles(ex, mid, xy, img, 4.0, columns=dict(score=rng.normal(size=per))))
        movie += [mid] * per
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=nm * per, box=24))
    uid, movie = np.concatenate(uids), np.asarray(movie)
    n = len(uid)
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses")
    prj.table(ref, "particles").write(dict(uid=uid, rot=np.zeros(n, np.float32), tilt=np.zeros(n, np.float32),
                                           psi=np.zeros(n, np.float32), shift_x_a=np.zeros(n, np.float32),
                                           shift_y_a=np.zeros(n, np.float32),
                                           half=(np.arange(n) % 2).astype(np.uint8)), movie)
    prj.set_status(ref, "finished", dict(particles=n))
    s = md.Modes3DSettings(n_modes=2, filter_res_a=16.0, method="covariance", n_iter=3, n_frames=3, diameter_a=60.0)
    job = md.modes3d_job(prj, ex, ref, None, s)
    summ = md.run_modes3d(prj, job, log=lambda *a: None)
    assert summ["method"] == "covariance" and summ["n_modes"] == 2 and len(summ["modes"]) == 2
    assert all(m["half_cc"] is not None and m["sd"] > 0 for m in summ["modes"])
    t = prj.table(prj.job(job.id), "particles").read()
    for c in ("mode_1", "mode_2", "mode_1_sd", "mode_2_sd", "mode_1_half", "mode_2_half_sd", "scale"):
        assert c in t and len(t[c]) == n and np.isfinite(np.asarray(t[c])).all(), c
    for f in ("mean.mrc", "mask.mrc", "mode_01.mrc", "mode_02.mrc"):
        assert prj.job(job.id).find(f), f
    # the split the half solves ran on is written with the coordinates: here the poses job's
    assert np.array_equal(np.asarray(t["half"])[np.argsort(t["uid"])], (np.arange(n) % 2)[np.argsort(uid)])
    # poses without half sets: Modes3D makes its own split (row_halves). mode_k_half is each particle's coordinate in
    # ITS half's model, so the landscape's half-set estimates must split the particles the same way; before the split
    # was stored the readers looked for it in the poses job, found none, and StatePathway drew another random split
    # (each of its "halves" then mixed both half models' coordinates)
    from celeris import statepath as sp
    from celeris.latent import PROVIDERS
    ref2 = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses_nohalf")
    z = np.zeros(n, np.float32)
    prj.table(ref2, "particles").write(dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z), movie)
    prj.set_status(ref2, "finished", dict(particles=n))
    job2 = md.modes3d_job(prj, ex, ref2, None, s)
    prj.set_status(job2, "finished", md.modes3d(prj, job2, s, log=lambda *a: None))
    job2 = prj.job(job2.id)
    t2 = prj.table(job2, "particles").read()
    h2 = np.asarray(t2["half"], np.int64)
    assert set(np.unique(h2).tolist()) == {0, 1} and abs(int((h2 == 0).sum()) - int((h2 == 1).sum())) <= 1
    got = PROVIDERS["Modes3D"]._half(prj, job2, np.asarray(t2["uid"], np.int64))
    assert got is not None and np.array_equal(got.astype(np.int64) - 1, h2)
    C = sp.coordinates(prj, job2, sp.StatePathwaySettings(allow_unreproducible=True), log=lambda *a: None)
    assert C["zh"] is not None and np.array_equal(np.asarray(C["half"], np.int64) - 1, h2)


# ------------------------------------------------------------------------------- fixes (one test each)
def _dense_target(rho, c, nu):
    """The target of covmodes.target as a dense matrix per image: rho rho^T - (I - c c^T) N (I - c c^T)."""
    m, p = rho.shape
    N = torch.diag_embed(nu.expand(m, -1))
    Pr = torch.eye(p, dtype=rho.dtype)[None] - c[:, :, None] * c[:, None, :]
    return rho[:, :, None] * rho[:, None, :] - Pr @ N @ Pr


def _off(M):
    return M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2))


def test_weighted_objective_matches_dense():
    """The weighted objective's target in noise-scaled units holds the projector's terms (B^T c != 0
    there). obj_weighted (less its constant) and quartic_weighted against tr(E P E P) of dense matrices, E = D (T -
    B B^T) D with the diagonal out, D = N^-1/2, P = I - Y Y^T."""
    g = torch.Generator().manual_seed(3)
    m, p, K = 3, 14, 2
    d = torch.float64
    nu = 0.3 + torch.rand(p, generator=g, dtype=d)
    c = torch.randn(m, p, generator=g, dtype=d)
    c = c / c.norm(dim=1, keepdim=True)
    rho = torch.randn(m, p, generator=g, dtype=d)
    rho = rho - (rho * c).sum(1, keepdim=True) * c
    proj = lambda B: B - (B @ c[:, :, None]) * c[:, None, :]    # noqa: E731 - the modes orthogonal to c
    B1, B2, C = (proj(torch.randn(m, K, p, generator=g, dtype=d)) for _ in range(3))
    isn = torch.rsqrt(nu)
    Yt = torch.randn(m, K, p, generator=g, dtype=d) * 0.3
    T = cm.target(rho, c, nu, isn)

    def dense(Bt):
        D = torch.diag(isn)[None]
        E = _off(D @ (_dense_target(rho, c, nu) - Bt.transpose(1, 2) @ Bt) @ D)
        Pw = torch.eye(p, dtype=d)[None] - Yt.transpose(1, 2) @ Yt
        return torch.diagonal(E @ Pw @ E @ Pw, dim1=1, dim2=2).sum(1)
    f1, f2 = cm.obj_weighted(B1 * isn, T, Yt)[0], cm.obj_weighted(B2 * isn, T, Yt)[0]
    assert torch.allclose(f1 - f2, dense(B1) - dense(B2), rtol=1e-9, atol=1e-9)
    q = cm.quartic_weighted(B1 * isn, C * isn, T, Yt)
    for al in (0.3, -1.7, 2.5):
        lhs = q[:, 1] * al + q[:, 2] * al ** 2 + q[:, 3] * al ** 3 + q[:, 4] * al ** 4
        assert torch.allclose(lhs, dense(B1 - al * C) - dense(B1), rtol=1e-8, atol=1e-8)
    # the plain objective too (unscaled units, its own target)
    Tp = cm.target(rho, c, nu)

    def dense_plain(Bt):
        E = _off(_dense_target(rho, c, nu) - Bt.transpose(1, 2) @ Bt)
        return (E * E).sum((1, 2))
    assert torch.allclose(cm.obj_plain(B1, Tp)[0] - cm.obj_plain(B2, Tp)[0], dense_plain(B1) - dense_plain(B2),
                          rtol=1e-9, atol=1e-9)
    qp = cm.quartic_plain(B1, C, Tp)
    lhs = qp[:, 1] * 0.7 + qp[:, 2] * 0.49 + qp[:, 3] * 0.343 + qp[:, 4] * 0.2401
    assert torch.allclose(lhs, dense_plain(B1 - 0.7 * C) - dense_plain(B1), rtol=1e-8, atol=1e-8)
    # the weighted and plain objectives' gradients written out (weighted_grad, plain_grad) = autograd's, and the
    # start's quadratic form
    Bg = (B1 * isn).clone().requires_grad_(True)
    cm.obj_weighted(Bg, T, Yt)[0].sum().backward()
    f, _, gB = cm.weighted_grad(B1 * isn, T, Yt)
    assert torch.allclose(gB, Bg.grad, rtol=1e-9, atol=1e-9)
    Bg = B1.clone().requires_grad_(True)
    cm.obj_plain(Bg, Tp)[0].sum().backward()
    f, Gm, gB = cm.plain_grad(B1, Tp)
    assert torch.allclose(f, cm.obj_plain(B1, Tp)[0], rtol=1e-10) and torch.allclose(gB, Bg.grad, rtol=1e-9, atol=1e-9)
    Bg = B1.clone().requires_grad_(True)
    h = -0.5 * (cm.t_contract(Bg, None, Tp)[0] - (cm.t_diag(Tp) * (Bg * Bg).sum(1)).sum(1))
    h.sum().backward()
    f, _, gB = cm.plain_grad(B1, Tp, power=True)
    assert torch.allclose(f, h.detach(), rtol=1e-10) and torch.allclose(gB, Bg.grad, rtol=1e-9, atol=1e-9)


def test_no_scale_keeps_mean_like_variation():
    """Without per-particle scales nothing is projected out, so a pure contrast change between the
    particles (amplitude 0.5-1.5 x) is the first mode, a map like the mean; with scales it is fitted out."""
    n = 1500
    clf, A, t = _simulate(torch.zeros(n), seed=9)
    amp = 0.5 + torch.rand(n, generator=torch.Generator().manual_seed(4))
    base = clf._fetch
    clf._fetch = lambda j, dv, b: base(j, dv, b) * amp[j.cpu()].to(dv)[:, None, None]
    kw = dict(n_comp=1, filter_res_a=20.0, n_iter=4, log=lambda *a: None, method="covariance")
    cc = []
    for sc in (False, True):
        r = md.solve(clf, torch.arange(n), A, t, scale=sc, **kw)
        mm = (r["mean"] * r["mask"]).reshape(-1)
        u = (r["basis"][0] * r["mask"]).reshape(-1)
        cc.append(abs(float((mm @ u) / (mm.norm() * u.norm()))))
        if not sc:
            ra = abs(np.corrcoef(r["z"][:, 0].numpy(), amp.numpy())[0, 1])
    print(f"contrast change: mode 1 vs the mean |cc| without scales {cc[0]:.3f}, with {cc[1]:.3f}; |r(z1, a)| {ra:.3f}")
    assert cc[0] > 0.8 and ra > 0.8 and cc[1] < 0.5, (cc, ra)


def test_heldout_stop_keeps_the_best_scored():
    """Whatever ends a stage (patience, the step limit, the overlap tolerance), the solution it keeps is
    the best the held-out particles scored, the last iterate included."""
    n = 1500
    u = torch.rand(n, generator=torch.Generator().manual_seed(1)) * 2 - 1
    clf, A, t = _simulate(u)
    for n_iter in (2, 12):
        r = md.solve(clf, torch.arange(n), A, t, n_comp=2, filter_res_a=20.0, n_iter=n_iter, log=lambda *a: None,
                     method="covariance", refit=False)
        sc = r["heldout_scores"]
        for k, st in enumerate(("plain", "weighted")):
            mine = [e for e in sc if e["stage"] == st]
            assert mine, sc
            best = max(mine, key=lambda e: e["loglik"])
            assert r["steps_kept"][k] == best["steps"], (n_iter, st, r["steps_kept"], mine)
        if n_iter == 2:     # the limit ended the plain stage: its last iterate was scored too
            assert any(e["stage"] == "plain" and e["steps"] == 2 for e in sc), sc


def test_symmetry_grids_not_kept_for_backward():
    """The symmetrisation keeps no sampling grid per operator for the backward pass (recomputed), and
    its gradient is unchanged."""
    dev = gpu.default()
    ops = [S for S in ab.symmetry_ops("I").float() if not torch.allclose(S, torch.eye(3))]
    U = torch.randn(2, 20, 20, 20, device=dev, requires_grad=True)
    saved = {}                  # distinct storages kept for backward (the input U is saved by every operator's call)

    def keep(x):
        saved[x.untyped_storage().data_ptr()] = x.untyped_storage().nbytes()
        return x
    with torch.autograd.graph.saved_tensors_hooks(keep, lambda x: x):
        out = cm.symmetrize(U, ops)
    w = torch.randn_like(out)
    (out * w).sum().backward()
    g = U.grad.clone()
    grid = 20 ** 3 * 3 * 4
    assert sum(saved.values()) < 4 * grid, (sum(saved.values()), grid)      # not 59 grids (I) until backward
    U2 = U.detach().clone().requires_grad_(True)
    ref = (U2 + sum(cm._rotate_now(U2, S) for S in ops)) / (1 + len(ops))
    (ref * w).sum().backward()
    assert torch.allclose(g, U2.grad, atol=1e-5)


def test_line_subset_estimates_the_full_line_search():
    """The line search on a random subset of the particles (line_subset, scaled to all) gives nearly the modes of the
    full line search, and its predicted loss after each plain step is close to the next pass's exact loss."""
    n = 1500
    u = torch.rand(n, generator=torch.Generator().manual_seed(1)) * 2 - 1
    clf, A, t = _simulate(u)
    kw = dict(n_comp=2, filter_res_a=20.0, n_iter=6, log=lambda *a: None, method="covariance", refit=False)
    full = md.solve(clf, torch.arange(n), A, t, line_subset=0, **kw)
    sub = md.solve(clf, torch.arange(n), A, t, line_subset=500, **kw)
    E1, E2 = (r["basis"].reshape(2, -1).cpu().double() for r in (full, sub))
    ov = float((torch.linalg.svdvals(E1 @ E2.T) ** 2).mean())
    rs = [abs(np.corrcoef(r["z"][:, 0].numpy(), u.numpy())[0, 1]) for r in (full, sub)]
    pl = [e for e in sub["history"] if e["stage"] == "plain"]
    err = max(abs(pl[i + 1]["loss"] - pl[i]["loss_after"]) / abs(pl[i]["loss"] - pl[i]["loss_after"])
              for i in range(len(pl) - 1))
    print(f"line search on 500 of {n}: subspace overlap with the full one {ov:.4f}, |r(z1, u)| {rs}, "
          f"predicted decrease off by {err:.2f} of itself")
    assert ov > 0.98 and min(rs) > 0.9 and err < 0.5, (ov, rs, err)


def test_stable_eigh_near_degenerate():
    """modes.stable_eigh (both solvers' small eigen-decompositions): nearly dependent and exactly repeated directions
    give the right eigen-pairs, and NaN input raises a ValueError naming its source."""
    g = torch.Generator().manual_seed(5)
    u, v, w = (torch.randn(4000, generator=g, dtype=torch.float64) for _ in range(3))
    for M in (torch.stack([u, u + 1e-6 * v, w]), torch.stack([u, u, w, w])):
        Gm = (M @ M.T).float()
        ev, R = md.stable_eigh(Gm, "test")
        assert ev.dtype == torch.float64 and torch.all(ev[1:] >= ev[:-1])
        assert torch.allclose(R @ torch.diag(ev) @ R.T, Gm.double(), atol=1e-6 * float(Gm.abs().max()))
        assert torch.allclose(R.T @ R, torch.eye(len(Gm), dtype=torch.float64), atol=1e-9)
    # the SVD fallback (cuSOLVER / LAPACK failing): right for an indefinite matrix with eigenvalues of equal size
    import celeris.modes as mdm
    real = torch.linalg.eigh

    def fail(*a, **k):
        raise torch.linalg.LinAlgError("forced")
    mdm.torch.linalg.eigh = fail
    try:
        for M in (torch.tensor([[0.0, 1.0], [1.0, 0.0]]), torch.tensor([[2.0, 1.0, 0.0], [1.0, -3.0, 0.5], [0.0, 0.5, 1.0]])):
            ev, R = md.stable_eigh(M, "test")
            assert torch.allclose(R @ torch.diag(ev) @ R.T, M.double(), atol=1e-9), (ev, R)
            assert torch.all(ev[1:] >= ev[:-1])
    finally:
        mdm.torch.linalg.eigh = real
    bad = torch.eye(3)
    bad[0, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite values in the test"):
        md.stable_eigh(bad, "test")
