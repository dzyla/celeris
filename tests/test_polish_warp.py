# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish's frame warp (framewarp.py), on synthetic particles with known displacements (runs on the CPU): correlation
surfaces equal the phase ramps they tabulate; a known field comes back within a stated error; no field stays exactly
zero; noise and shuffled positions gain nothing; a half set's field does not see the other half; a weak particle's
track borrows from the field."""
import math

import numpy as np
import pytest
import torch

from celeris import framewarp as fw
from celeris import gpu

BOX, APIX = 48, 1.5
BOX_A = BOX * APIX
SHAPE = (3000, 3000)


def _k(dev):
    rows, cols, ky, kx = fw.rectangle(BOX, BOX_A, 4.0, dev)
    band = (ky[:, None] ** 2 + kx[None] ** 2) <= (1 / 4.0) ** 2
    return ky, kx, band


def _terms(field, N=400, n=8, noise=4.0, seed=0, shuffle=False, half=None, xy=None, signal=1.0, step=0.5, empty=False):
    """Spectra of N particles with displacement field(x, y, frame) (Å): X = r exp(-2 pi i k.d) + noise, surfaces with
    wl = 1 / noise^2 x 2 (Polish's weights for amplitude 1), positions xy uniform over the micrograph."""
    dev = torch.device(gpu.default())
    g = torch.Generator(device="cpu").manual_seed(seed)
    ky, kx, band = _k(dev)
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, SHAPE[0], (N, 2)) if xy is None else xy
    half = (np.arange(N) % 2) if half is None else half
    d = torch.as_tensor(field(xy, n), dtype=torch.float32, device=dev)                 # (N, n, 2)
    Ky, Kx = len(ky), len(kx)
    ref = (torch.randn((N, Ky, Kx), generator=g) + 1j * torch.randn((N, Ky, Kx), generator=g)).to(dev)
    ref = ref * band[None] * signal
    ph = 2 * math.pi * (d[..., 0, None, None] * kx[None, None, None] + d[..., 1, None, None] * ky[None, None, :, None])
    X = ref[:, None] * torch.exp(-1j * ph)
    X = X * (not empty) + noise * (torch.randn(X.shape, generator=g) + 1j * torch.randn(X.shape, generator=g)).to(dev) * band[None, None]
    wl = 2.0 / (2 * noise * noise)                                                       # a / s2 x hw
    G = X * ref.conj()[:, None] * wl
    grid = fw.surface_grid(6.0, step, dev)
    S = fw.surfaces(G, ky, kx, grid)
    P = (ref.abs() ** 2).sum((1, 2)) * n * wl
    pos = xy if not shuffle else xy[rng.permutation(N)]
    return fw.FrameTerms(S, grid, pos, SHAPE, half, P), d.cpu().numpy(), (G, ky, kx)


def _field3(xy, n, amp=1.5):
    """A 3 x 3-representable bend: drift growing over the movie, opposite at the micrograph's corners."""
    u = xy / SHAPE[0] - 0.5
    t = (np.arange(n) / (n - 1) - 0.5)[None, :]
    dx = amp * (2 * u[:, None, 0]) * t * 2 + 0.6 * (4 * u[:, None, 1] ** 2 - 1 / 3)
    dy = -amp * (2 * u[:, None, 1]) * t * 2
    return np.stack([dx, dy], -1)


def _zero(xy, n):
    return np.zeros((len(xy), n, 2))


def test_surfaces_are_the_phase_ramps():
    """Bicubic reads of a surface against the exact sum of phase ramps at random shifts: within 1 % of the surface's
    range at worst (the grid: 1/8 of the finest period, as Polish's)."""
    tt, _, (G, ky, kx) = _terms(_zero, N=20, n=4, noise=1.0)
    dev = G.device
    d = torch.as_tensor(np.random.default_rng(1).uniform(-4, 4, (20, 4, 2)), dtype=torch.float32, device=dev)
    ph = 2 * math.pi * (d[..., 0, None, None] * kx[None, None, None] + d[..., 1, None, None] * ky[None, None, :, None])
    exact = (G * torch.exp(1j * ph)).real.sum((2, 3))
    got = tt.cross(d)
    spread = float(tt.S.amax((2, 3)).mean() - tt.S.amin((2, 3)).mean())
    assert float((exact - got).abs().max()) < 0.02 * spread        # white spectra up to the band's edge: the worst case
    assert float((exact - got).pow(2).mean().sqrt()) < 0.006 * spread


def test_known_field_recovered_and_grid_chosen():
    """400 particles: the field back within 0.2 Å rms (true rms ~1 Å), on a grid finer than one shift."""
    tt, d, _ = _terms(_field3, N=400, n=8, noise=4.0)
    fields = fw.fit_fields(tt, per_half=True, seed=0, max_grid=3, knots=3, sigma_a=3.0, folds=3)
    assert all(f["n"] >= 2 for f in fields.values()), {h: f["gains"] for h, f in fields.items()}
    got = fw.displacements(tt, fields)
    err = np.sqrt(((got - d) ** 2).sum(-1).mean())
    rms = np.sqrt((d ** 2).sum(-1).mean())
    assert rms > 0.8
    assert err < 0.2, (err, rms)


def test_zero_field_stays_zero():
    """Particles exactly where the motion correction puts them: the fields fitted are tiny or none (below 0.1 Å rms), and
    no gain on the left-out particles beyond a few nats."""
    tt, _, _ = _terms(_zero, N=400, n=8, noise=4.0)
    fields = fw.fit_fields(tt, per_half=True, seed=0, max_grid=3, knots=3, sigma_a=2.0)
    got = fw.displacements(tt, fields)
    assert np.sqrt((got ** 2).sum(-1).mean()) < 0.1
    assert all(f["n"] <= 1 for f in fields.values()), {h: f["gains"] for h, f in fields.items()}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_gains_nothing(seed):
    """Frames of pure noise under the reference: whatever is kept on a chance positive gain is small against the gain of
    a real field of the same size (a few nats vs thousands)."""
    tt, _, _ = _terms(_zero, N=300, n=8, noise=4.0, seed=seed, empty=True)
    fields = fw.fit_fields(tt, per_half=True, seed=seed, max_grid=3, knots=3, sigma_a=2.0)
    real, _, _ = _terms(_field3, N=300, n=8, noise=4.0, seed=seed)
    ref = fw.fit_fields(real, per_half=True, seed=seed, max_grid=3, knots=3, sigma_a=2.0)
    g_null = sum(f.get("heldout_gain", 0.0) for f in fields.values())
    g_real = sum(f.get("heldout_gain", 0.0) for f in ref.values())
    assert g_real > 100
    assert g_null < 0.1 * g_real, (g_null, g_real)


def test_shuffled_positions_lose_the_spatial_field():
    """The same particles with their positions shuffled: the field's spatial part cannot be found any more (left-out
    gain of the 2 x 2 and 3 x 3 grids vanishes against the true positions')."""
    def spatial(xy, n):
        u = xy / SHAPE[0] - 0.5
        return np.repeat(np.stack([3 * u[:, 0], -3 * u[:, 1]], -1)[:, None], n, axis=1)
    tt, _, _ = _terms(spatial, N=400, n=8, noise=4.0, seed=3)
    true = fw.select_field(tt, np.arange(400), max_grid=2, knots=1, sigma_a=3.0, seed=0)
    sh, _, _ = _terms(spatial, N=400, n=8, noise=4.0, seed=3, shuffle=True)
    null = fw.select_field(sh, np.arange(400), max_grid=2, knots=1, sigma_a=3.0, seed=0)
    assert true["n"] == 2
    assert true["gains"][(2, 1)] > 20 * max(1.0, null["gains"].get((2, 1), 0.0)), (true["gains"], null["gains"])
    assert null["n"] <= 1 or null["gains"][(2, 1)] < 0.05 * true["gains"][(2, 1)]


def test_half_field_ignores_the_other_half():
    """Per half: half 0's field is the same to the last bit whatever half 1's data hold."""
    tt, _, _ = _terms(_field3, N=200, n=6, noise=4.0)
    f0 = fw.fit_fields(tt, per_half=True, seed=0, max_grid=2, knots=3)[0]
    other = torch.as_tensor(tt.half == 1, device=tt.S.device)
    S2 = tt.S.clone()
    S2[other] = torch.flip(S2[other], (2, 3)) * 0.5
    tt2 = fw.FrameTerms(S2, tt.g, tt.xy, tt.shape, tt.half, tt.P)
    g0 = fw.fit_fields(tt2, per_half=True, seed=0, max_grid=2, knots=3)[0]
    assert f0["n"] == g0["n"]
    assert np.array_equal(f0["V"], g0["V"])


def test_regrid_coarse_to_fine_is_exact():
    V = np.random.default_rng(0).normal(0, 1, (4, 3, 2))             # 2 x 2 nodes, 3 knots
    W = fw.regrid(V, 2, 3, 3, 5, SHAPE)
    xy = np.random.default_rng(1).uniform(0, SHAPE[0], (50, 2))
    a = fw.field_values(V, 2, 3, xy, SHAPE, 9)
    b = fw.field_values(W, 3, 5, xy, SHAPE, 9)
    # the spatial part (linear) is reproduced exactly; time: a 5-knot spline through a 3-knot spline's values is close
    assert np.abs(a - b).max() < 0.05 * np.abs(a).max()
    assert np.abs(fw.regrid(V, 2, 3, 3, 3, SHAPE) - fw.regrid(fw.regrid(V, 2, 3, 3, 3, SHAPE), 3, 3, 3, 3, SHAPE)).max() < 1e-9


def test_weak_particles_borrow_from_the_field():
    """Weak particles (high noise) with a shared field: tracks about the fitted field are closer to the truth than the
    same tracks alone, which only have their own data and a prior centred on zero."""
    tt, d, _ = _terms(_field3, N=400, n=8, noise=25.0, seed=5)
    fields = fw.fit_fields(tt, per_half=False, seed=0, max_grid=3, knots=3, sigma_a=3.0)
    d_f = fw.displacements(tt, fields)
    Bs = fw.basis(tt.n, "cpu").numpy()
    with_field = d_f + np.einsum("nk,bkx->bnx", Bs, fw.fit_tracks(tt, d_f, [0.5, 1.0, 2.0]).numpy())
    alone = np.einsum("nk,bkx->bnx", Bs, fw.fit_tracks(tt, np.zeros_like(d_f), [1.0, 2.0, 4.0]).numpy())
    e_f = np.sqrt(((with_field - d) ** 2).sum(-1).mean())
    e_a = np.sqrt(((alone - d) ** 2).sum(-1).mean())
    assert e_f < 0.8 * e_a, (e_f, e_a)


def test_polish_settings_default_off():
    from celeris.polish import PolishSettings
    assert PolishSettings().warp is False


def test_joint_fit_recovers_pose_defocus_and_field():
    """A reference r + q D (q the particle's small pose / defocus change, D known) displaced by a field: the joint fit gets
    back q and the field, and with q = 0 leaves q at the prior's zero within its noise."""
    dev = torch.device(gpu.default())
    ky, kx, band = _k(dev)
    wl_q = []
    for strength in (1.0, 0.0):
        tt, d, _ = _terms(_field3, N=240, noise=1.0, seed=3)
        g = torch.Generator().manual_seed(5)
        N, n, Ky, Kx = tt.N, tt.n, len(ky), len(kx)
        r = (torch.randn((N, Ky, Kx), generator=g) + 1j * torch.randn((N, Ky, Kx), generator=g)).to(dev) * band[None]
        D = (torch.randn((N, 4, Ky, Kx), generator=g) + 1j * torch.randn((N, 4, Ky, Kx), generator=g)).to(dev) * band[None, None] * 0.4
        q = strength * 0.6 * torch.randn((N, 4), generator=g).to(dev)
        ph = 2 * math.pi * (torch.as_tensor(d, device=dev)[..., 0, None, None] * kx[None, None, None]
                            + torch.as_tensor(d, device=dev)[..., 1, None, None] * ky[None, None, :, None])
        true = r + (q[:, :, None, None] * D).sum(1)
        X = true[:, None] * torch.exp(-1j * ph)
        X = X + (torch.randn(X.shape, generator=g) + 1j * torch.randn(X.shape, generator=g)).to(dev) * band[None, None]
        w = 1.0
        grid = tt.g
        S0 = fw.surfaces(X * r.conj()[:, None] * w, ky, kx, grid)
        Si = torch.stack([fw.surfaces(X * D[:, i].conj()[:, None] * w, ky, kx, grid) for i in range(4)], 1)
        P0 = (r.abs() ** 2).sum((1, 2)) * n * w
        Q = ((r[:, None].conj() * D).real).sum((2, 3)) * n * w
        Rm = torch.einsum("bikl,bjkl->bij", D.conj(), D).real * n * w
        t2 = fw.FrameTerms(S0, grid, tt.xy, tt.shape, tt.half, P0)
        jt = fw.JointTerms(t2, Si, Q, Rm)
        sel = np.arange(N)
        f = fw.select_field(t2, sel, max_grid=3, knots=3, sigma_a=2.0, folds=2)
        V, c, qf = fw.fit_joint(jt, f["V"], f["n"], f["T"], sel, (1.0, 1.0, 1.0), sigma_rot=2.0, sigma_df=2.0, iters=300)
        wl_q.append((q.cpu(), qf))
        if strength:
            dd = fw.field_values(V, f["n"], f["T"], tt.xy, tt.shape, n) + np.einsum("nk,bkx->bnx", fw.basis(n, "cpu").numpy(), c.numpy())
            assert np.sqrt(((dd - d) ** 2).sum(-1).mean()) < 0.5
            assert float(((qf - q.cpu()) ** 2).mean().sqrt()) < 0.25 * float(q.std())
    assert float(wl_q[1][1].std()) < 0.3 * float(wl_q[0][0].std())


def test_rotvec_matrix():
    v = torch.tensor([[0.0, 0.0, math.radians(30.0)]], dtype=torch.float64)
    R = fw.rotvec_matrix(v)[0]
    assert abs(float(R[0, 0]) - math.cos(math.radians(30))) < 1e-9
    assert abs(float(torch.linalg.det(R)) - 1) < 1e-9
    assert float(fw.rotvec_matrix(v)[0, 1, 0]) > 0
