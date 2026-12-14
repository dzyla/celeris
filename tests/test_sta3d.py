# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram alignment and averaging (sta3d.py): the search grid, missing-wedge-constrained alignment
against a reference and wedge-weighted averaging, on simulated subtomograms.

    CELERIS_DEVICE=cpu pytest -q tests/test_sta3d.py

The particles are an asymmetric cluster of Gaussian blobs evaluated analytically at each particle's pose (no
interpolation in the simulation): particle i = W_i (phantom(M_i^T (x - c - t_i)) + white noise), c = the box centre
box // 2, W_i its +-60 deg wedge about y in the particle (tomogram) frame. SNR = the variance of the noise-free
particle over the box / the noise variance, before the wedge.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_ref import needs_dynamo, run  # noqa: E402

from celeris import dynamo_io as dio  # noqa: E402
from celeris import gpu
from celeris import sta3d
from celeris import subvolumes as sv
from celeris.tomo_pick import rotate, soft_ball

BOX = 32
DEV = gpu.default()
WEDGE = sv.Wedge(1, -60.0, 60.0, 0.0, 0.0)


def blobs(seed=3, box=BOX):
    """An asymmetric particle: Gaussian blobs (centre (x, y, z) px from the box centre, sigma px, amplitude)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(10):
        out.append((rng.uniform(-6.5, 6.5, 3), rng.uniform(1.3, 2.2), rng.uniform(0.6, 1.0)))
    for _ in range(14):                                   # finer detail: what pins the angles
        out.append((rng.uniform(-8, 8, 3), rng.uniform(0.8, 1.1), rng.uniform(0.5, 0.9)))
    return out


def render(bl, M=None, t=None, box=BOX):
    """The particle at pose M (reference -> particle, x y z) with its centre at box // 2 + t (px, x y z): a reference
    point r sits at c + t + M r. Returns (z, y, x) float32."""
    M = np.eye(3) if M is None else np.asarray(M, np.float64)
    t = np.zeros(3) if t is None else np.asarray(t, np.float64)
    r = np.arange(box) - box // 2
    Z, Y, X = np.meshgrid(r, r, r, indexing="ij")
    v = np.zeros((box,) * 3)
    for c, s, a in bl:
        p = t + M @ c
        v += a * np.exp(-((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2) / (2 * s * s))
    return v.astype(np.float32)


def random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def axis_angle(axis, deg):
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = math.radians(deg)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def angle_deg(A, B):
    """Angle (deg) of the rotation between A and B, each (n, 3, 3)."""
    tr = np.einsum("nij,nij->n", np.asarray(A), np.asarray(B))
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def simulate(n, snr=None, seed=0, max_shift=2.0, wedge=WEDGE, bl=None):
    """n particles (n, b, b, b) float32 at random poses and shifts (uniform in +-max_shift px per axis)."""
    rng = np.random.default_rng(seed)
    bl = blobs() if bl is None else bl
    M = random_rotations(n, rng)
    t = rng.uniform(-max_shift, max_shift, (n, 3))
    W = sv.wedge_mask(wedge, BOX, None, "cpu")
    out = np.empty((n, BOX, BOX, BOX), np.float32)
    for i in range(n):
        v = render(bl, M[i], t[i])
        if snr:
            v = v + rng.normal(0, math.sqrt(v.var() / snr), v.shape).astype(np.float32)
        out[i] = torch.fft.irfftn(torch.fft.rfftn(torch.as_tensor(v)) * W, s=(BOX,) * 3).numpy()
    return torch.as_tensor(out), M, t


def cc(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / math.sqrt((a @ a) * (b @ b)))


# ------------------------------------------------------------------------------------------------ the search grid
def test_search_grid_counts():
    assert len(sta3d.search_grid(sta3d.Round(cone_range=0, inplane_range=0), 0)) == 1
    r = sta3d.Round(cone_range=30, cone_sampling=10, inplane_range=0, inplane_sampling=5, refine=2, refine_factor=2)
    g = sta3d.search_grid(r, 0)
    assert np.allclose(np.einsum("kij,kil->kjl", g, g), np.eye(3), atol=1e-9)        # rotations
    ax = g[:, :, 2]                                                                   # the reference z axis turned
    assert len(np.unique(np.round(ax, 9), axis=0)) == len(ax)
    tilt = np.degrees(np.arccos(np.clip(ax[:, 2], -1, 1)))
    assert tilt.max() <= 30 + 1e-6
    d = np.degrees(np.arccos(np.clip(ax @ ax.T, -1, 1)))
    np.fill_diagonal(d, 360)
    assert d.min(1).max() <= 10 * 1.2                                                 # largest neighbour gap
    lv = r.level(1)
    assert lv.cone_range == 20 and lv.cone_sampling == 5
    assert r.level(2).cone_range == 10 and r.level(2).cone_sampling == 2.5
    g1 = sta3d.search_grid(r, 1)
    t1 = np.degrees(np.arccos(np.clip(g1[:, 2, 2], -1, 1)))
    assert t1.max() <= 20 + 1e-6 and len(g1) > 1
    assert r.level(1).inplane_range == 0                     # a range left at 0 stays 0 in the finer levels


def test_search_grid_inplane_and_flip():
    r = sta3d.Round(cone_range=0, inplane_range=15, inplane_sampling=5, refine=0)
    g = sta3d.search_grid(r, 0)
    psi = np.sort(np.degrees(np.arctan2(g[:, 1, 0], g[:, 0, 0])))
    assert np.allclose(psi, [-5, 0, 5])                       # Dynamo: +-range / 2 in steps (-5 0 5 for 15 / 5)
    full = sta3d.search_grid(sta3d.Round(cone_range=0, inplane_range=360, inplane_sampling=30), 0)
    assert len(full) == 12
    f = sta3d.search_grid(sta3d.Round(cone_range=0, inplane_range=0, cone_flip=True, inplane_flip=True), 0)
    assert len(f) == 4
    assert np.isclose(f[:, 2, 2], -1).sum() == 2              # the axis turned over
    # Dynamo's cone of aperture 30 deg at 10 deg (dynamo_angleincrement2list(30, 10, 0, 1)): tilts 0 and 10 only
    r30 = sta3d.Round(cone_range=30, cone_sampling=10, inplane_range=0)
    t = np.degrees(np.arccos(np.clip(sta3d.search_grid(r30, 0)[:, 2, 2], -1, 1)))
    assert np.allclose(np.unique(np.round(t, 6)), [0, 10])


@needs_dynamo
def test_search_grid_against_dynamo(tmp_path):
    """dynamo_angleincrement2list(cone_range, cone_sampling, inplane_range, inplane_sampling) about the identity: the
    same tilts and in-plane span, every Dynamo rotation within 0.6 sampling of one of ours (our rings are a little
    denser: ceil instead of Dynamo's count)."""
    cases = [(30, 10, 0, 1), (15, 5, 15, 5), (20, 5, 20, 5), (60, 10, 30, 10)]
    cmds = []
    for i, (cr, cs, ir, isp) in enumerate(cases):
        cmds += [f"a=dynamo_angleincrement2list({cr},{cs},{ir},{isp})", f"fid=fopen('g{i}.txt','w')",
                 "fprintf(fid,'%.9g %.9g %.9g\\n',transpose(a))", "fclose(fid)"]
    run(cmds, tmp_path)
    for i, (cr, cs, ir, isp) in enumerate(cases):
        a = np.loadtxt(tmp_path / f"g{i}.txt", ndmin=2)
        D = dio.dynamo_matrix(a[:, 0], a[:, 1], a[:, 2])
        G = sta3d.search_grid(sta3d.Round(cone_range=cr, cone_sampling=cs, inplane_range=ir,
                                          inplane_sampling=isp if ir else 1, refine=0), 0)
        td = np.degrees(np.arccos(np.clip(D[:, 2, 2], -1, 1)))
        tg = np.degrees(np.arccos(np.clip(G[:, 2, 2], -1, 1)))
        assert np.allclose(np.unique(np.round(td, 4)), np.unique(np.round(tg, 4)))
        near = np.array([angle_deg(np.repeat(d[None], len(G), 0), G).min() for d in D])
        print(f"cone {cr}/{cs} in-plane {ir}/{isp}: Dynamo {len(D)} rotations, ours {len(G)}; farthest {near.max():.2f} deg")
        assert near.max() <= 0.6 * max(cs, isp if ir else 0)


# ------------------------------------------------------------------------------------------------ wedges
def test_wedge_masks_batch_match_wedge_mask():
    rng = np.random.default_rng(5)
    M = random_rotations(4, rng)
    t = np.radians(np.arange(-57, 61, 3.0))
    normals = np.stack([-np.sin(t), np.zeros_like(t), np.cos(t)], 1)
    for w in (sv.Wedge(1, -54, 66, 0, 0), sv.Wedge(2, 0, 0, -40, 45), sv.Wedge(4, -50, 60, -40, 45),
              sv.Wedge(0, 0, 0, 0, 0), sv.Wedge(1, 0, 0, 0, 0, normals=normals)):
        got = sta3d.wedge_masks(w, 20, torch.as_tensor(M), "cpu")
        for i in range(len(M)):
            want = sv.wedge_mask(w, 20, M[i], "cpu")
            assert (got[i] == want).float().mean() >= (0.999 if w.normals is not None else 1.0)


def test_windowed_inverse_matches_irfftn():
    """The correlation transformed back at the window's shifts only equals irfftn's full map there (even and odd
    boxes, windows across the wrap, the whole box without a limit, other bounds on each axis)."""
    rng = np.random.default_rng(0)
    for b in (16, 15):
        a = torch.as_tensor(rng.normal(size=(2, 3, b, b, b)), dtype=torch.float32)
        X = torch.fft.rfftn(a, dim=(-3, -2, -1))
        full = torch.fft.irfftn(X, s=(b, b, b), dim=(-3, -2, -1))
        ctr = torch.tensor([[0.4, -6.7, 3.2], [-0.2, 0.1, 5.6]], dtype=torch.float64)
        whole = (np.full(3, -(b // 2)), np.full(3, b - 1 - b // 2))
        for c, lim, (lo, hi) in ((ctr, 2.0, whole), (None, None, whole),
                                 (None, None, (np.array([-3, -5, -2]), np.array([2, 4, 6])))):   # bounds per axis
            win = sta3d._window(c, lim, lo, hi, b, 2, "cpu")
            got = sta3d._inverse(X, *sta3d._rows(win, b))
            want = torch.stack([sta3d._gather(full[:, k], win, b) for k in range(3)], 1)
            assert got.shape == want.shape
            assert torch.allclose(got, want, atol=2e-5)


# ------------------------------------------------------------------------------------------------ averaging
def test_average_fills_wedge():
    sub, M, t = simulate(400, snr=None, seed=1)
    truth = render(blobs())
    halves = np.ones(400, int)
    h1, h2 = sta3d.average(sub, [WEDGE] * 400, M, t, halves, "C1", DEV)
    assert float(h2.abs().max()) == 0.0                                                # no particle in half 2
    c_all = cc(h1.cpu(), truth)
    one, _ = sta3d.average(sub[:1], [WEDGE], M[:1], t[:1], np.ones(1, int), "C1", DEV)
    c_one = cc(one.cpu(), truth)
    print(f"average of 400 cc {c_all:.4f}, one particle {c_one:.4f}")
    assert c_all > 0.98
    assert c_one < 0.9
    # on the truth's scale too (cc is blind to a uniform loss): weights in the wrong frame (W(M^T k)) read 0.30,
    # no weights 0.34, against 0.12 here (trilinear interpolation and eps)
    rel = np.linalg.norm(h1.cpu().numpy() - truth) / np.linalg.norm(truth)
    assert rel < 0.2
    # the halves split the particles; each half alone is the phantom too
    a, b = sta3d.average(sub, [WEDGE] * 400, M, t, np.arange(400) % 2 + 1, "C1", DEV)
    assert cc(a.cpu(), truth) > 0.97 and cc(b.cpu(), truth) > 0.97


@pytest.mark.parametrize("wedge", [WEDGE, sv.Wedge(1, -54, 66, 0, 0)], ids=["symmetric", "asymmetric"])
def test_average_wedge_frame(wedge):
    """Poses turned about one axis, so the wedges overlap and the weights decide what is filled: the frame of the
    weights (W(M k), not W(M^T k): cc 0.885, relative error 0.50; no weights 0.906 / 0.48) shows. The asymmetric
    wedge (-54 .. 66) also tells a tilt-sign error from the right frame."""
    rng = np.random.default_rng(3)
    n = 100
    M = np.stack([axis_angle((0.3, 0.2, 1), a) @ axis_angle((1, 0, 0), 25) for a in rng.uniform(0, 360, n)])
    t = rng.uniform(-2, 2, (n, 3))
    W = sv.wedge_mask(wedge, BOX, None, "cpu")
    sub = torch.stack([torch.fft.irfftn(torch.fft.rfftn(torch.as_tensor(render(blobs(), m, s))) * W, s=(BOX,) * 3)
                       for m, s in zip(M, t)])
    truth = render(blobs())
    h1, _ = sta3d.average(sub, [wedge] * n, M, t, np.ones(n, int), "C1", DEV)
    h1 = h1.cpu().numpy()
    assert cc(h1, truth) > 0.95
    assert np.linalg.norm(h1 - truth) / np.linalg.norm(truth) < 0.35


def test_average_symmetry_given():
    sub, M, t = simulate(60, snr=None, seed=2)
    h1, _ = sta3d.average(sub, [WEDGE] * 60, M, t, np.ones(60, int), "C4", DEV)
    turned = rotate(h1.float().cpu(), torch.as_tensor(axis_angle((0, 0, 1), 90)[None]).float())[0]
    inner = soft_ball(BOX, BOX // 2 - 3, 2)
    assert cc((h1.cpu() * inner), (turned * inner)) > 0.99
    plain, _ = sta3d.average(sub, [WEDGE] * 60, M, t, np.ones(60, int), "C1", DEV)
    t1 = rotate(plain.float().cpu(), torch.as_tensor(axis_angle((0, 0, 1), 90)[None]).float())[0]
    assert cc(plain.cpu() * inner, t1 * inner) < 0.9                                   # nothing imposed with C1


def test_average_chunks_over_operators(monkeypatch):
    """I (60 operators) with a budget of 7 particle copies: the same average as all at once (1e-5), and no chunk
    holds more copies than the budget allows."""
    n = 5
    sub, M, t = simulate(n, snr=1.0, seed=12)
    halves = np.array([1, 2, 1, 2, 1])
    full = sta3d.average(sub, [WEDGE] * n, M, t, halves, "I", DEV)
    sizes = []
    rot = sta3d._rotate_each
    monkeypatch.setattr(sta3d, "_rotate_each", lambda v, Mc, tc, o=1: sizes.append(len(v)) or rot(v, Mc, tc, o))
    budget = 7 * sta3d.COPY_BYTES * BOX ** 3
    monkeypatch.setattr(sta3d, "_budget", lambda dev: budget)
    small = sta3d.average(sub, [WEDGE] * n, M, t, halves, "I", DEV)
    assert sum(sizes) == n * 60 and max(sizes) == 7
    assert max(sizes) * sta3d.COPY_BYTES * BOX ** 3 <= budget
    for a, b in zip(full, small):
        a, b = a.cpu().double(), b.cpu().double()
        assert float((a - b).abs().max() / a.abs().max()) < 1e-5


# ------------------------------------------------------------------------------------------------ alignment
def test_wrap_bounds():
    """The shifts at which the mask, moved with the template, crosses the box faces by at most WRAP_FRAC of its
    weight: a sphere by its marginals (each axis WRAP_FRAC / 3), any other mask by the radius holding all but
    WRAP_FRAC, + sqrt(3)."""
    m = soft_ball(BOX, 12, 3)
    lo, hi = sta3d.wrap_bounds(m, True)
    px = m.sum((0, 1)).double()
    px = px / px.sum()                                                        # the marginal along x
    c = BOX // 2
    assert float(px[BOX - int(hi[0]):].sum()) <= sta3d.WRAP_FRAC / 3 < float(px[BOX - int(hi[0]) - 1:].sum())
    assert float(px[:-int(lo[0])].sum()) <= sta3d.WRAP_FRAC / 3 < float(px[:-int(lo[0]) + 1].sum())
    assert list(lo) == [-3] * 3 and list(hi) == [2] * 3                       # box 32, radius 12 + 3
    assert c - 1 + int(hi[0]) < BOX                                           # a real restriction
    lo2, hi2 = sta3d.wrap_bounds(m, False)                                    # as a turned mask: never wider
    assert (lo2 >= lo).all() and (hi2 <= hi).all()


def test_align_never_scores_a_wrapped_mask():
    """Modus 0 searches every shift, but only those inside the wrap bounds: a particle moved beyond them comes back on
    the bound and is counted (stats at_bound), the others where they are."""
    n = 6
    bl = blobs()
    M = random_rotations(n, np.random.default_rng(13))
    t = np.zeros((n, 3))
    t[0] = (5.0, 0.0, 0.0)                                    # beyond hi 2 along x
    t[1] = (0.0, -5.0, 0.0)                                   # beyond lo -3 along y
    t[2] = (1.0, -2.0, 2.0)
    t[3] = (-3.0, 0.0, 1.0)
    t[4] = (0.4, 0.3, -1.6)
    sub = torch.stack([torch.fft.irfftn(torch.fft.rfftn(torch.as_tensor(render(bl, m, s)))
                                        * sv.wedge_mask(WEDGE, BOX, None, "cpu"), s=(BOX,) * 3) for m, s in zip(M, t)])
    mask = soft_ball(BOX, 12, 3)
    lo, hi = sta3d.wrap_bounds(mask, True)
    r = sta3d.Round(cone_range=0, inplane_range=0, refine=0, shift_modus=0)
    stats, lines = {}, []
    _, tn, _ = sta3d.align(sub, [WEDGE] * n, torch.as_tensor(render(bl)), mask, M, np.zeros((n, 3)), r, DEV,
                           log=lines.append, stats=stats)
    assert (tn >= lo - 1e-9).all() and (tn <= hi + 1e-9).all()
    assert tn[0, 0] == hi[0] and tn[1, 1] == lo[1]
    assert np.abs(tn[2:] - t[2:]).max() < 0.25
    assert stats["wrap_lo_px"] == lo.tolist() and stats["wrap_hi_px"] == hi.tolist()
    assert stats["at_bound_mask"][:2].all() and stats["at_bound"] >= 2
    assert any("at that bound" in x for x in lines)
def _perturbed(M, t, deg, px, seed):
    rng = np.random.default_rng(seed)
    ax = rng.normal(size=(len(M), 3))
    M0 = np.stack([m @ axis_angle(a, deg) for m, a in zip(M, ax)])
    d = rng.normal(size=(len(M), 3))
    t0 = t + px * d / np.linalg.norm(d, axis=1, keepdims=True)
    return M0, t0


def test_align_recovers_poses():
    n = 200
    sub, M, t = simulate(n, snr=0.5, seed=4)
    M0, t0 = _perturbed(M, t, 8.0, 2.0, 7)
    ref = torch.as_tensor(render(blobs()))
    mask = soft_ball(BOX, 12, 3)
    r = sta3d.Round(cone_range=15, cone_sampling=5, inplane_range=15, inplane_sampling=5, refine=2,
                    refine_factor=2, shift_limit_px=4, shift_modus=2)
    Mn, tn, score = sta3d.align(sub, [WEDGE] * n, ref, mask, M0, t0, r, DEV)
    err = angle_deg(Mn, M)
    serr = np.linalg.norm(tn - t, axis=1)
    moved = np.linalg.norm(tn - t0, axis=1)
    print(f"start {np.median(angle_deg(M0, M)):.2f} deg; median angle error {np.median(err):.2f} deg (90 % "
          f"{np.percentile(err, 90):.2f}), shift {np.median(serr):.3f} px, cc {np.median(score):.3f}, "
          f"moved <= {moved.max():.3f} px")
    assert Mn.shape == (n, 3, 3) and tn.shape == (n, 3) and score.shape == (n,)
    assert np.median(err) < 3.0
    assert np.median(serr) < 0.5
    assert moved.max() <= 4.0 + 1e-6
    # the template filtered by each particle's wedge matters: without it (both full) the errors double
    # (120 particles: median 1.30 / 2.81 deg, 90th percentile 2.08 / 4.73 deg)
    k = 60
    full = [sv.Wedge(0, 0, 0, 0, 0)] * k
    Mf, _, _ = sta3d.align(sub[:k], full, ref, mask, M0[:k], t0[:k], r, DEV)
    assert np.percentile(err[:k], 90) < 0.75 * np.percentile(angle_deg(Mf, M[:k]), 90)


def test_shift_modus_1_limits_from_centre():
    n = 24
    sub, M, t = simulate(n, snr=2.0, seed=8, max_shift=4.0)
    ref = torch.as_tensor(render(blobs()))
    r = sta3d.Round(cone_range=15, cone_sampling=5, inplane_range=15, inplane_sampling=5, refine=1,
                    shift_limit_px=2, shift_modus=1)
    _, tn, _ = sta3d.align(sub, [WEDGE] * n, ref, soft_ball(BOX, 12, 3), M, t + 1.5, r, DEV)
    assert np.linalg.norm(tn, axis=1).max() <= 2.0 + 1e-6
    # modus 2 measures the same limit from the start: the true shifts (within 1.5 px of t0 + ...) are found
    r2 = sta3d.Round(cone_range=0, inplane_range=0, refine=0, shift_limit_px=2, shift_modus=2)
    # shifts up to 4 + 0.8 px need a mask that stays in the box there (radius 12 + 3: within -3 .. 2 px, wrap_bounds)
    _, t2, _ = sta3d.align(sub, [WEDGE] * n, ref, soft_ball(BOX, 8, 2), M, t + 0.8, r2, DEV)
    assert np.median(np.linalg.norm(t2 - t, axis=1)) < 0.3
    assert np.linalg.norm(t2 - (t + 0.8), axis=1).max() <= 2.0 + 1e-6


def test_align_mask_moves_with_template():
    """A non-spherical alignment mask (an ellipsoid along the reference's x) turns with each candidate rotation."""
    n = 24
    sub, M, t = simulate(n, snr=2.0, seed=9)
    M0, t0 = _perturbed(M, t, 5.0, 1.0, 3)
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    Z, Y, X = torch.meshgrid(r, r, r, indexing="ij")
    ell = ((X / 13) ** 2 + (Y / 10) ** 2 + (Z / 10) ** 2 <= 1).float()
    assert not sta3d.isotropic(ell)
    assert sta3d.isotropic(soft_ball(BOX, 12, 3))
    rd = sta3d.Round(cone_range=15, cone_sampling=5, inplane_range=15, inplane_sampling=5, refine=1,
                     shift_limit_px=3, shift_modus=2)
    Mn, tn, _ = sta3d.align(sub, [WEDGE] * n, torch.as_tensor(render(blobs())), ell, M0, t0, rd, DEV)
    assert np.median(angle_deg(Mn, M)) < 2.5
    assert np.median(np.linalg.norm(tn - t, axis=1)) < 0.5


def test_score_is_local_normalised_correlation():
    """align's cc at a fixed pose and integer shift (limit 0) is Roseman's: the turned reference filtered by the
    particle's wedge, zero mean / unit variance under the turned mask, against the particle, over its local sd under
    that mask - computed here directly, for a spherical and a non-spherical mask."""
    from celeris.tomo_pick import normalise_in_mask
    sub, M, t = simulate(3, snr=1.0, seed=11)
    ref = torch.as_tensor(render(blobs()))
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    Z, Y, X = torch.meshgrid(r, r, r, indexing="ij")
    W = sv.wedge_mask(WEDGE, BOX, None, "cpu")
    ref_bp = torch.fft.irfftn(torch.fft.rfftn(ref) * sta3d.band(BOX, None, 0, 0, "cpu"), s=(BOX,) * 3)   # mean out
    d = np.array([[1, -2, 0], [0, 0, 0], [-1, 1, 2]], np.float64)                    # x y z px
    # masks whose wrap bounds hold the shifts d (an ellipsoid 13 x 9 x 10 is bounded to -2 .. 1 px)
    for mask in (soft_ball(BOX, 11, 3), ((X / 9) ** 2 + (Y / 7) ** 2 + (Z / 8) ** 2 <= 1).float()):
        rd = sta3d.Round(cone_range=0, inplane_range=0, refine=0, shift_limit_px=0, shift_modus=2)
        _, tn, got = sta3d.align(sub, [WEDGE] * 3, ref, mask, M, d, rd, "cpu")
        assert np.allclose(tn, d)
        for i in range(3):
            Mi = torch.as_tensor(M[i:i + 1]).float()
            T = rotate(ref_bp, Mi)[0]
            T = torch.fft.irfftn(torch.fft.rfftn(T) * W, s=(BOX,) * 3)
            m = mask if sta3d.isotropic(mask) else rotate(mask, Mi)[0]          # a sphere is not resampled
            T = normalise_in_mask(T[None], m)[0]
            S = torch.fft.irfftn(torch.fft.rfftn(sub[i]) * W, s=(BOX,) * 3)
            sh = tuple(int(v) for v in d[i][::-1])                                     # z y x
            Td, md = torch.roll(T, sh, (0, 1, 2)), torch.roll(m, sh, (0, 1, 2))
            n = md.sum()
            mu = (md * S).sum() / n
            sd = torch.sqrt((md * S * S).sum() / n - mu * mu)
            want = float((Td * S).sum() / (n * sd))
            assert abs(float(got[i]) - want) < 1e-4, (i, float(got[i]), want)


def test_round_validates():
    with pytest.raises(ValueError):
        sta3d.search_grid(sta3d.Round(cone_range=30, cone_sampling=0), 0)
    with pytest.raises(ValueError):
        sta3d.Round(shift_modus=5).check()


# ---- multireference alignment (SubtomoRefine nref / swap)
MRA_EXTRA = [(np.array([5.0, -4.0, 3.0]), 2.2, 1.2), (np.array([-6.0, 3.0, -2.0]), 2.0, 1.0)]   # state B = A + these
MRA_ROUNDS = [dict(cone_range=20, cone_sampling=10, inplane_range=20, inplane_sampling=10, refine=0, iterations=1,
                   shift_limit_px=2, shift_modus=2),
              dict(cone_range=10, cone_sampling=5, inplane_range=10, inplane_sampling=5, refine=1, refine_factor=1,
                   iterations=3, shift_limit_px=2, shift_modus=2)]


def _mra_job(folder, states, nref=2, n=600, rounds=None, table_classes=None):
    """A synthetic Dynamo project of n particles (equal numbers of each state, SNR 0.3, poses 10 deg off) imported,
    cropped and refined by SubtomoRefine with nref references (swap on); table_classes: the table's Dynamo class column
    (1-based, per row). Returns (truth, project, job, summary)."""
    import json

    from dynamo_sim import make_grid_project

    from celeris import jobs, tomojobs
    from celeris.project import Project
    truth = make_grid_project(os.path.join(folder, "dyn"), n=n, snr=0.3, perturb_deg=10.0, seed=4,
                              refs=[render(b_, box=24) for b_ in states])
    if table_classes is not None:
        t_ = dio.read_tbl(truth["table"])
        t_["class"] = np.asarray(table_classes, np.int64)
        dio.write_tbl(t_, truth["table"])
    P = Project(os.path.join(folder, "prj"))
    imp = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
    tomojobs.tomo_registry()["TomoImportDynamo"].run(P, imp, log=lambda m: None)
    crop = jobs.new_job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=BOX))
    jobs.registry()["TomoCropSubvolumes"].run(P, crop, log=lambda m: None)
    j = jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(rounds or MRA_ROUNDS), nref=nref,
                                                                       swap=True, seed=1))
    lines = []
    out = jobs.registry()["SubtomoRefine"].run(P, j, log=lines.append)
    print("\n".join(str(x) for x in lines if "iteration" in str(x) or "class" in str(x)))
    return truth, P, P.job(j.id), out


def test_mra_separates_two_states(tmp_path):
    """Not in the CPU CI list (~150 s on a CPU: deselected in tests/ci_cpu.txt); run it locally or on a GPU.
    Two states (B = A + two blobs), 300 particles each, mixed: nref 2 with swap puts > 90 % of the particles in the
    right class and the half sets' own classifications agree (r > 0.5 for both classes); the job is a class job
    (class_table, 0-based cls in its poses, Dynamo's ref column = cls + 1). One state, nref 2: the split is not
    reproduced (r < 0.2), and the summary warns."""
    from celeris import dynamo_io as dio_
    from celeris.project import has_classes
    A = blobs()
    truth, P, j, out = _mra_job(str(tmp_path / "two"), [A, A + MRA_EXTRA])
    assert j.status == "finished" and has_classes(j)
    poses = P.table(j, "poses").read()
    picks = P.table(j, "picks").read()
    cls = np.asarray(poses["cls"]).astype(int)
    assert set(np.unique(cls).tolist()) <= {0, 1}
    tag = np.asarray(picks["tag"]).astype(int) - 1
    by_uid = dict(zip(np.asarray(poses["uid"], np.int64).tolist(), cls.tolist()))
    cls_p = np.array([by_uid[u] for u in np.asarray(picks["uid"], np.int64).tolist()])
    state = truth["state"][tag]
    acc = max((cls_p == state).mean(), (cls_p == 1 - state).mean())
    rs = [d["r"] for d in out["reproducibility"]["pairs"]]
    print(f"two states: right class {acc:.3f}, half reproducibility r {rs}, classes {out['class_table']}")
    assert acc > 0.9
    assert len(rs) == 2 and min(rs) > 0.5 and out["reproducibility"]["reproduced"] == 2
    assert out["classes"] == 2 and len(out["class_table"]) == 2
    assert [c["cls"] for c in out["class_table"]] == [1, 2]
    for c in out["class_table"]:       # imported poses, each half from its own average: never verified
        assert c["validation"]["status"] == "unknown", c["validation"]
        assert "import_no_halves" in {r["code"] for r in c["validation"]["reasons"]}, c["validation"]
    assert j.find("class01_map.mrc") and j.find("class02_map.mrc") and j.find("class01_fsc.json")
    tbl = sorted(f for f in os.listdir(os.path.join(j.path, os.path.basename(out["dynamo_tables"])))
                 if f.endswith(".tbl"))
    t_last = dio_.read_tbl(os.path.join(j.path, os.path.basename(out["dynamo_tables"]), tbl[-1]))
    assert sorted(np.unique(t_last["ref"]).astype(int).tolist()) == [1, 2]
    # one state: the same split of one population is not repeated by the half sets
    _, _, j1, out1 = _mra_job(str(tmp_path / "one"), [A, A])
    r1 = [d["r"] for d in out1["reproducibility"]["pairs"]]
    print(f"one state: half reproducibility r {r1}, classes {[c['particles'] for c in out1['class_table']]}")
    assert j1.status == "finished"
    assert max(r1) < 0.2 and out1["reproducibility"]["reproduced"] == 0
    assert any("not reproduced by the half sets" in w for w in out1["warnings"])


def test_mra_start_from_table_classes_is_not_a_test(tmp_path):
    """Starting classes from the table's Dynamo class column (1 .. nref) were assigned on the joint set, before the
    half-set split: every class record carries "classes_assigned_before_split" (at most unknown) and the class
    reproducibility is marked not a test (with a warning saying so)."""
    rounds = [dict(cone_range=10, cone_sampling=10, inplane_range=10, inplane_sampling=10, refine=0, iterations=1,
                   shift_limit_px=1, shift_modus=2)]
    A = blobs()
    _, _, j, out = _mra_job(str(tmp_path / "dc"), [A], n=200, rounds=rounds,
                            table_classes=1 + np.arange(200) % 2)
    assert j.status == "finished" and out["start_classes"] == "dynamo_class"
    for row in out["class_table"]:
        rec = row["validation"]
        assert rec["status"] in ("unknown", "compromised"), rec
        assert "classes_assigned_before_split" in {r["code"] for r in rec["reasons"]}, rec
    assert out["validation"]["status"] != "verified"
    assert out["reproducibility"]["not_a_test"]
    assert any("not a test of these classes" in w for w in out["warnings"])
    assert not any("not reproduced by the half sets" in w for w in out["warnings"])


# ------------------------------------------------------------------------------------------------ the 3D CTF
CTF_APIX = 5.0                         # Å/px: Nyquist 10 Å, past the third CTF zero at 3.5 µm (15.2 Å, shell 10.5)
CTF_TILTS = np.arange(-60.0, 60.1, 3.0)
CTF_DF = 35000.0                       # Å
ZERO_SHELLS = (6.0, 10.5)              # the first and third zero at 3.5 µm, 300 kV, Cs 2.7, amplitude contrast 0.1


def ctf_tilts(defocus_a=CTF_DF):
    T = len(CTF_TILTS)
    return sta3d.TiltCTF(sta3d.ry_tilts(CTF_TILTS), np.tile([defocus_a, defocus_a, 0.0], (T, 1)), np.zeros(T))


def simulate_ctf(n, snr, seed=0, mode="raw"):
    """n particles whose spectra are the phantom's times their 3D CTF (tilts -60 .. 60 step 3 at 3.5 µm, each at its
    own depth: centres X within +-1500 Å in x / y, +-400 Å in z), plus white noise on the CTF's support; SNR as
    `simulate` (before the CTF). Returns (subvolumes, M, t, X)."""
    rng = np.random.default_rng(seed)
    bl = blobs()
    M = random_rotations(n, rng)
    t = rng.uniform(-1.5, 1.5, (n, 3))
    X = rng.uniform((-1500, -1500, -400), (1500, 1500, 400), (n, 3))
    C, S = sta3d.ctf3d(ctf_tilts(), X, BOX, CTF_APIX, "cpu", mode=mode)
    out = np.empty((n, BOX, BOX, BOX), np.float32)
    for i in range(n):
        v = torch.as_tensor(render(bl, M[i], t[i]))
        f = torch.fft.rfftn(v) * C[i]
        if snr:
            e = torch.as_tensor(rng.normal(0, math.sqrt(float(v.var()) / snr), v.shape).astype(np.float32))
            f = f + torch.fft.rfftn(e) * S[i]
        out[i] = torch.fft.irfftn(f, s=(BOX,) * 3).numpy()
    return torch.as_tensor(out), M, t, X


def fsc_truth(v, truth):
    """Per-shell correlation of v with truth (shells 0 .. BOX // 2)."""
    a, b = np.fft.rfftn(np.asarray(v, np.float64)), np.fft.rfftn(np.asarray(truth, np.float64))
    k = np.sqrt(np.fft.fftfreq(BOX)[:, None, None] ** 2 + np.fft.fftfreq(BOX)[None, :, None] ** 2
                + np.fft.rfftfreq(BOX)[None, None, :] ** 2)
    sh = np.minimum(np.round(k * BOX).astype(int), BOX // 2).ravel()
    num = np.bincount(sh, (a * np.conj(b)).real.ravel(), BOX // 2 + 1)
    den = np.sqrt(np.bincount(sh, (np.abs(a) ** 2).ravel(), BOX // 2 + 1) *
                  np.bincount(sh, (np.abs(b) ** 2).ravel(), BOX // 2 + 1))
    return num / np.maximum(den, 1e-30)


def _bands(f):
    lo = float(np.mean(f[1:int(ZERO_SHELLS[0])]))                            # below the first zero
    hi = float(np.mean(f[int(ZERO_SHELLS[0]) + 1:int(ZERO_SHELLS[1]) + 1]))   # between the first and third zero
    return lo, hi


def test_ctf3d_chunks_from_the_device_budget(monkeypatch):
    """ctf3d sizes its particle chunks from _budget(dev) (engine.gpu_free on a GPU, not the CPU budget): a budget of one particle gives the same C and support as all at once; the average's chunk
    counts the CTF copy's bytes."""
    rng = np.random.default_rng(5)
    X = rng.uniform(-800, 800, (4, 3))
    C0, S0 = sta3d.ctf3d(ctf_tilts(), X, BOX, CTF_APIX, "cpu")
    h = BOX // 2 + 1
    monkeypatch.setattr(sta3d, "_budget", lambda dev: sta3d.CTF_TMP_BYTES * BOX * BOX * h)
    C1, S1 = sta3d.ctf3d(ctf_tilts(), X, BOX, CTF_APIX, "cpu")
    assert torch.equal(S0, S1) and float((C0 - C1).abs().max()) < 1e-4       # float32 einsum batching
    budget = 10 * sta3d.COPY_BYTES * BOX ** 3
    assert sta3d.average_chunk(BOX, budget) == 10
    assert sta3d.average_chunk(BOX, budget, ctf=True) < 10
    assert sta3d.average_chunk(BOX, budget, oversample=2) == 1


def test_ctf3d_slice_values():
    """The 3D CTF against engine.ctf_2d: one tilt's slice holds ctf_2d at the in-plane frequency (tilt 0, and
    atan(3 / 4) = 36.87 deg, whose plane passes through grid points: the tilt image frame of Ry(theta)); the linear
    kernel halves it half a Fourier voxel off the plane and is 0 one voxel off (support too); a depth d = [A X]_z moves
    the defocus by hand x d; seen from a pose M it is C(M k)."""
    from celeris.engine import Optics, ctf_2d
    b, apix = BOX, CTF_APIX
    op = Optics(300.0, 2.7, 0.1)

    def ref2d(gx, gy, df):
        p = torch.tensor([[df, df, 0.0, 0.0, 0.0, 1.0]])
        return float(ctf_2d(p, op, torch.tensor([float(gy)]), torch.tensor([float(gx)]), b * apix)[0, 0, 0])

    def one(theta_deg, X=(0.0, 0.0, 0.0), A=None):
        A = sta3d.ry_tilts([theta_deg]) if A is None else A
        tc = sta3d.TiltCTF(A, np.array([[CTF_DF, CTF_DF, 0.0]]), np.zeros(1))
        C, S = sta3d.ctf3d(tc, np.array([X]), b, apix, "cpu")
        return C[0].numpy(), S[0].numpy()

    def at(V, q):
        qx, qy, qz = (int(round(v)) for v in q)
        if qx < 0:
            qx, qy, qz = -qx, -qy, -qz
        return V[qz % b, qy % b, qx]
    C, S = one(0.0)
    for x, y in [(3, 0), (0, 5), (6, 4), (9, -3), (12, 2)]:
        assert at(C, (x, y, 0)) == pytest.approx(ref2d(x, y, CTF_DF), abs=1e-5), (x, y)
        assert at(S, (x, y, 0)) and at(C, (x, y, 1)) == 0.0 and not at(S, (x, y, 1))     # one voxel off: nothing
    th = math.degrees(math.atan2(3, 4))                       # Ry(th)^T (x, y, 0) = (0.8 x, y, 0.6 x)
    C, S = one(th)
    for x, y in [(5, 0), (5, 3), (10, -2), (10, 4)]:
        q = (0.8 * x, y, 0.6 * x)
        assert at(C, q) == pytest.approx(ref2d(x, y, CTF_DF), abs=1e-5), (x, y)
        assert at(S, q)
    # half a voxel off the plane: weight 1 / 2
    A = sta3d._ry(np.array([-math.asin(0.5 / 8.0)]))
    C, _ = one(0.0, A=A)
    g = A[0] @ np.array([8.0, 0.0, 0.0])
    assert abs(g[2]) == pytest.approx(0.5)
    assert float(C[0, 0, 8]) == pytest.approx(0.5 * ref2d(g[0], g[1], CTF_DF), abs=1e-5)
    # depth: X 1000 Å up the beam, hand -1 -> 1000 Å less underfocus
    C, _ = one(0.0, X=(300.0, -200.0, 1000.0))
    assert float(C[0, 0, 7]) == pytest.approx(ref2d(7, 0, CTF_DF - 1000.0), abs=1e-5)
    # seen from a pose: C(M k) is the tomogram-frame CTF at M k (rotations that map the grid onto itself)
    tc = ctf_tilts()
    Ct, _ = sta3d.ctf3d(tc, np.zeros((1, 3)), b, apix, "cpu")
    for Mp in (axis_angle((0, 0, 1), 90.0), axis_angle((1, 0, 0), 90.0)):
        Cm, _ = sta3d.ctf3d(tc, np.zeros((1, 3)), b, apix, "cpu", M=Mp[None])
        for k in [(5, 0, 0), (7, 2, 0), (0, 6, 3), (4, -3, 5)]:
            assert at(Cm[0].numpy(), k) == pytest.approx(at(Ct[0].numpy(), Mp @ np.array(k, float)), abs=1e-5), k


def test_ctf_raw_recovers_past_first_zero():
    """Particles whose spectra carry their signed 3D CTF (3.5 µm, tilts -60 .. 60 step 3), averaged at their true poses:
    the Wiener average with the CTF (ctf raw) recovers the band between the first and third zero, where the wedge-only
    average (off) has the CTF's sign flips; below the first zero it is not worse."""
    n = 240
    sub, M, t, X = simulate_ctf(n, snr=0.5, seed=21)
    truth = render(blobs())
    one = np.ones(n, int)
    off, _ = sta3d.average(sub, [WEDGE] * n, M, t, one, "C1", DEV)
    ctf = sta3d.CTF3D([ctf_tilts()], np.zeros(n), X, CTF_APIX, "raw")
    raw, _ = sta3d.average(sub, [WEDGE] * n, M, t, one, "C1", DEV, ctf=ctf)
    f_off, f_raw = fsc_truth(off.cpu(), truth), fsc_truth(raw.cpu(), truth)
    lo_off, hi_off = _bands(f_off)
    lo_raw, hi_raw = _bands(f_raw)
    print(f"FSC to the truth below the first zero off {lo_off:.3f} raw {lo_raw:.3f}; first-third zero off {hi_off:.3f} "
          f"raw {hi_raw:.3f}; per shell off {np.round(f_off, 2).tolist()} raw {np.round(f_raw, 2).tolist()}")
    assert hi_raw > hi_off + 0.3
    assert hi_raw > 0.5
    assert lo_raw > lo_off - 0.02


def test_ctf_flipped_uses_abs():
    """Data from phase-flipped tilts (|CTF|): averaged with ctf flipped it beats ctf raw on the same data, whose signed
    weights turn the bands between the zeros against each other."""
    n = 160
    sub, M, t, X = simulate_ctf(n, snr=0.5, seed=22, mode="flipped")
    truth = render(blobs())
    one = np.ones(n, int)
    res = {}
    for mode in ("flipped", "raw"):
        ctf = sta3d.CTF3D([ctf_tilts()], np.zeros(n), X, CTF_APIX, mode)
        h, _ = sta3d.average(sub, [WEDGE] * n, M, t, one, "C1", DEV, ctf=ctf)
        res[mode] = _bands(fsc_truth(h.cpu(), truth))
    print(f"flipped data: FSC to the truth (below the first zero, first-third zero) flipped {res['flipped']}, raw "
          f"{res['raw']}")
    assert res["flipped"][1] > res["raw"][1] + 0.3
    assert res["flipped"][0] > res["raw"][0] - 0.02


def test_align_with_ctf():
    """Alignment of CTF-modulated particles from poses 8 deg off: the template filtered by each particle's 3D CTF
    (ctf raw) finds the poses better than the template filtered by the wedge alone, with the low-pass past the
    first zero."""
    n = 60
    sub, M, t, X = simulate_ctf(n, snr=0.5, seed=23)
    M0, t0 = _perturbed(M, t, 8.0, 1.0, 9)
    ref = torch.as_tensor(render(blobs()))
    mask = soft_ball(BOX, 12, 3)
    r = sta3d.Round(cone_range=15, cone_sampling=5, inplane_range=15, inplane_sampling=5, refine=1,
                    refine_factor=2, shift_limit_px=3, shift_modus=2)
    ctf = sta3d.CTF3D([ctf_tilts()], np.zeros(n), X, CTF_APIX, "raw")
    Mc, tc_, _ = sta3d.align(sub, [WEDGE] * n, ref, mask, M0, t0, r, DEV, ctf=ctf)
    Mw, _, _ = sta3d.align(sub, [WEDGE] * n, ref, mask, M0, t0, r, DEV)
    ec, ew = angle_deg(Mc, M), angle_deg(Mw, M)
    print(f"median angle error with the CTF {np.median(ec):.2f} deg, wedge only {np.median(ew):.2f} deg; shift "
          f"{np.median(np.linalg.norm(tc_ - t, axis=1)):.3f} px; CTF made in {ctf.seconds[0]:.2f} s")
    assert np.median(ec) < np.median(ew)
    assert np.median(ec) < 3.0
