# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ab initio 3D on a simulated particle with a known answer (needs a CUDA GPU; ~1 min).

An asymmetric blob model is projected at random orientations with random shifts and noise, written as an .mrcs
stack, classified in 2D and reconstructed ab initio through the normal Session path. The estimated orientations
must agree with the true ones up to one global rotation (either hand: ab initio cannot tell), and the map's
reprojections must match the 2D class averages.

    pytest -q tests
"""
import math
import os

import mrcfile
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from celeris import gpu
from celeris import abinitio as ab
from celeris.engine import rot_grid, upsample2
from celeris.session import Session

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 64, 4.0, 4000, 1.5
_r = np.random.default_rng(7)
# an asymmetric object: 14 blobs of different sizes and weights spread through a sphere (few smooth blobs carry so
# little information that wrong orientations reproject almost as well, and they are often nearly symmetric)
BLOBS = [tuple(_r.uniform(-13, 13, 3)) + (_r.uniform(1.8, 3.5), _r.uniform(0.6, 1.2)) for _ in range(14)]


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _c3(blobs):
    out = []
    for k in range(3):
        a = 2 * np.pi * k / 3
        out += [(np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y, z, s, w) for x, y, z, s, w in blobs]
    return out


def _simulate(tmp_path_factory, blobs):
    dev = gpu.default()
    g = torch.Generator().manual_seed(4)
    V = ab.Volume(BOX, dev)
    V.set_real(_volume(blobs).to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.fft.irfft2(V.project(A.to(dev)), s=(BOX, BOX), norm="forward")
    img = torch.roll(img, shifts=(1, -1), dims=(1, 2))                   # a small common offset
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    path = tmp_path_factory.mktemp("abinitio") / "particles.mrcs"
    with mrcfile.new(str(path)) as m:
        m.set_data(img.cpu().numpy().astype(np.float32))
        m.voxel_size = APIX
    return str(path), A


@pytest.fixture(scope="module")
def particles(tmp_path_factory):
    return _simulate(tmp_path_factory, BLOBS)


# pseudo-C3: a C3 object plus one blob that breaks the symmetry
_rp = np.random.default_rng(11)
PSEUDO_C3 = _c3([tuple(_rp.uniform(-12, 12, 3)) + (_rp.uniform(2.0, 3.5), _rp.uniform(0.6, 1.2)) for _ in range(5)]) + [
    (9.0, -6.0, 8.0, 3.0, 1.0)]


def _consistency(A_est, A_true):
    """Largest fraction of particles whose orientation error is one common rotation (within 10 deg), either hand."""
    M = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    best = 0.0
    for Ae in (A_est, M @ A_est @ M):
        Q = Ae.transpose(1, 2) @ A_true
        for G in Q[torch.randperm(len(Q), generator=torch.Generator().manual_seed(0))[:200]]:
            tr = (G.T[None] @ Q).diagonal(dim1=-2, dim2=-1).sum(-1)
            d = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
            best = max(best, float((d < 10).float().mean()))
    return best


def test_ab_initio_recovers_orientations(tmp_path, particles):
    path, A_true = particles
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    summ = s.abinitio("k12_3d", "k12", n_starts=4, sgd_iter=12, n_iter=6, check_starts=2, drop_frac=0.0)
    out = os.path.join(s.workdir, "k12_3d")
    for f in ("map.mrc", "map_nomask.mrc", "half1_unfil.mrc", "fsc.png", "views.png", "reprojections.png",
              "particles.star", "summary.json"):
        assert os.path.isfile(os.path.join(out, f)), f
    pz = np.load(os.path.join(out, "poses.npz"))
    A_est = ab.euler_to_matrix(torch.tensor(pz["rot"]), torch.tensor(pz["tilt"]), torch.tensor(pz["psi"]))
    frac = _consistency(A_est, A_true[torch.as_tensor(pz["idx"])])
    assert frac >= 0.8, f"only {frac:.2f} of orientations consistent with the truth"
    assert np.median(summ["reprojection_cc"]) > 0.8, summ["reprojection_cc"]
    from celeris.star import read_star
    df = read_star(os.path.join(out, "particles.star"))["particles"]
    assert {"rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst"} <= set(df.columns)
    assert len(df) == summ["particles_used"]
    assert summ["relaxed_from"] is None and "suggested_sym" not in summ, "symmetry is the user's choice only"


def test_two_stage_box_keeps_the_halves_apart(tmp_path, tmp_path_factory, monkeypatch):
    """A working box with Nyquist finer than 5 A (1.5 A/px, max_res 3 A): the early iterations run on a smaller box,
    the last ones on the full box. Each half set goes on from its own half map of the small-box stage (in the same
    split), not both from their merged map - InitialModel's halves feed later refinements' half-map starts - and the
    orientations still come out right."""
    import celeris.abinitio as abm
    global APIX
    apix0, APIX = APIX, 1.5
    try:
        path, A_true = _simulate(tmp_path_factory, BLOBS)
    finally:
        APIX = apix0
    calls, orig = [], abm.refine_particles

    def spy(*a, **k):
        calls.append(dict(inits=a[4] if len(a) > 4 else k["inits"], box=k.get("box"), half=k.get("half")))
        return orig(*a, **k)
    for attr in ("last_half", "last_weights"):
        setattr(spy, attr, getattr(orig, attr, None))
    monkeypatch.setattr(abm, "refine_particles", spy)
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=75, max_res=3.0, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    s.abinitio("k12_3d", "k12", n_starts=4, sgd_iter=12, n_iter=6, check_starts=1, drop_frac=0.0)
    lo, hi = calls[-2], calls[-1]
    assert lo["box"] < hi["box"] - 8, (lo["box"], hi["box"])            # the two-stage path ran
    init = hi["inits"][0] if isinstance(hi["inits"], (list, tuple)) else hi["inits"]
    assert isinstance(init, tuple) and len(init) == 2, type(init)        # one start per half set
    h1, h2 = (x.float().flatten() for x in init)
    r = float(torch.corrcoef(torch.stack([h1, h2]))[0, 1])
    assert r < 0.995, r                                                  # two different half maps
    assert hi["half"] is not None
    pz = np.load(os.path.join(s.workdir, "k12_3d", "poses.npz"))
    A_est = ab.euler_to_matrix(torch.tensor(pz["rot"]), torch.tensor(pz["tilt"]), torch.tensor(pz["psi"]))
    frac = _consistency(A_est, A_true[torch.as_tensor(pz["idx"])])
    print(f"\n[test] two-stage box {lo['box']} -> {hi['box']}: start half maps r = {r:.3f}; consistency {frac:.3f}")
    assert frac >= 0.8, frac


def test_relax_from_user_symmetry(tmp_path, tmp_path_factory):
    """relax_from (user-given): a pseudo-C3 particle solved with C3 imposed, then refined in C1 over the C3-related
    poses, so the blob that breaks the symmetry can be placed. Score: share of orientations within 10 deg of the truth
    up to one global rotation (a symmetry-related copy counts as wrong; symmetry not broken at all: ~1/3, +-0.008
    at N = 4000). Direct C1 reached 0.77-0.89 here, so relax_from is for particles that are symmetric apart from
    small features (our C3 set, C3: 89-90 % vs 47-72 %).
    Each half set breaks the symmetry on its own, in any of the 3 equivalent frames; before the halves were turned
    into one frame (refine_particles, relax_half_operator) the result was 0.44-0.55 whenever they fell differently
    (each half 99 % right, 120 deg apart) and 0.87-0.95 when they did not - which one, the numerical path decided
    (index_add_'s atomics, the fused kernels of splat.py, the CPU). With the frames joined, 8 runs (fused kernels or
    torch, deterministic or not, RTX 5090): 0.971-0.993 with relax_iters 4 (the default), 0.75-0.93 with 3 (a half
    has not finished breaking: 63-96 % in its copy after 3). On the CPU 4 were not always enough either: one half
    65-78 % in its copy in 3 of 5 runs (0.81-0.88, the machine and the code's numerical path deciding). InitialModel
    now adds relaxed iterations while a half set still changes copies (refine_particles relax_more, up to relax_iters
    more): the CPU run that read 0.845 reads 0.993; RTX PRO 6000 0.990 -> 0.990, with relax_iters 3 0.946 -> 0.989."""
    path, A_true = _simulate(tmp_path_factory, PSEUDO_C3)
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    summ = s.abinitio("k12_3d", "k12", n_starts=4, sgd_iter=12, n_iter=6, drop_frac=0.0, relax_from="C3",
                      relax_iters=4)
    assert summ["relaxed_from"] == "C3" and "suggested_sym" not in summ
    pz = np.load(os.path.join(s.workdir, "k12_3d", "poses.npz"))
    A_est = ab.euler_to_matrix(torch.tensor(pz["rot"]), torch.tensor(pz["tilt"]), torch.tensor(pz["psi"]))
    frac = _consistency(A_est, A_true[torch.as_tensor(pz["idx"])])
    print(f"relax_from consistency {frac:.3f}")
    assert frac >= 0.93, f"only {frac:.2f} of orientations consistent with the truth"


def test_relax_half_operator_joins_frames():
    """Two half maps of a pseudo-symmetric particle in frames one symmetry operator apart (T: 3-folds about the
    diagonals, so a transposed or axis-swapped operator is caught): relax_half_operator finds the operator,
    Volume.rotate puts the second map in the first one's frame, and a pose A against it is A S^T against the first."""
    dev = gpu.default()
    b = 32
    ops = ab.symmetry_ops("T").float()
    blobs = [tuple(np.array(bl[:3]) * b / BOX) + (bl[3] * b / BOX, bl[4]) for bl in BLOBS[:8]]
    v0 = ab.Volume(b, dev)
    v0.set_real(_volume(blobs, b).to(dev))
    k_true = 5
    R = ops[k_true].numpy()
    v1 = ab.Volume(b, dev)                      # the same object, turned: map(x) = map0(R^T x) or map0(R x)
    v1.set_real(_volume([tuple(R @ np.array(bl[:3])) + bl[3:] for bl in blobs], b).to(dev))
    A = ab.euler_to_matrix(torch.tensor([10.0, 80.0, -120.0]), torch.tensor([30.0, 120.0, 75.0]),
                           torch.tensor([0.0, 45.0, 200.0])).to(dev)

    def cc(p, q):
        return float((p.conj() * q).real.sum() / (p.abs().pow(2).sum() * q.abs().pow(2).sum()).sqrt())

    k, ccs = ab.relax_half_operator(v0, v1, ops, kmax=b / 3)
    assert ccs[k] > 0.97 and sorted(ccs)[-2] < 0.9, ccs
    S = ops[k].to(dev)
    p1 = v1.project(A)
    assert cc(p1, v0.project(A @ S.T)) > 0.97                     # the pose in the first map's frame
    assert cc(p1, v0.project(A)) < 0.9
    v1.rotate(S)
    assert cc(v1.project(A), v0.project(A)) > 0.97                # the map in the first map's frame
    assert cc(v1.project(A), p1) < 0.9


def test_projector_conventions():
    """A 2D in-plane rotation of a projection equals rotz composed on the 3D orientation; Euler round trip."""
    dev = gpu.default()
    V = ab.Volume(BOX, dev)
    V.set_real(_volume(BLOBS).to(dev))
    A = ab.euler_to_matrix(torch.tensor([30.0]), torch.tensor([70.0]), torch.tensor([10.0]))
    P = V.project(A.to(dev))
    a = torch.tensor([40.0])
    img = F.grid_sample(upsample2(P, BOX)[:, None], rot_grid(a.to(dev), BOX, 2 * BOX), align_corners=False)[:, 0]
    X = torch.fft.rfft2(img, norm="forward")
    Q = V.project((ab.rotz(a) @ A).to(dev))
    cc = (X.conj() * Q).real.sum() / (X.abs().pow(2).sum() * Q.abs().pow(2).sum()).sqrt()
    assert cc > 0.99
    r, t, p = ab.matrix_to_euler(A)
    assert torch.allclose(ab.euler_to_matrix(r, t, p), A, atol=1e-5)


def test_working_box_fits_memory(monkeypatch):
    class Fake:
        dev, bmax, box_a = torch.device(gpu.default()), 256, 400.0
    monkeypatch.setattr(ab, "_free", lambda dev: 6e9)
    monkeypatch.setattr(ab, "_box_alone", lambda dev, free: free)     # (no other program: nothing to wait for)
    b = ab.working_box(Fake(), n_acc=2, n_ft=2, log=lambda *a: None)
    assert b < 256 and (2 * 160 + 2 * 64 + 320) * b ** 3 + 1.5e9 <= 0.85 * 6e9


def test_volume_padding_and_gridding():
    """set_real / real round trip in every mode; gridding correction brings pad 2 projections closer to a pad 4
    reference, and pad 1 (the big-box fallback) stays within its known error."""
    dev = gpu.default()
    vol = _volume(BLOBS).to(dev)
    for pad in (1, 2):
        for gc in (False, True):
            V = ab.Volume(BOX, dev, pad=pad, grid_correct=gc)
            V.set_real(vol)
            assert torch.allclose(V.real(), vol, atol=1e-4 * float(vol.abs().max())), (pad, gc)
    A = ab.euler_to_matrix(torch.tensor([10.0, 80.0]), torch.tensor([30.0, 120.0]), torch.tensor([0.0, 45.0])).to(dev)

    def proj(pad, gc):
        V = ab.Volume(BOX, dev, pad=pad, grid_correct=gc)
        V.set_real(vol)
        return V.project(A)
    ref = proj(4, True)
    err = lambda p: float((p - ref).norm() / ref.norm())
    assert err(proj(2, True)) < err(proj(2, False)) and err(proj(2, True)) < 0.05
    assert err(proj(1, True)) < 0.3


def test_optics_fit_recovers_magnification():
    """optics.fit_optics: particles simulated with a known anisotropic magnification (0.5 % along 30 deg) are fitted
    back to it (gradient through the projection's sampling coordinates)."""
    from celeris import optics as op
    from celeris.engine import Optics, freqs
    dev, b, apix, n = gpu.default(), BOX, APIX, 1500
    g = torch.Generator().manual_seed(5)
    vols = []
    for _ in range(2):
        V = ab.Volume(b, dev)
        V.set_real(_volume(BLOBS).to(dev))
        vols.append(V)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360)
    t = torch.zeros(n, 2)
    half = (torch.arange(n) % 2)
    eps, phi = 0.005, math.radians(30)
    R = torch.tensor([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    M = (R @ torch.diag(torch.tensor([1 + eps, 1 - eps])) @ R.T).to(dev)
    optics = Optics(300, 2.7, 0.1)
    p = torch.tensor([[15000.0, 15000.0, 0.0, 0.0, 0.0, 1.0]]).expand(n, 6).contiguous()
    fy, fx = freqs(b, dev)
    kx, ky = fx[None, :].expand(b, -1), fy[:, None].expand(-1, len(fx))
    for v in vols:
        v.mag = M
    proj = vols[0].project(A.to(dev))
    for v in vols:
        v.mag = None
    c = op.ctf_points(p.to(dev), optics, (M[0, 0] * kx + M[0, 1] * ky).reshape(1, -1), (M[1, 0] * kx + M[1, 1] * ky).reshape(1, -1),
                      b * apix).reshape(n, b, -1)
    data = proj * c
    data = data + 2.0 * data.abs().mean() * torch.complex(torch.randn(data.shape, generator=g).to(dev),
                                                           torch.randn(data.shape, generator=g).to(dev))

    class Clf:
        pass
    clf = Clf()
    clf.dev, clf.box_a, clf.optics, clf.ctf_p = dev, b * apix, optics, p
    clf._fetch = lambda j, d, b_: data[j.to(dev)]
    fit = op.fit_optics(clf, torch.arange(n), A, t, half, vols, res_hi_a=2.5 * apix, res_lo_a=20 * apix, n_max=n,
                        fit_odd=False, fit_even=False, log=lambda *a: None)
    assert np.allclose(np.array(fit.mag), M.cpu().numpy(), atol=5e-4), (fit.mag, M)


def test_optics_fit_recovers_aberrations():
    """optics.fit_optics: particles simulated with known odd (coma, trefoil) and even (spherical, 4-fold) aberration
    phases are fitted back to them (magnification fixed: fitted together, even astigmatism-like terms trade with
    anisotropic magnification - 0.20 for 0.30 here)."""
    from celeris import optics as op
    from celeris.engine import Optics, freqs
    dev, b, apix, n = gpu.default(), BOX, APIX, 1500
    g = torch.Generator().manual_seed(6)
    vols = []
    for _ in range(2):
        V = ab.Volume(b, dev)
        V.set_real(_volume(BLOBS).to(dev))
        vols.append(V)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360)
    t = torch.zeros(n, 2)
    half = (torch.arange(n) % 2)
    optics = Optics(300, 2.7, 0.1)
    p = torch.tensor([[15000.0, 15000.0, 0.0, 0.0, 0.0, 1.0]]).expand(n, 6).contiguous()
    fy, fx = freqs(b, dev)
    kx, ky = fx[None, :].expand(b, -1), fy[:, None].expand(-1, len(fx))
    res_hi = 2.5 * apix
    s_max = 1.0 / res_hi
    odd = torch.tensor([0.6, -0.3, 0.2, 0.0], device=dev)
    even = torch.tensor([0.4, 0.0, 0.3, 0.0, 0.0], device=dev)
    proj = vols[0].project(A.to(dev))
    c = op.ctf_points(p.to(dev), optics, kx.reshape(1, -1), ky.reshape(1, -1), b * apix, odd, even, s_max).reshape(n, b, -1)
    data = proj * c
    data = data + 1.0 * data.abs().mean() * torch.complex(torch.randn(data.shape, generator=g).to(dev),
                                                           torch.randn(data.shape, generator=g).to(dev))

    class Clf:
        pass
    clf = Clf()
    clf.dev, clf.box_a, clf.optics, clf.ctf_p = dev, b * apix, optics, p
    clf._fetch = lambda j, d, b_: data[j.to(dev)]
    fit = op.fit_optics(clf, torch.arange(n), A, t, half, vols, res_hi_a=res_hi, res_lo_a=20 * apix, n_max=n,
                        fit_mag=False, log=lambda *a: None)
    assert np.allclose(fit.odd, odd.cpu().numpy(), atol=0.1), fit.odd
    assert np.allclose(fit.even, even.cpu().numpy(), atol=0.1), fit.even


def test_distinct_candidates():
    """distinct_candidates: a near neighbour and a symmetry-equivalent copy of the best pose are suppressed; a pose far
    away and the same orientation at a distant shift are kept."""
    A0 = ab.euler_to_matrix(torch.tensor([10.0]), torch.tensor([40.0]), torch.tensor([70.0]))[0]
    ops = ab.symmetry_ops("C4").float()
    near = ab.euler_to_matrix(torch.tensor([11.0]), torch.tensor([40.5]), torch.tensor([70.0]))[0]
    far = ab.euler_to_matrix(torch.tensor([100.0]), torch.tensor([120.0]), torch.tensor([10.0]))[0]
    A = torch.stack([A0, near, A0 @ ops[1], far, A0])[None]
    t = torch.tensor([[[0.0, 0], [0.5, 0], [0, 0], [0, 0], [20, 0]]])
    assert ab.distinct_candidates(A, t, ops, 3, 4.0, 3.0).tolist() == [[0, 3, 4]]
    assert ab.distinct_candidates(A, t, ops, 4, 4.0, 3.0).tolist() == [[0, 3, 4, 0]]      # padded with the best


def test_symmetrize_accumulators_matches_symmetric_insertion():
    """Inserting each image once and symmetrising the accumulators (refine_particles at pad 2) gives the same
    reconstruction as inserting it at every symmetry-related pose. (Pad 1: 17 % apart, the resampled accumulators
    lose a little at low and gain at high frequency, so refine_particles keeps the per-operator insertion there.)"""
    pad = 2
    dev = gpu.default()
    vol = _volume(_c3(BLOBS[:5])).to(dev)
    ops = ab.symmetry_ops("C3").to(dev)
    g = torch.Generator().manual_seed(3)
    n = 300
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rand(n, generator=g) * 180,
                           torch.rand(n, generator=g) * 360).to(dev)
    V = ab.Volume(BOX, dev, pad=2)
    V.set_real(vol)
    x = V.project(A)
    w = torch.ones(x.shape, device=dev)
    maps = []
    for sym_after in (False, True):
        R = ab.Volume(BOX, dev, pad=pad, grid_correct=True)
        R.insert(x, w, A, kmax=BOX / 2 - 1, ops=None if sym_after else ops)
        if sym_after:
            R.symmetrize(ops)
        ab._regularise_solve(R, 0.02)
        maps.append(R.real())
    rel = lambda a, b_: float((a - b_).norm() / b_.norm())
    assert rel(maps[1], maps[0]) < 0.05, rel(maps[1], maps[0])
    assert rel(maps[1], vol) < 1.1 * rel(maps[0], vol) + 0.01


def test_model_fsc_not_cut_at_classification_resolution(tmp_path, particles):
    """3D classes (n_models > 1): each class's half maps go to Nyquist, so its FSC falls and stays down. The run on one of our data sets
    (classes filtered to 10 A) showed curves that fell to ~0.1 at the filter edge and rose to ~0.2 behind it: the
    halves were reconstructed only 4 shells past res_a and the mask spread the low shells beyond. Classified here at
    40 A, a class FSC from halves reconstructed only 4 shells past res_a rises back to 0.27-0.44 after crossing 0.143;
    with halves to Nyquist it stays within +-0.05."""
    import json
    path, _ = particles
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    s.abinitio("k12_m2", "k12", n_starts=4, sgd_iter=12, n_iter=6, check_starts=2, drop_frac=0.0, n_models=2,
               class3d_res=40.0, class3d_iter=6)
    curves = json.load(open(os.path.join(s.workdir, "k12_m2", "fsc.json"), encoding="utf-8"))["curves"]
    for k in ("class1_sphere_masked", "class2_sphere_masked"):
        c = np.asarray(curves[k])
        cross = int(np.argmax(c < 0.143))
        assert cross > 0 and c[cross:].max() < 0.143, (k, c.round(2).tolist())


def test_consensus_map_nomask_is_unmasked(tmp_path, particles, monkeypatch):
    """n_models > 1, seeds "consensus": consensus.mrc (the job's consensus_map_nomask.mrc) is the consensus before its
    solvent mask and consensus_map.mrc that map masked once (before: the masked map, and the map masked twice). The
    dynamic mask is made from 30 A here (the synthetic set ends near 20 A, above the default 15 A)."""
    from celeris.maputil import read_mrc
    orig = ab.refine_particles

    def rp(*a, **k):
        k.setdefault("solvent_from_a", 30.0)
        return orig(*a, **k)
    monkeypatch.setattr(ab, "refine_particles", rp)
    path, _ = particles
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    s.abinitio("k12_m2", "k12", n_starts=4, sgd_iter=12, n_iter=6, check_starts=0, drop_frac=0.0, n_models=2,
               class3d_res=40.0, class3d_iter=3)
    nm, mk, mp = (read_mrc(os.path.join(s.workdir, "k12_m2", f))[0]
                  for f in ("consensus.mrc", "consensus_mask.mrc", "consensus_map.mrc"))
    out = mk <= 1e-6
    assert 0.2 < out.mean() < 0.99, out.mean()
    assert (np.abs(nm[out]) > 0).mean() > 0.2, (np.abs(nm[out]) > 0).mean()
    np.testing.assert_allclose(mp, nm * mk, rtol=1e-5, atol=1e-6 * float(np.abs(nm).max()))


@pytest.mark.parametrize("sym", ["T", "O", "I"])
def test_polyhedral_symmetrize_is_as_accurate_as_insertion(sym):
    """T / O / I: resampling the accumulators once recovers a map with the group's symmetry about as well as
    inserting every image at all |G| poses (errors vs the truth, box 32, 300 images: T 0.130 vs 0.120, O equal - its
    operators permute the grid axes - I 0.128 vs 0.174)."""
    dev = gpu.default()
    ops = ab.symmetry_ops(sym).double()
    blobs = [tuple((S @ torch.tensor([x, y, z], dtype=torch.float64)).tolist()) + (s * 0.8, w)
             for S in ops for x, y, z, s, w in BLOBS[:2]]
    vol = _volume(blobs).to(dev)
    ops = ops.float().to(dev)
    g = torch.Generator().manual_seed(5)
    n = 300
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rand(n, generator=g) * 180,
                           torch.rand(n, generator=g) * 360).to(dev)
    V = ab.Volume(BOX, dev, pad=2)
    V.set_real(vol)
    x = V.project(A)
    w = torch.ones(x.shape, device=dev)
    err = []
    for sym_after in (False, True):
        R = ab.Volume(BOX, dev, pad=2, grid_correct=True)
        R.insert(x, w, A, kmax=BOX / 2 - 1, ops=None if sym_after else ops)
        if sym_after:
            R.symmetrize(ops)
        ab._regularise_solve(R, 0.02)
        err.append(float((R.real() - vol).norm() / vol.norm()))
    assert err[1] < 1.2 * err[0] + 0.01, err


def test_independent_seeds_make_every_map(tmp_path, particles):
    """n_models > 1, seeds "independent": every map from its own share of the classes, particles in all of them."""
    path, _ = particles
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    summ = s.abinitio("k12_ind", "k12", n_starts=4, sgd_iter=8, n_iter=4, drop_frac=0.0, n_models=2,
                      seeds="independent", seed_rounds=1, max_box=48)
    assert len(summ["models"]) == 2 and all(m["particles"] > 0 for m in summ["models"]), summ["models"]
    assert summ["box"] <= 48 and "consensus" not in summ


def test_classes_to_volume_survives_an_empty_model():
    """n_models > 1 where some model is chosen by no class in an iteration (an InitialModel with 3 models failed at
    'too many values to unpack': the skipped model kept the raw top-k indices instead of their (ti, r, d) triple)."""
    import torch
    from celeris import abinitio as ab
    g = torch.Generator().manual_seed(1)
    img = torch.randn(1, 32, 17, generator=g, dtype=torch.float32) + 1j * torch.randn(1, 32, 17, generator=g)
    cls_ft = img.expand(4, -1, -1).contiguous().to(torch.complex64)      # four copies of one class: few models win
    vols, Ak, cc, zk, _ = ab.classes_to_volume(cls_ft, torch.ones(4), 160.0, 100.0, n_starts=2, n_iter=4,
                                               n_models=4, log=lambda *a: None)
    assert len(vols) == 4 and Ak.shape[:2] == (4, 4) and zk.shape == (4,)
    assert torch.bincount(zk, minlength=4).eq(0).any()                    # the case: a model no class chose


def test_start_check_judges_a_particle_start(tmp_path, particles, monkeypatch):
    """abinitio.run(particle_check=): a second map from a random start and the particles alone is judged against the
    class route's by the particles' cross-validated fit (here every difference is a tie: the 2D classes decide);
    whichever is kept, the orientations come out right."""
    monkeypatch.setattr(ab, "START_TIE", 10.0)
    from celeris import sgd3d
    path, A_true = particles
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    out = os.path.join(s.workdir, "chk")
    prm = ab.AbinitioParams(n_starts=4, sgd_iter=12, n_iter=6, check_starts=1, drop_frac=0.0)
    rs = sgd3d.RandomStart(rounds=20, batch_start=300, batch_end=600, res_end=15.0, n_starts=1)
    summ = ab.run(s.clf, s.results["k12"], out, prm, log=lambda *a: None, particle_check=rs)
    chk = summ["start_check"]
    assert chk["chosen"] in ("classes", "particles") and chk["fit_classes"] == chk["fit_classes"]
    assert chk["chosen_by"].startswith("2D classes")
    assert chk["chosen"] == ("particles" if chk["class_cc_particles"] > chk["class_cc_classes"] else "classes")
    assert min(chk["class_cc_particles"], chk["class_cc_classes"]) > 0.5, chk
    assert chk["map_agreement"] is not None and chk["map_agreement"] > 0.8, chk     # one structure from both routes
    pz = np.load(os.path.join(out, "poses.npz"))
    A_est = ab.euler_to_matrix(torch.tensor(pz["rot"]), torch.tensor(pz["tilt"]), torch.tensor(pz["psi"]))
    frac = _consistency(A_est, A_true[torch.as_tensor(pz["idx"])])
    assert frac >= 0.8, f"only {frac:.2f} of orientations consistent with the truth ({chk})"


def test_class_route_clamp_and_candidates(tmp_path, particles, monkeypatch):
    """AbinitioParams.sgd_positive: the share of the class route's SGD rounds whose batch map is clamped to >= 0 (0.5,
    as before it was a setting; 0 = none). sgd_candidates > 1: that many class-stage starts reach the particles
    before the SGD (1, as before: only the best class agreement)."""
    assert ab.AbinitioParams().sgd_positive == 0.5 and ab.AbinitioParams().sgd_candidates == 1
    path, A_true = particles
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("k12", K=12, n_iter=15)
    clamps = []
    real = ab.particle_sgd

    def sgd(*a, **kw):
        calls = []
        rsc = ab._real_space_constraints
        monkeypatch.setattr(ab, "_real_space_constraints",
                            lambda v, m, positive, center: (calls.append(bool(positive)), rsc(v, m, positive, center))[1])
        try:
            return real(*a, **kw)
        finally:
            monkeypatch.setattr(ab, "_real_space_constraints", rsc)
            clamps.append(calls)
    monkeypatch.setattr(ab, "particle_sgd", sgd)
    said = []
    for share, cand, want in ((0.5, 1, [True] * 4 + [False] * 4), (0.0, 2, [False] * 8)):
        clamps.clear(), said.clear()
        prm = ab.AbinitioParams(n_starts=3, sgd_iter=8, n_iter=3, drop_frac=0.0, sgd_positive=share, sgd_candidates=cand)
        ab.run(s.clf, s.results["k12"], os.path.join(s.workdir, f"c{cand}"), prm, log=lambda *a: said.append(" ".join(map(str, a))))
        assert clamps == [want], (share, clamps)
        assert sum("candidate start" in x for x in said) == (cand if cand > 1 else 0), said
