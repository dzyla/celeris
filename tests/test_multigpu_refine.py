# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The same refinement on one GPU and on several (refine_particles' shares: abinitio.on_devices, E-step and
back-projection on each GPU, accumulators added on the master) gives the same particles and maps within float
summation noise.

Simulated particles (a lumpy map, random poses, CTF, white noise), refined from perturbed poses as
tests/test_refine_honesty.py does, with Refine3D's defaults that touch the shares (rescue searches, per-particle
scale, sub-pixel shifts, dynamic solvent mask). Pass rule and the numbers measured on real data:
records/benchmarks/multigpu-determinism.md (scripts/multigpu_determinism.py).

On the CPU a second "device" is torch.device("cpu", 0): it compares unequal to the master's torch.device("cpu"), so
its share takes the device-dependent paths of another GPU's share (`.to(d)` copies, its own accumulators added on the
master), with CPU memory and kernels.
Until 2026-12 the master's local search read the particles' shifts through a view of the master array (`.to(d)` of a
tensor already on d is the tensor itself) and overwrote them before the sub-pixel residual terms used them: on the
master the contrast scale, score and noise spectrum were taken at the starting shift, on every other GPU at the stored
sub-pixel pose - two GPUs disagreed with one in every particle's scale after one iteration, and in 76 % of the poses
(> 0.1 deg) after eight (box 64, two RTX PRO 4500; one-GPU repeats 0.02 %).

    pytest -q tests/test_multigpu_refine.py         (CPU test ~1 min; the GPU test needs two GPUs of one model)
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab, gpu
from celeris.engine import Optics, ctf_2d, freqs, ft_resize
from celeris.maputil import kgrid3

APIX = 2.5


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D, on the given devices (master first)."""

    def __init__(self, X, ctf_p, optics, diameter_a, devs):
        b = X.shape[-2]
        self.devs, self.dev = list(devs), devs[0]
        self.bmax, self.box_a = b, b * APIX
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=diameter_a, image_mask_a=0.0)
        self.radius_a = diameter_a / 2
        self.X = X.to(self.dev)
        self.N = len(X)

    def _fetch(self, idx, dev, b, kmax=None):
        return ft_resize(self.X[torch.as_tensor(idx, device=self.X.device)], b).to(dev)

    _fetch_align = _fetch


def _particles(dev, B, N):
    rng = np.random.default_rng(0)
    g = np.arange(B) - B // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((B, B, B), np.float32)
    for _ in range(200):
        c = rng.normal(0, 5.5 * B / 64, 3)
        w = rng.uniform(0.8, 1.6) * B / 64
        vol += rng.uniform(0.5, 1.5) * np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * w ** 2))
    truth = torch.as_tensor(vol / vol.std()).to(dev)
    V = ab.Volume(B, dev)
    V.set_real(truth)
    gen = torch.Generator().manual_seed(5)
    A = ab.euler_to_matrix(torch.rand(N, generator=gen) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=gen) * 2 - 1)),
                           torch.rand(N, generator=gen) * 360 - 180).float()
    t = (torch.rand(N, 2, generator=gen) - 0.5) * 6.0
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 8000 + 17000 * torch.rand(N, generator=gen)
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(B, dev)
    box_a = B * APIX
    xs = []
    for i in range(0, N, 500):
        sl = slice(i, i + 500)
        P = V.project(A[sl].to(dev)) * ctf_2d(ctf_p[sl].to(dev), optics, fy, fx, box_a)
        ph = torch.exp(-2j * np.pi / box_a * (fx[None, None] * t[sl, 0, None, None].to(dev)
                                               + fy[None, :, None] * t[sl, 1, None, None].to(dev)))
        xs.append(torch.fft.irfft2(P * ph, s=(B, B), norm="forward"))
    x = torch.cat(xs)
    x = x / float(x.std()) + 4.0 * torch.randn(x.shape, generator=torch.Generator().manual_seed(6)).to(dev)
    start = torch.fft.irfftn(torch.fft.rfftn(truth) * (kgrid3(B, dev) <= box_a / 15.0), s=truth.shape)
    gv = torch.Generator().manual_seed(9)
    v = torch.randn(N, 3, generator=gv)
    v = v / v.norm(dim=1, keepdim=True) * np.deg2rad(3.0) * torch.randn(N, 1, generator=gv).abs()
    K = torch.zeros(N, 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    A0 = torch.matrix_exp(K - K.transpose(1, 2)) @ A
    t0 = t + torch.randn(t.shape, generator=torch.Generator().manual_seed(3))
    return torch.fft.rfft2(x, norm="forward"), ctf_p, optics, start, A0, t0


def _refine(devs, data, n_iter, min_share=2000):
    X, ctf_p, optics, start, A0, t0 = data
    B, N = X.shape[-2], len(X)
    clf = _Loaded(X, ctf_p, optics, 0.75 * B * APIX, devs)
    shares = []
    real = ab.on_devices

    def counted(clf_, n, work, min_share_=2000):
        shares.append(max(1, min(len(ab._devices(clf_)), n // min_share)))
        return real(clf_, n, work, min_share)
    ab.on_devices = counted
    try:
        with gpu.use(devs[0]):
            _, Af, tf, _, _, _, vols = ab.refine_particles(
                clf, torch.arange(N), A0, t0, [start.to(devs[0])], n_iter=n_iter, res_start=15.0, box=B,
                solvent_mask="auto", particle_scale=True, subpixel=True, rescue_frac=1.0, rescue_at=(2, 4),
                rescue_shift=30.0, rescue_res=30.0, rescue_topk=16, log=lambda *a: None)
            mask = ab.refine_particles.last_mask
            mask = ab.fsc_sphere(B, clf.p.diameter_a, APIX, devs[0]) if mask is None else mask
            h1, h2 = (vols[0][h].real().double().cpu() for h in (0, 1))
            fsc = ab.corrected_masked_fsc(vols[0][0].real(), vols[0][1].real(), mask).double().cpu()
    finally:
        ab.on_devices = real
    return dict(A=Af.double().cpu(), t=tf.double().cpu(), h1=h1, h2=h2, fsc=fsc, shares=max(shares),
                scale=ab.refine_particles.last_scale.double().clone(),
                score=ab.refine_particles.last_score.double().clone())


def _angle(A, B_):
    """Angle (deg) between rotations: 2 asin(|A - B|_F / sqrt(8)) - exact, and without arccos' floor near 1 (~0.05 deg
    between equal float32 matrices)."""
    return torch.rad2deg(2 * torch.asin(((A - B_).flatten(1).norm(dim=1) / 8 ** 0.5).clamp(max=1)))


def _cross(fsc) -> int:
    """First shell (from 1) below 0.143; the number of shells when the curve never drops below it."""
    below = np.nonzero(fsc[1:].numpy() < 0.143)[0]
    return int(below[0]) + 1 if len(below) else len(fsc)


def _cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def test_another_devices_share_is_the_masters():
    """One iteration, every particle: a share on a second device ("cpu", 0) gives the same poses, shifts, contrast
    scales and scores as on the master, and the same maps but for the order of the accumulators' sums."""
    cpu, cpu0 = torch.device("cpu"), torch.device("cpu", 0)
    data = _particles(cpu, 32, 600)
    one = _refine([cpu], data, 1, min_share=100)
    two = _refine([cpu, cpu0], data, 1, min_share=100)
    assert one["shares"] == 1 and two["shares"] == 2, (one["shares"], two["shares"])
    assert torch.equal(one["A"], two["A"]) and torch.equal(one["t"], two["t"])
    for k in ("scale", "score"):
        d = (one[k] - two[k]).abs()
        assert float(d.max()) < 1e-5, (k, float(d.max()), int((d > 1e-5).sum()))
    for h in ("h1", "h2"):
        assert _cc(one[h], two[h]) > 0.999999, (h, _cc(one[h], two[h]))


@pytest.mark.skipif(not gpu.available() or gpu.count() < 2, reason="needs two GPUs")
def test_two_gpus_give_one_gpus_refinement():
    names = {gpu.name(0), gpu.name(1)}
    if len(names) != 1:
        pytest.skip(f"two GPUs of one model needed (results differ between models): {names}")
    d0, d1 = gpu.device(0), gpu.device(1)
    data = _particles(d0, 64, 2 * 2200)          # two shares of on_devices (min_share 2000)
    one = _refine([d0], data, 8)
    two = _refine([d0, d1], data, 8)
    assert one["shares"] == 1 and two["shares"] == 2, (one["shares"], two["shares"])
    ang = _angle(one["A"], two["A"])
    dt = (one["t"] - two["t"]).norm(dim=1) * APIX
    print("1 vs 2 GPUs:", dict(over_0p1_deg=float((ang > 0.1).float().mean()),
                               over_1_deg=float((ang > 1).float().mean()),
                               angle_max=float(ang.max()), shift_over_0p5_a=float((dt > 0.5).float().mean()),
                               cc_h1=_cc(one["h1"], two["h1"]), cc_h2=_cc(one["h2"], two["h2"]),
                               fsc_max_diff=float((one["fsc"] - two["fsc"]).abs().max())))
    # the tolerance of the pass rule (benchmarks/multigpu-determinism.md): float summation noise only
    assert float((ang > 0.1).float().mean()) <= 0.01, float((ang > 0.1).float().mean())
    assert float((ang > 1.0).float().mean()) <= 0.002, float((ang > 1.0).float().mean())
    assert float((dt > 0.5).float().mean()) <= 0.01, float((dt > 0.5).float().mean())
    for h in ("h1", "h2"):
        assert _cc(one[h], two[h]) > 0.9999, (h, _cc(one[h], two[h]))
    k, k2 = _cross(one["fsc"]), _cross(two["fsc"])
    assert abs(k - k2) <= 1, (k, k2)
    assert float((one["fsc"] - two["fsc"]).abs().max()) < 0.01
