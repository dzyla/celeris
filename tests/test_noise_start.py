# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The starting noise spectrum of a 3D refinement (abinitio.noise_spectrum, refine_particles noise_start, Refine3D
noise_start): coloured noise recovered with the particle's signal left out, the
likelihood unchanged when images and map are rescaled together, deterministic, robust to outlier images, finite on empty
shells, pooling the halves carries nothing from one half's particles to the other. CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_noise_start.py
"""
from types import SimpleNamespace

import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, uimeta
from celeris.engine import Optics, ctf_2d, freqs, ft_resize, soft_circle

B, APIX, DIAM = 64, 3.0, 96.0
BOX_A = B * APIX
QUIET = dict(log=lambda *a: None)


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D, loaded as a 3D job does (image_mask_a -1: the box-edge
    window on every image, a soft circle at 1.5 x the particle radius for alignment)."""

    def __init__(self, x, ctf_p, optics, image_mask_a=-1.0):
        self.dev, self.bmax, self.box_a = torch.device("cpu"), B, BOX_A
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=DIAM, image_mask_a=image_mask_a)
        self.radius_a = DIAM / 2
        self.devs = [self.dev]
        if image_mask_a < 0:
            x = x * soft_circle(B, 0.85 * B / 2, 0.15 * B / 2, "cpu")
        self.X = torch.fft.rfft2(x, norm="forward")

    def _fetch(self, idx, dev, b):            # cropped to box b, as Classifier2D._fetch (the rescue works on a smaller box)
        return ft_resize(self.X[torch.as_tensor(idx)].to(dev), b)

    def _fetch_align(self, idx, dev, b):
        x = self._fetch(idx, dev, b)
        if not self.p.image_mask_a:
            return x
        m = soft_circle(b, 1.5 * self.radius_a / (BOX_A / b), 0.05 * b, dev)
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * m, norm="forward")


def _blobs(seed=4, n=30, spread=7.0):
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    for _ in range(n):
        c, s = torch.randn(3, generator=g) * spread, 1.2 + 1.5 * torch.rand(1, generator=g)
        v += torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    r2 = x * x + y * y + z * z
    return v * (r2 < (0.8 * DIAM / 2 / APIX) ** 2).float()


def _rotations(n, seed=7):
    g = torch.Generator().manual_seed(seed)
    return ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.acos(1 - 2 * torch.rand(n, generator=g))),
                              torch.rand(n, generator=g) * 360)


def _spectrum(k):
    """The simulated noise power per Fourier pixel (arbitrary scale): falls ~20 fold from low to high frequency."""
    return 1.0 / (1.0 + (k / 6.0) ** 2) + 0.05


def _coloured(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    fy, fx = freqs(B, "cpu")
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return torch.fft.irfft2(torch.fft.rfft2(torch.randn(n, B, B, generator=g)) * torch.sqrt(_spectrum(k)), s=(B, B))


def _simulate(n=600, signal=1.0, noise=1.0, seed=1, defocus=None):
    """Particles of _blobs at random poses with CTF + coloured noise: (images, ctf_p, optics, poses, map)."""
    v = _blobs()
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    A = _rotations(n)
    ctf_p = torch.zeros(n, 6)
    d = torch.linspace(9000.0, 20000.0, n) if defocus is None else defocus
    ctf_p[:, 0] = ctf_p[:, 1] = d[torch.randperm(n, generator=torch.Generator().manual_seed(seed))]
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(ctf_p, optics, fy, fx, BOX_A)
    s = torch.fft.irfft2(V.project(A) * c, s=(B, B), norm="forward")
    s = s / s.std()
    return signal * s + noise * _coloured(n, seed), ctf_p, optics, A, v, s


def _align_truth(n=1500, seed=11):
    """The mean power per shell of noise alone, through the same windows as alignment's images: what sigma2 should be."""
    x = _coloured(n, seed)
    clf = _Loaded(x, torch.zeros(n, 6), None)
    y = clf._fetch_align(torch.arange(n), "cpu", B)
    fy, fx = freqs(B, "cpu")
    sh = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().reshape(-1)
    ns = int(sh.max()) + 1
    return torch.zeros(ns).index_add_(0, sh, (y.abs() ** 2).mean(0).reshape(-1)) / torch.bincount(sh, minlength=ns).float().clamp_min(1)


def test_off_by_default():
    assert jobs.Refine3DSettings().noise_start is False
    assert "noise_start" in uimeta.TYPES["Refine3D"]["fields"]
    assert jobs.Refine3DSettings().noise_model == "residual"


def test_recovers_coloured_noise_without_the_signal():
    """Signal (image variance 0.25 of the noise's, far above real particles') + known coloured noise: the estimate is the
    noise as alignment reads it, to ~15 % at every shell to Nyquist; the whole image's power (particle_sgd's start, the
    "image" source) is above it where the signal is. A much stronger signal leaks out of the particle radius by its CTF
    delocalisation (variance 36 x the noise's at 9 - 20k A defocus: x 2 - 7 too high): not a real particle's case."""
    x, ctf_p, optics, _, _, _ = _simulate(n=1500, signal=0.5, noise=1.0)
    clf = _Loaded(x, ctf_p, optics)
    half = torch.arange(len(x)) % 2
    s2, info = ab.noise_spectrum(clf, torch.arange(len(x)), half, **QUIET)
    assert info["source"] == "background"
    truth = _align_truth()
    r = (s2[:len(truth)] / truth)[3:B // 2]
    assert r.min() > 0.82 and r.max() < 1.15, r
    whole = (clf._fetch_align(torch.arange(len(x)), "cpu", B).abs() ** 2)
    fy, fx = freqs(B, "cpu")
    sh = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().reshape(-1)
    p = torch.zeros(int(sh.max()) + 1).index_add_(0, sh, whole.mean(0).reshape(-1)) / torch.bincount(sh).float().clamp_min(1)
    assert float((p[:len(truth)] / truth)[3:10].mean()) > 1.1 * float(r[:7].mean())


def test_amplitude_rescale_leaves_poses_and_likelihood():
    """Images and map rescaled together (a x, a V): the estimate scales by a^2, the likelihood of every pose is the same,
    so the posterior's calibration holds; with sigma2 = 1 (off) the same poses win but the log-likelihoods change by a^2."""
    n = 150
    x, ctf_p, optics, A, v, s = _simulate(n=n, signal=1.0, noise=0.7)
    # (the map on the images' scale: the signal was normalised after the projection)
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(ctf_p, optics, fy, fx, BOX_A)
    v = v / torch.fft.irfft2(V.project(A) * c, s=(B, B), norm="forward").std()
    idx, half = torch.arange(n), torch.arange(n) % 2
    t = torch.zeros(n, 2)
    results = {}
    for a in (1.0, 0.01):
        clf = _Loaded(a * x, ctf_p, optics)
        Vs = ab.Volume(B, "cpu")
        Vs.set_real(a * v)
        ab.lowpass(Vs, 15.0, BOX_A)
        s2, _ = ab.noise_spectrum(clf, idx, half, **QUIET)
        hyp = _rotations(n, seed=3)[:, None]
        cand = torch.cat([A[:, None], hyp], 1)
        ll_on, _ = ab.score_poses(clf, idx, cand, t, [Vs, Vs], half, 15.0, sigma2=s2)
        ll_off, _ = ab.score_poses(clf, idx, cand, t, [Vs, Vs], half, 15.0)
        results[a] = dict(s2=s2, on=ll_on, off=ll_off)
    r1, r2 = results[1.0], results[0.01]
    g = r1["s2"] > 0
    assert torch.allclose(r2["s2"][g], r1["s2"][g] * 1e-4, rtol=1e-3)
    assert torch.allclose(r2["on"], r1["on"], rtol=1e-3, atol=1e-3)
    assert torch.allclose(r2["off"], r1["off"] * 1e-4, rtol=1e-3, atol=1e-10)
    # calibrated: the posterior between true and random pose is decided, and not by the scale
    p_on = torch.softmax(r1["on"], 1)[:, 0]
    assert float(p_on.median()) > 0.9
    assert (r2["on"].argmax(1) == r1["on"].argmax(1)).all() and (r2["off"].argmax(1) == r1["off"].argmax(1)).all()
    # off, at the scale of norm="forward" spectra the same difference is no evidence at all
    assert float(torch.softmax(r1["off"], 1)[:, 0].median()) < 0.6


def test_refine_poses_stable_under_rescale():
    n = 150
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.7)
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(ctf_p, optics, fy, fx, BOX_A)
    v = v / torch.fft.irfft2(V.project(A) * c, s=(B, B), norm="forward").std()
    off = ab.rotz(torch.full((n,), 3.0)) @ A
    out = []
    for a in (1.0, 0.01):
        clf = _Loaded(a * x, ctf_p, optics)
        _, A_, t_, *_ = ab.refine_particles(clf, torch.arange(n), off.clone(), torch.zeros(n, 2), [a * v], n_iter=2,
                                            res_start=15.0, step_start=3.0, step_min=1.5, sym="C1", rescue_frac=0.0,
                                            noise_start=True, **QUIET)
        out.append((A_, t_))
    Q = out[0][0].transpose(1, 2) @ out[1][0]
    deg = torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float((deg > 0.5).float().mean()) < 0.02, deg.max()
    assert ab.refine_particles.last_noise_start["source"] == "background"
    lo, med, hi = ab.refine_particles.last_noise_start["start_over_residual"]
    assert 0.5 < med < 1.5, (lo, med, hi)                # the same quantity as the residual spectrum it stands in for


def test_deterministic_and_spans_defocus():
    x, ctf_p, optics, *_ = _simulate(n=800)
    clf = _Loaded(x, ctf_p, optics)
    idx, half = torch.arange(800), torch.arange(800) % 2
    seen = []
    fetch = clf._fetch
    clf._fetch = lambda j, d, b: (seen.append(torch.as_tensor(j).clone()), fetch(j, d, b))[1]
    torch.manual_seed(1)
    a, _ = ab.noise_spectrum(clf, idx, half, n_per_half=100, **QUIET)
    picked = torch.cat(seen)
    seen.clear()
    torch.manual_seed(999)
    b, _ = ab.noise_spectrum(clf, idx, half, n_per_half=100, **QUIET)
    assert torch.equal(a, b) and torch.equal(picked, torch.cat(seen))
    assert len(picked) == 200
    d = ctf_p[picked, 0]
    all_d = ctf_p[:, 0]
    assert float(d.min()) < float(torch.quantile(all_d, 0.02)) and float(d.max()) > float(torch.quantile(all_d, 0.98))
    assert abs(float(d.median()) - float(all_d.median())) < 0.05 * float(all_d.median())


def test_outlier_images_do_not_move_it():
    n = 800
    x, ctf_p, optics, *_ = _simulate(n=n)
    idx, half = torch.arange(n), torch.arange(n) % 2
    a, _ = ab.noise_spectrum(_Loaded(x, ctf_p, optics), idx, half, **QUIET)
    bad = x.clone()
    which = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:n // 40]         # 2.5 % of images
    bad[which] *= 30.0
    b, _ = ab.noise_spectrum(_Loaded(bad, ctf_p, optics), idx, half, **QUIET)
    r = (b / a)[3:B // 2]
    assert r.max() < 1.15 and r.min() > 0.85, r
    plain = float((bad[which].pow(2).sum() + x[torch.ones(n, dtype=bool).index_fill_(0, which, False)].pow(2).sum())
                  / x.pow(2).sum())
    assert plain > 10                                                 # a plain mean would have moved tenfold


def test_poor_and_empty_shells_are_floored():
    """Shells beyond the data's band (Fourier-cropped stacks) are empty and shell 0 has one pixel: finite, positive weights."""
    x, ctf_p, optics, *_ = _simulate(n=300)
    clf = _Loaded(x, ctf_p, optics)
    fy, fx = freqs(B, "cpu")
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    clf.X = clf.X * (k <= B / 3)
    idx, half = torch.arange(300), torch.arange(300) % 2
    s2, info = ab.noise_spectrum(clf, idx, half, **QUIET)
    assert torch.isfinite(1 / s2).all() and (s2 > 0).all()
    good = s2[3:B // 3 - 2]
    assert float(s2.min()) >= 1e-3 * float(good.median()) * 0.5        # the floor
    assert len(s2) == int(k.max()) + 2
    assert 1 / float(s2[B // 2]) <= 1 / float(1e-3 * good.median()) * 2


def test_no_background_falls_back_to_the_image():
    """Images loaded with the particle mask hold nothing outside it: whole-image power, and it says so."""
    x, ctf_p, optics, *_ = _simulate(n=300)
    clf = _Loaded(x * soft_circle(B, DIAM / 2 / APIX, 0.05 * B, "cpu"), ctf_p, optics, image_mask_a=0.0)
    s2, info = ab.noise_spectrum(clf, torch.arange(300), torch.arange(300) % 2, **QUIET)
    assert info["source"] == "image" and (s2 > 0).all()


def test_pooling_carries_no_particle_between_halves():
    """One half's particles replaced by another map's: the other half's spectrum is untouched (it reads only its own
    images), and the pooled number barely moves since it is read outside the particle. On pure noise from one start map
    the two half reconstructions stay independent beyond the start with the estimate as without it."""
    n = 1200
    x, ctf_p, optics, *_ = _simulate(n=n, signal=0.5)
    half = torch.arange(n) % 2
    idx = torch.arange(n)
    s_a, ia = ab.noise_spectrum(_Loaded(x, ctf_p, optics), idx, half, **QUIET)
    # half 1: a different particle, same noise (signal stays inside the particle radius)
    v2 = _blobs(seed=23)
    V = ab.Volume(B, "cpu")
    V.set_real(v2)
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(ctf_p, optics, fy, fx, BOX_A)
    s2 = torch.fft.irfft2(V.project(_rotations(n, seed=9)) * c, s=(B, B), norm="forward")
    y = x.clone()
    h1 = half == 1
    y[h1] = 0.5 * s2[h1] / s2.std() + _coloured(n, 1)[h1]
    s_b, ib = ab.noise_spectrum(_Loaded(y, ctf_p, optics), idx, half, **QUIET)
    assert ia["halves"][0] == ib["halves"][0]
    r = (s_b / s_a)[8:B // 2]
    assert r.max() < 1.1 and r.min() > 0.9, r
    assert ia["halves_max_ratio"] < 2.0
    # the null
    noise = _coloured(n, 5)
    noise = noise / noise.std()
    clf = _Loaded(noise, ctf_p, optics)
    v = _blobs(seed=31)
    A = _rotations(n, seed=17)
    fsc = {}
    for on in (False, True):
        _, _, _, _, f, _, vols = ab.refine_particles(clf, idx, A.clone(), torch.zeros(n, 2), [v], n_iter=3, half=half,
                                                     res_start=24.0, step_start=6.0, step_min=3.0, rescue_frac=0.0,
                                                     noise_start=on, **QUIET)
        fu = ab.fsc(vols[0][0], vols[0][1])
        fsc[on] = float(fu[B // 6:B // 2 - 2].abs().mean())
    assert fsc[True] < 0.12 and fsc[True] < fsc[False] + 0.03, fsc


def test_white_noise_mode_stays_white():
    n = 100
    x, ctf_p, optics, A, v, _ = _simulate(n=n)
    clf = _Loaded(x, ctf_p, optics)
    msgs = []
    ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=1, res_start=15.0, step_start=3.0,
                        step_min=3.0, rescue_frac=0.0, noise_model="white", noise_start=True, log=msgs.append)
    assert ab.refine_particles.last_noise_start is None
    assert any("noise_start ignored" in m for m in msgs)
    ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=1, res_start=15.0, step_start=3.0,
                        step_min=3.0, rescue_frac=0.0, **QUIET)
    assert ab.refine_particles.last_noise_start is None    # off: nothing estimated


def test_coloured_weights_help_a_global_search_at_low_snr():
    """The mechanism itself: strong low-frequency coloured noise on weak signal, one global search at a band where the
    weights matter. With the estimate at least as many particles find their pose as with equal weights."""
    n = 400
    x, ctf_p, optics, A, v, s = _simulate(n=n, signal=0.35, noise=1.0)
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    fy, fx = freqs(B, "cpu")
    c = ctf_2d(ctf_p, optics, fy, fx, BOX_A)
    scale = torch.fft.irfft2(V.project(A) * c, s=(B, B), norm="forward").std()
    Vs = ab.Volume(B, "cpu")
    Vs.set_real(0.35 * v / scale)
    clf = _Loaded(x, ctf_p, optics)
    idx, half = torch.arange(n), torch.arange(n) % 2
    s2, _ = ab.noise_spectrum(clf, idx, half, **QUIET)
    ok = {}
    for name, sg in (("off", None), ("on", s2)):
        Ag, _, _ = ab.global_search(clf, idx, torch.eye(3).expand(n, 3, 3), torch.zeros(n, 2), [Vs, Vs], half, 8.0, 12.0,
                                    sigma2=sg, box=B, **QUIET)
        Q = Ag.transpose(1, 2) @ A
        deg = torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
        ok[name] = float((deg < 15).float().mean())
    print(ok)
    assert ok["on"] >= ok["off"] - 0.01, ok


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
