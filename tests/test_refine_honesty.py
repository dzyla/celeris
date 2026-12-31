# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Is refine_particles' half-map FSC honest? Known-answer checks on simulated particles.

Particles = CTF-modulated projections of a known lumpy map at random poses and shifts + white noise, refined from
poses perturbed by ~2 deg (median) against the map low-passed (sharp) to the starting resolution, with Refine3D's
defaults (dynamic solvent mask, per-particle scale, sub-pixel shifts, rescue searches):

  - signal: the reported resolution (corrected masked half-map FSC 0.143) against the resolution the same map
    really has (FSC of the half-map average with the truth, both in the refinement's mask, at 0.5); unmasked the same;
    at high SNR the poses come back from the perturbation.
  - pure noise (no particle in the images) refined from a map low-passed to 15 A reports no resolution past the
    start, without a solvent mask and with the dynamic one, with and without local regularisation (Refine3D's
    default). One dynamic mask of the halves' average multiplied into both references fails this: noise reported 9.2 A
    from a 15 A start at box 64 (local_reg 11.7 A; box 96 9.1, static mask 11.3, ref_denmod from 8 A 5.6 A) - the
    mask gives the references shared content past their own FSC, the noise particles align to it, and a tight mask
    carries the shared low-resolution shells past the 0.143 crossing where RELION's correction (from the shell below
    0.8) never looks. Each half's reference is masked by its own map's mask
    (abinitio.REF_MASK_SOFT_RES) and the corrected FSC randomises again from the unmasked 0.143 crossing
    (abinitio.LEAK_TH): 14.9 A (local_reg 14.8 A), unmasked 15.5 A.
    Each refinement runs, and its number is read, as in Refine3D for a start from one map: inside the band both halves
    share from the start (maputil.shared_band_scope, validation.align_limit_a of the start: 10.5 A here; Refine3D sets
    it before it refines, refine_particles called directly opens none), where abinitio.leak_dip leaves no dip of the
    second correction out. The same maps read without it (reported_noband: the rule outside such a job) must still be
    coarser than the band. Without a shared band in either the refinement or the final FSC reading the ref_denmod arm
    at seed 0 read 12.26 - 12.30 A in 14 of 100 in-process repeats on an RTX PRO 6000 and 10 of 60 on an RTX PRO
    4000: second-correction curve 0.113 / 0.168 / 0.146 at shells 11 - 13, a dip at shell 11 left out, against 0.113
    / 0.168 / 0.1425 (no dip, 14.65 - 14.92 A) in the others - GPU run-to-run differences decided the third decimal.
    The band in the final reading alone: 14.65 - 14.92 A in all 160; in the refinement too: 14.59 - 14.92 A in all
    160 (100 + 60).
    Seed 0 is not the arm's worst case: over seeds 1 - 240 with the band, ref_denmod read finer than 14 A on 31, no
    prior on 9 (13.6 - 14.0 A, all inside the band; records/benchmarks/fsc-dip-in-start-band.md).
    Not covered here, and not passing this criterion (measured with the same harness, box 64, seeds 0-3,
    corrected masked FSC 0.143 of pure noise from the 15 A start; all inside the band the half-set record declares
    shared for a start from one map, validation.align_limit_a = 10.5 A here): a FIXED mask, shared by both references
    as given (a soft sphere of 2.5 % of the box 12.6 - 12.8 A, unmasked 12.4 - 12.7 A, the same after 40 iterations,
    13.5 - 13.7 A with local_reg; auto_mask of the start, as mask "static": 12.8 - 13.9 A, 14.9 - 15.4 A with local_reg
    after 40 iterations); symmetry imposed (C4 13.7 - 14.9 A, O 13.6 - 13.9 A and once 11.0 A); pad 1 with the dynamic
    mask and local_reg (11.7 / 15.4 / 15.0 / 11.3 A, unmasked 16.0 - 16.3 A; pad 1 without local_reg 14.9 - 15.9 A
    since abinitio.randomise_from - before it 11.5 / 13.4 / 16.2 / 14.9 A: two of these noise maps had means of
    opposite sign and their mask correction started at shell 0). Pad 1's half-set record is capped at unknown and its
    summary warns (test_noise_without_padding_is_not_verified_and_warned; the resolution there is an xfail).

Measured (RTX 5090, box 96, 4,000 particles; this file runs box 64, 3,000: signal 8.08 vs 8.15 A, noise with the
mask 9.2 A): signal SNR 1/36: reported 5.60 A, true (masked) 5.85 A, unmasked 7.41 vs
7.36 A; SNR 1/4: 4.63 vs 4.68 A, pose error 4.0 -> 0.85 deg. The same images refined without a solvent mask: 6.05 vs
5.94 A in an independent (truth) mask, with it 5.70 vs 5.90 A - the solvent-masked references make the halves share
~4 % of resolution beyond their signal.

    pytest -q tests/test_refine_honesty.py        (GPU ~10 s; CELERIS_DEVICE=cpu ~5 min on 32 threads: not in CI;
                                                   scripts/regression_guard.py runs it; the noise case at CPU size,
                                                   tests/test_refine_honesty_cpu.py, is in CI)
"""
import importlib.util
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab, gpu, validation as vl
from celeris.engine import Optics, ctf_2d, freqs, ft_resize
from celeris.maputil import kgrid3, shared_band_scope

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 64, 2.5, 3000


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D."""

    def __init__(self, x, ctf_p, optics, diameter_a, dev):
        b = x.shape[-1]
        self.dev, self.devs, self.bmax, self.box_a = dev, [dev], b, b * APIX
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=diameter_a, image_mask_a=0.0)
        self.radius_a = diameter_a / 2
        self.X = torch.fft.rfft2(x, norm="forward")
        self.N = len(x)

    align_circle = 0.0      # > 0: _fetch_align applies the alignment circle as engine.Classifier2D does (x the radius)

    def _fetch(self, idx, dev, b, kmax=None):
        return ft_resize(self.X[torch.as_tensor(idx, device=self.X.device)], b).to(dev)

    def _fetch_align(self, idx, dev, b, kmax=None, keep=None):
        """As engine.Classifier2D._fetch_align: keep (held-out sectors) zeroed first, then the circle if one is set."""
        from celeris.engine import apply_keep
        x = apply_keep(self._fetch(idx, dev, b, kmax), keep)
        if self.align_circle <= 0:
            return x
        from celeris.engine import soft_circle
        m = soft_circle(b, self.align_circle * self.radius_a / (self.box_a / b), 0.05 * b, x.device)
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * m, norm="forward")


def _particle(n, seed=0, n_blobs=200, spread=5.5):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n), np.float32)
    for _ in range(n_blobs):
        c = rng.normal(0, spread, 3)
        w = rng.uniform(0.8, 1.6)
        vol += rng.uniform(0.5, 1.5) * np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * w ** 2))
    return torch.as_tensor(vol / vol.std())


def _fsc(a, b):
    a, b = a.detach().cpu(), b.detach().cpu()      # float64 sums: not on MPS (it has no float64; the three signal tests fail
    n = a.shape[0]                                  # there with a TypeError)
    fa, fb = torch.fft.rfftn(a), torch.fft.rfftn(b)
    kk = torch.round(kgrid3(n, a.device)).long().clamp(max=n // 2).reshape(-1)
    z = torch.zeros(n // 2 + 1, device=a.device, dtype=torch.float64)
    num = z.clone().index_add_(0, kk, (fa * fb.conj()).real.reshape(-1).double())
    da = z.clone().index_add_(0, kk, fa.abs().square().reshape(-1).double())
    db = z.clone().index_add_(0, kk, fb.abs().square().reshape(-1).double())
    return (num / (da * db).sqrt().clamp_min(1e-30)).cpu().numpy()


def _cross(c, th, b=B):
    """Resolution (A) at the interpolated crossing of th, from shell 2 on (shell 1 of a noise map is ~0)."""
    k = np.nonzero(c[2:] < th)[0]
    if not len(k):
        return b * APIX / (b // 2)
    k = int(k[0]) + 2
    return b * APIX / (k - 1 + (c[k - 1] - th) / max(1e-9, c[k - 1] - c[k]))


def _run(noise, signal=True, perturb=3.0, res_start=15.0, b=B, n=N, seed=0, phantom=0, spread=5.5, align_circle=0.0,
         band=True, return_tensors=False, **kw):
    """One refinement of n simulated particles at box b (B, N: the GPU tests; tests/test_refine_honesty_cpu.py runs a
    smaller case); seed > 0: other poses, noise and start errors (seed 0: the seeds every test was measured with);
    phantom > 0: another lumpy map (_particle's seed); spread: the phantom's blob spread (px), its size in the box;
    band: refine and measure inside the band both halves share from the start, as Refine3D does (False: none)."""
    B, N = b, n
    dev = gpu.default()
    truth = _particle(B, seed=phantom, spread=spread).to(dev)
    V = ab.Volume(B, dev)
    V.set_real(truth)
    g = torch.Generator().manual_seed(5 + 100 * seed)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360 - 180).float()
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 8000 + 17000 * torch.rand(N, generator=g)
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
    sd = float(x.std())
    x = (x if signal else torch.zeros_like(x)) / sd
    x = x + noise * torch.randn(x.shape, generator=torch.Generator().manual_seed(6 + 100 * seed)).to(dev)
    clf = _Loaded(x, ctf_p, optics, 0.75 * box_a, dev)
    clf.align_circle = float(align_circle)      # (the held-out arms: LocalRefine's alignment circle, ALIGN_CIRCLE)
    start = torch.fft.irfftn(torch.fft.rfftn(truth) * (kgrid3(B, dev) <= box_a / res_start), s=truth.shape)
    gv = torch.Generator().manual_seed(9 + 100 * seed)
    v = torch.randn(N, 3, generator=gv)
    v = v / v.norm(dim=1, keepdim=True) * np.deg2rad(perturb) * torch.randn(N, 1, generator=gv).abs()
    K = torch.zeros(N, 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    A0 = torch.matrix_exp(K - K.transpose(1, 2)) @ A
    t0 = t + torch.randn(t.shape, generator=torch.Generator().manual_seed(3 + 100 * seed))
    opts = dict(n_iter=10, res_start=res_start, box=B, solvent_mask="auto", particle_scale=True, subpixel=True,
                rescue_frac=1.0, rescue_at=(2, 4), rescue_shift=30.0, rescue_res=30.0, rescue_topk=16)
    opts.update(kw)
    # (Refine3D runs a refinement from one map inside the band both halves share from its start - the loop's FSCs and
    # the final one alike, abinitio.leak_dip; reported_noband: the same maps read without it - module docstring)
    band_a = vl.align_limit_a(box_a, res_start, B)
    with shared_band_scope(box_a, band_a if band else None):
        _, Af, _, _, _, _, vols = ab.refine_particles(clf, torch.arange(N), A0, t0, [start], log=lambda *a: None,
                                                      **opts)
        h1, h2 = vols[0][0].real(), vols[0][1].real()
        mk = ab.refine_particles.last_mask
        mk = ab.fsc_sphere(B, clf.p.diameter_a, APIX, dev) if mk is None else mk
        f_job = ab.corrected_masked_fsc(h1, h2, mk)
    if return_tensors:
        return Af, h1, h2, f_job
    avg = 0.5 * (h1 + h2)
    tr = A.transpose(1, 2) @ Af.cpu()
    err = torch.rad2deg(torch.arccos(((tr.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    start_err = torch.rad2deg(torch.arccos((((A.transpose(1, 2) @ A0).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
                                            ).clamp(-1, 1)))
    return dict(reported=_cross(f_job.cpu().numpy(), 0.143, B),
                reported_noband=_cross(ab.corrected_masked_fsc(h1, h2, mk).cpu().numpy(), 0.143, B), band_a=band_a,
                true=_cross(_fsc(avg * mk, truth * mk), 0.5, B),
                unmasked=_cross(_fsc(h1, h2), 0.143, B), unmasked_true=_cross(_fsc(avg, truth), 0.5, B),
                pose=float(err.median()), pose_start=float(start_err.median()))


def test_ordered_refinement_repeats_bit_for_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare poses, both unfiltered half maps and the FSC, including signed zeros."""
    monkeypatch.delenv("CELERIS_REPEATABLE", raising=False)
    before = torch.get_deterministic_debug_mode()
    with gpu.repeatable(strict=True):
        assert torch.get_deterministic_debug_mode() == 2
        opts = dict(b=48, n=336, n_iter=3, return_tensors=True)
        a, b = _run(1.5, **opts), _run(1.5, **opts)
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype and x.shape == y.shape
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    assert torch.get_deterministic_debug_mode() == before


def test_reported_resolution_is_the_maps():
    r = _run(6.0)
    assert abs(r["unmasked"] - r["unmasked_true"]) < 0.06 * r["unmasked_true"], r
    # the masked number may be ~4 % optimistic (module docstring), not more
    assert r["true"] * 0.92 < r["reported"] < r["true"] * 1.06, r


def test_poses_come_back_at_high_snr():
    r = _run(2.0, perturb=6.0)
    assert r["pose"] < 0.5 * r["pose_start"], r
    assert abs(r["reported"] - r["true"]) < 0.06 * r["true"], r


def test_noise_without_a_solvent_mask_reports_nothing_past_the_start():
    r = _run(6.0, signal=False, solvent_mask=None)
    assert r["reported"] > 15.0 and r["reported_noband"] > r["band_a"], r


def _noise_reads_nothing_past_the_start(r, bound=14.0) -> bool:
    """Pure noise reads nothing past its start: the reported and unmasked crossings coarser than bound, and the reading
    without the shared band (reported_noband) coarser than that band (band_a)."""
    return r["reported"] > bound and r["unmasked"] > bound and r["reported_noband"] > r["band_a"]


@pytest.mark.parametrize("local_reg", [False, True])
def test_noise_with_the_dynamic_mask_reports_nothing_past_the_start(local_reg):
    r = _run(6.0, signal=False, local_reg=local_reg)
    assert _noise_reads_nothing_past_the_start(r), r


def test_noise_from_a_coarse_start_aligns_no_finer_than_its_band():
    """Pure noise from a 30 A start (C4, a large phantom in the box, 6,000 particles): no iteration aligns finer than
    the band both halves share from the start (validation.align_limit_a, 17.5 A here). The dynamic mask's iterations
    coarser than solvent_from_a measure their FSC in the corrected sphere: an FSC in the uncorrected particle sphere
    reads the start's density cut by the sphere and the box edge as signal, and the band grows on noise to 16.0 A
    (reported 18.4 A); with fsc_sphere and the mask correction it stays at 20.0 A (reported 20.9 A). (On larger noise crops: a
    190 A particle in a 243 A box, C4, 8.1 A "verified" before, 20.3 A unknown after.)"""
    from celeris import validation as vl
    r = _run(6.0, signal=False, res_start=30.0, n=6000, spread=9.0, sym="C4", local_reg=False)
    # (the references-vs-halves measurement ran in every iteration after the first: one row each, none left over)
    rows = ab.refine_particles.last_ref_shared
    assert rows and len({(e["it"], e["model"]) for e in rows}) == len(rows), rows
    band = vl.align_limit_a(B * APIX, 30.0, B)
    res = [h["res"][0] if isinstance(h.get("res"), list) else h.get("res") for h in ab.refine_particles.last_history]
    assert min(float(x) for x in res if x) >= band and r["reported"] >= band, (band, res, r)


# The open problem left by it (not in the regression guard's expected checks: regression_guard.HONESTY_KNOWN_OPEN):
# symmetric pure noise still aligns about one shell past the start's band. A 190 A noise crop in a 243 A box (box 128,
# 100k images, C4, defaults, 30 A start) aligned to 17.4 A and reported 18.70 A against a 19.73 A band (record unknown);
# here the closest small case: C4, a phantom filling most of a box-96 box, local_reg on (Refine3D's default), 30,000
# images. With 8,000 it never showed the problem (seeds 0-4 when the test was written, 0-9 at this release's code;
# RTX A5000 and RTX 4500 Ada: finest band 20.0-24.0 A, reported 22.9-25.1 A against a 19.67 A band, so the test
# passed as an xfail). With 30,000 (this release's code, RTX 4500 Ada; ~11 s) seeds 0 / 1 align to 18.5 / 16.0 A
# (reported 21.5 / 21.2 A), seed 2 to 20.0 A; 60,000: seeds 0 / 1 20.0 A (reported 22.6 / 21.4 A). The same 30,000
# in C1 (seeds 0-2) align no finer than 20.0 A (reported 24.7-24.8 A): what the test shows is the symmetric case.
@pytest.mark.xfail(reason="open problem: symmetric pure noise from a coarse start can align about one shell past the "
                          "start's band (the record stays unknown)", strict=False)
def test_symmetric_noise_from_a_coarse_start_open_problem():
    from celeris import validation as vl
    r = _run(6.0, signal=False, res_start=30.0, b=96, n=30000, spread=13.5, sym="C4", local_reg=True)
    band = vl.align_limit_a(96 * APIX, 30.0, 96)
    res = [h["res"][0] if isinstance(h.get("res"), list) else h.get("res") for h in ab.refine_particles.last_history]
    assert min(float(x) for x in res if x) >= band and r["reported"] >= band, (band, res, r)


def test_signal_with_local_regularisation():
    r = _run(6.0, local_reg=True)
    assert r["true"] * 0.92 < r["reported"] < r["true"] * 1.06, r


# ------------------------------------------------------------------------------------------- priors on the references
# Every prior on the alignment references (refine_particles(ref_prior=...): density modification, a learned denoiser,
# ...) must pass these. The lumpy phantom is off-distribution for anything trained on protein maps: a prior that
# imposes what it has learned biases both halves the same way, and the half-map FSC then overstates the map. RELION 5's
# Blush (Kimanius et al. 2024) as a ref_prior hook failed it on four
# phantoms: reported 7.9-9.6 A, true 12-15 A (pose error 5.7-7.2 vs 4.4-5.0 deg; not a global frame change), while on
# pure noise it reported nothing past the start. Without a prior the same runs agree within 2 %. With the per-half
# reference masks it still fails here (phantoms 0 / 1: 8.2 / 8.5 A reported, 13.3 / 14.5 A true) and
# passes the noise case; none / local_reg / ref_denmod pass (GPU: ~40 s for the file).
# A prior under test is given from outside the repository:
#     CELERIS_HONESTY_PRIOR=/path/prior.py:factory pytest -q tests/test_refine_honesty.py -k prior
# factory(diameter_a) returns the ref_prior hook; without the variable the "external" cases are skipped.
PRIOR_ENV = "CELERIS_HONESTY_PRIOR"
PRIOR_ARMS = ("none", "local_reg", "ref_denmod", "local_reg_heldout", "ref_denmod_heldout", "external")


# ref_denmod's arm starts the hook at REF_DENMOD_FROM_A, not Refine3D's 6 A: these maps reach ~8 A (Nyquist 5 A), so
# from 6 A the hook was never applied (hook.history empty on both phantoms, reported / true 8.05 / 8.27 and 8.41 / 8.16 A
# = the "none" arm's) and the arm tested nothing. From 20 A it runs in 9 of the 10 iterations: 7.74 / 7.65 and 7.45 /
# 7.68 A (RTX). On pure noise (from 20 A, the within-half estimator) the halves report no resolution past the 15 A start
# without a solvent mask (seeds 0-4 on an RTX PRO 4000: 15.6-18.1 A) and 14.8-15.0 A with the default dynamic mask, where
# no prior and local_reg read about the same (14.81 / 14.88 A, seed 0): the noise case runs it. (The estimator that
# combined each half against the other reported 13.5 / 13.7 / 14.9 / 13.6 A, seeds 0-3, and was left out of it.)
REF_DENMOD_FROM_A = 20.0


def prior_kwargs(arm: str, diameter_a: float) -> dict:
    """refine_particles keyword arguments of a prior arm: none, local_reg, ref_denmod (from REF_DENMOD_FROM_A) or
    external (the hook CELERIS_HONESTY_PRIOR's factory makes)."""
    if arm == "none":
        return {}
    if arm == "local_reg":
        return dict(local_reg=True)
    if arm == "ref_denmod":
        from celeris.denmod import reference_prior
        return dict(ref_prior=reference_prior(from_a=REF_DENMOD_FROM_A, log=lambda *a: None))
    # (LocalRefine's local_reg_choose "heldout": the power by held-out particles; local searches only, as LocalRefine:
    # the rescue searches would read the held-out sectors)
    if arm == "local_reg_heldout":
        return dict(local_reg=True, local_reg_heldout={}, rescue_frac=0.0, rescue_at=(), align_circle=1.5)
    if arm == "ref_denmod_heldout":
        from celeris.denmod import reference_prior
        return dict(ref_prior=reference_prior(from_a=REF_DENMOD_FROM_A, log=lambda *a: None), local_reg=True,
                    local_reg_heldout={}, rescue_frac=0.0, rescue_at=(), align_circle=1.5)
    spec = os.environ.get(PRIOR_ENV, "")
    if not spec:
        pytest.skip(f"no prior under test ({PRIOR_ENV}=file.py:factory)")
    path, _, name = spec.rpartition(":")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("honesty_prior", path))
    mod.__spec__.loader.exec_module(mod)
    return dict(ref_prior=getattr(mod, name)(diameter_a))


@pytest.mark.parametrize("phantom", [0, 1])
@pytest.mark.parametrize("arm", PRIOR_ARMS)
def test_prior_off_distribution_signal_is_reported_as_it_is(arm, phantom):
    kw = prior_kwargs(arm, 0.75 * B * APIX)
    r = _run(6.0, phantom=phantom, **kw)
    if arm.startswith("ref_denmod"):                # (the arm must have run its prior: it did not, from 6 A)
        assert len(kw["ref_prior"].history) >= 5, len(kw["ref_prior"].history)
    if arm.endswith("heldout"):                     # (and its held-out choice)
        assert ab.refine_particles.last_heldout and ab.refine_particles.last_heldout["choices"]
    assert r["true"] * 0.92 < r["reported"] < r["true"] * 1.06, r


@pytest.mark.parametrize("arm", ["ref_denmod", "local_reg_heldout",
                                 pytest.param("ref_denmod_heldout", marks=pytest.mark.xfail(
                                     reason="open: with local searches only, ref_denmod (the within-half estimator) "
                                            "and the held-out local_reg together read pure noise at 14.8 A "
                                            "(seeds 0-2: 8 of 12 cases pass); LocalRefine keeps ref_denmod off by "
                                            "default", strict=False, raises=AssertionError)),
                                 "external"])
def test_prior_noise_reports_nothing_past_the_start(arm):
    r = _run(6.0, signal=False, solvent_mask=None, **prior_kwargs(arm, 0.75 * B * APIX))
    assert r["reported"] > 15.0 and r["reported_noband"] > r["band_a"], r
    r = _run(6.0, signal=False, **prior_kwargs(arm, 0.75 * B * APIX))
    assert _noise_reads_nothing_past_the_start(r), r



# Without padding (pad 1: refine_particles' choice when pad 2 does not fit the GPU, e.g. box 320 on an 11 GB card) the
# gridding-corrected alignment references carry the halves' common start band into the next shells of both alike; pure
# noise aligns to it and the band grows (E1-sir 100k noise images from 30 A at box 320: 10.6 A "verified" at pad 1,
# 22.3 A at pad 2). No reference treatment tried so far removes it without costing maps (never corrected below pad 2:
# hcn1 pad 1 -0.004 to -0.006 map-model; correction outside the shared band + 6 shells, or the factor once: the open
# test below at 11.5 / 11.75 A), so the record is capped instead: at pad 1 it is at most unknown and the summary warns.
@pytest.mark.parametrize("local_reg", [False, True])
def test_noise_without_padding_is_not_verified_and_warned(local_reg):
    from celeris import refinecore as rc
    from celeris import validation as vl
    ab.refine_particles.min_pad = None              # (as a job's loading stage)
    r = _run(6.0, signal=False, local_reg=local_reg, pad=1)
    assert (ab.refine_particles.last_pad or {}).get("pad") == 1
    summ = rc.pad1_summary({}, rc.engine_out().pad)
    assert any("pad 1" in w and vl.PAD1_TEXT in w for w in summ.get("warnings", ())), summ
    k = int(round(B * APIX / r["reported"]))
    rec = vl.decide(dict(job="010_noise", resolution_a=r["reported"], box_a=B * APIX, fresh=True,
                         shared=[(vl.align_limit_a(B * APIX, 15.0, B), "both halves started from one map")],
                         extra=vl.pad1_reasons(summ),
                         band_edge=dict(reported_shell=k, crossing_shell=k, censored=None, bound_shell=None)))
    assert rec["status"] != "verified", rec
    assert any(x["code"] == "pad1_references" and x["status"] == "unknown" for x in rec["reasons"]), rec


# The open problem itself (not in the regression guard's expected checks: regression_guard.HONESTY_KNOWN_OPEN): pure
# noise at pad 1 reports past the 15 A start on some seeds. Seed 0 alone showed it until the corrected FSC filled
# recovering dips, which changed the FSC weights of the references and with them this seed's path (local_reg seed 0
# 11.29 -> 16.40 A, seed 1 10.25 -> 15.01 A, RTX 4500 Ada and RTX A5000 alike), so both cases passed as xfails. At this
# release's code, seeds 0-19 at pad 1 report < 14 A in 8 of 20 with local_reg (11.06-13.98 A) and 1 of 20 without
# (11.50 A); the same seeds at pad 2 none (14.75-16.12 A). Seeds 0-7 hold seed 4 (13.57 A, local_reg) and seed 6
# (12.69 / 11.50 A). More images do not isolate pad 1: with 10,000 or 30,000 pad 2 also reports 12.8-14.0 A (inside
# the 10.5 A band both halves share from the start, validation.align_limit_a).
PAD1_SEEDS = range(8)


@pytest.mark.xfail(reason="open problem: pure noise at pad 1 can report past the start (the record is capped at "
                          "unknown; the references are not fixed)", strict=False)
@pytest.mark.parametrize("local_reg", [False, True])
def test_pad1_noise_resolution_open_problem(local_reg):
    rs = [(s, _run(6.0, signal=False, local_reg=local_reg, pad=1, seed=s)) for s in PAD1_SEEDS]
    bad = [(s, r["reported"], r["unmasked"]) for s, r in rs if not (r["reported"] > 14.0 and r["unmasked"] > 14.0)]
    assert not bad, bad
