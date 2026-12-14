# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Density modification's library prior, adaptive combination statistics, FSC tail, per-region and per-band prior
models and cycles (denmod.py; CPU, ~1 min):

    CELERIS_DEVICE=cpu pytest -q tests/test_denmod_ml.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import denmod
from celeris.abinitio import fsc_maps
from celeris.denmod import DensityModifySettings, density_modify

from test_denmod import APIX, N, _atoms, _band, _phantom

LIBRARY = dict(prior="library", target_ratio=0.8, target_envelope_a=3.5, adaptive_stats=True, reach_ratio=0.8,
               extrapolate=False)


def _moments(prior):
    pi, mu, v = (p.double() for p in prior)
    m = float((pi * mu).sum())
    var = float((pi * (v + mu ** 2)).sum()) - m * m
    third = float((pi * ((mu - m) ** 3 + 3 * (mu - m) * v)).sum())
    return m, var, third / var ** 1.5


@pytest.mark.parametrize("d", [1.7, 2.6, 3.5, 5.0, 7.9])
def test_library_prior_is_a_standardised_skewed_histogram(d):
    """The table's mixtures: mean 0, sd 1 (standardised); in the envelopes that hold the gaps between atoms (2.5,
    3.5 A) skewed toward high density (atoms), less so at low resolution; the 1.5 A envelope loads too."""
    for env in (1.5, 2.5, 3.5):
        m, var, skew = _moments(denmod.library_prior(d, env, dev="cpu"))
        assert abs(m) < 0.02 and abs(var - 1) < 0.05, (d, env, m, var)
        if env > 2:
            assert skew > (0.2 if d < 6 else 0.05), (d, env, skew)
    assert _moments(denmod.library_prior(2.0, 3.5, dev="cpu"))[2] > _moments(denmod.library_prior(7.0, 3.5, dev="cpu"))[2]


def test_library_prior_clamps_outside_the_table():
    a, b = denmod.library_prior(0.5, 2.5, dev="cpu"), denmod.library_prior(1.6, 2.5, dev="cpu")
    assert all(torch.allclose(x, y) for x, y in zip(a, b))


def test_target_placed_on_the_deconvolved_signal():
    """A noisy sample of a skewed signal: the placed target has the signal's mean and sd (the EM's deconvolution),
    not the noisy values' sd, also with a per-voxel noise map."""
    g = torch.Generator().manual_seed(0)
    y = torch.distributions.Gamma(2.0, 1.0).sample((200_000,)) * 0.5 + 3.0
    sig = 0.6
    x = y + sig * torch.randn(len(y), generator=g)
    inside = torch.ones(len(x), dtype=torch.bool)
    t = denmod.library_prior(3.0, 2.5, dev="cpu")
    for sz in (sig, torch.full_like(x, sig)):
        m, var, _ = _moments(denmod._place_target(t, x.double(), inside, sz))
        assert abs(m - float(y.mean())) < 0.02 and abs(math.sqrt(var) - float(y.std())) < 0.05, (m, var)


def test_fsc_tail_recovers_an_exponential_falloff():
    s = torch.arange(60, dtype=torch.float64)
    true = 0.9 * torch.exp(-0.002 * (s ** 2 - 15 ** 2))
    f = torch.where(s < 15, torch.full_like(s, 0.95), true)
    k_end = int(torch.nonzero(f <= 0.01)[0])
    out = denmod.fsc_tail(f, k_end)
    assert out is not None
    assert torch.allclose(out[k_end:], true[k_end:], rtol=1e-6)
    assert torch.equal(out[:k_end], f[:k_end])
    assert denmod.fsc_tail(torch.full((60,), 0.05, dtype=torch.float64), 30) is None      # never above 0.2


def test_adaptive_smoother_widens_only_where_the_signal_is_weak():
    nsh = 80
    cnt = torch.linspace(10, 4000, nsh, dtype=torch.float64)
    sig = torch.where(torch.arange(nsh) < 40, torch.ones(nsh, dtype=torch.float64), torch.zeros(nsh, dtype=torch.float64))
    p_sum = sig * cnt                                    # a clear signal, then none
    p2_sum = cnt * 25.0                                  # standard error 5 sqrt(cnt) per shell
    sm = denmod._adaptive_smoother(p_sum, p2_sum, cnt, 2, 12, 3.0)
    assert int(sm.width[20]) == 2 and int(sm.width[39 - 3]) == 2
    assert int(sm.width[70]) == 12
    v = 7.0 * cnt                                        # a per-voxel constant stays that constant
    assert torch.allclose(sm(v)[3:], v[3:])


@pytest.mark.parametrize("extra", [{}, dict(target_local=True, target_levels=3), dict(band_levels=3),
                                   dict(target_ratio=0.65), dict(cycles=2), dict(extrapolate=True)])
def test_revised_modification_raises_fsc_vs_truth_and_stays_honest(extra):
    """The phantom (test_denmod): the modified average closer to the truth than the input where the atoms are, and
    the cross-validated FSC still the product of the halves' correlations with the truth."""
    truth, (h1, h2), mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(**{**LIBRARY, **extra}), dev="cpu",
                       log=lambda *a: None)
    t, m, at = torch.as_tensor(truth), torch.as_tensor(mask), _atoms(truth)
    res = r["resolution_input_a"]
    g_in = fsc_maps(torch.as_tensor(0.5 * (h1 + h2)) * at, t * at).numpy()
    g_dm = fsc_maps(torch.as_tensor(0.5 * (r["half1"] + r["half2"])) * at, t * at).numpy()
    a_in, a_dm = _band(g_in, 6.0, res), _band(g_dm, 6.0, res)
    print(f"{extra}: at the atoms 6 A-{res:.2f} A {a_in:.3f} -> {a_dm:.3f}")
    assert a_dm > a_in + 0.1, (a_in, a_dm)
    c1 = fsc_maps(torch.as_tensor(r["half1"]) * m, t * m).numpy()
    c2 = fsc_maps(torch.as_tensor(r["half2"]) * m, t * m).numpy()
    lo, hi = int(np.ceil(N * APIX / 8.0)), int(N * APIX / res)
    err = np.abs(r["fsc"]["cv"][lo:hi + 1] - (c1 * c2)[lo:hi + 1])
    assert err.mean() < 0.05, err


@pytest.mark.parametrize("extra", [{}, dict(extrapolate=True), dict(prior="auto")])
def test_revised_pure_noise_gains_nothing(extra):
    rng = np.random.default_rng(3)
    h1, h2 = (rng.standard_normal((N,) * 3).astype(np.float32) for _ in range(2))
    _, _, mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(**{**LIBRARY, **extra}), dev="cpu",
                       log=lambda *a: None)
    assert np.nanmean(np.abs(r["fsc"]["cv"][4:])) < 0.06


def test_revised_empty_region_stays_noise():
    """As test_denmod's: a region of the solvent mask without signal; the two modified halves' common part there stays
    a small fraction of theirs at the atoms (the sharper prior invents nothing common in empty solvent)."""
    truth, (h1, h2), mask = _phantom(seed=5)
    z, y, x = np.mgrid[:N, :N, :N]
    d = np.sqrt((x - 10) ** 2 + (y - 10) ** 2 + (z - 52) ** 2)
    ball = d < 8
    m2 = np.maximum(mask, np.clip(9 - d, 0, 1)).astype(np.float32)
    r = density_modify(h1, h2, m2, APIX, DensityModifySettings(**LIBRARY), dev="cpu", log=lambda *a: None)
    at = _atoms(truth).numpy() > 0.5

    def common(a, b):
        a, b = a - a[ball].mean(), b - b[ball].mean()
        return float((a * b)[ball].mean() / (a * b)[at].mean())
    c_in, c_dm = common(h1, h2), common(r["half1"], r["half2"])
    assert abs(c_dm) < 0.01 and abs(c_dm) < abs(c_in) + 0.005, (c_in, c_dm)


def test_lean_call_gives_the_same_halves_with_the_library_prior():
    truth, (h1, h2), mask = _phantom()
    s = DensityModifySettings(**LIBRARY)
    full = density_modify(h1, h2, mask, APIX, s, dev="cpu", log=lambda *a: None)
    lean = density_modify(h1, h2, mask, APIX, s, dev="cpu", log=lambda *a: None, lean=True)
    assert np.allclose(full["half1"], lean["half1"].numpy(), atol=1e-5)


def test_unknown_prior_is_refused():
    truth, (h1, h2), mask = _phantom()
    with pytest.raises(ValueError):
        density_modify(h1, h2, mask, APIX, DensityModifySettings(prior="oracle"), dev="cpu", log=lambda *a: None)


def test_extrapolated_weights_shrink_with_uncertainty_and_stay_bounded():
    """A synthetic shell series: verifiable shells where the modified map gains on the input more and more, then
    shells without measurable signal. The modelled share of the modified map is at most 0.95, rises with the trend,
    and a larger z (a lower bound further below the fit) never gives a larger share."""
    nsh = 60
    s = torch.arange(nsh, dtype=torch.float64)
    cnt = 2 * math.pi * s.clamp_min(1) ** 2
    f = 0.95 * torch.exp(-0.0025 * s ** 2)                   # the input FSC, below 3 SE from about shell 35
    rho_a = f.sqrt()
    rho_d = (rho_a * 1.5).clamp(max=0.99)
    P = f.clone()
    vAi = vAj = torch.ones(nsh, dtype=torch.float64)
    vD = torch.ones(nsh, dtype=torch.float64)
    cD = rho_d * rho_a                                       # g = rho_d rho_a, f = rho_a^2: R = rho_d / rho_a = 1.5
    good = s < 37                                            # measured weights accepted to the input FSC's end
    w = torch.stack([0.5 * torch.ones(nsh), 0.3 * torch.ones(nsh)], 1).double()
    q = 0.6 * torch.ones(nsh, dtype=torch.float64)
    wt = dict(w=w, q=q, good=good)
    out1 = denmod.extrapolated_weights(P, cD, vAi, vAj, vD, cnt, wt, 55, z=1.0)
    out3 = denmod.extrapolated_weights(P, cD, vAi, vAj, vD, cnt, wt, 55, z=3.0)
    assert out1 is not None and out3 is not None
    k_v = out1[1]["k_v"]
    a_d = float(cD[k_v - 1] / P[k_v - 1])
    phi1 = out1[0]["w"][k_v:55, 1] * a_d
    phi3 = out3[0]["w"][k_v:55, 1] * a_d
    assert float(phi1.max()) <= 0.95 + 1e-9
    assert bool((phi3 <= phi1 + 1e-9).all())
    assert torch.equal(out1[0]["w"][:k_v], w[:k_v])          # verifiable shells keep their measured weights
    flat = denmod.extrapolated_weights(P, torch.zeros_like(cD), vAi, vAj, vD, cnt, wt, 55)
    assert flat is None                                      # no positive trend to fit: nothing extrapolated


def test_extrapolation_keeps_accepted_measured_weights():
    """Shells past the input FSC's end whose measured weights combine accepted keep them: the model starts at the
    first shell from there on that the measurement rejected (replacing accepted weights moved a cross-validated
    crossing one shell coarser), and none starts when every shell to k_x was accepted."""
    nsh = 60
    s = torch.arange(nsh, dtype=torch.float64)
    cnt = 2 * math.pi * s.clamp_min(1) ** 2
    f = 0.95 * torch.exp(-0.0025 * s ** 2)
    rho_a = f.sqrt()
    cD = (rho_a * 1.5).clamp(max=0.99) * rho_a
    one = torch.ones(nsh, dtype=torch.float64)
    w = torch.stack([0.5 * one, 0.3 * one], 1)
    base = denmod.extrapolated_weights(f, cD, one, one, one, cnt, dict(w=w, q=0.6 * one, good=s < 37), 55)
    k_f = base[1]["k_f"]
    out = denmod.extrapolated_weights(f, cD, one, one, one, cnt, dict(w=w, q=0.6 * one, good=s < k_f + 6), 55)
    assert out is not None and out[1]["k_v"] == k_f + 6 and out[1]["k_f"] == k_f
    assert torch.equal(out[0]["w"][:k_f + 6], w[:k_f + 6])  # accepted past k_f: kept
    assert not torch.equal(out[0]["w"][k_f + 6:55], w[k_f + 6:55])
    assert denmod.extrapolated_weights(f, cD, one, one, one, cnt, dict(w=w, q=0.6 * one, good=s < 58), 55) is None


def test_new_settings_refuse_unknown_words():
    """jobspec.coerce (through the uimeta choices) refuses a prior, a final filter or an automatic-candidate list no
    run reads, and out-of-range numbers; it takes the offered words."""
    from celeris import jobspec
    ok = jobspec.coerce(DensityModifySettings, dict(prior="library", final_filter="cv",
                                                    auto_candidates="library:0.8,self", target_ratio="0.65"))
    assert ok["prior"] == "library" and ok["final_filter"] == "cv" and ok["target_ratio"] == 0.65
    for bad in (dict(prior="oracle"), dict(final_filter="sharp"), dict(auto_candidates="model:1"),
                dict(target_ratio="5"), dict(cycles="0"), dict(extrapolate_ratio="2")):
        with pytest.raises(ValueError):
            jobspec.coerce(DensityModifySettings, bad)


def test_extrapolated_weights_survive_huge_spectra():
    """The correlations are formed as p / (sqrt(p1) sqrt(p2)): spectra scaled by 1e160 (their product
    overflows float64) give the same weights as unscaled ones."""
    nsh = 60
    s = torch.arange(nsh, dtype=torch.float64)
    cnt = 2 * math.pi * s.clamp_min(1) ** 2
    f = 0.95 * torch.exp(-0.0025 * s ** 2)
    rho_a = f.sqrt()
    cD = (rho_a * 1.5).clamp(max=0.99) * rho_a
    one = torch.ones(nsh, dtype=torch.float64)
    wt = dict(w=torch.stack([0.5 * one, 0.3 * one], 1), q=0.6 * one, good=s < 37)
    a = denmod.extrapolated_weights(f, cD, one, one, one, cnt, wt, 55)
    k = 1e160
    b = denmod.extrapolated_weights(f * k, cD * k, one * k, one * k, one * k, cnt, wt, 55)
    assert a is not None and b is not None
    assert torch.allclose(a[0]["w"], b[0]["w"], rtol=1e-9) and a[1]["k_v"] == b[1]["k_v"]


def test_adaptive_signal_test_counts_each_fourier_term_once(monkeypatch):
    """The adaptive windows' z-test sums the signal power over the half spectrum with the kx = 0 and Nyquist planes at
    half weight: equal to half the sum over the full FFT grid, where every term and its Friedel mate appear once."""
    truth, (h1, h2), mask = _phantom()
    seen = []
    orig = denmod._adaptive_smoother

    def spy(p_sum, p2_sum, cnt, w0, wmax, z):
        seen.append(p_sum.clone())
        return orig(p_sum, p2_sum, cnt, w0, wmax, z)
    monkeypatch.setattr(denmod, "_adaptive_smoother", spy)
    density_modify(h1, h2, mask, APIX, DensityModifySettings(prior="self", split_weights=False), dev="cpu",
                   log=lambda *a: None, lean=True)
    m = torch.as_tensor(mask)
    a1, a2 = torch.fft.fftn(torch.as_tensor(h1) * m), torch.fft.fftn(torch.as_tensor(h2) * m)
    k = torch.fft.fftfreq(N) * N
    r = torch.round(torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)).long()
    full = torch.zeros(N // 2 + 1, dtype=torch.float64)
    keep = r <= N // 2
    full.index_add_(0, r[keep], (a1 * a2.conj()).real[keep].double())
    got = seen[0]
    assert torch.allclose(got[:N // 2 - 2], 0.5 * full[:N // 2 - 2], rtol=1e-4, atol=1e-3 * float(full.abs().max()))


def test_auto_reports_all_candidates_time_and_choice():
    """prior auto: the seconds count every candidate, the choice and every candidate's score are returned, and lean
    halves come back on the caller's device."""
    truth, (h1, h2), mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(), dev="cpu", log=lambda *a: None, lean=True)
    ch = r["prior_choice"]
    assert len(ch["candidates"]) == 3 and ch["prior"] in ("library", "self")
    assert r["seconds"] >= sum(c["seconds"] for c in ch["candidates"]) - 0.005 * (len(ch["candidates"]) + 1)  # (2-decimal rounding)
    assert torch.is_tensor(r["half1"]) and r["half1"].device.type == "cpu"


class _NoFloat64OnDevice(torch.overrides.TorchFunctionMode):
    """Raises when any torch call returns a float64 / complex128 tensor on a CUDA device (the stand-in for MPS)."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for t in outs:
            if torch.is_tensor(t) and t.device.type == "cuda" and t.dtype in (torch.float64, torch.complex128):
                raise TypeError(f"float64 on the device from {getattr(func, '__name__', func)}")
        return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device to stand in for MPS")
@pytest.mark.parametrize("extra", [{}, dict(extrapolate=True), dict(target_local=True), dict(band_levels=3)])
def test_no_float64_on_a_device_without_it(monkeypatch, extra):
    """MPS has no float64. With the CUDA device treated as MPS (gpu.wide float32, gpu.exact / exact_device on the CPU),
    density modification with the job's defaults (and the research settings) creates no float64 tensor on the
    device: library_prior, fsc_tail, the match_input filter and extrapolated_weights went through float64 before."""
    from celeris import gpu
    real = gpu._dtype_dev
    monkeypatch.setattr(gpu, "_dtype_dev", lambda dev: "mps" if real(dev) == "cuda" else real(dev))
    monkeypatch.setattr(gpu, "exact", lambda t: (t.cpu().to(torch.complex128) if t.is_complex() else t.cpu().double()))
    monkeypatch.setattr(gpu, "exact_device", lambda dev: torch.device("cpu"))
    denmod._LIBRARY.clear()
    truth, (h1, h2), mask = _phantom()
    with _NoFloat64OnDevice():
        r = density_modify(h1, h2, mask, APIX, DensityModifySettings(**extra), dev="cuda", log=lambda *a: None)
    assert np.isfinite(r["resolution_a"])


def test_mass_sets_the_protein_volume():
    """protein_mass_kda: the threshold returned puts exactly the mass's volume (mass x 1.21 A^3 / Da, on the low-pass
    grid) of the half's low-passed map above it inside the solvent mask; a larger mass gives a lower threshold."""
    from celeris.masking import _grid, _lowpass, _resize
    truth, (h1, h2), mask = _phantom()
    t1, m = torch.as_tensor(h1), torch.as_tensor(mask)
    sd = 0.05
    for kda in (5.0, 20.0):
        k = denmod._volume_k_sigma(t1, m, APIX, 6.0, sd, kda)
        nb, vox = _grid(N, APIX, 6.0)
        lpm = _lowpass(_resize(t1.float(), nb), vox, 6.0)
        inside = _resize(m.float(), nb) > 0.5
        above = int((lpm[inside] >= k * sd - 1e-6).sum())
        want = round(kda * 1000 * 1.21 / vox ** 3)
        assert abs(above - want) <= max(2, 0.01 * want), (kda, above, want)
    assert denmod._volume_k_sigma(t1, m, APIX, 6.0, sd, 20.0) < denmod._volume_k_sigma(t1, m, APIX, 6.0, sd, 5.0)


def test_isotropic_halves_need_no_anisotropy_correction():
    """anisotropy_flattener on the phantom (isotropic falloff): within 10 % of 1 to 8 A and 1 on average to the
    resolution (per-cone fits on a 64-voxel box are noisy near the resolution: up to 65 % there, one reason the
    option lowered M1 on the development maps)."""
    truth, (h1, h2), mask = _phantom()
    flat = denmod.anisotropy_flattener(torch.as_tensor(h1), torch.as_tensor(h2), torch.as_tensor(mask), APIX, 3.2)
    k = torch.fft.fftfreq(N) * N
    r = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + torch.arange(N // 2 + 1)[None, None, :] ** 2)
    assert float((flat[r <= N * APIX / 8.0] - 1).abs().max()) < 0.1
    assert abs(float(flat[r <= N * APIX / 3.2].mean()) - 1) < 0.02


def test_boxed_run_returns_full_box_maps():
    """box_margin_a: with a solvent mask much smaller than the box, the run is on the cube (r["boxed"]), the outputs
    come back in the full box, zero outside the cube."""
    truth, (h1, h2), mask = _phantom()
    z, y, x = np.mgrid[:N, :N, :N] - N / 2
    small = np.clip((14 - np.sqrt(x ** 2 + y ** 2 + z ** 2)) / 3, 0, 1).astype(np.float32)
    r = density_modify(h1, h2, small, APIX, DensityModifySettings(prior="self", box_margin_a=2.0), dev="cpu",
                       log=lambda *a: None)
    assert "boxed" in r and r["boxed"]["size"] < N
    assert r["full"].shape == h1.shape and r["map"].shape == h1.shape
    st, size = r["boxed"]["start"], r["boxed"]["size"]
    out = np.ones((N,) * 3, bool)
    out[st[0]:st[0] + size, st[1]:st[1] + size, st[2]:st[2] + size] = False
    assert float(np.abs(r["full"][out]).max()) == 0.0


def test_extrapolated_filter_only_adds_shells_past_the_cut():
    """extrapolate_filter: the final map differs from the cut one only past the cross-validated crossing."""
    truth, (h1, h2), mask = _phantom()
    a = density_modify(h1, h2, mask, APIX, DensityModifySettings(**{**LIBRARY, "extrapolate": True}), dev="cpu",
                       log=lambda *a: None)
    b = density_modify(h1, h2, mask, APIX, DensityModifySettings(**{**LIBRARY, "extrapolate": True,
                                                                     "extrapolate_filter": True}),
                       dev="cpu", log=lambda *a: None)
    fa, fb = np.fft.rfftn(a["map"]), np.fft.rfftn(b["map"])
    k = np.fft.fftfreq(N) * N
    r = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.arange(N // 2 + 1)[None, None, :] ** 2)
    inner = r < N * APIX / a["resolution_a"] - 1
    assert np.allclose(fa[inner], fb[inner], rtol=1e-4, atol=1e-4 * np.abs(fa).max())


DEFAULTS = dict(mask="auto", cls=0, components=3, b_factor=0.0, fit_from_a=10.0, smooth_shells=2, protein_lowpass_a=0.0,
                protein_extend_a=1.0, protein_soft_a=4.0, filter_power=0.5, local_scale_a=8.0, local_scale_floor=0.1,
                local_center_a=0.0, extend_to=0.0, extend_weight=0.1, split_weights=True, cv_split=False,
                prior="auto", target_ratio=0.8, target_envelope_a=3.5, adaptive_stats=True, adaptive_z=3.0,
                adaptive_max=12, auto_candidates="", target_gain=1.0, target_local=False, target_levels=3,
                band_levels=0, final_filter="match_input", extrapolate=False, extrapolate_filter=False,
                extrapolate_ratio=0.7, extrapolate_z=1.0, final_filter_extend=False, protein_mass_kda=0.0,
                box_margin_a=0.0, aniso_prior=False, cycles=1, reach_ratio=0.8)


def test_every_default_is_pinned():
    """DensityModifySettings' defaults, field by field (a duplicated field silently replaced final_filter_extend's
    default before)."""
    import dataclasses
    got = {f.name: f.default for f in dataclasses.fields(DensityModifySettings)}
    assert got == DEFAULTS, {k: (got.get(k), DEFAULTS.get(k)) for k in set(got) | set(DEFAULTS)
                             if got.get(k) != DEFAULTS.get(k)}


# the baseline DensityModifySettings() of this regression: the hook's settings as measured in refinement
MAIN_HOOK = dict(mask="auto", cls=0, components=3, b_factor=0.0, fit_from_a=10.0, smooth_shells=2,
                 protein_lowpass_a=0.0, protein_extend_a=1.0, protein_soft_a=4.0, filter_power=0.5, local_scale_a=8.0,
                 local_scale_floor=0.1, local_center_a=0.0, extend_to=0.0, extend_weight=0.1, split_weights=True,
                 cv_split=False)
HOOK_OFF = dict(prior="self", adaptive_stats=False, reach_ratio=0.0, final_filter="cv", extrapolate=False,
                extrapolate_filter=False, final_filter_extend=False, target_local=False, band_levels=0, cycles=1,
                protein_mass_kda=0.0, aniso_prior=False, box_margin_a=0.0)


def test_reference_settings_are_mains_hook():
    """REFERENCE_SETTINGS (Refine3D / STA ref_denmod, denjoint) field by field: the baseline settings, and every option added
    since in its off state (extrapolate was left on once: the hook then extrapolated)."""
    import dataclasses
    rs = denmod.REFERENCE_SETTINGS
    for k, v in {**MAIN_HOOK, **HOOK_OFF}.items():
        assert getattr(rs, k) == v, (k, getattr(rs, k), v)
    new = {f.name for f in dataclasses.fields(DensityModifySettings)} - set(MAIN_HOOK) - set(HOOK_OFF)
    # the remaining new fields only matter when an option above is on
    assert new <= {"target_ratio", "target_envelope_a", "adaptive_z", "adaptive_max", "auto_candidates", "target_gain",
                   "target_levels", "extrapolate_ratio", "extrapolate_z"}, new


def test_reference_hook_matches_mains_steps_on_the_phantom():
    """The hook's call on the phantom: the same halves as with the baseline code path, within float noise (the code has
    changed around it: about 2e-7 relative, not bit-identical)."""
    truth, (h1, h2), mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, denmod.REFERENCE_SETTINGS, dev="cpu", log=lambda *a: None, lean=True)
    r2 = density_modify(h1, h2, mask, APIX, DensityModifySettings(**{**MAIN_HOOK, **HOOK_OFF}), dev="cpu",
                        log=lambda *a: None, lean=True)
    assert torch.equal(r["half1"], r2["half1"]) and not r.get("extrapolated")
