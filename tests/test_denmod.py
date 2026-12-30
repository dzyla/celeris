# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Density modification (denmod.py) on a synthetic map with solvent and two noisy half maps (CPU, ~15 s): the
modified map is closer to the truth than the input (FSC vs the truth in the mask), and the cross-validated FSC it
reports agrees with the halves' real correlation with the truth (an honest half-map FSC).

    pytest -q tests/test_denmod.py
"""
import os

import numpy as np
import pytest
import torch

from celeris.abinitio import fsc_maps
from celeris.denmod import DensityModifySettings, density_modify

N, APIX = 64, 1.0


def _phantom(seed=0, noise=25.0):
    rng = np.random.default_rng(seed)
    # "protein": chains of atoms 1.5 A apart (random walks, turning back at the surface of an ellipsoid of radii 20,
    # 16, 13 A) at a protein's atom density; solvent outside; Gaussian atoms with B 20 A^2 overall
    rad = np.array([20.0, 16.0, 13.0])
    pts = []
    while len(pts) < 950:
        p = rng.uniform(-0.5, 0.5, 3) * rad
        d = rng.standard_normal(3)
        for _ in range(40):
            d = d / np.linalg.norm(d) + 0.6 * rng.standard_normal(3)
            q = p + 1.5 * d / np.linalg.norm(d)
            if np.sum((q / rad) ** 2) < 1:
                p = q
                pts.append(p + N / 2)
    pts = np.array(pts)
    k = np.fft.fftfreq(N)
    kz, ky, kx = np.meshgrid(k, k, np.fft.rfftfreq(N), indexing="ij")
    s2 = (kx ** 2 + ky ** 2 + kz ** 2) / APIX ** 2
    vol = np.zeros((N,) * 3)
    i0 = np.floor(pts).astype(int)
    fr = pts - i0
    for dz in (0, 1):                                        # trilinear splat, then the atoms' shape in Fourier space
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1])
                     * (fr[:, 2] if dz else 1 - fr[:, 2]))
                np.add.at(vol, (i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx), w)
    ax = (0, 1, 2)
    truth = np.fft.irfftn(np.fft.rfftn(vol, axes=ax) * np.exp(-20 * s2 / 4), s=vol.shape, axes=ax)
    truth = (truth / truth.std()).astype(np.float32)
    # noise rising with resolution: the half maps' FSC crosses 0.143 near 3 A
    shape = np.exp(25 * np.minimum(s2, 0.25))
    hs = []
    for _ in range(2):
        nz = np.fft.irfftn(np.fft.rfftn(rng.standard_normal(vol.shape), axes=ax) * np.sqrt(shape), s=vol.shape, axes=ax)
        hs.append((truth + noise * nz / nz.std()).astype(np.float32))
    z, y, x = np.mgrid[:N, :N, :N] - N / 2
    e = np.sqrt((x / (rad[0] + 4)) ** 2 + (y / (rad[1] + 4)) ** 2 + (z / (rad[2] + 4)) ** 2)
    mask = np.clip((1.15 - e) / 0.15, 0, 1).astype(np.float32)
    return truth, hs, mask


def _band(f, lo_a, hi_a):
    return float(np.mean(f[int(np.ceil(N * APIX / lo_a)):int(N * APIX / hi_a) + 1]))


def _atoms(truth):
    """Where the phantom's atoms are (its 6 A low-pass above 0.3 sd, grown by 2 voxels): the region a map-model FSC
    looks at (the model's mask), unlike the solvent mask, which also holds solvent."""
    from scipy import ndimage

    from celeris.masking import _lowpass
    lp = _lowpass(torch.as_tensor(truth), APIX, 6.0).numpy()
    return torch.as_tensor(ndimage.binary_dilation(lp > 0.3 * lp.std(), iterations=2).astype(np.float32))


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_density_modification_raises_fsc_vs_truth(center_a):
    """FSC with the truth, input average vs modified average: in the solvent mask and where the atoms are (seed 0,
    6 A - 3.2 A: 0.825 -> 0.932 in the mask, 0.648 -> 0.866 at the atoms; with the earlier settings 0.928 /
    0.681)."""
    truth, (h1, h2), mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None)
    t = torch.as_tensor(truth)
    m = torch.as_tensor(mask)
    at = _atoms(truth)
    f_in = fsc_maps(torch.as_tensor(0.5 * (h1 + h2)) * m, t * m).numpy()
    f_dm = fsc_maps(torch.as_tensor(0.5 * (r["half1"] + r["half2"])) * m, t * m).numpy()
    g_in = fsc_maps(torch.as_tensor(0.5 * (h1 + h2)) * at, t * at).numpy()
    g_dm = fsc_maps(torch.as_tensor(0.5 * (r["half1"] + r["half2"])) * at, t * at).numpy()
    res = r["resolution_input_a"]
    b_in, b_dm = _band(f_in, 6.0, res), _band(f_dm, 6.0, res)
    a_in, a_dm = _band(g_in, 6.0, res), _band(g_dm, 6.0, res)
    print(f"FSC vs truth 6 A-{res:.2f} A: input {b_in:.3f}, modified {b_dm:.3f}; at the atoms {a_in:.3f} -> "
          f"{a_dm:.3f}; resolution {res:.2f} -> {r['resolution_a']:.2f} A")
    assert b_dm > b_in + 0.02, (b_in, b_dm)
    assert a_dm > a_in + 0.15, (a_in, a_dm)
    assert r["resolution_a"] <= res
    # honest: the reported (cross-validated) FSC = the product of the halves' correlations with the truth
    c1 = fsc_maps(torch.as_tensor(r["half1"]) * m, t * m).numpy()
    c2 = fsc_maps(torch.as_tensor(r["half2"]) * m, t * m).numpy()
    true_fsc = c1 * c2
    lo, hi = int(np.ceil(N * APIX / 8.0)), int(N * APIX / res)
    err = np.abs(r["fsc"]["cv"][lo:hi + 1] - true_fsc[lo:hi + 1])
    assert err.mean() < 0.04, err


def test_checkerboard_weights_show_no_in_sample_bias():
    """cv_split: each Fourier voxel combined with the per-shell weights fitted on the voxels of the other parity, so the
    cross-validated FSC is measured where the weights were not fitted. Its FSC is that of the plain fit (the weights
    are a few numbers per shell from thousands of voxels, smoothed over +-2 shells: no measurable in-sample gain) and
    as close to the halves' true correlations with the truth. (6 phantoms, cv - true over 8 A to past the 0.143
    crossing: +0.0046 plain, +0.0049 split; beta-gal 025 halves: cross-validated 2.569 vs 2.553 A, map-model mean FSC
    2.89-2.29 A 0.441 vs 0.445.)"""
    truth, (h1, h2), mask = _phantom()
    t, m = torch.as_tensor(truth), torch.as_tensor(mask)
    out = {}
    for cv in (False, True):
        r = density_modify(h1, h2, mask, APIX, DensityModifySettings(cv_split=cv), dev="cpu", log=lambda *a: None)
        c1 = fsc_maps(torch.as_tensor(r["half1"]) * m, t * m).numpy()
        c2 = fsc_maps(torch.as_tensor(r["half2"]) * m, t * m).numpy()
        lo, hi = int(np.ceil(N * APIX / 8.0)), int(N * APIX / r["resolution_input_a"]) + 3
        out[cv] = (r["fsc"]["cv"][lo:hi], (c1 * c2)[lo:hi], r["resolution_a"])
    bias = {k: float(np.nanmean(v[0] - v[1])) for k, v in out.items()}
    assert abs(bias[True] - bias[False]) < 0.005, bias
    assert abs(bias[True]) < 0.03 and np.nanmean(np.abs(out[True][0] - out[True][1])) < 0.04, bias
    assert abs(out[True][2] - out[False][2]) < 0.2, (out[True][2], out[False][2])


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_pure_noise_gains_nothing(center_a):
    """Two halves of independent noise: no signal to find, no FSC made by the modification."""
    rng = np.random.default_rng(3)
    h1, h2 = (rng.standard_normal((N,) * 3).astype(np.float32) for _ in range(2))
    _, _, mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None)
    assert np.nanmean(np.abs(r["fsc"]["cv"][4:])) < 0.06
    assert np.nanmean(np.abs(r["fsc"]["dm"][4:])) < 0.06


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_empty_region_stays_noise(center_a):
    """No invented structure: a region of the solvent mask with no signal (a sphere far from the phantom, its halves
    noise only). Density the prior made from noise would be the same in both modified halves: their common part there
    (the mean product of the two halves) must stay a small fraction of the common part where the atoms are. (Their
    FSC there is no measure: the region's noise is shrunk toward 0, so the faint tails of the protein's filtered
    density dominate its normalised correlation - +0.18 in this test - although the common part is ~1e-4 of the
    protein's.)"""
    truth, (h1, h2), mask = _phantom(seed=5)
    z, y, x = np.mgrid[:N, :N, :N]
    d = np.sqrt((x - 10) ** 2 + (y - 10) ** 2 + (z - 52) ** 2)
    ball = d < 8
    assert float(np.abs(truth[ball]).max()) < 0.05
    m2 = np.maximum(mask, np.clip(9 - d, 0, 1)).astype(np.float32)
    r = density_modify(h1, h2, m2, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None)
    at = _atoms(truth).numpy() > 0.5

    def common(a, b):
        a, b = a - a[ball].mean(), b - b[ball].mean()
        return float((a * b)[ball].mean() / (a * b)[at].mean())
    c_in, c_dm = common(h1, h2), common(r["half1"], r["half2"])
    print(f"empty ball, common part of the halves / at the atoms: input {c_in:+.2e}, modified {c_dm:+.2e}")
    assert abs(c_dm) < 0.01 and abs(c_dm) < abs(c_in) + 0.005, (c_in, c_dm)


def test_local_scale_is_the_window_variance():
    """local_scale's local variance is the Gaussian window's own: a noise-free sinusoid of period 64 voxels, at a zero
    crossing, window sd 8 voxels: sqrt(1 - exp(-2 k^2 s^2)) = 0.842 of the global scale (smoothing (x - its local
    mean)^2 subtracted each neighbour's own mean instead: 0.316)."""
    from celeris.denmod import local_scale
    i = torch.arange(N, dtype=torch.float32)
    x = torch.sin(2 * np.pi * i / N)[None, None, :].expand(N, N, N).contiguous()
    ls = local_scale(x, torch.ones_like(x), 0.0, 1.0, 8.0, floor=0.0)
    k, s_ = 2 * np.pi / N, 8.0
    want = np.sqrt(1 - np.exp(-2 * k * k * s_ * s_))
    assert abs(float(ls[N // 2, N // 2, 0]) - want) < 0.02, (float(ls[N // 2, N // 2, 0]), want)
    assert abs(float(ls[N // 2, N // 2, N // 4]) - np.sqrt(1 + np.exp(-2 * k * k * s_ * s_) - 2 * np.exp(-k * k * s_ * s_))) < 0.02


def test_local_scale_without_signal_is_one():
    """When the protein's variance is no more than the noise's (no reliable signal), the scale is 1, finite: the ratio
    of a local and a global estimate near 0 / 0 overflowed float32. The whole call stays finite on such halves (the
    phantom with half 2's noise x 1.01, B -400, the solvent mask as protein boundary)."""
    from celeris.denmod import local_scale
    rng = np.random.default_rng(2)
    x = torch.as_tensor(rng.standard_normal((N,) * 3).astype(np.float32))
    ls = local_scale(x, torch.ones_like(x), float(x.std()) * 1.001, APIX, 4.0)
    assert torch.all(ls == 1)
    truth, (h1, h2), mask = _phantom()
    h2b = (truth + 1.01 * (h2 - truth)).astype(np.float32)
    r = density_modify(h1, h2b, mask, APIX, DensityModifySettings(b_factor=-400, protein_lowpass_a=-1), dev="cpu",
                       log=lambda *a: None)
    assert np.isfinite(r["half1"]).all() and np.isfinite(r["half2"]).all()
    lo, hi = 3, int(N * APIX / r["resolution_input_a"])
    assert np.isfinite(r["fsc"]["cv"][lo:hi]).all() and np.isfinite(r["resolution_a"])


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_no_solvent_voxels_use_the_protein_posterior(center_a):
    """A mask without solvent (every voxel >= 0.5): the rest of the soft mask takes the protein's posterior (its
    prior is on x / s with noise sp / s, not a prior for x), so a mask of 0.6 everywhere modifies as one of 1.0."""
    from celeris.denmod import modify
    truth, (h1, h2), _ = _phantom()
    x = torch.as_tensor(h1)
    noise = torch.as_tensor((h1 - h2) / np.sqrt(2))
    d1, _ = modify(x, noise, torch.ones_like(x), 3, APIX, 8.0, center_a=center_a)
    d6, _ = modify(x, noise, torch.full_like(x, 0.6), 3, APIX, 8.0, center_a=center_a)
    assert torch.isfinite(d6).all() and torch.allclose(d1, d6, atol=1e-5 * float(d1.abs().max()))


def test_local_scale_follows_a_weaker_domain():
    """local_scale: a domain at half the density of the rest reads ~0.5 of the other's scale (noise removed)."""
    from celeris.denmod import local_scale
    truth, _, mask = _phantom(seed=2)
    t = torch.as_tensor(truth)
    weak = torch.zeros_like(t)
    weak[:, :, :N // 2] = 1
    x = t * (1 - 0.5 * weak)
    rng = np.random.default_rng(1)
    inside = torch.as_tensor(mask) >= 0.5
    sp = 0.2 * float(x[inside].std())
    xn = x + sp * torch.as_tensor(rng.standard_normal(x.shape).astype(np.float32))
    ls = local_scale(xn, torch.as_tensor(mask), sp, APIX, 4.0)
    core = inside & (torch.abs(torch.arange(N)[None, None, :] - N / 2) > 6)
    a = float(ls[core & (weak > 0)].median())
    b = float(ls[core & (weak == 0)].median())
    print(f"local scale: weak domain {a:.3f}, the rest {b:.3f}")
    assert 0.35 < a / b < 0.65, (a, b)


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_density_modify_job(tmp_path, center_a):
    """The job on a Refine3D job's half maps and mask: modified half maps, map, FSC file and figure, the
    cross-validated resolution in the summary; other map jobs (ModelValidate, VolumeTools) read it as a map job."""
    from celeris import abinitio as ab
    from celeris import jobinputs, jobs, voltools
    from celeris import project as pr
    p = pr.Project(str(tmp_path / "prj"))
    truth, (h1, h2), mask = _phantom()
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    j = jobs.new_job(p, "DensityModify", {"maps": rj.id}, {"mask": "input", "local_center_a": center_a})
    s = jobs.registry()["DensityModify"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    for f in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "map_unsharpened.mrc", "mask.mrc", "fsc.json", "denmod.png"):
        assert j.find(f), f
    assert s["resolution_a"] <= s["resolution_input_a"] and s["mask"].endswith("mask.mrc"), s
    assert "cross-validated" in s["fsc"]
    assert voltools.job_maps(p, j.id)["half1"] is not None and "map" in jobinputs.holds(p, j)
    from celeris.maputil import read_mrc
    halves = [read_mrc(j.find(f"half{i}_unfil.mrc"))[0] for i in (1, 2)]
    unsharpened, _ = read_mrc(j.find("map_unsharpened.mrc"))
    assert np.allclose(unsharpened, (halves[0] + halves[1]) / 2)
    # the summary says where map.mrc is low-passed (final_filter match_input: the input's resolution), beside the
    # cross-validated resolution of the modified halves: the map holds no Fourier terms past it
    assert s["map_lowpass_a"] == s["resolution_input_a"] >= s["resolution_a"], s
    final, _ = read_mrc(j.find("map.mrc"))
    k = np.fft.fftfreq(N) * N
    shell = np.rint(np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.arange(N // 2 + 1)[None, None, :] ** 2))
    power = np.abs(np.fft.rfftn(final)) ** 2
    k_cut = N * APIX / s["map_lowpass_a"]
    assert power[shell > k_cut + 1.5].sum() < 1e-8 * power.sum()
    provenance = s["density_modification"]
    assert provenance["source_job"] == rj.id and not provenance["modified_halves_independent"]
    assert all(os.path.normpath(p.abs(path)) == os.path.normpath(rj.find(f"half{i}_unfil.mrc"))
               for i, path in enumerate(provenance["source_half_maps"], 1))


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_lean_call_gives_the_same_halves(center_a):
    """density_modify(lean=True) - what reference_prior runs every refinement iteration - returns the same modified
    halves and cross-validated FSC as the full call, as tensors on the device, without the final map."""
    truth, (h1, h2), mask = _phantom()
    full = density_modify(h1, h2, mask, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None)
    lean = density_modify(h1, h2, mask, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None, lean=True)
    assert torch.is_tensor(lean["half1"]) and "map" not in lean
    for k in ("half1", "half2"):
        assert np.array_equal(lean[k].numpy(), full[k])
    assert np.allclose(lean["fsc"]["cv"], full["fsc"]["cv"], equal_nan=True)
    assert lean["resolution_a"] == full["resolution_a"]


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_input_statistics_fast_path_preserves_modified_maps(center_a, monkeypatch):
    from celeris import sharpen
    _, (h1, h2), mask = _phantom()
    settings = DensityModifySettings(local_center_a=center_a)
    fast = density_modify(h1, h2, mask, APIX, settings, dev="cpu", log=lambda *a: None, lean=True)
    original = sharpen.postprocess

    def full_input_analysis(*args, **kwargs):
        assert kwargs.pop("statistics_only") is True
        return original(*args, **kwargs)

    monkeypatch.setattr(sharpen, "postprocess", full_input_analysis)
    slow = density_modify(h1, h2, mask, APIX, settings, dev="cpu", log=lambda *a: None, lean=True)
    for key in ("half1", "half2"):
        assert torch.equal(fast[key], slow[key])
    for key in fast["fsc"]:
        np.testing.assert_array_equal(fast["fsc"][key], slow["fsc"][key])
    assert fast["b_factor"] == slow["b_factor"]
    assert fast["resolution_a"] == slow["resolution_a"]


def test_anonymous_evaluation_identity_omits_source_names(tmp_path):
    from scripts.denmod_anonymous_eval import source_identity
    path = tmp_path / "confidential_source.mrc"
    path.write_bytes(b"map content")
    identity = source_identity(path)
    assert set(identity) == {"bytes", "sha256"}
    assert identity["bytes"] == 11 and len(identity["sha256"]) == 64
    assert str(tmp_path) not in str(identity) and path.name not in str(identity)


def test_anonymous_evaluation_suppresses_diagnostics_and_exception_paths(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from scripts import denmod_anonymous_eval as evaluator
    secret = "confidential_source_identifier"

    def noisy_failure(config, out, repeats, emit, state):
        print(secret)
        print(secret, file=sys.stderr)
        state.update(case="case_01", job=7, phase="input")
        raise OSError(secret)

    monkeypatch.setattr(evaluator, "evaluate", noisy_failure)
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"cases": []}), encoding="utf-8")
    assert evaluator.main(["--config", str(config), "--out", str(tmp_path / "out")]) == 1
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert captured.err == ""
    assert json.loads(captured.out) == dict(case="case_01", job=7, phase="input", status="failed", error_type="OSError")


def test_anonymous_reference_hand_uses_final_input_fit(monkeypatch):
    from scripts import denmod_anonymous_eval as evaluator
    calls = []
    monkeypatch.setattr(evaluator.voltools, "flip_hand", lambda value: value + 1)

    def align(moving, average, apix, **options):
        flipped = bool(torch.as_tensor(moving).mean() > .5)
        assert options['check_hand'] is False and options['res_a'] == 8
        calls.append(flipped)
        return dict(score=.9 if flipped else .3, score_coarse=.4 if flipped else .5)

    monkeypatch.setattr(evaluator.voltools, "align_maps", align)
    original = torch.zeros(4, 4, 4)
    chosen = evaluator.align_reference(original, original, 1, 1, torch.ones_like(original))
    assert calls == [False, True] and chosen['flipped'] is True
    assert chosen['final_hand_scores'] == [.3, .9]


def test_research_half_quality_uses_own_noise_power():
    from scripts.denmod_ideas import input_half_quality
    X = [torch.full((32,), 2 ** .5, dtype=torch.complex128)]
    value = input_half_quality(X, torch.tensor([32.], dtype=torch.float64),
                               torch.zeros(32, dtype=torch.long), 1, smooth=0)
    assert torch.allclose(value, torch.tensor([.5], dtype=torch.float64))


def test_research_noise_ratio_recovers_unequal_variances():
    from scripts.denmod_ideas import noise_ratio
    rng = np.random.default_rng(29)
    signal = rng.normal(size=100_000)
    a = torch.tensor(signal + rng.normal(size=len(signal)))
    b = torch.tensor(signal + 2 * rng.normal(size=len(signal)))
    selection = torch.ones_like(a, dtype=torch.bool)
    assert abs(noise_ratio(a, b, selection) - np.sqrt(.4)) < .015
    assert abs(noise_ratio(b, a, selection) - np.sqrt(1.6)) < .015


def test_research_posterior_response_matches_finite_difference():
    from scripts.denmod_ideas import posterior_response
    from celeris.denmod import posterior_mean
    x = torch.linspace(-2, 3, 101)
    sigma = torch.linspace(.3, .8, len(x))
    prior = (torch.tensor([.4, .6]), torch.tensor([-.5, 1.]), torch.tensor([.15, .7]))
    numeric = (posterior_mean(x + .001, prior, sigma) - posterior_mean(x - .001, prior, sigma)) / .002
    assert torch.allclose(posterior_response(x, prior, sigma), numeric, atol=.001, rtol=.003)


def test_research_omission_jacobian_accounts_for_conjugate_mode():
    from scripts.denmod_ideas import omitted_coefficient
    n = 16
    z, y, x = torch.meshgrid(*(torch.arange(n) for _ in range(3)), indexing='ij')
    mask = .5 + .4 * torch.cos(2 * np.pi * (4 * z + 2 * y + 4 * x) / n)
    value = torch.randn((n,) * 3, generator=torch.Generator().manual_seed(4))
    protein = (torch.ones(1), torch.zeros(1), torch.tensor([.6]))
    solvent = (torch.ones(1), torch.zeros(1), torch.tensor([.01]))
    original, diagonal, jacobian, omitted = omitted_coefficient(value, mask, protein, solvent, .5, (2, 1, 2))
    assert abs(jacobian - omitted) < .0005
    assert abs(diagonal - omitted) > .01


def test_research_experiment_restores_production_functions():
    from scripts.denmod_ideas import experiment
    from celeris import denmod
    old = denmod.modify, denmod.combine
    with pytest.raises(RuntimeError):
        with experiment('half_both'):
            assert denmod.modify is not old[0] and denmod.combine is not old[1]
            raise RuntimeError('test interrupted experiment')
    assert (denmod.modify, denmod.combine) == old


def test_research_uniform_gate_rejects_pooled_gain_and_missing_cases():
    from scripts.denmod_ideas_assess import quality_gate
    cases = []
    for i, gain in enumerate((.02, -.0001)):
        cases.append(dict(case=f'case_{i}', primary_region='atomic', samples=[
            dict(arm='baseline', scores={'6-3.5': {'atomic': .5, 'solvent_mask': .5}}),
            dict(arm='candidate', scores={'6-3.5': {'atomic': .5 + gain, 'solvent_mask': .5}})]))
    assert not quality_gate(dict(cases=cases))['candidate']['passed']
    cases[1]['samples'].pop()
    assert not quality_gate(dict(cases=cases))['candidate']['passed']
    partial = dict(protocol=dict(expected_cases=['case_0', 'case_1']), cases=cases[:1])
    assert not quality_gate(partial)['candidate']['passed']


def test_research_precision_average_uses_inverse_variance_only_for_clear_imbalance():
    from scripts.denmod_ideas import average_halves
    result = dict(half1=torch.ones(2), half2=torch.full((2,), 3.))
    value, weights = average_halves(result, dict(arm='adaptive_precision', noise_sd=[1., 2.]))
    assert weights == (.8, .2) and torch.allclose(value, torch.full((2,), 1.4))
    value, weights = average_halves(result, dict(arm='adaptive_precision', noise_sd=[1., 1.05]))
    assert weights == (.5, .5) and torch.equal(value, torch.full((2,), 2.))


def test_density_modify_noise_with_empty_protein_boundary():
    """Pure noise: the halves' protein masks can be empty (it raised RuntimeError before MIN_PROTEIN_VOXELS; such a
    half is returned as its input): the cross-validated FSC stays at noise."""
    rng = np.random.default_rng(101)
    h1, h2 = [rng.normal(size=(N,) * 3).astype(np.float32) for _ in range(2)]
    _, _, mask = _phantom()
    result = density_modify(h1, h2, mask, APIX, dev='cpu', lean=True, log=lambda *a: None)
    assert np.nanmean(abs(result['fsc']['cv'][4:])) < .06


def test_one_component_prior_is_the_voxel_em():
    """k = 1 (the solvent prior): the EM run on the weighted mean and variance of all voxels equals the per-voxel EM
    (as before, on a set small enough to be used whole; odd size: the same median start), with signal (var > sigma^2)
    and without (the variance floor)."""
    from celeris.denmod import fit_prior
    rng = np.random.default_rng(4)
    x = torch.as_tensor(rng.normal(0.3, 1.2, 99_999))
    w = torch.ones_like(x)
    for sigma in (0.5, 1.1, 1.5):
        s2, var_x = sigma ** 2, float(((x - x.mean()) ** 2).mean())
        mu = torch.quantile(x, torch.tensor([0.5], dtype=torch.float64))
        v = torch.full((1,), max(var_x - s2, 1e-6 * var_x + 1e-12), dtype=torch.float64)
        for _ in range(80):             # the loop of fit_prior for k > 1, with one component
            tot = v + s2
            b = mu + v / tot * (x[:, None] - mu)
            mu = b.mean(0)
            v = (((b - mu) ** 2).mean(0) + v * s2 / tot).clamp_min(1e-8 * var_x + 1e-12)
        pi1, mu1, v1 = fit_prior(x, w, sigma, 1)
        assert float(pi1) == 1.0
        assert abs(float(mu1) - float(mu)) < 1e-9 and abs(float(v1) / float(v) - 1) < 1e-9, (sigma, mu1, mu, v1, v)


@pytest.mark.parametrize('center_a', [0.0, 16.0])
def test_modified_half_holds_no_voxel_of_the_other_half(center_a):
    """Gold standard: half 1's modified map depends on half 2 only through per-shell numbers (weights, noise levels,
    B-factor, FSC), never voxel by voxel. Half 2's noise replaced by another draw of the same spectrum: the change in
    half 1's modified map does not correlate with the change in half 2 (0.002 here; a 1 % voxel leak reads 0.025)."""
    truth, (h1, h2), mask = _phantom()
    rng = np.random.default_rng(11)
    k = np.fft.rfftn(rng.standard_normal(h2.shape))
    alt = np.fft.irfftn(k * np.abs(np.fft.rfftn(h2 - truth)) / np.abs(k).clip(1e-12), s=h2.shape)
    h2b = (truth + alt).astype(np.float32)
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None, lean=True)
    rb = density_modify(h1, h2b, mask, APIX, DensityModifySettings(local_center_a=center_a), dev="cpu", log=lambda *a: None, lean=True)
    du = (r["half1"] - rb["half1"]).numpy().ravel()
    dh = (h2 - h2b).ravel()
    m = mask.ravel() > 0.5
    c = float(np.corrcoef(du[m], dh[m])[0, 1])
    c_leak = float(np.corrcoef(du[m] + 0.01 * dh[m], dh[m])[0, 1])
    assert abs(c) < 0.01 < c_leak, (c, c_leak)


def test_centered_prior_tracks_a_constant_background():
    """An additive background changes the protein posterior by that constant, preserving its density contrast."""
    from celeris.denmod import modify
    g = torch.Generator().manual_seed(14)
    noise = torch.randn((32,) * 3, generator=g)
    x = torch.exp(0.6 * torch.randn((32,) * 3, generator=g)) + noise
    mask = torch.ones_like(x)
    a, _ = modify(x, noise, mask, apix=1.0, scale_a=8.0, center_a=16.0)
    b, _ = modify(x + 3.0, noise, mask, apix=1.0, scale_a=8.0, center_a=16.0)
    assert torch.allclose(b, a + 3.0, atol=2e-5, rtol=0)


def test_helical_refinement_uses_its_own_mask(tmp_path):
    """mask auto on a helical refinement (helical_rise_a > 0) takes the refinement's mask, as Sharpen does: an
    automatic mask over the whole box length read MAVS (EMPIAR-10031) at 2.1 A, the screw copies' interpolation
    errors near Nyquist counted as signal, against the refinement's own 3.32 A."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris import project as pr
    p = pr.Project(str(tmp_path / "prj"))
    truth, (h1, h2), mask = _phantom()
    rj = p.new_job("Refine3D", dict(sym="C1", helical_rise_a=5.06, helical_twist_deg=-101.2), [], "helical")
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    j = jobs.new_job(p, "DensityModify", {"maps": rj.id}, {})
    s = jobs.registry()["DensityModify"].run(p, j, log=lambda *a: None)
    assert s["mask"].endswith("mask.mrc") and s["mask"] != "auto", s["mask"]


def _smooth_phantom(seed=0, noise=0.2, kn=6.0):
    """Gaussian blobs at 3 A/px, halves = truth + noise rising with frequency, each Wiener-filtered by the true SSNR
    (a regularised reconstruction's halves): their FSC ends (<= 0.01) near shell 15 of 32, the truth goes on."""
    n, rng = N, np.random.default_rng(seed)
    z, y, x = np.mgrid[:n, :n, :n] - n / 2
    v = np.zeros((n,) * 3)
    for _ in range(60):
        c = rng.uniform(-1, 1, 3) * [11, 9, 8]
        s = rng.uniform(1.0, 2.0)
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    t = (v / v.std()).astype(np.float32)
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, np.fft.rfftfreq(n) * n,
                                                indexing="ij")))
    T, sh = np.fft.rfftn(t), np.round(k).astype(int)
    ss = np.bincount(sh.ravel(), (np.abs(T) ** 2).ravel()) / np.bincount(sh.ravel())
    nn = (noise * np.exp(k / kn)) ** 2 * n ** 3
    hs = [np.fft.irfftn((T + np.fft.rfftn(rng.standard_normal(t.shape)) * noise * np.exp(k / kn))
                        * ss[sh] / (ss[sh] + nn), s=t.shape, axes=(0, 1, 2)).astype(np.float32) for _ in range(2)]
    e = np.sqrt((x / 17) ** 2 + (y / 15) ** 2 + (z / 14) ** 2)
    return t, hs, np.clip((1.2 - e) / 0.2, 0, 1).astype(np.float32)


def test_past_the_input_fsc_only_what_beats_the_mask_null(monkeypatch):
    """Past the input FSC's end a shell is combined only where the modified half's covariance with the other half beats
    the same with that half's phases randomised there (the mask's own imprint). Without the gate, relion_project
    particles refined to 9.1 A gave modified halves anti-correlated with the truth past the end (FSC -0.14 mean, -0.35
    at worst over shells 24-32; the input +0.03); with it +0.06 / -0.01, the band 16-22 0.841 either way, beta-gal 008
    vs 6CVM unchanged (2.24 A, 0.531, CC_mask 0.734). This phantom: past the end 0.015 -> 0.025 (mean), the shells
    below k_end - 2 as before (two shells under it change by up to 0.08: the protein / solvent regions are blended in
    real space)."""
    import celeris.denmod as dmo
    truth, (h1, h2), mask = _smooth_phantom()
    t = torch.as_tensor(truth)
    seen = []
    orig = dmo.combine

    def spy(*a, **k):
        out = orig(*a, **k)
        fl = a[8] if len(a) > 8 else k.get("floor")
        if fl is not None:
            past = torch.isfinite(fl)
            seen.append(bool((out["good"] & past & ~(a[1][:, 1] > fl)).any()))
            seen.append(int(past.sum()))
        return out
    out = {}
    for arm in ("gate", "none"):
        monkeypatch.setattr(dmo, "combine", spy if arm == "gate" else (lambda *a, **k: orig(*a[:8])))
        r = dmo.density_modify(h1, h2, mask, 3.0, dev="cpu", log=lambda *a: None)
        out[arm] = fsc_maps(torch.as_tensor(0.5 * (r["half1"] + r["half2"])), t).numpy()
    f12 = np.nan_to_num(r["fsc"]["input"])
    k0 = 3 + int(np.nonzero(f12[3:] <= 0.01)[0][0])
    assert 10 < k0 < 25 and seen and any(seen[1::2]), (k0, seen)
    assert not any(seen[0::2])                      # nothing past the end combined at or under its null
    assert np.abs(out["gate"][3:k0 - 2] - out["none"][3:k0 - 2]).max() < 0.01
    assert out["gate"][k0:].mean() > out["none"][k0:].mean() - 0.005 and out["gate"][k0:].mean() > 0.0, \
        (out["gate"][k0:], out["none"][k0:])


def test_density_modify_job_on_a_sharpen_job(tmp_path):
    """A Sharpen job holds a map, its half maps are those of the refinement it sharpened: the job ran to the end and
    then failed writing its provenance (ValueError "no path specified": the source's half maps looked up without the
    project). Its record names the refinement's half maps."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris import project as pr
    p = pr.Project(str(tmp_path / "prj"))
    truth, (h1, h2), mask = _phantom()
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    sj = p.new_job("Sharpen", dict(refine=rj.id, cls=0), [rj], "sharp")
    ab._save_mrc(sj.out("sharpened.mrc"), torch.as_tensor(0.5 * (h1 + h2)), APIX)
    p.set_status(sj, "finished", dict(resolution_a=3.0))
    j = jobs.new_job(p, "DensityModify", {"maps": sj.id}, {})
    s = jobs.registry()["DensityModify"].run(p, j, log=lambda *a: None)
    got = s["density_modification"]["source_half_maps"]
    assert [os.path.normpath(p.abs(x)) for x in got] == [os.path.normpath(rj.find(f"half{i}_unfil.mrc")) for i in (1, 2)], got


def test_empty_protein_mask_leaves_the_half_unmodified():
    """A half whose own protein mask is empty (pure noise: the threshold finds nothing) used to crash the prior fit
    (torch.quantile of no voxels); it is left as it is and says so."""
    from celeris.denmod import modify
    g = torch.Generator().manual_seed(0)
    x, noise = torch.randn((32,) * 3, generator=g), torch.randn((32,) * 3, generator=g)
    d, info = modify(x, noise, torch.zeros_like(x), 3, 1.0)
    assert torch.equal(d, x)
    assert "unmodified" in info and info["prior"] == []


def _empty_protein(monkeypatch, which):
    """masking.auto_mask returns an empty protein mask for the halves in `which` (0, 1) - forced empty half masks."""
    from celeris import masking
    real, calls = masking.auto_mask, []

    def fake(h, *a, **k):
        i = len(calls) % 2
        calls.append(i)
        out = real(h, *a, **k)
        return torch.zeros_like(out) if i in which else out
    monkeypatch.setattr(masking, "auto_mask", fake)


@pytest.mark.parametrize("which", [(0,), (0, 1)])
@pytest.mark.parametrize("lean", [False, True])
def test_skipped_half_is_returned_as_its_input(monkeypatch, which, lean):
    """A half modify() leaves unmodified (no protein region) must not be combined and solvent-weighted by
    density_modify (forced empty half masks: that changed half 1 ~14 % in norm, its CV FSC not the input's). It is
    returned as its original input, out of the combination, its cross-half FSC the input's; with
    both skipped the cross-validated FSC and resolution are the input's."""
    truth, (h1, h2), mask = _phantom()
    _empty_protein(monkeypatch, which)
    r = density_modify(h1, h2, mask, APIX, dev="cpu", log=lambda *a: None, lean=lean)
    out = [np.asarray(r[k]) if not torch.is_tensor(r[k]) else r[k].numpy() for k in ("half1", "half2")]
    assert r["skipped"] == [i in which for i in (0, 1)]
    for i, h in enumerate((h1, h2)):
        if i in which:
            assert np.array_equal(out[i], h), i
            k = ("half1_vs_input2", "half2_vs_input1")[i]
            assert np.allclose(r["fsc"][k], r["fsc"]["input"], equal_nan=True)
        else:
            assert np.linalg.norm(out[i] - h) / np.linalg.norm(h) > 0.05          # (the other half is modified)
    if len(which) == 2:
        assert np.allclose(r["fsc"]["cv"], r["fsc"]["input"], equal_nan=True)
        assert r["resolution_a"] == r["resolution_input_a"]
    else:
        ok = np.isfinite(r["fsc"]["input"]) & (r["fsc"]["input"] > 0.02)
        assert np.allclose(r["fsc"]["cv"][ok], np.clip(r["fsc"]["half2_vs_input1"][ok], -1, 1), atol=1e-5)
    if not lean:
        assert sum("left unmodified" in w for w in r["warnings"]) == len(which)


def test_skipped_half_in_the_job(tmp_path, monkeypatch):
    """End to end (the DensityModify job): a skipped half's written half map is the input half map."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris import project as pr
    from celeris.maputil import read_mrc
    p = pr.Project(str(tmp_path / "prj"))
    truth, (h1, h2), mask = _phantom()
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    _empty_protein(monkeypatch, (0,))
    j = jobs.new_job(p, "DensityModify", {"maps": rj.id}, {"mask": "input"})
    s = jobs.registry()["DensityModify"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    out1, _ = read_mrc(j.find("half1_unfil.mrc"))
    assert np.allclose(out1, h1, atol=1e-6) and any("half 1" in w and "unmodified" in w for w in s.get("warnings", []))


def test_a_b_factor_without_a_guinier_fit_is_said():
    """Fewer than 3 shells between fit_from_a and the map's resolution: the B-factor is 0 - said in the warnings (it was
    silent); a B given by the user is not warned about."""
    rng = np.random.default_rng(4)
    h1, h2 = (rng.standard_normal((N,) * 3).astype(np.float32) for _ in range(2))
    _, _, mask = _phantom()
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(), dev="cpu", log=lambda *a: None)
    assert any("B-factor is 0" in w for w in r["warnings"]), r["warnings"]
    r = density_modify(h1, h2, mask, APIX, DensityModifySettings(b_factor=-50.0), dev="cpu", log=lambda *a: None)
    assert not any("B-factor is 0" in w for w in r["warnings"])


def test_modified_halves_are_refused_through_a_volume_tools_job(tmp_path):
    """A DensityModify job's modified halves are not independent half maps: Sharpen and DensityModify refuse the job
    itself, and also a VolumeTools job (or a chain of them) that hands the same halves on - through it a Sharpen job
    reported the modified halves' own FSC as its resolution and a second DensityModify read 3.20 -> 2.67 -> 2.29 A on
    this phantom. A VolumeTools job of the refinement's own halves is still taken."""
    from celeris import abinitio as ab
    from celeris import jobinputs, jobs
    from celeris import project as pr
    from celeris.jobinputs_core import modified_halves_source
    p = pr.Project(str(tmp_path / "prj"))
    truth, (h1, h2), mask = _phantom()
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=3.0))
    reg = jobs.registry()
    # a finished DensityModify job (its files stand in for a run: the rule reads the jobs, not the maps)
    dj = jobs.new_job(p, "DensityModify", {"maps": rj.id}, {"mask": "input"})
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("mask.mrc", mask)):
        ab._save_mrc(dj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(dj, "finished", dict(resolution_a=2.7))

    def volume_tools(src):
        j = jobs.new_job(p, "VolumeTools", {"map": src.id}, {"operation": "invert"})
        reg["VolumeTools"].run(p, j, log=lambda *a: None)
        return p.job(j.id)
    v1 = volume_tools(dj)
    v2 = volume_tools(v1)
    assert "halves" in jobinputs.holds(p, v2)               # the modified halves, handed on twice
    assert modified_halves_source(p, v2).id == dj.id and modified_halves_source(p, rj) is None
    for t, key in (("Sharpen", "refine"), ("DensityModify", "maps")):
        for src in (dj, v1, v2):
            with pytest.raises(ValueError, match="DensityModify|density-modified"):
                jobs.new_job(p, t, {key: src.id}, {})
        spec = reg[t]
        why = jobinputs.input_refusal(p, spec, next(i for i in spec.inputs if i.name == key), v2)
        assert why and "not independent" in why, why
    ok = volume_tools(rj)                                   # the refinement's own halves, moved: taken as before
    assert modified_halves_source(p, ok) is None
    for t, key in (("Sharpen", "refine"), ("DensityModify", "maps")):
        assert jobs.new_job(p, t, {key: ok.id}, {}).type == t


def test_cross_validated_curves_share_the_input_pairs_randomised_shells():
    """The cross-validated FSC is a ratio of three corrected masked FSCs: FSC(U1, A2) FSC(U2, A1) / FSC(A1, A2). Each
    used to randomise from its own shells, and a modified half's flattened solvent moves its unmasked FSC (the start of
    both corrections) - the first randomised shell's dip then landed on the crossing (EMD-58671: 0.293 -> 0.131 in one
    shell, the reported resolution 4.24 A against the input's 4.01 A). Here the solvent of half 1 is flattened, as the
    modification does: the numerators must be randomised on the input pair's shells."""
    from celeris.abinitio import corrected_masked_fsc, fsc_info_of
    from celeris.denmod import cross_validated
    truth, (h1, h2), m = _phantom()
    a1, a2, mt = (torch.as_tensor(np.asarray(x, np.float32)) for x in (h1, h2, m))
    u1, u2 = a1 * mt, a2 * mt                    # solvent flattened: the unmasked FSC with the other half changes
    info = {}
    f12 = corrected_masked_fsc(a1, a2, mt, info=info)
    own = {}
    corrected_masked_fsc(u1, a2, mt, info=own)
    assert (own.get("k_r"), own.get("leak_k")) != (info.get("k_r"), info.get("leak_k")), (own, info)   # the case
    f1o, f2o, f_cv, _, support = cross_validated(a1, a2, u1, u2, mt, f12)
    assert support == "masked"
    for f in (f1o, f2o):
        fi = fsc_info_of(f) or {}
        assert (fi.get("k_r"), fi.get("leak_k")) == (info.get("k_r"), info.get("leak_k")), (fi, info)
