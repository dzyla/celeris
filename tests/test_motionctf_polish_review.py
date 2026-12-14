# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Independent numerical checks for preprocessing and polishing optimisations, on CPU or the selected GPU."""
import json
import math

import numpy as np
import pytest
import torch

from celeris import gpu, polish as po, preprocess as pp


@pytest.mark.parametrize("kv", [200.0, 300.0])
@pytest.mark.parametrize("dose,pre", [(0.0, 10.0), (1e-8, 0.0), (1.4, 15.0), (2.0, 3000.0)])
def test_dose_filter_matches_exposure_model(kv, dose, pre):
    k = torch.linspace(0, 0.8, 67, device=gpu.default())
    n = 39
    # Evaluate the published exponential model in float64 (on the CPU: MPS has none), including the common pre-dose
    # factor.
    ne = 0.245 * k.cpu().double().clamp_min(1e-4).pow(-1.665) + 2.81
    ne *= pp.exposure_voltage_factor(kv)        # (the beta^2 ratio to 300 kV, 0.802 at 200 kV - not a flat 0.8)
    exposure = pre + (torch.arange(n, dtype=torch.float64) + 0.5) * dose
    logq = -exposure[:, None] / (2 * ne)
    ref = torch.exp(logq - 0.5 * torch.logsumexp(2 * logq, dim=0) + 0.5 * math.log(n))
    got = pp.dose_weights(n, dose, k, pre, kv)
    assert torch.allclose(got.cpu().double(), ref, atol=2e-6, rtol=2e-6)
    assert torch.allclose(got.square().sum(0), torch.full_like(k, n), rtol=1e-6)
    chunks = torch.cat([pp.dose_weights(n, dose, k, pre, kv, range(i, min(i + 2, n)))
                        for i in range(0, n, 2)])
    assert torch.equal(got, chunks)


def test_dose_model_versions(tmp_path):
    """Model 1 = the earlier filter (0.8 below 250 kV) exactly; model 2 the beta^2 scaling; a new MotionCtf job
    records model 2, and one made before (no dose_model) keeps model 1 when it is resumed."""
    from celeris import pipeline as pl
    from celeris.project import Project
    assert pp.exposure_voltage_factor(120, 1) == 0.8 and pp.exposure_voltage_factor(300, 1) == 1.0
    assert abs(pp.exposure_voltage_factor(120, 2) - 0.5708) < 1e-3 and pp.exposure_voltage_factor(300, 2) == 1.0
    k = torch.linspace(0.01, 0.5, 40, dtype=torch.float64)
    n, dpf = 30, 1.5
    ne = 0.8 * (0.245 * k.pow(-1.665) + 2.81)                    # a flat 0.8 factor at 120 kV
    dose = (torch.arange(n, dtype=torch.float64) + 0.5) * dpf
    q = torch.exp(-dose[:, None] / (2 * ne[None]))
    old = q * torch.sqrt(n / q.pow(2).sum(0, keepdim=True))
    assert torch.allclose(pp.dose_weights(n, dpf, k, 0.0, 120.0, model=1).double(), old, atol=1e-6)
    assert not torch.allclose(pp.dose_weights(n, dpf, k, 0.0, 120.0, model=2).double(), old, atol=1e-3)
    f = tmp_path / "raw" / "m.tif"
    f.parent.mkdir()
    f.write_bytes(b"x" * 4096)
    prj = Project(str(tmp_path / "prj"))
    mc = pl.motion_job(prj, prj.import_movies([str(f)]), pl.MotionSettings(apix=1.0, dose_total=40, kv=120.0))
    assert mc.params["dose_model"] == pp.DOSE_MODEL == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_ctf_periodogram_agrees_with_individual_tiles(dtype):
    dev = gpu.default()
    mic = torch.randn(211, 247, generator=torch.Generator().manual_seed(4)).to(dev, dtype)
    before = mic.clone()
    tile, step = 32, 16
    # Independent loop over tiles, with a high-precision reduction and the same edge taper.
    r = torch.arange(tile, device=dev).float()
    edge = torch.minimum(r, tile - 1 - r).div(tile * 0.05).clamp(max=1)
    win = torch.sin(math.pi / 2 * edge).square()
    powers = []
    for y in range(0, len(mic) - tile + 1, step):
        for x in range(0, mic.shape[1] - tile + 1, step):
            t = mic[y:y + tile, x:x + tile]
            t = (t - t.mean()) * win[:, None] * win[None]
            powers.append(torch.fft.rfft2(t).abs().square().cpu().double())
    ref = torch.stack(powers).mean(0)
    assert torch.allclose(pp.power_spectrum(mic, 1.0, tile).cpu().double(), ref, rtol=5e-7, atol=1e-4)
    assert torch.equal(mic, before)


@pytest.mark.parametrize("mode,bin_,ny", [("default", 2.0, 192), ("laptop", 2.0, 192),
                                         ("laptop", 2.0, 194), ("screen", 2.0, 192),
                                         ("laptop", 1.5, 192)])
def test_polish_rebuilds_the_motion_job_pixels(tmp_path, monkeypatch, mode, bin_, ny):
    from celeris.project import Project
    import mrcfile
    rng = np.random.default_rng(1)
    fr = rng.poisson(20.0, (6, ny, ny)).astype(np.uint8)
    movie = tmp_path / "movie.mrc"
    with mrcfile.new(str(movie)) as m:
        m.set_data(fr)
    project = Project(str(tmp_path / "prj"))
    imp = project.import_movies([str(movie)])
    mid = int(project.movies(imp)["id"].iloc[0])
    mc = project.new_job("MotionCtf", dict(apix=1.0, dose_total=30, bin=bin_, patches=5 if mode == "screen" else 0,
                                         mode=mode), [imp])
    pj = project.new_job("Polish", dict(micrographs=mc.id), [mc])
    ref = pp.motion_correct(fr, None, 1.0, 5.0, bin=bin_, patches=0, keep_frames=True,
                            real_bin=mode in ("laptop", "screen"))
    with open(mc.per_movie("Stats", project.movie(mid), ".json"), "w", encoding="utf-8") as f:
        json.dump(dict(shifts=ref.shifts.tolist(), local=None), f)
    from celeris import pipeline
    def no_motion(*args, **kwargs):
        raise AssertionError("stored motion must be reused")
    from celeris import pipeline_movie  # (split: patched where used)
    for _mod in (pipeline, pipeline_movie):
        monkeypatch.setattr(_mod, "_motion", no_motion)
    got = po._movie_frames(project, mc, mid, fr, job=pj)
    # (Polish keeps the real frames its cuts read: compared with motion correction's frames, from its spectra)
    assert torch.allclose(got.frames(), pp._frames(ref.frames_ft), atol=1e-4, rtol=1e-5)
    assert np.array_equal(got.shifts, ref.shifts)


def test_polish_fallback_does_not_write_upstream_without_gain(tmp_path):
    from celeris.project import Project
    import mrcfile
    fr = np.random.default_rng(1).poisson(20, (4, 128, 128)).astype(np.uint8)
    path = tmp_path / "movie.mrc"
    with mrcfile.new(str(path)) as m:
        m.set_data(fr)
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies([str(path)])
    mc = p.new_job("MotionCtf", dict(apix=1.0, dose_total=30, bin=1.0, patches=0), [imp])
    pj = p.new_job("Polish", dict(micrographs=mc.id), [mc])
    mid = int(p.movies(imp)["id"].iloc[0])
    before = dict(mc.params)
    po._movie_frames(p, mc, mid, fr, job=pj)
    assert mc.params == before and p.job(mc.id).params == before


def _autograd_tracks(G, basis, prior, ky, kx, lo):
    """An independent differentiation of the negative Gaussian log posterior."""
    cf = torch.zeros((len(G), 3, 2), device=G.device, requires_grad=True)
    opt = torch.optim.Adam([cf], lr=0.15)
    for it in range(120):
        use = lo if it < 50 else slice(None)
        d = torch.einsum("nk,bkx->bnx", basis, cf)
        phase = 2 * math.pi * (d[..., 0, None] * kx[use] + d[..., 1, None] * ky[use])
        likelihood = (G[..., use] * torch.exp(1j * phase)).real.sum()
        loss = -likelihood + 0.5 * (cf.square() * prior[None, :, None]).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return cf.detach()


@pytest.mark.parametrize("signal", [False, True])
def test_track_gradient_matches_autograd_and_recovers_motion(signal):
    dev = gpu.default()
    gen = torch.Generator().manual_seed(5)
    n, nf, b = 12, 400, 3
    kx = (0.3 * torch.rand(nf, generator=gen)).to(dev)
    ky = (0.6 * torch.rand(nf, generator=gen) - 0.3).to(dev)
    lo = kx.square() + ky.square() < 0.1 ** 2
    basis = po._basis(n, dev)
    prior = torch.tensor([1.0, 0.25, 0.0625], device=dev)
    truth = (torch.randn(b, 3, 2, generator=gen) * 0.6).to(dev)
    d = torch.einsum("nk,bkx->bnx", basis, truth)
    G = torch.randn(b, n, nf, dtype=torch.complex64, generator=gen).to(dev) * 0.02
    if signal:
        G += torch.exp(-2j * math.pi * (d[..., 0, None] * kx + d[..., 1, None] * ky))
    ref = _autograd_tracks(G, basis, prior, ky, kx, lo)
    got = po._fit_tracks(G, basis, prior, ky, kx, lo)
    assert torch.allclose(got, ref, atol=2e-4, rtol=2e-4)
    if signal:
        fitted = torch.einsum("nk,bkx->bnx", basis, got)
        assert float((fitted - d).square().mean().sqrt()) < 0.02


def test_dose_given_against_the_counts_recorded():
    """MotionCtf's dose check (pipeline.dose_mismatch): the total dose given against the counts per A^2 the movies
    recorded. The tutorial's movies (34.6 counts/A^2 for 30.6 e/A^2 given, 24 frames at 0.885 A) pass; the same
    field's 49-frame originals run with that dose (70.7: 2.3 x) warn - before, nothing did, and dose weighting and
    the report used the given value. Counts that cannot be electrons (an integrating detector) are not judged."""
    from celeris.pipeline import dose_mismatch
    ok = dose_mismatch([34.0, 34.6, 35.5], [24, 24, 24], 0.885, 30.6)
    assert ok and "warning" not in ok and ok["ratio"] == pytest.approx(34.6 / 30.6, abs=1e-3)
    assert ok["per_pixel_frame"] == pytest.approx(34.6 * 0.885 ** 2 / 24, abs=1e-3)
    high = dose_mismatch([70.0, 70.7, 71.2, None], [49] * 4, 0.885, 30.6)
    assert high["ratio"] == pytest.approx(2.31, abs=0.01) and "more electrons were recorded" in high["warning"]
    assert "dose_total" in high["warning"] and "70.7" in high["warning"]
    low = dose_mismatch([9.0, 10.0, 11.0], [40] * 3, 1.0, 60.0)
    assert "far fewer electrons" in low["warning"]
    assert "warning" not in dose_mismatch([25.0], [40], 1.0, 60.0)             # (thick ice, a filter: electrons lost)
    assert dose_mismatch([4000.0, 4100.0], [30, 30], 1.0, 40.0) is None        # 135 counts per pixel and frame
    assert dose_mismatch([], [24], 0.885, 30.6) is None and dose_mismatch([34.6], [24], 0.885, 0.0) is None


def test_binning_below_one_refused_at_make_and_on_edit(tmp_path):
    """MotionCtf bin 0 passed validation and divided by zero in binned_shape on every movie; bin 0.5 ran at the frame's
    size (binned_shape never grows a frame) while Extract and the label took half the pixel size. Both are refused
    when the job is made and when a queued job's settings change; 1 and 2 are taken."""
    from celeris import pipeline as pl
    from celeris.project import Project
    from celeris.scheduler import change_settings
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "m0.tif").write_bytes(b"x" * 64)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(raw / "m0.tif")])
    for b in (0.0, 0.5):
        with pytest.raises(ValueError, match="bin"):
            pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, bin=b))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, bin=2))
    prj.set_status(mc, "queued")
    with pytest.raises(ValueError, match="bin"):
        change_settings(prj, mc.id, {"bin": "0.5"})
    assert prj.job(mc.id).params["bin"] == 2
