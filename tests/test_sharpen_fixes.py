# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression controls for numerical support, physical grids and scientific metadata."""
import numpy as np
import pytest
import torch

from celeris import modelmaps
from celeris.jobspec import settings_of
from celeris.localres import _batch_size, localres
from celeris.mapfilter import sharpening_gain
from celeris.maputil import kgrid3, write_mrc, read_mrc
from celeris.sharpen import SharpenSettings, postprocess, read_mtf


def halves(n=48, seed=0):
    rng = np.random.default_rng(seed)
    k = kgrid3(n, "cpu").numpy() / n
    signal = np.fft.irfftn(np.fft.rfftn(rng.normal(size=(n,) * 3)) * np.exp(-30 * k ** 2),
                          s=(n,) * 3, axes=(0, 1, 2))
    return [(signal + 0.1 * rng.normal(size=signal.shape)).astype(np.float32) for _ in range(2)]


def test_safe_sharpening_at_editor_limit():
    v = np.random.default_rng(0).normal(size=(32,) * 3).astype(np.float32)
    out = modelmaps.bfactor(v, 0.86, -400, 3)
    assert np.isfinite(out).all()
    kk = kgrid3(32, "cpu").numpy() / (32 * 0.86)
    spectrum = np.fft.rfftn(out)
    assert np.max(np.abs(spectrum[kk >= 1 / 2.7])) < np.max(np.abs(spectrum)) * 1e-6
    with pytest.raises(ValueError, match="passband"):
        sharpening_gain(torch.tensor([1.]), -1000, torch.ones(1))
    assert torch.isfinite(sharpening_gain(torch.tensor([1.]), -400, torch.tensor([1e-30]))).all()
    with pytest.raises(ValueError, match="finite"):
        modelmaps.bfactor(v * np.nan, 1, -20, 3)


def test_grid_coordinates_and_no_wraparound():
    v = np.zeros((24,) * 3, np.float32)
    v[10, 11, 13] = 1
    source = dict(shape=v.shape, apix=1, origin=np.array([4., 0, 0]))
    target = dict(shape=v.shape, apix=1, origin=np.zeros(3))
    mapped, changed = modelmaps._on_grid(v, source, target)
    assert changed and np.unravel_index(mapped.argmax(), mapped.shape) == (10, 11, 17)
    assert np.allclose(mapped[:, :, :4], 0, atol=1e-6)
    assert modelmaps._on_grid(v, target, target)[0] is v
    # Coarser source pixels, nonzero origin, finer target pixels: the same landmark.
    source.update(apix=2)
    target.update(shape=(48,) * 3)
    mapped, _ = modelmaps._on_grid(v, source, target)
    assert np.unravel_index(mapped.argmax(), mapped.shape) == (20, 22, 30)


def test_prepare_origin_and_cache_version(tmp_path, monkeypatch):
    from types import SimpleNamespace
    v = np.zeros((24,) * 3, np.float32)
    v[10, 11, 13] = 1
    src, ref = tmp_path / "src.mrc", tmp_path / "ref.mrc"
    write_mrc(str(src), v, 1, origin_a=(4, 0, 0))
    write_mrc(str(ref), v, 1)
    j = SimpleNamespace(data_path=str(tmp_path / "job"))
    p = SimpleNamespace(rel=lambda path: str(path))
    monkeypatch.setattr(modelmaps, "_job", lambda *a: j)
    monkeypatch.setattr(modelmaps, "source_of", lambda *a: str(src))
    monkeypatch.setattr(modelmaps, "ref_path", lambda *a: str(ref))
    monkeypatch.setattr(modelmaps, "_flipped", lambda *a: False)
    monkeypatch.setattr(modelmaps, "_resolution", lambda *a: 3)
    one = modelmaps.prepare(p, j, "other")
    assert np.unravel_index(read_mrc(one["path"])[0].argmax(), v.shape) == (10, 11, 17)
    assert modelmaps.prepare(p, j, "other")["cached"]
    from celeris import mapfilter
    monkeypatch.setattr(mapfilter, "FILTER_VERSION", mapfilter.FILTER_VERSION + 1)
    two = modelmaps.prepare(p, j, "other")
    assert one["path"] != two["path"] and not two["cached"]


def test_cutoff_independent_of_fsc_and_fit():
    h1, h2 = halves()
    m = np.ones_like(h1)
    results = [postprocess(h1, h2, m, 1, SharpenSettings(resolution_a=cut, b_factor=-20), dev="cpu")
               for cut in (8, 12)]
    a, b = results
    assert a["resolution_a"] == b["resolution_a"] == a["fsc_resolution_a"]
    assert a["b_auto"] == b["b_auto"] and a["fit"] == b["fit"]
    assert [r["applied_lowpass_a"] for r in results] == [8, 12]
    assert not np.allclose(a["sharp"], b["sharp"])
    for bad in (1, -1, float("nan")):
        with pytest.raises(ValueError):
            postprocess(h1, h2, m, 1, SharpenSettings(resolution_a=bad), dev="cpu")
    legacy = type("Job", (), {"params": dict(settings_version=2, resolution_a=8)})()
    assert settings_of(legacy, SharpenSettings).fit_to_a == 8
    assert settings_of(legacy, SharpenSettings).auto_b is True


def test_manual_zero_and_nyquist_statistics():
    h1, h2 = halves(32)
    m = np.ones_like(h1)
    r = postprocess(h1, h2, m, 1, SharpenSettings(auto_b=False, fsc_weight=False), dev="cpu")
    assert r["b_factor"] == 0
    kk = torch.round(kgrid3(32, "cpu")).numpy()
    amp = np.abs(np.fft.rfftn((h1 + h2) * .5))
    expected = np.sqrt(np.mean(amp[kk == 16] ** 2))
    assert np.isclose(r["amp"][-1], expected, rtol=1e-5)


@pytest.mark.parametrize("options", [dict(), dict(b_factor=-20), dict(fit_method="relion"),
                                    dict(auto_b=False, fit_weighted=True, resolution_a=12)])
def test_statistics_only_matches_input_analysis_without_making_a_map(options, monkeypatch):
    h1, h2 = halves()
    m = np.ones_like(h1)
    settings = SharpenSettings(**options)
    full = postprocess(h1, h2, m, 1, settings, dev="cpu")
    # A statistics-only caller must not generate filtered maps or copy full volumes to the host.
    from celeris import mapfilter
    monkeypatch.setattr(mapfilter, "sharpening_gain", lambda *a: pytest.fail("generated a sharpening filter"))
    original_cpu = torch.Tensor.cpu

    def shell_cpu(tensor, *args, **kwargs):
        assert tensor.ndim < 3, "copied a full volume to the host"
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", shell_cpu)
    stats = postprocess(*(torch.as_tensor(v) for v in (h1, h2, m)), 1, settings, dev="cpu", statistics_only=True)
    assert "sharp" not in stats and "mask" not in stats
    for key in ("amp", "amp_fit", "mtf", "s2"):
        np.testing.assert_array_equal(stats[key], full[key])
    for key in stats["fsc"]:
        np.testing.assert_array_equal(stats["fsc"][key], full["fsc"][key])
    for key in ("b_factor", "b_auto", "resolution_a", "randomised_from_a", "fit_to_a", "content_to_a"):
        assert stats[key] == full[key]
    assert stats["fit"] == full["fit"]


@pytest.mark.parametrize("rows", ["0 1\n0 0.5", "0 1\n0.5 0", "0 1\n0.5 nan", "0.5 1\n0 0.5"])
def test_mtf_rejects_invalid_curves(tmp_path, rows):
    path = tmp_path / "mtf.star"
    path.write_text("data_mtf\nloop_\n_rlnResolutionInversePixel\n_rlnMtfValue\n" + rows + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MTF"):
        read_mtf(str(path))


def test_anisotropic_honors_cutoff_and_weighting(monkeypatch):
    from celeris import diagnostics
    from celeris.sharpen import anisotropic_filter
    n = 32
    curves = np.tile(np.linspace(1, 0, 17), (3, 1))
    d = dict(directions=np.eye(3), fsc=curves, shells=17, res_a={.143: np.full(3, 3.)})
    a = anisotropic_filter(d, n, 1, dev="cpu", resolution_a=4)
    b = anisotropic_filter(d, n, 1, dev="cpu", resolution_a=8)
    c = anisotropic_filter(d, n, 1, dev="cpu", resolution_a=4, fsc_weight=False)
    assert a[0, 0, 6] > 0 and b[0, 0, 6] == 0
    assert c[0, 0, 3] > a[0, 0, 3]
    monkeypatch.setattr(diagnostics, "directional_fsc_3d", lambda *a, **k: d)
    h1, h2 = halves(n)
    r = postprocess(h1, h2, np.ones_like(h1), 1, SharpenSettings(anisotropic=True, b_factor=-20), dev="cpu")
    assert r["directional"] is d


def test_local_memory_budget_and_batch_equivalence(monkeypatch):
    from celeris import gpu
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (4 * 1024 ** 3, 8 * 1024 ** 3))   # (engine.gpu_free: less headroom)
    count, per = _batch_size(56, 49797, "cpu", 32, 2048)
    assert 0 < count < 2048 and count * per <= 32 * 1024 ** 2
    with pytest.raises(ValueError, match="working memory"):
        _batch_size(56, 49797, "cpu", .001)
    h1, h2 = halves(32)
    a = localres(h1, h2, None, 1, 2, window_px=16, stride=8, filtered=False, dev="cpu", batch=2)
    b = localres(h1, h2, None, 1, 2, window_px=16, stride=8, filtered=False, dev="cpu", batch=20)
    assert a["stats"]["batch_size"] == 2
    assert torch.allclose(a["map"], b["map"], atol=1e-4)


def test_local_offset_invariance_and_inadequate_window():
    h1, h2 = halves(32)
    a = localres(h1, h2, None, 1, 2, window_px=16, stride=8, filtered=False, dev="cpu")
    b = localres(h1 + 100, h2 + 100, None, 1, 2, window_px=16, stride=8, filtered=False, dev="cpu")
    assert torch.allclose(a["map"], b["map"], atol=.002)
    inadequate = localres(h1, h2, None, 1, 8, filtered=False, dev="cpu")
    assert inadequate["stats"]["assessed"] is False and inadequate["stats"]["median_a"] is None
    assert torch.isnan(inadequate["map"]).all()
    with pytest.raises(ValueError, match="window"):
        localres(h1, h2, None, 1, 2, window_px=33, dev="cpu")


@pytest.mark.parametrize("with_mtf", [False, True])
def test_fit_against_local_relion_with_identical_fsc(tmp_path, monkeypatch, with_mtf):
    """Isolate the amplitude estimator from different randomized mask corrections."""
    import os
    import shutil
    import subprocess
    from celeris import abinitio
    from celeris.star import read_star
    executable = shutil.which("relion_postprocess")
    if not executable:
        pytest.skip("local RELION is not installed")
    h1, h2 = halves(48)
    paths = [tmp_path / "half1.mrc", tmp_path / "half2.mrc"]
    for path, half in zip(paths, (h1, h2)):
        write_mrc(str(path), half, 1)
    prefix = str(tmp_path / "relion")
    cmd = [executable, "--i", str(paths[0]), "--i2", str(paths[1]), "--o", prefix,
           "--angpix", "1", "--auto_bfac", "--autob_lowres", "10"]
    mtf = ""
    if with_mtf:
        mtf = str(tmp_path / "mtf.star")
        freq = np.linspace(0, .5, 101)
        with open(mtf, "w", encoding="utf-8") as f:
            f.write("data_mtf\nloop_\n_rlnResolutionInversePixel\n_rlnMtfValue\n")
            f.writelines(f"{x:.8f} {1 - .5*x:.8f}\n" for x in freq)
        cmd += ["--mtf", mtf, "--mtf_angpix", "1"]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    # RELION 4.0's relion_postprocess without a mask writes its .star and map, then fails drawing the logfile PDF
    # ("MetaDataTable::addToCPlot2D ERROR: cannot find y-axis label": no masked-FSC column to plot) and exits 1; the
    # star holds the unmasked FSC and the B this test compares (RELION 5 exits 0). Any other failure fails the test.
    if run.returncode and not ("addToCPlot2D" in run.stdout + run.stderr and os.path.exists(prefix + ".star")):
        raise AssertionError(f"relion_postprocess failed ({run.returncode}): {(run.stdout + run.stderr)[-2000:]}")
    data = read_star(prefix + ".star")
    fsc = data["fsc"]["rlnFourierShellCorrelationUnmaskedMaps"].to_numpy(dtype=np.float32)
    zeros = np.flatnonzero(fsc < .8)
    kr = int(zeros[0]) if len(zeros) else len(fsc) - 1

    def fixed_fsc(a, b, mask, **kwargs):
        f = torch.as_tensor(fsc, device=a.device)
        return f, f, torch.zeros_like(f), f, kr

    monkeypatch.setattr(abinitio, "corrected_masked_fsc", fixed_fsc)
    r = postprocess(h1, h2, np.ones_like(h1), 1, SharpenSettings(fit_method="relion"), dev="cpu", mtf_path=mtf)
    reference = float(data["general"].iloc[0]["rlnBfactorUsedForSharpening"])
    assert r["fit"]["amplitude"] == "mean" and r["fit"]["masked"] is False
    assert abs(r["b_auto"] - reference) < (.3 if with_mtf else .001), (r["b_auto"], reference)


def test_gpu_supported_gain_and_local_memory():
    from celeris import gpu
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        pytest.skip("GPU backend not selected")
    h1, h2 = halves(32)
    r = postprocess(h1, h2, np.ones_like(h1), .86,
                    SharpenSettings(b_factor=-400, resolution_a=3, fsc_weight=False), dev=dev)
    assert np.isfinite(r["sharp"]).all()
    h1, h2 = halves(80)
    cpu = localres(h1, h2, None, 1, 4, window_px=56, stride=14, batch=2, filtered=False, dev="cpu")
    # Accept device tensors, and bound actual peak allocation as well as the budget estimate.
    a, b = (torch.as_tensor(h, device=dev) for h in (h1, h2))
    gpu.reset_peak_memory_stats(dev)
    before = gpu.memory_allocated(dev)                 # (what earlier tests of this process still hold)
    result = localres(a, b, None, 1, 4, window_px=56, stride=14, memory_mb=32, filtered=False, dev=dev)
    gpu.synchronize(dev)
    assert result["stats"]["batch_size"] < 10
    assert torch.allclose(cpu["map"], result["map"].cpu(), atol=.002)
    assert gpu.max_memory_allocated(dev) - before < 128 * 1024 ** 2


def test_job_summary_and_directional_reuse(tmp_path, monkeypatch):
    from celeris import diagnostics, sharpen
    from celeris.project import Project
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {}, [], "source")
    h1, h2 = halves(32)
    for i, h in enumerate((h1, h2), 1):
        write_mrc(job.out(f"half{i}_unfil.mrc"), h, 1)
    write_mrc(job.out("mask.mrc"), np.ones_like(h1), 1)
    d = dict(directions=np.eye(3), fsc=np.tile(np.linspace(1, 0, 17), (3, 1)),
             shells=17, res_a={.143: np.full(3, 3.)})
    calculated, written = [], []

    def calculate(*args, **kwargs):
        calculated.append(d)
        return d

    def write(out, diagnostic, **kwargs):
        written.append(diagnostic)
        return {"corrected": True}

    monkeypatch.setattr(diagnostics, "directional_fsc_3d", calculate)
    monkeypatch.setattr(diagnostics, "write_directional", write)
    monkeypatch.setattr(sharpen, "figure", lambda *a: None)
    summary = sharpen.sharpen_maps(p, job, SharpenSettings(mask="refine", b_factor=-20, resolution_a=8,
                                   anisotropic=True, local_res=False), sharpen._InJob(job), log=lambda *a: None)
    assert len(calculated) == len(written) == 1 and written[0] is d
    assert summary["summary_version"] == 2 and summary["applied_lowpass_a"] == 8
    assert summary["resolution_a"] != 8 and summary["filter_mode"] == "directional"
    from celeris.star import read_star
    fsc = read_star(job.out("sharpen_fsc.star"))["general"].iloc[0]
    assert abs(float(fsc.rlnFinalResolution) - summary["fsc_resolution_a"]) < .001


def test_unassessed_local_rerun_clears_stale_maps(tmp_path):
    from types import SimpleNamespace
    from celeris.sharpen import local_resolution
    h1, h2 = halves(32)
    job = SimpleNamespace(out=lambda name: str(tmp_path / name))
    for name in ("localres.mrc", "localres_filtered.mrc", "localres.png"):
        (tmp_path / name).write_bytes(b"old result")
    r = dict(mask=np.ones_like(h1), resolution_a=8)
    out = local_resolution(job, h1, h2, r, 1, SharpenSettings(), "test", log=lambda *a: None)
    assert out["assessed"] is False
    assert (tmp_path / "localres.json").is_file() and not (tmp_path / "localres.mrc").exists()


def test_legacy_report_does_not_call_a_cutoff_measured_resolution():
    from types import SimpleNamespace
    from celeris.report import _map_resolution, _result_phrases
    job = SimpleNamespace(type="Sharpen", params={"resolution_a": 8})
    old = dict(resolution_a=8)
    assert _map_resolution(job, old) is None
    text = " ".join(_result_phrases(job, old))
    assert "legacy applied low-pass 8" in text and "corrected masked FSC 0.143" not in text
    new = dict(resolution_a=3, fsc_resolution_a=3, applied_lowpass_a=8)
    assert _map_resolution(job, new) == 3
    assert "applied low-pass 8" in " ".join(_result_phrases(job, new))


def test_relion_fit_ignores_the_dc_shell():
    """fit_method relion zeroes the FSC weight past the first shell below 1e-4. The DC shell is one complex value per
    half: zero-mean masked halves whose means differ in sign read FSC -1 there, and the search started at shell 0
    zeroed every shell - 0 fitted shells, B = 0 (phantom B 50 with noise: was 0, empirical fit -38)."""
    n, apix, b_true = 48, 1.0, 100.0
    rng = np.random.default_rng(1)
    kk = kgrid3(n, "cpu").numpy() / (n * apix)
    c = np.arange(n) - n // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    obj = rng.normal(size=(n,) * 3) * (r < 14)
    sig = np.fft.irfftn(np.fft.rfftn(obj) * np.exp(-b_true * kk ** 2 / 4), s=(n,) * 3)
    mask = (0.5 - 0.5 * np.cos(np.pi * np.clip((20 - r) / 4, 0, 1))).astype(np.float32)
    h1 = sig + 0.3 * sig.std() * rng.normal(size=sig.shape)
    h2 = sig + 0.3 * sig.std() * rng.normal(size=sig.shape)
    h1, h2 = h1 - (h1 * mask).sum() / mask.sum() + 1e-3, h2 - (h2 * mask).sum() / mask.sum() - 1e-3
    s = SharpenSettings(local_res=False, fit_method="relion")
    out = postprocess(h1.astype(np.float32), h2.astype(np.float32), mask, apix, s, dev="cpu")
    assert out["fsc"]["corrected"][0] < 0          # the case: the DC shell's FSC is negative
    assert out["fit"]["shells"] >= 5, out["fit"]
    assert -140 < out["b_factor"] < -50, out["b_factor"]


def test_curved_guinier_advice_when_the_automatic_b_is_already_between():
    """The curved-Guinier warning said "sharpen again with b_factor between the two" for an automatic B that already
    lay between them (B -23 / -76 over the two halves of the range, automatic -51: the tutorial's map). It now says
    that no single B fits both and which way a b_factor of one's own trades them; an automatic B outside the two
    keeps the old advice."""
    from celeris.sharpen import curved_guinier_note
    inside = curved_guinier_note(-23.0, -76.0, -51.0)
    assert "lies between the two" in inside and "sharpen again with b_factor between the two" not in inside
    assert "nearer -76" in inside and "nearer -23" in inside and "localres_filtered.mrc" in inside
    out = curved_guinier_note(-23.0, -76.0, -120.0)
    assert "sharpen again with b_factor between the two" in out and "finest resolutions too much" in out
    out = curved_guinier_note(-80.0, -150.0, -40.0)
    assert "sharpen again with b_factor between the two" in out and "middle resolutions too much" in out


def test_anisotropic_without_a_measured_directional_fsc_falls_back_to_isotropic(monkeypatch):
    """anisotropic sharpening filtered by the cones' curves even when the directional FSC is "not measured" (too few
    cones measurable): per-direction cut-offs from noise. Now the isotropic filter, said in a warning; with a measured
    one the filter reads the bridged curves (fsc_used) its per-cone resolutions came from, not the raw ones."""
    from celeris import diagnostics
    from celeris.sharpen import anisotropic_filter
    n = 32
    raw = np.tile(np.linspace(1, 0, 17), (3, 1))
    used = np.tile(np.linspace(1, 0.5, 17), (3, 1))
    d = dict(directions=np.eye(3), fsc=raw, fsc_used=used, shells=17, res_a={.143: np.full(3, 3.)})
    a = anisotropic_filter(d, n, 1, dev="cpu", resolution_a=4)
    b = anisotropic_filter(dict(d, fsc=used), n, 1, dev="cpu", resolution_a=4)
    assert torch.allclose(a, b)
    h1, h2 = halves(n)
    st = SharpenSettings(anisotropic=True, b_factor=-20)
    iso = postprocess(h1, h2, np.ones_like(h1), 1, SharpenSettings(b_factor=-20), dev="cpu")
    monkeypatch.setattr(diagnostics, "directional_fsc_3d",
                        lambda *a, **k: dict(d, status="not measured", measured_share=0.2))
    r = postprocess(h1, h2, np.ones_like(h1), 1, st, dev="cpu")
    assert r["filter_mode"] == "isotropic" and any("not measured" in w for w in r["warnings"])
    assert np.allclose(r["sharp"], iso["sharp"], atol=1e-6)
    monkeypatch.setattr(diagnostics, "directional_fsc_3d", lambda *a, **k: dict(d, status="measured"))
    assert postprocess(h1, h2, np.ones_like(h1), 1, st, dev="cpu")["filter_mode"] == "directional"


def test_local_resolution_shell_cache_is_keyed_by_the_resolved_device(monkeypatch):
    """localres cached each window's Fourier shells by str(dev): "cuda" on every GPU, so a thread on another GPU got the
    first one's tensors (device mismatch). The key is gpu.here(dev) (the device with its index), as other GPU caches."""
    from celeris import gpu, localres as lr
    seen = []
    real = lr._shells
    monkeypatch.setattr(gpu, "here", lambda dev=None: "cpu")
    monkeypatch.setattr(lr, "_shells", lambda d, key: (seen.append(key), real(d, "cpu"))[1])
    h1, h2 = halves(32)
    lr.localres(h1, h2, None, 1, 2, window_px=16, stride=8, filtered=False, dev=torch.device("cpu"))
    seen_keys = set(seen)
    monkeypatch.setattr(gpu, "here", lambda dev=None: "cuda:1")
    seen.clear()
    try:
        lr.localres(h1, h2, None, 1, 2, window_px=16, stride=8, filtered=False, dev=torch.device("cpu"))
    except Exception:                                   # noqa: BLE001 - only the key matters here
        pass
    assert seen_keys == {"cpu"} and "cuda:1" in seen


def test_ideal_mtf_without_a_detector_pixel_says_it_was_not_applied(tmp_path, monkeypatch):
    """mtf "ideal" needs the detector's own pixel (an ideal pixel MTF at the binned map pixel would over-correct): when
    the movies give none (imported particles, an unknown frame size) no MTF is applied - which was only a log line.
    It is a warning now, naming mtf_apix."""
    from celeris import mtf as mtf_mod
    from celeris.project import Project
    from celeris.sharpen import sharpen_in_job
    prj = Project(str(tmp_path / "p"))
    rj = prj.new_job("Refine3D", {}, [], "r")
    h1, h2 = halves(32)
    write_mrc(rj.out("half1_unfil.mrc"), h1, 1.5)
    write_mrc(rj.out("half2_unfil.mrc"), h2, 1.5)
    write_mrc(rj.out("mask.mrc"), np.ones_like(h1), 1.5)
    write_mrc(rj.out("map.mrc"), 0.5 * (h1 + h2), 1.5)
    prj.set_status(rj, "finished", dict(resolution_a=6.0))
    monkeypatch.setattr(mtf_mod, "auto_mtf", lambda project, job: ("", 0.0, "no movies to read the detector from"))
    r = sharpen_in_job(prj, prj.job(rj.id), mtf="ideal", local_res=False, log=lambda *a: None)
    assert any("mtf_apix" in w and "ideal" in w for w in r["warnings"]), r["warnings"]


def test_sharpen_with_a_mask_job_keeps_that_mask_and_its_path(tmp_path):
    """A Sharpen job given a MaskCreate job wrote the job number through project.rel as its summary's mask path (a
    path relative to wherever the process ran) and kept no copy of the mask it used; it writes mask.mrc now, as with
    the refinement's own mask."""
    import os
    from celeris.project import Project
    from celeris.sharpen import sharpen_maps
    prj = Project(str(tmp_path / "p"))
    rj = prj.new_job("Refine3D", {}, [], "r")
    h1, h2 = halves(32)
    for f, v in (("half1_unfil", h1), ("half2_unfil", h2), ("map", 0.5 * (h1 + h2))):
        write_mrc(rj.out(f + ".mrc"), v, 1.5)
    prj.set_status(rj, "finished", dict(resolution_a=6.0))
    mj = prj.new_job("MaskCreate", {}, [], "m")
    write_mrc(mj.out("mask.mrc"), np.ones_like(h1), 1.5)
    prj.set_status(mj, "finished", {})
    sj = prj.new_job("Sharpen", {}, [], "s")
    r = sharpen_maps(prj, prj.job(rj.id), SharpenSettings(mask=str(mj.id), local_res=False), sj, log=lambda *a: None)
    assert r["mask"] == prj.rel(sj.out("mask.mrc")) and os.path.exists(sj.out("mask.mrc"))
    assert read_mrc(sj.out("mask.mrc"))[0].shape == h1.shape


def test_local_filter_with_every_value_below_nyquist_is_the_nyquist_filter():
    """local_filter's ladder started at max(lo, Nyquist) but ended at max(hi, 1.01 lo): with every local value below
    Nyquist (a map given as local resolution) the ladder ran downwards and ladder_weight's hats (which need increasing
    levels) gave step weights. The ladder now ends above its own start: such a map is filtered as at Nyquist."""
    from celeris.localres import local_filter
    v = torch.as_tensor(halves(32)[0])
    apix = 1.5
    lres = 1.0 + 1.5 * torch.rand(v.shape, generator=torch.Generator().manual_seed(1))     # 1 - 2.5 A, all < 3 A
    below = local_filter(v, lres, apix)
    at = local_filter(v, torch.full_like(v, 2 * apix), apix)
    assert torch.allclose(below, at, atol=1e-5)
