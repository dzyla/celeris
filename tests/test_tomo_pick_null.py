# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Template matching's cut-off on tomograms with correlated noise, and picking in a Denoise / TomoDewedge copy of the
tomograms (TomoPick `tomogram`, `cutoff`; CPU-capable):

- null_cutoff: on smoothed noise (no particles) the erfc rule, with every voxel x rotation an independent trial,
  keeps almost nothing; the same rule with the trials counted on a phase-randomised copy keeps about the requested
  number of false picks.
- tomogram denoised: TomoPick reads the newest finished Denoise job's copy (here binned 2x), at that copy's voxel
  size, records the job, and refuses when there is none or the mode does not read a tomogram; wedge_filled reads a
  TomoDewedge job's copy the same way; cutoff auto is null there, on sirt_like reconstructions and (settings version 3)
  on raw ones searched by the cascade (an exhaustive search keeps its candidate-noise threshold); jobs made before
  keep erfc on raw tomograms.
"""
import math
import os

import mrcfile
import numpy as np
import pytest
import torch

from celeris import tomo_pick as tk
from celeris import tomojobs
from celeris.denoise import fourier_bin
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, tilt_matrices
from celeris.tomo_reconstruct import project_volume

from test_tomo_pick_extract import APIX, PSI, TILTS, ball, write_relion_series

SHAPE = (48, 96, 96)


def smooth_noise(seed: int, sigma_px: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(SHAPE, generator=g)
    k = torch.sqrt(sum(f ** 2 for f in torch.meshgrid(torch.fft.fftfreq(SHAPE[0]), torch.fft.fftfreq(SHAPE[1]),
                                                       torch.fft.rfftfreq(SHAPE[2]), indexing="ij")))
    return torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-2 * (math.pi * sigma_px * k) ** 2), s=SHAPE)


def search(vol: torch.Tensor, ref: np.ndarray, stats: dict):
    return tk.template_mode(tk.Tomogram(vol, (APIX,) * 3), None, ref, 60.0, 45.0, "C1", (240.0, 25.0), 20.0, 20000,
                            stats=stats, search="exhaustive")[1]


def test_null_cutoff_counts_requested_false_picks():
    ref = np.zeros((10, 10, 10), np.float32)
    for (dx, dy, dz, r) in ((0, 0, 0, 2.0), (2.5, 0, 0, 1.4), (0, 2.0, 0, 1.0)):
        ball(ref, (5 + dx, 5 + dy, 5 + dz), r, 1.0)
    fp = 4.0
    n_erfc, n_null = [], []
    for seed in range(4):                            # (about 2 s each on a CPU)
        v = smooth_noise(seed)
        st, nst = {}, {}
        sc = search(v, ref, st)
        nsc = search(tk.phase_random(v, seed=100 + seed), ref, nst)
        n = float(st["voxels"]) * st["orientations"]
        erfc = tk.erfc_cutoff(st["sigma"], n, fp, st["mean"])
        cut, info = tk.null_cutoff(nsc, nst["mean"], nst["sigma"], st["mean"], st["sigma"], fp, n)
        assert info["n_eff"] < n / 100 and cut < erfc            # far fewer independent trials than voxels x rotations
        n_erfc.append(int((sc >= erfc).sum()))
        n_null.append(int((sc >= cut).sum()))
    # the erfc rule is far too strict on correlated noise; the null cut-off keeps about fp false picks per tomogram
    # (measured: 3, 7, 5, 5; the erfc rule 0, 0, 0, 0)
    assert np.mean(n_erfc) < 0.5, n_erfc
    assert 2 <= np.mean(n_null) <= 8, n_null


def test_null_cutoff_rules():
    z = np.linspace(8, 3, 200)                                    # null peaks in sd of the null search
    cut, info = tk.null_cutoff(z, 0.0, 1.0, 0.1, 2.0, 1.0)
    k = tk.NULL_PEAKS                                             # exponential tail above the K-th peak (its MLE rate)
    b = (k - 1) / np.sum(z[:k - 1] - z[k - 1])
    assert info["rate"] == pytest.approx(b, rel=1e-3) and info["z0"] == pytest.approx(z[k - 1], abs=1e-3)
    assert info["z"] == pytest.approx(z[k - 1] + math.log(k) / b, abs=1e-3)
    assert cut == pytest.approx(0.1 + 2.0 * info["z"], abs=1e-3)  # in the real search's own mean and sd
    # a Gaussian tail: about the erfc rule with the trials the peaks imply
    g = np.random.default_rng(0).normal(size=2_000_000)
    zg = np.sort(g)[::-1][:200]
    _, gi = tk.null_cutoff(zg, 0.0, 1.0, 0.0, 1.0, 1.0)
    assert abs(gi["z"] - 5.03) < 0.25 and 5e5 < gi["n_eff"] < 8e6     # (2e6 draws: Q^-1(1 / 2e6) = 5.03)
    # fewer peaks above the floor than NULL_PEAKS: every one above it counts (none: half a peak)
    _, few = tk.null_cutoff([6.0, 5.5], 0.0, 1.0, 0.0, 1.0, 1.0, floor_z=5.25)
    assert few["z0"] == 5.25 and few["n_eff"] == pytest.approx(2 / (0.5 * math.erfc(5.25 / math.sqrt(2))), rel=1e-3)
    _, none = tk.null_cutoff([], 0.0, 1.0, 0.0, 1.0, 1.0, floor_z=5.25)
    assert none["n_eff"] == pytest.approx(0.5 / (0.5 * math.erfc(5.25 / math.sqrt(2))), rel=1e-3)
    # never more trials than were searched: then the erfc cut-off
    c, capped = tk.null_cutoff(z, 0.0, 1.0, 0.0, 1.0, 1.0, n_trials=1e4)
    assert capped["n_eff"] == 1e4 and c == pytest.approx(tk.erfc_cutoff(1.0, 1e4, 1.0, 0.0))


def _project(tmp_path, raw_balls):
    vol = np.zeros((40, 128, 128), np.float32)
    for c in raw_balls:
        ball(vol, c, 2.5, 1.0)
    rng = np.random.default_rng(3)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = rng.normal(0, 20, (len(TILTS), 2))
    ims = -project_volume(vol, APIX, A, shifts, (160, 160))
    ims += rng.normal(0, 0.3 * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_p", ims, TILTS, shifts, 25000.0, APIX, (128, 128, 40))
    P = Project(str(tmp_path / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1280.0), weighting="ramp"))
    tomojobs.tomo_registry()["TomoReconstruct"].run(P, j2)       # (ramp: the raw-tomogram rules; sirt_like below)
    return P, j2


def _fake_denoise(P, tomo_job, vol_raw_grid):
    """A finished Denoise job of tomo_job whose copy of TS_p is vol_raw_grid binned 2x (20 Å voxels)."""
    dj = P.new_job("Denoise", dict(tomograms=tomo_job.id), [tomo_job], "n2n")
    v, a = fourier_bin(torch.as_tensor(vol_raw_grid), APIX, 2 * APIX)
    os.makedirs(os.path.join(dj.data_path, "Tomograms"), exist_ok=True)
    with mrcfile.new(os.path.join(dj.data_path, "Tomograms", "TS_p.mrc"), overwrite=True) as m:
        m.set_data(v.numpy().astype(np.float32))
        m.voxel_size = a
    P.set_status(dj, "finished", dict(denoised=1))
    return dj


def test_pick_in_denoised_copy(tmp_path):
    raw_balls = [(30, 30, 20), (98, 30, 20)]
    P, j2 = _project(tmp_path, raw_balls)
    # no Denoise job yet: refused; and a mode that reads no tomogram refuses the setting
    with pytest.raises(ValueError, match="no Denoise job"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=80.0, ctf=False,
                                                                    tomogram="denoised"))
    # the copy holds other, larger balls (dark, as the tomogram's particles): only reading it finds them
    copy_balls = [(40, 90, 18), (90, 95, 22), (64, 60, 20)]
    cv = np.zeros((40, 128, 128), np.float32)
    for c in copy_balls:
        ball(cv, c, 4.0, -1.0)
    dj = _fake_denoise(P, j2, cv)
    with pytest.raises(ValueError, match="template, blob, spheres and filament picking only"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", diameter_a=80.0, positives="1",
                                                                    tomogram="denoised"))
    j3 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=80.0, ctf=False,
                                                                     tomogram="denoised", threshold=0.3))
    assert P.job(j3.id).params["tomogram_job"] == dj.id and dj.id in [int(k) for k in P.job(j3.id).inputs]
    s3 = tomojobs.tomo_registry()["TomoPick"].run(P, j3)
    assert s3["tomogram"] == "denoised" and s3["tomogram_job"] == dj.name
    t = tk.load_tomogram(P, TiltSeriesSet.load(P, j2.id), 0, copy=dj)
    assert t.shape == (20, 64, 64) and t.apix == pytest.approx((20.0, 20.0, 20.0))
    # wedge_filled: the newest finished TomoDewedge job's copy, the same way (here on the reconstruction's own grid)
    wj = P.new_job("TomoDewedge", dict(tomograms=j2.id), [j2], "dw")
    os.makedirs(os.path.join(wj.data_path, "Tomograms"), exist_ok=True)
    with mrcfile.new(os.path.join(wj.data_path, "Tomograms", "TS_p.mrc"), overwrite=True) as m:
        m.set_data(cv)
        m.voxel_size = APIX
    P.set_status(wj, "finished", dict(dewedged=1))
    j5 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=80.0, ctf=False,
                                                                     tomogram="wedge_filled", threshold=0.3))
    assert P.job(j5.id).params["tomogram_job"] == wj.id and P.job(j5.id).name.endswith("_dw")
    tw = tk.load_tomogram(P, TiltSeriesSet.load(P, j2.id), 0, copy=wj)
    assert tw.shape == (40, 128, 128) and tw.apix == pytest.approx((APIX,) * 3)
    allp = tk.load_picks(P, j3, keep_only=False)[0]
    top = np.argsort(-allp["score"])[:len(copy_balls)]
    got = np.c_[allp["x_a"], allp["y_a"], allp["z_a"]][top]
    want = np.array([[(c[0] - 64) * APIX, (c[1] - 64) * APIX, (c[2] - 20) * APIX] for c in copy_balls])
    assert (np.linalg.norm(want[:, None] - got[None], axis=-1).min(1) < 25).all(), got
    # template matching there: cutoff auto is the null cut-off (a second search on a phase-randomised copy)
    ref = str(tmp_path / "ref.mrc")
    rv = np.zeros((12, 12, 12), np.float32)
    ball(rv, (6, 6, 6), 4.0, 1.0)
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(rv)
        m.voxel_size = APIX
    j4 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="template", reference=ref, diameter_a=100.0,
                                                                     angle_step_deg=40.0, ctf=False, lowpass_a=40.0,
                                                                     tomogram="denoised"))
    s4 = tomojobs.tomo_registry()["TomoPick"].run(P, j4)
    st = s4["series"][0]["score_stats"]
    assert s4["cutoff"] == "null" and st["cutoff_rule"] == "null" and st["null"]["n_eff"] <= st["null"]["n_trials"]
    assert s4["series"][0]["threshold"] == pytest.approx(st["cutoff"], abs=1e-3)
    # the rule: auto -> null on denoised and sirt_like, auto on raw ramp (null_wanted: per series), given -> given
    S = tk.TomoPickSettings
    assert tk.cutoff_rule(P, S(), j2.id) == "auto"
    assert tk.cutoff_rule(P, S(tomogram="denoised"), j2.id) == "null"
    assert tk.cutoff_rule(P, S(cutoff="erfc", tomogram="denoised"), j2.id) == "erfc"
    P.update_params(P.job(j2.id), weighting="sirt_like")
    assert tk.cutoff_rule(P, S(), j2.id) == "null"
    st = dict(sigma=1.0, mean=0.0)
    assert tk.null_wanted("auto", S(), dict(st, search="cascade"))
    assert not tk.null_wanted("auto", S(), dict(st, search="exhaustive"))       # (the cascade fell back, or asked)
    assert tk.null_wanted("auto", S(tm_statistics=True), dict(st, search="exhaustive"))
    assert tk.null_wanted("null", S(), dict(st, search="exhaustive"))
    assert not tk.null_wanted("auto", S(threshold=0.3), dict(st, search="cascade"))
    assert not tk.null_wanted("erfc", S(), dict(st, search="cascade"))


def test_raw_cutoff_new_null_old_erfc(tmp_path):
    """A new TomoPick on raw tomograms takes the null cut-off where the cut-off would be the erfc one (the cascade,
    settings version 3) and keeps the exhaustive search's candidate-noise threshold; one made before keeps erfc when
    it is run again, rerun or re-thresholded (TomoPickSettings.migrate)."""
    from celeris.jobspec import params_of, settings_of
    from celeris.scheduler import queue_rerun
    P, j2 = _project(tmp_path, [(30, 30, 20), (98, 30, 20), (64, 90, 20)])
    ref = str(tmp_path / "ref.mrc")
    rv = np.zeros((12, 12, 12), np.float32)
    ball(rv, (6, 6, 6), 4.0, 1.0)
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(rv)
        m.voxel_size = APIX
    tm = dict(mode="template", reference=ref, diameter_a=100.0, angle_step_deg=40.0, ctf=False, lowpass_a=40.0)
    reg = tomojobs.tomo_registry()["TomoPick"]
    S = tk.TomoPickSettings
    new = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), tm)            # the cascade (default search)
    assert P.job(new.id).params["settings_version"] == tk.TomoPickSettings.VERSION
    assert P.job(new.id).params["cutoff"] == "auto"
    assert tk.cutoff_rule(P, settings_of(P.job(new.id), S), j2.id) == "auto"
    s_new = reg.run(P, new)
    assert s_new["cutoff"] == "null" and s_new["series"][0]["score_stats"]["cutoff_rule"] == "null"
    ex = dict(tm, search="exhaustive")              # an exhaustive search keeps its candidate-noise threshold
    s_ex = reg.run(P, tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), ex))
    assert s_ex["cutoff"] == "erfc" and "null" not in s_ex["series"][0]["score_stats"]
    # jobs made before: no `cutoff` (earlier versions) or auto on a raw tomogram -> erfc; auto on a copy -> null
    old = {k: v for k, v in params_of(S(**tm)).items() if k != "cutoff"}
    old.update(settings_version=2, tomograms=j2.id)
    olds = [P.new_job("TomoPick", old, [j2], "old_none"),
            P.new_job("TomoPick", dict(old, cutoff="auto"), [j2], "old_auto")]
    for oj in olds:
        assert settings_of(P.job(oj.id), S).cutoff == "erfc"
    assert settings_of(P.job(P.new_job("TomoPick", dict(old, cutoff="auto", tomogram="denoised"), [j2], "old_dn").id),
                       S).cutoff == "null"
    assert settings_of(P.job(P.new_job("TomoPick", dict(old, cutoff="null"), [j2], "old_null").id), S).cutoff == "null"
    s_old = reg.run(P, olds[1])
    assert s_old["cutoff"] == "erfc" and "null" not in s_old["series"][0]["score_stats"]
    # rerun (made again from its settings) keeps erfc
    re = queue_rerun(P, olds[1].id, queue=False)
    assert P.job(re.id).params["cutoff"] == "erfc"
    assert P.job(re.id).params["settings_version"] == tk.TomoPickSettings.VERSION
    # re-threshold (its parameters copied) too: an old exhaustive job (the cascade finds no site in this tomogram)
    oe = P.new_job("TomoPick", dict(old, cutoff="auto", search="exhaustive"), [j2], "old_ex")
    reg.run(P, oe)
    th = tk.rethreshold(P, oe.id, 0.5)
    assert settings_of(P.job(th.id), S).cutoff == "erfc"
    # a preset of version 2 that never named the cut-off gets today's default (auto), not the old jobs' erfc
    from celeris import jobpresets
    chk = jobpresets.check(dict(type="TomoPick", name="t", values=dict(mode="template", angle_step_deg=15.0),
                                version=2))
    assert "cutoff" not in chk["values"] and not chk["problems"]


def test_template_pick_records_its_search_diameter(tmp_path):
    """A template TomoPick with diameter_a 0 searches with 0.9 x the reference's box at the tomogram's voxel size and
    records it (per series score_stats diameter_a, the job's summary template_diameter_a). TomoExtract's crop check
    does not read it (it warns only from an explicit diameter_a: a job-wide value would cover series not extracted)."""
    P, j2 = _project(tmp_path, [(30, 30, 20), (98, 30, 20)])
    ref = str(tmp_path / "ref.mrc")
    rv = np.zeros((12, 12, 12), np.float32)
    ball(rv, (6, 6, 6), 4.0, 1.0)
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(rv)
        m.voxel_size = APIX
    tm = dict(mode="template", reference=ref, diameter_a=0.0, angle_step_deg=40.0, ctf=False, lowpass_a=40.0)
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), tm)
    summ = tomojobs.tomo_registry()["TomoPick"].run(P, j)
    d = summ["template_diameter_a"]
    assert d == pytest.approx(summ["series"][0]["score_stats"]["diameter_a"], abs=0.01) and d > 0


def test_fdr_cutoff_follows_the_particle_count():
    """The null search's cut-off by false-discovery rate (fdr_cutoff): the expected false picks at a cut-off are
    counted on the null peaks (exponential tail above the NULL_PEAKS-th), and the cut-off is the lowest one at which
    they are at most q of the candidates above it. A tomogram with many particles then keeps the particles between
    the last false peak and that point, which the count rule (about one expected false pick) cuts; a tomogram
    without particles keeps nothing more."""
    rng = np.random.default_rng(3)
    sigma = 0.06
    null = np.sort(5.25 + rng.exponential(1 / 7.0, 1300))[::-1] * sigma        # null peaks, z = score / sigma
    noise = (5.25 + rng.exponential(1 / 7.0, 1300)) * sigma                    # the real search's own false peaks
    particles = rng.normal(6.25, 0.5, 800) * sigma                             # 800 particles, many below the top null
    cut, info = tk.null_cutoff(null, 0.0, sigma, 0.0, sigma, 1.0, 1e12, 5.25)
    assert info["rate"] and info["z0"] is not None
    e = tk.null_false_count(np.array([info["z0"], info["z"], 5.25]), null / sigma, info["z0"], info["rate"])
    assert abs(e[0] - tk.NULL_PEAKS) < 1e-6 and abs(e[1] - 1.0) < 0.05 and e[2] == 1300
    real = np.concatenate([noise, particles])
    f05 = tk.fdr_cutoff(real, null, 0.0, sigma, 0.0, sigma, 0.05, info, 5.25)
    f20 = tk.fdr_cutoff(real, null, 0.0, sigma, 0.0, sigma, 0.2, info, 5.25)
    assert f20 < f05 < cut and f20 >= 5.25 * sigma
    kept = lambda t: (int((particles >= t).sum()), int((noise >= t).sum()))
    p_count, n_count = kept(cut)
    p_fdr, n_fdr = kept(f05)
    assert p_fdr > 1.3 * p_count                                 # more of the particles ...
    assert n_fdr / (p_fdr + n_fdr) < 0.1                         # ... at about the requested rate of false picks
    assert n_count <= 6
    # no particles: no candidate set holds few enough expected false picks (none), or it is not below the count rule
    f0 = tk.fdr_cutoff(noise, null, 0.0, sigma, 0.0, sigma, 0.05, info, 5.25)
    assert f0 is None or f0 >= cut - 0.25 * sigma
    assert tk.fdr_cutoff(np.zeros(0), null, 0.0, sigma, 0.0, sigma, 0.05, info, 5.25) is None


def test_null_rule_setting_and_old_jobs():
    """Jobs made before settings version 7 keep the count rule whatever the default becomes."""
    from celeris.jobspec import settings_of

    class J:
        def __init__(self, params):
            self.params = params
    old = settings_of(J(dict(mode="template", settings_version=6)), tk.TomoPickSettings)
    assert old.null_rule == "count"
    new = settings_of(J(dict(mode="template", null_rule="fdr", settings_version=7)), tk.TomoPickSettings)
    assert new.null_rule == "fdr" and 0 < new.null_fdr_q < 1
