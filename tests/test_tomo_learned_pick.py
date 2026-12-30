# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The learned tomogram picker (tomonet.py, TomoPick mode "learned") on small synthetic tomograms, CPU-capable:

- a network trained on 30 of 40 dark balls (hollow shells of the same size beside them, unlabelled) picks the balls of
  another tomogram and not the shells; the held-out threshold keeps most of them, the FDR threshold against the
  phase-randomised tomogram is above every null score that would pass;
- the null control: trained on random positions it does not find the balls;
- NMS keeps one candidate per peak at sub-voxel precision; the thresholds' arithmetic;
- the job: positives imported as RELION picks, a learned TomoPick on a reconstructed tomogram, its candidates
  thresholded again without training, its network reused by a second job;
- pytom-match-pick's statistics: the erfc cut-off, the tophat filter, the phase-randomised template.

    pytest -q tests/test_tomo_learned_pick.py
"""
import numpy as np
import pytest
import torch

from celeris import tomo_pick as tk
from celeris import tomonet as tn
from celeris.tomo_pick import Tomogram

SMALL = dict(batch=4, crop=32, widths=(8, 16, 32))


def synth(seed, shape=(40, 96, 96), n=36, d=10, n_decoy=24):
    """Dark balls of diameter d voxels (the particles), hollow shells of the same size (decoys), noise."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    z, y, x = np.ogrid[:nz, :ny, :nx]
    v = np.zeros(shape, np.float32)
    pts = []
    while len(pts) < n:
        c = np.array([rng.uniform(d / 2 + 1, nz - d / 2 - 1), rng.uniform(d, ny - d), rng.uniform(d, nx - d)])
        if all(np.linalg.norm(c - p) > 1.1 * d for p in pts):
            pts.append(c)
    for c in pts:
        r = np.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2)
        v += np.clip(d / 2 - r + 0.5, 0, 1)
    dec = []
    while len(dec) < n_decoy:
        c = np.array([rng.uniform(d / 2 + 1, nz - d / 2 - 1), rng.uniform(d, ny - d), rng.uniform(d, nx - d)])
        if all(np.linalg.norm(c - p) > 1.1 * d for p in pts + dec):
            dec.append(c)
    for c in dec:
        r = np.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2)
        v += 1.2 * np.exp(-0.5 * ((r - d / 2) / 0.8) ** 2)
    v = -v + rng.normal(0, 0.8, shape).astype(np.float32)
    return v, np.array(pts), np.array(dec)


def prepared(v):
    return tn.prepare(Tomogram(torch.as_tensor(v), (10.0,) * 3), 100.0, npx=10)


@pytest.fixture(scope="module")
def trained():
    vA, pA, _ = synth(1)
    vB, pB, dB = synth(2)
    ta, tb = prepared(vA), prepared(vB)
    assert ta.shape == vA.shape                                    # 10 voxels per diameter already: not binned
    tr, held = tn.split_held(pA[:30], 0.15, seed=0)
    net, info = tn.train([tn.TrainVolume(ta.data, tr, held)], 10.0, steps=220, seed=0, **SMALL)
    return dict(net=net, info=info, ta=ta, tb=tb, pB=pB, dB=dB, held=held)


def test_learns_the_particle_not_the_decoy(trained):
    net, tb, pB, dB = trained["net"], trained["tb"], trained["pB"], trained["dB"]
    assert trained["info"]["parameters"] < 200_000 and 0 < trained["info"]["prior"] < 0.01
    prob = tn.heatmap(net, tb.data, window=48)
    assert prob.shape == tb.data.shape and float(prob.min()) >= 0 and float(prob.max()) <= 1
    idx, sc = tn.candidates(prob, 5.0)
    top = idx[np.argsort(-sc)[:len(pB)]]
    r = tn.precision_recall(pB, top, 2.5)
    assert r["recall"] >= 0.85, r                                  # the 36 best are the balls
    on_decoy = tn.precision_recall(dB, top, 2.5)
    assert on_decoy["tp"] <= 3, on_decoy                           # ... not the shells
    # the held-out threshold (on the training tomogram's held-back balls) keeps most balls of the other one
    ca, sa = tn.candidates(tn.heatmap(net, trained["ta"].data, window=48), 5.0)
    th = tn.heldout_threshold(ca, sa, trained["held"], 2.5)
    assert th is not None and tn.FLOOR <= th < 0.9
    kept = tn.precision_recall(pB, idx[sc >= th], 2.5)
    assert kept["f1"] >= 0.7, (th, kept)
    # FDR against the phase-randomised tomogram: the threshold has at most q of the null above it
    null = tn.phase_randomise(tb.data, 3)
    assert abs(float(null.median())) < 0.1 and float(null.abs().max()) <= tn.CLIP
    fa = torch.fft.rfftn(tb.data).abs()
    fb = torch.fft.rfftn(null).abs()
    assert float(torch.corrcoef(torch.stack([fa.flatten(), fb.flatten()]))[0, 1]) > 0.5   # same spectrum (clipped)
    _, ns = tn.candidates(tn.heatmap(net, null, window=48), 5.0)
    tf, curve = tn.fdr_threshold(sc, ns, 0.1)
    assert tf is not None and (ns >= tf).sum() <= 0.1 * (sc >= tf).sum() + 1
    assert len(curve["score"]) == len(curve["q"]) > 0


def test_null_labels_do_not_find_the_particle(trained):
    vA, pA, _ = synth(1)
    rng = np.random.default_rng(5)
    shape = np.array(vA.shape)
    fake = np.c_[rng.uniform(5, shape[0] - 5, 30), rng.uniform(5, shape[1] - 5, 30), rng.uniform(5, shape[2] - 5, 30)]
    net, _ = tn.train([tn.TrainVolume(trained["ta"].data, fake)], 10.0, steps=220, seed=0, **SMALL)
    idx, sc = tn.candidates(tn.heatmap(net, trained["tb"].data, window=48), 5.0)
    top = idx[np.argsort(-sc)[:len(trained["pB"])]]
    assert tn.precision_recall(trained["pB"], top, 2.5)["recall"] < 0.4


def test_nms_subvoxel_and_thresholds():
    shape = (30, 40, 40)
    z, y, x = np.mgrid[:30, :40, :40].astype(np.float64)
    pts = np.array([[10.3, 12.6, 20.2], [20.0, 25.4, 9.7], [10.0, 15.0, 22.0]])   # the third 2.9 voxels from the first
    h = np.zeros(shape)
    for p, a in zip(pts, (0.9, 0.7, 0.5)):
        h = np.maximum(h, a * np.exp(-0.5 * ((z - p[0]) ** 2 + (y - p[1]) ** 2 + (x - p[2]) ** 2) / 1.5 ** 2))
    idx, sc = tn.candidates(torch.as_tensor(h, dtype=torch.float32), 5.0, floor=0.1)
    assert len(idx) == 2 and sc[0] > sc[1]
    assert np.abs(idx[0] - pts[0]).max() < 0.25 and np.abs(idx[1] - pts[1]).max() < 0.25
    # held-out: the score of the best candidate within reach; 95 % kept
    cand = np.r_[pts[:2], [[0.0, 0.0, 0.0]]]
    s = np.array([0.9, 0.7, 0.3])
    assert tn.match_scores(cand, s, pts, 1.0).tolist() == [0.9, 0.7, 0.0]
    held = np.repeat(pts[:2], 10, 0)
    assert abs(tn.heldout_threshold(cand, s, held, 1.0) - np.quantile([0.9] * 10 + [0.7] * 10, 0.05)) < 1e-9
    # FDR: 100 real candidates at 1..100, null at 1..30 -> above 30 nothing of the null, at 20 its share 11/81
    t, _ = tn.fdr_threshold(np.arange(1, 101), np.arange(1, 31), 0.1)
    assert t is not None and 21 <= t <= 31
    assert tn.fdr_threshold(np.arange(1, 11), np.arange(1, 101), 0.1)[0] is None
    # one-to-one matching: two picks on one truth count once
    r = tn.precision_recall(pts[:1], np.r_[pts[:1], pts[:1] + 0.5], 2.0)
    assert r["tp"] == 1 and r["precision"] == 0.5 and r["recall"] == 1.0


def test_membrane_channel_sign_and_scale():
    d = tn.membrane_distance((20, 30, 30), (10.0,) * 3, np.array([[10.0, 15.0, 15.0]]), np.array([8.0]), 4.0)
    assert abs(float(d[10, 15, 15]) - (-2.0)) < 1e-6            # the centre: 8 voxels inside = -2 diameters
    assert abs(float(d[10, 15, 23])) < 1e-6 and float(d[10, 15, 27]) == pytest.approx(1.0)
    seg = np.zeros((20, 30, 30), np.float32)
    seg[:, :, 10] = 1
    ds = tn.segmentation_distance(seg, (20, 30, 30), 4.0)
    assert float(ds[5, 5, 18]) == pytest.approx(2.0) and float(ds[5, 5, 10]) <= 0


# ------------------------------------------------------------------------------------------------------- the job
def test_learned_job_on_a_reconstructed_tomogram(tmp_path, monkeypatch):
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import project_volume
    from test_tomo_pick_extract import APIX, PSI, TILTS, ball, write_particles_star, write_relion_series
    monkeypatch.setattr(tn, "CROP", 32)
    monkeypatch.setattr(tn, "BATCH", 4)
    monkeypatch.setattr(tn, "WIDTHS", (8, 16, 32))
    monkeypatch.setattr(tn, "WINDOW", 48)
    rng = np.random.default_rng(3)
    shape = (40, 128, 128)
    vol = np.zeros(shape, np.float32)
    balls = []
    while len(balls) < 30:
        c = np.array([rng.uniform(10, 118), rng.uniform(10, 118), rng.uniform(14, 26)])
        if all(np.linalg.norm(c - b) > 11 for b in balls):
            balls.append(c)
            ball(vol, c, 4.0, 1.0)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = np.zeros((len(TILTS), 2))
    ims = -project_volume(vol, APIX, A, shifts, (160, 160))
    ims += rng.normal(0, 0.5 * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_l", ims, TILTS, shifts, 25000.0, APIX, (128, 128, 40))
    truth = np.array([[(b[0] - 64) * APIX, (b[1] - 64) * APIX, (b[2] - 20) * APIX] for b in balls])
    write_particles_star(str(tmp_path / "rel" / "pos.star"), "TS_l", truth[:20])
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1280.0)))
    reg["TomoReconstruct"].run(P, j2)
    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="star", star=str(tmp_path / "rel" / "pos.star")))
    reg["TomoPick"].run(P, jp)
    with pytest.raises(ValueError):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", positives=str(jp.id)))   # no diameter
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", positives=str(jp.id),
                                                                    diameter_a=80.0, steps=200))
    assert jp.id in [int(i) for i in P.job(j.id).inputs]
    s = reg["TomoPick"].run(P, j)
    for k in ("threshold_heldout", "threshold_fdr", "picks_at_heldout", "training", "fdr_curve"):
        assert k in s, k
    assert s["training"]["positives"] + s["training"]["held_back"] == 20 and s["threshold_rule"] == "fdr"
    allp = tk.load_picks(P, j, keep_only=False)[0]
    G = np.c_[allp["x_a"], allp["y_a"], allp["z_a"]]
    top = G[np.argsort(-allp["score"])[:len(truth)]]
    assert tn.precision_recall(truth, top, 30.0)["recall"] >= 0.7
    assert P.job(j.id).find("tomonet.pt") and P.job(j.id).find("picks_TS_l.png")
    # another threshold on the same candidates, and the network reused without training
    from celeris.tomo_io import TiltSeriesSet
    row = TiltSeriesSet.load(P, P.job(j.id)).series[0]["pick_stats"]         # the series' own record, as the summary's
    assert row == P.summary_of(P.job(j.id))["series"][0] and "null_candidates" in row
    j2b = tk.rethreshold(P, j, float(np.sort(allp["score"])[-len(truth)]))
    assert P.summary_of(j2b)["picks"] == len(truth)
    rb = P.summary_of(j2b)["series"][0]
    assert rb["picks"] == len(truth) and rb["null_candidates"] == row["null_candidates"] and rb["seconds"] == row["seconds"]
    jr = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", network=str(j.id), diameter_a=80.0,
                                                                     threshold_rule="heldout"))
    sr = reg["TomoPick"].run(P, jr)
    assert sr["training"]["network_of"] == j.id                   # (saved in float16: a few floor-level candidates differ)
    assert abs(sr["candidates"] - s["candidates"]) <= 0.05 * s["candidates"]
    # a series without a tomogram before the others (not aligned / left out): its row is skipped, the others' kept in
    # their own rows (per[ts] by series index would raise an IndexError here)
    import copy
    run_learned = tk._run_learned

    def with_unaligned_first(project, job, s_, src, dev, log):
        src2 = copy.copy(src)
        src2.series = [dict(name="TS_none", tomogram=None)] + list(src.series)
        return run_learned(project, job, s_, src2, dev, log)
    monkeypatch.setattr(tk, "_run_learned", with_unaligned_first)
    ju = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", network=str(j.id), diameter_a=80.0,
                                                                     threshold_rule="heldout"))
    su = reg["TomoPick"].run(P, ju)
    assert [r["name"] for r in su["series"]] == ["TS_l"] and su["series"][0]["picks"] == su["picks"]
    with pytest.raises(ValueError):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", network=str(jp.id), diameter_a=80.0))


# ------------------------------------------------------------------------------------------- template statistics
def test_erfc_cutoff_tophat_and_phase_random():
    from scipy.special import erfc
    t = tk.erfc_cutoff(0.05, 1e8, 1.0)
    assert 1e8 * 0.5 * erfc(t / (0.05 * np.sqrt(2))) == pytest.approx(1.0, rel=1e-6)   # one expected exceedance
    assert tk.erfc_cutoff(0.05, 1e8, 10.0) < t and tk.erfc_cutoff(0.05, 1e8, 1.0, mean=0.01) == pytest.approx(t + 0.01)
    # Gaussian noise: about fp_ratio voxels above the cut-off
    g = torch.Generator().manual_seed(0)
    noise = torch.randn((60, 100, 100), generator=g) * 0.1
    c = tk.erfc_cutoff(float(noise.std()), noise.numel(), 5.0)
    assert int((noise > c).sum()) <= 20
    # tophat: a sharp peak sticks out, a broad bump does not
    z, y, x = np.mgrid[:30, :30, :30].astype(np.float32)
    broad = np.exp(-0.5 * ((z - 15) ** 2 + (y - 15) ** 2 + (x - 15) ** 2) / 6.0 ** 2)
    sharp = broad.copy()
    sharp[15, 15, 15] += 0.5
    th_b = tk.white_tophat(torch.as_tensor(broad))
    th_s = tk.white_tophat(torch.as_tensor(sharp))
    assert float(th_b[15, 15, 15]) < 0.05 and float(th_s[15, 15, 15]) > 0.45
    tn_ = tk.white_tophat(noise)
    cut, mu, sg = tk.tophat_cutoff(tn_, torch.ones_like(tn_, dtype=torch.bool), 1.0)
    assert cut is not None and sg > 0 and int((tn_ > cut).sum()) < 200
    # the phase-randomised template keeps the amplitudes
    ref = np.zeros((16, 16, 16), np.float32)
    ref[5:11, 6:10, 4:12] = 1
    pr = tk.phase_random(ref, 1)
    a0, a1 = np.abs(np.fft.rfftn(ref)), np.abs(np.fft.rfftn(pr))
    assert np.allclose(a0, a1, atol=1e-3) and np.corrcoef(ref.ravel(), pr.ravel())[0, 1] < 0.5


def test_template_statistics_in_matching():
    """match() fills the score's mean / sigma over every rotation and voxel; the erfc cut-off sits above nearly
    every voxel of pure noise, and a planted template clears it."""
    rng = np.random.default_rng(0)
    shape = (32, 64, 64)
    v = rng.normal(0, 1, shape).astype(np.float32)
    ref = np.zeros((12, 12, 12), np.float32)
    ref[3:9, 4:8, 2:10] = 1
    ref[3:5, 4:6, 8:10] = 2
    v[10:22, 20:32, 30:42] += 3 * ref
    tomo = Tomogram(torch.as_tensor(v), (10.0,) * 3)
    st = {}
    idx, sc, ang, score = tk.template_mode(tomo, None, ref, 110.0, 60.0, "C1", (0.0, 25.0), 60.0, 50, stats=st,
                                           tophat=True)
    assert {"mean", "sigma", "voxels", "orientations", "cutoff"} <= set(st) and st["orientations"] > 10
    assert st["voxels"] <= np.prod(shape) and 0 < st["sigma"] < 0.5
    best = idx[int(np.argmax(sc))]
    assert np.abs(best - [16, 26, 36]).max() <= 1.5 and sc.max() > st["cutoff"]
    assert (sc >= st["cutoff"]).sum() <= 3
    st2 = {}
    idx2, sc2, _, _ = tk.template_mode(tomo, None, ref, 110.0, 60.0, "C1", (0.0, 25.0), 60.0, 50, stats=st2,
                                       phase_random_template=True)
    assert "phase_random_mean" in st2 and np.abs(idx2[int(np.argmax(sc2))] - [16, 26, 36]).max() <= 1.5
