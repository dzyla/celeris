# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Denoise (denoise.py, CPU, ~1 min): Noise2Noise on synthetic images - a known image plus independent noise in the
even and the odd half - comes closer to the truth than the raw half, in 2D and in 3D, and the held-out estimate of that
error (from the other half only) agrees with the error against the truth; tiling puts every tile back where it was;
Fourier binning keeps the mean; the job runs end to end on a small project (MotionCtf micrographs with kept even / odd
sums), beside a running MotionCtf it waits for its training micrographs and denoises what comes, a second job with
its network trains nothing, a stopped one resumes, and no particle job takes a Denoise job as its input.

    CELERIS_DEVICE=cpu pytest -q tests/test_denoise.py
"""
import json
import math
import os
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import denoise as dn
from celeris import denoise_api
from celeris import pipeline as pl
from celeris import scheduler
from celeris.project import Project

DEV = torch.device("cpu")


def _truth(shape, rng, n_blobs=40, amp=1.5):
    """Smooth structure: Gaussian blobs of several sizes on a slow background."""
    grids = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    s = np.zeros(shape, np.float32)
    for _ in range(n_blobs):
        c = [rng.uniform(0, n) for n in shape]
        r = rng.uniform(1.5, 5.0)
        s += amp * rng.choice([-1, 1]) * np.exp(-sum((g - ci) ** 2 for g, ci in zip(grids, c)) / (2 * r * r))
    return s


def _pairs(shape, n, seed=0, sigma=1.0, n_blobs=40):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = _truth(shape, rng, n_blobs)
        e = s + rng.normal(0, sigma, shape).astype(np.float32)
        o = s + rng.normal(0, sigma, shape).astype(np.float32)
        out.append((torch.from_numpy(s), torch.from_numpy(e), torch.from_numpy(o)))
    return out


def _fit(dim, shape, n_train, width, steps, patch, batch, n_blobs=40):
    data = _pairs(shape, n_train + 1, seed=dim, n_blobs=n_blobs)
    pairs, scale = [], []
    for s, e, o in data:
        en, on, st = dn.normalise_pair(e, o)
        pairs.append((en, on))
        scale.append(st["sigma_half"])
    torch.manual_seed(0)
    net = dn.UNet(dim, width, 2)
    hist = dn.train(net, pairs[:-1], pairs[-1:], DEV, patch, batch, 0, steps=steps, seed=0, log=lambda *a: None)
    return net, data, pairs, scale, hist


def test_unet_starts_as_identity_and_tiles_go_back_in_place():
    """A new network returns its input (zero head: residual), so tiling with any tile / overlap must give the input
    back exactly - the tiles are cut, cropped and placed right, edges included."""
    net = dn.UNet(2, 4, 2)
    x = torch.randn(150, 203)
    for tile, ov in ((32, 4), (48, 8), (256, 4)):
        y = dn.apply_net(net, x, DEV, tile=tile, overlap=ov)
        assert torch.equal(y, x)
    net3 = dn.UNet(3, 2, 2)
    v = torch.randn(30, 41, 37)
    assert torch.equal(dn.apply_net(net3, v, DEV, tile=16, overlap=4), v)


def test_fourier_bin_keeps_the_mean_and_band():
    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.normal(3.0, 1.0, (200, 300)).astype(np.float32))
    y, a = dn.fourier_bin(x, 1.0, 2.0)
    assert y.shape == (100, 150) and abs(a - 2.0) < 1e-6
    assert abs(float(y.mean()) - float(x.mean())) < 1e-4
    same, a1 = dn.fourier_bin(x, 1.0, 0.5)              # never finer than it is
    assert same.shape == x.shape and a1 == 1.0
    v, av = dn.fourier_bin(torch.ones(20, 30, 40), 1.0, 2.0)
    assert v.shape == (10, 16, 20) and torch.allclose(v, torch.ones_like(v), atol=1e-5)


def test_noise_units_of_a_half_and_of_the_full_sum():
    """In half-noise units the full sum (e + o) / 2 has the half's signal and 1 / sqrt(2) of its noise."""
    (s, e, o), = _pairs((256, 256), 1, seed=3, sigma=2.0)
    _, _, st = dn.normalise_pair(e, o)
    assert abs(st["sigma_half"] - 2.0) < 0.15
    fn, st2 = dn.normalise_full(e + o)
    assert abs(st2["sigma_half"] - 2.0) < 0.15
    resid = fn - (s - s.mean()) / st2["sigma_half"]
    assert abs(float(resid.std()) - 1 / np.sqrt(2)) < 0.06


def test_n2n_2d_denoises_closer_to_the_truth_than_raw_and_held_out_estimate_agrees():
    net, data, pairs, scale, hist = _fit(2, (192, 192), 4, 8, 600, 64, 8)
    s, e, o = data[-1]
    en, on = pairs[-1]
    sig = scale[-1]
    truth = (s - s.mean()) / sig
    de = dn.apply_net(net, en, DEV)
    raw_err = float(((en - truth) ** 2).mean())
    den_err = float(((de - truth) ** 2).mean())
    assert den_err < 0.4 * raw_err, (den_err, raw_err)
    held = dn.heldout_scores(net, pairs[-1:], DEV, apix=3.0)
    # the estimate from the other half only vs the true ratio (both directions in the estimate: compare loosely)
    true_ratio = den_err / raw_err
    assert held["error_ratio"] < 0.5 and abs(held["error_ratio"] - true_ratio) < 0.12, (held["error_ratio"], true_ratio)
    assert held["frc_low"]["denoised"] > held["frc_low"]["raw"]     # (a per-shell linear filter would leave it as it is)
    full, _ = dn.normalise_full(e + o)
    df = dn.apply_net(net, full, DEV)
    assert float(((df - truth) ** 2).mean()) < 0.5 * float(((full - truth) ** 2).mean())
    assert hist["val"][-1] < hist["val_raw"]            # held-out N2N loss below the raw halves' difference


def test_n2n_3d_denoises_closer_to_the_truth():
    net, data, pairs, scale, _ = _fit(3, (40, 48, 48), 2, 8, 600, 24, 4, n_blobs=150)
    s, e, o = data[-1]
    en, _ = pairs[-1]
    truth = (s - s.mean()) / scale[-1]
    de = dn.apply_net(net, en, DEV)
    assert float(((de - truth) ** 2).mean()) < 0.6 * float(((en - truth) ** 2).mean())


# ------------------------------------------------------------------------------------- the job on a small project
APIX, SIZE = 4.0, 192


def _write_mics(p, mc, ids, rng):
    """MotionCtf's outputs for these movies: the micrograph (e + o), its kept even / odd sums, the catalog row."""
    for m in ids:
        s = _truth((SIZE, SIZE), rng, n_blobs=60)
        e = s + rng.normal(0, 1, s.shape).astype(np.float32)
        o = s + rng.normal(0, 1, s.shape).astype(np.float32)
        mv = p.movie(m)
        path = p.job(mc.id).per_movie("Micrographs", mv, ".mrc")
        p.write_mrc(path, e + o, APIX)
        p.write_mrc(pl.halves_path(p.job(mc.id), mv), np.stack([e, o]), APIX)
        p.add_micrograph(p.job(mc.id), m, path, APIX, e.shape,
                         SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0, fit_res_a=5.0))


def _project(tmp_path, n_movies=4, n_mics=None, finished=True):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=APIX, dose_total=40, figures="none"))
    ids = [int(i) for i in p.movies()["id"]]
    _write_mics(p, mc, ids[:n_mics], rng)
    if finished:
        p.set_status(p.job(mc.id), "finished", {})
    return p, mc


SMALL = dict(apix_a=APIX, train_items=3, held_out=1, steps=60, patch_px=64, batch=4, width=8, levels=2)


def test_denoise_job_end_to_end_and_reuse(tmp_path, monkeypatch):
    from celeris import jobs
    p, mc = _project(tmp_path)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), SMALL)
    out = dn.run_denoise(p, j)
    j = p.job(j.id)
    assert j.status == "finished" and out["denoised"] == 4 and out["dim"] == 2
    assert out["heldout"]["error_ratio"] < 1.0 and out["training"]["items"] == 2
    assert os.path.exists(os.path.join(j.path, dn.NET_FILE))
    for m in p.movies()["id"]:
        mv = p.movie(int(m))
        assert os.path.exists(j.per_movie("Denoised", mv, ".mrc"))
        assert os.path.exists(os.path.join(j.data_path, "Preview", mv["stem"] + ".png"))
    assert dn.denoised_preview(p, j, p.movie(int(p.movies()["id"][0]))["stem"])[:4] == b"\x89PNG"
    assert dn.latest_for(p, mc).id == j.id
    from celeris.micview import family                 # the micrograph panel's raw / denoised switch
    assert family(p, mc)["denoise"].id == j.id and family(p, j)["denoise"].id == j.id and family(p, j)["mc"].id == mc.id
    assert os.path.exists(j.find("denoise_heldout.png"))
    # a second job with its network: nothing trained, everything denoised with it
    monkeypatch.setattr(dn, "train", lambda *a, **k: (_ for _ in ()).throw(AssertionError("trained")))
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=j.id))
    out2 = dn.run_denoise(p, j2)
    assert out2["denoised"] == 4 and out2["model"].startswith("from ")
    # "new": nothing the first job has not denoised
    j3 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=j.id, apply="new"))
    assert dn.run_denoise(p, j3)["denoised"] == 0
    # resumed: its denoised micrographs and its network kept, nothing trained or made again
    p.set_status(p.job(j.id), "cancelled", {})
    mt = os.path.getmtime(j.per_movie("Denoised", p.movie(int(p.movies()["id"][0])), ".mrc"))
    out4 = dn.run_denoise(p, p.job(j.id))
    assert out4["denoised"] == 4 and out4["heldout"]["error_ratio"] == out["heldout"]["error_ratio"]
    assert os.path.getmtime(j.per_movie("Denoised", p.movie(int(p.movies()["id"][0])), ".mrc")) == mt


def test_denoise_beside_a_running_motionctf(tmp_path, monkeypatch):
    """follow (scheduler.FOLLOWS): beside its running MotionCtf the queue starts the job only once its training
    micrographs exist (denoise.follow_min); started earlier (a job of an older dashboard), it waits for them, denoises
    what comes after, and ends when the MotionCtf ends."""
    from celeris import jobs
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.05)
    p, mc = _project(tmp_path, 5, n_mics=2, finished=False)
    ids = [int(i) for i in p.movies()["id"]]
    p.set_status(p.job(mc.id), "running", {})
    p.update_params(p.job(mc.id), run_pid=os.getpid() + 100000, run_host=socket.gethostname())
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, train_items=3))
    p.update_params(p.job(j.id), follow=True)
    p.set_status(p.job(j.id), "queued", {})
    assert scheduler.beside(p, p.job(j.id)) is None                       # (2 of its 3 training micrographs)
    p.set_status(p.job(j.id), "running", {})
    import celeris.project as P
    orig = P.Project.is_running
    P.Project.is_running = lambda self, job: True if job.id == mc.id else orig(self, job)
    out = {}
    try:
        th = threading.Thread(target=lambda: out.update(dn.run_denoise(p, p.job(j.id), log=lambda *a: None)), daemon=True)
        th.start()
        time.sleep(0.5)
        assert th.is_alive() and not dn.source_of(p, p.job(j.id)).done()    # waiting for 3 to train on
        rng = np.random.default_rng(5)
        _write_mics(p, mc, ids[2:4], rng)
        t0 = time.time()
        while len(dn.source_of(p, p.job(j.id)).done()) < 4 and time.time() - t0 < 120:
            time.sleep(0.1)
        assert len(dn.source_of(p, p.job(j.id)).done()) == 4 and th.is_alive()
        _write_mics(p, mc, ids[4:], rng)
        p.set_status(p.job(mc.id), "finished", {})
        th.join(60)
    finally:
        P.Project.is_running = orig
    assert not th.is_alive() and p.job(j.id).status == "finished" and out["denoised"] == 5


def test_training_skips_non_finite_steps_and_keeps_the_best_weights(monkeypatch):
    """A forward pass that overflows (NaN loss) is skipped; a run of them puts the best weights back; the network
    kept is finite and the held-out score is too."""
    pairs = [(e, o) for _, e, o in _pairs((96, 96), 3, seed=1)]
    net = dn.UNet(2, 8, 2)
    real = net.forward
    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        y = real(x)
        if 40 <= calls["n"] < 40 + dn.STALL_STEPS + 5 and net.training:
            return y * float("nan")
        return y
    monkeypatch.setattr(net, "forward", flaky)
    dev = torch.device("cpu")
    hist = dn.train(net, pairs[:2], pairs[2:], dev, patch=48, batch=4, time_s=0, steps=150, seed=0, log=lambda *a: None)
    assert hist["finite"] and hist["skipped"] >= dn.STALL_STEPS and hist["restored"] >= 1
    assert hist["best_step"] is not None and all(v is None or np.isfinite(v) for v in hist["val"])
    held = dn.heldout_scores(net, pairs[2:], dev, APIX)
    assert held["gain_db"] is not None and np.isfinite(held["error_ratio"])


def test_held_out_strips_when_no_item_is_held_out(tmp_path):
    """held_out 0: a strip of each training item is held out, so there is a score (and a best checkpoint)."""
    from celeris import jobs
    e = torch.zeros(4, 200, 64)
    trn, val = dn.held_out_strips([(e, e)], 32)
    assert trn[0][0].shape == (4, 168, 64) and val[0][0].shape == (4, 32, 64)
    p, mc = _project(tmp_path, 3)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, held_out=0, train_items=1))
    out = dn.run_denoise(p, j)
    assert out["training"]["held_out"] == 1 and out["heldout"].get("internal")
    assert out["heldout"]["gain_db"] is not None and out["training"]["best_step"] is not None


def test_a_non_finite_output_fails_the_job_and_nothing_learned_warns(tmp_path, monkeypatch):
    from celeris import jobs
    p, mc = _project(tmp_path, 3)
    # learned nothing: the network stays the identity (no training step changes it) - trained twice, then warned
    # (a one-input network: a two-input one starts as its Wiener estimate, which already denoises)
    monkeypatch.setattr(dn, "LR", 0.0)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, wiener_input=False))
    out = dn.run_denoise(p, j)
    assert p.job(j.id).status == "finished" and len(out["training"]["attempts"]) == 2
    assert any("learned nothing" in w for w in out["warnings"]) and out["heldout"]["cc_input"] > 0.999
    monkeypatch.setattr(dn, "LR", 1e-3)
    # an output that is not finite is never written: the job fails
    monkeypatch.setattr(dn, "apply_net", lambda net, x, dev, *a, **k: torch.full(x.shape, float("nan")))
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=j.id))
    with pytest.raises(dn.NonFiniteOutput):
        dn.run_denoise(p, j2)
    mv = p.movie(int(p.movies()["id"][0]))
    assert not os.path.exists(p.job(j2.id).per_movie("Denoised", mv, ".mrc"))


def test_denoise_on_a_refit_and_a_movie_it_cannot_read(tmp_path):
    """Denoise on a CTF refit (which keeps no even / odd sums) takes the sums of the job that corrected the motion
    (ctfrefit.motion_source); a training micrograph whose sums are neither stored nor made again from its movie (here
    the movie file is no readable movie) is left out, logged and counted in the summary and its warnings - not skipped
    in silence."""
    from celeris import jobs
    p, mc = _project(tmp_path, 4)
    ids = [int(i) for i in p.movies()["id"]]
    os.remove(pl.halves_path(p.job(mc.id), p.movie(ids[1])))
    rj = jobs.new_job(p, "RefitCtf", {"micrographs": mc.id}, {})
    for m in ids:                                    # the refit's catalog rows name the source's files
        r = p.micrograph(p.job(mc.id), m)
        p.add_micrograph(p.job(rj.id), m, p.abs(r["path"]), APIX, (int(r["ny"]), int(r["nx"])),
                         SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0, fit_res_a=5.0))
    p.set_status(p.job(rj.id), "finished", {})
    lines = []
    j = jobs.new_job(p, "Denoise", dict(micrographs=rj.id), SMALL)
    out = dn.run_denoise(p, j, log=lines.append)
    stem = p.movie(ids[1])["stem"]
    assert p.job(j.id).status == "finished" and out["denoised"] == 4
    assert out["training"]["items"] == 1 and out["heldout"]["names"] == [p.movie(ids[2])["stem"]]
    assert out["halves_not_made"] == 1, out
    assert any("even / odd" in w and stem in w for w in out["warnings"]), out["warnings"]
    assert any(stem in ln and "even / odd" in ln for ln in lines)


def test_no_particle_job_takes_a_denoise_job(tmp_path):
    """Denoised images are for viewing and picking by eye only: Pick, DeepPick, Extract, ManualPick and the 3D jobs
    refuse a Denoise job as their input."""
    from celeris import jobs
    p, mc = _project(tmp_path, 2)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), SMALL)
    p.set_status(j, "finished", {})
    for typ, ins in (("Pick", dict(micrographs=j.id)), ("DeepPick", dict(micrographs=j.id)),
                     ("Extract", dict(picks=j.id)), ("Class2D", dict(particles=j.id)),
                     ("Reconstruct", dict(particles=j.id))):
        with pytest.raises(ValueError):
            jobs.new_job(p, typ, ins, dict(diameter_a=100.0) if "Pick" in typ else {})
    from celeris.jobinputs import HOLDS, holds
    from celeris.jobs import registry
    assert not holds(p, j, registry())
    with pytest.raises(ValueError):                      # one input only, and of the right kind
        jobs.new_job(p, "Denoise", dict(micrographs=mc.id, tomograms=mc.id), {})
    assert "Denoise" in scheduler.FOLLOWS and "Denoise" in scheduler.RESUMABLE


def test_motionctf_keeps_the_first_halves():
    """keep_halves: the first n micrographs of a job keep their even / odd sums (a count per job and process)."""
    job = SimpleNamespace(id=987654, data_path="/nonexistent/denoise_test")
    pl._halves_n.pop(job.id, None)
    got = [pl._keep_halves(job, 3) for _ in range(5)]
    assert got == [True, True, True, False, False]
    assert pl._keep_halves(job, -1) and not pl._keep_halves(job, 0)


def test_motionctf_jobs_made_before_keep_halves_keep_none(tmp_path):
    """keep_halves is versioned: a MotionCtf job made before the setting (no keep_halves in its params) writes no even /
    odd sums when it is resumed or runs live; a new one stores the default."""
    assert pl.keep_halves_of({}) == 0 and pl.keep_halves_of(dict(keep_halves=64)) == 64
    assert pl.keep_halves_of(dict(keep_halves=-1)) == -1
    p, mc = _project(tmp_path, 1)
    assert p.job(mc.id).params["keep_halves"] == pl.MotionSettings.__dataclass_fields__["keep_halves"].default


def _fake_network(p, inputs, dim, apix=APIX):
    """A finished Denoise job holding a (here untrained: the identity) network, as one that has trained."""
    from celeris import jobs
    j = jobs.new_job(p, "Denoise", inputs, {})
    dn.save_network(os.path.join(p.job(j.id).path, dn.NET_FILE), dn.UNet(dim, 4, 2), dict(dim=dim, apix=apix))
    p.set_status(p.job(j.id), "finished", dict(denoised=0))
    return j


def test_tomograms_without_half_tomograms_are_denoised(tmp_path):
    """A TomoReconstruct job with halves on (its default) makes no half tomograms for a series without even / odd tilt
    images (a RELION import): that tomogram is still denoised by a trained network, and training on it says why it
    cannot train."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_tomo_pick_extract import APIX as TA, PSI, TILTS, write_relion_series
    from celeris import jobs, tomojobs
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import project_volume
    rng = np.random.default_rng(3)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    ims = -project_volume(np.zeros((40, 112, 128), np.float32), TA, A, np.zeros((len(TILTS), 2)), (144, 160))
    ims += rng.normal(0, 1, ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_m", ims, TILTS, np.zeros((len(TILTS), 2)), 25000.0, TA,
                               (128, 112, 40))
    p = Project(str(tmp_path / "prj"))
    j1 = tomojobs.new_job(p, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(p, "TomoReconstruct", dict(tilts=j1.id), dict(apix=TA, thickness_a=400.0,
                                                                         size_a=(640.0, 640.0)))
    summ = tomojobs.tomo_registry()["TomoReconstruct"].run(p, j2)
    assert p.job(j2.id).params.get("halves", True) and any("no half tomograms" in w for w in summ["warnings"])
    net = _fake_network(p, dict(tomograms=j2.id), 3, apix=TA)     # (at the tomograms' voxel: a finer network is refused)
    j = jobs.new_job(p, "Denoise", dict(tomograms=j2.id), dict(network=net.id))
    out = dn.run_denoise(p, j)
    assert p.job(j.id).status == "finished" and out["denoised"] == 1
    j3 = jobs.new_job(p, "Denoise", dict(tomograms=j2.id), dict(SMALL, apix_a=0.0))
    with pytest.raises(ValueError, match="no even / odd halves"):
        dn.run_denoise(p, j3)


def test_items_that_cannot_be_denoised_warn_and_none_fails(tmp_path):
    """An item that cannot be read is left out with a warning (not a quiet "finished"); when none can be, the job
    fails."""
    from celeris import jobs
    p, mc = _project(tmp_path, 3)
    net = _fake_network(p, dict(micrographs=mc.id), 2)
    ids = [int(i) for i in p.movies()["id"]]
    path = lambda m: p.abs(p.micrograph(p.job(mc.id), m)["path"])
    os.remove(path(ids[0]))
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=net.id))
    out = dn.run_denoise(p, j)
    assert p.job(j.id).status == "finished" and out["denoised"] == 2 and out["not_denoised"] == 1
    assert any(dn.NOT_DENOISED in w for w in out["warnings"])
    for m in ids[1:]:
        os.remove(path(m))
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=net.id))
    out2 = dn.run_denoise(p, j2)
    assert p.job(j2.id).status == "failed" and out2["denoised"] == 0 and out2["not_denoised"] == 3


def test_training_pairs_beyond_the_host_share_are_memory_mapped(tmp_path, monkeypatch):
    """Training pairs over HOST_SHARE of the host's available memory are memory-mapped float32 files (20
    large tomograms took > 100 GB of float32 RAM) and the patches are cut from them lazily: the same batches, the
    same network and held-out score as in RAM; the files go when the training ends."""
    pairs = [(e, o) for _, e, o in _pairs((40, 48), 3)]
    a = dn._Pairs(pairs, 2, DEV, 16, seed=3)
    mm = [dn.spill_pair(str(tmp_path / "sp"), i, e, o) for i, (e, o) in enumerate(pairs)]
    monkeypatch.setattr(dn, "HOST_SHARE", 0.0)
    b = dn._Pairs(mm, 2, DEV, 16, seed=3)
    assert b.pairs[0][0][0].dtype == torch.float32               # not copied
    for _ in range(3):
        (x0, y0), (x1, y1) = a.batch(4), b.batch(4)
        assert torch.equal(x0, x1) and torch.equal(y0, y1)
    # two-input networks: the Wiener channels spilled beside the pairs, the same batches as in RAM
    monkeypatch.undo()
    a2 = dn._Pairs(pairs, 2, DEV, 16, seed=4, inputs=2)
    monkeypatch.setattr(dn, "HOST_SHARE", 0.0)
    b2 = dn._Pairs(mm, 2, DEV, 16, seed=4, inputs=2, spill_dir=str(tmp_path / "sp"))
    assert b2.pairs[0][0][1].dtype == torch.float32 and os.path.isdir(str(tmp_path / "sp" / "wiener"))
    for _ in range(3):
        (x0, y0), (x1, y1) = a2.batch(4), b2.batch(4)
        assert x0.shape[1] == 2 and torch.equal(x0, x1) and torch.equal(y0, y1)
    monkeypatch.undo()
    from celeris import jobs
    (tmp_path / "p").mkdir()
    p, mc = _project(tmp_path / "p")
    # (one-input networks: two-input training on the CPU is not bit-reproducible from run to run - the same job
    # twice in RAM differed in the 6th digit of its first held-out loss - while its spilled batches are equal above)
    # cuDNN's default convolution backward is not bit-reproducible either: on a GPU the same job twice in RAM gave
    # weights up to 9e-5 apart (as far as RAM vs spilled), with deterministic algorithms both pairs are bit-equal
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    st = dict(SMALL, apply="training", wiener_input=False)
    j1 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), st)
    out1 = dn.run_denoise(p, j1)
    monkeypatch.setattr(dn, "HOST_SHARE", 0.0)
    made = []
    sp = dn.spill_pair
    monkeypatch.setattr(dn, "spill_pair", lambda *a: (made.append(a[1]), sp(*a))[1])
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), st)
    out2 = dn.run_denoise(p, j2)
    assert made and not os.path.exists(os.path.join(p.job(j2.id).data_path, "denoise_pairs"))
    assert out2["heldout"]["error_ratio"] == out1["heldout"]["error_ratio"]
    n1, _ = dn.load_network(os.path.join(p.job(j1.id).path, dn.NET_FILE))
    n2, _ = dn.load_network(os.path.join(p.job(j2.id).path, dn.NET_FILE))
    from celeris import gpu
    if torch.device(gpu.default()).type == "mps":
        pytest.skip("Metal's convolution backward has no deterministic mode (the cuDNN switches do not reach it): "
                    "the weights of two runs are not bit-equal")
    assert all(torch.equal(u, w) for u, w in zip(n1.state_dict().values(), n2.state_dict().values()))


def test_checkpoint_chosen_on_one_part_of_the_held_out_data_scored_on_the_other(tmp_path, monkeypatch):
    """The held-out data that chooses the checkpoint (train's val_pairs) and the data scored (heldout_scores) are
    the two halves in x of the held-out items, together the whole of them (the best checkpoint was chosen and
    reported on the same data: an optimistic score)."""
    from celeris import jobs
    p, mc = _project(tmp_path)
    got = {}
    tr, hsc = dn.train, dn.heldout_scores
    monkeypatch.setattr(dn, "train", lambda net, pairs, val, *a, **k: (got.update(sel=val), tr(net, pairs, val, *a, **k))[1])
    scored = []
    monkeypatch.setattr(dn, "heldout_scores", lambda net, val, *a, **k: (got.update(rep=val), scored.append(val),
                                                                       hsc(net, val, *a, **k))[2])
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, apply="training"))
    out = dn.run_denoise(p, j)
    assert sum(v is got["rep"] for v in scored) == 1      # every choice made on the selection half, one report score
    assert all(v is got["sel"] for v in scored[:-1])
    (se, so), (re_, ro) = got["sel"][0], got["rep"][0]
    assert se.shape[:-1] == re_.shape[:-1] and abs(se.shape[-1] - re_.shape[-1]) <= 1
    assert not set(map(id, got["sel"])) & set(map(id, got["rep"]))
    assert "right halves" in out["heldout"]["selection"]
    e, o = dn.selection_split([(torch.arange(12.0).reshape(1, 12), torch.zeros(1, 12))], 4)[:2]
    assert e[0][0].tolist() == [list(range(6))] and o[0][0].tolist() == [list(range(6, 12))]
    assert dn.selection_split([(torch.zeros(1, 12), torch.zeros(1, 12))], 8)[2] is False   # too narrow: not split


@pytest.mark.parametrize("shape,apix,apix_w", [((3000, 2100), 1.0, 2.3), ((4092, 5760), 1.06, 3.0), ((1100, 1500), 1.31, 3.0)])
def test_preview_on_the_raw_previews_pixels(shape, apix, apix_w):
    """The denoised preview (preview_array) lies on the raw preview's pixels (micview._bin: block-binned by
    ceil(max / 1024), cropped to whole blocks): a smooth micrograph Fourier-binned to the working pixel and put back
    on the preview grid matches the block-binned original with no shift (sub-pixel peak of the cross-correlation
    within 0.03 preview px) - not a field stretched to round(n / f) pixels."""
    from celeris.micview import _bin
    rng = np.random.default_rng(1)
    k = [np.fft.fftfreq(n) for n in shape]
    kk = np.hypot(*np.meshgrid(*k, indexing="ij"))
    ft = np.fft.fft2(rng.normal(size=shape)) * np.exp(-(kk / (apix / 40)) ** 2 / 2)      # structure coarser than ~40 Å
    raw = np.real(np.fft.ifft2(ft)).astype(np.float32)
    den, _ = dn.fourier_bin(torch.from_numpy(raw), apix, apix_w)
    a = dn.preview_array(den.numpy(), raw.shape)
    b, f = _bin(raw, 1024)
    assert a.shape == b.shape
    m = 3                                             # (away from the periodic edge)
    a, b = a[m:-m, m:-m] - a.mean(), b[m:-m, m:-m] - b.mean()
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99
    for ax in (0, 1):                                 # sub-pixel shift along each axis: parabola through the 3 lags
        c = [float((np.roll(a, s, ax)[m:-m, m:-m] * b[m:-m, m:-m]).sum()) for s in (-1, 0, 1)]
        shift = 0.5 * (c[0] - c[2]) / (c[0] - 2 * c[1] + c[2])
        assert abs(shift) < 0.03, (ax, shift)


# ------------------------------------------------------------------------------------- augmentation, TTA, files
def test_symmetry_operations_are_exact_and_invert():
    """Every training / test-time operation is a pixel permutation (Noise2Noise holds under it exactly) and its
    inverse puts the image back; the 8 of the square are distinct; on a network that is the identity, the mean over
    them is the input itself, also on a non-square image."""
    x = torch.randn(37, 52)
    ops = dn.symmetry_ops(2)
    assert len(ops) == 8
    seen = set()
    for fw, bw in ops:
        y = fw(x)
        assert torch.equal(bw(y), x)
        assert sorted(y.flatten().tolist()) == sorted(x.flatten().tolist())
        sq = fw(torch.arange(16.).reshape(4, 4))
        seen.add(tuple(sq.flatten().tolist()))
    assert len(seen) == 8
    v = torch.randn(9, 11, 13)
    ops3 = dn.symmetry_ops(3)
    assert len(ops3) == 2
    for fw, bw in ops3:
        assert torch.equal(bw(fw(v)), v)
    # 3D: only operations that keep any missing wedge - the inversion maps k to -k, whose power a real volume has
    # at k too; a single flip mirrors an asymmetric wedge (here: a tilt range -30 .. +60 about y)
    kz = torch.fft.fftfreq(9)[:, None, None]
    kx = torch.fft.fftfreq(13)[None, None, :]
    ang = torch.rad2deg(torch.atan2(kx, kz.abs() + 1e-9) * torch.sign(kz + 1e-12))
    keep = ((ang > -30) & (ang < 60)).expand(9, 11, 13).float()
    vol = torch.fft.ifftn(torch.fft.fftn(torch.randn(9, 11, 13)) * keep).real
    P = lambda x: torch.fft.fftn(x).abs() ** 2
    outside = lambda x: float((P(x) * (1 - keep)).sum() / P(x).sum())
    assert outside(ops3[1][0](vol)) < 1e-6 < 0.01 < outside(vol.flip(-1))
    net = dn.UNet(2, 4, 2)
    assert torch.allclose(dn.apply_net(net, x, DEV, tta=True), x, atol=1e-6)
    # the batch augmentation applies the same operation to input and target (either direction: even -> odd or back)
    base = torch.randn(64, 64)
    d = dn._Pairs([(base, 2 * base)], 2, DEV, 32, seed=3)
    for _ in range(5):
        a, b = d.batch(4)
        for ai, bi in zip(a, b):
            assert torch.allclose(bi, 2 * ai, atol=2e-2) or torch.allclose(ai, 2 * bi, atol=2e-2)


def test_tta_on_a_trained_network_is_the_mean_of_the_eight():
    net, data, pairs, _, _ = _fit(2, (96, 96), 2, 8, 80, 48, 4)
    en, _ = pairs[-1]
    ys = [bw(dn.apply_net(net, fw(en), DEV)) for fw, bw in dn.symmetry_ops(2)]
    assert torch.allclose(dn.apply_net(net, en, DEV, tta=True), torch.stack(ys).mean(0), atol=1e-5)


def test_network_files_half_precision_and_old_configs(tmp_path):
    """A network saved with half-precision weights loads back as float32 with the same output (within float16's
    rounding); a file of version 1 (no `residual` in its config) loads as a residual network; a direct network (no
    residual) keeps its kind."""
    net = dn.UNet(2, 8, 2, residual=False)
    for p_ in net.parameters():
        torch.nn.init.normal_(p_, 0, 0.05)
    x = torch.randn(40, 40)
    p1, p2 = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    dn.save_network(p1, net, dict(apix=3.0))
    dn.save_network(p2, net, dict(apix=3.0), half=True)
    assert os.path.getsize(p2) < 0.7 * os.path.getsize(p1)
    n1, info = dn.load_network(p1)
    n2, _ = dn.load_network(p2)
    assert not n1.residual and info["apix"] == 3.0 and next(n2.parameters()).dtype == torch.float32
    y1, y2 = dn.apply_net(n1, x, DEV), dn.apply_net(n2, x, DEV)
    assert float((y1 - y2).abs().max()) < 2e-2 * float(y1.abs().max()) + 1e-4
    d = torch.load(p1, weights_only=False)
    d["config"].pop("residual")
    torch.save(d, p1)
    assert dn.load_network(p1)[0].residual


def test_groups_sample_every_data_set_equally_and_recipes_train():
    """Pretraining on several data sets: a small and a large data set are drawn equally often; train_recipe trains a
    network that denoises a held-out image (and fine-tunes one it is given, keeping its shape)."""
    big = [(torch.zeros(256, 256), torch.zeros(256, 256))] * 3
    small = [(torch.ones(64, 64), torch.ones(64, 64))]
    d = dn._Pairs(big + small, 2, DEV, 32, seed=0, groups=[0, 0, 0, 1])
    got = [float(d.batch(1)[0].mean()) for _ in range(400)]
    assert 0.4 < np.mean(got) < 0.6
    data = _pairs((96, 96), 3, seed=4)
    pairs = [dn.normalise_pair(e, o)[:2] for _, e, o in data]
    rec = dn.Recipe(width=8, levels=2, patch=48, batch=4, steps=150, val_every=50, wiener=True)
    net, hist = dn.train_recipe(rec, [pairs[:1], pairs[1:2]], DEV, groups=True, val_pairs=pairs[2:], log=lambda *a: None)
    assert dn.heldout_scores(net, pairs[2:], DEV, 3.0)["gain_db"] > 1.0 and net.inputs == 2
    ft, h2 = dn.train_recipe(dn.Recipe(steps=20, patch=48, batch=4), pairs[:2], DEV, start=net, log=lambda *a: None)
    assert ft.config() == net.config() and h2["steps"] == 20


# ------------------------------------------------------------------------------------- the Wiener input, the general network
def test_two_input_network_starts_as_the_images_own_wiener_estimate():
    """A two-input network (the image and wiener_filter of it) starts as that Wiener estimate, tiled or not; the
    estimate keeps the mean, passes a noise-free image's strong low frequencies and takes white noise down."""
    rng = np.random.default_rng(2)
    s = torch.from_numpy(_truth((160, 200), rng, n_blobs=50, amp=4.0))
    x = s + torch.from_numpy(rng.normal(0, 1, s.shape).astype(np.float32))
    w = dn.wiener_filter(x)
    assert abs(float(w.mean()) - float(x.mean())) < 1e-4
    assert float(((w - s) ** 2).mean()) < 0.5 * float(((x - s) ** 2).mean())
    net = dn.UNet(2, 4, 2, inputs=2)
    for tile, ov in ((48, 8), (512, 8)):
        assert torch.allclose(dn.apply_net(net, x, DEV, tile=tile, overlap=ov), w, atol=1e-5)
    assert torch.allclose(dn.apply_net(net, x, DEV, noise=0.5), dn.wiener_filter(x, noise=0.5), atol=1e-5)


def _small_general(tmp_path, apix, inputs=2):
    net = dn.UNet(2, 8, 2, inputs=inputs)
    path = str(tmp_path / "general.pt")
    dn.save_network(path, net, dict(dim=2, apix=apix, general=True, trained_on=["synthetic"]), half=True)
    return path


def test_job_starts_from_the_general_network(tmp_path, monkeypatch):
    """start auto with a general network at the job's pixel: fine-tuned on the job's halves; general vs fine-tuned
    is chosen on the selection half (both gains there in the summary) and only the network kept is scored on the
    report half - the score reported is not the larger of two (selection bias); without any halves
    (micrographs without movies) the general network denoises as it is, with no held-out score, and apply training
    denoises the items it measured the noise on; version-1 jobs train from scratch."""
    from celeris import jobs
    from celeris.jobspec import settings_of
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, APIX))
    p, mc = _project(tmp_path)
    st = dict(apix_a=APIX, train_items=3, held_out=1, steps=40, patch_px=64, batch=4, start="auto")
    calls = []
    hsc = dn.heldout_scores
    monkeypatch.setattr(dn, "heldout_scores", lambda net, val, *a, **k: (calls.append((net, val)),
                                                                           hsc(net, val, *a, **k))[1])
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), st)
    out = dn.run_denoise(p, j, log=lambda *a: None)
    start = out["training"]["start"]
    assert start["network"] == "general" and start["kept"] in ("general", "fine-tuned")
    g, f = start["general_selection_db"], start["finetuned_selection_db"]
    assert g is not None and start["kept"] == ("general" if f is None or g > f else "fine-tuned")
    assert out["model"] == start["kept"]
    vals = [v for _, v in calls]
    sel, rep = vals[0], vals[-1]                     # (the selection half's scores first, the report's last)
    assert sel is not rep and sum(v is rep for v in vals) == 1          # one network scored on the report half
    assert calls[-1][0] is not None and out["heldout"]["gain_db"] == hsc(calls[-1][0], rep, next(calls[-1][0].parameters()).device,
                                                                       APIX)["gain_db"]   # (the job's device)
    assert out["denoised"] == 4 and dn.load_network(os.path.join(p.job(j.id).path, dn.NET_FILE))[0].inputs == 2
    monkeypatch.setattr(dn, "heldout_scores", hsc)
    # no halves anywhere (and no movies to make them from): the general network as it is
    import shutil
    shutil.rmtree(os.path.join(p.job(mc.id).data_path, "Halves"))
    monkeypatch.setattr(dn._Mics, "halves", lambda self, *a, **k: None)
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), st)
    out2 = dn.run_denoise(p, j2, log=lambda *a: None)
    assert out2["model"] == "general" and out2["heldout"] == {} and out2["denoised"] == 4
    assert any("without a held-out score" in w for w in out2["warnings"])
    j2b = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(st, apply="training"))
    assert dn.run_denoise(p, j2b, log=lambda *a: None)["denoised"] == 3      # (its 3 training items, not 0)
    # scratch without halves: the general network as it is (no_halves general); a version-3 scratch job fails
    j3 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(st, start="scratch"))
    out3 = dn.run_denoise(p, j3, log=lambda *a: None)
    assert out3["model"] == "general" and out3["denoised"] == 4
    j3b = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(st, start="scratch"))
    j3b = p.job(j3b.id)
    j3b.params.pop("no_halves", None)
    j3b.params.pop("step_timing", None)
    p.update_params(j3b, settings_version=3)
    with pytest.raises(ValueError):
        dn.run_denoise(p, j3b, log=lambda *a: None)
    # a job of settings version 1 keeps training from scratch
    j4 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), st)
    p.update_params(p.job(j4.id), settings_version=1, start="auto")
    assert settings_of(p.job(j4.id), dn.DenoiseSettings).start == "auto"      # (an explicit value stays)
    params = dict(p.job(j4.id).params)
    params.pop("start")
    assert dn.DenoiseSettings.migrate(dict(params, settings_version=1), 1)["start"] == "scratch"


def test_general_network_only_at_its_own_pixel(tmp_path, monkeypatch):
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, 3.0))
    assert dn.load_general(DEV, 3.03, log=lambda *a: None) is not None
    assert dn.load_general(DEV, 4.0, log=lambda *a: None) is None
    monkeypatch.setattr(dn, "GENERAL_FILE", str(tmp_path / "missing.pt"))
    assert dn.load_general(DEV, 3.0, log=lambda *a: None) is None


def test_the_shipped_general_network_loads():
    """The package's general network (GENERAL_FILE): a 2D two-input network at 3 A, small, finite, trained on several
    data sets; it denoises a synthetic image without NaN."""
    assert os.path.exists(dn.GENERAL_FILE) and os.path.getsize(dn.GENERAL_FILE) < 5e6
    net, info = dn.load_network(dn.GENERAL_FILE)
    assert net.dim == 2 and abs(float(info["apix"]) - dn.DEFAULT_APIX_2D) < 1e-6 and len(info["trained_on"]) >= 4
    assert all(bool(torch.isfinite(q).all()) for q in net.parameters())
    x = torch.randn(96, 128)
    assert bool(torch.isfinite(dn.apply_net(net, x, DEV, noise=0.5)).all())


def test_noise_shape_finds_and_whitens_coloured_noise():
    """Micrographs whose noise rises with frequency (dose weights summing to one, as other programs write them): the
    shape is found from their power spectra and whitening flattens it; white noise is left alone."""
    rng = np.random.default_rng(3)
    k = dn._kgrid((128, 128), torch.device("cpu"))
    colour = torch.sqrt(0.15 + 0.85 * k.clamp(max=1.0) ** 2)
    white, coloured = [], []
    for _ in range(6):
        s = torch.from_numpy(_truth((128, 128), rng, n_blobs=20, amp=0.5))
        n = torch.from_numpy(rng.normal(0, 1, (128, 128)).astype(np.float32))
        white.append(s + n)
        coloured.append(s + torch.fft.irfft2(torch.fft.rfft2(n) * colour, s=n.shape))
    assert dn.noise_shape([dn.radial_power(dn.normalise_full(x)[0]) for x in white]) is None
    shape = dn.noise_shape([dn.radial_power(dn.normalise_full(x)[0]) for x in coloured])
    assert shape is not None and shape[8] < 0.5 and abs(shape[20] - 1) < 0.3
    flat = dn.radial_power(dn.whiten(dn.normalise_full(coloured[0])[0], shape))
    assert np.std(flat[4:28]) / np.mean(flat[4:28]) < 0.25
    assert dn.whiten(white[0], None) is white[0]
    back = dn.whiten(dn.whiten(coloured[0], shape), shape, inverse=True)
    assert torch.allclose(back, coloured[0], atol=1e-3)



def test_wiener_filter_keeps_an_offset_and_is_isotropic_on_a_non_square_image():
    """The Wiener estimate of x + c is that of x plus c (the mean is out of the spectrum: no DC power leaking into the
    lowest shells of a held-out strip), and on a 64 x 128 image its kernel is as wide in y as in x in physical
    frequency (a sine along y and one along x at the same frequency are filtered alike)."""
    rng = np.random.default_rng(8)
    x = torch.from_numpy(rng.normal(0, 1, (64, 128)).astype(np.float32))
    assert torch.allclose(dn.wiener_filter(x + 50.0), dn.wiener_filter(x) + 50.0, atol=1e-3)
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(128.0), indexing="ij")
    a = dn.wiener_filter(3 * torch.sin(2 * math.pi * yy / 8) + x)
    b = dn.wiener_filter(3 * torch.sin(2 * math.pi * xx / 8) + x)
    ga = float((a * torch.sin(2 * math.pi * yy / 8)).mean())
    gb = float((b * torch.sin(2 * math.pi * xx / 8)).mean())
    assert abs(ga - gb) < 0.15 * abs(ga)


def test_balance_halves_makes_a_dose_attenuated_half_alike():
    """An odd half that is the even half attenuated by r(k) in signal and r^2 in noise power (dose weighting): after
    balance_halves both have the same power shell by shell (2D and 3D) and the same mean."""
    rng = np.random.default_rng(7)
    for shape in ((128, 128), (32, 48, 48)):
        s_ = torch.from_numpy(_truth(shape, rng, n_blobs=40))
        e = s_ + torch.from_numpy(rng.normal(0, 1, shape).astype(np.float32))
        n_o = torch.from_numpy(rng.normal(0, 1, shape).astype(np.float32))
        k = dn._kgrid(shape, e.device)
        r = torch.exp(-0.3 * k ** 2)
        o = torch.fft.irfftn(torch.fft.rfftn(s_ + n_o) * r, s=shape) + 2.0
        e2, o2, info = dn.balance_halves(e, o)
        assert 0.4 < info["odd_even_power_ratio_high"] < 0.9
        pe, po = torch.fft.rfftn(e2 - e2.mean()).abs() ** 2, torch.fft.rfftn(o2 - o2.mean()).abs() ** 2
        hi = k > 0.6
        assert abs(float(po[hi].mean() / pe[hi].mean()) - 1) < 0.1
        assert abs(float(o2.mean()) - float(o.mean())) < 1e-3


def test_tilt_halves_refused_and_reuse_checks_the_pixel(tmp_path, monkeypatch):
    """Half tomograms from the even / odd tilts (half_split tilts) are refused for training: they do not share their
    signal past the lowest resolutions. A network reused on micrographs coarser than its own pixel is refused, and
    each denoised micrograph is written at the pixel Fourier binning gave it (not the network's)."""
    from celeris import jobs
    tj = SimpleNamespace(name="009_tomoreconstruct", params=dict(half_split="tilts"))
    with pytest.raises(ValueError, match="even / odd tilts"):
        dn._refuse_tilt_halves(tj)
    dn._refuse_tilt_halves(SimpleNamespace(name="x", params=dict(half_split="frames")))
    p, mc = _project(tmp_path)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, apix_a=2.0 * APIX, apply="training"))
    out = dn.run_denoise(p, j, log=lambda *a: None)
    mv = p.movie(int(p.movies()["id"][0]))
    _, a = dn._read_mrc(p.job(j.id).per_movie("Denoised", mv, ".mrc"))
    assert abs(a - out["apix"]) < 0.05 * a
    # a network at 2 x the pixel reused on micrographs at the pixel: fine (they are binned to it); a network at
    # half the pixel: refused (Fourier binning never makes a pixel finer)
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=j.id))
    assert dn.run_denoise(p, j2, log=lambda *a: None)["denoised"] == 4
    fine = str(tmp_path / "fine.pt")
    dn.save_network(fine, dn.UNet(2, 4, 2), dict(dim=2, apix=APIX / 2))
    jn = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=j.id))
    monkeypatch.setattr(dn, "network_source", lambda project, job: SimpleNamespace(path=str(tmp_path), name="fine",
                                                                                    id=j.id))
    monkeypatch.setattr(dn, "NET_FILE", "fine.pt")
    with pytest.raises(ValueError, match="coarser"):
        dn.run_denoise(p, jn, log=lambda *a: None)


def test_imported_micrograph_with_a_nan_pixel_and_learned_nothing_over_the_wiener_start(tmp_path, monkeypatch):
    """Micrographs without halves, one of them with a NaN pixel: the noise shape leaves it out and the micrograph is
    denoised with that pixel set to the mean (it made every micrograph NaN through the shape). A two-input network
    that does not move from its start (its Wiener estimate) is reported as having learned nothing."""
    from celeris import jobs
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, APIX))
    p, mc = _project(tmp_path)
    mv = p.movie(int(p.movies()["id"][1]))
    path = p.job(mc.id).per_movie("Micrographs", mv, ".mrc")
    d, a = dn._read_mrc(path)
    d = np.array(d, np.float32)
    d[10, 10] = np.nan
    p.write_mrc(path, d, a)
    monkeypatch.setattr(dn._Mics, "halves", lambda self, *x, **k: None)
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, 2 * APIX))
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(apix_a=2 * APIX, train_items=3))
    out = dn.run_denoise(p, j, log=lambda *a: None)          # (binned: one NaN would spread over the micrograph)
    assert out["denoised"] == 4 and p.job(j.id).status == "finished"
    d2, _ = dn._read_mrc(p.job(j.id).per_movie("Denoised", mv, ".mrc"))
    assert np.isfinite(d2).all()
    monkeypatch.undo()
    (tmp_path / "b").mkdir()
    p2, mc2 = _project(tmp_path / "b")
    monkeypatch.setattr(dn, "LR", 0.0)
    j2 = jobs.new_job(p2, "Denoise", dict(micrographs=mc2.id), dict(SMALL, start="scratch"))
    out2 = dn.run_denoise(p2, j2, log=lambda *a: None)
    assert len(out2["training"]["attempts"]) == 2 and abs(out2["training"]["attempts"][0]["learned_db"]) < 0.05
    assert any("learned nothing" in w and "Wiener" in w for w in out2["warnings"])


def test_a_stall_before_any_checkpoint_returns_to_the_starting_weights(monkeypatch):
    """Non-finite steps from the very first one, before any checkpoint: the network goes back to the weights it
    started from (a general network being fine-tuned), not to new random ones."""
    pairs = [(e, o) for _, e, o in _pairs((64, 64), 2, seed=2)]
    net = dn.UNet(2, 4, 2)
    for q in net.parameters():
        torch.nn.init.normal_(q, 0, 0.02)
    start = {k: v.clone() for k, v in net.state_dict().items()}
    real = net.forward
    monkeypatch.setattr(net, "forward", lambda x: real(x) * float("nan") if net.training else real(x))
    hist = dn.train(net, pairs[:1], pairs[1:], DEV, patch=32, batch=2, time_s=0, steps=dn.STALL_STEPS, seed=0,
                    log=lambda *a: None)
    assert hist["restored"] == 1
    assert all(torch.equal(v, start[k]) for k, v in net.state_dict().items())


def test_step_timing_takes_the_time_given():
    """A time budget becomes steps (planned_steps): with one-off costs in the first steps (a process's first GPU work:
    kernel selection, first allocations) the step time measured from the start is too long and the run ends early -
    on an idle RTX PRO 4500 Blackwell a job's 150 s from scratch trained 36 s, median of 3; measured after them (timing "warm") the run takes about the time given."""
    step, once, budget = 0.02, 1.5, 150.0
    a, b = dn.TIMING_STEPS
    el_a = a * step + once
    first = dn.planned_steps(budget, a, el_a, el_a / a)
    assert first == int(budget / (el_a / a)) and first * step + once < 0.35 * budget
    el_b = b * step + once
    warm = dn.planned_steps(budget, b, el_b, step)
    assert abs(el_b + (warm - b) * step - budget) < 0.01 * budget
    assert dn.planned_steps(1.0, b, el_b, step) == dn.MIN_STEPS and dn.planned_steps(1e6, b, 0, step) == dn.MAX_STEPS


def test_step_timing_runs_warm_and_auto_resolves_by_kind():
    """train(timing="warm") on the CPU: the step count is planned after TIMING_STEPS[1] steps (at least MIN_STEPS),
    the network kept is finite; step_timing auto (the default) is warm for micrographs, first for tomograms."""
    pairs = [(e, o) for _, e, o in _pairs((64, 64), 3, seed=2)]
    net = dn.UNet(2, 8, 2)
    hist = dn.train(net, pairs[:2], pairs[2:], DEV, patch=32, batch=2, time_s=0.5, seed=0, log=lambda *a: None,
                    timing="warm")
    assert hist["finite"] and hist["steps"] >= dn.MIN_STEPS
    assert dn.DenoiseSettings().step_timing == "auto"
    assert dn.step_timing(dn.DenoiseSettings(), 2) == "warm" and dn.step_timing(dn.DenoiseSettings(), 3) == "first"
    assert dn.step_timing(dn.DenoiseSettings(step_timing="warm"), 3) == "warm"


def test_the_seed_sets_the_initial_weights():
    """denoise.seeded: the same seed gives the same initial network whatever the process drew before; another seed
    another network (the Denoise job builds its network through it)."""
    torch.rand(7)
    a = dn.seeded(lambda: dn.UNet(2, 8, 2, inputs=2), 3)
    torch.rand(1000)
    b = dn.seeded(lambda: dn.UNet(2, 8, 2, inputs=2), 3)
    c = dn.seeded(lambda: dn.UNet(2, 8, 2, inputs=2), 4)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa if sa[k].is_floating_point() and sa[k].abs().sum() > 0)


def test_more_training_items_than_micrographs_trains_on_what_there_is(tmp_path):
    """The 48-micrograph recipe (train_items 50, from scratch, step_timing warm) on a data set of 4 micrographs: the
    job trains on the 3 that are not held out and denoises all 4 - no error, no waiting (the input has finished)."""
    from celeris import jobs
    p, mc = _project(tmp_path)
    st = dict(SMALL, train_items=50, held_out=1, start="scratch", step_timing="warm")
    out = dn.run_denoise(p, jobs.new_job(p, "Denoise", dict(micrographs=mc.id), st))
    assert out["denoised"] == 4 and out["training"]["items"] == 3 and out["training"]["held_out"] == 1
    assert out["training"]["timing"] == "warm"


def test_default_is_48_micrographs_from_scratch_and_older_jobs_keep_theirs():
    """Settings version 4: micrographs train from scratch on 50 (48 + 2 held out) for
    300 s with the step time measured after the first steps; tomograms keep 20 items, 300 s, timing first. Jobs of
    version 3 keep start, train_items (0 meant one item) and step_timing first (migrate)."""
    s = dn.DenoiseSettings()
    assert s.start == "scratch" and dn.train_count(s, 2) == 50 and dn.train_count(s, 3) == 20
    assert dn.step_timing(s, 2) == "warm" and dn.step_timing(s, 3) == "first"
    assert dn._defaults(s, 2)["time_s"] == 300.0 and dn._defaults(s, 3)["time_s"] == 300.0
    assert dn._defaults(dn.DenoiseSettings(start="auto"), 2)["time_s"] == 150.0      # (auto falling back: as before)
    old = dn.DenoiseSettings.migrate(dict(start="auto", train_items=20, time_s=0.0), 3)
    assert old["start"] == "auto" and old["train_items"] == 20 and old["step_timing"] == "first"
    assert dn.DenoiseSettings.migrate(dict(train_items=0), 3)["train_items"] == 1
    assert dn.DenoiseSettings.migrate(dict(), 3)["start"] == "auto"
    assert dn.DenoiseSettings.migrate(dict(step_timing="warm"), 3)["step_timing"] == "warm"


def test_a_version_3_job_runs_as_it_did(tmp_path):
    """A job made with settings version 3 (start auto there, 20 items, timing first) reads back with those values
    and trains with timing first - nothing of version 4 applies to it."""
    from celeris import jobs
    from celeris.jobspec import settings_of
    p, mc = _project(tmp_path)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, start="scratch"))
    p.update_params(p.job(j.id), settings_version=3, train_items=20)
    job = p.job(j.id)
    job.params.pop("step_timing", None)
    st = settings_of(job, dn.DenoiseSettings)
    assert st.step_timing == "first" and st.train_items == 20 and int(job.params["settings_version"]) == 3


def _version3(p, j, **stored):
    """j as a job made with settings version 3: the settings added in version 4 absent from its stored parameters."""
    job = p.job(j.id)
    for k in ("step_timing", "no_halves"):
        job.params.pop(k, None)
    p.update_params(job, settings_version=3, **stored)
    return p.job(j.id)


def test_a_rerun_or_copy_of_a_version_3_job_does_what_it_did(tmp_path):
    """A version-3 job with start scratch and time_s 0 trained 150 s with the step time from the start and failed
    without even / odd sums. Run again (scheduler.queue_rerun: a new job of the current version made from its migrated
    settings), the copy keeps all of that: time_s 150 written out, step_timing first, no_halves fail, its 20 items."""
    from celeris import jobs, scheduler
    from celeris.jobspec import settings_of
    p, mc = _project(tmp_path)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(start="scratch", time_s=0.0, train_items=20))
    old = _version3(p, j)
    p.set_status(old, "finished", {})
    new = scheduler.queue_rerun(p, old, queue=False)
    assert new.id != old.id and dn.DenoiseSettings.VERSION == 4
    s = settings_of(p.job(new.id), dn.DenoiseSettings)
    assert s.time_s == 150.0 and dn._defaults(s, 2)["time_s"] == 150.0
    assert dn.step_timing(s, 2) == "first" and s.no_halves == "fail" and dn.train_count(s, 2) == 20
    # a version-3 job with start auto keeps fine-tuning for 60 s (time_s 0 stays: 60 s on that route) and the
    # general network for micrographs without sums
    j2 = _version3(p, jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(start="auto", time_s=0.0)))
    s2 = settings_of(j2, dn.DenoiseSettings)
    assert s2.start == "auto" and s2.time_s == 0.0 and s2.no_halves == "general" and dn.step_timing(s2, 2) == "first"
    # tomograms: time_s 0 stays (300 s)
    t = dn.DenoiseSettings.migrate(dict(tomograms=5, start="scratch", time_s=0.0), 3)
    assert t["time_s"] == 0.0


def test_the_edit_form_reads_the_jobs_own_settings(tmp_path, monkeypatch):
    """/api/project/job serves `settings`: the job's settings as its version reads them (scheduler.effective_settings),
    which the edit / copy forms put over the stored parameters (dash.js formParams) - a version-3 job's form shows
    step_timing first, no_halves fail and 150 s, not today's defaults, so saving it changes nothing."""
    from fastapi.testclient import TestClient
    from celeris import jobs, scheduler, webapp
    from celeris.jobspec import settings_of
    # the dashboard's queue starts nothing here: its loop wakes every 3 s, and a gate's CPU shard saw it start the job
    # marked queued below before its settings were changed ("is running: only the settings of a queued ...")
    monkeypatch.setattr(scheduler, "next_job", lambda *a, **k: None)
    p, mc = _project(tmp_path)
    j = _version3(p, jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(start="scratch", train_items=20)))
    eff = scheduler.effective_settings(p, j)
    assert eff["step_timing"] == "first" and eff["no_halves"] == "fail" and eff["time_s"] == 150.0
    assert eff["start"] == "scratch" and eff["train_items"] == 20
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    c.headers.update({"x-celeris-project": p.root})
    d = c.get(f"/api/project/job?job={j.name}").json()
    assert d["settings"] == eff and "step_timing" not in d["params"]
    js = open(os.path.join(os.path.dirname(dn.__file__), "web", "dash.js"), encoding="utf-8").read()
    assert "...(j.params || {}), ...(j.settings || {})" in js
    # saving the form's values (its fields from `settings`) leaves the job's behaviour as it was
    p.set_status(p.job(j.id), "queued", {})
    out = scheduler.change_settings(p, j, {k: v for k, v in eff.items() if k != "gpus"})
    s = settings_of(p.job(out.id), dn.DenoiseSettings)
    assert dn.step_timing(s, 2) == "first" and s.no_halves == "fail" and dn._defaults(s, 2)["time_s"] == 150.0


# ----------------------------------------------------------------------------- the switch: quick pass, then full model
def denoise_api_jobs(p, mc):
    from celeris.denoise_api import jobs_of
    return jobs_of(p, mc)


def _fulls(p, mc):
    return [j for j in denoise_api_jobs(p, mc) if not dn.is_quick(j)]


def test_the_switch_makes_a_quick_pass_and_the_full_model_once(tmp_path, monkeypatch):
    """The Denoised switch (/api/project/denoise/start) makes two ordinary jobs, once: a quick pass (QUICK_SETTINGS,
    labelled quick) and the full default job (params full_of); toggles and reloads return them, never more. Run, the
    quick pass denoises the micrographs and ends; the viewers show its pictures (latest_for, the state's shown_quick /
    src, the full model's state) until the full job has denoised something, which then replaces them."""
    from celeris.jobspec import settings_of
    from test_denoise_ui import _client
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, APIX))
    p, mc = _project(tmp_path)
    c = _client(p)
    r = c.post("/api/project/denoise/start", json={"job": mc.name}).json()
    assert r["made"]
    for _ in range(3):                               # repeated toggles / reloads
        again = c.post("/api/project/denoise/start", json={"job": mc.name}).json()
        assert not again["made"]
    js = denoise_api_jobs(p, mc)
    assert len(js) == 2 and dn.is_quick(js[0]) and js[0].label == dn.QUICK_LABEL and r["job"] == js[0].name
    full = js[1]
    assert not dn.is_quick(full) and int(full.params["full_of"]) == js[0].id
    assert not js[0].params.get("follow") and not full.params.get("follow")       # (the input has finished)
    s, sf = settings_of(js[0], dn.DenoiseSettings), settings_of(full, dn.DenoiseSettings)
    assert (s.start, s.train_items, s.time_s) == ("general", 4, 20.0)
    assert (sf.start, dn.train_count(sf, 2), dn.step_timing(sf, 2)) == ("scratch", dn.DEFAULT_TRAIN_2D, "warm")
    q = js[0]
    p.update_params(q, apix_a=APIX, steps=30, patch_px=64, batch=4)     # (small and fast on the CPU)
    assert dn.run_denoise(p, p.job(q.id), log=lambda *a: None)["denoised"] == 4
    assert dn.latest_for(p, mc).id == q.id             # the quick pass's pictures until the full model has some
    stem = p.movie(int(p.movies()["id"][0]))["stem"]
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stem}").json()
    assert st["shown_quick"] and st["full"]["name"] == full.name and st["has"] and st["src"] == q.name
    assert len(denoise_api_jobs(p, mc)) == 2
    p.update_params(p.job(full.id), **dict(SMALL, start="scratch"))     # the full job, small for the CPU
    assert dn.run_denoise(p, p.job(full.id), log=lambda *a: None)["denoised"] == 4
    assert dn.latest_for(p, mc).id == full.id
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stem}").json()
    assert not st["shown_quick"] and st["shown"] == full.name and st["src"] == full.name


def test_beside_a_running_motionctf_a_denoise_starts_at_its_training_micrographs(tmp_path, monkeypatch):
    """scheduler.beside: a Denoise job with follow starts beside its running MotionCtf only once that has made the
    job's training micrographs (denoise.follow_min: 4 for the quick pass, 50 for the default) - no GPU held while it
    waits for them; the quick pass, following, ends once 50 micrographs exist (the full model's turn)."""
    from celeris import scheduler
    from test_denoise_ui import _client
    p, mc = _project(tmp_path, finished=False)
    p.set_status(p.job(mc.id), "running", {})
    _client(p).post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api_jobs(p, mc)
    assert q.params.get("follow") and full.params.get("follow")
    assert dn.follow_min(q) == 4 and dn.follow_min(full) == dn.DEFAULT_TRAIN_2D
    for n, want_q, want_f in ((3, False, False), (4, True, False), (49, True, False), (50, True, True)):
        monkeypatch.setattr(scheduler, "done_count", lambda project, j, n=n: n)
        assert (scheduler.beside(p, p.job(q.id)) is not None) == want_q, n
        assert (scheduler.beside(p, p.job(full.id)) is not None) == want_f, n

    class Keys:                                      # the running input's micrographs as the follow loop reads them
        dim = 2

        def __init__(self):
            self.i = 0

        def keys(self, live=False):
            self.i += 1
            return list(range(10 if self.i == 1 else 50))
    from celeris import pipeline as pl
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.0)
    seen = []
    out = dn._follow_loop(p, p.job(q.id), p.job(mc.id), Keys(), lambda keys, last: seen.append(len(keys)),
                          lambda *a: None)
    assert out == ("finished", None) and seen == [10, 50]


def test_a_quick_pass_denoises_at_most_50_micrographs(tmp_path, monkeypatch):
    """A quick pass on a finished motion correction denoises DEFAULT_TRAIN_2D micrographs (those pages show first) and
    leaves the rest to the full model, which runs beside it."""
    from celeris import jobs
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, APIX))
    monkeypatch.setattr(dn, "DEFAULT_TRAIN_2D", 2)
    p, mc = _project(tmp_path)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id),
                     dict(dn.QUICK_SETTINGS, apix_a=APIX, steps=30, patch_px=64, batch=4))
    p.update_params(p.job(j.id), quick=True)
    assert dn.run_denoise(p, p.job(j.id), log=lambda *a: None)["denoised"] == 2


def test_old_jobs_without_a_usable_general_network_keep_failing_and_edits_take_todays_values(tmp_path):
    """Version-3 start auto / general jobs that could not load the general network (wiener_input off, a width or
    levels of their own) failed without even / odd sums: they migrate to no_halves fail; the shipped architecture
    keeps general. A version-3 job edited (scheduler.change_settings) is written at the current version in the same
    guarded write as its values, so the 0s the form shows mean today's 50 micrographs and 300 s."""
    from celeris import jobs, scheduler
    from celeris.jobspec import settings_of
    m = dn.DenoiseSettings.migrate
    assert m(dict(start="auto", wiener_input=False), 3)["no_halves"] == "fail"
    assert m(dict(start="general", width=48), 3)["no_halves"] == "fail"
    assert m(dict(start="auto", levels=4), 3)["no_halves"] == "fail"
    assert m(dict(start="general", wiener_input=True), 3)["no_halves"] == "general"
    p, mc = _project(tmp_path)
    j = _version3(p, jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(start="scratch", train_items=20)))
    p.set_status(p.job(j.id), "queued", {})
    writes = []
    real = p.set_params

    def spy(job, *a, **kw):
        writes.append(dict(kw))
        return real(job, *a, **kw)
    p.set_params = spy
    out = scheduler.change_settings(p, j, dict(train_items=0, time_s=0.0))
    p.set_params = real
    assert any(w.get("settings_version") == dn.DenoiseSettings.VERSION and w.get("train_items") == 0 for w in writes)
    job = p.job(out.id)
    assert int(job.params["settings_version"]) == dn.DenoiseSettings.VERSION
    s = settings_of(job, dn.DenoiseSettings)
    assert dn.train_count(s, 2) == dn.DEFAULT_TRAIN_2D and dn._defaults(s, 2)["time_s"] == dn.SCRATCH_TIME_2D
    assert s.no_halves == "fail" and s.step_timing == "first"      # (the job's own values the edit did not touch)


# ----------------------------------------------------------------------------- full model, quick pass, recovery
def _dead_pid():
    import subprocess as sp
    import sys
    pr = sp.Popen([sys.executable, "-c", "pass"])
    pr.wait()
    return pr.pid


def test_an_extra_full_model_from_two_dashboards_is_shown_and_said(tmp_path):
    """Repeated toggles make one pair. Two dashboards toggling the same switch at the same moment can each make a full
    job (known limit): the newest is shown and the line says how many there are."""
    import subprocess
    from celeris.project import new_job_params
    from test_denoise_ui import JS, NODE, _client
    p, mc = _project(tmp_path)
    c = _client(p)
    assert c.post("/api/project/denoise/start", json={"job": mc.name}).json()["made"]
    for _ in range(3):
        assert not c.post("/api/project/denoise/start", json={"job": mc.name}).json()["made"]
    q, f = denoise_api_jobs(p, mc)
    with new_job_params(full_of=q.id):                  # (the other dashboard's, made at the same moment)
        f2 = scheduler.queue_job(p, "Denoise", {"micrographs": mc.id}, {}, "")
    st = c.get(f"/api/project/denoise/state?job={mc.name}").json()
    assert st["full_models"] == 2 and st["full"]["name"] == f2.name
    if NODE is not None:
        out = subprocess.run([NODE, "-e", "const C = require(process.argv[1]); const S = JSON.parse(require('fs')"
                              ".readFileSync(0, 'utf8')); process.stdout.write(JSON.stringify(C.describe(S)));", JS],
                             input=json.dumps(st), capture_output=True, text=True, timeout=60, encoding="utf-8")
        assert "2 full models for these micrographs" in json.loads(out.stdout)["text"]


def test_the_marks_are_in_the_first_row_and_a_job_never_queued_is_recovered(tmp_path, monkeypatch):
    """quick / full_of go into the job's first catalog row (new_job_params): a process ending inside queue_job leaves
    the switch's job, never one 'made by hand'. Such a job, left running by a dead process, is reaped as failed (as the
    dashboard's reaper does; Run again reaps first) and Run again recovers it: the missing full model is made, and a
    full job left so is resumed."""
    from celeris import scheduler as sch
    from celeris.project import Project as Pr
    from test_denoise_ui import _client
    p, mc = _project(tmp_path)
    real = Pr.set_status

    def crash(self, job, *a, **k):                       # (the process ends inside queue_job, after the INSERT)
        raise RuntimeError("process ended")
    monkeypatch.setattr(Pr, "set_status", crash)
    with pytest.raises(RuntimeError):
        _client(p).post("/api/project/denoise/start", json={"job": mc.name})
    monkeypatch.setattr(Pr, "set_status", real)
    js = denoise_api_jobs(p, mc)
    assert len(js) == 1 and dn.is_quick(js[0]) and js[0].status == "running"
    p.update_params(p.job(js[0].id), run_pid=_dead_pid())
    resumed = []
    monkeypatch.setattr(sch, "resume_job", lambda prj, j: resumed.append(j.id) or j)
    r = _client(p).post("/api/project/denoise/start", json={"job": mc.name, "again": True}).json()
    js = denoise_api_jobs(p, mc)
    assert r["made"] and len(js) == 2 and int(js[1].params["full_of"]) == js[0].id and not resumed
    # the full job left running by a dead process (its creation crashed): reaped and resumed by Run again
    p.set_status(p.job(js[1].id), "running", {})
    p.update_params(p.job(js[1].id), run_pid=_dead_pid())
    r = _client(p).post("/api/project/denoise/start", json={"job": mc.name, "again": True}).json()
    assert p.job(js[1].id).status == "failed" and resumed == [js[1].id] and r["job"] == js[1].name
    assert len(denoise_api_jobs(p, mc)) == 2


def test_no_halves_fail_is_honoured_before_the_general_network(tmp_path, monkeypatch):
    """A job with no_halves fail (old jobs migrated so) and no even / odd sums fails even when its start would load the
    general network (auto / general); with no_halves general (new jobs) the general network denoises them."""
    import shutil
    from celeris import jobs
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, APIX))
    p, mc = _project(tmp_path)
    shutil.rmtree(os.path.join(p.job(mc.id).data_path, "Halves"))
    monkeypatch.setattr(dn._Mics, "halves", lambda self, *a, **k: None)
    st = dict(apix_a=APIX, train_items=3, held_out=1, steps=40, patch_px=64, batch=4)
    for start in ("auto", "general"):
        j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(st, start=start, no_halves="fail"))
        with pytest.raises(ValueError, match="no even / odd halves"):
            dn.run_denoise(p, j, log=lambda *a: None)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(st, start="general"))
    assert dn.run_denoise(p, j, log=lambda *a: None)["model"] == "general"


def test_the_state_poll_writes_nothing(tmp_path, monkeypatch):
    """The state of a micrograph whose quick picture shows while the full job has made no folder yet: a pure read (a
    project the dashboard may not write answers)."""
    from test_denoise_ui import _client
    p, mc = _project(tmp_path)
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api_jobs(p, mc)
    stem = p.movie(int(p.movies()["id"][0]))["stem"]
    os.makedirs(os.path.join(q.data_path, "Preview"), exist_ok=True)
    open(os.path.join(q.data_path, "Preview", stem + ".png"), "wb").close()
    p.set_status(p.job(q.id), "finished", {})
    p.write_summary(p.job(q.id), dict(denoised=1))
    assert not os.path.exists(os.path.join(full.data_path, "Denoised"))

    def refuse(*a, **k):
        raise PermissionError("read-only project")
    monkeypatch.setattr(os, "makedirs", refuse)
    monkeypatch.setattr(os, "mkdir", refuse)
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stem}").json()
    assert st["has"] and st["src"] == q.name and st["full"]["name"] == full.name


def test_run_again_resumes_the_full_model_whatever_the_quick_pass_does(tmp_path, monkeypatch):
    """The line offers Run again for the full model when it failed / was stopped: the endpoint resumes that one, whether
    the quick pass failed with pictures or still runs."""
    from celeris import scheduler as sch
    from test_denoise_ui import _client
    p, mc = _project(tmp_path)
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api_jobs(p, mc)
    resumed = []
    monkeypatch.setattr(sch, "resume_job", lambda prj, j: resumed.append(j.id) or j)
    for qs, fs in (("failed", "failed"), ("running", "failed"), ("running", "cancelled")):
        p.set_status(p.job(q.id), qs, {})
        p.write_summary(p.job(q.id), dict(denoised=3))   # (the quick pass made pictures)
        p.set_status(p.job(full.id), fs, {})
        r = c.post("/api/project/denoise/start", json={"job": mc.name}).json()
        assert r == dict(job=full.name, made=False, status=fs), (qs, fs)
        r = c.post("/api/project/denoise/start", json={"job": mc.name, "again": True}).json()
        assert r["job"] == full.name and r["resumed"] and resumed[-1] == full.id, (qs, fs)
    assert len(resumed) == 3 and set(resumed) == {full.id}


def test_a_denoise_on_a_cluster_lane_is_not_started_beside_a_running_input(tmp_path, monkeypatch):
    """A cluster node runs a Denoise on a snapshot (no inbox feeds it): on a lane it is never started beside a running
    MotionCtf - it waits for the input's end, as a job queued on it does."""
    from celeris import cluster, jobs
    p, mc = _project(tmp_path, finished=False)
    p.set_status(p.job(mc.id), "running", {})
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(SMALL, train_items=1))
    p.update_params(p.job(j.id), follow=True)
    p.set_status(p.job(j.id), "queued", {})
    monkeypatch.setattr(scheduler, "done_count", lambda project, x: 100)
    assert scheduler.beside(p, p.job(j.id)) is not None                     # (local: beside it)
    p.update_params(p.job(j.id), lane=dict(name="hpc"))
    monkeypatch.setattr(cluster, "long_lane", lambda project, x: True)      # (even on a lane that feeds others)
    assert cluster.lane_of(p.job(j.id)) is not None and scheduler.beside(p, p.job(j.id)) is None


def test_a_cleared_full_model_is_not_done_and_runs_again_through_clearing(tmp_path, monkeypatch):
    """A cleared full job (its pictures in the Trash) is not 'done': it does not count for the pictures (latest_for), the
    state says cleared, a toggle says so and with again runs it again through clearing.run_again."""
    from celeris import clearing
    from test_denoise_ui import _client
    p, mc = _project(tmp_path)
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api_jobs(p, mc)
    for j in (q, full):
        p.set_status(p.job(j.id), "finished", {})
        p.write_summary(p.job(j.id), dict(denoised=4))
    assert dn.latest_for(p, mc).id == full.id
    p.update_params(p.job(full.id), cleared=dict(bytes=1, kinds=dict(micrographs=4)))
    assert dn.latest_for(p, mc).id == q.id                                  # (the quick pass's pictures, not none)
    st = c.get(f"/api/project/denoise/state?job={mc.name}").json()
    assert st["full"]["status"] == "cleared" and st["full"]["cleared"] and st["shown"] == q.name
    r = c.post("/api/project/denoise/start", json={"job": mc.name}).json()
    assert r == dict(job=full.name, made=False, status="cleared")
    ran = []
    monkeypatch.setattr(clearing, "run_again", lambda prj, ref, log=None, **k: ran.append(ref) or
                        dict(queued=[prj.job(ref).name]))
    r = c.post("/api/project/denoise/start", json={"job": mc.name, "again": True}).json()
    assert ran == [full.id] and r["job"] == full.name and r["resumed"]
    assert len(denoise_api_jobs(p, mc)) == 2


def test_the_full_models_pictures_show_as_it_makes_them(tmp_path, monkeypatch):
    """The full job's first picture flips the viewers to it (summary pictures, written once in the apply loop), not the
    end of its first batch; and a micrograph the full job has made shows its picture even while the selection is
    still the quick pass's (state src, micraw src)."""
    from test_denoise_ui import _client
    monkeypatch.setattr(dn, "GENERAL_FILE", _small_general(tmp_path, APIX))
    p, mc = _project(tmp_path)
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api_jobs(p, mc)
    p.update_params(q, apix_a=APIX, steps=30, patch_px=64, batch=4)
    dn.run_denoise(p, p.job(q.id), log=lambda *a: None)
    p.update_params(p.job(full.id), **dict(SMALL, start="scratch"))
    seen = []
    real = dn._refresh

    def at_batch_end(project, job, n, times):            # (before the batch's summary: who the viewers show)
        seen.append((dn.latest_for(p, mc).id, project.summary_of(job).get("denoised")))
        return real(project, job, n, times)
    monkeypatch.setattr(dn, "_refresh", at_batch_end)
    p.set_status(p.job(full.id), "running", {})
    dn.run_denoise(p, p.job(full.id), log=lambda *a: None)
    assert seen and seen[0] == (full.id, None)
    # per micrograph: the selection still the quick pass's, this micrograph made by the full job
    p.write_summary(p.job(full.id), {})
    p.set_status(p.job(full.id), "running", {})
    stem = p.movie(int(p.movies()["id"][0]))["stem"]
    assert dn.latest_for(p, mc).id == q.id
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stem}").json()
    assert st["src"] == full.name and st["shown"] == full.name


def test_follow_min_is_1_when_nothing_is_trained(tmp_path):
    """A Denoise that trains nothing (another job's network, or its own from an earlier run) starts beside a running
    input at its first micrograph."""
    from celeris import jobs
    p, mc = _project(tmp_path)
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), {})
    assert dn.follow_min(j) == dn.DEFAULT_TRAIN_2D
    open(os.path.join(j.path, dn.NET_FILE), "wb").close()                  # (resumed: its own network)
    assert dn.follow_min(p.job(j.id)) == 1
    p.set_status(p.job(j.id), "finished", {})
    j2 = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), dict(network=j.id))
    assert dn.follow_min(j2) == 1


def test_want_asks_the_full_model_for_a_micrograph_showing_a_quick_picture(tmp_path):
    """/denoise/want writes the request to every working job that has not made the micrograph - the full model too where
    the quick pass's picture shows."""
    from test_denoise_ui import _client
    p, mc = _project(tmp_path)
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api_jobs(p, mc)
    stems = [p.movie(int(m))["stem"] for m in p.movies()["id"]]
    os.makedirs(os.path.join(q.data_path, "Preview"), exist_ok=True)
    open(os.path.join(q.data_path, "Preview", stems[0] + ".png"), "wb").close()
    p.set_status(p.job(q.id), "running", {})
    w = c.post("/api/project/denoise/want", json={"job": mc.name, "stems": [stems[0], stems[1]]}).json()
    assert w["ok"] and w["stems"] == [stems[0], stems[1]]
    with open(os.path.join(full.data_path, dn.WANT_FILE), encoding="utf-8") as f:
        assert json.load(f)["stems"] == [stems[0], stems[1]]
    with open(os.path.join(q.data_path, dn.WANT_FILE), encoding="utf-8") as f:
        assert json.load(f)["stems"] == [stems[1]]

