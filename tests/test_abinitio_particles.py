# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ab initio from particles alone (sgd3d.py, InitialModel start "particles") on a simulated stack with a known answer.

An asymmetric object is projected at random orientations with CTF, shifts of up to 8 % of the diameter (nothing has
centred them) and noise, stored white (as Extract writes it: a stack is never guessed dark) and with two copies of some
particles (duplicates). The job takes the Extract job directly, with no 2D run: the orientations must agree with the true
ones up to one global rotation (either hand), the map must be white and match the truth, every downstream key must be
there as after a start from 2D classes, and a later Refine3D must read its poses. Seeds and a two-model run too. ~1 min.

    pytest -q tests/test_abinitio_particles.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu, jobs, sgd3d
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs
from celeris.maputil import read_mrc

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE, DIAM, DUP = 64, 4.0, 3000, 1.5, 180.0, 400
# the tests that are not about the band or the shift range keep the standard band and a tenth of the mask as shift
# range: band auto and the range for picks nothing aligned (a quarter of the mask) made this file 4.9x slower
# (positivity 29 -> 446 s, extract 29 -> 345 s on an RTX 4500 Ada); test_band_high_job_default_route runs band auto
PINNED = dict(band="standard", sgd_shift_a=0.1 * DIAM)
DEFOCUS = (12000.0, 16000.0, 20000.0, 24000.0)


def _object(b, n=14, seed=7):
    """Blobs of different sizes and weights, no symmetry (the object of test_abinitio)."""
    r_ = np.random.default_rng(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for _ in range(n):
        p, s, a = r_.uniform(-13, 13, 3), r_.uniform(1.8, 3.5), r_.uniform(0.6, 1.2)
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


def _consistency(A_est, A_true):
    """Largest fraction of particles whose orientation error is one common rotation (within 10 deg), either hand."""
    M = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    best = 0.0
    for Ae in (A_est, M @ A_est @ M):
        Q = Ae.transpose(1, 2) @ A_true
        for G in Q[torch.randperm(len(Q), generator=torch.Generator().manual_seed(0))[:200]]:
            tr = (G.T[None] @ Q).diagonal(dim1=-2, dim2=-1).sum(-1)
            d = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
            best = max(best, float((d < 10).float().mean()))
    return best


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("sgd3d")
    g = torch.Generator().manual_seed(5)
    truth = _object(BOX)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    A[N - DUP:] = A[:DUP]                        # the last particles of each micrograph are its first ones picked twice
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * 0.08 * DIAM
    t[N - DUP:] = t[:DUP]
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    c = ctf_2d(ctf_p.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None].to(dev) + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    x = torch.fft.irfft2(V.project(A.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    x = x / float(x.std())                       # protein white, as Extract writes it
    x = (x + NOISE * torch.randn(x.shape, generator=g)).numpy()
    x[N - DUP:] = x[:DUP]

    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=140.0),
                     [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 300.0 * (k % 40), 300.0 + 300.0 * (k // 40)], 1)
        xy[-DUP // len(DEFOCUS):] = xy[:DUP // len(DEFOCUS)]
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    return dict(prj=prj, ex=ex, A=A, uid=uid)


def test_extract_job_directly(sim):
    prj, ex = sim["prj"], sim["ex"]
    s = jobs.InitialModelSettings(**PINNED, diameter_a=DIAM, max_res_a=8.0, seed=0)
    j = jobs.initial_model_job(prj, ex, s)
    assert j.params["start"] == "particles" and j.params["class2d"] == ex.id
    summ = jobs.run_initial_model(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    assert j.status == "finished" and summ["start"] == "particles" and summ["particles_input"] == N
    assert summ["duplicates_removed"] > 0.9 * DUP and summ["particles"] == N - summ["duplicates_removed"]
    for k in ("particles_used", "resolution_a", "resolution_solvent_mask_a", "resolution_unmasked_a", "map"):
        assert k in summ
    t = prj.table(j, "particles").read()
    row = np.searchsorted(sim["uid"][np.argsort(sim["uid"])], t["uid"])
    A_est = ab.euler_to_matrix(*(torch.as_tensor(t[k]) for k in ("rot", "tilt", "psi")))
    assert _consistency(A_est, sim["A"][np.argsort(sim["uid"])][row]) > 0.75
    assert "half" in t
    # protein white (a project's stack is taken as written, never guessed): most of the density inside the map is positive
    m = read_mrc(j.find("map.mrc"))[0]
    assert m[np.abs(m) > 0.2 * np.abs(m).max()].mean() > 0
    assert prj.job(j.id).params["contrast_inverted"] is False
    for f in ("fsc.png", "views.png", "map_views.png", "reprojections.png"):
        assert j.find(f), f
    assert prj.aligned_particles(j).id == ex.id
    assert summ["resolution_solvent_mask_a"] < 20.0
    # a refinement takes its poses and its map
    r = jobs.refine3d_job(prj, ex, j, j, jobs.Refine3DSettings(sym="C1", n_iter=2, diameter_a=DIAM, max_res_a=8.0),
                          label="after")
    assert jobs.run_refine3d(prj, r, log=lambda *a: None)["particles"] > 0.7 * N


def test_refine_from_map_alone_keeps_candidates(sim, tmp_path, monkeypatch):
    """A Refine3D from a map alone (no poses) with the global search's best hypotheses polished
    (abinitio.MAP_START_TOPK): every particle gets a pose, and the poses are the true ones up to one rotation."""
    from celeris.maputil import write_mrc
    prj, ex = sim["prj"], sim["ex"]
    path = str(tmp_path / "truth.mrc")
    write_mrc(path, _object(BOX).numpy(), APIX)
    monkeypatch.setattr(ab, "MAP_START_TOPK", 8)
    r = jobs.refine3d_job(prj, ex, None, None, jobs.Refine3DSettings(sym="C1", n_iter=2, diameter_a=DIAM, max_res_a=8.0,
                                                                     reference_map=path), label="from_map")
    assert jobs.run_refine3d(prj, r, log=lambda *a: None)["particles"] > 0.7 * N
    t = prj.table(prj.job(r.id), "particles").read()
    row = np.searchsorted(sim["uid"][np.argsort(sim["uid"])], t["uid"])
    A_est = ab.euler_to_matrix(*(torch.as_tensor(t[k]) for k in ("rot", "tilt", "psi")))
    assert _consistency(A_est, sim["A"][np.argsort(sim["uid"])][row]) > 0.75


def test_refine_from_particles_alone(sim):
    """A Refine3D straight on the Extract job (no poses, no reference): a start map ab initio from the particles, then a
    full pose search of every particle; the poses are the true ones up to one rotation, the start map is in the job."""
    prj, ex = sim["prj"], sim["ex"]
    r = jobs.refine3d_job(prj, ex, None, None, jobs.Refine3DSettings(sym="C1", n_iter=2, diameter_a=DIAM, max_res_a=8.0,
                                                                     start_particles=2000), label="from_particles")
    summ = jobs.run_refine3d(prj, r, log=lambda *a: None)
    r = prj.job(r.id)
    assert summ["particles"] > 0.7 * N and summ["start"] == "ab initio from the particles"
    assert r.find("start_abinitio.mrc") and any("hand is arbitrary" in w for w in summ.get("warnings", []))
    assert summ["validation"]["start"]["kind"] == "abinitio_same_particles"
    t = prj.table(r, "particles").read()
    row = np.searchsorted(sim["uid"][np.argsort(sim["uid"])], t["uid"])
    A_est = ab.euler_to_matrix(*(torch.as_tensor(t[k]) for k in ("rot", "tilt", "psi")))
    assert _consistency(A_est, sim["A"][np.argsort(sim["uid"])][row]) > 0.75


def test_seeds_find_the_fold(sim):
    """Three seeds of the SGD and refinement, on the loaded stack: right orientations in all of them, either hand."""
    from celeris.session import Session
    from celeris.export import job_source
    prj, ex = sim["prj"], sim["ex"]
    src = job_source(ex.path)
    uid = src.parts["celUid"].to_numpy(np.int64)
    ref = np.argsort(sim["uid"])
    truth_of = np.searchsorted(sim["uid"][ref], uid)
    ses = Session(ex.path + "_ses", log=lambda *a: None)
    ses.load(src, diameter=DIAM, max_res=8.0, gpus="auto", image_mask_a=-1.0, nyquist_margin=1.0)
    ses.clf._wait_loaded(ses.clf.N)
    ok = []
    for seed in (1, 2, 3):
        d = ex.path + f"_s{seed}"
        sgd3d.run_particles(ses.clf, d, ab.AbinitioParams(seed=seed), log=lambda *a: None)
        with np.load(d + "/poses.npz") as z:
            A_est = ab.euler_to_matrix(*(torch.as_tensor(z[k]) for k in ("rot", "tilt", "psi")))
            ok.append(_consistency(A_est, sim["A"][ref][truth_of[z["idx"]]]))
    assert min(ok) > 0.7, ok


def test_two_models_each_from_a_random_start(sim, tmp_path):
    prj, ex = sim["prj"], sim["ex"]
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(**PINNED, diameter_a=DIAM, max_res_a=8.0, n_models=2,
                                                                  sgd_rounds=20))
    summ = jobs.run_initial_model(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    assert summ["start"] == "particles" and summ["classes"] == 2 and len(summ["class_table"]) == 2
    assert j.find("class01_map.mrc") and j.find("class02_map.mrc")


def test_unknown_seeds_refused(sim):
    prj, ex = sim["prj"], sim["ex"]
    with pytest.raises(ValueError, match="independent or consensus"):
        jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(n_models=2, seeds="together"))


def test_max_particles_and_start_rules(sim):
    prj, ex = sim["prj"], sim["ex"]
    with pytest.raises(ValueError, match="no 2D classes"):
        jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(start="classes"))
    logs = []
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(**PINNED, diameter_a=DIAM, max_res_a=8.0, max_particles=800,
                                                                  sgd_rounds=6))
    summ = jobs.run_initial_model(prj, j, log=logs.append)
    assert summ["particles_input"] == N and summ["particles"] <= 800
    assert any("at random" in str(x) for x in logs)


def test_sgd_runs_with_one_pose_per_particle(sim, monkeypatch):
    """topk 1 (CELERIS_SGD): global_search returns one pose per particle without a k axis; the SGD gives it one (it
    raised IndexError in the posterior softmax without it)."""
    import json
    monkeypatch.setenv("CELERIS_SGD", json.dumps({"topk": 1}))
    prj, ex = sim["prj"], sim["ex"]
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(**PINNED, diameter_a=DIAM, max_res_a=8.0, max_particles=800,
                                                                  sgd_rounds=6, sgd_starts=1))
    summ = jobs.run_initial_model(prj, j, log=lambda *a: None)
    assert summ["particles"] <= 800


def test_random_start_is_inside_the_sphere():
    v = sgd3d.random_blobs(32, 12.0, 0, "cpu")
    c = torch.arange(32.0) - 16
    rr = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    assert v[rr > 16].sum() < 0.05 * v.sum()
    assert not torch.equal(v, sgd3d.random_blobs(32, 12.0, 1, "cpu"))
    assert 1 < len(sgd3d.shift_grid(10, 3)) < 50 and (sgd3d.shift_grid(10, 3).norm(dim=1) <= 10.001).all()


def test_positivity_clamp_only_where_asked(sim, monkeypatch):
    """sgd_positive: the share of the first SGD rounds whose batch map is clamped to >= 0 - a tenth by default
    (on noisy data a longer clamp pulls a right start to a round blob), half of them in a job made before
    (settings version 1, migrate), none at 0."""
    from types import SimpleNamespace
    from celeris.jobspec import settings_of
    assert jobs.InitialModelSettings().sgd_positive == 0.1
    old = settings_of(SimpleNamespace(params=dict(start="particles", settings_version=1)), jobs.InitialModelSettings)
    assert old.sgd_positive == 0.5
    new = settings_of(SimpleNamespace(params=dict(start="particles", sgd_positive=0.25, settings_version=2)),
                      jobs.InitialModelSettings)
    assert new.sgd_positive == 0.25
    calls = []
    real = ab._real_space_constraints
    monkeypatch.setattr(ab, "_real_space_constraints",
                        lambda v, m, positive, center: (calls.append(bool(positive)), real(v, m, positive, center))[1])
    prj, ex = sim["prj"], sim["ex"]
    for share, want in ((0.0, [False] * 10), (0.1, [True] + [False] * 9), (0.5, [True] * 5 + [False] * 5)):
        calls.clear()
        j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(**PINNED, diameter_a=DIAM, max_res_a=8.0, max_particles=800,
                                                                      sgd_rounds=10, sgd_starts=1, sgd_positive=share))
        jobs.run_initial_model(prj, j, log=lambda *a: None)
        assert calls[:10] == want, (share, calls)


def test_start_budget_is_reported(monkeypatch):
    """Random starts asked for vs run (sgd3d._best_of_starts.last, the summary's "starts"): below 2 x holdout particles
    one start runs on all of them and nothing is chosen - said in the log and the record, not silently (three
    starts asked for on 3,999 particles once ran one without a word)."""
    runs = []
    monkeypatch.setattr(sgd3d, "sgd_from_random", lambda clf, idx, sym, rs, seed, **kw: (runs.append(len(idx)), len(runs))[1])
    monkeypatch.setattr(sgd3d, "_heldout_fit", lambda clf, held, V, rs, **kw: {1: 1.0, 2: 3.0, 3: 2.0}[V])
    rs = sgd3d.RandomStart(n_starts=3)
    said = []
    for n, executed, train in ((3000, 1, 3000), (3999, 1, 3999), (4000, 3, 2000), (10000, 3, 8000)):
        runs.clear(), said.clear()
        V = sgd3d._best_of_starts(None, torch.arange(n), "C1", rs, 0, log=said.append)
        rec = sgd3d._best_of_starts.last
        assert rec["requested"] == 3 and rec["executed"] == executed == len(runs) and set(runs) == {train}
        assert rec["selection"] == (executed > 1)
        if executed == 1:
            assert "3 random starts asked for, 1 run" in said[0] and rec["reason"]
        else:
            assert V == 2 and rec["chosen"] == 2 and rec["fits"] == [1.0, 3.0, 2.0] and rec["holdout"] == 2000
    sgd3d._best_of_starts(None, torch.arange(100), "C1", sgd3d.RandomStart(n_starts=1), 0, log=said.append)
    assert sgd3d._best_of_starts.last["requested"] == 1 and "reason" not in sgd3d._best_of_starts.last


def test_auto_start_is_particles_and_old_jobs_keep_classes():
    """start "auto" means the particles since settings version 3 (the EMPIAR panel, InitialModelSettings.start);
    a job made before, whose "auto" meant the 2D classes of its input, keeps them (migrate), and one stored as
    "particles" stays so."""
    from types import SimpleNamespace
    from celeris.jobspec import settings_of, version_of
    assert version_of(jobs.InitialModelSettings) >= 3 and jobs.InitialModelSettings().start == "auto"
    for stored, want in ((dict(settings_version=2), "classes"), (dict(start="auto", settings_version=2), "classes"),
                         (dict(start="particles", settings_version=2), "particles"),
                         (dict(start="auto", settings_version=3), "auto")):
        assert settings_of(SimpleNamespace(params=stored), jobs.InitialModelSettings).start == want, stored


def test_sgd_centring_modes_and_shift_offset():
    """sgd_center "mass" (each batch map rolled to its centre of mass) stays the default; "shift" (the map kept at the
    particles' centres) is opt-in and C1 / Cn only. _shift_offset inverts t = -(A d)_xy."""
    from celeris.jobspec import version_of
    assert version_of(jobs.InitialModelSettings) >= 3 and jobs.InitialModelSettings().sgd_center == "mass"
    assert sgd3d.centring("shift") == dict(center=False, center_shift=True)
    assert sgd3d.centring("shift", "C8") == dict(center=False, center_shift=True)
    assert sgd3d.centring("shift", "D7") == sgd3d.centring("mass") == dict(center=True, center_shift=False)
    assert sgd3d.centring("none", "O") == dict(center=False, center_shift=False)
    rs = sgd3d.RandomStart()
    assert rs.center and not rs.center_shift
    g = torch.Generator().manual_seed(0)
    A = ab.euler_to_matrix(torch.rand(400, generator=g) * 360, torch.rand(400, generator=g) * 180,
                           torch.rand(400, generator=g) * 360)
    d = torch.tensor([3.0, -2.0, 5.0])
    t = -(A @ d)[:, :2]
    w = torch.ones(400, 1)
    assert torch.allclose(sgd3d._shift_offset(A[:, None], t[:, None], w, "C1"), d, atol=1e-4)
    dz = sgd3d._shift_offset(A[:, None], t[:, None], w, "C4")          # Cn: the axis component only
    assert abs(float(dz[0])) < 1e-6 and abs(float(dz[1])) < 1e-6 and abs(float(dz[2]) - 5.0) < 1.0
    assert float(sgd3d._shift_offset(A[:, None], t[:, None], w, "D2").abs().sum()) == 0.0


def test_saved_start_carried_through(sim):
    """Diagnostics for the start choice (RandomStart save_starts / start_map): every random start's map is written, the
    held-out particles' view coverage is recorded per start, and a saved start read back replaces the random starts and
    is carried through the rest of the run on its own (the fold found again)."""
    import os
    from celeris.session import Session
    from celeris.export import job_source
    prj, ex = sim["prj"], sim["ex"]
    src = job_source(ex.path)
    uid = src.parts["celUid"].to_numpy(np.int64)
    ref = np.argsort(sim["uid"])
    truth_of = np.searchsorted(sim["uid"][ref], uid)
    ses = Session(ex.path + "_ses_starts", log=lambda *a: None)
    ses.load(src, diameter=DIAM, max_res=8.0, gpus="auto", image_mask_a=-1.0, nyquist_margin=1.0)
    ses.clf._wait_loaded(ses.clf.N)
    d = ex.path + "_starts"
    rs = sgd3d.RandomStart(n_starts=2, holdout=600, save_starts=True)
    sgd3d.run_particles(ses.clf, d, ab.AbinitioParams(seed=1), rs=rs, log=lambda *a: None)
    rec = sgd3d._best_of_starts.last
    assert rec["executed"] == 2 and len(rec["views"]) == 2 and 0 < rec["views"][0]["occupied"] <= 1
    assert all(os.path.exists(f"{d}/sgd_start_{k}.mrc") for k in (1, 2))
    d2 = ex.path + "_start2"
    sgd3d.run_particles(ses.clf, d2, ab.AbinitioParams(seed=1), rs=sgd3d.RandomStart(start_map=f"{d}/sgd_start_2.mrc"),
                        log=lambda *a: None)
    assert sgd3d._best_of_starts.last["start_map"] == "sgd_start_2.mrc"
    m1, _ = read_mrc(f"{d}/sgd_start_2.mrc")
    m2, _ = read_mrc(f"{d2}/sgd_start.mrc")
    assert np.allclose(m1, m2, atol=1e-5 * float(np.abs(m1).max()))       # the saved start itself, not a new SGD
    with np.load(d2 + "/poses.npz") as z:
        A_est = ab.euler_to_matrix(*(torch.as_tensor(z[k]) for k in ("rot", "tilt", "psi")))
        assert _consistency(A_est, sim["A"][ref][truth_of[z["idx"]]]) > 0.7


def test_gold_standard_halves_from_the_start(sim):
    """RandomStart.split_a: two SGD maps from one random start, each from its own half set, equal only in the band
    coarser than split_a; the stop rule ends the extra rounds; every particle is placed in its own half's map and the
    refinement keeps that split (index parity); the fold is right."""
    from celeris.session import Session
    from celeris.export import job_source
    prj, ex = sim["prj"], sim["ex"]
    src = job_source(ex.path)
    uid = src.parts["celUid"].to_numpy(np.int64)
    ref = np.argsort(sim["uid"])
    truth_of = np.searchsorted(sim["uid"][ref], uid)
    ses = Session(ex.path + "_gold", log=lambda *a: None)
    ses.load(src, diameter=DIAM, max_res=8.0, gpus="auto", image_mask_a=-1.0, nyquist_margin=1.0)
    clf = ses.clf
    clf._wait_loaded(clf.N)
    rs = sgd3d.RandomStart(rounds=16, res_end=10.0, split_a=20.0, sums=0.9, extra_rounds=6, patience=2)
    V = sgd3d.sgd_from_random(clf, torch.arange(clf.N), "C1", rs, seed=1, log=lambda *a: None)
    h0, h1 = V.halves
    low = sgd3d._low_band(h0, clf.box_a, 20.0)
    assert torch.allclose(h0.ft[:, low], h1.ft[:, low])                      # the shared band
    assert not torch.allclose(h0.ft[:, ~low], h1.ft[:, ~low], atol=1e-6)      # each half's own data above it
    rec = V.halves_record
    assert rec["split_a"] == 20.0 and 16 <= rec["rounds"] <= 22 and rec["fsc0143_a"] > 0
    d = ex.path + "_gold_run"
    logs = []
    summ = sgd3d.run_particles(clf, d, ab.AbinitioParams(seed=1), rs, log=logs.append)
    assert summ["sgd_halves"]["split_a"] == 20.0
    assert 0 < summ["sgd_res_a"] <= 10.0 + 1e-6     # the finest detail the poses saw (InitialModel's validation record)
    with np.load(d + "/poses.npz") as z:
        idx = z["idx"]
        assert np.array_equal(ab.refine_particles.last_half.numpy(), idx % 2)  # the SGD's split, kept
        A_est = ab.euler_to_matrix(*(torch.as_tensor(z[k]) for k in ("rot", "tilt", "psi")))
    assert _consistency(A_est, sim["A"][ref][truth_of[idx]]) > 0.7
    assert any("gold-standard halves" in str(x) for x in logs)


def test_gold_standard_halves_through_the_symmetric_stage(sim, monkeypatch):
    """A Cn run with split_a: the C1 stage's two half maps are turned into the group's frame each on its own and the
    stage with the group goes on from them (sgd_from_random init=(h0, h1)), so the halves never share more than the band
    coarser than split_a (the run's map need not be right: the object has no symmetry)."""
    from celeris.session import Session
    from celeris.export import job_source
    ex = sim["ex"]
    ses = Session(ex.path + "_gold_c2", log=lambda *a: None)
    ses.load(job_source(ex.path), diameter=DIAM, max_res=8.0, gpus="auto", image_mask_a=-1.0, nyquist_margin=1.0)
    clf = ses.clf
    clf._wait_loaded(clf.N)
    inits = []
    real = sgd3d.sgd_from_random

    def spy(*a, **k):
        inits.append(k.get("init"))
        return real(*a, **k)
    monkeypatch.setattr(sgd3d, "sgd_from_random", spy)
    rs = sgd3d.RandomStart(rounds=8, res_end=12.0, split_a=20.0, sums=0.9, extra_rounds=2, patience=1)
    logs = []
    summ = sgd3d.run_particles(clf, ex.path + "_gold_c2_run", ab.AbinitioParams(seed=2, sym="C2"), rs, log=logs.append)
    assert isinstance(inits[-1], tuple) and len(inits[-1]) == 2 and not torch.equal(inits[-1][0], inits[-1][1])
    assert summ["sgd_halves"]["split_a"] == 20.0
    assert not any("no gold-standard halves" in str(x) for x in logs)


def test_fold_stage_first(sim, monkeypatch):
    """RandomStart.fold (InitialModel band high): the fold stage's SGD runs from the random start, on its own schedule
    and without a fold of its own, and the SGD of rs goes on from its map; with split_a each half from its own fold
    half, so the halves still share only the band coarser than split_a."""
    from celeris.session import Session
    from celeris.export import job_source
    ex = sim["ex"]
    ses = Session(ex.path + "_fold", log=lambda *a: None)
    ses.load(job_source(ex.path), diameter=DIAM, max_res=8.0, gpus="auto", image_mask_a=-1.0, nyquist_margin=1.0)
    clf = ses.clf
    clf._wait_loaded(clf.N)
    calls = []
    real = sgd3d.sgd_from_random

    def spy(clf_, idx_, sym_, rs_, *a, **k):
        calls.append(rs_)
        return real(clf_, idx_, sym_, rs_, *a, **k)
    monkeypatch.setattr(sgd3d, "sgd_from_random", spy)
    fold = sgd3d.RandomStart(rounds=8, res_end=14.0)
    rs = sgd3d.RandomStart(rounds=8, res_start=12.0, res_end=10.0, fold=fold, split_a=20.0, sums=0.9)
    logs = []
    V = real(clf, torch.arange(clf.N), "C1", rs, seed=1, log=logs.append)
    assert [c.res_end for c in calls] == [14.0] and calls[0].fold is None and calls[0].split_a == 20.0
    assert any("from the fold stage's map" in str(x) for x in logs)
    assert any(" fold round 8/8" in str(x) for x in logs)
    h0, h1 = V.halves
    low = sgd3d._low_band(h0, clf.box_a, 20.0)
    assert torch.allclose(h0.ft[:, low], h1.ft[:, low])
    assert not torch.allclose(h0.ft[:, ~low], h1.ft[:, ~low], atol=1e-6)


def test_local_shifts_and_stop_on_half_sums(sim):
    """RandomStart.local_shift_a: after the fold stage every particle's shift is found once and the rounds search only
    that far about each particle's last shift; stop_sums ends the extra rounds when the one map's half sums stop
    improving. The fold is still right."""
    from celeris.session import Session
    from celeris.export import job_source
    ex = sim["ex"]
    src = job_source(ex.path)
    uid = src.parts["celUid"].to_numpy(np.int64)
    ref = np.argsort(sim["uid"])
    truth_of = np.searchsorted(sim["uid"][ref], uid)
    ses = Session(ex.path + "_local", log=lambda *a: None)
    ses.load(src, diameter=DIAM, max_res=8.0, gpus="auto", image_mask_a=-1.0, nyquist_margin=1.0)
    clf = ses.clf
    clf._wait_loaded(clf.N)
    fold = sgd3d.RandomStart(rounds=16, res_end=14.0)
    rs = sgd3d.RandomStart(rounds=8, res_start=12.0, res_end=10.0, fold=fold, sums=0.9, extra_rounds=12, patience=2,
                           local_shift_a=8.0, stop_sums=True)
    d = ex.path + "_local_run"
    logs = []
    sgd3d.run_particles(clf, d, ab.AbinitioParams(seed=1), rs, log=logs.append)
    assert any("every particle's shift found in the fold stage's map" in str(x) for x in logs)
    stops = [str(x) for x in logs if "stopped after round" in str(x)]
    assert all("half sets' FSC" in x for x in stops)
    with np.load(d + "/poses.npz") as z:
        idx = z["idx"]
        A_est = ab.euler_to_matrix(*(torch.as_tensor(z[k]) for k in ("rot", "tilt", "psi")))
    assert _consistency(A_est, sim["A"][ref][truth_of[idx]]) > 0.7


def test_band_high_job_default_route(sim, monkeypatch):
    """InitialModel band high through the job, its default route (one map, no half-set SGD): the fold stage's SGD from
    the random start, then the high band's from its map with decayed Fourier sums of both half sets' batches, coarse to
    fine searches, HIGH_EXTRA rounds more and a coarse-to-fine placement; the job loads the particles to the band's own
    resolution, aligns without the circle and starts the refinement at the placement's resolution without global
    searches. Its validation record measures the shared band from what ran (sgd_res_a, refine_res_start_a in the
    summary), not from the 10 A sgd_res_end_a band high overrides nor the 15 A AbinitioParams default."""
    from celeris import validation as vl
    prj, ex = sim["prj"], sim["ex"]
    monkeypatch.setattr(sgd3d, "HIGH_EXTRA", 3)             # (the route, not its numbers)
    seen = dict(rs=[], sums=[], c2f=[], max_res=[])
    real_sgd, real_sums, real_c2f = sgd3d.sgd_from_random, sgd3d._decayed_sums, sgd3d._search_c2f
    real_run, real_ses = sgd3d.run_particles, jobs.session_3d

    def sgd(clf_, idx_, sym_, rs_, *a, **k):
        seen["rs"].append(rs_)
        return real_sgd(clf_, idx_, sym_, rs_, *a, **k)

    def sums(S, Vbs, decay, total=True):
        seen["sums"].append(total)
        return real_sums(S, Vbs, decay, total)

    def c2f(clf_, j_, V_, res_, sigma2_, rs_, r_s_, ops_, topk_, max_hyp_, *a, **k):
        seen["c2f"].append((topk_, max_hyp_))
        return real_c2f(clf_, j_, V_, res_, sigma2_, rs_, r_s_, ops_, topk_, max_hyp_, *a, **k)

    def run(clf_, out_, prm_, rs_, **k):
        seen.update(circle=clf_.align_circle, prm=prm_, top=rs_)
        return real_run(clf_, out_, prm_, rs_, **k)

    def ses3d(project, job, src, diameter_a, max_res_a, *a, **k):
        seen["max_res"].append(max_res_a)
        return real_ses(project, job, src, diameter_a, max_res_a, *a, **k)
    monkeypatch.setattr(sgd3d, "sgd_from_random", sgd)
    monkeypatch.setattr(sgd3d, "_decayed_sums", sums)
    monkeypatch.setattr(sgd3d, "_search_c2f", c2f)
    monkeypatch.setattr(sgd3d, "run_particles", run)
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    for _mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", ses3d)
    # band auto: a 180 A mask is a small particle (sgd3d.BAND_HIGH_MASK_A), so the job takes the high band itself
    s = jobs.InitialModelSettings(diameter_a=DIAM, seed=0, sgd_rounds=12, sgd_starts=1, sgd_shift_a=PINNED["sgd_shift_a"])
    assert s.band == "auto"
    j = jobs.initial_model_job(prj, ex, s, label="band_high")
    logs = []
    summ = jobs.run_initial_model(prj, j, log=logs.append)
    assert prj.job(j.id).status == "finished" and summ["band"] == "high" and "small particle" in summ["band_auto"]
    top = seen["top"]
    _, _, load = sgd3d.band_settings("high", top.fold, apix=APIX)
    # the wiring: no alignment circle, particles loaded to the band's resolution, refinement from the placement's
    assert seen["circle"] == 0.0 and seen["max_res"] == [pytest.approx(load)]
    assert seen["prm"].res_start == pytest.approx(top.place_res) and seen["prm"].global_iters == 0
    # the route: the fold stage first (standard band, no fold of its own), then the high band from its map
    high_rs, fold_rs = seen["rs"]                    # (the fold stage runs inside the high band's call)
    assert fold_rs.fold is None and fold_rs.res_end == sgd3d.FOLD_RES and fold_rs.sums == 0 and fold_rs.coarse == 0
    assert high_rs.fold is not None and high_rs.sums == sgd3d.HIGH_SUMS and high_rs.split_a == 0
    assert high_rs.coarse > 0 and high_rs.extra_rounds == 3 and high_rs.freq_linear
    assert any("from the fold stage's map" in str(x) for x in logs)
    assert any(f"/{12 + 3}: " in str(x) and " fold " not in str(x) for x in logs)     # the extra rounds ran
    assert seen["sums"] and all(seen["sums"])                    # decayed sums, the halves' total (not gold)
    assert any(k == high_rs.topk > 1 for k, _ in seen["c2f"])        # coarse to fine in the SGD's last fifth (soft
    assert any(k == 1 and h == high_rs.place_hyp for k, h in seen["c2f"])        # poses) and in the placement (one)
    # the validation record: the band the halves really shared
    assert summ["sgd_res_a"] == pytest.approx(top.res_end, abs=0.01)       # 9.6 A at 4 A/px, not sgd_res_end_a's 10
    assert summ["refine_res_start_a"] == pytest.approx(top.place_res, abs=0.01)
    rec = summ["validation"]
    lim = {d["what"]: d["limit_a"] for d in rec["shared"]}
    assert lim["both halves started from one map"] == pytest.approx(
        vl.align_limit_a(BOX * APIX, summ["refine_res_start_a"]), abs=0.01)
    assert lim["poses from the stage before the halves were split"] == pytest.approx(summ["sgd_res_a"], abs=0.01)
    assert rec["shared_reference_a"] == pytest.approx(min(lim.values()), abs=0.01)
    assert summ.get("resolution_not_a_test")        # (Nyquist 8 A lies inside the 7.6 A band the halves shared)


def test_third_start_only_when_the_first_two_disagree(monkeypatch):
    """RandomStart.start_agree: two starts whose maps agree at least that much end the starts (the mean of the two is
    the result); below it the third runs; 0 runs every start."""
    import types
    from celeris import voltools
    runs = []

    class Fake:
        b = 8

        def __init__(self, n):
            self.n = n

        def real(self):
            return torch.full((2, 2, 2), float(self.n))

    monkeypatch.setattr(sgd3d, "sgd_from_random", lambda clf, idx, sym, rs, seed, **kw: (runs.append(1), Fake(len(runs)))[1])
    monkeypatch.setattr(sgd3d, "_heldout_fit", lambda clf, held, V, rs, **kw: float(V.n))
    monkeypatch.setattr(sgd3d, "_agreement_choice", lambda Vs, apix, **kw: (Vs[0], dict(chosen="x")))
    cc = {"v": 0.9}
    monkeypatch.setattr(voltools, "align_maps", lambda *a, **k: dict(score=cc["v"]))
    clf = types.SimpleNamespace(box_a=100.0)
    said = []
    for agree, c, want in ((0.8, 0.9, 2), (0.8, 0.5, 3), (0.0, 0.9, 3)):
        runs.clear(), said.clear()
        cc["v"] = c
        sgd3d._best_of_starts(clf, torch.arange(10000), "C1", sgd3d.RandomStart(n_starts=3, start_agree=agree), 0,
                              log=said.append)
        rec = sgd3d._best_of_starts.last
        assert len(runs) == want == rec["executed"] and len(rec["fits"]) == want
        assert ("not run" in " ".join(map(str, said))) == (want == 2)
