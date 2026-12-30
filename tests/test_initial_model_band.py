# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""InitialModel `band` (sgd3d.band_settings): the standard band is the SGD as before, the high band's schedule, load,
placement and refinement start, the settings migration, the refusals (a class start, several models, a max_res_a
coarser than the band) and the job's wiring (_initial_model_from_particles on a small project, the session and the run
stubbed: the load resolution, the alignment circle, AbinitioParams). CPU only, no images read. The high route itself, run
through the job, is tests/test_abinitio_particles.py::test_band_high_job_default_route (GPU).

    CELERIS_DEVICE=cpu pytest -q tests/test_initial_model_band.py
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, sgd3d
from celeris.jobspec import settings_of, version_of


def test_settings_version_and_migrate():
    assert version_of(jobs.InitialModelSettings) == 5 and jobs.InitialModelSettings().band == "auto"   # (band auto:
    # tests/test_initial_model_route.py)
    old = settings_of(SimpleNamespace(params=dict(settings_version=4, start="particles")), jobs.InitialModelSettings)
    assert old.band == "standard"
    kept = settings_of(SimpleNamespace(params=dict(settings_version=5, band="high")), jobs.InitialModelSettings)
    assert kept.band == "high"


def test_standard_band_changes_nothing():
    rs = sgd3d.RandomStart(res_end=10.0, positive=0.1)
    out, prm, load = sgd3d.band_settings("standard", rs, apix=1.1)
    assert out == rs and prm == {} and load == 0.0
    assert not out.freq_linear and out.place_res == 0.0 and out.place_hyp == 2e4


def test_high_band_settings():
    rs = sgd3d.RandomStart(res_start=0.0, res_end=10.0, positive=0.1, center=True)
    out, prm, load = sgd3d.band_settings("high", rs, apix=1.117)
    assert (out.res_start, out.res_end) == sgd3d.HIGH_RES == (5.0, 3.5)
    assert out.freq_linear and out.center and out.positive == 0.1           # centring and clamp: the job's settings
    assert out.place_res == pytest.approx(3.5 * sgd3d.HIGH_PLACE) and out.place_hyp == sgd3d.HIGH_PLACE_HYP
    assert out.sums == sgd3d.HIGH_SUMS > 0 and rs.sums == 0.0
    assert all(getattr(out, k) == v for k, v in sgd3d.HIGH_C2F.items()) and out.coarse > 0 and rs.coarse == 0.0
    assert 0 < out.coarse_from < 1                     # the grid search first (a random start's fold), then coarse to fine
    assert out.extra_rounds == sgd3d.HIGH_EXTRA > 0 and rs.extra_rounds == 0
    assert out.max_shifts == sgd3d.HIGH_MAX_SHIFTS > 0 and rs.max_shifts == 0       # (the fold stage: sgd_from_random
    # hands the band's cap on; the standard band keeps its grid)
    assert out.split_a == 0.0 and out.choose == rs.choose            # gold-standard halves: an option (HIGH_GOLD)
    assert sgd3d.HIGH_GOLD["split_a"] > 0 and sgd3d.HIGH_GOLD["choose"] == "halves"
    assert prm == dict(res_start=pytest.approx(out.place_res), global_iters=0)
    # the fold first: the standard band's SGD as the job set it (its schedule, batches, rounds), no fold of its own
    assert out.fold is not None and out.fold.fold is None and rs.fold is None
    assert (out.fold.res_start, out.fold.res_end, out.fold.sums, out.fold.coarse) == (0.0, 10.0, 0.0, 0.0)
    assert not out.fold.freq_linear and out.fold.extra_rounds == 0 and out.fold.rounds == rs.rounds
    assert sgd3d.band_settings("high", sgd3d.RandomStart(res_start=6.0, res_end=3.0))[0].fold.res_end == sgd3d.FOLD_RES
    assert sgd3d.band_settings("standard", rs)[0].fold is None
    # loaded to the last resolution / 1.2: schedule()'s 2.4-pixel floor of that box is the last resolution
    assert load == pytest.approx(3.5 / 1.2)
    box_a = 143.0
    b = 2 * math.ceil(box_a / load)                 # an even box with Nyquist at that resolution
    assert sgd3d.schedule(80.0, box_a / b, out) == pytest.approx((5.0, 3.5), abs=0.02)
    # resolutions set finer than the standard band are the user's; the standard band's default (10 A) is not
    mine, _, load2 = sgd3d.band_settings("high", sgd3d.RandomStart(res_start=6.0, res_end=3.0), apix=1.0)
    assert (mine.res_start, mine.res_end) == (6.0, 3.0) and load2 == pytest.approx(2.5)
    # a coarse pixel size holds the end at 2.4 pixels, the start never finer than the end
    coarse, _, _ = sgd3d.band_settings("high", rs, apix=2.2)
    assert coarse.res_end == pytest.approx(2.4 * 2.2) and coarse.res_start == pytest.approx(coarse.res_end)
    with pytest.raises(ValueError):
        sgd3d.band_settings("medium", rs)


def test_round_resolutions():
    """Standard: geometric in A, the old formula exactly. High: equal steps of 1 / res."""
    geo = sgd3d.RandomStart()
    lin = sgd3d.RandomStart(freq_linear=True)
    n = 80
    for it in (0, 1, 17, 40, 79):
        f = it / (n - 1)
        assert sgd3d.round_res(f, 30.0, 10.0, geo) == 30.0 * (10.0 / 30.0) ** f
    fr = [1.0 / sgd3d.round_res(it / (n - 1), 5.0, 3.5, lin) for it in range(n)]
    assert fr[0] == pytest.approx(1 / 5.0) and fr[-1] == pytest.approx(1 / 3.5)
    steps = [b - a for a, b in zip(fr, fr[1:])]
    assert max(steps) == pytest.approx(min(steps))
    # half way: the frequency mid-point 4.12 A, finer than the geometric one (4.18 A)
    assert sgd3d.round_res(0.5, 5.0, 3.5, lin) == pytest.approx(2 / (1 / 5.0 + 1 / 3.5))
    assert sgd3d.round_res(0.5, 5.0, 3.5, lin) < sgd3d.round_res(0.5, 5.0, 3.5, geo)


def test_high_band_refused_for_a_class_start(monkeypatch):
    prj = SimpleNamespace(job=lambda ref: SimpleNamespace(type="Class2D", id=3, params={}))
    from celeris import jobs_initial  # (split: patched where used)
    for _mod in (jobs, jobs_initial):
        monkeypatch.setattr(_mod, "_start_of", lambda project, c, s: "classes")
    with pytest.raises(ValueError, match="band high"):
        jobs.initial_model_job(prj, 3, jobs.InitialModelSettings(band="high", start="classes"))
    with pytest.raises(ValueError, match="standard or high"):
        jobs.initial_model_job(prj, 3, jobs.InitialModelSettings(band="medium"))


def test_decayed_sums():
    """RandomStart.sums: each half set keeps sum_i decay^(n - i) x its batch i's accumulators; each round's map is
    solved from the halves' total."""
    vols = [[ab.Volume(8, "cpu", spectrum=False) for _ in range(2)] for _ in range(3)]
    for k, pair in enumerate(vols):
        for h, v in enumerate(pair):
            v._acc()
            v.acc.fill_(float(k + 1) * (10.0 if h else 1.0))
    S = sgd3d._decayed_sums(None, vols[0], 0.5)
    assert torch.equal(vols[0][0].acc, torch.full_like(vols[0][0].acc, 11.0))
    S = sgd3d._decayed_sums(S, vols[1], 0.5)
    assert torch.allclose(vols[1][0].acc, torch.full_like(vols[1][0].acc, 11 * (0.5 * 1 + 2)))
    S = sgd3d._decayed_sums(S, vols[2], 0.5)
    tot = 0.25 * 1 + 0.5 * 2 + 3
    assert torch.allclose(vols[2][0].acc, torch.full_like(vols[2][0].acc, 11 * tot))
    assert torch.allclose(S[0], torch.full_like(S[0], tot)) and torch.allclose(S[1], torch.full_like(S[1], 10 * tot))
    assert all(x is not v.acc for x in S for pair in vols for v in pair)
    one = sgd3d._decayed_sums(None, vols[0][:1], 0.5)          # one volume: the old single sum
    assert len(one) == 1


def _blob_case(n=16, b=24, apix=4.0, seed=5):
    """Images of an asymmetric cluster of Gaussian blobs at known poses and shifts, CTF applied, little noise; a
    stand-in for a loaded Classifier2D (tests/test_beam_search.py's case, with shifts)."""
    from celeris.engine import TWO_PI, Optics, ctf_2d, freqs
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    z, y, x = torch.meshgrid(*(torch.arange(b, dtype=torch.float32) - b // 2,) * 3, indexing="ij")
    vol = torch.zeros(b, b, b)
    for _ in range(9):
        c = (torch.rand(3, generator=g) - 0.5) * b * 0.45
        s = 1.2 + 1.5 * float(torch.rand(1, generator=g))
        vol += float(0.5 + torch.rand(1, generator=g)) * torch.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s * s))
    V = ab.Volume(b, dev)
    V.set_real(vol)
    A_true = ab.euler_to_matrix(*(torch.rand(n, 3, generator=g) * torch.tensor([360., 180., 360.])).T)
    t_true = (torch.rand(n, 2, generator=g) - 0.5) * 6.0                 # shifts (A) inside the search radius
    box_a = b * apix
    ctf = torch.zeros(n, 6)
    ctf[:, 0] = torch.linspace(10000., 20000., n)
    ctf[:, 1] = ctf[:, 0] + 300
    ctf[:, 5] = 1.
    optics = Optics(300., 2.7, .1)
    fy, fx = freqs(b, dev)
    P = V.project(A_true)
    e_t = torch.exp(-1j * TWO_PI / box_a * (fx[None, None, :] * t_true[:, 0, None, None] + fy[None, :, None] * t_true[:, 1, None, None]))
    xs = ctf_2d(ctf, optics, fy, fx, box_a) * P * e_t
    xs = xs + 0.02 * float(xs.abs().mean()) * torch.randn(xs.shape, dtype=torch.complex64, generator=g)
    clf = SimpleNamespace(dev=dev, devs=[dev], bmax=b, box_a=box_a, ctf_p=ctf, optics=optics,
                          p=SimpleNamespace(diameter_a=0.8 * box_a), _fetch_align=lambda idx, d, box: xs[idx].to(d))
    return clf, V, A_true, t_true


def _angle(Aa, Ab):
    c = ((Aa.transpose(-1, -2) @ Ab).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def test_high_band_refused_with_several_models():
    """Band high is measured for one model."""
    for seeds in ("consensus", "independent"):
        with pytest.raises(ValueError, match="band high is for one model"):
            jobs.initial_model_job(None, None, jobs.InitialModelSettings(band="high", n_models=2, seeds=seeds))


class _Stop(Exception):
    pass


def _project(tmp):
    """An Extract job of 240 particles (noise; never read) at 1 A/px on four micrographs."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    box, apix, per = 16, 1.0, 60
    prj = Project(str(tmp / "prj"))
    rng = np.random.default_rng(0)
    files = []
    for i in range(4):
        f = tmp / "mov" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"m" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), apix, (2048, 2048),
                           pp.CTFFit(15000.0, 14000.0, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=box, out_apix=apix, box_a_used=box * apix,
                                     particle_a=12.0, dark=False, picks=0), [mc], "ex")
    for k, mid in enumerate(mids):
        xy = np.stack([60.0 + 30 * np.arange(per), np.full(per, 400.0 + 40 * k)], 1)
        prj.add_particles(ex, mid, xy, rng.normal(size=(per, box, box)).astype(np.float32), apix,
                          columns=dict(score=np.ones(per)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=4 * per, box=box))
    return prj, ex


def test_band_wiring_in_the_job(tmp_path, monkeypatch):
    """_initial_model_from_particles: band high loads the particles to the band's last resolution / HIGH_LOAD (3.5 /
    1.2 A at 1 A/px; the standard band max(6 A, Nyquist)), sets the alignment circle off, and AbinitioParams gets the
    refinement's start at the placement's resolution without global searches (the standard band: AbinitioParams'
    defaults); an explicit max_res_a finer than the band is used, a coarser one refused before anything loads, and
    several models refused at run too (settings changed after the job was made)."""
    import dataclasses
    prj, ex = _project(tmp_path)
    seen = {}

    def ses3d(project, job, src, diameter_a, max_res_a, *a, **k):
        seen["max_res"] = max_res_a
        return SimpleNamespace(), SimpleNamespace(), {}

    def run(clf, out, prm, rs, **k):
        seen.update(circle=getattr(clf, "align_circle", None), prm=prm, rs=rs)
        raise _Stop
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    for _mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", ses3d)
    monkeypatch.setattr(sgd3d, "run_particles", run)
    from celeris import jobs_sources, jobs_initial, jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_sources, jobs_initial, jobs_refine3d):
        monkeypatch.setattr(_mod, "duplicate_distance", lambda project, pj: 1.0)
    j = jobs.initial_model_job(prj, ex, jobs.InitialModelSettings(diameter_a=12.0, band="high"))
    s = settings_of(j, jobs.InitialModelSettings)
    assert j.params["start"] == "particles" and s.band == "high"

    def wire(**kw):
        seen.clear()
        with pytest.raises(_Stop):
            jobs._initial_model_from_particles(prj, j, dataclasses.replace(s, **kw), lambda *a: None)
        return seen
    w = wire()
    assert w["max_res"] == pytest.approx(sgd3d.HIGH_RES[1] / sgd3d.HIGH_LOAD)
    assert w["circle"] == sgd3d.HIGH_ALIGN_CIRCLE == 0.0
    assert w["rs"].place_res == pytest.approx(sgd3d.HIGH_RES[1]) and w["rs"].fold.res_end == sgd3d.FOLD_RES
    assert w["prm"].res_start == pytest.approx(w["rs"].place_res) and w["prm"].global_iters == 0
    assert wire(max_res_a=3.0)["max_res"] == 3.0
    w = wire(band="standard")
    d = ab.AbinitioParams()
    assert w["max_res"] == 6.0 and w["circle"] is None and w["rs"].fold is None
    assert w["prm"].res_start == d.res_start and w["prm"].global_iters == d.global_iters
    for kw, why in ((dict(max_res_a=6.0), "loads the particles only to a coarser resolution"),
                    (dict(n_models=2), "band high is for one model")):
        seen.clear()
        with pytest.raises(ValueError, match=why):
            jobs._initial_model_from_particles(prj, j, dataclasses.replace(s, **kw), lambda *a: None)
        assert "max_res" not in seen                    # (refused before the particles are loaded)


def test_c2f_search_refines_poses_and_shifts(monkeypatch):
    """RandomStart.coarse: the grid's best poses refined by levels on the full band - closer to the true poses and
    shifts than the grid's own step and shift step, best first, the topk poses distinct basins; particles in chunks
    sized from free memory (one at a time when little is free) with the same result."""
    clf, V, A_true, t_true = _blob_case()
    n = len(A_true)
    rs = sgd3d.RandomStart(coarse=1.0, screen_keep=8, final_step=1.0)
    res, max_hyp = 10.0, 2e4
    step = ab.global_step(res, clf.p.diameter_a, max_hyp=max_hyp)
    sigma2 = torch.ones(clf.bmax)
    A, ll, t = sgd3d._search_c2f(clf, torch.arange(n), V, res, sigma2, rs, 6.0, ab.symmetry_ops("C1"), 4, max_hyp)
    assert A.shape == (n, 4, 3, 3) and ll.shape == (n, 4) and t.shape == (n, 4, 2)
    assert bool((ll[:, :-1] >= ll[:, 1:]).all())                             # best first
    d = _angle(A[:, 0], A_true)
    assert float(d.max()) < step / 2, (step, d)                               # finer than the grid's step
    assert float((t[:, 0] - t_true).norm(dim=1).max()) < res / 3 / 2           # finer than the screen's shift step
    kept = torch.isfinite(ll[:, 1])
    assert bool((_angle(A[kept, 1], A[kept, 0]) > step).all())                # the second pose: another basin
    monkeypatch.setattr(ab, "_free", lambda dev, release=True: 1.0)          # (one particle per chunk)
    A1, ll1, t1 = sgd3d._search_c2f(clf, torch.arange(n), V, res, sigma2, rs, 6.0, ab.symmetry_ops("C1"), 4, max_hyp)
    assert torch.allclose(A1, A, atol=1e-5) and torch.allclose(ll1, ll, rtol=1e-4) and torch.allclose(t1, t, atol=1e-4)


def test_high_band_aligns_without_the_circle():
    """band high: Classifier2D.align_circle 0 (sgd3d.HIGH_ALIGN_CIRCLE) - _fetch_align leaves the images as the loader
    windowed them; the standard band keeps the engine's circle (None: not set)."""
    from celeris import engine
    assert sgd3d.band_align_circle("high") == sgd3d.HIGH_ALIGN_CIRCLE == 0.0
    assert sgd3d.band_align_circle("standard") is None and sgd3d.band_align_circle("") is None
    b = 32
    x = torch.fft.rfft2(torch.randn(3, b, b), norm="forward")
    fake = SimpleNamespace(_fetch=lambda idx, dev, b_, kmax=None: x.clone(), p=SimpleNamespace(image_mask_a=-1.0,
                           diameter_a=60.0), box_a=128.0, radius_a=30.0)
    fetch = engine.Classifier2D._fetch_align
    fake.align_circle = 0.0
    assert torch.equal(fetch(fake, torch.arange(3), "cpu", b), x)          # box 128 A > 1.8 x 48 A: the loader's window
    del fake.align_circle
    y = fetch(fake, torch.arange(3), "cpu", b)                               # the circle, 1.5 x 30 A
    r = torch.fft.irfft2(y, s=(b, b), norm="forward")
    assert float(r[:, 0, 0].abs().max()) < 1e-6 and not torch.allclose(y, x)


def test_gold_split_is_made_once_on_every_particle():
    """sgd3d._gold_split: the caller's half_of (filaments: its split made on its first call) is called first on every
    particle, so the SGD's batches, the placement and the refinement share one split; without one, the index parity."""
    calls = []

    def filament_like(rows):                        # (jobs.filament_half_of: the map is made on the first call's rows)
        if not calls:
            calls.append({int(r): int(r) // 10 % 2 for r in rows})
        return np.array([calls[0].get(int(r), int(r) % 2) for r in rows])
    idx = torch.arange(100)
    split = sgd3d._gold_split(filament_like, idx)
    batch = torch.tensor([5, 13, 27, 31])
    assert split(batch).tolist() == [0, 1, 0, 1] and len(calls) == 1      # filament groups of ten, not parity
    assert sgd3d._half_split(batch, split).tolist() == [0, 1, 0, 1]
    assert sgd3d._gold_split(None, idx)(batch).tolist() == [1, 1, 1, 1]
    assert sgd3d._gold_split(lambda r: None, idx)(batch).tolist() == [1, 1, 1, 1]


def test_one_resolution_for_a_one_model_initial_model():
    """A one-model InitialModel's summary held two resolutions (the tutorial's map: resolution_a 5.86 A beside
    resolution_solvent_mask_a 5.77 A - the page, JOBS.md, fsc.json and the report read the second, an agent told to
    read resolution_a the first). jobs.initial_model_resolutions: resolution_a is the corrected FSC of the half maps
    written, in the mask written; the engine's last-iteration number is kept beside it when it differs."""
    r = jobs.initial_model_resolutions(dict(resolution_a=5.86, resolution_solvent_mask_a=5.77, resolution_unmasked_a=7.1))
    assert r["resolution_a"] == r["resolution_solvent_mask_a"] == 5.77 and r["resolution_last_iteration_a"] == 5.86
    assert r["resolution_unmasked_a"] == 7.1
    same = jobs.initial_model_resolutions(dict(resolution_a=6.2, resolution_solvent_mask_a=6.2, resolution_unmasked_a=8.0))
    assert same["resolution_a"] == 6.2 and "resolution_last_iteration_a" not in same
    assert jobs.initial_model_resolutions(dict(resolution_a=9.0))["resolution_a"] == 9.0      # (no solvent-mask number)
