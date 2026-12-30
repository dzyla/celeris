# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The figures a MotionCtf run draws at its end (its first micrograph, up to 10 outliers) come from what the run kept
of those micrographs (pipeline_movie._fig_inputs), not from the movies read, aligned and fitted again; the figure is
the one made from the movie. What is kept is bounded (FIG_KEEP_FIRST, FIG_KEEP_MAD, FIG_KEEP_MB, FIG_ROWS, FIG_JOBS),
tagged with the micrograph's result (its Stats file) and served only for it; a figure file is stamped as of its result.
    pytest -q tests/test_closing_figures.py       (CPU: CELERIS_DEVICE=cpu)
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from celeris import gpu
from celeris import pipeline_movie as pm

NY, NX = 640, 704


def _write(path, a, dtype=np.uint16):
    import mrcfile
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.asarray(a).astype(dtype))
        m.voxel_size = 1.0


def _project(tmp_path, n=5, frames=6):
    from celeris.project import Project
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(n):
        r = np.random.default_rng(100 + i)
        p = raw / f"movie_{i:03d}.mrc"
        _write(p, r.poisson(3.0, (frames, NY, NX)))
        paths.append(str(p))
    prj = Project(str(tmp_path / "prj"))
    return prj, prj.import_movies(paths)


def _png(path):
    import matplotlib.image as mi
    return mi.imread(path)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_closing_figure_is_drawn_from_the_run_and_is_the_movie_s(tmp_path, monkeypatch):
    from celeris import pipeline as pl
    prj, imp = _project(tmp_path)
    job = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=18.0, gain="none", patches=0,
                                                    junk_mask="off", figures="outliers"), label="figs")
    again = []
    real = pl._motion
    monkeypatch.setattr(pl, "_motion", lambda *a, **k: (again.append(1), real(*a, **k))[1])
    from celeris import plotstyle
    monkeypatch.setattr(plotstyle, "THEMES", ("dark", "light"))
    pl.run(prj, [prj.job(job.id)], log=lambda *a: None)
    job = prj.job(job.id)
    mi = prj.micrographs(job)
    first = int(mi["movie_id"].iloc[0])
    fig = job.figure(prj.movie(first))
    assert os.path.exists(fig) and again == []           # drawn, and no movie corrected a second time
    # a themed figure as every other: the light variant and the plot's data beside it
    assert os.path.exists(plotstyle.variant(fig, "light")) and os.path.exists(fig[:-4] + ".plot.json")
    assert pm._jk(job) not in pm._fig_kept                # nothing kept past the run
    assert pm.figure_is_current(job, prj.movie(first), fig)               # (stamped as of its result)
    kept = _png(fig)
    os.remove(fig)
    pl.draw_figure(prj, job, first)                      # (nothing kept now: from the movie)
    assert again == [1]
    again_png = _png(fig)
    assert kept.shape == again_png.shape
    if not gpu.is_gpu(gpu.default()):                    # the same figure, pixel for pixel
        assert np.array_equal(kept, again_png)
    else:                                                # (a GPU's fit and FRC are not bit-repeatable: two runs of one
        off = np.abs(kept - again_png).max(-1) > 0       # build differ in a few of 2.1 M pixels by 1 / 255)
        assert off.mean() < 1e-4, int(off.sum())


def _job(tmp_path, name="j"):
    return SimpleNamespace(path=str(tmp_path / name), id=1)


def _fit(defocus=20000.0, profile=None):
    return SimpleNamespace(score=0.1, failed="", defocus_u=defocus + 100, defocus_v=defocus - 100, fit_res_a=4.0,
                           phase_shift=None, profile=profile or {})


def _offer(job, i, drift=10.0, defocus=20000.0, mb=0.0, frc=None, token="same"):
    """One micrograph as the pipeline does it: its value row, kept inputs if wanted, committed by its catalog write
    as of result `token` (default: one per movie)."""
    fit = _fit(defocus, dict(spectrum=np.zeros(int(mb * 2 ** 20), np.uint8)))
    row = pm._fig_values(dict(motion_path_a=drift, ice_ring=1.0, exposure_e_a2=30.0), fit)
    keep = pm._fig_wanted(job, i, row)
    entry = pm._fig_entry(SimpleNamespace(shifts=np.zeros((4, 2)), local=None, apix=1.0), fit, frc,
                          (np.zeros((8, 8), np.float32), 10, (80, 80))) if keep else None
    pm._fig_commit(job, i, row, entry, _tok(i) if token == "same" else token)
    return keep


def _tok(i, n=0):
    return (i, 1000 + n, 10)


def _kept(job, i, n=0):
    return pm.kept_figure(job, i, _tok(i, n))


def test_what_is_kept_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "FIG_KEEP_FIRST", 20)
    monkeypatch.setattr(pm, "FIG_JOBS", 2)
    job = _job(tmp_path)
    r = np.random.default_rng(0)
    try:
        for i in range(20):                              # the run's first micrographs: all kept
            assert _offer(job, i, drift=10 + r.normal(0, 0.5), defocus=20000 + r.normal(0, 300))
        n = sum(_offer(job, 100 + i, drift=10 + r.normal(0, 0.5), defocus=20000 + r.normal(0, 300)) for i in range(200))
        assert n < 40                                    # after them: only the ones far from the median so far
        assert _offer(job, 900, drift=60.0) and _offer(job, 901, defocus=45000.0)       # an outlier in drift, in defocus
        m, fit, frc = _kept(job, 900)
        assert m.sum is None and m.sum_dw is None and m.shown[1] == 10 and frc is None
        assert _kept(job, 5000) is None

        monkeypatch.setattr(pm, "FIG_KEEP_MB", 8)        # over the limit: the ones nearest the median go, never the
        for i in range(6):                               # first micrograph; the outliers stay
            _offer(job, 2000 + i, drift=80.0 + i, mb=1.5)
        kept = pm._fig_kept[pm._jk(job)]["kept"]
        assert pm._fig_total() <= 8 * 2 ** 20
        assert 0 in kept and 2005 in kept and len(kept) < 10
        _offer(job, 3000, drift=200.0, mb=2.5)           # one micrograph above a quarter of the limit: not kept
        assert _kept(job, 3000) is None

        other = _job(tmp_path, "k")                      # over FIG_JOBS records: the oldest goes
        _offer(other, 1)
        _offer(_job(tmp_path, "l"), 1)
        assert pm._jk(job) not in pm._fig_kept and _kept(other, 1) is not None and len(pm._fig_kept) == 2
        pm.drop_kept_figures(other)
        assert _kept(other, 1) is None
    finally:
        pm._fig_kept.clear()


def test_movie_figure_is_the_themed_function():
    from celeris import plots_preprocess as ppl
    assert hasattr(ppl.movie_figure, "__wrapped__") and not hasattr(ppl.shown_image, "__wrapped__")


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_failing_to_keep_a_figure_s_inputs_never_fails_the_micrograph(tmp_path, monkeypatch):
    """Out of memory in the FRC made for a kept figure: the micrograph is written, the figure made from its movie at
    the end; a run that raises leaves nothing kept."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    prj, imp = _project(tmp_path, n=3)
    st = pl.MotionSettings(apix=1.0, dose_total=18.0, gain="none", patches=0, junk_mask="off", figures="outliers")
    job = pl.motion_job(prj, imp, st, label="oom")
    real, calls = pp.frc, []

    def frc(*a, **k):
        calls.append(1)
        if len(calls) <= 3:                              # the run's three micrographs
            raise RuntimeError("CUDA out of memory (test)")
        return real(*a, **k)
    monkeypatch.setattr(pp, "frc", frc)
    pl.run(prj, [prj.job(job.id)], log=lambda *a: None)
    job = prj.job(job.id)
    mi = prj.micrographs(job)
    assert job.status == "finished" and len(mi) == 3
    assert os.path.exists(job.figure(prj.movie(int(mi["movie_id"].iloc[0])))) and len(calls) >= 4

    bad = pl.motion_job(prj, imp, st, label="fails")     # a run that raises: what was kept is dropped
    seen = {}

    def boom(project, jobs, *a, **k):
        _offer(jobs[0], 1)
        seen["kept"] = _kept(jobs[0], 1) is not None
        raise RuntimeError("the run failed")
    monkeypatch.setattr(pl, "_run", boom)
    with pytest.raises(RuntimeError, match="the run failed"):
        pl.run(prj, [prj.job(bad.id)], log=lambda *a: None)
    assert seen["kept"] and pm._jk(prj.job(bad.id)) not in pm._fig_kept


def test_what_is_kept_is_served_only_for_its_result(tmp_path, monkeypatch):
    """Kept inputs are of one result of the micrograph (its Stats token): asked for another result - the micrograph
    made again here or in another process, two writers in either order - they are not served. A result with no
    figure inputs (figures none, a refit, a live figure) drops them; its values count once."""
    monkeypatch.setattr(pm, "FIG_KEEP_FIRST", 20)
    job = _job(tmp_path)
    r = np.random.default_rng(1)
    try:
        for i in range(40):
            _offer(job, i, drift=10 + r.normal(0, 0.5), defocus=20000 + r.normal(0, 300))
        assert _kept(job, 3) is not None and _kept(job, 3, n=1) is None     # (another result of movie 3: none)
        assert not _offer(job, 3, drift=10.1, defocus=20010.0, token=_tok(3, 1))   # made again: ordinary
        assert _kept(job, 3) is None and _kept(job, 3, n=1) is None
        assert list(pm._fig_kept[pm._jk(job)]["rows"]).count(3) == 1
        pm._fig_commit(job, 4, None, None, _tok(4, 1))  # (a result that keeps nothing)
        assert _kept(job, 4) is None and 4 not in pm._fig_kept[pm._jk(job)]["rows"]
        assert pm.kept_figure(job, 5, None) is None      # (no Stats file: nothing is served)
        _offer(job, 7, drift=90.0, token=_tok(7, 2))     # two writers: B's result, then A's late commit - the
        _offer(job, 7, drift=91.0, token=_tok(7, 1))     # Stats file is B's: nothing served, never A's
        assert _kept(job, 7, n=2) is None and _kept(job, 7, n=1) is not None
    finally:
        pm._fig_kept.clear()


def test_the_limit_counts_everything_a_kept_fit_holds(tmp_path, monkeypatch):
    job = _job(tmp_path)
    try:
        fit = _fit(profile=dict(a=np.zeros(1000, np.float32)))
        fit.default_band_fit = _fit(profile=dict(a=np.zeros(3000, np.float32)))        # (a phase plate's finer band)
        fit.patch = dict(regions_a=np.zeros((9, 2)))
        e = pm._fig_entry(SimpleNamespace(shifts=np.zeros((40, 2)), local=dict(m=np.zeros(50, np.float32)), apix=1.0),
                          fit, (np.zeros(120), np.zeros(120)), (np.zeros((8, 8), np.float32), 10, (80, 80)))
        assert e[3] == 4000 + 12000 + 144 + 640 + 200 + 1920 + 256
        # a view counts as the array it keeps alive, an array held twice once
        big = np.zeros(100000, np.float32)
        assert pm._fig_bytes(dict(a=big[:10], b=big[5:20])) == 400000
        import torch
        t = torch.zeros(50000)
        assert pm._fig_bytes([t[:3], t[10:20]]) == 200000
        # the value rows count (FIG_ROW_BYTES each): after every commit - one that keeps inputs or not - the total
        # is under the limit; rows push kept inputs out, the first micrograph's last
        monkeypatch.setattr(pm, "FIG_KEEP_MB", 1)
        monkeypatch.setattr(pm, "FIG_ROW_BYTES", 2 ** 20 // 1000)
        monkeypatch.setattr(pm, "FIG_ROWS", 800)
        wanted = 0
        for i in range(1500):
            wanted += _offer(job, i, drift=10.0 + (i % 7) * 0.01, mb=0.004)
            assert pm._fig_total() <= 2 ** 20
        kept = pm._fig_kept[pm._jk(job)]["kept"]
        assert len(pm._fig_kept[pm._jk(job)]["rows"]) == 800 and 0 in kept and len(kept) < wanted
        monkeypatch.setattr(pm, "FIG_ROWS", 4096)       # rows alone over the limit: the oldest rows go too
        for i in range(1500, 2600):
            _offer(job, i, drift=10.0 + (i % 7) * 0.01)
            assert pm._fig_total() <= 2 ** 20
    finally:
        pm._fig_kept.clear()


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
@pytest.mark.parametrize("order", ["AB", "BA"])
def test_what_is_kept_is_of_the_result_the_catalog_ends_with(tmp_path, monkeypatch, order):
    """Two processings of one movie (A, then B started inside A's bookkeeping) whose writes run in either order: what
    is served for the figure is the result the catalog and the Stats file end with, never the other."""
    from celeris import pipeline as pl
    prj, imp = _project(tmp_path, n=1)
    job = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=18.0, gain="none", patches=0,
                                                    junk_mask="off", figures="outliers"), label="order")
    job = prj.job(job.id)
    mid = int(prj.movies(imp)["id"].iloc[0])
    mv = prj.movie(mid)
    n = [0]
    real_fit = pm._fit_ctf

    def tagged(*a, **k):
        fit = real_fit(*a, **k)
        n[0] += 1
        fit.tag = n[0]
        return fit
    monkeypatch.setattr(pm, "_fit_ctf", tagged)
    writes = []

    class IO:                                            # the I/O thread: writes run later, in the order chosen
        def submit(self, fn, *a, **k):
            writes.append((fn, a, k))
            if len(writes) == 1:                         # A has submitted its write; B runs whole before A goes on
                prj.forget(job, [mid])
                pm.process_movie_motion(prj, job, mid, log=lambda *a: None, io=self)
            return None
    pm.process_movie_motion(prj, job, mid, log=lambda *a: None, io=IO())
    assert len(writes) == 2
    for fn, a, k in (writes if order == "AB" else writes[::-1]):
        fn(*a, **k)
    try:
        last = 2 if order == "AB" else 1
        assert pm.kept_figure(job, mid, pm._fig_token(job, mv))[1].tag == last
        import json
        with open(job.per_movie("Stats", mv, ".json")) as fh:
            assert json.load(fh)["defocus_u"] == pm.kept_figure(job, mid, pm._fig_token(job, mv))[1].defocus_u
    finally:
        pm._fig_kept.clear()


def _replace_stats(job, mv, extra):
    """The micrograph made again elsewhere (another process): a new Stats file put in place."""
    import json
    import time
    p = job.per_movie("Stats", mv, ".json")
    with open(p) as fh:
        st = json.load(fh)
    st["again"] = extra
    with open(p + ".new", "w") as fh:
        json.dump(st, fh)
    t = os.stat(p).st_mtime_ns + 10 ** 9 + extra     # (a later mtime than any file of the earlier result)
    os.utime(p + ".new", ns=(t, t))
    os.replace(p + ".new", p)
    time.sleep(0.01)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_a_figure_is_of_the_result_it_was_drawn_for(tmp_path, monkeypatch):
    """A MotionCtf figure file is stamped with its result's Stats mtime. The micrograph made again (here or in another
    process): the figure is not current and draw_figure draws it again - from the movie, not from inputs this process
    kept of the earlier result. A render of an earlier result (a queued live figure, a slow draw) that ends after the
    micrograph was made again is removed - but never a figure another render stamped as the current result's."""
    from celeris import pipeline as pl
    prj, imp = _project(tmp_path, n=1)
    job = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=18.0, gain="none", patches=0,
                                                    junk_mask="off", figures="outliers"), label="stale")
    pl.run(prj, [prj.job(job.id)], log=lambda *a: None)
    job = prj.job(job.id)
    mid = int(prj.micrographs(job)["movie_id"].iloc[0])
    mv = prj.movie(mid)
    fig = pl.draw_figure(prj, job, mid)
    assert pm.figure_is_current(job, mv, fig)
    old = pm._fig_token(job, mv)
    pm._fig_commit(job, mid, [0.0] * 7, (SimpleNamespace(), _fit(), None, 0), old)     # (kept in this process)

    _replace_stats(job, mv, 1)                           # made again by another process
    assert not pm.figure_is_current(job, mv, fig)
    again = []
    real = pl._motion
    monkeypatch.setattr(pl, "_motion", lambda *a, **k: (again.append(1), real(*a, **k))[1])
    pl.draw_figure(prj, job, mid)
    assert again == [1] and pm.figure_is_current(job, mv, fig)      # (from the movie: what was kept is not its)

    def draw(text, also=None):
        def fn(p):
            with open(p, "w") as fh:
                fh.write(text)
            if also is not None:                         # (another render's file put in place meanwhile)
                with open(fig + ".x", "w") as fh:
                    fh.write(also)
                os.replace(fig + ".x", fig)
        return fn
    from celeris import plotstyle
    stale = pm._fig_token(job, mv)
    _replace_stats(job, mv, 2)                           # a render of the earlier result that ends late: nothing of
    before = open(fig, "rb").read()                      # it is put in place, the figure there is left as it is
    assert not pm.render_current(job, mv, stale, draw("old"))
    assert open(fig, "rb").read() == before and not pm.figure_is_current(job, mv, fig)
    now = pm._fig_token(job, mv)
    light, data = plotstyle.variant(fig, "light"), fig[:-4] + ".plot.json"
    for x in (light, data):                              # an earlier result's variant and plot data, not drawn again
        with open(x, "w") as fh:
            fh.write("earlier")
    assert pm.render_current(job, mv, now, draw("new", also="A"))    # the current render: its own file, stamped
    assert open(fig).read() == "new" and pm.figure_is_current(job, mv, fig)
    assert not os.path.exists(light) and not os.path.exists(data)
    assert not pm.render_current(job, mv, stale, draw("old"))         # a late render of the earlier result
    assert open(fig).read() == "new" and pm.figure_is_current(job, mv, fig)
    with pytest.raises(ZeroDivisionError):               # a render that fails: nothing of it put in place
        pm.render_current(job, mv, now, lambda p: (open(p, "w").close(), 1 / 0))
    assert open(fig).read() == "new"
    assert not [n for n in os.listdir(os.path.dirname(fig)) if n.startswith(".render_")]
    real_token = pm._fig_token
    monkeypatch.setattr(pm, "_fig_token", lambda *a: pm.UNREADABLE)  # a Stats file that cannot be read: no figure
    assert not pm.figure_is_current(job, mv, fig)                    # is current, nothing kept is served or placed
    assert pm.kept_figure(job, mid, pm.UNREADABLE) is None
    assert not pm.render_current(job, mv, pm.UNREADABLE, draw("u")) and open(fig).read() == "new"
    monkeypatch.setattr(pl, "_fig_token", lambda *a: pm.UNREADABLE)
    with pytest.raises(RuntimeError, match="current result"):       # (never the figure there, known not current)
        pl.draw_figure(prj, job, mid)
    monkeypatch.setattr(pm, "_fig_token", real_token)
    monkeypatch.setattr(pl, "_fig_token", real_token)
    left = os.path.join(os.path.dirname(fig), ".render_0123456789abcdef")       # a render folder left behind
    os.makedirs(left)
    os.utime(left, (1e9, 1e9))
    from celeris import pathmap
    real_replace = pathmap.replace
    hit = []

    def replace_then_made_again(src, dst):               # the micrograph is made again while the files move in
        real_replace(src, dst)
        if not hit and dst == fig:
            hit.append(1)
            _replace_stats(job, mv, 3)
    monkeypatch.setattr(pathmap, "replace", replace_then_made_again)
    assert not pm.render_current(job, mv, pm._fig_token(job, mv), draw("moved"))
    monkeypatch.setattr(pathmap, "replace", real_replace)
    assert hit and not os.path.exists(fig) and not os.path.exists(left)

    prj.forget(job, [mid])                               # made again here: the earlier result's figure goes
    pm.process_movie_motion(prj, job, mid, log=lambda *a: None)
    assert not os.path.exists(fig)
    pm._fig_kept.clear()


def test_an_unexpected_error_keeping_a_figure_is_shown(tmp_path, monkeypatch):
    """Out of memory or the machine's error: one log line. Anything else (a TypeError, a ValueError of this code): its
    traceback in the log and in _fig_defects (tests/conftest.py fails a test that leaves one) - in the values too,
    not only the FRC. A device fault is the micrograph's failure. The figure is made from the movie either way."""
    from celeris import preprocess as pp
    job = SimpleNamespace(name="002_motionctf", path=str(tmp_path / "j"), id=2)
    mv = dict(stem="m1", id=1)
    mic = SimpleNamespace(halves=(np.zeros((8, 8)), np.zeros((8, 8))), apix=1.0, shifts=None, local=None)
    st = dict(motion_path_a=1.0)
    lines = []
    for e in (OSError("disk"), RuntimeError("CUDA out of memory"), MemoryError()):
        monkeypatch.setattr(pp, "frc", lambda *a, e=e, **k: (_ for _ in ()).throw(e))
        assert pm._fig_inputs(job, mv, mic, _fit(), st, None, lines.append) == (None, None)
    assert len(lines) == 3 and all("Traceback" not in x for x in lines) and not pm._fig_defects
    try:
        for e in (TypeError("a defect"), ValueError("a defect too")):
            monkeypatch.setattr(pp, "frc", lambda *a, e=e, **k: (_ for _ in ()).throw(e))
            assert pm._fig_inputs(job, mv, mic, _fit(), st, None, lines.append) == (None, None)
            assert "Traceback" in lines[-1] and "a defect" in lines[-1] and "a defect" in pm._fig_defects[-1]
        monkeypatch.setattr(pm, "_fig_values", lambda *a: [][1])
        assert pm._fig_inputs(job, mv, mic, _fit(), st, None, lines.append) == (None, None)
        assert len(pm._fig_defects) == 3 and "IndexError" in pm._fig_defects[-1]
    finally:
        pm._fig_defects.clear()
    monkeypatch.setattr(pm, "_fig_values", lambda *a: [1.0] * 7)
    monkeypatch.setattr(pp, "frc", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("CUDA error: an illegal memory access was encountered")))
    with pytest.raises(RuntimeError, match="illegal memory access"):
        pm._fig_inputs(job, mv, mic, _fit(), st, None, lines.append)


def test_a_figure_that_fails_while_the_run_goes_on_is_said(tmp_path, monkeypatch):
    """A live figure that fails to draw (on the figures pool: its future is not read) and a failure keeping a
    micrograph's inputs in its catalog write: said, in _fig_defects - never the write's failure; the earlier result's
    figure is removed all the same."""
    from concurrent.futures import ThreadPoolExecutor
    from celeris import plots_preprocess as ppl
    d = tmp_path / "figs"
    d.mkdir()
    f = str(d / "j002_m1.png")
    job = SimpleNamespace(name="002_motionctf", path=str(tmp_path / "j"), id=2, figure=lambda mv: f,
                          per_movie=lambda *a: str(tmp_path / "none"))
    mv = dict(stem="m1", id=1)
    lines = []
    monkeypatch.setattr(ppl, "movie_figure", lambda *a, **k: [][1])
    try:
        with ThreadPoolExecutor(1) as pool:
            pm._new_result_figure(job, mv, 1, None, None, None, ((f,), {}), pool, lines.append)
        assert len(pm._fig_defects) == 1 and "IndexError" in pm._fig_defects[0] and "Traceback" in lines[-1]
        open(f, "w").close()
        monkeypatch.setattr(pm, "_fig_commit", lambda *a: [][1])
        pm._new_result_figure(job, mv, 1, [1.0] * 7, None, None, None, None, lines.append)
        assert len(pm._fig_defects) == 2 and not os.path.exists(f)
        from celeris import preprocess as pp                # a live figure's inputs that cannot be made: none
        monkeypatch.setattr(pp, "frc", lambda *a, **k: [][1])   # drawn, said - the micrograph is written
        mic = SimpleNamespace(halves=(np.zeros((8, 8)), np.zeros((8, 8))), apix=1.0)
        assert pm._live_args(job, mv, mic, _fit(), True, lines.append) is None
        assert len(pm._fig_defects) == 3

        def unlistable(*a):
            raise PermissionError("figures")
        job.file = unlistable                            # figures N: a folder that cannot be counted - none drawn now
        pm._n_live.pop(pm._jk(job), None)
        assert pm._live_figure(job, 5) is False
    finally:
        pm._fig_defects.clear()
        pm._fig_kept.clear()


def test_an_eviction_that_fails_keeps_nothing_new(tmp_path, monkeypatch):
    """Out of memory while making room (the scores of the rows): the new inputs are not kept, the total does not grow
    past the limit commit after commit."""
    monkeypatch.setattr(pm, "FIG_KEEP_MB", 1)
    job = _job(tmp_path)
    try:
        for i in range(3):
            _offer(job, i, mb=0.2)
        total = pm._fig_total()
        monkeypatch.setattr(pm, "_fig_scores", lambda rows: (_ for _ in ()).throw(MemoryError()))
        for i in range(3, 13):
            with pytest.raises(MemoryError):
                pm._fig_commit(job, i, [1.0] * 7, (None, None, None, int(0.5 * 2 ** 20)), _tok(i))
        assert pm._fig_total() <= total + 10 * pm.FIG_ROW_BYTES and all(_kept(job, i) is None for i in range(3, 13))
    finally:
        pm._fig_kept.clear()


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_a_closing_figure_that_fails_is_said_and_recorded(tmp_path, monkeypatch):
    """The run's end draws its figures; one that fails never fails the job, and an unexpected error is said with its
    traceback and recorded (tests/conftest.py fails a test that leaves one)."""
    from celeris import pipeline as pl
    prj, imp = _project(tmp_path, n=1)
    job = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=18.0, gain="none", patches=0,
                                                    junk_mask="off", figures="outliers"), label="endfail")
    monkeypatch.setattr(pl, "draw_figure", lambda *a, **k: [][1])
    try:
        pl.run(prj, [prj.job(job.id)], log=lambda *a: None)
        assert prj.job(job.id).status == "finished"
        assert len(pm._fig_defects) == 1 and "IndexError" in pm._fig_defects[0]
    finally:
        pm._fig_defects.clear()


def test_out_of_memory_gives_its_memory_back_before_the_release(tmp_path, monkeypatch):
    """Out of memory while making a figure's inputs: nothing holds the failed work's tensors (the exception and its
    frames are not kept) when the memory is given back."""
    import weakref
    import torch
    from celeris import preprocess as pp
    held = []

    def frc(*a, **k):
        big = torch.zeros(1000)
        held.append(weakref.ref(big))
        raise RuntimeError("CUDA out of memory (test)")
    alive = []
    monkeypatch.setattr(pp, "frc", frc)
    monkeypatch.setattr(gpu, "release_after_oom", lambda *a, **k: alive.append(held[0]() is not None))
    job = SimpleNamespace(name="002_motionctf", path=str(tmp_path / "j"), id=2)
    mic = SimpleNamespace(halves=(np.zeros((8, 8)), np.zeros((8, 8))), apix=1.0, shifts=None, local=None)
    assert pm._fig_inputs(job, dict(stem="m1", id=1), mic, _fit(), dict(motion_path_a=1.0), None,
                          lambda *a: None) == (None, None)
    assert alive == [False]
    pm._fig_kept.clear()


def test_a_micrograph_made_again_loses_its_earlier_figure(tmp_path):
    """Its catalog write removes the figure files not stamped with the result now: all of them (no Stats file), or
    all but the ones stamped with its Stats file's mtime."""
    from celeris import plotstyle
    d = tmp_path / "figs"
    d.mkdir()
    f = str(d / "j002_m1.png")
    stats = tmp_path / "s.json"
    job = SimpleNamespace(figure=lambda mv: f, per_movie=lambda *a: str(stats))
    for x in (f, f[:-4] + ".plot.json", plotstyle.variant(f, "light"), str(d / "j002_m2.png")):
        open(x, "w").close()
    pm._stale_figure(job, dict(stem="m1"))
    assert sorted(os.listdir(d)) == ["j002_m2.png"]
    pm._stale_figure(job, dict(stem="m1"))               # (none there: nothing to do)
    stats.write_text("{}")
    t = os.stat(stats).st_mtime_ns - 5 * 10 ** 9      # (files written within one clock tick share an mtime)
    os.utime(stats, ns=(t, t))
    for x in (f, plotstyle.variant(f, "light")):
        open(x, "w").close()
    os.utime(f, ns=(t, t))                               # (stamped: the current result's)
    pm._stale_figure(job, dict(stem="m1"))
    assert sorted(os.listdir(d)) == ["j002_m1.png", "j002_m2.png"]
