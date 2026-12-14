# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A live MotionCtf with gain "estimate" waits for movies to estimate the gain from: its Live card says so, not
"caught up - waiting for new movies" (in a simulated collection the motion card read "caught up" for the first
20 movies while 15 of them waited, and again during each re-estimate). pipeline._live notes the state "gain"
(gainest.live_due: wait for N movies / estimating now), livesession._live_text words it for each stage.

    CELERIS_DEVICE=cpu pytest -q tests/test_live_gain_wait.py
"""
import threading
import time

from celeris import gainest as ge
from celeris import livesession as L
from celeris import pipeline as pl
from celeris.project import Project


def _project(tmp_path, n):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(n):
        p = raw / f"m{i:03d}.tif"
        p.write_bytes(b"II*\0" + bytes([i]) * 64)
        paths.append(str(p))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40.0, gain=ge.ESTIMATE, patches=0,
                                                   ctf="none", junk_mask="off", figures="none"))
    return prj, imp, mc


def test_live_due(tmp_path, monkeypatch):
    prj, imp, mc = _project(tmp_path, 3)
    assert ge.live_due(prj, mc, 3) == ("wait", ge.LIVE_MIN_MOVIES)
    assert ge.live_due(prj, mc, ge.LIVE_MIN_MOVIES) == ("estimate", ge.LIVE_MIN_MOVIES)
    assert ge.live_due(prj, mc, 3, ending=True) == ("estimate", 3)         # the session over: from what there is
    rec = dict(groups=[dict(segments=[dict(file="g.mrc")])], movies_available=40)
    monkeypatch.setattr(ge, "read_record", lambda job: rec)
    monkeypatch.setattr(ge, "_files_ok", lambda project, r: True)
    assert ge.live_due(prj, mc, 79) == (None, 0)                           # not doubled: the estimate it has
    assert ge.live_due(prj, mc, 80) == ("estimate", 80)                    # doubled: estimated again now


def test_card_words():
    j = type("J", (), {"params": {}})()
    lv = dict(state="gain", movies=15, need=20, estimating=False)
    assert L._live_text("motion", lv, j) == ("waiting for 5 more movies: 15 of the 20 movies the gain is estimated "
                                             "from are here")       # ("waiting for 15 of the 20" read as 15 to come)
    assert L._live_text("pick", lv, j) == ("waiting for Motion & CTF's gain estimate (15 of the 20 movies the gain is "
                                           "estimated from are here)")
    lv = dict(state="gain", movies=640, estimating=True)
    assert L._live_text("motion", lv, j) == "estimating the gain from the 640 movies so far"
    assert "micrographs follow" in L._live_text("extract", lv, j)
    assert "caught up" in L._live_text("motion", dict(state="waiting"), j)


def test_live_chain_notes_the_gain_wait(tmp_path):
    """3 movies of the 20 a first estimate needs: the running live job's summary says state gain (3 of 20), and the
    log does not say it is caught up."""
    prj, imp, mc = _project(tmp_path, 3)
    stop, logs = threading.Event(), []
    th = threading.Thread(target=pl._live, args=(prj, [mc]), kwargs=dict(log=logs.append, stop=stop), daemon=True)
    th.start()
    lv = {}
    for _ in range(100):
        lv = prj.summary_of(prj.job(mc.id)).get("live") or {}
        if lv.get("state") == "gain":
            break
        time.sleep(0.1)
    stop.set()
    th.join(30)
    assert lv.get("state") == "gain" and lv.get("movies") == 3 and lv.get("need") == ge.LIVE_MIN_MOVIES, lv
    assert not lv.get("estimating")
    assert not [t for t in logs if "caught up" in t], logs
    assert L._live_text("motion", lv, prj.job(mc.id)).startswith("waiting for 17 more movies: 3 of the 20 movies")


def test_micrographs_made_again_keep_their_particles_ids(tmp_path):
    """A new gain estimate makes micrographs again (gainest.live_step -> pipeline.remake_forget): the chain's Pick
    keeps its picks and the particles are extracted again at them from the new micrographs, so their uids - and a
    Select of them - stay. Picked again, positions moved by a fraction of a pixel on the new micrograph and every
    particle got a new uid: EMPIAR-10097 in Live lost 20,049 of the 20,170 particles the user had judged. Here the
    movie is changed before it is made again (as a different gain changes the micrograph); picking it again would
    move the picks."""
    import mrcfile
    import numpy as np
    from test_ctfrefit import APIX, DIAM, _movies
    prj = Project(str(tmp_path / "prj"))
    paths = _movies(str(tmp_path), dfs=(12000.0, 15000.0))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=8, patches=0, figures="none",
                                                   defocus_min_a=5000.0, defocus_max_a=30000.0, patch_ctf="off"))
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", blob_shape="disk"))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, box_px=64))
    sg = [prj.job(mc.id), prj.job(pk.id), prj.job(ex.id)]
    log = lambda *a: None
    pl._run(prj, sg, None, log, finish_jobs=False)
    m0 = int(prj.movies(imp)["id"].iloc[0])
    before = np.sort(np.asarray(prj.table(ex, "particles").read(["uid"], movies=[m0])["uid"]))
    assert len(before) > 0
    picks0 = prj.picks(pk, m0)
    with mrcfile.open(paths[0], mode="r+") as m:           # the remade micrograph differs (another gain)
        m.data[:] = m.data + np.random.default_rng(5).standard_normal(m.data.shape).astype(np.float32)
    sg = [prj.job(j.id) for j in sg]
    kept = pl.remake_forget(prj, sg, [m0])
    assert kept == {m0}
    assert not prj.done(sg[0], m0) and prj.done(sg[1], m0) and not prj.done(sg[2], m0)
    pl._run(prj, sg, [m0], log, finish_jobs=False, reuse_picks=kept)
    assert prj.done(sg[0], m0) and prj.done(sg[2], m0)
    after = np.sort(np.asarray(prj.table(ex, "particles").read(["uid"], movies=[m0])["uid"]))
    assert np.array_equal(before, after)
    assert len(prj.picks(pk, m0)) == len(picks0)
    # what it did before: every job forgot the movie and picked it again - new positions, new uids
    sg = [prj.job(j.id) for j in sg]
    for j in sg:
        prj.forget(j, [m0])
    pl._run(prj, sg, [m0], log, finish_jobs=False)
    again = np.asarray(prj.table(ex, "particles").read(["uid"], movies=[m0])["uid"])
    assert len(np.intersect1d(again, before)) < 0.5 * len(before), (len(again), len(before))
    # without a Pick in the chain nothing is kept
    assert pl.remake_forget(prj, [prj.job(mc.id)], [m0]) == set()
    # a re-gain (gainest.regained): the old micrograph carried another gain's pattern - its picks are made again
    sg = [prj.job(j.id) for j in sg]
    assert pl.remake_forget(prj, sg, [m0], regain={m0}) == set()
    assert not prj.done(sg[1], m0)


def test_only_a_better_estimate_keeps_picks():
    """gainest: a remake within the two estimates' errors with a better sample keeps its picks; a difference past
    the errors (a re-gain) or unknown residuals does not (regained lists those movies once)."""
    from celeris import gainest as ge
    assert ge._only_better(1.2, 2.0, 0.8)                 # 1.8 % better, 1.2 within 1.5 x 2.15
    assert not ge._only_better(4.0, 2.0, 0.8)             # past the errors: a re-gain
    assert not ge._only_better(1.2, None, 0.8)
    ge._regained[7] = {3, 4}
    assert ge.regained(7) == {3, 4} and ge.regained(7) == set()
