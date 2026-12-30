# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Freeing a running chain's micrographs (micfree.py; Project -> Compute & storage, "Free micrographs already picked and
extracted"; CPU, ~1-2 min: real motion correction of small TIFF movies, real extraction): a micrograph is freed only
once every running / queued job reading it has done it, while MotionCtf, Pick and Extract run beside each other; the
chain goes on with new movies; a new extraction leaves freed micrographs out and says why; a ManualPick waiting on the
micrographs keeps them all; a resume after a crash does not make freed micrographs again nor forget their picks and
particles; the micrograph panel still lists and shows them (previews made before the file goes) and says "freed -
rebuild" where the file is needed; a rebuild makes one again - queued as itself when the MotionCtf has finished, on the
next pass of a running live one - and leaves its picks and particles; the storage card's numbers and endpoints; the Live
session's option frees them by itself.

    CELERIS_DEVICE=cpu pytest -q tests/test_live_purge.py
"""
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from celeris import micfree
from celeris import micview
from celeris import pipeline as pl
from celeris import scheduler
from celeris import storage
from celeris.project import Project

tifffile = pytest.importorskip("tifffile")
APIX, DIAM = 1.0, 60.0


@pytest.fixture
def elsewhere():
    """A live process of its own on this host: jobs marked running in it count as running in another process."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    yield p.pid
    p.kill()
    p.wait()


def _running(prj, j, pid, live=True):
    prj.set_status(prj.job(j.id), "running")
    prj.update_params(prj.job(j.id), run_pid=pid, run_host=socket.gethostname(), run_started=time.time(), live=live)


def _project(tmp_path, n=4):
    rng = np.random.default_rng(3)
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(n):
        tifffile.imwrite(str(raw / f"m{i}.tif"), rng.poisson(2.0, (6, 512, 512)).astype(np.uint8))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(sorted(str(f) for f in raw.iterdir()))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, patches=0, figures="none"))
    ids = [int(m) for m in prj.movies()["id"]]
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=64, micrograph_limits="none"))  # (synthetic CTF fits)
    return prj, mc, pk, ex, ids, rng


def _motion(prj, mc, ids):
    pl.run(prj, [prj.job(mc.id)], movie_ids=ids, log=lambda *a: None, finish_jobs=False)


def _picks(prj, pk, m, rng, n=6):
    """Picks of one micrograph as a Pick job writes them: a jittered grid inside the 512 A micrograph."""
    g = np.stack(np.meshgrid(np.linspace(100, 400, 3), np.linspace(100, 400, 2)), -1).reshape(-1, 2)[:n]
    xy = g + rng.uniform(-5, 5, g.shape)
    prj.add_picks(prj.job(pk.id), m, dict(xy_a=xy, score=rng.uniform(0, 1, len(xy)), local_std=np.ones(len(xy))),
                  np.ones(len(xy), bool), 0.0)


def _extract(prj, ex, ids):
    pl.run(prj, [prj.job(ex.id)], movie_ids=ids, log=lambda *a: None, finish_jobs=False)


def _rows(prj, table, j):
    with prj._db() as c:
        return sorted(int(r[0]) for r in c.execute(f"SELECT movie_id FROM {table} WHERE job_id=?", (j.id,)))


def _mic(prj, mc, m):
    return prj.abs(prj.micrograph(mc, m)["path"])


def _chain_so_far(tmp_path, elsewhere):
    """MotionCtf made 3 of 4 micrographs, Pick picked them, Extract extracted 1: all three running in another process."""
    prj, mc, pk, ex, ids, rng = _project(tmp_path)
    _motion(prj, mc, ids[:3])
    for m in ids[:3]:
        _picks(prj, pk, m, rng)
    _extract(prj, ex, ids[:1])
    for j in (mc, pk, ex):
        _running(prj, j, elsewhere)
    return prj, mc, pk, ex, ids, rng


def test_free_while_the_chain_runs(tmp_path, elsewhere):
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    p = micfree.plan(prj, mc)
    assert p["ids"] == ids[:1] and p["bytes"] > 0                      # picked and extracted: only the first
    assert any("not done yet by" in w and ex.name in w for w in p["why"]) and sum(p["why"].values()) == 2
    st = storage.measure(prj, wait=True)["result"]
    row = next(j for j in st["jobs"] if j["id"] == mc.id)
    assert not row["purge_ok"] and row["free"]["n"] == 1 and row["free"]["bytes"] == p["bytes"]
    with pytest.raises(ValueError):                                   # the whole job: still refused
        prj.purge(prj.job(mc.id))
    stem0 = prj.movie(ids[0])["stem"]
    pdir = os.path.join(prj.job(mc.id).data_path, "Preview")
    assert not os.path.exists(os.path.join(pdir, stem0 + ".png"))     # (the dashboard's worker has not made it)
    stats0 = os.path.join(prj.job(mc.id).data_path, "Stats", stem0 + ".json")
    from celeris import micstore
    assert micstore.write(_mic(prj, mc, ids[0])) is not None          # (a compact copy beside it: freed with it)
    out = micfree.free(prj, mc, log=lambda *a: None)
    assert out["freed"] == 1 and out["previews"] == 3
    assert not os.path.exists(_mic(prj, mc, ids[0])) and os.path.exists(stats0)
    assert not os.path.exists(micstore.cache_path(_mic(prj, mc, ids[0])))
    for k in (".png", ".ps.png", ".json"):                            # the panel's previews, made before
        assert os.path.exists(os.path.join(pdir, stem0 + k))
    assert micfree.freed_ids(prj, mc) == {ids[0]: "freed"}
    assert prj.done(prj.job(mc.id), ids[0]) and ids[0] in pl._done_ids(prj, prj.job(mc.id))    # still done
    # the chain goes on: Extract the other two, a 4th movie through MotionCtf, Pick and Extract
    _extract(prj, ex, ids[1:3])
    _motion(prj, mc, ids[3:])
    _picks(prj, pk, ids[3], rng)
    _extract(prj, ex, ids[3:])
    assert _rows(prj, "chunks", ex) == ids and _rows(prj, "micrographs", mc) == ids
    assert micfree.plan(prj, mc)["ids"] == ids[1:]
    assert micfree.free(prj, mc, n=2, log=lambda *a: None)["freed"] == 2     # at most n, oldest first
    assert set(micfree.freed_ids(prj, mc)) == set(ids[:3])
    micfree.free(prj, mc, log=lambda *a: None)
    assert set(micfree.freed_ids(prj, mc)) == set(ids)
    assert len(prj.table(ex, "particles").read(["uid"])["uid"]) == 4 * 6      # particles untouched
    # a new extraction (another box) leaves them out and says why; a run of it reads no freed file
    ex2 = pl.extract_job(prj, prj.job(pk.id), pl.ExtractSettings(particle_a=DIAM, raw_box=80, micrograph_limits="none"))
    said = []
    tk = pl._takes(prj, [prj.job(ex2.id)], ids, said.append)
    assert tk["ids"] == [] and tk["out"]["freed"] == ids and any("freed" in s for s in said)
    assert pl.pending(prj, prj.job(ex2.id))["left_out"] == {"freed": 4}
    assert "rebuild" in pl.left_out_text(pl.pending(prj, prj.job(ex2.id)))
    with pytest.raises(FileNotFoundError, match="freed"):
        pl._load_mic(prj, prj.job(mc.id), ids[0])


def test_jobs_that_may_read_any_micrograph_keep_them(tmp_path, elsewhere):
    """A ManualPick waiting on the micrographs (or any reader that does not record what it has done) keeps every one;
    a queued re-extraction keeps the ones it has not done; a micrograph whose movie is gone is not freed."""
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    mp = prj.new_job("ManualPick", dict(micrographs=mc.id, diameter_a=DIAM), [mc])
    prj.set_status(mp, "waiting")
    p = micfree.plan(prj, mc)
    assert p["n"] == 0 and p["blocked_by"] and any(mp.name in w for w in p["why"])
    prj.set_status(prj.job(mp.id), "cancelled")
    assert micfree.plan(prj, mc)["ids"] == ids[:1]
    ex2 = pl.extract_job(prj, prj.job(pk.id), pl.ExtractSettings(particle_a=DIAM, raw_box=80, micrograph_limits="none"))
    prj.set_status(prj.job(ex2.id), "queued")
    assert micfree.plan(prj, mc)["n"] == 0                            # ex2 has not extracted it
    prj.set_status(prj.job(ex2.id), "cancelled")
    os.rename(prj.movie(ids[0])["path"], prj.movie(ids[0])["path"] + ".away")
    p = micfree.plan(prj, mc)
    assert p["n"] == 0 and any("movie" in w for w in p["why"])


def test_resume_after_a_crash_keeps_freed_micrographs(tmp_path, elsewhere):
    """The chain's process died: Resume checks its last outputs (verify_tail) - a freed micrograph is not "missing",
    it is not made again and its picks and particles are not forgotten; the resumed run makes nothing again."""
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    _extract(prj, ex, ids[1:3])
    micfree.free(prj, mc, log=lambda *a: None)
    assert set(micfree.freed_ids(prj, mc)) == set(ids[:3])
    now = time.time()
    for j in (mc, pk, ex):
        prj.update_params(prj.job(j.id), run_pid=999999, run_host=socket.gethostname(), run_started=now, live=False)
        prj.set_status(prj.job(j.id), "failed", dict(error="the process ended without finishing"))
    chk = pl.verify_tail(prj, mc, log=lambda *a: None)
    assert chk["redone"] == [] and chk["kept"] == 3
    r = scheduler.resume_job(prj, mc, log=lambda *a: None)
    assert r.status == "queued" and prj.summary_of(r)["resumed"]["redone"] == []
    assert _rows(prj, "picks", pk) == ids[:3] and _rows(prj, "chunks", ex) == ids[:3]
    assert "after_input" not in prj.summary_of(prj.job(pk.id)).get("resumed", {})
    scheduler.run_job(prj, mc, log=lambda *a: None)
    assert prj.job(mc.id).status == "finished"
    assert _rows(prj, "micrographs", mc) == ids                       # the 4th made, the freed ones not again
    assert set(micfree.freed_ids(prj, mc)) == set(ids[:3])
    assert all(not os.path.exists(_mic(prj, mc, m)) for m in ids[:3])


def test_panel_and_rebuild(tmp_path, elsewhere):
    """The panel lists freed micrographs and shows their previews; mic_state says freed and offers Rebuild. A rebuild
    of one micrograph of a finished MotionCtf queues it as itself, which makes that one again (its picks and particles
    stay); on a running live MotionCtf the next pass of the job makes it."""
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    _extract(prj, ex, ids[1:3])
    micfree.free(prj, mc, log=lambda *a: None)
    stems = [prj.movie(m)["stem"] for m in ids]
    rows = {r["stem"] for r in micview.mic_rows(prj, mc)}
    assert set(stems[:3]) <= rows
    assert micview.raw_png(prj.root, mc.id, stems[0])[:4] == b"\x89PNG"      # from its preview
    s = micview.mic_state(prj.root, mc.id, stems[0])
    assert not s["ok"] and s["freed"] and s["rebuild"] and "freed" in s["message"]
    n_parts = len(prj.table(ex, "particles").read(["uid"])["uid"])
    # a running live MotionCtf: marked, made on its next pass (pipeline._live)
    out = micfree.rebuild(prj, mc, [ids[0]], log=lambda *a: None)
    assert not out["queued"] and "live" in out["how"]
    assert micfree.freed_ids(prj, mc)[ids[0]] == "rebuild"
    assert not prj.done(prj.job(mc.id), ids[0]) and ids[0] not in pl._done_ids(prj, prj.job(mc.id))
    tk = pl._takes(prj, [prj.job(pk.id)], [ids[0]], None)                 # the Pick has done it: skipped by _run
    assert tk["ids"] == [ids[0]] and pl._done_ids(prj, prj.job(pk.id)) >= {ids[0]}
    pk2 = pl.pick_job(prj, prj.job(mc.id), pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    tk = pl._takes(prj, [prj.job(pk2.id)], [ids[0]], None)                # a new Pick alone waits for the rebuild
    assert tk["ids"] == [] and tk["out"] == {"freed": [ids[0]]}
    prj.set_status(prj.job(pk2.id), "cancelled")                         # (made running in this process)
    prj.delete_job(prj.job(pk2.id))
    old_lp = pl.LIVE_POLL_S
    pl.LIVE_POLL_S = 0.1
    stop = threading.Event()
    prj.update_params(prj.job(mc.id), run_pid=os.getpid())
    th = threading.Thread(target=pl._live, args=(prj, [prj.job(mc.id)], lambda *a: None, stop), daemon=True)
    try:
        th.start()
        t0 = time.time()
        while not os.path.exists(_mic(prj, mc, ids[0])) and time.time() - t0 < 120:
            time.sleep(0.2)
    finally:
        stop.set()
        th.join(60)
        pl.LIVE_POLL_S = old_lp
    assert os.path.exists(_mic(prj, mc, ids[0])) and ids[0] not in micfree.freed_ids(prj, mc)
    assert set(micfree.freed_ids(prj, mc)) == set(ids[1:3])
    assert micview.mic_state(prj.root, mc.id, stems[0])["ok"]
    # a finished MotionCtf: queued again as itself, makes only that one
    prj.set_status(prj.job(mc.id), "finished")
    for j in (pk, ex):
        prj.set_status(prj.job(j.id), "finished")
    keep = os.path.getmtime(_mic(prj, mc, ids[0]))
    out = micfree.rebuild(prj, mc, [ids[1]], log=lambda *a: None)
    assert out["queued"] and prj.job(mc.id).status == "queued" and not prj.job(mc.id).params.get("live")
    scheduler.run_job(prj, mc, log=lambda *a: None)
    assert prj.job(mc.id).status == "finished"
    assert os.path.exists(_mic(prj, mc, ids[1])) and set(micfree.freed_ids(prj, mc)) == {ids[2]}
    assert os.path.getmtime(_mic(prj, mc, ids[0])) == keep                  # not made again
    assert _rows(prj, "picks", pk) == ids[:3] and _rows(prj, "chunks", ex) == ids[:3]
    assert len(prj.table(ex, "particles").read(["uid"])["uid"]) == n_parts
    with pytest.raises(ValueError):
        micfree.rebuild(prj, mc, [ids[1]], log=lambda *a: None)           # not freed any more


def test_storage_endpoints(tmp_path, elsewhere):
    """/api/project/storage/free/plan, /free and /rebuild_mics (the storage card's buttons)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.storage_api import router
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    app = FastAPI()
    from celeris import webtasks
    app.include_router(router(lambda: prj, scope=webtasks.Fixed(prj)))
    cl = TestClient(app)
    r = cl.post("/api/project/storage/free/plan", json=dict(job=mc.id))
    assert r.status_code == 200 and r.json()["n"] == 1 and "ids" not in r.json()
    r = cl.post("/api/project/storage/free", json=dict(job=mc.id, n=1))
    assert r.status_code == 200 and r.json()["freed"] == 1
    r = cl.post("/api/project/storage/free", json=dict(job=pk.id))
    assert r.status_code == 400
    r = cl.post("/api/project/storage/rebuild_mics", json=dict(job=mc.id, movies=[ids[0]]))
    assert r.status_code == 200 and r.json()["marked"] == 1


def test_live_option_frees_by_itself(tmp_path, elsewhere):
    """The Live session's motion option free_micrographs (off by default): each tick frees what may be freed."""
    from celeris import livesession as L
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    assert L.OPTIONS["motion"]["free_micrographs"] is False
    assert L.free_tick(prj, prj.job(mc.id), dict(free_micrographs=False), {}) is None
    out = L.free_tick(prj, prj.job(mc.id), dict(free_micrographs=True), {})
    assert out and out["freed"] == 1 and set(micfree.freed_ids(prj, mc)) == {ids[0]}
    held = L.free_tick(prj, prj.job(mc.id), dict(free_micrographs=True), dict(reextract_box_a=300.0))
    assert held == {"held": "refine re-extracts the selection from the micrographs (reextract_box_a)"}


def test_a_stopped_extract_keeps_the_micrographs_it_has_not_done(tmp_path, elsewhere):
    """The Extract job was stopped (its stage paused, a failure before its retry) with 1 of 3 picked micrographs
    extracted: the other two were freed - the Live option at its next tick - and its resume left them out. A stopped
    job that made something resumes where it stopped, so its micrographs stay; one another job replaced, or that never
    ran, keeps none."""
    from celeris import livesession as L
    prj, mc, pk, ex, ids, rng = _chain_so_far(tmp_path, elsewhere)
    prj.set_status(prj.job(ex.id), "cancelled", dict(error="stopped by the user"))
    p = micfree.plan(prj, mc)
    assert p["ids"] == ids[:1] and any("not done yet by" in w and "resume or delete" in w for w in p["why"])
    out = L.free_tick(prj, prj.job(mc.id), dict(free_micrographs=True), {})
    assert out["freed"] == 1 and set(micfree.freed_ids(prj, mc)) == {ids[0]}
    scheduler.resume_job(prj, ex, log=lambda *a: None, alone=True)
    tk = pl._takes(prj, [prj.job(ex.id)], ids[:3], lambda *a: None)
    assert tk["ids"] == ids[:3] and not tk["out"].get("freed")        # the resume has its micrographs
    prj.set_status(prj.job(ex.id), "failed", dict(error="x"))
    assert micfree.plan(prj, mc)["n"] == 0
    prj.set_params(prj.job(ex.id), live_replaced=True)                # the session made another Extract in its place
    assert micfree.plan(prj, mc)["ids"] == ids[1:3]
