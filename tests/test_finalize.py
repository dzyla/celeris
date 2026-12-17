# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Finalize with what is done (celeris/finalize.py; CPU, ~1 min): a stopped MotionCtf finalized keeps its micrographs
(its cut-short last one dropped), is finished with a `finalized` record and warning, and a Pick on it picks those
micrographs; an Extract on a stopped Pick on a stopped MotionCtf finalizes the chain (refused without chain), and a
Class2D on it is ready and runs on its particles; DeepPick / TemplateMatch end as their runs do; refusals (running,
nothing made, process ending, an input still running, a running Live session's stage job); a stopped Live stage's job
leaves the stage; Resume opens a finalized job again only while nothing used it; the dashboard's endpoints.

    CELERIS_DEVICE=cpu pytest -q tests/test_finalize.py
"""
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from celeris import finalize as fz
from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import scheduler
from celeris.project import Project, particle_uids

APIX, DIAM = 2.0, 120.0
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
QUIET = dict(log=lambda *a: None)


def _micrograph(rng, n=8, size=512):
    yy, xx = np.mgrid[:size, :size]
    img = np.zeros((size, size), np.float32)
    s = DIAM / APIX / 4
    for x, y in rng.uniform(DIAM / APIX, size - DIAM / APIX, (n, 2)):
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + 0.8 * rng.standard_normal(img.shape).astype(np.float32)


def _project(tmp_path, n=4):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(n):
        f = raw / f"m{i}.tif"
        f.write_bytes(b"x" * 64)
        paths.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    return prj, mc, [int(m) for m in prj.movies()["id"]]


def _add_mic(prj, mc, m, rng):
    img = _micrograph(rng)
    path = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
    prj.write_mrc(path, img, APIX, "float16")
    prj.add_micrograph(mc, m, path, APIX, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    time.sleep(0.01)                                 # (rows ordered by when they were written: verify_tail's last)


def _picks(prj, pk, m, rng, n=12):
    g = np.stack(np.meshgrid(np.linspace(150, 850, 4), np.linspace(150, 850, 4)), -1).reshape(-1, 2)
    xy = g[rng.permutation(len(g))[:n]] + rng.uniform(-20, 20, (n, 2))
    prj.add_picks(pk, m, dict(xy_a=xy, score=rng.uniform(0, 1, n), local_std=np.ones(n)), np.ones(n, bool), 0.0)


def _stopped(prj, jobs, status="cancelled", error="stopped by the user"):
    """Marked as a run that ended (its process gone): as the queue leaves a job the user stopped."""
    now = time.time()
    for j in jobs:
        prj.update_params(prj.job(j.id), run_pid=999999, run_host=socket.gethostname(), run_started=now - 30)
        prj.set_status(prj.job(j.id), status, dict(error=error))


def _rows(prj, table, j):
    with prj._db() as c:
        return sorted(int(r[0]) for r in c.execute(f"SELECT movie_id FROM {table} WHERE job_id=?", (j.id,)))


@needs_device
def test_stopped_motionctf_finalized_and_picked(tmp_path):
    """3 of 5 micrographs made, the 3rd cut short on disk: the plan says 3 of 5 and that it drops the 3rd; finalize
    keeps 2, finished, finalized record + warning, micrographs.npz written, run time to the stop; a Pick on it picks
    those 2; finalizing again is refused (final)."""
    rng = np.random.default_rng(0)
    prj, mc, ids = _project(tmp_path, 5)
    for m in ids[:3]:
        _add_mic(prj, mc, m, rng)
    _stopped(prj, [mc])
    p = fz.plan(prj, mc)
    assert p["can"] and p["done"] == 3 and p["total"] == 5 and p["text"] == "3 of 5 movies" and not p["drop"]
    last = prj.micrographs(mc).sort_values("created")
    with open(prj.abs(last["path"].iloc[-1]), "r+b") as f:
        f.truncate(1000)
    stem3 = last["stem"].iloc[-1]
    p = fz.plan(prj, mc)
    assert p["can"] and p["done"] == 2 and list(p["drop"]) == [stem3] and "cut short" in p["drop"][stem3]
    assert _rows(prj, "micrographs", mc) == ids[:3]          # the plan changes nothing
    j = fz.finalize_job(prj, mc, **QUIET)
    assert j.status == "finished" and _rows(prj, "micrographs", mc) == ids[:2]
    s = prj.summary_of(j)
    rec = s["finalized"]
    assert rec["done"] == 2 and rec["total"] == 5 and rec["from_status"] == "cancelled" and rec["dropped"] == [stem3]
    assert rec["error"] == "stopped by the user" and j.params["finalized"]["done"] == 2
    assert any(w.startswith("finalized partial: 2 of 5 movies") for w in s["warnings"]) and "error" not in s
    assert s["micrographs"] == 2 and 25 <= s["seconds"] <= 40
    assert os.path.exists(os.path.join(j.path, "micrographs.npz"))
    with pytest.raises(ValueError, match="finished"):
        fz.finalize_job(prj, mc, **QUIET)
    pk = pl.pick_job(prj, j, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    pl.run(prj, [pk], log=lambda *a: None)
    assert prj.job(pk.id).status == "finished" and _rows(prj, "picks", pk) == ids[:2]


@needs_device
def test_extract_on_a_stopped_chain(tmp_path):
    """MotionCtf (3 made) -> Pick (2 picked) -> Extract (2 extracted), all stopped: finalizing the Extract without its
    chain is refused naming both inputs; with it all three end finished, inputs first; a Class2D on the Extract is
    ready and classifies its particles."""
    rng = np.random.default_rng(1)
    prj, mc, ids = _project(tmp_path, 4)
    for m in ids[:3]:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    for m in ids[:2]:
        _picks(prj, pk, m, rng)
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    pl.run(prj, [ex], movie_ids=ids[:2], finish_jobs=False, log=lambda *a: None)
    assert _rows(prj, "chunks", ex) == ids[:2]
    _stopped(prj, [mc, pk, ex])
    p = fz.plan(prj, ex)
    assert p["can"] and [c["job"] for c in p["chain"]] == [mc.name, pk.name]
    assert p["text"] == "2 of 2 micrographs" and p["chain"][0]["text"] == "3 of 4 movies"
    with pytest.raises(ValueError, match="finalize"):
        fz.finalize_job(prj, ex, chain=False, **QUIET)
    assert all(prj.job(k.id).status == "cancelled" for k in (mc, pk, ex))
    fz.finalize_job(prj, ex, **QUIET)
    for k, n in ((mc, 3), (pk, 2), (ex, 2)):
        k = prj.job(k.id)
        assert k.status == "finished" and prj.summary_of(k)["finalized"]["done"] == n, k.name
    s = prj.summary_of(prj.job(ex.id))
    assert s["particles"] == 24 and s["micrographs"] == 2
    c2 = scheduler.queue_job(prj, "Class2D", dict(particles=ex.id), dict(n_classes=2, n_iter=3, diameter_a=DIAM))
    assert scheduler.next_job(prj).id == c2.id
    scheduler.run_job(prj, prj.job(c2.id), log=lambda *a: None)
    c2 = prj.job(c2.id)
    assert c2.status == "finished"
    assert prj.summary_of(c2)["particles"] == 24


class _CatalogTraffic:
    """catalogdb.connect wrapped: connections opened and COMMITs run while `on` (a network file system pays for both:
    a connection checks the journal and takes locks, a commit writes, syncs and deletes a journal)."""

    def __init__(self, monkeypatch):
        from celeris import catalogdb
        self.connects = self.commits = 0
        self.on = False
        orig = catalogdb.connect

        def connect(*a, **k):
            c = orig(*a, **k)
            if self.on:
                self.connects += 1

            def trace(sql):
                if self.on and sql.lstrip().upper().startswith("COMMIT"):
                    self.commits += 1
            c.set_trace_callback(trace)
            return c
        monkeypatch.setattr(catalogdb, "connect", connect)


def test_finalize_catalog_traffic(tmp_path, monkeypatch):
    """A stopped MotionCtf -> Pick -> Extract chain of 12 micrographs finalized with a handful of catalog connections
    and commits, independent of the micrograph count: one connection for the whole (Project.batch), the duplicate
    distance looked up once per job (pipeline._dedup_distance; jobs.duplicate_distance per micrograph made it 583
    connections for 20 micrographs - 7.9 s on an NFS share, 3.9 s after, 1.2 s with one transaction per set_status), each
    job's end one transaction (Project.transaction: 6 commits a job before). Same particles and micrographs."""
    rng = np.random.default_rng(1)
    n = 12
    prj, mc, ids = _project(tmp_path, n)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    for m in ids:
        _picks(prj, pk, m, rng)
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    pl.run(prj, [ex], finish_jobs=False, log=lambda *a: None)
    _stopped(prj, [mc, pk, ex])
    t = _CatalogTraffic(monkeypatch)
    t.on = True
    fz.finalize_job(prj, ex, **QUIET)
    t.on = False
    assert t.connects <= 8, t.connects              # 4 measured (12 or 40 micrographs alike)
    assert t.commits <= 15, t.commits               # 12 measured: 4 a job (27 before)
    for k in (mc, pk, ex):
        assert prj.job(k.id).status == "finished"
    s = prj.summary_of(prj.job(ex.id))
    assert s["particles"] == 12 * n and s["micrographs"] == n


def test_a_dropped_micrograph_is_dropped_down_the_chain(tmp_path):
    """The stopped MotionCtf's last micrograph is cut short and the stopped Pick and Extract had used it: finalizing the
    Extract drops that micrograph's picks and particles too (the plan says so first), the others stay."""
    rng = np.random.default_rng(7)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    for m in ids:
        _picks(prj, pk, m, rng)
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    pl.run(prj, [ex], finish_jobs=False, log=lambda *a: None)
    _stopped(prj, [mc, pk, ex])
    last = prj.micrographs(mc).sort_values("created")
    with open(prj.abs(last["path"].iloc[-1]), "r+b") as f:
        f.truncate(1000)
    m3, stem3 = int(last["movie_id"].iloc[-1]), last["stem"].iloc[-1]
    p = fz.plan(prj, ex)
    assert p["done"] == 2 and stem3 in p["drop"] and all(stem3 in c["drop"] for c in p["chain"])
    assert _rows(prj, "chunks", ex) == ids                     # the plan changes nothing
    fz.finalize_job(prj, ex, **QUIET)
    keep = sorted(set(ids) - {m3})
    for k, t in ((mc, "micrographs"), (pk, "picks"), (ex, "chunks")):
        assert _rows(prj, t, k) == keep, k.name
        assert stem3 in prj.summary_of(prj.job(k.id))["finalized"]["dropped"]
    assert m3 not in set(prj.table(prj.job(ex.id), "particles").movies())
    assert prj.summary_of(prj.job(ex.id))["particles"] == 24


def test_pickers_finalized(tmp_path):
    """A DeepPick and a TemplateMatch stopped with picks: finished with their counts (their own end, not
    pipeline.finish), the TemplateMatch's poses table without rows of micrographs it never wrote a catalog row for."""
    rng = np.random.default_rng(2)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, prj.job(mc.id))
    dp = prj.new_job("DeepPick", dict(micrographs=mc.id, diameter_a=DIAM), [prj.job(mc.id)], "dp")
    tm = prj.new_job("TemplateMatch", dict(micrographs=mc.id, diameter_a=DIAM), [prj.job(mc.id)], "tm")
    for j in (dp, tm):
        for m in ids[:2]:
            _picks(prj, j, m, rng)
    for m in ids[:2]:
        uid = particle_uids(prj.movie(m)["fingerprint"], prj.picks(tm, m)["xy_a"])
        prj.table(tm, "particles").append(m, dict(uid=uid, rot=np.zeros(len(uid), np.float32)))
    prj.table(tm, "particles").append(ids[2], dict(uid=np.arange(3, 5), rot=np.zeros(2, np.float32)))
    prj.table(tm, "particles").close()
    _stopped(prj, [dp, tm], status="failed", error="RuntimeError: CUDA error")
    for j in (dp, tm):
        p = fz.plan(prj, j)
        assert p["can"] and p["text"] == "2 of 3 micrographs", (j.type, p)
        j = fz.finalize_job(prj, j, **QUIET)
        s = prj.summary_of(j)
        assert j.status == "finished" and s["picks"] == 24 and s["micrographs"] == 2 and "error" not in s
        assert s["finalized"]["from_status"] == "failed" and s["finalized"]["error"].startswith("RuntimeError")
    assert sorted(prj.table(prj.job(tm.id), "particles").movies()) == ids[:2]
    assert prj.summary_of(prj.job(tm.id))["finalized"]["orphans"] == 1


def test_a_filamentnet_finalized_with_no_filaments_says_why(tmp_path):
    """A FilamentNet stopped after a micrograph whose candidates all fall below its threshold: a complete run says no
    filaments were traced and whether lowering the threshold can help; the finalize wrote 0 with the partial warning
    alone."""
    rng = np.random.default_rng(3)
    prj, mc, ids = _project(tmp_path, 2)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, prj.job(mc.id))
    fn = prj.new_job("FilamentNet", dict(micrographs=mc.id, threshold=0.3), [prj.job(mc.id)], "fn")
    xy = np.array([[200.0, 200.0], [230.0, 200.0]])
    prj.add_picks(fn, ids[0], dict(xy_a=xy, score=np.array([0.1, 0.12]), filament_id=np.zeros(2)), np.zeros(2, bool),
                  0.3)
    prj.table(fn, "picks").close()
    _stopped(prj, [fn])
    j = fz.finalize_job(prj, fn, **QUIET)
    s = prj.summary_of(j)
    assert j.status == "finished" and s["picks"] == 0 and s["filaments"] == 0
    assert any(w.startswith("no filaments traced at threshold 0.3 (2 candidates)") for w in s["warnings"]), s["warnings"]
    assert any(w.startswith("finalized ") for w in s["warnings"])


def test_refusals(tmp_path):
    """Not a finalizable type; running; finished; nothing made; its process still ending; an input still running."""
    rng = np.random.default_rng(3)
    prj, mc, ids = _project(tmp_path, 3)
    p = fz.plan(prj, prj.job(mc.inputs[0]))
    assert not p["can"] and "not finalized" in p["why"]                    # an Import
    _stopped(prj, [mc])
    assert "made nothing" in fz.plan(prj, mc)["why"]
    with pytest.raises(ValueError, match="made nothing"):
        fz.finalize_job(prj, mc, **QUIET)
    _add_mic(prj, mc, ids[0], rng)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler", prj.root])
    try:
        prj.update_params(prj.job(mc.id), run_pid=proc.pid, run_host=socket.gethostname())
        assert "still ending" in fz.plan(prj, mc)["why"]
        prj.set_status(prj.job(mc.id), "running")
        prj.update_params(prj.job(mc.id), run_pid=proc.pid, run_host=socket.gethostname())
        assert "running" in fz.plan(prj, mc)["why"]
        pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
        _picks(prj, pk, ids[0], rng)
        _stopped(prj, [pk])
        p = fz.plan(prj, pk)
        assert not p["can"] and f"its input {mc.name} is running" in p["why"]
        with pytest.raises(ValueError, match="running"):
            fz.finalize_job(prj, pk, **QUIET)
    finally:
        proc.kill()
        proc.wait()
    assert prj.job(pk.id).status == "cancelled"


def test_live_stage_job(tmp_path):
    """The pick stage's job of a Live session that runs: refused, with the reason; with the session stopped it is
    finalized, leaves its stage (the card asks for another job) and is no longer live."""
    from celeris import livesession as ls
    rng = np.random.default_rng(4)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, prj.job(mc.id))
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    _picks(prj, pk, ids[0], rng)
    prj.update_params(prj.job(pk.id), live=True)
    _stopped(prj, [pk])
    d = ls.load(prj)
    d["stages"]["motion"].update(job=mc.id, state="running")
    d["stages"]["pick"].update(job=pk.id, state="paused")
    ls.save(prj, d)
    p = fz.plan(prj, pk)
    assert not p["can"] and "Live session" in p["why"]
    with pytest.raises(ValueError, match="Live session"):
        fz.finalize_job(prj, pk, **QUIET)
    d = ls.load(prj)
    for k in d["stages"]:
        d["stages"][k]["state"] = "stopped"
    ls.save(prj, d)
    j = fz.finalize_job(prj, pk, **QUIET)
    assert j.status == "finished" and not j.params.get("live")
    d = ls.load(prj)
    assert d["stages"]["pick"]["job"] is None and d["stages"]["motion"]["job"] == mc.id
    assert any("finalized" in e["text"] for e in d["events"])


def test_resume_of_a_finalized_job(tmp_path):
    """Resume (and Continue) opens a finalized job again while nothing used it: queued, the record moved to
    finalized_before; once a finished job used it, it is final."""
    rng = np.random.default_rng(5)
    prj, mc, ids = _project(tmp_path, 3)
    _add_mic(prj, mc, ids[0], rng)
    _stopped(prj, [mc])
    fz.finalize_job(prj, mc, **QUIET)
    j = scheduler.resume_job(prj, mc, **QUIET)
    s = prj.summary_of(j)
    assert j.status == "queued" and not j.params.get("finalized") and j.params["finalized_before"][0]["done"] == 1
    assert "finalized" not in s and s["resumed"]["was"] == "finalized"
    assert not any(str(w).startswith("finalized") for w in s.get("warnings") or [])
    _stopped(prj, [mc])
    fz.finalize_job(prj, mc, **QUIET)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    prj.set_status(prj.job(pk.id), "finished", {})
    for f in (lambda: scheduler.resume_job(prj, mc, **QUIET), lambda: scheduler.queue_rerun(prj, mc)):
        with pytest.raises(ValueError, match="final"):
            f()
    assert prj.job(mc.id).status == "finished"


def test_dashboard_endpoints(tmp_path):
    """GET /api/project/finalize = the plan; POST finalizes (with the chain); the job list row carries the record."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    rng = np.random.default_rng(6)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    _stopped(prj, [mc])
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    p = c.get("/api/project/finalize", params=dict(job=mc.name)).json()
    assert p["can"] and p["text"] == "2 of 3 movies"
    r = c.post("/api/project/finalize", json=dict(job=mc.name)).json()
    assert r["status"] == "finished" and r["finalized"]["done"] == 2
    assert c.post("/api/project/finalize", json=dict(job=mc.name)).status_code == 400
    row = {x["name"]: x for x in c.get("/api/project").json()["jobs"]}[mc.name]
    assert row["status"] == "finished" and row["summary"]["finalized_partial"] == "2 of 3 movies"
