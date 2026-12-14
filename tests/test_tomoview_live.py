# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running tomography job's page data (tomo_live.py, tomoview.py, tomoview_api.py; CPU, ~20 s): TomoMotionCtf on two
simulated tilt series writes its live file as it goes - every series pending first, the running series' tilts as
they are made (their images on disk when the file names them), then each series done - the page's endpoints answer
from it (overview, tilts with the tilts not made yet marked pending, the cheap /live poll, tilt images, no removal of
tilts on a running job), the preview worker makes previews of the tilts made so far, and the finished outputs
(tilt_series.json, the tilts table) are the same as without the live file, which is gone at the end."""
import json
import os

import mrcfile
import numpy as np
import pytest

from celeris import tomo_live, tomojobs
from celeris import tomoview as tv
from celeris.project import Project
from celeris.tables import ShardedTable

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.array([0.0, 6.0, -6.0, 12.0, -12.0, 18.0, -18.0])      # acquisition order: dose-symmetric


def write_mdoc(path, frames, tilts):
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, frames)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    open(path, "w", encoding="utf-8").write("\n".join(lines))


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tomolive")
    md = tmp / "mdoc"
    md.mkdir()
    for k, name in enumerate(("TS_a", "TS_b")):
        vol, _ = phantom((24, 96, 96), n_beads=8, n_blobs=30, seed=k)
        ims, _ = tilt_series(vol, APIX, TILTS, 85.0, np.zeros((len(TILTS), 2)), (112, 112), noise=0.3, seed=k)
        fdir = md                                   # (the frames beside the mdocs: where the import looks)
        names = []
        for i, (a, im) in enumerate(zip(TILTS, ims)):
            f = fdir / f"{name}_{i:03d}_{a:.1f}.mrc"
            with mrcfile.new(str(f)) as m:
                m.set_data(im[None].astype(np.float32))
                m.voxel_size = APIX
            names.append(str(f))
        write_mdoc(str(md / f"{name}.mdoc"), names, TILTS)
    P = Project(str(tmp / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(md), apix=APIX))
    return P, j1


SETTINGS = dict(ctf="none", measure_gradient=False, axis_search=False)


def run_motion(P, j1, monkeypatch, record=None):
    j = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), SETTINGS)
    monkeypatch.setattr(tomo_live, "EVERY_S", 0.0)                  # (every tilt: the test sees each step)
    if record is not None:
        from celeris import tomo_preprocess
        # (the writer thread's queue waited for: each file seen before the job goes on - images queued before it)
        monkeypatch.setattr(tomo_preprocess._Writer, "call", lambda self, fn: (self.done(), fn()))
        put = tomo_live.LiveTilts._put

        def watch(self, data):
            put(self, data)
            record.append(dict(live=tv.live_state(P, j), ov=tv.overview(P, j),
                               tilts=[tv.tilts(P, j, i) for i in range(2)],
                               files=[(p, os.path.exists(P.abs(p))) for p in
                                      tv.tilt_set(P, j)[1].series[0].get("files", {}).get("micrograph", []) if p]))
        monkeypatch.setattr(tomo_live.LiveTilts, "_put", watch)
    tomojobs.tomo_registry()["TomoMotionCtf"].run(P, j)
    return P.job(j.id)


def test_live_tilt_series_as_the_job_runs(imported, monkeypatch):
    P, j1 = imported
    seen = []
    j = run_motion(P, j1, monkeypatch, seen)
    states = [tuple(x["live"]["state"]) for x in seen]
    assert states[0] == ("pending", "pending")                                   # written when the job starts
    assert ("running", "pending") in states and ("done", "running") in states and states[-1] == ("done", "done")
    assert [x["live"]["rev"] for x in seen] == sorted(x["live"]["rev"] for x in seen)
    first = seen[0]["ov"]
    assert not first["exclude_ok"] and first["removal"] is None and first["live"]["state"] == ["pending", "pending"]
    assert not any(s["micrographs"] for s in first["series"])             # (no image of this job's yet)
    mid = next(x for x in seen if x["live"]["state"] == ["running", "pending"] and 0 < x["live"]["done"][0] < len(TILTS))
    k = mid["live"]["done"][0]
    t0 = mid["tilts"][0]
    assert t0["state"] == "running" and t0["pending"] == [i >= k for i in range(len(TILTS))]
    assert sum(t0["image"]) >= k and all(t0["image"][:k])
    assert all(ok for _, ok in mid["files"])                              # every image it names is on disk
    assert all(mid["tilts"][1]["pending"]) and not any(mid["tilts"][1]["image"])
    half = next(x for x in seen if x["live"]["state"][0] == "done")
    assert half["ov"]["series"][0]["state"] == "done" and half["ov"]["series"][0]["micrographs"]
    assert not any(half["tilts"][0]["pending"])
    # the end: the job's own tilt series, the live file gone, the page's data as for any finished job
    assert not os.path.exists(tomo_live.live_path(j)) and os.path.exists(os.path.join(j.path, "tilt_series.json"))
    assert tv.live_state(P, j)["rev"] == -1 and tv.overview(P, j)["live"] is None
    assert tv.overview(P, j)["exclude_ok"]


def test_outputs_unchanged_by_the_live_file(imported, monkeypatch):
    P, j1 = imported
    a = run_motion(P, j1, monkeypatch)

    class Off(tomo_live.LiveTilts):                  # the same job without the live file
        def write(self, force=False):
            pass
    monkeypatch.setattr(tomo_live, "LiveTilts", Off)
    b = run_motion(P, j1, monkeypatch)
    assert not os.path.exists(tomo_live.live_path(b))

    def text(j):
        s = open(os.path.join(j.path, "tilt_series.json"), encoding="utf-8").read()
        return s.replace(P.rel(j.data_path) + "/", "DATA/").replace(j.dir + "/", "JOB/")
    assert text(a) == text(b)
    def table(j):
        head = json.load(open(os.path.join(j.path, "tilt_series.json"), encoding="utf-8"))
        return ShardedTable(os.path.join(j.path, head.get("tilts") or "tilts")).read()
    ta, tb = (table(j) for j in (a, b))
    assert sorted(ta) == sorted(tb)
    for k in ta:
        assert np.array_equal(np.asarray(ta[k]), np.asarray(tb[k]), equal_nan=np.asarray(ta[k]).dtype.kind == "f"), k


def test_live_endpoints_and_previews(imported, monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.tomoview_api import router
    P, j1 = imported
    j = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), SETTINGS)
    c = TestClient((lambda app: (app.include_router(router(lambda: P)), app)[1])(FastAPI()))
    P.set_status(j, "running")
    # running, nothing written yet: no tilt series of its own (not its input's), the poll says rev 0
    assert c.get("/api/project/tomo/live", params=dict(job=j.name)).json()["rev"] == 0
    ov = c.get("/api/project/tomo/overview", params=dict(job=j.name)).json()
    assert ov["series"] == [] and ov["live"]["rev"] == 0
    # a live file as the job writes it after 3 tilts of the first series (made from a finished run's outputs)
    done = run_motion(P, j1, monkeypatch)
    from celeris.tomo_io import TiltSeriesSet
    fin = TiltSeriesSet.load(P, done)
    src = TiltSeriesSet.load(P, j1)
    lt = tomo_live.LiveTilts(j, src, cols={k: fin.tilts[k] for k in ("drift_a",)}, every_s=0.0, submit=lambda fn: fn())
    lt.start(0, {k: list(v) for k, v in fin.series[0]["files"].items() if k in ("micrograph",)})
    lt.tilt(0, 3)
    lv = c.get("/api/project/tomo/live", params=dict(job=j.name)).json()
    assert lv["state"] == ["running", "pending"] and lv["done"] == [3, 0] and lv["rev"] == lt.rev and lv["status"] == "running"
    t = c.get("/api/project/tomo/tilts", params=dict(job=j.name, ts=0)).json()
    assert t["pending"] == [False] * 3 + [True] * (len(TILTS) - 3) and t["removable"] == [False] * len(TILTS)
    r = c.get("/api/project/tomo/tilt.png", params=dict(job=j.name, ts=0, row=t["rows"][0]))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert c.get("/api/project/tomo/tiltchecks", params=dict(job=j.name, ts=0)).json()["pending"]
    # the preview worker: the tilts made so far (running series: the first 3), nothing of the pending series
    tv._done.clear()
    tv.warm(P, budget_s=30.0, max_jobs=1)          # (the running job first)
    made = {f for dp, _, fs in os.walk(os.path.join(P.root, "data")) for f in fs if f.endswith(".png")}
    want = {tv._key(fin.file(P, 0, "micrograph", int(r))) + ".png" for r in t["rows"][:3]}
    later = {tv._key(fin.file(P, 0, "micrograph", int(r))) + ".png" for r in t["rows"][3:]}
    assert want <= made and not (later & made)
    # a file cut short (a network mount's cached size): the last one read, never an error
    rev = lt.rev
    with open(tomo_live.live_path(j), "r+b") as f:
        f.truncate(100)
    assert c.get("/api/project/tomo/live", params=dict(job=j.name)).json()["rev"] == rev
    lt.finish(0)
    assert c.get("/api/project/tomo/live", params=dict(job=j.name)).json()["state"] == ["done", "pending"]
    lt.remove()
    assert not os.path.exists(os.path.dirname(tomo_live.live_path(j)))
    json.dumps(ov)
