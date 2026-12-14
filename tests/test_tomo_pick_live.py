# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running TomoPick / TomoExtract job's page data (tomo_live.LiveSeries, tomoview; CPU, ~30 s): blob picking on two
simulated tomograms writes each tomogram's picks as it finishes - every series pending first, then running, then
done with its picks - and the page's endpoints answer from that file while the job runs (overview: picks per series
and the live card's numbers; the cheap /live poll; picks of a finished series, with its cut-off). The picks seen
while running are the finished job's, the live file is gone at the end. TomoExtract does the same per tilt series."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from celeris import tomo_live, tomojobs
from celeris import tomoview as tv
from celeris.project import Project
from celeris.star import read_star, write_star
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume

from test_tomo_pick_extract import APIX, PSI, ball, write_relion_series

TILTS = np.arange(-60, 61, 6.0)
NAMES = ("TS_a", "TS_b")


@pytest.fixture(scope="module")
def tomos(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("picklive")
    rng = np.random.default_rng(3)
    rows = []
    for k, name in enumerate(NAMES):
        shape = (24, 64, 64)
        vol = np.zeros(shape, np.float32)
        for _ in range(4 + 2 * k):
            ball(vol, np.array([rng.uniform(12, 52), rng.uniform(12, 52), rng.uniform(9, 15)]), 2.5, 1.0)
        A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
        shifts = rng.normal(0, 10, (len(TILTS), 2))
        ims = -project_volume(vol, APIX, A, shifts, (80, 80))
        ims += rng.normal(0, 0.2 * ims.std(), ims.shape).astype(np.float32)
        p = write_relion_series(str(tmp / "rel" / name), name, ims, TILTS, shifts, 25000.0, APIX, (64, 64, 24))
        rows.append(read_star(p)["global"])
    star = str(tmp / "rel" / "tilt_series.star")
    write_star(star, {"global": pd.concat(rows, ignore_index=True)})
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=240.0, halves=False,
                                                                         size_a=(640.0, 640.0)))
    reg["TomoReconstruct"].run(P, j2)
    return P, j2


def recorded(monkeypatch, P, j, run):
    """Run a job with every live write recorded (the page's answers at that moment)."""
    seen = []
    put = tomo_live.LiveSeries._put

    def watch(self, data):
        put(self, data)
        x = dict(live=tv.live_state(P, j), ov=tv.overview(P, j))
        done = [i for i, s in enumerate(x["ov"]["series"]) if s["state"] == "done"]
        x["picks"] = {i: tv.picks(P, j, i) for i in done}
        seen.append(json.loads(json.dumps(x)))      # (what the page gets: JSON)

    def write_now(self):                             # (each write seen before the job goes on, not on the thread)
        if not (self.failed or self.closed):
            self.rev += 1
            watch(self, self._snapshot())
    monkeypatch.setattr(tomo_live.LiveSeries, "_write", write_now)
    P.set_status(j, "running")
    out = run()
    return seen, out


def test_live_picks_per_tomogram(tomos, monkeypatch):
    P, j2 = tomos
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=50.0, ctf=False))
    seen, summ = recorded(monkeypatch, P, j, lambda: tomojobs.tomo_registry()["TomoPick"].run(P, j))
    states = [tuple(x["live"]["state"]) for x in seen]
    assert states[0] == ("pending", "pending")
    assert ("running", "pending") in states and ("done", "running") in states and states[-1] == ("done", "done")
    assert [x["live"]["rev"] for x in seen] == sorted(x["live"]["rev"] for x in seen)
    first = seen[0]["ov"]
    assert first["picks"] and first["pick_kind"] == "picks" and first["live_series"]["done"] == 0
    assert all(s["picks"] is None and s["tomogram"] for s in first["series"])     # (the input's tomograms, no picks)
    half = next(x for x in seen if x["live"]["state"] == ["done", "running"])
    ls = half["ov"]["live_series"]
    per = {p["name"]: p for p in summ["series"]}
    assert ls["done"] == 1 and ls["total"] == 2 and ls["left"] == 1 and ls["order"] == ["TS_a"]
    assert ls["picks"] == per["TS_a"]["picks"] and ls["rows"][0]["threshold"] == per["TS_a"]["threshold"]
    assert ls["left_s"] is not None and ls["rows"][1] is None
    assert half["ov"]["series"][0]["picks"] == [per["TS_a"]["picks"], per["TS_a"]["candidates"]]
    pk = half["picks"]["0"]
    assert pk["n"] == per["TS_a"]["candidates"] and sum(pk["keep"]) == per["TS_a"]["picks"]
    assert pk["threshold"] == per["TS_a"]["threshold"] and not pk["can_rethreshold"]
    # the end: the job's own tables, the same picks, no live file
    assert not os.path.exists(tomo_live.series_live_path(P.job(j.id)))
    P.set_status(j, "finished", summ)
    ov = tv.overview(P, j)
    assert "live_series" not in ov and ov["live"] is None and tv.live_state(P, j)["rev"] == -1
    end = tv.picks(P, j, 0)
    assert end["uid"] == pk["uid"] and end["keep"] == pk["keep"] and np.allclose(end["xyz"], pk["xyz"])
    assert seen[-1]["ov"]["live_series"]["picks"] == summ["picks"]


def test_live_particles_per_series(tomos, monkeypatch):
    P, j2 = tomos
    reg = tomojobs.tomo_registry()
    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=50.0, ctf=False))
    reg["TomoPick"].run(P, jp)
    j = tomojobs.new_job(P, "TomoExtract", dict(picks=jp.id), dict(bin=2.0, box=16, crop=12, dtype="float32"))
    seen, summ = recorded(monkeypatch, P, j, lambda: reg["TomoExtract"].run(P, j))
    assert seen[0]["live"]["state"] == ["pending", "pending"] and seen[-1]["live"]["state"] == ["done", "done"]
    mid = next(x for x in seen if x["live"]["state"].count("done") == 1)
    ls = mid["ov"]["live_series"]
    k = ls["state"].index("done")
    row = next(p for p in summ["series"] if p["name"] == ls["names"][k])
    assert ls["kind"] == "particles" and mid["ov"]["pick_kind"] == "particles" and ls["picks"] == row["particles"]
    assert mid["picks"][str(k)]["n"] == row["particles"]
    assert not os.path.exists(tomo_live.series_live_path(P.job(j.id)))


@pytest.mark.skipif(os.environ.get("CELERIS_DEVICE") != "cpu", reason="CELERIS_FAKE_DEVICES stands in for GPUs on the CPU")
def test_live_template_picks_on_several_devices(tomos, monkeypatch, tmp_path):
    """Template matching on two (fake) devices: each tomogram's picks reach the page when its device finishes it -
    before the job's own series loop - and are the finished job's."""
    import mrcfile
    from test_tomo_pick_extract import particle_map
    P, j2 = tomos
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "2")
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(np.pad(particle_map(), 2))
        m.voxel_size = APIX
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="template", reference=ref, diameter_a=180.0,
                                                                    angle_step_deg=30.0, ctf=False, lowpass_a=20.0,
                                                                    gpus="all"))
    seen, summ = recorded(monkeypatch, P, j, lambda: tomojobs.tomo_registry()["TomoPick"].run(P, j))
    assert seen[-1]["live"]["state"] == ["done", "done"]
    per = {p["name"]: p for p in summ["series"]}
    for x in seen:
        ls = x["ov"]["live_series"]
        for i, r in enumerate(ls["rows"]):
            if r:
                assert (r["picks"], r["candidates"], r["threshold"]) == \
                    tuple(per[ls["names"][i]][k] for k in ("picks", "candidates", "threshold"))
    P.set_status(j, "finished", summ)
    for i in range(2):
        end = tv.picks(P, j, i)
        live = seen[-1]["picks"][str(i)]
        assert end["uid"] == live["uid"] and end["keep"] == live["keep"]


def test_no_live_results_once_the_job_ended(tomos, monkeypatch):
    """A failed run removes its live file; a file left by a run that ended without cleaning up (a stop's SIGKILL, a
    crash) is not read: the page shows no live card, no live picks for a job that is not running."""
    from celeris import tomo_pick
    P, j2 = tomos
    j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=50.0, ctf=False))
    P.set_status(j, "running")
    path = tomo_live.series_live_path(P.job(j.id))
    seen = []

    def boom(*a, **k):
        seen.append(os.path.exists(path))
        raise RuntimeError("disk full")
    monkeypatch.setattr(tomo_pick, "save_picks", boom)
    with pytest.raises(RuntimeError):
        tomojobs.tomo_registry()["TomoPick"].run(P, j)
    assert seen == [True] and not os.path.exists(path)          # (written while it ran, gone when it failed)
    # a file the run could not remove: read while running, not once stopped / failed
    lv = tomo_live.LiveSeries(P.job(j.id), list(NAMES), "picks", print)
    lv.done("TS_a", dict(x_a=[1.0, 2.0], y_a=[1.0, 2.0], z_a=[0.0, 0.0], score=[1.0, 2.0], keep=[True, True]),
            dict(picks=2, candidates=2))
    lv.flush()
    assert os.path.exists(path)
    assert tv.series_live(P.job(j.id)) is not None and "live_series" in tv.overview(P, j)
    for status in ("cancelled", "failed"):
        P.set_status(j, status)
        assert tv.series_live(P.job(j.id)) is None
        ov = tv.overview(P, j)
        assert "live_series" not in ov and all(s["picks"] is None for s in ov["series"])
        assert tv.live_state(P, j)["names"] == []
