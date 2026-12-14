# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A live Extract started again every ~20 s for ever (230+ runs of
"0 of 0 movies to do" / "the session ended it (0 movies in 1 passes, 190 left undone)"; CPU, instant).

The collection was over and the micrograph gate stage off, so the Extract applied the Motion & CTF page's micrograph
panel limits itself (ExtractSettings.micrograph_limits "panel", miclimits.Gate): 190 picked micrographs outside the
default limits (CTF fit worse than 8 A, astigmatism, defocus) were never to be extracted. The session counted "left"
as the pick job's micrographs less the Extract's (and less what the pick job's own Curate gate left out), so 190 were
always left; it started the finished job again, which left them out again, ended at once, and so on. Now the session
asks the job's own rules (pipeline.pending: the filters of a chain run of it - pick gate, panel limits, purged,
unreadable, no micrograph), the job ends saying what it left out and why (no pass over nothing), the Extract card says
it too, a stage job started again that did nothing IDLE_RESTARTS times in a row is left alone (the card says why; ▶
tries again), and a Stop that lands between a tick's check and its queueing of the job is not undone (the race of a
user's Stop: the tick queued the job, the queue started it, the next tick adopted it - "the stage runs
with it").

    CELERIS_DEVICE=cpu pytest -q tests/test_live_extract_loop.py
"""
import threading
import time

import pytest

from celeris import livesession as L
from celeris import miclimits as ml
from celeris import pipeline as pl
from test_live_gate import _over, _rows, _session


def _left_out_extract(tmp_path, fits=(5.0, 5.0, 5.0, 12.0)):
    """That case in small: four micrographs picked, three extracted, the fourth's CTF fit (12 A) outside the
    panel's default limit (8 A); the micrograph gate off, so the Extract applies the panel's limits itself; live jobs,
    the collection over."""
    p, mc, pk, ex, movies, rng = _session(tmp_path, fits=fits, picked=(0, 1, 2, 3), extracted=(0, 1, 2), gate=None)
    assert L.load(p)["stages"]["micgate"]["state"] == "stopped"
    assert not int(p.job(pk.id).params.get("curate") or 0)
    assert p.job(ex.id).params["micrograph_limits"] == "panel"          # (the Extract default)
    for j in (pk, ex):
        p.update_params(p.job(j.id), live=True)
    _over(p)
    return p, mc, p.job(pk.id), p.job(ex.id), movies


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.05)
    monkeypatch.setattr(pl, "LIVE_REFRESH_S", 0.0)
    monkeypatch.setattr(pl, "finish", lambda project, job, status="finished": project.set_status(
        project.job(job.id), status, dict(project.summary_of(job), status=status)))


def _queue_starts(p, j):
    """What the dashboard's queue does with a queued job: it runs (started now)."""
    j = p.job(j.id)
    if j.status != "queued":
        return False
    time.sleep(0.01)
    p.update_params(j, run_started=time.time())
    p.set_status(p.job(j.id), "running")
    return True


def test_extract_left_out_by_its_panel_limits_is_not_started_again(tmp_path):
    p, mc, pk, ex, movies = _left_out_extract(tmp_path)
    for _ in range(3):
        did = L.tick(p)
        assert p.job(ex.id).status == "finished", (p.job(ex.id).status, did)
        assert not [t for t in did if t.startswith("Extract")], did
    assert pl.pending(p, p.job(ex.id))["todo"] == 0
    row = _rows(p)["extract"]
    assert not row.get("waiting"), row
    assert "1 micrograph left out by the micrograph panel's limits" in row["left_out"], row
    assert "CTF fit" in row["left_out"] and not row.get("stall"), row
    # the limit loosened on the panel: that micrograph passes now - the same job is started again and takes it
    ml.save(p, mc, limits={"ctf_fit_a": [None, 15.0]})
    did = L.tick(p)
    assert p.job(ex.id).status == "queued" and any(t.startswith("Extract: queued for 1 new") for t in did), did
    assert not _rows(p)["extract"].get("left_out")


def test_extract_on_a_cluster_lane_is_not_queued_again_for_what_it_leaves_out(tmp_path):
    """The same disagreement for a stage job that is not live (a cluster lane: queued again when it lags)."""
    p, mc, pk, ex, movies = _left_out_extract(tmp_path)
    p.update_params(ex, live=False, lane=dict(name="cluster1"))
    for _ in range(2):
        did = L.tick(p)
        assert p.job(ex.id).status == "finished", (p.job(ex.id).status, did)


def test_live_extract_ends_saying_what_it_left_out(tmp_path, quick):
    """The job's side: told the collection is over, it ends without a pass over nothing ("0 of 0 movies to do") and
    says which micrographs it left out and why, not "left undone"."""
    p, mc, pk, ex, movies = _left_out_extract(tmp_path)
    p.update_params(ex, live_end=True)
    p.set_status(p.job(ex.id), "running")
    log = []
    out = pl._live(p, [p.job(ex.id)], log.append)
    assert out["processed"] == 0 and out["status"] == "finished", out
    assert not [x for x in log if "movies to do" in x], log
    end = [x for x in log if "the session ended it" in x]
    assert end and "left undone" not in end[0], log
    assert "1 left out by the micrograph panel's limits" in end[0], end
    lv = p.summary_of(p.job(ex.id))["live"]
    assert lv["state"] == "ended" and lv["left_out"]["limits"] == 1 and not lv.get("undone"), lv


def test_a_stage_job_started_again_that_does_nothing_is_left_alone(tmp_path):
    """A brake for any other disagreement: here the fourth micrograph is extractable by every rule, but the job ends
    each time without doing it. After IDLE_RESTARTS starts in a row with nothing done (and nothing new in its input)
    the session leaves it alone and the card says why; ▶ tries once more."""
    p, mc, pk, ex, movies = _left_out_extract(tmp_path, fits=(5.0,) * 4)
    n = getattr(L, "IDLE_RESTARTS", 3)
    starts = 0
    for _ in range(n + 4):
        L.tick(p)
        if _queue_starts(p, ex):
            starts += 1
            j = p.job(ex.id)                       # ... and ends at once, nothing done
            p.update_params(j, run_finished=time.time())
            p.set_status(p.job(ex.id), "finished", dict(p.summary_of(j)))
    assert starts == n, starts
    row = _rows(p)["extract"]
    assert "did nothing" in (row.get("stall") or ""), row
    L.set_stage(p, "extract", state="running")      # ▶
    L.tick(p)
    assert p.job(ex.id).status == "queued"


def test_stop_between_the_ticks_check_and_its_queueing_is_not_undone(tmp_path, monkeypatch):
    """A Stop of the whole session (one request per stage; the first wakes the tick): the Extract's Stop
    arrived after the running tick had checked the stage (t.act) and before it queued the job - set_stage saw the job
    finished (nothing to stop), the tick queued it, the queue started it, the next tick adopted it as "started after
    the stop" and the stage ran again. Now the check and the queueing are one step under the live.json lock: the Stop
    comes after it and cancels the queued job."""
    p, mc, pk, ex, movies = _left_out_extract(tmp_path, fits=(5.0,) * 4)     # (the fourth one really is to do)
    real = L._Tick.act
    th = []

    def act_then_user_stops(self, k):
        r = real(self, k)
        if k == "extract" and r and not th:
            t = threading.Thread(target=lambda: L.set_stage(p, "extract", state="stopped"), daemon=True)
            th.append(t)
            t.start()
            t.join(0.5)                               # (with the lock it waits for the tick's queueing)
        return r
    monkeypatch.setattr(L._Tick, "act", act_then_user_stops)
    L.tick(p)
    monkeypatch.setattr(L._Tick, "act", real)
    assert th, "the tick never came to start the Extract"
    th[0].join(10)
    _queue_starts(p, ex)
    L.tick(p)
    assert L.load(p)["stages"]["extract"]["state"] == "stopped", "the user's Stop was undone by the session"
    assert p.job(ex.id).status not in ("queued", "running"), p.job(ex.id).status
