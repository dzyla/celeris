# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session against the queue and the GPU ledger: a stage's job cleared, the session's GPU quota and a ticket
kept for a job it refuses, Change inputs of a stage's job. CPU only (the fake machine of test_gpulock).

    pytest -q tests/test_live_review_seams.py
"""
import pytest

from celeris import gpulock, livegraph, livequota, scheduler
from celeris import livesession as L
from celeris import pipeline as pl
from celeris.project import Project
from test_gpulock import _job, env  # noqa: F401 - the fake machine of test_gpulock
from test_live_control import _session
from test_live_safeguards import _chain


def test_a_live_job_marked_running_is_not_cleared_before_its_process_says_how_it_runs(tmp_path):
    """The queue marks a job running before its process writes run_live (on a cluster lane: while it pends): cleared
    then, the live job went on with no stage."""
    p, imp, mc = _chain(tmp_path)
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id, state="running")
    p.set_status(p.job(mc.id), "running", {})
    assert p.job(mc.id).params.get("live") is True and p.job(mc.id).params.get("run_live") is None
    with pytest.raises(ValueError, match="stop the Motion"):
        L.set_stage(p, "motion", job="")
    p.set_params(p.job(mc.id), run_live=False)                 # one that runs as an ordinary job is cleared as before
    L.set_stage(p, "motion", job="")
    assert L.load(p)["stages"]["motion"]["job"] is None


def test_a_waiting_live_job_is_cancelled_when_its_stage_is_cleared(tmp_path):
    p, imp, mc = _chain(tmp_path)
    pk = pl.pick_job(p, mc, pl.PickSettings(diameter_a=150.0, figures="none"))
    L.set_stage(p, "import", job=imp.id)
    L.set_stage(p, "motion", job=mc.id)
    L.set_stage(p, "pick", job=pk.id, state="running")
    p.set_status(p.job(pk.id), "waiting", {})
    L.set_stage(p, "pick", job="")
    assert L.load(p)["stages"]["pick"]["job"] is None and p.job(pk.id).status == "cancelled"


def test_a_cleared_job_that_gave_its_gpu_back_is_not_suspended_for_ever(tmp_path):
    """A worker between passes (cancelled, live_yield) reads "suspended" to the queue until its stage wakes it; with
    the stage cleared nothing does, and a job made on it never became ready."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(pk.id), "cancelled", {})
    p.set_params(p.job(pk.id), live=True, live_yield=True, run_live=True)
    assert scheduler.job_status(p.job(pk.id), p) == "suspended"
    L.set_stage(p, "pick", job="")
    assert scheduler.job_status(p.job(pk.id), p) != "suspended"
    nxt = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    got = scheduler.next_job(p)
    assert got is not None and got.id == nxt.id


def test_a_job_the_quota_refuses_keeps_no_ticket(tmp_path, env):  # noqa: F811
    p, other = Project(str(tmp_path / "P")), Project(str(tmp_path / "O"))
    px = scheduler.claim_job(other, _job(other, gpus="auto"), [0])          # another project's job has the only card
    assert px.gpus == [0]
    with livequota.making("spa"):
        s = _job(p, gpus="auto")
    assert scheduler.claim_job(p, s, [0]) is None                        # the session's job waits with a ticket
    key = gpulock.job_key(p.root, s.id)
    assert key in gpulock.ledger()._tickets
    livequota.set_quota(p, gpus=[1])                                      # (a GPU this queue does not have)
    assert scheduler.claim_job(p, s, [0]) is None
    assert "session GPU quota" in p.summary_of(p.job(s.id)).get("gpu_wait", "")
    assert key not in gpulock.ledger()._tickets
    px.hold.release()
    assert scheduler.claim_job(other, _job(other, gpus="auto"), [0]) is not None     # the free card is not kept for it


@pytest.mark.parametrize("ledger", [False, True])
def test_more_gpus_than_the_quota_allows_is_said(tmp_path, env, monkeypatch, ledger):  # noqa: F811
    if not ledger:
        monkeypatch.setattr(gpulock, "ledger", lambda: None)
        monkeypatch.setattr(scheduler, "free_gb_nvidia", lambda g: 40.0)
    p = Project(str(tmp_path / "P"))
    livequota.set_quota(p, max_gpus=1)
    with livequota.making("spa"):
        j = _job(p, "Refine3D", gpus="any:2")
    assert scheduler.claim_job(p, j, [0, 1, 2]) is None
    why = p.summary_of(p.job(j.id)).get("gpu_wait")
    assert "session GPU quota: it asks for 2 GPUs" in why, why
    livequota.set_quota(p, max_gpus=2)                                    # within the quota it starts
    assert len(scheduler.claim_job(p, j, [0, 1, 2]).gpus) == 2


def test_a_job_over_the_quota_keeps_no_cards_from_other_jobs(tmp_path, env):  # noqa: F811
    p, other = Project(str(tmp_path / "P")), Project(str(tmp_path / "O"))
    livequota.set_quota(p, max_gpus=1)
    with livequota.making("spa"):
        j = _job(p, "Refine3D", gpus="0,1")
    for _ in range(3):                                                    # (every queue pass asks again)
        assert scheduler.claim_job(p, j, [0, 1, 2]) is None
    got = [scheduler.claim_job(other, _job(other, gpus="auto"), [0, 1, 2]) for _ in range(3)]
    assert sorted(g.gpus[0] for g in got) == [0, 1, 2]


def test_change_inputs_of_a_stage_job_is_refused(tmp_path):
    """A queued stage job without the live mark (ab initio) was made again under a new number; the stage kept naming
    the old, cancelled one, which the delete safeguard would not move to the Trash."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    sel = p.select(ex, L._extracted_uids(p, ex)[:50], label="half")
    im = scheduler.queue_job(p, "InitialModel", dict(class2d=ex.id), {})
    L.set_stage(p, "abinitio", job=im.id)
    assert not p.job(im.id).params.get("live") and im.id in livequota.stage_job_ids(p)
    with pytest.raises(ValueError, match="Live session's job"):
        scheduler.change_inputs(p, im.id, {"class2d": sel.id})
    assert L.load(p)["stages"]["abinitio"]["job"] == im.id and p.job(im.id).status in ("queued", "waiting")
    assert len(p.jobs("InitialModel")) == 1


def test_positions_that_are_not_a_mapping_are_refused(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        livegraph.set_positions(Project(str(tmp_path / "P")), [["import", 1, 2]])
