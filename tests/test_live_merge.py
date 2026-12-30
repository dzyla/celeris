# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Live pick stage with two pickers merged by best peak (livesession._merge_tick, mergepicks.py; CPU, instant): the
stage's Pick and a second picker named in its options (also) both run live, a MergePicks job beside them is what the
extract stage cuts, the session's GPU quota counts them, the stage's stop stops them, and one picker again puts the
stage's own picker back under Extract. On the stand-in chain of test_live_control.

    pytest -q tests/test_live_merge.py
"""
import os

import numpy as np
import pytest

from celeris import livequota, livesession as L, scheduler
from test_live_control import _jobs, _session


def _second_picker(p, mc, n=30):
    pk2 = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), "second")
    rng = np.random.default_rng(1)
    for m in p.movies()["id"]:
        xy = rng.uniform(100, 4000, (n, 2))
        p.add_picks(pk2, int(m), dict(xy_a=xy, score=rng.uniform(0, 5, n)), np.ones(n, bool), 0.1)
    p.set_status(p.job(pk2.id), "finished", {})
    return p.job(pk2.id)


def _row(p, k):
    return {s["stage"]: s for s in L.status(p)["stages"]}[k]


def test_two_pickers_merged_in_a_live_session(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    pk2 = _second_picker(p, mc)
    with pytest.raises(ValueError, match="already a picker"):
        L.set_stage(p, "pick", options=dict(also=[pk.id]))
    with pytest.raises(ValueError, match="merge rule"):
        L.set_stage(p, "pick", options=dict(also=[pk2.id], merge_rule="best"))
    L.set_stage(p, "pick", options=dict(also=f"{pk2.id}"))          # (typed on the page: "12, 15")
    assert L.load(p)["stages"]["pick"]["options"]["also"] == [pk2.id]
    did = L.tick(p)
    assert any("merges the picks of" in t for t in did), did
    m = p.job(_jobs(p, "MergePicks")[-1])
    assert [int(i) for i in m.params["picks"]] == [pk.id, pk2.id] and m.params.get("follow")
    assert m.params.get(livequota.KEY) == "spa" and m.status == "queued"
    # Extract cuts the merge: a new Extract like the stage's (the old one stopped)
    ex2 = p.job(L.load(p)["stages"]["extract"]["job"])
    assert ex2.id != ex.id and int(ex2.params["picks"]) == m.id
    # both pickers live, and members of the session (quota)
    for j in (pk, pk2):
        j = p.job(j.id)
        assert j.params.get("live") and j.status in ("queued", "running"), (j.name, j.status, j.params.get("live"))
        assert livequota.member(p, j)
    row = _row(p, "pick")
    assert row["merge"]["job"] == m.id and [x["id"] for x in row["merge"]["pickers"]] == [pk2.id]
    # the merge may start beside the two live pickers (a CPU job: no GPU to yield)
    for j in (pk, pk2):
        p.update_params(p.job(j.id), run_pid=os.getpid())
        p.set_status(p.job(j.id), "running", {})
    assert scheduler.beside(p, p.job(m.id)) is not None
    for j in (pk, pk2):                     # (queued again, no process: the stop below must not signal this one)
        p.update_params(p.job(j.id), run_pid=None)
        p.set_status(p.job(j.id), "queued", {})
    # a tick with nothing changed makes no second merge
    L.tick(p)
    assert len(_jobs(p, "MergePicks")) == 1
    # the stage stopped: the extra picker and the merge stop with it
    L.set_stage(p, "pick", state="stopped")
    assert p.job(pk2.id).status == "cancelled" and p.job(m.id).status == "cancelled"
    # one picker again: the merge is retired and Extract cuts the stage's picker again
    L.set_stage(p, "pick", state="running", options=dict(also=""))
    L.tick(p)
    assert not L.load(p)["stages"]["pick"].get("merge_job")
    ex3 = p.job(L.load(p)["stages"]["extract"]["job"])
    assert int(ex3.params["picks"]) == pk.id


def test_a_picker_made_queued_goes_beside_the_movie_jobs(tmp_path, monkeypatch):
    """An extra picker or the merged picks' Extract, made queued for the session, is pinned to the GPU the running
    movie jobs use (_chain_gpu), as a resumed one is: spread over the cards, three movie processes left 2D none."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(movies=3, class2d=None, three_d=None))
    monkeypatch.setattr(L.gpus, "_room", lambda g, share: True)
    p.set_status(p.job(mc.id), "running")
    p.set_params(p.job(mc.id), live=True, run_gpus=[1])
    pk2 = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), "second")
    L._make_live(p, "pick", p.job(pk2.id))
    j = p.job(pk2.id)
    assert j.params["gpus"] == "1" and j.params["live_gpus"]


def test_a_merge_job_that_failed_for_good_is_said_on_the_card(tmp_path):
    """The pickers' MergePicks job fails MAX_RETRIES times in a row: it is not queued again - and the Pick card says
    so (stall, an event). Nothing was said: the Extract waited on a failed merge job and the card showed no reason."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    pk2 = _second_picker(p, mc)
    L.set_stage(p, "pick", options=dict(also=[pk2.id]))
    L.tick(p)
    m = p.job(_jobs(p, "MergePicks")[-1])
    for _ in range(L.MAX_RETRIES + 2):
        p.set_status(p.job(m.id), "failed", {"error": "OSError: disk quota exceeded"})
        L.tick(p)
    assert p.job(m.id).status == "failed"                              # given up
    row = _row(p, "pick")
    assert row["stall"] and m.name in row["stall"] and "not started again" in row["stall"], row.get("stall")
    assert any("not started again" in str(e) and m.name in str(e) for e in L.load(p)["events"])
    L.set_stage(p, "pick", state="running")                            # ▶: once more
    L.tick(p)
    assert p.job(m.id).status == "queued" and not L.load(p)["stages"]["pick"].get("merge_gave_up")
