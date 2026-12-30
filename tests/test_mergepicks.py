# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MergePicks: two picking jobs' picks as one set, the best peak kept per particle (rank / score / first rules, a
consensus by min_sources), written as a picks table that Extract cuts. CPU, seconds: noise micrographs, candidates
written directly (no picking)."""
import os

import numpy as np
import pytest

from celeris import mergepicks as mp
from celeris.project import Project

APIX, D = 2.0, 60.0


def test_merge_keeps_the_best_peak_by_rank():
    # input 0 (scores 0..1) and input 1 (scores 10..1000, another scale) share one particle at (100, 100)
    a_xy = np.array([[100.0, 100.0], [400.0, 400.0], [700.0, 700.0]])
    a_sc = np.array([0.2, 0.9, 0.5])                    # (100, 100) is input 0's worst pick: percentile 1/3
    b_xy = np.array([[105.0, 100.0], [900.0, 900.0]])
    b_sc = np.array([1000.0, 10.0])                     # (105, 100) is input 1's best: percentile 1
    m = mp.merge([a_xy, b_xy], [a_sc, b_sc], 30.0, "rank")
    got = {tuple(np.round(x)): (int(s), int(n)) for x, s, n in zip(m["xy"], m["source"], m["n_sources"])}
    assert got == {(105.0, 100.0): (1, 2), (400.0, 400.0): (0, 1), (700.0, 700.0): (0, 1), (900.0, 900.0): (1, 1)}
    assert np.all((m["score"] > 0) & (m["score"] <= 1))
    raw = dict(zip(map(tuple, np.round(m["xy"])), m["raw_score"]))
    assert raw[(105.0, 100.0)] == 1000.0
    # score: the raw values (input 1's 1000 wins as well); first: input 0 wins every shared particle
    s = mp.merge([a_xy, b_xy], [a_sc, b_sc], 30.0, "score")
    assert len(s["xy"]) == 4 and 1 in s["source"][s["n_sources"] == 2]
    f = mp.merge([a_xy, b_xy], [a_sc, b_sc], 30.0, "first")
    shared = f["xy"][f["n_sources"] == 2]
    assert np.allclose(shared, [[100.0, 100.0]]) and np.all((f["score"] > 0) & (f["score"] <= 1))
    # consensus: only the particle both found
    c = mp.merge([a_xy, b_xy], [a_sc, b_sc], 30.0, "rank", min_sources=2)
    assert np.allclose(c["xy"], [[105.0, 100.0]]) and c["n_sources"].tolist() == [2]
    # picks farther apart than the distance stay two particles; nothing in: nothing out
    assert len(mp.merge([a_xy, b_xy], [a_sc, b_sc], 4.0)["xy"]) == 5
    e = mp.merge([np.zeros((0, 2)), np.zeros((0, 2))], [np.zeros(0), np.zeros(0)], 30.0)
    assert len(e["xy"]) == 0


def _project(tmp_path, n_mics=2):
    """Import + MotionCtf with noise micrographs and two finished Pick jobs: a grid (blob) and the same grid shifted
    by 5 A in every other point plus points of its own (learned)."""
    from celeris.preprocess import CTFFit
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(apix=APIX, dose_total=50.0, bin=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1,
                                       patch_ctf="off", movies=imp.id), [imp], "syn")
    rng = np.random.default_rng(0)
    for i in range(1, n_mics + 1):
        with prj._db() as c:
            c.execute("INSERT INTO movies VALUES (?,?,?,?,?,?,?)", (i, f"/syn/mic{i:02d}.tif", f"mic{i:02d}", "",
                                                                     f"{i:064x}", imp.id, 0.0))
        path = os.path.join(mc.data_path, "Micrographs", f"mic{i:02d}.mrc")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        mic = rng.standard_normal((512, 512)).astype(np.float32)
        prj.write_mrc(path, mic, APIX, "float32")
        prj.add_micrograph(mc, i, path, APIX, mic.shape, CTFFit(15000.0, 15000.0, 0.0, 6.0, 0.0, {}))
    prj.set_status(imp, "finished", dict(movies=n_mics))
    prj.set_status(mc, "finished", dict(micrographs=n_mics))
    gx, gy = np.meshgrid(np.linspace(150, 850, 8), np.linspace(150, 850, 4))
    grid = np.stack([gx.ravel(), gy.ravel()], 1)          # 32 points 100 x 233 A apart
    jobs = []
    for k, label in enumerate(("blob", "learned")):
        pk = prj.new_job("Pick", dict(diameter_a=D, dark=True, threshold=0.5, max_std=2.0, max_mean=3.0,
                                      micrographs=mc.id, figures="none"), [mc], label)
        for i in range(1, n_mics + 1):
            if k == 0:
                xy, score = grid, np.linspace(0.1, 0.9, len(grid))
            else:                                        # 16 of the grid's points 5 A off, 4 points of its own
                own = np.array([[200.0, 200.0], [300.0, 500.0], [600.0, 260.0], [800.0, 400.0]])
                xy = np.concatenate([grid[::2] + [5.0, 0.0], own])
                score = np.linspace(0.6, 0.99, len(xy))
            keep = np.ones(len(xy), bool)
            keep[0] = False                              # below the threshold: never merged
            prj.add_picks(pk, i, dict(xy_a=xy, score=score, local_std=np.ones(len(xy)),
                                      local_mean=np.zeros(len(xy)), inside=np.ones(len(xy))), keep, 0.5)
        prj.consolidate(pk)
        prj.set_status(pk, "finished", dict(picks=int(keep.sum()) * n_mics))
        jobs.append(prj.job(pk.id))
    return prj, mc, jobs


def test_mergepicks_job_and_extract(tmp_path):
    from celeris import pipeline as pl
    from celeris.jobs import new_job
    from celeris.scheduler import CPU_JOBS, run_job
    prj, mc, (a, b) = _project(tmp_path)
    assert "MergePicks" in CPU_JOBS
    with pytest.raises(ValueError, match="two or more"):
        new_job(prj, "MergePicks", {"picks": [str(a.id)]})
    j = new_job(prj, "MergePicks", {"picks": [str(a.id), str(b.id)]})
    assert j.params["micrographs"] == mc.id and j.params["diameter_a"] == D and j.params["picks"] == [a.id, b.id]
    run_job(prj, j, log=lambda *a: None, auto_select=False)
    s = prj.summary_of(j)
    # per micrograph: blob keeps 31 (grid[0] off), learned keeps 19 (its grid[0] off): 15 shared grid points
    # (grid[2], grid[4] .. grid[30]) -> 31 + 4 own = 35
    assert prj.job(j.id).status == "finished" and s["picks"] == 2 * 35 and s["micrographs"] == 2
    p = prj.picks(j, 1)
    assert len(p["xy_a"]) == 35 and p["keep"].all() and set(np.unique(p["source"])) == {0.0, 1.0}
    assert int((p["n_sources"] == 2).sum()) == 15
    # Extract takes it as it takes a Pick job (new_job checks the input)
    ex = new_job(prj, "Extract", {"picks": j.id}, {"box_px": 64, "raw_box": 64})
    pl.run(prj, [prj.job(ex.id)])
    assert prj.summary_of(ex)["particles"] == 2 * 35


def test_mergepicks_refuses(tmp_path):
    from celeris.jobs import new_job
    prj, mc, (a, b) = _project(tmp_path, n_mics=1)
    with pytest.raises(ValueError, match="repeated"):
        new_job(prj, "MergePicks", {"picks": [str(a.id), str(a.id)]})
    with pytest.raises(ValueError):
        new_job(prj, "MergePicks", {"picks": [str(a.id), str(b.id)]}, {"rule": "best"})
    with pytest.raises(ValueError):
        new_job(prj, "MergePicks", {"picks": [str(a.id), str(b.id)]}, {"min_sources": "3"})
    # filament picks: refused
    f = prj.new_job("Pick", dict(a.params, filament_width_a=50.0), [mc], "fil")
    prj.set_status(f, "finished", dict(picks=0))
    with pytest.raises(ValueError, match="filaments"):
        new_job(prj, "MergePicks", {"picks": [str(a.id), str(f.id)]})
    # another Motion & CTF job's micrographs
    mc2 = prj.new_job("MotionCtf", dict(mc.params), [prj.job(1)], "other")
    prj.set_status(mc2, "finished", dict(micrographs=0))
    c = prj.new_job("Pick", dict(a.params, micrographs=mc2.id), [mc2], "other")
    prj.set_status(c, "finished", dict(picks=0))
    with pytest.raises(ValueError, match="one Motion & CTF"):
        new_job(prj, "MergePicks", {"picks": [str(a.id), str(c.id)]})


def test_mergepicks_follows_a_running_picker(tmp_path, monkeypatch):
    """Started beside a picker that still runs (follow): the micrographs both have picked at once, the next one when
    the running picker adds it, and the job ends after the picker; the scheduler lets it start beside a running Pick."""
    import threading
    import time
    from celeris import pipeline as pl
    from celeris.jobs import new_job
    from celeris.scheduler import FOLLOWS, beside
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.05)
    prj, mc, (a, b) = _project(tmp_path)
    # b runs in this process and has picked micrograph 1 only
    with prj._db() as c:
        c.execute("DELETE FROM picks WHERE job_id=? AND movie_id=2", (b.id,))
    rows = prj.table(b, "picks").read(movies=[2])
    prj.update_params(b, run_pid=os.getpid())
    prj.set_status(b, "running", {})
    assert "MergePicks" in FOLLOWS and "MergePicks" in FOLLOWS["Extract"]
    j = new_job(prj, "MergePicks", {"picks": [str(a.id), str(b.id)]})
    prj.update_params(j, follow=True)
    j = prj.job(j.id)
    assert beside(prj, j) is not None and beside(prj, j).id == b.id
    out = {}
    th = threading.Thread(target=lambda: out.update(s=mp.run_mergepicks(prj, j, log=lambda *x: None)))
    th.start()
    for _ in range(200):
        if len(prj.pick_table(j)) == 1:
            break
        time.sleep(0.02)
    assert prj.pick_table(j)["movie_id"].tolist() == [1] and th.is_alive()
    xy = np.stack([rows["x_a"], rows["y_a"]], 1)
    prj.add_picks(b, 2, dict(xy_a=xy, score=rows["score"], local_std=rows["local_std"],
                             local_mean=rows["local_mean"], inside=rows["inside"]), rows["keep"], 0.5)
    prj.set_status(b, "finished", dict(picks=38))
    th.join(10)
    assert not th.is_alive() and out["s"]["micrographs"] == 2 and out["s"]["picks"] == 2 * 35
    assert prj.job(j.id).status == "finished"


def test_consensus_is_judged_before_the_best_peak():
    # input 0: a strong pick at 0 and a weaker one at 9 A; input 1: a pick at 18 A. Distance 10 A, two inputs needed:
    # the pick at 9 A (input 0) and the one at 18 A (input 1) agree; the one at 0 has no other input within 10 A
    a_xy, a_sc = np.array([[0.0, 0.0], [9.0, 0.0]]), np.array([0.9, 0.1])
    b_xy, b_sc = np.array([[18.0, 0.0]]), np.array([0.5])
    m = mp.merge([a_xy, b_xy], [a_sc, b_sc], 10.0, "rank", min_sources=2)
    assert len(m["xy"]) == 1 and m["n_sources"].tolist() == [2]
    assert np.allclose(m["xy"], [[9.0, 0.0]]) or np.allclose(m["xy"], [[18.0, 0.0]])
    # the union is unchanged: the best peak at 0 kept, 9 A dropped beside it, 18 A its own particle
    u = mp.merge([a_xy, b_xy], [a_sc, b_sc], 10.0, "rank")
    assert sorted(map(tuple, np.round(u["xy"]))) == [(0.0, 0.0), (18.0, 0.0)]


def test_a_changed_input_is_merged_again(tmp_path):
    from celeris.jobs import new_job
    from celeris.scheduler import run_job
    prj, mc, (a, b) = _project(tmp_path)
    j = new_job(prj, "MergePicks", {"picks": [str(a.id), str(b.id)]})
    run_job(prj, j, log=lambda *x: None, auto_select=False)
    assert mp.todo(prj, prj.job(j.id)) == []
    n1 = len(prj.picks(j, 1)["xy_a"])
    # micrograph 1 of the first input keeps fewer picks now (a new threshold): only it is merged again
    with prj._db() as c:
        c.execute("UPDATE picks SET n_kept=n_kept-1, threshold=0.6 WHERE job_id=? AND movie_id=1", (a.id,))
    z = prj.picks(a, 1)
    keep = z["keep"].copy()
    keep[np.flatnonzero(keep)[-1]] = False
    prj.add_picks(a, 1, {k: v for k, v in z.items() if k not in ("keep", "threshold")}, keep, 0.6)
    assert mp.todo(prj, prj.job(j.id)) == [1]
    mp.merge_movies(prj, prj.job(j.id), [1], log=lambda *x: None)
    assert mp.todo(prj, prj.job(j.id)) == []
    assert len(prj.picks(j, 1)["xy_a"]) <= n1 and len(prj.picks(j, 2)["xy_a"]) == n1


def test_rank_is_independent_of_the_inputs_thresholds():
    """Rank as a percentile among an input's KEPT picks would let raising one picker's threshold change which pick
    wins a shared particle (5 of 10 true particles took another coordinate - another uid, poses carried by uid
    lost). The percentile is among every candidate of the input on the micrograph, kept or not."""
    rng = np.random.default_rng(3)
    true = rng.uniform(100, 3900, (10, 2))
    a_xy, a_sc = true, rng.uniform(0.5, 1.0, 10)                       # picker A: the 10 true particles
    junk = rng.uniform(100, 3900, (990, 2))
    b_all_xy = np.concatenate([true + rng.normal(0, 3, (10, 2)), junk])   # picker B: the same 10 and 990 junk
    b_all_sc = np.concatenate([rng.uniform(5.0, 6.0, 10), rng.uniform(0.0, 4.0, 990)])
    wins = []
    for thr in (0.0, 4.5):                                             # B keeps everything / its 10 best
        k = b_all_sc >= thr
        m = mp.merge([a_xy, b_all_xy[k]], [a_sc, b_all_sc[k]], 20.0, "rank", ref=[a_sc, b_all_sc])
        near = [int(np.argmin(np.hypot(*(m["xy"] - t).T))) for t in true]
        wins.append([(int(m["source"][i]), tuple(np.round(m["xy"][i], 3))) for i in near])
    assert wins[0] == wins[1]
    # without the candidates (a rank among kept picks only) the winners change
    old = []
    for thr in (0.0, 4.5):
        k = b_all_sc >= thr
        m = mp.merge([a_xy, b_all_xy[k]], [a_sc, b_all_sc[k]], 20.0, "rank")
        near = [int(np.argmin(np.hypot(*(m["xy"] - t).T))) for t in true]
        old.append([int(m["source"][i]) for i in near])
    assert old[0] != old[1]


def test_hand_picks_win_shared_particles_and_keep_their_flag(tmp_path):
    """pickinst P1-5 a: a hand-pick input (no score: all 0 or NaN) ranked 0.525 and lost 12 of 20 shared particles to
    a blob picker; ManualPick's `manual` flag was dropped by the merge (columns every input has), so Extract's "the
    user's pick wins a close pair" no longer applied. Now an unscored input wins every particle it shares, and the
    flag is carried (0 for the other inputs)."""
    rng = np.random.default_rng(5)
    hand = rng.uniform(100, 3900, (20, 2))
    blob_xy = np.concatenate([hand + rng.normal(0, 4, (20, 2)), rng.uniform(100, 3900, (30, 2))])
    blob_sc = rng.uniform(0, 1, 50)
    for sc in (np.zeros(20), np.full(20, np.nan)):
        m = mp.merge([hand, blob_xy], [sc, blob_sc], 25.0, "rank", unscored=[True, False])
        shared = m["n_sources"] == 2
        assert shared.sum() == 20 and np.all(m["source"][shared] == 0)
        assert np.all(m["score"] <= 1.0)
        s = mp.merge([hand, blob_xy], [sc, blob_sc], 25.0, "score", unscored=[True, False])
        assert np.all(s["source"][s["n_sources"] == 2] == 0)
    # a pick marked manual among scored picks wins too, and the flag comes out
    man = np.zeros(50)
    man[:20] = 1
    m = mp.merge([blob_xy, hand], [blob_sc, rng.uniform(0, 1, 20)], 25.0, "rank", manual=[man, None])
    assert m["manual"].sum() == 20 and np.all(m["source"][m["manual"] == 1] == 0)


def test_an_input_with_few_candidates_is_shrunk_towards_the_middle():
    """pickinst P1-5 b: 3 weak picks ranked 0.33 / 0.67 / 1.0 and beat the blob's picks on 3 of 3: an input with few
    picks was rewarded. With fewer than SMALL_N candidates the percentile is shrunk towards 0.5 by n / SMALL_N."""
    p = mp.rank_in(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(p, 0.5 + (np.array([1, 2, 3]) / 3 - 0.5) * 0.3)
    q = mp.rank_in(np.arange(20.0), np.arange(20.0))                  # (20 candidates: as they rank)
    assert np.allclose(q, (np.arange(20) + 1) / 20)
    # a blob pick at its 80th percentile now beats the weak input's best
    weak = np.array([[100.0, 100.0], [500.0, 500.0], [900.0, 900.0]])
    blob = np.array([[104.0, 100.0], [504.0, 500.0], [904.0, 900.0]] + [[2000.0 + 30 * i, 2000.0] for i in range(17)])
    bsc = np.concatenate([[0.95, 0.9, 0.85], np.linspace(0.0, 0.8, 17)])
    m = mp.merge([weak, blob], [np.array([0.1, 0.2, 0.3]), bsc], 20.0, "rank")
    assert np.all(m["source"][m["n_sources"] == 2] == 1)
