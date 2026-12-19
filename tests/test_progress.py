# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""progress.py: a running job's stages, loop and time left (the job page's run strip)."""
import json
import os
import time

from celeris import progress


def test_steps_log_and_whole_job_estimate(tmp_path, monkeypatch):
    path = str(tmp_path / "progress.json")
    progress.begin(path)
    try:
        progress.stages([("fit", "Fit"), ("halves", "Half check", ("fit", 1.0)), ("maps", "Maps")])
        progress.stage("fit")
        lines = []
        monkeypatch.setattr(progress, "FIRST_S", 0.0)
        st = progress.Steps(10, "image epochs", log=lines.append, tag="[fit]", what="epoch", steps_per=2, last=True)
        st.t0 -= 40.0                                       # 4 of 10 steps in 40 s: 60 s left
        progress._st["t_stage"] -= 40.0                     # (the stage began with the loop)
        st(4)
        assert abs(st.left - 60) < 2
        assert lines and "2 of 5 epochs done" in lines[0] and "~60 s left" in lines[0] and " it " not in lines[0]
        assert progress.estimate() is None                  # "Maps" has no cost known: no whole-job time
        progress.stages([("fit", "Fit"), ("halves", "Half check", ("fit", 1.0))])
        tot = progress.estimate()                           # fit ~100 s in all, the half check as long again
        assert tot is not None and 150 < tot < 170
        progress._write(True)
        d = json.load(open(path, encoding="utf-8"))
        assert d["stage"] == "fit" and d["loop"]["it"] == 4 and d["loop"]["n"] == 10 and d["left_s"] > 150
        progress.stage("halves")
        assert "fit" in json.load(open(path, encoding="utf-8"))["done"]
    finally:
        progress.end()
    assert not os.path.exists(path)                         # removed when the job ends
    st = progress.Steps(3, "x")                             # outside a job: no file, no error
    st(1)
    assert progress.estimate() is None


def test_run_log_starts_and_ends_progress(tmp_path):
    from celeris.project import Project, run_log
    prj = Project(str(tmp_path / "p"))
    job = prj.new_job("Sharpen", {}, [], "t")
    with run_log([job], log=lambda *a: None):
        assert progress.active()
        progress.stages([("a", "A")])
        assert os.path.exists(os.path.join(job.path, "progress.json"))
    assert not progress.active() and not os.path.exists(os.path.join(job.path, "progress.json"))
    time.sleep(0)


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t


def _run_units(monkeypatch, skip_known: bool, mark: bool = True):
    """9 tilt series on one worker, each 10 s of work, the first three left out (instant): the time left after the
    first real series (true: 50 s)."""
    from celeris import progress
    clk = _Clock()
    monkeypatch.setattr(progress.time, "time", clk.time)
    st = progress.Steps(9, "tilt series")
    if skip_known and mark:
        for k in range(3):
            st.skip_unit(k)
    for k in range(4):
        st.begin_unit(k)
        if k < 3:
            if mark:
                st.skip_unit(k)
            clk.t += 0.01
        else:
            clk.t += 10.0
        st.end_unit(k)
        st(k + 1)
    return st.left


def test_time_left_leaves_out_units_without_work(monkeypatch):
    # unmarked (as before skip_unit): the instant ones pull the mean down - 12.5 s for the true 50 s
    assert abs(_run_units(monkeypatch, skip_known=False, mark=False) - 12.5) < 0.1
    assert abs(_run_units(monkeypatch, skip_known=False) - 50.0) < 1e-6
    assert abs(_run_units(monkeypatch, skip_known=True) - 50.0) < 1e-6


def test_time_left_skipped_units_ahead_count_as_done(monkeypatch):
    """Three series left out at the END (known up front): after 3 real ones, 3 real ones are left (30 s), not 6."""
    from celeris import progress
    clk = _Clock()
    monkeypatch.setattr(progress.time, "time", clk.time)
    st = progress.Steps(9, "tilt series", workers=2)
    for k in (6, 7, 8):
        st.skip_unit(k)
    for k in range(3):
        st.begin_unit(k)
        clk.t += 10.0
        st.end_unit(k)
        st(k + 1)
    assert abs(st.left - 15.0) < 1e-6                 # 3 x 10 s on 2 workers


def test_search_from_map_candidates_report_progress(tmp_path, monkeypatch):
    """Refine3D search_new / a map-only start: the global search of particles without poses goes in chunks and says
    how far it is (progress.json loop + a log line with the time left): 022 searched 318k particles for over an hour
    without a line."""
    import types
    import torch
    from celeris import abinitio as ab, jobs
    clk = _Clock()
    monkeypatch.setattr(progress.time, "time", clk.time)
    monkeypatch.setattr(progress, "FIRST_S", 0.0)
    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_refine3d):
        monkeypatch.setattr(_mod, "MAP_SEARCH_CHUNK", 10)
    K, n, b = 2, 35, 16
    calls = []

    def fake_search(clf, idx, A, t, refs, half, res, step, topk=1, **kw):
        m = len(idx)
        calls.append(m)
        clk.t += 10.0                                         # each chunk: 10 s
        return (torch.eye(3).expand(m, topk, 3, 3).clone(), torch.zeros(m, topk), torch.zeros(m),
                torch.zeros(m, topk, 2))

    def fake_score(clf, idx, A, t, refs, half, res, shifts=None, **kw):
        m, c = A.shape[:2]
        return torch.zeros(m, c), torch.zeros(m, c, 2)

    monkeypatch.setattr(ab, "global_search", fake_search)
    monkeypatch.setattr(ab, "score_poses", fake_score)
    monkeypatch.setattr(ab, "distinct_candidates", lambda A, t, ops, k, *a: torch.zeros(len(A), k, dtype=torch.long))
    clf = types.SimpleNamespace(dev=torch.device("cpu"), box_a=b * 4.0)
    lines = []
    path = str(tmp_path / "progress.json")
    progress.begin(path)
    try:
        A, t = jobs._map_start_candidates(clf, torch.arange(n), torch.zeros(n, 2), torch.randn(b, b, b), b, 16.0, 6.0,
                                          torch.zeros(1, 2), None, torch.arange(n) % 2, K, None, b, None, lines.append)
        progress._write(True)
        d = json.load(open(path, encoding="utf-8"))
    finally:
        progress.end()
    assert calls == [10, 10, 10, 5] and A.shape == (n, 3, 3) and t.shape == (n, 2)
    assert d["loop"]["label"].startswith("global search") and d["loop"]["it"] == n and d["loop"]["n"] == n
    assert any("10 of 35 done" in x and "left" in x for x in lines), lines


def test_working_beats_a_log_line_and_counts_the_time_left_down(tmp_path, monkeypatch):
    """A stretch without a loop (progress.working) logs every beat and rewrites progress.json; the loop's time left
    in the file counts down with the beats, not back to the value it had when the loop last reported."""
    path = str(tmp_path / "progress.json")
    progress.begin(path)
    try:
        progress.stages([("fit", "Fit")])
        progress.stage("fit")
        st = progress.Steps(10, "steps")
        st.t0 -= 40.0
        st(4)                                               # 60 s left as of now
        lines = []
        stamps = []
        with progress.working(lines.append, "fitting the gain", "[gain]", every=0.05) as w:
            w.text = "making the gain"
            time.sleep(0.4)
            d = json.load(open(path, encoding="utf-8"))
            stamps.append((d["t"], d["loop"]["left"]))
        assert len(lines) >= 3 and all(x.startswith("[gain] still making the gain") for x in lines)
        assert stamps[0][1] < 60 and "at" not in d["loop"]
        assert progress.current() == "fit" and progress.has_stage("fit") and not progress.has_stage("x")
    finally:
        progress.end()


def test_prior_and_rebase_give_the_whole_job_time_left(tmp_path):
    """The micrograph stage's prior (earlier jobs' seconds a movie) counts in the whole job's time left while the
    gain is read and fitted, and replaces the loop's pace until it is known; a loop's pace counts from rebase (the
    first step carried the start-up)."""
    progress.begin(str(tmp_path / "progress.json"))
    try:
        progress.stages([("read", "Read"), ("fit", "Fit", ("read", 0.1)), ("movies", "Micrographs")])
        progress.stage("read")
        st = progress.Steps(10, "movies read", last=True)
        st.t0 -= 40.0
        st(4)                                               # 60 s left in the reading
        assert progress.estimate() is None                  # the micrographs' cost is not known
        progress.prior("movies", 200.0)
        tot = progress.estimate()                           # 60 s + fit 0.1 x 100 s + 200 s
        assert tot is not None and 265 < tot < 275
        progress._st["t_stage"] -= 100.0                    # (the reading took 100 s of the stage's time)
        progress.stage("fit")                               # no loop yet: the fit's share of the reading's time
        d0 = progress.estimate()
        assert d0 is not None and 205 < d0 < 215            # 0.1 x ~100 s + the micrographs' 200 s
        st2 = progress.Steps(3, "fitting", last=True)       # pace not known yet: still that
        assert st2.left is None and progress.estimate() is not None
        progress.stage("movies")                            # no loop yet, a prior: the stage's expected time
        d = progress.estimate()
        assert d is not None and 195 < d <= 200
        mic = progress.Steps(20, "micrographs", last=True)
        mic.t0 -= 49.0
        mic(1)
        assert mic.left is not None and mic.left > 500      # (the start-up read into the pace: 47 s a movie)
        mic.rebase(1)
        mic(2)
        assert mic.left is None or mic.left < 500           # counts from the rebase: nothing slow to extrapolate
        assert mic.left is None or mic.base == 1
    finally:
        progress.end()
    progress.prior("x", None)                               # outside a job: nothing happens


def test_motion_prior_from_earlier_jobs_with_the_same_settings(tmp_path):
    from celeris import pipeline as pl
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    prm = dict(patches=0, ctf="none", bin=1.0, dose_weight=True, gpus="auto", junk_mask="off", figures="none")
    old = prj.new_job("MotionCtf", dict(prm), [], "a")
    other = prj.new_job("MotionCtf", dict(prm, patches=5), [], "b")
    new = prj.new_job("MotionCtf", dict(prm), [], "c")
    prj.set_status(old, "finished", {"per_movie_s": 4.0})
    prj.set_status(other, "finished", {"per_movie_s": 40.0})   # (patches differ: not a basis)
    assert pl.motion_prior(prj, new, list(range(100))) == 400.0
    alone = Project(str(tmp_path / "q"))
    assert pl.motion_prior(alone, alone.new_job("MotionCtf", dict(prm), [], "x"), list(range(10))) is None
