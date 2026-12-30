# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Defect lines in a gain reference (preprocess._gain_lines, gain_defects model 2): rows / columns, whole or partial,
alone or as adjacent pairs, whose gain is off their neighbours' by >= LINE_FACTOR - the pixel rule (20 robust sd of a
pixel's log ratio, x4.8 on EMPIAR-10345's K2 gain) missed EMPIAR-10345's two bad row pairs (x0.63 beside x2.5 over
~40 % of each row) and Blob Pick picked along the line in every micrograph."""
import inspect
import os

import numpy as np
import torch

from celeris import preprocess as pp


def _gain(ny=1100, nx=1200, seed=0):
    """A clean K2-like gain: 8 % pixel spread, a gradient across x, odd rows and columns ~14 % above the even ones
    (super-resolution parity)."""
    rng = np.random.default_rng(seed)
    g = np.exp(rng.normal(0, 0.08, (ny, nx))).astype(np.float32)
    g *= (1 + 0.3 * np.linspace(0, 1, nx, dtype=np.float32))[None]
    g[1::2] *= 1.14
    g[:, 1::2] *= 1.14
    return g


def test_partial_row_pairs_and_column_found_clean_gain_flags_none():
    g = _gain()
    m2, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [] and info["line_columns"] == []
    assert np.array_equal(m2.numpy(), pp.gain_defects(g, model=1).numpy())        # a clean gain: as before
    bad = g.copy()
    n = int(0.4 * bad.shape[1])                    # 40 % of the row, from its left end (as on EMPIAR-10345)
    bad[500, :n] *= 0.63                           # a pair: x0.63 beside x2.5, and a second pair 4 rows on
    bad[501, :n] *= 2.5
    bad[504, :n] *= 2.5
    bad[505, :n] *= 0.63
    bad[200:800, 900] *= 1.3                       # a partial column: 600 px at x1.3
    m1, i1 = pp.gain_defects(bad, details=True, model=1)
    assert i1["bad_rows"] == [] and i1["bad_columns"] == []                        # the pixel rule alone: no line
    m, info = pp.gain_defects(bad, details=True)
    band = list(range(500, 506))                   # the two rows between the pairs too (LINE_FILL: on 10345 the
    assert info["line_rows"] == band and info["line_columns"] == [900]      # movies' dark rows were those)
    assert info["bad_rows"] == band and info["bad_columns"] == [900]       # whole lines replaced
    m = m.numpy()
    assert m[band].all() and m[:, 900].all()
    other = np.ones(m.shape, bool)
    other[band] = False
    other[:, 900] = False
    assert np.array_equal(m[other], m1.numpy()[other])                             # elsewhere: the pixel rule


def test_short_or_weak_lines_and_edge_rows_not_lines_distant_lines_no_band():
    g = _gain(seed=1)
    g[300, :400] *= 1.12                           # x1.12: under LINE_FACTOR
    g[600, 100:400] *= 2.0                         # 300 px: shorter than LINE_RUN x LINE_SEG
    g[800, :600] *= 1.5                            # two lines 5 rows apart: two lines, not a band
    g[805, :600] *= 1.5
    g[1, :] *= 1.5                                 # rows at the sensor's edge are not judged
    g[:, -2] *= 0.6
    _, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [800, 805] and info["line_columns"] == []


def test_old_jobs_keep_the_pixel_rule():
    """No gain_defect_model stored = model 1 (the pixel rule alone); new MotionCtf / TomoMotionCtf jobs store it, and
    every reader of a job's movies passes the job's rule."""
    assert pp.gain_defect_model({}) == 1 and pp.gain_defect_model({"gain_defect_model": 2}) == 2
    from celeris import pipeline, polish, tomo_frames, tomo_preprocess
    assert "gain_defect_model=pp.GAIN_DEFECT_MODEL" in inspect.getsource(pipeline.motion_job)
    assert inspect.getsource(tomo_preprocess.tomo_motion_job).count("gain_defect_model=pp.GAIN_DEFECT_MODEL") == 2
    assert "gain_model=pp.gain_defect_model(job.params)" in inspect.getsource(pipeline._motion)
    assert "gain_model=pp.gain_defect_model(mc.params)" in inspect.getsource(polish._movie_frames)
    assert "gain_defect_model(self.mc.params)" in inspect.getsource(tomo_frames)
    frames = np.random.default_rng(2).poisson(20, (3, 1100, 1200)).astype(np.uint16)
    g = _gain(seed=3)
    g[500, :480] *= 2.5
    h1, _ = pp.frame_defects(frames, g, torch.device("cpu"), gain_model=1)
    h2, _ = pp.frame_defects(frames, g, torch.device("cpu"), gain_model=2)
    assert not bool(h1[500].all()) and bool(h2[500].all())
    assert int((h2 & ~h1).sum()) == int((~h1[500]).sum())                         # only that row added


def test_a_step_in_the_gain_is_not_a_line():
    """A sector boundary: the gain x1.3 below row 550 (and right of column 600), 4 % pixel noise. The pixel rule flags
    nothing; one median of the references above and below split across the step and called the rows beside it
    lines (4 whole rows replaced). Each side's own median: a step is off one side only."""
    rng = np.random.default_rng(4)
    g = np.exp(rng.normal(0, 0.04, (1100, 1200))).astype(np.float32)
    g[550:] *= 1.3
    g[:, 600:] *= 1.3
    m1 = pp.gain_defects(g, model=1)
    assert not bool(m1.any())
    m2, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [] and info["line_columns"] == [] and not bool(m2.any())
    g[300, :700] *= 1.4                            # a line on the step's low side is still found
    g[800, 100:900] *= 0.7                         # and one on its high side
    _, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [300, 800] and info["line_columns"] == []


def test_a_kept_gain_is_uploaded_and_judged_once(monkeypatch):
    """A job's gain (preprocess.keep_gain: read-only, as the pipeline's gain caches hand theirs out) is put on the
    device and judged by gain_defects once per device and defect rule, not per movie; the masks and the gain are the
    ones made per call. Any other array is judged per call."""
    dev = torch.device("cpu")
    rng = np.random.default_rng(5)
    f1 = rng.poisson(20, (3, 220, 240)).astype(np.uint16)
    f2 = rng.poisson(20, (3, 220, 240)).astype(np.uint16)
    g = _gain(220, 240, seed=4)
    g[30, 40], g[31, 41], g[100, :90] = np.nan, 0.0, g[100, :90] * 2.5
    pp.drop_kept_gains()
    calls = []
    real = pp.gain_defects
    monkeypatch.setattr(pp, "gain_defects", lambda *a, **k: (calls.append(k.get("model")), real(*a, **k))[1])
    ref = [pp.frame_defects(f, g.copy(), dev, gain_model=2) for f in (f1, f2)]      # writeable: per call
    assert len(calls) == 2
    k = pp.keep_gain(g.copy())
    assert not k.flags.writeable
    got = [pp.frame_defects(f, k, dev, gain_model=2) for f in (f1, f2, f1)]
    assert len(calls) == 3                                                         # once for three movies
    for (h, gg), (h0, g0) in zip(got, ref + ref[:1]):
        assert torch.equal(h, h0) and torch.equal(gg, g0)
    assert got[1][1] is not got[0][1] and bool(torch.isfinite(got[0][1]).all())    # (each caller its copy)
    hot, _, tot = pp.frame_defects(f1, k, dev, want_sum=True, gain_model=2)
    assert torch.equal(hot, ref[0][0]) and len(calls) == 3
    pp.frame_defects(f1, k, dev, gain_model=1)                                      # another rule: its own
    assert len(calls) == 4
    for i in range(pp.GAIN_KEPT + 1):                                               # no more than GAIN_KEPT per device
        pp.frame_defects(f1, pp.keep_gain(g.copy()), dev, gain_model=2)
    assert len(pp._gain_kept) == pp.GAIN_KEPT
    pp.drop_kept_gains()                                                            # between two jobs of a process
    assert not pp._gain_kept
    from celeris import gpu
    assert pp.drop_kept_gains in gpu._BETWEEN_JOBS


def test_a_kept_gain_is_its_own_copy_and_is_kept_once():
    """keep_gain hands out a read-only copy: a write through the array given, or a view of it made before, does not
    reach it, so what frame_defects kept stays the gain's. A read-only array that keep_gain did not make is judged
    per call. Two workers making the same gain's mask at once leave one entry."""
    dev = torch.device("cpu")
    f = np.random.default_rng(6).poisson(20, (3, 220, 240)).astype(np.uint16)
    a = _gain(220, 240, seed=7)
    view = a.view()
    pp.drop_kept_gains()
    try:
        k = pp.keep_gain(a)
        assert k is not a and not np.shares_memory(k, a) and pp.keep_gain(k) is k
        h1, g1 = pp.frame_defects(f, k, dev, gain_model=2)
        view[50:60, 70:80] = 0.0                                    # the caller's array changes afterwards
        a[5, 5] = 0.0
        h2, g2 = pp.frame_defects(f, k, dev, gain_model=2)
        h0, g0 = pp.frame_defects(f, np.array(k), dev, gain_model=2)   # judged now, from the kept gain's values
        assert torch.equal(h2, h0) and torch.equal(g2, g0) and torch.equal(h1, h0)
        assert float(g2[55, 75]) != 0.0 and len(pp._gain_kept) == 1

        ro = _gain(220, 240, seed=8)
        ro.flags.writeable = False                                  # read-only, but not keep_gain's: per call
        pp.frame_defects(f, ro, dev, gain_model=2)
        assert len(pp._gain_kept) == 1

        pp._gain_keep(k, dev, 2, g1, h1)                            # the same gain, device and rule again
        assert len(pp._gain_kept) == 1
    finally:
        pp.drop_kept_gains()


def test_tilt_series_jobs_hand_their_gain_out_kept():
    """The tilt-series movie job's shared gain and the tilt-frame reader's (TomoPolish and others) go through
    keep_gain, as the single-particle pipeline's: on each device and judged once."""
    from celeris import tomo_frames, tomo_preprocess
    assert "pp.keep_gain(_job_gain(" in inspect.getsource(tomo_preprocess._motion_series)
    assert "pp.keep_gain(_first_gain(" in inspect.getsource(tomo_preprocess._run_motion)
    assert "pp.keep_gain(" in inspect.getsource(tomo_frames)


def test_only_the_array_keep_gain_returned_is_kept():
    """A copy or view made from a kept gain is a KeptGain by NumPy's rules but not kept: writeable memory behind it
    never reaches what frame_defects kept. A read-only gain's tensor does not share its memory. drop_kept_gains(but)
    leaves a running job's gain."""
    dev = torch.device("cpu")
    f = np.random.default_rng(9).poisson(20, (3, 220, 240)).astype(np.uint16)
    pp.drop_kept_gains()
    try:
        k = pp.keep_gain(_gain(220, 240, seed=10))
        assert pp._gain_keepable(k)
        for d in (k.copy(), k.view(), k[::1], k * 1.0, np.asarray(k)):
            assert not pp._gain_keepable(d)
        c = k.copy()
        alias = np.asarray(c)                            # writeable memory behind a KeptGain made from a kept one
        c.flags.writeable = False
        v = pp.keep_gain(c.view())
        assert not np.shares_memory(v, alias) and pp._gain_keepable(v)
        pp.frame_defects(f, v, dev, gain_model=2)
        alias[40:50, 60:70] = 0.0
        h, g = pp.frame_defects(f, v, dev, gain_model=2)
        h0, g0 = pp.frame_defects(f, np.array(v), dev, gain_model=2)
        assert torch.equal(h, h0) and torch.equal(g, g0) and float(g[45, 65]) != 0.0

        t = pp._gain_tensor(k)
        assert not np.shares_memory(t.numpy(), k)
        w = _gain(220, 240, seed=11)
        assert np.shares_memory(pp._gain_tensor(w).numpy(), w)       # (a writeable array: as before, no copy)

        pp.drop_kept_gains()
        pp.frame_defects(f, k, dev, gain_model=2)                    # a running job's gain
        before = pp.kept_gains()
        pp.frame_defects(f, v, dev, gain_model=2)                    # a report's figure adds another
        assert len(pp._gain_kept) == 2
        pp.drop_kept_gains(but=before)
        assert len(pp._gain_kept) == 1 and pp._gain_kept[0][0] is k
    finally:
        pp.drop_kept_gains()


def test_the_gain_frame_defects_gives_is_the_caller_s_copy():
    """A change to the gain frame_defects returned never reaches the gain the next movie is corrected with."""
    dev = torch.device("cpu")
    f = np.random.default_rng(12).poisson(20, (3, 220, 240)).astype(np.uint16)
    pp.drop_kept_gains()
    try:
        k = pp.keep_gain(_gain(220, 240, seed=13))
        ref = pp.frame_defects(f, np.array(k), dev, gain_model=2)[1].clone()       # (a plain array: never kept)
        _, g0 = pp.frame_defects(f, k, dev, gain_model=2)            # (the call that keeps it)
        g0.mul_(0.0)
        _, g1 = pp.frame_defects(f, k, dev, gain_model=2)            # (from what was kept)
        assert torch.equal(g1, ref)
        g1.mul_(0.0)
        _, g2 = pp.frame_defects(f, k, dev, gain_model=2)
        assert torch.equal(g2, ref)
    finally:
        pp.drop_kept_gains()


def test_a_report_drops_the_entries_it_added_for_a_gain_already_kept():
    """kept_gains() / drop_kept_gains(but=) work by entry: a report that put a running job's gain on the device under
    another defect rule leaves only the job's entry."""
    dev = torch.device("cpu")
    f = np.random.default_rng(14).poisson(20, (3, 220, 240)).astype(np.uint16)
    pp.drop_kept_gains()
    try:
        k = pp.keep_gain(_gain(220, 240, seed=15))
        pp.frame_defects(f, k, dev, gain_model=2)                    # the running job's
        before = pp.kept_gains()
        pp.frame_defects(f, k, dev, gain_model=1)                    # the report's: the same gain, another rule
        assert len(pp._gain_kept) == 2
        pp.drop_kept_gains(but=before)
        assert [e[1][1] for e in pp._gain_kept] == [2]
        assert all(isinstance(x, int) for x in before)              # (numbers: no way to the kept tensors)
    finally:
        pp.drop_kept_gains()


def test_estimated_gains_of_two_projects_are_never_mixed(tmp_path, monkeypatch):
    """The estimated-gain cache holds a gain by its file: two projects whose jobs have the same relative gain file
    each get their own; a file written again is read again."""
    from types import SimpleNamespace
    from celeris import gainest as ge
    monkeypatch.setattr(ge, "_gain_files", {})
    rec = dict(groups=[dict(key="220x240", sample=[])], version=1)
    monkeypatch.setattr(ge, "read_record", lambda job: rec)
    monkeypatch.setattr(ge, "_files_ok", lambda project, r: True)
    monkeypatch.setattr(ge, "_shape_key", lambda shape: "220x240")
    monkeypatch.setattr(ge, "_segment", lambda r, gk, i, project, frames=None: dict(file="jobs/002/gain_v1.mrc", index=0))
    loads = []

    def load(path):
        loads.append(path)
        return np.full((220, 240), float(len(open(path).read())), np.float32)
    monkeypatch.setattr(ge, "_load_gain", load)
    frames = np.zeros((2, 220, 240), np.uint16)
    got = []
    for name, text in (("a", "x"), ("b", "xyz")):
        root = tmp_path / name
        (root / "jobs" / "002").mkdir(parents=True)
        (root / "jobs" / "002" / "gain_v1.mrc").write_text(text)
        prj = SimpleNamespace(abs=lambda p, r=root: str(r / p))
        got.append(ge.movie_gain(prj, SimpleNamespace(params={}), dict(id=1), frames)[0])
    assert float(got[0][0, 0]) == 1.0 and float(got[1][0, 0]) == 3.0 and len(loads) == 2
    import os
    import time
    p = tmp_path / "b" / "jobs" / "002" / "gain_v1.mrc"
    p.write_text("xyzzy")
    os.utime(p, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    prj = SimpleNamespace(abs=lambda q: str(tmp_path / "b" / q))
    assert float(ge.movie_gain(prj, SimpleNamespace(params={}), dict(id=1), frames)[0][0, 0]) == 5.0


def test_gain_change_maps_of_two_projects_are_never_mixed(tmp_path, monkeypatch):
    """The side of a gain change a movie is put on is judged on its own project's maps file, not on another project's
    file of the same relative name read before."""
    from types import SimpleNamespace
    from celeris import gainest as ge
    monkeypatch.setattr(ge, "_maps_files", {})
    monkeypatch.setattr(ge, "rel_dev", lambda S, good, win=0: torch.zeros(4, 4))
    monkeypatch.setattr(ge, "block_sum", lambda x, b: x)
    monkeypatch.setattr(ge, "side_score", lambda d, L, R: float(L[0][0, 0]))
    g = dict(maps_file="jobs/002/gain_maps.npz", key="k", map_bin=1)
    frames = np.zeros((2, 4, 4), np.uint16)
    sides = []
    for name, v in (("a", 0.0), ("b", 1.0)):           # (b: 1, which the read-failure fallback never gives)
        root = tmp_path / name
        (root / "jobs" / "002").mkdir(parents=True)
        m = np.full((4, 4), v, np.float32)
        np.savez(root / "jobs" / "002" / "gain_maps.npz", k_c0_left0=m, k_c0_left1=m, k_c0_right0=m, k_c0_right1=m)
        sides.append(ge._classify({}, g, 0, frames, SimpleNamespace(abs=lambda p, r=root: str(r / p))))
    assert sides == [0, 1]


def test_a_base_gain_written_again_replaces_its_earlier_version(tmp_path, monkeypatch):
    """gain_base is cached by its file and mtime: a base written again is read again, and its earlier version goes."""
    import os
    from celeris import gainest as ge
    monkeypatch.setattr(ge, "_gain_files", {})
    monkeypatch.setattr(pp, "read_gain", lambda path: np.full((8, 8), float(len(open(path).read())), np.float32))
    monkeypatch.setattr(pp, "orient_gain", lambda g, fr, log=print, return_name=False, model=1: (g, "as is"))
    p = tmp_path / "base.mrc"
    fr = np.zeros((2, 8, 8), np.uint16)
    vals = []
    for i, text in enumerate(("x", "xyz", "xyzzy")):
        p.write_text(text)
        t = 10 ** 18 + i * 10 ** 9
        os.utime(p, ns=(t, t))
        vals.append(float(ge._base_gain({"gain_base": str(p)}, fr, print)[0][0, 0]))
    assert vals == [1.0, 3.0, 5.0] and len([k for k in ge._gain_files if k[0] == "base"]) == 1


def test_a_recorded_gain_is_made_once_per_file_and_orientation(tmp_path, monkeypatch):
    """Tilts arriving one by one (TomoMotionCtf's arriving path) ask _job_gain for the job's recorded orientation per
    tilt: the oriented gain - for a defects-only name its defect map and line profiles, seconds per tilt on the CPU -
    is made once and the same kept array handed out (the values oriented_gain gives); a gain file written again is
    read again, also one replaced with the old mtime (cp -p); "unmatched" reads no file."""
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    gains = {b"x": _gain(220, 240, seed=11), b"yy": _gain(220, 240, seed=12)}
    for g in gains.values():
        g[:, 100:102] = 0.0
    path = tmp_path / "gain.mrc"
    path.write_bytes(b"x")
    reads, made = [], []
    monkeypatch.setattr(pp, "read_gain", lambda p: (reads.append(p), gains[open(p, "rb").read()].copy())[1])
    real = pp.defects_only_gain
    monkeypatch.setattr(pp, "defects_only_gain", lambda *a, **k: (made.append(1), real(*a, **k))[1])
    tp._RECORDED_GAINS.clear()
    fr = np.zeros((3, 220, 240), np.uint16)
    name = pp.GAIN_DEFECTS_ONLY + " + columns as is"
    job = SimpleNamespace(params={"gain_orientation": name})
    s = SimpleNamespace(gain=str(path))
    g1 = tp._job_gain(None, job, s, fr, print)
    g2 = tp._job_gain(None, job, s, fr, print)
    assert g2 is g1 and len(reads) == 1 and len(made) == 1 and pp._gain_keepable(g1)
    np.testing.assert_array_equal(g1, real(gains[b"x"], columns=True))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 10))     # the file written again, same contents (10 s:
    # a file system with a 2 s timestamp grain still sees it)
    g3 = tp._job_gain(None, job, s, fr, print)
    assert g3 is not g1 and len(reads) == 2
    np.testing.assert_array_equal(g3, g1)
    st = path.stat()
    path.write_bytes(b"yy")                                             # another gain, its mtime set back (cp -p)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    g4 = tp._job_gain(None, job, s, fr, print)
    assert len(reads) == 3
    np.testing.assert_array_equal(g4, real(gains[b"yy"], columns=True))
    job.params["gain_orientation"] = pp.GAIN_UNMATCHED
    assert tp._job_gain(None, job, s, fr, print) is None and len(reads) == 3
    tp._RECORDED_GAINS.clear()
