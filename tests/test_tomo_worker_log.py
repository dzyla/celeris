# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomography jobs run one tilt series per GPU (multigpu.map_devices): with several workers each worker's log lines name
its tilt series (multigpu.UnitLog), the loops inside a series write one joined progress line for all workers, and the
time left (progress.Steps workers) counts the series running at once. CPU, CELERIS_FAKE_DEVICES=3; a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_worker_log.py
"""
import threading

import numpy as np
import pytest
import torch

from celeris import gpu, multigpu, progress
from celeris import tomo_pick as tk
from celeris import tomo_tm as tt

cpu_only = pytest.mark.skipif(gpu.available(), reason="the fake devices stand in on the CPU (CELERIS_DEVICE=cpu)")
NAMES = ("TS_01", "TS_02", "TS_03", "TS_10")


def _search(log):
    """A small exhaustive search writing its own lines to log (a stand-in for one tomogram's template matching)."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(0)
    v = torch.randn((16, 24, 24), generator=g).to(dev)
    b = 9
    base = torch.randn((b, b, b), generator=g).to(dev)
    mask = tk.soft_ball(b, 3.5, 1.0, dev)
    log("[tomo tm] sieve: a stand-in")
    tt.exhaustive(v, base, mask, tk.rotation_grid(60.0), None, log=log, batch=2)
    log("[tomo tm] 12 sites")


@cpu_only
def test_worker_lines_name_their_series(monkeypatch):
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    monkeypatch.setattr(multigpu, "PROGRESS_S", 0.0)                 # every progress call writes the joined line
    lines, lock = [], threading.Lock()

    def log(m):
        with lock:
            lines.append(m)
    devs = gpu.job_devices("all")
    assert len(devs) == 3
    ulog = multigpu.UnitLog(log, "tomograms")

    def work(dev, i):
        _search(ulog)
        ulog(f"[job] {NAMES[i]}: already named")
        return i
    log("[job] on the calling thread")
    n = multigpu.map_devices(devs, range(len(NAMES)), work, label=lambda i: NAMES[i], log=ulog)
    assert n == len(NAMES)
    own = [m for m in lines if m.startswith("[tomo tm] TS_") and ("sieve" in m or "sites" in m)]
    assert sorted(own) == sorted([f"[tomo tm] {n}: sieve: a stand-in" for n in NAMES] +
                                 [f"[tomo tm] {n}: 12 sites" for n in NAMES])
    assert "[job] on the calling thread" in lines                    # the caller's lines as they were
    assert sorted(m for m in lines if "already named" in m) == sorted(f"[job] {n}: already named" for n in NAMES)
    # the search's percent lines: one joined line ("[tomo tm] 2 tomograms: TS_01 50 %, TS_03 25 % of their ...")
    joined = [m for m in lines if "% of" in m or " % " in m]
    assert joined and all(m.startswith("[tomo tm] ") and "tomograms:" in m and "of their" in m for m in joined)
    assert not any("pieces (" in m for m in lines)                   # no per-worker percent lines
    assert any(n in m for m in joined for n in NAMES)


@cpu_only
def test_one_worker_logs_as_before(monkeypatch):
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    lines = []
    ulog = multigpu.UnitLog(lines.append, "tomograms")
    multigpu.map_devices(gpu.job_devices("auto"), range(2), lambda d, i: _search(ulog), label=lambda i: NAMES[i],
                         log=ulog)
    assert "[tomo tm] sieve: a stand-in" in lines and not any("TS_0" in m for m in lines)


def test_named_inserts_once():
    assert multigpu.named("[tomo tm] sieve: x", "TS_1") == "[tomo tm] TS_1: sieve: x"
    assert multigpu.named("[j] TS_1: x", "TS_1") == "[j] TS_1: x"
    assert multigpu.named("[j] TS_10: x", "TS_1") == "[j] TS_1: TS_10: x"     # TS_1 is not named by TS_10
    assert multigpu.named("plain", "TS_1") == "TS_1: plain"


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t


def test_time_left_counts_the_workers(monkeypatch):
    """48 tomograms on 4 GPUs, 300 s each: when the first 4 end together the time left is 44 x 300 / 4 s (~55 min),
    not 47 x 300 s (~3 h 55 min) as done steps over wall time read it."""
    clk = _Clock()
    monkeypatch.setattr(progress, "time", clk)
    monkeypatch.setattr(progress, "FIRST_S", 0.0)
    lines = []
    st = progress.Steps(48, "tomograms matched", log=lines.append, tag="[job]", what="tomogram", workers=4)
    for k in range(4):
        st.begin_unit(k)
    clk.t += 300.0
    for k in range(4):
        st.end_unit(k)
        if k == 0:
            st(1)                                     # the caller learns of the first: 3 more are as good as done
            assert abs(st.left - 44 * 300 / 4) < 1.0, st.left
            assert "1 of 48 tomograms done (4 at a time)" in lines[0] and "~55 min left" in lines[0], lines
    st(4)
    for k in range(4, 8):
        st.begin_unit(k)
    clk.t += 150.0                                    # half-way through the second four
    st(4)
    assert abs(st.left - (40 * 300 + 4 * 150) / 4) < 1.0, st.left
    # one worker: done steps over wall time, as before
    st1 = progress.Steps(48, "tomograms", what="tomogram")
    clk.t += 300.0
    st1(1)
    assert abs(st1.left - 47 * 300) < 1.0
    # several workers, none finished yet: not known
    st4 = progress.Steps(8, "tilt series", what="tilt series", workers=4)
    st4.begin_unit(0)
    clk.t += 50.0
    st4(0)
    assert st4.left is None


@cpu_only
def test_map_devices_times_each_unit(monkeypatch):
    """map_devices(steps=) gives Steps each unit's start and end: the per-unit durations behind the estimate."""
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "3")
    st = progress.Steps(6, "tilt series", what="tilt series", workers=3)
    multigpu.map_devices(gpu.job_devices("all"), range(6), lambda d, i: i, done=lambda i, r: st(st.i + 1), steps=st)
    assert len(st._took) == 6 and not st._running and st.i == 6
    assert np.all(np.asarray(st._took) >= 0)


def test_series_picks_line_and_note(tmp_path):
    """A template series' line as a user reads it as soon as the tomogram is done; the run strip's note."""
    import json
    s = tk.TomoPickSettings(mode="template", search="cascade", margin_a=100.0)
    cols = tk.picks_table("TS_041", np.c_[np.linspace(-900, 900, 10), np.zeros(10), np.zeros(10)],
                          np.linspace(0.1, 0.3, 10))
    st = dict(cutoff=0.194, mean=0.0, sigma=0.0262, search="cascade", sites=50000)

    def inside(X):
        return np.abs(np.asarray(X)[:, 0]) < 850
    cols, th, info = tk._keep_series(s, cols, st, inside)
    assert info["how"] == "erfc" and th == 0.194 and info["candidates"] == 10
    assert info["above"] == 5 and info["picks"] == 4                  # one of the 5 lies in the edge margin
    line = tk.picks_text("TS_041", info, s, st)
    assert line == ("TS_041: 10 candidates (from 50000 sites), 5 above the cut-off 0.194 (7.4 sd; ~1 expected "
                    "false) -> 4 picks after the 100 Å edge margin"), line
    path = str(tmp_path / "progress.json")
    progress.begin(path)
    try:
        progress.note(picks=4, units=1, text="picks so far: 4 in 1 tomogram")
        progress._write(True)
        assert json.load(open(path, encoding="utf-8"))["note"]["text"] == "picks so far: 4 in 1 tomogram"
    finally:
        progress.end()
