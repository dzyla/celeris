# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris.flocks: one lock for every system (fcntl.flock; on Windows LockFileEx behind the same calls)."""
import os
import subprocess
import sys
import time

import pytest

from celeris import flocks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOLD = ("import sys, time\nsys.path.insert(0, sys.argv[2])\nfrom celeris import flocks\nf = open(sys.argv[1], 'a')\n"
        "flocks.flock(f, flocks.LOCK_EX)\nprint('held', flush=True)\ntime.sleep(float(sys.argv[3]))\n")


def _holder(path, seconds):
    p = subprocess.Popen([sys.executable, "-c", HOLD, str(path), ROOT, str(seconds)], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    assert p.stdout.readline().strip() == "held"
    return p


def test_two_open_files_exclude_each_other(tmp_path):
    with open(tmp_path / "l", "a") as a, open(tmp_path / "l", "a") as b:
        flocks.flock(a, flocks.LOCK_EX)
        with pytest.raises(BlockingIOError):
            flocks.flock(b, flocks.LOCK_EX | flocks.LOCK_NB)
        with pytest.raises(BlockingIOError):
            flocks.flock(b.fileno(), flocks.LOCK_SH | flocks.LOCK_NB)
        flocks.flock(a, flocks.LOCK_UN)
        flocks.flock(a, flocks.LOCK_UN)                  # (nothing held: nothing to do)
        flocks.flock(b, flocks.LOCK_EX | flocks.LOCK_NB)


def test_shared_locks_go_together(tmp_path):
    with open(tmp_path / "l", "a") as a, open(tmp_path / "l", "a") as b, open(tmp_path / "l", "a") as c:
        flocks.flock(a, flocks.LOCK_SH)
        flocks.flock(b, flocks.LOCK_SH | flocks.LOCK_NB)
        with pytest.raises(BlockingIOError):
            flocks.flock(c, flocks.LOCK_EX | flocks.LOCK_NB)


def test_a_locked_file_is_read_and_written(tmp_path):
    p = tmp_path / "l"
    p.write_text("before", encoding="utf-8")
    with open(p, "a") as a:
        flocks.flock(a, flocks.LOCK_EX)
        p.write_text("meanwhile", encoding="utf-8")
        assert p.read_text(encoding="utf-8") == "meanwhile" and p.stat().st_size == 9


def test_another_process_waits_and_a_killed_one_gives_the_lock_back(tmp_path):
    p = _holder(tmp_path / "l", 60)
    try:
        with open(tmp_path / "l", "a") as f:
            with pytest.raises(BlockingIOError):
                flocks.flock(f, flocks.LOCK_EX | flocks.LOCK_NB)
            p.kill()
            t0 = time.monotonic()
            flocks.flock(f, flocks.LOCK_EX)              # (waits until the process is gone)
            assert time.monotonic() - t0 < 20
    finally:
        p.kill()
        p.wait()


def test_the_lock_is_waited_for(tmp_path):
    p = _holder(tmp_path / "l", 1.0)
    with open(tmp_path / "l", "a") as f:
        flocks.flock(f, flocks.LOCK_EX)
    p.wait(30)
