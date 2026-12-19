# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tutorial download's process on every system (Linux, macOS, Windows: this file is in tests/ci_cpu.txt, which the
Windows / macOS CI jobs run): Stop and status() find the downloader by pid, its start time and, where it can be read,
its command line - a reused pid is never the download, a download started a moment ago is not "stopped"; a new folder
with a file manager's files (.DS_Store, Thumbs.db, desktop.ini) is empty.

    pytest -q tests/test_tutorial_stop.py
"""
import json
import os
import subprocess
import sys
import time

import pytest

import celeris.tutorial as tut

POSIX = os.name != "nt"


def _no_proc(monkeypatch):
    """This process as on macOS / Windows: no /proc to read (only for tutorial's and gpulock's own reads)."""
    import builtins
    from celeris import gpulock

    def fake_open(path, *a, **k):
        if str(path).startswith("/proc/"):
            raise FileNotFoundError(path)
        return builtins.open(path, *a, **k)
    monkeypatch.setattr(tut, "open", fake_open, raising=False)
    monkeypatch.setattr(gpulock, "open", fake_open, raising=False)


def _downloader(tmp_path):
    """A process that stands in for `python -m celeris.tutorial _run ...` (its command line names the module)."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.tutorial", "_run"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.time() + 20                 # (until the child runs its own program: on a busy machine its command line
    while time.time() < end:               # is pytest's for a moment after the start, and reads as another program)
        cmd = tut._command(p.pid)
        if cmd is None or "celeris.tutorial" in cmd:
            break
        time.sleep(0.05)
    return p


def _starting(root, data, pid, phase="starting", start=None):
    """The progress file a start writes: pid, the process's start time and its start ticks (start given: as recorded for
    another, without ticks). The ticks decide on Linux: the kernel's boot time is a whole second and can move by one
    between two reads when the clock is adjusted."""
    born = tut._download_process(pid) if start is None else dict(pid=pid, pid_start=start)
    tut.write_state(root, dict(dataset="betagal", data_dir=data, chain={}))
    tut._atomic(os.path.join(root, tut.PROGRESS), json.dumps(dict(
        dataset="betagal", state="running", phase=phase, **born,
        updated=time.time(), data_dir=data, bytes_done=0)))


@pytest.mark.parametrize("hide_proc", [False, True] if POSIX else [False])
def test_stop_and_status(monkeypatch, tmp_path, hide_proc):
    """A download started a moment ago reads as running (not "stopped", so Continue starts no second downloader) and
    Stop ends its process - also without /proc (as on macOS)."""
    if hide_proc:
        _no_proc(monkeypatch)
    root, data = str(tmp_path / "p"), str(tmp_path / "d")
    os.makedirs(root)
    os.makedirs(data)
    p = _downloader(tmp_path)
    try:
        _starting(root, data, p.pid)
        assert tut.status(root)["state"] == "running"

        real = tut.subprocess.Popen

        def no_second(cmd, *a, **k):
            if "celeris.tutorial" in cmd:
                raise AssertionError("a second downloader was started")
            return real(cmd, *a, **k)
        monkeypatch.setattr(tut.subprocess, "Popen", no_second)
        assert tut.start_download(root)["pid"] == p.pid
        tut.stop_download(root)
        assert p.wait(timeout=10) is not None
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()


@pytest.mark.skipif(not POSIX, reason="Windows: no command line to read (the start time decides: below)")
def test_a_pid_of_another_program_is_not_the_download(monkeypatch, tmp_path):
    """A progress file naming a pid that now runs another program: not alive, never signalled."""
    root, data = str(tmp_path / "p"), str(tmp_path / "d")
    os.makedirs(root)
    os.makedirs(data)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL)
    try:
        for proc in (False, True):
            if proc:
                _no_proc(monkeypatch)
            _starting(root, data, p.pid, phase="download")
            assert tut.status(root)["state"] == "stopped"
            tut.stop_download(root)
            assert p.poll() is None
    finally:
        p.kill()
        p.wait()


def test_a_new_folder_with_desktop_files_counts_as_empty(tmp_path):
    """A folder made in Finder / Explorer (.DS_Store, Thumbs.db, desktop.ini) is empty for the tutorial."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    for name in (".DS_Store", "Thumbs.db", "desktop.ini"):
        (tmp_path / "x").mkdir(exist_ok=True)
        (tmp_path / "x" / name).write_bytes(b"\0")
    root = str(tmp_path / "x")
    c = TestClient(create(str(tmp_path / "web")), follow_redirects=False)
    assert c.post("/api/tutorials/check", json=dict(name="betagal", root=root)).json()["busy"] == ""
    (tmp_path / "x" / "data.mrc").write_bytes(b"\0")
    assert c.post("/api/tutorials/check", json=dict(name="betagal", root=root)).json()["busy"]
    os.remove(tmp_path / "x" / "data.mrc")

    class U:
        free = 10 ** 15
    import celeris.tutorial as t2
    orig = t2.shutil.disk_usage
    try:
        t2.shutil.disk_usage = lambda p: U
        st = tut.create("betagal", root)
    finally:
        t2.shutil.disk_usage = orig
    assert st["dataset"] == "betagal" and tut.read_state(root)


def test_a_reused_pid_is_not_the_download(monkeypatch, tmp_path):
    """The downloader died while starting and its pid now names a process that started later (Windows reuses pids
    soon; its command line cannot be read there): status says stopped and Stop signals nothing."""
    monkeypatch.setattr(tut, "_command", lambda pid: None)            # (as on Windows)
    root, data = str(tmp_path / "p"), str(tmp_path / "d")
    os.makedirs(root)
    os.makedirs(data)
    p = _downloader(tmp_path)
    try:
        born = tut._started(p.pid)
        assert born is not None
        _starting(root, data, p.pid, start=born - 10)                # the recorded downloader started 10 s earlier
        assert tut.status(root)["state"] == "stopped"
        tut.stop_download(root)
        time.sleep(0.5)
        assert p.poll() is None
        _starting(root, data, p.pid)                                 # its own start: it
        assert tut.status(root)["state"] == "running"
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()


@pytest.mark.parametrize("live_ticks", [123, 124])
def test_stop_compares_linux_start_ticks_across_a_clock_step(monkeypatch, tmp_path, live_ticks):
    from celeris import gpulock

    pid, root = 4321, str(tmp_path)
    worker = f"{sys.executable} -m celeris.tutorial _run betagal {root}"
    monkeypatch.setattr(gpulock, "proc_alive", lambda pid: True)
    monkeypatch.setattr(gpulock, "proc_start", lambda pid: live_ticks)
    monkeypatch.setattr(tut, "_command", lambda pid: worker)
    monkeypatch.setattr(tut, "_started", lambda pid: 1001)
    monkeypatch.setattr(tut, "_busy", lambda data: True)
    killed = []
    monkeypatch.setattr(tut.os, "kill", lambda pid, sig: killed.append(pid))
    path = tmp_path / tut.PROGRESS
    path.write_text(json.dumps(dict(state="running", phase="download", pid=pid,
                                    pid_start=1000, pid_start_ticks=123)), encoding="utf-8")
    stopped = tut.stop_download(root)
    assert killed == ([pid] if live_ticks == 123 else [])
    assert bool(stopped.get("stop_error")) == (live_ticks != 123)
