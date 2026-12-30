# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Host-memory ledger (celeris/hostmem.py) and the stores' host placement (engine.square_store_place, packed_host_budget).

A simulated Live collection (CB1-Gi, 400 movies / h, in a 92 GiB systemd service) was killed by the
out-of-memory killer at 1,096,767 particles: the continuous Refine3D (865,383 particles) held 44.5 GB of its own and a
3.4 GB pinned store, continuous 2D began a round later and pinned its 26.2 GB square store as 34.4 GB, MotionCtf held
5.7 GB. Each sized itself from the memory free when it looked; the refinement's growth after that was nobody's.

    CELERIS_DEVICE=cpu pytest -q tests/test_hostmem.py
"""
import os
import subprocess
import sys
import time

import pytest

from celeris import engine, gpu, hostmem

GiB = 1 << 30
LIMIT = 92 * GiB                     # the service's MemoryMax
N = 1_200_000                        # particles at the end of the collection
BASE = 7.2e9                         # MotionCtf 5.7 GB + dashboard, harness, sampler
OWN_3D = 51.4e3                      # the refinement's own memory per particle, measured (44.5 GB at 865,383)
OWN_2D = 6.7e3                       # continuous 2D's own memory per particle, measured (7.4 GB at 1,103,428)
SQUARE_2D = 23.75e3                  # continuous 2D's fp16 square store per particle (box 108: 26.2 GB at 1,103,428)
PACKED_3D = 49.0e3                   # the refinement's packed int8 store per particle, whole disc (box 360)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    d = tmp_path / "host"
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(d))
    return str(d)


def _child(code: str, ledger: str) -> subprocess.Popen:
    """Another Celeris process of this machine: runs code, prints "ready", then sleeps until killed."""
    env = dict(os.environ, CELERIS_HOST_LEDGER=ledger, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    p = subprocess.Popen([sys.executable, "-c", "from celeris import hostmem\n" + code +
                          "\nprint('ready', flush=True)\nimport time\ntime.sleep(120)"],
                         stdout=subprocess.PIPE, text=True, env=env)
    assert p.stdout.readline().strip() == "ready"
    return p


def _kill(p):
    """SIGKILL; on Windows the whole tree (an environment's python.exe starts the real one), until it is gone."""
    if os.name == "nt":
        import time
        from celeris import monitor
        from celeris.project import is_process_alive
        tree = monitor.proc_tree(p.pid, monitor._children())
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        end = time.monotonic() + 20
        while any(map(is_process_alive, tree)) and time.monotonic() < end:
            time.sleep(0.02)
    else:
        p.kill()
    p.wait()


def _machine(monkeypatch, used: float):
    """The cgroup as gpu._ram reports it: LIMIT less what is resident."""
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (int(LIMIT - used), LIMIT))


def test_off_without_a_folder(monkeypatch):
    monkeypatch.setenv("CELERIS_HOST_LEDGER", "off")
    _machine(monkeypatch, 10e9)
    assert hostmem.folder() is None and hostmem.reserve(1e9) is None
    assert engine._host_available() == LIMIT - 10e9


def test_another_process_reservation_counts_until_it_ends(ledger, monkeypatch):
    _machine(monkeypatch, 0.0)
    assert engine._host_available() == LIMIT                         # alone: what the machine says
    p = _child("hostmem.reserve(50e9, 'Refine3D')", ledger)
    try:
        o = hostmem.others()
        assert 49.5e9 < o["hold"] <= 50e9 and "Refine3D" in o["holders"][0]   # less what it holds already
        assert engine._host_available() == pytest.approx(LIMIT - o["hold"])
        mine = hostmem.reserve(30e9, "me")                            # (this process's own is not subtracted)
        assert hostmem.others()["hold"] == pytest.approx(o["hold"], rel=1e-3)
        hostmem.release(mine)
    finally:
        _kill(p)
    assert hostmem.others()["hold"] == 0 and not [f for f in os.listdir(ledger) if f.endswith(".json")]


def _foreign_record(ledger, t, pid=1, token="def", nbytes=40e9):
    """A reservation as a process of another PID namespace (a container sharing the folder) wrote it."""
    import json
    os.makedirs(ledger, exist_ok=True)
    f = os.path.join(ledger, f"{pid}-{token}.json")
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(dict(pid=pid, start="77", token=token, bytes=int(nbytes), what="container job", t=t,
                       pid_ns="pid:[1]"), fh)
    return f


def test_another_namespace_record_is_kept_and_counted_in_full(ledger, monkeypatch):
    """A record written in another PID namespace is never judged by its pid (which names nobody, or another process,
    here): it stays and its bytes count in full while its owner renews it - also with this process's own pid."""
    monkeypatch.setattr(hostmem, "_namespace", lambda: "pid:[4026531836]")
    f = _foreign_record(ledger, time.time())
    g = _foreign_record(ledger, time.time() - hostmem.TTL_S / 2, pid=os.getpid(), token="abc", nbytes=2e9)
    o = hostmem.others()
    assert os.path.exists(f) and os.path.exists(g)
    assert o["hold"] == pytest.approx(42e9) and len(o["holders"]) == 2
    hostmem.discard_inherited()                                # (an exec restart drops only this namespace's records)
    assert os.path.exists(g)
    monkeypatch.setattr(hostmem, "_namespace", lambda: "")     # a reader that cannot tell its namespace: the same
    assert hostmem.others()["hold"] == pytest.approx(42e9) and os.path.exists(f)


def test_another_namespace_record_expires_without_a_heartbeat(ledger, monkeypatch):
    monkeypatch.setattr(hostmem, "_namespace", lambda: "pid:[4026531836]")
    f = _foreign_record(ledger, time.time() - hostmem.TTL_S - 5)
    assert hostmem.others() == dict(hold=0.0, holders=[]) and not os.path.exists(f)


def test_another_namespace_record_renewed_after_it_was_read_is_kept(ledger, monkeypatch):
    """A reader that found another namespace's record expired and its owner renewing it right after the read: the
    renewed record stays and counts (before, the reader's remove deleted it until the owner's next beat)."""
    import json
    monkeypatch.setattr(hostmem, "_namespace", lambda: "pid:[4026531836]")
    f = _foreign_record(ledger, time.time() - hostmem.TTL_S - 5)
    load, renewed = json.load, []

    def owner_renews_after_the_read(fh, *a, **k):
        r = load(fh, *a, **k)
        if not renewed and getattr(fh, "name", "") == f:
            renewed.append(1)
            _foreign_record(ledger, time.time())
        return r
    monkeypatch.setattr(hostmem.json, "load", owner_renews_after_the_read)
    hostmem.others()
    monkeypatch.setattr(hostmem.json, "load", load)
    assert renewed and os.path.exists(f) and hostmem.others()["hold"] == pytest.approx(40e9)
    assert sorted(os.listdir(ledger)) == [os.path.basename(f)]


def test_same_namespace_dead_pid_is_dropped_and_old_records_as_before(ledger, monkeypatch):
    """This namespace's records go by pid + start time whatever their age; a record without the namespace field (an
    older writer) too."""
    import json
    p = _child("pass", ledger)
    _kill(p)
    ns = hostmem._namespace()
    os.makedirs(ledger, exist_ok=True)
    for tok, extra in (("new", dict(pid_ns=ns)), ("old", {})):
        with open(os.path.join(ledger, f"{p.pid}-{tok}.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(pid=p.pid, start="77", token=tok, bytes=int(5e9), what="gone", t=time.time(), **extra), fh)
    assert hostmem.others()["hold"] == 0 and not [f for f in os.listdir(ledger) if f.endswith(".json")]
    tok = hostmem.reserve(GiB, "mine")                         # an own live record, far older than the TTL, stays
    try:
        d, rec = hostmem._mine[tok]
        hostmem._write(d, dict(rec, t=0))
        assert [r["token"] for r in hostmem._records(ledger)] == [tok]
    finally:
        hostmem.release(tok)


def test_heartbeat_renews_the_record_time(ledger):
    import json
    tok = hostmem.reserve(GiB, "mine")
    try:
        d, rec = hostmem._mine[tok]
        f = os.path.join(d, f"{rec['pid']}-{tok}.json")
        assert json.load(open(f))["pid_ns"] == hostmem._namespace()
        assert hostmem._beat[0] is not None and hostmem._beat[0].daemon     # the timer runs while something is held
        rec["t"] = 1.0
        hostmem._write(d, rec)
        hostmem.renew()
        assert time.time() - json.load(open(f))["t"] < 60
        os.remove(f)                                           # dropped by a reader: the next beat writes it again
        hostmem.renew()
        assert os.path.exists(f)
    finally:
        hostmem.release(tok)
    hostmem.renew()                                            # a released record is not written again
    assert not os.path.exists(f)


def test_pinned_rounding_counted():
    assert engine.pinned_bytes(26.2e9) == 32 * GiB                    # 34.4 GB, as measured
    room = 0.6 * 50e9
    assert engine.square_store_place(26.2e9, room, pin=True) == "pageable"   # 32 GiB pinned would not fit
    assert engine.square_store_place(10e9, room, pin=True) == "pinned"
    assert engine.square_store_place(40e9, room, pin=True) == "disk"
    assert engine.square_store_place(10e9, room, pin=False) == "pageable"


def _live_session(n: int, avail: float, cap: int | None = None) -> dict:
    """Host bytes of each job of a Live session at n particles (box 360 extraction at 0.86 A/px, 2D at box 108), from
    the code's own terms: the continuous refinement's packed store in memory (engine.packed_host_budget under
    jobs.LIVE_STORE_MEM_GB), its own memory (jobs.HOST_RESERVE_3D per particle + ~5 GB fixed), continuous 2D's int8
    store of a capped round (jobs.LIVE_2D_CAP) and its own (engine.HOST_OWN_2D_B), MotionCtf and the rest (measured)."""
    from celeris import jobs as J
    from celeris.specstore import packed_bytes
    store_full = n * packed_bytes(360, 8)                            # the whole disc (box 360)
    store_mem = min(store_full, max(engine.packed_host_budget(n, avail, J.HOST_RESERVE_3D), 0.05 * avail),
                    J.LIVE_STORE_MEM_GB * 1e9)
    cap = J.LIVE_2D_CAP if cap is None else cap
    n2 = min(n, cap) if cap else n
    return dict(motion_and_rest=BASE, refine=5e9 + n * J.HOST_RESERVE_3D + store_mem,
                class2d=3e9 + n2 * (packed_bytes(108, 8) + engine.HOST_OWN_2D_B))


def test_a_live_session_at_full_size():
    """1.2M particles: the whole session's host memory from the per-job terms - ~55 GB with continuous 2D on every
    particle (the default), ~42 GB with its subset_cap at 300k (the simulated collection held more than 92 GiB at 1.1M:
    refinement 48.6 GB, 2D 41.8 GB, MotionCtf 5.7 GB)."""
    jobs = _live_session(N, LIMIT - BASE)
    assert sum(jobs.values()) < 60e9 and jobs["refine"] < 30e9, {k: round(v / 1e9, 1) for k, v in jobs.items()}
    capped = _live_session(N, LIMIT - BASE, cap=300_000)
    assert sum(capped.values()) < 43e9 and capped["class2d"] < 8e9


@pytest.mark.parametrize("n", [100_000, 400_000, 800_000, 1_200_000])
def test_a_live_session_stays_within_its_limit(n):
    assert sum(_live_session(n, LIMIT - BASE).values()) < LIMIT


def test_exec_restart_releases_live_host_memory_reservation(tmp_path):
    from celeris import selfupdate

    if not selfupdate.uses_exec():
        pytest.skip("needs an in-place dashboard restart")

    script = tmp_path / "restart.py"
    script.write_text(
        "import os, sys\n"
        "from celeris import hostmem, selfupdate\n"
        "if not selfupdate.take_restart_state():\n"
        "    assert hostmem.reserve(20_000_000_000, 'Live movie chain')\n"
        "    selfupdate.restart({'kind': 'restart'})\n"
        "print(os.getpid(), flush=True)\n"
        "sys.stdin.read()\n",
        encoding="utf-8",
    )
    env = dict(os.environ, CELERIS_HOST_LEDGER=str(tmp_path / "ledger"))
    with subprocess.Popen([sys.executable, str(script)], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            assert int(proc.stdout.readline()) == proc.pid
            assert hostmem.others(env["CELERIS_HOST_LEDGER"])["hold"] == 0
        finally:
            proc.stdin.close()
            proc.wait(timeout=5)


def test_own_reservation_is_never_another_namespaces(ledger, monkeypatch):
    """Where the PID namespace cannot be told every record counts as another namespace's - this process's own
    reservation too, which it then subtracted from its own available memory in full."""
    monkeypatch.setattr(hostmem, "_namespace", lambda: "")
    tok = hostmem.reserve(40e9, "mine")
    try:
        assert hostmem.others() == dict(hold=0.0, holders=[])
    finally:
        hostmem.release(tok)


def test_own_record_is_alive_whatever_proc_says_and_a_forks_child_leaves_the_parents(ledger, monkeypatch):
    """Where /proc is another namespace's, this process's pid names another process there: its own reservation was
    judged by that process and removed. A fork's child inherits the parent's tokens: its heartbeat wrote the parent's
    records again (after the parent's release too) and its exit removed them."""
    import json
    tok = hostmem.reserve(40e9, "mine")
    d, rec = hostmem._mine[tok]
    f = os.path.join(d, f"{rec['pid']}-{rec['token']}.json")
    try:
        monkeypatch.setattr(hostmem, "_start", lambda pid: "another process")
        hostmem.others()
        assert os.path.exists(f)
        monkeypatch.undo()
        hostmem._mine[tok] = (d, dict(rec, pid=rec["pid"] + 1))     # as a fork's child sees it: another pid's record
        t0 = json.load(open(f))["t"]
        hostmem.renew()
        assert json.load(open(f))["t"] == t0
        hostmem.release(tok)
        assert os.path.exists(f) and tok not in hostmem._mine
    finally:
        hostmem._mine[tok] = (d, rec)
        hostmem.release(tok)
    assert not os.path.exists(f)
