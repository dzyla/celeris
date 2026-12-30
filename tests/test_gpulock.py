# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The machine's GPU ledger (gpulock.py) and the queue on it: slots claimed atomically across processes, freed by the kernel
when a holder dies, shared by limit with a fair share of the memory, all of a job's GPUs or none, an order between projects,
programs that are not Celeris left alone, off when asked. CPU only: nvidia-smi is tests/fake_gpu/nvidia-smi, a job's process
tests/fake_gpu/fakejob.py (the real scheduler.main with a job that sleeps).

    pytest -q tests/test_gpulock.py
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from celeris import engine, gpu, gpulock, scheduler
from celeris.project import Project

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(REPO, "tests", "fake_gpu")
UU = ["GPU-aaaaaaaa-0000", "GPU-bbbbbbbb-1111", "GPU-cccccccc-2222"]
HANG_S = 600.0     # a hang guard: the waits below return as soon as the claimers / job processes get there
BOUND_S = 30.0     # `bounded`: a wait the code should never make fails after this (6 s left 3 s of slack on a 4-core runner)


@pytest.fixture(autouse=True)
def _a_ledger(request):
    """Windows has no GPU ledger (docs/portability.md): there only the tests that need none run."""
    if sys.platform == "win32" and request.node.originalname not in {"test_budget_is_a_fair_share", "test_the_budget_reaches_the_tensor_allocator_or_stays_out_of_cpu_runs",
            "test_an_old_project_and_job_without_a_slot", "test_no_flock_means_no_ledger"}:
        pytest.skip("no GPU ledger on Windows")


def _gpus(n=3, used=500, total=16000):
    return [{"index": i, "uuid": UU[i], "name": f"Fake {i}", "memory.used": used, "memory.free": total - used,
             "memory.total": total, "utilization.gpu": 0, "temperature.gpu": 40, "power.draw": 10, "power.limit": 100}
            for i in range(n)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A ledger folder of the test's own and three fake GPUs."""
    smi = tmp_path / "smi.json"

    def state(gpus=None, apps=()):
        smi.write_text(json.dumps(dict(gpus=_gpus() if gpus is None else gpus, apps=list(apps))), encoding="utf-8")
        gpulock._table.clear()
    state()
    monkeypatch.setenv("FAKE_SMI_FILE", str(smi))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CELERIS_GPU_LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "0,1,2")
    monkeypatch.setenv("PYTHONPATH", REPO)
    monkeypatch.setenv("FAKE_JOB_PYTHON", sys.executable)
    for k in ("CELERIS_GPU_HELD", "CELERIS_GPU_SHARE", "CUDA_VISIBLE_DEVICES", "CELERIS_GPU_MAP",
              "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)   # (a GPU machine's own cap would change every budget here)
    # the fake GPUs are never the backend's: a hold taken here must not set a real current device (a machine with one
    # GPU raised "invalid device ordinal" for GPU 1; a CPU build has no torch._C._cuda_setDevice)
    monkeypatch.setattr(gpu, "_backend_set_device", lambda d: None)
    if not gpu.nvidia_ours():                    # (the suite run in an XPU / ROCm build: the fake cards count, in the
        monkeypatch.setenv("FAKE_NVIDIA_OURS", "1")              # processes a test starts too - NV, fakejob.py)
    monkeypatch.setattr(gpu, "nvidia_ours", lambda: True)
    # A process hold checks the current device and visible UUIDs. Reading real properties here would
    # initialize CUDA and cache a device count while the test has removed the machine's visibility mask.
    monkeypatch.setattr(gpu, "_current", lambda: 0)
    monkeypatch.setattr(gpu, "count", lambda: len(UU))
    monkeypatch.setattr(gpu, "uuid", lambda i: UU[i])
    monkeypatch.setattr(gpulock, "_held_local", {})
    monkeypatch.setenv("CELERIS_AMD_SYSFS", str(tmp_path / "no_amd"))   # (on a ROCm machine: only the fake GPUs)
    monkeypatch.setenv("CELERIS_XPU_SYSFS", str(tmp_path / "no_intel"))  # (... on an Intel one too)
    monkeypatch.setenv("CELERIS_NO_XPU_SMI", "1")
    for k in gpulock.BATCH_ENV:                  # (the suite itself may run as a cluster job)
        monkeypatch.delenv(k, raising=False)
    gpulock._table.clear()
    gpulock._checked.clear()
    yield state
    led = gpulock.ledger()
    if led is not None:
        for k in list(led._tickets):
            led.drop_ticket(k)
    for h in list(gpulock._process_holds):       # (a test that failed half way: no lease keeps a hold for the next)
        h.borrowers = 0
    gpulock.release_process_holds()
    gpulock._table.clear()


# the first lines of every program a test starts: in an XPU / ROCm build (FAKE_NVIDIA_OURS) its fake NVIDIA cards are
# that process's GPUs too, as the fixture makes them the test's own - else it names other GPUs than the test
NV = """import os as _os
if _os.environ.get("FAKE_NVIDIA_OURS"):
    from celeris import gpu as _gpu
    _gpu.nvidia_ours = lambda: True
"""


def first_fit(pool, limit):
    """A job that takes the first GPU it fits on."""
    def choose(use, free_gb, later):
        for g in pool:
            if g in use and (use[g] == 0 or use[g] < limit):
                return [g]
        return None
    return choose


def all_of(want, limit):
    def choose(use, free_gb, later):
        return list(want) if all(g in use and (use[g] == 0 or use[g] < limit) for g in want) else None
    return choose


def claim(led, name, gpus=(0,), limit=1, root="/p/A", every=False, job_id=None, **kw):
    gpus = list(gpus)
    info = dict(job=name, job_id=job_id, root=root, project=os.path.basename(root))
    return led.claim(f"{gpulock.project_key(root)}_{name}", info, gpus, (all_of if every else first_fit)(gpus, limit), limit,
                     want=gpus if every else None, **kw)


CLAIMER = """
import os, sys, time
from celeris import gpulock
gpulock.GATE_WAIT_S = 600.0     # (a hang guard here: twelve claimers at once on a 4-core runner queued at the gate past its 10 s)
led = gpulock.ledger()
limit, want = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")]
open(sys.argv[3], "w").close()
while not os.path.exists(sys.argv[4]):
    time.sleep(0.001)
def choose(use, free_gb, later):
    return list(want) if all(g in use and (use[g] == 0 or use[g] < limit) for g in want) else None
hold, why = led.claim(f"racer{os.getpid()}", dict(job="racer", root="/p/" + str(os.getpid())), want, choose, limit, want=want, ticket=False)
print("WON" if hold else "LOST", flush=True)
if hold:
    time.sleep(float(sys.argv[5]))
"""


def _racers(tmp_path, n, limit, want="0", hold_s="4"):
    go = tmp_path / "go"
    ready, procs = [], []
    for i in range(n):
        r = tmp_path / f"ready{i}"
        ready.append(r)
        procs.append(subprocess.Popen([sys.executable, "-c", NV + CLAIMER, str(limit), want, str(r), str(go), hold_s],
                                      stdout=subprocess.PIPE, text=True))
    t0 = time.time()
    while not all(r.exists() for r in ready) and time.time() - t0 < HANG_S:
        time.sleep(0.02)
    go.write_text("", encoding="utf-8")
    out = [p.stdout.readline().strip() for p in procs]
    return procs, out


def test_two_processes_race_for_one_slot(tmp_path, env):
    procs, out = _racers(tmp_path, 2, 1)
    try:
        assert sorted(out) == ["LOST", "WON"]
    finally:
        for p in procs:
            p.kill()
            p.wait()


def test_n_slots_allow_exactly_n(tmp_path, env):
    procs, out = _racers(tmp_path, 6, 3)
    try:
        assert out.count("WON") == 3 and out.count("LOST") == 3
    finally:
        for p in procs:
            p.kill()
            p.wait()


def test_limits_are_mutual(env):
    """An exclusive job waits for an empty GPU and nothing joins it; a job accepting 3 keeps to 2 beside one accepting 2."""
    led = gpulock.ledger()
    a, _ = claim(led, "a", limit=2, ticket=False)
    assert a is not None and a.share == 2
    assert claim(led, "ex", limit=1, ticket=False)[0] is None
    b, _ = claim(led, "b", limit=3, ticket=False)
    assert b is not None
    assert claim(led, "c", limit=3, ticket=False)[0] is None       # a accepts only 2 on its GPU
    a.release()
    b.release()
    x, _ = claim(led, "ex", limit=1, ticket=False)
    assert x is not None
    assert claim(led, "d", limit=8, ticket=False)[0] is None       # nothing beside an exclusive job
    x.release()


def test_killed_holder_frees_its_slot(tmp_path, env):
    procs, out = _racers(tmp_path, 1, 1, hold_s="120")
    assert out == ["WON"]
    led = gpulock.ledger()
    assert claim(led, "next", ticket=False)[0] is None             # a live lock is never broken
    procs[0].send_signal(signal.SIGKILL)
    procs[0].wait()
    h, _ = claim(led, "next", ticket=False)
    assert h is not None
    h.release()


def test_several_gpus_all_or_none_no_deadlock(tmp_path, env):
    """Two jobs asking for the same two GPUs in opposite orders: one has both, the other nothing, and it goes on; a job
    that cannot have all of its GPUs holds none of them."""
    led = gpulock.ledger()
    held, _ = claim(led, "one", gpus=(1,), ticket=False)
    assert claim(led, "both", gpus=(0, 1), every=True, ticket=False)[0] is None
    other, _ = claim(led, "zero", gpus=(0,), ticket=False)        # GPU 0 was not kept back by the refused job
    assert other is not None
    other.release()
    held.release()
    procs = []
    go = tmp_path / "go"
    for i, want in enumerate(("0,1", "1,0") * 6):
        r = tmp_path / f"r{i}"
        procs.append((r, subprocess.Popen([sys.executable, "-c", NV + CLAIMER, "1", want, str(r), str(go), "0.05"],
                                          stdout=subprocess.PIPE, text=True)))
    while not all(r.exists() for r, _ in procs):
        time.sleep(0.02)
    t0 = time.time()
    go.write_text("", encoding="utf-8")
    out = [p.communicate(timeout=HANG_S)[0].strip() for _, p in procs]
    assert time.time() - t0 < HANG_S and "WON" in out and set(out) <= {"WON", "LOST"}
    assert claim(led, "after", gpus=(0, 1), every=True, ticket=False)[0] is not None


def test_a_forked_child_does_not_keep_the_slot(env):
    """Worker processes forked by a job must not hold its GPU after the job died."""
    led = gpulock.ledger()
    code = """
import os, signal, time
from celeris import gpulock
led = gpulock.ledger()
hold, _ = led.claim("forker", dict(job="f", root="/p/f"), [0], lambda u, f, l: [0], 1, ticket=False)
child = os.fork()
if child == 0:
    time.sleep(30)
    os._exit(0)
print(child, flush=True)
time.sleep(30)
"""
    p = subprocess.Popen([sys.executable, "-c", NV + code], stdout=subprocess.PIPE, text=True)
    child = int(p.stdout.readline())
    try:
        assert claim(led, "x", ticket=False)[0] is None
        p.kill()
        p.wait()
        h, _ = claim(led, "x", ticket=False)
        assert h is not None                                      # its forked child still lives
        h.release()
    finally:
        os.kill(child, signal.SIGKILL)


def test_a_forked_child_releasing_a_queue_hold_closes_none_of_its_own_files(env):
    """A Hold the queue
    keeps outside the process holds (Ledger.claim, until handed_over) still listed its descriptor numbers in a forked
    child; a release there closed whatever files of the child's had those numbers by then. A Hold made in another
    process releases nothing."""
    code = """
import os
from celeris import gpulock
led = gpulock.ledger()
hold, _ = led.claim("forker", dict(job="f", root="/p/f"), [0], lambda u, f, l: [0], 1, ticket=False)
assert hold is not None and hold.fds
pid = os.fork()
if pid == 0:
    mine = []
    for fd in hold.fds:                           # files of the child's own on the closed numbers
        while True:
            x = os.open(os.devnull, os.O_RDONLY)
            mine.append(x)
            if x >= fd:
                break
    hold.release()
    ok = True
    for x in mine:
        try:
            os.fstat(x)
        except OSError:
            print("child file closed", x, flush=True)
            ok = False
    os._exit(0 if ok else 3)
_, st = os.waitpid(pid, 0)
print("child exit", os.waitstatus_to_exitcode(st), flush=True)
hold.release()
"""
    out = subprocess.run([sys.executable, "-c", NV + code], capture_output=True, text=True, timeout=HANG_S)
    assert "child exit 0" in out.stdout, out.stdout + out.stderr


@pytest.mark.parametrize("where", ["grants", "slot"])
def test_a_ledger_write_that_fails_leaves_no_slot_taken(env, monkeypatch, where):
    """claim() wrote grants.json after taking the slots, outside the
    block that gives them back, and _take_slot wrote the slot's record after its flock with no way back: a full disk
    or an I/O error there left the slot locked by a Hold nobody had, until the process ended (a dashboard: every job
    after it refused that GPU). Now the grants record is best effort (a rank only) and a slot whose record cannot be
    written is given back."""
    led = gpulock.ledger()
    real_put, real = gpulock.Ledger._put, gpulock._write
    if where == "grants":
        def put(self, path, d):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(gpulock.Ledger, "_put", put)
    else:
        def write(fd, rec):
            if "gpu" in rec and rec.get("key", "").endswith("_first"):
                raise OSError(5, "Input/output error")
            return real(fd, rec)
        monkeypatch.setattr(gpulock, "_write", write)
    if where == "grants":                                       # (a rank only: the claim stands)
        h, why = claim(led, "first", ticket=False)
        assert h is not None, why
        h.release()
    else:                                                       # (the slot's record: the claim fails, nothing kept)
        h, _ = claim(led, "first", ticket=False)
        assert h is None
    monkeypatch.setattr(gpulock.Ledger, "_put", real_put)      # (not undo(): the env fixture's settings stay)
    monkeypatch.setattr(gpulock, "_write", real)
    h2, why = claim(led, "second", ticket=False)
    assert h2 is not None, why
    h2.release()


def test_an_interrupted_claim_of_two_gpus_keeps_neither(env, monkeypatch):
    """An interruption (KeyboardInterrupt) while the second GPU's slot record is written closes that slot; a claim
    clean-up that caught only OSError would leave the first GPU's slot locked by a Hold nobody has until the process
    ends. Every exception gives back all the slots taken."""
    led = gpulock.ledger()
    real, n = gpulock._write, [0]

    def write(fd, rec):
        if "gpu" in rec:
            n[0] += 1
            if n[0] == 2:
                raise KeyboardInterrupt()
        return real(fd, rec)
    monkeypatch.setattr(gpulock, "_write", write)
    with pytest.raises(KeyboardInterrupt):
        claim(led, "both", gpus=(0, 1), every=True, ticket=False)
    monkeypatch.setattr(gpulock, "_write", real)
    for g in (0, 1):
        h, why = claim(led, f"after{g}", gpus=(g,), ticket=False)
        assert h is not None, f"GPU {g}: {why}"
        h.release()


def test_adopt_and_handed_over_never_wipe_the_record(env, monkeypatch):
    """The queue's handed_over (under the gate) and the job process's adopt (not)
    both rewrite the slot records with ftruncate + pwrite. adopt reading between the queue's truncate and write got {}
    and wrote back only its pid: job, project and share were gone (a shared job then counted as exclusive, the page said
    "a Celeris process"). The schedule is forced here with threads (the two writers share the files as two processes
    do): adopt reads while handed_over has truncated, writes after it has written."""
    led = gpulock.ledger()
    hold, _ = claim(led, "sharer", limit=2, job_id=7, ticket=False)
    assert hold is not None and hold.share == 2
    copies = [os.dup(fd) for fd in hold.fds]                 # the job process's copies (pass_fds)
    for k, v in hold.env().items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("CELERIS_GPU_HOLD_FDS", ",".join(map(str, copies)))
    truncated, child_read, parent_done = threading.Event(), threading.Event(), threading.Event()
    real_write, real_read = gpulock._write, gpulock._read

    def write(fd, rec):
        if threading.current_thread().name == "queue":
            os.ftruncate(fd, 0)
            truncated.set()
            child_read.wait(1.0)                             # (with adopt under the gate it never reads in here)
            os.pwrite(fd, json.dumps(rec, default=str).encode(), 0)
            return
        real_write(fd, rec)

    def read(fd):
        out = real_read(fd)
        if threading.current_thread().name == "job":
            child_read.set()
            parent_done.wait(5.0)                            # adopt writes after the queue has written
        return out
    monkeypatch.setattr(gpulock, "_write", write)
    monkeypatch.setattr(gpulock, "_read", read)

    def queue():
        hold.handed_over(os.getpid())
        parent_done.set()
    tq = threading.Thread(target=queue, name="queue")
    tq.start()
    assert truncated.wait(HANG_S)
    tj = threading.Thread(target=gpulock.adopt, name="job")
    tj.start()
    tq.join(HANG_S)
    tj.join(HANG_S)
    monkeypatch.setattr(gpulock, "_read", real_read)
    try:
        recs = [real_read(fd) for fd in copies]
        assert all(r.get("job_id") == 7 and int(r.get("share") or 0) == 2 and r.get("pid") == os.getpid() for r in recs), recs
    finally:
        for fd in copies:
            gpulock._held_fds.discard(fd)
            os.close(fd)


def test_a_forked_child_neither_holds_nor_closes_its_parents_process_hold(env):
    """A fork closed the slot descriptors in the child but kept the process's own
    holds listed - the child read held_here() as its parent's GPUs, and its release_process_holds() closed the old
    descriptor numbers, by then other files of the child's. A lock another thread held at the fork (nvidia-smi's fill
    lock) stayed taken in the child for ever: its gpu_table() hung."""
    code = """
import os, sys, threading, time
from celeris import gpulock
hold = gpulock.process_hold(candidates=[gpulock.gpu_table()[0]["uuid"]], label="parent", log=lambda *a: None)
assert hold is not None and gpulock.held_here()
gate, go = threading.Event(), threading.Event()
def busy():
    with gpulock._fill_lock:
        gate.set()
        go.wait(5)
threading.Thread(target=busy, daemon=True).start()
gate.wait(5)
pid = os.fork()
if pid == 0:
    ok = True
    mine = []
    for fd in hold.fds:                           # files of the child's own on the closed numbers
        while True:
            x = os.open(os.devnull, os.O_RDONLY)
            mine.append(x)
            if x >= fd:
                break
    if gpulock.held_here():
        print("child holds", gpulock.held_here(), flush=True)
        ok = False
    gpulock.release_process_holds()
    for x in mine:
        try:
            os.fstat(x)
        except OSError:
            print("child file closed", x, flush=True)
            ok = False
    done = threading.Event()
    threading.Thread(target=lambda: (gpulock.gpu_table(0.0), done.set()), daemon=True).start()
    if not done.wait(5):
        print("gpu_table hung in the child", flush=True)
        ok = False
    os._exit(0 if ok else 3)
go.set()
_, st = os.waitpid(pid, 0)
print("child exit", os.waitstatus_to_exitcode(st), flush=True)
"""
    out = subprocess.run([sys.executable, "-c", NV + code], capture_output=True, text=True, timeout=HANG_S)
    assert "child exit 0" in out.stdout, out.stdout + out.stderr


def test_process_hold_limit_above_max_slots_never_joins_an_exclusive_job(env):
    """process_hold left its limit unclamped while claim clamps it to MAX_SLOTS: with limit 16 a GPU claim marked full
    (use = 8: an exclusive job holds it) still had room (8 < 16), and the process joined the exclusive job."""
    led = gpulock.ledger()
    x, _ = claim(led, "ex", limit=1, ticket=False)
    assert x is not None
    u = gpulock.gpu_table()[0]["uuid"]
    with pytest.raises(gpulock.GpuBusy):
        gpulock.process_hold(uuids=[u], label="many", limit=16, log=lambda *a: None, timeout=0.5)
    x.release()


def test_a_malformed_ticket_stops_no_claim(env):
    """Tickets are files anyone on the machine may write: a dead one with "seen" not a number and a live one with a
    "limit" / "want" not of their kind made every claim and snapshot raise (bare float() / int() on them)."""
    import fcntl
    led = gpulock.ledger()
    d = os.path.join(led.dir, "tickets")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "dead"), "w", encoding="utf-8") as f:
        json.dump(dict(key="dead", seen="abc"), f)
    me = dict(pid=os.getpid(), pid_start=gpulock.proc_start(os.getpid()), pid_ns=gpulock.pid_namespace(),
              seen=time.time(), t=time.time())
    held = []
    for name, extra in (("lim", dict(limit="x")), ("want", dict(want=5)), ("nan", dict(t="nan"))):
        path = os.path.join(d, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(me, key=name, **extra), f)
        fd = os.open(path, os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_SH)                 # (alive: a flock its living process holds)
        held.append(fd)
    try:
        a, _ = claim(led, "a", limit=2, ticket=False)
        assert a is not None
        assert led.snapshot()["gpus"]
        a.release()
    finally:
        for fd in held:
            os.close(fd)


def test_two_threads_asking_for_one_gpu_share_the_hold(env, monkeypatch):
    """Two threads of one process asking process_hold for the same GPU (two
    inline jobs: own_hold) both passed its first _covered check; the one whose claim lost then saw the other's slot in
    held_numbers and raised GpuBusy ("holds GPU 0 and asked for more"), instead of returning None - covered by this
    process's own hold, which own_hold then borrows. Forced: both threads pass the first check before either claims."""
    u = gpulock.gpu_table()[0]["uuid"]
    real = gpulock._covered
    both = threading.Barrier(2)
    calls = []

    def covered(uuids):
        calls.append(1)
        if len(calls) <= 2:
            both.wait(5)                          # (both past the first check before either claims)
        return real(uuids)
    monkeypatch.setattr(gpulock, "_covered", covered)
    out = {}

    def ask(name):
        try:
            out[name] = gpulock.process_hold(uuids=[u], label=name, log=lambda *a: None, timeout=5)
        except gpulock.GpuBusy as e:
            out[name] = e
    ts = [threading.Thread(target=ask, args=(n,)) for n in ("a", "b")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(HANG_S)
    got = list(out.values())
    assert not any(isinstance(x, Exception) for x in got), got
    assert sum(isinstance(x, gpulock.Hold) for x in got) == 1 and sum(x is None for x in got) == 1, got


# ---------------------------------------------------------------------------------------- the line
def test_a_project_with_many_jobs_does_not_hold_up_another(env, monkeypatch):
    """Rank = when it began to wait, not before its project's last grant: A's next job goes behind B's, which waited since
    before A got its last GPU."""
    led = gpulock.ledger()
    t = [1000.0]
    monkeypatch.setattr(gpulock.time, "time", lambda: t[0])
    a1, _ = claim(led, "a1", root="/p/A")
    assert a1 is not None
    t[0] += 1
    assert claim(led, "a2", root="/p/A")[0] is None
    assert claim(led, "a3", root="/p/A")[0] is None
    t[0] += 1
    assert claim(led, "b1", root="/p/B")[0] is None
    t[0] += 1
    a1.release()
    assert claim(led, "b1", root="/p/B")[0] is None                # a2 waited longer than b1
    a2, _ = claim(led, "a2", root="/p/A")
    assert a2 is not None
    t[0] += 1
    a2.release()
    assert claim(led, "a3", root="/p/A")[0] is None                # A has just had its turn: B first
    b1, _ = claim(led, "b1", root="/p/B")
    assert b1 is not None
    t[0] += 1
    b1.release()
    a3, _ = claim(led, "a3", root="/p/A")
    assert a3 is not None
    a3.release()


def test_stopped_dashboards_leave_no_loops_behind(tmp_path, env):
    """A dashboard's queue loop drops every ticket of the current ledger but its project's: one left over from an earlier
    test took this ledger's tickets from the test above (34 of 200 runs behind 15 dashboards)."""
    from celeris import webapp
    names = {"catalog-idle", "project-queue", "previews", "live-session"}

    def loops():
        return [t for t in threading.enumerate() if t.name in names]
    assert not loops()                                             # (the earlier tests' were stopped by conftest.py)
    webapp.create(str(tmp_path / "web"))
    assert len(loops()) == len(names)
    led = gpulock.ledger()
    h, _ = claim(led, "x", ticket=False)
    assert h is not None
    assert claim(led, "waits", root="/p/B")[0] is None
    webapp.stop_background()
    assert not loops()
    assert any(k.endswith("_waits") for k in led._tickets)         # nothing runs that could take it now
    h.release()


def test_a_queue_pass_keeps_a_process_holds_place(tmp_path, env, monkeypatch):
    """A Session in the dashboard's process waits by a process_hold ticket: the queue's forget_other_tickets must not take
    it, or it goes behind jobs that queued after it."""
    from celeris import scheduler
    from celeris.project import Project
    led = gpulock.ledger()
    t = [1000.0]
    monkeypatch.setattr(gpulock.time, "time", lambda: t[0])
    holder, _ = claim(led, "holder", root="/p/H", ticket=False)
    key = "proc123-456-1"

    def session():
        return led.claim(key, dict(label="session", root=None), [0], first_fit([0], 1), 1)
    assert session()[0] is None
    t[0] += 1
    assert claim(led, "other", root="/p/B")[0] is None
    scheduler.forget_other_tickets(Project(str(tmp_path / "prj")))
    assert key in led._tickets
    assert not any(k.endswith("_other") for k in led._tickets)     # another project's queue ticket still goes
    t[0] += 1
    assert session()[0] is None
    assert json.load(open(os.path.join(led.dir, "tickets", key), encoding="utf-8"))["t"] == 1000.0
    holder.release()
    h, _ = session()
    assert h is not None
    h.release()


def test_a_job_asking_for_two_gpus_is_not_starved(env):
    """A flow of one-GPU jobs of another project would keep one of its GPUs busy for ever: what it can have is kept until
    the rest is free."""
    led = gpulock.ledger()
    a, _ = claim(led, "a", gpus=(0,), root="/p/A", ticket=False)
    assert a is not None
    assert claim(led, "big", gpus=(0, 1), every=True, root="/p/B")[0] is None
    r, why = claim(led, "small", gpus=(1,), root="/p/C")
    assert r is None and "kept for" in why                         # GPU 1 is free, but kept
    a.release()
    big, _ = claim(led, "big", gpus=(0, 1), every=True, root="/p/B")
    assert big is not None
    big.release()
    led.drop_ticket(f"{gpulock.project_key('/p/C')}_small")


def test_a_dead_waiter_does_not_hold_up_the_line(tmp_path, env):
    code = """
import time
from celeris import gpulock
led = gpulock.ledger()
hold, why = led.claim("waiter", dict(job="w", root="/p/W"), [0], lambda u, f, l: None, 1)
print("WAITING", flush=True)
time.sleep(60)
"""
    led = gpulock.ledger()
    p = subprocess.Popen([sys.executable, "-c", NV + code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "WAITING"
    time.sleep(0.05)
    r, why = claim(led, "young", root="/p/Y")
    assert r is None and "kept for" in why                         # the waiter's turn, while it lives
    p.kill()
    p.wait()
    h, _ = claim(led, "young", root="/p/Y")
    assert h is not None
    h.release()


# a process hold waiting for all three GPUs (GPU 0 is the test's): GPUs 1 and 2 are kept for it while it waits.
# child: a worker it starts while waiting (with its descriptors as they are then); main: what its main thread does
WAITER = r"""
import os, signal, sys, threading, time
from celeris import gpulock
child, main = sys.argv[1], sys.argv[2]
UU = sys.argv[3].split(",")

def wait():
    gpulock.process_hold(uuids=UU, label="three GPUs", timeout=float("inf"), log=lambda *a: None)

def start_child():
    led = gpulock.ledger()
    while not any(n.startswith("proc") for n in os.listdir(os.path.join(led.dir, "tickets"))):
        time.sleep(0.05)                         # (the child gets the ticket's descriptor)
    with led._lock:                              # (not while this process holds the gate: the child would keep it)
        if child == "fork":
            if os.fork() == 0:
                time.sleep(120)
                os._exit(0)
        elif child == "multiprocessing":
            import multiprocessing
            multiprocessing.get_context("fork").Process(target=time.sleep, args=(120,)).start()
        elif child == "cfork":                   # a C library's fork: Python's fork hooks do not run in the child
            import ctypes
            if ctypes.CDLL(None).fork() == 0:
                time.sleep(120)
                os._exit(0)
    print("CHILD", flush=True)

if child != "none":
    threading.Thread(target=start_child, daemon=True).start()
else:
    print("CHILD", flush=True)
if main in ("thread", "executor"):               # the program's own SIGTERM handler ends its main thread; the wait
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(3))     # runs in a thread of its own (not a daemon)
    if main == "thread":
        threading.Thread(target=wait).start()
    else:
        from concurrent.futures import ThreadPoolExecutor
        ThreadPoolExecutor(1).submit(wait)       # (its exit hook joins the worker before the main thread counts as ended)
    while True:
        time.sleep(0.05)
wait()
"""


def _start_waiter(child="none", main="main"):
    """(led, the waiter's process, the tickets folder) once GPU 1 is kept for it and its child exists."""
    import select
    led = gpulock.ledger()
    p = subprocess.Popen([sys.executable, "-c", NV + WAITER, child, main, ",".join(UU)], stdout=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        t0, why = time.time(), ""
        while time.time() - t0 < HANG_S:
            r, why = claim(led, "probe", gpus=(1,), root="/p/P", ticket=False)
            if r is not None:                    # (its ticket is not there yet)
                r.release()
            elif "kept for three GPUs" in why:
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"the waiter never kept GPU 1: {why}")
        assert select.select([p.stdout], [], [], 60)[0] and p.stdout.readline().strip() == "CHILD"
    except BaseException:
        _end(p)
        raise
    return led, p, os.path.join(led.dir, "tickets")


def _end(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)         # (the waiter and its children)
    except OSError:
        pass
    p.wait()


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGKILL"])
@pytest.mark.parametrize("child", ["none", "fork", "multiprocessing", "cfork"])
def test_a_stopped_waiter_keeps_no_gpus(env, sig, child):
    """A waiter for three GPUs stopped by SIGTERM / SIGKILL (a ticket once kept two GPUs of a workstation idle
    for hours), with a child that has its descriptors - also one forked by C code, where Python's fork hooks do not
    close them: a ticket counts while its flock is held AND its process lives, never by its file. SIGTERM removes the
    file; a dead process hold's file goes at the next look."""
    if child == "cfork" and not sys.platform.startswith("linux"):
        pytest.skip("libc fork through ctypes: Linux")
    held, _ = claim(gpulock.ledger(), "gpu0", gpus=(0,), root="/p/H", ticket=False)
    assert held is not None
    led, p, tdir = _start_waiter(child)
    try:
        assert any(n.startswith("proc") for n in os.listdir(tdir))
        p.send_signal(getattr(signal, sig))
        assert p.wait(timeout=HANG_S) == -getattr(signal, sig)    # (ended by the signal, as before)
        if sig == "SIGTERM":
            assert not os.listdir(tdir)                        # its handler removed the ticket
        h, why = claim(led, "probe", gpus=(1,), root="/p/P", ticket=False)
        assert h is not None, why                              # GPU 1 is no longer kept for it
        h.release()
        assert not os.listdir(tdir)                            # (a dead process hold's file: removed by the look)
    finally:
        _end(p)
        held.release()


@pytest.mark.parametrize("main", ["thread", "executor"])
def test_a_wait_in_a_thread_ends_with_its_program(env, main):
    """A process hold waiting in a thread of its own (or a ThreadPoolExecutor's worker) while the program's SIGTERM
    handler ends the main thread: the interpreter waits for that thread, which waited for ever - the process, and the
    GPUs its ticket keeps, lived on after the stop."""
    held, _ = claim(gpulock.ledger(), "gpu0", gpus=(0,), root="/p/H", ticket=False)
    led, p, tdir = _start_waiter(main=main)
    try:
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=HANG_S) == 3                         # the program's own exit
        assert not os.listdir(tdir)
        h, why = claim(led, "probe", gpus=(1,), root="/p/P", ticket=False)
        assert h is not None, why
        h.release()
    finally:
        _end(p)
        held.release()


def test_a_ticket_counts_only_while_its_process_lives(env):
    """A ticket whose flock is still held (a child that inherited it) but whose process is gone, not yet reaped (a
    zombie), or whose pid now names a later process, keeps nothing; one of a live process does, and so does one
    written in another PID namespace (a container sharing the folder: its pids mean other processes here)."""
    import fcntl
    if not gpulock.pid_namespace():
        pytest.skip("a PID namespace to judge pids in: Linux /proc")
    led = gpulock.ledger()
    held, _ = claim(led, "gpu0", gpus=(0,), root="/p/H", ticket=False)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    zombie = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    me, ns, tdir, fds = os.getpid(), gpulock.pid_namespace(), os.path.join(led.dir, "tickets"), []
    linux = gpulock.proc_start(me) is not None
    tickets = [("procdead-1-0", dead.pid, None, ns), ("proclive-1-0", me, gpulock.proc_start(me), ns),
               ("procother-1-0", dead.pid, None, "pid:[elsewhere]")]
    if linux:                                    # (start times and process states: /proc)
        tickets += [("procreused-1-0", me, 1, ns), ("proczombie-1-0", zombie.pid, gpulock.proc_start(zombie.pid), ns)]
    zombie.stdin.close()                         # (it ends; not reaped until zombie.wait())
    t0 = time.time()
    while linux and gpulock.proc_alive(zombie.pid) and time.time() - t0 < HANG_S:
        time.sleep(0.02)
    try:
        for name, pid, start, pns in tickets:
            fd = gpulock._open(os.path.join(tdir, name))
            fds.append(fd)
            fcntl.flock(fd, fcntl.LOCK_SH)                     # (held: the inherited descriptor)
            gpulock._write(fd, dict(key=name, label=name, t=1.0, seen=time.time(), pid=pid, pid_start=start,
                                    pid_ns=pns, want=UU[:2], limit=1))
        with led._gate():
            assert sorted(t["key"] for t in led._live_tickets()) == ["proclive-1-0", "procother-1-0"]
        r, why = claim(led, "probe", gpus=(1,), root="/p/P", ticket=False)
        assert r is None and "kept for proc" in why
        assert sorted(os.listdir(tdir)) == ["proclive-1-0", "procother-1-0"]   # the dead process holds' files went
    finally:
        for fd in fds:
            os.close(fd)
        zombie.wait()
        held.release()


def test_a_forked_child_does_not_drop_its_parents_ticket(env):
    """A forked child keeping the parent's Ledger in a variable must not count its tickets as its own, nor drop them:
    their descriptors are closed in the child and their numbers may name other files there."""
    code = r"""
import json, os
from celeris import gpulock
led = gpulock.ledger()
hold, why = led.claim("waits", dict(job="w", root="/p/W"), [0], lambda u, f, l: None, 1)
assert hold is None and "waits" in led._tickets
pid = os.fork()
if pid == 0:
    out = dict(own=list(led._tickets), waits=list(gpulock._waits))
    led.keep_tickets("", ())                     # (drops every ticket it thinks it has)
    print(json.dumps(out), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
print(json.dumps(dict(file=os.path.exists(os.path.join(led.dir, "tickets", "waits")))), flush=True)
"""
    out = subprocess.run([sys.executable, "-c", NV + code], capture_output=True, text=True, timeout=HANG_S)
    lines = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    assert lines == [dict(own=[], waits=[]), dict(file=True)], out.stderr


def test_sigterm_is_tidied_only_where_nothing_handles_it(env):
    """process_hold in the main thread puts a SIGTERM handler of its own (drop the ticket, then end by the signal) only
    where SIGTERM has the default action, and only while it waits; a program's own handler is left alone."""
    held, _ = claim(gpulock.ledger(), "gpu0", gpus=(0,), root="/p/H", ticket=False)
    seen = []
    log = lambda *a: seen.append(signal.getsignal(signal.SIGTERM))     # noqa: E731 - (called while it waits)
    hooks = lambda: sum(getattr(h, "func", h) is gpulock._mark_exiting     # noqa: E731
                        for h in getattr(threading, "_threading_atexits", []))
    n0 = hooks()
    prev = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(gpulock.GpuBusy):
            gpulock.process_hold(uuids=[UU[0]], log=log, timeout=2.0)
        assert seen and seen[0] is gpulock._on_term
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        own = lambda *a: None                                           # noqa: E731
        signal.signal(signal.SIGTERM, own)
        seen.clear()
        with pytest.raises(gpulock.GpuBusy):
            gpulock.process_hold(uuids=[UU[0]], log=log, timeout=2.0)
        assert seen and seen[0] is own and signal.getsignal(signal.SIGTERM) is own
        assert not gpulock._waits and not os.listdir(os.path.join(gpulock.ledger().dir, "tickets"))
        assert hooks() - n0 <= 1                 # (the exit hook is added again only when another came after it)
    finally:
        signal.signal(signal.SIGTERM, prev)
        held.release()


# ---------------------------------------------------------------------------------------- other programs, settings
def test_other_programs_and_the_exclude_list(env):
    env(apps=[dict(pid=os.getppid(), gpu_uuid=UU[1], used_memory=8000), dict(pid=1, gpu_uuid=UU[2], used_memory=100)])
    led = gpulock.ledger()
    h, why = claim(led, "a", gpus=(1,), ticket=False)
    assert h is None and "another program" in why and "8 GB" in why
    h, _ = claim(led, "a", gpus=(1,), ticket=False, busy_ok=True)  # the job's own override
    assert h is not None
    h.release()
    h, _ = claim(led, "c", gpus=(2,), ticket=False)                # 100 MB: a viewer does not count
    assert h is not None
    h.release()

    snap = led.snapshot()
    assert snap["gpus"][1]["foreign"][0]["mem_gb"] == 7.8 and not snap["gpus"][0]["foreign"]
    led.set_settings(exclude=[UU[0]])
    h, why = claim(led, "b", gpus=(0,), ticket=False)
    assert h is None and "left out" in why
    assert led.snapshot()["gpus"][0]["excluded"]
    led.set_settings(exclude=[])
    h, _ = claim(led, "b", gpus=(0,), ticket=False)
    assert h is not None
    h.release()


def test_a_browser_is_not_another_program(env, monkeypatch):
    """The browser showing the dashboard (WebGL maps) held 1.2 GB of the GPU and a queued job waited for it to end:
    browsers and the desktop never block a GPU; any other program with that much still does."""
    env(apps=[dict(pid=os.getppid(), gpu_uuid=UU[1], used_memory=1300)])
    real = gpulock._process_info
    monkeypatch.setattr(gpulock, "_process_info", lambda pid: dict(real(pid), name="firefox"))
    h, why = claim(gpulock.ledger(), "a", gpus=(1,), ticket=False)
    assert h is not None, why
    h.release()
    monkeypatch.setattr(gpulock, "_process_info", lambda pid: dict(real(pid), name="relion_refine"))
    h, why = claim(gpulock.ledger(), "a", gpus=(1,), ticket=False)
    assert h is None and "another program" in why


def test_own_gpu_memory_is_not_another_program(env):
    """A process that used the GPU (8 GB) and then asked for a hold (a script opening a Session: process_hold) was
    refused as "another program in use" - itself - and waited for ever (scripts/device_benchmark.py on the 5090)."""
    env(apps=[dict(pid=os.getpid(), gpu_uuid=UU[1], used_memory=8000)])
    h, why = claim(gpulock.ledger(), "self", gpus=(1,), ticket=False)
    assert h is not None, why
    h.release()


def test_beside_another_program_only_with_memory_to_spare(env):
    env(gpus=_gpus(used=13000), apps=[dict(pid=os.getppid(), gpu_uuid=UU[0], used_memory=12000)])
    led = gpulock.ledger()
    h, why = claim(led, "a", gpus=(0,), ticket=False, busy_ok=True)
    assert h is None and "GB free" in why


def test_memory_nvidia_smi_lists_no_process_for(env, monkeypatch):
    monkeypatch.setattr(gpulock, "_wsl", lambda: False)
    env(gpus=_gpus(used=8000))                                     # a container's job: no compute process listed
    led = gpulock.ledger()
    h, why = claim(led, "a", gpus=(0,), ticket=False)
    assert h is None and "lists no process" in why
    env(gpus=_gpus(used=2000))                                     # a desktop's own use
    h, _ = claim(led, "a", gpus=(0,), ticket=False)
    assert h is not None
    h.release()


def test_a_holder_process_tree_is_not_another_program(env):
    led = gpulock.ledger()
    h, _ = claim(led, "a", gpus=(0,), limit=2, ticket=False)
    env(apps=[dict(pid=os.getpid(), gpu_uuid=UU[0], used_memory=8000)])
    b, why = claim(led, "b", gpus=(0,), limit=2, ticket=False)
    assert b is not None, why
    b.release()
    h.release()


def test_off_switches_and_unusable_folders(tmp_path, env, monkeypatch):
    assert gpulock.ledger() is not None and gpulock.status()["on"]
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    assert gpulock.ledger() is None and "off" in gpulock.status()["why"]
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "")                    # set but empty: off (as CELERIS_SCRATCH)
    assert gpulock.ledger() is None
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "on")
    monkeypatch.setenv("SLURM_JOB_ID", "12")
    assert gpulock.ledger() is None and "batch" in gpulock.status()["why"]
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    assert gpulock.ledger() is None
    monkeypatch.delenv("CELERIS_DEVICE")
    monkeypatch.setenv("CELERIS_GPU_LOCKS", str(tmp_path / "nfs"))
    gpulock._checked.clear()
    monkeypatch.setattr(gpulock, "_fs_type", lambda p: "nfs4")
    assert gpulock.ledger() is None
    s = gpulock.status()
    assert not s["on"] and "network file system" in s["why"]
    monkeypatch.setattr(gpulock, "_fs_type", lambda p: "fuse.sshfs")
    assert "network file system" in gpulock.check_dir(str(tmp_path / "nfs2"))


def test_lanes_yaml_turns_it_off_and_keeps_it(tmp_path, env, monkeypatch):
    from celeris import lanes
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.delenv("CELERIS_GPU_LOCKS")
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    (tmp_path / "lanes.yaml").write_text(f"local:\n  gpu_locks: {tmp_path / 'mine'}\n  scratch: ''\n", encoding="utf-8")
    assert gpulock.config()[0] == str(tmp_path / "mine")
    lanes.save_local(dict(scratch="/x", scratch_gb=1))             # saving the scratch setting keeps it
    assert gpulock.config()[0] == str(tmp_path / "mine")
    (tmp_path / "lanes.yaml").write_text("local:\n  gpu_locks: off\n", encoding="utf-8")
    assert gpulock.config()[0] is None


def test_settings_are_the_machines_and_files_open_to_all(tmp_path, env):
    led = gpulock.ledger()
    assert led.settings()["jobs_per_gpu"] == 1
    led.set_settings(jobs_per_gpu=2)
    gpulock._ledgers.clear()
    assert gpulock.ledger().settings()["jobs_per_gpu"] == 2        # another process reads it
    h, _ = claim(gpulock.ledger(), "a", ticket=False)
    d = tmp_path / "locks"
    assert (d.stat().st_mode & 0o7777) == 0o1777
    f = next((d / "gpus").rglob("slot-0"))
    assert (f.stat().st_mode & 0o777) == 0o666 and json.loads(f.read_text(encoding="utf-8"))["pid"] == os.getpid()
    h.release()


# ---------------------------------------------------------------------------------------- memory
def test_budget_is_a_fair_share(env, monkeypatch):
    """A job on a shared GPU plans and is capped within its share, so an overrun is its own out-of-memory error."""
    total = int(32e9)
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(gpu, "total_memory", lambda d: total)
    monkeypatch.setattr(gpu, "mem_get_info", lambda d: (total, total))
    monkeypatch.setattr(gpu, "memory_reserved", lambda d: int(1e9))
    frac = {}
    monkeypatch.setattr(gpu, "set_memory_fraction", lambda f, d: frac.update(f=f))
    alone = engine.gpu_free("cuda:0")
    engine.cap_memory("cuda:0")
    assert abs(frac["f"] - 0.9) < 0.05 and alone > 25e9              # alone: as ever
    monkeypatch.setenv("CELERIS_GPU_SHARE", "2")
    engine.cap_memory("cuda:0")
    assert abs(frac["f"] * total - 0.5 * 0.9 * total) < 1e3
    assert abs(engine.gpu_free("cuda:0") - (0.5 * 0.9 * total - 1e9)) < 1e3
    monkeypatch.setenv("CELERIS_GPU_SHARE", "8")                     # below the old 20 % floor: still its share
    engine.cap_memory("cuda:0")
    assert abs(frac["f"] * total - 0.9 * total / 8) < 1e3
    monkeypatch.setattr(gpu, "mem_get_info", lambda d: (int(5e9), total))   # a neighbour over its share: what is left
    monkeypatch.setenv("CELERIS_GPU_SHARE", "2")
    engine.cap_memory("cuda:0")
    assert frac["f"] * total < 0.5 * 0.9 * total


def test_the_budget_reaches_the_tensor_allocator_or_stays_out_of_cpu_runs(env, monkeypatch):
    """apply_share applies cap_memory on every GPU the job sees, and is nothing without sharing or without a GPU."""
    seen = []
    monkeypatch.setattr(engine, "cap_memory", seen.append)
    scheduler.apply_share()
    assert not seen
    monkeypatch.setenv("CELERIS_GPU_SHARE", "2")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "count", lambda: 2)
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    scheduler.apply_share()
    assert seen == ["cuda:0", "cuda:1"]


# ---------------------------------------------------------------------------------------- the queue
def _job(p, type_="Refine3D", label="", status="queued", **params):
    j = p.new_job(type_, params, [], label)
    p.set_status(j, status, {})
    return p.job(j.id)


def _wait(cond, s=HANG_S):
    t0 = time.time()
    while time.time() - t0 < s:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def fake_job(monkeypatch):
    monkeypatch.setattr(scheduler.sys, "executable", os.path.join(FAKE, "python"))


def _held(gi=0):
    return gpulock.ledger().snapshot()["gpus"][gi]["holders"]


def _held_yet(gi=0):
    """_held for a wait: [] while the snapshot has no rows yet (the fake nvidia-smi did not answer in its 8 s on a loaded
    runner), so the wait asks again instead of ending in an IndexError."""
    gpus = gpulock.ledger().snapshot()["gpus"]
    return gpus[gi]["holders"] if len(gpus) > gi else []


def test_two_projects_one_gpu_the_second_waits_and_says_for_what(tmp_path, env, fake_job):
    a, b = Project(str(tmp_path / "A")), Project(str(tmp_path / "B"))
    ja, jb = _job(a, sleep_s=1000, gpus="0"), _job(b, sleep_s=0, gpus="0")
    pa = scheduler.claim_job(a, ja, [0, 1, 2])
    assert pa.gpus == [0]
    proc = scheduler.start(a, ja, gpus=pa.gpus, hold=pa.hold)
    try:
        assert not pa.hold.fds                                     # the job's process has them now
        assert _wait(lambda: os.path.exists(os.path.join(a.job(ja.id).path, "job_env.json")))
        with open(os.path.join(a.job(ja.id).path, "job_env.json"), encoding="utf-8") as f:
            e = json.load(f)
        assert e["CUDA_VISIBLE_DEVICES"] == "0" and e["CELERIS_GPU_HELD"] == "1" and not e["CELERIS_GPU_HOLD_FDS"]
        assert _held()[0]["pid"] == proc.pid and _held()[0]["project"] == "A"
        assert scheduler.claim_job(b, jb, [0, 1, 2]) is None
        why = b.summary_of(jb)["gpu_wait"]
        assert why.startswith("GPU 0: project A job 001") and "{t:" in why
        assert "project A job 001, " in gpulock.format_wait(why) and " s" in gpulock.format_wait(why)
        wait = gpulock.ledger().snapshot()["waiting"]
        assert wait and wait[0]["project"] == "B"
        auto = _job(b, sleep_s=0)
        got = scheduler.claim_job(b, auto, [0, 1, 2], others=1)    # auto: another GPU, but B's job ahead is not robbed
        assert got is not None and got.gpus == [1]                  # (it asks for GPU 0 only)
        got.release()
        b.set_status(b.job(auto.id), "cancelled", {})
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert _wait(lambda: not _held())                              # killed: the kernel freed it
    pb = scheduler.claim_job(b, jb, [0, 1, 2])
    assert pb is not None and pb.gpus == [0]
    proc = scheduler.start(b, jb, gpus=pb.gpus, hold=pb.hold)
    assert proc.wait(timeout=120) == 0
    assert b.job(jb.id).status == "finished" and "gpu_wait" not in b.summary_of(jb)
    assert not _held()                                             # a job that ended let go


def test_stop_releases_the_slot(tmp_path, env, fake_job):
    a = Project(str(tmp_path / "A"))
    j = _job(a, sleep_s=1000)
    pa = scheduler.claim_job(a, j, [0])
    proc = scheduler.start(a, j, gpus=pa.gpus, hold=pa.hold)
    assert _wait(lambda: os.path.exists(os.path.join(a.job(j.id).path, "job_env.json")))
    assert _held()
    scheduler.stop(a, j, grace=5)
    proc.wait(timeout=HANG_S)
    assert _wait(lambda: not _held())


QUEUE = """
import os, sys, time
sys.executable = os.path.join(os.environ["FAKE_GPU_DIR"], "python")
from celeris import scheduler
from celeris.project import Project
p = Project(sys.argv[1])
j = p.job(int(sys.argv[2]))
got = scheduler.claim_job(p, j, [0])
proc = scheduler.start(p, j, gpus=got.gpus, hold=got.hold)
print(proc.pid, flush=True)
time.sleep(600)
"""


def test_a_dashboard_restart_keeps_the_hold(tmp_path, env, monkeypatch):
    """The queue's process dies; the job goes on holding its GPU; a new queue sees it; when the job ends the slot is free."""
    monkeypatch.setenv("FAKE_GPU_DIR", FAKE)
    a = Project(str(tmp_path / "A"))
    j = _job(a, sleep_s=1000)
    q = subprocess.Popen([sys.executable, "-c", NV + QUEUE, a.root, str(j.id)], stdout=subprocess.PIPE, text=True)
    pid = int(q.stdout.readline())
    try:
        assert _wait(lambda: os.path.exists(os.path.join(a.job(j.id).path, "job_env.json")))
        q.kill()
        q.wait()
        time.sleep(0.2)
        assert [h["pid"] for h in _held()] == [pid]               # gone: the dashboard. The hold: not.
        other = Project(str(tmp_path / "B"))
        o = _job(other, sleep_s=0)
        assert scheduler.claim_job(other, o, [0]) is None
        os.killpg(pid, signal.SIGKILL)
        assert _wait(lambda: not _held())
    finally:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    got = scheduler.claim_job(other, o, [0])
    assert got is not None
    got.release()


def test_overbooking_shares_the_gpu(tmp_path, env, fake_job):
    gpulock.ledger().set_settings(jobs_per_gpu=2)
    a, b, c = (Project(str(tmp_path / n)) for n in "ABC")
    pa = scheduler.claim_job(a, _job(a), [0])
    pb = scheduler.claim_job(b, _job(b), [0])
    assert pa.gpus == pb.gpus == [0] and pa.hold.share == pb.hold.share == 2
    assert scheduler.claim_job(c, _job(c), [0]) is None
    pa.release()
    pb.release()
    gpulock.ledger().drop_ticket(gpulock.job_key(c.root, 1))
    # the job's own limit wins: 1 waits for an empty GPU, and nothing joins it
    alone = scheduler.claim_job(a, _job(a, jobs_per_gpu=1), [0])
    assert alone.hold.share == 1 and scheduler.claim_job(b, _job(b), [0]) is None
    alone.release()
    gpulock.ledger().keep_tickets("", set())
    # the 4 GB rule stays a further check: the GPU has a job and too little memory left
    first = scheduler.claim_job(a, _job(a), [0])
    env(gpus=_gpus(used=13000))
    assert scheduler.claim_job(b, _job(b), [0]) is None
    first.release()


def test_many_slots_share_is_passed_to_the_process(tmp_path, env, fake_job):
    gpulock.ledger().set_settings(jobs_per_gpu=3)
    a = Project(str(tmp_path / "A"))
    j = _job(a, sleep_s=0)
    pa = scheduler.claim_job(a, j, [0])
    proc = scheduler.start(a, j, gpus=pa.gpus, hold=pa.hold)
    assert proc.wait(timeout=120) == 0
    with open(os.path.join(a.job(j.id).path, "job_env.json"), encoding="utf-8") as f:
        assert json.load(f)["CELERIS_GPU_SHARE"] == "3"


def test_off_is_the_old_queue(tmp_path, env, monkeypatch):
    """Locks off: no ledger, no slots; place() on the catalog alone, a job's process gets nothing new."""
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    a = Project(str(tmp_path / "A"))
    j = _job(a)
    p = scheduler.claim_job(a, j, [0, 1])
    assert p.gpus == [0] and p.hold is None
    assert not (tmp_path / "locks").exists()
    assert scheduler.machine_jobs_per_gpu(3) == 3
    running = _job(a, status="running", label="r")
    a.update_params(running, run_gpus=[0, 1], run_device="", run_pid=os.getpid())
    a.set_status(a.job(running.id), "running")
    assert scheduler.claim_job(a, _job(a), [0, 1], per=1) is None
    assert "gpu_wait" not in a.summary_of(j)


def test_an_old_project_and_job_without_a_slot(tmp_path, env):
    """A running job from before (its catalog says GPU 0, no slot) still counts; old params load as they were."""
    a = Project(str(tmp_path / "A"))
    old = _job(a, status="running", label="old")
    a.update_params(old, run_gpus=[0], run_device="", run_pid=os.getpid())
    a.set_status(a.job(old.id), "running")
    j = _job(a)
    got = scheduler.claim_job(a, j, [0, 1])
    assert got is not None and got.gpus == [1]
    assert j.params.get("jobs_per_gpu") is None and scheduler.job_limit(j, 1) == 1
    got.release()
    assert scheduler.job_limit(_job(a, jobs_per_gpu=2), 1) == 2 and scheduler.job_limit(_job(a, jobs_per_gpu=99), 1) == 8


def test_light_and_cluster_and_cpu_jobs_take_no_slot(tmp_path, env, fake_job):
    a = Project(str(tmp_path / "A"))
    blocker, _ = claim(gpulock.ledger(), "x", ticket=False)
    light = _job(a, "Sharpen")
    assert scheduler.claim_job(a, light, [0]) is None
    assert not gpulock.ledger()._tickets and "gpu_wait" not in a.summary_of(light)   # the CPU takes it: no place in line
    proc = scheduler.start(a, light, device="cpu")
    assert proc.wait(timeout=120) == 0
    with open(os.path.join(a.job(light.id).path, "job_env.json"), encoding="utf-8") as f:
        e = json.load(f)
    assert e["CELERIS_DEVICE"] == "cpu" and not e["CELERIS_GPU_HELD"]
    assert len(_held()) == 1
    blocker.release()
    from celeris import cluster
    assert "CELERIS_GPU_LOCKS" in open(cluster.__file__, encoding="utf-8").read()   # (the node runner's own switch; tests/test_cluster runs it)
    onlane = _job(a, lane=dict(name="gpu-cluster"), gpus="0")      # a job on a cluster lane is not this queue's
    assert scheduler.next_job(a, where="local", accept=lambda x: x.id != light.id,
                              claim=lambda x: pytest.fail("a cluster job claimed a slot")) is None
    assert "gpu_wait" not in a.summary_of(onlane)


def test_a_streaming_class2d_joins_its_extraction(tmp_path, env):
    a = Project(str(tmp_path / "A"))
    ext = _job(a, "Extract", status="running", label="e")
    a.update_params(ext, run_gpus=[1], run_device="", run_pid=os.getpid())
    a.set_status(a.job(ext.id), "running")
    h, _ = claim(gpulock.ledger(), "extraction", gpus=(1,), ticket=False)
    j = a.new_job("Class2D", dict(stream=True), [ext], "s")
    a.set_status(j, "queued", {})
    p = scheduler.claim_job(a, a.job(j.id), [0, 1])
    assert p.gpus == [1] and len(_held(1)) == 2                    # beside it, whatever the limit
    h.release()
    assert len(_held(1)) == 1 and scheduler.claim_job(a, _job(a, gpus="1"), [0, 1]) is None   # it keeps the GPU after
    p.release()


def test_inline_run_waits_for_its_slot(tmp_path, env, monkeypatch, capsys):
    """api inline=True goes through run_job: it waits and says so, then holds the GPU while it runs."""
    from types import SimpleNamespace

    from celeris import jobs
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "count", lambda: 1)
    monkeypatch.setattr(gpu, "uuid", lambda i: UU[i].removeprefix("GPU-"))    # torch's spelling
    during = []

    def run(project, job, log=print):
        during.append(len(_held()))
        project.set_status(project.job(job.id), "finished", {})
    monkeypatch.setattr(jobs, "registry", lambda: {"Refine3D": SimpleNamespace(run=run, type="Refine3D", key=None)})
    a = Project(str(tmp_path / "A"))
    j = _job(a)
    blocker, _ = claim(gpulock.ledger(), "x", root="/p/other", job_id=7, ticket=False)
    said = []
    t = threading.Thread(target=lambda: scheduler.run_job(a, j, log=said.append, auto_select=False), daemon=True)
    t.start()
    assert _wait(lambda: said)
    assert "waiting for a GPU slot" in said[0] and "project other job 007" in said[0]
    assert a.job(j.id).status == "queued" and not during
    blocker.release()
    t.join(HANG_S)
    assert during == [1] and a.job(j.id).status == "finished" and not _held()
    assert any("got GPU 0" in x for x in said)


def test_process_hold_without_nvidia_smi(env, monkeypatch, capsys):
    """AMD / Intel on Linux: nvidia-smi lists nothing (an empty table) and the backend names its GPUs by UUIDs of its
    own. process_hold raised "unknown GPU" for them, so the CLI and a Session stopped before running; now each GPU is
    held by its place among this process's GPUs (index-N, as the queue numbers them there), and the CLI gets them.
    (A CUDA backend without nvidia-smi names its cards by their UUIDs instead: the test below.)"""
    from celeris import cli
    env(gpus=[])
    amd = ["58580e5b-2f5c-4e0a-9c3c-aaaaaaaaaaaa", "58580e5b-2f5c-4e0a-9c3c-bbbbbbbbbbbb"]
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "count", lambda: 2)
    monkeypatch.setattr(gpu, "uuid", lambda i: amd[i])
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "xpu", "gpus": [
        dict(index=i, uuid=u, name="X") for i, u in enumerate(amd)]})
    h = gpulock.process_hold(uuids=[amd[1]], log=lambda *a: None, timeout=1.0)
    assert h is not None and h.gpus == [1] and h.uuids == ["index-1"]
    assert gpulock.process_hold(uuids=[amd[1]]) is None                     # it has it
    gpulock.release_process_holds()
    assert cli._hold_gpus([0, 1], 1) == [0]                                   # the CLI's way in (pick_devices)
    gpulock.release_process_holds()
    # a UUID that is no GPU of this process either: no lock, said, and the run goes on
    said = []
    assert gpulock.process_hold(uuids=["not-a-gpu"], log=said.append, timeout=1.0) is None and said
    # nvidia-smi lists other cards (an NVIDIA card beside the one this process runs on): no number, no lock, no stop
    env()
    said.clear()
    assert gpulock.process_hold(uuids=[amd[0]], log=said.append, timeout=1.0) is None
    assert "does not list" in said[0]
    with pytest.raises(ValueError, match="unknown GPU"):                      # a name that is nothing, as before
        gpulock.process_hold(uuids=["GPU-nothing"], log=lambda *a: None, timeout=1.0)


def test_process_hold_timeout_says_what_holds_it(tmp_path, env):
    led = gpulock.ledger()
    blocker, _ = claim(led, "x", root="/p/other", job_id=7, ticket=False)
    with pytest.raises(gpulock.GpuBusy, match="project other job 007"):
        gpulock.process_hold(uuids=[UU[0]], timeout=0.1, log=lambda *a: None)
    assert not led._tickets
    h = gpulock.process_hold(candidates=[UU[0], UU[1]], count=1, log=lambda *a: None)
    assert h.gpus == [1]
    assert gpulock.process_hold(candidates=[UU[0], UU[1]], count=1) is None     # it has one
    assert gpulock.process_hold(uuids=[UU[1]]) is None
    gpulock.release_process_holds()
    blocker.release()


def test_two_dashboards_never_start_a_job_twice(tmp_path, env, fake_job):
    gpulock.ledger().set_settings(jobs_per_gpu=2)
    a = Project(str(tmp_path / "A"))
    j = _job(a, sleep_s=0)
    one = scheduler.claim_job(a, j, [0])
    assert one is not None
    assert scheduler.claim_job(a, a.job(j.id), [0]) is None        # another queue of the project: it has its slot
    one.release()
    tw = scheduler.claim_job(a, a.job(j.id), [0])
    a.set_status(a.job(j.id), "cancelled", {})
    with pytest.raises(ValueError):                                 # no longer queued
        scheduler.start(a, j, gpus=tw.gpus, hold=tw.hold)
    assert not tw.hold.fds and not _held()                          # and its slot is free again


# ---------------------------------------------------------------------------------------- the dashboard
def test_dashboard_runs_the_queue_on_the_ledger(tmp_path, env, fake_job, monkeypatch):
    from fastapi.testclient import TestClient

    from celeris import webapp
    a, b = Project(str(tmp_path / "A")), Project(str(tmp_path / "B"))
    release = str(tmp_path / "release")        # (A holds its GPU until the page has been read: no race on a loaded machine)
    ja, jb = _job(a, sleep_s=900, until_file=release, gpus="0"), _job(b, sleep_s=0, gpus="0")
    ca = TestClient(webapp.create(str(tmp_path / "wa"), project_dir=a.root))
    cb = None
    try:
        assert _wait(lambda: a.job(ja.id).status in ("running", "finished") and _held_yet())
        # B's dashboard only once A's job holds GPU 0: both started together, B's queue could take the GPU first on a
        # loaded machine - its 0 s job then ran and finished, A's waited, and B's card never said it waited (the wait
        # below timed out after 300 s in four of five full runs on a cluster node)
        cb = TestClient(webapp.create(str(tmp_path / "wb"), project_dir=b.root))
        assert _wait(lambda: "gpu_wait" in b.summary_of(jb)), (b.job(jb.id).status, b.summary_of(jb), _held())
        assert _wait(lambda: "gpu_wait" in ([x for x in cb.get("/api/project").json()["jobs"] if x["id"] == jb.id][0]["summary"]))
        m = cb.get("/api/project/machine").json()
        locks = m["locks"]
        assert locks["on"] and [h["project"] for h in locks["gpus"][0]["holders"]] == ["A"]
        row = [x for x in cb.get("/api/project").json()["jobs"] if x["id"] == jb.id][0]
        assert "project A job 001" in row["summary"]["gpu_wait"]
        assert cb.post("/api/project/queue", json=dict(jobs_per_gpu=2)).json()["jobs_per_gpu"] == 2
        assert ca.get("/api/project/queue").json()["jobs_per_gpu"] == 2      # the machine's, not the dashboard's
        cb.post("/api/project/gpulocks", json=dict(exclude=[2]))
        assert ca.get("/api/project/machine").json()["locks"]["gpus"][2]["excluded"]
        mon = ca.get("/api/project/monitor?brief=1").json()["last"]["gpus"][0]["slots"]
        assert mon["used"] >= 1
        open(release, "w").close()
        assert _wait(lambda: b.job(jb.id).status == "finished")   # it runs when A's ends, on nobody's order but the ledger's
    finally:
        open(release, "w").close()
        ca.close()
        if cb is not None:
            cb.close()


def test_no_flock_means_no_ledger(monkeypatch, tmp_path):
    """Windows has no fcntl: the queue works as before, from the project's catalog alone."""
    from celeris import gpulock
    monkeypatch.setenv("CELERIS_GPU_LOCKS", str(tmp_path / "locks"))
    monkeypatch.setattr(gpulock, "fcntl", None)
    assert gpulock.ledger() is None
    assert gpulock.status() == dict(on=False, dir="", why="no file locks on this system")


def _fake_backend(monkeypatch, n=3):
    """The backend as on a machine with n GPUs (this process's numbering = nvidia-smi's); set_device recorded. The
    backend's own set_device (releasing a hold puts the previous device back through it) does nothing: the real
    torch.cuda.set_device raised on a CPU build (no torch._C._cuda_setDevice, torch 2.4 - 2.15) and changed a real GPU
    machine's current device."""
    current = []
    monkeypatch.setattr(gpu, "_backend_set_device", lambda d: None)
    monkeypatch.setattr(gpu, "nvidia_ours", lambda: True)   # (the suite run in an XPU / ROCm build: the fake cards count)
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "count", lambda: n)
    monkeypatch.setattr(gpu, "uuid", lambda i: UU[i])
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    monkeypatch.setattr(gpu, "total_memory", lambda d: 16 << 30)
    monkeypatch.setattr(gpu, "name", lambda i: f"Fake {i}")
    monkeypatch.setattr(gpu, "set_device", lambda d: current.append(str(d)))
    # copies between the fake GPUs return what was sent: gpu.check_peers (job_devices / one_gpu_if_broken with two or
    # more GPUs) copied real tensors to cuda:0 - cuda:2 - torch's CUDA initialisation raised on a CPU build, and a GPU
    # machine's own cards (and its peer-copy cache file) were used
    monkeypatch.setattr(gpu, "check_peers", lambda devs: True)
    return current


def test_an_inline_job_runs_on_the_gpu_its_process_holds(env, monkeypatch, tmp_path):
    """A script holding one GPU (eval_gpu.held_gpu: process_hold) ran an inline Refine3D with gpus auto: own_hold asked
    for every GPU, its own among them, and waited on itself for ever - every other GPU of the machine kept for it
    (a workstation). The job runs on the GPU its process holds: own_hold takes nothing more, pick_devices
    gives that GPU and makes it the current device."""
    from celeris import cli
    from celeris.project import Job
    current = _fake_backend(monkeypatch)
    mine = gpulock.process_hold(uuids=[UU[2]], label="evaluation", log=lambda *a: None, timeout=1.0)
    assert mine is not None and mine.gpus == [2]
    job = Job(id=11, type="Refine3D", name="011_refine3d", label="", params=dict(gpus="auto"), inputs=[], status="queued",
              root=str(tmp_path))
    prj = type("P", (), dict(root=str(tmp_path)))()
    t0 = time.time()
    lease = scheduler.own_hold(prj, job, log=lambda *a: None)              # nothing more to take: it runs on its own,
    assert isinstance(lease, gpulock.Lease) and lease.gpus == [2]          # under a lease on that hold
    assert cli.pick_devices("auto", 500_000, 240, 1.0, 3.0) == ["cuda:2"]   # (many particles: "auto" would take all)
    assert cli.pick_devices("any:1", 10) == ["cuda:2"]
    assert current[-1] == "cuda:2"
    assert time.time() - t0 < 5 and not gpulock.ledger()._tickets
    gpulock.release_process_holds(lease)
    gpulock.release_process_holds()


def test_a_request_never_waits_on_its_own_process(env, monkeypatch):
    """GPUs named by a job (gpus "0,2") in a process that holds GPU 2: GPU 0 is taken beside it, not a wait for a slot
    the process itself fills. A request that can never be granted (one of its GPUs held by this very process outside
    its process holds) fails at once and says why, instead of keeping the other GPUs for itself for ever."""
    _fake_backend(monkeypatch)
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    t0 = time.time()
    h = gpulock.process_hold(uuids=[UU[0], UU[2]], log=lambda *a: None, timeout=None)
    assert h is not None and h.gpus == [0] and time.time() - t0 < 5
    gpulock.release_process_holds()
    led = gpulock.ledger()
    # a process hold of this process the module does not list (taken through the ledger directly): never freed while
    # this process waits; a slot its queue claimed for a job (another key) is waited for as before
    own, _ = led.claim(f"proc{os.getpid()}-0-99", dict(label="own"), [1], all_of([1], 1), 1, want=[1], ticket=False)
    assert own is not None
    t0 = time.time()
    with pytest.raises(gpulock.GpuBusy, match="this process"):
        gpulock.process_hold(uuids=[UU[0], UU[1]], log=lambda *a: None, timeout=None)
    assert time.time() - t0 < 5 and not led._tickets
    own.release()



@pytest.fixture
def bounded(monkeypatch):
    """A wait that the code under test should never make is bounded: a regression fails (GpuBusy) instead of hanging."""
    monkeypatch.setattr(gpulock, "process_wait_s", BOUND_S)


def test_automatic_device_choice_keeps_to_the_gpus_held(env, monkeypatch, bounded):
    """Holding GPU 2 (a script's held_gpu), an inline job naming no GPUs takes no hold (own_hold) - so every automatic
    device choice must keep to GPU 2: gpu.job_devices ("all" gave GPUs 0, 1 and 2: tomography, movie jobs, Polish),
    gpu.one_device, TemplateMatch's devices, Subtract / SubParticles' "most free" choice. GPUs named stay named."""
    from celeris import tm2d
    _fake_backend(monkeypatch)
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "_current", lambda: 0)                # (GPU 0 current: set_device is only recorded)
    monkeypatch.setattr(gpu, "is_gpu", lambda d: str(d).startswith("cuda"))
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    assert gpu.job_devices("all") == ["cuda:2"] and gpu.job_devices("auto") == ["cuda:2"]
    assert gpu.job_devices("any:2") == ["cuda:2"] and gpu.one_device("auto") == "cuda:2"
    assert gpu.job_devices("0") == ["cuda:0"] and gpu.usable() == [2]
    assert [str(d) for d in tm2d._devices("all")] == ["cuda:2"] and [str(d) for d in tm2d._devices("auto")] == ["cuda:2"]
    gpulock.release_process_holds()
    assert gpu.job_devices("all") == ["cuda:0", "cuda:1", "cuda:2"] and gpu.usable() == [0, 1, 2]
    assert gpu.one_device("auto") == "cuda"


def test_more_gpus_while_holding_some_never_waits(env, monkeypatch, bounded):
    """A process holding GPU 2 asks for GPUs 0 and 2 while an older ticket wants 0 and 2 (all-or-wait keeps GPU 0 for
    it): each waits for the other's GPU. A request refused while this process holds GPUs raises GpuBusy at once and
    leaves no ticket; without holds a request waits as before."""
    _fake_backend(monkeypatch)
    led = gpulock.ledger()
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    older, why = claim(led, "older", gpus=(0, 2), every=True, root="/p/B")
    assert older is None and len(led._tickets) == 1
    t0 = time.time()
    with pytest.raises(gpulock.GpuBusy, match="holds GPU 2"):
        gpulock.process_hold(uuids=[UU[0], UU[2]], log=lambda *a: None)
    assert time.time() - t0 < BOUND_S / 2 and len(led._tickets) == 1   # (only the older one's)
    gpulock.release_process_holds()
    for k in list(led._tickets):
        led.drop_ticket(k)


def test_candidates_count_the_gpus_held(env, monkeypatch, bounded):
    """Holding GPU 2, two of GPUs 0-2 wanted, GPU 1 busy: GPU 0 is taken beside GPU 2 (the request waited for a second
    free GPU among all three)."""
    _fake_backend(monkeypatch)
    led = gpulock.ledger()
    busy, _ = claim(led, "busy", gpus=(1,), root="/p/other", job_id=3, ticket=False)
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    t0 = time.time()
    h = gpulock.process_hold(candidates=UU[:3], count=2, log=lambda *a: None)
    assert h is not None and h.gpus == [0] and time.time() - t0 < BOUND_S / 2
    assert sorted(gpulock.held_numbers()) == [0, 2]
    gpulock.release_process_holds()
    busy.release()


def test_an_interrupted_wait_leaves_no_ticket(env, monkeypatch, bounded):
    """An exception while waiting (Ctrl-C, a failing log) dropped the ticket only on a time-out: the ticket stayed and
    held up other jobs until it went stale."""
    _fake_backend(monkeypatch)
    led = gpulock.ledger()
    busy, _ = claim(led, "busy", gpus=(0,), root="/p/other", job_id=3, ticket=False)

    def stop(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(gpulock.time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        gpulock.process_hold(uuids=[UU[0]], log=lambda *a: None)
    assert not led._tickets
    busy.release()



def test_every_automatic_device_is_a_held_gpu(env, monkeypatch, bounded):
    """Holding GPU 2: gpu.default() - the device of the many jobs that do not choose one (TomoReconstructParticle,
    ...) - is GPU 2, a cluster node's "auto" (CELERIS_CATALOG: every GPU) keeps to it too (tm2d._devices gave 0, 1, 2),
    and taking the hold makes GPU 2 the current device when the current one is not held."""
    from celeris import tm2d
    current = _fake_backend(monkeypatch)
    cur = [0]
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "is_gpu", lambda d: str(d).startswith("cuda"))
    monkeypatch.setattr(gpu, "_current", lambda: cur[0])
    monkeypatch.setattr(gpu, "set_device", lambda d: (current.append(str(d)), cur.__setitem__(0, int(str(d)[5:]))))
    assert gpu.default() == "cuda"
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    assert current[-1] == "cuda:2"
    cur[0] = 0                                     # (another thread, or a set_device after the hold)
    monkeypatch.setenv("CELERIS_CATALOG", "/x/catalog.db")
    assert gpu.default() == "cuda:2" and gpu.auto_device() == "cuda:2"
    assert [str(d) for d in tm2d._devices("auto")] == ["cuda:2"]
    assert gpu.job_devices("auto") == ["cuda:2"]
    gpulock.release_process_holds()
    assert gpu.default() == "cuda"



def _per_thread(monkeypatch):
    """The backend's current device per thread, as CUDA's; gpu.use / set_device themselves (their records) kept."""
    cur = {}
    real_set = gpu.set_device
    _fake_backend(monkeypatch)
    import contextlib
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "is_gpu", lambda d: str(d).startswith("cuda"))
    monkeypatch.setattr(gpu, "_current", lambda: cur.get(threading.get_ident(), 0))

    def backend_set(d):
        cur[threading.get_ident()] = int(str(d)[5:])

    @contextlib.contextmanager
    def backend_use(d):
        me, was = threading.get_ident(), cur.get(threading.get_ident(), 0)
        cur[me] = int(str(d)[5:])
        try:
            yield
        finally:
            cur[me] = was
    monkeypatch.setattr(gpu, "_backend_set_device", backend_set)
    monkeypatch.setattr(gpu, "_backend_use", backend_use)
    monkeypatch.setattr(gpu, "set_device", real_set)
    return cur


def test_a_device_chosen_explicitly_is_kept(env, monkeypatch, bounded):
    """gpu.default() redirects to a held GPU only in a thread that chose no device: inside gpu.use(cuda:0) (a Session's
    classifier on GPU 0, on_devices) or after set_device it is that device, not the held one (helpers allocated on
    GPU 1 while the work ran on GPU 0)."""
    cur = _per_thread(monkeypatch)
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    out = {}

    def worker():
        out["plain"] = gpu.default()                       # a thread that chose nothing: the held GPU
        with gpu.use("cuda:0"):
            out["use"] = gpu.default()
        out["after"] = gpu.default()
        gpu.set_device("cuda:1")
        out["set"] = gpu.default()
    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert out == dict(plain="cuda:2", use="cuda", after="cuda:2", set="cuda")
    gpulock.release_process_holds()


def test_release_gives_back_the_callers_device(env, monkeypatch, bounded):
    """A hold that made its GPU current puts the caller's previous device back when it is released."""
    cur = _per_thread(monkeypatch)
    me = threading.get_ident()
    cur[me] = 0
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    assert cur[me] == 2
    gpulock.release_process_holds()
    assert cur[me] == 0


def test_held_gpus_follow_the_visible_gpus(env, monkeypatch, bounded):
    """held_local's answer depends on what this process sees (CUDA_VISIBLE_DEVICES, CELERIS_GPU_MAP): the same holds
    in another visibility are worked out again, not read from the cache."""
    _per_thread(monkeypatch)
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    assert gpulock.held_local() == [2]
    gpulock.release_process_holds()
    monkeypatch.setattr(gpu, "count", lambda: 1)                 # only GPU 2 visible: this process's GPU 0
    monkeypatch.setattr(gpu, "uuid", lambda i: UU[2])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UU[2])
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    assert gpulock.held_local() == [0]
    gpulock.release_process_holds()


def test_model_editing_keeps_to_the_gpus_held(env, monkeypatch, bounded):
    """The model editor's GPU choices (modelzone._gpu_slot, _device) took a slot on another GPU (the most free one,
    GPU 0) in a process holding GPU 2."""
    from celeris import engine, modelzone
    _per_thread(monkeypatch)
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)      # (the suite's CPU switch: the editor would take the CPU)
    monkeypatch.setattr(engine, "gpu_free", lambda d: 20e9)
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    led = gpulock.ledger()
    dev, hold, why = modelzone._gpu_slot("test")
    assert str(dev) == "cuda:2" and hold is None and why == ""
    d, how = modelzone._device("auto")
    assert how == "GPU" and (str(d) == "cuda:2" or (str(d) == "cuda" and gpu._current() == 2))    # (GPU 2 current)
    assert sorted(gpulock.held_numbers()) == [2] and not led._tickets
    gpulock.release_process_holds()


def test_a_hold_taken_meanwhile_stops_the_wait(env, monkeypatch, bounded):
    """A request that started holding nothing waits; when another thread of the process takes a GPU meanwhile, the
    next refusal raises GpuBusy (it decided "holds nothing" once, before waiting, and slept on while holding GPU 2 -
    a cycle with an older ticket wanting GPU 2)."""
    _per_thread(monkeypatch)
    led = gpulock.ledger()
    busy, _ = claim(led, "busy", gpus=(0,), root="/p/other", job_id=3, ticket=False)
    took = []
    real_sleep = time.sleep

    def sleep(s):
        if not took:                                   # (another thread of this process, while this one waits)
            th = threading.Thread(target=lambda: took.append(gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None,
                                                                                   timeout=1.0)))
            th.start()
            th.join()
        real_sleep(0.01)

    class Clock:                                       # process_hold's own sleep only (not subprocess's: nvidia-smi)
        def __getattr__(self, k):
            return sleep if k == "sleep" else getattr(time, k)
    monkeypatch.setattr(gpulock, "time", Clock())
    t0 = time.time()
    with pytest.raises(gpulock.GpuBusy, match="holds GPU 2"):
        gpulock.process_hold(uuids=[UU[0]], log=lambda *a: None)
    assert took and took[0] is not None and time.time() - t0 < BOUND_S / 2 and not led._tickets
    gpulock.release_process_holds()
    busy.release()


def test_automatic_choices_keep_to_held_gpus_after_an_explicit_device(env, monkeypatch, bounded):
    """Holding GPU 2 with GPU 0 made current explicitly (set_device): own_hold takes nothing for an automatic job, so
    its devices must still be held ones - job_devices / one_device / the model editor took GPU 0. default() keeps the
    explicit choice (helpers of the code that chose it)."""
    from celeris import engine, modelzone
    _per_thread(monkeypatch)
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    monkeypatch.setattr(engine, "gpu_free", lambda d: 20e9)
    gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    gpu.set_device("cuda:0")
    assert gpu.default() == "cuda"                       # (the explicit choice: GPU 0, current)
    assert gpu.auto_device() == "cuda:2" and gpu.job_devices("auto") == ["cuda:2"] and gpu.one_device("auto") == "cuda:2"
    assert str(modelzone._device("auto")[0]) == "cuda:2"
    gpulock.release_process_holds()


def test_the_device_goes_back_on_the_thread_that_took_the_hold(env, monkeypatch, bounded):
    """A hold taken on thread A and released on thread B: B's device stays (it moved to GPU 0); A's own record is not
    applied elsewhere. A hold taken inside gpu.use leaves no "chose a device" mark behind once released."""
    cur = _per_thread(monkeypatch)
    box = {}

    def a():
        cur[threading.get_ident()] = 0
        box["h"] = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
        box["a"] = cur[threading.get_ident()]
    t = threading.Thread(target=a)
    t.start()
    t.join()
    assert box["a"] == 2
    me = threading.get_ident()
    cur[me] = 1
    gpulock.release_process_holds(box["h"])
    assert cur[me] == 1                                  # (B kept its GPU)

    def c():
        with gpu.use("cuda:0"):
            h = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
            gpulock.release_process_holds(h)
            box["inside"] = gpu.chose_device()
        box["after"] = gpu.chose_device()
    t = threading.Thread(target=c)
    t.start()
    t.join()
    assert box == dict(box, inside=True, after=False)


def test_a_borrowed_hold_lasts_until_its_jobs_end(env, monkeypatch, bounded, tmp_path):
    """An inline job in a process holding GPU 2 borrows that hold (own_hold); the holder releasing it while the job
    runs must not free GPU 2 to other jobs until the job has ended (a real exclusive claim got it)."""
    from celeris.project import Job
    _per_thread(monkeypatch)
    led = gpulock.ledger()
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    job = Job(id=11, type="Refine3D", name="011_refine3d", label="", params=dict(gpus="auto"), inputs=[], status="queued",
              root=str(tmp_path))
    prj = type("P", (), dict(root=str(tmp_path)))()
    lease = scheduler.own_hold(prj, job, log=lambda *a: None)
    assert lease is not None
    gpulock.release_process_holds(mine)                  # the script lets go while the job still runs
    assert claim(led, "other", gpus=(2,), root="/p/other", ticket=False)[0] is None
    gpulock.release_process_holds(lease)                 # the job ends: now it is free
    other, _ = claim(led, "other", gpus=(2,), root="/p/other", ticket=False)
    assert other is not None
    other.release()


def _job_of(tmp_path, gpus="auto", jid=11):
    from celeris.project import Job
    job = Job(id=jid, type="Refine3D", name=f"{jid:03d}_refine3d", label="", params=dict(gpus=gpus), inputs=[],
              status="queued", root=str(tmp_path))
    return type("P", (), dict(root=str(tmp_path)))(), job


def test_a_lease_and_the_owners_release_never_cross(env, monkeypatch, bounded):
    """Borrowing and the owner's release are one step each: a borrow arriving while the owner closes its hold gets no
    lease on the closed hold; an owner release arriving while a borrow takes its references leaves the hold open for
    it (both orders let an exclusive claim in while the job still ran)."""
    _per_thread(monkeypatch)
    led = gpulock.ledger()
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    got = []
    real_release = gpulock.Hold.release

    def release_with_a_borrow_meanwhile(self):
        t = threading.Thread(target=lambda: got.append(gpulock.borrow()))
        t.start()
        t.join(0.5)                                      # (the borrow may only run once the release is through)
        real_release(self)
        got.append(t)
    monkeypatch.setattr(gpulock.Hold, "release", release_with_a_borrow_meanwhile)
    gpulock.release_process_holds(mine)
    got[-1].join(5)
    leases = [x for x in got if isinstance(x, gpulock.Lease) or x is None]
    assert leases == [None] or all(h.fds for h in leases[0].holds), "a lease on a closed hold"
    monkeypatch.setattr(gpulock.Hold, "release", real_release)
    # the other order: the owner lets go while a borrow is taking its references
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    real_init = gpulock.Lease.__init__

    def init_with_a_release_meanwhile(self, *a, **k):
        t = threading.Thread(target=lambda: gpulock.release_process_holds(mine))
        t.start()
        t.join(0.5)
        real_init(self, *a, **k)
        self._t = t
    monkeypatch.setattr(gpulock.Lease, "__init__", init_with_a_release_meanwhile)
    lease = gpulock.borrow()
    lease._t.join(5)
    assert lease is not None and all(h.fds for h in lease.holds)
    assert claim(led, "other", gpus=(2,), root="/p/other", ticket=False)[0] is None
    gpulock.release_process_holds(lease)
    other, _ = claim(led, "other", gpus=(2,), root="/p/other", ticket=False)
    assert other is not None
    other.release()


def test_a_job_naming_a_held_gpu_borrows_it(env, monkeypatch, bounded, tmp_path):
    """A job naming GPU 2 (held by its process) borrows that hold; naming GPUs 0 and 2 borrows 2 and takes 0 - both
    given back together when the job ends; the owner's release meanwhile does not free GPU 2."""
    _per_thread(monkeypatch)
    led = gpulock.ledger()
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    prj, job = _job_of(tmp_path, gpus="2")
    lease = scheduler.own_hold(prj, job, log=lambda *a: None)
    assert isinstance(lease, gpulock.Lease) and lease.gpus == [2]
    gpulock.release_process_holds(mine)
    assert claim(led, "other", gpus=(2,), root="/p/other", ticket=False)[0] is None
    gpulock.release_process_holds(lease)
    other, _ = claim(led, "other", gpus=(2,), root="/p/other", ticket=False)
    assert other is not None
    other.release()
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    prj, job = _job_of(tmp_path, gpus="0,2", jid=12)
    lease = scheduler.own_hold(prj, job, log=lambda *a: None)
    assert isinstance(lease, gpulock.Lease) and lease.gpus == [0, 2]
    assert sorted(gpulock.held_numbers()) == [0, 2]
    gpulock.release_process_holds(lease)
    assert gpulock.held_numbers() == [2]               # (GPU 0 given back with the job; GPU 2 still the owner's)
    gpulock.release_process_holds(mine)


def test_jobs_borrowing_an_exclusive_hold_take_turns(env, monkeypatch, bounded):
    """Two independent jobs (threads) borrowing one exclusive hold (share 1) ran on GPU 2 together, each sizing its
    work for the whole card. The second waits for the first; the same thread borrows again at once (a job's own
    inline steps)."""
    _per_thread(monkeypatch)
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0, limit=1)
    assert mine.share == 1
    first = gpulock.borrow()
    again = gpulock.borrow()                            # (the same thread: no wait)
    order = []

    def second():
        lease = gpulock.borrow()
        order.append("second in")
        gpulock.release_process_holds(lease)
    t = threading.Thread(target=second)
    t.start()
    t.join(0.5)
    order.append("first out")
    gpulock.release_process_holds(again)
    gpulock.release_process_holds(first)
    t.join(5)
    assert order == ["first out", "second in"]
    gpulock.release_process_holds(mine)


def test_a_named_request_covers_every_gpu_it_asked_for(env, monkeypatch, bounded, tmp_path):
    """A job naming GPUs 0 and 2 (2 held) while another thread takes GPU 0 meanwhile: its lease must still cover GPU 0
    (process_hold found it covered and gave nothing; the lease had GPU 2 only, and GPU 0's owner letting go let an
    outside claim in while the job ran)."""
    _per_thread(monkeypatch)
    led = gpulock.ledger()
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0)
    other = {}
    real_borrow = gpulock.borrow

    def borrow_then_another_takes_0(*a, **k):
        r = real_borrow(*a, **k)
        if not other:
            t = threading.Thread(target=lambda: other.setdefault("h", gpulock.process_hold(
                uuids=[UU[0]], log=lambda *a: None, timeout=1.0)))
            t.start()
            t.join()
        return r
    monkeypatch.setattr(gpulock, "borrow", borrow_then_another_takes_0)
    prj, job = _job_of(tmp_path, gpus="0,2")
    lease = scheduler.own_hold(prj, job, log=lambda *a: None)
    assert lease is not None and lease.gpus == [0, 2]
    gpulock.release_process_holds(other["h"])
    assert claim(led, "outside", gpus=(0,), root="/p/other", ticket=False)[0] is None
    gpulock.release_process_holds(lease)
    gpulock.release_process_holds(mine)


def test_a_new_slot_is_the_acquiring_jobs_first(env, monkeypatch, bounded, tmp_path):
    """A job's own new exclusive slot is its own from the moment it exists: a second job of the process borrowing it
    waits until the first ends (it borrowed at once and both ran on the GPU)."""
    _per_thread(monkeypatch)
    prj, job = _job_of(tmp_path, gpus="2")
    first = scheduler.own_hold(prj, job, log=lambda *a: None)
    assert first is not None and first.gpus == [2]
    order = []

    def second():
        lease = gpulock.borrow([2], log=lambda *a: None)
        order.append("second in")
        gpulock.release_process_holds(lease)
    t = threading.Thread(target=second)
    t.start()
    t.join(0.5)
    order.append("first out")
    gpulock.release_process_holds(first)
    t.join(5)
    assert order == ["first out", "second in"]


def test_nested_borrowing_never_deadlocks(env, monkeypatch, bounded):
    """Jobs A (on GPU 0) and B (on GPU 2) each asking for 0 and 2 inside: both waited for ever, each keeping its own.
    A nested request for a GPU another job uses raises GpuBusy instead; work a job hands to its GPU workers
    (on_devices, map_devices) borrows within that job (the parent waits for them)."""
    from celeris import abinitio, multigpu
    _per_thread(monkeypatch)
    h0 = gpulock.process_hold(uuids=[UU[0]], log=lambda *a: None, timeout=1.0, limit=1)
    h2 = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0, limit=1)
    errs, go = [], threading.Barrier(2)

    def job(first):
        lease = gpulock.borrow([first], log=lambda *a: None)
        go.wait()
        try:
            inner = gpulock.borrow([0, 2], log=lambda *a: None)
            gpulock.release_process_holds(inner)
        except gpulock.GpuBusy as e:
            errs.append(e)
        go.wait()
        gpulock.release_process_holds(lease)
    ts = [threading.Thread(target=job, args=(g,)) for g in (0, 2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert not any(t.is_alive() for t in ts) and len(errs) >= 1
    # a job's workers borrow within the job
    outer = gpulock.borrow([0, 2], log=lambda *a: None)
    with gpulock.chain(outer.token):
        clf = type("C", (), dict(devs=["cuda:0", "cuda:2"]))()
        monkeypatch.setattr(abinitio, "_devices", lambda c: c.devs)
        monkeypatch.setattr(gpu, "synchronize", lambda dev=None: None)
        monkeypatch.setattr(multigpu, "warm_up", lambda devs: None)
        monkeypatch.setattr(multigpu, "start_device", lambda d: None)     # (fake GPUs: no memory cap, no cache)
        monkeypatch.setattr(multigpu, "release", lambda *a, **k: None)
        got = abinitio.on_devices(clf, 4000, lambda lo, hi, d: gpulock.release_process_holds(
            gpulock.borrow([0, 2], log=lambda *a: None)) or (lo, hi), min_share=2000)
        assert got == [(0, 2000), (2000, 4000)]
        n = multigpu.map_devices(["cuda:0", "cuda:2"], [1, 2], lambda d, x: gpulock.release_process_holds(
            gpulock.borrow([0, 2], log=lambda *a: None)))
    gpulock.release_process_holds(outer)
    gpulock.release_process_holds(h0)
    gpulock.release_process_holds(h2)


def test_a_failing_job_setup_gives_its_lease_back(env, monkeypatch, bounded, tmp_path):
    """run_job took the lease, then its setup failed before the job's try: the lease (and an exclusive turn) stayed,
    and the next job waited for ever."""
    _per_thread(monkeypatch)
    a = Project(str(tmp_path / "A"))
    j = _job(a)
    mine = gpulock.process_hold(uuids=[UU[2]], log=lambda *a: None, timeout=1.0, limit=1)

    def boom(*a, **k):
        raise RuntimeError("setup failed")
    monkeypatch.setattr(scheduler, "_pin_settings", boom)
    with pytest.raises(RuntimeError, match="setup failed"):
        scheduler.run_job(a, j, log=lambda *a: None, auto_select=False)
    assert mine.borrowers == 0
    lease = gpulock.borrow([2], log=lambda *a: None, timeout=1.0)
    assert lease is not None
    gpulock.release_process_holds(lease)
    gpulock.release_process_holds(mine)


def test_a_named_request_holding_nothing_covers_every_gpu(env, monkeypatch, bounded, tmp_path):
    """A job naming GPUs 0 and 1 in a process holding none of them, while another thread takes GPU 0 meanwhile: the
    plain process_hold path took GPU 1 only (GPU 0 counted as held) and the lease was short. Every named request goes
    the borrow-then-take way, so the lease covers GPU 0 as well."""
    _per_thread(monkeypatch)
    led = gpulock.ledger()
    other = {}
    real = gpulock.process_hold

    def meanwhile_gpu0(*a, **k):
        if not other:
            t = threading.Thread(target=lambda: other.setdefault("h", real(uuids=[UU[0]], log=lambda *a: None,
                                                                          timeout=1.0)))
            t.start()
            t.join()
        return real(*a, **k)
    monkeypatch.setattr(gpulock, "process_hold", meanwhile_gpu0)
    prj, job = _job_of(tmp_path, gpus="0,1")
    lease = scheduler.own_hold(prj, job, log=lambda *a: None)
    assert lease is not None and lease.gpus == [0, 1]
    gpulock.release_process_holds(other["h"])
    assert claim(led, "outside", gpus=(0,), root="/p/other", ticket=False)[0] is None
    gpulock.release_process_holds(lease)


def test_mcp_movie_runs_hold_their_gpu(env, monkeypatch, bounded, tmp_path):
    """The MCP server's movie pipeline (process_movies -> _background) ran on the GPU with no ledger slot: other
    processes' jobs were placed on the same GPU. It runs under the job's lease (own_hold) and its chain."""
    from celeris import mcp_server, pipeline
    _per_thread(monkeypatch)
    a = Project(str(tmp_path / "A"))
    j = _job(a, type_="MotionCtf")
    seen = {}

    def run(prj, jobs, **k):
        seen["held"] = sorted(gpulock.held_numbers())
        seen["chain"] = gpulock.current_chain()
        return {}
    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(mcp_server, "_project", a)
    key = mcp_server._background(a, [j])
    mcp_server._bg[key]["thread"].join(HANG_S)
    assert mcp_server._bg[key]["error"] is None, mcp_server._bg[key]["error"]
    assert seen["held"] and seen["chain"] is not None
    assert not gpulock.held_numbers()                    # (given back when the run ended)



def test_wsl_desktop_memory_holds_the_card_only_when_little_is_left(env, monkeypatch):
    """Under WSL nvidia-smi lists no process: the unlisted memory is Windows' desktop and browsers (the Studio itself),
    not a job - it holds the card back only when less than SHARE_MIN_FREE_GB is left (8.6 GB of
    desktop sent the Studio's fit to the CPU)."""
    monkeypatch.setattr(gpulock, "_wsl", lambda: True)
    env(gpus=_gpus(used=8600))                                     # 8.6 GB unlisted, 7.4 GB free: allowed
    led = gpulock.ledger()
    h, why = claim(led, "a", gpus=(0,), ticket=False)
    assert h is not None, why
    h.release()
    env(gpus=_gpus(used=13000))                                    # 3 GB free: held back as before
    h, why = claim(led, "a", gpus=(0,), ticket=False)
    assert h is None and "lists no process" in why


def test_without_nvidia_smi_every_mask_locks_a_card_by_its_uuid(env, monkeypatch):
    """No nvidia-smi: a queue under a UUID mask (GPU-B first: index 0), a queue under a number mask (1) and a CLI hold
    all name card B by its UUID, so the second claim of it is refused (before: the number-masked queue and the CLI
    held "index-1" beside the first's UUID - two jobs on one card)."""
    env(gpus=[])
    raw = {"A": "aaaaaaaa-0000", "B": "bbbbbbbb-1111"}
    seen = {}
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "gpus": [
        dict(index=k, uuid=raw[c], name=f"Card {c}") for k, c in enumerate(seen["order"])]})
    led = gpulock.ledger()

    seen["order"] = ["B", "A"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-" + raw["B"] + ",GPU-" + raw["A"])
    t1 = gpulock.claim_table()
    assert [(r["index"], r["uuid"]) for r in t1] == [(0, "GPU-" + raw["B"]), (1, "GPU-" + raw["A"])]
    h1, _ = claim(led, "uuid_mask", gpus=(0,), table=t1)
    assert h1 is not None and h1.uuids == ["GPU-" + raw["B"]]

    seen["order"] = ["B"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    t2 = gpulock.claim_table()
    assert [(r["index"], r["uuid"]) for r in t2] == [(1, "GPU-" + raw["B"])]
    h2, why = claim(led, "number_mask", gpus=(1,), table=t2, ticket=False)
    assert h2 is None
    with pytest.raises(gpulock.GpuBusy):
        gpulock.process_hold(uuids=[raw["B"]], log=lambda *a: None, timeout=0.5)
    h1.release()
    h2, _ = claim(led, "number_mask", gpus=(1,), table=t2, ticket=False)
    assert h2 is not None and h2.uuids == ["GPU-" + raw["B"]]
    h2.release()


def test_without_uuids_the_numbers_stay_and_a_uuid_mask_waits(env, monkeypatch, tmp_path):
    """A backend that names no UUID: "index-N" as before; the queue under a UUID mask cannot tell which card its
    numbers are, so its job waits instead of locking a guess."""
    env(gpus=[])
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "gpus": [dict(index=0, uuid=None, name="X")]})
    assert gpulock.claim_table() == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbbbbbb-1111")
    monkeypatch.delenv("CELERIS_QUEUE_GPUS")          # (the queue's numbers: places in the mask)
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Refine3D", {"gpus": "auto"}, [], "w")
    p.set_status(j, "queued")
    assert scheduler.claim_job(p, p.job(j.id), [0]) is None
    assert "CUDA_VISIBLE_DEVICES" in (p.summary_of(p.job(j.id)).get("gpu_wait") or "")
    # an explicit numeric CELERIS_QUEUE_GPUS: physical numbers, claimed by number as the release candidate did
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "0")
    placed = scheduler.claim_job(p, p.job(j.id), [0])
    assert placed is not None and placed.hold.uuids == ["index-0"]
    placed.hold.release()


def test_claim_table_is_empty_where_the_backend_identity_is_not_sure(env, monkeypatch):
    """No nvidia-smi: a MIG slice is reported by its card's UUID (every slice of the card shares it), so only a mask of
    MIG UUIDs names it - kept as the slice's identity, the card as its parent; two devices with one UUID, a ROCm or an
    XPU backend: no backend table (index-N, or a UUID-masked queue waits)."""
    env(gpus=[])
    card = "11111111-2222-3333-4444-555555555555"
    probe = {"kind": "cuda", "vendor": "NVIDIA (CUDA)", "gpus": [dict(index=0, uuid=card, name="NVIDIA A100 MIG 3g.20gb")]}
    monkeypatch.setattr(gpu, "probe", lambda *a: probe)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert gpulock.claim_table() == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-aaaa-bbbb")
    t = gpulock.claim_table()
    assert t[0]["uuid"] == "MIG-aaaa-bbbb" and t[0]["parent_uuid"] == "GPU-" + card
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    probe.update(gpus=[dict(index=0, uuid="x1", name="A"), dict(index=1, uuid="GPU-x1", name="A")])
    assert gpulock.claim_table() == []                                  # (one UUID twice)
    probe.update(gpus=[dict(index=0, uuid="x1", name="A")], vendor="AMD (ROCm)")
    assert gpulock.claim_table() == []
    probe.update(kind="xpu", vendor="Intel (XPU)")
    assert gpulock.claim_table() == []


@pytest.mark.parametrize("positional", [False, True], ids=["numbers", "uuid-mask"])
def test_legacy_index_holds_and_exclusions_count_for_backend_uuids(env, monkeypatch, positional):
    """A process of an older Celeris holds "index-0" (no nvidia-smi), an exclusion was saved as "index-1": a claim by
    the backend's UUID honours both where the number names its GPU; under a UUID mask (places: not sure) any index
    hold blocks every GPU until it ends."""
    env(gpus=[])
    raw = ["aaaaaaaa-0000", "bbbbbbbb-1111"]
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "gpus": [
        dict(index=k, uuid=u, name="X") for k, u in enumerate(raw)]})
    if positional:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join("GPU-" + u for u in raw))
    led = gpulock.ledger()
    old, _ = claim(led, "old", gpus=(0,), table=[], ticket=False)       # (keyed index-0)
    assert old is not None and old.uuids == ["index-0"]
    t = gpulock.claim_table()
    assert all(r["backend"] and r["positional"] == positional for r in t)
    h, _ = claim(led, "new0", gpus=(0,), table=t, ticket=False)
    assert h is None                                                    # card 0 held by the old process
    h, _ = claim(led, "new1", gpus=(1,), table=t, ticket=False)
    assert (h is None) == positional                                    # not sure which card: wait
    if h is not None:
        h.release()
    old.release()
    led.set_settings(exclude=["index-1"])
    h, _ = claim(led, "new1b", gpus=(1,), table=t, ticket=False)
    assert h is None                                                    # the page's GPU 1, excluded
    h, _ = claim(led, "new0b", gpus=(0,), table=t, ticket=False)
    assert h is not None
    h.release()
    led.set_settings(exclude=[])


def test_a_claim_while_the_gpus_cannot_be_told_apart_counts_the_uuid_holds(env):
    """A job holds card 0 under its UUID. One nvidia-smi call fails and the backend gives no table (the dashboard runs
    none): the claim names GPUs "index-N", a slot nobody held - and a second job was granted the card the first one
    has. Now every hold under a UUID counts on such a number until the table answers again."""
    led = gpulock.ledger()
    first, _ = claim(led, "first", gpus=(0,), ticket=False)
    assert first is not None and first.uuids == [UU[0]]
    h, _ = claim(led, "blind", gpus=(0,), table=[], ticket=False)
    assert h is None
    first.release()
    h, _ = claim(led, "blind2", gpus=(0,), table=[], ticket=False)
    assert h is not None and h.uuids == ["index-0"]
    h.release()


def test_queue_list_read_without_nvidia_smi_is_read_again_when_it_answers(env, monkeypatch, tmp_path):
    """A dashboard given one GPU by a UUID mask (GPU B, physical 1) starts while nvidia-smi fails: its
    list is [0], the mask's place. nvidia-smi answering later numbers card A 0: the list is read again before the next
    claim, so the next job gets B (1), not A. A streaming Class2D beside its running Extract (run_gpus saved in the
    old numbering) finds the extraction's GPU by the UUID its slot holds."""
    env(gpus=[])
    monkeypatch.delenv("CELERIS_QUEUE_GPUS")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UU[1])
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "vendor": "NVIDIA (CUDA)", "gpus": [
        dict(index=0, uuid=UU[1].removeprefix("GPU-"), name="Fake 1")]})
    gpu.host_only()  # the dashboard discovers GPUs through the probe, even if CUDA was initialized earlier
    lst = scheduler.QueueGpuList()
    assert lst.gpus == [0] and not lst.with_smi
    p = Project(str(tmp_path / "prj"))
    ext = _job(p, "Extract", "ext")
    placed = scheduler.claim_job(p, ext, lst.now())               # (no nvidia-smi yet: by the backend's UUID)
    assert placed is not None and placed.hold.uuids == [UU[1]]
    p.update_params(ext, run_gpus=[0])                             # (as _start saves it: the mask's place)
    p.set_status(p.job(ext.id), "running", {})
    env()                                                          # nvidia-smi answers: A 0, B 1, C 2
    assert lst.now() == [1] and lst.with_smi
    pick = _job(p, "Refine3D", "next")
    assert scheduler.claim_job(p, pick, lst.now()) is None          # (B is the extraction's; never card A, physical 0)
    assert not any(h for h in gpulock.ledger()._holders(UU[0])[0])
    c2 = p.new_job("Class2D", {"stream": True}, [ext.id], "stream")
    p.set_status(c2, "queued", {})
    s = scheduler.claim_job(p, p.job(c2.id), lst.now())
    assert s is not None and s.gpus == [1] and s.hold.uuids == [UU[1]]
    s.hold.release()
    placed.hold.release()


def test_a_streaming_class2d_waits_when_its_extractions_gpu_cannot_be_named(env, monkeypatch, tmp_path):
    """The extraction holds "index-0" (claimed by number without nvidia-smi); nvidia-smi answering numbers the cards
    by UUID: which card index-0 was is not known - the streaming Class2D waits, saying why, instead of guessing."""
    env(gpus=[])
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "xpu", "gpus": []})     # (no backend identity: index-N)
    p = Project(str(tmp_path / "prj"))
    ext = _job(p, "Extract", "ext")
    placed = scheduler.claim_job(p, ext, [0])
    assert placed is not None and placed.hold.uuids == ["index-0"]
    p.update_params(ext, run_gpus=[0])
    p.set_status(p.job(ext.id), "running", {})
    env()
    c2 = p.new_job("Class2D", {"stream": True}, [ext.id], "stream")
    p.set_status(c2, "queued", {})
    assert scheduler.claim_job(p, p.job(c2.id), [0, 1, 2]) is None
    assert "extraction's GPU" in (p.summary_of(p.job(c2.id)).get("gpu_wait") or "")
    placed.hold.release()


def test_live_room_reads_the_queues_numbering(env, monkeypatch):
    """livesession._room's g is a queue number: with an explicit numeric CELERIS_QUEUE_GPUS (physical numbers) and a UUID
    mask, no nvidia-smi, it reads the ledger in the queue's table (index-N), not the mask's places."""
    from celeris import livesession
    env(gpus=[])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UU[1])
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "vendor": "NVIDIA (CUDA)", "gpus": [
        dict(index=0, uuid=UU[1].removeprefix("GPU-"), name="Fake 1")]})
    seen = []
    real = gpulock.claim_table
    monkeypatch.setattr(gpulock, "claim_table", lambda *a, **k: seen.append(k.get("positional_ok")) or real(*a, **k))
    led = gpulock.ledger()
    h, _ = claim(led, "busy", gpus=(1,), table=[], ticket=False)        # (the queue's 1: index-1)
    assert h is not None and h.uuids == ["index-1"]
    assert livesession._room(1, 1) is False and seen[-1] is False        # (CELERIS_QUEUE_GPUS 0,1,2: physical)
    h.release()
    assert livesession._room(1, 1) is True


def test_dashboard_share_reaches_worker_without_ledger(tmp_path, env, fake_job, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import selfupdate, webapp

    monkeypatch.setattr(gpulock, "fcntl", None)
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")     # the job's own process too: no ledger, as on Windows (with a real
    monkeypatch.setattr(selfupdate, "take_restart_state", lambda: {"jobs_per_gpu": 2})   # GPU it took a hold of share 1)
    p = Project(str(tmp_path / "project"))
    job = _job(p, gpus="0")
    client = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    try:
        assert _wait(lambda: p.job(job.id).status == "finished")
        with open(os.path.join(job.path, "job_env.json"), encoding="utf-8") as f:
            assert json.load(f)["CELERIS_GPU_SHARE"] == "2"
    finally:
        client.close()


def test_an_interrupt_in_the_gate_wait_gives_back_the_thread_lock_and_descriptor(env, monkeypatch):
    """Ctrl-C while waiting for the ledger's gate left the ledger's thread lock held and the gate file open: every
    other thread of the process then waited at the gate for ever."""
    import threading
    led = gpulock.ledger()
    with led._gate():
        pass
    held0 = set(gpulock._held_fds)

    def interrupted(fd, how):
        raise KeyboardInterrupt
    monkeypatch.setattr(gpulock, "_flock", interrupted)
    with pytest.raises(KeyboardInterrupt):
        with led._gate():
            pass
    monkeypatch.undo()
    assert set(gpulock._held_fds) == held0
    got = []
    t = threading.Thread(target=lambda: got.append(led._lock.acquire(timeout=5)) or (got[0] and led._lock.release()))
    t.start()
    t.join()
    assert got == [True]


def test_an_inline_job_is_counted_where_its_slot_is_not_on_every_gpu(tmp_path, env, monkeypatch):
    """A running job without run_gpus (an inline job: the API's inline=True, a script) counted on every GPU of its
    project's catalog although it holds its own slot on one: the project's queued job was refused the free GPUs, and
    its waiting ticket made every other project keep them free for it - idle cards for the whole inline run."""
    monkeypatch.setattr(gpu, "count", lambda: 3)
    monkeypatch.setattr(gpu, "uuid", lambda i: UU[i])
    monkeypatch.setattr(gpu, "_current", lambda: 0)
    a, b = Project(str(tmp_path / "A")), Project(str(tmp_path / "B"))
    inline = _job(a, status="running")
    hold = gpulock.process_hold(uuids=[UU[0]], info=dict(job=inline.name, job_id=inline.id, root=a.root, project="A"))
    try:
        assert hold.uuids == [UU[0]] and not a.job(inline.id).params.get("run_gpus")
        assert gpulock.ledger().jobs_with_slots(a.root) == {inline.id}
        qa = _job(a)
        pa = scheduler.claim_job(a, qa, [0, 1, 2])
        assert pa is not None and pa.gpus and 0 not in pa.gpus, a.summary_of(a.job(qa.id))
        qb = _job(b)
        pb = scheduler.claim_job(b, qb, [0, 1, 2])
        assert pb is not None and not set(pb.gpus) & ({0} | set(pa.gpus))
        pa.hold.release()
        pb.hold.release()
    finally:
        hold.release()
