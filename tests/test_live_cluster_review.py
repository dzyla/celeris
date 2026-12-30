# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live sessions, cluster lanes and multi-GPU workers: regression tests, each reproducing a defect on the CPU in
seconds (livesession.py, cluster.py, lanes.py, multigpu.py, monitor.py).

    pytest -q tests/test_live_cluster_review.py
"""
import json
import os

from celeris import livesession as L

HANG_S = 300.0     # a hang guard: the waits below return as soon as the thread / process gets there

from test_live_control import _session


def test_a_movie_seen_while_import_waits_is_taken_in_later(tmp_path):
    """The duplicate check wrote each new movie's content key into the Import job's key file before the import stage
    decided to take it in: a movie that became stable while auto was off (or whose import failed) was then "a copy of
    itself" at the next tick and left out for good. Now a key is kept only for a movie in the catalog."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", auto=False, options=dict(stable_s=0.0))
    (folder / "m9.tif").write_bytes(os.urandom(4096))
    L.tick(p)                                                    # (seen once: its size)
    L.tick(p)                                                    # stable, but the stage waits (auto off)
    assert "m9.tif" not in [os.path.basename(x) for x in p.movies()["path"]]
    L.set_stage(p, "import", once=True)                          # Run once
    did = L.tick(p)
    names = [os.path.basename(x) for x in p.movies()["path"]]
    assert "m9.tif" in names, (names, did)
    assert not any("m9.tif (= m9)" in e for e in did), did
    assert not any("m9.tif" in x for x in L.status(p)["movies"].get("duplicates") or [])


def test_a_copy_is_still_left_out_after_its_original_was_taken_in(tmp_path):
    """The fix keeps the duplicate check: the original taken in at one tick, its copy arriving at the next is left out
    (the key of a movie taken in is kept at once, not KEYS_PER_TICK ticks later)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(stable_s=0.0))
    data = os.urandom(4096)
    (folder / "m9.tif").write_bytes(data)
    L.tick(p)
    L.tick(p)
    assert "m9.tif" in [os.path.basename(x) for x in p.movies()["path"]]
    with open(os.path.join(p.job(imp.id).path, L.CONTENT_FILE), encoding="utf-8") as f:
        assert "m9" in json.load(f).values()                    # kept as it was taken in, not ticks later
    (folder / "m9_again.tif").write_bytes(data)
    L.tick(p)
    did = L.tick(p)
    names = [os.path.basename(x) for x in p.movies()["path"]]
    assert "m9_again.tif" not in names, (names, did)
    assert any("m9_again.tif (= m9)" in e for e in did), did


def _two_fake_devices(monkeypatch):
    from celeris import gpu
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "2")
    return gpu.job_devices("all")


def test_a_worker_failure_stops_the_others_while_the_caller_writes(monkeypatch):
    """A failed worker only queued its error; halt was set by the calling thread when it read it. While the caller sat
    in done() of an earlier result, the other worker went on taking units (files written after the failure). The
    failing worker now sets halt itself: the others end their current unit and take no new one."""
    import threading
    import time
    import pytest
    from celeris import multigpu
    devs = _two_fake_devices(monkeypatch)
    lock, started, failed_at = threading.Lock(), [], []
    first_done = threading.Event()

    def work(dev, x):
        with lock:
            started.append((time.monotonic(), x))
        if x == 1:
            first_done.wait(HANG_S)
            with lock:
                failed_at.append(time.monotonic())
            raise RuntimeError("boom on 1")
        time.sleep(0.02)
        return x

    def done(x, r):
        first_done.set()
        time.sleep(0.6)                          # the caller busy writing item 0's result

    with pytest.raises(RuntimeError, match="boom on 1"):
        multigpu.map_devices(devs, list(range(200)), work, done)
    after = [x for t, x in started if t > failed_at[0]]
    assert len(after) <= 1, after                # (the other worker's unit under way at the failure)


def test_results_waiting_for_the_caller_are_bounded(monkeypatch):
    """Workers put results in an unbounded queue and went on: with a caller slower than the workers (TomoReconstruct:
    a volume per result until its figure is drawn) the waiting results grew with the number of units. Now at most
    two per worker are running or waiting for the caller; every item is still done once."""
    import threading
    import time
    from celeris import multigpu
    devs = _two_fake_devices(monkeypatch)
    lock = threading.Lock()
    state = dict(waiting=0, most=0)
    seen = []

    def work(dev, x):
        with lock:
            state["waiting"] += 1
            state["most"] = max(state["most"], state["waiting"])
        return x

    def done(x, r):
        time.sleep(0.02)                         # the caller slower than the work
        with lock:
            state["waiting"] -= 1
        seen.append(x)
    assert multigpu.map_devices(devs, list(range(60)), work, done) == 60
    assert sorted(seen) == list(range(60))
    assert state["most"] <= 2 * len(devs), state


def test_no_unit_starts_after_stop_while_a_worker_waited_for_room(monkeypatch):
    """A worker waiting for a result slot checked stop only before it waited: the caller set stop in done() and gave
    the slot back, and the waiting worker took another unit (two extra units ran after stop). It looks at stop and
    halt again once it has the slot."""
    import threading
    import time
    from celeris import multigpu
    devs = _two_fake_devices(monkeypatch)
    stop = threading.Event()
    lock = threading.Lock()
    after = []

    def work(dev, x):
        with lock:
            if stop.is_set():
                after.append(x)
        return x

    def done(x, r):
        time.sleep(0.05)                         # (the workers fill the slots and wait for room meanwhile)
        stop.set()
    multigpu.map_devices(devs, list(range(40)), work, done, stop=stop)
    assert after == [], after

def test_the_monitor_keeps_an_allocation_whose_head_finished_first(tmp_path):
    """Early ingest finishes the first job of a chain while its successor still runs there: cluster_jobs() took only
    running rows and left out every non-head member, so the allocation vanished from Compute & storage. It is now
    listed under its head (folder, name) with the running member's cluster state."""
    from celeris import monitor
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    head = p.new_job("MaskCreate", {}, [], "a")
    nxt = p.new_job("MaskCreate", {}, [head], "b")
    run = dict(run_device="cluster", cluster_head=head.id, cluster_chain=[head.id, nxt.id], cluster_lane="fake",
               cluster_id="77", cluster_state="running", cluster_where="n1")
    p.update_params(p.job(head.id), **run)
    p.update_params(p.job(nxt.id), **run)
    p.set_status(p.job(nxt.id), "running", {})
    p.set_status(p.job(head.id), "running", {})
    (row,) = [j for ln in monitor.cluster_jobs(p) for j in ln["jobs"]]
    assert row["job"] == head.name and row["cluster_id"] == "77"
    p.set_status(p.job(head.id), "finished", {})                 # ingested early: done, the chain runs on
    rows = [j for ln in monitor.cluster_jobs(p) for j in ln["jobs"]]
    assert [(r["job"], r["cluster_id"], r["state"]) for r in rows] == [(head.name, "77", "running")], rows


def test_the_node_sampler_counts_a_child_that_ended_between_samples(tmp_path):
    """NodeSampler differenced the summed lifetime CPU of the processes present at each sample: a busy child that
    ended (and was reaped) between two samples took its CPU time out of the sum, which then fell and read 0 cores. A
    reaped child's time is in its parent's cutime / cstime, now counted."""
    import subprocess
    import sys
    import time
    import pytest
    from celeris import monitor
    if not os.path.exists("/proc"):
        pytest.skip("/proc")
    s = monitor.NodeSampler(str(tmp_path / "resources.json"), interval=60)
    child = subprocess.Popen([sys.executable, "-c", "import time\nt = time.process_time()\n"
                              "while time.process_time() - t < 1.2: pass"])

    def cpu_s(pid):                                  # (the child's own CPU time so far: /proc/<pid>/stat utime + stime)
        f = open(f"/proc/{pid}/stat", encoding="utf-8").read().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    time.sleep(0.6)
    c0, t0 = cpu_s(child.pid), time.monotonic()
    s.sample()                                       # the child counted with ~0.5 s
    child.wait()                                     # it used ~0.7 s more, ended and was reaped
    last = s.sample()
    # (~1 core on a quiet machine: the child spun ~0.7 s of ~0.7 s; on a loaded runner it got a share of a core - 0.06
    # read against a fixed 0.5 - so the bound is half of the cores it really had between the samples; a reaped child
    # dropped from the sum read 0)
    had = (1.2 - c0) / (time.monotonic() - t0)
    assert last["job_cores"] > 0.5 * had, (last, had)


def test_a_split_submission_gives_back_the_jobs_it_does_not_send(tmp_path, monkeypatch):
    """With movie_parts and a Class2D queued on the same lane after the Extract, _claim_rest marked the Class2D running,
    then the split kept the movie jobs only: the Class2D stayed "running" with no cluster job, never picked up by the
    queue. A job claimed but not sent is queued again."""
    from celeris import cluster, lanes, scheduler
    from test_cluster import _lane, _micrographs, env  # noqa: F401 (env: the fake schedulers, autouse there)
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    ids = iter(range(500, 600))
    monkeypatch.setattr(lanes, "submit", lambda lane, script: str(next(ids)))     # (nothing runs anywhere)
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane(movie_parts=2, chain=8))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                       region_filter=False), lane="fake")
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=90),
                             lane="fake")
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=2), lane="fake")
    cluster.submit(p, pk, log=lambda *a: None)
    assert len(p.job(pk.id).params.get("cluster_ids") or []) == 2          # (split in two parts)
    c2 = p.job(c2.id)
    assert c2.status == "queued", (c2.status, c2.params.get("cluster_state"))


def test_a_late_reply_in_the_lanes_shell_is_never_the_next_commands(tmp_path):
    """A command that timed out in the lane's open shell left the shell cached until run_cmd dropped it, after its
    lock was released: a second caller entering then read the first command's late reply (its "Submitted batch job 7")
    as its own - the markers were the shell's, not the command's. A shell whose command timed out is now unusable at
    once, and every command reads only what follows its own start marker."""
    import threading
    from celeris import lanes
    sh_cmd = "bash --norc --noprofile -s"
    sh = lanes.Shell.get(sh_cmd)
    try:
        code, out, err = sh.run("sleep 1; echo Submitted batch job 7", 0.3)
        assert code == 124
        code, out, err = sh.run("echo Submitted batch job 9", 5)          # (the same instance, before the drop)
        assert "job 7" not in out and code != 0, (code, out)
        lanes.Shell.drop(sh_cmd, sh)
        assert lanes.run_cmd("echo Submitted batch job 9", shell=sh_cmd) == (0, "Submitted batch job 9\n", "")
        fresh = lanes.Shell.get(sh_cmd)
        assert fresh is not sh
        res = []
        t = threading.Thread(target=lambda: res.append(fresh.run("sleep 0.5; echo late", 0.1)))
        t.start()
        t.join()
        lanes.Shell.drop(sh_cmd, sh)                                         # (an old instance: the new one stays)
        assert lanes.Shell._open.get(sh_cmd) is fresh
    finally:
        lanes.Shell.drop(sh_cmd)


def test_one_process_follows_the_cluster_jobs_at_a_time(tmp_path, monkeypatch):
    """_lease read the follower record and wrote its own with no atomic claim, and the poll ran outside it: a poll of
    another process lasting longer than LEASE_S (its record not renewed meanwhile) let this process take the lease and
    follow the same jobs beside it - both could resubmit a stuck part or finish a job. The lease's read, check and the
    whole poll now run under a flock (.cluster_follower.lock) another process cannot take meanwhile."""
    import json
    import subprocess
    import sys
    import time
    from celeris import cluster
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    inside = tmp_path / "inside"
    other = subprocess.Popen([sys.executable, "-c", f"""
import os, time
from celeris import cluster
from celeris.project import Project
p = Project({p.root!r})
cluster._groups = lambda project: {{1: ["x"]}}
cluster._detached = lambda project: {{}}
def slow(*a):
    open({str(inside)!r}, "w").close()
    t = time.time()                                  # (held until the test has polled: a fixed 4 s was a bet)
    while not os.path.exists({str(inside) + ".release"!r}) and time.time() - t < {HANG_S}:
        time.sleep(0.05)
    return {{}}
cluster._poll = slow
cluster.poll(p, force=True, log=lambda *a: None)
"""], cwd=os.getcwd())
    try:
        t0 = time.time()
        while not inside.exists() and time.time() - t0 < HANG_S:
            time.sleep(0.05)
        assert inside.exists(), "the other process's poll did not start"
        f = os.path.join(p.root, ".cluster_follower.json")
        rec = json.load(open(f, encoding="utf-8"))
        cluster._write_json(f, dict(rec, t=time.time() - cluster.LEASE_S - 1))   # its poll outlived the lease
        ran = []
        monkeypatch.setattr(cluster, "_groups", lambda project: {1: ["x"]})
        monkeypatch.setattr(cluster, "_detached", lambda project: {})
        monkeypatch.setattr(cluster, "_poll", lambda *a: ran.append(1) or {"x": "running"})
        assert cluster.poll(p, force=True, log=lambda *a: None) == {} and not ran     # (it still polls)
    finally:
        open(str(inside) + ".release", "w").close()
        other.wait(HANG_S)
    assert cluster.poll(p, force=True, log=lambda *a: None) == {"x": "running"} and ran == [1]
