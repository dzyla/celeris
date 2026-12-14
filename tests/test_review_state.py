# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression tests of the bookkeeping layer (project.json, catalog, tables): real processes."""
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env():
    return dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""), CELERIS_DEVICE="cpu",
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")     # (many processes at once)


def _wait(ps, timeout: float = 240.0):
    """Every process ended with 0 within timeout; one that hangs is ended with SIGABRT, so its traceback
    (-X faulthandler) is in the failure."""
    import signal
    import threading
    import time
    out = {}

    def read(p):
        out[p.pid] = p.stderr.read().decode()

    ts = [threading.Thread(target=read, args=(p,), daemon=True) for p in ps]
    for t in ts:
        t.start()
    end = time.time() + timeout
    for p in ps:
        try:
            p.wait(max(1.0, end - time.time()))
        except subprocess.TimeoutExpired:
            p.send_signal(signal.SIGABRT)
            p.wait()
    for t in ts:
        t.join(10)
    errs = [(p.returncode, out.get(p.pid, "")[-3000:]) for p in ps]
    assert all(rc == 0 for rc, _ in errs), errs


def _start(code: str, *args):
    return subprocess.Popen([sys.executable, "-X", "faulthandler", "-c", code, *map(str, args)], env=_env(),
                            stderr=subprocess.PIPE)


def _run(code: str, *args, n: int = 1):
    """n python processes running code at once (argv: args + the process number); all must end with 0."""
    _wait([_start(code, *args, i) for i in range(n)])


def _project_json(root, **more):
    d = dict(name="p", created=1.0, real_root=str(root), particle_format="int8-zstd", **more)
    with open(os.path.join(root, "project.json"), "w", encoding="utf-8") as f:
        json.dump(d, f)
    return d


WRITERS = """
import sys
root, i = sys.argv[1], int(sys.argv[2])
from celeris import jobpresets as jp, lanes, projectfile, sample, scratch
for k in range(25):
    kind = (i + k) % 4
    if kind == 0:
        jp._change_project(root, lambda d: d.__setitem__("presets", (d.get("presets") or []) + [dict(n=f"{i}_{k}")]))
    elif kind == 1:
        lanes._change_project_json(root, lambda d: d.__setitem__("lanes", (d.get("lanes") or []) + [dict(n=f"{i}_{k}")]))
    elif kind == 2:
        scratch._write_project_json(root, lambda d: d.setdefault("marks", []).append(f"{i}_{k}"))
    else:
        projectfile.change(root, lambda d: d.setdefault("marks", []).append(f"{i}_{k}"))
"""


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


def test_project_json_keeps_every_writers_change(tmp_path):
    """Six processes, each 25 changes through the modules' writers: every change is in the file, and the keys nobody
    changed (name, real_root, particle_format) are as they were. Before: read - change - write with no lock, two of the
    writers under one temporary name; changes were lost."""
    base = _project_json(tmp_path)
    _run(WRITERS, tmp_path, n=6)
    with open(tmp_path / "project.json", encoding="utf-8") as f:
        d = json.load(f)
    for k, v in base.items():
        assert d[k] == v
    got = sorted([r["n"] for r in d["presets"]] + [r["n"] for r in d["lanes"]] + d["marks"])
    assert got == sorted(f"{i}_{k}" for i in range(6) for k in range(25))


def test_a_project_json_that_cannot_be_read_is_not_replaced(tmp_path, monkeypatch):
    """A project.json read cut short (a network mount's cached size after another machine replaced it) was taken as an
    empty file by every writer and written back with that writer's key alone: the project's name, storage record
    (real_root), particle format, sample, presets and lanes gone. Now the change is refused and the file stays."""
    from celeris import projectfile, sample, scratch
    monkeypatch.setattr(projectfile, "RETRY_S", 0.01)
    _project_json(tmp_path, sample=dict(name="s"))
    p = tmp_path / "project.json"
    whole = p.read_text(encoding="utf-8")
    p.write_text(whole[:len(whole) // 2], encoding="utf-8")
    with pytest.raises(projectfile.Unreadable):
        sample.save(str(tmp_path), dict(name="other"))
    with pytest.raises(projectfile.Unreadable):
        scratch._write_project_json(str(tmp_path), lambda d: d.update(review_gate=False))
    assert p.read_text(encoding="utf-8") == whole[:len(whole) // 2]
    p.write_text(whole, encoding="utf-8")                               # (readable again: the change goes in beside the other keys)
    scratch._write_project_json(str(tmp_path), lambda d: d.pop("sample", None))
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["name"] == "p" and d["particle_format"] == "int8-zstd" and "sample" not in d


# ------------------------------------------------------------------------------------------------ the catalog
def _project(root):
    from celeris.project import Project
    return Project(str(root))


MAKE = """
import sys
from celeris.project import Project
p = Project(sys.argv[1], sync_maps=False)
i = int(sys.argv[2])
for k in range(8):
    j = p.new_job("Select", dict(who=i, k=k), label=f"w{i}_{k}")
    p.set_status(j, "queued")
"""


def test_jobs_made_by_several_processes_get_their_own_numbers(tmp_path):
    """Six processes making eight jobs each: 48 rows, numbers 1..48, one folder and one job.json each naming its own
    row, the audit chain whole (job.made in the row's transaction)."""
    from celeris import audit
    p = _project(tmp_path)
    _run(MAKE, tmp_path, n=6)
    rows = p.jobs()
    assert sorted(rows["id"]) == list(range(1, 49))
    assert set(rows["status"]) == {"queued"}
    seen = set()
    for r in rows.itertuples():
        with open(os.path.join(tmp_path, "jobs", r.name, "job.json"), encoding="utf-8") as f:
            d = json.load(f)
        assert d["id"] == r.id and d["name"] == r.name
        seen.add((d["params"]["who"], d["params"]["k"]))
    assert len(seen) == 48
    v = audit.verify(p, anchors=False)
    assert v["ok"], v
    made = audit.entries(p, action="job.made", limit=1000)
    assert sorted(e["job_id"] for e in made) == list(range(1, 49))


CLAIM = """
import sys, time
from celeris.project import Project
from celeris import scheduler
p = Project(sys.argv[1], sync_maps=False)
i = int(sys.argv[2])
won = []
for jid in range(1, 21):
    j = p.job(jid)
    if i % 2 == 0:
        if scheduler._claim(p, j):
            won.append(jid)
    else:
        try:
            p.set_status(j, "cancelled", dict(error="cancelled"), _when=("queued", "waiting"))
            won.append(-jid)
        except ValueError:
            pass
open(sys.argv[1] + f"/won{i}.txt", "w").write(" ".join(map(str, won)))
"""


def test_a_queued_job_is_claimed_or_cancelled_once(tmp_path):
    """Twenty queued jobs; three processes claim them as a queue does (queued -> running in one statement) while three
    cancel them (set_status _when): each job ends with exactly one winner and the status that winner wrote."""
    p = _project(tmp_path)
    for k in range(20):
        p.set_status(p.new_job("Select", {}, label=f"q{k}"), "queued")
    _run(CLAIM, tmp_path, n=6)
    won = {}
    for i in range(6):
        for x in open(tmp_path / f"won{i}.txt", encoding="utf-8").read().split():
            won.setdefault(abs(int(x)), []).append("running" if int(x) > 0 else "cancelled")
    assert sorted(won) == list(range(1, 21))
    for jid, w in won.items():
        assert len(w) == 1, (jid, w)
        assert p.job(jid).status == w[0]


REAP = """
import sys
from celeris.project import Project
p = Project(sys.argv[1], sync_maps=False)
out = p.reap_stale()
open(sys.argv[1] + f"/reaped{sys.argv[2]}.txt", "w").write(" ".join(out))
"""


def test_a_dead_run_is_reaped_once_by_several_reapers(tmp_path):
    """Jobs marked running whose process is gone, six reapers at once (two dashboards, a script's wait, a Live tick):
    each job is marked failed once (one audit entry, named by one reaper), with the error in its summary."""
    import socket
    from celeris import audit
    p = _project(tmp_path)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    ids = []
    for k in range(6):
        j = p.new_job("Select", {}, label=f"r{k}")
        p.set_status(j, "running")
        p.set_params(j, run_pid=dead.pid, run_host=socket.gethostname(), run_proc=None)
        ids.append(j.id)
    _run(REAP, tmp_path, n=6)
    named = [x for i in range(6) for x in open(tmp_path / f"reaped{i}.txt", encoding="utf-8").read().split()]
    assert sorted(named) == sorted(p.job(i).name for i in ids)
    for i in ids:
        assert p.job(i).status == "failed"
        assert "ended without finishing" in p.summary_of(i)["error"]
        assert len(audit.entries(p, job=i, action="job.failed", limit=10)) == 1


PARAMS = """
import sys
from celeris.project import Project
p = Project(sys.argv[1], sync_maps=False)
i = int(sys.argv[2])
j = p.job(1)                                   # (read once: a run's own, ever older, copy)
for k in range(40):
    if i == 0:
        p.update_params(j, **{f"own{k}": k})   # the job's process: its whole parameters
    elif i == 1:
        p.set_params(p.job(1), live_round=k, threshold=k / 100, threshold_rev=k + 1)    # a session / the dashboard
    else:
        p.add_inputs(p.job(1), 2 + (k % 3) + 3 * (i - 2))
"""


def test_keys_set_from_outside_survive_the_runs_own_parameter_writes(tmp_path):
    """A run writing its whole parameters from the copy it started with (update_params), a session and the dashboard
    setting SESSION / OWNED keys (set_params) and two processes adding inputs, all at once: the outside keys end at
    their last values, every key of the run is there, every input added is kept."""
    p = _project(tmp_path)
    j = p.new_job("Pick", {}, label="a")
    for k in range(6):
        p.new_job("Select", {}, label=f"in{k}")
    p.set_params(j, threshold=0.5, threshold_rev=0)
    _run(PARAMS, tmp_path, n=4)
    j = p.job(1)
    assert j.params["live_round"] == 39 and j.params["threshold_rev"] == 40 and j.params["threshold"] == 0.39
    assert all(j.params[f"own{k}"] == k for k in range(40))
    assert sorted(j.inputs) == [2, 3, 4, 5, 6, 7]


# ------------------------------------------------------------------------------------------------ sharded tables
APPEND = """
import sys, numpy as np
from celeris.tables import ShardedTable
t = ShardedTable(sys.argv[1], shard_size=20)
for m in range(1, int(sys.argv[2]) + 1):
    n = 5 + m % 7
    t.append(m, dict(a=np.full(n, m, np.int64), b=np.arange(n, dtype=np.float32)))
t.close()
"""

READ = """
import sys, time, numpy as np
from celeris.tables import ShardedTable
t = ShardedTable(sys.argv[1], shard_size=20)
last, n_reads = 0, 0
end = time.time() + 60
while time.time() < end:
    z = t.read()
    n_reads += 1
    mv = z["movie"].astype(np.int64)
    if len(mv):
        assert (z["a"] == mv).all(), "a row under another micrograph's id"
        ids, counts = np.unique(mv, return_counts=True)
        assert (counts == 5 + ids % 7).all(), "a micrograph with rows missing or twice"
        assert len(ids) >= last, "micrographs went away"
        last = len(ids)
    if last == int(sys.argv[2]) and not t._staged():
        break
assert last == int(sys.argv[2]), last
"""


def test_readers_of_a_table_being_written_see_whole_micrographs(tmp_path):
    """One process appending 150 micrographs (a shard merge every 20) while three read the table in a loop: every read
    holds whole micrographs under their own ids, none twice, none lost by a merge, and ends with all 150."""
    tab = str(tmp_path / "particles")
    readers = [_start(READ, tab, "150") for _ in range(3)]
    _run(APPEND, tab, 150)
    _wait(readers)


def test_a_table_writer_killed_at_any_point_leaves_a_table_that_reads(tmp_path):
    """The appending process killed (SIGKILL) at eight different moments, then run again from the start each time (a
    resume makes the micrographs again): after every kill the table reads, with whole micrographs only, and the last
    run leaves all of them once."""
    import time

    import numpy as np
    from celeris.tables import ShardedTable
    tab = str(tmp_path / "particles")
    for k in range(8):
        w = subprocess.Popen([sys.executable, "-c", APPEND, tab, "400"], env=_env())
        t0 = time.time()
        while time.time() - t0 < 30 and not os.path.exists(os.path.join(tab, "index.json")):
            time.sleep(0.01)
        time.sleep(0.03 * (k + 1))
        _kill(w)
        z = ShardedTable(tab, shard_size=20).read()
        mv = z["movie"].astype(np.int64)
        assert (z["a"] == mv).all()
        ids, counts = np.unique(mv, return_counts=True)
        assert (counts == 5 + ids % 7).all(), k
    _run(APPEND, tab, 400)
    z = ShardedTable(tab, shard_size=20).read()
    ids, counts = np.unique(z["movie"].astype(np.int64), return_counts=True)
    assert list(ids) == list(range(1, 401)) and (counts == 5 + ids % 7).all()
    assert not [f for f in os.listdir(tab) if ".tmp" in f and time.time() - os.path.getmtime(os.path.join(tab, f)) > 3600]


# ------------------------------------------------------------------------------------------------ the user's project list
ADD = """
import sys, time
from celeris import userprojects as up
i = int(sys.argv[2])
while time.time() < float(sys.argv[1]):
    pass
for k in range(15):
    up.add(f"/nowhere/p{i}_{k}")
"""


def test_writers_behind_a_dead_writers_lock_all_keep_their_projects(tmp_path, monkeypatch):
    """A lock file left by a writer that died, then eight processes adding projects at the same moment, five times:
    every entry is in the list. The stale lock's take-over (look, then remove) let a second writer remove the lock
    the first had just made: 112 of 120 entries in one run of six before."""
    import time
    fn = str(tmp_path / "projects.json")
    monkeypatch.setenv("CELERIS_PROJECTS", fn)
    for trial in range(5):
        for f in os.listdir(tmp_path):
            os.remove(tmp_path / f)
        with open(fn + ".lock", "w", encoding="utf-8"):
            pass
        os.utime(fn + ".lock", (time.time() - 3600,) * 2)
        _run(ADD, time.time() + 1.0, n=8)
        with open(fn, encoding="utf-8") as f:
            roots = [x["root"] for x in json.load(f)["projects"]]
        assert sorted(roots) == sorted(os.path.abspath(f"/nowhere/p{i}_{k}") for i in range(8) for k in range(15)), trial


def test_a_label_names_the_job_that_is_there_not_one_in_the_trash(tmp_path):
    """Two jobs with one label, the later one deleted: the label named the deleted job (ORDER BY id DESC over every
    status), so a script or an MCP call naming its input by label got a job whose folder lies in the Trash. A deleted
    job is still found by its own name and number."""
    p = _project(tmp_path)
    a = p.new_job("Select", {}, label="foo")
    p.set_status(a, "finished", {})
    b = p.new_job("Select", {}, label="foo")
    p.set_status(b, "failed", {})
    assert p.job("foo").id == b.id                      # (the newest of the two while both are there)
    p.delete_job(b)
    assert p.job("foo").id == a.id
    assert p.job(b.name).status == "deleted" and p.job(b.id).status == "deleted"
    p.delete_job(a)
    assert p.job("foo").id == b.id                      # (both deleted: the newest, as before)


FINISH = """
import sys
from celeris.project import Project
p = Project(sys.argv[1], sync_maps=False)
for r in p.jobs().itertuples():
    if r.status == "queued":
        j = p.job(int(r.id))
        p.set_status(j, "running")
        p.set_status(j, "finished", dict(n=j.id, seconds=1.0))
"""


def test_a_process_killed_while_it_ends_jobs_leaves_states_the_reaper_settles(tmp_path):
    """A process taking queued jobs to running and finished, killed (SIGKILL) at six moments: every finished job has
    its summary, the audit chain is whole, every job left running is reaped as failed, and none is in another state."""
    import time
    from celeris import audit
    p = _project(tmp_path)
    for k in range(60):
        p.set_status(p.new_job("Select", {}, label=f"k{k}"), "queued")
    for k in range(6):
        w = subprocess.Popen([sys.executable, "-c", FINISH, str(tmp_path)], env=_env())
        t0 = time.time()
        n0 = int((p.jobs()["status"] == "queued").sum())
        while time.time() - t0 < 60 and int((p.jobs()["status"] == "queued").sum()) > n0 - 2 - k:
            time.sleep(0.005)
        _kill(w)
        p.reap_stale()
        rows = p.jobs()
        assert set(rows["status"]) <= {"queued", "finished", "failed"}, set(rows["status"])
        for r in rows.itertuples():
            if r.status == "finished":
                assert p.summary_of(int(r.id)).get("n") == r.id, r.name
            if r.status == "failed":
                assert "ended without finishing" in p.summary_of(int(r.id))["error"]
        v = audit.verify(p, anchors=False)
        assert v["ok"], v
    assert (p.jobs()["status"] == "failed").sum() >= 1


FINAL = """
import sys
from celeris.project import Project
p = Project(sys.argv[1], sync_maps=False)
i = int(sys.argv[2])
for k in range(5):
    p.mark_final(1 + i * 5 + k, note=f"n{i}")
"""


def test_final_marks_made_at_once_are_all_kept(tmp_path):
    """Six processes each marking five jobs final (two tabs, a script): all thirty marks are in final.json. The read -
    change - write had no lock: marks made at the same moment were lost."""
    p = _project(tmp_path)
    for k in range(30):
        p.set_status(p.new_job("Select", {}, label=f"f{k}"), "finished", {})
    _run(FINAL, tmp_path, n=6)
    assert sorted(p.final_marks()) == list(range(1, 31))


DECIDE = """
import sys
from celeris.project import Project
from celeris import curate
p = Project(sys.argv[1], sync_maps=False)
i = int(sys.argv[2])
for k in range(20):
    curate.set_decision(p, 1, i * 20 + k, k % 2 == 0)
"""


def test_curation_verdicts_given_at_once_are_all_kept(tmp_path):
    """Six processes giving twenty verdicts each on one waiting Curate job (the review page sends one request per key
    press; they are answered on several threads): all 120 are in decisions.json. Read - change - write without a lock,
    under one temporary name: verdicts were lost."""
    from celeris import curate
    p = _project(tmp_path)
    j = p.new_job("Curate", dict(mode="review"), label="c")
    p.set_status(j, "waiting")
    _run(DECIDE, tmp_path, n=6)
    d = curate.decisions(p.job(1))
    assert sorted(d) == list(range(120))
    assert all(d[m] == ((m % 20) % 2 == 0) for m in d)
