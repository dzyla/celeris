# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Jobs on a cluster lane (lanes.py): submitted to the cluster's scheduler instead of started on this machine, run on a
node by `python -m celeris.cluster run`, followed by polling the cluster. docs/clusters.md is the user's guide.

The catalog (project.db, SQLite) is written only on this machine - the one running the dashboard / queue / script:
SQLite's WAL journal (which the project uses) keeps its index in shared memory and does not work across machines, and
file locking on network filesystems (NFS, Lustre without -o flock, BeeGFS, SMB) ranges from reliable to silently
local-only; a second host writing the file through such locks can corrupt it. So a node never opens project.db:

  submit   the job (and the rest of its movie chain) is marked running here, with run_device "cluster"; a consistent
           copy of the catalog (sqlite3 backup) goes into the job folder as cluster/catalog.db; the lane's template
           becomes jNNN_submit.sh; the cluster's job id is recorded (cluster_id, cluster_lane, cluster_state)
  node     copies catalog.db to its own disk ($TMPDIR) and runs the job on that copy (CELERIS_CATALOG: the same
           scheduler.run_job as a local job, so the job's code does not know); everything else goes straight into the
           job folder as usual (maps, figures, summary.json, job.json, the run log, particle tables). Every 20 s, and
           at the end, it publishes a copy of its catalog as cluster/progress.db (written whole, then renamed: plain
           file operations, no locks), and at the end cluster/exit.json; every 30 s its node's resources (GPUs, CPU,
           memory, the job's own use) into cluster/resources.json (monitor.NodeSampler) for the dashboard's monitor
  here     poll() takes in progress.db (the chain's own rows only: their status and parameters, their micrographs /
           picks / particle chunks) in one transaction of this machine's catalog, so a movie chain's micrographs and a
           live session's particle counts appear while it runs; at exit.json, the final state. It asks the cluster
           (rate-limited: poll_s per lane) about its jobs, shows "pending in partition gpu (Priority)" / "running on
           node12", and fails a job the cluster no longer runs that never wrote exit.json (time limit, out of memory,
           node failure, cancelled there) with the cluster's reason and the end of its log

The project and data must be visible on the nodes at the same path, or at the lane's path_map prefix: the movies'
paths and the paths in the jobs' parameters are mapped in the node's copy; the paths in the jobs' result files
(tilt_series.json: tilt movies, .mdoc / star / stack sources) are mapped when the node reads them, through
Project.abs (lanepaths.py: run_node puts the lane's pairs, cluster/path_map.json, in CELERIS_PATH_MAP)."""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import secrets
import shutil
import socket
import sqlite3
import sys
import tempfile
import threading
import time

from . import pathmap
from . import lanes, lanepaths
from .gpu import named as gpu_named
from .project import OWNED_KEYS, SESSION_KEYS, Job, Project, _begin_immediate, _keep_marks

PUBLISH_S = 20.0            # the node publishes its catalog copy this often (when it changed)
GRACE_S = 90.0              # a job the cluster says ended gets this long for its exit.json to appear (NFS caches)
ID_WRITE_TRIES, ID_WRITE_WAIT_S = 3, 2.0    # the cluster id's catalog write after a submission: tries, pause between
SUBMIT_TIMEOUT_S = 600.0    # a submission with no cluster id (cut off, or its answer lost) and no word from its node: failed
FIND_AGAIN_S = 3.0          # a submit whose answer was lost: the cluster is asked for the job by name, once more after this
FIND_SETTLE_S = 60.0        # ... and "no job of that name" is believed (the job failed as not submitted) only this long after
CLOCK_SKEW_S = 600.0        # a node's clock may be this far behind the dashboard's (the cluster: login node, nodes and BeeGFS
                            # mtimes up to ~2 min apart)
KEEP = ("lane", "gpus", "run_device", "run_gpus", "stuck_resubmits", "stuck_last")      # parameters this machine owns (and every cluster_*)
PER_MOVIE_TABLES = ("micrographs", "picks", "chunks")
MIN_PART = 10               # movies a part of a split movie chain gets at least (movie_parts)
SETTLE_S = 6.0              # no submission while a cluster job was queued less than this long ago (_settling)
LOST_WATCH_S = 6 * 3600.0   # a job failed because the cluster no longer listed it is watched this long for a late
                            # exit.json (a network mount that showed it late) or for the cluster listing it again
LEASE_S = 60.0              # one process follows a project's cluster jobs (_lease); another takes over after this long
LIVE_STATES = ("pending", "running")    # cluster_state of a job whose cluster work has not been concluded here
_lock = threading.RLock()
_asked: dict = {}           # (project root, lane) -> time of the last status query
_seen: dict = {}            # progress.db path -> mtime_ns taken in
_states: dict = {}          # (project root, lane) -> {cluster id: state}
_tests: dict = {}


def lane_of(job: Job) -> dict | None:
    """The job's cluster lane ({name, resources...}), None for this machine."""
    v = (job.params or {}).get("lane")
    if job.type in lanes.LOCAL_ONLY:            # a lane kept from before its type was made local (a rerun's copy): here
        return None
    return v if isinstance(v, dict) and v.get("name") not in (None, "", lanes.LOCAL) else None


def on_cluster(job: Job) -> bool:
    return job.status == "running" and (job.params or {}).get("run_device") == "cluster"


def unsettled(job: Job) -> bool:
    """Marked failed here while its cluster job had not been concluded (cluster_state still pending / running: no
    exit.json taken in, not stopped, not given up as lost): the cluster may still run it and write into its folder.
    poll() follows such a job again (_detached); nothing may move or clear its folder meanwhile."""
    p = job.params or {}
    return (job.status == "failed" and p.get("run_device") == "cluster" and bool(p.get("cluster_id"))
            and p.get("cluster_state") in LIVE_STATES)


def cluster_dir(job: Job) -> str:
    return os.path.join(job.path, "cluster")


# ------------------------------------------------------------------------------------------------------ attempts
# Every submission (and every part submitted again by _stuck) gets an attempt id (cluster_attempt; a part's own in
# cluster_part_attempts {k: id}), handed to the node runner in its command's environment (ATTEMPT_ENV) - not in the
# catalog copy, which a run that starts late would read from the next submission - and written by it into
# started.json, exit.json, done.json and its catalog copies (each chain job's cluster_node_attempt). poll / _finish /
# _poll_parts take in only the current attempt's files: a cancelled run's signal handler, or a stuck run that started
# late, writes into the same folder after submit() cleaned it, and its exit.json had concluded the new submission
# (finished it while pending, or failed it with the old run's "was sent SIGINT"). A part submitted again is
# "<id>.<n>": the chain's files (cluster/, written by whichever part ends last) name one of the parts' current ids.
# Each part's current id is also in its folder (partNN/attempt.json, written before the part is submitted): a part
# runner of another id ends at once (a cancelled "stuck" part that starts late), and the finishing part counts and
# merges only the parts whose done.json / catalog copy name their folder's id.
# Files that name no attempt (a node runner of code before attempts: a job submitted before them, or a lane whose
# setup lines run an older installation - code_mismatch) are judged by the folder's started.json (_mine): another
# run's when it names an attempt, or a cluster id of an earlier submission (cluster_prev); otherwise taken as before
# (also with no started.json: a node runner of the current code always names its attempt, so such a file comes from
# code before attempts - or a test writing a node's files).
ATTEMPT_ENV = "CELERIS_CLUSTER_ATTEMPT"


def new_attempt() -> str:
    import uuid
    return uuid.uuid4().hex[:12]


def _expected(hp: dict, part: int | None = None) -> str | None:
    """The attempt id whose files are taken in from the job's cluster/ (part None) or partNN/ folder."""
    if part is not None:
        v = (hp.get("cluster_part_attempts") or {}).get(str(part))
        if v:
            return str(v)
    v = hp.get("cluster_attempt")
    return str(v) if v else None


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _mine(d: str, hp: dict, got, part: int | None = None) -> bool:
    """A file of folder d (cluster/ or partNN/) naming attempt `got` belongs to the job's current submission (the
    rules above)."""
    exp = _expected(hp, part)
    chain_of_parts = part is None and bool(hp.get("cluster_ids"))        # (cluster/ of a split chain: any part's)
    if got:
        if not exp:
            return False
        if chain_of_parts:
            return str(got) == exp or str(got) in {str(v) for v in (hp.get("cluster_part_attempts") or {}).values()}
        return str(got) == exp
    s = None if chain_of_parts else _read_json(os.path.join(d, "started.json"))
    if s is not None:
        if s.get("attempt"):
            return False
        prev = [str(x) for x in hp.get("cluster_prev") or []]
        if s.get("cluster_id") and str(s["cluster_id"]) in prev:
            return False
    return True


def _exit_of(d: str, hp: dict, part: int | None = None) -> dict | None:
    """The folder's exit.json when it is the current attempt's (_mine), else None (none yet, being written, or
    another run's)."""
    ex = _read_json(os.path.join(d, "exit.json"))
    return ex if ex is not None and _mine(d, hp, ex.get("attempt"), part) else None


def _mine_test(d: str, hp: dict, part: int | None = None):
    """ingest's `mine` for the catalog copies of folder d."""
    return lambda token: _mine(d, hp, token, part)


def _started(d: str, hp: dict, part: int | None = None) -> bool:
    """The current attempt's node runner has started in folder d (its started.json; one naming another attempt - a
    superseded run that started late - does not count: the current one may be stuck). One there but not readable
    (being written) counts, as before."""
    path = os.path.join(d, "started.json")
    if not os.path.exists(path):
        return False
    s = _read_json(path) or {}
    exp = _expected(hp, part)
    return not (s.get("attempt") and exp and str(s["attempt"]) != exp)


def _write_part_attempt(d: str, attempt: str | None):
    """partNN/attempt.json: the part's current attempt id, read by its node runner and the finishing part."""
    if attempt:
        _write_json(os.path.join(d, "attempt.json"), dict(attempt=attempt))


def _part_attempt(d: str) -> str | None:
    v = (_read_json(os.path.join(d, "attempt.json")) or {}).get("attempt")
    return str(v) if v else None


class Superseded(BaseException):
    """On a node: this part runner's attempt is no longer its part's (partNN/attempt.json names another: the part was
    submitted again while this one ran - its cancel failed, or it was given up as lost)."""


def _check_current(d: str, attempt: str | None):
    """Superseded raised when part folder d's attempt.json names another attempt than this runner's: read before each
    write into the folder (progress.db, done.json) and before finishing the chain, so a runner that passed its start
    check and goes on after its part was submitted again stops writing over the current attempt's files."""
    if attempt:
        a = _part_attempt(d)
        if a and a != attempt:
            raise Superseded(f"part attempt {attempt} was superseded by {a}: nothing more written")


NODE_LOCK_WAIT_S = 20.0      # a node runner waits this long for the folder's lock before a file of its run goes in


def _check_submission(top: str, job_id: int, attempt: str | None):
    """Superseded raised when the job folder's catalog copy (cluster/catalog.db: written by each submission before
    its script is sent) names another submission than this runner's. None there, or not readable (a Stop removed it;
    being written on a file system without locks): not judged - the files name their attempt and are read by it."""
    if attempt:
        now = _submitted_attempt(os.path.join(top, "catalog.db"), job_id)
        if now and now.split(".")[0] != str(attempt).split(".")[0]:
            raise Superseded(f"attempt {attempt} was superseded by {now}: nothing more written")


def _node_guard(top: str, job_id: int, attempt: str | None, d: str | None = None):
    """The node runner's side of the attempt record. Every file a runner puts into the job's folder (progress.db,
    exit.json, done.json) is written beside it first and moved in inside `with guard():` - under the folder's lock
    (the one a submission replaces catalog.db under), after the check that the folder still belongs to this runner's
    submission (_check_submission; d: a part's folder, its attempt.json as well). A runner of a submission of before
    that ends late (cancelled while pending, started after the job was submitted again) then moves nothing over the
    new submission's files: its exit.json had replaced the new run's, which was never read as ended. The runner's
    catalog writes need no such rule: they go to its own copy on the node's disk, which no one else writes."""
    @contextlib.contextmanager
    def guard():
        with _catalog_lock(top, wait_s=NODE_LOCK_WAIT_S):
            _check_submission(top, job_id, attempt)
            if d is not None:
                _check_current(d, attempt)
            _fence(top)
            yield
    return guard


def cluster_log(job: Job, part: int | None = None) -> str:
    """The cluster's output of the job's script (what jNNN_process.log is for a local job); part: of a split
    movie chain."""
    return os.path.join(job.path, f"j{job.id:03d}_cluster" + ("" if part is None else f"_p{part:02d}") + ".log")


def check_queueable(project: Project, job_type: str, lane, settings: dict | None = None) -> dict | None:
    """The job's lane value (lanes.job_lane), or ValueError for a job that must run on this machine."""
    v = lanes.job_lane(project, lane)
    if v is None:
        return None
    if job_type in lanes.LOCAL_ONLY:
        raise ValueError(f"{job_type} jobs run on this machine (they wait for you or add jobs / movies): not on "
                         f"{v['name']}")
    if why := project_path_problem(project, v):       # (when the lane is chosen: not when the job fails to submit)
        raise ValueError(f"{v['name']}: {why}")
    st = settings or {}
    on = lambda v: v in (True, "true", "True", 1, "1")
    if job_type == "MapScore" and on(st.get("auto_select")) or job_type == "VolumeTools" and st.get("maps"):
        raise ValueError(f"this {job_type} job makes more jobs while it runs ("
                         + ("auto_select" if job_type == "MapScore" else "maps: one child job per map")
                         + f"): that happens on this machine, not on {v['name']}")
    if job_type == "Class2D" and st.get("stream") in (True, "true", "True", 1, "1") and not long_lane(project, v):
        raise ValueError(f"a streaming Class2D runs beside its extraction as one long cluster job fed while it runs: the "
                         f"lane {v['name']} has live_long off (submitted in batches) - run it on this machine or on a "
                         "lane with live_long on")
    return v


def project_path_problem(project: Project, lane) -> str:
    """Why this project's jobs cannot go to a cluster lane ("" when they can): the project folder's path, as the
    lane's nodes see it, holds a character a submit script cannot carry (lanes.path_problem). lane: a lane, a job's
    lane value ({name, ...}) or a name; an unknown lane has no such problem (its own check says so)."""
    try:
        ln = lane if isinstance(lane, dict) and "path_map" in lane else lanes.get(
            project, lane.get("name") if isinstance(lane, dict) else lane)
    except (lanes.LaneError, KeyError, TypeError, AttributeError):
        return ""
    return lanes.path_problem(lanes.to_node(ln, project.root), "project folder")


# ------------------------------------------------------------------------------------------------------ catalog copies
map_paths = lanepaths.map_paths   # (strings in a job's parameters - a gain reference, a mask .mrc, an MTF file:
                                  # settings typed on this machine - and lists / dicts of them, as the other side
                                  # sees them)


def _lane_map(project: Project, params: dict) -> list:
    """The path_map of the lane a job was submitted to, this machine -> node."""
    name = (params or {}).get("cluster_lane")
    try:
        lane = lanes.load(project).get(name) if name else None
    except Exception:                                  # noqa: BLE001 - no mapping rather than no ingest
        lane = None
    return [(a, b) for a, b in ((lane or {}).get("path_map") or [])]


def _lane_pairs(project: Project, params: dict) -> list:
    """The path_map of the lane a job was submitted to, node -> this machine (to take its parameters back)."""
    return [(b, a) for a, b in _lane_map(project, params)]


def params_back(node, main, fwd: list):
    """A job's parameters from a node's catalog copy as this machine stores them. A value the node did not change
    (it is this machine's value through the lane's map, fwd, as _copy_catalog sent it) is this machine's value as it
    was - also a path of this machine that lies under a nodes' prefix, which the forward map left alone and the
    reverse map would move ([/mnt/e -> /data] and a setting /data/refs/gain.mrc of this machine's own /data);
    lists and dicts element by element; anything the node changed or added is mapped back with the reversed pairs."""
    rev = [(b, a) for a, b in fwd]
    if map_paths(main, fwd) == node:
        return main
    if isinstance(node, dict) and isinstance(main, dict):
        return {k: params_back(v, main[k], fwd) if k in main else map_paths(v, rev) for k, v in node.items()}
    if isinstance(node, list) and isinstance(main, list) and len(node) == len(main):
        return [params_back(v, m, fwd) for v, m in zip(node, main)]
    return map_paths(node, rev)


def _copy_catalog(src_db: str, dst: str, lane: dict | None = None):
    """A consistent copy of a catalog (sqlite3 backup on this machine's disk, then one file copy and a rename into
    place: no SQLite access on the destination's filesystem). lane: movie paths and the paths in the jobs' parameters
    (gain, masks, MTF files ...) mapped to the nodes' paths."""
    tmpd = tempfile.mkdtemp(prefix="celeris_cat_")
    try:
        tmp = os.path.join(tmpd, "catalog.db")
        from .catalogdb import _ro_uri          # (read-only: the copy never writes the catalog - in WAL on a network
        s = sqlite3.connect(_ro_uri(src_db), uri=True, timeout=60)     # file system a writable one could)
        d = sqlite3.connect(tmp)
        try:
            s.backup(d)
            pairs = [tuple(p) for p in (lane or {}).get("path_map") or []]
            if pairs:                   # (map_paths, one pass, longest prefix: as the feed maps later rows - not one
                moved = []              # SQL UPDATE per pair, which moved a path twice through chained pairs)
                for i, path in d.execute("SELECT id, path FROM movies"):
                    new = map_paths(path, pairs) if isinstance(path, str) else path
                    if new != path:
                        moved.append((new, i))
                d.executemany("UPDATE movies SET path=? WHERE id=?", moved)
                jobs = []               # (decoded before the test: the stored JSON writes non-ASCII as \u escapes)
                for i, pj in d.execute("SELECT id, params FROM jobs").fetchall():
                    if not pj:
                        continue
                    old = json.loads(pj)
                    new = map_paths(old, pairs)
                    if new != old:
                        jobs.append((json.dumps(new, default=str), i))
                d.executemany("UPDATE jobs SET params=? WHERE id=?", jobs)
            d.commit()
            d.execute("PRAGMA journal_mode=DELETE")       # one file, no -wal / -shm beside it
        finally:
            d.close()
            s.close()
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        part = f"{dst}.part{os.getpid()}-{secrets.token_hex(4)}"   # (a pid alone is another host's too)
        shutil.copyfile(tmp, part)
        with open(part, "rb+") as f:
            os.fsync(f.fileno())
        try:
            _fence(os.path.dirname(dst))
        except LockLost:
            with contextlib.suppress(OSError):
                os.remove(part)
            raise
        pathmap.replace(part, dst)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def _read_copy(path: str, info: dict | None = None):
    """Open a catalog copy (another machine's progress.db) from a local copy of the file: (jobs {id: (status,
    params)}, connection, temporary folder), or None while it is being replaced or is torn. info: filled with the
    mtime_ns and sha1 of the file read (fstat of the open file, not a stat of the path after the read: a copy replaced
    meanwhile was recorded as taken with the newer file's mtime, and salvage never took that one in)."""
    import hashlib
    tmpd = tempfile.mkdtemp(prefix="celeris_in_")
    local = os.path.join(tmpd, "p.db")
    try:
        h = hashlib.sha1()
        with open(path, "rb") as src, open(local, "wb") as dst:
            mt = os.fstat(src.fileno()).st_mtime_ns
            for b in iter(lambda: src.read(1 << 20), b""):
                h.update(b)
                dst.write(b)
        if info is not None:
            info.update(mtime_ns=mt, sha1=h.hexdigest())
        c = sqlite3.connect(f"file:{local}?mode=ro", uri=True)
    except (OSError, sqlite3.Error):
        shutil.rmtree(tmpd, ignore_errors=True)
        return None
    try:
        if c.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("damaged copy")
        jobs = {int(r[0]): (r[1], json.loads(r[2])) for r in c.execute("SELECT id, status, params FROM jobs")}
    except (sqlite3.Error, ValueError):
        c.close()
        shutil.rmtree(tmpd, ignore_errors=True)
        return None
    return jobs, c, tmpd


def _count_particles(project: Project, j) -> None:
    """An Extract job's summary particles / micrographs as this catalog holds them after an ingest: the node writes its
    summary.json from its own catalog copy (a part: its share only; an earlier submission still running: its own), and
    the page said 739 particles while the catalog held 1,814."""
    try:
        with project._db() as c:
            n, k = c.execute("SELECT COALESCE(SUM(n), 0), COUNT(*) FROM chunks WHERE job_id=?", (j.id,)).fetchone()
        s = project.summary_of(j)
        if (s or k) and (s.get("particles") != int(n) or s.get("micrographs") != int(k)):   # (none written yet:
            project.write_summary(j, dict(s, particles=int(n), micrographs=int(k)), audited=False)    # the count)
    except Exception:                                # noqa: BLE001 - a count on the page, never a failed ingest
        pass


def ingest(project: Project, ids: list[int], path: str, final: bool = False, error: str = "",
           movies: list[int] | None = None, early: bool = False, mine=None, expect: dict | None = None,
           exit_ok: bool = False, info: dict | None = None, attempts: dict | None = None) -> dict | None:
    """Take a node's catalog copy in: the jobs' status (final only) and parameters (this machine's own keys kept),
    and their per-micrograph rows, in one transaction. A job no longer running here (stopped by the user) keeps
    its status. movies: the copy of one part of a split movie chain - only these movies' rows are replaced.
    early: a job of the chain that the copy says finished is finished here at once (the jobs after it in the same
    cluster job still run there): the node writes a job's outputs and summary.json before its status
    (Project.set_status) and publishes the copy right after each job of the chain (run_node), so the jobs queued on
    it here may start without waiting for the whole submission to end. A job the copy says failed is failed here at
    once too when the node marked its end (cluster_node_ended: its run ended and the node went on with the next job
    of the submission - not a runner ending on a signal, whose reason the cluster gives with exit.json): on the cluster,
    a TomoRefine3D that failed after 17 s in a packed submission read "running" for as long as the
    other jobs of the pack ran. Not for a part's copy (movies).
    mine: a test of the attempt the copy names (cluster_node_attempt; None: a node runner before attempts) - a copy of
    another submission is not taken in (None returned). expect: the final copy as its exit.json describes it ({sha1}),
    exit_ok: that exit.json says ok - a copy that is not it (sha1), or in which a job of ids still runs (a network mount
    serving the previous, whole copy for a while after the rename: its "running" was taken in as failed), is not taken
    in either: None, read again (_finish: FINAL_READ_S). info: filled with the file's mtime_ns / sha1 and the attempt,
    and `written`: the ids whose rows were written.
    attempts: {id: cluster_attempt} as the caller read each job (attempts_of) - compared with the row inside the
    transaction that writes: a job submitted again since (another attempt) gets nothing of this copy, neither its
    status and parameters nor its per-micrograph rows (the copy is a submission of before; a slow reader had taken
    it into the next one). None: not compared (a caller with no read of its own).
    Returns {id: status} of the jobs whose status it set, or None when the copy could not be read."""
    meta: dict = {}
    got = _read_copy(path, meta) if os.path.exists(path) else None
    if got is None:
        return None
    jobs, src, tmpd = got
    token = next((str(jobs[i][1].get("cluster_node_attempt")) for i in ids
                  if i in jobs and jobs[i][1].get("cluster_node_attempt")), None)
    meta["attempt"] = token
    stale = mine is not None and not mine(token)
    if not stale and expect and expect.get("sha1") and expect["sha1"] != meta.get("sha1"):
        stale = True                                 # (not the copy the node ended with)
    if not stale and final and exit_ok:
        stale = any(jobs[i][0] in ("running", "queued") for i in ids
                    if i in jobs and project.job(i).status == "running")
    if stale:
        src.close()
        shutil.rmtree(tmpd, ignore_errors=True)
        return None
    if info is not None:
        info.update(meta)
    done, behind, written = {}, [], []
    try:
        q = ",".join("?" * len(ids))
        mq = "" if movies is None else f" AND movie_id IN ({','.join(str(int(m)) for m in movies) or '-1'})"
        rows = {}
        for t in PER_MOVIE_TABLES:
            cols = [r[1] for r in src.execute(f"PRAGMA table_info({t})")]
            rows[t] = (cols, src.execute(f"SELECT {', '.join(cols)} FROM {t} WHERE job_id IN ({q}){mq}",
                                         ids).fetchall())
        try:                                         # what the node recorded for the audit trail (audit_node: its
            events = src.execute("SELECT uid, t, action, job_id, actor, details FROM audit_node ORDER BY id").fetchall()
        except sqlite3.Error:                        # copy, unchained) - a copy made before the trail has none
            events = []
        with project._db() as c:
            c.execute("BEGIN IMMEDIATE")
            for jid in ids:
                if jid not in jobs:
                    continue
                r = c.execute("SELECT status, params FROM jobs WHERE id=?", (jid,)).fetchone()
                if r is None:
                    continue
                main_status, main_params = r[0], json.loads(r[1])
                if attempts is not None and main_params.get("cluster_attempt") != attempts.get(jid):
                    continue                         # (submitted again since the caller read it: not this copy's)
                written.append(jid)
                node_status, node_params = jobs[jid]
                node_ended = bool(node_params.get("cluster_node_ended"))
                params = params_back(dict(node_params), main_params, _lane_map(project, main_params))  # (paths back)
                params = _keep_marks(params, main_params)     # (a reservation is this catalog's: a node's snapshot
                # taken while one was held brought a released token back, and Delete refused for an hour)
                for k in list(params):
                    if k.startswith("cluster_"):
                        params.pop(k)
                for k, v in main_params.items():
                    if k in KEEP or k.startswith("cluster_") or k in FED_IN:
                        params[k] = v
                if _rev(main_params) > _rev(node_params):     # a picking threshold set on the dashboard while the
                    for k in OWNED_KEYS:                       # job ran there (the node never saw it): it stays
                        if k in main_params:
                            params[k] = main_params[k]
                    behind.append(jid)
                if not final:          # the time-limit count comes with the final copy only: it is how that copy
                    params.pop("walltime_continued", None)        # says the node queued the job again (node > here,
                    if "walltime_continued" in main_params:       # below). Taken from a copy published between the
                        params["walltime_continued"] = main_params["walltime_continued"]   # node's count and its exit,
                    # the counts were equal at the final copy and the chain failed ("... queued") instead of going on
                    # in one new submission (tests/test_live_cluster.py test_the_time_limit_costs_one_submission, on a
                    # loaded machine)
                if main_status != "running":     # ended here (a Stop) while the node still ran it: its run's times stay
                    for k in ("run_started", "run_finished"):     # this machine's. The node's later end (its SIGTERM)
                        params.pop(k, None)                       # came in as run_finished, after a ▶ of the Live stage
                        if k in main_params:                      # that the user gave meanwhile, and the session read
                            params[k] = main_params[k]            # the job as stopped on its page since: paused again
                    # (_user_stopped; tests/test_live_cluster.py test_a_node_lost_costs_one_submission, loaded machine)
                status = main_status
                if final and main_status == "running":
                    status = node_status if node_status in ("finished", "failed", "cancelled", "waiting") else "failed"
                    if node_status == "queued" and int(node_params.get("walltime_continued") or 0) > int(
                            main_params.get("walltime_continued") or 0):
                        status = "queued"            # (ended near the time limit, queued again there: _continue)
                    params["cluster_state"], params["cluster_where"] = "ended", ""
                    done[jid] = status
                elif early and movies is None and main_status == "running" and (
                        node_status == "finished" or (node_status == "failed" and node_ended)
                        or (node_status == "cancelled" and node_params.get("live_stop"))):   # (one live job of its
                                                                                             # chain stopped there)
                    status = node_status                 # (this job has ended there; its submission goes on)
                    params["cluster_state"], params["cluster_where"] = "ended", ""
                    done[jid] = status
                c.execute("UPDATE jobs SET params=?, status=?, updated=? WHERE id=?",
                          (json.dumps(params, default=str), status, time.time(), jid))
                if jid in done:
                    from . import audit
                    audit.append(c, "cluster.ingested", jid, {"from": main_status, "to": status, "error": error or None,
                                                             "cluster_id": main_params.get("cluster_id"),
                                                             "copy": os.path.basename(os.path.dirname(path))})
            if events:
                from . import audit
                for uid, t, action, ejid, a_s, d_s in events:      # into the chain, once each (ext_key), with the
                    try:                                            # node's time and actor kept
                        who = dict(json.loads(a_s or "{}"), via="cluster ingest")
                        det = dict(json.loads(d_s or "{}"), node_utc=audit.utc(int(t)))
                    except ValueError:
                        continue
                    audit.append(c, action, ejid, det, who=who, ext_key=f"node:{uid}")
            for t, (cols, data) in rows.items():
                if not written:
                    break
                have = {r[1] for r in c.execute(f"PRAGMA table_info({t})")}
                use = [i for i, k in enumerate(cols) if k in have]
                c.execute(f"DELETE FROM {t} WHERE job_id IN ({','.join('?' * len(written))}){mq}", written)
                if len(written) < len(ids):          # (rows of a job submitted again since: left out)
                    at = cols.index("job_id")
                    data = [row for row in data if int(row[at]) in written]
                if data:
                    c.executemany(f"INSERT OR REPLACE INTO {t} ({', '.join(cols[i] for i in use)}) VALUES "
                                  f"({', '.join('?' * len(use))})", [tuple(row[i] for i in use) for row in data])
    finally:
        src.close()
        shutil.rmtree(tmpd, ignore_errors=True)
    if info is not None:
        info["written"] = list(written)
    for jid in written:
        if done.get(jid) == "failed":                # (still failed in that submission: a Restart since keeps its summary)
            _summary_cas(project, jid, attempts.get(jid) if attempts is not None else _ANY, ("failed",),
                         lambda s: s if s.get("error") else dict(s, error=error or "the job ended without finishing"))
        j = project.job(jid)
        if j.type == "Extract" and "chunks" in rows:
            _count_particles(project, j)
        project._write_job_json(j)
        if done.get(jid) == "finished":              # its results of record (a node never registers them)
            try:
                from . import integrity
                integrity.register_outputs(project, j)
            except Exception:                        # noqa: BLE001 - the results are taken in
                pass
    if done:
        project.write_index()
    _reflag_behind(project, behind)
    return done


def _reflag_behind(project: Project, ids: list[int]):
    """Picking jobs whose threshold changed here after the copy just taken in was made: the copy's per-micrograph
    n_kept / threshold are the node's (and its last micrographs' keep flags in the table), the job's threshold and
    threshold_applied are this machine's - so nothing would re-flag them. A job not running here (stopped, ended: the
    dashboard is its writer) is re-flagged now; a running one gets the change through its inbox. Resume's salvage of
    a node's late copy put back the old n_kept while the table kept the new threshold."""
    from . import pickthreshold as pt
    for jid in ids:
        j = project.job(jid)
        if j.status == "running" or j.type not in pt.TYPES:
            continue
        try:
            with pt.lock(j):
                pt.reflag(project, project.job(jid))
        except Exception as e:                       # noqa: BLE001 - the rows are taken in; Apply on its page re-flags
            print(f"[cluster] {j.name}: not re-flagged at its threshold after taking in a catalog copy "
                  f"({type(e).__name__}: {e})")


def _rev(params: dict) -> int:
    try:
        return int((params or {}).get("threshold_rev") or 0)
    except (TypeError, ValueError):
        return 0


def leftovers(d: str) -> list[tuple[str, str, list | None]]:
    """The catalog copies a cluster run left in its folder d (cluster/ of its head job): [(key, path, movies)].
    One cluster job, or a split chain that a part finished: cluster/progress.db (every movie); parts not finished:
    each partNN/progress.db with its share of the movies (only those movies' rows are its own)."""
    try:
        parts = sorted(n for n in os.listdir(d) if n.startswith("part") and os.path.isdir(os.path.join(d, n)))
    except OSError:
        return []
    top = os.path.join(d, "progress.db")
    if os.path.exists(os.path.join(d, "exit.json")) or not parts:
        return [("progress.db", top, None)] if os.path.exists(top) else []
    out = []
    for n in parts:
        p = os.path.join(d, n, "progress.db")
        try:
            with open(os.path.join(d, n, "movies.json"), encoding="utf-8") as f:
                mv = [int(m) for m in json.load(f)["movies"]]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if os.path.exists(p):
            out.append((f"{n}/progress.db", p, mv))
    return out


_ANY = object()            # (an attempt argument: not compared)


def attempts_of(jobs) -> dict:
    """{id: cluster_attempt} of jobs as just read: what ingest / _took compare with the rows when they write."""
    return {int(j.id): (j.params or {}).get("cluster_attempt") for j in jobs}


def _took(project: Project, ids, key: str, path: str, mtime_ns: int | None = None, attempts: dict | None = None):
    """Record on each job (cluster_taken {key: mtime_ns}) which catalog copy it has taken in: salvage() takes in only
    copies it has not (a copy taken again later would put back rows changed here since, e.g. a new threshold).
    mtime_ns: of the file read (ingest's info) - a stat now may see a newer copy than the one taken in.
    attempts: as ingest's - a job submitted again since is not marked (the copy is not its submission's)."""
    m = mtime_ns
    if m is None:
        try:
            m = os.stat(path).st_mtime_ns
        except OSError:
            return
    for i in ids:
        try:
            j = project.job(i)
        except KeyError:
            continue
        a = j.params.get("cluster_attempt")
        if attempts is not None and attempts.get(int(i)) != a:
            continue
        t = dict(j.params.get("cluster_taken") or {})
        if t.get(key) != m:
            t[key] = m
            _cas(project, j.id, a, None, cluster_taken=t)


def salvage(project: Project, job, log=print, attempt=_ANY) -> int:
    """What the job's last cluster run left on disk and was never taken in - its node's or its parts' catalog copies
    (micrographs, picks, particle stacks done there) - taken into the catalog now (its status unchanged). Called
    before the job is submitted again, resumed or run again, and when it is stopped, so the movies done there are
    not done again (a resumed Extract had re-extracted ~4,500 of 5,046 micrographs its parts had finished).
    attempt: the submission its caller read the job in - submitted again since: nothing taken in (the copies in its
    folder are judged for that submission, not for the next).
    Returns the number of copies taken in."""
    j = project.job(job)
    p = j.params
    if attempt is not _ANY and p.get("cluster_attempt") != attempt:
        return 0
    if p.get("run_device") != "cluster" or (p.get("cluster_state") == "ended" and not p.get("cluster_taken")):
        return 0                                   # (ended before copies were recorded: its final copy was taken in)
    try:
        head = project.job(int(p.get("cluster_head") or j.id))
    except (KeyError, ValueError, TypeError):
        return 0
    taken = dict(p.get("cluster_taken") or {})
    n = 0
    mine = attempts_of([j])                        # (its submission as read: a copy is not taken into a later one)
    for key, path, mv in leftovers(cluster_dir(head)):
        try:
            m = os.stat(path).st_mtime_ns
        except OSError:
            continue
        if taken.get(key) == m:
            continue
        inf: dict = {}
        if ingest(project, [j.id], path, movies=mv, info=inf, attempts=mine) is not None and inf.get("written"):
            taken[key] = inf.get("mtime_ns", m)
            n += 1
    if n and not _cas(project, j.id, mine[j.id], None, cluster_taken=taken):
        return 0                                   # (submitted again meanwhile)
    if n:
        from .project import PER_MOVIE
        t = PER_MOVIE.get(j.type)
        if t:
            with project._db() as c:
                k = int(c.execute(f"SELECT COUNT(*) FROM {t} WHERE job_id=?", (j.id,)).fetchone()[0])
            log(f"[cluster] {j.name}: took in what its last cluster run left ({n} catalog cop{'ies' if n > 1 else 'y'}"
                f"): {k} micrographs done")
    return n


# ------------------------------------------------------------------------------------------------------ the inbox
# A job that takes new work while it runs (a Live session's movie chain, continuous 2D and refinement, a streaming
# Class2D, a job following a running input: fed()) reads its inputs' catalog rows every few seconds - the Import job's
# new movies, the MotionCtf's micrographs, the Extract's particle chunks, its inputs' status - and the Live session's
# values in its parameters (pause, end, rules, the next round's selection, a new picking threshold). A node works on a
# copy of the catalog made at submission, which never sees them. So the dashboard writes an inbox for it -
# cluster/inbox.db, the reverse of progress.db: what changed in the catalog since what the node last reported having
# (its inbox_ack.json), written whole and renamed into place - and the node merges it into its copy every INBOX_READ_S
# (_Inbox), then reports what it has. The node's own jobs' rows are never touched (it writes them; the dashboard takes
# them in from progress.db); of their parameters only the session's keys come in (SESSION_KEYS, a newer threshold).
INBOX_S = 5.0               # the dashboard writes a submission's inbox at most this often (when something changed)
INBOX_READ_S = 3.0          # the node looks for a new inbox this often
JOBS_SLACK_S = 2.0          # jobs rows changed this close before the newest the node has are compared one by one
_fed_t: dict = {}           # cluster dir -> when its inbox was last written here
_fed_sig: dict = {}         # cluster dir -> (ack serial, what that inbox held) of the last inbox written
_acks: dict = {}            # cluster dir -> (ack serial, when this process first saw it): "delivered N s ago"
FED_IN = SESSION_KEYS + ("live_regions", "live_invert", "live_cap")   # a node's own job's params the dashboard sets while it runs
_CHECK = dict(micrographs="CAST(COALESCE(defocus_u, 0) AS INTEGER)", picks="COALESCE(n_kept, 0)",
              chunks="COALESCE(n, 0)")    # a value per row a change of which is seen (ints: sums equal on both sides)


_ON = (True, "true", "True", 1, "1")
_FOLLOWED = dict(Pick="micrographs", DeepPick="micrographs", FilamentNet="micrographs", Extract="picks")


def fed(job: Job, chain=None) -> bool:
    """The job takes new work while it runs: a Live session's job (live), a streaming Class2D (stream) - or, chain
    given (the job ids of its submission), a job set to follow its input (follow) when that input is not in the same
    submission. On a cluster it is fed by the inbox (feed)."""
    p = job.params or {}
    if p.get("live") in _ON or p.get("stream") in _ON:
        return True
    if chain is None or p.get("follow") not in _ON:
        return False
    up = p.get(_FOLLOWED.get(job.type, ""))
    try:
        return up not in (None, "", 0) and int(up) not in {int(c) for c in chain}
    except (TypeError, ValueError):
        return False


def long_lane(project: Project, job_or_lane) -> bool:
    """A Live stage's job on this lane runs as one long cluster job fed while it runs (lane live_long, default) - or
    the job is for this machine. False for a lane set live_long off (batches: livesession._cluster_wait) or gone."""
    lv = lane_of(job_or_lane) if isinstance(job_or_lane, Job) else job_or_lane
    if isinstance(lv, str):
        lv = None if lv in ("", lanes.LOCAL) else dict(name=lv)
    if not lv or lv.get("name") in (None, "", lanes.LOCAL):
        return True
    try:
        return bool(lanes.get(project, lv["name"]).get("live_long", True))
    except lanes.LaneError:
        return False


def _fingerprints(c, chain: list[int]) -> dict:
    """What a catalog holds of every job but the chain's: {table: {job id: [rows, newest created, check]}}, the movies
    [rows, newest added, sum of ids], and the newest `updated` of those jobs (the jobs' rows)."""
    q = ",".join(str(int(i)) for i in chain) or "-1"
    out = {}
    for t, x in _CHECK.items():
        out[t] = {str(r[0]): [int(r[1]), float(r[2] or 0), int(r[3] or 0)] for r in c.execute(
            f"SELECT job_id, COUNT(*), MAX(created), SUM((movie_id * 1000003 + CAST(COALESCE(created, 0) * 1000 AS "
            f"INTEGER) + {x}) % 2147483647) FROM {t} WHERE job_id NOT IN ({q}) GROUP BY job_id")}
    n, added, ids = c.execute("SELECT COUNT(*), MAX(added), SUM(id) FROM movies").fetchone()
    out["movies"] = [int(n or 0), float(added or 0), int(ids or 0)]
    out["jobs_t"] = t = float(c.execute(f"SELECT MAX(updated) FROM jobs WHERE id NOT IN ({q})").fetchone()[0] or 0)
    out["jobs_recent"] = {str(i): float(u) for i, u in c.execute(     # (rows changed within the slack: by their time)
        f"SELECT id, updated FROM jobs WHERE updated > ? AND id NOT IN ({q})", (t - JOBS_SLACK_S,))}
    return out


def _chain_keys(params: dict) -> dict:
    """The parameters of a node's own job that the dashboard sets while it runs: the session's, a picking threshold."""
    return {k: params[k] for k in FED_IN + OWNED_KEYS if k in params}


def feed(project: Project, head: Job, group: list[Job], lane: dict | None = None, force: bool = False) -> bool:
    """Write the inbox of a running submission whose jobs are fed() (cluster/inbox.db, replaced whole): of every job not
    in it, the jobs rows changed since the node's last report, the movies and per-micrograph rows it lacks (rows
    added since: appended; a job whose rows changed otherwise: all of its rows again), and its own jobs' session values.
    Nothing before the node has reported what it has (inbox_ack.json: written as it starts), nothing when it has it
    all. Returns True when an inbox was written."""
    d = cluster_dir(head)
    chain = [int(x) for x in head.params.get("cluster_chain") or [g.id for g in group]]
    if not any(fed(project.job(g.id), chain) for g in group):
        return False
    now = time.time()
    if not force and now - _fed_t.get(d, 0) < INBOX_S:
        return False
    try:
        with open(os.path.join(d, "inbox_ack.json"), encoding="utf-8") as f:
            ack = json.load(f)
    except (OSError, ValueError):
        return False                               # (not started there yet, or being written: next time)
    serial = int(ack.get("serial") or 0)
    if _acks.get(d, (None,))[0] != serial:
        _acks[d] = (serial, now)
    _fed_t[d] = now
    have = ack.get("have") or {}
    hc = head.params.get("cluster_id")
    own = [i for i in chain if (lambda g: g.status == "running" and int(g.params.get("cluster_head") or g.id) == head.id
                                and g.params.get("cluster_id") == hc)(project.job(i))]
    # (a job of this submission that has ended - stopped alone on the Live page, then run in another submission - is
    # fed like any other: its node no longer writes it)
    pairs = [tuple(p) for p in ((lane or {}).get("path_map") or [])]
    q = ",".join(str(i) for i in own) or "-1"
    with project._db() as c:
        mine = _fingerprints(c, own)
        jobs_t = float(have.get("jobs_t") or 0)
        jcols = [r[1] for r in c.execute("PRAGMA table_info(jobs)")]
        recent = have.get("jobs_recent") or {}
        ku = jcols.index("updated")
        jrows = [r for r in c.execute(f"SELECT {', '.join(jcols)} FROM jobs WHERE updated > ? AND id NOT IN ({q})",
                                      (jobs_t - JOBS_SLACK_S,)).fetchall()
                 if recent.get(str(r[jcols.index("id")])) != float(r[ku] or 0)]
        keys = {}
        for i, pj in c.execute(f"SELECT id, params FROM jobs WHERE id IN ({q})"):
            keys[str(i)] = _chain_keys(json.loads(pj or "{}"))
        send, replace = {}, []
        for t in _CHECK:
            hv = have.get(t) or {}
            cols = [r[1] for r in c.execute(f"PRAGMA table_info({t})")]
            for jid, fp in mine[t].items():
                h = hv.get(jid)
                if h == fp:
                    continue
                if h is not None:
                    n0, ck0 = c.execute(f"SELECT COUNT(*), SUM((movie_id * 1000003 + CAST(COALESCE(created, 0) * 1000 AS"
                                        f" INTEGER) + {_CHECK[t]}) % 2147483647) FROM {t} WHERE job_id=? AND created<=?",
                                        (int(jid), float(h[1]))).fetchone()
                if h is not None and int(n0 or 0) == int(h[0]) and int(ck0 or 0) == int(h[2]):
                    rows = c.execute(f"SELECT {', '.join(cols)} FROM {t} WHERE job_id=? AND created>?",
                                     (int(jid), float(h[1]))).fetchall()       # (rows added since: appended)
                else:
                    rows = c.execute(f"SELECT {', '.join(cols)} FROM {t} WHERE job_id=?", (int(jid),)).fetchall()
                    replace.append((t, int(jid)))
                send.setdefault(t, (cols, []))[1].extend(rows)
            for jid in set(hv) - set(mine[t]) - {str(i) for i in own}:     # (every row of it gone here)
                # (not a job still running here in this submission: one that has ended on the node is no longer the
                # node's own there, so its report lists that job's rows while this catalog leaves them out until it
                # takes the end in. Sent as gone, the node deleted every row of the job from its copy and the next
                # copy took them out here: a Live movie chain on a lane ended with its Extract's particles at 0 and
                # its MotionCtf submitted again for movies it had done - tests/test_live_cluster.py, loaded machine)
                replace.append((t, int(jid)))
        hm = have.get("movies") or [0, 0.0, 0]
        mcols = [r[1] for r in c.execute("PRAGMA table_info(movies)")]
        if mine["movies"] != hm:
            n0, s0 = c.execute("SELECT COUNT(*), SUM(id) FROM movies WHERE added<=?", (float(hm[1]),)).fetchone()
            whole = not (int(n0 or 0) == int(hm[0]) and int(s0 or 0) == int(hm[2]))
            mrows = c.execute(f"SELECT {', '.join(mcols)} FROM movies" + ("" if whole else " WHERE added>?"),
                              () if whole else (float(hm[1]),)).fetchall()
            if whole:
                replace.append(("movies", 0))
        else:
            mrows = []
    if pairs and mrows:                            # (the movies as the nodes see them: _copy_catalog's mapping)
        k = mcols.index("path")
        mrows = [tuple(map_paths(v, pairs) if i == k else v for i, v in enumerate(r)) for r in mrows]
    if pairs and jrows:
        k = jcols.index("params")
        jrows = [tuple(json.dumps(map_paths(json.loads(v), pairs), default=str) if i == k and v else v
                       for i, v in enumerate(r)) for r in jrows]
    keys_now = {i: v for i, v in keys.items() if v != (ack.get("keys") or {}).get(i)}
    if not jrows and not mrows and not replace and not send and not keys_now:
        return False                               # the node has it all
    sig = (serial, hash((repr(jrows), repr(mrows), repr(sorted(replace)), repr(sorted(
        (t, len(r)) for t, (_, r) in send.items())), json.dumps(keys, sort_keys=True, default=str))))
    if not force and _fed_sig.get(d) == sig:
        return False                               # (that inbox is there: the node has not reported since)
    tmpd = tempfile.mkdtemp(prefix="celeris_inbox_")
    try:
        tmp = os.path.join(tmpd, "inbox.db")
        o = sqlite3.connect(tmp)
        try:
            new = max(time.time_ns(), serial + 1)
            o.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
            o.executemany("INSERT INTO meta VALUES (?, ?)", [("serial", str(new)), ("t", repr(now)),
                                                             ("acked", str(serial)), ("chain", json.dumps(chain))])
            o.execute("CREATE TABLE replace_rows (tbl TEXT, job_id INTEGER)")
            o.executemany("INSERT INTO replace_rows VALUES (?, ?)", replace)
            o.execute("CREATE TABLE chain_keys (id INTEGER PRIMARY KEY, keys TEXT)")
            o.executemany("INSERT INTO chain_keys VALUES (?, ?)", [(int(i), json.dumps(v, default=str))
                                                                    for i, v in keys.items()])
            for name, cols, rows in [("jobs", jcols, jrows), ("movies", mcols, mrows)] + [
                    (t, cols, rows) for t, (cols, rows) in send.items()]:
                o.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
                if rows:
                    o.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(cols))})", rows)
            o.commit()
            o.execute("PRAGMA journal_mode=DELETE")
        finally:
            o.close()
        part = os.path.join(d, f"inbox.db.part{os.getpid()}")
        shutil.copyfile(tmp, part)
        with open(part, "rb+") as f:
            os.fsync(f.fileno())
        pathmap.replace(part, os.path.join(d, "inbox.db"))
    except (OSError, sqlite3.Error):
        return False                               # (the folder gone, a full disk: next time)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    _fed_sig[d] = sig
    return True


def inbox_state(project: Project, job: Job) -> dict:
    """What the dashboard knows of a running submission's inbox: acked (s since the node last reported having merged
    one - as this process saw the report, else by the report file's time), merged (how many it has merged), written (s
    since this process last wrote one); {} before the node's first report."""
    try:
        head = project.job(int((job.params or {}).get("cluster_head") or job.id))
    except (KeyError, ValueError, LookupError, TypeError):
        return {}
    d = cluster_dir(head)
    p = os.path.join(d, "inbox_ack.json")
    try:
        with open(p, encoding="utf-8") as f:
            ack = json.load(f)
        m = os.path.getmtime(p)
    except (OSError, ValueError):
        return {}
    now = time.time()
    seen = _acks.get(d)
    out = dict(merged=int(ack.get("merged") or 0),
               acked=now - (seen[1] if seen and seen[0] == ack.get("serial") else min(now, m)))
    if d in _fed_t:
        out["written"] = now - _fed_t[d]
    return out


class _Inbox:
    """On the node: the inbox merged into this node's catalog copy (cluster/inbox.db, when it has changed: every
    INBOX_READ_S on a thread), and what the copy then has reported back (inbox_ack.json: _fingerprints, the node's own
    jobs' session values) - at start too, so the dashboard knows what to send. A copy read cut short (a network mount
    that cached the old size of a just-replaced file: sshfs) is read again the next time."""

    def __init__(self, prj: Project, top: str, chain: list[int], log=print):
        self.prj, self.top, self.chain, self.log = prj, top, [int(c) for c in chain], log
        self.key, self.serial, self.merged = None, 0, 0
        self.halt = threading.Event()

    def own(self, c) -> list[int]:
        """The submission's jobs this node still runs (their rows are its own; an ended one is fed like any other)."""
        q = ",".join(str(i) for i in self.chain)
        return [int(i) for i, in c.execute(f"SELECT id FROM jobs WHERE id IN ({q}) AND status='running'")]

    def ack(self):
        with self.prj._db() as c:
            own = self.own(c)
            have = _fingerprints(c, own)
            q = ",".join(str(i) for i in own) or "-1"
            keys = {str(i): _chain_keys(json.loads(pj or "{}"))
                    for i, pj in c.execute(f"SELECT id, params FROM jobs WHERE id IN ({q})")}
        _write_json(os.path.join(self.top, "inbox_ack.json"),
                    dict(serial=self.serial, t=time.time(), host=socket.gethostname(), merged=self.merged,
                         keys=keys, have={k: have[k] for k in (*_CHECK, "movies", "jobs_t", "jobs_recent")}))

    def merge(self) -> bool:
        """The inbox into the copy, if there is a new one; True when merged."""
        p = os.path.join(self.top, "inbox.db")
        try:
            st = os.stat(p)
        except OSError:
            return False
        key = (st.st_mtime_ns, st.st_size)
        if key == self.key:
            return False
        tmpd = tempfile.mkdtemp(prefix="celeris_inbox_")
        try:
            local = os.path.join(tmpd, "inbox.db")
            try:
                shutil.copyfile(p, local)
                s = sqlite3.connect(f"file:{local}?mode=ro", uri=True)
            except (OSError, sqlite3.Error):
                return False
            try:
                if s.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    return False                   # (torn: again next time)
                meta = dict(s.execute("SELECT k, v FROM meta"))
                serial = int(meta.get("serial") or 0)
                if serial <= self.serial:
                    self.key = key
                    return False
                self._merge(s)
            except (sqlite3.Error, ValueError, KeyError) as e:
                self.log(f"[cluster] inbox not merged ({type(e).__name__}: {e}): again with the next")
                return False
            finally:
                s.close()
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)
        self.key, self.serial = key, serial
        self.merged += 1
        self.ack()
        return True

    def _merge(self, s):
        replace = [(t, int(j)) for t, j in s.execute("SELECT tbl, job_id FROM replace_rows")]
        keys = {int(i): json.loads(v) for i, v in s.execute("SELECT id, keys FROM chain_keys")}
        tables = {r[0] for r in s.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with self.prj._db() as c:
            if not c.in_transaction:
                c.execute("BEGIN IMMEDIATE")       # (one transaction: a reader never sees half an inbox)
            chain = set(self.own(c))               # (rows of the jobs it runs: never from the dashboard)
            if "jobs" in tables:                   # one the dashboard sees ended (stopped there) that still runs here:
                for r in s.execute("SELECT id, params FROM jobs"):           # the session's values of its row (its
                                                                             # live_stop above all)
                    if int(r[0]) in chain and int(r[0]) not in keys:
                        keys[int(r[0])] = _chain_keys(json.loads(r[1] or "{}"))
            for t, jid in replace:                 # all of a job's rows sent again (or none left): its old ones out
                if t == "movies":
                    c.execute("DELETE FROM movies")
                elif t in _CHECK and jid not in chain:
                    c.execute(f"DELETE FROM {t} WHERE job_id=?", (jid,))
            for jid, kv in keys.items():           # the node's own jobs: the session's values only
                r = c.execute("SELECT params FROM jobs WHERE id=?", (jid,)).fetchone()
                if r is None or jid not in chain:
                    continue
                cur = json.loads(r[0] or "{}")
                new = dict(cur)
                for k in FED_IN:
                    if k in kv:
                        new[k] = kv[k]
                    else:
                        new.pop(k, None)
                if _rev(kv) > _rev(cur):
                    new.update({k: kv[k] for k in OWNED_KEYS if k in kv})
                if new != cur:
                    c.execute("UPDATE jobs SET params=?, updated=? WHERE id=?", (json.dumps(new, default=str),
                                                                                time.time(), jid))
            for t in ("jobs", "movies", *_CHECK):
                if t not in tables:
                    continue
                cols = [r[1] for r in s.execute(f"PRAGMA table_info({t})")]
                have = {r[1] for r in c.execute(f"PRAGMA table_info({t})")}
                use = [i for i, k in enumerate(cols) if k in have]
                rows = s.execute(f"SELECT {', '.join(cols)} FROM {t}").fetchall()
                if t in _CHECK:
                    k = cols.index("job_id")
                    rows = [r for r in rows if int(r[k]) not in chain]
                if t == "jobs":
                    rows = [r for r in rows if int(r[cols.index("id")]) not in chain]
                if rows:
                    c.executemany(f"INSERT OR REPLACE INTO {t} ({', '.join(cols[i] for i in use)}) VALUES "
                                  f"({', '.join('?' * len(use))})", [tuple(r[i] for i in use) for r in rows])

    def start(self) -> "_Inbox":
        try:
            self.ack()
        except Exception as e:                     # noqa: BLE001 - the job runs; it is fed once this works
            self.log(f"[cluster] could not report the catalog copy for the inbox: {e}")

        def loop():
            while not self.halt.wait(INBOX_READ_S):
                try:
                    if self.merge():
                        self.log(f"[cluster] inbox {self.merged} merged (new work from the dashboard)")
                except Exception as e:             # noqa: BLE001 - the next inbox is a superset of this one
                    self.log(f"[cluster] inbox: {type(e).__name__}: {e}")
        from . import bgthreads
        self.thread = bgthreads.start(loop, name="inbox", stop=self.halt.set)
        return self

    def stop(self, timeout: float = 60.0):
        """Ended and waited for: a merge under way finishes before run_node publishes the last catalog copy and
        removes its work folder (a merge going on there could miss that copy or write into a removed folder)."""
        from . import bgthreads
        bgthreads.stop_join(getattr(self, "thread", None), self.halt.set, timeout=timeout)


# ------------------------------------------------------------------------------------------------------ the time limit
NODE_END = threading.Event()   # on the node: its cluster job's time limit is near - fed jobs end between rounds
WALLTIME_TEXT = ("the cluster job's time limit (the lane's time) is near: it ended between rounds, what it did kept; "
                 "one new submission goes on with it")


class TimeUp(RuntimeError):
    """Raised by a fed job's loop between rounds once NODE_END is set: its run ends, what it did kept."""


def node_ending() -> bool:
    return NODE_END.is_set()


def check_time():
    """In a fed job's loop, between rounds (pipeline._live, jobs._live_class2d / _live_refine3d): TimeUp once the node's
    time limit is near (NODE_END)."""
    if NODE_END.is_set():
        raise TimeUp(WALLTIME_TEXT)


def walltime_margin(limit_s: float) -> float:
    """How long before its cluster job's time limit a fed job ends between rounds: 10 % of the limit, at most 15 min,
    at least min(60 s, a quarter of it) (CELERIS_WALLTIME_MARGIN_S overrides)."""
    v = os.environ.get("CELERIS_WALLTIME_MARGIN_S")
    if v:
        return float(v)
    return max(min(0.1 * limit_s, 900.0), min(60.0, 0.25 * limit_s))


# ------------------------------------------------------------------------------------------------------ submitting
def _chain(project: Project, j: Job, limit: int = 1, pack: bool = False) -> list[Job]:
    """The jobs submitted together: a movie job and the queued movie jobs after it on the same lane (one process on
    the node reads each movie once, as on this machine); then, up to `limit` jobs in all, the job queued on the last
    one on the same lane with the same resources whose other inputs have finished, and the one queued on that ...
    (Refine3D -> CtfRefine -> Refine3D -> Polish ...): one submission pays the cluster's queue, the node's Python
    start (torch from a network filesystem: 6-60 s) and the dashboard's polling once. Where two jobs are queued on the
    last one the chain ends, so they run side by side in submissions of their own. pack (the lane's): then, up to
    `limit`, every other job queued on the same lane with the same resources whose inputs have finished (or are in
    the submission), in queue order - jobs that do not wait for each other, run one after another."""
    from .scheduler import MOVIE_JOBS, movie_chain, streaming
    lv = lane_of(j)
    out = [j]
    if j.type in MOVIE_JOBS:
        out = []
        hosts = _hosts_of(project, lv)
        for c in movie_chain(project, j):
            if c.id != j.id and (c.status != "queued" or (lane_of(c) or {}).get("name") != lv["name"]
                                 or _hosts_of(project, lane_of(c)) != hosts):
                break                               # (running: a job of an earlier submission, not this one's; other
            out.append(c)                           # nodes: a submission of its own, not a ride on the head's nodes)
    if limit <= len(out) or any(fed(c) for c in out):     # (a job fed while it runs never ends on its own: nothing
        return out                                       # queued after it may wait in its submission)
    jobs = project.jobs()
    status = dict(zip(jobs["id"].astype(int), jobs["status"]))
    queued = [project.job(int(r.id)) for r in jobs[jobs["status"] == "queued"].itertuples()]
    queued = [c for c in queued if lane_of(c) == lv and not streaming(c) and not fed(c)]
    while len(out) < limit:
        ids = {c.id for c in out}
        nxt = [c for c in queued if c.id not in ids and out[-1].id in c.inputs    # ready once the chain so far ran
               and all(i in ids or status.get(i) == "finished" for i in c.inputs)]   # (Refine3D after CtfRefine
        if len(nxt) != 1:                                                            # also names the refinement)
            break
        tail = movie_chain(project, nxt[0]) if nxt[0].type in MOVIE_JOBS else [nxt[0]]
        tail = [c for c in tail if c.status == "queued" and lane_of(c) == lv][:limit - len(out)]
        out += tail or [nxt[0]]
    if pack:
        for c in sorted(queued, key=lambda c: c.id):
            ids = {x.id for x in out}
            if len(out) >= limit:
                break
            if (c.id not in ids and c.type not in MOVIE_JOBS
                    and all(i in ids or status.get(i) == "finished" for i in c.inputs)):
                out.append(c)
    return out


def _hosts_of(project: Project, lv: dict) -> set:
    """The nodes a job's lane value lets it run on: its own choice, else the lane's default (set() for any node)."""
    if "hosts" in lv:
        return set(lanes.parse_hosts(lv["hosts"]))
    try:
        return set(lanes.parse_hosts(lanes.get(project, lv["name"]).get("hosts")))
    except lanes.LaneError:
        return set()


# One attempt record per cluster job: `cluster_attempt` (written by the claim) names the submission a job is in, and
# every write of the submitter, poll, Stop and the stop's reconciliation goes through _cas - written only while the
# row still carries (that attempt, one of the expected statuses), checked in the statement that writes. A write
# whose condition fails is a no-op (False): its caller's read is old, and it reads again or gives up. Before, each
# side read the job and wrote its whole parameters later: a Stop between a submitter's read and write was written
# over and the job submitted, a slow reconciliation wrote into the job's next submission.
def _hook(name: str, **kw):
    """A named point between two steps of the submission / stop protocol: nothing here; tests put the other side's
    step at it (a Stop between the submitter's check and its write), so an interleaving runs the same every time."""


def _cas(project: Project, job_id: int, attempt, when, status: str | None = None, summary: dict | None = None,
         remove: tuple = (), **kw) -> bool:
    """Write kw (and the status, with its summary) on a job only while it is in submission `attempt` and in one of
    the statuses `when`; False, with nothing written, otherwise. Parameters by key (json_set): what another process
    wrote on other keys stays. attempt None: no submission of its own to compare (a job never claimed)."""
    from .project import NO_ATTEMPT, Superseded
    when = None if when is None else tuple(when)   # (None: in any status - a note of the submission, not a step of it)
    if when is None and status is not None:
        raise TypeError("a status is set from the statuses expected")
    a = NO_ATTEMPT if attempt is None else attempt   # (read with none: written only while it still has none)
    try:
        j = project.job(job_id)
        if status is not None:                     # status, values and removals in the one transaction that checks
            project.set_status(j, status, summary, _when=when, _attempt=a, _set=kw or None, _remove=tuple(remove))
        elif kw or remove:                         # (one statement, its condition in it)
            project.set_params(j, _when=when, _attempt=a, _remove=tuple(remove), **kw)
        return True
    except Superseded:
        return False
    except KeyError:                               # (the job is gone: deleted meanwhile)
        return False


def _summary_cas(project: Project, job_id: int, attempt, when, change) -> bool:
    """A job's summary changed (change(summary) -> summary) only while the job is in submission `attempt` (_ANY: not
    compared) and in a status of `when`, read in the write transaction that changes it; False, nothing written,
    otherwise. The summary is one document, so a write from an old read replaced what the job's next run wrote."""
    with project.transaction():
        try:
            j = project.job(job_id)
        except KeyError:
            return False
        if j.status not in tuple(when) or (attempt is not _ANY and j.params.get("cluster_attempt") != attempt):
            return False
        old = project.summary_of(j)
        old = dict(old) if isinstance(old, dict) else {}
        new = change(dict(old))
        if new != old:
            project.write_summary(j, new)
        return True


def _in_submission(project: Project, jobs, attempt, when=("running",)) -> bool:
    """Every one of the jobs is still in submission `attempt` and in a status of `when`."""
    for c in jobs:
        try:
            now = project.job(c.id)
        except KeyError:
            return False
        if now.status not in when or now.params.get("cluster_attempt") != attempt:
            return False
    return True


_cat_locks: dict = {}
_cat_guard = threading.Lock()


@contextlib.contextmanager
def _catalog_lock(d: str, wait_s: float | None = None):
    """One writer / remover of a submission's catalog copy (cluster/catalog.db) at a time: the submitter's copy with
    its check after it, a Stop's removal with its check before it, and a node runner's files moved in (_node_guard).
    In this process a lock per folder; between processes flock on cluster/.catalog.lock where the file system has it
    (without: the checks alone, as before). wait_s: waited for this long at most, then gone on without it (a node
    runner ending on a signal has seconds: a lock service that does not answer must not cost its exit.json)."""
    key = os.path.realpath(d)                      # (one lock for the folder, whatever path names it)
    with _cat_guard:
        lk = _cat_locks.setdefault(key, threading.RLock())
    with lk:
        if _cat_depth.get(key):                    # (held by this thread already: the file locks are taken once)
            _cat_depth[key] += 1
            try:
                yield
            finally:
                _cat_depth[key] -= 1
            return
        end = time.monotonic() + (LOCK_WAIT_S if wait_s is None else wait_s)
        fd = held = None
        try:                                       # (whatever fails from here - ESTALE / EIO from a network file
            try:                                   # system, a signal even as the flock is had -, the flock is let go)
                from . import flocks as fcntl
                os.makedirs(d, exist_ok=True)
                fd = os.open(os.path.join(d, ".catalog.lock"), os.O_CREAT | os.O_RDWR, 0o644)
                if wait_s is None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                else:
                    while True:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= end:
                                raise
                            time.sleep(0.05)
            except Exception:                      # noqa: BLE001 - no flock here: the lock folder below
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                    fd = None
            held = _lock_dir(os.path.join(d, ".catalog.lockdir"), end)
            if held:
                _cat_held[key] = held
                _start_renewal(held)
            _cat_depth[key] = 1
            yield
        finally:
            _cat_depth.pop(key, None)
            _cat_held.pop(key, None)
            try:
                if held:
                    with contextlib.suppress(OSError):
                        _release_dir(held)
            finally:
                if fd is not None:
                    with contextlib.suppress(Exception):
                        from . import flocks as fcntl
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    with contextlib.suppress(OSError):
                        os.close(fd)


_cat_depth: dict = {}
_cat_held: dict = {}         # realpath of a folder -> its lock folder this process holds (_fence)
LOCK_WAIT_S = 120.0          # the lock folder is waited for this long (a node runner: NODE_LOCK_WAIT_S), then gone without
LOCK_STALE_S = 300.0         # a lock folder whose holder has not renewed it for this long was left by a process that
                             # ended while holding it: taken over
HEARTBEAT_S = 30.0           # its holder renews it this often (its owner file's time), through a long catalog copy too
LOCK_SWEEP_S = 86400.0       # folders / files left beside the lock (a taker killed while making its folder): removed
                             # by the next taker after this long


class _Held(str):
    """The path of a lock folder held by this process, with its owner file and the renewal's stop."""
    owner: str = ""
    stop: threading.Event | None = None


def _lock_dir(path: str, end: float) -> str | None:
    """The folder's lock for processes on any machine (a file system without flock, or one whose flock does not reach
    another host: every process had the lock at once, and the check-then-remove of a Stop ran beside a submission's
    copy). The lock is the folder `path` holding one owner file, owner-<host>-<pid>-<random>; it is made whole - a
    folder of this process's own with its owner file, renamed to `path` (refused while `path` holds a lock: atomic
    on a network file system's server too). Returns its path when had (the caller renews it with _start_renewal and
    lets it go with _release_dir), None when it could not be had before `end` (gone on without, on the checks alone)
    or the folder cannot be written. A lock not renewed for LOCK_STALE_S is taken over (_take_over)."""
    _sweep_leftovers(path)
    name = f"owner-{re.sub(r'[^A-Za-z0-9_.]', '_', socket.gethostname())}-{os.getpid()}-{secrets.token_hex(8)}"
    mine = f"{path}.new-{secrets.token_hex(8)}"
    try:
        os.mkdir(mine)
        with open(os.path.join(mine, name), "w", encoding="utf-8") as f:
            f.write(f"{socket.gethostname()} {os.getpid()} {time.time():.3f}\n")
        shared = os.stat(os.path.dirname(path) or ".").st_mode & 0o022
        if shared and os.name == "posix":          # (a folder others may write - a group's project -: so may the lock,
            os.chmod(mine, 0o755 | shared)         # else a lock left by one account could not be taken over by another)
            os.chmod(os.path.join(mine, name), 0o644 | shared)
    except OSError:
        shutil.rmtree(mine, ignore_errors=True)
        return None
    try:
        while True:
            try:
                os.utime(os.path.join(mine, name))  # (fresh as it lands: a wait here never hands over a stale lock)
                os.rename(mine, path)              # (over an empty folder - one let go half-way - too, off Windows)
                mine = None
                break
            except OSError as e:
                if os.path.exists(os.path.join(path, name)):   # (renamed after all: a network file system's server
                    mine = None                                # did it and its answer was lost - the retry said ENOENT)
                    break
                if isinstance(e, FileNotFoundError):  # (its own folder swept meanwhile: _sweep_leftovers)
                    return None
                if not isinstance(e, FileExistsError) and e.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    return None                    # (a file system that cannot be written now: not tried again)
            got = _take_over(path, name)
            if got == "held":
                break
            if time.monotonic() >= end:
                return None
            if not got:
                time.sleep(0.05)
        held = _Held(path)
        held.owner, held.stop = name, threading.Event()
        return held
    finally:
        if mine:
            shutil.rmtree(mine, ignore_errors=True)


def _take_over(path: str, name: str):
    """A lock not renewed for LOCK_STALE_S becomes this taker's: its owner file owner-X is renamed to the taker's
    own name - one rename of that one file, so of two takers one has it and the other finds no owner-X; a lock made or
    taken over since has another owner file, which no taker of owner-X can touch (moving the folder itself, a
    delayed taker moved a live lock away). The owner file's time is renewed first, so the lock is fresh under its new
    name at once. An empty folder (let go half-way, or made by an older version) is removed once older than
    LOCK_STALE_S (rmdir: only while empty). Returns "held", True (the folder is gone: try again) or False."""
    try:
        names = os.listdir(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    owners = [n for n in names if n.startswith("owner-")]
    try:
        if not names:
            if time.time() - os.stat(path).st_mtime <= LOCK_STALE_S:
                return False
            os.rmdir(path)
            return True
        if len(owners) != 1:                       # (not a lock of this kind: waited for, never removed)
            return False
        f = os.path.join(path, owners[0])
        if time.time() - os.stat(f).st_mtime <= LOCK_STALE_S:
            return False
        os.utime(f)
        os.rename(f, os.path.join(path, name))
        return "held"
    except FileNotFoundError:                      # (let go, or had by another taker, meanwhile: looked at again)
        return True
    except OSError:
        return False


class LockLost(OSError):
    """The folder's lock was taken over by another process while this one held it (it had stopped for longer than
    LOCK_STALE_S): the write is not made."""


def _fence(d: str):
    """Before a write under the folder's lock (a catalog copy put in place, a submission's files removed): the lock
    folder still holds this holder's owner file, else LockLost. A holder stopped past LOCK_STALE_S and taken over then
    writes nothing over the new holder's work - the window left is this check's to the write's. A lock not had (gone on
    without, on the checks alone): nothing to check."""
    held = _cat_held.get(os.path.realpath(d))
    if held and not os.path.exists(os.path.join(held, held.owner)):
        raise LockLost(f"another process took over the lock of {d} while this one held it: nothing was written")


def _start_renewal(held: _Held):
    """The holder's renewal, in a thread: its owner file's time every HEARTBEAT_S until it lets the lock go. A file
    system error is tried again at the next beat (one ESTALE stopped it for good, and the lock was taken over from a
    holder still at work); a missing owner file means the lock was taken over (a holder stopped past LOCK_STALE_S):
    the renewal ends."""
    def renew():
        f = os.path.join(held, held.owner)
        while not held.stop.wait(HEARTBEAT_S):
            try:
                os.utime(f)
            except FileNotFoundError:
                return
            except OSError:
                continue
    threading.Thread(target=renew, name="catalog-lock-renew", daemon=True).start()


def _release_dir(held: str):
    """Let a lock folder go: its owner file removed - only this holder's own name, so a lock taken over (a holder
    stopped past LOCK_STALE_S) is never removed by its old holder -, then the folder while empty (rmdir: a lock made
    there meanwhile is not empty)."""
    if getattr(held, "stop", None) is not None:
        held.stop.set()
    try:
        os.unlink(os.path.join(held, held.owner))
    except FileNotFoundError:
        return
    with contextlib.suppress(OSError):
        os.rmdir(held)


def _sweep_leftovers(path: str):
    """Folders and files left beside the lock folder (a taker killed while making its own folder; older takers'
    claims and moved folders): removed once older than LOCK_SWEEP_S."""
    top, base = os.path.split(path)
    try:
        names = [n for n in os.listdir(top) if n.startswith(base + ".")]
    except OSError:
        return
    for n in names:
        f = os.path.join(top, n)
        try:
            if time.time() - os.lstat(f).st_mtime <= LOCK_SWEEP_S:
                continue
            if n.startswith(base + ".swept-"):         # (one whose removal stopped half-way: never anyone's to use)
                shutil.rmtree(f, ignore_errors=True)
            elif os.path.isdir(f) and not os.path.islink(f):
                gone = os.path.join(top, f"{base}.swept-{secrets.token_hex(8)}")
                os.rename(f, gone)                 # (moved first: a maker of a .new- folder that wakes now finds it
                shutil.rmtree(gone, ignore_errors=True)    # gone - its own rename fails - and never a half-removed lock)
            else:
                os.unlink(f)
        except OSError:
            continue


def _drop_catalog(project: Project, head: Job, attempt) -> bool:
    """Remove the catalog copy of submission `attempt` of a job that no longer runs (a node runner starting without
    it ends at once): only while the job is still in that submission and not running - a Stop that comes late, after
    the job was submitted again, leaves the new submission's copy."""
    d = cluster_dir(head)
    _hook("stop:drop", job=head.id, attempt=attempt)
    with _catalog_lock(d):
        try:
            now = project.job(head.id)
        except KeyError:
            return False
        if now.params.get("cluster_attempt") != attempt or now.status == "running":
            return False
        return _remove_copy(d, head, attempt)


def _remove_copy(d: str, job: Job, attempt) -> bool:
    """Under the folder's lock: the catalog copy removed when it is submission `attempt`'s (the copy names its
    submission: one written since by another submission stays). False when it is another's, or could not be removed
    (said: a cluster job of the stopped submission that starts then would run)."""
    copy = os.path.join(d, "catalog.db")
    if not os.path.exists(copy):
        return True
    there = _submitted_attempt(copy, job.id)
    if there and attempt and there != attempt:
        return False
    try:
        _fence(d)
        os.remove(copy)
        return True
    except FileNotFoundError:
        return True
    except OSError as e:
        print(f"[cluster] {job.name}: the catalog copy of its stopped submission could not be removed ({e}): a "
              f"cluster job of that submission that starts would run - remove {copy}", flush=True)
        return False


def _clear(project: Project, job: Job, attempt=None) -> bool:
    """Drop a previous run's cluster keys (a movie job queued again); cluster_prev (that run's ids, set when this
    submission claimed the job) stays for _started_id and _mine, cluster_attempt (set by the claim) for _mine, the
    name and a stop's mark as they are. Only while the job is running in submission `attempt` (False otherwise)."""
    keep = ("cluster_prev", "cluster_attempt", "cluster_submitted", NAME_KEY, STOP_UNKNOWN)
    keys = tuple(k for k in job.params if k.startswith("cluster_") and k not in keep)
    cond, args = "", ()
    if attempt is not None:
        cond, args = " AND status='running' AND json_extract(params, '$.cluster_attempt') = ?", (str(attempt),)
    with project._db() as c:
        if keys:
            n = c.execute(f"UPDATE jobs SET params=json_remove(params, {', '.join('?' * len(keys))}) WHERE id=?{cond}",
                          (*[f"$.{k}" for k in keys], job.id, *args)).rowcount
        else:
            n = c.execute(f"SELECT COUNT(*) FROM jobs WHERE id=?{cond}", (job.id, *args)).fetchone()[0]
    for k in keys:
        job.params.pop(k, None)
    return bool(n)


def node_command(lane: dict, project: Project, j: Job, chain: list[Job], part: int | None = None,
                 attempt: str | None = None) -> str:
    """The node runner's command; attempt: its attempt id, in its environment through `env` (an option would stop a
    node running an older installation at its argument parser; a template's `srun {command}` takes `env` too)."""
    import shlex
    why = lanes.path_problem(lanes.to_node(lane, project.root), "project folder")    # ({command} lands where the
    if why:                                                    # template puts it: bash -c "{command}" - no quoting of
        raise lanes.LaneError(why)                             # the path holds there; one with nothing to quote does)
    return ((f"env {ATTEMPT_ENV}={shlex.quote(attempt)} " if attempt else "")
            + f"{lane['python']} -u -m celeris.cluster run {shlex.quote(lanes.to_node(lane, project.root))} {j.id}"
            f" --chain {','.join(str(c.id) for c in chain)}" + (f" --part {part}" if part is not None else ""))


def part_dir(job: Job, k: int) -> str:
    return os.path.join(cluster_dir(job), f"part{k:02d}")


def _split(project: Project, chain: list[Job], parts: int) -> list[list[int]] | None:
    """A movie chain's movies still to do, dealt round-robin into up to `parts` shares of at least MIN_PART movies
    (None: one cluster job)."""
    from .scheduler import MOVIE_JOBS
    if parts < 2 or chain[0].type not in MOVIE_JOBS or any(fed(c) for c in chain):
        return None                                # (a live chain takes movies as they come: one job, fed)
    imp = project.ancestor(chain[0], "Import")
    ids = [int(i) for i in project.movies(imp)["id"]] if imp is not None else []
    if chain[0].type == "MotionCtf" and chain[0].params.get("refit_from"):    # a CTF refit: its source's micrographs
        from .ctfrefit import source_paths
        have = source_paths(project, chain[0])
        ids = [i for i in ids if i in have]
    chain = [c for c in chain if c.type in MOVIE_JOBS]     # (a Class2D queued after them has no per-movie rows)
    todo = [i for i in ids if not all(project.done(c, i) for c in chain)]
    by = {c.type: c for c in chain}                # micrographs the Pick job's Curate job rejects are never picked:
    pk = by.get("Pick") or (project.job(by["Extract"].params["picks"]) if "Extract" in by else None)   # not to do
    cu = pk.params.get("curate") if pk is not None and pk.type == "Pick" else None
    mc = project.ancestor(chain[0], "MotionCtf") if chain[0].type != "MotionCtf" else chain[0]
    if cu and mc is not None:
        from . import curate
        try:
            todo = [i for i in todo if not (project.done(mc, i) and not curate.accepted(project, cu, i))]
        except ValueError:                         # (the Curate job has not run)
            pass
    n = min(parts, len(todo) // MIN_PART)
    return [todo[k::n] for k in range(n)] if n >= 2 else None


def _claim_rest(project: Project, head: Job, chain: list, attempt, taken: list) -> list:
    """The jobs submitted with a claimed head, each claimed as the head was (queued -> running in one statement): the
    ones another submitter took meanwhile (a second dashboard, a waiting script: a packed job is ready on its own, so
    it may be another submission's head), or that were stopped or changed since, are left out - with the jobs of the
    chain made on them. Marked running without the check, such a job was submitted twice and ran twice in one folder.
    taken: the ids claimed here are added (the caller queues them again when nothing is submitted)."""
    out, gone = [], set()
    for c in chain:
        if c.id == head.id:
            out.append(c)
            continue
        if gone & {int(i) for i in c.inputs}:
            gone.add(c.id)
            continue
        with project._db() as db:                  # (its submission time with the claim, as the head's: a dashboard
            now = time.time()                      # ending before submit() wrote it left a member with none - age 0
            n = db.execute("UPDATE jobs SET status='running', updated=?, params=json_set(params, '$.run_device', "   # at
                           "'cluster', '$.cluster_id', json('null'), '$.cluster_attempt', ?, "    # every poll, "running"
                           "'$.cluster_submitted', ?, '$.run_attempt', ?) WHERE id=? AND status='queued'",   # for ever)
                           (now, attempt, now, str(attempt), c.id)).rowcount
        if n == 1:
            taken.append(c.id)
            out.append(project.job(c.id))
        else:
            gone.add(c.id)
    return out


def submit(project: Project, job, log=print) -> list[Job]:
    """Submit a queued job (its movie chain with it) to its lane; returns the jobs. A cluster that refuses the
    script (no such partition, over a limit) fails them with its answer."""
    j = project.job(job)
    lv = lane_of(j)
    if lv is None:
        raise ValueError(f"{j.name} runs on this machine, not on a cluster lane")
    if not under_cap(project, j):                  # the lane's daily limit of submissions: it waits (its card says so)
        return []
    prev = [str(x) for x in (j.params.get("cluster_ids") or [j.params.get("cluster_id")]) if x]
    prev = [x for x in [str(y) for y in j.params.get("cluster_prev") or []] if x not in prev][-8:] + prev
    attempt = new_attempt()                        # (this submission's: _mine)
    # The claim - this job and the jobs submitted with it - is made under the queue's HOLD (a Live session queueing a
    # movie chain: it goes whole); everything after it, the cluster's commands above all (up to a minute each), runs
    # with HOLD released: every later write is conditional on (this attempt, running), so what the queue, a Live
    # session or a Stop does meanwhile is seen at the next step (stopped_meanwhile). Held across the commands, HOLD
    # stopped the Live session's ticks and every edit for as long as the cluster took to answer.
    from .scheduler import HOLD as hold
    hold.acquire()
    held = True
    try:
        with project._db() as c:                       # claim it: a dashboard and a waiting script never both submit it;
            from .project import code_version     # (the code that submits it: the node compares its own, code_mismatch)
            cv = code_version()
            if c.execute("UPDATE jobs SET status='running', updated=?, params=json_set(params, '$.run_device', 'cluster', "
                         "'$.cluster_id', json('null'), '$.cluster_submitted', ?, '$.cluster_prev', json(?), "
                         "'$.cluster_code', json(?), '$.cluster_attempt', ?, '$.cluster_name', ?, "
                         "'$.cluster_stop_unknown', json('null'), '$.run_attempt', ?) WHERE id=? AND status='queued'",
                         (time.time(), time.time(), json.dumps(prev), json.dumps(dict(commit=cv["commit"], path=cv["path"])),
                          attempt, _job_name(project, j, None, attempt), str(attempt), j.id)).rowcount != 1:
                return []           # (followed from here on - a dashboard ending now leaves it to SUBMIT_TIMEOUT_S - and with
                                    # no cluster id yet, so an earlier run's exit.json is never read as this one's)
        try:
            lane = lanes.resolved(project, lv)
        except lanes.LaneError as e:
            why = f"lane {lv['name']}: {e}"            # (only this job is claimed so far)
            _cas(project, j.id, attempt, ("running",), status="failed", summary=dict(project.summary_of(j), error=why),
                 cluster_state="failed", cluster_error=why)
            log(f"[cluster] {j.name}: {e}")
            return [project.job(j.id)]
        taken = []
        try:
            chain = _chain(project, j, lane.get("chain", 1), bool(lane.get("pack")))
            chain = _claim_rest(project, j, chain, attempt, taken)
            hold.release()                         # (claimed, the chain whole: the queue is let go on)
            held = False
            for c in chain:                            # what an earlier run there finished is not done again
                salvage(project, c, log)
            chain = [project.job(c.id) for c in chain]
            lane = lanes.for_jobs(lane, chain, lv)     # a job's gpus setting asks the cluster for that many (one node)
            room = cap_room(project, lane)             # (parts: as many as the lane's daily limit still allows)
            shares = _split(project, chain, min(int(lane.get("movie_parts") or 1), max(1, room)))
        except Exception as e:                         # noqa: BLE001 - claimed above: it must not stay "running" for ever
            if taken:                                  # (the others claimed with it: queued again, as they were)
                with project._db() as c:
                    c.execute(f"UPDATE jobs SET status='queued', updated=? WHERE status='running' AND "
                              f"json_extract(params, '$.cluster_attempt') = ? AND id IN "
                              f"({','.join('?' * len(taken))})", (time.time(), attempt, *taken))
            why = f"not submitted: {type(e).__name__}: {e}"
            _cas(project, j.id, attempt, ("running",), status="failed", summary=dict(project.summary_of(j), error=why),
                 cluster_state="failed", cluster_error=why)
            log(f"[cluster] {j.name} not submitted to {lane['name']}: {type(e).__name__}: {e}")
            return [project.job(j.id)]
    finally:
        if held:
            hold.release()
    if shares is not None:                         # parts of a movie chain: the movie jobs only
        from .scheduler import MOVIE_JOBS
        back = [c.id for c in chain if c.type not in MOVIE_JOBS and c.id in taken]
        if back:                                   # (claimed with the chain but not sent: queued again - left
            with project._db() as c:               # "running" with no cluster job, nothing ever started them)
                c.execute(f"UPDATE jobs SET status='queued', updated=? WHERE status='running' AND "
                          f"json_extract(params, '$.cluster_attempt') = ? AND id IN "
                          f"({','.join('?' * len(back))})", (time.time(), attempt, *back))
        chain = [c for c in chain if c.type in MOVIE_JOBS]
    hosts_note = lanes.host_warning(lane)          # a chosen node on the lane's list of nodes left out: asked for, said
    if hosts_note:
        log(f"[cluster] {j.name}: warning: {hosts_note}")
    d = cluster_dir(j)
    with _catalog_lock(d):                         # (the folder cleaned only while it is this submission's: a submitter
        mine = _in_submission(project, [j], attempt)      # that was slow cleaned the files of the submission after it)
        if mine:
            try:
                _fence(d)
            except LockLost:                       # (its lock taken over meanwhile: nothing cleaned, nothing sent -
                mine = False                       # the jobs go back to the queue: stopped_meanwhile below)
        for f in ("exit.json", "progress.db", "started.json", "catalog.db", "resources.json", "finish.claim", "inbox.db",
                  "inbox_ack.json", lanepaths.FILE) if mine else ():
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        if mine and os.path.isdir(d):
            for n in os.listdir(d):
                if n.startswith("part"):
                    shutil.rmtree(os.path.join(d, n), ignore_errors=True)
                    _seen.pop(os.path.join(d, n, "progress.db"), None)
    _seen.pop(os.path.join(d, "progress.db"), None)
    _fed_sig.pop(d, None)
    _acks.pop(d, None)
    t0 = time.time()

    def stopped_meanwhile(cids=()):
        """One of them was stopped (or taken) since the claim: nothing more is submitted. What was submitted is
        cancelled, this submission's catalog copy goes, and the members still claimed wait in the queue again."""
        left = []
        for cid in cids:
            try:
                lanes.cancel(lane, cid)
            except lanes.LaneError as e:
                if not lanes._unknown_ids(str(e)):
                    left.append(cid)
                    log(f"[cluster] {j.name} was stopped while being submitted: cancel cluster job {cid} there ({e})")
        with _catalog_lock(d):                     # (ours only: the copy names its submission)
            if not _in_submission(project, [j], attempt):
                _remove_copy(d, j, attempt)
        ids = [x.id for x in chain]
        if left:
            # a cluster job of this submission could not be cancelled: the jobs still claimed do not go back to the
            # queue (sent again, they ran beside it in one folder). They end stopped, the head with the stop's mark:
            # poll goes on cancelling that job (cluster_uncancelled) and settles it, or says it could not be confirmed
            e = f"stopped while being submitted: cluster job {', '.join(left)} of it is still to be cancelled"
            _cas(project, j.id, attempt, ("running",), status="cancelled", summary=dict(project.summary_of(j), error=e),
                 cluster_state="cancelled", cluster_error=e, **{STOP_UNKNOWN: time.time()})
            for x in chain:
                if x.id != j.id:
                    e2 = f"stopped with {j.name}"
                    _cas(project, x.id, attempt, ("running",), status="cancelled",
                         summary=dict(project.summary_of(x), error=e2), cluster_state="cancelled", cluster_error=e2)
        else:
            with project._db() as c:               # (only rows still in this submission: a job stopped stays stopped)
                c.execute(f"UPDATE jobs SET status='queued', updated=? WHERE status='running' AND "
                          f"json_extract(params, '$.cluster_attempt') = ? AND id IN ({','.join('?' * len(ids))})",
                          (time.time(), attempt, *ids))
        if cids:                                   # (the stop's record: what this submission left there - the ids
            done = [x for x in cids if x not in left]     # cancelled are an earlier run's from now on; one that could
            now = project.job(j.id)                       # not be cancelled stays to be looked for)
            had = [str(x) for x in now.params.get("cluster_stopped_ids") or []]
            prv = [str(x) for x in now.params.get("cluster_prev") or []]
            unc = [str(x) for x in now.params.get("cluster_uncancelled") or []]
            _cas(project, j.id, attempt, ("cancelled", "failed"),
                 cluster_stopped_ids=had + [x for x in done if x not in had],
                 cluster_prev=(prv + [x for x in done if x not in prv])[-12:],
                 cluster_uncancelled=unc + [x for x in left if x not in unc])
        log(f"[cluster] {j.name}: stopped while it was being submitted: "
            + (f"cluster job{'s' if len(cids) > 1 else ''} {', '.join(x for x in cids if x not in left) or '-'} cancelled"
               + (f", {', '.join(left)} still to be cancelled" if left else "") if cids else "nothing submitted"))
        return [project.job(c.id) for c in chain]

    def fail_mine(why: str):
        """The jobs still running in this submission fail with why (one stopped, or submitted again, stays as it is)."""
        for x in chain:
            _cas(project, x.id, attempt, ("running",), status="failed", summary=dict(project.summary_of(x), error=why),
                 cluster_state="failed", cluster_error=why)

    if not mine:
        return stopped_meanwhile()

    _hook("submit:keys", job=j.id, attempt=attempt)
    name = project.job(j.id).params.get(NAME_KEY) or _job_name(project, j, None, attempt)
    for c in chain:                                # (each write only while the job runs in this submission: _cas)
        if not _clear(project, project.job(c.id), attempt) or not _cas(
                project, c.id, attempt, ("running",),
                run_device="cluster", run_gpus=None, cluster_lane=lane["name"], cluster_id=None,
                cluster_prev=prev, cluster_name=name,
                cluster_gpus=int(lane.get("gpus") or 0),      # (run_node: the job uses them all)
                cluster_state="submitting", cluster_where="", cluster_dir=project.rel(d),
                cluster_head=j.id, cluster_chain=[x.id for x in chain], cluster_submitted=t0,
                cluster_walltime_s=lanes.time_s(lane.get("time")),    # (fed jobs end before it)
                cluster_hosts=lanes.asked_hosts(lane),    # (the nodes it may run on: as asked for)
                cluster_hosts_note=hosts_note,
                **({"cluster_parts": len(shares)} if shares else {})):
            return stopped_meanwhile()
        try:                                       # (its summary without the last run's error)
            project.set_status(project.job(c.id), "running",
                               {k: v for k, v in project.summary_of(c).items() if k not in ("error", "gpu_wait")},
                               _when=("running",), _attempt=attempt)
        except ValueError:
            return stopped_meanwhile()
    cids = []
    try:
        _hook("submit:copy", job=j.id, attempt=attempt)
        with _catalog_lock(d):                     # the check, the copy, the check: a Stop removes the copy after its
            ours = _in_submission(project, chain, attempt)     # mark, so one of the two removes it; a submitter that
            if ours:                                           # is no longer the job's writes no copy over the next's
                _copy_catalog(project.db_path, os.path.join(d, "catalog.db"), lane)
                ours = _in_submission(project, chain, attempt)
        if not ours:
            return stopped_meanwhile()
        _write_json(os.path.join(d, lanepaths.FILE),        # the result files' paths (tilt_series.json: the tilt
                    dict(pairs=[list(map(str, p)) for p in lane.get("path_map") or []]))  # movies) on the node
        for k in (range(len(shares)) if shares else [None]):
            sfx = "" if k is None else f"_p{k:02d}"
            if k is not None:
                os.makedirs(part_dir(j, k), exist_ok=True)
                _write_json(os.path.join(part_dir(j, k), "movies.json"), dict(movies=shares[k]))
                _write_part_attempt(part_dir(j, k), attempt)
            _hook("submit:script", job=j.id, attempt=attempt, part=k)
            if not _in_submission(project, chain, attempt):
                return stopped_meanwhile(cids)
            cids.append(_submit_script(project, lane, j, chain, k, attempt))
    except LockLost:                               # (the folder's lock taken over while the copy was written: sent
        return stopped_meanwhile(cids)             # again from the queue)
    except lanes.LaneUnknown as e:
        # the submit command's answer was lost and the cluster could not be asked for the job by name: it may be queued
        # there. Failed here, it ran unfollowed, wrote into the folder of a job shown as failed, and Restart submitted it
        # again beside it. One cluster job: kept "submitting" - its node's started.json names its id (_started_id), poll
        # asks by name again, and SUBMIT_TIMEOUT_S ends the wait. Parts have no such report: failed, and it says so.
        if shares is None and not cids:
            kept = [_cas(project, c.id, attempt, ("running",), cluster_state="submitting", cluster_submit_unknown=str(e),
                         cluster_where="its submission's answer was lost: waiting for its node to report")
                    for c in chain]
            from . import audit                    # (it counts for the lane's daily limit: it may run)
            audit.record(project, "cluster.submitted", j, lane=lane["name"], cluster_id=None, part=None,
                         chain=[c.id for c in chain])
            if not all(kept):                      # stopped meanwhile: its Stop looks for the job by name and by its
                return stopped_meanwhile()         # node's report; the copy goes, so one that starts ends at once
            log(f"[cluster] {j.name}: {e} - it may be queued on {lane['name']}: followed once its node reports "
                f"(job name {_name_of(project, j)})")
            return [project.job(c.id) for c in chain]
        for cid in cids:
            try:
                lanes.cancel(lane, cid)
            except lanes.LaneError:
                pass
        why = (f"not submitted to {lane['name']}: {e} - a part of it may be queued on the cluster all the same: look "
               f"there for jobs named {_name_of(project, j)}_pNN and cancel them before running it again")
        fail_mine(why)
        log(f"[cluster] {j.name}: {why}")
        return [project.job(c.id) for c in chain]
    except (lanes.LaneError, OSError, sqlite3.Error) as e:
        for cid in cids:                           # parts submitted before one was refused
            try:
                lanes.cancel(lane, cid)
            except lanes.LaneError:
                pass
        fail_mine(f"not submitted to {lane['name']}: {e}")
        log(f"[cluster] {j.name} not submitted to {lane['name']}: {e}")
        return [project.job(c.id) for c in chain]
    _hook("submit:ids", job=j.id, attempt=attempt, ids=list(cids))
    from .catalogdb_base import CatalogBusy, CatalogRefused
    for k in range(ID_WRITE_TRIES):                # the cluster holds the job now: a catalog that refuses the id write
        try:                                       # (locked past its busy time) must not end the submission - it was
            ok = True                              # left "submitting" with no id, and failed after SUBMIT_TIMEOUT_S
            for c in chain:                        # while the cluster ran it (lanes with no search by name)
                ok = _cas(project, c.id, attempt, ("running",), cluster_id=cids[0], cluster_state="pending",
                          cluster_where=lanes.describe_state(lane, dict(state="pending")),
                          **({"cluster_ids": cids} if shares else {})) and ok
            break                                  # (the ids, only on a job still running in this submission: one
        except (sqlite3.Error, CatalogBusy, CatalogRefused) as e:     # stopped while the submit command ran - its
            if k + 1 < ID_WRITE_TRIES:             # Stop had no id to cancel - is cancelled there by this side)
                time.sleep(ID_WRITE_WAIT_S)
                continue
            log(f"[cluster] {j.name} was submitted to {lane['name']} as job {cids[0]}, but the catalog refused its "
                f"id ({e}): it is followed by its name and its node's report.")
            return [project.job(c.id) for c in chain]
    if not ok or not _in_submission(project, chain, attempt):
        return stopped_meanwhile(cids)
    log(f"[cluster] {', '.join(c.name for c in chain)} submitted to {lane['name']} as job"
        + (f"s {', '.join(cids)} ({len(cids)} parts of {sum(map(len, shares))} movies)" if shares else f" {cids[0]}"))
    return [project.job(c.id) for c in chain]


def _settling(project: Project) -> bool:
    """A job was queued on a cluster lane in the last SETTLE_S seconds: jobs are still being queued (a pipeline from
    the dashboard, a script), so the ones queued on a ready job get into its submission (lane chain)."""
    if SETTLE_S <= 0:
        return False
    jobs = project.jobs()
    q = jobs[jobs["status"] == "queued"]
    q = q[q["params"].astype(str).str.contains('"lane"', regex=False)]
    return bool(len(q)) and time.time() - float(q["created"].max()) < SETTLE_S


def _submit_script(project: Project, lane: dict, j: Job, chain: list[Job], k: int | None = None,
                   attempt: str | None = None) -> str:
    """Write the submit script of a job's chain (or of part k of a split movie chain) and submit it: the cluster id.
    attempt: the node runner's attempt id (_mine)."""
    sfx = "" if k is None else f"_p{k:02d}"
    script = j.file(f"j{j.id:03d}_submit{sfx}.sh")
    out = cluster_log(j, k)                     # a resubmission's log replaced the first attempt's: kept as .1
    try:
        if os.path.getsize(out) > 0:
            pathmap.replace(out, out + ".1")
    except OSError:
        pass
    text = lanes.render(lanes.template_of(lane), lanes.values(
        lane, node_command(lane, project, j, chain, k, attempt), _name_of(project, j, k),
        lanes.to_node(lane, cluster_log(j, k)), lanes.to_node(lane, j.path)))
    warn = lanes.host_warning(lane)                # (kept with the script: what was asked for, and that it was known)
    if warn and text.startswith("#!"):
        first, _, rest = text.partition("\n")
        text = f"{first}\n# celeris: warning: {warn}\n{rest}"
    with open(script, "w", encoding="utf-8") as f:
        f.write(text if text.endswith("\n") else text + "\n")
    os.chmod(script, 0o755)
    try:
        cid = lanes.submit(lane, script)
    except lanes.LaneUnknown as e:                  # the answer was lost: the cluster may have taken it - asked by name
        cid = _find_submitted(project, lane, j, k, e)
    from . import audit                             # counted for the lane's daily limit (cap_room): in the catalog
    audit.record(project, "cluster.submitted", j, lane=lane["name"], cluster_id=cid, part=k,
                 chain=[c.id for c in chain])
    return cid


NAME_KEY = "cluster_name"    # the submission's name on the cluster (without a part's _pNN), written with the claim


def _job_name(project: Project, j: Job, k: int | None = None, attempt: str | None = None) -> str:
    """The name a job's submission (its part k) gets on the cluster: by it a submission whose answer was lost is found
    (and adopted, or cancelled after Stop). It names one submission of one job of one project:
    celeris_<folder>_<tag>_<NNN>[_<attempt>][_pNN] - tag: 12 hex of the project folder's resolved path (two projects
    in folders of one name; 6 hex collided for two real paths), attempt: the first 6 characters of the submission's
    attempt id (a job stopped and submitted again: the stopped submission's name is not the new one's), and the
    folder's name is cut - never the job number (lanes.job_name keeps 60 characters; cut there, every job of a project
    in a folder with a long name had one name). Kept with the job (NAME_KEY) when it is claimed: asked by that, not
    by a name made again (the project opened through a link has another path)."""
    import hashlib
    real = os.path.realpath(project.root)
    tag = hashlib.sha256(real.encode("utf-8", "surrogateescape")).hexdigest()[:12]
    sfx = f"_{tag}_{j.id:03d}" + (f"_{str(attempt).split('.')[0][:6]}" if attempt else "")
    part = "" if k is None else f"_p{k:02d}"
    return "celeris_" + lanes.job_name(os.path.basename(real))[:max(1, 60 - 8 - len(sfx) - 4)] + sfx + part


def _old_names(project: Project, j: Job, k: int | None = None) -> list[str]:
    """The names a submission made before names were kept with the job (NAME_KEY) may have: the first form
    celeris_<folder>_<NNN>[_pNN], and the one after it with 6 hex (SHA-1) of the folder's resolved path. Both are
    asked for, so a submission still out at an upgrade is found."""
    import hashlib
    part = "" if k is None else f"_p{k:02d}"
    tag = hashlib.sha1(os.path.realpath(project.root).encode("utf-8", "surrogateescape")).hexdigest()[:6]
    sfx = f"_{tag}_{j.id:03d}{part}"
    base = os.path.basename(project.root)
    return [lanes.job_name(f"celeris_{base}_{j.id:03d}{part}"),
            lanes.job_name("celeris_" + lanes.job_name(base)[:max(1, 60 - 8 - len(sfx))] + sfx)]


def _names_of(project: Project, j: Job, k: int | None = None, params: dict | None = None) -> list[str]:
    """The names the job's current submission (its part k) may have on the cluster: the one kept at its claim
    (params: the job's parameters as read by the caller - a stale poll asks for the submission it saw), else the
    earlier forms."""
    p = project.job(j.id).params if params is None else params
    base = p.get(NAME_KEY)
    if not base:
        return _old_names(project, j, k)
    return [lanes.job_name(str(base)) + ("" if k is None else f"_p{k:02d}")]


def _name_of(project: Project, j: Job, k: int | None = None, params: dict | None = None) -> str:
    """The name of the job's current submission (its part k) on the cluster, for a script and for messages."""
    return _names_of(project, j, k, params)[0]


def _named(project: Project, lane: dict, j: Job, k: int | None = None, params: dict | None = None) -> list[str] | None:
    """The cluster's unfinished jobs of this account with the name of this job's submission that are not an earlier
    submission's (cluster_prev, and the ids it has): [] none, None when the cluster cannot be asked by name - its
    kind has no such command (lanes.find), or the lane's script does not name the job as asked for (_can_find: with
    a fixed name in the template "none listed" tells nothing, and a job the cluster took counted as absent)."""
    if not _can_find(lane):
        return None
    ids = []
    try:
        for name in _names_of(project, j, k, params):
            got = lanes.find(lane, name)
            if got is None:
                return None
            ids += [i for i in got if i not in ids]
    except lanes.LaneError:
        return None
    p = project.job(j.id).params
    old = {str(x) for x in (p.get("cluster_prev") or [])} | {str(x) for x in (p.get("cluster_ids") or [])} \
        | ({str(p["cluster_id"])} if p.get("cluster_id") else set())
    return [i for i in ids if i not in old and lanes._short(i) not in old]


def _newest(ids: list[str]) -> str:
    def num(i):
        m = re.match(r"\d+", i)
        return int(m.group(0)) if m else -1
    return max(ids, key=num)


def _find_submitted(project: Project, lane: dict, j: Job, k: int | None, e: Exception) -> str:
    """After a submit whose answer was lost (lanes.LaneUnknown e): the id of the job the cluster lists under this
    submission's name. The cluster lists none (asked twice, FIND_AGAIN_S apart) or cannot be asked by name: e again -
    cluster.submit keeps the job "submitting", and poll believes "no job of that name" only FIND_SETTLE_S after the
    submission (a busy scheduler that timed out on the answer may list the job later: failed here, it ran unfollowed)."""
    ids = _named(project, lane, j, k)
    if ids is not None and not ids:
        time.sleep(FIND_AGAIN_S)
        ids = _named(project, lane, j, k)
    if not ids:
        raise e
    return _newest(ids)


def submit_ready(project: Project, log=print) -> list[Job]:
    """Submit every queued cluster-lane job whose inputs have finished (no GPUs of this machine taken: as many at
    once as the cluster takes) - unless jobs are still being queued (_settling: a few seconds)."""
    from .scheduler import HOLD, next_job
    out = []
    if not _SUBMITTING.acquire(timeout=SUBMIT_PASS_WAIT_S):      # (one pass at a time in a process, as under HOLD before:
        return out                                               # the daily limit is counted between submissions)
    try:
        for k in range(100):
            with HOLD:                             # (not while the Live session queues a movie chain: it goes whole) -
                with project.batch(summaries=False):   # for the choice only; submit() takes it again for its claim and
                    if k == 0 and _settling(project):  # lets it go before the cluster's commands
                        return out
                    j = next_job(project, where="cluster", accept=lambda x: lane_approved(project, x)
                                 and under_cap(project, x) and quota_room(project, x))
            if j is None:
                break
            out += submit(project, j, log=log)
    finally:
        _SUBMITTING.release()
    return out


_SUBMITTING = threading.Lock()
SUBMIT_PASS_WAIT_S = 120.0   # a pass waits this long for one under way in another thread, then leaves the jobs to it


APPROVAL_WAIT = "approval of the commands of the cluster lane "


def lane_approved(project: Project, j: Job) -> bool:
    """A queued job's lane may run its commands (lanes.require_approved). Not yet: the job waits in the queue, its card
    saying for what (summary gpu_wait, as a job waiting for a GPU), until the user approves the lane's commands."""
    lv = lane_of(j)
    try:
        base = lanes.get(project, lv["name"]) if lv else None
    except lanes.LaneError:
        return True                              # (gone: submit() fails it with the reason)
    summ = project.summary_of(j)
    note = (summ.get("gpu_wait") or "") if isinstance(summ.get("gpu_wait"), str) else ""
    try:
        if base is not None:
            lanes.require_approved(base)
    except lanes.LaneError:
        want = (APPROVAL_WAIT + f"{base['name']} (Project > Compute & storage, or celeris lanes approve "
                f"{lanes._shell_word(project.root)})")
        if note != want:
            _wait_note(project, j, want)
        return False
    if note.startswith(APPROVAL_WAIT):
        _wait_note(project, j, None)
    return True


DAY_S = 86400.0
CAP_WAIT = "the daily limit of submissions to the cluster lane "


def submissions(project: Project, lane_name: str, now: float | None = None) -> tuple[int, float | None]:
    """Scripts this project submitted to the lane in the last 24 hours (its catalog's cluster.submitted entries: every
    part, every resubmission), and when the oldest of them leaves that window (None: none)."""
    now = time.time() if now is None else now
    try:
        with project._db() as c:
            n, t0 = c.execute("SELECT COUNT(*), MIN(t) FROM audit WHERE action='cluster.submitted' AND t>=? AND "
                              "json_extract(details, '$.lane')=?", (int((now - DAY_S) * 1e6), lane_name)).fetchone()
    except sqlite3.Error:                          # (a catalog without the trail: nothing counted)
        return 0, None
    return int(n or 0), (float(t0) / 1e6 + DAY_S if t0 else None)


def cap_room(project: Project, lane: dict, now: float | None = None) -> int:
    """How many more scripts the project may submit to the lane now: its max_submits_day in any 24 hours, less what
    it submitted in the last 24 hours. A safety cap - one submission per piece of work is the rule (chain, pack, movie
    parts; a Live movie stage's live_every_s / live_batch); a scheduler shared by many overloaded by a flood of
    submissions loses jobs (seen on a shared cluster)."""
    cap = int(lane.get("max_submits_day") or lanes.DEFAULTS["max_submits_day"])
    return max(0, cap - submissions(project, lane["name"], now)[0])


def under_cap(project: Project, j: Job) -> bool:
    """A queued job's lane has room for a submission now (cap_room). Not: the job waits in the queue, its card saying
    until when (summary gpu_wait, as a job waiting for a GPU); the queue goes on with the other jobs."""
    lv = lane_of(j)
    try:
        lane = lanes.get(project, lv["name"]) if lv else None
    except lanes.LaneError:
        return True                              # (gone: submit() fails it with the reason)
    summ = project.summary_of(j)
    note = (summ.get("gpu_wait") or "") if isinstance(summ.get("gpu_wait"), str) else ""
    if lane is not None and cap_room(project, lane) < 1:
        n, free = submissions(project, lane["name"])
        want = (CAP_WAIT + f"{lane['name']}: {n} scripts in the last 24 hours (max_submits_day {lane['max_submits_day']}"
                f", Project > Compute & storage) - the next one "
                + (f"after {time.strftime('%Y-%m-%d %H:%M', time.localtime(free))}" if free else "later"))
        if note != want:
            _wait_note(project, j, want)
        return False
    if note.startswith(CAP_WAIT):
        _wait_note(project, j, None)
    return True


QUOTA_WAIT = "session quota: "


def _wait_note(project: Project, j: Job, text: str | None):
    """Why a queued job is not submitted yet, in its summary (gpu_wait; None: taken out) - only while it is still
    queued in the state read: a job claimed meanwhile (its summary is its run's now) is left alone."""
    _summary_cas(project, j.id, j.params.get("cluster_attempt"), (j.status,),
                 lambda s: dict(s, gpu_wait=text) if text else {k: v for k, v in s.items() if k != "gpu_wait"})


def quota_room(project: Project, j: Job) -> bool:
    """A Live session's job may go to a lane now: the session's jobs on other machines are fewer than its quota's
    cluster_jobs (livequota.cluster_room). Not: it waits in the queue, its card saying why."""
    from .livequota import cluster_room
    why = cluster_room(project, j)
    summ = project.summary_of(j)
    note = (summ.get("gpu_wait") or "") if isinstance(summ.get("gpu_wait"), str) else ""
    if why:
        if note != why:
            _wait_note(project, j, why)
        return False
    if note.startswith(QUOTA_WAIT):
        _wait_note(project, j, None)
    return True


# ------------------------------------------------------------------------------------------------------ following
def _groups(project: Project) -> dict:
    """{head job id: [chain jobs]} of the jobs running on a cluster."""
    jobs = project.jobs()
    out = {}
    for r in jobs[jobs["status"] == "running"].itertuples():
        if '"cluster"' not in r.params:
            continue
        j = project.job(int(r.id))
        if on_cluster(j):
            out.setdefault(int(j.params.get("cluster_head") or j.id), []).append(j)
    return out


def _detached(project: Project, now: float | None = None) -> dict:
    """{head job id: [jobs]} of jobs marked failed while their cluster work was not concluded here: unsettled() ones
    (failed by something other than this module while the cluster ran them - a reaper rule failed an Extract job on the cluster
    60 s after submission, and its four parts' results were never taken in), and ones failed as lost (the cluster no
    longer listed them, no exit.json) for LOST_WATCH_S after. poll() asks the cluster about them and follows them
    again (_reattach) when it still runs them or their exit.json has come."""
    now = time.time() if now is None else now
    jobs = project.jobs()
    out = {}
    for r in jobs[jobs["status"] == "failed"].itertuples():
        if '"cluster"' not in r.params or not _WATCHED.search(r.params):     # (one read of the catalog: most failed
            continue                                                         # jobs never ran on a cluster)
        j = project.job(int(r.id))
        p = j.params
        if p.get("run_device") != "cluster":
            continue
        st = p.get("cluster_state")
        if st == "unknown" and not p.get("cluster_id"):   # its submission's answer was lost, nothing reported in time:
            if now - float(p.get("cluster_submitted") or 0) < LOST_WATCH_S:   # watched for its node's started.json
                out.setdefault(int(p.get("cluster_head") or j.id), []).append(j)
            continue
        if not p.get("cluster_id"):
            continue
        if st in LIVE_STATES or (st == "lost" and now - float(p.get("cluster_lost") or 0) < LOST_WATCH_S):
            out.setdefault(int(p.get("cluster_head") or j.id), []).append(j)
    return out


_WATCHED = re.compile(r'"cluster_state":\s*"(?:pending|running|lost|unknown)"')


def _requeue_blocked(project: Project, j: Job, log=print) -> list[str]:
    """Jobs queued on j that were failed because j had failed ("input ... did not finish"), and theirs in turn: queued
    again (j runs again)."""
    out, todo = [], [j]
    rows = project.jobs()
    while todo:
        k = todo.pop()
        for r in rows[rows["status"] == "failed"].itertuples():
            c = project.job(int(r.id))
            if k.id not in c.inputs or c.name in out:
                continue
            err = str(project.summary_of(c).get("error") or "")
            if err.startswith("input ") and "did not finish" in err and k.name in err:
                try:                               # (still failed with that reason: one run again meanwhile stays)
                    project.set_status(c, "queued", {x: v for x, v in project.summary_of(c).items() if x != "error"},
                                       _when=("failed",))
                except ValueError:
                    continue
                out.append(c.name)
                todo.append(c)
    if out:
        log(f"[cluster] {j.name} runs again: {', '.join(out)} queued again")
    return out


def _reattach(project: Project, group: list[Job], why: str, log=print, st: dict | None = None) -> list[Job]:
    """A detached group followed again: status running (the cluster decides how it ends), the error it was marked with
    kept as cluster_reattached, the jobs failed for it queued again."""
    now = time.time()
    back = []
    for g in group:
        a = g.params.get("cluster_attempt")        # (as the caller read it: the submission that is followed again)
        with project._db() as c:
            n = c.execute("UPDATE jobs SET status='running', updated=? WHERE id=? AND status='failed' "
                          "AND json_extract(params, '$.cluster_attempt') IS ?", (now, g.id, a)).rowcount
        if not n:
            continue
        g = project.job(g.id)
        summ = project.summary_of(g)
        prev = summ.get("error") or g.params.get("cluster_error") or ""
        for k in ("run_finished", "cluster_error", "cluster_lost", "cluster_gone", "cluster_parts_ended"):
            g.params.pop(k, None)
        state = (st or {}).get("state") or g.params.get("cluster_state")
        if not _cas(project, g.id, a, ("running",),
                    remove=("run_finished", "cluster_error", "cluster_lost", "cluster_gone", "cluster_parts_ended"),
                    cluster_reattached=dict(t=now, why=why, error=prev),
                    cluster_state=state if state in LIVE_STATES else "running"):
            continue                               # (run again, or changed, since it was read: not followed as this)
        _summary_cas(project, g.id, a, ("running",), lambda s: {k: v for k, v in s.items() if k != "error"})
        project._write_job_json(project.job(g.id))
        back.append(project.job(g.id))
        _requeue_blocked(project, g, log)
    if back:
        project.write_index()
        log(f"[cluster] {', '.join(b.name for b in back)}: marked failed while its cluster job was not over ({why}): "
            f"followed again")
    return back


def _lease(project: Project, now: float | None = None) -> bool:
    """Whether this process follows the project's cluster jobs: one process at a time (a dashboard, or a script waiting
    on a job when no dashboard is open), so two never both resubmit a stuck job, cancel or finish it. The holder
    renews <root>/.cluster_follower.json; another takes over when it is older than LEASE_S or its process (on this
    host) has ended."""
    from .project import is_process_alive
    now = time.time() if now is None else now
    p = os.path.join(project.root, ".cluster_follower.json")
    host, pid = socket.gethostname(), os.getpid()
    try:
        with open(p, encoding="utf-8") as f:
            cur = json.load(f)
    except (OSError, ValueError):
        cur = None
    mine = bool(cur) and cur.get("host") == host and cur.get("pid") == pid
    if cur and not mine and now - float(cur.get("t") or 0) < LEASE_S:
        if cur.get("host") != host or is_process_alive(int(cur.get("pid") or 0)):
            return False
    if not mine or now - float(cur.get("t") or 0) >= LEASE_S / 3:
        try:
            _write_json(p, dict(host=host, pid=pid, t=now))
        except OSError:
            pass
    return True


def _tail(path: str, n: int = 6) -> str:
    try:
        with open(path, errors="replace", encoding="utf-8") as f:
            lines = [x.rstrip() for x in f.readlines() if x.strip()]
    except OSError:
        return ""
    return " | ".join(lines[-n:])


def _failed(project: Project, j: Job, error: str, state: str = "failed", **kw):
    """Failed here with its reason: in summary.json (the job page) and in its parameters (cluster_error: a summary the
    node writes afterwards cannot take it away)."""
    # only in the submission and the status the caller read: a Stop, or a submission (also of a job read before it
    # had any), between the read and the write is not written over
    return _cas(project, j.id, j.params.get("cluster_attempt"), (j.status,), status="failed",
                summary=dict(project.summary_of(project.job(j.id)), error=error), cluster_state=state,
                cluster_error=error, **kw)


def _fail(project: Project, group: list[Job], reason: str, log=print, logs=None, state: str = "lost"):
    """The group failed here: what it did taken in first (its leftovers: one catalog copy or its parts'), then each
    job still running marked failed with the reason and the end of its cluster log. state "lost" (the cluster no
    longer runs it): watched for a late exit.json or for the cluster listing it again (_detached)."""
    head = project.job(group[0].params.get("cluster_head") or group[0].id)
    for g in group:
        salvage(project, g, log, attempt=g.params.get("cluster_attempt"))
    tails = [t for t in (_tail(x) for x in (logs or [cluster_log(head)])) if t]
    tail = f" - end of its log: {tails[0]}" if tails else ""
    for g in group:
        if project.job(g.id).status != "running":
            continue                               # (g: as the caller read it - its submission is the one failed)
        _failed(project, g, reason + tail, state=state, **({"cluster_lost": time.time()} if state == "lost" else {}))
    log(f"[cluster] {head.name}: {reason}")


FINAL_READ_S = 120.0         # a job's final progress.db that cannot be read is read again for this long before the
_final_unread: dict = {}     # job counts as failed (an sshfs mount's cached size cuts a just-replaced file short)


def _finish(project: Project, group: list[Job], d: str, auto_select: bool, log=print, why: str = ""):
    """Take in a cluster run that wrote its exit.json: the final catalog copy, the jobs' final status. why: the
    cluster's reason for ending it (time limit, out of memory ...), added to a failed job's error. Only the current
    attempt's exit.json and catalog copy (_mine); a copy that is not the one exit.json names (sha1), or that still shows
    a job running beside an ok exit.json, is read again for FINAL_READ_S (a network mount serving the previous copy)
    and then taken as it is."""
    hp = project.job(group[0].id).params
    mine_a = attempts_of(group)                          # (the submission the caller read: what is written into)
    if hp.get("cluster_attempt") != mine_a[group[0].id]:
        return False                                     # (submitted again since: its poll takes that one in)
    ex = _exit_of(d, hp)
    if ex is None:
        return False                                     # being written, or another run's: next time
    ids = [g.id for g in group]
    head = project.job(group[0].params.get("cluster_head") or group[0].id)
    tail = _tail(cluster_log(head))
    err = ex.get("error") or ("the job ended on the node without finishing" + (f" - end of its log: {tail}" if tail
                                                                                 else ""))
    p = os.path.join(d, "progress.db")
    inf: dict = {}
    mine = _mine_test(d, hp)
    done = ingest(project, ids, p, final=True, error=err, mine=mine, expect=ex.get("copy"), exit_ok=bool(ex.get("ok")),
                  info=inf, attempts=mine_a)
    if done is None and time.time() - _final_unread.setdefault(d, time.time()) < FINAL_READ_S:
        return False                                     # read through a network mount whose cached size cut the
    _final_unread.pop(d, None)                             # fresh copy short, or that still serves the one before:
    if done is None:                                     # again at the next poll; then the copy there as it is
        done = ingest(project, ids, p, final=True, mine=mine, info=inf, attempts=mine_a, error=err if not ex.get("ok") else (
            "the job finished on the node, but the catalog copy read here (cluster/progress.db) is not the one "
            "it ended with: resume or run it again (what is on disk is kept)"))
    if done is None:                                     # no readable copy: the node's word only
        for g in group:                                  # (g as read: _failed leaves a later submission alone)
            if project.job(g.id).status == "running":
                _failed(project, g, "the job finished on the node, but its catalog copy (cluster/progress.db) could not "
                        "be read: resume or run it again (what is on disk is kept)" if ex.get("ok") else err,
                        state="ended")
        done = {}
    else:
        _took(project, ids, "progress.db", p, inf.get("mtime_ns"), attempts=mine_a)
    done = _continue(project, done, log, mine_a)         # fed jobs that ended near the time limit, between rounds:
                                                         # queued again - one new submission goes on
    for jid, st in done.items():
        j = project.job(jid)
        if st == "failed":
            e = project.summary_of(j).get("error") or err
            if why and why not in e:
                e = f"{e} - the cluster: {why}"
                _summary_cas(project, jid, mine_a.get(jid), ("failed",), lambda s, e=e: dict(s, error=e))
            _cas(project, jid, mine_a.get(jid), ("failed",), cluster_error=e)
    _ended(project, done, auto_select, log, ex.get("host", "the cluster"))
    return True


def _continue(project: Project, done: dict, log=print, attempts: dict | None = None) -> dict:
    """The jobs of a submission that ended near its time limit (exit.json walltime): each fed job that ended there
    between rounds was queued again as itself on the node (scheduler._run_job on TimeUp; ingest took that status in) -
    what it did is in the catalog (a movie job skips the movies it has, continuous 2D goes on from its last round's
    classes, a continuous refinement from its best round) - so the queue submits them again, together (a movie chain
    in one submission): one new submission per submission that ended. Returns `done` less them."""
    back = [jid for jid, st in done.items() if st == "queued"]
    for jid in back:
        g = project.job(jid)
        _cas(project, g.id, (attempts or attempts_of([g])).get(jid), ("queued",), cluster_state="ended", cluster_where="")
    if back:
        log(f"[cluster] {', '.join(project.job(i).name for i in back)}: near the cluster job's time limit - queued "
            "again, to go on in one new submission")
    return {k: v for k, v in done.items() if k not in back}


def _ended(project: Project, done: dict, auto_select: bool, log=print, where: str = ""):
    """Jobs whose cluster run ingest() concluded: logged; a finished classification gets its waiting Select (auto_select);
    a catalog backup (catalogdb.after_job)."""
    for jid, st in done.items():
        j = project.job(jid)
        log(f"[cluster] {j.name} {st}" + (f" on {where}" if where else " (its cluster job goes on with the next)"))
        if st == "finished" and auto_select:
            from .scheduler import AUTO_SELECT, _has_select, waiting_select
            from .project import has_classes
            if (j.type in AUTO_SELECT or (j.type == "InitialModel" and has_classes(j))) and not _has_select(project, j):
                waiting_select(project, j)
    if done:
        from . import catalogdb
        catalogdb.after_job(project.root)


def poll(project: Project, force: bool = False, log=print, auto_select: bool = False) -> dict:
    """Follow the project's jobs on clusters (cheap when there are none; the cluster itself is asked at most every
    lane's poll_s): take in their progress and results, update their queue state, fail the ones the cluster lost,
    follow again the ones marked failed while the cluster still ran them (_detached). One process at a time
    (_lease). Returns {job name: state text}."""
    with project.batch(summaries=False):           # (one catalog connection for the lookups)
        groups = _groups(project)
        det = _detached(project)
        stopped = _stopped_unrecorded(project)
    if not groups and not det and not stopped:
        return {}
    with _lock, _following(project) as mine:
        if not mine or not _lease(project):
            return {}
        if stopped:                                # stopped with no cluster id recorded: its cluster job cancelled
            _reconcile_stopped(project, stopped, force, log)
        return _poll(project, groups, det, force, log, auto_select) if groups or det else {}


@contextlib.contextmanager
def _following(project: Project):
    """True while this process holds <root>/.cluster_follower.lock (flock, not waited for), with the lease's read,
    check and write and the whole poll under it. Without it two processes that both read a missing or expired lease
    both followed, and a poll lasting longer than LEASE_S let another process start beside it - both could resubmit a
    stuck part or finish a job. (A process on another host: the lease's time alone, as before - flock over a network
    file system is not relied on; a read-only folder or a file system without locks: the lease
    alone.)"""
    from . import flocks as fcntl
    try:
        fd = os.open(os.path.join(project.root, ".cluster_follower.lock"), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        yield True
        return
    try:
        import errno
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                yield False                        # another process follows them now
                return                             # (any other error - no locks on this file system: the lease
        yield True                                 # alone, as before, never "nobody follows")
    finally:
        os.close(fd)


def _signalled_early(d: str, st: dict, now: float, hp: dict | None = None) -> bool:
    """The node runner ended on a signal (exit.json: "sent SIGTERM") and the cluster still lists its job as running:
    the scheduler's reason (time limit, out of memory, cancelled) comes once it has ended - wait for it, up to
    GRACE_S from when this process first saw that exit.json (not its "time": the node's clock - the cluster's nodes, login
    node and file system were up to ~2 min apart)."""
    if (st or {}).get("state") not in LIVE_STATES:
        return False
    p = os.path.join(d, "exit.json")
    ex = _exit_of(d, hp) if hp is not None else _read_json(p)
    if ex is None:
        return False
    if ex.get("ok") or "was sent SIG" not in str(ex.get("error")):
        return False
    first = _exit_seen.setdefault((p, str(ex.get("time"))), now)
    return now - first < GRACE_S


_exit_seen: dict = {}       # (exit.json, its time) -> when this process first saw it (_signalled_early)


def _row_time(project: Project, job_id: int) -> float:
    """When the job's catalog row was last written (a job claimed by a version that recorded no submission time: its
    age then counts from its claim - read as "now", it never reached SUBMIT_TIMEOUT_S)."""
    try:
        with project._db() as c:
            r = c.execute("SELECT updated FROM jobs WHERE id=?", (int(job_id),)).fetchone()
        return float(r[0] or 0) if r else 0.0
    except (sqlite3.Error, TypeError, ValueError):
        return 0.0


def _started_by_part(head: Job, hp: dict) -> dict:
    """{part (None: the one cluster job of a submission not in parts): cluster id} as the node runners of this
    submission recorded them (started.json of cluster/ and of each part), this attempt's only: what Stop cancels
    when no id was recorded here."""
    top = cluster_dir(head)
    dirs = [(None, top)] + [(int(n[4:]), os.path.join(top, n))
                            for n in sorted(os.listdir(top) if os.path.isdir(top) else []) if re.fullmatch(r"part\d+", n)]
    exp = str(_expected(hp) or "").split(".")[0]
    prev = {str(x) for x in hp.get("cluster_prev") or []}
    out = {}
    for k, d in dirs:
        st = _read_json(os.path.join(d, "started.json")) or {}
        cid = st.get("cluster_id")
        if not cid or str(cid) in prev or not exp or str(st.get("attempt") or "").split(".")[0] != exp:
            continue
        out[k] = str(cid)
    return out


def _started_id(d: str, hp: dict) -> str | None:
    """The cluster job id the node runner of this submission recorded in started.json (one cluster job, not parts;
    not an earlier run's file: not the id of the run before, and started after this submission give or take the
    nodes' clocks - CLOCK_SKEW_S)."""
    if hp.get("cluster_ids") is not None or hp.get("cluster_parts"):
        return None
    try:
        with open(os.path.join(d, "started.json"), encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        return None
    if not s.get("cluster_id") or str(s["cluster_id"]) in [str(x) for x in hp.get("cluster_prev") or []] \
            or float(s.get("time") or 0) < float(hp.get("cluster_submitted") or 0) - CLOCK_SKEW_S \
            or (s.get("attempt") and str(s["attempt"]) != _expected(hp)):
        return None
    return str(s["cluster_id"])


def node_code_roots(project: Project, job: Job) -> list[str | None]:
    """The code folders the nodes of a running cluster submission imported Celeris from, as this machine sees them
    (the lane's path_map taken back): one per started node runner (the submission's started.json, or each part's);
    None for a node runner that did not record it (started by an older version). [] while none has started (a job
    still pending imports whatever is on disk when it starts). For selfupdate's automatic update: a node that runs
    this dashboard's own checkout would read new code in its lazy imports."""
    p = job.params or {}
    head = project.job(int(p.get("cluster_head") or job.id))
    hp = head.params or {}
    top = cluster_dir(head)
    dirs = [top] + sorted(os.path.join(top, n) for n in (os.listdir(top) if os.path.isdir(top) else [])
                          if re.fullmatch(r"part\d+", n))
    pairs = _lane_pairs(project, hp)
    out = []
    for d in dirs:
        try:
            with open(os.path.join(d, "started.json"), encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, ValueError):
            continue
        if float(s.get("time") or 0) < float(hp.get("cluster_submitted") or 0) - CLOCK_SKEW_S \
                or (s.get("attempt") and str(s["attempt"]).split(".")[0] != str(_expected(hp) or "").split(".")[0]):
            continue                                # (an earlier submission's node)
        r = s.get("celeris_root")
        out.append(map_paths(r, pairs) if r else None)
    return out


def _still_running(head: Job, states: dict | None) -> list[dict]:
    """The states of the head's cluster jobs the cluster lists as pending / running - not a part that has written its
    exit.json (the scheduler lists a job running until its process has exited, a moment after that)."""
    hp = head.params
    parts = hp.get("cluster_ids") is not None
    out = []
    for k, c in enumerate(_cids(head)):
        s = (states or {}).get(c)
        if s and s.get("state") in LIVE_STATES and not (parts and _exit_of(part_dir(head, k), hp, k) is not None):
            out.append(s)
    return out


def _cids(head: Job) -> list[str]:
    hp = head.params
    return [str(x) for x in (hp.get("cluster_ids") or [hp.get("cluster_id")]) if x]


def _poll(project, groups, det, force, log, auto_select):
    cfg = lanes.load(project)
    now = time.time()
    by_lane = {}
    for hid, g in list(groups.items()) + list(det.items()):
        by_lane.setdefault(g[0].params.get("cluster_lane"), []).append(hid)
    out = {}
    for name, hids in by_lane.items():
        lane = cfg.get(name)
        key = (project.root, name)
        due = force or lane is None or now - _asked.get(key, 0) >= max(5, int((lane or {}).get("poll_s") or 30))
        states, note = None, ""
        if due and lane is not None:
            ids = [c for h in hids for c in _cids((groups.get(h) or det.get(h))[0])]
            _asked[key] = now
            try:
                states = lanes.status(lane, ids)
                _states[key] = states
            except lanes.LaneError as e:
                note = str(e)
        follow = [h for h in hids if h in groups]
        for hid in [h for h in hids if h in det]:          # marked failed while not over on the cluster
            group = det[hid]
            head = project.job(hid)
            d = cluster_dir(head)
            if not head.params.get("cluster_id"):           # failed with its submission's answer lost ("unknown")
                sid = _started_id(d, head.params)
                if sid is None:
                    continue
                for g in group:                             # it started after all: its node names its cluster job
                    _cas(project, g.id, g.params.get("cluster_attempt"), (g.status,), cluster_id=sid, cluster_submit_unknown=None)
                groups[hid] = _reattach(project, [project.job(g.id) for g in group],
                                        f"its node reports it as cluster job {sid}", log) or group
                follow.append(hid)
                continue
            live = _still_running(head, states)
            if _exit_of(d, head.params) is not None:
                why = "its cluster job ended and reported back"
            elif live:
                why = f"the cluster still runs it ({lanes.describe_state(lane, live[0])})"
            else:
                why = ""
            if why:
                groups[hid] = _reattach(project, group, why, log, live[0] if live else None) or group
                follow.append(hid)
            elif states is not None and any(project.job(g.id).params.get("cluster_state") in LIVE_STATES
                                            for g in group):
                for g in group:                             # (not listed, no exit.json: lost - watched a while)
                    a = g.params.get("cluster_attempt")     # (as read: the submission the cluster was asked about)
                    salvage(project, g, log, attempt=a)
                    if not _cas(project, g.id, a, (g.status,), cluster_state="lost", cluster_lost=now):
                        continue
                    e = g.params.get("cluster_error") or f"cluster job {g.params.get('cluster_id')} ended without " \
                                                         "reporting back"
                    _summary_cas(project, g.id, a, (g.status,), lambda s, e=e: s if s.get("error") else dict(s, error=e))
        for hid in follow:
            was = attempts_of(groups[hid])                  # (as read when the cluster was asked)
            group = [project.job(g.id) for g in groups[hid]]
            group = [g for g in group if g.params.get("cluster_attempt") == was[g.id]]
            if not group:                                   # submitted again since: what the cluster said is about
                continue                                    # the submission before - followed at the next poll
            group = [g for g in group if g.status == "running"] or group
            head = project.job(hid)
            d = cluster_dir(head)
            hp = head.params
            if head.status != "running" and group[0].status == "running":   # (the head finished before the rest of its
                hp = dict(hp, **{k: v for k, v in group[0].params.items()   # chain: ingest(early) - its run's keys
                                 if k.startswith("cluster_")})              # are the members still running)
            cid = hp.get("cluster_id")
            if not cid:                                     # being submitted (or the submission was cut off)
                sid = _started_id(d, hp)
                if sid:                                     # submitted, its id never recorded: the node says it
                    _note(project, group, dict(cluster_id=sid, cluster_state="running", cluster_where=""))
                    log(f"[cluster] {head.name}: its submission was cut off before its id was recorded; the node "
                        f"runs it as cluster job {sid}: followed")
                    continue
                lost = hp.get("cluster_submit_unknown")     # its submit command's answer was lost (submit)
                age = now - float(hp.get("cluster_submitted") or _row_time(project, group[0].id) or now)
                if lane is not None and due:                # asked by name, as often as the lane is asked - also a
                    ids = _named(project, lane, head)       # submission cut off before its id was recorded (it may
                    if ids:                                 # pend there longer than SUBMIT_TIMEOUT_S)
                        _note(project, group, dict(cluster_id=_newest(ids), cluster_state="pending",
                                                   cluster_submit_unknown=None, cluster_where=""))
                        log(f"[cluster] {head.name}: " + ("the answer of its submission was lost" if lost else
                                                          "its submission was cut off before its id was recorded")
                            + f"; the cluster lists it as job {_newest(ids)}: followed")
                        continue
                    if lost and ids is not None and age > FIND_SETTLE_S:
                        _fail(project, group, f"not submitted to {lane['name']}: {lost} - and the cluster lists no job "
                                              f"named {_name_of(project, head)}", log, state="failed")
                        continue
                if age > SUBMIT_TIMEOUT_S and lost:
                    _fail(project, group, f"{lost} - and nothing reported from a node within "
                                          f"{SUBMIT_TIMEOUT_S / 60:.0f} min. The cluster may still hold it in its queue: "
                                          f"look there for a job named {_name_of(project, head)} and "
                                          "cancel it before running this job again (if it starts meanwhile, it is "
                                          "followed again)", log, state="unknown")
                elif age > SUBMIT_TIMEOUT_S:
                    _fail(project, group, "the submission did not finish (the dashboard stopped while submitting?): "
                                          "if a cluster job of it runs, cancel it there; then run the job again", log,
                          state="failed")
                continue
            if _exit_of(d, hp) is not None:              # (this submission's: _mine)
                st = (states or {}).get(str(cid)) or {}
                if _signalled_early(d, st, now, hp):       # the cluster's reason (time limit ...) a moment later
                    out[head.name] = "ending"
                    continue
                if _finish(project, group, d, auto_select, log, why=st.get("reason") or ""):
                    out[head.name] = "ended"
                    continue
            if hp.get("cluster_ids"):              # a movie chain in parts
                if lane is not None:
                    out[head.name] = _poll_parts(project, lane, group, head, states, note, now, log)
                    continue
            p = os.path.join(d, "progress.db")
            try:
                m = os.stat(p).st_mtime_ns
            except OSError:
                m = None
            if m is not None and _seen.get(p) != m:
                inf: dict = {}
                at = attempts_of(group)
                done = ingest(project, [g.id for g in group], p, early=True, mine=_mine_test(d, hp), info=inf,
                              attempts=at)
                if done is not None:
                    _seen[p] = m
                    _took(project, [g.id for g in group], "progress.db", p, inf.get("mtime_ns"), attempts=at)
                    _ended(project, done, auto_select, log, "")
                    for jid, st_ in done.items():       # (its reason kept where only this machine writes: cluster_error)
                        if st_ == "failed":
                            fj = project.job(jid)
                            _cas(project, jid, at.get(jid), ("failed",), cluster_error=project.summary_of(fj).get("error")
                                 or "the job ended on the node without finishing")
                    group = [project.job(g.id) for g in group]
                    group = [g for g in group if g.status == "running"]
                    if not group:                       # (every job of it ended: exit.json comes next)
                        out[head.name] = "ending"
                        continue
            if lane is None:
                _fail(project, group, f"the lane {name!r} is no longer configured: cluster job {cid} is not followed"
                                      f" (cancel it there if it still runs)", log)
                continue
            try:                                    # a job fed while it runs: what is new for it (the inbox)
                feed(project, head, group, lane)
            except Exception as e:                  # noqa: BLE001 - followed all the same; the next poll tries again
                log(f"[cluster] {head.name}: inbox not written ({type(e).__name__}: {e})")
            if states is None:
                if note:
                    _note(project, group, dict(cluster_note=note))
                out[head.name] = hp.get("cluster_where", "")
                continue
            st = states.get(str(cid))
            if st and st["state"] in LIVE_STATES:
                text = lanes.describe_state(lane, st)
                per = {}
                if st["state"] == "running" and not _started(d, hp):
                    stuck = _stuck(project, lane, group, head, st, [d], now, log)
                    if stuck in ("resubmitted", "failed"):
                        out[head.name] = stuck
                        continue
                    text += stuck
                elif st["state"] == "running":       # each job its own line (its run log); the node's GPUs belong to
                    cur = set(_current(project, group))   # the jobs it runs now, not to the ones waiting in the pack
                    per = {g.id: dict(cluster_where=text + _doing(project, [g], d, gpus=g.id in cur)) for g in group}
                    if cur:
                        text = per.get(min(cur), {}).get("cluster_where", text)
                _note(project, group, dict(cluster_state=st["state"], cluster_where=text, cluster_note="",
                                           cluster_gone=None), per)
                out[head.name] = text
                continue
            # ended (done / failed) or no longer listed: its exit.json may still be on its way (NFS attribute caches)
            why = (st or {}).get("reason") or ("ended without reporting back (no cluster/exit.json: was the project "
                                               "folder visible on the node at the same path?)" if st else
                                               "the cluster no longer lists it")
            gone = hp.get("cluster_gone")
            if gone is None:
                _note(project, group, dict(cluster_gone=now, cluster_why=why))
                out[head.name] = "ending"
            elif now - float(gone) >= GRACE_S or ((st or {}).get("state") == "failed" and now - float(gone) >= 20):
                if _exit_of(d, hp) is None:
                    _fail(project, group, f"cluster job {cid} {why}{_drop_held(lane, cid, st)}", log)
                    out[head.name] = "failed"
    return out


def _drop_held(lane, cid, st) -> str:
    """A job the cluster still holds in an error state (SGE Eqw: lanes' "held") is deleted there before it is failed
    here: left in the queue it could be released later and run beside a new run of the job, in the same folder.
    Returns the text the failure adds (the cluster's reason first: it is gone with the job)."""
    if not (st or {}).get("held") or lane is None:
        return ""
    said = lanes.held_reason(lane, str(cid))
    said = f" ({said})" if said else ""
    try:
        lanes.cancel(lane, str(cid))
        return f"{said}; deleted from the cluster's queue"
    except lanes.LaneError as e:
        return f"{said}; it could not be deleted from the cluster's queue ({e}): delete it there before running this job again"


def _poll_parts(project, lane, group, head, states, note, now, log) -> str:
    """One poll of a movie chain split into parts (cluster_ids): each part's progress taken in (its movies' rows).
    The part that ends last finishes the jobs on its node and writes the chain's exit.json (poll then takes it in).
    A part that failed - or that the cluster lost - does not stop the others: when every part has ended, the chain
    fails with its reason, and what the parts did is kept (run it again: only the movies not done are read)."""
    hp = head.params
    ids = [g.id for g in group]
    cids = [str(c) for c in hp["cluster_ids"]]
    bad, ended, bad_logs, lost = [], 0, [], False
    for k, cid in enumerate(cids):
        pd = part_dir(head, k)
        p = os.path.join(pd, "progress.db")
        try:
            m = os.stat(p).st_mtime_ns
        except OSError:
            m = None
        if m is not None and _seen.get(p) != m:
            try:
                with open(os.path.join(pd, "movies.json"), encoding="utf-8") as f:
                    mv = json.load(f)["movies"]
            except (OSError, ValueError, KeyError):
                mv = None
            inf: dict = {}
            at = attempts_of(group)
            if mv is not None and ingest(project, ids, p, movies=mv, mine=_mine_test(pd, hp, k), info=inf,
                                         attempts=at) is not None:
                _seen[p] = m
                _took(project, ids, f"part{k:02d}/progress.db", p, inf.get("mtime_ns"), attempts=at)
        ex = _exit_of(pd, hp, k)
        if ex is not None:
            ended += 1
            if not ex.get("ok"):
                bad.append(f"part {k + 1} of {len(cids)} (cluster job {cid}) failed on {ex.get('host', 'its node')}: "
                           f"{ex.get('error') or 'failed'}")
                bad_logs.append(cluster_log(head, k))
            continue
        st = (states or {}).get(cid)
        gone_parts = hp.get("cluster_gone_parts") or {}
        gone = gone_parts.get(cid)
        if states is None:                                  # the cluster was not asked this time: nothing is known
            continue
        if st and st["state"] in ("pending", "running"):    # (listed again: a query that missed it, requeued)
            if gone is not None:
                _note(project, group, dict(cluster_gone_parts={c: t for c, t in gone_parts.items() if c != cid}))
                hp = project.job(head.id).params
            continue
        if gone is None:
            _note(project, group, dict(cluster_gone_parts=dict(gone_parts, **{cid: now})))
            hp = project.job(head.id).params
            continue
        if now - float(gone) >= GRACE_S or ((st or {}).get("state") == "failed" and now - float(gone) >= min(GRACE_S, 20)):
            ended += 1
            why = (st or {}).get("reason") or ("ended without reporting back" if st else "the cluster no longer lists it")
            bad.append(f"part {k + 1} of {len(cids)}: cluster job {cid} {why}{_drop_held(lane, cid, st)}")
            bad_logs.append(cluster_log(head, k))
            lost = True
    if bad and ended == len(cids):          # concluded: "lost" (watched for a late exit.json) only when a part vanished
        _fail(project, group, "; ".join(bad) + " (what the other parts did is kept: Resume does the rest)",
              log, logs=bad_logs, state="lost" if lost else "failed")
        return "failed"
    if not bad and ended == len(cids):      # every part ended well and none finished the jobs: the last two ended
        since = hp.get("cluster_parts_ended")        # together and neither saw the other's done.json (network mount)
        if since is None:
            _note(project, group, dict(cluster_parts_ended=now))
        elif now - float(since) >= GRACE_S and _exit_of(cluster_dir(head), hp) is None:
            _fail(project, group, "every part ended, but none finished the jobs (nothing is lost: run the job again "
                                  "to finish it)", log)
            return "failed"
    if bad and not hp.get("cluster_part_failed"):
        _note(project, group, dict(cluster_part_failed=bad[0]))
        log(f"[cluster] {head.name}: {bad[0]}; the other parts go on")
    if states is None:
        if note:
            _note(project, group, dict(cluster_note=note))
        return hp.get("cluster_where", "")
    run = [states[c].get("where") or "?" for c in cids if (states.get(c) or {}).get("state") == "running"]
    pend = sum((states.get(c) or {}).get("state") == "pending" for c in cids)
    text = ", ".join(x for x in (f"{len(run)} of {len(cids)} parts running on {', '.join(sorted(set(run)))}"
                                 if run else "", f"{pend} pending" if pend else "", f"{ended} ended" if ended else "",
                                 f"{len(bad)} failed" if bad else "") if x) or "ending"
    text += _movies_done(project, group)
    late = [k for k, c in enumerate(cids) if (states.get(c) or {}).get("state") == "running"
            and not _started(part_dir(head, k), hp, k)]
    if late:                                         # each part's own time: one dispatched hours after the first is not
        old = project.job(head.id).params.get("cluster_late_parts") or {}     # stuck the moment it is seen running
        since = {cids[k]: float(old.get(cids[k], now)) for k in late}
        _note(project, group, dict(cluster_late_parts=since))
        since = {cids[k]: _quiet_since(project, group, head, [(cids[k], cluster_log(head, k))], since[cids[k]], now)
                 for k in late}
        over = [k for k in late if now - since[cids[k]] >= stuck_s(lane)]
        if over:
            # the other parts not started on the same node go with them, as that node is left out now: parts dispatched
            # there a poll apart were sent again one at a time, each a resubmission of its own (stuck_resubmits 2 for
            # one stuck node, and MAX_RESUBMIT reached by it alone)
            nodes = {lanes.host_of(states[cids[k]].get("where")) for k in over} - {""}
            over = sorted(set(over) | {k for k in late if lanes.host_of(states[cids[k]].get("where")) in nodes})
            st_ = _stuck(project, lane, group, head, None, [part_dir(head, k) for k in over], now, log,
                         parts=[(k, cids[k], states[cids[k]]) for k in over], since=min(since[cids[k]] for k in over))
            if st_ == "failed":                      # (kept to nodes all left out now: every part cancelled)
                return st_
            text += st_
    _note(project, group, dict(cluster_state="running" if run or ended else "pending", cluster_where=text,
                               cluster_note=""))
    return text


def _movies_done(project: Project, group: list[Job]) -> str:
    """" · 1,234 of 5,046 micrographs" for a movie chain on the cluster: the last job of the chain's rows taken in so
    far, of its Import's movies."""
    from .project import PER_MOVIE
    j = group[-1]
    t = PER_MOVIE.get(j.type)
    imp = project.ancestor(j, "Import") if t else None
    if imp is None:
        return ""
    with project._db() as c:
        k = int(c.execute(f"SELECT COUNT(DISTINCT movie_id) FROM {t} WHERE job_id=?", (j.id,)).fetchone()[0])
    n = len(project.movies(imp))
    return f" · {k:,} of {n:,} micrographs" if n else ""


STUCK_S = 300.0             # (a lane's stuck_s, default this) the scheduler says running, the node runner has not
                            # begun (no started.json) and the job's log has not grown this long: the node is taken for
                            # broken (seen on an LSF cluster: jobs "running" for 40 min with one process, "Not yet
                            # started" in bpeek, no output). A log that grows is a node at work: on one GPFS cluster the
                            # setup lines' first import of a ROCm torch from a cold 17 GB environment took 260 s
                            # (12 GB read) before it printed, started.json came at 389 s: 2 healthy nodes left out
MAX_RESUBMIT = 2            # a stuck job is submitted again without that node at most this often


def stuck_s(lane: dict | None) -> float:
    """How long a job may be "running" on a node with no started.json and no growth of its log (lanes: stuck_s)."""
    try:
        v = float((lane or {}).get("stuck_s") or 0)
    except (TypeError, ValueError):
        v = 0.0
    return v if v > 0 else STUCK_S


def _quiet_since(project, group, head, logs, since: float, now: float) -> float:
    """The later of since and the last poll that saw a log of logs [(cluster id, path)] change size: a job whose node
    prints its setup lines (or a slow first import that ends in a line) is at work, not stuck. A log is a single
    attempt's (_submit_script keeps the previous one as .1), so the first sight of one with output counts as a change."""
    seen = dict(project.job(head.id).params.get("cluster_log_seen") or {})
    last, changed = float(since), False
    for cid, path in logs:
        try:
            size = os.path.getsize(path)
        except OSError:
            size = -1
        old = seen.get(cid)
        if old is None or int(old[0]) != size:
            seen[cid] = [size, now]
            changed = True
            if size > 0 or old is not None:
                last = max(last, now)
        else:
            last = max(last, float(old[1]) if int(old[0]) > 0 else last)
    if changed:
        _note(project, group, dict(cluster_log_seen=seen))
    return last


def _stuck(project, lane, group, head, st, dirs, now, log, parts=None, since=None) -> str:
    """A cluster job (or parts of one) running on a node that never started it: after stuck_s(lane) without a
    started.json or any growth of its log (_quiet_since) the node goes on the
    lane's avoid list (lanes.avoid_host) and the job is cancelled and submitted again without it (at most
    MAX_RESUBMIT times; then it only says so); a job kept to chosen nodes goes again to those not left out
    (lanes.asked_hosts), and one whose chosen nodes are all left out now (always so for a job kept to one node) is
    cancelled and failed, saying to choose other nodes. Returns the text for its state, "resubmitted" or "failed".
    since: when the parts were first seen so (default: the job's cluster_running_since)."""
    hp = project.job(head.id).params
    since = hp.get("cluster_running_since") if since is None else since
    if since is None:
        _note(project, group, dict(cluster_running_since=now))
        _quiet_since(project, group, head, [(str(hp.get("cluster_id")), cluster_log(head))], now, now)
        return ""
    if parts is None:
        since = _quiet_since(project, group, head, [(str(hp.get("cluster_id")), cluster_log(head))], float(since), now)
    waited = now - float(since)
    if waited < stuck_s(lane):
        return ""
    stuck = parts or [(None, str(hp.get("cluster_id")), st)]
    hosts = sorted({lanes.host_of((x or {}).get("where")) for _, _, x in stuck} - {""})
    quiet = f"no output for {waited:.0f} s"
    for h in hosts:
        if h not in {a.get("host") for a in lane.get("avoid_hosts") or []}:
            try:
                lanes.avoid_host(project, lane["name"], h, why=f"{head.name} was dispatched there: not started, "
                                 f"{quiet}", job=head.name)
                log(f"[cluster] {lane['name']}: node {h} left out of its submissions ({head.name} not started there, "
                    f"{quiet})")
            except lanes.LaneError:
                pass
    n = int(hp.get("stuck_resubmits") or 0)
    where = (f"dispatched to {', '.join(hosts) or 'a node'}: not started and {quiet} (no cluster/started.json, the "
             f"cluster log unchanged; the lane's stuck_s is {stuck_s(lane):.0f} s)")
    try:
        lane = lanes.resolved(project, head.params["lane"])     # (with the node left out now)
    except lanes.LaneError as e:                   # (its nodes or the lane changed since: never raise out of a poll -
        for cid in [str(x) for x in (hp.get("cluster_ids") or [hp.get("cluster_id")]) if x]:   # the project's other
            try:                                   # cluster jobs would no longer be followed)
                lanes.cancel(lane, cid)
            except lanes.LaneError:
                pass
        _fail(project, group, f"{where}; not submitted again: {e}", log, state="failed")
        return "failed"
    pinned = lanes.hosts_all_avoided(lane)
    if pinned:                                     # kept to nodes that are all left out now: sent back, it would sit on
        one = len(pinned) == 1                     # the node it sat on - failed, saying what to do
        for cid in [str(x) for x in (hp.get("cluster_ids") or [hp.get("cluster_id")]) if x]:
            try:                                   # (every part: the job ends here)
                lanes.cancel(lane, cid)
            except lanes.LaneError:
                pass
        _fail(project, group, f"{where}; not submitted again: it may run only on {', '.join(pinned)}, "
                              f"{'which is' if one else 'all of them'} on the list of nodes left out of {lane['name']} "
                              f"now - choose other nodes (Nodes, under Run on) and run it again, or take "
                              f"{'it' if one else 'them'} off the list (Use again on Compute & storage) once "
                              f"{'it works' if one else 'they work'} again", log, state="failed")
        return "failed"
    if n >= MAX_RESUBMIT:
        return f"; {where}; submitted again {n} times already - stop it, or leave more nodes out"
    chosen = lanes.parse_hosts(lane.get("hosts"))
    again = (f"on {', '.join(lanes.asked_hosts(lane))}" if chosen       # (what is actually asked for)
             else f"without {', '.join(hosts) or 'it'}")
    if parts and cap_room(project, lane) < len(parts):     # (the job alone is queued again: submit() waits for room)
        return f"; {where}; not submitted again: the lane's daily limit of submissions (max_submits_day) is reached"
    if parts:
        ids = list(hp["cluster_ids"])
        chain = [project.job(c) for c in hp.get("cluster_chain") or [head.id]]
        pa = dict(hp.get("cluster_part_attempts") or {})      # (each part again under an attempt of its own: the
        base = str(hp.get("cluster_attempt") or "")           # cancelled one may still start late there - _mine)
        sent: list = []
        for k, cid, _ in parts:
            att = f"{base}.{new_attempt()[:6]}" if base else None
            try:                                      # (before the cancel: the old runner, should it start, ends)
                _write_part_attempt(part_dir(head, k), att)
            except OSError as e:
                return f"; {where}; could not submit it again: {e}"
            if att:                                   # (the params never disagree with attempt.json)
                pa[str(k)] = att
                _note(project, group, dict(cluster_part_attempts=dict(pa)))
            try:
                lanes.cancel(lane, cid)
            except lanes.LaneError:
                pass
            if not _in_submission(project, group, base or None):
                return f"; {where}; not submitted again: stopped meanwhile"
            sent.append(k)
            try:
                ids[k] = _submit_script(project, lane, head, chain, k, att)
            except lanes.LaneUnknown as e:
                # the answer was lost and the cluster cannot be asked by name: it may hold the part's new job, with
                # no id here to follow or cancel. The part gets another attempt id, so that job, when it starts, is
                # not the part's current one and ends at once (it ran beside the next resubmission, into one folder)
                void = f"{base}.{new_attempt()[:6]}" if base else None
                with contextlib.suppress(OSError):
                    _write_part_attempt(part_dir(head, k), void)
                if void:
                    pa[str(k)] = void
                    _note(project, group, dict(cluster_part_attempts=dict(pa)))
                return (f"; {where}; could not submit it again: {e} (a job of that submission named "
                        f"{_name_of(project, head, k)} ends at once if it starts)")
            except (lanes.LaneError, OSError) as e:
                return f"; {where}; could not submit it again: {e}"
        if not _note(project, group, dict(cluster_ids=ids, cluster_id=ids[0], cluster_running_since=None,
                                          stuck_resubmits=n + 1, cluster_part_attempts=pa,
                                          cluster_prev=[str(x) for x in hp.get("cluster_prev") or []] +
                                          [cid for _, cid, _ in parts])):
            for k in sent:                         # stopped (or run again) while the parts were sent: their new jobs
                try:                               # have no record here to follow or stop them by - cancelled now
                    lanes.cancel(lane, str(ids[k]))
                except lanes.LaneError as e:
                    log(f"[cluster] {head.name}: part {k + 1} was submitted again as {ids[k]} while the job was "
                        f"stopped: cancel it there ({e})")
            return f"; {where}; submitted again and cancelled: the job was stopped meanwhile"
        log(f"[cluster] {head.name}: part{'s' if len(parts) > 1 else ''} {', '.join(str(k + 1) for k, _, _ in parts)} "
            f"{where}: submitted again {again}")
        return f"; {len(parts)} part{'s' if len(parts) > 1 else ''} {where}: submitted again {again}"
    try:
        lanes.cancel(lane, str(hp.get("cluster_id")))
    except lanes.LaneError:
        pass
    for g in group:                                   # queued again (lane kept): submit_ready sends it without the node
        a = g.params.get("cluster_attempt")           # (as read: one stopped, or submitted again, meanwhile stays)
        with project._db() as c:
            _begin_immediate(c)                       # (read and written under the write lock: the row as it is now)
            r = c.execute("SELECT params, status FROM jobs WHERE id=?", (g.id,)).fetchone()
            cur = json.loads(r[0] or "{}") if r else {}
            if r is None or r[1] != "running" or cur.get("cluster_attempt") != a:
                continue
            keep = {k: v for k, v in cur.items() if not k.startswith("cluster_")}
            keep.update(stuck_resubmits=n + 1, stuck_last=where, run_device="",     # (its id an earlier run's: _mine)
                        cluster_prev=[str(x) for x in cur.get("cluster_prev") or []] + [str(hp.get("cluster_id"))])
            keep = _keep_marks(keep, cur)             # (the catalog's reservation as it is)
            c.execute("UPDATE jobs SET params=?, status='queued', updated=? WHERE id=? AND status='running'",
                      (json.dumps(keep, default=str), time.time(), g.id))
        project._write_job_json(project.job(g.id))
    log(f"[cluster] {head.name}: {where}: cancelled, submitted again {again}")
    return "resubmitted"


def _doing(project, group, d, gpus: bool = True) -> str:
    """" · <its last log line> · GPUs 95 %" for a cluster job that runs: the newest run log of the jobs given (one
    job: its own - the submission's newest log was another job's line on every job of a pack), the node runner's last
    resource sample (gpus: the job runs now, not one waiting for its turn in the submission)."""
    best = None
    for g in group:
        p = os.path.join(g.path, f"j{g.id:03d}_run.log")
        try:
            m = os.path.getmtime(p)
        except OSError:
            continue
        if best is None or m > best[0]:
            best = (m, p)
    out = ""
    if best is not None:
        try:
            with open(best[1], "rb") as f:
                f.seek(max(0, os.path.getsize(best[1]) - 4096))
                line = [x for x in f.read().decode(errors="replace").splitlines() if x.strip()][-1]
            line = line.split(" ", 3)[-1] if line[:2] == "20" else line       # (no date / time / zone)
            out += " · " + (line[:100] + "…" if len(line) > 100 else line)
        except (OSError, IndexError):
            pass
    try:
        if not gpus:
            raise OSError
        with open(os.path.join(d, "resources.json"), encoding="utf-8") as f:
            gp = (json.load(f).get("samples") or [{}])[-1].get("gpus") or []
        if gp:
            out += f" · GPU{'s' if len(gp) > 1 else ''} {round(sum(g.get('util') or 0 for g in gp) / len(gp))} %"
    except (OSError, ValueError, AttributeError):
        pass
    return out


def _note(project: Project, group: list[Job], kv: dict, per: dict | None = None):
    """kv on the running jobs of a submission (per: {job id: values of that job's own}); a job the node has not
    started yet (_waiting) says so instead of the submission's state."""
    wait = _waiting(project, group) if "cluster_where" in kv else {}
    ok = True                                      # (False: a job of the group was not written - no longer running in
    for g in group:                                # the submission read)
        a = g.params.get("cluster_attempt")        # (as the caller read it)
        g = project.job(g.id)
        kj = dict(kv, **(per or {}).get(g.id, {}))
        kg = dict(kj, cluster_where=wait[g.id], cluster_waiting=True) if g.id in wait else \
            (dict(kj, cluster_waiting=None) if "cluster_where" in kj else kj)
        if g.status == "running" and any(g.params.get(k) != v for k, v in kg.items()):
            # (only while it runs in the submission just read: a Stop, or a new submission, between this read and the
            # write is not written over - the whole parameters were, from this read)
            ok = _cas(project, g.id, a, ("running",), **kg) and ok
        elif g.status != "running" or g.params.get("cluster_attempt") != a:
            ok = False
    return ok


def _waiting(project: Project, group: list[Job]) -> dict:
    """{job id: text} of the jobs of one submission that the node has not started yet: every job is marked running
    when the submission is made (claimed: nothing here starts them), but the node runs them one segment after another
    (segments), so a job after the segment now running waits for it - shown as such, not as "running on node12" (on the cluster,
    eight tomography jobs in one submission all read running from the moment it was made)."""
    if not group:
        return {}
    gp = project.job(group[0].id).params
    chain = [int(x) for x in gp.get("cluster_chain") or []]
    if len(chain) < 2 or gp.get("cluster_ids"):        # one job, or a movie chain in parts (its jobs run together)
        return {}
    segs = segments(project, chain)
    now = _now_segment(project, segs)
    if now is None:
        return {}
    first = project.job(segs[now][0]).name
    cid = gp.get("cluster_id")
    return {c: f"waiting for {first} in the same cluster job" + (f" {cid}" if cid else "")
            for sg in segs[now + 1:] for c in sg}


def _now_segment(project: Project, segs: list[list[int]]) -> int | None:
    """The segment of a submission the node runs now, as this machine knows it: the first with a job still running
    here (the ones before it finished or failed - ingest early takes both in while the submission goes on)."""
    return next((k for k, sg in enumerate(segs) if any(project.job(c).status == "running" for c in sg)), None)


def _current(project: Project, group: list[Job]) -> list[int]:
    """The ids of a submission's jobs that its node runs now (every running one for a single job or a movie chain in
    parts)."""
    if not group:
        return []
    gp = project.job(group[0].id).params
    chain = [int(x) for x in gp.get("cluster_chain") or []]
    if len(chain) < 2 or gp.get("cluster_ids"):
        return [g.id for g in group]
    segs = segments(project, chain)
    now = _now_segment(project, segs)
    return [] if now is None else [c for c in segs[now] if project.job(c).status == "running"]


STOP_UNKNOWN = "cluster_stop_unknown"    # when a job with no cluster id recorded was stopped (the head's parameter)


def _can_find(lane: dict) -> bool:
    """The lane's cluster can be asked for this account's jobs by the submission's name (lanes.find): its kind has
    the command, the lane no submit / status command of its own, and its script template carries {job_name} (one
    with a fixed name, or none, does not name the job as asked for)."""
    return (bool(lanes.FIND.get(lane.get("kind"))) and not lane.get("submit") and not lane.get("status")
            and bool(re.search(r"(?<!\$)\{job_name\}", lanes._raw_template(lane))))


def _stopped_unrecorded(project: Project) -> list[Job]:
    """The jobs stopped with no cluster id recorded whose cluster job is still looked for (STOP_UNKNOWN)."""
    jobs = project.jobs()
    out = []
    for r in jobs[jobs["status"] == "cancelled"].itertuples():
        if f'"{STOP_UNKNOWN}"' not in r.params:
            continue
        j = project.job(int(r.id))
        if stop_unsettled(j):
            out.append(j)
    return out


STOP_UNCONFIRMED = "cluster_stop_unconfirmed"   # the stop's search ended without an answer: what to look for (text)


def stop_unsettled(job: Job) -> bool:
    """Stopped with no cluster id recorded, and what its submission may have left on the cluster is not settled yet
    (poll asks; SUBMIT_TIMEOUT_S at most): nothing runs it again, moves or clears its folder meanwhile. The mark is
    the submission's head's: a job submitted with it is asked through submission_unsettled."""
    p = job.params or {}
    return job.status == "cancelled" and bool(p.get(STOP_UNKNOWN)) and p.get("run_device") == "cluster"


def submission_unsettled(project: Project, job) -> Job | None:
    """The head of the submission this job was in, when that submission was stopped with no cluster id recorded and
    is not settled yet - for the head and for every job submitted with it (a packed chain is one cluster job: a
    member run again alone while that job may still start ran beside it); None otherwise."""
    j = job if isinstance(job, Job) else project.job(job)
    if stop_unsettled(j):
        return j
    p = j.params or {}
    hid = p.get("cluster_head")
    if not hid or int(hid) == j.id or p.get("run_device") != "cluster" or j.status not in ("cancelled", "failed"):
        return None
    try:
        head = project.job(int(hid))
    except KeyError:
        return None
    same = p.get("cluster_attempt") and p.get("cluster_attempt") == head.params.get("cluster_attempt")
    return head if same and stop_unsettled(head) else None


def _cancel_unrecorded(project: Project, head: Job, log=print, now: float | None = None,
                       stopping: bool = False) -> tuple[bool, list[str]]:
    """A job stopped with no cluster id recorded (STOP_UNKNOWN): the cluster job its submission may have left is
    cancelled - per part: an id recorded since, the one its node's started.json names (this attempt's), and the
    unfinished jobs of this account the cluster lists under the part's name. head: the job as the caller read it -
    only that submission is touched: every write here is conditional on it (_cas: the attempt, and stopped - or,
    stopping, still running), so a call that is slow, or was made from an old read, writes nothing into a submission
    made since. Returns (settled, the ids cancelled now). Settled (STOP_UNKNOWN dropped) when
    - every part had a job cancelled (cluster_stopped_parts: parts, not ids - two jobs of one part are one part); or
    - 2 FIND_SETTLE_S passed since the stop with the cluster listing nothing more (or not askable by name): nothing
      of it may start then - Stop removed its catalog copy, without which a node runner ends at once; or
    - SUBMIT_TIMEOUT_S passed and the cluster could still not be asked, or a cancel still fails: given up - the job
      says "stop could not be confirmed" with what to look for (STOP_UNCONFIRMED), and runs again when asked to.
    Never raises for the cluster's answers: a cancel that failed is tried again at the next poll."""
    now = time.time() if now is None else now
    p = head.params
    attempt = p.get("cluster_attempt")
    want = ("running",) if stopping else ("cancelled",)
    cur = project.job(head.id)
    if cur.params.get("cluster_attempt") != attempt or not cur.params.get(STOP_UNKNOWN) or cur.status not in want:
        return True, []
    since = float(p.get(STOP_UNKNOWN) or now)
    try:
        lane = lanes.get(project, p.get("cluster_lane") or (lane_of(head) or {}).get("name"))
    except lanes.LaneError as e:
        if "no compute lane" not in str(e):
            raise
        # the lane is gone: nothing can be asked or cancelled - ended as not confirmed (run again only acknowledged)
        e2 = (f"stopped by the user; the stop could not be confirmed: check the cluster for a job named "
              f"{_name_of(project, head, None, p)} before running again, and cancel it there (its lane "
              f"{p.get('cluster_lane') or ''} is gone)")
        _cas(project, head.id, attempt, want, **{STOP_UNKNOWN: None, STOP_UNCONFIRMED: e2, "cluster_error": e2})
        if not stopping:
            _summary_cas(project, head.id, attempt, want, lambda s: dict(s, error=e2))
        return True, []
    n = int(p.get("cluster_parts") or 0)
    parts = list(range(n)) if n else [None]
    was_ids = [str(x) for x in cur.params.get("cluster_stopped_ids") or []]
    was_parts = [int(x) for x in cur.params.get("cluster_stopped_parts") or []]
    asked, unasked = _can_find(lane), []
    by_part: dict = {k: [] for k in parts}
    rec = _cids(cur)                               # (recorded since: its submission ended while Stop read it without)
    for i, cid in enumerate(rec):
        by_part.setdefault(parts[i] if i < len(parts) else parts[-1], []).append(cid)
    for k, cid in _started_by_part(head, p).items():
        by_part.setdefault(k if k in by_part else parts[0], []).append(cid)
    owed = [str(x) for x in cur.params.get("cluster_uncancelled") or []]   # (sent by its submission, cancel failed)
    by_part[parts[0]] = list(by_part.get(parts[0]) or []) + owed
    if asked:
        for k in parts:
            got = _named(project, lane, head, k, params=p)
            if got is None:
                unasked.append(_name_of(project, head, k, p))
                continue
            by_part[k] += got
    _hook("settle:cancel", job=head.id, attempt=attempt)
    failed, done, done_parts = None, [], []
    for k in parts:
        for i in dict.fromkeys(by_part.get(k) or []):
            if i in was_ids or i in done or lanes._short(i) in was_ids:
                continue
            try:
                lanes.cancel(lane, i)
                done.append(i)
                done_parts.append(0 if k is None else k)
            except lanes.LaneError as e:           # (one the cluster no longer knows has ended: nothing to cancel)
                if lanes._unknown_ids(str(e)):
                    done.append(i)
                    done_parts.append(0 if k is None else k)
                else:
                    failed = failed or e
    if done:
        log(f"[cluster] {head.name} was stopped with no cluster job recorded: cluster job"
            f"{'s' if len(done) > 1 else ''} {', '.join(done)} of it cancelled")
    every = was_ids + [i for i in done if i not in was_ids]
    every_parts = sorted(set(was_parts) | set(done_parts))
    all_parts = len(every_parts) >= max(1, n)
    late = now - since > SUBMIT_TIMEOUT_S
    still = [i for i in owed if i not in every]    # (a job known to be there is never settled by a part count)
    gave_up = late and (bool(unasked) or failed is not None or bool(still))    # (whatever was cancelled: a cancel that
    settled = (failed is None and not still and (all_parts or (not unasked     # still fails after the time ends it)
                                                              and now - since > 2 * FIND_SETTLE_S))) or gave_up
    kv: dict = {}
    if done:
        if owed:
            kv["cluster_uncancelled"] = still
        kv.update(cluster_stopped_ids=every, cluster_stopped_parts=every_parts,
                  cluster_prev=([str(x) for x in cur.params.get("cluster_prev") or []]
                                + [i for i in done if i not in was_ids])[-12:])
    summary = None
    if settled:
        kv[STOP_UNKNOWN] = None
        if every or gave_up:
            e = "stopped by the user" + (f" (cluster job{'s' if len(every) > 1 else ''} {', '.join(every)} cancelled)"
                                         if every else "")
            if gave_up:
                what = (f"a job named {', '.join(unasked)}" if unasked else
                        f"cluster job{'s' if len(by_part) > 1 else ''} "
                        + ", ".join(i for v in by_part.values() for i in v if i not in every))
                why = f"the cluster could not be asked ({failed})" if failed is not None and not unasked else \
                    "the cluster could not be asked by name" if failed is None else f"its cancel failed ({failed})"
                e += (f"; the stop could not be confirmed: check the cluster for {what} before running again, and "
                      f"cancel it there ({why}). One that starts later ends at once")
                kv[STOP_UNCONFIRMED] = e
            kv["cluster_error"] = e
            if not stopping:
                summary = dict(project.summary_of(cur), error=e)
    _hook("settle:write", job=head.id, attempt=attempt)
    if kv and not _cas(project, head.id, attempt, want, **kv):
        return True, done                          # (stopped being this submission's while the cluster was asked)
    if summary is not None:
        _summary_cas(project, head.id, attempt, want, lambda s: dict(s, error=summary.get("error")))
    if failed is not None and not settled:
        log(f"[cluster] {head.name} (stopped, its cluster job not known): {failed}")
    return settled, done


class NeedsAck(ValueError):
    """A step that goes on only when its caller acknowledged a warning (what: the name the acknowledgement carries -
    access.acknowledging, a request's X-Celeris-Acknowledge header, acknowledge=True of the API and MCP)."""
    what = "stop_unconfirmed"


def unconfirmed_stop(project: Project, job) -> str | None:
    """The warning of a job whose stop on the cluster could not be confirmed (STOP_UNCONFIRMED, on the submission's
    head - asked for the head and for every job submitted with it), while it is stopped or failed; None otherwise."""
    j = job if isinstance(job, Job) else project.job(job)
    p = j.params or {}
    if j.status not in ("cancelled", "failed") or p.get("run_device") != "cluster":
        return None
    head = j
    hid = p.get("cluster_head")
    if hid and int(hid) != j.id:
        try:
            head = project.job(int(hid))
        except KeyError:
            return None
        if not p.get("cluster_attempt") or p.get("cluster_attempt") != head.params.get("cluster_attempt"):
            return None
    text = head.params.get(STOP_UNCONFIRMED)
    if not text:
        return None
    ids = [str(x) for x in head.params.get("cluster_stopped_ids") or []]
    return (f"{j.name}: {text}. A cluster job still running there writes into the same folder"
            + (f" (already cancelled: {', '.join(ids)})" if ids else ""))


def need_ack(project: Project, job):
    """Before a job runs again, or its last run is cleared: one whose stop could not be confirmed goes on only with
    the caller's acknowledgement (NeedsAck with the warning otherwise); acknowledged, the mark is dropped."""
    from . import access
    j = job if isinstance(job, Job) else project.job(job)
    text = unconfirmed_stop(project, j)
    if text is None:
        return
    if not access.acknowledged(NeedsAck.what):
        raise NeedsAck(f"{text}. To go on all the same, confirm that the cluster was checked "
                       f"(acknowledge=True in the Python API and MCP)")
    hid = int(j.params.get("cluster_head") or j.id)
    try:
        head = project.job(hid)
    except KeyError:
        return
    if _cas(project, head.id, head.params.get("cluster_attempt"), (head.status,), **{STOP_UNCONFIRMED: None}):
        from . import audit
        audit.record(project, "cluster.stop_acknowledged", j, head=head.name,
                     cluster_ids=[str(x) for x in head.params.get("cluster_stopped_ids") or []])


def settle_stop(project: Project, job, log=print):
    """Before a job stopped with no cluster id recorded - or a job submitted with it - runs again, or its folder is
    cleared or deleted: what the submission left on the cluster is cancelled now; ValueError while that is not settled
    (a submit command may still be on its way: the job of the stopped submission and the new one would run in one
    folder). At most SUBMIT_TIMEOUT_S after the stop: then it is settled as "could not be confirmed"."""
    j = job if isinstance(job, Job) else project.job(job)
    head = submission_unsettled(project, j)
    if head is None:
        return
    try:
        settled = _cancel_unrecorded(project, head, log)[0]
    except lanes.LaneError as e:
        raise ValueError(f"{j.name}: {e} - a cluster job of its stopped submission may still be there: try again in a "
                         f"moment") from None
    if not settled:
        since = float(head.params.get(STOP_UNKNOWN) or 0)
        left = max(1, int(since + 2 * FIND_SETTLE_S - time.time()) + 1)
        if left <= 1:                              # (past the short wait: a cancel fails, or no answer by name)
            left = max(1, int(since + SUBMIT_TIMEOUT_S - time.time()) + 1)
        of = "" if head.id == j.id else f" (submitted with {head.name})"
        raise ValueError(f"{j.name}{of} was stopped while it was being submitted: the cluster is asked for a job of "
                         f"that submission ({_name_of(project, head)}) for at most another {left} s, and one found is "
                         f"cancelled - run it again after that")


def _reconcile_stopped(project: Project, stopped: list[Job], force: bool, log=print):
    """poll's part for jobs stopped with no cluster id recorded: each asked about as often as its lane is asked."""
    now = time.time()
    cfg = lanes.load(project)
    for j in stopped:
        lane = cfg.get(j.params.get("cluster_lane") or (lane_of(j) or {}).get("name"))
        key = (project.root, "stopped", j.id)
        if not force and now - _asked.get(key, 0) < max(5, int((lane or {}).get("poll_s") or 30)):
            continue
        _asked[key] = now
        try:
            if _cancel_unrecorded(project, j, log, now)[0]:
                _asked.pop(key, None)
        except lanes.LaneError as e:
            log(f"[cluster] {j.name} (stopped, its cluster job not known): {e}")


def stop(project: Project, job, keep=None) -> Job:
    """Stop a job on a cluster: cancelled there (scancel / bkill / qdel), its chain marked cancelled here. keep (the
    Live session's stop of a replaced 2D job): asked once the cancel went through; True leaves the jobs unmarked (the
    job was chosen again meanwhile: it ends when the cluster reports it). Each mark is written only on a job still
    running in the submission read here (_cas): one that ended, or was submitted again, meanwhile is left as it is."""
    j = project.job(job)
    head = project.job(j.params.get("cluster_head") or j.id)
    src = head
    if j.params.get("cluster_id") and str(j.params["cluster_id"]) != str(head.params.get("cluster_id")):
        src = j     # (left in an older submission, its head submitted again without it: that older one is cancelled -
                    # the head's newer one is not this job's; with any lane, the user's lanes.yaml or project.json's)
    group = [project.job(i) for i in (src.params.get("cluster_chain") or [src.id])]
    if src is not head:
        group = [g for g in group if int(g.params.get("cluster_head") or g.id) == head.id
                 and str(g.params.get("cluster_id")) == str(j.params["cluster_id"])]
    cid = src.params.get("cluster_id")
    attempt = src.params.get("cluster_attempt")
    was = attempts_of(group)                       # (the submission read here: what is cancelled, and marked so)
    msg = "stopped by the user"
    unknown = False
    if cid:
        try:
            lane = lanes.get(project, src.params.get("cluster_lane"))
            cids = [str(c) for c in src.params.get("cluster_ids") or [cid]]
            for c in cids:
                try:
                    lanes.cancel(lane, c)
                except lanes.LaneError:
                    if len(cids) == 1:
                        raise
            cid = ", ".join(cids)
            msg += f" (cluster job{'s' if len(cids) > 1 else ''} {cid} cancelled)"
        except lanes.LaneError as e:
            if "no compute lane" not in str(e):
                raise ValueError(str(e)) from None
            msg += f" (the lane is gone: cancel cluster job {cid} there yourself)"
    elif src.status == "running" and src.params.get("run_device") == "cluster":
        # no id recorded: being submitted, its submission cut off, or the submit command's answer lost - the cluster
        # may hold the job. Marked cancelled with nothing asked, it ran there followed by nobody and wrote into the
        # stopped job's folder. The mark first (STOP_UNKNOWN, on this submission while it runs); the cluster is asked
        # now, and by poll until that is settled (_cancel_unrecorded); after the job is marked cancelled its catalog
        # copy goes (_drop_catalog: a node runner that starts without it ends at once, with nothing written).
        if not _cas(project, src.id, attempt, ("running",), **{STOP_UNKNOWN: time.time()}):
            return project.job(j.id)               # (ended, or submitted again, since it was read: nothing to stop)
        unknown = True
        src = project.job(src.id)
        try:
            settled, done = _cancel_unrecorded(project, src, stopping=True)
        except lanes.LaneError as e:
            settled, done = False, []
            print(f"[cluster] {src.name}: {e}")
        name = _name_of(project, src)
        if done:
            msg += f" (cluster job{'s' if len(done) > 1 else ''} {', '.join(done)} cancelled)"
        if not settled:
            msg += (f" while being submitted: a cluster job of it (named {name}) is cancelled as soon as the cluster "
                    "lists it or its node reports")
        group = [project.job(g.id) for g in group]     # (their parameters as written above; one submitted again
        group = [g for g in group if g.params.get("cluster_attempt") == was[g.id]]   # meanwhile is not this stop's)
    if keep is not None and keep():
        if unknown:                                # (it goes on: nothing more of it is looked for; its copy stays)
            _cas(project, src.id, attempt, ("running",), **{STOP_UNKNOWN: None})
        return project.job(j.id)
    _hook("stop:mark", job=src.id, attempt=attempt)
    for g in group:
        if g.status == "running":
            e = msg if g.id == j.id else f"stopped with {j.name}"
            _cas(project, g.id, was[g.id], ("running",), status="cancelled",
                 summary=dict(project.summary_of(g), error=e), cluster_state="cancelled", cluster_error=e)
    if unknown:
        _drop_catalog(project, src, attempt)
    for g in group:                                # what it did so far (the rest, its node's last copy written as it
        try:                                       # ends, at Resume / run again)
            salvage(project, g, attempt=was[g.id])
        except Exception as e:                     # noqa: BLE001 - stopped all the same; Resume takes it in
            print(f"[cluster] {g.name}: its catalog copy was not taken in now ({type(e).__name__}: {e})")
    return project.job(j.id)


def before_rerun(project: Project, job, log=print) -> Job | None:
    """Before a failed / stopped job that ran on a cluster is resumed or run again: a job whose cluster work is not
    over (unsettled, or lost while still watched) is asked about - when the cluster still runs it, or its exit.json has
    come, it is followed again instead (returned: running, or ended now), so nothing runs twice on the same files;
    otherwise what its run left is taken in (salvage) and None is returned (go on). ValueError when the cluster
    cannot be asked whether it still runs it."""
    j = project.job(job)
    p = j.params
    need_ack(project, j)                           # (its stop could not be confirmed: only acknowledged)
    if submission_unsettled(project, j) is not None:   # stopped with no cluster id recorded (it, or the job it was
        settle_stop(project, j, log)               # submitted with): what that left there is cancelled first (ValueError
        j = project.job(j.id)                      # while a submit command may still be on its way: the two submissions
        p = j.params                               # would run in one folder)
    watched = p.get("cluster_state") == "lost" and time.time() - float(p.get("cluster_lost") or 0) < LOST_WATCH_S
    if j.status == "failed" and p.get("run_device") == "cluster" and not p.get("cluster_id") and \
            p.get("cluster_state") == "unknown":       # its submission's answer was lost: started meanwhile?
        head = project.job(int(p.get("cluster_head") or j.id))
        sid = _started_id(cluster_dir(head), head.params)
        if sid:
            group = [project.job(i) for i in (head.params.get("cluster_chain") or [head.id])]
            group = [g for g in group if g.status == "failed" and not g.params.get("cluster_id")] or [j]
            for g in group:
                _cas(project, g.id, g.params.get("cluster_attempt"), (g.status,), cluster_id=sid, cluster_submit_unknown=None)
            _reattach(project, [project.job(g.id) for g in group], f"its node reports it as cluster job {sid}", log)
            return project.job(j.id)
    if j.status == "failed" and p.get("run_device") == "cluster" and p.get("cluster_id") and (unsettled(j) or watched):
        head = project.job(int(p.get("cluster_head") or j.id))
        group = [project.job(i) for i in (head.params.get("cluster_chain") or [head.id])]
        group = [g for g in group if g.status == "failed" and g.params.get("cluster_id") == p.get("cluster_id")] or [j]
        d = cluster_dir(head)
        live = []
        ended = _exit_of(d, head.params) is not None
        if not ended:
            try:
                lane = lanes.get(project, p.get("cluster_lane"))
                st = lanes.status(lane, _cids(head))
            except lanes.LaneError as e:
                if "no compute lane" not in str(e):
                    raise ValueError(f"{j.name}: could not ask the cluster whether cluster job {p.get('cluster_id')} "
                                     f"still runs ({e}): try again in a moment") from None
                st = {}
            live = _still_running(head, st)
            if not live:
                for g in group:
                    _cas(project, g.id, g.params.get("cluster_attempt"), (g.status,), cluster_state="lost", cluster_lost=p.get("cluster_lost") or time.time())
        if ended or live:
            back = _reattach(project, group, "its cluster job ended and reported back" if not live else
                             f"the cluster still runs it ({lanes.describe_state(lane, live[0])})", log,
                             live[0] if live else None)
            if not live:
                _finish(project, [project.job(g.id) for g in back or group], d, False, log)
            j = project.job(j.id)
            if j.status not in ("failed", "cancelled"):
                return j
    salvage(project, j, log)
    return None


# ------------------------------------------------------------------------------------------------------ on the node
def _publish(db: str, d: str, work: str, guard=None) -> dict:
    """The node's catalog copy into d as progress.db (whole, then renamed); returns {sha1, size} of what was written
    (exit.json names the final copy: _finish tells it from an older one a network mount still serves). guard: the
    runner's _node_guard - the rename only while the folder is still its submission's (Superseded otherwise)."""
    import hashlib
    with _PUBLISH:
        return _publish_(db, d, work, hashlib, guard)


_PUBLISH = threading.Lock()         # one copy at a time, each of the catalog as it is when its turn comes: a part's last
                                    # copy (_run_part) beside its publisher thread's left the older one, or a mix of both


def _move_in(part: str, path: str, guard=None):
    """A file written whole beside its place moved into it; under guard (dropped, Superseded, when it refuses)."""
    if guard is None:
        pathmap.replace(part, path)
        return
    try:
        with guard():
            pathmap.replace(part, path)
    except (Superseded, LockLost):                  # (LockLost: the folder's lock taken over while this one waited)
        with contextlib.suppress(OSError):
            os.remove(part)
        raise


def _publish_(db: str, d: str, work: str, hashlib, guard=None) -> dict:
    b = os.path.join(work, f"publish{threading.get_ident()}.db")      # (the publisher thread and the final copy)
    s = sqlite3.connect(db, timeout=60)
    t = sqlite3.connect(b)
    try:
        s.backup(t)
        t.execute("PRAGMA journal_mode=DELETE")
    finally:
        t.close()
        s.close()
    h = hashlib.sha1()
    with open(b, "rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    out = dict(sha1=h.hexdigest(), size=os.path.getsize(b))
    part = os.path.join(d, f"progress.db.part{os.getpid()}_{threading.get_ident()}_{secrets.token_hex(4)}")  # (per
    shutil.copyfile(b, part)        # thread and host: a part's last copy and its publisher thread's wrote one file)
    with open(part, "rb+") as f:
        os.fsync(f.fileno())
    try:
        _move_in(part, os.path.join(d, "progress.db"), guard)
    finally:
        with contextlib.suppress(OSError):
            os.remove(b)
    return out


def _write_json(path: str, d: dict, guard=None):
    part = f"{path}.part{os.getpid()}-{secrets.token_hex(4)}"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    _move_in(part, path, guard)


class Signalled(BaseException):
    """The node runner was sent a signal to end (a cancel, the cluster's time or memory limit, the node going down)."""


def _catch_signals():
    """SIGTERM (Slurm's scancel and time limit, PBS / SGE qdel), SIGUSR2 / SIGXCPU (LSF limits on some sites), SIGHUP
    end the job with an exception, as SIGINT (LSF's bkill sends it first) already does, so run_node's finally still
    publishes the last catalog copy and exit.json before the scheduler's SIGKILL: the micrographs done are kept and the
    page says why it ended. SIGINT too (LSF: SIGINT, SIGTERM 10 s later, then SIGKILL): a second signal while the
    last copy is written is ignored (_quiet)."""
    import signal

    def handler(sig, frame):
        if _HELD["on"]:                            # (before the run's try: _hold_signals raises it there)
            _HELD["sig"] = _HELD["sig"] or sig
            return
        _signalled(sig)
    prev = {}
    for s in _signals():
        try:
            prev[s] = signal.signal(s, handler)
        except (OSError, ValueError):              # (not the main thread: tests calling run_node on a thread)
            pass
    return prev


def _signals():
    import signal
    return [getattr(signal, n) for n in ("SIGTERM", "SIGINT", "SIGUSR2", "SIGXCPU", "SIGHUP") if hasattr(signal, n)]


_HELD = dict(on=False, sig=None)    # an ending signal held by the handler (_hold_signals)


def _signalled(sig):
    import signal
    _quiet()
    name = signal.Signals(sig).name
    raise Signalled(f"the node runner was sent {name} (a cancel on the cluster, its time or memory limit, or the "
                    "node shutting down)")


def _hold_signals(hold: bool):
    """Ending signals held by the handler (hold), then the one that came raised as Signalled (release). From
    started.json to the run's try, a SIGTERM (scancel, qdel - a dashboard that sees started.json may cancel at once)
    killed the runner before its handler was set, or raised Signalled outside the try: no exit.json and no catalog
    copy, the job read as lost (tests/test_cluster_faults.py test_a_node_sent_sigterm_reports_and_keeps_its_work
    waited 60 s for exit.json on a loaded machine). Held, it ends the run as the try starts, as any later one does.
    (In the handler, not by a signal mask: a process-directed signal reaches a thread that does not block it.)"""
    _HELD["on"] = bool(hold)
    if not hold and _HELD["sig"] is not None:
        sig, _HELD["sig"] = _HELD["sig"], None
        _signalled(sig)


def _let_go(prev: dict):
    """run_node ended before its run (refused, not its attempt, an error setting up): the hold off, the handlers it
    replaced put back (prev: _catch_signals), and a signal held meanwhile sent again to them. Before, the hold stayed
    on and the handler installed: a caller in the same process (tests, a script) held its ending signals for good."""
    import signal
    sig = _HELD["sig"]
    _HELD.update(on=False, sig=None)
    for s, h in (prev or {}).items():
        try:
            signal.signal(s, h)
        except (OSError, ValueError, TypeError):   # (None: a handler not set from Python - left as it is)
            pass
    if sig is not None:
        signal.raise_signal(sig)


def _quiet():
    """Ending signals ignored from here on (the last catalog copy and exit.json are being written)."""
    import signal
    for s in _signals():
        try:
            signal.signal(s, signal.SIG_IGN)
        except (OSError, ValueError):
            pass


def node_gpus(job_type: str, gpus, asked) -> str:
    """A job's gpus setting on its cluster node. GPU numbers named on the dashboard's machine mean nothing there:
    "auto" - for movie jobs and TemplateMatch every GPU the node shows the job, for particle jobs one GPU for small
    sets (cli.pick_devices). When the cluster was asked for more than one GPU (asked: the lane's gpus at submission,
    cluster_gpus) the job uses that many ("any:N": all the user asked for, never GPUs of the node it was not given
    when the scheduler does not hide them), except the types that use one GPU (scheduler.ONE_GPU)."""
    from .scheduler import ONE_GPU
    cur = str(gpus or "auto")
    try:
        n = int(float(asked or 0))
    except (TypeError, ValueError):
        n = 0
    if n > 1 and job_type not in ONE_GPU:
        return f"any:{n}"
    return "auto" if gpu_named(cur) is not None else cur


def _same_folder(a: str, b: str) -> bool:
    """The same installation folder: equal paths, or - where both exist here - the same folder reached through a link
    (/scratch/site -> /gpfs/fs1/scratch: the dashboard and the node name one install by two paths). Two
    different folders, or a path that does not exist here and differs as written, are not."""
    if os.path.normpath(a) == os.path.normpath(b):
        return True
    try:
        return bool(a and b) and os.path.samefile(a, b)
    except OSError:                                # (one of them not on this machine: as written)
        return False


def code_mismatch(submitted: dict | None, here: dict) -> str:
    """'' when the node runs the code that submitted the job, else a warning saying both. A lane's setup lines (a
    PYTHONPATH, another python) can point the node at another installation of Celeris than the dashboard's: one job
    ran a checkout two days older than its dashboard, without the fix it was run for, while its job.json
    named the dashboard's commit. Commits compared when both are known (a copy without .git has none), else folders."""
    s = submitted or {}
    a, b = str(s.get("commit") or ""), str(here.get("commit") or "")
    if a and b:
        if a == b:
            return ""
    elif not s.get("path") or _same_folder(str(s["path"]), str(here.get("path") or "")):
        return ""
    def name(c, p):
        return (f"commit {c[:7]}" if c else "a copy without a commit") + f" in {p}"
    return (f"this cluster job ran Celeris {name(b, here.get('path') or '?')}, not the code of the dashboard that "
            f"submitted it ({name(a, s.get('path') or '?')}): the lane's setup lines (PYTHONPATH, python) point the "
            f"node at another installation. Update that installation or change the lane (Project > Compute & storage).")


def lane_code_problem(project: Project, lane) -> str | None:
    """Why a Live stage may not run on this lane, or None: the newest job of this project that ran on it reported
    other code on its node than this dashboard's (run_code, written by run_node) - a job fed by the inbox must run
    the dashboard's code (the node refuses it then too). None for this machine, an unknown lane, or no such job yet."""
    lv = lane_of(lane) if isinstance(lane, Job) else lane
    name = lv.get("name") if isinstance(lv, dict) else lv
    if not name or name == lanes.LOCAL:
        return None
    from .project import code_version
    jobs = project.jobs()
    for r in jobs.sort_values("id", ascending=False).itertuples():
        try:
            j = project.job(int(r.id))
        except (KeyError, ValueError, LookupError):
            continue
        if (lane_of(j) or {}).get("name") != name or not j.params.get("run_code"):
            continue
        here = code_version()
        why = code_mismatch(dict(commit=here.get("commit"), path=here.get("path")), j.params["run_code"])
        if not why:
            return None
        rc = j.params["run_code"]
        return (f"the lane {name}'s nodes run other code than this dashboard ({j.name} ran Celeris "
                f"{'commit ' + str(rc.get('commit'))[:7] if rc.get('commit') else 'without a commit'} in "
                f"{rc.get('path') or '?'}; this dashboard runs "
                f"{'commit ' + here['commit'][:7] if here.get('commit') else 'without a commit'} in {here.get('path')}): "
                "a Live stage there is fed by this dashboard and must run its code - update that installation or "
                "change the lane's setup lines (Project > Compute & storage), then start the stage")
    return None


def run_node(root: str, job_id: int, chain: list[int], part: int | None = None) -> int:
    """On the cluster node: run the job (and its chain) on a copy of the catalog on this node's disk, publishing that
    copy into the job folder as it goes; exit code 0 when it finished. part: one share of a split movie chain's
    movies (cluster/partNN: its own progress.db and exit.json; the part that ends last finishes the jobs)."""
    import traceback
    from . import audit
    started = time.time()                       # (the cluster's time limit counts from about now)
    audit.set_default("cluster")                # (its audit entries: audit_node of the copy, cluster.ingest takes them)
    root = os.path.abspath(root)
    jobs_dir = os.path.join(root, "jobs")
    names = [n for n in os.listdir(jobs_dir) if n.startswith(f"{job_id:03d}_")
             and os.path.isfile(os.path.join(jobs_dir, n, "cluster", "catalog.db"))]   # only the submitted job's folder
    if len(names) != 1:                     # has its catalog copy (a stray NNN_ folder of the same number, seen on a cluster)
        print(f"no job {job_id} in {jobs_dir}" if not names else
              f"job {job_id}: several folders with a cluster catalog copy: {names}", flush=True)
        return 2
    name = names[0]
    top = os.path.join(jobs_dir, name, "cluster")
    d = top if part is None else os.path.join(top, f"part{part:02d}")
    work = tempfile.mkdtemp(prefix=f"celeris_j{job_id:03d}_", dir=os.environ.get("TMPDIR") or None)
    db = os.path.join(work, "catalog.db")
    shutil.copyfile(os.path.join(top, "catalog.db"), db)
    host = socket.gethostname()
    sched_id = next((os.environ[k] for k in ("SLURM_JOB_ID", "LSB_JOBID", "PBS_JOBID", "JOB_ID") if os.environ.get(k)),
                    None)
    attempt = os.environ.get(ATTEMPT_ENV) or None   # (this submission's, from its command: _mine)
    mark = {"attempt": attempt} if attempt else {}
    pa = _part_attempt(d) if part is not None else None   # (none: a part submitted before attempt.json - by its base)
    now_a = pa or _submitted_attempt(db, job_id)
    if attempt and now_a and (now_a != attempt if pa else
                              now_a.split(".")[0] != attempt.split(".")[0]):   # a cancelled / stuck run that started
        print(f"[cluster] not started: this is attempt {attempt}, the job was submitted again since (attempt "   # late:
              f"{now_a}) - nothing written", flush=True)                     # the new one runs in this folder
        shutil.rmtree(work, ignore_errors=True)
        return 2
    guard = _node_guard(top, job_id, attempt, d if part is not None else None)
    import celeris as _cel
    _hold_signals(True)                        # (before started.json: a cancel the moment it says "started" ends the
    prev = _catch_signals()                    # run through the handler - held from here to the run's try; the hold
    ready = False                              # first, so no signal reaches the handler unheld before that try)
    try:
        _write_json(os.path.join(d, "started.json"), dict(host=host, pid=os.getpid(), time=time.time(), python=sys.version,
                                                          cluster_id=sched_id, celeris_root=os.path.dirname(os.path.dirname(
                                                              os.path.abspath(_cel.__file__))), **mark))
        print(f"[cluster] job {job_id} (chain {chain}) on {host}, catalog copy in {work}", flush=True)
        os.environ["CELERIS_CATALOG"], os.environ["CELERIS_CATALOG_ROOT"] = db, root
        if lanepaths.node_env(top):                # paths the dashboard wrote in result files (tilt_series.json: the tilt
            print(f"[cluster] path_map: {lanepaths.pairs()}", flush=True)    # movies), read here through Project.abs
        from .scratch import ENV_DIR
        if not any(n in os.environ for n in ENV_DIR):            # a script of one's own without the lane's export: the
            os.environ["CELERIS_SCRATCH"] = ""                    # dashboard machine's scratch settings are not the node's
        os.environ["CELERIS_GPU_LOCKS"] = "off"                  # (gpulock: the cluster gave this job its GPUs)
        prj = Project(root)
        if prj.job(job_id).name != name:
            print(f"job {job_id} is {prj.job(job_id).name} in its catalog copy, not {name}", flush=True)
            return 2
        if attempt:                                # every copy it publishes names its attempt (the catalog.db it read may
            for c in chain:                        # be a later submission's: a run that started late)
                prj.update_params(prj.job(c), cluster_node_attempt=attempt)
        from .project import code_version
        here = code_version()
        mismatch = code_mismatch(prj.job(job_id).params.get("cluster_code"), here)
        feeding = [c for c in chain if fed(prj.job(c), chain)]
        if mismatch and feeding:                   # a job fed by the dashboard's inbox must run the dashboard's code (its
            msg = f"not started: {mismatch}"       # catalog rows, session values and loops are one design): refused
            print(f"[cluster] {msg}", flush=True)
            for c in chain:
                prj.update_params(prj.job(c), run_code=dict(commit=here["commit"], path=here["path"]))
                if prj.job(c).status == "running":
                    prj.set_status(prj.job(c), "failed", dict(prj.summary_of(prj.job(c)), error=msg))
            try:
                cp = _publish(db, d, work, guard)
                _write_json(os.path.join(d, "exit.json"), dict(ok=False, error=msg, host=host, time=time.time(), copy=cp,
                                                                **mark), guard)
            except Superseded as e:
                print(f"[cluster] {e}", flush=True)
                shutil.rmtree(work, ignore_errors=True)
                return 2
            shutil.rmtree(work, ignore_errors=True)
            return 1
        if mismatch:                               # in the run log (project.run_log) and each job's summary warnings
            print(f"[cluster] WARNING: {mismatch}", flush=True)
            os.environ["CELERIS_CODE_MISMATCH"] = mismatch
        for c in chain:
            prj.update_params(prj.job(c), run_code=dict(commit=here["commit"], path=here["path"]))
        for c in chain:                            # the cluster gave this job its GPUs: it uses them, whatever its own
            j = prj.job(c)                         # setting named on the dashboard's machine (kept there: cluster.KEEP)
            g = node_gpus(j.type, j.params.get("gpus", "auto"), j.params.get("cluster_gpus"))
            if g != j.params.get("gpus", "auto"):
                prj.update_params(j, gpus=g)
        halt = threading.Event()
        gone = threading.Event()                       # (superseded: nothing more written)
        last = [None]
        pub = threading.Lock()                         # (the publisher thread and the copies after each job: one at a time,
                                                       # progress.db.part<pid> is one name)

        def publish(force=False):
            with pub:
                if part is not None:
                    _check_current(d, attempt)
                st = os.stat(db)
                key = (st.st_mtime_ns, st.st_size)
                if force or key != last[0]:
                    cp = _publish(db, d, work, guard)
                    last[0] = key
                    return cp

        def publisher():
            while not halt.wait(PUBLISH_S):
                try:
                    publish()
                except Superseded as e:               # (ends the run: the handler's Signalled in the main thread)
                    print(f"[cluster] {e}", flush=True)
                    gone.set()
                    import signal
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                except Exception as e:                # noqa: BLE001 - the job goes on; the final copy is what counts
                    print(f"[cluster] could not publish progress: {e}", flush=True)
        from . import bgthreads
        pub_th = bgthreads.start(publisher, name="publish", stop=halt.set)
        from .monitor import NodeSampler                 # the node's GPUs / CPU / memory and the job's own use, for the
        node = NodeSampler(os.path.join(d, "resources.json")).start()     # dashboard's monitor (monitor.cluster_jobs)
        inbox = _Inbox(prj, top, chain, log=lambda *a: print(*a, flush=True)).start() if feeding and part is None else None
        limit = prj.job(job_id).params.get("cluster_walltime_s")
        timer = None
        if feeding and limit:                            # fed jobs end between rounds before the cluster's time limit
            left = max(0.0, float(limit) - walltime_margin(float(limit)) - (time.time() - started))

            def time_up():
                print(f"[cluster] the time limit ({float(limit) / 3600:.2f} h) is near: the fed jobs end between rounds",
                      flush=True)
                NODE_END.set()
            timer = threading.Timer(left, time_up)
            timer.daemon = True
            timer.start()
        ok, err = False, ""
        segs = segments(prj, chain)
        done = []
        cur, bad = None, set()                     # the segment being run (the one a signal or an error ends)
        ready = True
    finally:
        if not ready:                              # (returned or failed before the run: the hold and handler undone)
            _let_go(prev)
    try:
        _hold_signals(False)                       # (a signal held since started.json ends the run here: exit.json)
        from .scheduler import run_job
        if part is not None:
            ok = _run_part(prj, chain, top, d, work, host, attempt, guard)
            _check_current(d, attempt)
            done = list(chain)
            segs = []
        bad, errs = set(), []                      # jobs that did not finish, and why
        for k, seg in enumerate(segs):             # a movie chain, or one job; the next starts when it finished
            t1 = time.time()
            if any(c in bad for c in seg):         # (failed with the one it is queued on: _stop_dependants)
                continue
            cur = seg
            if len(segs) > 1:
                print(f"[cluster] {', '.join(prj.job(c).name for c in seg)}: starting", flush=True)
            if k:
                _between_segments(seg, prj)
            try:
                run_job(prj, seg[0], log=lambda *a: print(*a, flush=True), auto_select=False, chain=seg)
            except Exception as e:                # noqa: BLE001 - the jobs packed after it that do not need it go on
                traceback.print_exc()
                for c in seg:
                    if prj.job(c).status == "running":
                        prj.set_status(prj.job(c), "failed", dict(prj.summary_of(prj.job(c)),
                                                                  error=f"{type(e).__name__}: {e}"))
            if mismatch:
                for c in seg:
                    sj = prj.job(c)
                    sm = prj.summary_of(sj)
                    if sj.status in ("finished", "failed") and isinstance(sm, dict) and mismatch not in (sm.get("warnings") or []):
                        prj.write_summary(sj, dict(sm, warnings=list(sm.get("warnings") or []) + [mismatch]))
            if any(prj.job(c).status != "finished" for c in seg):
                errs.append(", ".join(f"{prj.job(c).name} {prj.job(c).status}" for c in seg
                                      if prj.job(c).status != "finished"))
                bad.update(seg)
                _mark_ended(prj, seg)
                _stop_dependants(prj, segs[k + 1:], bad)
            else:
                done += seg
            if len(segs) > 1:
                print(f"[cluster] {', '.join(prj.job(c).name for c in seg)}: "
                      f"{'finished' if seg[0] in done else 'ended'} in {time.time() - t1:.1f} s", flush=True)
                if seg is not segs[-1]:            # its status at once (outputs and summary.json were written before
                    try:                           # it: Project.set_status), so the dashboard can finish it (or fail
                        publish(force=True)        # it) and start the jobs queued on it while this chain goes on
                    except Exception as e:        # noqa: BLE001 - the periodic copy carries it a moment later
                        print(f"[cluster] could not publish progress: {e}", flush=True)
        if errs:
            raise RuntimeError("; ".join(errs))
        ok = True if part is None else ok
    except BaseException as e:                    # noqa: BLE001 - recorded in exit.json for the dashboard
        err = f"{type(e).__name__}: {e}"
        if isinstance(e, Superseded):
            gone.set()
        traceback.print_exc()
        failed = _failed_of(prj, cur, segs, done, bad)
        for c in chain if part is None else []:    # the jobs after it in this submission do not start; with the
            if c not in done and prj.job(c).status == "running" and c != failed:     # reason, which they share (a
                prj.set_status(prj.job(c), "failed", dict(prj.summary_of(prj.job(c)), error=(   # signal: the Live
                    f"not started: {prj.job(failed).name} before it in the same cluster job did not finish ({err})"
                    if failed is not None else err)))  # session starts them again with it - without the reason, a
                # Pick / Extract the node's SIGTERM ended before the chain ran read as failing for good and only the
                # MotionCtf was submitted again, test_a_node_lost_costs_one_submission on a loaded machine)
    finally:
        _quiet()
        halt.set()                                 # (the threads asked to stop; waited for only after the last copy
        node.halt.set()                            # and exit.json: on a signal the scheduler's SIGKILL follows in
        if inbox is not None:                      # 10-30 s, and these files are what the dashboard needs)
            inbox.halt.set()
        if timer is not None:
            timer.cancel()
        cp = None
        if part is not None and not gone.is_set():
            try:
                _check_current(d, attempt)
            except Superseded as e:
                print(f"[cluster] {e}", flush=True)
                gone.set()
        if not gone.is_set():
            try:                                   # (after a copy under way; the publisher thread, if it was about to
                cp = publish(force=True)           # copy, then finds this one done: exit.json names the last copy)
            except Superseded as e:
                print(f"[cluster] {e}", flush=True)
                gone.set()
            except Exception as e:                # noqa: BLE001
                print(f"[cluster] could not publish the final catalog copy: {e}", flush=True)
                err = err or f"could not publish the final catalog copy: {e}"
                ok = False
        if gone.is_set():                          # the part's current attempt owns progress.db and exit.json
            bgthreads.join_all([pub_th, getattr(node, "thread", None), getattr(inbox, "thread", None)], timeout=30)
            shutil.rmtree(work, ignore_errors=True)
            return 2
        try:
            _write_json(os.path.join(d, "exit.json"), dict(ok=ok, error=err, host=host, time=time.time(), **mark,
                                                            **({"copy": cp} if cp else {}),
                                                            **({"walltime": True} if NODE_END.is_set() else {})), guard)
        except Superseded as e:                    # (submitted again between its last copy and here)
            print(f"[cluster] {e}", flush=True)
            bgthreads.join_all([pub_th, getattr(node, "thread", None), getattr(inbox, "thread", None)], timeout=30)
            shutil.rmtree(work, ignore_errors=True)
            return 2
        bgthreads.join_all([pub_th, getattr(node, "thread", None), getattr(inbox, "thread", None)], timeout=30)
        shutil.rmtree(work, ignore_errors=True)    # (after them: a merge or copy under way reads it)
    return 0 if ok else 1


def _failed_of(prj, cur, segs, done, bad):
    """The job a run ended on (named in its dependants' "not started: X before it ... did not finish"): the first
    unfinished job of the segment being run (cur) - not the chain's first job not done, which named a segment failed
    and skipped before it; before any segment ran, the next one to run. None: none."""
    if cur is not None:
        return next((c for c in cur if prj.job(c).status != "finished"), cur[0])
    return next((c for seg in segs for c in seg if c not in done and c not in bad), None)


def _submitted_attempt(db: str, job_id: int) -> str | None:
    """The attempt id of the job's submission in a catalog copy (cluster/catalog.db: the latest submission's)."""
    try:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            r = c.execute("SELECT params FROM jobs WHERE id=?", (int(job_id),)).fetchone()
        finally:
            c.close()
        v = json.loads(r[0]).get("cluster_attempt") if r and r[0] else None
        return str(v) if v else None
    except (sqlite3.Error, ValueError, TypeError):
        return None


def _mark_ended(prj: Project, jobs) -> None:
    """On the node: these jobs' runs have ended here and the node goes on (cluster_node_ended): a copy that says
    failed is then taken in at once (ingest early), not when the whole submission ends."""
    for c in jobs:
        j = prj.job(c)
        if not j.params.get("cluster_node_ended"):
            prj.update_params(j, cluster_node_ended=True)


def _stop_dependants(prj: Project, rest: list[list[int]], bad: set) -> None:
    """On the node: the segments still to come whose jobs are queued on one that did not finish (directly or through
    another of them) fail now, "not started", not when the node reaches them - the dashboard shows it with the next
    copy while the independent jobs of the submission go on (lane pack)."""
    for seg in rest:
        after = next((b for c in seg for b in prj.job(c).inputs if b in bad), None)
        if after is None:
            continue
        for c in seg:
            if prj.job(c).status == "running":
                prj.set_status(prj.job(c), "failed", dict(prj.summary_of(prj.job(c)), error=(
                    f"not started: {prj.job(after).name} before it in the same cluster job did not finish")))
        bad.update(seg)
        _mark_ended(prj, seg)


def _run_part(prj: Project, chain: list[int], top: str, d: str, work: str, host: str,
              attempt: str | None = None, guard=None) -> bool:
    """One part of a split movie chain on this node: its movies (partNN/movies.json) through the chain, unfinished
    (pipeline.run finish_jobs=False); then, if every other part has ended (their done.json) and this one claims it
    first (finish.claim, created exclusively), the other parts' rows merged into this copy and the jobs finished
    here: the chain's progress.db and exit.json then go to cluster/ (as for one cluster job)."""
    from . import pipeline as pl
    with open(os.path.join(d, "movies.json"), encoding="utf-8") as f:
        movies = [int(m) for m in json.load(f)["movies"]]
    jobs = [prj.job(c) for c in chain]
    print(f"[cluster] part {os.path.basename(d)}: {len(movies)} movies", flush=True)
    from . import tables
    tables.DEFER_FLUSH = True                      # the parts stage into the jobs' tables; the finishing part merges
    try:
        pl.run(prj, jobs, movie_ids=movies, log=lambda *a: print(*a, flush=True), finish_jobs=False)
    finally:
        tables.DEFER_FLUSH = False
    _check_current(d, attempt)
    _publish(prj.db_path, d, work, guard)
    _check_current(d, attempt)
    mark = {"attempt": attempt} if attempt else {}
    _write_json(os.path.join(d, "done.json"), dict(host=host, time=time.time(), movies=len(movies), **mark), guard)
    parts = sorted(n for n in os.listdir(top) if n.startswith("part"))
    if not all(_part_done(os.path.join(top, n)) for n in parts):
        return True                                # another part ends last and finishes the jobs
    _check_current(d, attempt)
    try:
        fd = os.open(os.path.join(top, "finish.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return True
    os.write(fd, f"{host} {os.getpid()}".encode())
    os.close(fd)
    print(f"[cluster] every part has ended: finishing {', '.join(j.name for j in jobs)} here", flush=True)
    unreadable: dict = {}                          # MotionCtf `unreadable` {stem: runs that could not read it}
    base = _read_copy(os.path.join(top, "catalog.db"))      # the params every part started from (the submission's)
    if base is not None:
        base[1].close()
        shutil.rmtree(base[2], ignore_errors=True)
    start = {jid: (base[0].get(jid, (None, {}))[1] or {}) if base is not None else {} for jid in chain}
    votes = {jid: [prj.job(jid).params.get("shape_votes")] for jid in chain}    # Pick: each part's blob-shape votes
    voted = {jid: [_votes_in(prj.job(jid).params)] for jid in chain}            # ... and micrographs counted
    orients = {jid: {os.path.basename(d): prj.job(jid).params.get("gain_orientation")} for jid in chain}   # MotionCtf
    for n in parts:                                # the other parts' rows into this copy
        if n == os.path.basename(d):
            continue
        got = _read_copy(os.path.join(top, n, "progress.db"))
        if got is None:
            raise RuntimeError(f"the catalog copy of {n} (progress.db) could not be read")
        pj, src, tmpd = got
        want = _part_attempt(os.path.join(top, n))
        has = next((str(v[1].get("cluster_node_attempt")) for jid, v in pj.items()
                    if jid in chain and v[1].get("cluster_node_attempt")), None)
        if want and has and has != want:          # (a superseded run of that part wrote it after the current one)
            src.close()
            shutil.rmtree(tmpd, ignore_errors=True)
            raise RuntimeError(f"the catalog copy of {n} (progress.db) is attempt {has}'s, not {want}'s")
        try:
            q = ",".join("?" * len(chain))
            with prj._db() as c:
                for t in PER_MOVIE_TABLES:
                    cols = [r[1] for r in src.execute(f"PRAGMA table_info({t})")]
                    data = src.execute(f"SELECT {', '.join(cols)} FROM {t} WHERE job_id IN ({q})", chain).fetchall()
                    if data:
                        c.executemany(f"INSERT OR REPLACE INTO {t} ({', '.join(cols)}) VALUES "
                                      f"({', '.join('?' * len(cols))})", data)
        finally:
            src.close()
            shutil.rmtree(tmpd, ignore_errors=True)
        for jid in chain:
            for k, v in _unreadable((pj.get(jid, (None, {}))[1] or {}).get("unreadable")).items():
                unreadable[k] = max(unreadable.get(k, 0), v)
            votes[jid].append((pj.get(jid, (None, {}))[1] or {}).get("shape_votes"))
            voted[jid].append(_votes_in(pj.get(jid, (None, {}))[1] or {}))
            orients[jid][n] = (pj.get(jid, (None, {}))[1] or {}).get("gain_orientation")
    for j in jobs:
        j = prj.job(j.id)
        warn = ""
        if unreadable and j.type == "MotionCtf":
            mine = _unreadable(j.params.get("unreadable"))
            prj.update_params(j, unreadable={k: max(v, mine.get(k, 0)) for k, v in {**unreadable, **mine}.items()})
        if j.type == "MotionCtf" and j.params.get("gain") and not start[j.id].get("gain_orientation"):
            got, warn = merged_gain_orientation(orients[j.id])
            if got:
                prj.update_params(j, **got)
        st = start[j.id]                             # (the job as submitted; one without blob_shape votes as auto)
        if j.type == "Pick" and (st.get("blob_shape", "auto") if st else j.params.get("blob_shape", "auto")) == "auto":
            prj.update_params(j, **merged_shape_votes(start[j.id].get("shape_votes"), votes[j.id],
                                                      _votes_in(start[j.id]), voted[j.id]))
        pl.finish(prj, prj.job(j.id))
        if warn:
            print(f"[cluster] warning: {warn}", flush=True)
            s = dict(prj.summary_of(prj.job(j.id)))
            s["warnings"] = list(s.get("warnings") or []) + [warn]
            prj.write_summary(prj.job(j.id), s)
    cp = _publish(prj.db_path, top, work, guard)
    _write_json(os.path.join(top, "exit.json"), dict(ok=True, error="", host=host, time=time.time(),
                                                      parts=len(parts), copy=cp, **mark), guard)
    return True


def _part_done(pd: str) -> bool:
    """Part folder pd has ended well under its current attempt: its done.json, naming the id in its attempt.json
    (either without one: written before attempts - counted as before)."""
    dj = _read_json(os.path.join(pd, "done.json"))
    if dj is None:
        return False
    want, has = _part_attempt(pd), dj.get("attempt")
    return not (want and has and str(has) != want)


def merged_gain_orientation(parts: dict) -> tuple[dict, str]:
    """(params, warning) of a split MotionCtf job's gain orientation from its parts' params {part: orientation}: a
    submission without a recorded orientation leaves each part to decide it on its own first movie (pipeline._motion),
    and the parts may decide differently - another orientation, or one applied and another "unmatched" (no gain), a
    borderline case for the three-part rule (preprocess.orient_gain). One value: it. Several: the most common (ties:
    the first part's in name order) is recorded, so readers of the movies (Polish, Denoise) read most of them as they
    were corrected; params gain_orientation_parts {part: orientation} keep each part's, and a warning names them (the
    micrographs of the other parts were corrected another way; the parts are not made to agree - a part does not wait
    for another's first movie). Parts that recorded none (no movie read) do not count."""
    got = {str(k): v for k, v in sorted(parts.items()) if v}
    if not got:
        return {}, ""
    vals = list(got.values())
    if len(set(vals)) == 1:
        return dict(gain_orientation=vals[0]), ""
    best = max(dict.fromkeys(vals), key=vals.count)      # (dict.fromkeys: first seen wins a tie)
    shown = ", ".join(f"{k}: {v}" for k, v in got.items())
    return (dict(gain_orientation=best, gain_orientation_parts=got),
            f"the cluster parts of this job chose different gain orientations ({shown}): their micrographs were "
            f"gain-corrected differently. {best!r} is recorded, and Polish / Denoise read every movie with it. Run the "
            f"job again with the orientation fixed (one part, or the gain file in the right orientation) if the "
            f"micrographs should agree")


def _votes_in(params) -> int:
    from .pipeline import votes_in
    return votes_in(params or {})


def merged_shape_votes(start, parts, n_start=None, n_parts=None) -> dict:
    """A split Pick job's blob-shape votes (pipeline._vote_shape) from its parts' params: each part started from the
    submission's votes (start) and added its own micrographs' - summed, and the shape chosen once pipeline.SHAPE_VOTES
    micrographs are in, as one run would (the finishing part's own params held only its share). n_start / n_parts:
    the micrographs counted (shape_voted) at the submission and by each part; None: one vote each (the votes' sums)."""
    from .pipeline import SHAPE_VOTES
    v0 = {str(k): float(n) for k, n in (start or {}).items()}
    out = dict(v0)
    for v in parts:
        for k, n in (v or {}).items():
            out[str(k)] = round(out.get(str(k), 0) + max(0.0, float(n) - v0.get(str(k), 0)), 4)
    out = {k: int(n) if float(n).is_integer() else n for k, n in out.items()}
    if n_parts is None:
        voted = int(round(sum(out.values())))
    else:
        n0 = int(n_start or 0)
        voted = n0 + sum(max(0, int(n or 0) - n0) for n in n_parts)
    if voted >= SHAPE_VOTES and out:
        return dict(shape_votes=out, shape_voted=voted, blob_shape=max(out, key=out.get))
    return dict(shape_votes=out, shape_voted=voted, blob_shape="auto")


def _unreadable(v) -> dict:
    """A MotionCtf job's `unreadable` ({stem: runs}; a list of stems from an earlier version of the parts' merge)."""
    if isinstance(v, dict):
        return {str(k): int(n) for k, n in v.items()}
    return {str(k): 1 for k in (v or [])}


def _between_segments(seg: list[int], prj) -> None:
    """Before a chain's next segment: the GPU memory the segments before it left (scheduler.run_job released it when
    it ended: gpu.release_between_jobs) and released once more, then the free memory the segment starts with, in the
    node's log. One process runs every segment, so what a job left cached shrank the next job's plan (EMPIAR-10216 058:
    15.1 of 30 GB free after a Polish, working box 474 px instead of 604)."""
    if "torch" not in sys.modules:
        return
    try:
        from . import gpu
        prev = list(gpu.last_release)
        now = gpu.release_between_jobs()
        name = ", ".join(prj.job(c).name for c in seg)
        if prev:
            print(f"[cluster] GPU memory after the last segment: {gpu.describe_release(prev)}", flush=True)
        if now:
            print(f"[cluster] GPU memory before {name}: {gpu.describe_release(now)}", flush=True)
    except Exception as e:  # noqa: BLE001 - a log line, never the chain's outcome
        print(f"[cluster] GPU memory not measured: {type(e).__name__}: {e}", flush=True)


def segments(project: Project, chain: list[int]) -> list[list[int]]:
    """A submission's jobs as they run one after another: movie chains (MotionCtf -> Pick -> Extract, each queued on
    the one before) together, every other job by itself."""
    key = {"Pick": ("MotionCtf", "micrographs"), "Extract": ("Pick", "picks")}
    out = []
    for c in chain:
        j = project.job(c)
        prev = project.job(out[-1][-1]) if out else None
        if (prev is not None and j.type in key and prev.type == key[j.type][0]
                and int(j.params.get(key[j.type][1], -1)) == prev.id):
            out[-1].append(c)
        else:
            out.append([c])
    return out


# ------------------------------------------------------------------------------------------------------ lane test
def _smi_gpus() -> list[dict]:
    """nvidia-smi's GPUs of this node: [{index, name, memory_gb, driver}] ([] without nvidia-smi). nvidia-smi lists
    the node's cards whatever CUDA_VISIBLE_DEVICES says (unless the scheduler's cgroups hide them)."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    rows = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 3 or not p[0].isdigit():
            continue
        mem = lanes._gb(p[2])                     # MiB without units
        rows.append(dict(index=int(p[0]), name=p[1], memory_gb=round(mem, 1) if mem else None,
                         driver=p[3] if len(p) > 3 else ""))
    if not rows:                                  # AMD: the amdgpu driver's files, every card of the node
        from . import amdgpu
        drv = amdgpu.driver_version()
        rows = [dict(index=r["index"], name=r["name"], memory_gb=round(r["total_gb"], 1) if r["total_gb"] else None,
                     driver=drv) for r in amdgpu.table(all_nodes=True, detail=False)]
    return rows


def probe(outdir: str) -> dict:
    """On a node: what a job there sees (host, Python, Celeris, PyTorch and its GPUs, scratch), as result.json."""
    import platform
    import subprocess
    info = dict(host=socket.gethostname(), python=sys.version.split()[0], executable=sys.executable,
                platform=platform.platform(), time=time.time())
    try:
        import celeris
        from .project import _version
        info["celeris"] = _version()
        info["celeris_path"] = os.path.dirname(os.path.abspath(celeris.__file__))
    except Exception as e:                        # noqa: BLE001
        info["celeris"] = f"not importable: {e}"
    try:
        import torch
        info["torch"] = torch.__version__
        from . import gpu
        info["cuda"] = gpu.kind() == "cuda"
        info["gpus"] = [gpu.name(i) for i in range(gpu.count())] if gpu.available() else []
    except Exception as e:                        # noqa: BLE001
        info["torch"] = f"not importable: {e}"
        info["gpus"] = []
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                            timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["nvidia_smi"] = ""
    info["gpu_list"] = _smi_gpus()           # every GPU of the node (the lane's GPU survey: lanes.record_job_survey)
    info["env"] = {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                               "SLURM_JOB_ID", "SLURM_JOB_NODELIST",
                                               "LSB_JOBID", "PBS_JOBID", "JOB_ID", "TMPDIR", "CELERIS_SCRATCH",
                                               "CELERIS_SCRATCH_GB") if k in os.environ}
    s = os.path.expandvars(os.environ.get("CELERIS_SCRATCH", ""))
    if s:
        try:
            os.makedirs(s, exist_ok=True)
            u = shutil.disk_usage(s)
            info["scratch"] = dict(path=s, free_gb=round(u.free / 1e9, 1), writable=os.access(s, os.W_OK))
        except OSError as e:
            info["scratch"] = dict(path=s, error=str(e))
    _write_json(os.path.join(outdir, "result.json"), info)
    return info


def test_lane(project: Project, lane: dict) -> str:
    """Submit a tiny job to a lane (saved or not) that reports what the node sees (probe); returns the test's id
    (test_state follows it). A saved lane whose commands wait for approval, or a lane from the editor that carries
    such commands unchanged, is refused (lanes.require_approved, lanes.unapproved_like)."""
    lanes.require_approved(lane)
    lanes.unapproved_like(project, lane)
    lane = lanes.validate(lane)
    if why := project_path_problem(project, lane):     # (before anything is written or submitted)
        raise lanes.LaneError(why)
    tid = f"{lane['name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    d = os.path.join(project.root, "cluster_tests", tid)
    os.makedirs(d, exist_ok=True)
    short = dict(lane, time="00:10:00" if lane["time"] else "")
    import shlex
    cmd = f"{lane['python']} -u -m celeris.cluster probe {shlex.quote(lanes.to_node(lane, d))}"
    text = lanes.render(lanes.template_of(short), lanes.values(short, cmd, f"celeris_test_{lane['name']}",
                                                                lanes.to_node(lane, os.path.join(d, "test.log")),
                                                                lanes.to_node(lane, d)))
    script = os.path.join(d, "submit.sh")
    with open(script, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    rec = dict(id=tid, lane=lane, dir=d, submitted=time.time(), cluster_id=None, state="submitting", where="")
    try:
        rec["cluster_id"] = lanes.submit(lane, script)
        rec["state"] = "pending"
    except lanes.LaneError as e:
        rec.update(state="failed", error=str(e))
    _write_json(os.path.join(d, "test.json"), rec)
    _tests[tid] = rec
    return tid


def test_state(project: Project, tid: str) -> dict:
    """A lane test: state (submitting / pending / running / finished / failed), where, the node's result, the end of
    its log."""
    rec = _tests.get(tid)
    d = os.path.join(project.root, "cluster_tests", os.path.basename(tid))
    if rec is None:
        try:
            with open(os.path.join(d, "test.json"), encoding="utf-8") as f:
                rec = _tests[tid] = json.load(f)
        except (OSError, ValueError):
            raise KeyError(f"no lane test {tid!r}") from None
    if rec["state"] in ("finished", "failed"):
        return rec
    if os.path.exists(os.path.join(d, "result.json")):
        try:
            with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
                rec.update(state="finished", result=json.load(f), where="")
        except (OSError, ValueError):
            pass
        else:
            rec["log"] = _tail(os.path.join(d, "test.log"), 12)
            try:                                  # the node's GPUs into the lane's survey (a saved lane only)
                rec["survey"] = lanes.record_job_survey(project, rec["lane"]["name"], rec["result"])
            except Exception as e:                # noqa: BLE001 - the test's own answer still counts
                rec["survey_error"] = f"{type(e).__name__}: {e}"
            _write_json(os.path.join(d, "test.json"), rec)
            return rec
    now = time.time()
    if now - rec.get("asked", 0) >= 3 and rec.get("cluster_id"):
        rec["asked"] = now
        try:
            st = lanes.status(rec["lane"], [str(rec["cluster_id"])]).get(str(rec["cluster_id"]))
        except lanes.LaneError as e:
            rec["where"] = str(e)
            return rec
        if st and st["state"] in ("pending", "running"):
            rec.update(state=st["state"], where=lanes.describe_state(rec["lane"], st), gone=None)
        else:
            rec.setdefault("gone", None)
            rec["gone"] = rec["gone"] or now
            rec["why"] = (st or {}).get("reason") or ""
            if now - rec["gone"] > 30:
                rec.update(state="failed", log=_tail(os.path.join(d, "test.log"), 12),
                           error=(f"cluster job {rec['cluster_id']} {rec['why']}: " if rec["why"] else
                                  f"cluster job {rec['cluster_id']} ended ") +
                           "without a result: is the project folder visible on the node at the same path (or set "
                           "the path mapping), and can the lane's Python import celeris (its setup lines)?")
                _write_json(os.path.join(d, "test.json"), rec)
    return rec


def main(argv=None):
    """python -m celeris.cluster run <project> <job id> --chain 4,5,6 | probe <folder>"""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("project")
    r.add_argument("job", type=int)
    r.add_argument("--chain", default="")
    r.add_argument("--part", type=int, default=None)
    p = sub.add_parser("probe")
    p.add_argument("folder")
    a = ap.parse_args(argv)
    if a.cmd == "probe":
        print(json.dumps(probe(a.folder), indent=1))
        return 0
    chain = [int(x) for x in a.chain.split(",") if x.strip()] or [a.job]
    return run_node(a.project, a.job, chain, a.part)


if __name__ == "__main__":
    # `python -m celeris.cluster` runs this file as __main__, a second copy of the module beside the celeris.cluster
    # that the node's jobs import (pipeline._live, jobs._live_class2d / _live_refine3d: check_time). Run the imported
    # one, so the time-limit timer sets the NODE_END those loops read - with this copy's own NODE_END the fed jobs never
    # ended before the limit (LSF trial on a cluster: the movie chain was killed by the scheduler at -W 0:30).
    from celeris import cluster as _cluster
    sys.exit(_cluster.main())
