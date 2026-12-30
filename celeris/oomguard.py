# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Out of memory: the kernel's out-of-memory killer (also a cgroup's, inside a memory limit) takes a job, never the
dashboard. Every job process the queue starts raises its own /proc/self/oom_score_adj (JOB_OOM_SCORE_ADJ; raising
needs no privilege, the processes it starts inherit it) while the dashboard keeps 0, so when memory runs out the
kernel picks a job; the dashboard sees it end (exit code -9) and says "out of memory" when the machine's (or its
cgroup's) out-of-memory kill count went up while the job ran (kills / explain). Linux only: elsewhere a no-op.

Replay 5 of a series of fault replays: a Live session in a 10 GB
memory limit, 4 min in - the kernel killed the dashboard with its jobs (all scored 0), and systemd's default
OOMPolicy=stop ended the whole unit; a dashboard run as a systemd service needs OOMPolicy=continue
(docs/guide-shared.md "Running the dashboard as a service")."""
from __future__ import annotations

import os
import sys

from .jobrules import MOVIE_JOBS

JOB_OOM_SCORE_ADJ = 800          # (-1000 .. 1000; the dashboard keeps 0)
MOVIE_OOM_SCORE_ADJ = 300        # a movie chain's process (MotionCtf / Pick / Extract): taken after any other job. It
# must keep up with the movies as they come; 2D and refinements go on from their last round. The kernel's badness is
# resident memory + adj / 1000 x the limit, so in a 10 GB limit the chain goes first only when it holds 5 GB more than
# the largest other job (replay 10: the chain, the largest process at 3.7 GB, was taken 17 times)
MOVIE_TYPES = MOVIE_JOBS                         # (a job of these types starts the movie chain)


def adj_for(job_type: str) -> int:
    """The oom_score_adj a job's process raises itself to: the movie chain's lower than every other job's."""
    return MOVIE_OOM_SCORE_ADJ if job_type in MOVIE_TYPES else JOB_OOM_SCORE_ADJ


def raise_own_score(adj: int = JOB_OOM_SCORE_ADJ) -> int | None:
    """This process (a job's) the kernel's first choice when memory runs out: its oom_score_adj raised to adj (never
    lowered - that would need privilege). Returns the value now, None where there is none (not Linux)."""
    if not sys.platform.startswith("linux"):
        return None
    p = "/proc/self/oom_score_adj"
    try:
        with open(p) as f:
            now = int(f.read().strip() or 0)
        if now < adj:
            with open(p, "w") as f:
                f.write(str(int(adj)))
            now = int(adj)
        return now
    except (OSError, ValueError):
        return None


ENV = "CELERIS_OOM_ADJ"           # read by apply() in each worker's entry point - never at import, never by a dashboard


def apply() -> int | None:
    """A worker's entry point (`python -m celeris.<worker>` started with child_env): raise this process's own
    oom_score_adj to ENV's value. A dashboard entry never calls it and drops ENV (drop): a dashboard started from a
    process that has ENV (a restart from a job's shell, a terminal that inherited it) keeps its own score."""
    v = os.environ.get(ENV)
    if not v:
        return None
    try:
        return raise_own_score(int(v))
    except ValueError:
        return None


def drop(env: dict | None = None) -> dict:
    """ENV taken out of env (default os.environ, in place): a dashboard's own environment and the one it starts
    another dashboard with."""
    e = os.environ if env is None else env
    e.pop(ENV, None)
    return e


def child_env(env: dict | None = None, adj: int = JOB_OOM_SCORE_ADJ) -> dict:
    """The environment for a process the dashboard starts to do work (a job, a model editor's worker, a render, the
    checksum hasher ...): env (default this process's) with ENV set; the worker's entry point calls apply() and raises
    its own oom_score_adj - never the dashboard, which keeps its own. Every such launch site uses it and every such
    entry point calls apply() (tests/test_live_faults.py walks them)."""
    out = dict(os.environ if env is None else env)
    out[ENV] = str(int(adj))
    return out


def score_of(pid: int) -> int | None:
    try:
        with open(f"/proc/{int(pid)}/oom_score_adj") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def kills() -> int | None:
    """Out-of-memory kills so far: the machine's (/proc/vmstat oom_kill) plus this process's cgroup's (memory.events
    oom_kill, cgroup v2: a memory limit's own killer), None when neither can be read."""
    if not sys.platform.startswith("linux"):
        return None
    n, seen = 0, False
    try:
        with open("/proc/vmstat") as f:
            for line in f:
                if line.startswith("oom_kill "):
                    n += int(line.split()[1])
                    seen = True
                    break
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/self/cgroup") as f:
            cg = next((x.split("::", 1)[1].strip() for x in f if x.startswith("0::")), None)
        if cg:
            with open(os.path.join("/sys/fs/cgroup", cg.lstrip("/"), "memory.events")) as f:
                for line in f:
                    if line.startswith("oom_kill "):
                        n += int(line.split()[1])
                        seen = True
    except (OSError, ValueError, StopIteration):
        pass
    return n if seen else None


def explain(code: int | None, before: int | None) -> str | None:
    """'out of memory ...' for a job process that ended killed (SIGKILL: exit code -9 / 137, or unknown) while the
    out-of-memory kill count went up since `before`; else None."""
    if before is None or (code is not None and code not in (-9, 137)):
        return None
    now = kills()
    if now is None or now <= before:
        return None
    return ("out of memory: the kernel's out-of-memory killer ended the job's process (an out-of-memory kill on this "
            "machine while it ran) - fewer jobs beside it, more memory, or a smaller job")


def tree_rss(pid: int) -> int:
    """Resident bytes of a process and every process under it (a movie chain's decode workers): the sampled peak of a
    job is what an out-of-memory retry waits to have free."""
    if not sys.platform.startswith("linux"):
        return 0
    seen, todo, anon, shm = set(), [int(pid)], 0, 0
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith("RssAnon:"):
                        anon += int(line.split()[1]) * 1024
                    elif line.startswith("RssShmem:"):
                        shm += int(line.split()[1]) * 1024
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    todo += [int(x) for x in f.read().split()]
        except (OSError, ValueError):
            continue
    return anon + max(shm, _owned_shared(seen))


def _owned_shared(pids) -> int:
    """Bytes of the shared blocks in /dev/shm named for these processes (movieio.new_shared): decoded movies between
    a decode worker and the GPU loop are mapped by neither for a while, yet count against the memory limit."""
    from .movieio import SHM_PREFIX
    want = {str(int(p)) for p in pids}
    total = 0
    try:
        for n in os.listdir("/dev/shm"):
            if n.startswith(SHM_PREFIX) and n[len(SHM_PREFIX):].split("_", 1)[0] in want:
                try:
                    total += os.path.getsize(os.path.join("/dev/shm", n))
                except OSError:
                    pass
    except (OSError, ValueError):
        return 0
    return total


def killed_for_memory(err) -> bool:
    """A job's error that says the kernel ended it for memory: explain's words, written only when the out-of-memory
    kill count went up while it ran. A SIGKILL alone ("exit code -9") is not one: a user, an administrator or another
    program sends it too (a job stopped by kill -9 with 475 GB free would otherwise be reported, and waited for, as an
    out-of-memory kill) - process_end says "ended by a signal" for it. Nor is a text that names memory among possible
    causes (runstate's lost run: "killed, out of memory, out of time or ...")."""
    return "out-of-memory killer" in str(err or "").lower()


def killed_by_signal(err) -> bool:
    """A job's error that says its process was ended by SIGKILL, for memory or not (process_end's words)."""
    e = str(err or "").lower()
    return "exit code -9" in e or "exit code 137" in e or killed_for_memory(e)


def process_end(code: int | None, oom: str | None, before: int | None = None) -> str:
    """The error of a job process that ended without recording why: explain's out-of-memory words when the kill
    count says so, "ended by a signal" for a SIGKILL without that evidence (said as from outside only when the count
    was read before and after it: `before`, the run's run_oom_kills), else its exit code."""
    if oom:
        return f"{oom} (exit code {code})"
    if code in (-9, 137):
        counted = before is not None and kills() is not None
        return (f"the job's process was ended by a signal (SIGKILL, exit code {code})"
                + (" from outside: a user, an administrator or another program" if counted else
                   "; whether the kernel ended it for lack of RAM cannot be read on this machine"))
    return f"the job's process ended (exit code {code})"


SHRINK = {"MotionCtf": "one movie worker and one movie decoded ahead (the gain estimate reading one movie at a time)", "Pick": "", "Extract": "",
          "Refine3D": "half the host memory for the particle store", "HeteroRefine": "half the host memory for the "
          "particle store", "InitialModel": "half the host memory for the particle store"}

