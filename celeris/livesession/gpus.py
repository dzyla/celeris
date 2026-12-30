# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""GPU sharing and turns: how the session's jobs share the cards (gpu_share), and which waiting job a continuous one
gives its GPU to between rounds. Part of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import socket
import time

from ..project import Job, Project
from . import control as _control
from . import jobs as _jobs
from . import state as _state

__all__ = ("_chain_gpu", "_exclusive_turns", "_fits", "_full_extract", "gpu_share", "_gpu_waiter", "_held_by_movies",
           "_movies_over", "_release_round", "ROOM_SETTLE_S", "_room_being_made", "_room", "_session_gpus", "SHARE_MIN_GB",
           "_share_params", "_share_queued", "_wait_key", "_wait_name", "_waiters", "_yield_candidates", "_yield_movies",
           "_yield_to", "_on_cpu", "_refine_elsewhere", "refine_budget")
# (the names this part owns: livesession/__init__.py forwards them)


def gpu_share(project: Project | None = None) -> dict:
    """How the session's jobs that keep running share the queue's GPUs (each holds a slot while it runs): jobs per GPU
    for the movie jobs (MotionCtf, Pick, Extract: a process each when started apart, light between movies), 2D and 3D
    (ab initio, refine). 3 GPUs or more: the movie jobs share one, 2D and 3D one each; 2: up to 3 jobs a GPU (the queue
    puts each where fewest run: the movie jobs spread over both, 2D and 3D beside them); 1: all five share it (each
    with its share of the memory: engine.gpu_share). Never more jobs on a card than hold SHARE_MIN_GB each (_fits): five
    on one 16 GB card were capped at 2.86 GiB each, and MotionCtf of 0.66 A/px movies failed. A limit explicitly
    chosen on the Live page overrides that calculation. None: as the job or machine says."""
    if project is not None and (limit := _state.load(project).get("jobs_per_gpu")):
        return dict(movies=limit, class2d=limit, three_d=limit)
    from ..scheduler import queue_gpus
    from ..livequota import allowed, get, gpu_count
    try:
        from .. import envs                      # (a worker environment kept for named GPUs only, envs.yaml auto: false,
        gpus = [g for g in queue_gpus() if envs.allowed("", g)]   # gets no session job: not a card to share out)
        n = gpu_count(project, gpus)            # (the session's GPU quota: its cards, not the queue's)
        if project is not None and get(project)["gpus"]:
            gpus = allowed(get(project), gpus) or gpus
    except Exception:                            # noqa: BLE001 - nvidia-smi missing: one
        gpus, n = [], 1
    if n >= 3:                                   # (the three movie jobs, each a process of its own, on one GPU)
        return dict(movies=min(3, _fits(gpus)), class2d=None, three_d=None)
    k = min(3 if n == 2 else 5, _fits(gpus))
    return dict(movies=k, class2d=k, three_d=k)


SHARE_MIN_GB = 6.0      # the least a session job gets of a shared card: a 0.66 A/px movie's frame stack alone is 4.39 GiB


def _fits(gpus) -> int:
    """How many session jobs a GPU of the queue holds at SHARE_MIN_GB each (engine.gpu_share caps each at the card less
    its headroom over the share): 2 on a 16 GB card, 3 on 24 GB, 5 (the session's five jobs) on 32, 48, 72 or 96 GB -
    each then has 6.2, 9.3, 13.8 or 18.5 GB; the smallest card of the queue sets it; 5 when the size is unknown. 1 when
    a GPU of the queue is in exclusive-process mode (gpu.exclusive_gpus: one process at a time; the jobs take turns,
    _exclusive_turns)."""
    from .. import gpu, gpulock
    try:
        table = gpulock.gpu_table()
        if set(gpus) & gpu.exclusive_gpus(table):
            return 1
        rows = {r["index"]: r for r in table}
        sizes = [rows[g]["total_gb"] for g in gpus if g in rows and rows[g].get("total_gb")]
    except Exception:                            # noqa: BLE001 - nvidia-smi missing
        sizes = []
    if not sizes:
        return 5
    total = min(sizes) * 2 ** 30
    usable = (total - max(0.1 * total, 1.5e9)) / 1e9
    return max(1, int(usable // SHARE_MIN_GB))


def _on_cpu() -> bool:
    """CELERIS_DEVICE=cpu: the session's jobs run on the CPU."""
    from .. import gpu
    return gpu._env_kind() == "cpu"


def _refine_elsewhere(project: Project) -> bool:
    """The session's refinements run on a cluster lane (the refine stage's job's, else its lane option): this
    machine's GPUs do not tell what they will have."""
    from .. import lanes
    from ..cluster import lane_of
    try:
        s = _state.load(project)["stages"]["refine"]
        rf = _state._stage_job(project, s)
    except Exception:                            # noqa: BLE001 - unreadable: as this machine
        return False
    if rf is not None:
        return lane_of(rf) is not None
    lane = (s.get("options") or {}).get("lane")
    return bool(lane) and lane != lanes.LOCAL


def refine_budget(project: Project) -> dict | None:
    """The GPU memory a refinement of the session plans with once it has its card to itself: engine.gpu_free on an
    idle card (engine.planned_free: the card less its headroom, CELERIS_VRAM_GB) of the smallest of the session's GPUs
    (gpulock.gpu_table; a GPU the table does not list: the smallest of the table), less the part of the particle
    store the 3D loader keeps on the GPU (jobs_sources.GPU_STORE_3D_GB). Not a share of the card: the rounds that
    matter run after the collection, when the movie jobs are gone (_share_params gives new 3D jobs the whole card); a
    round beside the movie jobs - also a later round of a continuous refinement started then, which keeps its share
    - may still refine at pad 1 and is flagged (review reason pad1_references). {free (bytes), gpu_gb, gpus}; None when the jobs
    run on the CPU (CELERIS_DEVICE=cpu), on a cluster lane (_refine_elsewhere: its GPUs are not this machine's) or no
    GPU memory is known (no nvidia-smi: a Mac's shared memory, AMD without the driver's table) - the extraction is
    then not binned for it (pipeline_jobs.live_box; box_px sets it). Asked where the session
    makes the job (the dashboard sees the session's GPUs; a job's process sees its own)."""
    from .. import gpulock
    from ..engine import planned_free
    from ..jobs_sources import GPU_STORE_3D_GB
    if _on_cpu() or _refine_elsewhere(project):
        return None
    try:
        table = [r for r in gpulock.gpu_table() if r.get("total_gb")]
    except Exception:                            # noqa: BLE001 - nvidia-smi missing or failing: unknown
        table = []
    if not table:
        return None
    try:
        gpus = _session_gpus(project)
    except Exception:                            # noqa: BLE001 - an invalid GPU list: every card of the table
        gpus = []
    rows = [r for r in table if r["index"] in set(gpus)] or table
    card = min(rows, key=lambda r: r["total_gb"])
    total = int(card["total_gb"] * 2 ** 30)      # (gpu_table: GiB, as nvidia-smi's MiB)
    free = max(0, planned_free(total) - int(GPU_STORE_3D_GB * 1e9))
    return dict(free=free, gpu_gb=round(card["total_gb"]), gpus=sorted(int(r["index"]) for r in rows))


def _session_gpus(project: Project) -> list[int]:
    """The queue's GPUs the session may use (its GPU quota's cards, else the queue's)."""
    from ..scheduler import queue_gpus
    from ..livequota import allowed, get
    gpus = queue_gpus()
    q = get(project)
    return (allowed(q, gpus) or gpus) if q["gpus"] else gpus


def _exclusive_turns(t) -> list[int]:
    """The session's GPUs in exclusive-process mode (gpu.exclusive_gpus): CUDA lets one process at a time use such a
    card, so the movie chain and 2D side by side failed "CUDA-capable device(s) is/are busy or unavailable" (a cluster
    node's GPU). There the queue and the ledger start one job per card (scheduler.place, gpulock), gpu_share gives one
    job a GPU (_fits), and the session hands the card over between its jobs: gpu_yield is turned on - the movie chain
    gives the GPU to a waiting 2D / 3D job between its passes (_yield_movies; on such a GPU a pass takes at most
    pipeline.LIVE_EXCLUSIVE_PASS movies, and a working chain yields too), 2D and the refinement give it back between
    rounds (_yield_to) - once per session, with a note. Back on ordinary GPUs the record is cleared. The GPUs found,
    [] for none (or when it cannot tell)."""
    from .. import gpu
    try:
        ex = sorted(set(_session_gpus(t.p)) & gpu.exclusive_gpus())
    except Exception:                            # noqa: BLE001 - no nvidia-smi, an invalid GPU list: as before
        return []
    if (t.d.get("exclusive_gpus") or []) == ex:
        return ex
    from ..scheduler import HOLD
    with HOLD, _state._locked(t.p):
        d = _state.load(t.p)
        if (d.get("exclusive_gpus") or []) == ex:
            return ex
        d["exclusive_gpus"] = ex                 # ([]: back on ordinary GPUs - gpu_yield stays as it is)
        d["gpu_yield"] = d.get("gpu_yield") or bool(ex)
        _state.save(t.p, d)
    t.d["exclusive_gpus"], t.d["gpu_yield"] = ex, d["gpu_yield"]
    if not ex:
        return ex
    one = len(ex) == 1
    t.note(f"GPU{'' if one else 's'} {', '.join(map(str, ex))} {'is' if one else 'are'} in exclusive-process mode (one "
           "process at a time): the session's jobs run one at a time there and hand the GPU over every few movies and "
           "between rounds")
    return ex


def _share_params(project: Project, j: Job | None, key: str, new: bool = False, *, pending_map: bool = False) -> dict:
    """jobs_per_gpu for a session job (gpu_share; live_share: set by the session), unless the user set the job's own:
    what to write on j (nothing when it has it already), or (new) the params of a new job made from template j."""
    if j is not None and j.params.get("jobs_per_gpu") and not j.params.get("live_share"):
        return {"jobs_per_gpu": j.params["jobs_per_gpu"]} if new else {}
    n = gpu_share(project).get("three_d" if key == "reconstruct" else key)
    if n and key != "movies" and not (d := _state.load(project)).get("jobs_per_gpu") and _movies_over(project):
        # A continuous refinement holds its slot until the last selection or reconstruction arrives.
        upstream = key in ("class2d", "reconstruct")
        rf = _state._stage_job(project, d["stages"]["refine"]) if upstream else None
        # The ledger cannot widen an exclusive hold once the older refinement starts.
        if not new and key == "three_d" and _jobs._is_live(j) and j.type == "Refine3D":
            pending_map = d.get("route") == "template" and not j.params.get("live_end")
        if not pending_map and not (_jobs._is_live(rf) and rf.status == "running" and _jobs._local(rf)):
            n = None                             # otherwise the finished movie chain frees the whole card
    if not n and not new and j is not None and j.params.get("live_share"):
        return {"jobs_per_gpu": None, "live_share": None}
    want = {"jobs_per_gpu": n, "live_share": True} if n else {}
    if new:
        return want
    return {} if j is not None and all(j.params.get(k) == v for k, v in want.items()) else want


def _movies_over(project: Project) -> bool:
    """The collection is over (the import stage's over) and no movie job of the project runs or waits to: 2D and 3D
    jobs made (or started again) from then on take the whole card instead of a share. On one 24 GB GPU the share is a
    third (gpu_share), and the 24-movie beta-gal replay's first refinement (box 450, D2) ran out of memory at 7.04 GiB
    after the collection had ended, with nothing else on the card."""
    if not _state.load(project)["stages"]["import"].get("over"):
        return False
    rows = project.jobs()
    busy = rows[rows["type"].isin(_state.LIVE_MOVIE) & rows["status"].isin(("running", "queued"))]
    return len(busy) == 0


def _share_queued(t, k: str, j: Job | None, key: str):
    """A queued session job without its GPU share (made before it, or by hand) gets it: else it waits for a GPU of
    its own beside the session's running jobs."""
    if j is not None and j.status == "queued":
        want = _share_params(t.p, j, key)
        if want:
            t.p.set_params(j, **want)


def _chain_gpu(project: Project, j: Job) -> str:
    """The GPU a movie job of the session goes to when it starts on its own (resumed, beside a running input): where
    another live movie job runs, when the movie jobs share one GPU (gpu_share, 3 GPUs or more). The queue put it on
    an idle GPU, which it then kept for the session: with motion on one, a restarted Pick on another and 2D on the
    third, ab initio and refine waited for the end of the collection. '' when it is free to go anywhere (fewer GPUs,
    its gpus set by the user, no other movie job running)."""
    if gpu_share().get("movies") != 3 or (_state.load(project).get("jobs_per_gpu") or 3) < 3:
        return ""
    own = str(j.params.get("gpus") or "auto").strip().lower()
    if own not in ("", "auto") and not j.params.get("live_gpus"):
        return ""                                    # the user's own choice
    rows = project.jobs()
    for r in rows[rows["status"] == "running"].itertuples():
        if int(r.id) == j.id or r.type not in _state.LIVE_MOVIE:
            continue
        o = project.job(int(r.id))
        g = o.params.get("run_gpus") or []
        if o.params.get("live") and g and o.params.get("run_device") not in ("cpu", "cluster") and \
                _room(int(g[0]), j.params.get("jobs_per_gpu") or 3):
            return ",".join(str(int(x)) for x in g[:1])
    return ""


def _room(g: int, share) -> bool:
    """GPU g has a slot for one more job sharing it (the machine's GPU ledger: holders + 1 within the smallest share of
    those holding it and this job's). A MotionCtf started as an ordinary job before the session took it holds its GPU
    alone (share 1, recorded when it claimed it): a DeepPick and an Extract pinned to that GPU would wait for it for
    hours. True when the ledger cannot be read (it decides when the job starts)."""
    try:
        from .. import gpulock
        led = gpulock.ledger()
        if led is None:
            return True
        from ..scheduler import queue_positional        # (g is the queue's number: the table its claims use)
        table = gpulock.claim_table(positional_ok=queue_positional())
        row = next((r for r in led.snapshot(table=table, indices=[g])["gpus"] if r["index"] == g), None)
    except Exception:                                # noqa: BLE001 - no nvidia-smi, no ledger: as before
        return True
    if row is None:
        return True
    return not row.get("excluded") and int(row.get("used") or 0) + 1 <= min(int(share or 1), int(row.get("limit") or 1))


def _full_extract(t):
    """The refinement's fixed-size selection may have a GPU job of its own outside the stage list."""
    rf = t.job("refine")
    if rf is not None:
        parts = (rf.params.get("live_round") or {}).get("particles") or rf.params.get("particles")
        full = _state._stage_job(t.p, {"job": parts})
        if full and full.params.get("live_snapshot"):
            return full
    return None


def _wait_key(t, job):
    """Keep local job numbers. A different project can have the same number."""
    from ..gpulock import job_key
    return job.id if job.root == t.p.root else job_key(job.root, job.id)


def _wait_name(t, job):
    return job.name if job.root == t.p.root else "another project"


def _waiters(t, jobs, peers):
    """Only the queue claims slots. Look for its refusals in other served
    catalogs too, rechecking readiness without starting or failing jobs there."""
    from .. import scheduler as q
    from ..review import hold
    for j in jobs:
        if j is not None:
            yield t.p, j
    for p in peers:
        try:
            rows = p.jobs()
            queued = rows[rows["status"] == "queued"]
            if queued.empty:
                continue
            status = q.input_status(p, rows)
            for jid in queued["id"]:
                j = p.job(int(jid))
                if j.status != "queued" or not p.summary_of(j).get("gpu_wait"):
                    continue
                live = q.live_ready(j, status, p)
                done = live or all(status.get(i) in q.DONE_OK for i in j.inputs)
                if not done and q.beside(p, j, status) is None:
                    continue
                if done and (not live or j.params.get("live_tm_extract")) and hold(p, j):
                    continue
                yield p, j
        except (OSError, ValueError, LookupError):
            continue  # another served project closed or changed during the pass


def _gpu_waiter(t, jobs, held, *, local_only=False, leaving=None):
    """A local job denied its slot, with work to do and no other eligible GPU free. leaving: {card: slots} the
    session's continuous jobs could give back, in turns - a waiter that would not start even then (its own limit of
    jobs on a card below what stays there: movie workers that keep their slots) is not one to stop for; each wait of
    2D or the refinement was ended for it, and it started no sooner."""
    from .. import gpulock, scheduler as q
    pool = None
    for project, j in _waiters(t, jobs, () if local_only else t.also):
        if j.status != "queued" or not _jobs._local(j) or j.params.get("live_paused") or \
                _wait_key(t, j) in t.made_room or not project.summary_of(j).get("gpu_wait"):
            continue
        if pool is None:
            pool = q.queue_gpus()
        from ..livequota import narrow
        mine, _why = narrow(project, j, pool)     # (the session's GPU quota: the cards it may use at all)
        want = q.job_gpus(j)
        cards = set(want if want is not None else q._auto_gpu_pool(j, mine))
        if not mine or not cards.issubset(mine):
            continue
        if not cards.issubset(pool) or not cards.intersection(held):
            continue
        if cards:                                # (one candidate card too: a refusal noted before a slot of it came free)
            # gpu_wait can be stale. Count shared processes once, including other
            # projects when the ledger is available. Never claim a slot here.
            led = gpulock.ledger()
            use = q.catalog_gpu_use(t.p, cards, t.also if led is None else ())
            limit = q.job_limit(j, q.machine_jobs_per_gpu(t.per))
            real, cap = dict(use), {}            # (the jobs there, and the most its holders allow: leaving below)
            if led is not None:
                table = gpulock.claim_table(positional_ok=q.queue_positional())
                for r in led.snapshot(table=table, indices=list(cards))["gpus"]:
                    g = r["index"]
                    if g not in cards:
                        continue
                    use[g] = real[g] = max(use[g], r["used"])
                    if r["excluded"] or (r["foreign"] and not j.params.get("gpu_busy_ok")):
                        cards.remove(g)
                        use.pop(g)
                    elif r["used"] and r["used"] >= r["limit"]:
                        use[g], cap[g] = limit, int(r["limit"])
            from .. import gpu
            if not cards.intersection(held) or q.place(j, use, limit, free_gb=q.free_gb_nvidia, eligible=cards,
                                                       exclusive=gpu.exclusive_gpus()):
                continue
            if leaving:                          # with the continuous jobs gone from their cards: would it start then?
                # (from the jobs really there: a card full by its holders' limit counted as the waiter's own
                # limit, 3 jobs on it read as 1 - one leaving made room for a waiter that runs alone)
                after = {g: max(0, real.get(g, n) - int(leaving.get(g, 0))) for g, n in use.items()}
                after = {g: limit if g in cap and n >= cap[g] else n for g, n in after.items()}
                if not q.place(j, after, limit, eligible=cards, exclusive=gpu.exclusive_gpus()):
                    continue
        if j.type in _state.LIVE_MOVIE and _jobs._is_live(j) and not j.params.get("live_end"):
            from ..pipeline import pending
            pv = pending(project, j)
            if pv is not None and not pv["todo"]:
                continue
        t.made_room.add(_wait_key(t, j))
        return j
    return None


def _yield_candidates(t, stages: list) -> list:
    """The session's jobs an idle movie worker makes room for: the stages' and the nodes' queued GPU rounds (left
    out, a node waiting behind idle movie workers waited for the end of the collection)."""
    from .. import livebranch
    return stages + [t.job("reconstruct"), t.job("class2d"), t.job("abinitio"), _full_extract(t), t.job("refine")] + \
        livebranch.queued_gpu_rounds(t.p)


def _yield_movies(t):
    """No room for all the workers: let one idle process return its slot between passes.
    Never change a GPU claim or kill a writer. A shared movie process yields as a unit."""
    if not t.d["gpu_yield"]:
        return
    from ..scheduler import _process_ending
    _room_being_made(t)                          # (whom 2D / the refinement is ending for: not a movie worker too)
    stages = [j for j in (t.job(k) for k in _state.MOVIE_STAGES) if j is not None and _jobs._local(j)]
    stages += [j for j in _control._merge_members(t.p, t.st.get("pick") or {}) if j.type in _state.LIVE_MOVIE and _jobs._local(j)
               and j.id not in {x.id for x in stages}]      # (the pick stage's extra pickers: movie workers too)
    for j in stages:
        target = j.params.get("live_yield")
        if not target:
            continue
        # The queue still shows its previous refusal until it has tried the returned slot.
        if j.status == "running" or (j.status == "cancelled" and
                                     (time.time() - _jobs._ended_at(t.p, j) < 15 or _process_ending(t.p, j))):
            t.made_room.add(target)
            return
    workers = [j for j in stages if j.status == "running" and j.type in _state.LIVE_MOVIE and _jobs._is_live(j)
               and j.params.get("run_live") and j.params.get("run_gpus")
               and j.params.get("run_host") == socket.gethostname() and j.params.get("run_pid")]
    if not workers:
        return
    candidates = _yield_candidates(t, stages)
    manual = {t.st[k].get("job") for k in _state.MOVIE_STAGES if not t.st[k]["auto"]}
    excl = set(t.d.get("exclusive_gpus") or ())
    for pid in dict.fromkeys(j.params["run_pid"] for j in workers):
        group = [j for j in workers if j.params["run_pid"] == pid]
        # on an exclusive-process GPU also while it works through a backlog: its passes there are at most
        # pipeline.LIVE_EXCLUSIVE_PASS movies, and it lets the GPU go at the next one (a waiting 2D waited for the
        # whole backlog before)
        states = ("waiting", "paused", "ending") + (("working",) if excl and
                                                    {int(g) for g in group[0].params["run_gpus"]} <= excl else ())
        if not all((t.p.summary_of(j).get("live") or {}).get("state") in states
                   and j.id not in manual and not j.params.get("live_stop") for j in group):
            continue
        wait = _gpu_waiter(t, candidates, group[0].params["run_gpus"])
        if wait is None:
            continue
        with _state._locked(t.p), t.p.transaction():
            if not _state.load(t.p)["gpu_yield"]:
                return
            # Stop or a new run can win while we look up GPU occupancy. Check
            # every member before writing any of them under the catalog lock.
            current = [t.p.job(j.id) for j in group]
            identity = ("run_host", "run_pid", "run_started", "run_gpus")
            if any(now.status != "running" or not _jobs._is_live(now) or not now.params.get("run_live")
                   or any(now.params.get(k) for k in ("live_stop", "live_replaced", "live_yield"))
                   or any(now.params.get(k) != old.params.get(k) for k in identity)
                   for old, now in zip(group, current)):
                return
            for j in current:
                t.p.set_params(j, live_yield=_wait_key(t, wait), _when=("running",))
        target = _wait_name(t, wait)
        t.note(f"{group[0].name} releases the GPU between passes for {target}")
        return


def _held_by_movies(t, c2: Job, wait) -> str:
    """Why a queued continuous 2D waits when the session's own movie jobs hold every slot of its GPU (one GPU of 24 GB:
    3 session jobs, gpu_share / _fits): it runs when one ends - at the latest when the collection is over."""
    if not wait:
        return ""
    share = int(c2.params.get("jobs_per_gpu") or 0)
    held = [j for j in (t.job(k) for k in _state.MOVIE_STAGES) if j is not None and j.status == "running"
            and j.params.get("run_gpus")]
    if not share or len(held) < share or len({int(g) for j in held for g in j.params["run_gpus"]}) != 1:
        return ""
    if int(held[0].params["run_gpus"][0]) in (t.d.get("exclusive_gpus") or []):
        return (f" - the session's movie jobs ({', '.join(f'{j.id:03d}' for j in held)}) use this GPU, which runs one "
                "process at a time (exclusive-process mode); they hand it to 2D after their current few movies")
    return (f" - the session's movie jobs ({', '.join(f'{j.id:03d}' for j in held)}) hold the {share} slots of this "
            f"GPU (the most its memory holds); 2D goes on when one ends, at the latest when the collection is over")


def _release_round(t, j, mem, waiter=None):
    # A setting change while looking up the waiter must win over this tick.
    from ..scheduler import stop
    with _state._locked(t.p):
        if t.d["gpu_yield"] and not _state.load(t.p)["gpu_yield"]:
            return False
        try:                                     # (live_yield_for: whom it made room for - _room_being_made)
            t.p.set_params(j, live_yield=True, live_yield_mem=mem, _when=("running",),
                           live_yield_for=None if waiter is None else ["memory" if mem else "gpu", _wait_key(t, waiter)])
            stop(t.p, j)
        except (ValueError, PermissionError):
            return False
    return True


ROOM_SETTLE_S = 15.0    # a continuous job stopped for a waiter this long ago (or its process still ending) is still
                        # making that room: the queue has not tried the returned slot yet


def _room_being_made(t, but: Job | None = None) -> None:
    """The waiters a continuous job of the session was stopped for at an earlier tick and whose room is still being
    made (that job's process is ending, or ended less than ROOM_SETTLE_S ago) count as served in this tick too
    (t.made_room). made_room was this tick's alone: 2D stopped for a round, the round still showed its refusal ten
    seconds later while 2D's process was going, and the refinement was stopped for the same round."""
    from ..scheduler import _process_ending
    for k in ("class2d", "refine"):
        j = t.job(k)
        if j is None or (but is not None and j.id == but.id) or not j.params.get("live_yield"):
            continue
        told = j.params.get("live_yield_for")
        if not isinstance(told, (list, tuple)) or len(told) != 2:
            continue
        try:
            going = j.status == "running" or (j.status == "cancelled" and (
                time.time() - _jobs._ended_at(t.p, j) < ROOM_SETTLE_S or _process_ending(t.p, j)))
        except Exception:                        # noqa: BLE001 - (not readable: as before)
            going = False
        if going:
            t.made_room.add((told[1], "memory") if told[0] == "memory" else told[1])


def _yield_to(t, c2: Job, lv: dict, stages=_state.MOVIE_STAGES + ("refine",)) -> Job | None:
    """A job of the session (a movie stage's: MotionCtf, Pick, Extract; or the continuous refinement with a round to
    run) refused a GPU slot that the running continuous job c2 (2D, or the refinement) holds while it waits between
    rounds: that job (c2 then stops and is queued again behind it), else None. On one 24 GB GPU the session runs 3 jobs
    (gpu_share); with the Extract stopped and started again, 2D took its slot, the Extract waited for it and 2D for new
    particles - for ever (an acceptance run). With two GPUs left to the session (the others held by other
    projects' jobs) the waiting refinement held one and 2D sat queued for it: they take turns."""
    if c2.status != "running" or lv.get("state") not in ("waiting", "paused") or not _jobs._local(c2):
        return None                               # (on a cluster lane: the node's GPU, not one of this machine's)
    # Keep the 0.4.1 turns between movie stages, 2D and refinement, and give the Live nodes' rounds a turn. The other
    # waiters (ab initio, a full-size extraction, template reconstruction) are opt-in.
    extended = t.d["gpu_yield"]
    _room_being_made(t, c2)                       # (what another continuous job was stopped for a moment ago)
    mj = t.mem_for                                # the chain or reconstruction cannot start yet
    if not extended and mj is not None and mj.type == "Reconstruct":
        mj = None
    if mj is not None and mj.id != c2.id and (mj.id, "memory") not in t.made_room:   # (_oom_wait): one job between
        t.made_room.add((mj.id, "memory"))        # rounds stops for it per tick (replay 10: 2D's 2.2 GB process
        return mj                                 # beside the chain in a 10 GB limit)
    mine = {int(g) for g in (c2.params.get("run_gpus") or [])}
    if not mine:
        return None
    for k in stages:
        if not extended and k == "reconstruct":
            continue
        j = t.job(k)
        if j is None or j.id == c2.id or j.status != "queued" or not t.p.summary_of(j).get("gpu_wait"):
            continue
        want = str(j.params.get("gpus") or "auto")
        try:
            gs = {int(x) for x in want.split(",")} if want.replace(",", "").isdigit() else None
        except ValueError:
            gs = None
        if gs is None:
            from ..scheduler import queue_gpus
            try:
                gs = set(queue_gpus())
            except Exception:                    # noqa: BLE001 - nvidia-smi missing: no GPU to share
                gs = set()
        if gs & mine and j.id not in t.made_room:   # (one job stopped for it per tick: 2D and the refinement on two
            t.made_room.add(j.id)                     # GPUs, both waiting, both stopped for one Motion job)
            return j
    from ..livebranch import round_waiters       # (a node's round, a stream's catch-up job: always - "after each
    from ..livestream import waiters              # round" would otherwise wait for the collection's end on a busy
    if not extended:                             # session; replay 2's DensMod)
        leave = {}                               # what the session's continuous jobs hold of each card: all they can
        for k in ("class2d", "refine"):          # give back in turns (the movie workers keep theirs: no GPU yield)
            x = t.job(k)
            if x is not None and x.status == "running" and _jobs._local(x):
                for g in x.params.get("run_gpus") or []:
                    leave[int(g)] = leave.get(int(g), 0) + 1
        return _gpu_waiter(t, [*round_waiters(t), *waiters(t)], mine, leaving=leave)
    return _gpu_waiter(t, [t.job("abinitio"), _full_extract(t), *round_waiters(t), *waiters(t)], mine)
