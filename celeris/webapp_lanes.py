# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: the queue's settings, GPU locks, project settings, compute lanes, the machine and its monitor.
Moved from webapp.create.
"""
from __future__ import annotations

import os
import threading
import time

from .webtiming import step as _step


def add_routes(app, *, _bad_request, _batched, _check_rev, _guard_change, _kick, _prj, proj_state, _reap, _rows,
                _scheduler_commands, serving):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move)."""
    from fastapi import Body, HTTPException
    from . import access as _access

    @app.get("/api/project/queue")
    @_batched
    def project_queue():
        from .scheduler import queue_state
        prj = _prj()
        try:
            with _step("reap"):
                _reap(prj)
        except Exception:                            # noqa: BLE001 - the queue must still show
            pass
        from .scheduler import machine_jobs_per_gpu
        from .livesession import running_stages
        try:
            with _step("live"):
                live = running_stages(prj)               # the header's Live button shows a session that runs
        except Exception:                            # noqa: BLE001 - the queue must still show
            live = []
        s_ = serving.get(prj.root)
        with _step("rows"):
            rows = _rows(prj)
        with _step("queue_state"):
            qs = queue_state(prj, rows)
        with _step("gpus"):
            n_g = _n_queue_gpus()
        with _step("per_gpu"):
            per = machine_jobs_per_gpu(int(proj_state.get("jobs_per_gpu", 1)))
        from .lanes import user_clusters                # no GPU here and cluster lanes: GPU jobs wait (scheduler.claim_job)
        return dict(qs, auto_select=bool(s_ and s_.auto_select), jobs_per_gpu=per, n_gpus=n_g, live=live,
                    **({"no_gpu": True} if not n_g and user_clusters() else {}))

    n_gpus_at = []                                   # [(time.monotonic(), count)]

    def _n_queue_gpus():
        """len(scheduler.queue_gpus()), asked again every 30 s: without CUDA_VISIBLE_DEVICES it is nvidia-smi's table
        (gpulock.gpu_table, kept 2 s), which every tab's queue poll ran again (~0.1 s, two nvidia-smi calls)."""
        if n_gpus_at and time.monotonic() - n_gpus_at[0][0] < 30.0:
            return n_gpus_at[0][1]
        from .scheduler import queue_gpus
        n = len(queue_gpus())
        n_gpus_at[:] = [(time.monotonic(), n)]
        return n

    @app.post("/api/project/queue")
    def project_queue_set(body: dict = Body(...)):
        """{auto_select: bool}: a waiting Select job after every classification run from the queue (this project's,
        while this dashboard serves it); {jobs_per_gpu}: 1 = one job per GPU, 2 = a second job may share a GPU with
        >= 4 GB free. The machine's setting when the GPU ledger is on (gpulock.py), else this dashboard's (every project
        it serves) until it restarts."""
        from .gpulock import MAX_SLOTS, ledger
        from .scheduler import machine_jobs_per_gpu
        prj = _prj()
        s_ = serving.get(prj.root)
        if "auto_select" in body and s_ is not None:
            s_.auto_select = bool(body["auto_select"])
        if "jobs_per_gpu" in body:
            n = max(1, min(MAX_SLOTS, int(body["jobs_per_gpu"])))
            led = ledger()
            if led is not None:
                led.set_settings(jobs_per_gpu=n)
            else:
                proj_state["jobs_per_gpu"] = n
            _kick()
        return dict(auto_select=bool(s_ and s_.auto_select),
                    jobs_per_gpu=machine_jobs_per_gpu(int(proj_state.get("jobs_per_gpu", 1))))

    def _ledger_view():
        """The machine's GPU ledger for the pages: {on, dir, why, gpus, waiting, jobs_per_gpu, max_slots}."""
        from . import gpulock
        out = dict(gpulock.status(), max_slots=gpulock.MAX_SLOTS, default_dir=gpulock.DEFAULT_DIR)
        led = gpulock.ledger()
        if led is None:
            return out
        try:
            from .scheduler import queue_gpus, queue_positional
            return dict(out, **led.snapshot(table=gpulock.claim_table(positional_ok=queue_positional()),
                                            indices=queue_gpus()))
        except (OSError, TimeoutError) as e:          # (the page still shows what it can)
            return dict(out, error=str(e))

    @app.post("/api/project/gpulocks")
    def project_gpulocks(body: dict = Body(...)):
        """The machine's settings in the GPU ledger (every project and user of this machine reads them):
        {jobs_per_gpu, exclude: [GPU numbers]}."""
        from . import gpulock
        led = gpulock.ledger()
        if led is None:
            raise HTTPException(400, "the GPU locks are off: " + gpulock.status()["why"])
        vals = {}
        with _bad_request(ValueError, TypeError):
            if "jobs_per_gpu" in body:
                vals["jobs_per_gpu"] = int(body["jobs_per_gpu"])
            if "exclude" in body:
                from .scheduler import queue_positional          # (the names claims use: without nvidia-smi the
                table = gpulock.claim_table(positional_ok=queue_positional())                       # UUIDs)
                vals["exclude"] = [gpulock.uuid_of_index(int(g), table) for g in body["exclude"]]
        led.set_settings(**vals)
        _kick()
        return _ledger_view()

    @app.post("/api/project/settings")
    def project_settings(body: dict = Body(...)):
        """{job, settings}: new settings for a queued or waiting job (a Pick job's particle size once the micrographs
        are there: a waiting Pick job is then queued)."""
        from .scheduler import _KEEP, edit_job
        prj = _prj()
        with _bad_request(ValueError, TypeError, KeyError), _access.EDIT_LOCK:
            _check_rev(prj, body)
            _guard_change(prj, body["job"])
            # settings, where it runs (Run on: local or a cluster lane) and its GPU options in one change, each checked
            # before any is made (a lane refused after a mask change had made the job again)
            j = edit_job(prj, body["job"], settings=body.get("settings") or {},
                         lane=(body.get("lane") or None) if "lane" in body else _KEEP,
                         gpu_share=body.get("gpu_share") if "gpu_share" in body else None)
        _kick()
        return dict(job=j.name, status=j.status)

    # ------------------------------------------------------------------ compute lanes (lanes.py, cluster.py)
    @app.get("/api/project/lanes")
    def project_lanes():
        """Where jobs can run: the local lane's settings, the cluster lanes (user's and this project's), the built-in
        kinds (their scripts and commands) and the plain names of the lane fields (uimeta.LANE_FIELDS)."""
        from . import lanes
        from .uimeta import LANE_FIELDS, LANE_KINDS
        prj = _prj()
        try:
            ls, err = lanes.load(prj), ""
        except Exception as e:                       # noqa: BLE001 - a broken file: say so, show the local lane
            ls, err = {}, f"{lanes.user_path()}: {e}"
        try:
            loc = lanes.local_settings()
        except Exception:                            # noqa: BLE001
            loc = dict(scratch="", scratch_gb=0)
        import sys
        found = _scheduler_commands()
        from .scheduler import CPU_JOBS, ONE_GPU
        from .cluster import project_path_problem
        for ln in ls.values():                      # the GPU survey as the pages show it (lanes.survey_summary)
            ln["gpu_summary"] = lanes.survey_summary(ln)
            ln["path_problem"] = project_path_problem(prj, ln)    # (why this project's jobs cannot go there: shown
                                                                  # with the lane and where a job's lane is chosen)
        from .gpu import cpu_install
        return dict(local=loc, lanes=list(ls.values()), kinds=lanes.kinds_info(), fields=LANE_FIELDS, cpu_jobs=list(CPU_JOBS),
                    cpu_install=cpu_install(),       # (no GPU of its own: the forms leave the GPU section out)
                    one_gpu=list(ONE_GPU),
                    kind_names=LANE_KINDS, placeholders=list(lanes.PLACEHOLDERS), local_only=list(lanes.LOCAL_ONLY),
                    user_file=lanes.user_path(), project_file=os.path.join(prj.root, "project.json"),
                    project_root=prj.root, python_here=sys.executable, found=found, error=err,
                    defaults=lanes.DEFAULTS, default_lane=lanes.default_lane(prj))

    machine_memo: dict = {}                          # (the queue's GPUs) -> (monotonic time, gpu_inventory's table)

    @app.get("/api/project/machine")
    def project_machine():
        """This machine for the Compute & storage page: the GPUs the queue places jobs on (name, memory, local jobs
        on each), jobs per GPU, and what limits them (CELERIS_DEVICE, CUDA_VISIBLE_DEVICES)."""
        import socket

        from . import gpu as gpu_
        from .scheduler import gpu_inventory, gpus_in_use, queue_gpus
        n = gpu_.machine_count()                     # (nvidia-smi's: this process opens no GPU context, gpu.host_only)
        pool = queue_gpus()                          # nvidia-smi numbers: what a job's gpus setting names
        try:
            use = gpus_in_use(_prj(), pool)
        except Exception:                            # noqa: BLE001 - the page must still show
            use = {}
        # nvidia-smi's table kept 5 s (70-250 ms a call; asked at every New job form and Compute page open)
        import time as _t
        now, key = _t.monotonic(), tuple(pool) if isinstance(pool, (list, tuple)) else pool
        hit = machine_memo.get(key)
        if hit and now - hit[0] < 5.0:
            gl = [dict(g) for g in hit[1]]
        else:
            gl = gpu_inventory(pool)
            machine_memo.clear(); machine_memo[key] = (now, [dict(g) for g in gl])
        for g in gl:
            g["jobs"] = int(use.get(g["index"], 0))
        from .scheduler import machine_jobs_per_gpu
        from .lanes import user_clusters                # no GPU here and cluster lanes: GPU jobs wait (scheduler.claim_job)
        return dict(gpus=gl, n_gpus=n, kind=gpu_.machine_kind(), jobs_per_gpu=machine_jobs_per_gpu(int(proj_state.get("jobs_per_gpu", 1))),
                    visible=os.environ.get("CUDA_VISIBLE_DEVICES"), host=socket.gethostname(), locks=_ledger_view(),
                    **({"no_gpu": True} if not pool and user_clusters() else {}))

    monitor_state, monitor_lock = {}, threading.Lock()

    @app.get("/api/project/monitor")
    @_batched
    def project_monitor(brief: int = 0):
        """The resource monitor (monitor.py, web/monitor.js): this machine's samples (GPUs with the jobs on them, CPU,
        memory, load; every monitor.INTERVAL_S while asked; brief=1: the last 40, for the header), its disks (project,
        scratch) and the project's jobs on cluster lanes with their nodes' samples. Reads the catalog's running jobs
        and a few small files per cluster job: no walk of the project."""
        from . import monitor, scratch
        if "sampler" not in monitor_state:
            monitor_state["sampler"] = monitor.Sampler()
        hist = monitor_state["sampler"].history()
        prj = _prj()
        last = dict(hist[-1]) if hist else {}
        if last.get("gpus"):
            # the jobs on each GPU (process trees under /proc) and the ledger's slots: once per sample (every
            # INTERVAL_S) on a thread of its own, not per tab and poll - with 16 tabs and 20 jobs running it was ~45 %
            # of the request threads' time; a poll meanwhile answers with the last sample's
            key = (prj.root, last.get("t"))
            raw = last["gpus"] = monitor.assign_slots([dict(g) for g in last["gpus"]])

            def on_gpus():
                try:
                    v = (key, monitor.jobs_on_gpus(prj, raw, rows=_rows(prj)),
                         {g["index"]: g for g in _ledger_view().get("gpus") or []})
                    monitor_state["on_gpus"] = v
                    return v
                finally:
                    monitor_state["on_busy"] = False
            with monitor_lock:
                hit = monitor_state.get("on_gpus")
                if hit is None or hit[0][0] != prj.root:      # nothing to show yet: here (once)
                    monitor_state["on_busy"] = True
                    hit = on_gpus()
                elif hit[0] != key and not monitor_state.get("on_busy"):
                    monitor_state["on_busy"] = True
                    threading.Thread(target=on_gpus, daemon=True, name="monitor-jobs").start()
            on, lock = hit[1], hit[2]
            last["gpus"] = [dict({k: v for k, v in g.items() if k != "procs" and not k.startswith("_")},
                                 jobs=on.get(g.get("id") or g["index"], []), procs=len(g.get("procs") or []),
                                 slots={k: lock[g["slot"]][k] for k in ("used", "limit", "holders", "foreign", "excluded")}
                                 if g.get("slot") in lock else None) for g in raw]
        order = [g.get("id") for g in (hist[-1].get("gpus") or [])] if hist else []     # (a sample that lacks a device: None there)

        def _hist(s):
            by = {g.get("id"): g for g in s.get("gpus") or []}
            return [[by[i]["util"], by[i]["mem_used_gb"]] if i in by else [None, None] for i in order]
        slim = [dict(t=s["t"], cpu=s["cpu"], mem=s["mem_used_gb"], gpu=_hist(s)) for s in hist[-40 if brief else None:]]
        out = dict(now=time.time(), interval_s=monitor.INTERVAL_S, cpus=os.cpu_count(), last=last, history=slim)
        if not brief:
            try:
                sc = scratch.config(prj).dir
            except Exception:                        # noqa: BLE001
                sc = ""
            out["disks"] = [dict(label=lab, path=pth, **(monitor.disk(pth) or {}))
                            for lab, pth in (("project", prj.root), ("scratch", sc)) if pth and os.path.isdir(pth)]
            out["lanes"] = monitor.cluster_jobs(prj)
        return out

    def _imported_read(lanes, body: dict, ln: dict):
        """An imported lane's commands (a colleague's lanes.yaml, another project's lane) run under this account: its
        Test and Save go on only once the editor's "I have read these commands" was ticked (the editor shows them
        unfolded, lanes.import_plan's commands)."""
        if body.get("imported") is True and lanes.command_fields(ln) and body.get("commands_read") is not True:
            raise lanes.LaneError("this imported lane runs commands of its own (shown in the editor): read them and "
                                  "tick 'I have read these commands' first")

    @app.post("/api/project/lanes")
    def project_lanes_save(body: dict = Body(...)):
        """{lane: {...}, scope: user | project, old_name}: add or change a cluster lane; {local: {scratch, scratch_gb}}:
        the local lane's settings."""
        from . import lanes
        with _bad_request(ValueError, TypeError):
            if "local" in body:
                return dict(local=lanes.save_local(body["local"] or {}))
            prj, ln, scope = _prj(), body.get("lane") or {}, body.get("scope") or "user"
            _imported_read(lanes, body, ln)
            try:                                    # a project lane typed or saved here: its commands are approved -
                lanes.unapproved_like(prj, ln)       # unless it is (a copy of) one waiting for approval, whose folded
                if body.get("old_name"):             # commands the user may not have read (the prompt shows them)
                    lanes.unapproved_like(prj, dict(ln, name=body["old_name"]))
                ok = True
            except lanes.LaneError:
                ok = False
            return dict(lane=lanes.save(prj, ln, scope, body.get("old_name") or None, approve_=ok and scope == "project"))

    @app.get("/api/project/lanes/export")
    def project_lanes_export(name: str = ""):
        """lanes.yaml text of one cluster lane (name), or of all of them: what a colleague pastes into Import… (the
        GPU survey left out; path mapping, nodes left out, login shell and chain kept)."""
        from . import lanes
        with _bad_request(ValueError):
            ls = lanes.load(_prj())
            if name and name not in ls:
                raise lanes.LaneError(f"no cluster lane {name!r}")
            pick = [ls[name]] if name else list(ls.values())
            return dict(yaml=lanes.export_text(pick), names=[x["name"] for x in pick])

    @app.get("/api/project/lanes/sources")
    def project_lanes_sources():
        """The user's other projects with cluster lanes in their project.json (Import…'s "from another project")."""
        from . import lanes
        return dict(projects=lanes.import_sources(_prj()))

    @app.post("/api/project/lanes/import")
    def project_lanes_import(body: dict = Body(...)):
        """{text} (a lanes.yaml pasted or read from a file) or {project: root, names}: the import plan (lanes.import_plan:
        each lane validated as Save validates it, name clashes, free names, secrets). Saves nothing: a lane chosen goes
        into the lane editor, and its Save stores it."""
        from . import lanes
        with _bad_request(ValueError, TypeError):
            prj = _prj()
            if body.get("project"):
                root = str(body["project"])
                names = body.get("names") if isinstance(body.get("names"), list) else None
                return lanes.import_plan(prj, lanes.project_lanes(prj, root, names), source="project",
                                         source_root=os.path.normpath(os.path.abspath(os.path.expanduser(root))))
            return lanes.import_plan(prj, lanes.parse_lanes_text(body.get("text")), source="text")

    @app.post("/api/project/lanes/approve")
    def project_lanes_approve(body: dict = Body(...)):
        """{name, fingerprint}: approve the commands a project's lane carries (lanes.approve: kept in this account's own
        Celeris folder; fingerprint: only if they are still the ones the page showed)."""
        from . import lanes
        with _bad_request(ValueError, TypeError, KeyError):
            done = lanes.approve(_prj(), str(body["name"]), body.get("fingerprint") or None)
        _kick()
        return dict(approved=done)

    @app.post("/api/project/lanes/delete")
    def project_lanes_delete(body: dict = Body(...)):
        from . import lanes
        with _bad_request(ValueError, KeyError):
            lanes.delete(_prj(), body["name"], body.get("scope") or "user")
        return dict(ok=True)

    @app.post("/api/project/lanes/avoid")
    def project_lanes_avoid(body: dict = Body(...)):
        """{name, host, add: true}: leave a node out of a lane's submissions; {name, host} (or host null: all)
        takes it back (nodes a stuck job put on the list: cluster._stuck)."""
        from . import lanes
        with _bad_request(ValueError, KeyError):
            if body.get("add"):
                lanes.avoid_host(_prj(), body["name"], str(body["host"]), why="left out by hand")
            else:
                lanes.clear_avoided(_prj(), body["name"], body.get("host"))
        return dict(ok=True)

    @app.post("/api/project/lanes/preview")
    def project_lanes_preview(body: dict = Body(...)):
        """The submit script a lane makes (for a stand-in job): what Save would submit."""
        from . import lanes
        with _bad_request(ValueError, TypeError):
            ln = lanes.validate(body.get("lane") or {})
            given = body.get("lane") or {}           # the editor sends no records (lanes.KEPT): the saved lane's, as
            old = lanes.load(_prj()).get(ln["name"]) or {}   # Save keeps them (its survey: Slurm's several nodes)
            for k in lanes.KEPT:
                if k not in given and old.get(k):
                    ln[k] = old[k]
            prj = _prj()
            cmd = f"{ln['python']} -u -m celeris.cluster run {lanes.to_node(ln, prj.root)} 12 --chain 12"
            return dict(script=lanes.render(lanes.template_of(ln), lanes.values(
                ln, cmd, f"celeris_{os.path.basename(prj.root)}_012", lanes.to_node(ln, os.path.join(
                    prj.root, "jobs", "012_example", "j012_cluster.log")),
                lanes.to_node(ln, os.path.join(prj.root, "jobs", "012_example")))))

    @app.post("/api/project/lanes/survey")
    def project_lanes_survey(body: dict = Body(...)):
        """{name}: ask the lane's scheduler for its nodes and their GPUs (one command, lanes.survey_scheduler) and keep
        it with the lane; the survey as the pages show it. A lane Test job adds nvidia-smi of its node."""
        from . import lanes
        with _bad_request(ValueError, TypeError, KeyError):
            return dict(survey=lanes.survey_scheduler(_prj(), str(body["name"])))

    @app.post("/api/project/lanes/test")
    def project_lanes_test(body: dict = Body(...)):
        """{lane: {...}} or {name}: submit a tiny job that reports what the node sees (cluster.probe)."""
        from . import cluster, lanes
        prj = _prj()
        with _bad_request(ValueError, TypeError):
            ln = body.get("lane") or lanes.get(prj, body.get("name") or "")
            _imported_read(lanes, body, ln)
            return dict(test=cluster.test_lane(prj, ln))

    @app.get("/api/project/lanes/test")
    def project_lanes_test_state(id: str):
        from . import cluster
        try:
            r = cluster.test_state(_prj(), id)
        except KeyError as e:
            raise HTTPException(404, str(e))
        return {k: v for k, v in r.items() if k != "lane"}
