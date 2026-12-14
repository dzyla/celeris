# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: the /api/* Session endpoints (one data set held in memory for 2D runs, kept for scripts and
tests). Moved from webapp.create.

Access (docs/multi-user.md "The single-dataset 2D endpoints"): access.Access applies the project's roles as to any
route (POSTs: access.ROUTES, edit; the machine's files and the recent list: GET_RULES, edit; other GETs: any user).
The data set in memory is the dashboard's one slot, not a project's, so it is tied to the project whose user loaded it
(st.owner_root): a project user sees or changes it only when it was loaded in their own project, and a data set a
project user loaded is not served to requests without one. Loading replaces whatever is in memory (its results are
saved in its own work folder and come back when that file is loaded again). Nothing changes while no project user is
involved (owner None, no user: as before).
"""
from __future__ import annotations

import base64
import os
import time

import numpy as np
from fastapi import Request    # (module level: annotations are strings here, read in these globals)

from .engine import SPEED_PRESETS


def add_routes(app, *, _bad_request, _defaults, discover, GROUPS, list_dir, load_changes, LOAD_KEYS, load_kwargs, peek,
                POLARITY_UI, _prj, _progress, RUN_KEYS, run_params, _runs, sess, set_counts, settings_meta, st, submit,
                tile_png, _named_project=lambda req: None):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move)."""
    from fastapi import Body, HTTPException
    from fastapi.responses import Response
    from .session import Session
    from .optimize import apply as apply_settings, optimize
    from . import access, users

    def _requester() -> str | None:
        """The project of the request's project user (None: no project user - a project without users, a script)."""
        cur = access.current()
        return cur["root"] if cur else None

    def _foreign() -> str | None:
        """Why the data set in memory (and its run and log) is not this request's to see or change, else None: a
        project user only sees one loaded in their own project; a request without a project user does not see one a
        project user loaded while that project still has users."""
        if st.session is None and st.job is None:
            return None                              # (nothing in memory: nothing to keep apart)
        own, mine = st.owner_root, _requester()
        if own == mine or (mine is None and (own is None or not users.has_users(own))):
            return None
        return ("the 2D data set in this dashboard's memory was loaded " + ("in another project" if own else
                "outside this project") + ": only the users of the project it was loaded in see or change it")

    def mine():
        """The loaded Session, when it is this request's (else 403); 400 when none is loaded."""
        why = _foreign()
        if why:
            raise HTTPException(403, why)
        return sess()

    def _start_job(make, what):
        """make(project) -> (job, fn) under the GPU-job lock (no second job is made while one runs); fn runs on the
        job thread, a failure marks the job failed."""
        prj = _prj()
        rec = dict(error=None)

        def prepare():
            try:
                j, fn = make(prj)
            except ValueError as e:
                rec["bad"] = str(e)
                raise
            rec["job"] = j

            def work():
                try:
                    fn()
                except Exception as e:
                    rec["error"] = repr(e)
                    prj.set_status(j, "failed", dict(error=repr(e)))
                    raise
            return j.name, work
        try:
            name, rec["thread"] = submit("project", what, None, prepare=prepare)
        except ValueError as e:
            raise HTTPException(400, rec.get("bad") or str(e))
        j = rec["job"]
        _runs(prj.root)[name] = rec
        return dict(job=j.name)

    @app.get("/api/defaults")
    def defaults():
        """load/run: plain default values (as before); meta: label, unit, help, group, type per setting."""
        d = _defaults()
        return dict(load={k: d[k] for k in LOAD_KEYS}, run={k: d[k] for k in RUN_KEYS},
                    meta=settings_meta(), groups=GROUPS,
                    presets=SPEED_PRESETS)

    # ------------------------------------------------------------------ file discovery
    @app.get("/api/browse")
    def browse(request: Request, path: str = "", hidden: bool = False, sort: str = "name", ext: str = ""):
        """List a directory (default: folder of the last loaded file, else home): dirs, particle files, others."""
        if not path:
            last = st.recent.read().get("last_dir")
            path = last if last and os.path.isdir(last) else os.path.expanduser("~")
        elif not os.path.isabs(os.path.expanduser(path)):     # a project path (an uploaded file: models/x.cif) - in the
            root = _named_project(request)                   # project the page names, never the dashboard process's
            if root is not None:                             # working directory nor another project. A request
                if not isinstance(root, str):                # naming none (a dashboard without a project, a script):
                    return root                              # the working directory's, as before. (409: that project
                path = os.path.join(root, path)              # is not served here - the pages know the answer)
        return list_dir(path, show_hidden=hidden, sort=sort, ext=ext)

    @app.get("/api/discover")
    def discover_ep(path: str):
        """Jobs with particle outputs in the cryoSPARC / RELION project containing `path` (newest first)."""
        return discover(path)

    @app.get("/api/peek")
    def peek_ep(path: str):
        """Format and particle count of one candidate input file."""
        return peek(path)

    @app.get("/api/recent")
    def recent():
        return st.recent.read()

    @app.post("/api/recent")
    def recent_edit(body: dict = Body(...)):
        if body.get("remove"):
            return st.recent.remove(body["path"])
        return st.recent.add(body["path"], **{k: body.get(k) for k in ("project_dir", "count", "format")})

    # ------------------------------------------------------------------ jobs
    @app.post("/api/load")
    def load(body: dict = Body(...)):
        path = os.path.abspath(os.path.expanduser(str(body.get("path") or "").strip()))
        if not body.get("path") or not os.path.isfile(path):
            raise HTTPException(400, f"not found: {path}" if body.get("path") else "no particle file given")
        wd = body.get("workdir") or os.path.join(st.workdir, os.path.basename(os.path.dirname(os.path.abspath(path)))
                                                   + "_" + os.path.splitext(os.path.basename(path))[0])
        owner = _requester()
        if st.job and not st.job.get("done") and _foreign():
            raise HTTPException(409, "busy: a 2D run of another project holds the dashboard's 2D slot")
        held = {}

        def claim():
            """Under the slot's lock, once it is free: the data set in memory changes hands now - another project's
            (or one loaded without a project user) is out of sight from here on, its run's log too."""
            if owner != st.owner_root:
                held["old"], st.session = st.session, None
                st.log.clear()
                st.optimizer = None
            st.owner_root = owner
            return os.path.basename(path), job

        def job():
            from . import gpu
            if gpu.is_host():                    # the old 2D API classifies in this process, on its GPU: from now on this
                gpu.host_only(False)             # dashboard holds a GPU context, as it always did for these endpoints
                st._log("[load] the /api 2D endpoints run in the dashboard's process: it now uses the GPU itself")
            st.tiles.clear()
            old = held.pop("old", None) or st.session
            if old is not None:                  # free the previous dataset's GPU memory, its loader stopped first
                old.unload()
            st.session = Session(wd, log=st._log)
            info = st.session.load(path, **load_kwargs(body))
            st._log(f"[load] {info}")
            st.recent.add(path, project_dir=body.get("project_dir"), count=info.get("particles"),
                          format=info.get("source"))
        submit("load", os.path.basename(path), job, prepare=claim, path=path)
        return dict(ok=True, workdir=wd)

    @app.post("/api/classify")
    def classify(body: dict = Body(...)):
        s = mine()
        name = body.get("name") or f"run{len(s.results) + 1}"
        K, seeds, on = int(body.get("K", 50)), int(body.get("seeds", 1)), body.get("on", "all")
        params = run_params(body)
        lkw = load_kwargs(body) if any(k in body for k in LOAD_KEYS) else None
        changed = load_changes(s, lkw) if lkw else []

        def job():
            if changed:  # mask, resolution, sampling, GPUs ...: applied when particles are loaded
                st._log(f"[reload] load-time settings changed ({', '.join(changed)}): loading the particles again")
                st.tiles.clear()
                s.load(s.path, **lkw)
            elif lkw and "seed" in lkw:
                s.clf.p.seed = int(lkw["seed"])
            c = s.clf
            for k in ("hard_pose", "class_prior"):
                if k in params:
                    setattr(c, f"_auto_{'hard' if k == 'hard_pose' else 'prior'}", params[k] is None)
            # -1 = auto: the engine resolves these per run only if its auto flag is set (it is fixed at load time
            # from Params, where n_iter defaults to 25); without this a -1 from the page would mean zero iterations
            if "n_iter" in params:
                c._auto_iter = int(params["n_iter"]) < 0
            if "n_full_iter" in params:
                c._auto_full = int(params["n_full_iter"]) < 0
            if "max_offset_a" in params and float(params["max_offset_a"]) < 0:
                params["max_offset_a"] = c.p.diameter_a / 4   # -1 = diameter / 4 (the engine resolves it only at load)
            s.classify(name, K=K, seeds=seeds, on=on, **{k: v for k, v in params.items() if v is not None})
        submit("classify", name, job, K=K, seeds=seeds, on=on, reload=bool(changed))
        return dict(ok=True, name=name, reload=changed)

    @app.post("/api/stop")
    def stop():
        """Ask the running classification to stop after its current iteration (its classes so far are kept)."""
        why = _foreign()
        if why:
            raise HTTPException(403, why)
        j = st.job
        if not j or j.get("done") or j.get("kind") != "classify":
            raise HTTPException(409, "no classification is running")
        mine().clf.stop_requested = True
        j["stopping"] = True
        st._log(f"[stop] {j['name']}: stopping after the current iteration")
        return dict(ok=True)

    @app.post("/api/continue")
    def cont(body: dict = Body(...)):
        """Continue a stopped classification where it stopped (only the most recent run can be continued)."""
        s = mine()
        name = body.get("name")
        pd = getattr(s, "_pending", None)
        if not pd or pd["name"] != name:
            raise HTTPException(409, f"'{name}' cannot be continued (only the last stopped run can)")
        submit("classify", name, lambda: s.resume(name), K=pd["K"], seeds=pd["seeds"], on=pd["on"], resumed=True)
        return dict(ok=True, name=name)

    @app.post("/api/optimize")
    def optimize_ep(body: dict = Body(...)):
        s = mine()
        K, subset = int(body.get("K", 50)), int(body.get("subset", 20000))

        def job():
            best, rows = optimize(s.clf, K, subset=subset, log=st._log)
            st.optimizer = dict(best=best, trials=rows, K=K, subset=subset)
            if body.get("apply", True):
                apply_settings(s.clf, best)
                st._log(f"[optimize] applied {best}")
        submit("optimize", f"K={K} subset={subset}", job, K=K, subset=subset)
        return dict(ok=True)

    @app.get("/api/status")
    def status():
        busy = bool(st.job and not st.job.get("done"))
        why = _foreign()
        if why:                                  # (another project's: only whether the 2D slot is taken)
            return dict(loaded=False, job=None, log=[], optimizer=None, now=time.time(), busy=busy, elsewhere=why)
        s = st.session
        loaded = s is not None and s.clf is not None
        out = dict(loaded=loaded, job=st.job, log=list(st.log)[-120:], optimizer=st.optimizer, now=time.time(),
                   busy=busy)
        if loaded:
            c = s.clf
            out.update(path=s.path, particles=c.N, loaded_particles=c._n_loaded, gpus=[str(d) for d in c.devs],
                       box=c.B_full, apix=round(c.apix_full, 4), working_box=c.bmax, workdir=s.workdir,
                       results=[dict(name=k, kind=r.kind, particles=int(len(r.idx)), classes=int(len(r.images)),
                                     selected=None if r.good is None else int(r.good.sum()),
                                     on=r.info.get("on", "all"), seconds=r.info.get("seconds"),
                                     stopped=bool(r.info.get("stopped")), K=r.info.get("K"),
                                     iterations=r.info.get("iterations"), params=r.info.get("params"),
                                     sets=set_counts(s, k, r))
                                for k, r in s.results.items()],
                       load_args={k: v for k, v in (getattr(s, "load_args", None) or {}).items()
                                  if isinstance(v, (int, float, str, bool)) or v is None},
                       resumable=(getattr(s, "_pending", None) or {}).get("name"),
                       maps=[dict(name=k, on=m.get("on"), resolution_a=m.get("resolution_a"), particles=m.get("particles"),
                                  models=len(m.get("models") or [1]),
                                  classes=m.get("classes"), sym=(m.get("params") or {}).get("sym"),
                                  seconds=round((m.get("seconds_classes") or 0) + (m.get("seconds_particles") or 0), 1),
                                  apix=m.get("apix"), box=m.get("box"))
                             for k, m in getattr(s, "maps", {}).items()],
                       settings={k: POLARITY_UI.get(getattr(c.p, k), "auto") if k == "polarity" else getattr(c.p, k)
                                 for k in RUN_KEYS + LOAD_KEYS})
            if st.job and not st.job["done"] and c.history:
                out["progress"] = _progress(c, st.job)
        return out

    @app.get("/api/live")
    def live(since: int = -1, size: int = 128):
        """The running classification as it is now: current class averages (only when the iteration differs from
        `since`), class sizes and per-iteration statistics. Polled by the page while a job runs."""
        if _foreign():
            return dict(running=False, job=None)
        s = st.session
        j = st.job
        if s is None or s.clf is None or not j or j.get("kind") != "classify" or j.get("done"):
            return dict(running=False, job=j)
        c = s.clf
        if not c.history or getattr(c, "pop_live", None) is None:
            return dict(running=True, job=j, progress=None)
        prog = _progress(c, j)
        from .session import history_rows
        out = dict(running=True, job=j, progress=prog, history=history_rows(c.history))
        if prog["it"] != since:
            imgs = c.class_images()
            pops = c.pop_live.numpy()
            if len(pops) != len(imgs):     # a new run started between the two reads; next poll catches up
                return out
            res = c.class_res.numpy() if getattr(c, "class_res", None) is not None else np.full(len(imgs), np.nan)
            order = np.argsort(-pops)
            out["classes"] = [dict(cls=int(k) + 1, particles=float(pops[k]),
                                   res_A=None if not np.isfinite(res[k]) else round(float(res[k]), 1),
                                   png="data:image/png;base64," + base64.b64encode(tile_png(imgs[k], size)).decode())
                              for k in order]
        return out

    @app.get("/api/result/{name}")
    def result(name: str):
        s = mine()
        if name not in s.results:
            raise HTTPException(404, name)
        summ = s.summary(name)
        r = s.results[name]
        order = np.argsort(-r.pops)
        summ["order"] = [int(k) + 1 for k in order]
        summ["version"] = f"{id(r)}-{0 if r.good is None else int(r.good.sum())}"
        return summ

    @app.get("/api/result/{name}/tile/{k}.png")
    def tile(name: str, k: int):
        s = mine()
        if name not in s.results:
            raise HTTPException(404, name)
        r = s.results[name]
        if not 1 <= k <= len(r.images):              # (class numbers are 1-based: k = 0 was images[-1], the last class)
            raise HTTPException(404, f"{name} has classes 1-{len(r.images)}, not {k}")
        key = (name, id(r), k)
        if key not in st.tiles:
            st.tiles[key] = tile_png(r.images[k - 1])
        return Response(st.tiles[key], media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/select")
    def select(body: dict = Body(...)):
        s = mine()
        with _bad_request(ValueError):               # (a class number outside the result: said, not a server error)
            return s.select(body["name"], good=[int(k) for k in body.get("good", [])])

    @app.get("/api/suggest/{name}")
    def suggest(name: str):
        return dict(suggested=mine().suggest(name))

    @app.get("/api/sets/{name}")
    def sets(name: str, min_p: float = 0.5):
        return {k: int(len(v)) for k, v in mine().sets(name, min_p).items()}

    # ------------------------------------------------------------------ ab initio 3D
    AB_HELP = dict(
        sym="Point group imposed from the start: C1 (none), Cn, Dn (e.g. C3, D2). RELION axis convention. "
            "Symmetry is never applied unless the user states it.",
        relax_from="C1 runs only: solve with this symmetry first (e.g. C3), then refine without symmetry, searching "
                   "the symmetry-related poses of every particle (pseudo-symmetric particles). Empty = direct C1.",
        n_starts="Random starts of the class stage; the start whose projections agree best with the classes is kept.",
        class_res_start="Class stage starts at this resolution (A) ...",
        class_res_end="... and ends at this one (A). Class averages rarely support better than ~12-15 A here.",
        class_iter="Class-stage iterations per start.",
        n_iter="Particle-stage iterations: local search of orientation and shift around the pose inherited from 2D.",
        res_start="Particle stage: first alignment resolution (A); after that it follows the half-map FSC.",
        n_local="Local search width: (2n+1)^2 out-of-plane tilts x (2n+1) in-plane angles x 9 shifts per particle.",
        n_models="3D classes. 1 = one map. More: after the consensus map, the particles are classified into this many "
                 "3D classes at their consensus poses (after relax_from, over its symmetry-related poses).",
        class3d_res="3D classification compares the classes at this resolution (A), or the consensus one if worse.",
        class3d_iter="3D classification: at most this many iterations (it stops when < 0.5% of particles change).",
        seed="Random seed of the class-stage starts.")

    @app.get("/api/abinitio/defaults")
    def ab_defaults():
        from dataclasses import asdict
        from .abinitio import AbinitioParams
        return dict(values=asdict(AbinitioParams()), help=AB_HELP)

    @app.post("/api/abinitio")
    def abinitio_ep(body: dict = Body(...)):
        from dataclasses import fields
        from .abinitio import AbinitioParams
        s = mine()
        on = str(body.get("on") or "").strip()
        if not on:
            raise HTTPException(400, "no result given (on = '<result>' or '<result>:good')")
        name = body.get("name") or f"{on.replace(':', '_')}_3d"
        types = {f.name: f.type for f in fields(AbinitioParams)}
        prm = {}
        for k in types:
            v = body.get(k)
            if v is None or v == "":
                continue
            prm[k] = str(v).strip().upper() if types[k] in (str, "str") else (int(v) if types[k] in (int, "int") else float(v))
        submit("abinitio", name, lambda: s.abinitio(name, on, **prm), on=on, **prm)
        return dict(ok=True, name=name)

    @app.get("/api/map/{name}/{fn}")
    def map_file(name: str, fn: str):
        s = mine()
        ok = {"map.mrc", "map_nomask.mrc", "mask.mrc", "from_classes.mrc", "half1_unfil.mrc", "half2_unfil.mrc",
              "consensus.mrc", "reprojections.png", "views.png", "fsc.png", "map_views.png", "summary.json"}
        import re
        if name not in s.maps or not (fn in ok or re.fullmatch(r"(map|map_nomask|mask|half[12]_unfil|from_classes)_\d+\.mrc", fn)):
            raise HTTPException(404, f"{name}/{fn}")
        path = os.path.join(s.workdir, name, fn)
        if not os.path.isfile(path):
            raise HTTPException(404, fn)
        with open(path, "rb") as fh:
            data = fh.read()
        mt = "image/png" if fn.endswith(".png") else "application/json" if fn.endswith(".json") else "application/octet-stream"
        return Response(data, media_type=mt, headers={"Cache-Control": "no-cache"})

    @app.post("/api/export")
    def export(body: dict = Body(...)):
        s = mine()
        outdir = os.path.abspath(os.path.expanduser(str(body.get("outdir") or "").strip()))
        if not body.get("outdir"):
            raise HTTPException(400, "no export folder given")
        if body["name"] not in s.results:
            raise HTTPException(404, f"no result named {body['name']}")
        try:
            return s.export(body["name"], outdir, min_p=float(body.get("min_p", 0.5)), fmt=body.get("fmt", "auto"))
        except OSError as e:
            raise HTTPException(400, f"cannot write to {outdir}: {e.strerror or e}")
