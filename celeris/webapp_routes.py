# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the routes registered, in their order - the pages' own files (/, /web/*, plotly, the icon, the ping), every
*_api router, and the route modules (webapp_jobs, webapp_open, webapp_report, webapp_lanes, webapp_edit, webapp_views,
webapp_session2d). Moved from webapp.create.
"""
from __future__ import annotations

import os

from . import (webapp_browse, webapp_edit, webapp_jobs, webapp_lanes, webapp_open,
               webapp_queue, webapp_report, webapp_security, webapp_session2d, webapp_settings, webapp_views)

__all__ = ('JOBS_SHARE_S', 'add_queue_routes', 'add_routers', 'add_static', 'add_view_routes')


JOBS_SHARE_S = 1.0                         # the job list's answer is shared by every tab this long (project_jobs)


def add_static(ctx):
    """The pages' own files and the ping."""
    from fastapi import Header, HTTPException
    from fastapi.responses import Response, JSONResponse
    from .filesend import SnapshotFileResponse
    app, port = ctx.app, ctx.port

    @app.get("/")
    def index():
        """The dashboard is the project page (2D classification is a Class2D job there)."""
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/project")

    plotly_kept: dict = {}                              # (path, mtime, size) -> (ETag, body, gzip body)

    @app.get("/web/plotly.js")
    def plotly_js(accept_encoding: str = Header(""), if_none_match: str = Header("")):
        """Plotly for the interactive figures: the copy inside the Python plotly package when installed (offline),
        else the CDN. Kept in memory gzip-compressed (4.6 MB -> ~1.4 MB: ~1.2 s less at 30 Mbit/s), with an ETag."""
        try:
            import plotly
            path = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
            if os.path.isfile(path):
                st_ = os.stat(path)
                key = (path, st_.st_mtime_ns, st_.st_size)
                from . import webfiles
                ent = plotly_kept.get(key)              # (one read: another request may replace the entry meanwhile)
                if ent is None:
                    import gzip
                    import hashlib
                    with open(path, "rb") as fh:
                        body = fh.read()
                    ent = ('"p' + hashlib.sha1(body).hexdigest()[:20], body, gzip.compress(body, 6, mtime=0))
                    plotly_kept.clear()
                    plotly_kept[key] = ent
                tag0, body, gzb = ent
                gz = webfiles.takes_gzip(accept_encoding)
                tag = tag0 + ('-gz"' if gz else '"')
                head = {"Cache-Control": "max-age=86400", "ETag": tag, "Vary": "Accept-Encoding"}
                if webfiles.etag_matches(if_none_match, tag):
                    return Response(status_code=304, headers=head)
                if gz:
                    return Response(gzb, media_type="text/javascript", headers=dict(head, **{"Content-Encoding": "gzip"}))
                return Response(body, media_type="text/javascript", headers=head)
        except ImportError:
            pass
        from fastapi.responses import RedirectResponse
        return RedirectResponse("https://cdn.plot.ly/plotly-2.35.2.min.js")

    @app.get("/favicon.svg")
    @app.get("/favicon.ico")
    def favicon():
        """The tab icon (web/icon.svg: the Celeris mark, a particle in its mask on vitreous-ice cyan)."""
        return SnapshotFileResponse(os.path.join(os.path.dirname(__file__), "web", "icon.svg"),
                                    media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"})

    ping_info = dict(app="celeris", pid=os.getpid(), port=int(port) if port else None)

    @app.get("/api/ping")
    async def api_ping(c: str = ""):
        """Whether this dashboard answers (dashboards.ping: a new start finding this one, an open refused because this
        one serves the project, --open waiting for the server): public, nothing about the project, answered by the
        event loop. c: a challenge - `proof` = HMAC(this dashboard's private record key, c), so a start of this account
        can tell this dashboard from anything else on the port (dashboards.verify); the key is never sent."""
        from . import dashboards
        p = dashboards.proof(c) if c else None
        return JSONResponse(dict(ping_info, proof=p) if p else ping_info, headers={"Cache-Control": "no-store"})

    def web_module(fn: str, request: Request):
        """The page's script modules (plots.js, volume.js) and its layout stylesheet (layout.css). Kept in memory by
        (mtime, size), sent gzip-compressed with an ETag (webfiles.py). A URL stamped with the file's version (?v=,
        the page's own references: webfiles.stamped) is kept by the browser for good (immutable); a plain one is asked
        again at each load (no-cache) and gets a 304."""
        from . import webfiles
        name = os.path.basename(fn)
        kind = webfiles.KINDS.get(os.path.splitext(name)[1])
        ent = webfiles.entry(name) if kind else None
        if ent is None:
            raise HTTPException(404, fn)
        # one ETag per representation (the gzip body's is the plain one's + "-gz"): with one tag for both, a browser could
        # revalidate a cached body of one encoding against the other's 304 (strong ETags name the bytes)
        gz = webfiles.takes_gzip(request.headers.get("accept-encoding"))
        tag = ent[2][:-1] + '-gz"' if gz else ent[2]
        v = request.query_params.get("v")
        cache = "public, max-age=31536000, immutable" if v and v == ent[2].strip('"') else "no-cache"
        head = {"Cache-Control": cache, "ETag": tag, "Vary": "Accept-Encoding"}
        # (If-None-Match compares weakly: a W/ prefix - a proxy's weakened validator - still matches, RFC 9110 13.1.2)
        if webfiles.etag_matches(request.headers.get("if-none-match"), tag):
            return Response(status_code=304, headers=head)
        if gz:
            return Response(ent[4], media_type=f"{kind}; charset=utf-8", headers=dict(head, **{"Content-Encoding": "gzip"}))
        return Response(ent[3], media_type=f"{kind}; charset=utf-8", headers=head)
    from fastapi import Request as _WebRequest
    web_module.__annotations__ = {"fn": str, "request": _WebRequest}      # (postponed annotations: see login)
    app.get("/web/{fn}")(web_module)


def add_routers(ctx):
    """The open project's scope for the routers (_OpenScope), every *_api router, then the jobs, open / close and
    report routes."""
    from fastapi import HTTPException
    from . import access as _access
    app, _asked, asked_at, asked_lock = ctx.app, ctx._asked, ctx.asked_at, ctx.asked_lock
    asked_waiting, _batched, _busy, closed = ctx.asked_waiting, ctx._batched, ctx._busy, ctx.closed
    _cur_root, _default_root, _full_text, gens = ctx._cur_root, ctx._default_root, ctx._full_text, ctx.gens
    _in_project, _is_account, _job, _leave = ctx._in_project, ctx._is_account, ctx._job, ctx._leave
    live_wake, MAX_PROJECTS, _may_change, _may_see = ctx.live_wake, ctx.MAX_PROJECTS, ctx._may_change, ctx._may_see
    _named, open_n, opened_at, order, password = ctx._named, ctx.open_n, ctx.opened_at, ctx.order, ctx.password
    _prj, prj_cache, prj_lock, _project = ctx._prj, ctx.prj_cache, ctx.prj_lock, ctx._project
    _project_or_none, projects, _query = ctx._project_or_none, ctx.projects, ctx._query
    RAIL_PROGRESS, _rail_progress, _read_with = ctx.RAIL_PROGRESS, ctx._rail_progress, ctx._read_with
    _reap, _require_served, _rows, _runs, _serve = ctx._reap, ctx._require_served, ctx._rows, ctx._runs, ctx._serve
    served, _served_roots, serving, _small, st = ctx.served, ctx._served_roots, ctx.serving, ctx._small, ctx.st
    SUMM_ACTIVE, _summaries, _sweep_served = ctx.SUMM_ACTIVE, ctx._summaries, ctx._sweep_served
    switch_lock, _view, view_only, _viewed, wake = ctx.switch_lock, ctx._view, ctx.view_only, ctx._viewed, ctx.wake
    _work_of = ctx._work_of

    class _OpenScope:
        """webtasks.endpoint's scope: the request's project's identity (its folder and generation) at a request, and at
        the task's start, atomically with the served set's changes, the project itself if it is still that one and still
        served (else 409). The task's handler gets it from _prj (webtasks.bound) and never looks the project up again
        (a switch between a check and a lookup ran /storage/free on the other project). A
        generation changes when the project joins or leaves the served set and when a project made anew at its folder
        replaces it."""

        @staticmethod
        def token():
            r = _cur_root()
            if r:                                    # project.db looked at now (a project made anew at the folder:
                _project(r, fresh=True)              # a new generation at once, not after _project's one second)
            with switch_lock:
                return (os.path.realpath(r) if r else "", gens.get(r, 0) if r in serving else -1, r or "")

        @staticmethod
        def enter(tok):
            """The project of tok, or 409. Its file looked at and its Project made outside switch_lock (a stat of a
            busy disk, a catalog check, another thread's making must not hold a switch); under the lock only compared
            and taken; once more when a switch came in between."""
            r = tok[2] if len(tok) > 2 else ""
            for _ in range(2):
                prj = _project(r, fresh=True) if r else None
                with switch_lock:
                    now = (os.path.realpath(r) if r else "", gens.get(r, 0) if r in serving else -1, r)
                    with prj_lock:
                        hit = prj_cache.get(os.path.abspath(r)) if r else None
                    if now == tuple(tok) and r in serving and prj is not None and hit is not None and hit[1] is prj:
                        return prj
                if now != tuple(tok):
                    break
            if tok[0] and prj is None and now == tuple(tok):
                raise HTTPException(404, "no Celeris project open")
            raise HTTPException(409, "the project was closed or made anew while this was asked: ask again")
    _scope = _OpenScope()
    app.state.open_scope, app.state.project_of, app.state.serve = _scope, _prj, _serve     # (tests)
    app.state.leave, app.state.serving, app.state.sweep_served = _leave, serving, _sweep_served
    app.state.runs_of = _runs                                                                    # (tests)

    from .manualpick_api import router as manualpick_router
    app.include_router(manualpick_router(_prj, scope=_scope))         # the ManualPick job's picker (web/picker.js)
    from .reviewpicks_api import router as reviewpicks_router
    app.include_router(reviewpicks_router(_prj, lambda: ctx._kick(), scope=_scope))   # web/review.js
    from .tomohandpick_api import router as tomohandpick_router
    app.include_router(tomohandpick_router(_prj, lambda: ctx._kick(), scope=_scope))   # tomography hand picking page
    from .importpicks_api import router as importpicks_router
    app.include_router(importpicks_router(_prj, lambda: ctx._kick()))   # the ImportPicks job's preview: Write the picks
    from .filamentpick_api import router as filamentpick_router
    app.include_router(filamentpick_router(_prj, lambda: ctx._kick()))  # the FilamentPick job's page (web/filamentpick.js)
    from .mapscore_api import router as mapscore_router
    app.include_router(mapscore_router(_prj, lambda: ctx._kick()))      # the MapScore job's page (web/mapscore.js)
    from .statepath_api import router as statepath_router
    app.include_router(statepath_router(_prj))          # the StatePathway job's anchor (web/statepath.js)
    from .helspectra_api import router as helspectra_router
    app.include_router(helspectra_router(_prj))         # helical power spectra of a filament Class2D / Extract (web/helspectra.js)
    from .helindex_api import router as helindex_router
    app.include_router(helindex_router(_prj, lambda p: _view(p)))           # HelicalIndex: the symmetry chosen on its page (and HelicalSearch's)
    from .gaincheck_api import router as gaincheck_router
    app.include_router(gaincheck_router(_prj))          # a MotionCtf job's gain card: fixed-pattern check, estimated gain (web/gaincheck.js)
    from .ctflandscape_api import router as ctflandscape_router
    app.include_router(ctflandscape_router(_prj))       # a CtfRefine job's per-particle defocus landscapes (CSV on request)
    from .modelreport_api import router as modelinput_router
    app.include_router(modelinput_router(_prj))         # a RefineModel's input model report, input vs refined (web/modelreport.js)
    from .modelzone_api import router as modelzone_router
    app.include_router(modelzone_router(_prj, lambda: ctx._kick(), scope=_scope))     # editing a refined model: zone refine, tug (web/modeledit.js)
    from .modelstructs_api import router as modelstructs_router
    app.include_router(modelstructs_router(_prj))       # a model page's Structures panel: list, superpose, compare (web/modelstructs.js)
    from .tomoview_api import router as tomoview_router
    app.include_router(tomoview_router(_prj, lambda: ctx._kick()))      # the tomography pages (web/tomoview.js)
    from .placemol_api import router as placemol_router
    app.include_router(placemol_router(_prj))                        # the Place molecules scene (web/placemol.js)
    from .maskedit_api import router as maskedit_router
    app.include_router(maskedit_router(_prj, lambda: ctx._kick()))      # the mask editor (web/maskedit.js)
    from .volproj_api import router as volproj_router
    app.include_router(volproj_router(_prj))            # the Generate projections job's page (web/projections.js)
    from .miclimits_api import router as miclimits_router
    app.include_router(miclimits_router(_prj, lambda: ctx._kick()))     # the micrograph panel's limits (web/miclimits.js)
    from .stars_api import router as stars_router
    app.include_router(stars_router(_prj, lambda: ctx._kick()))         # starred micrographs (stars.py) + the Starred page (web/stars.js)
    from .denoise_api import router as denoise_router
    app.include_router(denoise_router(_prj, lambda: ctx._kick()))       # the viewers' Denoised switch (web/denoiseui.js)
    from .bestmics_api import router as bestmics_router
    app.include_router(bestmics_router(_prj, lambda: ctx._kick()))      # the Best micrographs page (bestmics.py, web/bestmics.js) + quarantines
    from .scratch_api import router as scratch_router
    app.include_router(scratch_router(_prj))            # Project -> Compute & storage, This machine (web/compute.js)
    from .particlestore_api import router as particleformat_router
    app.include_router(particleformat_router(_prj))     # Project -> Compute & storage: the particle-stack format
    from .results_api import router as results_router
    app.include_router(results_router(_prj, _view))     # the Results gallery (web/results.js)
    from .audit_api import router as audit_router
    app.include_router(audit_router(_prj, lambda: password))   # the audit trail, checksums, records, sign-off (web/audit.js)
    from .users_api import router as users_router
    # a project's people (users.py, web/people.js); the first user - the owner - only from this machine or with the
    # dashboard's shared password (anyone reaching a dashboard without one must not take a project over)
    app.include_router(users_router(_prj, lambda req: bool(password) or _access.loopback(
        req.client.host if req.client else "", {k.lower(): v for k, v in req.headers.items()})))
    from .storage_api import router as storage_router
    app.include_router(storage_router(_prj, lambda: ctx._kick(), scope=_scope))       # Project -> Compute & storage, Project storage (web/storage.js)
    from .sample_api import router as sample_router
    app.include_router(sample_router(_prj))             # Project -> Sample, the header chip, the forms' pickers (web/samplepick.js)
    from .empiar_api import router as empiar_router
    app.include_router(empiar_router(_prj))             # the Download from EMPIAR form's look-ups (web/empiar.js)
    from .logview_api import router as logview_router
    app.include_router(logview_router(_prj, lambda p, ref: _job(p, ref)))            # the job page's Log panel by line: index, lines, search (web/logview.js)
    from .issuereport_api import router as issuereport_router
    app.include_router(issuereport_router(_prj, lambda p, ref: _job(p, ref)))        # Report issue: a job's scrubbed report (web/issuereport.js)
    from .workflows_api import router as workflows_router

    def _maybe_prj():                                   # (workflow lists without an open project: built-in + user's)
        r = _cur_root()
        return _project(r) if r and r in serving else None
    app.include_router(workflows_router(_prj, _maybe_prj, lambda: ctx._kick()))   # workflows + delete with what came after (web/workflows.js)

    def _open_project(root, prepare):
        def create_tutorial():
            prepare()
            if _project(root) is None:
                raise HTTPException(404, "Choose a folder with a tutorial project or start in a new folder.")

        _require_served(root, _serve(root, recent=True, prepare=create_tutorial))
        projects.add(root)
    from .tutorial_api import router as tutorial_router, learn_router
    app.include_router(tutorial_router(_open_project))  # tutorial datasets: /api/tutorials/* (web/learn.js)
    app.include_router(learn_router(_prj))              # the Learn panel's state: /api/project/learn* (web/learn.js)

    # the pages, the job list, a job, its log and files, job types, new jobs, citations, presets (webapp_jobs.py)
    _check_rev, _guard_change, finals_cache, jobs_answer, listing_cache, listing_lock = webapp_jobs.add_routes(app,
        _bad_request=webapp_security._bad_request, _batched=_batched, _catalog_note=lambda root: ctx._catalog_note(root),
        _cur_root=_cur_root, _in_project=_in_project, _job=_job, JOBS_SHARE_S=JOBS_SHARE_S, _kick=lambda: ctx._kick(),
        _lane_hosts=webapp_settings._lane_hosts, _maybe_prj=_maybe_prj, password=password, _prj=_prj, _project=_project,
        RAIL_PROGRESS=RAIL_PROGRESS, _rail_progress=_rail_progress, _read_with=_read_with, _reap=_reap, _rows=_rows,
        _runs=_runs, _scope=_scope, _small=_small, SUMM_ACTIVE=SUMM_ACTIVE, _summaries=_summaries, _view=_view)
    ctx.finals_cache = finals_cache
    ctx.jobs_answer = jobs_answer
    ctx.listing_cache = listing_cache
    ctx.listing_lock = listing_lock


    # opening, closing and listing projects and dashboards, background tasks (webapp_open.py)
    webapp_open.add_routes(app, _asked=_asked, asked_at=asked_at, asked_lock=asked_lock,
        asked_waiting=asked_waiting, _bad_request=webapp_security._bad_request, _busy=_busy, closed=closed, _default_root=_default_root,
        _full_text=_full_text, _is_account=_is_account, _leave=_leave, MAX_PROJECTS=MAX_PROJECTS,
        _may_change=_may_change, _may_see=_may_see, _named=_named, open_n=open_n, opened_at=opened_at, order=order,
        _project=_project, project_dirs=webapp_browse.project_dirs, _project_or_none=_project_or_none, projects=projects,
        _query=_query, _serve=_serve, served=served, _served_roots=_served_roots, serving=serving, st=st,
        switch_lock=switch_lock, view_only=view_only, _viewed=_viewed, _work_of=_work_of)

    # final jobs, review, delete, the report, flow, rerun / resume / finalize / follow (webapp_report.py)
    webapp_report.add_routes(app, _bad_request=webapp_security._bad_request, _check_rev=_check_rev, _kick=lambda: ctx._kick(),
        live_wake=live_wake, _prj=_prj, st=st, wake=wake)

    ctx._check_rev, ctx._guard_change, ctx._scope = _check_rev, _guard_change, _scope


def add_queue_routes(ctx):
    """The queue's settings, lanes and monitor, and the editing routes."""
    app, _batched, _check_rev, _guard_change = ctx.app, ctx._batched, ctx._check_rev, ctx._guard_change
    _kick, live_wake, _prj, proj_state, _reap = ctx._kick, ctx.live_wake, ctx._prj, ctx.proj_state, ctx._reap
    _rows, _scope, serving = ctx._rows, ctx._scope, ctx.serving

    # the queue's settings, GPU locks, compute lanes, the machine and its monitor (webapp_lanes.py)
    webapp_lanes.add_routes(app, _bad_request=webapp_security._bad_request, _batched=_batched, _check_rev=_check_rev,
        _guard_change=_guard_change, _kick=_kick, _prj=_prj, proj_state=proj_state, _reap=_reap, _rows=_rows,
        _scheduler_commands=webapp_queue._scheduler_commands, serving=serving)

    # editing jobs, inputs, curation, cancel / stop, class selection, the Live session's settings (webapp_edit.py)
    webapp_edit.add_routes(app, _bad_request=webapp_security._bad_request, _batched=_batched, _check_rev=_check_rev,
        _guard_change=_guard_change, _kick=_kick, live_wake=live_wake, _prj=_prj, _scope=_scope)


def add_view_routes(ctx):
    """Values, micrographs, maps and models, and the Session routes."""
    app, _in_project, _job, _kick, load_changes = ctx.app, ctx._in_project, ctx._job, ctx._kick, ctx.load_changes
    load_kwargs, _named_project, _prj, _rows = ctx.load_kwargs, ctx._named_project, ctx._prj, ctx._rows
    run_params, _runs, _scope, sess, set_counts = ctx.run_params, ctx._runs, ctx._scope, ctx.sess, ctx.set_counts
    st, submit, _summaries, _view, view_only = ctx.st, ctx.submit, ctx._summaries, ctx._view, ctx.view_only
    workdir = ctx.workdir

    # values, micrographs, picks, particles, Live views, inputs, maps, models and volumes (webapp_views.py)
    values_cache = webapp_views.add_routes(app, _bad_request=webapp_security._bad_request, _in_project=_in_project, _job=_job,
        _kick=_kick, _prj=_prj, _rows=_rows, _scope=_scope, _summaries=_summaries, UPLOAD_NAME_MAX=webapp_settings.UPLOAD_NAME_MAX,
        _view=_view, view_only=view_only, workdir=workdir)
    ctx.values_cache = values_cache

    # the /api/* Session endpoints (one data set in memory for 2D runs: scripts and tests) (webapp_session2d.py)
    webapp_session2d.add_routes(app, _bad_request=webapp_security._bad_request, _defaults=webapp_settings._defaults, discover=webapp_browse.discover,
        GROUPS=webapp_settings.GROUPS, list_dir=webapp_browse.list_dir, load_changes=load_changes, LOAD_KEYS=webapp_settings.LOAD_KEYS, load_kwargs=load_kwargs,
        peek=webapp_browse.peek, POLARITY_UI=webapp_settings.POLARITY_UI, _prj=_prj, _progress=webapp_settings._progress, RUN_KEYS=webapp_settings.RUN_KEYS, run_params=run_params,
        _runs=_runs, sess=sess, set_counts=set_counts, settings_meta=webapp_settings.settings_meta, st=st, submit=submit,
        tile_png=webapp_settings.tile_png, _named_project=_named_project)
