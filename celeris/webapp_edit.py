# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: editing a job and its inputs, curation, cancel / stop, class selection, extraction previews, the
Live session's settings and pick thresholds. Moved from webapp.create.
"""
from __future__ import annotations

import json

from . import webtasks


def add_routes(app, *, _bad_request, _batched, _check_rev, _guard_change, _kick, live_wake, _prj, _scope):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move)."""
    from fastapi import Body, HTTPException
    from fastapi.responses import JSONResponse
    from . import access as _access

    @app.post("/api/project/edit")
    def project_edit(body: dict = Body(...)):
        """{job, inputs?, settings?, lane?, gpu_share?, rev}: the form's Change settings or inputs… as one change, all or
        nothing (scheduler.edit_job): new inputs make the job again under a new number with the settings given, checked
        before anything is made; a refusal leaves the job as it was. Answer {job, status, problems, old_kept}: problems =
        steps that failed after the old job left the queue (the change is made; also the new job's summary warnings),
        old_kept = the old job's name when it was kept, cancelled (its queued jobs could not be moved); note (when set)
        = why a stopped / failed job's edit made a new job instead of running it again as itself."""
        from .scheduler import _KEEP, edit_job
        from .livesession import form_stage
        prj = _prj()
        with _bad_request(ValueError, TypeError, KeyError), _access.EDIT_LOCK, form_stage(prj, body.get("live_stage")) as assign:
            _check_rev(prj, body)
            _guard_change(prj, body["job"])
            problems = []                            # (made anyway: what failed after the old job left the queue)
            notes = []                               # (why a stopped / failed job's edit made a new job)
            j = edit_job(prj, body["job"], inputs=body.get("inputs") or None, settings=body.get("settings") or {},
                         lane=(body.get("lane") or None) if "lane" in body else _KEEP,
                         gpu_share=body.get("gpu_share") or None, problems=problems, notes=notes)
            assign(j)
            kept = None                              # the old job kept (cancelled) when its queued jobs stayed on it
            if problems:
                try:
                    o = prj.job(body["job"])
                    kept = o.name if (o.params or {}).get("replaced_by") == j.id else None
                except (KeyError, ValueError):
                    kept = None
        _kick()
        return dict(job=j.name, status=j.status, problems=problems, old_kept=kept, **({"note": "; ".join(notes)} if notes
                                                                                    else {}))

    @app.post("/api/project/inputs")
    def project_inputs(body: dict = Body(...)):
        """{job, inputs: {name: job}}: new inputs for a job that has not started (it is made again under a new
        number; jobs queued on it follow)."""
        from .scheduler import change_inputs
        prj = _prj()
        with _bad_request(ValueError, TypeError, KeyError), _access.EDIT_LOCK:
            _check_rev(prj, body)
            j = change_inputs(prj, body["job"], body.get("inputs") or {})
        _kick()
        return dict(job=j.name, status=j.status)

    @app.get("/api/project/curate")
    def project_curate(job: str):
        """A Curate job's review: every micrograph, the limits' verdict and the user's (curate.review)."""
        from . import curate as cu
        from .figjson import _clean
        with _bad_request(ValueError, KeyError):
            return _clean(cu.review(_prj(), job))

    @app.post("/api/project/curate/{action}")
    def project_curate_act(action: str, body: dict = Body(...)):
        """decide {job, movie_ids, keep: true / false / null} · limits {job, settings} · confirm {job} · reopen {job}."""
        from . import curate as cu
        from .figjson import _clean
        from .scheduler import change_settings
        prj = _prj()
        with _bad_request(ValueError, KeyError, TypeError):
            if action == "decide":                   # (the page keeps its own table: only the count comes back)
                d = cu.set_decision(prj, body["job"], [int(m) for m in body.get("movie_ids") or []], body.get("keep"))
                return dict(by_you=len(d))
            elif action == "limits" and (cu.is_live(prj.job(body["job"])) or cu.is_panel(prj.job(body["job"]))):
                with _access.EDIT_LOCK:              # a Live micrograph gate: applied at once to every micrograph
                    return _clean(cu.set_live_settings(prj, body["job"], body.get("settings") or {}))
            elif action == "limits":
                with _access.EDIT_LOCK:
                    _check_rev(prj, body)
                    _guard_change(prj, body["job"])
                    change_settings(prj, body["job"], body.get("settings") or {})
            elif action == "confirm":
                cu.confirm(prj, body["job"])
                _kick()
            elif action == "reopen":
                cu.reopen(prj, body["job"])
            else:
                raise HTTPException(404, f"no action {action}")
            return _clean(cu.review(prj, body["job"]))

    @app.get("/api/project/autoselect")
    def project_autoselect(job: str):
        """The classes of a Class2D job that the automatic selection would keep (autoselect.py), to start from; refused
        on negative stain, as a Select in mode auto is (jobs_class2d.run_select waits for the user's choice there)."""
        from .autoselect import auto_classes
        from .pipeline import is_stain
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            j = prj.job(job)
            src = prj.job(j.params["source"]) if j.type == "Select" else j
            if is_stain(prj, src):
                raise ValueError(f"negative stain: choose the classes of {src.name} yourself (the automatic choice is "
                                 "not used on stain - on a negative-stain data set it was no better than keeping "
                                 "particles at random)")
            return auto_classes(prj, src)

    @app.post("/api/project/cancel")
    def project_cancel(body: dict = Body(...)):
        from .scheduler import cancel
        prj = _prj()
        with _bad_request(ValueError), _access.EDIT_LOCK:
            _check_rev(prj, body)
            return dict(job=cancel(prj, body["job"]).name)

    @app.post("/api/project/stop")
    def project_stop(body: dict = Body(...)):
        """{job}: stop a running job (its process ends; the job becomes cancelled)."""
        from .scheduler import stop
        with _bad_request(ValueError, KeyError, PermissionError):
            j = stop(_prj(), body["job"])
        _kick()
        return dict(job=j.name, status=j.status)

    @app.post("/api/project/select")
    def project_select(body: dict = Body(...)):
        """{job, classes: [1-based], note, round}: the choice for a waiting Select job, or a new Select of a class job
        (round: the round of a continuous Class2D the gallery showed - refused when another has ended since)."""
        from .scheduler import complete_select
        with _bad_request(ValueError, KeyError):
            try:
                j = complete_select(_prj(), body["job"], [int(k) for k in body.get("classes") or []],
                                    body.get("note", ""), round=body.get("round"))
            except Exception:           # in the dashboard's log too: a 400 is not logged, and a selection that
                import traceback        # stopped half-way left no trace of why (seen on a cluster)
                traceback.print_exc()
                raise
        _kick()
        mv = {k: j.params.get(k) for k in ("chosen_round", "chosen_classes", "moved_to_round", "moved_classes",
                                            "moved_how")} if j.params.get("moved_to_round") else None
        return dict(job=j.name, **({"moved": mv} if mv else {}))   # (a choice moved to a newer round: the page says so)

    @app.get("/api/project/extract_preview")
    @webtasks.endpoint(what="averaging the picked particles", scope=_scope)
    def project_extract_preview(picks: str, particle_a: float = 0.0, raw_box: int = 0, box_px: int = 0,
                                box_res_a: float = 5.0, recenter: int = 0, select: int = 0, dark: str = "pick",
                                fov_a: float = 0.0, part: str = "all"):
        """The boxes (px) these Extract settings give, what they depend on, and picked particles cut at fov_a (A):
        a dozen, their average (re-centred: and at the aligned centres), as saved, and the image of a point through
        the CTF (pipeline.extract_preview; the form redraws the boxes as its fields change). part "box": without the
        crops and averages (the form asks for this when only box fields changed: the particles are not cut again)."""
        from . import pipeline as pl
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            s = pl.ExtractSettings(particle_a=particle_a, raw_box=int(raw_box), box_px=int(box_px), box_res_a=box_res_a,
                                   recenter=int(recenter), select=int(select), dark=dark)
            return pl.extract_preview(prj, prj.job(picks), s, fov_a=min(max(fov_a, 0.0), 3000.0),
                                      part="box" if part == "box" else "all")

    @app.get("/api/project/recenter_sources")
    @webtasks.endpoint(what="finding the alignments of these picks", scope=_scope)
    def project_recenter_sources(picks: str):
        """The 2D / 3D alignments holding shifts of these picks' particles, which an Extract job of them can
        re-centre on (pipeline.recenter_sources: picks covered, shift from the pick)."""
        from . import pipeline as pl
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return JSONResponse(pl.recenter_sources(prj, pl.extract_input(prj, prj.job(picks), pl.ExtractSettings())[0]))

    @app.get("/api/project/session")
    @_batched
    def project_session():
        """The live session (livesession.status): every stage, its job, state, options and numbers; the events."""
        from . import livesession
        return livesession.status(_prj())

    @app.post("/api/project/session")
    @_batched
    def project_session_set(body: dict = Body(...)):
        """{stage, job?, state?, auto?, options?, once?}: change a live stage (livesession.set_stage; a tomo_* stage:
        livesta.set_stage); the next tick acts (once: run a stage whose auto is off one time). {kind}: the session's
        kind, spa or sta (subtomogram averaging), refused while a stage runs."""
        from . import livesession, livesta
        try:
            if body.get("kind"):                 # {kind: spa / sta}: the session's kind (livesta.set_kind)
                livesta.set_kind(_prj(), str(body["kind"]))
                if "stage" not in body:
                    return livesession.status(_prj())
            if "route" in body or "jobs_per_gpu" in body or "gpu_yield" in body:
                livesession.configure(_prj(), route=body.get("route"), jobs_per_gpu=body.get("jobs_per_gpu"),
                                      gpu_yield=body.get("gpu_yield"))
                live_wake.set()
                return livesession.status(_prj())
            livesession.set_stage(_prj(), body["stage"], job=body.get("job"), state=body.get("state"),
                                  auto=body.get("auto"), options=body.get("options"), once=bool(body.get("once")))
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e))
        live_wake.set()
        return livesession.status(_prj())

    @app.post("/api/project/session/review")
    @_batched
    def project_session_review(body: dict = Body(...)):
        """{action: retry_auto / threshold / continue / unattended, max_res_a?, min_share?, on?, note?}: the answer to
        the live session's review pause (livereview.answer); the next tick acts."""
        from . import livereview, livesession
        num = lambda k: None if body.get(k) is None else float(body[k])
        with _bad_request(ValueError, KeyError, TypeError):
            livereview.answer(_prj(), str(body.get("action") or ""), max_res_a=num("max_res_a"),
                              min_share=num("min_share"), on=None if body.get("on") is None else bool(body["on"]),
                              note=str(body.get("note") or ""))
        live_wake.set()
        return livesession.status(_prj())

    @app.post("/api/project/session/pickthreshold")
    @_batched
    def project_session_pickthreshold(body: dict = Body(...)):
        """{threshold ("same" / null: automatic / a number), min_ice, max_std, max_mean (null: as they are), apply
        ("new" / "all")}: the Live pick stage's job's limits changed on that job from its stored candidates
        (livesession.set_pick_limits); "all" also extracts every micrograph again with the new picks (a new Extract
        job of the stage, once the pick job has applied them)."""
        from . import livesession
        num = lambda k: None if body.get(k) is None else float(body[k])
        with _bad_request(ValueError, KeyError, TypeError):
            th = body.get("threshold", "same")
            prj = _prj()                         # the body names no job, so Access cannot check the route's lease:
            pk = livesession._stage_job(prj, livesession.load(prj)["stages"]["pick"])     # another user editing the
            if pk is not None:                   # stage's job's threshold on its page refuses this change (423)
                _access.check_lease(prj, pk)
            r = livesession.set_pick_limits(_prj(), "same" if th == "same" else (None if th is None else float(th)),
                                            num("min_ice"), num("max_std"), num("max_mean"),
                                            apply=str(body.get("apply") or "new"))
        live_wake.set()
        return dict(r, status=livesession.status(_prj()))

    @app.get("/api/project/pickthreshold/preview")
    def project_pickthreshold_preview(job: str, threshold: str = "same", min_ice: float | None = None,
                                      max_std: float | None = None, max_mean: float | None = None, rules: str = "",
                                      fdr: float | None = None, threshold_by: str | None = None):
        """What a threshold / limits would keep from a picking job's stored candidates, beside what it keeps now
        (pickthreshold.preview; threshold "same", "auto" or a number; rules: a JSON list of {col, min, max} or of
        texts, empty: as the job has them; fdr / threshold_by: a TemplateMatch job's false-discovery rate and z / fdr,
        absent: as it has them)."""
        from . import pickthreshold as pt
        from .figjson import _clean
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            th = "same" if threshold in ("", "same") else None if threshold == "auto" else float(threshold)
            rl = json.loads(rules) if rules else None
            return _clean(pt.preview(prj, prj.job(job), pt.SAME if th == "same" else th, min_ice, max_std, max_mean,
                                     rules=rl, fdr=fdr, threshold_by=threshold_by))
