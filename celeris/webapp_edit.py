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
            j = prj.job(j.id)                        # (assign may have renamed it: a Live extraction binned)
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

    # ------------------------------------------------------------------ the Jobs graph: wiring and drafts (jobgraph.py)
    @app.post("/api/project/jobgraph/wire")
    def project_jobgraph_wire(body: dict = Body(...)):
        """{target (job or draft "d<n>"), input, source (job), remove?, ref? (the one reference to take out)}: a wire
        dragged onto an input (jobgraph.wire): a
        job that has not started is made again with it, a stopped / failed one runs again with it, a finished or
        running one gets a draft copy; a refusal (input_refusal's words) changes nothing."""
        from . import jobgraph, livebranch, livequota
        prj = _prj()
        tgt = body["target"]
        node = jobgraph.is_draft(tgt) or livebranch.is_branch(tgt)     # (a Live node: refused by wire, with why)
        with _bad_request(ValueError, TypeError, KeyError), _access.EDIT_LOCK:
            if not node:
                _guard_change(prj, int(tgt))
            out = jobgraph.wire(prj, tgt if node else int(tgt), str(body["input"]),
                                int(body["source"]), remove=bool(body.get("remove")),
                                live_ids=livequota.stage_job_ids(prj), ref=body.get("ref") or None)
        _kick()
        return out

    @app.post("/api/project/jobgraph/draft")
    def project_jobgraph_draft(body: dict = Body(...)):
        """{type, inputs?, settings?, label?}: a new draft (a job not made yet, kept in project.json; Run makes it)."""
        from . import jobgraph
        with _bad_request(ValueError, TypeError, KeyError):
            d = jobgraph.add_draft(_prj(), str(body["type"]), body.get("inputs") or {}, body.get("settings") or {},
                                   body.get("label") or "")
        return dict(draft=d["id"], note=jobgraph.poses_note(_prj(), d["id"]))

    @app.post("/api/project/jobgraph/draft/run")
    def project_jobgraph_draft_run(body: dict = Body(...)):
        """{id}: make the draft's job through the queue, as the New job form does; the draft goes once it exists."""
        from . import jobgraph
        with _bad_request(ValueError, TypeError, KeyError, LookupError):
            j = jobgraph.run_draft(_prj(), str(body["id"]))
        _kick()
        return dict(job=j.name, status=j.status)

    @app.get("/api/project/session/templates")
    def project_live_templates():
        """The Live templates: built in and the user's own (livetemplates.listing)."""
        from . import livetemplates
        return dict(templates=livetemplates.listing())

    @app.post("/api/project/session/template")
    def project_live_template(body: dict = Body(...)):
        """{action: "apply", name} - the template's nodes and pickers added to the session; {action: "save", name,
        about, locked: {node: [settings]}} - the session's nodes as the user's template."""
        from . import livetemplates
        with _bad_request(ValueError, TypeError, KeyError, LookupError):
            act = body.get("action")
            if act == "apply":
                out = livetemplates.apply(_prj(), str(body["name"]))
                live_wake.set()
                return out
            if act == "save":                    # the OS account's file (every project): an owner's
                _access.require("dashboard", "save a Live template of the account")
                return livetemplates.save(_prj(), str(body.get("name") or ""), str(body.get("about") or ""),
                                          body.get("locked") or {})
            raise ValueError('action: "apply" or "save"')

    @app.post("/api/project/jobgraph/run_to_here")
    def project_jobgraph_run_to_here(body: dict = Body(...)):
        """{job}: make again what the job needs - each out-of-date job between it and an input made again since it ran,
        as a new job on the new ones (jobgraph.run_to_here)."""
        from . import jobgraph
        with _bad_request(ValueError, TypeError, KeyError, LookupError):
            out = jobgraph.run_to_here(_prj(), body["job"])
        _kick()
        return out

    @app.post("/api/project/jobgraph/draft/settings")
    def project_jobgraph_draft_settings(body: dict = Body(...)):
        """{id, settings}: these settings of a draft changed (the node's panel; the rest stay)."""
        from . import jobgraph
        with _bad_request(ValueError, TypeError, KeyError):
            d = jobgraph.set_draft_settings(_prj(), str(body["id"]), body.get("settings") or {})
        return dict(draft=d["id"], settings=d["settings"])

    @app.post("/api/project/session/branch")
    @_batched
    def project_session_branch(body: dict = Body(...)):
        """A Live node of the Jobs view (livebranch.py). {action: add, draft, trigger?}: the draft runs in rounds
        beside the session's stages; {action: trigger / settings / state / run / drop / draft, id, ...}: its trigger,
        its next rounds' settings, ▶ ❚❚ ■ (state running / paused / stopped), a round now, out of the session, back to a
        draft; {action: stage, stage, trigger}: a stage's trigger (its options), {action: stage, stage, state}."""
        from . import livebranch as B, livesession
        prj = _prj()
        a = str(body.get("action") or "")
        with _bad_request(ValueError, TypeError, KeyError):
            if a == "add":
                out = dict(node=B.add(prj, str(body["draft"]), body.get("trigger") or None)["id"])
            elif a == "all":                     # the session's Start / Pause / Stop all
                out = dict(nodes=B.set_all(prj, str(body.get("state") or "")))
            elif a == "stage":
                if body.get("trigger") is not None:
                    B.set_stage_trigger(prj, str(body["stage"]), body["trigger"])
                if body.get("state") is not None:
                    livesession.set_stage(prj, str(body["stage"]), state=str(body["state"]))
                out = dict(stage=str(body["stage"]))
            else:
                bid = str(body["id"])
                if not B.is_branch(bid):
                    raise ValueError(f"{bid!r} is not a Live node")
                if a == "save":                  # the panel: settings first, then the trigger
                    B.save(prj, bid, body.get("trigger") or None, body.get("settings") or None)
                elif a == "trigger":
                    B.set_trigger(prj, bid, body.get("trigger") or {})
                elif a == "settings":
                    B.set_settings(prj, bid, body.get("settings") or {})
                elif a == "state":
                    B.set_state(prj, bid, str(body.get("state") or ""))
                elif a == "run":
                    B.set_state(prj, bid, "running", now=True)
                elif a == "drop":
                    B.drop(prj, bid)
                elif a == "draft":
                    return dict(draft=B.to_draft(prj, bid)["id"])
                else:
                    raise ValueError(f"unknown action {a!r}: add, all, save, trigger, settings, state, run, drop, "
                                     "draft, stage")
                out = dict(node=bid)
        live_wake.set()
        return out

    @app.post("/api/project/jobgraph/draft/delete")
    def project_jobgraph_draft_delete(body: dict = Body(...)):
        """{id}: remove a draft (nothing was made from it)."""
        from . import jobgraph
        with _bad_request(KeyError):
            jobgraph.drop_draft(_prj(), str(body["id"]))
        return dict(ok=True)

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
    def project_autoselect(job: str, round: int = 0, rule: str = "split"):
        """The classes of a Class2D job that the automatic selection would keep (autoselect.py), to start from; refused
        on negative stain, as a Select in mode auto is (jobs_class2d.run_select waits for the user's choice there).
        round: the round of a continuous Class2D the gallery shows (its kept file, not the round being written)."""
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
            rnd = round or None
            if rnd is not None and src.type == "Class2D":
                from .jobs_class2d import newest_live_round
                if not newest_live_round(src):  # (no round kept: the job's files, as complete_select takes them)
                    now = int(prj.summary_of(src).get("round") or 0)
                    if now not in (0, rnd):
                        raise ValueError(f"{src.name} finished round {now} while you looked (you saw round {rnd}): "
                                         "look at the gallery again")
                    rnd = None
            return auto_classes(prj, src, round=rnd, rule=rule)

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
        """The live session (livesession.status): every stage, its job, state, options and numbers; the events. A
        live.json that cannot be read: 409 with what to do (livesession.state.Damaged)."""
        from . import livesession
        try:
            return livesession.status(_prj())
        except livesession.state.Damaged as e:
            raise HTTPException(409, str(e))

    @app.post("/api/project/session")
    @_batched
    def project_session_set(body: dict = Body(...)):
        """{stage, job?, state?, auto?, options?, once?}: change a live stage (livesession.set_stage; a tomo_* stage:
        livesta.set_stage); the next tick acts (once: run a stage whose auto is off one time). {quota}: the session's
        GPU quota (livequota.py: gpus, max_gpus, cluster_jobs). {jobs_per_gpu, gpu_yield, rounds}: the session's
        choices (livesession.configure). {collection_finished: true / false}: the end of the collection, or its undo
        (livesession.collection_finished). {webhook: URL or ""}: where new notifications are sent (livesession.
        set_webhook; none by default); {webhook_test: true}: one test notification now. The session's kind and route:
        POST /api/project/session/kind. brief: true -
        answered {ok: true} instead of the whole status (the Live page reads the session again itself)."""
        from . import livesession
        answer = (lambda: {"ok": True}) if body.get("brief") is True else (lambda: livesession.status(_prj()))
        try:
            if "kind" in body or "route" in body:
                raise ValueError("the session's kind and route are set together: POST /api/project/session/kind "
                                 "{kind, rev}")
            if "quota" in body:                  # {quota: {gpus, max_gpus, cluster_jobs}}: livequota.set_quota
                if not isinstance(body["quota"], dict):
                    raise ValueError("quota: {gpus, max_gpus, cluster_jobs}")
                from . import livequota
                livequota.set_quota(_prj(), **body["quota"])
                live_wake.set()
                return answer()
            if "stream" in body:                 # {stream: {stage, settings, how?}}: a running stream's settings
                from . import livestream         # (livestream.py): no how - what Save would ask; how new / again
                sb = body["stream"] if isinstance(body["stream"], dict) else {}
                if not sb.get("how"):
                    return livestream.preview(_prj(), str(sb.get("stage")), sb.get("settings") or {})
                out = livestream.apply(_prj(), str(sb.get("stage")), sb.get("settings") or {}, str(sb["how"]))
                live_wake.set()
                return out
            if "refine_reextract" in body:       # the Refine card's answer to the proposed re-extraction box
                rr = body["refine_reextract"] or {}
                out = livesession.confirm_reextract(_prj(), None if rr.get("no") else float(rr["box_a"]))
                live_wake.set()
                return out
            if "collection_finished" in body:    # the Live page's Collection finished (true) or its undo (false)
                out = livesession.collection_finished(_prj(), body["collection_finished"])
                live_wake.set()
                return {"ok": True} if body.get("brief") is True else out
            if "webhook" in body:                # the session's webhook (livesession.set_webhook; "" / null removes it)
                livesession.set_webhook(_prj(), body["webhook"])
                return {"ok": True} if body.get("brief") is True else answer()
            if body.get("webhook_test") is True:  # one test notification to the webhook now (livesession.send_test)
                return livesession.send_test(_prj())
            if body.get("abinitio_again"):       # ▶ ab initio again on the newest selection (livesession.abinitio_again)
                out = livesession.abinitio_again(_prj())
                live_wake.set()
                return out
            if "jobs_per_gpu" in body or "gpu_yield" in body or "rounds" in body:
                livesession.configure(_prj(), jobs_per_gpu=body.get("jobs_per_gpu"),
                                      gpu_yield=body.get("gpu_yield"), rounds=body.get("rounds"))
                live_wake.set()
                return answer()
            livesession.set_stage(_prj(), body["stage"], job=body.get("job"), state=body.get("state"),
                                  auto=body.get("auto"), options=body.get("options"), once=bool(body.get("once")))
        except (ValueError, KeyError, TypeError, LookupError) as e:     # (a value of the wrong kind: said, not a 500)
            raise HTTPException(400, str(e) or type(e).__name__)
        live_wake.set()
        return answer()

    @app.post("/api/project/session/kind")
    @_batched
    def project_session_kind(body: dict = Body(...)):
        """{kind: spa / template / sta, rev}: the session's kind and route as one change (livesession.set_kind_route);
        rev is the status's kind_rev the page read. A choice from another revision: 409, nothing changed (the page
        reads the session again); a refused change (a stage running, the Pick stage's job for template poses): 400."""
        from . import livesession
        try:
            out = livesession.set_kind_route(_prj(), str(body.get("kind") or ""), body.get("rev"))
        except livesession.StaleChoice as e:
            raise HTTPException(409, str(e))
        except (ValueError, KeyError, TypeError, LookupError) as e:
            raise HTTPException(400, str(e) or type(e).__name__)
        live_wake.set()
        return out

    @app.post("/api/project/session/graph")
    @_batched
    def project_session_graph(body: dict = Body(...)):
        """{pos: {stage: [x, y]}} the Live node graph's node positions (livegraph.py; cosmetic), {reset: true}: forget them."""
        from . import livegraph, livesession
        try:
            livegraph.set_positions(_prj(), body.get("pos"), reset=bool(body.get("reset")))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return livesession.status(_prj())

    @app.post("/api/project/session/review")
    @_batched
    def project_session_review(body: dict = Body(...)):
        """{action: retry_auto / threshold / continue / unattended, max_res_a?, min_share?, on?, note?, asked?}: the
        answer to the live session's review pause (livereview.answer; asked: the hold's `at` the page showed); the
        next tick acts."""
        from . import livereview, livesession
        num = lambda k: None if body.get(k) is None else float(body[k])
        with _bad_request(ValueError, KeyError, TypeError):
            livereview.answer(_prj(), str(body.get("action") or ""), max_res_a=num("max_res_a"),
                              min_share=num("min_share"), on=None if body.get("on") is None else bool(body["on"]),
                              note=str(body.get("note") or ""),
                              asked=None if body.get("asked") is None else float(body["asked"]))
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
