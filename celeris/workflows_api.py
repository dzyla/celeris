# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of workflows (jobworkflows.py; web/workflows.js) and of deleting a job with every job made from it:

    GET  /api/project/workflows                  {workflows: [checked], user_file}
    GET  /api/project/workflows/raw?name=        one workflow as stored (for editing), with its scope
    POST /api/project/workflows/capture          {jobs: [names]} | {job, before?}: the workflow they make (not saved):
                                                 {workflow (as stored), checked, notes, left_out}
    POST /api/project/workflows/save             {workflow, name, description, scope user | project, old_name}
    POST /api/project/workflows/delete           {name, scope}
    POST /api/project/workflows/plan             {name | workflow, inputs {slot: job}, settings {key: {...}}, label}
    POST /api/project/workflows/apply            the same + lane: every job made and queued -> {jobs, notes}
    GET  /api/project/tree?job=                  the job and every job made from it, with what refuses deleting them
    POST /api/project/delete_tree                {job, confirm (the number of jobs shown)}: all of them to Trash/

Every path starts with /api/project, so webapp's which_project middleware guards it (the request's project) like the others.
"""
from __future__ import annotations


def router(project_of, maybe_project=lambda: None, kick=lambda: None):
    from fastapi import APIRouter, Body, HTTPException

    from . import jobworkflows as wf

    r = APIRouter()

    def bad(fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError, LookupError, OSError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    @r.get("/api/project/workflows")
    def workflows_list():
        prj = maybe_project()
        return dict(workflows=wf.load(prj), user_file=wf.user_path())

    @r.get("/api/project/workflows/raw")
    def workflows_raw(name: str):
        return bad(lambda: wf.raw(name, maybe_project()))

    @r.post("/api/project/workflows/capture")
    def workflows_capture(body: dict = Body(...)):
        prj = project_of()

        def go():
            refs = body.get("jobs") or wf.family(prj, body["job"], before=bool(body.get("before")))
            c = wf.capture(prj, refs, body.get("name") or "", body.get("description") or "")
            return dict(c, checked=wf.check(c["workflow"], "new", prj))
        return bad(go)

    @r.post("/api/project/workflows/save")
    def workflows_save(body: dict = Body(...)):
        scope = body.get("scope") or "user"
        if scope != "project":                  # the OS account's own workflows (every project): an owner's
            from . import access
            access.require("dashboard", "change the account's workflows (scope user)")
        prj = project_of() if scope == "project" else maybe_project()
        return dict(workflow=bad(lambda: wf.save(body["workflow"], body.get("name"), body.get("description"), scope,
                                                 prj, body.get("old_name") or None)))

    @r.post("/api/project/workflows/delete")
    def workflows_delete(body: dict = Body(...)):
        scope = body.get("scope") or "user"
        if scope != "project":                  # the OS account's own workflows (every project): an owner's
            from . import access
            access.require("dashboard", "change the account's workflows (scope user)")
        prj = project_of() if scope == "project" else None
        bad(lambda: wf.delete(body.get("name", ""), scope, prj))
        return dict(ok=True)

    def _which(body):
        return body.get("workflow") or body.get("name") or ""

    @r.post("/api/project/workflows/plan")
    def workflows_plan(body: dict = Body(...)):
        prj = project_of()
        return bad(lambda: wf.plan(prj, _which(body), body.get("inputs") or {}, body.get("settings") or {},
                                   body.get("label") or ""))

    @r.post("/api/project/workflows/apply")
    def workflows_apply(body: dict = Body(...)):
        prj = project_of()
        out = bad(lambda: wf.apply(prj, _which(body), body.get("inputs") or {}, body.get("settings") or {},
                                   body.get("label") or "", lane=body.get("lane") or None))
        kick()
        return out

    @r.get("/api/project/tree")
    def project_tree(job: str):
        prj = project_of()

        def go():
            j = prj.job(job)
            rows = []
            for n in [j.name, *prj.descendants(j)]:
                x = prj.job(n)
                run = prj.is_running(x)
                rows.append(dict(name=x.name, type=x.type, status=x.status, label=x.label, running=run,
                                 inputs=[prj.job(i).name for i in x.inputs], name_plain=wf.tname(x.type)))
            refusal = [f"{x['name']} is running: stop it first" for x in rows if x["running"]]
            return dict(job=j.name, jobs=rows, refusal=refusal)
        return bad(go)

    @r.post("/api/project/delete_tree")
    def project_delete_tree(body: dict = Body(...)):
        from . import access
        prj = project_of()
        with access.EDIT_LOCK:                          # (the version the page saw: another user's change since refuses)
            if body.get("rev") not in (None, ""):
                access.check_rev(prj, body["job"], body["rev"])
            out = bad(lambda: prj.delete_tree(body["job"], confirm=body.get("confirm")))
        kick()
        return dict(trash=[prj.rel(p) for p in out])

    return r
