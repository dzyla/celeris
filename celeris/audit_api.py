# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the audit trail (audit.py), the checksums (integrity.py) and the finalised records
(records.py), for the Audit page and the job page's Audit card (web/audit.js):

    GET  /api/project/audit                 entries, newest first: job, action, user, frontend, since, until, text,
                                            agent (agents / people / a name), before (seq), limit; + the actions,
                                            users, front ends and agents seen, the chain's head
    GET  /api/project/audit/verify          walk the chain (and the anchors, the records' heads); read only
    POST /api/project/audit/verify          the same, recorded (audit.verified) and anchored
    POST /api/project/audit/export          {format: csv|json, + the filters}: a download, recorded and anchored
    GET  /api/project/audit/job             ?job=: the job's entries, its checksums' state, its records
    GET  /api/project/integrity             ?job=: counts by status, problems; files= lists the files
    POST /api/project/integrity/check       {job?, rehash?}: read the files again (on a thread: a GET answers meanwhile)
    POST /api/project/integrity/hash        start the background hasher now
    GET  /api/project/records               every record (or ?job=)
    GET  /api/project/records/verify        ?id=: the record against its manifest and the project
    POST /api/project/records/finalise      {jobs, title, signer?, password?, comment?, pdf?}
    POST /api/project/records/sign          {id, signer, meaning, password?, comment?}
    POST /api/project/records/review        {id, reviewer, note?}
    GET  /api/project/records/file          ?id=&name=report.html|report.pdf|signoff.html|manifest.json

A GET never writes (a prefetch, a reload or another site's <img> must not add entries to the chain): what records is a
POST. Not `from __future__ import annotations`: FastAPI reads the handlers' Request annotations, imported inside router().
"""
import os
import threading


def router(project_of, password_of=lambda: ""):
    from fastapi import APIRouter, Body, HTTPException, Request
    from fastapi.responses import Response
    from .filesend import SnapshotFileResponse, served      # (its Content-Length = the bytes it sends: filesend.py)

    from . import audit, integrity, records

    r = APIRouter()
    checks: dict = {}                    # root -> {running, result}
    checks_lock = threading.Lock()       # (test-and-set of running: two requests at once start one check)

    def _job_ref(prj, job):
        if job in (None, ""):
            return None
        return prj.job(int(job) if str(job).isdigit() else job).id

    @r.get("/api/project/audit")
    def audit_list(job: str = "", action: str = "", user: str = "", frontend: str = "", since: str = "",
                   until: str = "", text: str = "", before: int = 0, limit: int = 200, agent: str = ""):
        prj = project_of()
        try:
            rows = audit.entries(prj, job=_job_ref(prj, job), action=action or None, user=user or None,
                                 frontend=frontend or None, since=since or None, until=until or None,
                                 text=text or None, newest_first=True, limit=max(1, min(limit, 2000)),
                                 before=before or None, agent=agent or None)
        except ValueError as e:
            raise HTTPException(400, str(e))
        with prj._db() as c:
            names = {i: n for i, n in c.execute("SELECT id, name FROM jobs")}
            acts = [a for (a,) in c.execute("SELECT DISTINCT action FROM audit ORDER BY action")]
            users = sorted({u for (u,) in c.execute(
                "SELECT DISTINCT COALESCE(json_extract(actor, '$.login'), json_extract(actor, '$.user')) FROM audit") if u})
            fronts = sorted({u for (u,) in c.execute("SELECT DISTINCT json_extract(actor, '$.frontend') FROM audit") if u})
            agents = sorted({u for (u,) in c.execute("SELECT DISTINCT json_extract(actor, '$.agent.name') FROM audit") if u})
            n = c.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
        for x in rows:
            x["job"] = names.get(x["job_id"])
        return dict(entries=rows, total=n, actions=acts, users=users, frontends=fronts, agents=agents, head=audit.head(prj),
                    descriptions=audit.ACTIONS)

    @r.get("/api/project/audit/verify")
    def audit_verify(record: bool = False):
        """The chain walked, nothing written (a recorded verification is the POST)."""
        if record:
            raise HTTPException(405, "a recorded verification is a POST to /api/project/audit/verify")
        return audit.verify(project_of())

    @r.post("/api/project/audit/verify")
    def audit_verify_recorded():
        """The chain walked and an audit.verified entry with the result (the head anchored)."""
        return audit.verify_and_record(project_of())

    @r.post("/api/project/audit/export")
    def audit_export(body: dict = Body(default={})):
        """{format: json | csv, job, action, user, since, until, frontend, text}: the trail as a download (recorded:
        audit.exported, and anchored - so a POST)."""
        prj = project_of()
        g = lambda k: str(body.get(k) or "")                        # noqa: E731
        format, job, action, user, since, until, frontend, text, agent = (  # noqa: A001
            g("format") or "json", g("job"), g("action"), g("user"), g("since"), g("until"), g("frontend"), g("text"),
            g("agent"))
        if format not in ("json", "csv"):
            raise HTTPException(400, "format: json or csv")
        try:
            body, mt = audit.export(prj, format, job=_job_ref(prj, job), action=action or None, user=user or None,
                                    since=since or None, until=until or None, frontend=frontend or None,
                                    text=text or None, agent=agent or None)
        except ValueError as e:
            raise HTTPException(400, str(e))
        text = body
        name = f"{os.path.basename(prj.root.rstrip('/'))}_audit.{format}"
        return Response(text, media_type=mt, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @r.get("/api/project/audit/job")
    def audit_job(job: str):
        from .webtiming import step
        prj = project_of()
        jid = _job_ref(prj, job)
        with step("entries"):
            ent = audit.entries(prj, job=jid, newest_first=True, limit=500)
        with step("integrity"):
            ig = integrity.status(prj, jid)
        with step("records"):
            rec = records.list_records(prj, jid)
        return dict(entries=ent, integrity=ig, records=rec)

    @r.get("/api/project/integrity")
    def integrity_state(job: str = "", files: bool = False, role: str = ""):
        prj = project_of()
        jid = _job_ref(prj, job)
        out = integrity.status(prj, jid)
        if files:
            out["files"] = integrity.files(prj, jid, role or None)
        st = checks.get(prj.root)
        out["check"] = None if st is None else dict(running=st["running"], result=st.get("result"),
                                                   error=st.get("error"))
        return out

    @r.post("/api/project/integrity/check")
    def integrity_check(body: dict = Body(default={})):
        prj = project_of()
        jid = _job_ref(prj, body.get("job"))
        with checks_lock:
            st = checks.get(prj.root)
            if st is not None and st["running"]:
                return dict(started=False, running=True)
            st = checks[prj.root] = dict(running=True)
        ctx = audit._actor.get()

        def work():
            with audit.acting(**(ctx or {})):
                try:
                    st["result"] = integrity.check(prj, jid, rehash=bool(body.get("rehash", True)))
                except Exception as e:          # noqa: BLE001 - shown on the page
                    st["error"] = f"{type(e).__name__}: {e}"
                finally:
                    st["running"] = False
        threading.Thread(target=work, daemon=True, name="integrity-check").start()
        return dict(started=True, running=True)

    @r.post("/api/project/integrity/hash")
    def integrity_hash():
        prj = project_of()
        return dict(started=integrity.maybe_start(prj, force=True))

    @r.get("/api/project/records")
    def records_list(job: str = ""):
        prj = project_of()
        from . import access, users
        u = access.current_user()
        return dict(records=records.list_records(prj, _job_ref(prj, job)), password=bool(password_of()),
                    os_user=audit.os_user(), user=dict(id=u["id"], name=u["name"], can_sign=users.can(u, "sign"))
                    if u else None)

    @r.get("/api/project/records/verify")
    def records_verify(id: int):                    # noqa: A002
        prj = project_of()
        try:
            return records.verify_record(prj, id)
        except KeyError as e:
            raise HTTPException(404, str(e))

    def _login(req) -> str:
        from .webapp import login_name
        return login_name(req)

    def _user(perm):
        """The logged-in user of a project with users (signing as themselves: access.require checks the right to
        sign); None without users."""
        from . import access
        u = access.current_user()
        if u is not None:
            access.require(perm, "sign a record")
        return u

    @r.post("/api/project/records/finalise")
    def records_finalise(req: Request, body: dict = Body(...)):
        prj = project_of()
        jobs = body.get("jobs")
        if not isinstance(jobs, list) or not jobs:
            raise HTTPException(400, "jobs: a list of job numbers or names")
        try:
            return records.finalise(prj, [int(j) if str(j).isdigit() else j for j in jobs], title=body.get("title") or "",
                                    signer=body.get("signer") or None, password=body.get("password"),
                                    comment=body.get("comment") or "", pdf=bool(body.get("pdf", True)),
                                    dashboard_password=password_of(), login=_login(req) or None, user=_user("sign")
                                    if body.get("signer") else None)
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e))

    @r.post("/api/project/records/sign")
    def records_sign(req: Request, body: dict = Body(...)):
        prj = project_of()
        try:
            return records.sign(prj, int(body.get("id")), body.get("signer") or "", body.get("meaning") or "",
                                password=body.get("password"), comment=body.get("comment") or "",
                                dashboard_password=password_of(), login=_login(req) or None, user=_user("sign"))
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))

    @r.post("/api/project/records/review")
    def records_review(body: dict = Body(...)):
        prj = project_of()
        try:
            return records.request_review(prj, int(body.get("id")), body.get("reviewer") or "", body.get("note") or "")
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))

    @r.get("/api/project/records/file")
    def records_file(id: int, name: str):            # noqa: A002
        prj = project_of()
        try:
            rec = records.get(prj, id)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if name not in ("report.html", "report.pdf", "signoff.html", "manifest.json"):
            raise HTTPException(400, "name: report.html, report.pdf, signoff.html or manifest.json")
        p = os.path.join(prj.abs(rec["path"]), name)
        if not os.path.isfile(p):
            raise HTTPException(404, f"record {id} has no {name}")
        p = served(prj.root, p)                      # (inside the project, through its links: filesend.project_file)
        mt = {"html": "text/html", "pdf": "application/pdf", "json": "application/json"}[name.rsplit(".", 1)[1]]
        return SnapshotFileResponse(p, root=prj.root, media_type=mt, headers={"Cache-Control": "no-cache"})

    return r
