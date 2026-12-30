# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: final jobs, the review gate, delete, the publication report, the flow chart, job reports, rerun,
resume, finalize, follow. Moved from webapp.create.
"""
from __future__ import annotations

import collections
import os


def add_routes(app, *, _bad_request, _check_rev, _kick, live_wake, _prj, st, wake):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move)."""
    from fastapi import Body, HTTPException
    from fastapi.responses import Response
    from .filesend import SnapshotFileResponse, served
    from . import access as _access

    @app.post("/api/project/final")
    def project_final(body: dict = Body(...)):
        """Mark a job final (or not): {job, final: bool, note}; final jobs and their lineage make the report."""
        prj = _prj()
        marks = prj.mark_final(body["job"], bool(body.get("final", True)), str(body.get("note", "")))
        return dict(finals=[prj.job(i).name for i in sorted(marks)])

    @app.post("/api/project/review")
    def project_review(body: dict = Body(...)):
        """{job, action: use_anyway / gate_on / gate_off, note}: a flagged result marked as checked (its badge goes;
        with the project's review gate on, the jobs held on it start), or a held job's own gate turned off (run anyway)
        or on again (review.py; audit trail)."""
        from . import review as _rv
        prj = _prj()
        act = str(body.get("action") or "use_anyway")
        with _bad_request(ValueError, KeyError), _access.EDIT_LOCK:
            if act == "use_anyway":
                out = _rv.use_anyway(prj, body["job"], str(body.get("note") or ""))
            elif act in ("gate_on", "gate_off"):
                out = _rv.override(prj, body["job"], act == "gate_on", str(body.get("note") or ""))
            else:
                raise ValueError(f"review action {act!r}: use_anyway, gate_on or gate_off")
        wake.set()                                   # (the queue looks again: a job held on it may start now)
        return out

    @app.post("/api/project/review/gate")
    def project_review_gate(body: dict = Body(...)):
        """{on: bool}: the project's review gate (review.set_gate; audit trail). On: jobs made from flagged results wait
        until they are marked as checked. Off (the default): flags are warnings, nothing waits."""
        from . import review as _rv
        on = _rv.set_gate(_prj(), bool(body.get("on", True)))
        wake.set()
        return dict(review_gate=on)

    @app.post("/api/project/delete")
    def project_delete(body: dict = Body(...)):
        """Move a job to the project's Trash/ (refused while it runs, or when other jobs used it unless force)."""
        prj = _prj()
        with _bad_request(ValueError), _access.EDIT_LOCK:
            _check_rev(prj, body)
            return dict(trash=prj.delete_job(body["job"], force=bool(body.get("force", False))))

    @app.post("/api/project/report")
    def project_report_api(body: dict = Body(default={})):
        """The publication report of the final jobs (report.project_report): flowchart, methods, settings."""
        from .report import project_report
        prj = _prj()
        with _bad_request(ValueError):
            r = project_report(prj, finals=body.get("jobs") or None)
        with open(prj.abs(r["methods"]), encoding="utf-8") as fh:
            r["methods_text"] = fh.read()
        return r

    def _final_ids(jobs: str):
        return [int(x) for x in str(jobs or "").replace(" ", "").split(",") if x.isdigit()] or None

    @app.get("/api/project/report/data")
    def project_report_data(jobs: str = ""):
        """The Report page's data (report.report_data: final results, route, Table 1, methods, references): catalog
        rows, summaries and small files only - no file is written, nothing computed. jobs: final job numbers
        (comma-separated; default: every job marked final). None marked and none given: {empty: true, finals: []}."""
        from .report import report_data
        prj = _prj()
        finals = _final_ids(jobs)
        if not finals and not prj.final_marks():
            # nothing marked final yet: an empty report, not an error (the page says how to mark a job final)
            return dict(empty=True, finals=[], project=os.path.basename(prj.root.rstrip("/")))
        with _bad_request(ValueError, KeyError):
            return report_data(prj, finals=finals)

    @app.get("/api/project/report/deposition")
    def project_report_deposition(jobs: str = ""):
        """The Report page's Deposition section (deposition.summary): per final map the EMDB metadata filled from the
        project (item, value, job) and what is left, the EMPIAR image sets. Nothing written, no checksum."""
        from .deposition import summary
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return summary(prj, finals=_final_ids(jobs))

    _cls_mem = collections.OrderedDict()

    @app.get("/api/project/report/classes")
    def project_report_classes(job: int, quality: str = "preview", theme: str = "light", jobs: str = ""):
        """One class job of the report's route as a picture (reportclasses.png: 2D class averages with the selection's
        kept classes marked, or 3D class surfaces); quality preview | high; kept in memory by the job's state."""
        from .reportclasses import png
        from .report import _finals_of, chain
        prj = _prj()
        q = "high" if quality == "high" else "preview"
        th = "dark" if theme == "dark" else "light"
        with _bad_request(ValueError, KeyError, OSError):
            ids, _ = _finals_of(prj, _final_ids(jobs))
            route = chain(prj, ids)
            j = prj.job(job)
            key = (prj.root, j.id, getattr(j, "updated", 0), tuple(ids), q, th)
            if key not in _cls_mem:
                _cls_mem[key] = png(prj, j.id, q, th, route=route)
                while len(_cls_mem) > 32:
                    _cls_mem.popitem(last=False)
            data = _cls_mem[key]
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=600"})

    @app.get("/api/project/report/download")
    def project_report_download(what: str = "bundle", theme: str = "light", jobs: str = "", classes: str = ""):
        """One report file, written now into <project>/report/ and sent as an attachment: methods (.md), settings
        (.csv), table1 (.csv), table1_md, bib (references.bib), flowchart (.svg) / flowchart_png, pdf (report.pdf: the
        whole report on A4 pages, light), deposition (.zip of report/deposition: EMDB / EMPIAR files, deposition.py) or
        bundle (.zip of them all, both figure themes). theme: light | dark (the figure). classes: preview | high puts
        the route's classes in the PDF and the bundle (reportclasses.py); empty: none."""
        from .report import bundle, project_report
        prj = _prj()
        theme = "dark" if theme == "dark" else "light"
        with _bad_request(ValueError, KeyError):
            if what == "bundle":
                full = bundle(prj, _final_ids(jobs), theme=theme, classes=classes if classes in ("preview", "high") else "")
            elif what == "deposition":
                from .deposition import zip_folder
                full = zip_folder(prj, _final_ids(jobs))
            elif what == "pdf":
                from .reportpdf import write as write_pdf
                full = write_pdf(prj, _final_ids(jobs), classes=classes if classes in ("preview", "high") else "")
            else:
                key = dict(flowchart="flowchart_svg", flowchart_png="flowchart").get(what, what)
                r = project_report(prj, _final_ids(jobs), theme=theme)
                if key not in r or not isinstance(r[key], str):
                    raise ValueError(f"no report file {what!r}: methods, settings, table1, table1_md, bib, flowchart, "
                                     f"flowchart_png, pdf, deposition or bundle")
                full = prj.abs(r[key])
        full = served(prj.root, full)               # (a report file of the project: filesend.project_file)
        mt = {".png": "image/png", ".svg": "image/svg+xml", ".md": "text/markdown", ".csv": "text/csv",
              ".bib": "application/x-bibtex", ".zip": "application/zip", ".pdf": "application/pdf"}.get(os.path.splitext(full)[1],
                                                                            "application/octet-stream")
        return SnapshotFileResponse(full, root=prj.root, media_type=mt, filename=os.path.basename(full),
                                    headers={"Cache-Control": "no-cache"}, content_disposition_type="attachment")

    @app.get("/api/project/flow")
    def project_flow(job: str):
        """Flowchart of one job's lineage (report/flow_<job>.png)."""
        from .report import chain, flowchart
        prj = _prj()
        j = prj.job(job)
        os.makedirs(os.path.join(prj.root, "report"), exist_ok=True)
        base = os.path.join(prj.root, "report", f"flow_{j.id:03d}")
        flowchart(prj, chain(prj, [j.id]), [i for i in prj.final_marks()], base, title=f"How {j.name} was made")
        return dict(png=prj.rel(base + ".png"), svg=prj.rel(base + ".svg"))

    def _job_ids(job: str) -> list:
        ids = [x.strip() for x in str(job or "").split(",") if x.strip()]
        if not ids:
            raise HTTPException(400, "job is required")
        return [int(x) if x.isdigit() else x for x in ids]

    @app.get("/api/project/jobreport/info")
    def project_jobreport_info(job: str):
        """What the Export report dialog needs: the jobs' large files with sizes (a share bundle adds them only when
        asked), whether a PDF can be made here, and the project's report settings (project.json "report")."""
        from .jobreport import large_files, pdf_available, report_settings
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            ids = _job_ids(job)
            large = [dict(f, job=prj.job(i).name) for i in ids for f in large_files(prj, i)]
        return dict(jobs=[prj.job(i).name for i in ids], large=large, pdf=bool(pdf_available()),
                    report=report_settings(prj))

    @app.get("/api/project/jobreport")
    def project_jobreport(job: str, format: str = "html", figures: int = 1, settings: int = 1, log: int = 0,
                          pictures: int = 1, large: str = "", author: str = "", org: str = "", footer: str = "",
                          title: str = "", inline: int = 0):
        """A report of one job (or several, comma-separated: one combined report) written now into
        <project>/report/jobs/ (jobreport.export) and sent: html (one self-contained page), pdf (headless Chromium;
        501 with the reason when there is none - the HTML's Print -> Save as PDF gives the same pages), zip (share
        bundle; large = comma-separated paths from /jobreport/info, or all) or json (the report's data)."""
        from .jobreport import PdfUnavailable, export
        prj = _prj()
        fmt_ = format if format in ("html", "pdf", "zip", "json") else "html"
        with _bad_request(ValueError, KeyError):
            ids = _job_ids(job)
            try:
                full = export(prj, ids if len(ids) > 1 else ids[0], fmt_, figures=bool(figures),
                              all_settings=bool(settings), log=bool(log), pictures=bool(pictures), large=large,
                              author=author or None, org=org or None, footer=footer or None, title=title or None)
            except PdfUnavailable as e:
                raise HTTPException(501, str(e)) from None
        full = served(prj.root, full)
        mt = {"html": "text/html", "pdf": "application/pdf", "zip": "application/zip",
              "json": "application/json"}[fmt_]
        return SnapshotFileResponse(full, root=prj.root, media_type=mt, filename=os.path.basename(full),
                                    headers={"Cache-Control": "no-cache"},
                                    content_disposition_type="inline" if inline and fmt_ in ("html", "pdf") else "attachment")

    @app.post("/api/project/rerun")
    def project_rerun(body: dict = Body(...)):
        """Run a job again (jobs.rerun): particle jobs as a new job with the same parameters, movie jobs carry on
        with movies they do not have. One run at a time."""
        from .scheduler import queue_rerun
        prj = _prj()
        if prj.job(body["job"]).type == "Import":    # Continue with new movies: the same job, at once (no queue)
            from .moviejobs import import_more
            with _bad_request(ValueError):
                r = import_more(prj, body["job"], log=st._log)
            _kick()
            live_wake.set()
            return dict(job=prj.job(body["job"]).name, status=prj.job(body["job"]).status, **r)
        with _bad_request(ValueError):
            from .scheduler import replace_refusal
            old = prj.job(body["job"])
            if old.status in ("failed", "cancelled") and replace_refusal(prj, old) is None:   # restart in place: the
                _access.require("remove", "restart a job in place (its last run goes to the Trash)")   # run to Trash
            j = queue_rerun(prj, body["job"])
        _kick()
        note = prj.job(j.id).params.get("lane_dropped")     # (its lane could not be kept: it runs here - said so)
        if note:
            st._log(f"[rerun] {note}")
        back = prj.job(j.id).params.get("requeued_with")    # (failed only because this one had: queued again with it)
        if back:
            note = " ".join(x for x in (note, f"Queued again with it: {', '.join(back)}.") if x)
        return dict(job=j.name, status="queued", **({"notice": note} if note else {}),
                    **({"requeued": list(back)} if back else {}))

    @app.post("/api/project/resume")
    def project_resume(body: dict = Body(...)):
        """{job}: resume a failed or stopped MotionCtf / Pick / Extract / TemplateMatch job (scheduler.resume_job): the
        same job, what it did kept, its last outputs checked, the jobs that ended with it queued again with it."""
        from .scheduler import resume_job
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            j = resume_job(prj, body["job"], log=st._log)
        _kick()
        live_wake.set()                              # the Live cards say at once what they wait for now
        return dict(job=j.name, status=j.status, resumed=prj.summary_of(j).get("resumed"))

    @app.get("/api/project/finalize")
    def project_finalize_plan(job: str):
        """What Finalize with what is done would do for a stopped / failed movie or picking job (finalize.plan): can /
        why, done of total, the cut-short last outputs it drops, the stopped inputs it finalizes first. Changes nothing."""
        from .finalize import plan
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return plan(prj, job)

    @app.post("/api/project/finalize")
    def project_finalize(body: dict = Body(...)):
        """{job, chain=true}: finalize a stopped / failed movie or picking job with what it has done (finalize.py): its
        last outputs checked, the end-of-run step on what it has, finished with a `finalized` record; its stopped inputs
        first (chain false: refused)."""
        from .finalize import chain_of, finalize_job
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            ups, _ = chain_of(prj, prj.job(body["job"]))
            j = finalize_job(prj, body["job"], chain=bool(body.get("chain", True)), log=st._log)
        _kick()
        live_wake.set()                              # the Live cards say at once that a stage has no job
        return dict(job=j.name, status=j.status, finalized=prj.summary_of(j).get("finalized"),
                    chain=[u.name for u in ups])

    @app.post("/api/project/follow")
    def project_follow(body: dict = Body(...)):
        """{job, follow}: a queued job starts beside its running input (true) or waits for it to finish (false)."""
        from .scheduler import change_follow
        with _bad_request(ValueError, KeyError):
            j = change_follow(_prj(), body["job"], bool(body.get("follow")))
        _kick()
        return dict(job=j.name, follow=bool(j.params.get("follow")))
