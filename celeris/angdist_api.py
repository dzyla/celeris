# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The angular distribution as a figure file for a paper (web/angdist.js "Save figure").

    POST /api/project/angdist/image   {panels: [{label, counts}], cmap, scale, quantity, bin_deg, full, format (png /
                                      svg / pdf), dpi, width_mm, theme (light / dark), title, sym, caption}
                                      -> the file (angdist.render), as an attachment

    GET  /api/project/angdist/job     ?job=N&figure=views / views_classes / tm
                                      -> {sym, whole, panels} from the job's stored poses (angdist.job_panels): a
                                      figure drawn before its counts were kept still gets the page's map, and a
                                      TemplateMatch job's kept picks are the ones kept now

The image route's page sends the counts it drew (a figure's x.plot.json "angdist", or the picks of the micrograph it shows), so the
route reads nothing of the project and writes nothing: it draws. Every value is checked (angdist.clean); one figure is
drawn at a time (the figure theme is the process's).
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException
    from fastapi.responses import Response
    r = APIRouter()

    @r.post("/api/project/angdist/image")
    def angdist_image(body: dict = Body(...)):
        from . import angdist
        project_of()                                  # (a page of an open project asks)
        try:
            a = angdist.clean(body)
            data = angdist.render(**a)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return Response(data, media_type=angdist.FORMATS[a["fmt"]],
                        headers={"Content-Disposition": f'attachment; filename="angular_distribution.{a["fmt"]}"',
                                 "Cache-Control": "no-store"})

    @r.get("/api/project/angdist/job")
    def angdist_job(job: int, figure: str = "views"):
        from . import angdist
        if figure not in ("views", "views_classes", "tm"):
            raise HTTPException(400, "figure: views, views_classes or tm")
        prj = project_of()
        try:
            j = prj.job(int(job))
        except Exception:                             # noqa: BLE001
            raise HTTPException(404, "no such job") from None
        if (figure == "tm") != (j.type == "TemplateMatch"):
            raise HTTPException(404, "this job has no such figure")
        a = angdist.job_panels(prj, j, per_class=figure == "views_classes")
        if a is None:
            raise HTTPException(404, "this job keeps no poses")
        return a
    return r
