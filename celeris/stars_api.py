# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the project's stars (stars.py) and the Starred job's page (starred.py; web/stars.js):

    GET    /api/project/stars?since=REV       {rev, stars: [...]} - or {rev, unchanged: true} when REV is current (pages
                                              poll this: one small query per call, the rows cached per revision)
    POST   /api/project/stars                 {stem | name, kind?, on? (default true), tags?, add_tags?, remove_tags?,
                                              note?, job?}: star / change / take off; -> {rev, star}
    DELETE /api/project/stars?stem=&kind=     take a star off
    GET    /api/project/starred?job=          a Starred job's gallery: rows, picking jobs to draw, stars new / gone since
    POST   /api/project/starred/make          {tags?, micrographs?}: a Starred job made and run now (a second) -> {job}
    POST   /api/project/starred/update        {job}: the stars again - this job, or a new one when it is in use -> {job}
    GET    /api/project/starred/image.png     ?job=&stem=&size=&lowpass=&contrast=&picks=&bar=&bar_a=&color=&width=
                                              &invert=&levels=&flat=&black=&white=: one micrograph rendered from its full-size file (a
                                              download; the grey levels as web/micdisplay.js shows them)
    GET    /api/project/starred/images.zip    the same options: every micrograph of the snapshot (or &stems=a,b)

Every path starts with /api/project, so webapp's which_project middleware guards it (the request's project) like the others.
"""
from __future__ import annotations

import os


def router(project_of, kick=lambda: None):
    from fastapi import APIRouter, Body, HTTPException
    from fastapi.responses import Response
    from .filesend import SnapshotFileResponse, served      # (its Content-Length = the bytes it sends: filesend.py)

    from . import starred as sd
    from . import stars as st
    from .figjson import _clean

    r = APIRouter()

    def bad(fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    @r.get("/api/project/stars")
    def stars_get(since: str = ""):
        prj = project_of()
        rv, rows = st.read(prj)
        if since and since == str(rv):
            return dict(rev=rv, unchanged=True)
        return _clean(dict(rev=rv, project=prj.root, stars=rows, tags=list(st.TAGS)))

    @r.post("/api/project/stars")
    def stars_post(body: dict = Body(...)):
        prj = project_of()
        name = body.get("stem") or body.get("name")
        kind = body.get("kind") or "micrograph"
        if body.get("on", True) is False:
            bad(lambda: st.unstar(prj, name, kind))
            return dict(rev=st.rev(prj), star=None)
        row = bad(lambda: st.star(prj, name, kind, tags=body.get("tags"), note=body.get("note"), job=body.get("job"),
                                  add_tags=body.get("add_tags"), remove_tags=body.get("remove_tags")))
        return _clean(dict(rev=st.rev(prj), star=row))

    @r.delete("/api/project/stars")
    def stars_delete(stem: str, kind: str = "micrograph"):
        prj = project_of()
        bad(lambda: st.unstar(prj, stem, kind))
        return dict(rev=st.rev(prj))

    def starred_job(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "Starred":
            raise HTTPException(400, f"{j.name} is not a Starred micrographs job")
        return prj, j

    @r.get("/api/project/starred")
    def starred_get(job: str):
        prj, j = starred_job(job)
        return _clean(bad(lambda: sd.gallery(prj, j)))

    @r.post("/api/project/starred/make")
    def starred_make(body: dict = Body(default={})):
        prj = project_of()
        s = sd.StarredSettings(tags=tuple(st.clean_tags(body.get("tags"))))
        j = bad(lambda: sd.starred_job(prj, body.get("micrographs") or None, s, body.get("label") or ""))
        sd.run_starred(prj, j)
        kick()
        return dict(job=prj.job(j.id).name)

    @r.post("/api/project/starred/update")
    def starred_update(body: dict = Body(...)):
        prj, j = starred_job(body.get("job"))
        n = bad(lambda: sd.refresh(prj, j))
        kick()
        return dict(job=n.name, new=n.id != j.id)

    def opts(size, lowpass, contrast, picks, bar, bar_a, color, width, invert, levels="auto", flat=1, black=0.0,
             white=1.0):
        return dict(size=max(0, min(int(size), 16384)), lowpass_a=max(0.0, float(lowpass)),
                    contrast=max(0.1, min(float(contrast), 10.0)), picks=picks or None, bar=bar, bar_a=float(bar_a),
                    color=color, width=max(0.5, min(float(width), 12.0)), invert=bool(invert),
                    levels="range" if levels == "range" else "auto", flat=bool(flat),
                    black=max(-2.0, min(float(black), 3.0)), white=max(-2.0, min(float(white), 3.0)))

    @r.get("/api/project/starred/image.png")
    def starred_image(job: str, stem: str, size: int = 0, lowpass: float = 20.0, contrast: float = 1.0, picks: str = "",
                      bar: str = "light", bar_a: float = 0.0, color: str = "#FFE600", width: float = 2.0,
                      invert: int = 0, download: int = 1, levels: str = "auto", flat: int = 1, black: float = 0.0,
                      white: float = 1.0):
        prj, j = starred_job(job)
        stem = os.path.basename(stem)
        row = next((x for x in bad(lambda: sd.data_of(j))["rows"] if x["stem"] == stem), None)
        if row is None or not row["mc"]:
            raise HTTPException(404, f"{stem} is not a starred micrograph of {j.name} with an image")
        o = opts(size, lowpass, contrast, picks, bar, bar_a, color, width, invert, levels, flat, black, white)
        try:
            data = sd.render_png(prj, row["mc"], stem, **o)
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        hd = {"Content-Disposition": f'attachment; filename="{sd.file_name(j, stem, o["size"])}"'} if download else {}
        return Response(data, media_type="image/png", headers=hd)

    @r.get("/api/project/starred/images.zip")
    def starred_zip(job: str, size: int = 0, lowpass: float = 20.0, contrast: float = 1.0, picks: str = "",
                    bar: str = "light", bar_a: float = 0.0, color: str = "#FFE600", width: float = 2.0, invert: int = 0,
                    stems: str = "", levels: str = "auto", flat: int = 1, black: float = 0.0, white: float = 1.0):
        prj, j = starred_job(job)
        o = opts(size, lowpass, contrast, picks, bar, bar_a, color, width, invert, levels, flat, black, white)
        want = [s for s in stems.split(",") if s] or None
        p = bad(lambda: sd.zip_all(prj, j, want, **o))
        return SnapshotFileResponse(served(prj.root, p), root=prj.root, media_type="application/zip", filename=f"{j.name}_images.zip")

    return r
