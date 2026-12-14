# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the mask editor (maskedit.py), for web/maskedit.js:

    GET  /api/project/maskedit/open?ref=[&job=]      the map (job, class, box, pixel size, resolution, the viewer
                                                     payload's header), the suggested settings and their text; job: a
                                                     MaskCreate job whose settings to start from
    GET  /api/project/maskedit/map?ref=              the viewer payload of the whole box (gallery.volume_payload), gzip
    POST /api/project/maskedit/preview               {ref, settings, level, colour}: JSON header length (uint32), the
                                                     header (numbers, warnings, histogram, timings), the mask on the
                                                     viewer's grid (uint8), [segment colours (uint8)]; gzip
    POST /api/project/maskedit/save                  {ref, settings, label}: the MaskCreate job, queued
"""
import gzip
import json
import struct

from fastapi import Request     # at module level: FastAPI resolves the handlers' annotations here


def router(project_of, kick=lambda: None):
    """The endpoints, with project_of() giving the open project (webapp's _prj) and kick() waking the queue."""
    from fastapi import APIRouter, Body, HTTPException
    from fastapi.responses import Response

    from . import maskedit as me
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/maskedit")

    def call(fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError, LookupError) as e:
            raise HTTPException(400, str(e))

    def binary(data: bytes, req: Request) -> Response:
        hdr = {"Cache-Control": "no-store"}
        if "gzip" in (req.headers.get("accept-encoding") or "").lower():
            data = gzip.compress(data, compresslevel=1, mtime=0)
            hdr["Content-Encoding"] = "gzip"
        return Response(data, media_type="application/octet-stream", headers=hdr)

    @r.get("/open")
    def open_(ref: str, job: str = ""):
        prj = project_of()

        def go():
            ed = me.editor(prj, ref)
            out = dict(ed.describe(), suggestion=ed.suggest())
            if job:
                j = prj.job(job)
                if j.type != "MaskCreate":
                    raise ValueError(f"{j.name} is not a Create mask job")
                out["settings"] = me.settings_of_params(j.params)
            return _clean(out)
        return call(go)

    @r.get("/map")
    def map_(ref: str, req: Request):
        prj = project_of()
        return binary(call(lambda: me.editor(prj, ref).payload), req)

    @r.post("/preview")
    def preview(req: Request, body: dict = Body(...)):
        prj = project_of()
        lv = body.get("level")

        def go():
            out = me.editor(prj, body["ref"]).preview(body.get("settings") or {}, None if lv in (None, "") else float(lv),
                                                      bool(body.get("colour")))
            mask, seg = out.pop("mask"), out.pop("segment_colours")
            if body.get("stats_only"):              # the page has this mask: only the numbers (a new map level)
                mask, seg = b"", None
            out.update(mask_bytes=bool(mask), segments_bytes=bool(seg))
            h = json.dumps(_clean(out)).encode()
            return struct.pack("<I", len(h)) + h + mask + (seg or b"")
        return binary(call(go), req)

    @r.post("/save")
    def save(body: dict = Body(...)):
        prj = project_of()
        j = call(lambda: me.save(prj, body["ref"], body.get("settings") or {}, body.get("label") or ""))
        kick()
        return dict(job=j.name, id=j.id, status=j.status)

    return r
