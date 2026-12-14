# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the Place molecules page (web/placemol.js, web/placescene.js; data in placemol.py):

    GET  /placemol?project=&job=[&unit=][&bare=1]              the scene alone (web/placemol.html; placerender.py)
    GET  /api/project/placemol/scene?job=                      scene.json (+ the page's saved edits)
    GET  /api/project/placemol/instances?job=&unit=            one tomogram's copies per type (Å, quaternions, ...)
    GET  /api/project/placemol/mesh?job=&type=&lod=&level=[&smooth=]   a type's surface (placemol.mesh_bytes), cached;
                                                               smooth: of the map low-passed to that resolution (Å)
    GET  /api/project/placemol/segmesh?job=&key=&unit=&lod=[&smooth=]   a segmentation's surface in one tomogram
                                                               (placeseg.py); smooth: Taubin rounds
    GET  /api/project/placemol/volume?job=&unit=&size=&lowpass=[&view=residual]   the tomogram for the 3D viewer
                                                               (tomoview.payload3d), or a micrograph / its residual
                                                               as a plane (placespa.payload)
    GET  /api/project/placemol/export?job=&name=               an export file (exports/)
    POST /api/project/placemol/save                            {job, levels, colors, camera, look, ...}: kept with the
                                                               scene; levels / colours also re-make the exports
"""
from __future__ import annotations

import os


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException
    from fastapi.responses import HTMLResponse, Response
    from .filesend import SnapshotFileResponse, served      # (its Content-Length = the bytes it sends: filesend.py)

    from . import placemol as pm

    r = APIRouter(prefix="/api/project/placemol")
    page = APIRouter()

    @page.get("/placemol", response_class=HTMLResponse)
    def scene_page():
        with open(os.path.join(os.path.dirname(__file__), "web", "placemol.html"), encoding="utf-8") as fh:
            return HTMLResponse(fh.read(), headers={"Cache-Control": "no-store"})

    def job_of(name):
        prj = project_of()
        try:
            return prj, prj.job(name)
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))

    def call(fn):
        try:
            return fn()
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise HTTPException(400, str(e))

    @r.get("/scene")
    def scene(job: str):
        prj, j = job_of(job)
        return call(lambda: pm.scene_of(prj, j))

    @r.get("/instances")
    def instances(job: str, unit: str):
        prj, j = job_of(job)
        return call(lambda: pm.instances_of(prj, j, unit))

    @r.get("/mesh")
    def mesh(job: str, type: str, lod: int = 0, level: float = 0.0, smooth: float = 0.0):
        prj, j = job_of(job)
        return Response(call(lambda: pm.mesh_of(prj, j, type, lod, level, smooth)), media_type="application/octet-stream",
                        headers={"Cache-Control": "private, max-age=600"})

    @r.get("/segmesh")
    def segmesh(job: str, key: str, unit: str, lod: int = 0, smooth: int = 0):
        from .placeseg import seg_mesh
        prj, j = job_of(job)
        return Response(call(lambda: seg_mesh(prj, j, key, unit, lod, smooth)), media_type="application/octet-stream",
                        headers={"Cache-Control": "private, max-age=600"})

    @r.get("/volume")
    def volume(job: str, unit: str, size: int = 256, lowpass: float = 0.0, view: str = ""):
        from . import tomoview as tv
        prj, j = job_of(job)

        def go():
            sc = pm.scene_of(prj, j)
            u = next((x for x in sc["units"] if x["name"] == unit), None)
            if u is None:
                raise FileNotFoundError(f"{j.name}: no tomogram or micrograph {unit}")
            if u.get("kind") == "micrograph":       # a plane (placespa.payload); view=residual: the residual micrograph
                from .placespa import payload
                path = u["path"]
                if view == "residual":
                    path = os.path.join(prj.abs(sc["data"]), "residual", f"{unit}.mrc")
                    if not os.path.exists(path):
                        raise FileNotFoundError(f"{j.name}: no residual of {unit}")
                return payload(prj, path, u["apix"], size, lowpass,
                               cache_dir=os.path.join(prj.abs(sc["data"]), "display"))
            return tv.payload3d(prj, u["path"], size, lowpass)
        return Response(call(go), media_type="application/octet-stream", headers={"Cache-Control": "private, max-age=600"})

    @r.get("/export")
    def export(job: str, name: str):
        prj, j = job_of(job)
        if "/" in name or "\\" in name or os.sep in name or name.startswith(".") or name != os.path.basename(name):
            raise HTTPException(400, "a file name")     # (both separators: "/" is one on Windows too, where os.sep is "\\")
        p = os.path.join(j.path, "exports", name)
        if not os.path.exists(p):
            raise HTTPException(404, f"{j.name}: no export {name}")
        return SnapshotFileResponse(served(prj.root, p), root=prj.root, filename=name)

    @r.post("/save")
    def save(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: pm.save_edits(prj, j, body))

    page.include_router(r)                    # (the endpoints under their prefix, the page at /placemol)
    return page
