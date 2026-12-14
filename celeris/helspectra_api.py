# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the helical power spectra (helspectra.py), for the card on a filament Class2D / Extract page
(web/helspectra.js):

    GET  /api/project/helspectra/state?job=                    filament or not, stored variants, a computation running,
                                                               the groups (0 = all, then the classes) with pictures,
                                                               helical symmetries known in the project
    GET  /api/project/helspectra/view?job=&tag=&group=&bg=     one group's average, sum of power spectra and power
                                                               spectrum of the sum (8-bit PNGs, display ranges, grid)
    POST /api/project/helspectra/compute                       {job, res_a}: from the particle images, in a process of
                                                               its own (one per job); the state says when it is done
    GET  /api/project/helspectra/index?job=&tag=&group=&res=&rise_min=&rise_max=&radius=
                                                               the layer lines indexed (helindex.index_job: candidate
                                                               rise / twist / Cn, each with its coarse operators)
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import helspectra as hs
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/helspectra")

    def job_of(name):
        prj = project_of()
        try:
            return prj, prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))

    def call(fn):
        try:
            return _clean(fn())
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.get("/state")
    def state(job: str):
        prj, j = job_of(job)
        return call(lambda: hs.state(prj, j))

    @r.get("/view")
    def view(job: str, tag: str = "", group: int = 0, bg: int = 1):
        prj, j = job_of(job)
        return call(lambda: hs.view(prj, j, tag or None, int(group), bool(int(bg))))

    @r.get("/index")
    def index(job: str, tag: str = "", group: int = 0, res: float = 0.0, rise_min: float = 1.0,
              rise_max: float = 30.0, radius: float = 0.0, cn_max: int = 6, consensus: int = 1,
              point_group: str = "search"):
        from . import helindex as hi
        prj, j = job_of(job)
        s = hi.IndexSettings(rise_min_a=float(rise_min), rise_max_a=float(rise_max), radius_a=float(radius),
                             cn_max=int(cn_max), point_group=point_group or "search")
        try:
            hi.point_groups(s)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not 0 < s.rise_min_a < s.rise_max_a:
            raise HTTPException(400, "rise range: 0 < rise_min < rise_max")
        return call(lambda: hi.index_job(prj, j, tag or None, None if int(group) == 0 and int(consensus) else int(group),
                                         s, float(res)))

    @r.post("/compute")
    def compute(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        if j.status != "finished" or j.type not in ("Class2D", "Extract", "Polish", "CtfRefine"):
            raise HTTPException(400, f"{j.name}: a finished Class2D or Extract job of filament segments")
        if not hs.is_filament(prj, j):
            raise HTTPException(400, f"{j.name} holds no filament segments")
        res = float(body.get("res_a") or 0)
        return call(lambda: hs.start(prj, j, res))

    return r
