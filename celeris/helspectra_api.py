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


INDEX_RISE_A = (0.2, 500.0)     # the index route's rise window (A)
INDEX_CN_MAX = 24               # ... its largest point group
INDEX_SEED_POINTS = int(2e8)    # ... and the lattices one request may try (helindex.seed_points: about 1e7 a second)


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
              rise_max: float = 30.0, radius: float = 0.0, consensus: int = 1,
              point_group: str = "C1"):
        from . import helindex as hi
        prj, j = job_of(job)
        # a request's numbers: each within what a helix can have, and the index's work capped (the rise range and the
        # point group set it: rise_max 5000 held a worker and its memory)
        import math
        if not all(math.isfinite(float(v)) for v in (res, rise_min, rise_max, radius)):
            raise HTTPException(400, "res, rise_min, rise_max and radius are finite numbers")
        if not INDEX_RISE_A[0] <= float(rise_min) < float(rise_max) <= INDEX_RISE_A[1]:
            raise HTTPException(400, f"rise range: {INDEX_RISE_A[0]:g} <= rise_min < rise_max <= {INDEX_RISE_A[1]:g} A")
        if not 0 <= float(radius) <= 1e4 or not 0 <= float(res) <= 1e3:
            raise HTTPException(400, "radius: 0 (from the average) to 10000 A; res: 0 (the spectra's Nyquist) to 1000 A")
        if int(group) < 0:
            raise HTTPException(400, "group: 0 (all segments) or a class number")
        s = hi.IndexSettings(rise_min_a=float(rise_min), rise_max_a=float(rise_max), radius_a=float(radius),
                             point_group=point_group or "C1",
                             max_seed_points=INDEX_SEED_POINTS)
        try:
            if max(hi.point_groups(s)) > INDEX_CN_MAX:
                raise ValueError(f"point group: C1 to C{INDEX_CN_MAX}")
        except ValueError as e:
            raise HTTPException(400, str(e))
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
