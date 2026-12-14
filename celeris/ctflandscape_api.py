# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a CtfRefine job's per-particle defocus landscapes (ctflandscape.py):

    GET  /api/project/ctflandscape?job=        the judge numbers (split-band agreement, sharpness, micrograph change,
                                               fit gain, verdict) and the grid
    GET  /api/project/ctflandscape.csv?job=    every particle's landscape as CSV (one row per particle), made on request
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import Response

    from . import ctflandscape as cl
    from .figjson import _clean

    r = APIRouter(prefix="/api/project")

    def data_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
            return prj, j, cl.load(j)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.get("/ctflandscape")
    def state(job: str):
        _, j, d = data_of(job)
        return _clean(dict(job=j.name, **cl.judge(d)))

    @r.get("/ctflandscape.csv")
    def csv(job: str):
        prj, j, d = data_of(job)
        return Response(cl.csv_text(d, cl.stems_of(prj)), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{j.prefix}defocus_landscapes.csv"'})

    return r
