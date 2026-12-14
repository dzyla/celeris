# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the StatePathway job (statepath.py), for its page (web/statepath.js):

    POST /api/project/statepath/anchor   {job, state, chain, end}: the route's direction from the user's anchor (a state
                                         that comes first, or the end state holding a chain's density comes first /
                                         last; state 0 and no chain clear it); returns {route, directed, first, reason}
    GET  /api/project/statepath/frames   ?job=: the frame maps the models are drawn with - mirrored when the model fits
                                         the other hand (older jobs: made on the first request in data/NNN/model_frames)
    GET  /api/project/statepath/extras   ?job=: what a job of an older version lacks (honest errors, sensitivity,
                                         verdict, route profile, named bodies, presence on the states' own maps), as
                                         computed earlier into data/NNN/statepath/ - only read here: {status: not_needed
                                         | none | running | ready (+ data) | failed (+ error)}
    POST /api/project/statepath/extras   {job}: compute them, in a process of its own (CPU; minutes on a ribosome)
    GET  /api/project/statepath/scene    ?job=&state=: what the page's 3D view shows for a state - its map and the model
                                         that sits in it on one grid (statepath.state_scene: a mirrored map and a moved
                                         model made on the first request in data/NNN/statepath_view/)

The landscape itself (landscape.json, report.json, the frames' maps, models/model_trace.json) is read as job files.
"""
from __future__ import annotations


def router(project_of):
    """The endpoints, with project_of() giving the open project (webapp's _prj)."""
    from fastapi import APIRouter, Body, HTTPException

    from . import statepath as sp

    r = APIRouter(prefix="/api/project/statepath")

    @r.post("/anchor")
    def anchor(body: dict = Body(...)):
        prj = project_of()
        try:
            j = prj.job(body.get("job"))
        except KeyError as e:
            raise HTTPException(404, str(e))
        try:
            return sp.set_anchor(prj, j, int(body.get("state") or 0), str(body.get("chain") or ""),
                                 str(body.get("end") or "first"))
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))

    @r.get("/frames")
    def frames(job: str):
        """The frame maps the models along the route are drawn with: the mirrored frames when the models sit in them
        (an older job's made now in its data folder). {maps, mirrored}"""
        prj = project_of()
        try:
            j = prj.job(job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        try:
            return sp.model_view_frames(prj, j)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.get("/scene")
    def scene(job: str, state: int = 1):
        """{state, map, map_file, kind, mirrored, resolution_a, model, model_file, model_how, note} (statepath.state_scene)."""
        prj = project_of()
        j = _job(prj, job)
        if j.type != "StatePathway" or j.status != "finished":
            raise HTTPException(400, f"{j.name}: a finished StatePathway job")
        try:
            return sp.state_scene(prj, j, int(state))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    def _job(prj, ref):
        try:
            return prj.job(ref)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @r.get("/extras")
    def extras(job: str):
        prj = project_of()
        j = _job(prj, job)
        if j.type != "StatePathway":
            raise HTTPException(400, f"{j.name} is not a StatePathway job")
        return sp.extras_status(prj, j)

    @r.post("/extras")
    def extras_start(body: dict = Body(...)):
        prj = project_of()
        j = _job(prj, body.get("job"))
        if j.type != "StatePathway" or j.status != "finished":
            raise HTTPException(400, f"{j.name}: a finished StatePathway job")
        return sp.start_extras(prj, j)

    return r
