# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the project's particle-stack format (particlestore.py), for Project -> Compute & storage
(web/compute.js):

    GET  /api/project/particleformat     {particle_format, formats, labels, options (title, size, reads), help}
    POST /api/project/particleformat     {particle_format: "mrcs" | "int8" | "int8-zstd"}: saved in project.json; jobs made from now
                                         on write their stacks so, jobs already made keep theirs
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import particlestore as ps

    r = APIRouter(prefix="/api/project/particleformat")

    @r.get("")
    def state():
        return ps.state(project_of())

    @r.post("")
    def set_(body: dict = Body(...)):
        fmt = str(body.get("particle_format") or "")
        try:
            ps.check_format(fmt)                       # (a planned codec, e.g. int8-zstd: refused until it exists)
        except ValueError as e:
            raise HTTPException(400, str(e))
        prj = project_of()
        if getattr(prj, "remote", False):
            raise HTTPException(400, "not on a cluster node's copy of the project")
        try:
            ps.set_project_format(prj, fmt)
        except OSError as e:
            raise HTTPException(400, str(e.strerror or e))
        return ps.state(prj)

    return r
