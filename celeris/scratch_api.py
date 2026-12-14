# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the scratch disk (scratch.py), for the This machine part of Project -> Compute & storage
(web/compute.js):

    GET  /api/project/scratch          the setting in effect for jobs run from this dashboard (the environment's
                                       CELERIS_SCRATCH, else the project's own setting, else the user's for every
                                       project), both saved settings, and the cache's use
    POST /api/project/scratch          {dir, gb, scope}: scope "user" (every project on this machine: the local lane of
                                       lanes.yaml) or "project" (this project only: project.json; the default, as
                                       before); dir "" turns that setting off
    POST /api/project/scratch/clear    remove every cached file no running job holds
"""
from __future__ import annotations

import os


def router(project_of):
    """The endpoints, with project_of() giving the open project (webapp's _prj)."""
    from fastapi import APIRouter, Body, HTTPException

    from . import scratch

    r = APIRouter(prefix="/api/project/scratch")

    @r.get("")
    def state():
        prj = project_of()
        try:
            scratch.migrate(prj)                         # an older dashboard's empty project setting: removed
        except OSError:
            pass
        return scratch.usage(prj)

    @r.post("")
    def set_(body: dict = Body(...)):
        d = str(body.get("dir") or "").strip()
        scope = str(body.get("scope") or "project")
        if scope not in ("user", "project"):
            raise HTTPException(400, "scope: user (every project on this machine) or project (this one)")
        try:
            gb = float(body.get("gb") or 0)
        except (TypeError, ValueError):
            raise HTTPException(400, "the quota is a number of GB")
        if gb < 0:
            raise HTTPException(400, "the quota is not negative")
        if d:
            d = os.path.abspath(os.path.expandvars(os.path.expanduser(d)))
            try:
                scratch.Cache(scratch.Config(d, gb, scope)).close()     # can be made and written
            except OSError as e:
                raise HTTPException(400, f"{d}: {e.strerror or e}")
        try:
            return scratch.set_setting(project_of(), d, gb, scope)
        except (OSError, ValueError) as e:
            raise HTTPException(400, str(e))

    @r.post("/clear")
    def clear():
        try:
            out = scratch.clear(project_of())
        except OSError as e:
            raise HTTPException(400, str(e.strerror or e))
        return dict(scratch.usage(project_of()), **out)

    return r
