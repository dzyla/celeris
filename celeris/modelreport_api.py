# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a Refine model in map job's input model report (modelrefine.input_state / start_input_report),
for the Numbers tab of its page (web/modelreport.js): input and refined side by side.

    GET  /api/project/modelinput?job=      state none | running | done | failed; when done the files (project paths):
                                           report_input.json, residues_input.csv, compare_input.json
    POST /api/project/modelinput           {job}: an older job without them - the input model scored as the refined
                                           one, in a process of its own (one per job), cached in data/NNN/model_input/
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import modelrefine as mr

    r = APIRouter(prefix="/api/project/modelinput")

    def job_of(name):
        prj = project_of()
        try:
            return prj, prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @r.get("")
    def state(job: str):
        prj, j = job_of(job)
        if j.type != "RefineModel":
            raise HTTPException(400, f"{j.name} is not a Refine model in map job")
        return mr.input_state(prj, j)

    @r.post("")
    def compute(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        try:
            return mr.start_input_report(prj, j)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    return r
