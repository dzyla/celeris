# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a model page's Structures panel (modelstructs.py; web/modelstructs.js). They run in the
dashboard's own process (no worker): a list, a model read, a C-alpha superposition.

    GET  /api/project/modelstructs?job                 the structures relevant to the job, grouped (modelstructs.entries)
    GET  /api/project/modelstructs/trace?job&id        one structure on the page's frame (modelstructs.trace)
    POST /api/project/modelstructs/add {job, spec}    a file of the project or a PDB / AlphaFold DB id (downloaded once
                                                       into models/): its entry (modelstructs.add)
    POST /api/project/modelstructs/compare {job, a, b, ta, tb, chains_a, chains_b, chain_pairs, fit}
                                                       b compared with (fit: superposed on) a: RMSD, pairs, per chain, per
                                                       residue distance; b's new view transform (modelstructs.compare)
    POST /api/project/modelstructs/save {job, id, transform, name}
                                                       a copy moved by its view transform, in models/ (save_aligned)
    GET  /api/project/modelstructs/report?job&id       that structure's report in the job's map: state none | running |
                                                       done (files) | failed (modelstructs.report_state)
    POST /api/project/modelstructs/report {job, id}   computed in a process of its own (modelstructs.start_report)
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import modelstructs as ms

    r = APIRouter(prefix="/api/project/modelstructs")

    def job_of(name):
        prj = project_of()
        try:
            return prj, prj.job(name)
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))

    @r.get("")
    def listing(job: str):
        prj, j = job_of(job)
        return ms.entries(prj, j)

    @r.get("/trace")
    def trace(job: str, id: str):
        prj, j = job_of(job)
        try:
            return ms.trace(prj, j, id)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.post("/add")
    def add(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        try:
            return ms.add(prj, body.get("spec"))
        except (ValueError, OSError, RuntimeError) as e:
            raise HTTPException(400, str(e))

    @r.post("/compare")
    def compare(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        try:
            return ms.compare(prj, j, body.get("a"), body.get("b"), body.get("ta"), body.get("tb"),
                              body.get("chains_a") or None, body.get("chains_b") or None,
                              body.get("chain_pairs") or None, bool(body.get("fit", True)))
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.post("/save")
    def save(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        if getattr(prj, "remote", False):
            raise HTTPException(400, "not on a cluster node")
        try:
            return ms.save_aligned(prj, j, body.get("id"), body.get("transform") or None, str(body.get("name") or ""))
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.get("/report")
    def report(job: str, id: str):
        prj, j = job_of(job)
        try:
            return ms.report_state(prj, j, id)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.post("/report")
    def report_start(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        try:
            return ms.start_report(prj, j, body.get("id"))
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    return r
