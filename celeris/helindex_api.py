# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a HelicalSymmetry / HelicalIndex job (helsymjob.py, helindexjob.py) and of the symmetry chosen
on a HelicalSymmetry / HelicalIndex / HelicalScan / HelicalSearch page (web/helsym.js, web/helspectra.js,
web/helsearch.js); the layer lines themselves are helspectra_api's:

    GET  /api/project/helindex/state?job=     the job's chosen symmetry, its history, the jobs made with it, the
                                              candidates of its summary, its sources (segments / map)
    POST /api/project/helindex/choose         {job, rise_a, twist_deg, sym, source, copy}: helindexjob.choose
                                              (needs_choice when jobs already use the old choice; copy: a new job)
    GET  /api/project/helindex/entry?job=     the HelicalSymmetry / HelicalIndex jobs on a filament Class2D / Extract /
                                              Select (newest first), for the small line on its page
"""
from __future__ import annotations

import json


def router(project_of, view_of=None):
    """project_of() -> the open project; view_of(project) -> it through one catalog read (webapp._view: job, lineage,
    ancestor and summary lookups from memory) for the GETs - /entry runs on every filament Class2D / Extract page and
    took 2-3 s there on a network disk, a catalog connection per lookup."""
    from fastapi import APIRouter, Body, HTTPException

    from . import helindexjob as hj
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/helindex")

    def job_of(name, view=False):
        prj = project_of()
        if view and view_of is not None:
            prj = view_of(prj)
        try:
            return prj, prj.job(name)
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))

    @r.get("/state")
    def state(job: str):
        prj, j = job_of(job, view=True)
        if j.type not in hj.HELIX_TYPES:
            raise HTTPException(400, f"{j.name}: not a Helical symmetry job (or HelicalIndex / HelicalSearch / "
                                     "HelicalScan)")
        s = prj.summary_of(j) if j.status == "finished" else {}
        ll = (s.get("layer_lines") or {}) if j.type == "HelicalSymmetry" else s     # (the layer lines' part of it)
        return _clean(dict(job=j.name, type=j.type, status=j.status, chosen=s.get("chosen"),
                           particles=hj.segment_particles(prj, j), map_job=(j.params or {}).get("map"),
                           settings={k: (j.params or {}).get(k) for k in ("rise_min_a", "rise_max_a", "radius_a",
                                                                          "cn_max", "point_group", "consensus",
                                                                          "coarse_res_a")},
                           held=hj.chosen_of(j, s) if j.status == "finished" else None,
                           history=s.get("chosen_history") or [], users=hj.users_of(prj, j),
                           candidates=ll.get("candidates") or [], sources=ll.get("sources") or [],
                           segments=ll.get("segments"), map=ll.get("map"), agree=ll.get("agree"),
                           warnings=s.get("warnings") or [], copied_from=s.get("copied_from"),
                           **({"merged": s.get("candidates") or [], "routes": s.get("routes") or []}
                              if j.type == "HelicalSymmetry" else {})))

    @r.post("/choose")
    def choose(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        try:
            return _clean(hj.choose(prj, j.id, float(body.get("rise_a")), float(body.get("twist_deg")),
                                    str(body.get("sym") or "C1"), body.get("source"), bool(body.get("copy"))))
        except (TypeError, ValueError, KeyError) as e:
            raise HTTPException(400, str(e))

    @r.get("/entry")
    def entry(job: str):
        from .helspectra import is_filament
        prj, j = job_of(job, view=True)
        out = []
        if not is_filament(prj, j):
            return dict(job=j.name, helical=False, jobs=[])
        for row in prj.jobs().sort_values("id", ascending=False).itertuples():
            if row.type not in ("HelicalSymmetry", "HelicalIndex") or row.status in ("cancelled", "deleted"):
                continue
            try:
                p = json.loads(row.params or "{}")
            except ValueError:
                continue
            if str(p.get("segments") or "") != str(j.id):
                continue
            try:
                s = prj.summary_of(int(row.id)) if row.status == "finished" else {}
            except (KeyError, ValueError, OSError):
                s = {}
            out.append(dict(job=row.name, id=int(row.id), type=row.type, status=row.status, chosen=s.get("chosen"),
                            best=(s.get("candidates") or [None])[0]))
        return _clean(dict(job=j.name, helical=True, jobs=out))

    return r
