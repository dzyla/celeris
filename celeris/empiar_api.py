# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Download from EMPIAR form's look-ups (web/empiar.js; empiar.py does the work). Each is a network call to EBI, made
only when the user asks (Look up, a folder opened, the selection changed), and kept for CACHE_S:

    GET  /api/project/empiar/info?entry=10204            the entry's metadata (empiar.entry_info)
    GET  /api/project/empiar/list?entry=10204&path=data  one folder of the entry (empiar.listing)
    POST /api/project/empiar/plan {entry, files, exclude, first_n, dest, method, ascp, aspera_key}
         what the selection comes to: files, movies, bytes (rounded sizes from the listing), the destination, its
         free space and what is needed, a few of the files; for aspera what is missing (your ascp / key file)

Every path starts with /api/project, so webapp's which_project middleware guards it (the request's project) like the others.
"""
from __future__ import annotations

import threading
import time

CACHE_S = 600.0


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import empiar as emp

    r = APIRouter()
    cache, lock = {}, threading.Lock()

    def cached(key, fn):
        now = time.time()
        with lock:
            hit = cache.get(key)
            if hit and now - hit[0] < CACHE_S:
                return hit[1]
        try:
            v = fn()
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(400, str(e)) from None
        except OSError as e:                             # offline, a firewall, EBI down
            raise HTTPException(502, f"EBI did not answer: {e}") from None
        with lock:
            cache[key] = (now, v)
            if len(cache) > 256:
                for k in sorted(cache, key=lambda k: cache[k][0])[:64]:
                    cache.pop(k, None)
        return v

    @r.get("/api/project/empiar/info")
    def empiar_info(entry: str):
        try:
            eid = emp.entry_id(entry)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return cached(("info", eid), lambda: emp.entry_info(eid))

    @r.get("/api/project/empiar/list")
    def empiar_list(entry: str, path: str = ""):
        try:
            eid = emp.entry_id(entry)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return cached(("list", eid, path.strip("/")), lambda: emp.listing(eid, path))

    @r.post("/api/project/empiar/plan")
    def empiar_plan(body: dict = Body(...)):
        prj = project_of()
        try:
            eid = emp.entry_id(body.get("entry"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

        def split(v):
            if isinstance(v, str):
                v = v.replace(";", ",").split(",")
            return tuple(x.strip() for x in (v or ()) if str(x).strip())
        files, exclude = split(body.get("files")), split(body.get("exclude"))
        first_n = int(body.get("first_n") or 0)
        sel = cached(("plan", eid, files, exclude, first_n), lambda: emp.select(eid, files, exclude, first_n))
        dest = emp.resolve_dest(prj, str(body.get("dest") or ""), eid)
        sp = emp.space(dest, sel["files"], str(body.get("method") or "https"))
        out = dict(entry=f"EMPIAR-{eid}", files=len(sel["files"]), movies=sel["movies"], bytes=sel["bytes"],
                   approx=sel["approx"], left_out=sel["dropped"], dest=dest, space=sp,
                   sample=[i.as_dict() for i in sel["files"][:40]])
        if str(body.get("method") or "").lower() == "aspera":
            out["aspera_missing"] = emp.check_aspera(body.get("ascp") or "", body.get("aspera_key") or "")
        return out

    return r
