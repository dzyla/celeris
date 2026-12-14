# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the Generate projections job (volproj.py), for its page (web/projections.js):

    GET /api/project/projections/atlas?job=&page=   thumbnails of PER_PAGE projections (JPEG; volproj.write_atlas, made
                                                    again when missing or older than the stack)
    GET /api/project/projections/image?job=&i=      projection i (0-based) at full size as an 8-bit PNG (its own
                                                    contrast, 0.5 - 99.5 percentiles)
"""
from __future__ import annotations

import io
import os


def router(project_of):
    """The endpoints, with project_of() giving the open project (webapp's _prj)."""
    from fastapi import APIRouter, HTTPException, Response

    from . import volproj as vp

    r = APIRouter(prefix="/api/project/projections")

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "Projections":
            raise HTTPException(400, f"{j.name} is not a Generate projections job")
        stack = j.find("projections.mrcs")
        if stack is None:
            raise HTTPException(404, f"{j.name} has no projections yet")
        return j, stack

    @r.get("/atlas")
    def atlas(job: str, page: int = 0):
        j, stack = job_of(job)
        p = os.path.join(vp.atlas_dir(j), f"page_{int(page):03d}.jpg")
        if not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(stack):
            try:
                vp.write_atlas(j, stack, page=int(page))
            except (ValueError, OSError) as e:
                raise HTTPException(400, str(e))
        if not os.path.exists(p):
            raise HTTPException(404, f"no atlas page {page}")
        from .filesend import open_checked
        with open_checked(j.root, p) as f:             # (inside the project, through its links, checked on what it opened)
            return Response(f.read(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})

    @r.get("/image")
    def image(job: str, i: int = 0):
        import mrcfile
        import numpy as np
        from PIL import Image
        j, stack = job_of(job)
        with mrcfile.mmap(stack, permissive=True, mode="r") as m:
            d = m.data[None] if m.data.ndim == 2 else m.data
            if not 0 <= int(i) < len(d):
                raise HTTPException(404, f"no projection {i} (0 - {len(d) - 1})")
            a = np.array(d[int(i)], np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        u8 = (np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).round().astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=300"})

    return r
