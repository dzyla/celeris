# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the volume explorer (latent.py, web/latent.js) - the interface every heterogeneity model's
page uses:

    GET  /api/project/latent?job=                   the latent space: axes (each with its half-set reproducibility),
                                                     per-particle columns (base64 float32, one fixed row order), how a
                                                     map is made (browser: the basis payload; else the volume endpoint),
                                                     the particle values one can colour by
    GET  /api/project/latent/basis?job=&size=       linear models: mean + modes as one binary payload (cached, gzip),
                                                     the browser forms map(z) itself
    GET  /api/project/latent/volume?job=&z=&size=   the map at latent point z (comma-separated) as a 3D viewer payload
                                                     (gallery.volume_payload; cached); &file=1: its MRC's project path
    GET  /api/project/latent/values?job=&col=       one more per-particle value in the points' row order (base64)
    POST /api/project/latent/select                 {job, rows | uids, label, reconstruct}: a Select job of those
                                                     particles (+ a Reconstruct at their poses, queued)
    POST /api/project/latent/path                   {job, points: [[z...], ...], n_frames, label}: the job that writes
                                                     the maps along a path (Modes3D: ModeMaps kind path), queued
    GET  /api/project/latent/morph/contacts?job=&a=&b=   a finished ModelMorph job: what changes between frames a and b
                                                     (top movers, PISA's H-bonds / salt bridges and ChimeraX's contacts
                                                     gained and lost against the noise floor, interfaces between bodies
                                                     and chains per frame: morphcontacts.py), its own or computed on the
                                                     CPU in a process of its own ({state: computing} meanwhile: polled)
    GET  /api/project/latent/morph/contacts/steps?job=   the same frame by frame (each against the next), on request
    POST /api/project/latent/morph/states            {job, model_job?, model?}: a ModelMorph job on a StatePathway's
                                                     states (modelmorph.queue_from_states)
    POST /api/project/latent/morph/remake            {job, n_bins?}: a series / path ModelMorph job made again on
                                                     reconstructed bins (ModeMaps bins + ModelMorph, both queued)
"""
from __future__ import annotations

from fastapi import Request                  # (route annotations are resolved from this module's globals)


def router(project_of, cached, gz, kick=lambda: None):
    """project_of(): the open project (webapp._prj); cached(prj, fulls, opts, prefix, build) -> gzip bytes and gz(data,
    accept_encoding) -> Response: webapp's payload cache (_cached_payload, _gz_response); kick(): wake the queue."""
    from fastapi import APIRouter, Body, Header, HTTPException, Request

    from . import latent as lt
    from .figjson import _clean
    from .errorhelp import request_text

    r = APIRouter(prefix="/api/project/latent")

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type not in lt.PROVIDERS:
            raise HTTPException(400, f"{j.name} ({j.type}) has no latent space to explore")
        return prj, j

    def call(fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise HTTPException(400, request_text(e))  # (errorhelp: what is missing)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    @r.get("")
    def latent_info(job: str, accept_encoding: str = Header("")):
        prj, j = job_of(job)
        d = call(lambda: lt.info(prj, j))
        d["values"] = call(lambda: lt.value_columns(prj, j))
        return _json(_clean(d), accept_encoding)

    @r.get("/basis")
    def latent_basis(job: str, size: int = 160, accept_encoding: str = Header("")):
        prj, j = job_of(job)
        prov = lt.provider_of(j)
        if not hasattr(prov, "basis"):
            raise HTTPException(400, f"{j.name}: the map is computed on the server (/api/project/latent/volume)")
        size = max(48, min(int(size), 256))
        v = prov.modes_job(prj, j) if hasattr(prov, "modes_job") else j
        if hasattr(prov, "basis_files"):           # a provider with files of its own (not mean.mrc / mode_01.mrc)
            files = [f for f in prov.basis_files(prj, j) if f]
        else:
            files = [f for f in (v.find("mean.mrc"), v.find("mode_01.mrc")) if f]
        if not files:
            raise HTTPException(404, f"{v.name} has no mean.mrc / mode_01.mrc")
        code = max(_mtime(lt.__file__), _mtime(getattr(type(prov), "__module__", "") and
                                               __import__(type(prov).__module__, fromlist=["x"]).__file__))
        data = call(lambda: cached(prj, files, f"latent|{size}|{_sum_sig(prj, v)}|{code}", "latent_",
                                   lambda: prov.basis(prj, j, size)))
        return gz(data, accept_encoding)

    @r.get("/volume")
    def latent_volume(job: str, z: str, size: int = 160, file: int = 0, accept_encoding: str = Header("")):
        from . import gallery
        prj, j = job_of(job)
        zz = call(lambda: [float(x) for x in z.replace(";", ",").split(",") if x.strip()])
        path = call(lambda: lt.volume_file(prj, j, zz))
        if file:
            return dict(path=prj.rel(path), z=zz)
        size = max(48, min(int(size), 384))
        from .viewframe import choose
        side, info = choose(prj, path, "particle", job=j)      # the explorer's maps in the job's particle frame
        data = cached(prj, [path], f"latentvol|{size}|{info.get('rule')}:{side}", "",
                      lambda: gallery.volume_payload(path, size, None, True, None, frame_a=side, frame_info=info))
        return gz(data, accept_encoding)

    @r.get("/values")
    def latent_values(job: str, col: str):
        prj, j = job_of(job)
        import numpy as np
        v = call(lambda: lt.values(prj, j, col))
        f = v[np.isfinite(v)]
        return dict(col=col, values=lt.b64(v.astype(np.float32)), dtype="float32",
                    range=[float(np.percentile(f, 0.5)), float(np.percentile(f, 99.5))] if f.size else None)

    @r.get("/check")
    def latent_check(request: Request, job: str, accept_encoding: str = Header("")):
        """Is a mode an artefact (modecheck): the job's own check, else computed now on the CPU and cached in
        data/NNN/modecheck/; with the full table per mode / cluster."""
        from . import modecheck
        from .webapp import guard_write_branch
        prj, j = job_of(job)
        d = call(lambda: modecheck.cached(prj, j, gate=lambda: guard_write_branch(request, "the mode check")))
        full = modecheck.full_result(prj, j)
        d["tests_table"] = modecheck.table(full)
        d["clusters_table"] = modecheck.table(full, "clusters")
        d["covariates"] = (full or {}).get("covariates") or {}
        return _json(_clean(d), accept_encoding)

    @r.post("/select")
    def latent_select(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        out = call(lambda: lt.select(prj, j, rows=body.get("rows"), uids=body.get("uids"), label=body.get("label") or "",
                                     reconstruct=bool(body.get("reconstruct"))))
        kick()
        return out

    @r.post("/path")
    def latent_path(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        out = call(lambda: lt.path_job(prj, j, body.get("points") or [], int(body.get("n_frames") or 20),
                                       body.get("label") or ""))
        kick()
        return out

    @r.get("/morph")
    def latent_morph(job: str):
        """Model along a motion (modelmorph.py): the ModelMorph jobs on this job's frames and the fitted models."""
        from . import modelmorph
        prj, j = job_of(job)
        return _clean(call(lambda: modelmorph.explorer_list(prj, j)))

    @r.get("/morph/contacts")
    def latent_morph_contacts(request: Request, job: str, a: int = 0, b: int = 0, retry: int = 0,
                              accept_encoding: str = Header("")):
        """What changes between frames a and b (1-based; default the first and the last) of a finished ModelMorph job:
        top movers, hydrogen bonds / salt bridges / contacts gained and lost (morphcontacts.py) - the job's own
        contacts.json or data/NNN/contacts/; else {state: computing, estimate_s, elapsed_s} at once while a process of
        its own computes them (one per job; the page polls), {state: failed, error} after a failure (retry=1: again)."""
        from . import morphcontacts
        prj = project_of()
        try:
            j = prj.job(job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "ModelMorph" or j.status != "finished":
            raise HTTPException(400, f"{j.name} is not a finished Model along a motion job")
        from .webapp import guard_write_branch
        return _json(_clean(call(lambda: morphcontacts.request(
            prj, j, a or None, b or None, bool(retry),
            gate=lambda: guard_write_branch(request, "the contacts along the motion")))), accept_encoding)

    @r.get("/morph/contacts/steps")
    def latent_morph_steps(request: Request, job: str, retry: int = 0, accept_encoding: str = Header("")):
        """Each frame of a finished ModelMorph job against the next: changes, findings and those within noise per kind
        (computed as /morph/contacts: {state: computing} until its process is done)."""
        from . import morphcontacts
        prj = project_of()
        try:
            j = prj.job(job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "ModelMorph" or j.status != "finished":
            raise HTTPException(400, f"{j.name} is not a finished Model along a motion job")
        from .webapp import guard_write_branch
        return _json(_clean(call(lambda: morphcontacts.request_steps(
            prj, j, bool(retry), gate=lambda: guard_write_branch(request, "the contacts along the motion")))),
            accept_encoding)

    @r.post("/morph/remake")
    def latent_morph_remake(body: dict = Body(...)):
        """{job, n_bins?}: "Remake with reconstructed frames" - a ModeMaps bins job on the same Modes3D and a ModelMorph
        on it with the job's model and settings, both queued (modelmorph.remake_with_bins)."""
        from . import modelmorph
        prj = project_of()
        try:
            j = prj.job(body.get("job"))
        except KeyError as e:
            raise HTTPException(404, str(e))
        out = call(lambda: modelmorph.remake_with_bins(prj, j, int(body.get("n_bins") or 0) or None))
        kick()
        return out

    @r.post("/morph/states")
    def latent_morph_states(body: dict = Body(...)):
        """{job, model_job?, model?}: "Models of the states" - a ModelMorph job on a StatePathway's states, queued
        (modelmorph.queue_from_states; the pathway's own model unless one is given)."""
        from . import modelmorph
        prj = project_of()
        out = call(lambda: modelmorph.queue_from_states(prj, body.get("job"), body.get("model_job"), body.get("model") or ""))
        kick()
        return out

    @r.post("/morph")
    def latent_morph_queue(body: dict = Body(...)):
        """{job, points?, n_frames, model_job | model, elastic_weight}: a path job (when points are given) and a
        ModelMorph job on it, both queued."""
        from . import modelmorph
        prj, j = job_of(body.get("job"))
        out = call(lambda: modelmorph.queue_from_explorer(prj, j, body.get("points") or None, int(body.get("n_frames") or 12),
                                                          body.get("model_job") or None, body.get("model") or "",
                                                          float(body.get("elastic_weight") if body.get("elastic_weight") is not None else 1.0),
                                                          body.get("label") or ""))
        kick()
        return out

    return r


def _mtime(path) -> int:
    import os
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def _sum_sig(prj, job) -> str:
    """The job's summary time (sd / reproducibility come from it)."""
    import os
    try:
        return str(os.stat(os.path.join(prj.job(job).path, "summary.json")).st_mtime_ns)
    except OSError:
        return ""


def _json(obj, accept_encoding: str):
    import json

    from fastapi.responses import Response
    data = json.dumps(obj, separators=(",", ":")).encode()
    if len(data) > 32768 and "gzip" in (accept_encoding or "").lower():
        import gzip
        return Response(gzip.compress(data, 1), media_type="application/json", headers={"Content-Encoding": "gzip"})
    return Response(data, media_type="application/json")
