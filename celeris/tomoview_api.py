# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the tomography pages (web/tomoview.js; data and caches in tomoview.py):

    GET  /api/project/tomo/overview?job=                 tilt series, tomograms, picks and landmarks a job can show
    GET  /api/project/tomo/live?job=                     a running job's series so far: rev, state / tilts done per
                                                         series (a stat; the page's poll, tomo_live)
    GET  /api/project/tomo/tilts?job=&ts=                one series' tilts and their numbers (+ the corrected-from
                                                         series' numbers for TomoCtfRefine / TomoPolish)
    GET  /api/project/tomo/tiltchecks?job=&ts=           tilts that look broken: suggestions to leave them out
    GET  /api/project/tomo/tilt.png?job=&ts=&row=        a tilt image, binned, 8 bits (the page filters it)
    GET  /api/project/tomo/tiltps.png?job=&ts=&row=      its spectrum beside the fitted CTF
    GET  /api/project/tomo/tiltctf?job=&ts=&row=         the 1D CTF fit
    GET  /api/project/tomo/landmarks?job=&ts=            the alignment's landmarks per tilt
    GET  /api/project/tomo/gold?job=&ts=                 the gold disks erased per tilt (TomoReconstruct erase_gold)
    GET  /api/project/tomo/tomogram?job=&ts=             the tomogram's view header (made when first asked for)
    GET  /api/project/tomo/bricks?job=&ts=[&denoised=]   the view volume as the page fetches it (tomoview.bricks_head):
                                                         shape, planes per brick, bricks, bytes, identity id, coarse copy
    GET  /api/project/tomo/brick?job=&ts=&i=&v=[&denoised=]   brick i (planes i * planes ...; raw uint8, (z, y, x)) of the
                                                         view volume whose identity is v: kept by the browser for good
                                                         (immutable; ETag, 304), 409 when the tomogram was made again
    GET  /api/project/tomo/coarse?job=&ts=&v=[&denoised=]   its coarse copy (raw uint8, gzip when the browser takes it)
    GET  /api/project/tomo/slice.png?job=&ts=&axis=&index=&thick=[&fmt=]   a plane (slab mean) of the view volume (fmt
                                                         png, or webp / jpeg for display: about half the bytes)
    GET  /api/project/tomo/slicespec.png?(as slice.png)  that plane's 2D power spectrum (the missing wedge)
    GET  /api/project/tomo/oblique.png?job=&ts=&cx=&cy=&cz=&rot=&tilt=&psi=&thick=&size=[&a0=&b0=&step=&w=&h=]
                                                         a plane at any angle through (cx, cy, cz) (view voxels; tomoview
                                                         slice_oblique: frame from the angles, the picture's pixels from
                                                         a0 / b0 / step / w / h, default the whole plane at <= size px;
                                                         fmt as slice.png)
    GET  /api/project/tomo/volume?job=&ts=&size=&lowpass=           the tomogram for the 3D viewer (volume.js)
    GET  /api/project/tomo/picks?job=&ts=                the 3D picks / particles of a series
    GET  /api/project/tomo/hist?job=&ts=                 their score histogram
    GET  /api/project/tomo/particle.png?job=&uid=        a particle's extracted tilt images
    GET  /api/project/tomo/extract?job=&ts=              per tilt: particles seen, their defocus and depth
    GET  /api/project/tomo/gallery.png?job=&ts=&tilt_uid=&n=&lowpass=&seed=   particles' images at one tilt
    POST /api/project/tomo/rethreshold                   {job, threshold, label}: a new TomoPick job
    GET  /api/project/tomo/membranes?job=&ts=            a MembraneSegment job's membranes of a series (membranes.py)
    GET  /api/project/tomo/membranes.png?job=&ts=&axis=&index=&thick=&rev=   their labels in a plane (RGBA)
    GET  /api/project/tomo/membranes3d?job=&ts=          points on them for the 3D view
    POST /api/project/tomo/membranes/threshold           {job, ts (or none: every series), threshold (0: auto)}

Every answer carries Server-Timing: app;dur=<ms> (the time in the server, so a slow page can be split into server and
network).
"""
from __future__ import annotations

import contextvars
import json
import logging

_log = logging.getLogger("celeris.tomoview")
_JOB: contextvars.ContextVar = contextvars.ContextVar("tomoview_job")     # (the job of the request being answered)
_PRJ: contextvars.ContextVar = contextvars.ContextVar("tomoview_project")  # (and its project: call() reads in it)


def _timed_route():
    """An APIRoute that adds Server-Timing (app;dur=ms: the request in the server, from routing to the answer, the
    thread pool's wait included) to every answer."""
    import time

    from fastapi.routing import APIRoute

    class Timed(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()

            async def timed(request):
                t0 = time.perf_counter()
                resp = await handler(request)
                resp.headers.append("Server-Timing", f"app;dur={(time.perf_counter() - t0) * 1e3:.1f}")
                return resp
            return timed
    return Timed


def router(project_of, kick=lambda: None):
    """The endpoints, with project_of() giving the open project (webapp's _prj) and kick() waking the queue."""
    from fastapi import APIRouter, Body, Header, HTTPException
    from fastapi.responses import Response

    from . import tomoview as tv

    r = APIRouter(prefix="/api/project/tomo", route_class=_timed_route())

    def message(e):
        """An error as the page shows it: a KeyError's own text, not its repr - a bare name (a missing column of a
        table: "'tilt_uid'") says what is missing instead; "may still be writing it" only while the job runs, and
        the traceback of a finished job's KeyError goes to the log (a bug, not a table not written yet)."""
        if isinstance(e, KeyError):
            m = str(e.args[0]) if e.args else ""
            if " " in m:
                return m
            j = _JOB.get(None)
            if getattr(j, "status", "") in ("running", "queued", "waiting"):
                return f"not available yet: {m or 'a value'} is missing (the job is still writing it)"
            _log.error("tomogram page: KeyError %r for job %s", m, getattr(j, "name", "?"), exc_info=e)
            return f"{m or 'a value'} is missing from the job's results (a bug: the dashboard's log has the details)"
        return str(e)

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
            _JOB.set(j)                        # (this request's job: message() words its errors by its status)
            _PRJ.set(prj)
            return prj, j
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))

    def call(fn, read=True):
        """fn's answer; a read (every GET) inside Project.reading() (one catalog connection, each job row read once:
        an overview asked for 249 job rows, 1.8 s on a network file system); read=False for an answer that writes."""
        prj = _PRJ.get(None) if read else None
        try:
            if prj is None:
                return fn()
            with prj.reading():
                return fn()
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise HTTPException(400, message(e))

    def png(fn, cache=True, media="image/png"):
        return Response(call(fn), media_type=media,
                        headers={"Cache-Control": "private, max-age=600" if cache else "no-store"})

    def fmt_of(fmt):
        f = (fmt or "png").lower()
        if f not in tv.DISPLAY_FORMATS:
            raise HTTPException(400, f"fmt: one of {', '.join(tv.DISPLAY_FORMATS)}")
        return f

    IMMUTABLE = "private, max-age=31536000, immutable"

    def volume_part(fn, tag, if_none_match, gz=False, accept_encoding=""):
        """A brick / the coarse copy: 409 (with the identity now) when the view volume was made again, 304 when the
        browser has these bytes, else the bytes (gzip-compressed when gz and the browser takes it)."""
        try:
            data, vid = fn()
        except tv.StaleView as e:
            return Response(json.dumps(dict(detail="the tomogram was made again", id=str(e))), status_code=409,
                            media_type="application/json", headers={"Cache-Control": "no-store"})
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise HTTPException(400, message(e))
        zip_ = gz and "gzip" in (accept_encoding or "").lower()
        etag = f'"{vid}-{tag}{"-gz" if zip_ else ""}"'
        head = {"Cache-Control": IMMUTABLE, "ETag": etag, "Vary": "Accept-Encoding"}
        if if_none_match and etag.strip('"') in [x.strip().removeprefix("W/").strip('"') for x in if_none_match.split(",")]:
            return Response(status_code=304, headers=head)
        if zip_:
            import gzip
            data = gzip.compress(data, 1)
            head["Content-Encoding"] = "gzip"
        return Response(data, media_type="application/octet-stream", headers=head)

    def tomo_path(prj, j, ts, denoised=0):
        """denoised 1: the series' denoised tomogram (a Denoise job's), 2: its wedge-filled one (a TomoDewedge job's) -
        for looking at only - when there is one, else the tomogram."""
        _, s = tv.tilt_set(prj, j)
        t = tv.tomograms(prj, j).get(s.series[int(ts)]["name"])
        if not t:
            raise FileNotFoundError("no tomogram of this series")
        if int(denoised) == 2:
            return t.get("dewedged") or t["path"]
        return t.get("denoised") or t["path"] if denoised else t["path"]

    @r.get("/overview")
    def overview(job: str):
        prj, j = job_of(job)
        return call(lambda: tv.overview(prj, j))

    @r.get("/live")
    def live(job: str):
        prj, j = job_of(job)
        return Response(json.dumps(call(lambda: tv.live_state(prj, j))), media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    @r.get("/tilts")
    def tilts(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.tilts(prj, j, ts))

    @r.get("/tiltchecks")
    def tiltchecks(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.tilt_checks(prj, j, ts))

    @r.get("/tilt.png")
    def tilt(job: str, ts: int, row: int, aligned: int = 0):
        prj, j = job_of(job)
        return png(lambda: tv.tilt_png(prj, j, ts, row, aligned=bool(aligned)))

    @r.get("/tiltps.png")
    def tiltps(job: str, ts: int, row: int):
        prj, j = job_of(job)
        return png(lambda: tv.tilt_ps_png(prj, j, ts, row))

    @r.get("/tiltctf")
    def tiltctf(job: str, ts: int, row: int):
        prj, j = job_of(job)
        return call(lambda: tv.tilt_ctf(prj, j, ts, row))

    @r.get("/landmarks")
    def landmarks(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.landmarks(prj, j, ts))

    @r.get("/gold")
    def gold(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.gold_marks(prj, j, ts))

    @r.get("/tomogram")
    def tomogram(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.tomo_info(prj, j, ts))

    @r.get("/bricks")
    def bricks(job: str, ts: int = 0, denoised: int = 0):
        prj, j = job_of(job)
        try:
            head = call(lambda: tv.bricks_head(prj, tomo_path(prj, j, ts, denoised)))
        except tv.StaleView as e:              # (made again three times while read: the page asks again later)
            return Response(json.dumps(dict(detail="the tomogram is being made again", id=str(e))), status_code=409,
                            media_type="application/json", headers={"Cache-Control": "no-store"})
        return Response(json.dumps(head), media_type="application/json", headers={"Cache-Control": "no-store"})

    @r.get("/brick")
    def brick(job: str, ts: int, i: int, v: str = "", denoised: int = 0, if_none_match: str = Header("")):
        prj, j = job_of(job)
        return volume_part(lambda: tv.brick(prj, tomo_path(prj, j, ts, denoised), i, v or None), f"b{int(i)}",
                           if_none_match)

    @r.get("/coarse")
    def coarse(job: str, ts: int, v: str = "", denoised: int = 0, if_none_match: str = Header(""),
               accept_encoding: str = Header("")):
        prj, j = job_of(job)
        # (gzip: the binned copy is smoother - 0.76 of its bytes at level 1 on the HIV tutorial's TS_01 - where a brick
        # of the noisy view volume keeps 0.89 of them and costs 64 ms per 4 MB: bricks go as they are)
        return volume_part(lambda: tv.coarse_bytes(prj, tomo_path(prj, j, ts, denoised), v or None), "c",
                           if_none_match, gz=True, accept_encoding=accept_encoding)

    @r.get("/slice.png")
    def slice_(job: str, ts: int, axis: str = "z", index: int = 0, thick: int = 1, denoised: int = 0,
               fmt: str = "png"):
        prj, j = job_of(job)
        if axis not in ("x", "y", "z"):
            raise HTTPException(400, "axis: x, y or z")
        f = fmt_of(fmt)
        return png(lambda: tv.slice_png(prj, tomo_path(prj, j, ts, denoised), axis, index, max(1, min(int(thick), 101)),
                                        f), media=tv.picture_type(f))

    @r.get("/slicespec.png")
    def slicespec(job: str, ts: int, axis: str = "z", index: int = 0, thick: int = 1, denoised: int = 0,
                  fmt: str = "png"):
        prj, j = job_of(job)
        if axis not in ("x", "y", "z"):
            raise HTTPException(400, "axis: x, y or z")
        f = fmt_of(fmt)
        return png(lambda: tv.slice_spec_png(prj, tomo_path(prj, j, ts, denoised), axis, index,
                                             max(1, min(int(thick), 101)), f), media=tv.picture_type(f))

    @r.get("/oblique.png")
    def oblique(job: str, ts: int, cx: float, cy: float, cz: float, rot: float = 0.0, tilt: float = 0.0,
                psi: float = 0.0, thick: int = 1, size: int = 1024, a0: float | None = None, b0: float | None = None,
                step: float | None = None, w: int | None = None, h: int | None = None, denoised: int = 0,
                fmt: str = "png"):
        prj, j = job_of(job)
        rect = dict(a0=a0, b0=b0, step=step, w=w, h=h) if None not in (a0, b0, step, w, h) else None
        f = fmt_of(fmt)
        return png(lambda: tv.slice_oblique_png(prj, tomo_path(prj, j, ts, denoised), (cx, cy, cz), (rot, tilt, psi),
                                                max(1, min(int(thick), 101)), max(16, min(int(size), 2048)), rect, f),
                   media=tv.picture_type(f))

    @r.get("/volume")
    def volume(job: str, ts: int = 0, size: int = 256, lowpass: float = 0.0, denoised: int = 0):
        prj, j = job_of(job)
        return Response(call(lambda: tv.payload3d(prj, tomo_path(prj, j, ts, denoised), size, lowpass)),
                        media_type="application/octet-stream", headers={"Cache-Control": "private, max-age=600"})

    @r.get("/picks")
    def picks(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.picks(prj, j, ts))

    @r.get("/hist")
    def hist(job: str, ts: int | None = None):
        prj, j = job_of(job)
        return call(lambda: tv.histogram(prj, j, ts))

    @r.get("/particle.png")
    def particle(job: str, uid: str, lowpass: float = 20.0):
        prj, j = job_of(job)
        return png(lambda: tv.particle_png(prj, j, int(uid), lowpass_a=float(lowpass)))

    @r.get("/extract")
    def extract(job: str, ts: int = 0):
        prj, j = job_of(job)
        return call(lambda: tv.extract_tilts(prj, j, ts))

    @r.get("/gallery.png")
    def gallery(job: str, ts: int, tilt_uid: str, n: int = 24, lowpass: float = 20.0, seed: int = 0):
        prj, j = job_of(job)
        return png(lambda: tv.gallery_png(prj, j, ts, int(tilt_uid), max(1, min(int(n), 60)), float(lowpass), int(seed)))

    @r.post("/rethreshold")
    def rethreshold(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        new = call(lambda: tv.rethreshold(prj, j, float(body.get("threshold")), body.get("label") or ""), read=False)
        kick()
        return dict(job=new.name, picks=(prj.summary_of(new) or {}).get("picks"))

    @r.get("/membranes")
    def membranes(job: str, ts: int = 0):
        from . import membranes as mb
        prj, j = job_of(job)
        return call(lambda: mb.page_info(prj, j, ts) or {})

    @r.get("/membranes.png")
    def membranes_png(job: str, ts: int, axis: str = "z", index: int = 0, thick: int = 1, rev: int = 0):
        from . import membranes as mb
        prj, j = job_of(job)
        if axis not in ("x", "y", "z"):
            raise HTTPException(400, "axis: x, y or z")

        def make():
            v, head = tv.view_volume(prj, tomo_path(prj, j, ts))
            return mb.slice_png(prj, j, ts, axis, index, max(1, min(int(thick), 101)), head)
        return png(make)

    @r.get("/membranes3d")
    def membranes3d(job: str, ts: int = 0):
        from . import membranes as mb
        prj, j = job_of(job)
        return call(lambda: mb.points(prj, j, ts))

    @r.post("/membranes/threshold")
    def membranes_threshold(body: dict = Body(...)):
        from . import membranes as mb
        prj, j = job_of(body.get("job"))
        ts = body.get("ts")
        name = None
        if ts is not None:
            _, s = tv.tilt_set(prj, j)
            name = s.series[int(ts)]["name"]
        thr = body.get("threshold")
        summ = call(lambda: mb.set_threshold(prj, j, float(thr) if thr else None, name), read=False)
        return dict(membranes=summ.get("membranes"), area_nm2=summ.get("area_nm2"))

    return r
