# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: values and filters, micrographs and their panels, picks and thresholds, particles, Live views,
input candidates and suggestions, snapshots, maps, masks, models, uploads, volumes. Moved from webapp.create.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import math
import os
import re
import threading

from . import pathmap
from . import webtasks

UPLOAD_WRITE_BYTES = 4 << 20     # project_upload: the body is written on a thread in pieces of this size
_UPLOADS: dict = {}              # uploads under way: key -> (device of the folder, bytes announced, {n: bytes written})
_UPLOAD_LOCK = threading.Lock()


def _dump_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def _put_bytes(path: str, data: bytes):
    with open(path, "wb") as fh:
        fh.write(data)


def add_routes(app, *, _bad_request, _in_project, _job, _kick, _prj, _rows, _scope, _summaries, UPLOAD_NAME_MAX, _view,
                view_only, workdir):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move); returns the ones create's later code uses."""
    from fastapi import Body, HTTPException, Header, Request as _WebRequest
    from fastapi.responses import JSONResponse, Response

    values_cache = {}

    def _values(prj, job):
        """filtersel.values of a job, kept while the job is unchanged (the page asks for counts as sliders move)."""
        from .filtersel import Values
        j = prj.job(job)
        key = (prj.root, j.id)
        hit = values_cache.get(key)
        stamp = os.path.getmtime(os.path.join(j.path, "job.json")) if os.path.exists(os.path.join(j.path, "job.json")) else 0
        if hit is None or hit[0] != stamp:
            values_cache.clear()                     # one job at a time: a particle table can be large
            hit = values_cache[key] = (stamp, Values(prj, j))
        return j, hit[1]

    @app.get("/api/project/value_sources")
    def project_value_sources():
        """The job types the Select by values page takes (filtersel.source_types)."""
        from .filtersel import source_types
        return source_types()

    @app.get("/api/project/values")
    def project_values(job: str):
        """Histograms of every numeric value of a particle job's particles (filtersel): the Select by values page."""
        from .filtersel import HIST_SAMPLE, histograms
        with _bad_request(ValueError, KeyError):
            j, df = _values(_prj(), job)
            return dict(job=j.name, n=int(len(df)), columns=histograms(df),
                        sampled=HIST_SAMPLE if len(df) > HIST_SAMPLE else None)

    @app.post("/api/project/filter")
    def project_filter(body: dict = Body(...)):
        """{job, rules: [{col, min, max}], regions: [{x, y, xlog, ylog, op, kind, poly}], invert, save: bool, label}:
        how many particles are inside the ranges and regions (filtersel.mask); save makes the Select job."""
        from .filtersel import can_rule, select_by_values
        from .valueplot_api import selection
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            j, df = _values(prj, body["job"])
            asked = [r for r in body.get("rules") or [] if r.get("col")]
            rules = [r for r in asked if can_rule(df, r["col"])]
            # (rules with a bound set: select_by_values ignores one with neither, so the preview names only these)
            missing = sorted({r["col"] for r in asked if not can_rule(df, r["col"])
                              and (r.get("min") is not None or r.get("max") is not None)})
            m = selection(df, rules, body.get("regions"), body.get("invert"))
            kept = int(len(df) if m is None else m.sum())
            if body.get("save"):
                # every rule asked for: one this source does not have is refused (select_by_values), never dropped
                # from the saved selection while the user believes it applies
                sj = select_by_values(prj, j, asked, body.get("label", ""), body.get("regions"), bool(body.get("invert")))
                return dict(kept=kept, total=int(len(df)), job=sj.name)
        return dict(kept=kept, total=int(len(df)), **(dict(missing=missing) if missing else {}))

    from .valueplot_api import router as valueplot_router
    app.include_router(valueplot_router(_prj, _values))  # 2D plots of the values, regions drawn on them (web/valueplot.js)
    from .angdist_api import router as angdist_router
    app.include_router(angdist_router(_prj))             # an angular distribution as a figure file (web/angdist.js)

    @app.get("/api/project/mics")
    @webtasks.endpoint(what="reading the micrographs' statistics", scope=_scope)
    def project_mics(job: str, since: str = "", accept_encoding: str = Header("")):
        """The micrographs of a movie job done so far (micview.mic_rows: CTF, motion, picks / particles), and how
        many its movies are - the dashboard's live statistics. since = the rev of an earlier answer: only the rows
        changed since (partial: true; web/dash.js micsOf merges them). Sent as JSON text, gzip-compressed when large
        (not through FastAPI's encoder: 10,000 rows, 3.5 MB, took longer than making them)."""
        from .micview import family, mic_rows_since
        prj = _view(_prj())
        j = prj.job(job)
        imp = prj.ancestor(j, "Import")
        total = prj.movie_count(imp) if imp is not None else None
        fm = family(prj, j)
        fam = {k: (dict(name=v.name, status=v.status) if v is not None else None) for k, v in fm.items()}
        fj = fm["pick"]
        if fj is not None and fam.get("pick"):          # the page sees a threshold change (and when it is applied)
            fam["pick"].update(threshold_rev=int(fj.params.get("threshold_rev") or 0),
                               threshold_applied=int((fj.params.get("threshold_applied") or {}).get("rev", 0)))
            if fj.type == "DeepPick" and fj.status == "running":
                from .webapp_jobs import live_pick_progress
                fam["pick"]["prog"] = live_pick_progress(fj, prj.summary_of(fj))
        d = mic_rows_since(prj, j, since or None)
        # the folder the rows are read from (data/NNN/Stats of the chain's MotionCtf): a page with no rows for a job
        # whose summary counts micrographs says which files are missing
        from .micview import _stats_dir
        stats = pathmap.rel(_stats_dir(prj, fm["mc"]), prj.root) if fm.get("mc") is not None and not d["n"] else None
        return _json_response(dict(job=j.name, status=j.status, total=total, rows=d["rows"], family=fam, rev=d["rev"],
                                   n=d["n"], partial=d["partial"], ice=d["ice"], stats_dir=stats), accept_encoding)

    @app.get("/api/project/mic.png")
    def project_mic_png(job: str, stem: str, size: int = 1024, picks: int = 1):
        """One micrograph, low-passed (a Pick / Extract job: with its picks)."""
        from .micview import mic_png
        prj = _prj()
        try:
            data = mic_png(prj.root, prj.job(job).id, os.path.basename(stem), max(256, min(int(size), 2048)), bool(picks))
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=600"})

    @app.get("/api/project/micstate")
    def project_micstate(job: str, stem: str):
        """Why a micrograph's picture does not load (micview.mic_state: purged, missing; can it be made again)."""
        from .micview import mic_state
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return mic_state(prj.root, prj.job(job).id, os.path.basename(stem))

    @app.get("/api/project/micdetail")
    def project_micdetail(job: str, stem: str):
        """One micrograph's 1D CTF fit, global / local motion and patch defocus, as data for the page's plots
        (micview.detail: the preview worker's JSON, or made now; micpreview.get: the local cache on a slow disk)."""
        from . import micpreview
        prj = _prj()
        try:
            data = micpreview.get(prj, job, os.path.basename(stem), ".json")
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="application/json")

    def project_micraw(request, job: str, stem: str, denoised: int = 0, size: int = 1024, src: str = ""):
        """One micrograph binned to <= 1024 px, unfiltered (the page low-passes it with its slider); size 2048 / 4096:
        finer, for a page zoomed in (web/mictools.js). denoised=1: as the newest Denoise job of these micrographs made
        it (denoise.py; 404 when it has not), on the same pixels - or, without any Denoise job's picture, the CPU
        fallback's (cpudenoise.py; header X-Celeris-Denoised: cpu); src: the Denoise job the switch's state named for
        it (the full model's picture as soon as it has made it). The raw picture through micpreview.picture (the
        local cache on a slow project disk), with an ETag (304 when the page has it)."""
        from . import micpreview
        prj = _prj()
        try:
            if denoised:
                from .denoise import denoised_preview
                from .micview import family
                asked = prj.job(job)
                fam = family(prj, asked)
                dj = fam["denoise"]
                own = asked.type == "Denoise"           # (a Denoise job's own page: its pictures only)
                data = None
                if src and not own and dj is not None and fam["mc"] is not None and src != dj.name:   # (one of these
                    from .denoise_api import jobs_of                                          # micrographs' jobs)
                    named = [x for x in jobs_of(prj, fam["mc"]) if x.name == os.path.basename(src)]
                    if named:
                        data = denoised_preview(prj, named[0], os.path.basename(stem))
                        dj = named[0] if data is not None else dj
                if data is None:
                    data = denoised_preview(prj, dj, os.path.basename(stem)) if dj is not None else None
                if data is None and not own and dj is not None and fam["mc"] is not None:    # the full model has not
                                                                                             # reached it
                    from .denoise import is_quick                               # yet: the quick pass's picture
                    from .denoise_api import jobs_of
                    for q in reversed([x for x in jobs_of(prj, fam["mc"]) if is_quick(x) and x.id != dj.id]):
                        data = denoised_preview(prj, q, os.path.basename(stem))
                        if data is not None:
                            dj = q
                            break
                if data is None and not own and fam["mc"] is not None:     # another of these micrographs' jobs
                    from .denoise_api import job_picture                     # made it (denoise_api.job_picture: the
                    other = job_picture(prj, fam["mc"], os.path.basename(stem))     # rule the state uses)
                    if other is not None:
                        data, dj = denoised_preview(prj, other, os.path.basename(stem)), other
                if data is None and not own and fam["mc"] is not None:     # no Denoise job's picture: the CPU
                    from .cpudenoise import picture                          # fallback's (cpudenoise.py), if made
                    data = picture(prj, fam["mc"], os.path.basename(stem))
                    if data is not None:
                        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=60",
                                                                               "X-Celeris-Denoised": "cpu"})
                if data is None:
                    raise HTTPException(404, "not denoised")
                # (positive evidence of a denoised picture: a dashboard older than the Denoise job sent the raw one)
                return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=60",
                                                                       "X-Celeris-Denoised": dj.name})
            # (the ETag = a digest of the bytes read for this answer: micpreview.etag - from the local copy on a slow
            # disk, so a revalidation costs a local read and no network transfer)
            data = micpreview.picture(prj, job, os.path.basename(stem), size)
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        tag = micpreview.etag(data)
        h = {"Cache-Control": "private, no-cache", "ETag": tag}     # (asked again each time: a 304; a remade one comes new)
        if tag in request.headers.get("if-none-match", ""):
            return Response(status_code=304, headers=h)
        return Response(data, media_type="image/png", headers=h)
    project_micraw.__annotations__ = {"request": _WebRequest, "job": str, "stem": str, "denoised": int, "size": int,
                                      "src": str}
    app.get("/api/project/micraw.png")(project_micraw)       # (postponed annotations: see login)

    from fastapi import Query as _Query

    @app.get("/api/project/micprefetch")
    def project_micprefetch(job: str, stem: list[str] = _Query([]), size: int = 1024, panel: int = 0):
        """The micrographs (stem=..., several) a page's user goes to next, first first: their pictures (panel=1: and
        spectra, CTF / motion data) made / copied into the local cache on the dashboard's workers ahead of the page's
        requests (micpreview.prefetch)."""
        from . import micpreview
        prj = _prj()
        kinds = [micpreview.raw_kind(size)] + ([".json", ".ps.png"] if panel else [])
        try:
            return micpreview.prefetch(prj, job, [os.path.basename(s) for s in stem], kinds)
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))

    @app.get("/api/project/micimage.png")
    def project_micimage(job: str, stem: str, size: int = 0, lowpass: float = 20.0, bar_a: float = 0.0, name: str = "",
                         contrast: float = 1.0, levels: str = "auto", flat: int = 1, invert: int = 0, black: float = 0.0,
                         white: float = 1.0):
        """One micrograph from its full-size file as a download (the micrograph tools' Whole micrograph): size px on
        the long side (0: full size), low-passed and with the grey levels as the page shows them (web/micdisplay.js's
        choice: levels, flat, invert, black, white; the page's contrast), a scale bar (bar_a < 0: none)."""
        from .micview import image_png
        prj = _prj()
        try:
            data = image_png(prj.root, prj.job(job).id, os.path.basename(stem), max(0, min(int(size), 16384)),
                             max(0.0, float(lowpass)), float(bar_a),
                             display=dict(contrast=max(0.1, min(float(contrast), 10.0)), invert=bool(invert),
                                          levels="range" if levels == "range" else "auto", flat=bool(flat),
                                          black=max(-2.0, min(float(black), 3.0)), white=max(-2.0, min(float(white), 3.0))))
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        fn = re.sub(r"[^A-Za-z0-9._-]+", "_", name or f"{job}_{os.path.basename(stem)}").strip("_") or "micrograph"
        return Response(data, media_type="image/png",
                        headers={"Content-Disposition": f'attachment; filename="{fn[:180]}.png"'})

    @app.get("/api/project/filmap.png")
    def project_filmap(job: str, stem: str, kind: str = "prob"):
        """A FilamentNet job's probability map ('prob') or direction picture ('dir') of one micrograph: saved by the
        job, else computed once (CPU) and kept in its data folder (filamentnet.map_png)."""
        from .filamentnet import map_png
        prj = _prj()
        try:
            data = map_png(prj, prj.job(job), os.path.basename(stem), "dir" if kind == "dir" else "prob")
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=600"})

    @app.get("/api/project/regions.png")
    def project_regions(job: str, stem: str):
        """A picking job's region map of one micrograph as a picture to lay over it: stored, else made once on the CPU."""
        from .regionview import overlay_png
        prj = _prj()
        try:
            data = overlay_png(prj, prj.job(job), os.path.basename(stem))
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=600"})

    @app.get("/api/project/regionice")
    def project_regionice(job: str, stem: str):
        """P(ice) of each candidate of this micrograph, for a job whose table has no such column; the map's area shares."""
        from .micview import family
        from .regionview import compact_of, ice_values
        prj = _prj()
        j = prj.job(job)
        pj = family(prj, j)["pick"] if j.type != "TemplateMatch" else j
        if pj is None:
            raise HTTPException(404, "no picks")
        c = compact_of(prj, pj, os.path.basename(stem))
        p = prj.picks(pj, int(prj.movie_by_stem(os.path.basename(stem))["id"]))
        v = ice_values(c, p["xy_a"], 0.5 * float(pj.params.get("diameter_a") or 0))
        from .regions import MIN_ICE
        limit = float(pj.params.get("region_min", MIN_ICE)) if pj.params.get("region_filter", False) else 0.0
        return dict(limit=limit, region=[round(float(x), 3) for x in v], job=pj.name, area={str(k): round(float(a), 3) for k, a in zip(c["classes"], c["area"])})

    @app.get("/api/project/micpicks")
    def project_micpicks(job: str, stem: str):
        """The picks of one micrograph (the chain's Pick job), drawn by the page."""
        from .micview import picks_of
        prj = _view(_prj())
        return picks_of(prj, prj.job(job), os.path.basename(stem))

    @app.get("/api/project/extracted")
    def project_extracted(job: str, stem: str, dropped: int = 0):
        """One micrograph of an Extract job (extractview.extracted): its particles' box centres and, re-centred, their
        picks (A), the raw box (micrograph px), the preview's binning; dropped=1: also the picks not extracted and
        why (duplicate / edge / not selected). One micrograph's catalog rows and table shard, never the whole job."""
        from .extractview import extracted
        prj = _view(_prj())
        with _bad_request(ValueError, KeyError):
            return JSONResponse(extracted(prj, prj.job(job), os.path.basename(stem), bool(dropped)))

    @app.get("/api/project/extracted/crop.png")
    def project_extracted_crop(job: str, stem: str, uid: str, lowpass: float = 0.0):
        """One extracted particle (by uid, on its micrograph) as the stack holds it, as a PNG."""
        from .extractview import particle_png
        prj = _view(_prj())
        try:
            data = particle_png(prj, prj.job(job), os.path.basename(stem), uid, max(0.0, float(lowpass)))
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=600"})

    @app.get("/api/project/jobview")
    def project_jobview(job: str):
        """An Import / Pick / Extract job's own numbers for its page (jobview.py): the movies, the picks, the particles."""
        from . import jobview
        prj = _view(_prj())
        j = prj.job(job)
        fn = dict(Import=jobview.import_info, Pick=jobview.pick_stats, DeepPick=jobview.pick_stats,
                  ReviewPicks=jobview.pick_stats, TemplateMatch=jobview.pick_stats, FilamentNet=jobview.pick_stats,
                  FilamentPick=jobview.pick_stats, Extract=jobview.extract_stats).get(j.type)
        if fn is None:
            raise HTTPException(400, f"no job view for {j.type}")
        return fn(prj, j)

    @app.post("/api/project/rethreshold")
    def project_rethreshold(body: dict):
        """{job, threshold, min_ice, new}: older callers of the Pick page's Apply. The threshold changes on the job
        itself (pickthreshold.set_threshold, choice "here": a running / Live Pick too - it applies the change before
        its next micrograph); new=true: a new picking job on the same candidates (a finished job)."""
        from . import pickthreshold as pt
        prj = _prj()
        mi = body.get("min_ice")
        th = body.get("threshold")
        with _bad_request(ValueError, KeyError):
            j = prj.job(body["job"])
            d = pt.set_threshold(prj, j, None if th is None else float(th), None if mi is None else float(mi),
                                 choice="new" if body.get("new") else "here")
        return dict(d, job=d["job"])

    @app.get("/api/project/pickthreshold")
    def project_pickthreshold_state(job: str):
        """A picking job's threshold now, whether a change is still being applied by the running job, the jobs that
        used its picks, the one before (Undo) - pickthreshold.state."""
        from .pickthreshold import state
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return state(prj, prj.job(job))

    @app.post("/api/project/beamtiltgroups")
    def project_beamtiltgroups(body: dict):
        """{job, method (auto / epu_name / beam_shift / relion / none), n_groups, optics_star}: an Import job's beam-tilt
        groups made (again) after it ran (beamtilt.regroup)."""
        from . import beamtilt
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return beamtilt.regroup(prj, body["job"], body.get("method") or "auto", int(body.get("n_groups") or 0),
                                    body.get("optics_star") or "", log=lambda *a: None)

    @app.post("/api/project/pickthreshold")
    def project_pickthreshold(body: dict):
        """{job, threshold (null: automatic), min_ice (null: as it is, 0: none), rules (null / absent: as they are; a
        list of {col, min, max}: ranges on the candidates' other values), choice ("here" / "new", after a refusal),
        undo, threshold_by / fdr (a TemplateMatch job: "z" or "fdr" and the false-discovery rate of its snr cut against
        its decoys; absent: as they are)}: the threshold of a Pick / DeepPick / FilamentNet / TemplateMatch / TomoPick job changed on that job
        (pickthreshold.set_threshold: re-flagged now, or by the running job before its next micrograph); a finished
        job another started job used answers needs_choice until a choice is given."""
        from . import pickthreshold as pt
        prj = _prj()
        mi = body.get("min_ice")
        with _bad_request(ValueError, KeyError):
            j = prj.job(body["job"])
            if body.get("undo"):
                return pt.undo(prj, j, choice=body.get("choice"))
            th = body.get("threshold")
            fd = body.get("fdr")
            return pt.set_threshold(prj, j, None if th is None else float(th), None if mi is None else float(mi),
                                    choice=body.get("choice"), rules=body.get("rules"),
                                    fdr=None if fd is None else float(fd), threshold_by=body.get("threshold_by"))

    @app.get("/api/project/membranes")
    def project_membranes(job: str, stem: str):
        """One micrograph's traced membranes for the page (membranepick.payload): every stored curve with its points,
        outward normals and score, the side-lobe pairs, the values the micrograph is picked with. A ManualPick / other
        job: the newest Pick job with membranes of these micrographs (read only)."""
        from . import membranepick as mpk
        prj = _view(_prj())
        with _bad_request(ValueError, KeyError):
            j = prj.job(job)
            if j.type not in ("Pick", "ManualPick", "ReviewPicks", "MergePicks", "DeepPick", "TemplateMatch", "ImportPicks", "Extract"):
                from .micview import family
                j = family(prj, j)["pick"] or j
            return JSONResponse(mpk.payload(prj, j, os.path.basename(stem)))

    @app.get("/api/project/membranestate")
    def project_membranestate(job: str):
        """A Pick job's membrane values, rev / applied, the apply process (membranepick.state)."""
        from . import membranepick as mpk
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return mpk.state(prj, prj.job(job))

    @app.post("/api/project/membranes")
    def project_membranes_set(body: dict):
        """{job, values {membrane_threshold, membrane_min_length_a, membrane_offset_a, membrane_step_a, membrane_min_a,
        membrane_max_a, membrane_undecided, membrane}, stem (only that micrograph), clear_stem, undo, choice}: a Pick
        job's membrane values changed on that job (membranepick.set_values: its picks made again from the stored
        curves by a process of its own, or by the running job before its next micrograph); a finished job an Extract
        used answers needs_choice until choice "here"."""
        from . import membranepick as mpk
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            j = prj.job(body["job"])
            return mpk.set_values(prj, j, body.get("values") or {}, stem=body.get("stem") or None,
                                  choice=body.get("choice"), undo=bool(body.get("undo")),
                                  clear_stem=bool(body.get("clear_stem")))

    crops_cache = collections.OrderedDict()

    @app.get("/api/project/pickcrops")
    def project_pickcrops(job: str, threshold: float | None = None, n: int = 16):
        """Candidates of a Pick job nearest a threshold, cut out of a few micrographs."""
        from .jobview import pick_crops
        prj = _view(_prj())
        j = prj.job(job)
        key = (prj.root, j.id, j.status, threshold, int(n), float(prj.rows.loc[prj.rows["id"] == j.id, "updated"].iloc[0]))
        hit = crops_cache.get(key)                   # cut from a few micrographs: 1.6 - 4.6 s on a Windows drive
        if hit is None:
            hit = pick_crops(prj, j, threshold, max(4, min(int(n), 40)))
            if j.status == "finished":
                crops_cache[key] = hit
                while len(crops_cache) > 16:
                    crops_cache.popitem(last=False)
        return hit

    @app.get("/api/project/ptcls")
    def project_ptcls(job: str, n: int = 60, seed: int = 0, lowpass: float = 0.0):
        """A random handful of an Extract job's particles as small images."""
        from .jobview import particle_gallery
        prj = _prj()
        return particle_gallery(prj, prj.job(job), max(1, min(int(n), 200)), int(seed), float(lowpass))

    @app.get("/api/project/viewps.png")
    def project_viewps_png(job: str, stem: str, x0: float = -1, y0: float = -1, x1: float = -1, y1: float = -1,
                           size: int = 256, edge: float = 0.0):
        """The power spectrum of the part of a micrograph in view (the micrograph tools' FFT inset): x0..x1, y0..y1 in
        Å from the micrograph's corner (any < 0: the whole micrograph), from the full-size file (micview.view_spectrum).
        edge: the resolution (Å) at the picture's edge (0: Nyquist). Headers X-Celeris-Edge / -Nyquist (Å) and
        X-Celeris-Tile give the inset's resolution read-out its scale."""
        from .micview import view_spectrum
        prj = _prj()
        box = None if min(x0, y0, x1, y1) < 0 else (x0, y0, x1, y1)
        try:
            data, info = view_spectrum(prj.root, prj.job(job).id, os.path.basename(stem), box, int(size),
                                       max(0.0, min(float(edge), 100.0)))
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={
            "Cache-Control": "max-age=600", "X-Celeris-Nyquist": f"{info['nyquist_a']:.4f}", "X-Celeris-Edge": f"{info['edge_a']:.4f}", "X-Celeris-Tile": str(info["tile"]),
            "X-Celeris-Region": ",".join(map(str, info["region_px"])),
            "Access-Control-Expose-Headers": "X-Celeris-Nyquist, X-Celeris-Edge, X-Celeris-Tile, X-Celeris-Region"})

    @app.get("/api/project/ps.png")
    def project_ps_png(job: str, stem: str, full: int = 0):
        """A micrograph's power spectrum beside its fitted CTF; full=1: the whole spectrum to Nyquist, nothing masked
        (support / ice reflections marked). micpreview.get: the local cache on a slow disk."""
        from . import micpreview
        prj = _prj()
        try:
            data = micpreview.get(prj, job, os.path.basename(stem), ".psfull.png" if int(full) else ".ps.png")
        except (OSError, KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})

    @app.get("/api/project/live3d")
    def project_live3d(job: str, if_none_match: str = Header(""), accept_encoding: str = Header("")):
        """A running 3D job's current maps (live.py): stage, iteration, resolution and particles per model, history
        and the map files. With an ETag (the file's times, inode and size, as /api/project/live): the job's page asks
        every 3 s and the file changes once an iteration, so the browser's revalidation gets a 304 instead of the
        whole history again."""
        from .live import live_dir
        j = _job(_prj(), job)
        d_ = next((x for x in (live_dir(j), j.path) if os.path.isfile(os.path.join(x, "live3d.json"))), None)
        if j.status != "running" or d_ is None:      # (j.path: written there by a job process of an older version)
            return {}
        try:
            with open(os.path.join(d_, "live3d.json"), encoding="utf-8") as fh:
                stt = os.fstat(fh.fileno())           # (of the file read: one replaced after a stat is another file)
                d = json.load(fh)
        except (OSError, ValueError):
            return {}
        d["maps"] = [_prj().rel(os.path.join(d_, f"live3d_m{k + 1}.mrc")) for k in range(int(d.get("models", 1)))]
        body = json.dumps(d).encode()
        tag = f'"{stt.st_mtime_ns:x}-{stt.st_ctime_ns:x}-{stt.st_ino:x}-{stt.st_size:x}"'
        hdr = {"Cache-Control": "no-cache", "ETag": tag, "Vary": "Accept-Encoding"}
        from .webfiles import answer_tag, etag_matches
        sent = answer_tag(tag, len(body), accept_encoding)       # (the tag of the encoding it goes out in: JsonGzip)
        if etag_matches(if_none_match, sent):
            return Response(status_code=304, headers=dict(hdr, ETag=sent))
        return Response(body, media_type="application/json", headers=hdr)

    @app.get("/api/project/structor/view")
    def project_structor_view(job: str, if_none_match: str = Header("")):
        """What a Structor job has found so far or at its end (structor_view.py): view.json - stages with their times,
        the map's frame, facts per stage, the revisions of the preview volumes, the peaks, links and chains - and
        `dir`, the project-relative folder of the binary files the page fetches through /api/project/file when their
        revision changed. One small file read; an ETag (its mtime and size) answers a poll that changed nothing with 304."""
        from . import structor_view as sv
        prj = _prj()
        j = _job(prj, job)
        d_ = os.path.join(j.path, sv.VIEW_DIR)
        p = os.path.join(d_, sv.VIEW_FILE)
        try:
            stt = os.stat(p)
        except OSError:
            return {}
        tag = f'"{stt.st_mtime_ns:x}-{stt.st_size:x}-{j.status[:2]}"'
        hdr = {"Cache-Control": "no-cache", "ETag": tag}
        if if_none_match and tag in [x.strip() for x in if_none_match.split(",")]:
            return Response(status_code=304, headers=hdr)
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            return {}
        if j.status != "running" and d.get("running"):      # (the job ended without closing its view: killed)
            d["running"], d["failed"] = False, j.status != "finished"
            for s in d.get("stages", []):
                if s["state"] == "running":
                    s["state"] = "failed"
                elif s["state"] == "waiting":
                    s["state"] = "not run"
        d["dir"] = prj.rel(d_)
        d["status"] = j.status
        return Response(json.dumps(d), media_type="application/json", headers=hdr)

    @app.get("/api/project/live")
    def project_live(job: str, if_none_match: str = Header(""), accept_encoding: str = Header("")):
        """A running job's live snapshot (live.json: a Class2D job's classes as they form), or {} when it has none.
        With an ETag (the file's mtime and size): the page polls it every 3 s and it changes once an iteration, so the
        browser's revalidation gets a 304 instead of the ~300 kB of class images again. The answer goes out compressed
        (webfiles.JsonGzip, its tag + "-gz"): that tag matches too."""
        j = _job(_prj(), job)
        p = os.path.join(j.path, "live.json")
        if j.status != "running":
            return {}
        try:
            fh = open(p, encoding="utf-8")
        except OSError:
            return {}
        with fh:
            stt = os.fstat(fh.fileno())               # (of the file read: one replaced after a stat is another file)
            # (the inode and change time too: a snapshot replaced by one as long, its time kept, is another answer)
            tag = f'"{stt.st_mtime_ns:x}-{stt.st_ctime_ns:x}-{stt.st_ino:x}-{stt.st_size:x}"'
            hdr = {"Cache-Control": "no-cache", "ETag": tag, "Vary": "Accept-Encoding"}
            from .webfiles import answer_tag, etag_matches
            sent = answer_tag(tag, stt.st_size, accept_encoding)
            if etag_matches(if_none_match, sent):
                return Response(status_code=304, headers=dict(hdr, ETag=sent))
            return Response(fh.read(), media_type="application/json", headers=hdr)

    graph_kept = {}                                  # root -> (what it was built from, body, ETag)

    @app.get("/api/project/jobgraph")
    def project_jobgraph(if_none_match: str = Header(""), accept_encoding: str = Header("")):
        """The project's jobs as a node graph (jobgraph.py): nodes with typed input / output sockets and their
        important settings, wires from the stored inputs, the running Live session's jobs marked. Read only, from the
        catalog snapshot. The page asks at every refresh of the Live page: the answer is built and encoded once while
        the catalog snapshot, the drafts and the session's stages are the same, and an unchanged one is a 304 (ETag).
        3,027 jobs: 2.65 MB and 250 - 480 ms at every poll before (the dict went through FastAPI's encoder), then
        a 304 in a few ms."""
        import hashlib
        from . import jobgraph, livequota
        from .webfiles import answer_tag, etag_matches
        prj = _prj()
        from . import livebranch
        stages, branches = livebranch.graph_info(prj)
        rows = _rows(prj)
        live, drafts = sorted(int(i) for i in livequota.stage_job_ids(prj)), jobgraph.drafts(prj)
        try:
            key = (rows.attrs.get("snapshot"), json.dumps([live, drafts, stages, branches], sort_keys=True))
        except (TypeError, ValueError):              # (not JSON: built at every call, as before)
            key = (None, "")
        hit = graph_kept.get(prj.root)
        if hit is None or key[0] is None or hit[0] != key:
            g = jobgraph.build(rows, live, drafts=drafts, stages=stages, branches=branches)
            try:
                body = json.dumps(g, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError):          # (a value the plain encoder refuses: FastAPI's, as before)
                return g
            hit = graph_kept[prj.root] = (key, body, '"' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"')
        hdr = {"Cache-Control": "no-cache", "ETag": hit[2], "Vary": "Accept-Encoding"}
        sent = answer_tag(hit[2], len(hit[1]), accept_encoding)      # (webfiles.JsonGzip compresses it: its tag)
        if etag_matches(if_none_match, sent):
            return Response(status_code=304, headers=dict(hdr, ETag=sent))
        return Response(hit[1], media_type="application/json", headers=hdr)

    @app.get("/api/project/jobgraph/targets")
    def project_jobgraph_targets(source: int):
        """Where a wire dragged from job `source` can go (jobgraph.targets): every input that takes what it gives, with
        the refusal's words when it cannot and what a drop does; the job types a new draft dropped on empty space
        can be."""
        from . import jobgraph, livequota
        prj = _prj()
        try:
            return jobgraph.targets(prj, source, livequota.stage_job_ids(prj), rows=_rows(prj))
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e)) from e

    # ------------------------------------------------------------------ the job form's inputs (jobinputs.py)
    @app.get("/api/project/candidates")
    def project_candidates(type: str, input: str, exclude: str = ""):
        """The jobs an input of a job type can take, newest first, as cards: particles (count, box, pixel size, poses
        and from which job, resolution) or maps (resolution, box, pixel size, symmetry, particles, classes)."""
        from .jobinputs import candidates
        prj = _prj()
        ex = tuple(int(x) for x in exclude.split(",") if x.strip().isdigit())
        with _bad_request(ValueError, KeyError):
            return JSONResponse(candidates(prj, type, input, _summaries(prj.root, prj.jobs()), ex))

    @app.post("/api/project/prefill")
    def project_prefill(body: dict = Body(...)):
        """{type, inputs, from}: the New job form's inputs filled in with particles and their newest poses (the job
        the user came from when it holds poses), with one plain line per particles input."""
        from .jobinputs import prefill
        with _bad_request(ValueError, KeyError):
            return prefill(_prj(), body["type"], body.get("inputs") or {}, body.get("from"))

    @app.post("/api/project/context")
    def project_context(body: dict = Body(...)):
        """{type, inputs}: settings a new job of this type starts from because of its inputs (stain.defaults:
        negative-stain micrographs) - {settings, source} - or the project's sample (sample.form_defaults: the particle
        size; never symmetry) - why {field: "stain" | the sample's reason}, sample_source; the form fills them in where
        you have not changed a field. filament: the job the inputs' filament segments come from ("" if none), for the
        Helical section's switch. A MotionCtf on movies a DownloadEMPIAR job fetched: the pixel size, voltage, Cs and
        dose EMPIAR / EMDB state (empiar.form_defaults) - from_empiar lists them, why says where each comes from.
        map_resolution: a model job's map input's resolution (jobinputs.form_resolution: unknown -> resolution_a is
        required). from_sym / sym_source: the symmetry of the refinement the inputs come from, and that job's number
        (jobinputs.input_symmetry)."""
        from .jobinputs import filament_inputs, form_resolution
        from .jobworkflows import context
        with _bad_request(ValueError, KeyError):
            prj = _prj()
            return dict(context(prj, body["type"], body.get("inputs") or {}),
                        filament=filament_inputs(prj, body.get("inputs") or {}),
                        map_resolution=form_resolution(prj, body["type"], body.get("inputs") or {}))

    @app.post("/api/project/resolve")
    def project_resolve(body: dict = Body(...)):
        """{type, inputs, settings?, each?, label?}: what each particles input comes to (images, poses, particles
        counted), one line each; several jobs for one input: what their join comes to (__join: jobinputs.plan_join), or
        with each (one job per class) every job checked as if made alone and no join (__each: jobeach.resolve)."""
        from .jobinputs import _truthy, resolve_text
        with _bad_request(ValueError, KeyError):
            if _truthy(body.get("each", False)):
                from .jobeach import resolve
                return resolve(_prj(), body["type"], body.get("inputs") or {}, body.get("settings") or None,
                               str(body.get("label") or ""))
            return resolve_text(_prj(), body["type"], body.get("inputs") or {}, body.get("settings") or None)

    @app.get("/api/project/suggest")
    def project_suggest(job: str, limit: int = 6):
        """The usual next jobs after a job, from its result (resolution, warnings, what exists), each with its
        inputs and one plain line why (jobinputs.suggest_next)."""
        from .jobinputs import suggest_next
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return suggest_next(_view(prj), job, None, limit)

    @app.get("/api/project/jobcards")
    def project_jobcards(jobs: str):
        """Jobs as the cards of the job form's inputs (jobinputs.card): what each holds - particles and from which
        poses, resolution, box, pixel size, symmetry, classes. A job page shows its inputs and its own result with
        them, so the output card of one job looks like the input card of the next."""
        from .jobinputs import card, holds
        cp = _view(_prj())
        out = []
        for ref in [x for x in jobs.split(",") if x.strip()][:12]:
            try:
                j = cp.job(ref.strip())
                h = holds(cp, j)
                out.append(card(cp, j, cp.summary_of(j) or {}, "particles" if h & {"images", "poses"} else "map"))
            except (ValueError, KeyError):
                continue
        return JSONResponse(out)

    @app.get("/api/project/boxview")
    @webtasks.endpoint(what="averaging the extracted particles", scope=_scope)
    def project_boxview(job: str, fov_a: float = 0.0):
        """The finished Extract page's box card: the boxes (px), the average of its particles and a strip of them,
        the optics and defocus the CTF spread is drawn from, the image of a point through the CTF, re-centring and
        the jobs holding aligned shifts of its particles (jobview.box_view; drawn by web/extractbox.js BoxView)."""
        from .jobview import box_view
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            return box_view(prj, prj.job(job), fov_a=fov_a)

    _snap_mem = collections.OrderedDict()

    def _still_key(side, info):
        """A new crop or frame description invalidates both the picture and its reported extent."""
        import hashlib
        return hashlib.sha1(_frame_opts((side, info)).encode()).hexdigest()[:12]

    def _snapshot(ref: str, file: str | None = None, px: int = 150, frame: str = "particle"):
        """(PNG, info) of a job's map or class map (file: another of its volumes, absolute path), cached in the job's own
        data folder (data/NNN/snapshots/, the map file's name and time in the name; in memory when that folder cannot be
        written)."""
        from .gallery import map_snapshot
        from .jobinputs import map_file, parse_ref
        prj = _prj()
        jr, k = parse_ref(ref)
        j = prj.job(jr)
        f = file or map_file(j, k)
        if file is None:                               # a stopped job: the map of its last iteration (lastiter.py)
            from .lastiter import map_paths, usable
            rec = usable(j)
            mp = map_paths(rec) if rec is not None and rec.get("kind") == "3d" else []
            if mp and (not k or 0 < int(k) <= len(mp)):    # (a class it does not have: not this record's map)
                f = mp[int(k) - 1] if k else mp[0]
        if f is None:                                  # a mask job (MaskCreate): its mask's surface
            f = j.find((f"class{int(k):02d}_" if k else "") + "mask.mrc")
        if f is None:
            raise HTTPException(404, f"{j.name} has no map")
        st_ = os.stat(f)
        side, fr = _frame(prj, f, frame)
        fk = _still_key(side, fr)
        # the surface rule in the key (gallery.SURFACE_RULE): a snapshot drawn under an earlier default level is drawn again
        from .gallery import SURFACE_RULE
        base = f"{os.path.splitext(os.path.basename(f))[0]}_{k}{f'p{px}' if px != 150 else ''}"
        key = f"{base}_{fk}_{st_.st_mtime_ns}_{st_.st_size}_r{SURFACE_RULE}"
        from .access import cache_path                 # (a view-only server's: its own folder, access.cache_path)
        d = cache_path(os.path.join(j.data_path, "snapshots"))
        png, js = os.path.join(d, key + ".png"), os.path.join(d, key + ".json")
        if (prj.root, key) in _snap_mem:
            return _snap_mem[(prj.root, key)]
        try:
            with open(png, "rb") as fh, open(js, encoding="utf-8") as fj:
                out = (fh.read(), json.load(fj))
        except (OSError, ValueError):
            from .filesend import pinned
            with pinned(prj.root, f) as fp:          # (the file checked is the file read: filesend.check_open)
                data, info = map_snapshot(fp, px=px, frame_a=side)
            info["file"] = os.path.basename(f)
            info["frame"] = dict(fr, box_a=info["box_a"], shown_a=info["shown_a"])
            pre = f"class{int(k):02d}_" if k else ""
            info.update(mask=bool(j.find(pre + "mask.mrc")), job=j.name, cls=k, path=prj.rel(f))
            out = (data, info)
            try:
                os.makedirs(d, exist_ok=True)
                for old in os.listdir(d):                  # an older snapshot of the same map
                    if old.startswith(base + "_") and not old.startswith(key) and ".tmp" not in old:
                        os.remove(os.path.join(d, old))
                from .project import _atomic               # (temporary names of this process and thread: two cold
                _atomic(js, lambda t: _dump_json(t, info))   # requests shared ".tmp" and published a part; the json
                _atomic(png, lambda t: _put_bytes(t, data))   # first: a reader opening both finds the png last)
            except OSError:
                pass
        _snap_mem[(prj.root, key)] = out
        while len(_snap_mem) > 256:
            _snap_mem.popitem(last=False)
        return out

    def _picture(data, info):
        return Response(data, media_type="image/png", headers={
            "Cache-Control": "max-age=3600", "X-Celeris-Frame": info["frame"]["rule"],
            "X-Celeris-Box-A": str(info["box_a"]), "X-Celeris-Shown-A": str(info["shown_a"])})

    @app.get("/api/project/snapshot")
    def project_snapshot(ref: str, px: int = 150, frame: str = "particle"):
        """A picture of a job's map ("job" or "job:class"): its surface from the front and tilted (input cards; px up to 320: the job page's still picture)."""
        try:
            return _picture(*_snapshot(ref, px=min(max(px, 150), 320), frame=frame))
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(404, str(e))

    @app.get("/api/project/classpreview")
    def project_classpreview(job: int):
        """A picture of a Class2D job's or a 2D selection's largest classes (input cards), cached in memory by the
        selection and the classes file."""
        from .gallery import class_preview
        prj = _prj()
        try:
            j = prj.job(job)
            key = ("classpreview", prj.root, j.id, j.updated if hasattr(j, "updated") else 0)
            if key not in _snap_mem:
                _snap_mem[key] = class_preview(prj, j)
                while len(_snap_mem) > 256:
                    _snap_mem.popitem(last=False)
            data = _snap_mem[key][0]
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/project/templatejobs")
    def project_templatejobs():
        """The jobs a Pick job can take templates from (picktemplates.template_jobs): 2D class averages or a map."""
        from .picktemplates import template_jobs
        return JSONResponse(template_jobs(_prj()))

    _tmpl_mem = collections.OrderedDict()

    @app.get("/api/project/templates")
    def project_templates(job: int, classes: str = "", n: int = 40, diameter: float = 0):
        """The templates a Pick job would use from this job (picktemplates.preview): class averages with their
        particles, or a map's projections; kept in memory by the job's state and the settings."""
        from .picktemplates import preview
        prj = _prj()
        ks = tuple(int(x) for x in re.split(r"[\s,;]+", classes) if x.strip().isdigit())
        try:
            j = prj.job(job)
            key = (prj.root, j.id, j.status, getattr(j, "updated", 0), ks, int(n), round(float(diameter), 1))
            if key not in _tmpl_mem:
                _tmpl_mem[key] = preview(prj, j.id, ks, int(n), float(diameter))
                while len(_tmpl_mem) > 32:
                    _tmpl_mem.popitem(last=False)
            return JSONResponse(_tmpl_mem[key])
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(404, str(e))

    @app.get("/api/project/masks")
    def project_masks():
        """Every mask of the project for a mask setting's chooser (mapcatalog.masks)."""
        from .mapcatalog import masks
        return JSONResponse(masks(_prj()))

    @app.get("/api/project/masksnapshot")
    def project_masksnapshot(ref: str, path: str = "", px: int = 150, frame: str = "particle"):
        """A picture of a job's mask, as /api/project/snapshot of its map. path: one of the job's masks in the catalog
        (a class's, a Sharpen job's); empty: the file the job number stands for in a mask setting (jobs.load_mask)."""
        from .jobinputs import parse_ref
        from .mapcatalog import table
        prj = _prj()
        try:
            j = prj.job(parse_ref(ref)[0])
            if path:                                    # only a file the catalog lists as this job's mask
                if path not in set(table(prj, j.id, "mask")["path"]):
                    raise KeyError(f"{path} is not a mask of {j.name}")
                f = prj.abs(path)
            else:
                f = j.find("mask.mrc") or j.find("sharpen_mask.mrc")
                if f is None:
                    raise KeyError(f"{j.name} has no mask")
            return _picture(*_snapshot(ref, f, px=min(max(px, 150), 320), frame=frame))
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(404, str(e))

    @app.get("/api/project/mapinfo")
    def project_mapinfo(ref: str, px: int = 150, frame: str = "particle"):
        """The map behind a snapshot: file, box, pixel size, the level shown, whether a mask is there."""
        try:
            return _snapshot(ref, px=min(max(px, 150), 320), frame=frame)[1]
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(404, str(e))

    @app.get("/api/project/maps")
    def project_maps(type: str = "", input: str = ""):
        """The project's map catalog (mapcatalog.py): every volume file of every finished job, newest job first, with
        `ref` where choosing the file is choosing its job for this input (type / input), else null (the chooser then
        imports the file: /api/project/importmap)."""
        from .mapcatalog import records
        with _bad_request(ValueError, KeyError):
            return JSONResponse(records(_prj(), type or None, input or None))

    @app.get("/api/project/modelmarkers")
    @webtasks.endpoint(what="checking the model", scope=_scope)
    def project_modelmarkers(job: str):
        """Validation markers for a model page's 3D view (modelmarkers.py): cis / twisted peptides, Ramachandran outliers and
        allowed residues, rotamer outliers, as atom indices of the page's trace; the editor's autosaved model when newer."""
        from .modelmarkers import for_job
        with _bad_request(ValueError, KeyError, OSError):
            return JSONResponse(for_job(_prj(), job, own_process=True))

    @app.get("/api/project/ligands/batch")
    def project_ligands_batch(jobs: str = "", format: str = "json"):
        """One table over finished Ligand report jobs (ligandreport.batch, a pure read of their ligands.json): jobs =
        comma-separated references, empty = every finished Ligand report of the project; format json or csv."""
        from . import ligandreport as lr
        prj = _prj()
        with _bad_request(ValueError, KeyError, OSError):
            refs = [x for x in jobs.split(",") if x.strip()] if jobs else [
                int(r.id) for r in _rows(prj).itertuples() if r.type == "LigandReport" and r.status == "finished"]
            rows = lr.batch(prj, refs)
        if format == "csv":
            return Response(lr.batch_csv(rows), media_type="text/csv",
                            headers={"Content-Disposition": 'attachment; filename="ligands_batch.csv"'})
        return JSONResponse(lr._jsonable(dict(rows=rows, thresholds=lr.VERDICT)))

    @app.get("/api/project/ramaref")
    def project_ramaref(cls: str = "general"):
        """Shared six-class Top8000 reference, at native 2-degree cell centres
        (z[psi][phi] = log10 percentile), with the validation contour thresholds.
        `pro` remains an alias of `transpro` for older clients.
        """
        import numpy as np
        from . import restraints as rs
        key = {k: k for k in ("general", "ileval", "gly", "prepro", "transpro", "cispro")}.get(cls, "transpro" if cls == "pro" else None)
        if key is None:
            raise HTTPException(400, f"no Ramachandran class {cls!r}")
        v = rs.grids()[f"rama_{key}"][2]                       # (phi, psi) at 2 degrees from -180
        z = np.log10(np.maximum(v, 1e-7))
        ax = (-180 + 2 * np.arange(180) + 1).tolist()
        return JSONResponse(dict(cls=cls, phi=ax, psi=ax, z=np.round(z.T, 2).tolist(),
                                 favoured=float(np.log10(rs.RAMA_FAVOURED)), allowed=float(np.log10(rs.RAMA_ALLOWED[key]))),
                            headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/project/models")
    def project_models():
        """The project's atomic models for a model setting's chooser (modelcatalog.py): the models finished jobs hold,
        the files in models/, files earlier jobs' settings named; newest first, each with the setting's `value`."""
        from .modelcatalog import records
        with _bad_request(ValueError, KeyError):
            return JSONResponse(records(_prj()))

    from fastapi import Request as _Request

    async def project_upload(request, name: str = "", kind: str = "model"):
        """A file from the browser's computer into the project (the request body, streamed to disk; ?name= its file
        name). kind model: an atomic model (.pdb / .cif / .mmcif / .ent, gzipped too) into models/; kind map: a map,
        half map or mask (.mrc / .map / .ccp4, gzipped too) into uploads/maps/ - an Import a map job hard-links it
        (importmap.uploaded), so a large map is not stored twice. A name already there gets _2, ... Returns its project
        path. The body goes to a temporary file of a random name made new (O_EXCL: never a file or link already there);
        the final name is claimed when it is complete, by creating it
        (O_EXCL), so two uploads of one name at once get two files."""
        import re as _re
        import shutil as _sh
        from .importmap import UPLOADS
        kinds = {"model": ((".pdb", ".cif", ".mmcif", ".ent"), "models", 500e6,
                           "an atomic model is a .pdb, .cif, .mmcif or .ent file"),
                 "map": ((".mrc", ".map", ".ccp4"), os.path.join(UPLOADS, "maps"), 64e9,
                         "a map is a .mrc, .map or .ccp4 file")}
        if kind not in kinds:
            raise HTTPException(400, f"unknown upload kind {kind!r}")
        exts, folder, limit, what = kinds[kind]
        base = os.path.basename(str(name or "").strip())
        low = base.lower()
        if not low.endswith(exts + tuple(e + ".gz" for e in exts)):
            raise HTTPException(400, what)
        size = int(request.headers.get("content-length") or 0)
        if size > limit:
            raise HTTPException(400, f"larger than {limit / 1e9:g} GB")
        stem = _re.sub(r"[^A-Za-z0-9._-]", "_", base) or ("model.cif" if kind == "model" else "map.mrc")
        gz = stem.lower().endswith(".gz")
        root, ext = os.path.splitext(stem[:-3] if gz else stem)
        ext += ".gz" if gz else ""
        import tempfile as _tf

        # Nothing below touches the disk, the catalog or the uploads' lock on the event loop (a project on a network
        # file system, a catalog whose write lock a job holds: every request of every tab waited behind each write).
        # The steps run on threads, one after the other. The cleanup (drop) is chained to them: a request that fails
        # or is cancelled marks the upload dead; a step under way then runs the cleanup itself when it ends, on its
        # own thread, and only with no step under way does the request start one. So the cleanup always follows the
        # last step, however often the request is cancelled, a step that comes later does nothing, and no second
        # thread waits behind a step stalled on a slow disk (many cancelled uploads took every thread of the shared
        # pool that way). `mine` guards the flags only and is never held across I/O.
        st_ = dict(n=0, dead=False, running=False, dropped=False, task=None)
        key, mine = object(), threading.Lock()

        def step(fn, *a):
            with mine:
                if st_["dead"]:
                    raise asyncio.CancelledError()
                st_["running"] = True
            try:
                return fn(*a)
            finally:
                with mine:
                    st_["running"] = False
                    dead = st_["dead"]
                if dead:
                    drop()

        async def off(fn, *a):
            task = st_["task"] = asyncio.ensure_future(asyncio.to_thread(step, fn, *a))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())     # (read also when nobody waits any more)
            return await asyncio.shield(task)

        def begin():                                 # the project, its folder, the room, the temporary file
            prj = _prj()
            d = os.path.join(prj.root, folder)
            os.makedirs(d, exist_ok=True)
            if size:                                 # (room for this one beside what the uploads under way to the
                dev = os.stat(d).st_dev              # same disk have still to write: two at once both passed before)
                free = _sh.disk_usage(d).free        # (not under the uploads' lock: slow on a network file system)
                with _UPLOAD_LOCK:
                    coming = sum(o[1] - o[2]["n"] for o in _UPLOADS.values() if o[0] == dev)
                    if size > free - coming - 1e9:
                        raise HTTPException(400, f"not enough free disk in the project for {size / 1e9:.1f} GB")
                    _UPLOADS[key] = (dev, size, st_)
            if len(stem) > UPLOAD_NAME_MAX:          # (file systems take 255 bytes; the temporary name and _2 need room)
                raise HTTPException(400, f"the file name is too long ({len(stem)} characters; at most "
                                         f"{UPLOAD_NAME_MAX}): rename the file and upload it again")
            try:
                fd, st_["part"] = _tf.mkstemp(prefix=f".{root}.", suffix=".part", dir=d)
            except OSError as e:                     # the folder refuses the name or a new file: said, not a 500
                raise HTTPException(400, f"the project cannot store a file of this name: {e.strerror or e}")
            st_["f"] = os.fdopen(fd, "wb")
            return prj, d

        def write(bufs):
            for b in bufs:
                st_["f"].write(b)
                st_["n"] += len(b)

        def claim_name():
            out, k = os.path.join(d, stem), 2
            while True:                              # the name is ours once we made it (another upload: the next one)
                try:
                    claim = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                    break
                except FileExistsError:
                    out, k = os.path.join(d, f"{root}_{k}{ext}"), k + 1
            st_["out"] = out                         # (the empty file that holds the name: ours to remove)
            try:                                     # (the rights a plain write gives: mkstemp's are 0600)
                os.chmod(st_["part"], os.fstat(claim).st_mode & 0o777)
            except OSError:
                pass
            finally:
                os.close(claim)
            return out

        def unreserve():
            with _UPLOAD_LOCK:
                _UPLOADS.pop(key, None)

        def drop():                                  # whatever the steps made before the upload failed or was cancelled
            with mine:                               # (once: by the last step, or by the request when none ran)
                if st_["dropped"]:
                    return
                st_["dropped"] = True
            if st_.get("f") is not None:
                with contextlib.suppress(Exception):
                    st_["f"].close()
            for left in (st_.get("out"), st_.get("part")):
                if left and os.path.lexists(left):
                    with contextlib.suppress(OSError):
                        os.remove(left)
            unreserve()

        def place():                                 # (Windows: tried again for up to 3 s)
            part, out = st_["part"], st_["out"]
            try:
                pathmap.replace(part, out)
            except BaseException:
                for left in (out, part):                         # the empty file that held the name, the upload
                    with contextlib.suppress(OSError):
                        os.remove(left)
                raise
            finally:
                unreserve()
        n, handed = 0, False
        try:
            prj, d = await off(begin)
            bufs, held = [], 0
            async for chunk in request.stream():
                n += len(chunk)
                if n > limit:
                    raise HTTPException(400, f"larger than {limit / 1e9:g} GB")
                bufs.append(chunk)
                held += len(chunk)
                if held >= UPLOAD_WRITE_BYTES:       # (one thread hop per this much, not per 64 kB chunk)
                    await off(write, bufs)
                    bufs, held = [], 0
            if bufs:
                await off(write, bufs)
            await off(lambda: st_["f"].close())      # (the flush)
            if not n:
                raise HTTPException(400, "the file is empty")
            if size and n != size:
                raise HTTPException(400, f"the upload stopped after {n} of {size} bytes")
            out = await off(claim_name)
            # shielded: a request that is cancelled here neither removes a file already in place nor leaves the empty
            # one; both files are place()'s from here on
            handed, task = True, asyncio.ensure_future(asyncio.to_thread(place))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())     # (read also when nobody waits any more)
            await asyncio.shield(task)
        finally:
            if not handed:
                with mine:                           # (flags only: never held across I/O)
                    st_["dead"] = True
                    busy = st_["running"]
                if busy:                             # the step under way cleans up when it ends: waited for here
                    with contextlib.suppress(Exception):     # without a thread (a second cancel ends the wait, not
                        await asyncio.shield(st_["task"])     # the cleanup)
                else:                                # (started at once and never cancelled with the request)
                    gone = asyncio.ensure_future(asyncio.to_thread(drop))
                    gone.add_done_callback(lambda t: t.cancelled() or t.exception())
                    await asyncio.shield(gone)
        from . import audit, integrity
        ans = dict(path=prj.rel(out), bytes=n)

        def book():              # (catalog writes: they wait for the write lock, for up to catalogdb.BUSY_S)
            integrity.register(prj, [out], None, "input", f"upload ({kind})")
            audit.record(prj, "import.upload", None, kind=kind, name=base, path=prj.rel(out), bytes=n,
                         sha256=integrity.sha256_file(out))
        try:                     # the file is in the project: bookkeeping that fails is a warning, never an error the
            await asyncio.to_thread(book)                                        # user retries (a second copy)
        except Exception as e:                       # noqa: BLE001 - catalog refusal, audit lock, I/O
            ans["warning"] = (f"saved as {prj.rel(out)}, but its checksum / audit entry was not recorded: "
                              f"{type(e).__name__}: {e}")
            print(f"[upload] {ans['warning']}", flush=True)
        return ans
    project_upload.__annotations__ = {"request": _Request, "name": str, "kind": str}   # (postponed annotations: see login)
    app.post("/api/project/upload")(project_upload)

    @app.post("/api/project/importmap")
    def project_importmap(body: dict = Body(...)):
        """{path | emdb_id | pdb_id, half1?, half2?, mask?, apix?, sym?, link?, resolution_a?, label?}: an Import a map job
        of a map file (one of the project's, or the user's own on this machine), an EMDB entry, or a PDB entry (its model
        and the EMDB map it names: Exemplar's start, web/exemplaropen.js), queued (a light job: it runs at once). The same
        file imported before with the same settings: that job again. Returns its id and name."""
        from .importmap import ImportMapSettings
        from .jobspec import coerce
        from .scheduler import queue_job
        prj = _prj()
        st = {k: body[k] for k in ("path", "half1", "half2", "mask", "apix", "sym", "link", "resolution_a", "emdb_id", "pdb_id")
              if body.get(k) not in (None, "")}
        if not st.get("path") and not st.get("emdb_id") and not st.get("pdb_id"):
            raise HTTPException(400, "no map file given")
        for k in ("path", "half1", "half2", "mask"):         # absolute (a file of the project: given relative to it)
            if st.get(k):
                p = os.path.expanduser(str(st[k]).strip())
                st[k] = os.path.normpath(prj.abs(p))
        with _bad_request(ValueError):
            want = coerce(ImportMapSettings, st)
        if "sym" in want:
            want["sym"] = str(want["sym"]).upper()
        from dataclasses import fields as _fields
        dflt = {f.name: f.default for f in _fields(ImportMapSettings)}

        def _full(p):                                # every setting, the defaults filled in: an import with only a path
            out = {**dflt, **{k: p[k] for k in dflt if k in p}}    # is not the same as one with apix 1.1 and D7
            out["sym"] = str(out["sym"] or "C1").upper()
            return out
        full = _full(want)
        for r in prj.jobs("ImportMap").itertuples():      # the same file with the same settings again: its job
            if r.status in ("finished", "queued", "running") and _full(json.loads(r.params)) == full:
                return dict(id=int(r.id), name=r.name, reused=True)
        with _bad_request(ValueError, KeyError, TypeError):
            j = queue_job(prj, "ImportMap", {}, want, str(body.get("label") or ""))
        _kick()
        return dict(id=j.id, name=j.name, reused=False)

    @app.get("/api/project/classes")
    def project_classes(job: str, sort: str = "size", frame: str = "particle", if_none_match: str = Header(""),
                        accept_encoding: str = Header("")):
        """The classes of a Class2D / HeteroRefine / Class3D job (or of a Select job's source) for the gallery:
        image(s) per class (PNG data URIs), particles, resolution, a Class2D's predicted quality (classquality.py:
        kept with the job, an older job's computed on this first request); and which are chosen if it is a Select.
        the class facts of a Class2D kept with the job
        (classevidence.py: signal, neighbouring-pick share, straight-edge fit; none for an older job).
        sort: size (default), number, resolution, quality, signal, neighbours or edge."""
        from .gallery import class_gallery
        prj = _prj()
        with _bad_request(ValueError, KeyError), prj.reading():    # (reads only: each job row once, one connection)
            got = class_gallery(prj, job, sort=sort, frame=frame)
        # an ETag of the answer (its class pictures are ~0.4 MB of PNG for 50 classes): a revisit gets 304, no body
        import hashlib
        from fastapi.encoders import jsonable_encoder
        data = json.dumps(jsonable_encoder(got), separators=(",", ":"), allow_nan=False).encode()
        tag = '"c' + hashlib.sha1(data).hexdigest()[:20] + '"'
        hdr = {"Cache-Control": "no-cache", "ETag": tag, "Vary": "Accept-Encoding"}
        from .webfiles import answer_tag, etag_matches
        sent = answer_tag(tag, len(data), accept_encoding)                       # (JsonGzip sends it as tag-gz)
        if etag_matches(if_none_match, sent):
            return Response(status_code=304, headers=dict(hdr, ETag=sent))
        return Response(data, media_type="application/json", headers=hdr)

    _views_cache = collections.OrderedDict()

    def _job_data(prj, full, sub):
        """data/NNN/<sub> of the job whose folder holds this file (None for a file outside the job folders)."""
        m = re.match(r"jobs/(\d+)_", prj.rel(full).replace(os.sep, "/"))
        from .access import cache_path                 # (a view-only server's: its own folder, access.cache_path)
        return cache_path(os.path.join(prj.root, "data", f"{int(m.group(1)):03d}", sub)) if m else None

    @app.get("/api/project/mapviews")
    @webtasks.endpoint(what="drawing the map's projections", scope=_scope)
    def project_mapviews(path: str, frame: str = "particle"):
        """Projections and central sections of a map of the project (gallery.map_views), for the job page; kept in
        memory and in the map's job's data folder (data/NNN/snapshots/, by the map's time and size: 1.3 s for a
        Refine3D map on a Windows drive)."""
        from .gallery import map_views
        prj = _prj()
        full = _in_project(prj, path)
        st_ = os.stat(full)
        side, fr = _frame(prj, full, frame)
        fk = _still_key(side, fr)
        key = (full, st_.st_mtime_ns, st_.st_size, fk)
        if key not in _views_cache:
            d = _job_data(prj, full, "snapshots")
            base = os.path.splitext(os.path.basename(full))[0] + "_views_"
            fn = os.path.join(d, f"{base}{st_.st_mtime_ns}_{st_.st_size}_{fk}.json") if d else None
            try:
                with open(fn, encoding="utf-8") as fh:
                    got = json.load(fh)
            except (OSError, TypeError, ValueError):
                from .filesend import pinned
                with pinned(prj.root, full) as fp:   # (the file checked is the file read: filesend.check_open)
                    got = map_views(fp, frame_a=side)
                got["name"] = os.path.basename(full)
                got["frame"] = dict(fr, box_a=got["box_a"], shown_a=got["shown_a"])
                if fn:
                    try:
                        os.makedirs(d, exist_ok=True)
                        for old in os.listdir(d):    # an older version of the same map
                            if old.startswith(base) and old != os.path.basename(fn) and ".tmp" not in old:
                                os.remove(os.path.join(d, old))
                        from .project import _atomic
                        _atomic(fn, lambda t: _dump_json(t, got))
                    except (OSError, TypeError, ValueError):
                        pass
            _views_cache[key] = got
            while len(_views_cache) > 24:
                _views_cache.popitem(last=False)
        return _views_cache[key]

    vol_mem, vol_busy, vol_lock = collections.OrderedDict(), {}, threading.Lock()
    VOL_MEM_BYTES, VOL_DISK_KEEP = 400 << 20, 12

    def _volume_store(d, base, mh, path, data):
        """Write a payload into data/NNN/volumes/ (atomically), dropping the ones of an older version of the same map
        and the oldest beyond VOL_DISK_KEEP."""
        try:
            os.makedirs(d, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            pathmap.replace(tmp, path)
            old = [f for f in os.listdir(d) if f.endswith(".bin")]
            for f in old:
                if f.startswith(base + "_") and not f.startswith(f"{base}_{mh}_"):
                    os.remove(os.path.join(d, f))
            old = sorted((f for f in os.listdir(d) if f.endswith(".bin")), key=lambda f: os.path.getmtime(os.path.join(d, f)))
            for f in old[:max(0, len(old) - VOL_DISK_KEEP)]:
                os.remove(os.path.join(d, f))
        except OSError:                              # a folder that cannot be written: kept in memory only
            pass

    def _sig(prj, p):
        if p is None:
            return ""
        st_ = os.stat(p)
        return f"{prj.rel(p)}:{st_.st_mtime_ns}:{st_.st_size}"

    def _volume_keys(prj, fulls, opts: str, prefix: str = ""):
        """(memory key, disk path or None, data folder, file base, maps hash) of a payload of the maps fulls (the
        first one's job keeps it) made with options opts."""
        import hashlib
        from . import gallery
        mh = hashlib.sha1("|".join(_sig(prj, f) for f in fulls).encode()).hexdigest()[:10]
        oh = hashlib.sha1(f"{opts}|gz|{os.stat(gallery.__file__).st_mtime_ns}".encode()).hexdigest()[:10]
        d = _job_data(prj, fulls[0], "volumes")
        base = prefix + os.path.splitext(os.path.basename(fulls[0]))[0]
        return (prj.root, mh, oh), (os.path.join(d, f"{base}_{mh}_{oh}.bin") if d else None), d, base, mh

    def _single_opts(prj, size, cfull, dust, smooth, mfull, preview=False, fr=None, filt=None, dl=None):
        return (f"{size}|{_sig(prj, cfull)}|{int(dust)}|{smooth}|{_sig(prj, mfull)}{'|preview' if preview else ''}"
                + _frame_opts(fr) + (f"|filt:{filt[0]:g}:{filt[1]:g}" if filt else "")
                + (f"|dust_level:{dl:.6g}" if dl is not None else ""))

    def _frame_opts(fr) -> str:
        """The frame in a payload's cache key (viewframe.choose's side and header): a new rule is a new payload."""
        if fr is None:
            return ""
        side, info = fr
        return f"|frame:{side}:" + json.dumps(info, sort_keys=True)

    def _frame(prj, full, frame="particle", side=0.0):
        from .viewframe import choose
        return choose(prj, full, frame, side)

    def _volume_ready(prj, full, size, cfull, dust, smooth, mfull, fr=None, filt=None, dl=None) -> bool:
        """The payload is made already (in memory or on disk): no preview needed."""
        fr = fr or _frame(prj, full)
        key, path, *_ = _volume_keys(prj, [full], _single_opts(prj, size, cfull, dust, smooth, mfull, fr=fr, filt=filt, dl=dl))
        with vol_lock:
            if key in vol_mem:
                return True
        return bool(path and os.path.exists(path))

    def _volume(prj, full, size, cfull, dust, smooth, mfull, fr=None, filt=None, dl=None, preview=False) -> bytes:
        """gallery.volume_payload, gzip-compressed (a map with its dust hidden: 12.8 -> 1.1 MB for beta-gal at 256,
        0.02 s) and cached: it was made again for every view (3.2 s for a Refine3D map at 256 on a Windows drive). In
        memory (VOL_MEM_BYTES) and on disk in the map's own job's data folder (data/NNN/volumes/, named by the map and a
        hash of its path, time and size, the options, the colour / mask maps' and gallery.py's times); one request
        makes a payload, others asking for it meanwhile wait for that one. preview: the quick coarse payload
        (gallery.read_preview) the viewer shows while the full one comes. fr: viewframe.choose's (side Å, header).
        filt: (B, low-pass Å) for the view only (the Studio's sharpen / lowpass; gallery.display_filter). dl: the
        level the view draws, dust judged at it (gallery.volume_payload dust_level)."""
        from . import gallery
        fr = fr or _frame(prj, full)
        return _cached_payload(prj, [full], _single_opts(prj, size, cfull, dust, smooth, mfull, preview, fr, filt, dl), "",
                               lambda: _pinned_read(prj, [full, cfull, mfull, _color_mask(cfull)],
                                                    lambda fp, cp, mp, cm: gallery.volume_payload(
                                   fp, size, cp, dust, smooth, mp, preview=preview, frame_a=fr[0], frame_info=fr[1],
                                   filt=filt, dust_level=dl, name=os.path.basename(full), color_file=cfull,
                                   color_mask=cm, mask_name=os.path.basename(mfull) if mfull else None)))

    def _color_mask(cfull):
        """The local-resolution map's own solvent mask beside it (gallery.volume_payload reads it), else None."""
        if not cfull:
            return None
        m = re.sub(r"localres\.mrc$", "mask.mrc", cfull)
        return m if m != cfull and os.path.isfile(m) else None

    def _pinned_read(prj, fulls, build):
        """build(*paths): each map (None: none) opened once and checked on its descriptor (filesend.pinned), so the
        file read is the file checked."""
        import contextlib
        from .filesend import pinned
        with contextlib.ExitStack() as st:
            return build(*[None if f is None else st.enter_context(pinned(prj.root, f)) for f in fulls])

    def _cached_payload(prj, fulls, opts, prefix, build) -> bytes:
        """build() gzip-compressed, cached in memory and in the first map's job's data/NNN/volumes/ (_volume)."""
        import gzip
        key, path, d, base, mh = _volume_keys(prj, fulls, opts, prefix)
        with vol_lock:
            busy = vol_busy.setdefault(key, threading.Lock())
        try:
            with busy:
                with vol_lock:
                    if key in vol_mem:
                        vol_mem.move_to_end(key)
                        return vol_mem[key]
                data = None
                if path and os.path.exists(path):
                    try:
                        with open(path, "rb") as fh:
                            data = fh.read()
                    except OSError:
                        data = None
                if data is None:
                    data = gzip.compress(build(), compresslevel=1, mtime=0)
                    if path and not view_only:
                        from . import bgthreads          # (finished at exit: no temporary file left in the cache)
                        bgthreads.start(_volume_store, args=(d, base, mh, path, data), name="volume-cache")
                with vol_lock:
                    vol_mem[key] = data
                    total = sum(len(v) for v in vol_mem.values())
                    while total > VOL_MEM_BYTES and len(vol_mem) > 1:
                        total -= len(vol_mem.popitem(last=False)[1])
                return data
        finally:                                     # (also after a failed build and an answer from memory: else one
            with vol_lock:                           # lock per key stayed for the dashboard's life)
                if vol_busy.get(key) is busy and not busy.locked():
                    vol_busy.pop(key, None)

    def _json_response(obj, accept_encoding: str) -> Response:
        """obj (plain JSON values, no NaN) as JSON text; gzip (fast) when large and the client takes it."""
        data = json.dumps(obj, separators=(",", ":")).encode()
        from .webfiles import takes_gzip
        if len(data) > 32768 and takes_gzip(accept_encoding):
            import gzip
            return Response(gzip.compress(data, 1), media_type="application/json", headers={"Content-Encoding": "gzip"})
        return Response(data, media_type="application/json")

    def _gz_response(data: bytes, accept_encoding: str, if_none_match: str = "") -> Response:
        """A gzipped payload (a map's for the viewer), with an ETag of its bytes: a revisit (a reload, the job page
        opened again) gets 304 and no body instead of the payload again (~0.4 MB gzip for a 256 px map)."""
        import gzip
        import hashlib
        from .webfiles import etag_matches, takes_gzip
        gz = takes_gzip(accept_encoding)
        tag = '"v' + hashlib.sha1(data).hexdigest()[:20] + ('-gz"' if gz else '"')
        hdr = {"Cache-Control": "no-cache", "ETag": tag, "Vary": "Accept-Encoding"}
        if etag_matches(if_none_match, tag):
            return Response(status_code=304, headers=hdr)
        if gz:
            hdr["Content-Encoding"] = "gzip"
        else:
            data = gzip.decompress(data)
        return Response(data, media_type="application/octet-stream", headers=hdr)

    @app.get("/api/project/compare")
    def project_compare(paths: str, size: int = 160, dust: int = 1, smooth: int = -1, diff: int = 0, frames: int = 0,
                        frame: str = "particle", side: float = 0.0, accept_encoding: str = Header(""),
                        if_none_match: str = Header("")):
        """Maps for the viewer's comparison (gallery.compare_payload): paths = the maps' project paths, one per line
        (up to gallery.MAX_COMPARE; diff=1: two, A and B); frames=1: a motion's frames for volume.js loadFrames (up to
        gallery.MAX_FRAMES, size up to 384 within gallery.FRAME_VOXELS); cached like /api/project/volume. frame /
        side: as /api/project/volume (use the largest particle frame on the first map's grid)."""
        from . import gallery
        prj = _prj()
        fulls = [_in_project(prj, p) for p in paths.splitlines() if p.strip()]
        if len(fulls) < 2:
            raise HTTPException(400, "two maps or more")
        if frames and not diff:
            fulls = fulls[:gallery.MAX_FRAMES]
            size = gallery.frames_size(len(fulls), min(int(size), 384))
        else:
            fulls = fulls[:2 if diff else gallery.MAX_COMPARE]
            size = max(48, min(int(size), 256))
        sm = None if smooth < 0 else bool(smooth)
        fr = _frame(prj, fulls[0], frame, side)
        if frame == "particle" and not frames:
            for other in fulls[1:]:
                candidate = _frame(prj, other)
                if (candidate[0] or 0) > (fr[0] or 0):
                    fr = candidate
        with _bad_request(ValueError):
            data = _cached_payload(prj, fulls, f"cmp|{size}|{int(dust)}|{sm}|{int(diff)}{_frame_opts(fr)}",
                                   "diff_" if diff else "cmp_",
                                   lambda: _pinned_read(prj, fulls, lambda *ps: gallery.compare_payload(
                                       list(ps), size, bool(dust), sm, bool(diff), max_maps=len(fulls), frame_a=fr[0],
                                       frame_info=fr[1], names=[os.path.basename(f) for f in fulls])))
        return _gz_response(data, accept_encoding, if_none_match)

    from .view_api import router as view_router         # the standalone 3D view (GET /view, render.py)
    app.include_router(view_router(_prj))
    from .studio_api import router as studio_router     # the Studio: models and maps for figures (studio.py, web/studio.html)
    app.include_router(studio_router(_prj, view_only=bool(view_only), workdir=workdir))
    from .latent_api import router as latent_router     # the volume explorer (latent.py, web/latent.js)
    app.include_router(latent_router(_prj, _cached_payload, _gz_response, lambda: _kick()))

    @app.get("/api/project/mapfile")
    def project_mapfile(ref: str):
        """(Not /api/project/mapinfo: that path is the input cards' snapshot info, registered first, so this one never
        answered.) The map file a map input names ("job" or "job:class"), as VolumeTools reads it (jobinputs.map_paths: the map
        before masking first), its mask file, box and pixel size - for a form's preview (web/mapshift.js)."""
        import mrcfile
        from .jobinputs import map_paths, parse_ref
        prj = _prj()
        with _bad_request(ValueError, KeyError):
            jr, k = parse_ref(ref)
            j = prj.job(jr)
            m = map_paths(j, int(k or 0), prj)
        f0 = m["map"] or m["masked"]
        if f0 is None:
            raise HTTPException(404, f"{j.name} has no map")
        from .maputil import mrc_axes, zyx_shape
        from .filesend import pinned
        with pinned(prj.root, f0) as fp, mrcfile.open(fp, permissive=True, header_only=True) as f:   # (contained,
            #                                                                    checked on the descriptor it reads)
            box = list(zyx_shape((int(f.header.nz), int(f.header.ny), int(f.header.nx)), mrc_axes(f.header)))
            apix = float(f.voxel_size.x)
        return dict(job=j.name, cls=m["cls"], path=prj.rel(f0), mask=prj.rel(m["mask"]) if m["mask"] else None,
                    box=box, apix=apix)

    @app.get("/api/project/volume")
    def project_volume(path: str, size: int = 256, color: str = "", dust: int = 1, smooth: int = -1, mask: str = "",
                       preview: int = 0, crop: int = 1, frame: str = "particle", side: float = 0.0,
                       bfac: float = 0.0, lowpass: float = 0.0, dust_level: float | None = None,
                       accept_encoding: str = Header(""), if_none_match: str = Header("")):
        """A map of the project for the 3D viewer: binary (JSON header length, header, uint8 voxels[, uint8 colour
        volume][, uint8 mask]) - see gallery.volume_payload; cached (_volume), sent gzip-encoded. preview=1: the quick
        coarse payload of the same map, or 204 when it would not help (the full payload is made already, or the map is
        small enough to read whole at once). crop=0: the whole box, not the particle's cube (the shift preview).
        frame: particle (default: the mask or current 3D sphere with a margin, viewframe.py) / tight (around this
        map's density; side > 0: the side in Å this view kept from its first map) / box (the whole box); the header's frame says which was used.
        bfac / lowpass: the Studio's display-only sharpening (B, A^2) and low-pass (A) of the shown map (the file is not
        changed; the header's filter says it). dust_level: the level the view draws (map units), dust hidden as at
        that level (default: the clean level's; the header's dust_level says it)."""
        prj = _prj()
        from .studio import BFAC_MAX
        if not (-1000 <= bfac <= BFAC_MAX) or not (lowpass == 0 or 1 <= lowpass <= 100):
            raise HTTPException(400, f"bfac: -1000 .. {BFAC_MAX:g}; lowpass: 0 (none) or 1 .. 100 A")
        filt = (round(float(bfac), 1), round(float(lowpass), 2)) if (bfac or lowpass) else None
        if dust_level is not None and not math.isfinite(dust_level):
            raise HTTPException(400, "dust_level: a finite level")
        dl = float(f"{dust_level:.6g}") if dust_level is not None and dust else None
        full = _in_project(prj, path)
        cfull = None
        if color:
            cfull = _in_project(prj, color)
        if not crop:
            from . import gallery
            sz, sm = max(48, min(int(size), 256)), None if smooth < 0 else bool(smooth)
            mfull = _in_project(prj, mask) if mask else None
            data = _cached_payload(prj, [full], f"box|{sz}|{int(dust)}|{sm}|{_sig(prj, mfull)}"
                                   + (f"|dust_level:{dl:.6g}" if dl is not None else ""), "box_",
                                   lambda: _pinned_read(prj, [full, mfull], lambda fp, mp: gallery.volume_payload(
                                       fp, sz, None, bool(dust), sm, mp, crop=False, dust_level=dl,
                                       name=os.path.basename(full),
                                       mask_name=os.path.basename(mfull) if mfull else None)))
            return _gz_response(data, accept_encoding, if_none_match)
        a = (prj, full, max(48, min(int(size), 384)), cfull, bool(dust), None if smooth < 0 else bool(smooth),
             _in_project(prj, mask) if mask else None, _frame(prj, full, frame, side), filt, dl)
        if preview:
            from .gallery import PREVIEW_BOX
            try:
                import mrcfile
                from .filesend import pinned
                with pinned(prj.root, full) as fp, mrcfile.mmap(fp, "r", permissive=True) as f:
                    small = max(f.data.shape) <= PREVIEW_BOX * 1.5
            except (OSError, ValueError):
                small = True
            if small or _volume_ready(*a):
                return Response(status_code=204)
        return _gz_response(_volume(*a, preview=bool(preview)), accept_encoding, if_none_match)
    return values_cache
