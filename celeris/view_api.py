# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The standalone 3D view's server side (web/view.html + view.js; render.py drives it headless): GET /view (the page), POST
/api/project/view/resolve (a view spec -> the map files, their local-resolution / mask companions, the model's trace and
contour) and GET /api/project/view/trace (an atomic model as the viewer's trace: a job's model_trace.json with the report's
B per residue, or a model file of the project placed on a map's grid). Maps are then read by the dashboard's own
/api/project/volume and /api/project/compare (gallery.volume_payload / compare_payload, cached as for the job pages)."""
from __future__ import annotations

import json
import os
import re

from . import viewspec


def _in(prj, rel: str) -> str | None:
    """A project-relative path -> its absolute path if it is a file inside the project (no '..' out of it)."""
    if not rel:
        return None
    root = os.path.abspath(prj.root)
    full = os.path.normpath(os.path.join(root, str(rel)))
    return full if full.startswith(root + os.sep) and os.path.isfile(full) else None


def _job_of_path(prj, rel: str):
    m = re.match(r"jobs/(\d+)_", str(rel).replace(os.sep, "/"))
    if not m:
        return None
    try:
        return prj.job(int(m.group(1)))
    except (KeyError, ValueError):
        return None


def _class_prefix(prj, job, cls) -> tuple:
    from .project import class_table, has_classes
    if not has_classes(job):
        if cls:
            raise ValueError(f"{job.name} ({job.type}) has one map, not classes")
        return "", 0
    if not cls:
        cl = class_table(prj.summary_of(job.id) or {})
        cls = max(cl, key=lambda c: c.get("particles", 0))["cls"] if cl else 1
    return f"class{int(cls):02d}_", int(cls)


def _companion(job, path: str, suffix_re: str):
    """dash.js companion(): a file of the same job and class (classNN_) whose name ends so."""
    if job is None:
        return None

    def cls_of(name):
        m = re.search(r"class\d+", name)
        return m.group(0) if m else ""
    k = cls_of(os.path.basename(path))
    for sub in ("maps", ""):
        d = os.path.join(job.path, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if re.search(suffix_re, f) and cls_of(f) == k:
                return os.path.join(d, f)
    return None


def resolve_map(prj, entry: dict) -> dict:
    """One map entry of a normalised spec -> {path, name, job, cls, localres, mask} (project-relative paths)."""
    from .api import _MAP_NAMES
    from .jobinputs import parse_ref
    if entry.get("path"):
        full = _in(prj, entry["path"])
        if full is None:
            raise ValueError(f"no map file {entry['path']!r} in the project (paths are relative to {prj.root}; a "
                             "file outside it: import it with ImportMap)")
        job = _job_of_path(prj, prj.rel(full))
        lr = _companion(job, full, r"(^|_)localres\.mrc$")
        mk = _companion(job, full, r"(^|_)mask\.mrc$")
        if mk and os.path.abspath(mk) == os.path.abspath(full):
            mk = None
        cls = 0
    else:
        ref, cls = parse_ref(entry["job"])
        cls = int(entry.get("cls") or cls or 0)
        try:
            job = prj.job(ref)
        except (KeyError, ValueError) as e:
            raise ValueError(f"no job {entry['job']!r} in the project: {e}")
        which = entry.get("which") or "map"
        pre, cls = _class_prefix(prj, job, cls)
        names = list(_MAP_NAMES.get(which, (which if which.endswith((".mrc", ".mrcs")) else which + ".mrc",)))
        if which == "map" and job.type == "Sharpen":
            names = ["sharpened.mrc"] + names
        if which == "map" and job.type == "MaskCreate":
            names = ["mask.mrc"]
        full = next((p for p in (job.find(pre + n) for n in names) if p), None)
        if full is None and which == "map":                     # any other map job (jobinputs.map_paths knows every holder)
            from .jobinputs import map_paths
            m = map_paths(job, cls, prj)
            full = m.get("masked") or m.get("map")
        if full is None:
            mrcs = sorted(f for f in os.listdir(os.path.join(job.path, "maps")) if f.endswith(".mrc")) \
                if os.path.isdir(os.path.join(job.path, "maps")) else []
            raise ValueError(f"{job.name} ({job.type}) has no {pre}{names[0]}"
                             + (f" (its maps: {', '.join(mrcs)})" if mrcs else " (no maps)"))
        from .jobinputs import local_resolution_path
        try:
            lr = local_resolution_path(job, cls, prj)
        except Exception:                                # noqa: BLE001 - colouring is optional
            lr = None
        mk = job.find(pre + "mask.mrc") if job.type != "MaskCreate" else None
    return dict(path=prj.rel(full), name=os.path.basename(full), job=job.name if job else None, cls=cls,
                localres=prj.rel(lr) if lr and _in(prj, prj.rel(lr)) else None,
                mask=prj.rel(mk) if mk and _in(prj, prj.rel(mk)) else None)


def _model_job_trace(prj, ref):
    from .jobinputs import parse_ref
    r, _ = parse_ref(ref)
    try:
        job = prj.job(r)
    except (KeyError, ValueError) as e:
        raise ValueError(f"no job {ref!r} in the project: {e}")
    tp = job.find("model_trace.json")
    if not tp:
        raise ValueError(f"{job.name} ({job.type}) holds no model trace (model_trace.json): give the model as "
                         "{'path': 'models/x.cif', 'map': <a map of the project>}")
    return job, tp


def resolve(prj, spec) -> dict:
    """A view spec -> what the page loads: {spec (normalised), maps [resolve_map], model {job, trace (URL query),
    map, contour} or None, warnings}."""
    sp = viewspec.normalize(spec)
    warnings = []
    maps = [resolve_map(prj, e) for e in sp["maps"]]
    model = None
    if sp["model"]:
        m = sp["model"]
        if m.get("job"):
            job, tp = _model_job_trace(prj, m["job"])
            with open(tp, encoding="utf-8") as fh:
                head = re.search(r'"map"\s*:\s*"([^"]*)"', fh.read(4096))
            tmap = head.group(1) if head else None
            summ = prj.summary_of(job.id) or {}
            contour = summ.get("contour")
            if contour is None:
                rp = job.find("report.json")
                if rp:
                    try:
                        with open(rp, encoding="utf-8") as fh:
                            contour = (json.load(fh).get("summary") or {}).get("contour")
                    except (OSError, ValueError):
                        pass
            model = dict(job=job.name, query=f"job={job.id}", map=tmap, contour=contour)
        else:
            if not _in(prj, m["path"]):
                raise ValueError(f"no model file {m['path']!r} in the project")
            mp = m.get("map") or (maps[0]["path"] if maps else None)
            if mp and not _in(prj, mp):
                mp = resolve_map(prj, viewspec._map_entry(mp, 0, []) or {"job": mp})["path"]
            if not mp:
                raise ValueError("model: a model file needs the map it sits in ('map' in the model, or 'maps')")
            from urllib.parse import quote
            model = dict(job=None, query=f"path={quote(m['path'])}&map={quote(mp)}", map=mp, contour=None)
        if not maps:
            if not model["map"] or not _in(prj, model["map"]):
                raise ValueError(f"the model's map {model['map']!r} is not a file of the project: give 'maps'")
            maps = [resolve_map(prj, {"path": model["map"]})]
        elif len(maps) > 1:
            warnings.append("with a model only the first map is shown")
            maps = maps[:1]
        if model["map"] and maps[0]["path"] != model["map"]:
            try:
                import mrcfile
                with mrcfile.open(_in(prj, maps[0]["path"]), header_only=True, permissive=True) as a, \
                        mrcfile.open(_in(prj, model["map"]), header_only=True, permissive=True) as b:
                    same = (int(a.header.nx), int(a.header.ny), int(a.header.nz)) == (int(b.header.nx), int(b.header.ny), int(b.header.nz)) \
                        and abs(float(a.voxel_size.x) - float(b.voxel_size.x)) < 1e-3
                if not same:
                    warnings.append(f"{maps[0]['name']} is not on the grid of the model's map ({os.path.basename(model['map'])}): "
                                    "the model is drawn in that map's voxels, so it will not overlay")
            except (OSError, ValueError, TypeError):
                pass
    if sp["localres"] and not any(m["localres"] for m in maps):
        warnings.append("localres: no local-resolution map for " + ", ".join(m["name"] for m in maps))
    if sp["style"] == "localres" and not any(m["localres"] for m in maps):
        warnings.append("style localres: no local-resolution map; the default style is used")
    return dict(spec=sp, maps=maps, model=model, warnings=warnings + sp.pop("_problems", []))


def trace(prj, job: str = "", path: str = "", map: str = "") -> dict:          # noqa: A002 - the query's name
    """The viewer's model trace: a job's model_trace.json (+ the report's B per residue for colour by b), or a model file
    of the project on a map's voxel grid (modelval.trace_dict; the map header's origin)."""
    if job:
        j, tp = _model_job_trace(prj, job)
        with open(tp, encoding="utf-8") as fh:
            t = json.load(fh)
        rp = j.find("report.json")
        R = t.get("residues") or {}
        if rp and "b" not in R and R.get("key"):
            try:
                with open(rp, encoding="utf-8") as fh:
                    rr = (json.load(fh).get("residues") or {})
                if rr.get("b") and rr.get("key"):
                    idx = {k: i for i, k in enumerate(rr["key"])}
                    R["b"] = [rr["b"][idx[k]] if k in idx else None for k in R["key"]]
            except (OSError, ValueError, KeyError, IndexError):
                pass
        return t
    from . import modelval as mv
    full, mfull = _in(prj, path), _in(prj, map)
    if not full or not mfull:
        raise ValueError(f"no model file {path!r} or map {map!r} in the project")
    import mrcfile
    with mrcfile.open(mfull, header_only=True, permissive=True) as f:
        apix = float(f.voxel_size.x)
    m = mv.read_model(full)
    return mv.trace_dict(m, apix, mv._origin(mfull, apix), prj.rel(mfull), None)


def router(project_of):
    """The routes, for webapp.create: project_of() -> the open project.Project (404 without one)."""
    from fastapi import APIRouter, Body, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse

    r = APIRouter()

    @r.get("/view", response_class=HTMLResponse)
    def view_page():
        """The standalone 3D view (no dashboard around it): ?spec=<JSON> (URL-encoded) shows that view; the page's
        window.celerisView = {apply(spec), snapshot({scale, background}), camera(), spec()}."""
        with open(os.path.join(os.path.dirname(__file__), "web", "view.html"), encoding="utf-8") as fh:
            return HTMLResponse(fh.read(), headers={"Cache-Control": "no-store"})

    @r.post("/api/project/view/resolve")
    def view_resolve(body: dict = Body(...)):
        prj = project_of()
        try:
            return resolve(prj, body.get("spec", body))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.get("/api/project/view/trace")
    def view_trace(job: str = "", path: str = "", map: str = ""):          # noqa: A002
        prj = project_of()
        try:
            t = trace(prj, job, path, map)
        except ValueError as e:
            raise HTTPException(400, str(e))
        import gzip
        data = json.dumps(t, separators=(",", ":")).encode()
        from fastapi.responses import Response
        return Response(gzip.compress(data, 1), media_type="application/json", headers={"Content-Encoding": "gzip"}) \
            if len(data) > 32768 else JSONResponse(t)

    @r.get("/api/project/view/spec-help")
    def view_spec_help():
        return dict(keys={k: dict(default=d, help=h) for k, (d, h) in viewspec.KEYS.items()},
                    camera=list(viewspec.CAMERA_KEYS), aliases=viewspec.ALIASES)

    return r
