# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's routes (studio.py; web/studio.html + studio.js + studioscene.js): the page, what can be loaded, a scene
resolved (files, frame, the models' joined trace, an interface), the molecular surface's volume, a model's interfaces,
fetching PDB / EMDB entries and saved scenes. Changing routes are in access.ROUTES (fetch, scene save / delete).

A view-only server (render.py) writes nothing into the project: its surfaces are cached in its own work folder, fetch
and scene saving are refused."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import secrets
import threading
from collections import OrderedDict

from . import studio

try:                                                # (a module-level name: the upload route's annotation is resolved here)
    from starlette.requests import Request
except ImportError:                                 # pragma: no cover - the dashboard needs it anyway
    Request = None


def _gz_json(obj):
    from fastapi.responses import JSONResponse, Response
    data = json.dumps(obj, separators=(",", ":")).encode()
    if len(data) > 32768:
        return Response(gzip.compress(data, 1), media_type="application/json", headers={"Content-Encoding": "gzip"})
    return JSONResponse(obj)


_warmed, _warm_lock = [], threading.Lock()


def _warm():
    """The model reader (and the torch it imports), the surface helpers (scipy.spatial) and the assembly reader loaded
    in the background when the routes are made: 6-9 s of the first scene's resolve otherwise."""
    try:
        from . import interfaces, modelval, molcolor, studio_symmetry  # noqa: F401
    except Exception:                                # (only a head start: resolve imports them itself)
        pass


def router(project_of, view_only: bool = False, workdir: str = ""):
    """The routes, for webapp.create: project_of() -> the open project.Project (404 without one)."""
    with _warm_lock:
        if not _warmed:
            _warmed.append(threading.Thread(target=_warm, daemon=True, name="studio-warm"))
            _warmed[0].start()
    from fastapi import APIRouter, Body, Header, HTTPException
    from fastapi.responses import HTMLResponse, Response
    from . import webtasks

    r = APIRouter()
    me = secrets.token_hex(6)                       # this router's own: its tasks never join another server's
    payloads: OrderedDict = OrderedDict()            # (surface file, size) -> gzip payload
    plock = threading.Lock()

    def cache_of(prj) -> str:
        if view_only:                                # (nothing written into the project)
            return os.path.join(workdir or ".", "studio_cache", hashlib.sha1(prj.root.encode()).hexdigest()[:12])
        return os.path.join(prj.root, studio.CACHE)

    def refuse_view_only(what: str):
        if view_only:
            raise HTTPException(403, f"this is a view-only server: {what} needs the dashboard")

    @r.get("/studio", response_class=HTMLResponse)
    def studio_page():
        """The Studio: models and maps for figures (?project=<root>; ?load=<PDB id | project path | job>, ?scene=)."""
        with open(os.path.join(os.path.dirname(__file__), "web", "studio.html"), encoding="utf-8") as fh:
            return HTMLResponse(fh.read(), headers={"Cache-Control": "no-store"})

    @r.get("/api/project/studio/sources")
    def studio_sources():
        prj = project_of()
        return dict(studio.sources(prj), root=prj.root, name=studio.project_name(prj), view_only=bool(view_only),
                    own=os.path.abspath(prj.root) == os.path.abspath(studio.home_root()))

    async def task(name: str, body: dict, what: str, fn, changes: bool = False):
        """fn(prj) on the task pool (webtasks.py): the project taken when the request comes (not when the task runs), the
        task's key this server's, that project's and the body's - the same request to another server or project is
        another task."""
        from anyio import to_thread
        prj = await to_thread.run_sync(project_of)
        key = ("studio_api", me, name, prj.root, getattr(prj, "made_n", None),    # (a project made anew at the
               json.dumps(body, sort_keys=True, default=str))                       # folder: another task)
        with webtasks.unscoped("the project taken at the request and passed in; key: its folder and Project"):
            t = webtasks.tasks().start(key, lambda: fn(prj), what, changes)
        return await webtasks.answer(t)

    def bad(fn):
        def run(prj):
            try:
                return fn(prj)
            except (ValueError, OSError) as e:
                raise HTTPException(400, str(e))
        return run

    @r.post("/api/project/studio/resolve")
    async def studio_resolve(body: dict = Body(...)):
        return await task("resolve", body, "preparing the scene",
                          bad(lambda prj: _gz_json(studio.resolve(prj, body.get("spec", body), cache_of(prj),
                                                                  binary=bool(body.get("binary")) and "spec" in body))))

    @r.get("/api/project/studio/trace")
    def studio_trace(key: str, accept_encoding: str = Header("")):
        """One model object's trace (studio.pack_trace, gzipped) by the key a binary resolve gave: made once, kept in
        the Studio's cache; the same key is always the same bytes."""
        p = studio.trace_file(cache_of(project_of()), key)
        if p is None:
            raise HTTPException(404, "no such trace (resolve the scene first)")
        with open(p, "rb") as fh:
            data = fh.read()
        hdr = {"Cache-Control": "private, max-age=86400"}
        if "gzip" in (accept_encoding or "").lower():
            hdr["Content-Encoding"] = "gzip"
        else:
            data = gzip.decompress(data)
        return Response(data, media_type="application/octet-stream", headers=hdr)

    @r.get("/api/project/studio/membranes")
    def studio_membranes(placement: str, job: str, unit: str, lod: int = 0, smooth: int = 0):
        """A project MembraneSegment job's surface in a placement's tomogram (studio.project_membranes: membranes the
        PlaceMolecules job did not take), one level of detail, made once into the Studio's cache."""
        prj = project_of()
        try:
            b = studio.project_membrane_mesh(prj, placement, job, unit, int(lod), int(smooth), cache_of(prj))
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return Response(b, media_type="application/octet-stream", headers={"Cache-Control": "private, max-age=600"})

    @r.get("/api/project/studio/volume")
    def studio_volume(key: str, size: int = 256, accept_encoding: str = Header("")):
        """The molecular surface of a resolved scene (frame key) as the viewer's payload (gallery.volume_payload, the
        whole grid)."""
        from . import gallery
        prj = project_of()
        p = studio.surface_file(cache_of(prj), key)
        empty = None if p is not None else studio.empty_file(cache_of(prj), key)    # (no surface shown: the grid alone)
        if p is None and empty is None:
            raise HTTPException(404, "no such surface (resolve the scene first)")
        p = p or empty
        size = max(48, min(int(size), 384))
        k = (p, os.path.getmtime(p), size)
        with plock:
            data = payloads.get(k)
        if data is None:
            data = gzip.compress(studio.empty_payload(p, size) if empty else
                                 gallery.volume_payload(p, size, None, False, False, None, crop=False), 1)
            with plock:
                payloads[k] = data
                while len(payloads) > 6:
                    payloads.popitem(last=False)
        hdr = {"Cache-Control": "no-cache"}
        if "gzip" in (accept_encoding or "").lower():
            hdr["Content-Encoding"] = "gzip"
        else:
            data = gzip.decompress(data)
        return Response(data, media_type="application/octet-stream", headers=hdr)

    @r.get("/api/project/studio/overlay")
    def studio_overlay(path: str, frame: str, cs: str, cz: str, shape: str, bfac: float = 0.0, lowpass: float = 0.0,
                       accept_encoding: str = Header("")):
        """Another map of a scene on the drawn map's shown grid (studio.overlay_payload): the page draws it as a mesh
        with its own level and colour. cs / cz / shape: the drawn map's payload's crop_start, crop_size and shape (z,y,x,
        comma-separated); bfac / lowpass: its display-only filter."""
        prj = project_of()
        full, ffull = studio._in(prj, path), studio._in(prj, frame)
        if not full or not ffull or not full.lower().endswith((".mrc", ".map", ".mrcs")) \
                or not ffull.lower().endswith((".mrc", ".map", ".mrcs")):
            raise HTTPException(404, "no such map in the project")
        try:
            nums = [[float(x) for x in str(v).split(",")] for v in (cs, cz, shape)]
        except ValueError:
            raise HTTPException(400, "cs, cz, shape: three numbers each")
        if any(len(v) != 3 for v in nums) or not all(math.isfinite(x) for v in nums for x in v):
            raise HTTPException(400, "cs, cz, shape: three finite numbers each")
        if not (-1000 <= bfac <= studio.BFAC_MAX) or not (lowpass == 0 or 1 <= lowpass <= 100):
            raise HTTPException(400, f"bfac: -1000 .. {studio.BFAC_MAX:g}; lowpass: 0 (none) or 1 .. 100 A")
        filt = (round(float(bfac), 1), round(float(lowpass), 2)) if (bfac or lowpass) else None
        k = ("overlay", full, os.path.getmtime(full), ffull, os.path.getmtime(ffull), json.dumps(nums), filt)
        with plock:
            data = payloads.get(k)
        if data is None:
            try:
                data = gzip.compress(studio.overlay_payload(full, ffull, *nums, filt=filt), 1)
            except ValueError as e:
                raise HTTPException(400, str(e))
            with plock:
                payloads[k] = data
                while len(payloads) > 6:
                    payloads.popitem(last=False)
        hdr = {"Cache-Control": "no-cache"}
        if "gzip" in (accept_encoding or "").lower():
            hdr["Content-Encoding"] = "gzip"
        else:
            data = gzip.decompress(data)
        return Response(data, media_type="application/octet-stream", headers=hdr)

    @r.get("/api/studio/home")
    def studio_home():
        """Which project the Studio works in when its page names none: the open one, else the Studio's own
        (studio-project in the user's Celeris folder, made on first use) - the Studio works without a project."""
        try:
            prj = project_of()
            return dict(root=prj.root, own=False)
        except HTTPException:
            if view_only:
                raise
        return dict(root=studio.home_project(), own=True)

    @r.post("/api/project/studio/coulombic")
    async def studio_coulombic(body: dict = Body(...)):
        """{key}: the Coulombic potential over a resolved scene's molecular surface (studio.coulombic_grid): {size,
        scale, data: base64 int16 (z y x), lo, hi, ...}."""
        import base64

        def run(prj):
            g = studio.coulombic_grid(prj, cache_of(prj), str(body.get("key") or ""))
            v = g.pop("values")
            return _gz_json(dict(g, data=base64.b64encode(v.astype("<i2").tobytes()).decode()))
        return await task("coulombic", body, "computing the Coulombic potential", bad(run))

    @r.post("/api/project/studio/alignment/save")
    async def studio_alignment_save(request: Request):
        """{name, text, format: fasta | a3m | stockholm (else the file name's extension, else the text decides),
        filename}: a FASTA / A3M / Stockholm alignment kept as studio/alignments/<name>.fasta (the conservation
        colouring's input; nothing is sent anywhere). A body over the alignment limit is refused before it is read
        whole."""
        refuse_view_only("saving an alignment")
        from anyio import to_thread
        from . import molcolor
        limit = molcolor.MAX_ALIGNMENT_BYTES + 65536
        too_big = f"the alignment is larger than {molcolor.MAX_ALIGNMENT_BYTES // 1_000_000} MB"
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > limit:
            raise HTTPException(413, too_big)
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > limit:
                raise HTTPException(413, too_big)
        try:
            body = json.loads(bytes(raw) or b"{}")
        except ValueError:
            raise HTTPException(400, "not a JSON body")
        if not isinstance(body, dict):
            raise HTTPException(400, "a JSON object expected")
        fmt = str(body.get("format") or "") or molcolor.format_of(str(body.get("filename") or ""))
        prj = await to_thread.run_sync(project_of)
        try:
            return await to_thread.run_sync(lambda: studio.save_alignment(
                prj, str(body.get("name") or ""), str(body.get("text") or ""), fmt or None))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/api/project/studio/upload")
    async def studio_upload(request: Request, name: str):
        """A model (.cif / .pdb) or map (.mrc / .map) file from the page (file picker, drag and drop) into uploads/
        (the body is the file's bytes). Returns {path, kind}."""
        refuse_view_only("adding a file")
        from anyio import to_thread
        prj = await to_thread.run_sync(project_of)
        n = os.path.basename(str(name or "")).strip()
        low = n.lower()
        if not studio.NAME.match(n) or ".." in n or not low.endswith(studio.MODEL_EXT + studio.MAP_EXT):
            raise HTTPException(400, f"{name!r}: a model (.cif, .pdb) or map (.mrc, .map) file with a plain name")
        d = os.path.join(prj.root, "uploads")
        if os.path.islink(d):
            raise HTTPException(400, "uploads/ is a link: files are kept only in the project's own folder")
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f".upload-{secrets.token_hex(6)}.part")
        size, h = 0, hashlib.sha256()
        try:
            with open(tmp, "xb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > studio.MAX_UPLOAD:
                        raise HTTPException(413, f"the file is larger than {studio.MAX_UPLOAD >> 30} GB")
                    fh.write(chunk)
                    h.update(chunk)
            if not size:
                raise HTTPException(400, f"{n}: the file is empty")
            # never over another file: the same bytes reuse it, other bytes get a name of their own (name_2.pdb ...)
            dst, reused = await to_thread.run_sync(lambda: studio.claim_upload(d, n, tmp, h.hexdigest()))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return dict(path=prj.rel(dst), kind="map" if low.endswith(studio.MAP_EXT) else "model", bytes=size,
                    reused=reused, renamed=os.path.basename(dst) != n)

    from . import studio_align                          # alignments and attributes (studio_align.py, studio_attr.py)
    studio_align.add_routes(r, task, bad, _gz_json)
    from . import studio_analysis, studio_seq           # hydrogen bonds, contacts, areas; the sequence viewer
    studio_analysis.add_routes(r, task, bad, _gz_json)
    studio_seq.add_routes(r, task, bad, _gz_json, refuse_view_only)
    from . import studio_movie                          # movies: frames in, a video out (studio_movie.py, web/studiomovie.js)
    studio_movie.add_routes(r, project_of, view_only, workdir)
    from . import studio_maps                           # the map tools and fitting (studio_maps.py, studio_fit.py)
    studio_maps.add_routes(r, task, bad, cache_of, project_of, refuse_view_only)
    from . import studio_script                         # command scripts: studio/**.cxc, the user's startup script
    studio_script.add_routes(r, project_of, refuse_view_only)

    @r.post("/api/project/studio/interfaces")
    async def studio_interfaces(body: dict = Body(...)):
        """Every interface of a model object ({source} as a scene's objects give it): molecules, interfaces with their
        residues and bonds (atoms: indices of the model's own trace)."""
        def run(prj):
            from . import viewspec
            errs = []
            src = viewspec._source(body.get("source") or {}, "model", "source", errs)
            if errs or not src:
                raise ValueError("; ".join(errs) or "no model given")
            path, _ = studio.model_path(prj, src)
            if body.get("copies"):                       # (an expanded object: resolve's copies key - its copies' file)
                from .studio_symmetry import by_key, ensure_file
                e = by_key(body["copies"])
                if e is None or os.path.abspath(e["src"]) != os.path.abspath(path):
                    raise ValueError("the model's copies are not made yet: draw the scene first")
                path = ensure_file(e)
            return _gz_json(studio.interfaces_of(path, groups=body.get("groups") or None))
        return await task("interfaces", body, "finding the interfaces", bad(run))

    @r.post("/api/project/studio/fetch")
    async def studio_fetch(body: dict = Body(...)):
        """{pdb, emdb, with_map, assembly, emdb_file}: a PDB / AlphaFold DB model into models/, an EMDB map (emdb_file: which
        of its maps - primary, half1, half2, additionalN, maskN) into studio/fetched/. A view-only
        server refuses it before any task is made."""
        refuse_view_only("fetching an entry")
        return await task("fetch", body, "downloading the entry",
                          bad(lambda prj: studio.fetch(prj, body.get("pdb") or "", body.get("emdb") or "",
                                                       bool(body.get("with_map")),
                                                       assembly=str(body.get("assembly") or ""),
                                                       emdb_file=str(body.get("emdb_file") or ""))), changes=True)

    @r.post("/api/project/studio/emdb_files")
    async def studio_emdb_files(body: dict = Body(...)):
        """{emdb}: the EMDB entry's map files (the Open card's list: primary, half maps, additional maps, masks with their
        download sizes and descriptions; voltools.emdb_files). Reads the archive, writes nothing."""
        return await task("emdb_files", body, "listing the entry's maps",
                          bad(lambda prj: studio.emdb_listing(body.get("emdb") or "")))

    @r.get("/api/project/studio/themes")
    def studio_themes():
        """The user's colour themes (studio_colour.py: studio-themes.json in the Celeris folder): {themes: [{name, saved,
        theme}]}."""
        from . import studio_colour
        return dict(themes=[dict(name=k, saved=v.get("saved"), theme=v["theme"]) for k, v in sorted(studio_colour.load_themes().items())])

    @r.post("/api/project/studio/themes/save")
    def studio_theme_save(body: dict = Body(...)):
        """{name, theme}: a colour theme kept in the user's themes (theme save NAME)."""
        refuse_view_only("saving a colour theme")
        from . import studio_colour
        try:
            return studio_colour.save_theme(body.get("name") or "", body.get("theme"))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/api/project/studio/themes/delete")
    def studio_theme_delete(body: dict = Body(...)):
        refuse_view_only("deleting a colour theme")
        from . import studio_colour
        return dict(ok=studio_colour.delete_theme(str(body.get("name") or "")))

    @r.get("/api/project/studio/scene")
    def studio_scene(name: str):
        prj = project_of()
        try:
            return studio.scene(prj, name)
        except ValueError as e:
            raise HTTPException(404, str(e))

    @r.post("/api/project/studio/scene/save")
    def studio_scene_save(body: dict = Body(...)):
        """{name, spec}: studio/scenes/<name>.json (the normalised spec, camera included)."""
        refuse_view_only("saving a scene")
        prj = project_of()
        from . import access
        u = access.current_user() or {}
        try:
            return studio.save_scene(prj, body.get("name") or "", body.get("spec") or {}, by=u.get("login") or "")
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/api/project/studio/scene/delete")
    def studio_scene_delete(body: dict = Body(...)):
        refuse_view_only("deleting a scene")
        prj = project_of()
        try:
            gone = studio.delete_scene(prj, body.get("name") or "")
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not gone:
            raise HTTPException(404, f"no scene {body.get('name')!r}")
        return dict(ok=True)

    return r
