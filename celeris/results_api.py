# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Results gallery (web/results.js): every finished result of the project as one list of cards - micrograph sets
(MotionCtf, Curate, Starred), picks (Pick, DeepPick, TemplateMatch, ManualPick, ReviewPicks, FilamentNet,
FilamentPick), 2D class sets (Class2D, Selects of 2D classes), particle sets (Extract, Select, ImportParticles, Polish,
CtfRefine, Subtract, ...), maps and masks (every main row of the map catalog, mapcatalog.py: one per job, or per class
of a multi-class job; MaskCreate's masks), atomic models (FitModel, RefineModel) and tomography (tilt series,
tomograms). Each kind comes from what a job type holds (jobinputs.type_holds), so a new job type joins its kind.

    GET /api/project/results?since=KEY          {key, cards, counts} - or {key, unchanged: true} when KEY is current
    GET /api/project/results/particles.png?job= a few particles of a particle set side by side (cached in the job's
                                                data/NNN/snapshots/)
    GET /api/project/results/thumb?job=         a picture the job made already (e2e.thumb: a micrograph preview, a
                                                gallery, a map snapshot, a figure), or 204

Made from the catalog rows, the dashboard's cached summaries (webapp._view) and the map catalog - no walk of the job
folders - and kept per catalog state (the rows' ids / updated times and the map catalog's), so a poll costs a catalog
read. Pictures come from the existing snapshot (maps) and class-preview (2D) endpoints, and particles.png here; the
page loads them lazily. Every path starts with /api/project, so webapp's which_project middleware guards it (the request's project).
"""
from __future__ import annotations

import os

import numpy as np

# job types whose result is a particle set (images, or poses of particles: ParticleSets-to-come join by holding images)
PARTICLE_TYPES = ("Extract", "Select", "ImportParticles", "Polish", "CtfRefine", "Subtract", "SubParticles",
                  "ParticleSets")
KINDS = ("micrographs", "picks", "2d", "particles", "map", "model", "tomo")
# what a job type holds -> its card kind (first match); "map" also takes MaskCreate's masks (mask_cards)
HOLD_KIND = (("micrographs", "micrographs"), ("picks", "picks"), ("model", "model"), ("tomograms", "tomo"),
             ("tilts", "tomo"))
# tomography jobs whose registry entry holds nothing of these: their kind by type
TYPE_KIND = dict(TomoPick="picks", TomoExtract="particles", TomoImportDynamo="picks", DownloadCZPortal="picks",
                 TomoCropSubvolumes="particles", SubtomoRefine="particles", TomoExportDynamo="picks")
# figures that show a job's result best, per kind, when no preview / gallery / snapshot exists (e2e.thumb first)
FIGURES = dict(micrographs=("ctf_summary", "defocus", "motion", "overview"), picks=("picks", "overview", "scores"),
               model=("model_views", "map_model"),        # a picture of the model only: no plot (the card's icon instead)
               tomo=("tomogram", "tilts", "overview", "alignment", "ctf"))


def results(project, maps=None) -> list[dict]:
    """The cards, newest job first. project: a jobinputs.Cached view (one catalog read, cached summaries); maps: the map
    catalog's rows (mapcatalog.table) - read here when None. Each card: kind (KINDS), kinds (every
    filter it belongs to: a 2D selection is a particle set too), id, name, type, label, ref ("job" or "job:class"), cls,
    updated, resolution_a, sym, box, apix, particles, classes, text, rejected (the left-out half of a 2D selection, with
    rejected_of), poses, picture (snapshot / classpreview / particles: which endpoint draws it), path (a map's file)."""
    from .jobinputs import OPTIONAL_HOLDS, Cached, _optional_held, _reg, card, class_table, selection_origin, type_holds
    reg = _reg()
    if not isinstance(project, Cached):
        project = Cached(project)
    rows = project.rows
    fin = rows[rows["status"] == "finished"]
    out = []
    for r in fin.itertuples():
        t = r.type
        two_d = t == "Class2D"
        part = t in PARTICLE_TYPES or (t in reg and "images" in type_holds(t, reg))
        if not (two_d or part):
            continue
        j = project.job(int(r.id))
        s = project.summary_of(j)
        if part and s.get("particles") == 0:
            continue
        try:
            c = card(project, j, s, "job" if t == "Class2D" else "particles", reg, updated=float(r.updated))
        except Exception as e:                      # noqa: BLE001 - one odd job must not hide the others
            c = dict(id=j.id, name=j.name, type=t, label=j.label, ref=str(j.id), cls=0, updated=float(r.updated),
                     text=f"({e})")
        origin = selection_origin(project, j) if t == "Select" else None
        if t == "Select" and origin is not None and origin.type == "Class2D":
            two_d = True
        kinds = (["2d"] if two_d else []) + (["particles"] if part else [])
        if t == "Class2D":
            c["classes"] = s.get("classes")
        elif t == "Select" and j.params.get("classes") and two_d:
            c["classes"] = len(j.params["classes"])
        if j.params.get("rejected_of"):
            c["rejected"] = True
            try:
                c["rejected_of"] = project.job(j.params["rejected_of"]).name
            except (KeyError, ValueError):
                c["rejected_of"] = f"{int(j.params['rejected_of']):03d}"
        if origin is not None:
            c["origin"] = origin.name
        if two_d:                                   # the class images' own grid (the Class2D's working box), not the
            cj = j if t == "Class2D" else origin      # particles': the card shows it under 2D classes
            g = _class_grid(cj.find("classes.mrcs")) if cj is not None and cj.type == "Class2D" else None
            if g:
                c["class_box"], c["class_apix"] = g
        c.update(kind=kinds[0], kinds=kinds, picture="classpreview" if c.get("class_preview") else "particles")
        c.pop("holds", None)
        c.pop("status", None)
        out.append(c)
    for r in fin.itertuples():                       # micrographs, picks, models, tomography: one card per job
        t = r.type
        if t not in reg:
            continue
        holds = type_holds(t, reg)
        j = None
        k = TYPE_KIND.get(t)
        if k is None:
            hit = [(h, kd) for h, kd in HOLD_KIND if h in holds]
            if any(h in OPTIONAL_HOLDS.get(t, ()) for h, _ in hit):     # held by some jobs of the type only (an
                j = project.job(int(r.id))                             # ImportMap given no PDB entry has no model)
                hit = [(h, kd) for h, kd in hit if h not in OPTIONAL_HOLDS.get(t, ()) or _optional_held(j, h)]
            k = hit[0][1] if hit else None
        if k is None:
            continue
        j = j or project.job(int(r.id))
        s = project.summary_of(j)
        try:
            c = card(project, j, s, "job", reg, updated=float(r.updated))
        except Exception as e:                      # noqa: BLE001 - one odd job must not hide the others
            c = dict(id=j.id, name=j.name, type=t, label=j.label, ref=str(j.id), cls=0, updated=float(r.updated),
                     text=f"({e})")
        c.pop("holds", None)
        c.pop("status", None)
        c.update(kind=k, kinds=[k], picture="thumb", count=_count(k, s, t), count_of=COUNT_OF[k])
        if k == "model":
            c.update(model=_model_numbers(s))
        out.append(c)
    if maps is None:
        from . import mapcatalog
        mapcatalog.sync(project._p)
        maps = mapcatalog.table(project._p)
    names = {int(r.id): r for r in fin.itertuples()}
    for m in maps[maps["main"] == 1].itertuples():
        r = names.get(int(m.job_id))
        if r is None:
            continue
        j = project.job(int(m.job_id))
        s = project.summary_of(j)
        k = int(m.cls)
        n, share = s.get("particles"), None
        if k:
            row = next((x for x in class_table(s) if int(x.get("cls", -1)) == k), {})
            n, share = row.get("particles", n), row.get("share")
        res = m.resolution_a if m.resolution_a == m.resolution_a else None        # (NaN: none)
        path, file = m.path, m.file
        try:                                       # the map the card's picture shows (its snapshot: jobinputs.map_file,
            from .jobinputs import map_file        # the masked map first) is the one its 3D button opens
            f = map_file(j, k)
            if f:
                path, file = project.rel(f), os.path.basename(f)
        except Exception:                          # noqa: BLE001 - the catalog's file, as before
            pass
        out.append(dict(kind="map", kinds=["map"], id=j.id, name=j.name, type=j.type, label=j.label,
                        ref=str(j.id) + (f":{k}" if k else ""), cls=k, updated=float(r.updated),
                        resolution_a=round(float(res), 2) if res else None, sym=m.sym or None, box=int(m.box),
                        apix=round(float(m.apix), 4) if m.apix else None,
                        particles=n if isinstance(n, (int, float)) else None, share=share, path=path,
                        file=file, picture="snapshot", validation=s.get("validation"), validation_scope=s.get("validation_scope"),
                        text=" · ".join(x for x in (f"class {k}" if k else "", f"{int(n):,} particles"
                                                    if isinstance(n, (int, float)) and n else "") if x)))
    for m in maps[(maps["kind"] == "mask")].itertuples():          # MaskCreate's masks, as "map" cards (the 3D viewer)
        r = names.get(int(m.job_id))
        if r is None or r.type != "MaskCreate":
            continue
        j = project.job(int(m.job_id))
        out.append(dict(kind="map", kinds=["map", "mask"], mask=True, id=j.id, name=j.name, type=j.type,
                        label=j.label, ref=str(j.id), cls=0, updated=float(r.updated), resolution_a=None,
                        sym=None, box=int(m.box), apix=round(float(m.apix), 4) if m.apix else None, path=m.path,
                        file=m.file, picture="snapshot", text="mask"))
    seen = set()                                    # a MaskCreate whose mask is also its main catalog row: once
    uniq = []
    for c in out:
        kk = (c["kind"], c["ref"], c.get("path"))
        if c["kind"] == "map" and c["type"] == "MaskCreate":
            kk = ("map", c["ref"])
        if kk in seen:
            continue
        seen.add(kk)
        if c["kind"] == "map" and c["type"] == "MaskCreate":
            c.update(mask=True, kinds=["map", "mask"])
        uniq.append(c)
    out = uniq
    for c in out:                                   # every card has the keys the sorts and the page read
        for k in ("particles", "resolution_a", "sym", "box", "apix"):
            c.setdefault(k, None)
        c.setdefault("cls", 0)
    from .mapcatalog import _json_safe
    out = [{a: _json_safe(v) for a, v in c.items()} for c in out]
    return sorted(out, key=lambda c: (-c["id"], c.get("cls") or 0, KINDS.index(c["kind"])))


COUNT_OF = dict(micrographs="micrographs", picks="picks", particles="particles", model="atoms", tomo="tilt series")
_COUNT_KEYS = dict(micrographs=("micrographs", "accepted", "kept", "done", "n_micrographs", "starred"),
                   picks=("picks", "particles", "kept", "n_picks", "filaments"),
                   particles=("particles",),
                   model=("atoms", "n_atoms"),
                   tomo=("tomograms", "tilt_series", "series", "n_series"))
_COUNT_KEYS_OF = {"MicrographSubset": ("set_micrographs",)}    # a type whose `micrographs` is not what it holds


def _class_grid(path) -> tuple | None:
    """(box px, A/px) of a class-average stack from its MRC header (nx; cell x / mx), or None."""
    if not path:
        return None
    try:
        h = np.fromfile(path, dtype="<i4", count=10)
        cell = np.fromfile(path, dtype="<f4", count=13)
        nx, mx = int(h[0]), int(h[7]) or int(h[0])
        return (nx, round(float(cell[10]) / mx, 4)) if nx > 0 and cell[10] > 0 else None
    except (OSError, IndexError, ValueError):
        return None


def _count(kind: str, s: dict, job_type: str = ""):
    """The number a card leads with (micrographs, picks, atoms, tilt series) from the job's summary, or None."""
    for k in _COUNT_KEYS_OF.get(job_type) or _COUNT_KEYS.get(kind, ()):
        v = s.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            return int(v)
    return None


def _model_numbers(s: dict) -> dict:
    """A model's headline numbers from its summary (FitModel / RefineModel): correlation, Q-score, MolProbity."""
    out = {}
    for k, names in (("cc", ("cc_mask", "cc", "correlation", "score")), ("q", ("q_mean", "q_score", "qscore")),
                     ("molprobity", ("molprobity", "molprobity_score")), ("chains", ("chains", "n_chains"))):
        for n in names:
            v = s.get(n)
            if v is None and isinstance(s.get("report"), dict):
                v = s["report"].get(n)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = round(float(v), 3)
                break
    return out


SORTS = ("id-desc", "id-asc", "res", "newest", "particles")


def sort_cards(cards: list[dict], sort: str = "id-desc") -> list[dict]:
    """The cards in a gallery order (the page sorts the same way, web/results.js `sorted`): job number newest / oldest
    first, resolution best first (cards without one at the end), last changed first, particles most first; ties by
    job number, newest first (job number: by class within a job)."""
    inf = float("inf")
    keys = {
        "id-desc": lambda c: (-c["id"], c.get("cls") or 0),
        "id-asc": lambda c: (c["id"], c.get("cls") or 0),
        "res": lambda c: (c.get("resolution_a") if c.get("resolution_a") is not None else inf, -c["id"]),
        "newest": lambda c: (-(c.get("updated") or 0), -c["id"]),
        "particles": lambda c: (-(c.get("particles") if c.get("particles") is not None else -1), -c["id"]),
    }
    if sort not in keys:
        raise ValueError(f"sort {sort!r}: one of {', '.join(SORTS)}")
    return sorted(cards, key=keys[sort])


SHEET_VERSION = 2      # particle_sheet's drawing rule: in its cached file names (1, unnamed: a selection of an Extract
                       # drew random particles of the whole extraction)


def particle_sheet(project, job, n: int = 8, cols: int = 4, px: int = 76) -> bytes:
    """A few particles of a particle set side by side (the class preview's 2:1 shape): the job's own images, else those
    of the extraction it came from."""
    import base64
    import io

    from PIL import Image

    from .jobview import particle_gallery
    from .plotstyle import _TOKENS
    j = project.job(job)
    tiles = []
    uids = movies = None                            # a subset of the extraction (a Select, a ParticleSets subset ...):
    anc = project.ancestor(j, ("Extract",))         # its own uids, never a random handful of the whole extraction
    if anc is not None and anc.id != j.id:
        u = None                                    # (no table of its own: the extraction's images)
        try:
            tbl = project.table(j, "particles")
            if os.path.exists(os.path.join(tbl.path, "index.json")):
                t = tbl.read(["uid"])
                u, m = np.asarray(t["uid"], np.int64), np.asarray(t["movie"], np.int64)
        except Exception as e:                      # noqa: BLE001 - its own table, unreadable: never the whole
            raise ValueError(f"{j.name}: preview unavailable - its particle list could not be read ({e})") from e
        if u is not None:
            pick = np.sort(np.random.default_rng(0).permutation(len(u))[:n])
            uids, movies = u[pick], np.unique(m[pick])
    for src in (j, anc):
        if src is None:
            continue
        try:
            tiles = particle_gallery(project, src, n, 0, 0.0,
                                     **(dict(uids=uids, movies=movies) if uids is not None and src is anc else {})
                                     ).get("tiles") or []
        except Exception:                           # noqa: BLE001 - no table of its own: the extraction's
            tiles = []
        if tiles:
            break
    if not tiles:
        raise ValueError(f"{j.name} has no particle images to show")
    tok = _TOKENS["dark"]
    bg = tuple(int(tok["well"][i:i + 2], 16) for i in (1, 3, 5))
    rows, gap = max(1, (min(n, len(tiles)) + cols - 1) // cols), 2
    sheet = Image.new("RGB", (cols * px + (cols - 1) * gap, rows * px + (rows - 1) * gap), bg)
    for i, t in enumerate(tiles[:cols * rows]):
        im = Image.open(io.BytesIO(base64.b64decode(t["src"].split(",", 1)[1]))).convert("L")
        sheet.paste(im.resize((px, px), Image.BILINEAR).convert("RGB"), ((i % cols) * (px + gap), (i // cols) * (px + gap)))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def router(project_of, view_of):
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import JSONResponse, Response

    r = APIRouter()
    cache: dict = {}                                 # root -> (key, cards)

    def _key(prj, view):
        rows = view.rows
        with prj._db() as c:
            mi = c.execute("SELECT count(*), coalesce(sum(updated), 0) FROM maps_indexed").fetchone()
        return f"{len(rows)}-{float(rows['updated'].sum()):.3f}-{int(rows['id'].sum())}-{mi[0]}-{float(mi[1]):.3f}"

    @r.get("/api/project/results")
    def results_get(since: str = "", sort: str = "id-desc", kind: str = ""):
        """Every finished result of the project as gallery cards (results), in a gallery order (sort_cards); kind:
        only the cards of one filter (2d / particles / map)."""
        prj = project_of()
        from . import mapcatalog
        mapcatalog.sync(prj)                         # (one read of the jobs and maps_indexed when nothing changed)
        view = view_of(prj)
        key = _key(prj, view)
        if since and since == key:
            return {"key": key, "unchanged": True}
        hit = cache.get(prj.root)
        if hit is None or hit[0] != key:
            try:
                cards = results(view, mapcatalog.table(prj))
            except (ValueError, KeyError) as e:
                raise HTTPException(400, str(e))
            hit = cache[prj.root] = (key, cards)
        cards = hit[1]
        counts = {k: sum(k in c["kinds"] for c in cards) for k in KINDS + ("mask",)}
        if kind and kind not in KINDS:
            raise HTTPException(400, f"kind {kind!r}: one of {', '.join(KINDS)}")
        try:
            cards = sort_cards([c for c in cards if not kind or kind in c["kinds"]], sort)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return JSONResponse({"key": key, "cards": cards, "counts": counts})

    @r.get("/api/project/results/thumb")
    def results_thumb(job: str, kind: str = ""):
        """A picture the job made already (no new work): e2e.thumb (a micrograph preview, a gallery, a map snapshot),
        else a figure of its kind (FIGURES), else 204 (the card shows its icon). kind: the card's (a TemplateMatch job
        holds picks and a map: its picks card shows a micrograph, not the map's snapshot)."""
        from .filesend import SnapshotFileResponse, servable, served      # (its Content-Length = the bytes it sends: filesend.py)
        from . import e2e
        prj = project_of()
        try:
            j = prj.job(job)
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        rel = e2e.thumb(prj.root, j.name, j.type, j.data_path, main=e2e.main_map(j))
        kd = kind if kind in FIGURES else TYPE_KIND.get(j.type) or next((kd for h, kd in HOLD_KIND if h in _holds(j.type)), "")
        if rel and kd in ("picks", "micrographs") and "/snapshots/" in rel.replace(os.sep, "/"):
            rel = ""                                    # a map snapshot is another card's picture
        p = os.path.join(prj.root, rel) if rel else None
        if not p:
            if kd in ("picks", "micrographs"):         # DeepPick / Curate / ExportPicks ...: a micrograph of the movie job
                try:                                    # behind it, as e2e.thumb gives the movie jobs (their cards showed a
                    a = prj.motion_job(j.name)          # page of small plots, or nothing; a set: its own)
                except (KeyError, ValueError):
                    a = None
                rel = e2e.thumb(prj.root, a.name, a.type, a.data_path) if a is not None and a.name != j.name else ""
                p = os.path.join(prj.root, rel) if rel else None
            for f in () if p else FIGURES.get(kd, ()):
                q = j.find(f + ".png")
                if q:
                    p = q
                    break
            if not p and kd != "model":                 # any figure of the job, first by name (a model's plots are no picture of it)
                figs = os.path.join(j.path, "figures")
                try:
                    pngs = sorted(x for x in os.listdir(figs) if x.endswith(".png") and not x.endswith((".light.png",
                                                                                                         ".dark.png")))
                except OSError:
                    pngs = []
                p = os.path.join(figs, pngs[0]) if pngs else None
        if not p or not os.path.isfile(p) or not servable(prj.root, p):
            return Response(status_code=204)
        return SnapshotFileResponse(served(prj.root, p), root=prj.root, media_type="image/png",
                                    headers={"Cache-Control": "private, max-age=300"})

    def _holds(t):
        from .jobinputs import _reg, type_holds
        reg = _reg()
        return type_holds(t, reg) if t in reg else ()

    @r.get("/api/project/results/particles.png")
    def results_particles(job: str):
        """A few particles of a particle set (particle_sheet), cached in the job's data/NNN/snapshots/ by its catalog
        updated time."""
        prj = project_of()
        try:
            j = prj.job(job)
            row = prj.jobs()
            upd = float(row.loc[row["id"] == j.id, "updated"].iloc[0])
            from .access import cache_path             # (a view-only server's: its own folder, access.cache_path)
            d = cache_path(os.path.join(j.data_path, "snapshots"))
            png = os.path.join(d, f"particles_v{SHEET_VERSION}_{int(upd * 1000)}.png")   # (an older version's
                                                                                       # sheet is not served)
            try:
                with open(png, "rb") as fh:
                    data = fh.read()
            except OSError:
                try:
                    data = particle_sheet(prj, j)
                except ValueError:                    # not drawn again (its stacks purged, its list unreadable): the
                    legacy = os.path.join(d, f"particles_{int(upd * 1000)}.png")   # sheet cached before SHEET_VERSION
                    if not os.path.isfile(legacy):    # for this same catalog time, as main served it
                        raise
                    with open(legacy, "rb") as fh:
                        data = fh.read()
                    return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=3600"})
                try:
                    os.makedirs(d, exist_ok=True)
                    for old in os.listdir(d):         # an older sheet of the job
                        if old.startswith("particles_") and old != os.path.basename(png) and ".tmp" not in old:
                            os.remove(os.path.join(d, old))     # (not another request's file being written)
                    from .project import _atomic             # (a temporary name of this process and thread: two
                    _atomic(png, lambda t: _write_bytes(t, data))    # requests shared ".tmp" and published a part)
                except OSError:
                    pass
        except (ValueError, KeyError, OSError, IndexError) as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    return r


def _write_bytes(path: str, data: bytes):
    with open(path, "wb") as fh:
        fh.write(data)
