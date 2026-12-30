# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Studio: figures of atomic models and maps (GET /studio: web/studio.html + studio.js on web/studioscene.js; the same
scene engine draws a Studio scene in the standalone view, so cel.render / `celeris render` render saved scenes).

A scene is a view spec (viewspec.py) with `objects`: models and maps, each shown or hidden, with its own style and
colours, plus styles of selections, labels, distances, one interface and the renderer's settings. This module is the
server side:

- `sources(prj)`: what can be loaded - model and map jobs from the catalog (no walk of the project), model / map files
  in models/, uploads/, studio/fetched/ and the maps / masks the Studio made (studio/maps/, studio/masks/), saved scenes.
- `fetch(prj, pdb=, emdb=, with_map=)`: a PDB / AlphaFold DB model into models/ (modelval.model_source, shared with the
  jobs that take a PDB id), an EMDB map into studio/fetched/ (with its recommended contour); a PDB entry's own EMDB
  map with with_map (importmap.pdb_entry_maps: the entry's associated volume).
- `resolve(prj, spec, cache)`: the objects' files, the volume drawn (the frame: the first visible map, else the
  models' molecular surface - a Gaussian surface of their heavy atoms, interfacejob.surface_map, cached), every
  model's atoms as ONE trace on the frame's voxel grid (modelval.trace_dict per model, joined; per residue its object,
  B, entity, Q / CC of a validation job's report) and the interface asked for.
- `interfaces_of(prj, path)`: interfaces.analyze on a model (cached by file and time): every interface, its residues
  and its bonds with their atoms as trace indices.
- scenes: `save_scene` / `scene` / `scenes` (studio/scenes/<name>.json).

The viewer draws one volume at a time (modelview.js: a model and one map share one scene): a map or the molecular
surface. Hiding a map keeps it as the frame, so a scene turns map-free without moving the camera.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np

from . import pathmap
from . import viewspec

STUDIO = "studio"
SCENES = "studio/scenes"
FETCHED = "studio/fetched"
CACHE = "studio/cache"
MODEL_EXT = (".cif", ".mmcif", ".pdb", ".ent")
MAP_EXT = (".mrc", ".map", ".ccp4")
SURFACE_LEVEL = 1.0             # interfacejob.SURFACE_LEVEL: the Gaussian surface's level of the molecular surface
MODEL_TYPES = ("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelValidate", "Interfaces")
PLACEMENT_TYPE = "PlaceMolecules"   # a placement object's job: its molecules at their poses (placemol.py scene_of)
NAME = re.compile(r"^[\w][\w .-]{0,79}$")
from .molcolor import KYTE_DOOLITTLE  # noqa: E402,F401 - hydropathy (Kyte & Doolittle 1982): the hydrophobicity colouring


# ---------------------------------------------------------------------------------------------- small caches
class _LRU:
    """At most n entries and `budget` of their weights (weight(value): a model's atoms), the oldest dropped first."""
    def __init__(self, n: int, budget: float = float("inf"), weight=lambda v: 1):
        self.n, self.budget, self.weight, self.d, self.lock = n, budget, weight, OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key][0]
        v = make()
        with self.lock:
            self.d[key] = (v, self.weight(v))
            while len(self.d) > 1 and (len(self.d) > self.n or sum(w for _, w in self.d.values()) > self.budget):
                self.d.popitem(last=False)
        return v


MAX_UPLOAD = 4 << 30            # a file added from the page (uploads/)
MAX_ATOMS = 3_000_000           # atoms of all models of a scene (a ribosome ~220k; more: refused before the traces)
# (path, mtime, size) -> (modelval.Model, modelval.States | None): at most 4 M atoms kept (a state's places count an
# eighth of an atom each)
_models = _LRU(8, 4_000_000, lambda v: len(v[0]) + (v[1].xyz.shape[0] * v[1].xyz.shape[1] // 8 if v[1] is not None else 0))
_at_state = _LRU(16, 2_000_000, len)             # (stamp, state) -> the Model at that state (model_at)
_ifaces = _LRU(6, 60_000, lambda d: sum(len(f["bonds"]) + len(f["residues"]) for f in d["interfaces"]) + 1)
_surf_lock = threading.Lock()
_mem_lock = threading.Lock()                     # (a project membrane's surfaces: made once - studio.project_membrane_mesh)


def _stamp(path: str) -> tuple:
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def _read(path: str) -> tuple:
    from . import modelval as mv

    def make():
        try:
            return mv.read_model_states(path)
        except ValueError as e:                     # (more states than kept: the first model alone, as before)
            if "atom places" not in str(e):
                raise
            return mv.read_model(path), None
    return _models.get(_stamp(path), make)


def read_model(path: str):
    """A model file's first model (cached)."""
    return _read(path)[0]


def read_states(path: str):
    """A multi-model file's states (modelval.States: an NMR ensemble, several conformations) or None (one model)."""
    return _read(path)[1]


def n_states(path: str) -> int:
    st = read_states(path)
    return len(st) if st is not None else 1


def state_of(o: dict | None, n: int | None = None):
    """An object's shown state (viewspec objects[i].state): 1-based int or 'all'; clamped to n states when given."""
    v = (o or {}).get("state")
    if v == "all":
        return "all" if (n is None or n > 1) else 1
    k = int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else 1
    return min(k, n) if n else k


def model_at(path: str, state=1):
    """The model of a file at one of its states (the first model's topology, that state's coordinates; 1, None or 'all':
    the first model)."""
    from dataclasses import replace
    if state in (None, 1, "all"):
        return read_model(path)
    st = read_states(path)
    n = len(st) if st is not None else 1
    if not isinstance(state, int) or not 1 <= state <= n:
        raise ValueError(f"{os.path.basename(path)}: state {state} - the file has {n} state{'s' if n != 1 else ''}")
    return _at_state.get((_stamp(path), state), lambda: replace(read_model(path), xyz=st.xyz[state - 1].astype(np.float64)))


STATE_CHAIN = "-s"           # chain A of state k (k >= 2) in an all-states trace: A-s2 (chain0 keeps A: selections take every state)


def all_states(path: str):
    """Every state of a file as one model (state k's chains renamed A -> A-s<k> for k >= 2) and its per-atom state."""
    from . import modelval as mv
    m, st = _read(path)
    if st is None:
        return m, np.ones(len(m), np.int32)
    parts, own = [], []
    for k in range(len(st)):
        from dataclasses import replace
        x = replace(m, xyz=st.xyz[k].astype(np.float64))
        if k:
            x = replace(x, chain=np.char.add(m.chain.astype(str), f"{STATE_CHAIN}{k + 1}"))
        parts.append(x)
        own.append(np.full(len(m), k + 1, np.int32))
    out = mv.Model(**{f: np.concatenate([getattr(x, f) for x in parts]) for f in mv.atom_fields(m)})
    out.ss, out.links = m.ss, m.links
    return out, np.concatenate(own)


def _in(prj, rel: str) -> str | None:
    """A project-relative path -> its absolute path if it is a file inside the project (no '..' out of it, nothing in a
    hidden folder: the user list and catalog records are never served)."""
    if not rel:
        return None
    root = os.path.abspath(prj.root)
    full = os.path.normpath(os.path.join(root, str(rel)))
    if not full.startswith(root + os.sep) or not os.path.isfile(full):
        return None
    if os.path.relpath(full, root).split(os.sep)[0].startswith("."):
        return None
    return full


# ---------------------------------------------------------------------------------------------- what can be loaded
def _holds(t: str) -> set:
    from .jobinputs import HOLDS
    return set(HOLDS.get(t, ()))


_PART = re.compile(r"\.tmp\d+_\d+\.[^.]+$")


def _files(prj, sub: str, ext: tuple) -> list:
    d = os.path.join(prj.root, sub)
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return []
    out = []
    for n in names:
        p = os.path.join(d, n)
        if not n.lower().endswith(ext) or _PART.search(n):     # (a file being written: maputil.write_mrc's temporary)
            continue
        try:
            if os.path.isfile(p):
                out.append(dict(path=f"{sub}/{n}", name=n, size=os.path.getsize(p)))
        except OSError:                                         # (renamed or removed meanwhile)
            continue
    return out


def sources(prj) -> dict:
    """Models and maps the Studio can load: finished jobs holding one (from the catalog rows: no job folder is read)
    and files in models/, uploads/, studio/fetched/ and the maps and masks the Studio made (studio/maps/, studio/masks/:
    studio_maps); saved scenes."""
    rows = prj.jobs()
    models, maps, placements = [], [], []
    for r in rows.itertuples():
        if r.status != "finished":
            continue
        if r.type == PLACEMENT_TYPE:
            placements.append(dict(job=int(r.id), name=str(r.name), type=str(r.type), label=str(r.label or "")))
            continue
        h = _holds(r.type)
        params = {}
        if r.type == "ImportMap":
            try:
                params = json.loads(r.params or "{}")
            except ValueError:
                params = {}
        e = dict(job=int(r.id), name=str(r.name), type=str(r.type), label=str(r.label or ""))
        if r.type in MODEL_TYPES or "model" in h and (r.type != "ImportMap" or params.get("pdb_id")):
            models.append(e)
        if "map" in h:
            maps.append(e)
    files_m = _files(prj, "models", MODEL_EXT) + _files(prj, "uploads", MODEL_EXT)
    from .studio_maps import MAPS, MASKS
    files_v = _files(prj, FETCHED, MAP_EXT) + _files(prj, "uploads", MAP_EXT) + _files(prj, MAPS, MAP_EXT) \
        + _files(prj, MASKS, MAP_EXT)
    return dict(models=models, maps=maps, placements=placements, model_files=files_m, map_files=files_v,
                scenes=scenes(prj), alignments=alignments(prj), scripts=_scripts(prj))


def _scripts(prj) -> list:
    from . import studio_script                       # (command scripts in studio/: the Scenes tab lists them)
    return studio_script.listing(prj.root)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def claim_upload(d: str, name: str, tmp: str, sha: str) -> tuple:
    """A received file (tmp, its sha256) into folder d under name, never over another file: a file of that name (or
    name_2, name_3 ...) with the same bytes is reused (tmp dropped), else the first free name is claimed (O_EXCL, so two
    uploads at once never take the same one) and tmp moved onto it. Returns (path, reused)."""
    stem, ext = os.path.splitext(name)
    size = os.path.getsize(tmp)
    for k in range(1, 10000):
        p = os.path.join(d, name if k == 1 else f"{stem}_{k}{ext}")
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if not os.path.islink(p) and os.path.isfile(p) and os.path.getsize(p) == size and _sha256(p) == sha:
                os.remove(tmp)
                return p, True
            continue
        os.close(fd)
        pathmap.replace(tmp, p)
        return p, False
    raise ValueError(f"{name}: no free name in uploads/")


def project_name(prj) -> str:
    """The project's name (project.json), else its folder's."""
    try:
        with open(os.path.join(prj.root, "project.json"), encoding="utf-8") as fh:
            n = json.load(fh).get("name")
        if n:
            return str(n)
    except (OSError, ValueError):
        pass
    return os.path.basename(prj.root.rstrip(os.sep))


# ---------------------------------------------------------------------------------------------- fetching
def _contour_file(path: str) -> str:
    return os.path.splitext(path)[0] + ".json"


def fetch(prj, pdb: str = "", emdb: str = "", with_map: bool = False, log=print, assembly: str = "",
          emdb_file: str = "") -> dict:
    """A PDB / AlphaFold DB model into models/ and / or an EMDB map into studio/fetched/ (once: a file already there
    is used). with_map: also the EMDB map the PDB entry names as its associated volume. assembly: the model drawn as
    that biological assembly (its copies generated from the deposited file's operators: object key assembly; a file
    without that assembly: RCSB's assembly file instead). emdb_file: which of the EMDB entry's maps (voltools.emdb_files
    keys: primary - the default -, half1, half2, additionalN, maskN). Returns the objects to add: {objects: [{model:
    {path}} | {map: {path}, level}], notes}."""
    from . import modelval as mv
    objs, notes = [], []
    pdb, emdb = str(pdb or "").strip(), str(emdb or "").strip().upper().replace("EMD-", "").replace("EMD_", "")
    if not pdb and not emdb:
        raise ValueError("give a PDB id (e.g. 7A4M), an AlphaFold DB id (AF-P00722-F1) or an EMDB id (e.g. 11638)")
    if pdb and not (mv.is_pdb_id(pdb) or mv.is_alphafold_id(pdb)):        # (every id checked before any download)
        raise ValueError(f"{pdb!r} is not a PDB id (e.g. 7A4M) or an AlphaFold DB id (AF-P00722-F1)")
    if emdb and not re.fullmatch(r"\d{3,6}", emdb):
        raise ValueError(f"EMDB id {emdb!r}: expected digits (e.g. 11638 or EMD-11638)")
    key = emdb_file_key(emdb_file)
    if pdb:
        path = mv.model_source(prj, pdb, log=log)
        objs.append(dict(model=dict(path=prj.rel(path)), name=pdb.upper()))
        a = str(assembly or "").strip()
        if a and a.lower() not in ("0", "asymmetric", "deposited", "none"):
            if mv.is_alphafold_id(pdb):
                raise ValueError(f"{pdb}: a prediction has no biological assemblies")
            from .studio_symmetry import list_assemblies
            have = [x["id"] for x in list_assemblies(path)]
            if a in have:
                objs[-1]["assembly"] = a
            else:                                        # (the file names no such assembly: RCSB's own file of it)
                p2 = mv.model_source(prj, pdb, assembly=a, log=log)
                objs[-1] = dict(model=dict(path=prj.rel(p2)), name=f"{pdb.upper()} assembly {a}")
                notes.append(f"{pdb.upper()}: the deposited file names no assembly {a} (its assemblies: "
                             f"{', '.join(have) or 'none'}); RCSB's assembly file opened instead")
        if mv.is_alphafold_id(pdb):                      # (a prediction: by pLDDT, its PAE beside it - studio_attr)
            from .studio_attr import fetch_pae
            objs[-1].update(color_by="attribute", attribute="plddt")
            if not fetch_pae(path, pdb.upper(), log=log):
                notes.append(f"{pdb.upper()}: no PAE in the AlphaFold DB (no PAE domains)")
        if with_map and not emdb:
            if mv.is_alphafold_id(pdb):
                notes.append(f"{pdb}: a prediction has no map")
            else:
                from .importmap import pdb_entry_maps
                e = pdb_entry_maps(pdb)
                if e.get("emdb_id"):
                    emdb = e["emdb_id"]
                    if e.get("others"):
                        notes.append(f"{pdb.upper()} names further EMDB maps ({', '.join('EMD-' + o for o in e['others'])})"
                                     f": EMD-{emdb}, its associated volume, loaded")
                else:
                    notes.append(f"{pdb.upper()} names no EMDB map ({e.get('method') or 'not an EM entry'})")
    if emdb and key != "primary":
        objs.append(_fetch_other(prj, emdb, key, log))
    elif emdb:
        d = os.path.join(prj.root, FETCHED)
        path = os.path.join(d, f"emd_{emdb}.mrc")
        if not valid_map(path):                          # (none yet, or a truncated one: fetched again)
            _fetch_map(emdb, d, path, log)
        cf = _contour_file(path)
        level = None
        if os.path.isfile(cf):
            try:
                with open(cf, encoding="utf-8") as fh:
                    level = json.load(fh).get("contour")
            except (OSError, ValueError):
                level = None
        else:
            from .importmap import emdb_contour
            level = emdb_contour(emdb)
            from .project import put_json
            put_json(cf, dict(emdb_id=emdb, contour=level))
        o = dict(map=dict(path=prj.rel(path)), name=f"EMD-{emdb}")
        if level is not None:
            o["level"] = float(level)
        objs.append(o)
    return dict(objects=objs, notes=notes)


EMDB_FILE_NAMES = {"half": ("half_map_{n}", "half map {n}"), "additional": ("additional_{n}", "additional map {n}"),
                   "mask": ("msk_{n}", "mask {n}")}


def emdb_file_key(v) -> str:
    """'half1', 'half 1', 'Additional 2', 'mask1', '' -> the listing's key (voltools.emdb_files: primary, half1, half2,
    additionalN, maskN); anything else refused."""
    from .voltools import EMDB_FILE_KEY
    k = re.sub(r"[\s_-]+", "", str(v or "primary").lower()).replace("halfmap", "half").replace("map", "") or "primary"
    k = {"main": "primary", "": "primary", "additional": "additional1", "mask": "mask1", "sharpened": "additional1"}.get(k, k)
    if not EMDB_FILE_KEY.match(k):
        raise ValueError(f"EMDB map {v!r}: primary, half1, half2, additional N or mask N")
    return k


def emdb_listing(emdb: str, log=print) -> dict:
    """An EMDB entry's map files for the Open card (voltools.emdb_files: key, kind, name, bytes, label, ...)."""
    from . import voltools
    e = str(emdb or "").strip().upper().replace("EMD-", "").replace("EMD_", "")
    if not re.fullmatch(r"\d{3,6}", e):
        raise ValueError(f"EMDB id {emdb!r}: expected digits (e.g. 11638 or EMD-11638)")
    return voltools.emdb_files(e, log=log)


def _fetch_other(prj, emdb: str, key: str, log) -> dict:
    """A half map, additional map or mask of EMD-<emdb> into studio/fetched/emd_<id>_<half_map_1 | additional_2 |
    msk_1>.mrc (once), with its contour from the EMDB (an additional map's; a mask: 0.5) beside it. -> the map object."""
    import shutil
    import tempfile
    from . import voltools
    kind, n = re.match(r"^([a-z]+)(\d+)$", key).groups()
    stem, label = (x.format(n=int(n)) for x in EMDB_FILE_NAMES[kind])
    d = os.path.join(prj.root, FETCHED)
    path = os.path.join(d, f"emd_{emdb}_{stem}.mrc")
    cf = _contour_file(path)
    if not valid_map(path):
        os.makedirs(d, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f".emd_{emdb}-", dir=d)
        try:
            got = os.path.join(tmp, os.path.basename(path))
            r = voltools.fetch_emdb_file(emdb, key, got, log=log)
            if not valid_map(got):
                raise ValueError(f"EMD-{emdb}: the downloaded {label} is not a complete MRC file")
            pathmap.replace(got, path)
            level = r["file"].get("contour")
            if level is None and kind == "mask":
                level = 0.5
            with open(cf, "w", encoding="utf-8") as fh:
                json.dump(dict(emdb_id=emdb, file=key, name=r["file"]["name"], contour=level), fh)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    level = None
    try:
        with open(cf, encoding="utf-8") as fh:
            level = json.load(fh).get("contour")
    except (OSError, ValueError):
        level = None
    o = dict(map=dict(path=prj.rel(path)), name=f"EMD-{emdb} {label}")
    if level is not None:
        o["level"] = float(level)
    return o


def valid_map(path: str) -> bool:
    """An MRC map file whose size holds the data its header announces (an unpack that stopped half way does not)."""
    if not os.path.isfile(path):
        return False
    try:
        import mrcfile
        with mrcfile.open(path, permissive=True, header_only=True) as f:
            h = f.header
            n = int(h.nx) * int(h.ny) * int(h.nz)
            per = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 12: 2}.get(int(h.mode))
            ext = int(h.nsymbt)
        return bool(per) and n > 0 and os.path.getsize(path) >= 1024 + ext + n * per
    except Exception:                                   # noqa: BLE001 - not a map
        return False


def _fetch_map(emdb: str, d: str, path: str, log):
    """EMD-<emdb> downloaded and unpacked in a folder of its own, checked, then moved into place in one step: a
    failed or partial download never stands in for the map."""
    import shutil
    import tempfile
    from . import voltools
    os.makedirs(d, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".emd_{emdb}-", dir=d)
    try:
        voltools.fetch_emdb(emdb, tmp, halves=False, log=log)
        got = os.path.join(tmp, f"emd_{emdb}.mrc")
        if not valid_map(got):
            raise ValueError(f"EMD-{emdb}: the downloaded map is not a complete MRC file")
        pathmap.replace(got, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------- objects -> files
def model_path(prj, src: dict) -> tuple:
    """A model object's source -> (absolute path, the job holding it or None)."""
    from . import modelval as mv
    if src.get("pdb"):
        s = src["pdb"]
        p = os.path.join(prj.root, "models", f"{s.lower()}.cif")
        if not os.path.isfile(p):
            raise ValueError(f"{s}: not fetched yet (Studio: Load > Fetch, or studio.fetch(prj, pdb={s!r}))")
        return p, None
    if src.get("path"):
        p = _in(prj, src["path"])
        if p is None:
            raise ValueError(f"no model file {src['path']!r} in the project")
        return p, None
    from .jobinputs import parse_ref
    ref, _ = parse_ref(src["job"])
    try:
        job = prj.job(ref)
    except (KeyError, ValueError) as e:
        raise ValueError(f"no job {src['job']!r} in the project: {e}")
    p = mv.model_file(job)
    if not p:
        raise ValueError(f"{job.name} ({job.type}) holds no atomic model")
    return p, job


def map_entry(prj, src: dict) -> dict:
    """A map object's source -> view_api.resolve_map's dict (+ contour of a fetched EMDB map)."""
    from .view_api import resolve_map
    if src.get("emdb"):
        rel = f"{FETCHED}/emd_{src['emdb']}.mrc"
        if not _in(prj, rel):
            raise ValueError(f"EMD-{src['emdb']}: not fetched yet (Studio: Load > Fetch)")
        src = {"path": rel}
    m = resolve_map(prj, src)
    full = _in(prj, m["path"])
    cf = _contour_file(full) if full else ""
    if cf and os.path.isfile(cf) and m["path"].startswith(FETCHED + "/"):
        try:
            with open(cf, encoding="utf-8") as fh:
                m["contour"] = json.load(fh).get("contour")
        except (OSError, ValueError):
            pass
    if m.get("job"):
        try:
            j = prj.job(m["job"])
            c = (prj.summary_of(j.id) or {}).get("contour")
            if c is not None:
                m.setdefault("contour", c)
        except (KeyError, ValueError):
            pass
    return m


# ---------------------------------------------------------------------------------------------- the molecular surface
SURFACE_DEFAULTS = {"kind": "gaussian", "probe": 1.4, "per_chain": False}
SES_MAX_VOX = 224               # the excluded surface's grid at most (voxels across): one distance transform of it
SES_MIN_SPACING = 0.6           # A
# a surface's own grid spacing (molecular_surface.spacing, A): at most this many voxels across (the page draws 384 at
# most; the excluded surface's distance transform is the costly part). The surface's displacement as drawn (8 bits,
# trilinear), 1BRS, against a 0.2 A field: median / 95th percentile 0.151 / 0.493 A at the default 1 A, 0.076 / 0.248 at
# 0.7, 0.038 / 0.123 at 0.5, 0.017 / 0.058 at 0.35 (0.12, 0.22, 0.64, 1.5 s on the CPU)
FINE_MAX_VOX = 384
SES_FINE_MAX_VOX = 320


def surface_options(o) -> dict:
    """A scene's molecular_surface (viewspec) with its defaults: kind gaussian | ses, probe (A), per_chain."""
    out = dict(SURFACE_DEFAULTS)
    out.update({k: v for k, v in (o or {}).items() if k in out and v is not None})
    if (o or {}).get("spacing"):                   # (only when set: a surface without it keeps its key and grid)
        out["spacing"] = float(o["spacing"])
    return out


def surface_key(prj, paths: list, shown: list, spacing: float = 0.0, opts=None, transforms=None, states=None) -> str:
    h = hashlib.sha1()
    for k, (p, s) in enumerate(zip(paths, shown)):
        st = os.stat(p)
        h.update(f"{prj.rel(p)}|{st.st_mtime_ns}|{st.st_size}|{int(bool(s))};".encode())
        if transforms and transforms[k]:               # (a moved model, studio_align: an unmoved one keeps its key)
            h.update(json.dumps(transforms[k]).encode())
        if states and states[k] not in (None, 1):      # (another state of a multi-model file: state 1 keeps its key)
            h.update(f"state {states[k]};".encode())
    h.update(f"{spacing:.3f}|v1".encode())
    o = surface_options(opts)
    if o != SURFACE_DEFAULTS:                        # (the default surface keeps the key it always had)
        h.update(json.dumps(o, sort_keys=True).encode())
    return h.hexdigest()[:20]


def _grid(lo, hi, spacing: float, max_vox: int, min_spacing: float):
    """surface_map's cubic grid over a box: (n, spacing, origin x y z)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = float((hi - lo).max())
    sp = float(spacing) if spacing and spacing > 0 else max(min_spacing, span / max_vox)
    n = int(math.ceil(span / sp)) + 1
    n += n % 2
    return n, sp, (lo + hi) / 2 - (n // 2) * sp


def _splat(X, R, origin, shape, sp, kind: str, k: float):
    """One field over a (sub-)grid (shape z y x, origin x y z A of voxel 0): 'gaussian' = sum_i exp(-k ((d / R_i)^2 - 1))
    (interfacejob.surface_map's), 'sas' = max_i (R_i - d) (> 0 inside the balls)."""
    import torch
    nz, ny, nx = shape
    reach = 2.2 if kind == "gaussian" else 1.0
    w = int(math.ceil(reach * float(R.max()) / sp)) + (0 if kind == "gaussian" else 1)
    o = torch.arange(-w, w + 1)
    off = torch.stack(torch.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    fill = 0.0 if kind == "gaussian" else -1e3
    vol = torch.full((nz * ny * nx,), fill, dtype=torch.float32)
    Xg = torch.as_tensor((np.asarray(X) - origin) / sp, dtype=torch.float32)
    Rg = torch.as_tensor(np.asarray(R) / sp, dtype=torch.float32)
    lim = torch.tensor([nx, ny, nz])
    chunk = max(1, int(2e7 // len(off)))
    for a in range(0, len(Xg), chunk):
        x, r = Xg[a:a + chunk], Rg[a:a + chunk]
        g = torch.round(x).long()[:, None, :] + off[None]
        d2 = ((g.float() - x[:, None, :]) ** 2).sum(-1)
        ok = (g >= 0).all(-1) & (g < lim).all(-1)
        flat = (g[..., 2] * ny + g[..., 1]) * nx + g[..., 0]
        if kind == "gaussian":
            val = torch.exp(-k * (d2 / (r[:, None] ** 2) - 1))
            ok &= d2 <= (reach * r[:, None]) ** 2
            vol.index_add_(0, flat[ok], val[ok])
        else:
            val = (r[:, None] - torch.sqrt(d2)) * sp
            ok &= val > -sp * 1.5
            vol.scatter_reduce_(0, flat[ok], val[ok], reduce="amax")
    return vol.reshape(nz, ny, nx).numpy()


def _surface_field(X, R, origin, shape, sp, o) -> np.ndarray:
    """A group's surface as a field with the level SURFACE_LEVEL on (shape z y x): the Gaussian surface, or the solvent
    excluded surface of a probe (Connolly's: the points no probe ball outside the atoms' van der Waals balls reaches) as
    1 + its signed distance (A, -2 .. 3)."""
    from .interfacejob import SURFACE_K
    if o["kind"] == "gaussian":
        return _splat(X, R, origin, shape, sp, "gaussian", SURFACE_K)
    from scipy import ndimage
    p = float(o["probe"])
    sas = _splat(X, R + p, origin, shape, sp, "sas", 0.0) > 0
    d = ndimage.distance_transform_edt(sas, sampling=sp)
    return (SURFACE_LEVEL + np.clip(d - p, -2.0, 3.0)).astype(np.float32)


def surface(prj, cache: str, paths: list, shown: list, spacing: float = 0.0, opts=None, transforms=None, states=None) -> dict:
    """The molecular surface of the models `shown` on a grid around ALL models (so the trace's grid stays when a
    model's surface is switched on or off): cache/<key>/surface.mrc + grid.json {apix, origin, n}. Cached.
    transforms: per model its object's transform (studio_align: 12 numbers) or None."""
    from . import interfaces as ifc
    from .importmap import _write
    from .interfacejob import surface_map
    from .studio_align import moved
    transforms = list(transforms or [None] * len(paths))
    states = [k if isinstance(k, int) and k > 1 else 1 for k in (states or [1] * len(paths))]
    o = surface_options(opts)
    key = surface_key(prj, paths, shown, spacing, o, transforms, states)
    d = os.path.join(cache, key)
    gp, sp = os.path.join(d, "grid.json"), os.path.join(d, "surface.mrc")
    with _surf_lock:
        rels = [[prj.rel(p), bool(s)] + ([T] if T or k > 1 else []) + ([k] if k > 1 else [])
                for p, s, T, k in zip(paths, shown, transforms, states)]
        if os.path.isfile(gp) and os.path.isfile(sp):
            with open(gp, encoding="utf-8") as fh:
                g = json.load(fh)
            if "models" not in g:                     # (a surface cached before the Coulombic colouring: its models added)
                g["models"] = rels
                with open(gp + ".part", "w", encoding="utf-8") as fh:
                    json.dump(g, fh)
                pathmap.replace(gp + ".part", gp)
            return dict(g, key=key, path=sp)
        t0 = time.perf_counter()
        allx, rad, show, grp = [], [], [], []
        for k, (p, s) in enumerate(zip(paths, shown)):
            A = ifc.Atoms(moved(model_at(p, states[k]), transforms[k]), "merge")
            hv = A.heavy & ~A.water
            allx.append(A.xyz[hv])
            rad.append(A.radius[hv])
            show.append(np.full(int(hv.sum()), bool(s)))
            grp.append(np.char.add(f"{k}|", A.chain[hv].astype(str)))
        X, R, S, Gp = np.concatenate(allx), np.concatenate(rad), np.concatenate(show), np.concatenate(grp)
        if not len(X):
            raise ValueError("the models have no atoms")
        if not S.any():
            S[:] = True
        # the grid around every model (its margin from the largest atom of all: the same grid whichever are shown)
        pad = 2.2 * float(R.max()) + 2
        if o.get("spacing"):                        # (its own spacing, kept to the voxels the page draws)
            span = float((X.max(0) - X.min(0)).max()) + 2 * pad
            spacing = max(float(o["spacing"]), span / ((SES_FINE_MAX_VOX if o["kind"] == "ses" else FINE_MAX_VOX) - 3))   # (n: + 1, even)
        if o["kind"] == "gaussian" and not o["per_chain"]:
            vol, step2, origin = surface_map(X[S], R[S], spacing, dev="cpu", bounds=(X.min(0) - pad, X.max(0) + pad))
        else:
            vol, step2, origin = _surface_groups(X[S], R[S], Gp[S], X.min(0) - pad, X.max(0) + pad, spacing, o)
        os.makedirs(d, exist_ok=True)
        tmp = sp + ".part"
        _write(tmp, vol, step2, origin)
        pathmap.replace(tmp, sp)
        g = dict(apix=float(step2), origin=[float(x) for x in origin], n=int(vol.shape[0]), level=SURFACE_LEVEL,
                 seconds=round(time.perf_counter() - t0, 2), options=o, models=rels)
        with open(gp + ".part", "w", encoding="utf-8") as fh:
            json.dump(g, fh)
        pathmap.replace(gp + ".part", gp)
        return dict(g, key=key, path=sp)


EMPTY_SHOWN = 128               # an empty frame's volume: voxels across at most (the page fills it with its atoms'
                                # Gaussian surface - ssviewload.js occluder - for the view's occlusion and shadows)


_MAX_SURFACE_VOX = 320          # interfacejob.MAX_SURFACE_VOX (not imported: its module loads matplotlib; tests check)


def _ucodes(v):
    """Strings -> (codes, distinct values stripped and upper case): a hash table over the atoms, the string work on
    the distinct values alone (np.char over every atom of a capsid took seconds)."""
    import pandas as pd
    codes, u = pd.factorize(np.asarray(v).astype(str), sort=False)
    return codes.astype(np.int64), np.char.upper(np.char.strip(np.asarray(u).astype(str)))


def _radii(el, nm, rn) -> np.ndarray:
    """interfaces.surface_radius per atom (element, name, residue: each (codes, distinct upper-case values) of
    _ucodes), once per distinct triple."""
    from .interfaces import surface_radius
    (ec, eu), (nc, nu), (rc, ru) = el, nm, rn
    key = (ec * len(nu) + nc) * len(ru) + rc
    u, inv = np.unique(key, return_inverse=True)
    per = np.array([float(surface_radius(str(eu[k // (len(nu) * len(ru))]), str(nu[(k // len(ru)) % len(nu)]), str(ru[k % len(ru)])))
                    for k in u.tolist()], np.float64)
    return per[inv.reshape(-1)]


def empty_grid(prj, cache: str, paths: list, transforms=None, states=None, opts=None) -> dict:
    """The grid `surface` would make around ALL models, without the surface: the frame of a scene of models with no
    surface shown. The hidden surface of every atom was made before (9.5 s of a ribosome's 11-s open, 31 s of a
    capsid's); the page now makes the coarse surface its occlusion and shadows need from the atoms it has (ssviewload.js
    occluder), so it follows them as they move. The same apix, origin and n as that surface (a surface switched on later
    keeps the trace's grid); cache/<key>/empty.json. key: not a surface's."""
    from .interfaces import WATERS, select_altlocs
    from .studio_align import moved
    transforms = list(transforms or [None] * len(paths))
    states = [k if isinstance(k, int) and k > 1 else 1 for k in (states or [1] * len(paths))]
    o = surface_options(opts)
    key = hashlib.sha1(("empty|" + surface_key(prj, paths, [False] * len(paths), 0.0, o, transforms, states)).encode()).hexdigest()[:20]
    d = os.path.join(cache, key)
    gp = os.path.join(d, "empty.json")
    if os.path.isfile(gp):
        try:
            with open(gp, encoding="utf-8") as fh:
                return dict(json.load(fh), key=key)
        except (OSError, ValueError):
            pass
    t0 = time.perf_counter()
    Xs, Rs = [], []
    for k, p in enumerate(paths):                  # (interfaces.Atoms' atoms: one conformer, heavy, no water)
        m = moved(model_at(p, states[k]), transforms[k])
        el, rn = _ucodes(m.element), _ucodes(m.resname)
        keep = select_altlocs(m) & ~np.isin(el[1], ("H", "D"))[el[0]] & ~np.isin(rn[1], list(WATERS))[rn[0]]
        if not keep.any():
            continue
        nm = _ucodes(m.name)
        Xs.append(np.asarray(m.xyz, np.float64)[keep])
        Rs.append(_radii(*((c[keep], u) for c, u in (el, nm, rn))))
    if not Xs:
        raise ValueError("the models have no atoms")
    X, R = np.concatenate(Xs), np.concatenate(Rs)
    lo, hi = X.min(0), X.max(0)
    pad = 2.2 * float(R.max()) + 2
    if o.get("spacing"):                        # (surface's own sums, in its order: the same voxel count)
        span = float((hi - lo).max()) + 2 * pad
        spacing = max(float(o["spacing"]), span / ((SES_FINE_MAX_VOX if o["kind"] == "ses" else FINE_MAX_VOX) - 3))
    else:
        spacing = 0.0
    lo, hi = lo - pad, hi + pad
    if o["kind"] == "gaussian" and not o["per_chain"]:     # (interfacejob.surface_map's grid)
        span = float((hi - lo).max())
        sp = float(spacing) if spacing > 0 else max(1.0, span / _MAX_SURFACE_VOX)
        n = int(math.ceil(span / sp)) + 1
        n += n % 2
        origin = (lo + hi) / 2 - (n // 2) * sp
    elif o["kind"] == "gaussian":
        n, sp, origin = _grid(lo, hi, spacing, 320, 1.0)
    else:
        n, sp, origin = _grid(lo, hi, spacing, SES_MAX_VOX, SES_MIN_SPACING)
    os.makedirs(d, exist_ok=True)
    tag = f"{os.getpid()}.{threading.get_ident()}.part"           # (two resolves at once: each its own file)
    g = dict(apix=float(sp), origin=[float(x) for x in origin], n=int(n), level=SURFACE_LEVEL, empty=True,
             seconds=round(time.perf_counter() - t0, 2))
    tmp = f"{gp}.{tag}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(g, fh)
    pathmap.replace(tmp, gp)
    return dict(g, key=key)


def empty_file(cache: str, key: str) -> str | None:
    if not re.fullmatch(r"[0-9a-f]{20}", str(key)):
        return None
    p = os.path.join(cache, key, "empty.json")
    return p if os.path.isfile(p) else None


def empty_payload(path: str, size: int = 256) -> bytes:
    """The viewer's payload (gallery.volume_payload's layout) of an empty frame: zeros on a grid of at most EMPTY_SHOWN
    (and size) voxels across whose header puts it on the frame's whole grid (box, crop and file pixel size the grid's),
    so the trace's voxels map to the box as they would on the surface's grid; the page fills it (ssviewload.js
    occluder). Values 0 .. 2 x the surface's level."""
    import struct
    with open(path, encoding="utf-8") as fh:
        g = json.load(fh)
    n, apix = int(g["n"]), float(g["apix"])
    m = max(2, min(EMPTY_SHOWN, int(size), n))
    head = dict(shape=[m, m, m], apix=apix * n / m, apix_file=apix, box=n, crop=n, crop_start=[0, 0, 0],
                crop_size=[n, n, n], min=0.0, max=2.0 * SURFACE_LEVEL, levels={"clean": SURFACE_LEVEL},
                level=SURFACE_LEVEL, name="empty", dust=False, smooth_a=0,
                frame=dict(rule="box", box_a=round(n * apix, 1), shown_a=round(n * apix, 1)),
                origin=[round(float(x), 4) for x in g["origin"]], empty=True)
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h + bytes(m * m * m)


def _surface_groups(X, R, G, lo, hi, spacing, o):
    """The surface of atoms X (radii R) on surface_map's grid over (lo, hi), per chain (G: model|chain per atom) as the
    union of each chain's own surface (the largest field), else of all atoms together."""
    if o["kind"] == "gaussian":
        n, sp, origin = _grid(lo, hi, spacing, 320, 1.0)           # (interfacejob.MAX_SURFACE_VOX, its spacing)
        bg = 0.0
    else:
        n, sp, origin = _grid(lo, hi, spacing, SES_MAX_VOX, SES_MIN_SPACING)
        bg = SURFACE_LEVEL - 2.0
    vol = np.full((n, n, n), bg, np.float32)
    groups = [np.ones(len(X), bool)] if not o["per_chain"] else [G == g for g in dict.fromkeys(G.tolist())]
    reach = (2.2 * float(R.max()) if o["kind"] == "gaussian" else float(R.max()) + 2 * float(o["probe"]) + 3.5) + 2 * sp
    for sel in groups:
        x, r = X[sel], R[sel]
        a = np.maximum(np.floor((x.min(0) - reach - origin) / sp).astype(int), 0)            # (x, y, z) voxels
        b = np.minimum(np.ceil((x.max(0) + reach - origin) / sp).astype(int) + 1, n)
        sub = _surface_field(x, r, origin + a * sp, (b[2] - a[2], b[1] - a[1], b[0] - a[0]), sp, o)
        view = vol[a[2]:b[2], a[1]:b[1], a[0]:b[0]]
        np.maximum(view, sub, out=view)
    return vol, sp, origin


def surface_file(cache: str, key: str) -> str | None:
    if not re.fullmatch(r"[0-9a-f]{20}", str(key)):
        return None
    p = os.path.join(cache, key, "surface.mrc")
    return p if os.path.isfile(p) else None


BFAC_MAX = 33000.0              # the display filter's largest B (A^2): sharpen 1000 + a blur of 20 A (8 pi^2 400 = 31,583)
OVERLAY_MAX = 256 ** 3          # an overlay map's samples at most (the drawn map's shown grid)


MAX_OVERLAYS = 4               # maps drawn as meshes besides the drawn one (resolve: frame overlays)


def overlay_payload(path: str, frame_path: str, crop_start, crop_size, shape, filt=None) -> bytes:
    """Another map of a scene on the drawn map's shown grid (the viewer's payload of frame_path: crop_start, crop_size
    (z, y, x, voxels of its file) and shape), for the page's mesh of it (studioscene.js overlays): sampled where each
    shown voxel's centre is in A (both files' origins and pixel sizes; trilinear, 0 outside the other map), as 8-bit
    values over [min, max] with the map's suggested levels (gallery._noise_levels, its box corners' noise) and the map file's
    standard deviation and mean (sd, mean: gallery.map_sd - the unit of a level in sd).
    Same binary form as gallery.volume_payload (header length, JSON header, uint8 voxels). filt: as volume_payload's."""
    import json
    import struct
    from scipy import ndimage
    from . import gallery
    from .maputil import mrc_origin
    cs, cz = [float(x) for x in crop_start], [float(x) for x in crop_size]
    if not all(np.isfinite(x) for x in [*cs, *cz, *[float(y) for y in shape]]):
        raise ValueError("overlay: shape, crop_start and crop_size are finite numbers")
    sh = [int(x) for x in shape]
    if len(sh) != 3 or len(cs) != 3 or len(cz) != 3 or min(sh) < 2 or np.prod(sh) > OVERLAY_MAX or min(cz) <= 0:
        raise ValueError("overlay: shape, crop_start and crop_size are three numbers each (the drawn map's grid)")
    v, apix = gallery.read_mrc(path)
    mean_f, sd_f = gallery.map_sd(v)            # the map file's own (before a display filter, the resampling, the 8 bits)
    if filt and any(filt):
        v = gallery.display_filter(v, apix, *filt)
    with __import__("mrcfile").open(frame_path, header_only=True, permissive=True) as fh:
        fapix = float(fh.voxel_size.x)
    fo, oo = np.array(mrc_origin(frame_path, fapix)), np.array(mrc_origin(path, apix))     # x, y, z
    axes = []
    for a in range(3):                          # z, y, x: the shown voxel's centre in the other map's voxels
        j = np.arange(sh[a], dtype=np.float64)
        f = cs[a] + (j + 0.5) * cz[a] / sh[a] - 0.5
        xa = 2 - a
        axes.append((fo[xa] + f * fapix - oo[xa]) / apix)
    zz, yy, xx = np.meshgrid(*axes, indexing="ij")
    s = ndimage.map_coordinates(v, [zz, yy, xx], order=1, mode="constant", cval=0.0).astype(np.float32)
    kk = max(4, int(min(v.shape) // 8))
    noise = np.concatenate([v[z:z + kk if z == 0 else None, y:y + kk if y == 0 else None,
                              x:x + kk if x == 0 else None].ravel() for z in (0, -kk) for y in (0, -kk) for x in (0, -kk)])
    peak = float(np.percentile(s, 99.9))
    levels, default, _ = gallery._noise_levels(noise, peak, None)
    lo, hi = float(min(np.percentile(s, 1), 0.0)), float(np.percentile(s, 99.995))
    q = (np.clip((s - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
    head = dict(shape=sh, min=lo, max=hi, levels=levels, level=float(levels[default]), name=os.path.basename(path),
                sd=sd_f, mean=mean_f, apix_file=apix,
                inside=bool(np.any(s != 0)))
    if filt and any(filt):
        head["filter"] = dict(bfactor=float(filt[0] or 0.0), lowpass_a=float(filt[1] or 0.0))
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h + q.tobytes(order="C")


COULOMBIC_CELLS = 128           # the potential's grid across the surface's box at most (cells)


def coulombic_grid(prj, cache: str, key: str) -> dict:
    """The Coulombic potential (kT/e, molcolor.coulombic) over a resolved scene's molecular surface (frame key): from
    the formal charges of the models whose surface is shown, at points 1.4 A outside the surface, on a grid of at most
    COULOMBIC_CELLS across the surface's box (cells away from the surface: their nearest surface cell's value). Cached
    beside the surface. {size: [x, y, z], values: int16 bytes (0.01 kT/e, z y x), lo, hi (kT/e of the surface cells),
    charges: number of charged atoms, net: their sum}."""
    import mrcfile
    from . import interfaces as ifc
    from . import molcolor
    p = surface_file(cache, key)
    if p is None:
        raise ValueError("no such surface: resolve the scene first")
    d = os.path.dirname(p)
    cp, mp = os.path.join(d, "coulombic_v4.npy"), os.path.join(d, "coulombic_v4.json")
    if os.path.isfile(cp) and os.path.isfile(mp):
        with open(mp, encoding="utf-8") as fh:
            meta = json.load(fh)
        return dict(meta, values=np.load(cp))
    with open(os.path.join(d, "grid.json"), encoding="utf-8") as fh:
        g = json.load(fh)
    if "models" not in g:
        raise ValueError("this surface predates the Coulombic colouring: change the scene once to remake it")
    t0 = time.perf_counter()
    xs, qs = [], []
    shown = [x for x in g["models"] if x[1]] or g["models"]
    from .studio_align import moved
    for rel, _, *T in shown:
        full = _in(prj, rel)
        if full is None:
            raise ValueError(f"the model {rel} is gone from the project")
        A = ifc.Atoms(moved(model_at(full, T[1] if len(T) > 1 else 1), T[0] if T else None), "merge")
        keep = A.heavy & ~A.water
        # charges from every atom (an N-terminus's H1-H3 count), then the heavy, non-water ones (the charge is on N)
        q = molcolor.formal_charges(A.res, A.name, A.chain, A.seq, xyz=A.xyz)[keep]
        xs.append(A.xyz[keep])
        qs.append(q)
    X, Q = np.concatenate(xs), np.concatenate(qs)
    with mrcfile.open(p, permissive=True) as fh:
        vol = np.asarray(fh.data, np.float32)
    shell, pts = molcolor.surface_points(vol, g.get("level", SURFACE_LEVEL), g["apix"], g["origin"], COULOMBIC_CELLS)
    del vol                                          # (the density is not needed for the sum)
    phi = molcolor.coulombic(pts, X, Q)
    grid = molcolor.fill_nearest(shell, phi)
    vals = np.clip(np.round(grid * 100), -32000, 32000).astype(np.int16)
    meta = dict(size=[int(shell.shape[2]), int(shell.shape[1]), int(shell.shape[0])], scale=0.01,
                lo=round(float(phi.min()), 2) if len(phi) else 0.0, hi=round(float(phi.max()), 2) if len(phi) else 0.0,
                charges=int((np.abs(Q) > 0).sum()), net=round(float(Q.sum()), 2), points=int(len(pts)),
                seconds=round(time.perf_counter() - t0, 2), units="kT/e at 298 K",
                method="Coulomb's law, distance-dependent dielectric 4r, formal charges, 1.4 A outside the surface")
    np.save(cp + ".part.npy", vals)
    pathmap.replace(cp + ".part.npy", cp)
    with open(mp + ".part", "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    pathmap.replace(mp + ".part", mp)
    return dict(meta, values=vals)


ALIGNMENTS = "studio/alignments"


def save_alignment(prj, name: str, text: str, fmt: str | None = None) -> dict:
    """An alignment (FASTA, A3M, Stockholm or Clustal text) checked and kept as studio/alignments/<name>.fasta (aligned FASTA,
    A3M insertions dropped): the conservation colouring's input. Returns its summary."""
    from . import molcolor
    n = str(name or "").strip()
    n = re.sub(r"\.(fasta|fa|faa|fas|a3m|sto|stockholm|stk|aln|clustal|clw|txt)$", "", n, flags=re.I)
    if not NAME.match(n) or ".." in n:
        raise ValueError(f"alignment name {name!r}: letters, digits, space, '.', '_' and '-' (up to 80)")
    fmt, rows = molcolor.parse_alignment(str(text or ""), fmt or None)
    for x in (os.path.join(prj.root, STUDIO), os.path.join(prj.root, ALIGNMENTS)):
        if os.path.islink(x):
            raise ValueError(f"{prj.rel(x)} is a link: alignments are kept only in the project's own folder")
    d = os.path.join(prj.root, ALIGNMENTS)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, n + ".fasta")
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=".aln-", suffix=".part", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for nm, sq in rows:
                fh.write(f">{nm}\n{sq}\n")
        pathmap.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    rev = hashlib.sha1("".join(f">{nm}\n{sq}\n" for nm, sq in rows).encode()).hexdigest()[:12]
    return dict(alignment_summary(rows), name=n, path=prj.rel(p), format=fmt, revision=rev)


def alignment_summary(rows) -> dict:
    ref = rows[0][1]
    return dict(sequences=len(rows), columns=len(ref), reference=rows[0][0], reference_length=len(ref.replace("-", "")))


_alns = _LRU(4, 2_000_000, lambda v: len(v[0]) * len(v[0][0][1]) if v[0] else 1)


def alignment(prj, name: str, nucleic: bool | None = None):
    """A saved alignment -> (rows, column conservation read as nucleic acids or protein: nucleic None = by its letters).
    Cached by the file's contents (each alphabet's conservation made when first asked): a file's time and size miss an
    alignment saved again with the same size within one tick of a coarse file system clock."""
    from . import molcolor
    n = str(name or "").strip()
    if not NAME.match(n) or ".." in n:
        raise ValueError(f"alignment name {name!r} is not valid")
    p = os.path.join(prj.root, ALIGNMENTS, n + ".fasta")
    if not os.path.isfile(p):
        raise ValueError(f"no alignment {n!r} (paste or upload it in the object's colour settings)")
    with open(p, "rb") as fh:
        raw = fh.read()

    def make():
        _, rows = molcolor.parse_alignment(raw.decode("utf-8"), "fasta")
        return rows, {}
    rows, cons = _alns.get((os.path.abspath(p), hashlib.sha1(raw).hexdigest()), make)
    nuc = molcolor.is_nucleic(rows) if nucleic is None else bool(nucleic)
    if nuc not in cons:
        cons[nuc] = molcolor.column_conservation(rows, nucleic=nuc)
    return rows, cons[nuc]


def alignments(prj) -> list:
    d = os.path.join(prj.root, ALIGNMENTS)
    try:
        names = sorted(f for f in os.listdir(d) if f.endswith(".fasta"))
    except OSError:
        return []
    return [dict(name=f[:-6], path=f"{ALIGNMENTS}/{f}") for f in names]


def chain_conservation(prj, R: dict, name: str, warn: list, label: str) -> list:
    """Per residue of one model's trace (R: its residues), the conservation of its alignment column: each protein /
    nucleic chain's sequence aligned to the alignment's first row. Chains that do not match (under 30 % identical or
    under 10 residues aligned) get none, with a warning."""
    from . import molcolor
    rows, _ = alignment(prj, name)
    out = [None] * len(R["key"])
    by = OrderedDict()
    for r, (c, nm) in enumerate(zip(R["chain"], R["name"])):
        one = molcolor.ONE.get(str(nm).upper())
        if one:
            by.setdefault(c, []).append((r, one))
    done = []
    for c, items in by.items():
        if len(items) < 5:
            continue
        seq = "".join(x for _, x in items)
        # the alphabet: by the alignment's letters, or a nucleic chain's when every letter could be a nucleotide
        chain_nucleic = all(str(R["name"][r]).upper() in molcolor.NUCLEIC for r, _ in items)
        nuc = molcolor.alphabet_of(rows, chain_nucleic)
        _, cons = alignment(prj, name, nuc)
        vals, ident, n = molcolor.residue_conservation(seq, rows, 0, cons, nucleic=nuc)
        if n < 10 or ident < 0.3:
            warn.append(f"conservation: {label} chain {c} does not match the alignment's first sequence "
                        f"({n} residues aligned, {100 * ident:.0f} % identical): left grey")
            continue
        for (r, _), v in zip(items, vals):
            out[r] = None if not np.isfinite(v) else round(float(v), 3)
        done.append(f"{c} ({100 * ident:.0f} %)")
    if not done:
        warn.append(f"conservation: no chain of {label} matches the alignment {name!r}")
    return out


# ---------------------------------------------------------------------------------------------- the joined trace
def _entities(chains: list, names: list, kinds: list) -> list:
    """An entity number per residue: chains with the same polymer sequence share one; a ligand / ion its name."""
    seq = OrderedDict()
    for c, n, k in zip(chains, names, kinds):
        if k in ("protein", "nucleic"):
            seq.setdefault(c, []).append(n)
    ent, by = {}, {}
    for c, s in seq.items():
        ent[c] = by.setdefault(tuple(s), len(by) + 1)
    lig = {}
    out = []
    for c, n, k in zip(chains, names, kinds):
        if c in ent and k in ("protein", "nucleic"):
            out.append(ent[c])
        else:
            out.append(lig.setdefault(n, len(by) + 1 + len(lig)))
    return out


def _report_values(job) -> dict:
    """{residue key: (q, cc)} of a validation / refinement job's report.json, else {}."""
    if job is None:
        return {}
    rp = job.find("report.json")
    if not rp:
        return {}
    try:
        with open(rp, encoding="utf-8") as fh:
            rr = json.load(fh).get("residues") or {}
    except (OSError, ValueError):
        return {}
    keys = rr.get("key") or []
    q, cc = rr.get("q") or [None] * len(keys), rr.get("cc") or [None] * len(keys)
    return {k: (q[i] if i < len(q) else None, cc[i] if i < len(cc) else None) for i, k in enumerate(keys)}


def model_trace(m, apix: float, origin, map_rel: str, job=None) -> dict:
    """One model's trace on a grid (modelval.trace_dict) with atom names and per residue: name, B (mean of its atoms),
    entity, hydropathy, Q / CC (a job's report)."""
    from . import modelgeom
    from . import modelval as mv
    t = mv.trace_dict(m, apix, origin, map_rel)
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    sub = mv.subset(m, keep)
    rr = modelgeom.residues(sub)
    t["name"] = sub.name.astype(str).tolist()
    ar = rr["atom_res"]
    nres = len(rr["key"])
    bsum = np.bincount(ar, weights=np.asarray(sub.b, float), minlength=nres)
    cnt = np.maximum(np.bincount(ar, minlength=nres), 1)
    R = t["residues"]
    R["name"] = rr["name"].astype(str).tolist()
    R["num"] = rr["num"].astype(str).tolist()
    R["b"] = np.round(bsum / cnt, 2).tolist()
    R["entity"] = _entities(R["chain"], R["name"], rr["kind"].astype(str).tolist())
    R["hydro"] = [KYTE_DOOLITTLE.get(n) for n in R["name"]]
    from .molcolor import formal_charges
    q = formal_charges(m.resname, m.name, m.chain, m.resseq, xyz=m.xyz)[keep]     # (all atoms: H1-H3 count)
    R["charge"] = np.round(np.bincount(ar, weights=q, minlength=nres), 2).tolist()
    vals = _report_values(job)
    if vals:
        R["q"] = [vals.get(k, (None, None))[0] for k in R["key"]]
        R["cc"] = [vals.get(k, (None, None))[1] for k in R["key"]]
    return t


def join_traces(traces: list) -> tuple:
    """Traces of several models (same grid) -> one trace and per object its atom / residue ranges. A chain id an
    earlier object used gets the object's number (A, then A2): chains are where ribbons break and colours change."""
    out = None
    ranges, used = [], set()
    per_res = ("key", "chain", "name", "num", "b", "entity", "hydro", "charge", "cons", "q", "cc", "copy", "state")
    for k, t in enumerate(traces):
        if t is None:
            ranges.append(None)
            continue
        R = t["residues"]
        nres, na = len(R["key"]), t["n_atoms"]
        chains = list(R["chain"])
        mine = set(chains)
        if k and mine & used:
            chains = [c + str(k + 1) if c in used else c for c in chains]
        used |= set(chains)
        if out is None:
            out = dict(map=t["map"], apix=t["apix"], origin=t["origin"], n_atoms=0, xyz=[], element=[], name=[],
                       res=[], ca=[], bonds=[], residues={x: [] for x in per_res}, obj=[])
            out["residues"]["chain0"] = []
        a0, r0 = out["n_atoms"], len(out["residues"]["key"])
        out["xyz"] += t["xyz"]
        out["element"] += t["element"]
        out["name"] += t.get("name") or [""] * na
        out["res"] += [r + r0 for r in t["res"]]
        out["ca"] += [a + a0 for a in t["ca"]]
        out["bonds"] += [a + a0 for a in t["bonds"]]
        for x in per_res:
            v = chains if x == "chain" else R.get(x)
            out["residues"][x] += list(v) if v is not None else [None] * nres
        out["residues"]["chain0"] += list(R.get("chain0") or R["chain"])     # (an all-states trace: A for A-s2 too)
        out["obj"] += [k] * nres
        for g in t.get("instances") or []:           # (a model's copies: their sets moved to the joined trace's places)
            out.setdefault("instances", []).append(dict(g, res0=g["res0"] + r0, atom0=g["atom0"] + a0, object=k))
        out["n_atoms"] += na
        ranges.append(dict(object=k, atom0=a0, n_atoms=na, res0=r0, n_res=nres))
    if out is not None:
        out["residues"]["obj"] = out.pop("obj")
        for x in ("q", "cc", "cons", "copy", "state"):
            if not any(v is not None for v in out["residues"][x]):
                del out["residues"][x]
    return out, ranges


def state_voxels(st, m, apix: float, origin, transform=None) -> np.ndarray:
    """A file's states as trace coordinates: (S, heavy atoms, 3) in the frame's voxels (rounded as trace_dict rounds),
    each moved by the object's transform."""
    from .studio_align import as_matrix, is_identity
    heavy = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    X = st.xyz[:, heavy].astype(np.float64)
    if not is_identity(transform):
        R, t = as_matrix(transform)
        X = X @ R.T + t
    return np.round((X - np.asarray(origin, np.float64)) / apix, 2)


def states_trace(t: dict, V: np.ndarray) -> dict:
    """An all-states trace: the trace t of state 1 copied per state with that state's coordinates V (state_voxels):
    bonds, atom names and per-residue values once; chain A of state k named A-s<k> (where ribbons break and colours
    are keyed), chain0 A (selections take every state), residues tagged with their state."""
    S, na = V.shape[0], t["n_atoms"]
    R = t["residues"]
    nres = len(R["key"])
    out = dict(t, n_atoms=int(S * na), xyz=V.reshape(-1).tolist(), element=list(t["element"]) * S,
               name=list(t.get("name") or [""] * na) * S)
    res, ca, bonds = np.asarray(t["res"], np.int64), np.asarray(t["ca"], np.int64), np.asarray(t["bonds"], np.int64)
    out["res"] = np.concatenate([res + k * nres for k in range(S)]).tolist()
    out["ca"] = np.concatenate([ca + k * na for k in range(S)]).tolist()
    out["bonds"] = np.concatenate([bonds + k * na for k in range(S)]).tolist()
    out.pop("na_atoms", None)
    out.pop("na_names", None)
    per = {}
    for x, v in R.items():
        if x == "chain":
            per[x] = [c + (f"{STATE_CHAIN}{k + 1}" if k else "") for k in range(S) for c in v]
        elif x == "key":
            per[x] = [(c.split(":", 1)[0] + f"{STATE_CHAIN}{k + 1}:" + c.split(":", 1)[1]) if k else c for k in range(S) for c in v]
        else:
            per[x] = list(v) * S if v is not None else None
    per["chain0"] = list(R["chain"]) * S
    per["state"] = [k + 1 for k in range(S) for _ in range(nres)]
    out["residues"] = per
    return out


def copies_trace(m0, plan: list, apix: float, origin, map_rel: str, job=None, transform=None) -> dict:
    """The trace of an expanded model (studio_symmetry plan: copies of atoms of m0, each at R x + t) made from the
    traces of its distinct atom sets, copied per copy: bonds, per-residue values and atom names once per set (an
    icosahedral capsid traces its asymmetric unit once; bonds also for more than trace_dict's 120,000 atoms). Chains
    renamed by each copy's suffix (A -> A-11), residues tagged with their copy's number (copy)."""
    from . import modelval as mv
    from .studio_align import as_matrix, is_identity
    RT, tT = as_matrix(transform) if not is_identity(transform) else (None, None)
    org = np.asarray(origin, np.float64)
    base = {}
    xyz, el, nm, res, ca, bonds, per = [], [], [], [], [], [], {}
    groups = {}                                     # (atom set) -> instances: the copies of one set, as the first's moves
    keys = ("key", "chain", "name", "num", "b", "entity", "hydro", "charge", "q", "cc")
    na = nr = 0
    for c in plan:
        idx = c["atoms"]
        bk = (len(idx), hash(np.asarray(idx).tobytes()))
        if bk not in base:
            sub = mv.subset(m0, idx)
            t = model_trace(sub, apix, origin, map_rel, job)
            heavy = ~np.isin(np.asarray(sub.element).astype(str), ("H", "D"))
            base[bk] = (t, np.asarray(sub.xyz, np.float64)[heavy], np.asarray(t["res"]), np.asarray(t["ca"]),
                        np.asarray(t["bonds"]))
        t, X, r0, c0, b0 = base[bk]
        Y = X @ c["R"].T + c["t"]
        A_, b_ = c["R"], c["t"]
        if RT is not None:
            Y = Y @ RT.T + tT
            A_, b_ = RT @ A_, RT @ b_ + tT
        g = groups.setdefault(bk, dict(res0=nr, atom0=na, nres=len(t["residues"]["key"]), natoms=t["n_atoms"], base=(A_, b_), copies=[]))
        A0, t0 = g["base"]                          # (this copy's place as the base's moved: Y = A Yb + b, in the trace's voxels)
        A = A_ @ np.linalg.inv(A0)
        bA = b_ - A @ t0
        tv = (A @ org + bA - org) / apix
        g["copies"].append(dict(dres=nr - g["res0"], datom=na - g["atom0"],
                                m=[round(float(x), 7) for x in np.hstack([A, tv[:, None]]).ravel()]))
        xyz.append(np.round((Y - org) / apix, 2).reshape(-1))
        el += t["element"]
        nm += t.get("name") or [""] * t["n_atoms"]
        res.append(r0 + nr)
        ca.append(c0 + na)
        bonds.append(b0 + na)
        R = t["residues"]
        n = len(R["key"])
        suf = c["suffix"]
        for k in keys:
            v = R.get(k)
            if k == "chain" and suf:
                v = [x + "-" + suf for x in v]
            elif k == "key" and suf:
                v = [x.split(":", 1)[0] + "-" + suf + ":" + x.split(":", 1)[1] for x in v]
            per.setdefault(k, []).extend(v if v is not None else [None] * n)
        per.setdefault("copy", []).extend([int(c["n"])] * n)
        na += t["n_atoms"]
        nr += n
    first = next(iter(base.values()))[0]
    cat = lambda a: np.concatenate(a).astype(np.int64).tolist() if a else []    # noqa: E731
    out = dict(map=first["map"], apix=first["apix"], origin=first["origin"], n_atoms=int(na),
               xyz=np.concatenate(xyz).tolist() if xyz else [], element=el, name=nm, res=cat(res), ca=cat(ca),
               bonds=cat(bonds), residues={k: v for k, v in per.items() if k not in ("q", "cc") or any(x is not None for x in v)})
    # the copies as instances of their set's first copy (web/modelview.js draws a set's cartoon once, moved per copy):
    # [{res0, nres, atom0, natoms, copies: [{dres, datom, m: 12 numbers, R | t in voxels}]}], sets of 2 copies or more
    out["instances"] = [dict(res0=g["res0"], nres=g["nres"], atom0=g["atom0"], natoms=g["natoms"], copies=g["copies"])
                        for g in groups.values() if len(g["copies"]) > 1]
    return out


# ---------------------------------------------------------------------------------------------- object traces
# The page asks resolve for `binary` traces: each model object's trace in A (its file's frame; a copies or all-states
# trace with its transform applied, `moved`) made once, packed (pack_trace) into cache/traces/<key>.ctr and fetched by
# its key (studio_api /studio/trace): the page keeps them, joins them on the frame's grid and moves, hides and closes
# objects itself. The JSON trace (all models joined on the frame's grid) stays for other callers.
TRACE_VERSION = 1
TRACE_DIR = "traces"
_otraces = _LRU(8, 6_000_000, lambda t: int(t["n_atoms"]) + 1)       # key -> an object's trace in A (arrays)


def _job_stamp(job):
    if job is None:
        return None
    rp = job.find("report.json")
    try:
        return [job.name, os.stat(rp).st_mtime_ns if rp else None]
    except OSError:
        return [job.name, None]


def trace_key(*parts) -> str:
    return hashlib.sha1(json.dumps([TRACE_VERSION, *parts], default=str).encode()).hexdigest()[:20]


def _arrays(t: dict) -> dict:
    """A trace's per-atom lists as arrays (xyz float32 A, res / ca / bonds int32): what the cache keeps and packs."""
    out = {k: v for k, v in t.items() if k not in ("na_atoms", "na_names", "map", "apix", "origin")}
    out["xyz"] = np.asarray(t["xyz"], np.float32)
    for k in ("res", "ca", "bonds"):
        out[k] = np.asarray(t[k], np.int32)
    return out


def object_trace(cache: str, key: str, make) -> dict:
    """An object's trace in A by its key: made once (make() -> a trace dict in A), packed into the cache's folder (written
    again when that folder lost it or is another server's: the route reads the file)."""
    t = _otraces.get(key, lambda: _arrays(make()))
    d = os.path.join(cache, TRACE_DIR)
    p = os.path.join(d, key + ".ctr")
    if not os.path.isfile(p):
        os.makedirs(d, exist_ok=True)
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.part"
        with open(tmp, "wb") as fh:
            fh.write(gzip.compress(pack_trace(t), 1))
        pathmap.replace(tmp, p)
    return t


def trace_file(cache: str, key: str) -> str | None:
    if not re.fullmatch(r"[0-9a-f]{20}", str(key)):
        return None
    p = os.path.join(cache, TRACE_DIR, key + ".ctr")
    return p if os.path.isfile(p) else None


def _column(v, n: int, per_res: bool):
    """One column of a trace -> (dtype, array) or ('list' | 'dict', JSON) for pack_trace."""
    if isinstance(v, np.ndarray) and v.dtype.kind in "iuf":
        return ("f4", v.astype(np.float32)) if v.dtype.kind == "f" else ("i4", v.astype(np.int32))
    # (a residue's numbers in float64: the values the JSON trace gives, -3.9 not -3.9000000953)
    v = list(v)
    ts = set(map(type, v))                        # (the types once: a check per value took seconds of a capsid's columns)
    if v and all(issubclass(t, str) for t in ts):
        import pandas as pd                       # (factorize: a hash table in C - a dict per string took 3 s of a capsid)
        codes, u = pd.factorize(np.asarray(v, object), sort=False)
        if len(u) <= max(1, len(v) // 2) and len(u) < 65536:
            return "dict", ([str(x) for x in u], codes.astype(np.uint16))
        return "list", v
    num = (int, float, np.integer, np.floating)
    if all(t is type(None) or (issubclass(t, num) and not issubclass(t, (bool, np.bool_))) for t in ts):
        if all(issubclass(t, (int, np.integer)) for t in ts):
            return "i4", np.asarray(v, np.int32)
        a = np.asarray([np.nan if x is None else float(x) for x in v], np.float64 if per_res else np.float32)
        return ("fn8" if per_res else "fn"), a                                                  # (null: NaN)
    return "list", v


_DT = {"f4": "<f4", "fn": "<f4", "fn8": "<f8", "i4": "<i4", "u2": "<u2"}


def pack_trace(t: dict) -> bytes:
    """A trace (arrays from _arrays) as bytes: b"CTR1", the header's length (uint32), the header (JSON: n_atoms,
    columns [name, dtype, count, byte offset], dictionaries, lists, instances), then each column's values (8-byte
    aligned; little endian). Column names: xyz, res, ca, bonds, element, name, residues.<x>. dtypes: f4, i4, u2 (a
    dictionary's indices), fn (float32, NaN = null), fn8 (a residue's numbers: float64, NaN = null)."""
    import struct
    cols, blobs, dicts, lists, off = [], [], {}, {}, 0
    items = [(k, t[k], False) for k in ("xyz", "res", "ca", "bonds", "element", "name") if k in t]
    items += [("residues." + k, v, True) for k, v in t["residues"].items() if v is not None]
    for name, v, per_res in items:
        kind, a = _column(v, len(v), per_res)
        if kind == "list":
            lists[name] = a
            continue
        if kind == "dict":
            dicts[name] = a[0]
            a, kind = a[1], "u2"
        b = np.ascontiguousarray(a).astype(_DT[kind]).tobytes()
        cols.append([name, kind, int(len(a)), off])
        pad = (-len(b)) % 8
        blobs.append(b + bytes(pad))
        off += len(b) + pad
    head = dict(v=TRACE_VERSION, n_atoms=int(t["n_atoms"]), columns=cols, dicts=dicts, lists=lists,
                instances=t.get("instances") or None)
    h = json.dumps(head, separators=(",", ":"), default=float).encode()
    h += b" " * ((-(len(h) + 8)) % 8)
    return b"CTR1" + struct.pack("<I", len(h)) + h + b"".join(blobs)


def unpack_trace(b: bytes) -> dict:
    """pack_trace's bytes -> a trace (lists; nulls as None): the tests' check of the layout the page reads."""
    import struct
    if b[:4] != b"CTR1":
        raise ValueError("not a packed trace")
    n = struct.unpack("<I", b[4:8])[0]
    head = json.loads(b[8:8 + n])
    base = 8 + n
    out = dict(n_atoms=head["n_atoms"], residues={})
    put = lambda name, v: (out["residues"].__setitem__(name[9:], v) if name.startswith("residues.") else out.__setitem__(name, v))  # noqa: E731
    for name, kind, cnt, off in head["columns"]:
        a = np.frombuffer(b, _DT[kind], cnt, base + off)
        if kind == "u2":
            u = head["dicts"][name]
            put(name, [u[i] for i in a.tolist()])
        elif kind in ("fn", "fn8"):
            put(name, [None if x != x else x for x in a.tolist()])
        else:
            put(name, a.tolist())
    for name, v in head["lists"].items():
        put(name, v)
    if head.get("instances"):
        out["instances"] = head["instances"]
    return out


def _light(t: dict) -> dict:
    """A trace without its per-atom lists (join_traces then joins only the residues: the binary answer's attributes)."""
    return dict(t, xyz=[], element=[], name=[], res=[], ca=[], bonds=[])


# ---------------------------------------------------------------------------------------------- interfaces
def interfaces_of(path: str, log=None, groups=None, state=1) -> dict:
    """Every interface of a model (interfaces.analyze, fastPISA's rules: buried area, solvation energy, H-bonds, salt
    bridges ...), bonds' atoms as indices of the model's own trace (heavy atoms in file order). groups: chains joined
    into one side each ('H+L, A+B+C' or [['H', 'L'], ...]). Cached per file and grouping."""
    from . import interfaces as ifc
    groups = ifc.groups_of(groups)

    def make():
        m = model_at(path, state)
        r = ifc.analyze(m, ligands="separate", dev="cpu", log=log, groups=groups)
        A = r["_atoms"]
        heavy = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
        tmap = np.cumsum(heavy) - 1                              # model atom -> trace atom
        rnd = lambda x, k=2: None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), k)  # noqa: E731
        out = []
        for f in r["interfaces"]:
            out.append(dict(id=f["id"], label=f["label"], labels=f["labels"], kinds=f["kinds"], area=rnd(f["area"], 1),
                            dg=rnd(f["dg"]), p_value=rnd(f["p_value"], 3), n_hbonds=f["n_hbonds"],
                            n_salt_bridges=f["n_salt_bridges"], n_disulfides=f["n_disulfides"],
                            n_res1=f["n_res1"], n_res2=f["n_res2"],
                            residues=[dict(key=x["key"], side=x["side"], bsa=rnd(x["bsa"], 1), asa=rnd(x["asa"], 1))
                                      for x in f["residues"]],
                            bonds=[dict(kind=b["kind"], t1=int(tmap[A.src[b["a1"]]]), t2=int(tmap[A.src[b["a2"]]]),
                                        r1=b["r1"], r2=b["r2"], n1=b["n1"], n2=b["n2"], d=b["d"])
                                   for b in f["bonds"] if b["kind"] in ("hbond", "salt_bridge", "disulfide")]))
        mols = [dict(label=x["label"], kind=x["kind"], chain=x["chain"]) for x in A.molecules]
        return dict(molecules=mols, interfaces=out, seconds=round(r["timing"].get("seconds", 0.0), 2), groups=groups,
                    definitions="fastPISA 0.5.0 (PISA-calibrated); hydrogen bonds and salt bridges by PISA's rules")
    key = _stamp(path) if state in (None, 1, "all") else (_stamp(path), int(state))
    return _ifaces.get((key, tuple(tuple(g) for g in groups)) if groups else key, make)


def pick_interface(d: dict, a: str, b: str) -> dict | None:
    """The interface between molecules a and b (labels: a chain id or a ligand '[ATP]A:401'; either order)."""
    want = {str(a).strip(), str(b).strip()}
    for f in d["interfaces"]:
        if set(f["labels"]) == want:
            return f
    return None


# ---------------------------------------------------------------------------------------------- copies
def expansions(prj, sp: dict, objs: list, mpaths: dict, cache: str, warnings: list) -> dict:
    """Each model object's copies (spec assembly / symmetry / mates: studio_symmetry) -> {object index: expanded}; into
    objs[i]: assemblies (the file's), crystal (cell, space group; corners when cell is shown) and copies (what was made:
    each copy's number, operator, chain suffix; the closest approach between copies). A failed expansion draws the model
    as deposited and says why in warnings."""
    from . import studio_symmetry as ssym
    from .studio_align import as_matrix, is_identity
    out = {}
    centre_map = None
    for i, p in mpaths.items():
        o, e = sp["objects"][i], objs[i]
        m0 = read_model(p)
        try:
            asm = ssym.list_assemblies(p, m0)
            cr = ssym.crystal(p)
        except Exception as x:                          # noqa: BLE001 - the file's extras: never the scene's failure
            asm, cr = [], None
            warnings.append(f"{e['name']}: its assemblies could not be read ({x})")
        if asm:
            e["assemblies"] = asm
        if cr:
            e["crystal"] = dict(cr)
            if o.get("cell") and cr["crystal"]:
                cc = np.asarray(ssym.cell_corners(p), np.float64)
                T = o.get("transform")
                if not is_identity(T):
                    R, t = as_matrix(T)
                    cc = cc @ R.T + t
                e["crystal"]["corners"] = np.round(cc, 3).tolist()
            elif o.get("cell"):
                warnings.append(f"{e['name']}: {ssym._no_crystal(p)}")
        elif o.get("cell"):
            warnings.append(f"{e['name']}: {ssym._no_crystal(p)}")
        how = ssym.expansion_of(o)
        if not how:
            continue
        centre = None
        try:
            if "symmetry" in how:
                c = how["symmetry"].get("center", "map")
                if isinstance(c, (list, tuple)):
                    centre = [float(v) for v in c]
                else:
                    if centre_map is None:
                        mp = next((x for x in objs if x["type"] == "map"), None)
                        if mp is None:
                            raise ValueError("symmetry: center map needs a map in the scene (or center x,y,z in A) - for a deposited "
                                             "entry its own assemblies hold the deposited operators: assembly #1 list")
                        centre_map = ssym.map_centre(_in(prj, mp["path"]))
                    centre = centre_map
            T = o.get("transform")                        # (a moved model: the copies about the scene's axes, not the file's)
            x = ssym.expanded(cache, p, m0, how, centre, select=str((how.get("mates") or {}).get("select") or ""),
                              frame=None if is_identity(T) else as_matrix(T))
        except ValueError as err:
            warnings.append(f"{e['name']}: {err}")
            continue
        out[i] = x
        ck = x["check"] or {}
        if ck.get("overlapping"):
            warnings.append(f"{e['name']}: copies {', '.join(str(k) for k in ck['overlapping'][:12])} lie on copy 1's atoms "
                            "(the model has this symmetry already, or the centre is not the map's)")
        elif ck.get("clashes"):
            warnings.append(f"{e['name']}: {ck['clashes']} atom{'s' if ck['clashes'] != 1 else ''} of copy 1 within "
                            f"{ssym.CLASH_A:g} A of another copy (closest {ck['closest']:g} A: {' - '.join(ck['pair'])})")
        e["copies"] = dict(ssym.describe(x["plan"], x["check"], how), key=x["key"], atoms=int(len(x["model"])),
                           centre=centre)
    return out


# ---------------------------------------------------------------------------------------------- resolve
def resolve(prj, spec, cache: str, log=None, binary: bool = False) -> dict:
    """A Studio scene -> what the page draws: {spec, objects (+ path, job, name), frame {kind: map | surface, object,
    path | key, apix, origin, contour}, trace (all models joined on the frame's grid) and ranges, interface, warnings}.
    binary: no joined trace - `traces` per object (None for a map): {key (studio_api /studio/trace), n_atoms, n_res,
    moved (its transform applied; else the page applies the object's transform), cons (an alignment's conservation)};
    the traces in A, each made once (object_trace)."""
    sp = viewspec.normalize(spec)
    if not sp["objects"]:
        raise ValueError("a Studio scene needs 'objects'")
    warnings = list(sp.pop("_problems", []))
    if any(o["type"] == "placement" for o in sp["objects"]):
        return resolve_placement(prj, sp, warnings)
    objs = []
    mpaths, mjobs = {}, {}
    for i, o in enumerate(sp["objects"]):
        e = dict(index=i, type=o["type"], visible=o["visible"])
        if o["type"] == "model":
            p, job = model_path(prj, o["source"])
            mpaths[i], mjobs[i] = p, job
            e.update(path=prj.rel(p), job=job.name if job else None,
                     name=o["name"] or (job.name if job else os.path.basename(p)))
            st = read_states(p)                     # (a multi-model file: its states - NMR models, conformations)
            if st is not None:
                k = state_of(o, len(st))
                if isinstance(o.get("state"), int) and o["state"] > len(st):
                    warnings.append(f"{e['name']}: state {o['state']} - the file has {len(st)} states (state {k} shown)")
                if k == "all" and (o.get("assembly") or o.get("symmetry") or o.get("mates")):
                    warnings.append(f"{e['name']}: all states are not drawn with copies (assembly, symmetry): state 1 shown")
                    k = 1
                e["states"] = dict(n=len(st), shown=k, ids=st.ids, missing=st.missing, extra=st.extra)
                if st.missing or st.extra:
                    warnings.append(f"{e['name']}: {st.missing:,} atoms of model {st.ids[0]} are missing from later models "
                                    f"(kept at model {st.ids[0]}'s places) and {st.extra:,} atoms of later models have no "
                                    f"atom in model {st.ids[0]} (left out)")
        else:
            m = map_entry(prj, o["source"])
            e.update(path=m["path"], job=m.get("job"), cls=m.get("cls"), localres=m.get("localres"),
                     mask=m.get("mask"), contour=m.get("contour"), name=o["name"] or (m.get("job") or m["name"]))
            if o.get("color_by") == "map" and o.get("color_map"):          # (its values colour the drawn surface)
                try:
                    e["color_map"] = map_entry(prj, o["color_map"])["path"]
                except (ValueError, KeyError) as x:
                    warnings.append(f"{e['name']}: colour by map: {x}")
        objs.append(e)
    models = [e for e in objs if e["type"] == "model"]
    maps = [e for e in objs if e["type"] == "map"]
    shown_state = lambda e: (e.get("states") or {}).get("shown", 1)       # noqa: E731
    one_state = lambda e: shown_state(e) if shown_state(e) != "all" else 1  # noqa: E731
    expd = expansions(prj, sp, objs, mpaths, cache, warnings)        # (copies: assembly, symmetry, mates - version 15)
    # a model's molecular surface is made when the model is drawn as one, or a surface layer (reps style surface) is on it
    surf_rep = {e.get("object") for e in sp.get("reps") or [] if e.get("style") == "surface" or e.get("surface") is True}
    surf_on = [e for e in models if e["visible"] and (sp["objects"][e["index"]]["style"] == "surface"
                                                       or None in surf_rep or e["index"] in surf_rep)]
    vis_maps = [e for e in maps if e["visible"]]
    if vis_maps:
        f = vis_maps[0]
        if surf_on:
            warnings.append("a map is shown: the molecular surface is drawn when the maps are hidden (one volume at a time)")
        if len(vis_maps) > MAX_OVERLAYS + 1:
            warnings.append(f"{len(vis_maps)} maps shown: the first {MAX_OVERLAYS + 1} are drawn (hide some to see the rest)")
    elif maps and not surf_on:
        f = maps[0]
    else:
        f = None
    import mrcfile
    if f is not None:
        full = _in(prj, f["path"])
        with mrcfile.open(full, header_only=True, permissive=True) as fh:
            apix = float(fh.voxel_size.x)
        from .modelval import _origin
        frame = dict(kind="map", object=f["index"], path=f["path"], apix=apix, origin=list(_origin(full, apix)),
                     contour=f.get("contour"), localres=f.get("localres"), mask=f.get("mask"),
                     color_map=f.get("color_map"), hidden=not f["visible"])
        # the other visible maps: meshes of their own (studioscene.js overlays: /api/project/studio/overlay)
        frame["overlays"] = [dict(object=e["index"], path=e["path"], name=e["name"], contour=e.get("contour"))
                             for e in vis_maps[1:MAX_OVERLAYS + 1]] if f["visible"] else []
        map_rel = f["path"]
    else:
        if not models:
            raise ValueError("nothing to draw: the scene has no model and no map")
        from .studio_symmetry import ensure_file
        paths = [ensure_file(expd[e["index"]]) if e["index"] in expd and e in surf_on else mpaths[e["index"]]
                 for e in models]
        shown = [e in surf_on for e in models]
        tfs = [sp["objects"][e["index"]].get("transform") for e in models]
        sts = [shown_state(e) if e["index"] not in expd else 1 for e in models]
        if surf_on:
            s = surface(prj, cache, paths, shown, opts=sp.get("molecular_surface"), transforms=tfs, states=sts)
        else:                                       # (no surface shown: its grid alone - empty_grid)
            s = empty_grid(prj, cache, paths, transforms=tfs, states=sts, opts=sp.get("molecular_surface"))
        frame = dict(kind="surface", object=None, key=s["key"], apix=s["apix"], origin=s["origin"],
                     contour=SURFACE_LEVEL, hidden=not surf_on, seconds=s.get("seconds"))
        if s.get("empty"):
            frame["empty"] = True
        if (s.get("options") or {}).get("spacing"):   # (a grid of its own spacing: drawn whole, up to FINE_MAX_VOX)
            frame["size"] = min(FINE_MAX_VOX, int(s["n"]))
        apix, map_rel = s["apix"], f"{CACHE}/{s['key']}/surface.mrc"
    natoms = sum(len(expd[i]["model"]) if i in expd else len(read_model(p)) * (objs[i]["states"]["n"] if shown_state(objs[i]) == "all" else 1)
                 for i, p in mpaths.items())
    if natoms > MAX_ATOMS:
        big = [f"{objs[i]['name']} {len(e['model']):,} atoms in {len(e['plan'])} copies" for i, e in expd.items()]
        raise ValueError(f"the scene's models have {natoms:,} atoms, more than the {MAX_ATOMS:,} a scene draws"
                         + (f" ({'; '.join(big)}: a smaller assembly, or symexp / symmetry with fewer copies)" if big else ""))
    from . import studio_align, studio_attr
    drawn = {i: studio_align.moved(expd[i]["model"] if i in expd else model_at(p, one_state(objs[i])), sp["objects"][i].get("transform"))
             for i, p in mpaths.items()}
    state_xyz = {}                                  # (each state's places: the page shows another state without asking)
    traces, tinfo = [], []
    org0 = [0.0, 0.0, 0.0]
    for i, o in enumerate(sp["objects"]):
        if o["type"] != "model":
            traces.append(None)
            tinfo.append(None)
            continue
        if binary:                                  # (the object's own trace in A, made once: object_trace)
            js = _job_stamp(mjobs[i])
            if i in expd:
                key, moved_ = trace_key("copies", _stamp(mpaths[i]), expd[i]["key"], o.get("transform"), js), True
                mk = lambda i=i, o=o: copies_trace(read_model(mpaths[i]), expd[i]["plan"], 1.0, org0, map_rel,   # noqa: E731
                                                   mjobs[i], o.get("transform"))
            elif objs[i].get("states"):
                sh = shown_state(objs[i])
                key, moved_ = trace_key("states", _stamp(mpaths[i]), sh, o.get("transform"), js), True

                def mk(i=i, o=o, sh=sh):
                    t = model_trace(drawn[i], 1.0, org0, map_rel, mjobs[i])
                    V = state_voxels(read_states(mpaths[i]), read_model(mpaths[i]), 1.0, org0, o.get("transform"))
                    if sh == "all":
                        return states_trace(t, V)
                    t["xyz"] = V[sh - 1].reshape(-1)
                    return t
                if sh != "all":
                    V = state_voxels(read_states(mpaths[i]), read_model(mpaths[i]), apix, frame["origin"], o.get("transform"))
                    state_xyz[str(i)] = V.reshape(len(V), -1).tolist()
            else:
                key, moved_ = trace_key("model", _stamp(mpaths[i]), js), False
                mk = lambda i=i: model_trace(read_model(mpaths[i]), 1.0, org0, map_rel, mjobs[i])   # noqa: E731
            t = object_trace(cache, key, mk)
            lt = dict(_light(t), map=map_rel, apix=apix, origin=frame["origin"], residues=dict(t["residues"]))
            info = dict(key=key, n_atoms=int(t["n_atoms"]), n_res=len(t["residues"]["key"]), moved=moved_)
            if str(i) in state_xyz:                 # (the page draws the state's places of `states`: the same numbers)
                info["state"] = int(shown_state(objs[i]))
            if o.get("alignment"):
                try:
                    info["cons"] = lt["residues"]["cons"] = chain_conservation(prj, t["residues"], o["alignment"], warnings,
                                                                               objs[i]["name"])
                except ValueError as e:
                    warnings.append(f"conservation: {e}")
            traces.append(lt)
            tinfo.append(info)
            continue
        if i in expd:                               # (copies: the asymmetric unit's trace copied per copy)
            t = copies_trace(read_model(mpaths[i]), expd[i]["plan"], apix, frame["origin"], map_rel, mjobs[i],
                             o.get("transform"))
        else:
            t = model_trace(drawn[i], apix, frame["origin"], map_rel, mjobs[i])
            if objs[i].get("states"):
                V = state_voxels(read_states(mpaths[i]), read_model(mpaths[i]), apix, frame["origin"], o.get("transform"))
                if shown_state(objs[i]) == "all":
                    t = states_trace(t, V)
                else:
                    state_xyz[str(i)] = V.reshape(len(V), -1).tolist()
                    t["xyz"] = state_xyz[str(i)][shown_state(objs[i]) - 1]     # (the same rounding as the states' places)
        if o.get("alignment"):
            try:
                t["residues"]["cons"] = chain_conservation(prj, t["residues"], o["alignment"], warnings, objs[i]["name"])
            except ValueError as e:
                warnings.append(f"conservation: {e}")
        traces.append(t)
    trace, ranges = join_traces(traces)
    out = dict(spec=sp, objects=objs, frame=frame, trace=trace, ranges=ranges, interface=None, warnings=warnings)
    if binary:
        out["traces"] = tinfo
    if state_xyz:
        out["states"] = state_xyz
    fi = sp.get("interface")
    if fi and trace is not None:
        i = fi["object"]
        from .studio_symmetry import ensure_file
        ip = ensure_file(expd[i]) if i in expd else mpaths[i]       # (an expanded model: the interfaces between copies too)
        ist = 1 if i in expd else one_state(objs[i])                # (the shown state's interfaces)
        try:
            d = interfaces_of(ip, log=log, groups=fi.get("groups"), state=ist)
        except ValueError as e:                     # (a joined chain the model lacks)
            warnings.append(f"interface: {e}")
            d = interfaces_of(ip, log=log, state=ist)
        f_ = pick_interface(d, fi["a"], fi["b"])
        if f_ is None:
            warnings.append(f"interface: no interface between {fi['a']} and {fi['b']} in {objs[i]['name']} (molecules: "
                            + ", ".join(m["label"] for m in d["molecules"][:30]) + ")")
        else:
            out["interface"] = shift_interface(f_, ranges[i])
        out["interfaces"] = dict(object=i, list=[{k: v for k, v in x.items() if k not in ("residues", "bonds")}
                                                 for x in d["interfaces"]], molecules=d["molecules"])
    studio_attr.attach(prj, sp, out, mpaths, drawn, log=log)          # (attributes, comparisons: version 7)
    if binary:                                      # (the residues were joined for the attributes alone)
        out.pop("trace", None)
    return out


def placement_entry(prj, src: dict) -> tuple:
    """A placement object's job -> (job, its scene: placemol.scene_of without the page's own edits)."""
    from . import placemol
    try:
        j = prj.job(src["job"])
    except (KeyError, ValueError) as e:
        raise ValueError(f"placement: {e}")
    if j.type != PLACEMENT_TYPE:
        raise ValueError(f"placement: {j.name} is a {j.type} job, not {PLACEMENT_TYPE}")
    try:
        sc = placemol.scene_of(prj, j)
    except FileNotFoundError as e:
        raise ValueError(f"placement: {e}")
    return j, sc


def resolve_placement(prj, sp: dict, warnings: list) -> dict:
    """A scene with a placement: the first visible placement drawn alone (web/studioscene.js placement: the job's
    tomogram as the viewer's volume, its types and segmentations as instanced meshes from the placemol routes). frame:
    {kind: placement, object, job, units [{name, kind, apix, counts}], types [{key, label, n, color, radius_a, lods,
    level, default_level, check}], segments [{key, label, color, units}], default_unit, edits (the job page's saved
    look: colours, levels, opacities, camera)}; models and maps of the same scene are listed and left out."""
    objs, placed = [], []
    for i, o in enumerate(sp["objects"]):
        e = dict(index=i, type=o["type"], visible=o["visible"])
        if o["type"] == "placement":
            j, sc = placement_entry(prj, o["source"])
            e.update(job=j.name, name=o["name"] or j.name)
            placed.append((i, j, sc))
        else:
            e.update(name=o["name"] or str(o["source"].get("job") or o["source"].get("path") or o["source"]))
        objs.append(e)
    others = [e for e in objs if e["type"] != "placement"]
    if others:
        warnings.append("a placement is drawn alone: " + ", ".join(e["name"] for e in others[:6])
                        + (" ..." if len(others) > 6 else "") + " left out (open them in a scene of their own)")
    shown = [x for x in placed if sp["objects"][x[0]]["visible"]] or placed
    if len([x for x in placed if sp["objects"][x[0]]["visible"]]) > 1:
        warnings.append("several placements shown: the first is drawn")
    i, j, sc = shown[0]
    if sc.get("kind", "sta") != "sta":
        raise ValueError(f"placement: {j.name} places molecules on micrographs - the Studio draws tomograms "
                         "(open the job's page for its micrographs)")
    o = sp["objects"][i]
    units = [dict({k: x for k, x in u.items() if k not in ("path", "residual")}, counts=u.get("counts") or {})
             for u in sc.get("units") or []]
    if not units:
        raise ValueError(f"placement: {j.name} has no tomogram")
    ed = sc.get("edits") or {}
    names = [u["name"] for u in units]
    unit = o.get("tomogram") if o.get("tomogram") in names else ed.get("tomogram") if ed.get("tomogram") in names else names[0]
    if o.get("tomogram") and o["tomogram"] not in names:
        warnings.append(f"placement: {j.name} has no tomogram {o['tomogram']} (shown: {unit})")
    keys = ("key", "label", "n", "color", "radius_a", "lods", "level", "default_level", "opacity", "localres")
    types = [{k: t.get(k) for k in keys if k in t} for t in sc.get("types") or []]
    known = {t["key"] for t in types} | {g["key"] for g in sc.get("segments") or []}
    for name in ("types", "segments"):
        for k in (o.get(name) or {}):
            if k not in known:
                warnings.append(f"placement: {j.name} has no {name[:-1]} {k}")
    check = sc.get("check") or {}
    for t in types:
        if check.get(t["key"]) is not None:
            t["check"] = check[t["key"]]
    segs = [dict(key=g["key"], label=g.get("label", g["key"]), color=g.get("color"), opacity=g.get("opacity"),
                 units=g.get("units") or {}) for g in sc.get("segments") or []]
    segs += project_membranes(prj, j, sc, units)
    frame = dict(kind="placement", object=i, job=j.name, units=units, unit=unit, types=types, segments=segs,
                 edits={k: ed[k] for k in ("levels", "colors", "opacity", "hidden", "camera", "color_by", "by_label")
                        if k in ed},
                 membranes=any(g["units"] for g in segs if not g.get("project")), hidden=not o["visible"])
    return dict(spec=sp, objects=objs, frame=frame, trace=None, ranges=None, interface=None, warnings=warnings)


def project_membranes(prj, j, sc: dict, units: list) -> list:
    """The membranes of the project's finished MembraneSegment jobs on the placement's tomograms that the job did not
    take as its segmentation: segments of the frame (project: true, key m<job>), their surfaces made on request
    (studio_api /api/project/studio/membranes: placeseg.unit_meshes on the unit's frame); no membrane distances."""
    from . import placeseg
    used = {str(g.get("ref")) for g in sc.get("segments") or [] if g.get("kind") == "membranes"}
    out = []
    try:
        rows = prj.jobs()
    except Exception:                                      # noqa: BLE001 - a catalog that cannot be read: none
        return out
    names = [u["name"] for u in units]
    for r in rows.itertuples():
        if r.type != "MembraneSegment" or r.status != "finished" or str(int(r.id)) in used:
            continue
        try:
            src = placeseg.sources(prj, [str(int(r.id))], names)[0]
        except (KeyError, ValueError, FileNotFoundError):
            continue
        if not src["files"]:
            continue
        uu = {}
        for un in src["files"]:
            u = next(x for x in units if x["name"] == un)
            ext = np.array(u.get("shape") or [0, 0, 0], np.float64) * float(u.get("apix") or 1)
            uu[un] = dict(lods=[dict(grid=0, triangles=0) for _ in placeseg.SEG_BINS],
                          radius_a=round(float(0.5 * np.linalg.norm(ext)), 1), labels=None)
        out.append(dict(key=f"m{int(r.id)}", label=f"{r.name} membranes (from the project)", color=placeseg.SEG_COLORS[0],
                        opacity=1, units=uu, project=True, job=int(r.id)))
    return out


def project_membrane_mesh(prj, placement, job, unit: str, lod: int, smooth: int, cache: str) -> bytes:
    """One level of detail of a project MembraneSegment job's surface in a placement's tomogram (project_membranes),
    made once and cached in the Studio's cache (smoothed: placeseg.smoothed_bytes)."""
    from . import placemol, placeseg
    pj, sc = placement_entry(prj, {"job": str(placement)})
    m = prj.job(job)
    if m.type != "MembraneSegment":
        raise ValueError(f"{m.name} is not a MembraneSegment job")
    U = next((u for u in sc.get("units") or [] if u["name"] == unit), None)
    if U is None or os.sep in unit or unit.startswith("."):
        raise FileNotFoundError(f"{pj.name}: no tomogram {unit}")
    src = placeseg.sources(prj, [str(m.id)], [unit])[0]
    if unit not in src["files"]:
        raise FileNotFoundError(f"{m.name}: no membranes of {unit}")
    smooth = int(smooth or 0)
    if not 0 <= smooth <= placeseg.MAX_SMOOTH or lod not in range(len(placeseg.SEG_BINS)):
        raise ValueError(f"lod 0 .. {len(placeseg.SEG_BINS) - 1}, smooth 0 .. {placeseg.MAX_SMOOTH}")
    d = os.path.join(cache, "membranes", f"{pj.id}_{m.id}")
    zoff = (src.get("z_offset_a") or {}).get(unit)
    ztag = "" if zoff is None else f"_z{zoff:g}"     # (meshes cached in the target's frame before the labels' own was
    stem = f"{unit}{ztag}_lod{int(lod)}"             # known keep their names; these are new files)
    p = os.path.join(d, stem + (f"_t{smooth}{placeseg.SMOOTH_TAG}" if smooth else "") + ".bin")
    with _mem_lock:
        if not os.path.exists(os.path.join(d, stem + ".bin")):
            os.makedirs(d, exist_ok=True)
            for k, b in enumerate(placeseg.unit_meshes(src["files"][unit], U, f"m{m.id}", z_offset_a=zoff,
                                                       grid="centred")):    # (a MembraneSegment job's labels)
                q = os.path.join(d, f"{unit}{ztag}_lod{k}.bin")
                with open(q + ".tmp", "wb") as fh:
                    fh.write(b)
                pathmap.replace(q + ".tmp", q)
        base = os.path.join(d, stem + ".bin")
        if not os.path.exists(base):
            raise FileNotFoundError(f"{m.name}: nothing segmented in {unit} at level of detail {lod}")
        if smooth and not os.path.exists(p):
            with open(base, "rb") as fh:
                b = placeseg.smoothed_bytes(fh.read(), smooth)
            with open(p + ".tmp", "wb") as fh:
                fh.write(b)
            pathmap.replace(p + ".tmp", p)
    with open(p, "rb") as fh:
        return fh.read()


def shift_interface(f: dict, rng: dict) -> dict:
    """An interface's atoms into the joined trace (the object's atom offset); its residues stay keys (the page finds
    them in its object)."""
    g = dict(f)
    g["bonds"] = [dict(b, t1=b["t1"] + rng["atom0"], t2=b["t2"] + rng["atom0"]) for b in f["bonds"]]
    g["object"] = rng["object"]
    return g


# ---------------------------------------------------------------------------------------------- scenes
STATES_DIR = "studio/states"


def states_file(prj, name: str, m, coords, names: dict | None = None) -> str:
    """A set of coordinate arrays on one topology (several candidate models, a trajectory's frames: (S, n, 3) or a
    list of (n, 3) in m's atom order, A) saved in the project as one multi-model mmCIF, studio/states/<name>.cif (a
    name taken: name_2 ...; never over another file) -> its project path, which a scene opens as one object of S
    states: {"objects": [{"model": {"path": rel}, "state": k}]}."""
    from . import modelval as mv
    import tempfile
    n = str(name or "").strip()
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$", n) or ".." in n:
        raise ValueError(f"states: {name!r} is not a file name (letters, digits, _ . -)")
    d = os.path.join(prj.root, STATES_DIR)
    for x in (os.path.join(prj.root, STUDIO), d):
        if os.path.islink(x):
            raise ValueError(f"{prj.rel(x)} is a link: states are kept only in the project's own folder")
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".cif", dir=d)
    os.close(fd)
    try:
        mv.write_states(tmp, m, coords, name=n.removesuffix(".cif"), names=names)
        for k in range(1, 10000):
            p = os.path.join(d, n.removesuffix(".cif") + (f"_{k}" if k > 1 else "") + ".cif")
            try:
                fo = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                continue
            os.close(fo)
            pathmap.replace(tmp, p)
            return prj.rel(p)
        raise ValueError(f"{n}: no free name in {STATES_DIR}/")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _scene_dir(prj, make: bool = False) -> str:
    """studio/scenes/ of the project, refused when it (or studio/) is a link: scenes are written only inside the
    project."""
    d = os.path.join(prj.root, SCENES)
    for x in (os.path.join(prj.root, STUDIO), d):
        if os.path.islink(x):
            raise ValueError(f"{prj.rel(x)} is a link: scenes are kept only in the project's own folder")
    if make:
        os.makedirs(d, exist_ok=True)
        for x in (os.path.join(prj.root, STUDIO), d):
            if os.path.islink(x) or not os.path.isdir(x):
                raise ValueError(f"{prj.rel(x)} is a link: scenes are kept only in the project's own folder")
    return d


def _scene_path(prj, name: str) -> str:
    n = str(name or "").strip()
    if n.endswith(".json"):
        n = n[:-5]
    if not NAME.match(n) or ".." in n:
        raise ValueError(f"scene name {name!r}: letters, digits, space, '.', '_' and '-' (up to 80)")
    return os.path.join(prj.root, SCENES, n + ".json")


def save_scene(prj, name: str, spec, by: str = "") -> dict:
    """A scene (the normalised spec, camera included) as studio/scenes/<name>.json (written by temp + replace)."""
    sp = viewspec.normalize(spec)
    if not sp["objects"]:
        raise ValueError("a Studio scene needs 'objects'")
    p = _scene_path(prj, name)
    _scene_dir(prj, make=True)
    rec = dict(name=os.path.basename(p)[:-5], saved=time.strftime("%Y-%m-%d %H:%M:%S"), by=by or None,
               spec=compact(sp))
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=".scene-", suffix=".part", dir=os.path.dirname(p))   # (O_EXCL: its own, no link)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        pathmap.replace(tmp, p)                           # (a link at p is replaced, not written through)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return dict(name=rec["name"], path=prj.rel(p), saved=rec["saved"])


def delete_scene(prj, name: str) -> bool:
    _scene_dir(prj)
    p = _scene_path(prj, name)
    if not os.path.lexists(p):
        return False
    os.remove(p)
    return True


def scene(prj, name: str) -> dict:
    p = _scene_path(prj, name)
    if not os.path.isfile(p):
        raise ValueError(f"no scene {name!r} (studio/scenes/)")
    with open(p, encoding="utf-8") as fh:
        rec = json.load(fh)
    rec["spec"] = viewspec.normalize(rec.get("spec") or {})
    return rec


def scenes(prj) -> list:
    d = os.path.join(prj.root, SCENES)
    try:
        names = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    except OSError:
        return []
    return [dict(name=f[:-5], path=f"{SCENES}/{f}", mtime=os.path.getmtime(os.path.join(d, f))) for f in names]


def compact(sp: dict) -> dict:
    """A normalised spec without the keys at their defaults (as render.py sends it)."""
    out = {}
    for k, (d, _) in viewspec.KEYS.items():
        if k in sp and sp[k] != d and not (sp[k] in (None, {}, []) and d in (None, {}, [])):
            out[k] = sp[k]
    return out


# ---------------------------------------------------------------------------------------------- celeris studio
def _project_of(path: str) -> str | None:
    """The project folder holding a path (it, or a parent with project.db), else None."""
    d = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    while True:
        if os.path.isfile(os.path.join(d, "project.db")):
            return d
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def home_root() -> str:
    base = os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris")
    return os.path.join(os.path.expanduser(base), "studio-project")


def home_project() -> str:
    """The Studio's own project for files and entries given without one (CELERIS_CONFIG_DIR, else ~/.config/celeris,
    folder studio-project): made on first use."""
    from .project import Project
    root = home_root()
    if not os.path.isfile(os.path.join(root, "project.db")):
        Project(root, name="Studio")
    return root


def target(arg: str, cwd: str | None = None) -> tuple:
    """`celeris studio ARG` -> (project root, the Studio page's query): a project folder; a model / map file (in its
    project, else copied into the Studio's own project's uploads/); a PDB / AlphaFold DB / EMDB id (fetched by the page
    into the project here, else the Studio's own); nothing (the project here, else the Studio's own)."""
    import shutil
    from urllib.parse import quote
    from . import modelval as mv
    cwd = cwd or os.getcwd()
    here = _project_of(cwd) if os.path.isfile(os.path.join(cwd, "project.db")) else None
    a = str(arg or "").strip()
    if not a:
        return here or home_project(), ""
    p = os.path.abspath(os.path.expanduser(a))
    if os.path.isdir(p):
        if not os.path.isfile(os.path.join(p, "project.db")):
            raise ValueError(f"{p} is not a Celeris project (no project.db)")
        return p, ""
    if os.path.isfile(p):
        if not p.lower().endswith(MODEL_EXT + MAP_EXT):
            raise ValueError(f"{a}: a model (.cif / .pdb) or a map (.mrc / .map) expected")
        root = _project_of(p)
        if root is None:
            root = home_project()
            d = os.path.join(root, "uploads")
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, os.path.basename(p))
            if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(p):
                shutil.copy2(p, dst)
            p = dst
        return root, "load=" + quote(os.path.relpath(p, root).replace(os.sep, "/"))
    s = a.upper().replace("EMD_", "EMD-")
    if mv.is_pdb_id(a) or mv.is_alphafold_id(a) or re.fullmatch(r"(EMD-)?\d{3,6}", s):
        return here or home_project(), "load=" + quote(s if not mv.is_pdb_id(a) else a.upper())
    raise ValueError(f"{a}: not a project folder, a model / map file or a PDB / EMDB id")


def cli(argv=None) -> int:
    """celeris studio [PROJECT | FILE | PDB / EMDB id] [--map] [--port N] [--no-open]"""
    import argparse
    ap = argparse.ArgumentParser(prog="celeris studio", description="The Studio: atomic models and maps for figures, in "
                                 "the dashboard (a project folder, a .cif / .pdb / .mrc file or a PDB / EMDB id)")
    ap.add_argument("what", nargs="?", default="", help="a project folder, a model / map file, a PDB / AlphaFold DB / EMDB id")
    ap.add_argument("--map", action="store_true", help="a PDB id: also the EMDB map the entry names")
    ap.add_argument("--scene", default="", help="open a saved scene of the project (studio/scenes/NAME.json)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="do not open a browser")
    a, rest = ap.parse_known_args(argv)
    try:
        root, q = target(a.what)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    if a.map and q:
        q += "&map=1"
    if a.scene:
        from urllib.parse import quote
        q = (q + "&" if q else "") + "scene=" + quote(a.scene)
    page = "/studio" + ("?" + q if q else "")
    print(f"Studio: project {root}, page {page}", flush=True)
    from . import webapp
    return webapp.main(["--project", root, "--port", str(a.port), "--page", page] + ([] if a.no_open else ["--open"]) + rest) or 0
