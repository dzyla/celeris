# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CryoET Data Portal (Chan Zuckerberg Imaging Institute; Ermel et al. 2024) client and the DownloadCZPortal job.

The portal's public GraphQL API (`ENDPOINTS`; CELERIS_CZPORTAL_URL overrides) is queried directly with urllib - the
portal's own Python client (cryoet-data-portal, MIT) is not a dependency. Browse / search: `search_datasets` (title,
organism, annotated object), `dataset`, `runs`, `run_detail` (tomograms, tilt series, alignments, annotations with
their files). Files are plain HTTPS (files.cryoetdataportal.cziscience.com, the public S3 bucket).

Job DownloadCZPortal ("Download from the CryoET Data Portal"): runs of one dataset -> data/NNN/<run>/ with
  - the tomogram (MRC; OME-Zarr folders are not fetched) at the chosen voxel spacing / processing,
  - the tilt series (MRC stack + tilt angles, .rawtlt) on request,
  - annotations: Point / OrientedPoint (.ndjson) -> a picks table (tomo_pick.PICK_COLUMNS + the Dynamo wedge
    columns: the job holds picks exactly as a TomoImportDynamo does - its tomograms in tomograms.json, frame "own": voxel
    n // 2 at 0, so TomoCropSubvolumes / SubtomoRefine / TomoExportDynamo read them), SegmentationMask (MRC) -> label
    volumes in data/NNN/Labels/<run>_<object>.mrc beside the tomogram (MembraneSegment's layout), each listed in
    labels.json; InstanceSegmentation / Mesh / Zarr-only masks are listed, not fetched.
  - portal/<run>.json: every item's portal id, URL, size, licence and citation (dataset title, authors, DOIs).
Annotation coordinates: (x, y, z) voxels (0-based voxel centres) of the tomograms at the annotation's voxel spacing; a
point at voxel v of a tomogram of n voxels is at (v - n // 2) x voxel Å in Celeris's centred frame; an OrientedPoint's
xyz_rotation_matrix (particle frame -> tomogram, x y z) is the pose M = Ms Mp with Ms = I.

Licence: portal data are released under CC0 1.0 (the portal's data policy; the API has no per-item licence field).
A licence named in an item's metadata that is not an open one (`OPEN_LICENCES`) is refused unless accept_licence.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

from . import pathmap
from . import netssl
from .jobspec import params_of, settings_of
from .project import Job, Project, logged

ENDPOINTS = ("https://graphql.cryoetdataportal.czscience.com/graphql",
             "https://graphql.cryoetdataportal.cziscience.com/graphql")
UA = "celeris (CryoET Data Portal client)"
PORTAL_LICENCE = "CC0-1.0"
OPEN_LICENCES = ("CC0-1.0", "CC0", "CC-BY-4.0", "CC-BY-3.0", "CC-BY", "CC-BY-SA-4.0", "PDDL", "PDDL-1.0")
PORTAL_CITATION = ("Ermel U, Cheng A, Ni JX, et al. A data portal for providing standardized annotations for "
                   "cryo-electron tomography. Nat Methods 21, 2200-2202 (2024). doi:10.1038/s41592-024-02477-2")
TIMEOUT_S = 60
RETRIES = 4
CHUNK = 8 << 20
GB = 1e9
POINT_SHAPES = ("Point", "OrientedPoint")
MASK_SHAPES = ("SegmentationMask",)


class PortalError(ValueError):
    pass


def safe_name(name: str) -> str:
    """A portal name (run, object, file) as one path component: letters, digits, . _ - only, never "." / ".."."""
    out = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return out or "item"


def _allowed(url: str) -> bool:
    """https, or http to this computer (the tests' local server)."""
    u = urllib.parse.urlparse(url)
    return u.scheme == "https" or (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1"))


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed(newurl):
            raise PortalError(f"a redirect to {newurl} was refused (only https)")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = netssl.opener(_SafeRedirect)          # (netssl: the system's certificates when Python's fail)


def _open(req, timeout):
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    if not _allowed(url):
        raise PortalError(f"{url}: only https addresses are fetched")
    return _OPENER(req, timeout=timeout)


# ----------------------------------------------------------------------------------------------- the API
def _endpoints() -> tuple:
    env = os.environ.get("CELERIS_CZPORTAL_URL", "").strip()
    return (env,) if env else ENDPOINTS


def query(q: str, variables: dict | None = None, timeout: float = TIMEOUT_S) -> dict:
    """One GraphQL query (its "data"); the next endpoint on a connection failure, PortalError on API errors."""
    body = json.dumps(dict(query=q, variables=variables or {})).encode()
    last = None
    for url in _endpoints():
        for attempt in range(RETRIES):
            try:
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                                      "User-Agent": UA})
                with _open(req, timeout) as r:
                    out = json.loads(r.read().decode())
                if out.get("errors"):
                    raise PortalError("CryoET Data Portal: " + "; ".join(e.get("message", "") for e in out["errors"]))
                return out.get("data") or {}
            except PortalError:
                raise
            except (urllib.error.URLError, OSError, ValueError) as e:      # (DNS, refused, timeout, bad JSON)
                last = e
                if isinstance(e, urllib.error.URLError) and "Name or service" in str(e):
                    break
                time.sleep(min(2 ** attempt, 8))
    raise PortalError(f"the CryoET Data Portal could not be reached ({last})")


def _edges(conn) -> list:
    return [e["node"] for e in (conn or {}).get("edges", [])]


def search_datasets(text: str = "", organism: str = "", object_name: str = "", limit: int = 20,
                    offset: int = 0) -> list[dict]:
    """Datasets whose title (or, then, description) has `text`, of an organism, with annotations of an object
    (substrings, case-insensitive), by id: id, title, organism, sample type, publications, size (bytes). (The API has
    no "or": title and description are two queries.)"""
    fields = "id title organismName sampleType datasetPublications fileSize cellName tissueName"

    def one(text_field):
        conds, decl, var = [], [], {}
        if text:
            conds.append(f"{text_field}: {{_ilike: $t}}")
            decl.append("$t: String")
            var["t"] = f"%{text}%"
        if organism:
            conds.append("organismName: {_ilike: $o}")
            decl.append("$o: String")
            var["o"] = f"%{organism}%"
        if object_name:
            conds.append("runs: {annotations: {objectName: {_ilike: $n}}}")
            decl.append("$n: String")
            var["n"] = f"%{object_name}%"
        w = f"where: {{{', '.join(conds)}}}, " if conds else ""      # (keys of one clause: all must hold)
        head = f"query({', '.join(decl)}) " if decl else ""
        q = (f"{head}{{ datasets({w}limitOffset: {{limit: {int(limit) + int(offset)}}}, orderBy: {{id: asc}}) "
             f"{{ {fields} }} }}")
        return query(q, var).get("datasets") or []
    rows = one("title")
    if text:
        seen = {r["id"] for r in rows}
        rows += [r for r in one("description") if r["id"] not in seen]
    rows.sort(key=lambda r: r["id"])
    return rows[int(offset): int(offset) + int(limit)]


DATASET_FIELDS = ("id title description organismName sampleType datasetPublications relatedDatabaseEntries "
                  "depositionId httpsPrefix fileSize")


def dataset(did: int) -> dict:
    d = query(f"{{ datasets(where: {{id: {{_eq: {int(did)}}}}}) {{ {DATASET_FIELDS} "
              "authors { edges { node { name orcid primaryAuthorStatus correspondingAuthorStatus } } } } }")
    rows = d.get("datasets") or []
    if not rows:
        raise PortalError(f"no CryoET Data Portal dataset {did}")
    out = dict(rows[0])
    out["authors"] = [a["name"] for a in _edges(out.get("authors"))]
    return out


def runs(did: int, limit: int = 1000) -> list[dict]:
    d = query(f"{{ runs(where: {{datasetId: {{_eq: {int(did)}}}}}, limitOffset: {{limit: {int(limit)}}}, "
              "orderBy: {name: asc}) { id name } }")
    return d.get("runs") or []


RUN_DETAIL = """query($id: Int) { runs(where: {id: {_eq: $id}}) { id name httpsPrefix
  tomograms(first: 50) { edges { node { id name voxelSpacing sizeX sizeY sizeZ httpsMrcFile fileSizeMrc processing
      reconstructionMethod ctfCorrected isPortalStandard isAuthorSubmitted alignmentId tomogramVoxelSpacingId
      offsetX offsetY offsetZ alignment { tiltseriesId } } } }
  tiltseries(first: 10) { edges { node { id httpsMrcFile fileSizeMrc httpsAngleList pixelSpacing tiltMin tiltMax
      tiltStep tiltAxis accelerationVoltage sphericalAberrationConstant totalFlux sizeX sizeY sizeZ isAligned } } }
  annotations(first: 100) { edges { node { id objectName objectId objectCount groundTruthStatus methodType
      annotationMethod annotationPublication isCuratorRecommended tomogramVoxelSpacingId
      authors { edges { node { name } } }
      annotationShapes { edges { node { id shapeType
        annotationFiles { edges { node { id format httpsPath fileSize source tomogramVoxelSpacingId
            alignmentId isVisualizationDefault } } } } } } } } }
  tomogramVoxelSpacings(first: 50) { edges { node { id voxelSpacing } } } } }"""


def run_detail(run_id: int) -> dict:
    """One run: tomograms, tilt series, annotations (shapes and files), voxel spacings (lists of dicts)."""
    rows = query(RUN_DETAIL, dict(id=int(run_id))).get("runs") or []
    if not rows:
        raise PortalError(f"no CryoET Data Portal run {run_id}")
    r = rows[0]
    vs = {v["id"]: v["voxelSpacing"] for v in _edges(r.get("tomogramVoxelSpacings"))}
    anns = []
    for a in _edges(r.get("annotations")):
        a = dict(a, authors=[x["name"] for x in _edges(a.get("authors"))])
        files = []
        for sh in _edges(a.pop("annotationShapes", None)):
            for f in _edges(sh.get("annotationFiles")):
                files.append(dict(f, shape=sh["shapeType"], voxel_spacing=vs.get(f.get("tomogramVoxelSpacingId"))))
        a["files"] = files
        anns.append(a)
    capped = [k for k, cap in (("tomograms", 50), ("tiltseries", 10), ("annotations", 100), ("tomogramVoxelSpacings", 50))
              if len(_edges(r.get(k))) >= cap]
    return dict(id=r["id"], name=r["name"], https_prefix=r.get("httpsPrefix"), capped=capped,
                tomograms=[dict(t, voxel_spacing=t["voxelSpacing"]) for t in _edges(r.get("tomograms"))],
                tiltseries=_edges(r.get("tiltseries")), annotations=anns, voxel_spacings=sorted(set(vs.values())))


def licence_of(meta: dict) -> str:
    """The licence an item's metadata names (any key containing "licen"), else the portal's (CC0 1.0)."""
    for k, v in (meta or {}).items():
        if "licen" in str(k).lower() and v:
            return str(v)
    return PORTAL_LICENCE


def is_open(licence: str) -> bool:
    lic = re.sub(r"\s+", "-", str(licence).strip().upper()).replace("CC-0", "CC0")
    return lic in {o.upper() for o in OPEN_LICENCES}


def citation(ds: dict) -> dict:
    """The record a download keeps for citing: the dataset's title, authors, DOIs and the portal's own reference."""
    dois = [x.strip() for x in str(ds.get("datasetPublications") or "").split(",") if x.strip()]
    return dict(dataset=f"CZ cryoET Data Portal dataset {ds['id']}", title=ds.get("title", ""),
                authors=ds.get("authors", []), publications=dois,
                related=[x.strip() for x in str(ds.get("relatedDatabaseEntries") or "").split(",") if x.strip()],
                portal=PORTAL_CITATION)


# ----------------------------------------------------------------------------------------------- files
def fetch(url: str, dest: str, size: int | None = None, stop=None, progress=None) -> str:
    """url -> dest over HTTPS, resumable (dest.part + Range), size checked; MRC files are checked to read through."""
    if os.path.isfile(dest) and (size is None or os.path.getsize(dest) == size):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for attempt in range(RETRIES + 2):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if size is not None and have > size:
            os.remove(part)
            have = 0
        if size is not None and have == size:
            break
        req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with _open(req, TIMEOUT_S) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                if have and r.status != 206:
                    have = 0
                got = have
                while True:
                    if stop is not None and stop.is_set():
                        raise InterruptedError("stopped")
                    b = r.read(CHUNK)
                    if not b:
                        break
                    got += len(b)
                    if size is not None and got > size:       # (more than the portal said: never kept)
                        raise PortalError(f"{os.path.basename(dest)}: the host sends more than its {size:,} bytes")
                    f.write(b)
                    if progress:
                        progress(len(b))
            if size is None or os.path.getsize(part) == size:
                break
        except PortalError:
            if os.path.exists(part):
                os.remove(part)
            raise
        except (urllib.error.URLError, OSError) as e:
            if isinstance(e, InterruptedError) or attempt == RETRIES + 1:
                raise
            time.sleep(min(2 ** attempt, 16))
    if size is not None and os.path.getsize(part) != size:
        raise PortalError(f"{os.path.basename(dest)}: {os.path.getsize(part):,} of {size:,} bytes")
    if dest.lower().endswith((".mrc", ".mrcs", ".st", ".rec")):
        from .empiar import _mrc_check
        why = _mrc_check(part)
        if why:
            os.remove(part)
            raise PortalError(f"{os.path.basename(dest)}: {why}; removed, run the job again to fetch it")
    pathmap.replace(part, dest)
    return dest


def read_points(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """An annotation .ndjson: (n, 3) x y z voxel positions and (n, 3, 3) rotation matrices (OrientedPoint) or None."""
    xyz, rot = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            loc = d.get("location") or {}
            xyz.append([float(loc.get("x", np.nan)), float(loc.get("y", np.nan)), float(loc.get("z", np.nan))])
            m = d.get("xyz_rotation_matrix")
            rot.append(np.asarray(m, np.float64) if m is not None else None)
    X = np.asarray(xyz, np.float64).reshape(-1, 3)
    R = np.stack(rot) if rot and all(r is not None for r in rot) else None
    return X, R


# ----------------------------------------------------------------------------------------------- the job
PROCESSING = ("raw", "denoised", "filtered", "any")


@dataclass
class CZPortalSettings:
    dataset: int = 0                    # the CryoET Data Portal dataset id (e.g. 10000)
    runs: tuple = ()                    # its runs to fetch, by name (TS_026) or id; empty: the first max_runs by name
    max_runs: int = 1                   # runs fetched when `runs` is empty
    tomogram: bool = True               # each run's tomogram (MRC)
    voxel_spacing: float = 0.0          # the tomogram's voxel size (Å; the nearest); 0: the portal-standard one among
                                        # the reconstructions of `processing`, else the finest of them
    processing: str = "raw"             # raw / denoised / filtered / any: only reconstructions of this kind are
                                        # considered (raw: a run with only a denoised tomogram gets none)
    tiltseries: bool = False            # also each run's tilt series (MRC stack + tilt angles as .rawtlt)
    annotations: str = "all"            # annotated objects to fetch, as substrings of their names (ribosome,
                                        # membrane), comma separated; all; none
    ground_truth_only: bool = False     # only annotations the portal marks as ground truth
    accept_licence: bool = False        # fetch items whose metadata names a licence that is not an open one
    max_gb: float = 20.0                # refuse a selection larger than this (GB)


def make_job(project: Project, s: CZPortalSettings, label: str = "") -> Job:
    if int(s.dataset) <= 0:
        raise ValueError("dataset is required: the CryoET Data Portal dataset id (e.g. 10000)")
    if s.processing not in PROCESSING:
        raise ValueError(f"processing: one of {', '.join(PROCESSING)}")
    if int(s.max_runs) < 1 or float(s.max_gb) <= 0 or float(s.voxel_spacing) < 0:
        raise ValueError("max_runs >= 1, max_gb > 0, voxel_spacing >= 0")
    return project.new_job("DownloadCZPortal", params_of(s), [], label or f"czportal{int(s.dataset)}")


def _objects(spec: str):
    spec = str(spec or "").strip().lower()
    if spec in ("", "none"):
        return None
    if spec == "all":
        return ()
    return tuple(x.strip() for x in spec.split(",") if x.strip())


def _wanted(a: dict, objs, gt_only: bool) -> bool:
    if objs is None or (gt_only and not a.get("groundTruthStatus")):
        return False
    return not objs or any(o in str(a.get("objectName", "")).lower() for o in objs)


def choose_tomogram(tomos: list[dict], voxel_spacing: float, processing: str) -> dict | None:
    """The run's tomogram to fetch: MRC available, of the processing asked for (raw first for "any"), at the voxel size
    asked for (nearest), else the portal-standard one, else the finest."""
    c = [t for t in tomos if t.get("httpsMrcFile")]
    if processing != "any":
        c = [t for t in c if str(t.get("processing", "")).lower() == processing]
    if not c:
        return None
    if voxel_spacing > 0:
        return min(c, key=lambda t: (abs(float(t["voxel_spacing"]) - voxel_spacing), not t.get("isPortalStandard")))
    std = [t for t in c if t.get("isPortalStandard")]
    return (std or sorted(c, key=lambda t: (float(t["voxel_spacing"]), str(t.get("processing")) != "raw")))[0]


def plan(s: CZPortalSettings, log=print) -> dict:
    """What the job fetches: {dataset, citation, licence, runs: [{run, tomogram, tiltseries, points, masks, skipped}]},
    sizes in bytes; refuses non-open licences (unless accept_licence) and selections over max_gb."""
    ds = dataset(int(s.dataset))
    meta = {}
    try:
        with _open(urllib.request.Request(ds["httpsPrefix"].rstrip("/") + "/dataset_metadata.json",
                                          headers={"User-Agent": UA}), TIMEOUT_S) as r:
            meta = json.loads(r.read().decode())
    except (urllib.error.URLError, OSError, ValueError, KeyError, AttributeError):
        pass
    lic = licence_of(meta)
    if not is_open(lic) and not s.accept_licence:
        raise PortalError(f"dataset {ds['id']} is released under {lic}, not an open licence: set accept_licence to "
                          "fetch it anyway")
    all_runs = runs(int(s.dataset))
    if s.runs:
        want = {str(r).strip() for r in s.runs}
        sel = [r for r in all_runs if r["name"] in want or str(r["id"]) in want]
        missing = sorted(want - {r["name"] for r in sel} - {str(r["id"]) for r in sel})
        if missing:
            raise PortalError(f"dataset {ds['id']} has no run {', '.join(missing)}")
    else:
        sel = all_runs[: int(s.max_runs)]
    objs = _objects(s.annotations)
    out, total, unknown = [], 0, 0
    for r in sel:
        d = run_detail(r["id"])
        item = dict(run=d["name"], run_id=d["id"], points=[], masks=[], skipped=[])
        t = choose_tomogram(d["tomograms"], float(s.voxel_spacing), s.processing) if s.tomogram else None
        if s.tomogram and t is None:
            item["skipped"].append(f"no {s.processing} MRC tomogram")
        item["tomogram"] = t
        vs = float(t["voxel_spacing"]) if t else float(s.voxel_spacing or 0)
        for k in d.get("capped") or ():
            item.setdefault("notes", []).append(f"more {k} than one query returns: only the first are considered")
        al_id = (t or {}).get("alignmentId")
        offset = any(int((t or {}).get(f"offset{x}") or 0) for x in "XYZ")
        if s.tiltseries:
            want_ts = ((t or {}).get("alignment") or {}).get("tiltseriesId")
            cands = [x for x in d["tiltseries"] if x.get("httpsMrcFile")]
            ts = next((x for x in cands if want_ts is not None and x["id"] == want_ts), None) or \
                (cands[0] if cands and want_ts is None else None)
            item["tiltseries"] = ts
            if ts is None:
                item["skipped"].append("no tilt series" + (" of the tomogram's alignment" if want_ts is not None else ""))
        for a in d["annotations"]:
            if not _wanted(a, objs, bool(s.ground_truth_only)):
                continue
            for f in a["files"]:
                rec = dict(annotation_id=a["id"], object=a["objectName"], object_id=a.get("objectId"),
                           ground_truth=bool(a.get("groundTruthStatus")), method=a.get("methodType"),
                           shape=f["shape"], format=f["format"], url=f["httpsPath"], size=int(f.get("fileSize") or 0),
                           voxel_spacing=f.get("voxel_spacing"), source=f.get("source"),
                           authors=a.get("authors", []), publication=a.get("annotationPublication"))
                same = vs <= 0 or (rec["voxel_spacing"] and abs(float(rec["voxel_spacing"]) - vs) < 1e-3)
                f_al = f.get("alignmentId")
                if t is not None and same and f_al is not None and al_id is not None and f_al != al_id:
                    item["skipped"].append(f"{a['objectName']} {f['shape']} (made on another alignment than the "
                                           "tomogram's)")
                    continue
                if t is not None and same and offset and f["shape"] in POINT_SHAPES + MASK_SHAPES:
                    item["skipped"].append(f"{a['objectName']} {f['shape']} (the tomogram is an offset part of the "
                                           "volume the annotation refers to)")
                    continue
                if f["shape"] in POINT_SHAPES and f["format"] == "ndjson" and same:
                    item["points"].append(rec)
                elif f["shape"] in MASK_SHAPES and f["format"] == "mrc" and same:
                    item["masks"].append(rec)
                elif not (f["shape"] in MASK_SHAPES and f["format"] == "zarr"):     # (each mask is also a .zarr)
                    item["skipped"].append(f"{a['objectName']} {f['shape']} {f['format']}"
                                           + ("" if same else f" at {rec['voxel_spacing']} Å"))
        sizes = ([int((t or {}).get("fileSizeMrc") or 0)] if t else []) + \
            ([int(item["tiltseries"].get("fileSizeMrc") or 0)] if item.get("tiltseries") else []) + \
            [x["size"] for x in item["points"] + item["masks"]]
        total += sum(sizes)
        unknown += sum(1 for z in sizes if z <= 0)
        out.append(item)
    if total > float(s.max_gb) * GB:
        raise PortalError(f"the selection is {total / GB:.1f} GB, more than max_gb {s.max_gb:g}: choose fewer runs "
                          "or raise max_gb")
    return dict(dataset=ds, licence=lic, citation=citation(ds), runs=out, bytes=total, unknown_sizes=unknown)


def _mrc_shape(path: str) -> tuple[tuple, float]:
    import mrcfile
    with mrcfile.mmap(path, permissive=True, mode="r") as m:
        return (int(m.header.nz), int(m.header.ny), int(m.header.nx)), float(m.voxel_size.x)


def picks_columns(name: str, X_vox: np.ndarray, R, shape_zyx: tuple, apix: float, tilt_range=(-60.0, 60.0),
                  tomo: int = 1, object_code: int = 0) -> dict:
    """Portal points (x y z voxels) as a TomoImportDynamo-form picks table: Celeris centred positions (Å, voxel n // 2
    at 0), poses (the OrientedPoint matrix as Mp; Ms = I), half sets alternating, a single-axis wedge of the tilt range."""
    from .tomo_pick import euler, particle_uids
    n = len(X_vox)
    nzyx = np.asarray(shape_zyx)
    X = (np.asarray(X_vox, np.float64) - (nzyx[::-1] // 2)) * float(apix)
    ang = euler(R) if R is not None else np.zeros((n, 3), np.float32)
    z = np.zeros(n, np.float32)
    return dict(uid=particle_uids(name, X), x_a=X[:, 0].astype(np.float32), y_a=X[:, 1].astype(np.float32),
                z_a=X[:, 2].astype(np.float32), score=np.ones(n, np.float32), keep=np.ones(n, bool), sub_rot=z,
                sub_tilt=z, sub_psi=z, rot=ang[:, 0], tilt=ang[:, 1], psi=ang[:, 2], tilt_prior=np.full(n, np.nan,
                np.float32), psi_prior=np.full(n, np.nan, np.float32), sphere=np.full(n, -1, np.int32),
                subset=(np.arange(n) % 2 + 1).astype(np.int8), tomo=np.full(n, tomo, np.int32),
                tag=np.arange(1, n + 1, dtype=np.int32), dyn_class=np.ones(n, np.int32), cc=np.zeros(n, np.float32),
                ftype=np.ones(n, np.int32), ymin=np.full(n, tilt_range[0], np.float32),
                ymax=np.full(n, tilt_range[1], np.float32), xmin=np.zeros(n, np.float32), xmax=np.zeros(n, np.float32),
                object_code=np.full(n, object_code, np.int32), oriented=np.full(n, R is not None))


@logged
def run_download(project: Project, job: Job, log=print) -> dict:
    """The job: plan, fetch, convert. Stop on its page (SIGTERM) ends it as cancelled. It does not resume: running it
    again (Restart moves the stopped run's files to Trash; a copy has a data folder of its own) fetches every file again."""
    from .empiar import _signals
    old = _signals()
    try:
        return _download(project, job, log)
    except InterruptedError:
        j = project.job(job)
        summ = dict(project.summary_of(j), state="stopped")
        log(f"[{j.name}] stopped; running it again fetches the files again (this run's files go to Trash on Restart)")
        if j.status == "running":
            project.set_status(j, "cancelled", summ)
        return summ
    finally:
        _signals(old)


def _download(project: Project, job: Job, log=print) -> dict:
    import threading
    job = project.job(job)
    s = settings_of(job, CZPortalSettings)
    tag = f"[{job.name}]"
    t0 = time.time()
    p = plan(s, log)
    ds = p["dataset"]
    log(f"{tag} dataset {ds['id']} ({ds.get('title', '')}): {len(p['runs'])} runs, {p['bytes'] / GB:.2f} GB; "
        f"licence {p['licence']}")
    stop = threading.Event()
    from . import tutorial as _tut
    _tut._sigterm_stop(stop)                     # (Stop on the page: SIGTERM)
    done = [0]
    budget = float(s.max_gb) * GB                # (files whose size the portal does not give count as they arrive)

    def prog(n):
        done[0] += n
        if done[0] > budget:
            raise PortalError(f"the download passed max_gb {s.max_gb:g}; stopped")
    root = job.data_path
    os.makedirs(os.path.join(job.path, "portal"), exist_ok=True)
    tables, info, labels, per, objects, warns = {}, {}, [], [], {}, []
    for k, item in enumerate(p["runs"], 1):
        name = safe_name(item["run"])               # (a remote name is never a path)
        d = os.path.join(root, name)
        rec = dict(run=name, run_id=item["run_id"], licence=p["licence"], citation=p["citation"], files=[])
        tomo_path, shape, apix = None, None, None
        t = item.get("tomogram")
        if t:
            tomo_path = fetch(t["httpsMrcFile"], os.path.join(d, "Tomograms", f"{name}.mrc"),
                              int(t.get("fileSizeMrc") or 0) or None, stop, prog)
            shape, apix = _mrc_shape(tomo_path)
            apix = float(t["voxel_spacing"]) or apix
            info[k] = dict(path=tomo_path, shape_zyx=list(shape), apix=apix, series=None, name=name, z_offset_a=0.0,
                           frame="own", portal_tomogram=t["id"], processing=t.get("processing"))
            rec["files"].append(dict(kind="tomogram", portal_id=t["id"], url=t["httpsMrcFile"], path=tomo_path,
                                     voxel_spacing=apix, processing=t.get("processing")))
            log(f"{tag} {name}: tomogram {shape[2]} x {shape[1]} x {shape[0]} at {apix:g} Å")
        ts = item.get("tiltseries")
        trange = (-60.0, 60.0)
        if ts:
            st = fetch(ts["httpsMrcFile"], os.path.join(d, "TiltSeries", f"{name}.mrc"),
                       int(ts.get("fileSizeMrc") or 0) or None, stop, prog)
            files = [dict(kind="tiltseries", portal_id=ts["id"], url=ts["httpsMrcFile"], path=st,
                          pixel_spacing=ts.get("pixelSpacing"), tilt_axis=ts.get("tiltAxis"))]
            if ts.get("httpsAngleList"):
                ang = fetch(ts["httpsAngleList"], os.path.join(d, "TiltSeries", f"{name}.rawtlt"), None, stop, prog)
                files.append(dict(kind="tilt_angles", url=ts["httpsAngleList"], path=ang))
            rec["files"] += files
            if ts.get("tiltMin") is not None:
                trange = (float(ts["tiltMin"]), float(ts["tiltMax"]))
        for a in item["points"]:
            f = fetch(a["url"], os.path.join(d, "Annotations", f"{int(a['annotation_id'])}_{safe_name(os.path.basename(a['url']))}"),
                      a["size"] or None, stop, prog)
            rec["files"].append(dict(kind="points", path=f, **{x: a[x] for x in ("annotation_id", "object", "shape",
                                                                                "ground_truth", "url", "source")}))
            if shape is None:
                warns.append(f"{name}: {a['object']} points kept as a file only (no tomogram fetched to place them)")
                continue
            X, R = read_points(f)
            code = objects.setdefault(a["object"], len(objects))
            c = picks_columns(name, X, R, shape, apix, trange, k, code)
            tables.setdefault(k, []).append(c)
            per.append(dict(run=name, object=a["object"], annotation_id=a["annotation_id"], picks=len(X),
                            oriented=R is not None, ground_truth=a["ground_truth"]))
            log(f"{tag} {name}: {len(X):,} {a['object']} {'oriented points' if R is not None else 'points'}")
        for a in item["masks"]:
            safe = safe_name(a["object"])
            f = fetch(a["url"], os.path.join(root, "Labels", f"{name}_{safe}_{a['annotation_id']}.mrc"),
                      a["size"] or None, stop, prog)
            labels.append(dict(run=name, object=a["object"], annotation_id=a["annotation_id"], path=f,
                               voxel_spacing=a["voxel_spacing"], ground_truth=a["ground_truth"], tomogram=tomo_path))
            rec["files"].append(dict(kind="mask", path=f, **{x: a[x] for x in ("annotation_id", "object", "url",
                                                                              "ground_truth", "source")}))
        for why in item["skipped"]:
            warns.append(f"{name}: {why} not fetched")
        warns += [f"{name}: {why}" for why in item.get("notes", [])]
        with open(os.path.join(job.path, "portal", f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
    with open(os.path.join(job.path, "portal", "citation.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(licence=p["licence"], **p["citation"]), fh, indent=1)
    if labels:
        with open(job.out("labels.json"), "w", encoding="utf-8") as fh:
            json.dump(labels, fh, indent=1)
    n_picks = 0
    if tables:
        from .dynamo_import import write_picks
        merged = {k: {c: np.concatenate([np.asarray(t[c]) for t in v]) for c in v[0]} for k, v in tables.items()}
        for k, c in merged.items():                  # (tags unique per tomogram)
            c["tag"] = np.arange(1, len(c["x_a"]) + 1, dtype=np.int32)
        write_picks(project, job, merged, info)
        n_picks = int(sum(len(c["x_a"]) for c in merged.values()))
    elif info:
        from .dynamo_import import write_picks
        write_picks(project, job, {}, info)
    summ = dict(dataset=ds["id"], title=ds.get("title", ""), runs=[r["run"] for r in p["runs"]], tomograms=len(info),
                picks=n_picks, objects={o: int(sum(x["picks"] for x in per if x["object"] == o)) for o in objects},
                object_codes=objects, per_annotation=per, labels=len(labels), bytes=done[0], licence=p["licence"],
                citation=p["citation"]["publications"], seconds=round(time.time() - t0, 1), warnings=warns)
    project.set_status(job, "finished", summ)
    log(f"{tag} {len(info)} tomograms, {n_picks:,} picks, {len(labels)} label volumes, {done[0] / GB:.2f} GB "
        f"({summ['seconds']:.0f} s)")
    return summ


def key(s: dict) -> str:
    def n(v):
        try:
            return f"{int(v):,}"
        except (TypeError, ValueError):
            return ""
    return f"dataset {s.get('dataset', '')} · {n(s.get('tomograms'))} tomograms · {n(s.get('picks'))} picks"


def spec():
    from .jobspec import JobSpec
    return JobSpec("DownloadCZPortal", "runs of a CryoET Data Portal dataset: tomograms, tilt series and annotations "
                   "(points as picks, segmentation masks as label volumes), with each item's licence and citation",
                   CZPortalSettings, (), make_job, run_download, key=key, holds=("picks",))
