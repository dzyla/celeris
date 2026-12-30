# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The maps of a Refine model in map page (modelreport.js / modelmap.js): which map is shown, and which one the model
editor (modelzone.py) refines against.

    choices(project, job)                     the job's map, its refinement's other maps (sharpened, unmasked, half maps,
                                              DensityModify / Sharpen of it), then every other map of the project (catalog)
    prepare(project, job, key, b)             that map on the job's map grid (box, pixel size, origin; mirrored as the
                                              job's map when the fit placed the model in the mirrored map), sharpened
                                              (b < 0) or blurred (b > 0) by exp(-b s^2 / 4): a float32 MRC file cached in
                                              data/NNN/model_edit/maps/ (KEEP newest), with its rmsd, mean and cc
    box_payload(path, centre_vox, radius_a, sampling=1)
                                              a float32 sub-box of it around a point (the page's mesh, Coot look); with
                                              sampling > 1 the sub-box on a finer grid (Fourier interpolation, below)

    read_panel / write_panel(project, job, ...)
                                              the page's Maps panel (modelmap.js): the maps loaded for the job, each with
                                              its own B, contour level (sigma), colour, visibility and style, the map the
                                              3D view holds, the row the editor refines against; kept per job in
                                              data/NNN/model_edit/maps_panel.json (PANEL_MAX rows at most)

A job refined against one half map (RefineModel use_half) is edited in that half alone (`work_half`): its menu holds
it, the page shows it, B filters it, and every other map - the full map, its sharpened or modified forms, the other
half - is refused, since each holds the free half that its FSC_work / FSC_free test needs unseen. A session saved
with edits refined against such a map (before the refusal) gives a job with use_half 0 and a warning
(modelzone.save_as_job).

Every map is brought onto the grid of the map the job's model trace names (model_trace.json "map": the page's voxel
frame), so atoms, the view and the editor's map term all keep one coordinate frame. Other grids are sampled in
physical coordinates, including their origins, with cubic interpolation and Gaussian antialiasing on downsampling.
Sharpening is low-passed with a raised cosine at the map's resolution: a plain exp(+|b| s^2 / 4) to Nyquist
amplifies the box corners' noise by e^7 at b -100 on a 0.9 A/px map, and the level in sigma then means nothing.

Sampling (the menu's "<map> · sampling x2", Coot's map sampling rate): the mesh's sub-box on a grid 1 / f of the
map's voxel (f = 1.5, 2, 2.5 or 3; `SAMPLINGS`), made per sub-box on request and never as a whole file (a 360^3 map
at x2 would be 1.5 GB): the cut is taken FINE_MARGIN voxels wider on every side, its mean subtracted and the extra
voxels tapered by a raised cosine, Fourier zero-padded (modelrefine.fourier_resize: the Nyquist plane split between
+-k, voxel zero kept, values on the same scale, so a level in rmsd means the same), and the margin cut off. The fine
points sit at file voxel start + j / f, start on the map's one lattice k / f whatever the centre (a sub-box fetched
again while moving draws its mesh through the same points): the frame stays the job's map's voxels (head start, step = 1 / f), so atoms,
the crosshair, measurements and sub-box fetches need no conversion. Against the whole map zero-padded (the exact
periodic interpolation; a 2.0 A map at 0.91 A/px, x2): rms difference 0.3 % of the map's rmsd, largest 3 - 5 % at a
radius of 15 - 25 A. The mesh shows it; the solid / transparent surface stays on the map's own grid (the 3D view is
shown at a load size of at most 384, at or below the map's own sampling for such a map), and the editor refines on
the job's grid whatever the sampling: interpolation adds no information.

Measured (scripts/modelmesh_bench.py, workstation CPU, torch FFT; local disk, page cache): a 360^3 float32 map at
0.917 A/px (CB1 077's map resampled from 240 px): B filter 0.11 s (blur) - 0.19 s (sharpen), read 0.06 s, write
0.08-0.14 s; then read from the cache. Sub-box from the mapped file: 15 A radius (48^3 with the margin) 0.04 ms, 25 A
(70^3) 0.1 ms; the isosurface in mapmesh.js (node) at 1.5 rms 2.1 ms (5.6k segments) / 6.6 ms (28.7k segments).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time

import numpy as np
from . import pathmap

KEEP = 12                        # prepared map files kept per job (the newest; the Maps panel shows up to PANEL_MAX at once)
B_LIMIT = 400.0                  # |b| at most (A^2)
MARGIN_A = 6.0                   # the mesh's sub-box reaches this far past the map radius: small moves need no new box
MAX_RADIUS_A = 60.0
SAMPLINGS = (1.5, 2.0, 2.5, 3.0)  # the menu's finer samplings of a map (x the map's voxels per A): the mesh's grid
FINE_MARGIN = 16                 # voxels of the map read past a fine sub-box on each side, the outer ones tapered
FINE_MAX = 160                   # points along an axis of a fine sub-box at most (else a lower sampling): 16 MB
_lock = threading.Lock()
_stats_mem: dict = {}            # (path, mtime, size) -> stats of a map file (the job's own map is never copied)


def _job(project, job):
    from .modelval import REPORT_JOBS
    j = project.job(job)
    if j.type not in REPORT_JOBS:
        raise ValueError(f"{j.name}: maps require a model report")
    return j


def _rel(project, p: str) -> str:
    """The page's name of a prepared map: its path in the project, or in a view-only server's cache "@viewer/..."
    (access.viewer_ref; the volume routes take it in that viewer's requests)."""
    from .access import viewer_ref
    return viewer_ref(p) or project.rel(p)


def map_dir(job) -> str:
    from .access import cache_path                     # (a view-only server's: its own folder, access.cache_path)
    return cache_path(os.path.join(job.data_path, "model_edit", "maps"))


def ref_path(project, job) -> str:
    """The map file the job's model trace is drawn on (its voxel frame): model_trace.json's "map", else the report's."""
    for name in ("model_trace.json", "report.json"):
        p = job.find(name)
        if not p:
            continue
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f).get("map")
        except (OSError, ValueError):
            continue
        if m:
            full = project.abs(m)
            if os.path.isfile(full):
                return full
    raise ValueError(f"{job.name}: no map file named by its model trace")


def work_half(project, job) -> int:
    """The half map (1 / 2) a RefineModel job refined against alone (use_half: the other half is its FSC_free test), 0
    for a job refined against the full map and for fits. Its editor refines and shows that half only (`choices`,
    `prepare`): the full map, its sharpened / modified forms and the other half all hold the free half's images."""
    from .modelval import FIT_JOBS
    if job.type in FIT_JOBS:
        return 0
    try:
        h = int((job.params or {}).get("use_half") or 0)
    except (TypeError, ValueError):
        return 0
    return h if h in (1, 2) else 0


def _work_half_file(project, job, h: int) -> tuple[str, dict | None]:
    """The work half's file and the header to read it with: the map job's own map header (its origin) when the half
    is on the map's grid - half maps are written beside their map, not always with its origin."""
    from .jobinputs import map_paths, parse_ref
    ref = job.params.get("map")
    if ref in (None, "", 0):
        raise ValueError(f"{job.name}: use_half {h} without a map job")
    mj, k = parse_ref(ref)
    mp = map_paths(project.job(mj), int(k or (job.params or {}).get("cls") or 0), project)
    p = mp.get(f"half{h}")
    if not p or not os.path.isfile(p):
        raise ValueError(f"{job.name}: half map {h} of its map job is missing")
    hh = _header(p)
    if mp.get("map") and os.path.isfile(mp["map"]):
        hm = _header(mp["map"])
        if hm["shape"] == hh["shape"] and abs(hm["apix"] - hh["apix"]) < 1e-4 * hh["apix"]:
            hh = dict(hh, origin=hm["origin"])
    return p, hh


def _header(path: str) -> dict:
    import mrcfile
    from .maputil import mrc_axes, zyx_shape
    from .modelval import _origin
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        shape = (int(h.nz), int(h.ny), int(h.nx))
        ap = float(f.voxel_size.x)
        sampling = np.array([float(f.voxel_size.x), float(f.voxel_size.y), float(f.voxel_size.z)])
        if not np.isfinite(sampling).all() or np.any(sampling <= 0) or not np.allclose(sampling, ap, rtol=1e-4):
            raise ValueError(f"{path}: editor maps require finite positive isotropic pixel sizes")
        axes = mrc_axes(h)
        shape = zyx_shape(shape, axes)
    return dict(shape=shape, apix=ap, origin=np.asarray(_origin(path, ap), float), axes=axes)


def _resolution(project, job) -> float:
    s = project.summary_of(job) or {}
    for k in ("resolution_a",):
        if s.get(k):
            return float(s[k])
    p = job.find("report.json")
    if p:
        try:
            with open(p, encoding="utf-8") as f:
                return float((json.load(f).get("summary") or {}).get("resolution_a") or 0.0)
        except (OSError, ValueError, TypeError):
            pass
    return 0.0


def _flipped(project, job) -> bool:
    """The job refined in the mirrored map (its fit placed the model there): other maps are mirrored the same way."""
    from .modelval import FIT_JOBS
    if job.type in FIT_JOBS:
        return bool((project.summary_of(job) or {}).get("hand_flipped"))
    from .modelval import mirrored_fit
    return mirrored_fit(project, job) is not None     # (its fit, or the fit behind the refinements before it)


# ------------------------------------------------------------------------------------------------ the list
_LABEL = {"map": "map", "masked": "masked map", "sharpened": "sharpened", "half1": "half map 1", "half2": "half map 2",
          "composite": "composite map", "imported": "imported map"}
_KINDS = tuple(_LABEL)


def choices(project, job) -> list[dict]:
    """The maps the page offers: {key, label, group, kind, job, file, box, apix, resolution_a}. key "job" = the job's own
    map (the one it refined against: the editor's start); others are project-relative paths."""
    from . import mapcatalog
    from .jobinputs import parse_ref
    j = _job(project, job)
    ref = ref_path(project, j)
    rel_ref = project.rel(ref)
    h = work_half(project, j)
    if h:                                     # refined against one half: that half alone (every other map holds the free one)
        p, _ = _work_half_file(project, j, h)
        return [dict(key="job", label=f"{os.path.basename(p)} (half map {h}, this job's map; the other half kept free)",
                     group="This job", kind=f"half{h}", job=j.name, file=os.path.basename(p),
                     resolution_a=_resolution(project, j) or None, free_half=3 - h)]
    out = [dict(key="job", label=f"{os.path.basename(ref)} (this job's map)", group="This job", kind="map",
                job=j.name, file=os.path.basename(ref), resolution_a=_resolution(project, j) or None)]
    try:
        recs = mapcatalog.records(project)
    except Exception:                          # noqa: BLE001 - a catalog that cannot be read: the job's map alone
        recs = []
    mj = j.params.get("map")
    mid = None
    if mj not in (None, "", 0):
        try:
            mid = int(project.job(parse_ref(mj)[0]).id)
        except (KeyError, ValueError):
            mid = None
    related = {mid} if mid is not None else set()
    if mid is not None:                       # jobs made from the map job: Sharpen, DensityModify, VolumeTools of it
        for r in project.jobs().itertuples():
            if r.type in ("Sharpen", "DensityModify", "VolumeTools", "LocalRefine") and r.status == "finished":
                try:
                    prm = json.loads(r.params) if isinstance(r.params, str) else dict(r.params or {})
                except (TypeError, ValueError):
                    prm = {}
                for k in ("refine", "map", "maps", "input", "halves"):
                    v = prm.get(k)
                    try:
                        if v not in (None, "", 0) and int(parse_ref(v)[0]) == mid:
                            related.add(int(r.id))
                    except (TypeError, ValueError, KeyError):
                        pass
    seen = {rel_ref}
    rows_rel, rows_other = [], []
    for r in recs:
        if r.get("kind") not in _KINDS or not r.get("path") or r["path"] in seen or not os.path.isfile(project.abs(r["path"])):
            continue
        seen.add(r["path"])
        label = f"{r['job_id']:03d} · {r['file']}" + (f" (class {r['cls']})" if r.get("cls") else "")
        d = dict(key=r["path"], label=label, what=_LABEL[r["kind"]], kind=r["kind"], job=r["job"], file=r["file"],
                 box=r.get("box"), apix=r.get("apix"), resolution_a=r.get("resolution_a"))
        (rows_rel if int(r["job_id"]) in related else rows_other).append(d)
    order = {k: i for i, k in enumerate(("sharpened", "map", "masked", "half1", "half2", "composite", "imported"))}
    rows_rel.sort(key=lambda d: (d["job"] != (project.job(mid).name if mid is not None else ""), d["job"], order.get(d["kind"], 9)))
    for d in rows_rel:
        d["group"] = "Its refinement"
    for d in rows_other[:80]:
        d["group"] = "Other maps of the project"
    return out + rows_rel + rows_other[:80]


def source_of(project, job, key: str) -> str:
    """The file a key names: the job's map (for a use_half job its work half), or a map file of the project (a path
    inside it; refused for a use_half job: it would hold the free half)."""
    h = work_half(project, job)
    if key in (None, "", "job"):
        return _work_half_file(project, job, h)[0] if h else ref_path(project, job)
    if h:
        raise ValueError(f"{job.name} refined against half map {h} alone: other maps hold half map {3 - h}, its "
                         "FSC_free test; edit it in its own half map")
    root = os.path.abspath(project.root)
    full = os.path.normpath(os.path.join(root, str(key)))
    if full.lower().endswith(".gz") and full.startswith(root + os.sep) and os.path.isfile(full):
        raise ValueError(f"{os.path.basename(full)} is compressed: Import a map decompresses it into a job of its own")
    if not full.startswith(root + os.sep):
        raise ValueError(f"{key!r} is outside the project: Upload… copies a map file into it (uploads/maps/)")
    if not os.path.isfile(full) or not full.lower().endswith((".mrc", ".map", ".ccp4")):
        raise ValueError(f"no map {key!r} in this project")
    return full


# ------------------------------------------------------------------------------------------------ preparing a map
def _stats(v: np.ndarray, ref: np.ndarray | None = None) -> dict:
    from .gallery import map_sd
    mean, sd = map_sd(v)                        # the map file's: every voxel (the viewers' sigma, gallery.map_sd)
    s = v[::2, ::2, ::2].astype(np.float64)
    out = dict(rms=sd, mean=mean, min=float(v.min()), max=float(v.max()))
    if ref is not None and ref.shape == v.shape:
        r = ref[::2, ::2, ::2].astype(np.float64)
        nz, ny, nx = s.shape                   # (any box: an ellipsoid inside it)
        zz, yy, xx = np.ogrid[:nz, :ny, :nx]
        inner = ((zz - nz / 2) / nz) ** 2 + ((yy - ny / 2) / ny) ** 2 + ((xx - nx / 2) / nx) ** 2 <= 0.45 ** 2
        a, b = s[inner] - s[inner].mean(), r[inner] - r[inner].mean()
        out["cc_job"] = round(float((a * b).sum() / max(math.sqrt((a * a).sum()) * math.sqrt((b * b).sum()), 1e-30)), 4)
    return out


def bfactor(v, apix: float, b: float, res_a: float = 0.0):
    """exp(-b s^2 / 4) in Fourier space (s in 1/A; b < 0 sharpens). Sharpening is low-passed by a raised cosine from
    1 / res_a to 1 / (0.9 res_a) (res_a 0: none). Returns a float32 numpy array."""
    import torch
    from .mapfilter import finite_map, sharpening_gain
    if not math.isfinite(apix) or apix <= 0 or not math.isfinite(res_a) or res_a < 0:
        raise ValueError("pixel size must be positive and resolution nonnegative, both finite")
    t = torch.as_tensor(np.asarray(v, np.float32))
    finite_map(t)
    n = t.shape
    f = torch.fft.rfftn(t)
    kz = torch.fft.fftfreq(n[0], apix)
    ky = torch.fft.fftfreq(n[1], apix)
    kx = torch.fft.rfftfreq(n[2], apix)
    s2 = kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
    w = torch.ones_like(s2)
    if b < 0 and res_a > 0:
        s = torch.sqrt(s2)
        lo, hi = 1.0 / res_a, 1.0 / (0.9 * res_a)
        w = torch.where(s <= lo, torch.ones_like(s), torch.where(s >= hi, torch.zeros_like(s),
                                                                     0.5 + 0.5 * torch.cos(math.pi * (s - lo) / (hi - lo))))
    f *= sharpening_gain(s2, b, w)
    del s2, w
    return finite_map(torch.fft.irfftn(f, s=n)).numpy().astype(np.float32, copy=False)


def _on_grid(v: np.ndarray, source: dict, target: dict) -> tuple[np.ndarray, bool]:
    """Sample source physical coordinates on the target grid, with zero beyond its box.

    Cubic interpolation; downsampling first applies a Gaussian antialias filter. Origins
    refer to voxel zero, and read_mrc has already placed the arrays in canonical z/y/x.
    """
    from scipy import ndimage
    scale = target["apix"] / source["apix"]
    offset = (target["origin"] - source["origin"])[::-1] / source["apix"]
    if v.shape == target["shape"] and abs(scale - 1) < 1e-6 and np.allclose(offset, 0, atol=1e-6):
        return v, False
    if scale > 1 + 1e-6:
        v = ndimage.gaussian_filter(v, 0.5 * math.sqrt(scale * scale - 1), mode="constant", cval=0)
    return ndimage.affine_transform(v, np.eye(3) * scale, offset, output_shape=target["shape"],
                                    order=3, mode="constant", cval=0).astype(np.float32, copy=False), True


def _evict(d: str, keep: set):
    try:
        fs = sorted((f for f in os.listdir(d) if f.endswith(".mrc")), key=lambda f: os.path.getmtime(os.path.join(d, f)))
    except OSError:
        return
    for f in fs[:max(0, len(fs) - KEEP)]:
        if os.path.join(d, f) in keep:
            continue
        for x in (f, f[:-4] + ".json"):
            try:
                os.remove(os.path.join(d, x))
            except OSError:
                pass


def _sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.abspath(path)}:{st.st_mtime_ns}:{st.st_size}"


def prepare(project, job, key: str = "job", b: float = 0.0, log=lambda *a: None) -> dict:
    """The map `key` on the job's map grid with b applied: {path, rel, key, b, label, rms, mean, min, max, cc_job (vs the
    job's map, before b), seconds, cached, flipped, resampled}. The job's own map at b 0 is its file itself."""
    from .maputil import read_mrc, write_mrc
    j = _job(project, job)
    key = key or "job"
    b = float(round(max(-B_LIMIT, min(B_LIMIT, float(b or 0.0)))))
    t0 = time.perf_counter()
    ref = ref_path(project, j)
    src = source_of(project, j, key)
    own = os.path.abspath(src) == os.path.abspath(ref)       # the trace's own file (not a use_half job's work half)
    src_header = _work_half_file(project, j, work_half(project, j))[1] if key == "job" and not own else None
    if b == 0 and own:                  # (also a key naming the trace's file: no copy is written below for it)
        sk = _sig(ref)
        if sk not in _stats_mem:
            v, _ = read_mrc(ref)
            _stats_mem[sk] = _stats(v)
        return dict(_stats_mem[sk], path=ref, rel=project.rel(ref), key=key, b=0.0, label=os.path.basename(ref),
                    seconds=round(time.perf_counter() - t0, 3), cached=True, flipped=False, resampled=False)
    # the hand: tried both ways when the job refined in the mirrored map (its fit's choice), the one that matches the
    # job's map kept (a refinement's maps get mirrored, a map already mirrored - the fit's own, a flipped copy - stays)
    flip_test = not own and _flipped(project, j)
    from .mapfilter import FILTER_VERSION
    res_a = _resolution(project, j)
    h = hashlib.sha1(f"{FILTER_VERSION}|{_sig(src)}|{_sig(ref)}|{int(flip_test)}|{res_a}".encode()).hexdigest()[:12]
    d = map_dir(j)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"{h}_b{int(b)}.mrc")
    side = out[:-4] + ".json"
    with _lock:
        if os.path.exists(out) and os.path.exists(side):
            try:
                with open(side, encoding="utf-8") as f:
                    info = json.load(f)
                os.utime(out)
                return dict(info, path=out, rel=_rel(project, out), seconds=round(time.perf_counter() - t0, 3), cached=True)
            except (OSError, ValueError):
                pass
    g = _header(ref)
    timing = {}
    base0 = os.path.join(d, f"{h}_b0.mrc")
    t1 = time.perf_counter()
    if not own and os.path.exists(base0) and os.path.exists(base0[:-4] + ".json"):
        v, _ = read_mrc(base0)
        with open(base0[:-4] + ".json", encoding="utf-8") as f:
            base_info = json.load(f)
    else:
        v, ap = read_mrc(src)
        if not own:
            v, resampled = _on_grid(v, src_header or _header(src), g)
        else:
            resampled = False
        from .mapfilter import finite_map
        import torch
        finite_map(torch.as_tensor(v))
        base_info = dict(key=key, label=os.path.basename(src), source=project.rel(src), flipped=False,
                         resampled=resampled, b=0.0)
        if not own:
            rv = read_mrc(ref)[0]
            st0 = _stats(v, rv)
            if flip_test:                     # the hand that matches the job's map (a map already mirrored stays)
                from .voltools import flip_hand
                vf = np.ascontiguousarray(flip_hand(v))
                st1 = _stats(vf, rv)
                if (st1.get("cc_job") or -1) > (st0.get("cc_job") or -1) + 0.02:
                    v, st0, st1 = vf, st1, st0
                    base_info["flipped"] = True
                base_info["cc_other_hand"] = st1.get("cc_job")
                del vf
            base_info.update(st0)
            del rv
            write_mrc(base0, v, g["apix"], origin_a=g["origin"])
            with open(base0[:-4] + ".json", "w", encoding="utf-8") as f:
                json.dump(base_info, f)
    timing["read_s"] = round(time.perf_counter() - t1, 3)
    if b != 0:
        t2 = time.perf_counter()
        v = bfactor(v, g["apix"], b, res_a)
        timing["filter_s"] = round(time.perf_counter() - t2, 3)
        t3 = time.perf_counter()
        info = dict(base_info, b=b, **_stats(v))
        info["cc_job"] = base_info.get("cc_job")
        write_mrc(out, v, g["apix"], origin_a=g["origin"])
        timing["write_s"] = round(time.perf_counter() - t3, 3)
        with open(side, "w", encoding="utf-8") as f:
            json.dump(info, f)
    else:
        info, out = base_info, base0
    _evict(d, {out, base0})
    log(f"[maps] {info['label']} b {b:+.0f} on the job's grid in {time.perf_counter() - t0:.2f} s {timing}")
    return dict(info, path=out, rel=_rel(project, out), seconds=round(time.perf_counter() - t0, 3), cached=False, timing=timing)


# ------------------------------------------------------------------------------------------------ sub-boxes for the mesh
_mm: dict = {}


def sampling_of(s) -> float:
    """A sampling factor of the menu: 1 (the map's own grid) or one of SAMPLINGS; anything else is refused."""
    try:
        f = float(s if s not in (None, "") else 1.0)
    except (TypeError, ValueError):
        raise ValueError(f"sampling {s!r}: a number") from None
    if abs(f - 1.0) < 1e-6:
        return 1.0
    for x in SAMPLINGS:
        if abs(f - x) < 1e-6:
            return x
    raise ValueError(f"sampling {s!r}: 1 or one of {', '.join(f'{x:g}' for x in SAMPLINGS)}")


def sampling_options(apix: float | None = None) -> list[dict]:
    """The menu's sampling entries: {s, label ("sampling x2"), grid_a (the mesh's grid in A, given the pixel size)}."""
    out = []
    for f in SAMPLINGS:
        d = dict(s=f, label=f"sampling \u00d7{f:g}")
        if apix:
            d["grid_a"] = round(float(apix) / f, 3)
        out.append(d)
    return out


def fourier_upsample(v, f: float) -> np.ndarray:
    """v (z, y, x) on a grid f times finer over the same field of view, by zero-padding its spectrum: n -> n f points per
    axis (n f must be whole), point j of the result at voxel j / f of v (voxel zero kept, the Nyquist plane split
    between +-k), values on v's scale. Periodic, as any discrete Fourier interpolation: a cut of a larger map wraps
    (fine_subbox's margin and taper)."""
    import torch
    from .modelrefine import fourier_resize
    t = torch.as_tensor(np.asarray(v, np.float32))
    shape = []
    for n in t.shape:
        m = n * f
        if abs(m - round(m)) > 1e-6:
            raise ValueError(f"{n} voxels x {f:g} is not a whole number of points")
        shape.append(int(round(m)))
    return fourier_resize(t, tuple(shape)).numpy().astype(np.float32, copy=False)


def _taper(n: int, lo_w: int, hi_w: int) -> np.ndarray:
    """1 inside, a raised cosine to ~0 over the first lo_w and the last hi_w points."""
    w = np.ones(n, np.float32)
    for k in range(lo_w):
        w[k] = 0.5 - 0.5 * math.cos(math.pi * (k + 0.5) / lo_w)
    for k in range(hi_w):
        w[n - 1 - k] = 0.5 - 0.5 * math.cos(math.pi * (k + 0.5) / hi_w)
    return w


def fine_period(f: float) -> int:
    """Whole voxels after which the grid of sampling f repeats (f = p / q: q) - 2 for 1.5 and 2.5, 1 for 2 and 3."""
    from fractions import Fraction
    return Fraction(float(f)).limit_denominator(8).denominator


def _fine(data, lo, hi, f: float, cut) -> tuple[np.ndarray, list[float]]:
    """The map's voxels lo .. hi - 1 (z, y, x; whole numbers) on a grid f times finer: points on the map's one lattice
    k / f (fine_period) from the first at or after lo up to hi - 1. cut(a, b) reads the map's voxels a .. b - 1 (smoothed as the view when it smooths). Returns (array, start
    in the file's voxels)."""
    N = np.asarray(data.shape)
    # the fine points sit at elo + j / f: elo a whole multiple of the lattice's period (2 voxels at f 1.5 and 2.5, 1 at
    # 2 and 3), so every sub-box puts them on ONE lattice of the map - a sub-box fetched again about a moved centre
    # draws its mesh through the same points (at 2.5 an odd shift of the cut put them half a fine step off: the mesh
    # changed shape at each fetch while moving)
    P = fine_period(f)
    elo = (np.maximum(0, lo - FINE_MARGIN) // P) * P
    ehi = np.minimum(N, hi + FINE_MARGIN)
    def odd(n) -> bool:                        # n f not whole
        return abs(n * f - round(n * f)) > 1e-6
    for d in range(3):                         # n f whole: more voxels past the far end (fewer at the box's end)
        while odd(ehi[d] - elo[d]) and ehi[d] < N[d]:
            ehi[d] += 1
        while odd(ehi[d] - elo[d]):
            ehi[d] -= 1
    v = np.asarray(cut(elo, ehi), np.float32)
    mu = float(v.mean())
    w = [_taper(int(ehi[d] - elo[d]), int(min(FINE_MARGIN, lo[d] - elo[d])), int(min(FINE_MARGIN, ehi[d] - hi[d])))
         for d in range(3)]
    v = (v - mu) * w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]
    up = fourier_upsample(v, f) + mu
    a = [int(math.ceil((lo[d] - elo[d]) * f - 1e-6)) for d in range(3)]
    b = [min(up.shape[d], int(math.floor((min(hi[d], ehi[d]) - 1 - elo[d]) * f + 1e-6)) + 1) for d in range(3)]
    out = np.ascontiguousarray(up[a[0]:b[0], a[1]:b[1], a[2]:b[2]])
    return out, [float(elo[d] + a[d] / f) for d in range(3)]


def subbox(path: str, centre_vox, radius_a: float, apix: float | None = None,
           smooth_a: float = 0.0, sampling: float = 1.0) -> tuple[dict, np.ndarray]:
    """A float32 cube of the map file around a point (voxel x, y, z of the file): radius_a + MARGIN_A each way, clipped to
    the box. Returns ({start: [z, y, x], size: [z, y, x], apix}, array (z, y, x)). smooth_a > 0: Gaussian of that sigma
    (A), as the 3D view smooths a rough map (gallery.volume_payload: one shown voxel, head smooth_a), so the page's mesh
    and its solid / transparent surface show the same map at a level; read with a 4 sigma border, so the cube equals
    the whole map smoothed (scipy's truncate 4). sampling f > 1 (SAMPLINGS): the same cube on a grid f times finer
    (_fine: Fourier interpolation of a wider cut, smoothed first when smooth_a); head start is then in the file's
    voxels (not whole), step = 1 / f, sampling = f; at most FINE_MAX points an axis (a lower f of SAMPLINGS else, or
    1: head sampling says which)."""
    import mrcfile
    from .maputil import mrc_axes, read_mrc
    st = os.stat(path)
    k = (path, st.st_mtime_ns, st.st_size)
    with _lock:
        m = _mm.get(k)
        if m is None:
            for old in list(_mm):
                if old[0] == path:
                    _mm.pop(old)
            f = mrcfile.mmap(path, "r", permissive=True)
            if mrc_axes(f.header) != (1, 2, 3):       # another axis order: read whole, (z, y, x)
                arr, ap = read_mrc(path)
                f.close()
                m = dict(data=arr, apix=ap)
            else:
                m = dict(data=f.data, apix=float(f.voxel_size.x), f=f)
            while len(_mm) >= 10:                     # (the Maps panel: up to PANEL_MAX maps' files mapped at once)
                o = _mm.pop(next(iter(_mm)))
                if o.get("f") is not None:
                    o["f"].close()
            _mm[k] = m
    ap = float(apix or m["apix"])
    data = m["data"]
    r = int(math.ceil((min(float(radius_a), MAX_RADIUS_A) + MARGIN_A) / ap))
    c = np.asarray(centre_vox, float)[::-1]                # z, y, x
    lo = np.maximum(0, np.floor(c - r).astype(int))
    hi = np.minimum(np.asarray(data.shape), np.ceil(c + r).astype(int) + 1)
    if np.any(hi - lo < 2):
        return dict(start=[0, 0, 0], size=[0, 0, 0], apix=ap), np.zeros(0, np.float32)
    sig = float(smooth_a) / ap if smooth_a and smooth_a > 0 else 0.0

    def cut(a, b):                             # the map's voxels a .. b - 1, smoothed as the view (4 sigma border)
        if sig <= 0:
            return np.ascontiguousarray(data[a[0]:b[0], a[1]:b[1], a[2]:b[2]], dtype=np.float32)
        from scipy import ndimage
        pad = int(math.ceil(4 * sig)) + 1
        plo, phi = np.maximum(0, a - pad), np.minimum(np.asarray(data.shape), b + pad)
        big = ndimage.gaussian_filter(np.asarray(data[plo[0]:phi[0], plo[1]:phi[1], plo[2]:phi[2]], dtype=np.float32), sig)
        o = a - plo
        return np.ascontiguousarray(big[o[0]:o[0] + b[0] - a[0], o[1]:o[1] + b[1] - a[1], o[2]:o[2] + b[2] - a[2]])

    fs = sampling_of(sampling)
    # a large radius: the finest sampling that keeps the cube small - decided from the radius alone (the unclipped
    # cube), so the sampling does not change as the centre moves or nears the map's edge
    while fs > 1 and (2 * r + 2) * fs > FINE_MAX:
        lower = [x for x in SAMPLINGS if x < fs]
        fs = lower[-1] if lower else 1.0
    if fs > 1:
        sub, start = _fine(data, lo, hi, fs, cut)
        head = dict(start=[float(x) for x in start], size=[int(x) for x in sub.shape], apix=ap, step=1.0 / fs, sampling=fs)
    else:
        sub = cut(lo, hi)
        head = dict(start=[int(x) for x in lo], size=[int(x) for x in sub.shape], apix=ap)
        if sampling_of(sampling) > 1:
            head["sampling"] = 1.0
    if sig > 0:
        head["smooth_a"] = round(float(smooth_a), 3)
    return head, sub


def box_payload(path: str, centre_vox, radius_a: float, extra: dict | None = None, smooth_a: float = 0.0,
                sampling: float = 1.0) -> bytes:
    """subbox as one binary answer: uint32 header length, JSON header (padded to 4 bytes), float32 voxels (z, y, x)."""
    head, sub = subbox(path, centre_vox, radius_a, smooth_a=smooth_a, sampling=sampling)
    head.update(extra or {})
    hb = json.dumps(head).encode()
    hb += b" " * ((-len(hb)) % 4)
    return np.uint32(len(hb)).tobytes() + hb + sub.astype("<f4").tobytes()


# ------------------------------------------------------------------------------------------------ the Maps panel's state
# The page's Maps panel (modelmap.js, its pure state in mappanel.js): the maps loaded for a job, each with its own B,
# contour level (in its rmsd), colour, visibility and style, the one shown by the 3D view's raymarcher (`view`), the row
# chosen for the wheel (`active`), the row the editor refines against (`target_id`: the page's choice; what the editor
# applied is state.json's "target", `applied_target`) and the mesh sampling shared by every mesh. Kept per job in
# data/NNN/model_edit/maps_panel.json, so a reload or another browser opens the same maps; the browser keeps only viewing
# preferences. Written by the dashboard's own process (no editing process needed).
PANEL_FILE = "maps_panel.json"
PANEL_MAX = 8                    # maps in the panel at most (each mesh its own sub-box per view centre)
PANEL_COLOURS = ("coot", "orange", "green", "magenta", "yellow", "cyan", "red", "grey", "white", "light")   # (mappanel.js PALETTE)
PANEL_STYLES = ("mesh", "surface")
DIFF_KEY = "__diff"              # the difference map of the present model (the editor's op difference): shown, never refined against
SIGMA_LIMIT = 50.0


def panel_path(job) -> str:
    return os.path.join(job.data_path, "model_edit", PANEL_FILE)


def applied_target(job) -> dict:
    """The map the editor refines against now, as its state.json records it ({map, b}; the job's map, B 0, without one:
    a session that never chose another, or one from before the record)."""
    p = os.path.join(job.data_path, "model_edit", "state.json")
    try:
        with open(p, encoding="utf-8") as f:
            t = json.load(f).get("target")
    except (OSError, ValueError):
        t = None
    if isinstance(t, dict) and t.get("map"):
        return dict(map=str(t["map"]), b=float(t.get("b") or 0.0))
    return dict(map="job", b=0.0)


def _panel_key(project, j, key) -> str:
    """A row's key checked (the job's map, the difference map, or a map file of the project, made project-relative);
    ValueError when the job may not show it (a use_half job: only its own half) or it is not a map of the project."""
    key = str(key or "job")
    if key == "job":
        return key
    if key == DIFF_KEY:
        if work_half(project, j):
            raise ValueError(f"{j.name} refined against half map {work_half(project, j)} alone: the difference map uses "
                             f"both halves, half map {3 - work_half(project, j)} among them (its FSC_free test)")
        return key
    return project.rel(source_of(project, j, key))


def panel_clean(project, job, panel: dict, strict: bool = True) -> dict:
    """The panel's state checked and put in order: at most PANEL_MAX rows {id, key, b, visible, style, colour, sigma,
    label}, ids unique, B within B_LIMIT (whole A^2), sigma finite within SIGMA_LIMIT or None, at most one "surface"
    row (the 3D view's: `view` is it, else a mesh row the view holds), `active` and `target_id` naming rows. strict: a
    row the job may not show refuses the whole state (ValueError, the reason); else it is left out and named in
    `dropped` (a map deleted since). The target row is never the difference map, and for a use_half job only its half."""
    import re
    j = _job(project, job)
    if not isinstance(panel, dict):
        raise ValueError("the maps panel's state is an object")
    rows, ids, dropped = [], set(), []
    for r in (panel.get("maps") or [])[:PANEL_MAX * 2]:
        if not isinstance(r, dict):
            continue
        try:
            key = _panel_key(project, j, r.get("key"))
        except ValueError as e:
            if strict:
                raise
            dropped.append(dict(key=str(r.get("key")), why=str(e)))
            continue
        rid = str(r.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", rid) or rid in ids:
            rid = next(f"m{k}" for k in range(1, 99) if f"m{k}" not in ids)
        ids.add(rid)
        try:
            b = float(r.get("b") or 0.0)
        except (TypeError, ValueError):
            b = 0.0
        b = float(round(max(-B_LIMIT, min(B_LIMIT, b)))) if math.isfinite(b) else 0.0
        sg = r.get("sigma")
        try:
            sg = None if sg is None or sg == "" else float(sg)
        except (TypeError, ValueError):
            sg = None
        if sg is not None and not math.isfinite(sg):
            sg = None
        if sg is not None:
            sg = round(max(-SIGMA_LIMIT, min(SIGMA_LIMIT, sg)), 3)
        col = str(r.get("colour") or "")
        rows.append(dict(id=rid, key=key, b=0.0 if key == DIFF_KEY else b, visible=r.get("visible", True) is not False,
                         style=r.get("style") if r.get("style") in PANEL_STYLES and key != DIFF_KEY else "mesh",
                         colour=col if col in PANEL_COLOURS else PANEL_COLOURS[len(rows) % len(PANEL_COLOURS)],
                         sigma=sg, label=str(r.get("label") or "")[:200]))
        if len(rows) >= PANEL_MAX:
            break
    if not rows:
        rows = [dict(id="m1", key="job", b=0.0, visible=True, style="surface", colour=PANEL_COLOURS[0], sigma=None, label="")]
    surf = [r for r in rows if r["style"] == "surface"]
    for r in surf[1:]:                                  # (one map is raymarched at a time)
        r["style"] = "mesh"
    by = {r["id"]: r for r in rows}
    view = surf[0]["id"] if surf else (panel.get("view") if panel.get("view") in by and by[panel.get("view")]["key"] != DIFF_KEY else None)
    if view is None:
        view = next((r["id"] for r in rows if r["key"] != DIFF_KEY), None)
    if view is None:                                    # (only difference maps: the job's map for the view)
        rows.insert(0, dict(id=next(f"m{k}" for k in range(1, 99) if f"m{k}" not in by), key="job", b=0.0, visible=True,
                            style="surface", colour=PANEL_COLOURS[0], sigma=None, label=""))
        by = {r["id"]: r for r in rows}
        view = rows[0]["id"]
    tid = panel.get("target_id")
    if tid not in by or by[tid]["key"] == DIFF_KEY or (work_half(project, j) and by[tid]["key"] != "job"):
        tid = None
    act = panel.get("active") if panel.get("active") in by else view
    try:
        smp = sampling_of(panel.get("sampling", 1))
    except ValueError:
        smp = 1.0
    out = dict(version=1, maps=rows, view=view, active=act, target_id=tid, sampling=smp,
               target_pending=bool(panel.get("target_pending")) and tid is not None)   # (chosen before the editor ran)
    if dropped:
        out["dropped"] = dropped
    return out


def read_panel(project, job) -> dict | None:
    """The job's saved panel (panel_clean, maps the job can no longer show left out and named), or None (none saved)."""
    j = _job(project, job)
    try:
        with open(panel_path(j), encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return None
    try:
        return panel_clean(project, j, raw, strict=False)
    except ValueError:
        return None


def write_panel(project, job, panel: dict) -> dict:
    """The panel's state checked (panel_clean, strict) and written atomically; returns what was written."""
    j = _job(project, job)
    if j.status == "deleted":                  # (a save sent as the page closed: it made data/NNN again beside the Trash)
        raise ValueError(f"{j.name} is deleted: its maps are not kept")
    out = panel_clean(project, j, panel, strict=True)
    out["saved"] = time.time()
    p = panel_path(j)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    pathmap.replace(tmp, p)
    return out
