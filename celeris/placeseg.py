# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Segmentations in a Place molecules scene (placemol.py): membranes of a MembraneSegment job (its label maps,
data/NNN/Membranes/<series>_labels.mrc) or any label / probability MRC on a tomogram's grid, drawn as surfaces in the
tomogram beside the molecules, and each copy's distance to the nearest segmented voxel (colour by distance to a membrane).

A label map (integer values, 0 = background) keeps its labels; a mask (0 / 1) or a probability map (real values, cut at
`level`) is labelled by its connected pieces of at least MIN_VOXELS voxels. Its grid is the tomogram's frame: a MembraneSegment job's
labels are centred like their reconstruction (voxel i at -(n // 2) a + i a, plus its z offset); a file covers the
tomogram's volume from the same corner, voxel size from its header, so a map of another voxel size (a segmentation
of the binned tomogram) lands in place to the voxel's centre; a map whose extent differs from the
tomogram's by more than 2 % is refused.

Surfaces: the labels binned 2 and 4 times (a voxel is labelled when any of its subvoxels is: thin membranes stay
closed), the label mask smoothed by a Gaussian of 0.8 binned voxels and cut at 0.3 by surface nets (membranes.surface_nets),
each vertex taking the label of the nearest labelled voxel (its colour index on the page). Vertices are Å in the
tomogram's frame. Distances: the Euclidean distance transform of the background on the 2x binned grid, read at each
copy's centre.
"""
from __future__ import annotations

import os
import re

import numpy as np
from . import pathmap

SEG_BINS = (2, 4)                       # the surfaces' levels of detail: the label grid binned this many times
MIN_VOXELS = 30                         # pieces of a thresholded probability map smaller than this (full grid) are left out
SMOOTH = 0.8                            # Gaussian (binned voxels) of the label mask before the surface
CUT = 0.3                               # the level of the smoothed mask (0.5 broke thin sheets into holes at bin 4)
EXTENT_TOL = 0.02                       # the segmentation's extent may differ from the tomogram's by this much
SEG_COLORS = ("#d9c9a3", "#9fc6d9", "#c9a3d9", "#a3d9b1")


def is_file(ref) -> bool:
    return str(ref).lower().endswith((".mrc", ".map", ".rec"))


def sources(project, refs, unit_names: list) -> list:
    """[{key, label, kind, ref, files: {unit: absolute path}}] of the segmentation references (MembraneSegment jobs or
    MRC files); units without a file are left out of that source."""
    out = []
    for i, ref in enumerate(r for r in (refs or ()) if r not in (None, "", 0)):
        key = f"s{i + 1}"
        if is_file(ref):
            p = project.abs(str(ref))
            if not os.path.exists(p):
                raise FileNotFoundError(f"segmentation: no file {ref}")
            base = os.path.basename(p)
            hit = [u for u in unit_names if re.search(rf"(^|[^A-Za-z0-9]){re.escape(u)}([^A-Za-z0-9]|$)", base)]
            files = {hit[0]: p} if hit else ({unit_names[0]: p} if len(unit_names) == 1 else {})
            out.append(dict(key=key, label=base, kind="file", ref=str(ref), files=files))
            continue
        j = project.job(int(str(ref).split(":")[0]))
        if j.type != "MembraneSegment":
            raise ValueError(f"segmentation: a MembraneSegment job or an .mrc file, not {j.name}")
        d = os.path.join(j.data_path, "Membranes")
        files = {u: os.path.join(d, f"{u}_labels.mrc") for u in unit_names
                 if os.path.exists(os.path.join(d, f"{u}_labels.mrc"))}
        from .membranes import label_z_offsets
        zoff = label_z_offsets(project, j, list(files))                   # (the frame the labels lie in)
        out.append(dict(key=key, label=f"{j.name} membranes", kind="membranes", ref=str(j.id), files=files, job=j.id,
                        z_offset_a=zoff))
    return out


def read_labels(path: str, level: float = 0.5) -> tuple:
    """(labels int32 (z, y, x), voxel size, kind): 'labels' (integer values above 1: kept), 'mask' (0 / 1: its
    connected pieces) or 'probability' (real values: the pieces above `level`)."""
    import mrcfile
    from scipy import ndimage
    with mrcfile.open(path, permissive=True) as m:
        v = np.asarray(m.data)
        apix = float(m.voxel_size.x) or 1.0
    if v.ndim != 3:
        raise ValueError(f"{os.path.basename(path)}: not a 3D map")
    integer = np.issubdtype(v.dtype, np.integer)
    if not integer:
        s = v[:: max(1, v.shape[0] // 16)]
        integer = bool(np.all(np.isfinite(s)) and np.all(s == np.round(s)) and float(s.max()) > 1)
    if integer:
        return np.asarray(v, np.int32), apix, "labels"
    binary = bool(np.isin(np.unique(v[:: max(1, v.shape[0] // 16)]), (0, 1)).all())
    lab, n = ndimage.label(np.asarray(v, np.float32) >= (0.5 if binary else level))
    if n:
        size = np.bincount(lab.ravel(), minlength=n + 1)
        small = size < MIN_VOXELS
        small[0] = False
        if small.any():
            keep = np.arange(n + 1)
            keep[small] = 0
            lab = keep[lab]
    return lab.astype(np.int32), apix, "mask" if binary else "probability"


SEG_GRIDS = ("binned", "centred")       # PlaceMolecules seg_grid: how a coarser segmentation file sits on its tomogram


def frame(lab_shape, apix: float, U: dict, z_offset_a: float | None = None, grid: str = "binned") -> np.ndarray:
    """origin (x, y, z Å of voxel 0) of a segmentation on unit U's frame; refuses another extent. z_offset_a: the z
    offset of the reconstruction the segmentation was made on (a MembraneSegment job's, membranes.label_z_offset),
    when known: that reconstruction's own centred grid. Else a file, placed as `grid` says (SEG_GRIDS; no file says
    which it is, and on the tomogram's own voxel size the two are the same): binned = the tomogram's volume, the same
    corner; centred = a grid of its own, voxel n // 2 on the tomogram's voxel N // 2 (with its z offset)."""
    if grid not in SEG_GRIDS:
        raise ValueError(f"a segmentation's grid is one of {', '.join(SEG_GRIDS)}, not {grid!r}")
    nz, ny, nx = lab_shape
    ext = np.array([nx, ny, nz], np.float64) * apix
    ue = np.array(U["shape"][::-1], np.float64) * float(U["apix"])
    if np.any(np.abs(ext - ue) > EXTENT_TOL * ue + 1.5 * max(apix, float(U["apix"]))):
        raise ValueError(f"the segmentation covers {np.round(ext).astype(int).tolist()} Å, the tomogram "
                         f"{U['name']} {np.round(ue).astype(int).tolist()} Å: not the same volume")
    if z_offset_a is not None:
        # a reconstruction's own grid (a MembraneSegment job's labels): centred like every tomogram, voxel n // 2 at 0
        return np.array([-(nx // 2) * apix, -(ny // 2) * apix, -(nz // 2) * apix + float(z_offset_a)])
    A, O = float(U["apix"]), np.asarray(U["origin_a"], np.float64)[:3]
    if grid == "centred":
        N = np.array(U["shape"][::-1])
        return O + (N // 2) * A - np.array([nx // 2, ny // 2, nz // 2]) * apix
    # a file on the tomogram's volume: the two grids share the volume's corner, so voxel 0's centre is the tomogram's
    # less half a tomogram voxel plus half a segmentation voxel (the same grid: the tomogram's origin; a tomogram
    # binned b times: its voxel 0 is the mean of the first b tomogram voxels, (b - 1) / 2 voxels in - centring it by
    # n // 2 placed it half a tomogram voxel off on every axis)
    return O + 0.5 * (apix - A)


def binned(lab: np.ndarray, b: int) -> np.ndarray:
    """Labels on a grid b times coarser: the largest label among each block's voxels (0 only when all are 0)."""
    if b == 1:
        return lab
    z, y, x = (s // b * b for s in lab.shape)
    v = lab[:z, :y, :x].reshape(z // b, b, y // b, b, x // b, b)
    return v.max(axis=(1, 3, 5))


def surfaces(lab: np.ndarray, apix: float, origin, bins=SEG_BINS) -> list:
    """The levels of detail: [{V (Å, tomogram frame), T, N, lab (uint8 colour index per vertex), grid, labels}]."""
    from scipy import ndimage
    from .membranes import surface_nets
    out = []
    for b in bins:
        lb = binned(lab, b)
        if not (lb > 0).any():
            continue
        f = ndimage.gaussian_filter(np.pad((lb > 0).astype(np.float32), 2), SMOOTH)
        V, T = surface_nets(f, CUT)
        if not len(T):
            continue
        idx = ndimage.distance_transform_edt(np.pad(lb, 2) == 0, return_distances=False, return_indices=True)
        vi = np.clip(np.round(V[:, ::-1]).astype(np.int64), 0, np.array(f.shape) - 1)       # (z, y, x) voxels
        nearest = np.pad(lb, 2)[idx[0][tuple(vi.T)], idx[1][tuple(vi.T)], idx[2][tuple(vi.T)]]
        g = np.stack(np.gradient(f), axis=0)                                 # (z, y, x) gradient: normals point out
        n = np.stack([g[2][tuple(vi.T)], g[1][tuple(vi.T)], g[0][tuple(vi.T)]], axis=1)
        n = -n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        Va = ((V - 2) * b + (b - 1) / 2) * apix + np.asarray(origin, np.float64)     # a binned voxel's centre
        out.append(dict(V=Va.astype(np.float32), T=T.astype(np.uint32), N=n.astype(np.float32),
                        lab=np.where(nearest > 0, nearest % 255 + 1, 0).astype(np.uint8), grid=int(max(lb.shape)), level=CUT,
                        labels=int(len(np.unique(lb)) - 1)))
    return out


def distances(lab: np.ndarray, apix: float, origin, xyz: np.ndarray, b: int = 2) -> np.ndarray:
    """Å from each point (x, y, z Å) to the nearest labelled voxel (on the b x binned grid; NaN outside the grid)."""
    from scipy import ndimage
    lb = binned(lab, b) > 0
    if not lb.any() or not len(xyz):
        return np.full(len(xyz), np.nan)
    d = ndimage.distance_transform_edt(~lb, sampling=b * apix)
    v = (np.asarray(xyz, np.float64) - np.asarray(origin, np.float64) + 0.5 * apix) / (b * apix) - 0.5
    i = np.round(v[:, ::-1]).astype(np.int64)                                # (z, y, x)
    ok = np.all((i >= 0) & (i < np.array(lb.shape)), axis=1)
    out = np.full(len(xyz), np.nan)
    out[ok] = d[tuple(i[ok].T)]
    return out


def seg_path(job, key: str, unit: str, lod: int) -> str:
    return os.path.join(job.data_path, "segments", f"{key}_{unit}_lod{int(lod)}.bin")


def build(project, job, refs, units: dict, insts: dict, level: float = 0.5, log=print, grid: str = "binned") -> list:
    """The segmentation part of a scene: meshes written to data/NNN/segments, membrane_a set on every copy of a
    tomogram with a segmentation (the nearest of all of them); returns scene.json's `segments` entries."""
    import time
    from .placemol import mesh_bytes
    srcs = sources(project, refs, list(units))
    os.makedirs(os.path.join(job.data_path, "segments"), exist_ok=True)
    out, near = [], {}
    for si, s in enumerate(srcs):
        ent = dict(key=s["key"], label=s["label"], kind=s["kind"], ref=s["ref"], color=SEG_COLORS[si % len(SEG_COLORS)],
                   units={})
        for un, p in s["files"].items():
            t0 = time.time()
            U = units[un]
            lab, apix, kind = read_labels(p, level)
            # (a MembraneSegment job's labels whose z offset is not known: its reconstruction's grid, centred - seg_grid
            # is for files)
            o = frame(lab.shape, apix, U, (s.get("z_offset_a") or {}).get(un), grid if s["kind"] == "file" else "centred")
            lods = surfaces(lab, apix, o)
            if not lods:
                log(f"[place] {s['label']} in {un}: nothing segmented")
                continue
            ext = np.array(lab.shape[::-1], np.float64) * apix
            for i, m in enumerate(lods):
                b = mesh_bytes(m, dict(type=s["key"], lod=i, radius_a=float(0.5 * np.linalg.norm(ext)), labels=True))
                q = seg_path(job, s["key"], un, i)
                with open(q + ".tmp", "wb") as fh:
                    fh.write(b)
                pathmap.replace(q + ".tmp", q)
            exp = os.path.join(job.path, "exports")
            os.makedirs(exp, exist_ok=True)
            obj = f"{un}_{s['key']}.obj"
            obj_for_chimerax(os.path.join(exp, obj), lods[0], U["origin_a"], f"{s['label']} {un}")
            ent.setdefault("_lods", {})[un] = lods
            ent["units"][un] = dict(path=project.rel(p), kind=kind, apix=apix, labels=lods[0]["labels"], obj=obj,
                                    radius_a=round(float(0.5 * np.linalg.norm(ext)), 1),
                                    lods=[dict(grid=m["grid"], triangles=int(len(m["T"]))) for m in lods])
            for k, d in insts.get(un, {}).items():
                dd = distances(lab, apix, o, d["xyz"])
                near.setdefault((un, k), []).append(dd)
            log(f"[place] {s['label']} in {un}: {lods[0]['labels']} pieces ({kind}), " +
                ", ".join(f"grid {m['grid']}: {len(m['T']):,}" for m in lods) + f" triangles ({time.time() - t0:.1f} s)")
        out.append(ent)
    for (un, k), ds in near.items():
        insts[un][k]["membrane_a"] = np.fmin.reduce(np.stack(ds), axis=0)
    return out


MAX_SMOOTH = 200                        # Taubin smoothing rounds a segmentation's surface may take (the Studio's smooth)
SMOOTH_MIN_PIECE = 300                  # ... its pieces of fewer vertices (and under 0.2 % of the surface) stay as segmented
SMOOTH_TAG = "pk"                       # cached smoothed surfaces' suffix (_t<rounds><tag>.bin): k = small pieces kept as
                                        # segmented (files made before, tag pc, left them out: not reused)


def big_pieces(T: np.ndarray, nv: int, keep_min: int = SMOOTH_MIN_PIECE) -> np.ndarray:
    """The triangles of the surface's connected pieces of at least max(keep_min, 0.2 % of the vertices) vertices: the
    pieces Taubin smoothing is applied to (smoothed_bytes; the smaller ones stay as segmented - a small vesicle, a
    speck, a closed bubble inside a membrane)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    if len(T) == 0:
        return T
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]])
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    n, lab = connected_components(A, directed=False)
    size = np.bincount(lab, minlength=n)
    ok = size >= max(int(keep_min), int(0.002 * nv))
    return T[ok[lab[T[:, 0]]]]


def taubin(V: np.ndarray, T: np.ndarray, rounds: int, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """The mesh's vertices after `rounds` of Taubin smoothing (Taubin 1995: a Laplacian step lam, then an inflating step
    mu, so a surface is smoothed without shrinking): each vertex moves toward (then away from) the mean of its
    neighbours. Boundary and topology stay; a membrane's surface-nets steps are evened out."""
    from scipy import sparse
    n = len(V)
    if rounds <= 0 or n == 0 or len(T) == 0:
        return np.asarray(V, np.float64)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A.data[:] = 1.0                                                    # (an edge shared by two faces: once)
    deg = np.asarray(A.sum(1)).ravel()
    W = sparse.diags(1.0 / np.maximum(deg, 1)) @ A
    X = np.asarray(V, np.float64).copy()
    for _ in range(int(rounds)):
        X += lam * (W @ X - X)
        X += mu * (W @ X - X)
    return X


def vertex_normals(V: np.ndarray, T: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
    """Unit vertex normals (area-weighted face normals), turned to agree with `like` (the surface's own outward ones)."""
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], f)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    if like is not None:
        flip = (N * like).sum(1) < 0
        if flip.mean() > 0.5:                                          # (the triangles' winding the other way round)
            N = -N
    return N


def smoothed_bytes(b: bytes, smooth: int) -> bytes:
    """A segmentation's mesh bytes after `smooth` rounds of Taubin smoothing of its large pieces (big_pieces). Nothing
    segmented is hidden: a piece below the smoothing size keeps its mesh as segmented (vertices and normals), so a
    tomogram whose membranes are all small vesicles shows every one of them at every level of detail (they were left
    out, and such a tomogram showed nothing with smoothing on). Vertices in no triangle are left out."""
    from .placemol import mesh_bytes, read_mesh_bytes
    m = read_mesh_bytes(b)
    n = len(m["V"])
    lab = np.frombuffer(b, np.uint8, n, len(b) - ((n + 3) // 4) * 4) if m["head"].get("labels") else None
    T = m["T"].astype(np.int64)
    # only vertices of a triangle: one without neighbours would be pulled toward 0 by every Taubin round, and the page
    # frames on every vertex of a mesh
    used = np.unique(T)
    remap = np.full(n, -1, np.int64)
    remap[used] = np.arange(len(used))
    T = remap[T]
    V = np.asarray(m["V"], np.float64)[used]
    N0 = np.asarray(m["N"], np.float64)[used]
    Tb = big_pieces(T, len(used))
    N = N0.copy()
    if len(Tb):
        ub = np.unique(Tb)                                              # the large pieces' vertices: smoothed
        rb = np.full(len(used), -1, np.int64)
        rb[ub] = np.arange(len(ub))
        V[ub] = taubin(V[ub], rb[Tb], smooth)
        N[ub] = vertex_normals(V[ub], rb[Tb], N0[ub])
    lab = lab[used] if lab is not None else None
    head = {k: v for k, v in m["head"].items() if k not in ("nv", "nt", "grid", "level", "labels")}
    return mesh_bytes(dict(V=V.astype(np.float32), T=T.astype(np.uint32), N=N, lab=lab, grid=m["head"]["grid"],
                           level=m["head"]["level"]), dict(head, smooth=smooth))


def unit_meshes(path: str, U: dict, key: str, level: float = 0.5, z_offset_a: float | None = None,
                grid: str = "binned") -> list:
    """A label / probability map's surfaces on a tomogram's frame (U: a placement's unit, with origin_a): one mesh_bytes
    per level of detail (the Studio's membranes of a project's segmentation that a placement job did not take; grid as
    frame's: a MembraneSegment job's labels are "centred")."""
    from .placemol import mesh_bytes
    lab, apix, kind = read_labels(path, level)
    lods = surfaces(lab, apix, frame(lab.shape, apix, U, z_offset_a, grid))
    ext = np.array(lab.shape[::-1], np.float64) * apix
    return [mesh_bytes(m, dict(type=key, lod=i, radius_a=float(0.5 * np.linalg.norm(ext)), labels=True))
            for i, m in enumerate(lods)]


def _inside(path: str, folder: str) -> bool:
    """path, links followed, is a file under folder (links followed): a mesh name that is a link to a file elsewhere
    is not the job's surface (it was read, and its smoothed copy written through a link)."""
    real, root = os.path.realpath(path), os.path.realpath(folder)
    return os.path.commonpath([real, root]) == root and real != root


def seg_mesh(project, job, key: str, unit: str, lod: int, smooth: int = 0) -> bytes:
    """A segmentation's surface in one tomogram (data/NNN/segments); smooth > 0: its large pieces after that many
    rounds of Taubin smoothing, the small ones as segmented (smoothed_bytes; the Studio's smooth membranes), cached
    beside it."""
    j = project.job(job)
    # key and unit are a request's: plain names only (a key or unit with a folder in it read any *_lodN.bin under the
    # server's account and, with smooth, wrote the smoothed copy beside it)
    plain = re.fullmatch(r"s\d+", str(key)) and not re.search(r"[/\\]", str(unit)) and not str(unit).startswith(".")
    p = seg_path(j, key, unit, lod) if plain else ""
    if not plain or not os.path.exists(p) or not _inside(p, os.path.join(j.data_path, "segments")):
        raise FileNotFoundError(f"no segmentation surface {key} in {unit} (level of detail {lod})")
    smooth = int(smooth or 0)
    if not 0 <= smooth <= MAX_SMOOTH:
        raise ValueError(f"smooth: 0 .. {MAX_SMOOTH} rounds, got {smooth}")
    if smooth:
        from .placemol import cache_lock, write_cached
        q = p[:-4] + f"_t{smooth}{SMOOTH_TAG}.bin"
        if os.path.lexists(q) and not _inside(q, os.path.join(j.data_path, "segments")):
            raise FileNotFoundError(f"no segmentation surface {key} in {unit} (level of detail {lod})")
        if not os.path.exists(q):
            with cache_lock(q):                         # (another thread smoothing it: it waits, then reads)
                if not os.path.exists(q):
                    with open(p, "rb") as fh:
                        out = smoothed_bytes(fh.read(), smooth)
                    write_cached(q, out)
                    return out
        p = q
    with open(p, "rb") as fh:
        return fh.read()


def obj_for_chimerax(path: str, lod: dict, origin_a, name: str):
    """An OBJ of a segmentation surface in ChimeraX's scene frame (scene.cxc: the tomogram's voxel 0 at 0)."""
    from .placemol import write_obj
    write_obj(path, dict(V=np.asarray(lod["V"], np.float64) - np.asarray(origin_a, np.float64), N=lod["N"], T=lod["T"]),
              name)

