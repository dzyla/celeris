# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's map tools (web/studiomaps.js the page's side, studio_api.py the routes):

    potential_field(prj, map_rel, crop, level, models)   the models' Coulombic potential at the drawn map's surface
                                                          (color_by electrostatic), on a coarse grid of the shown box
    preview(path, crop, bfac, lowpass, smooth)            the shown grid sharpened / blurred again in a fraction of a
                                                          second (the sharpen / blur slider while it is dragged)
    arithmetic(prj, op, a, b, scale, out)                 add, subtract (scaled), maximum, minimum of two maps: a map file
    zone_copy(prj, map_rel, atoms_a, radius, out)         a map with the density beyond radius of some atoms set to 0
    segment(path, crop, level, regions, smooth, filt)     a watershed segmentation of the shown grid into regions
    region_mask(prj, map_rel, crop, labels, keep, out)    regions as a binary mask on the map file's own grid

`crop` is the drawn map's payload grid (gallery.volume_payload's header: crop_start, crop_size - z, y, x file voxels -
and shape): every field and segmentation here lies on it, so the page puts it on the surface it draws without any
resampling. New files go into studio/maps/ (MAPS) and studio/masks/ (MASKS), never over another file.

Electrostatics: molcolor's (the Studio's Coulombic colouring of molecular surfaces, ChimeraX's `coulombic` method):
formal charges, Coulomb's law with a distance-dependent dielectric 4r, at points 1.4 A outside the map's surface at the
drawn level (molcolor.surface_points), every other cell the value of its nearest surface cell.

Segmentation (after Segger, Pintilie et al. 2010): every voxel at or above the level climbs to its highest neighbour
(26-connected; ties by voxel number) until it reaches a local maximum - one region per maximum - and the regions are
then joined along their saddles (the highest density on the boundary between two regions), the region with the lower
peak into the other, in the order of the persistence (its peak - the saddle) - the lowest first - until `regions` are
left, or (regions 0) every join whose persistence is under PERSIST of the range between the level and the map's peak.
smooth: a Gaussian (sigma, A) before the climb, as Segger's smoothing groups regions.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np
from . import pathmap

MAPS = "studio/maps"
MASKS = "studio/masks"
FIELD_CELLS = 96                # the potential's grid across the shown box at most (cells)
FIELD_CLIP = 30.0               # kT/e: the 8-bit field's ends at most (a deeply buried charge would flatten the rest)
PERSIST = 0.5                   # segment, regions 0: joins below this share of (peak - level) are made
MIN_REGION_VOXELS = 8           # regions smaller than this (dust) get no number
PREVIEW_CACHE = 2               # shown grids' spectra kept (256^3: 67 MB each)
OPS = ("add", "subtract", "maximum", "minimum", "multiply")
_lock = threading.Lock()
_spectra: OrderedDict = OrderedDict()
_segments: OrderedDict = OrderedDict()


# ---------------------------------------------------------------------------------------------- the shown grid
def _crop(crop) -> tuple:
    """crop {crop_start, crop_size, shape} (z, y, x) -> checked int lists (cs, cz, sh)."""
    try:
        cs = [int(round(float(x))) for x in crop["crop_start"]]
        cz = [int(round(float(x))) for x in crop["crop_size"]]
        sh = [int(x) for x in crop["shape"]]
    except (KeyError, TypeError, ValueError):
        raise ValueError("the shown grid: crop_start, crop_size and shape (three numbers each)")
    if len(cs) != 3 or len(cz) != 3 or len(sh) != 3 or min(cz) < 2 or min(sh) < 2 or min(cs) < 0 or np.prod(sh) > 400 ** 3:
        raise ValueError("the shown grid: crop_start >= 0, crop_size and shape >= 2 voxels, at most 400^3")
    return cs, cz, sh


def _shown(path: str, crop, filt=None) -> tuple:
    """The map as the page's payload shows it before its smoothing: the crop of the file (z, y, x voxels), filtered for
    the view (gallery.display_filter, the whole box first, as volume_payload), downsampled to the shown shape (the
    payload's average pooling). Returns (v (shape), the shown grid's apix (its largest step; the steps differ by the
    downsampling's rounding alone), origin (x, y, z A) of shown voxel 0's centre, the file's apix, the steps (z, y, x
    A), the map's own shape (z, y, x as read: an MRC of another axis order transposed))."""
    from . import gallery
    from .maputil import mrc_origin
    cs, cz, sh = _crop(crop)
    v0, apix = gallery.read_map(path)
    if any(c + z > n for c, z, n in zip(cs, cz, v0.shape)):
        raise ValueError(f"the shown grid reaches past the map's box {list(v0.shape)}")
    if filt and any(filt):
        v0 = gallery.display_filter(v0, apix, *filt)
    v = v0[cs[0]:cs[0] + cz[0], cs[1]:cs[1] + cz[1], cs[2]:cs[2] + cz[2]]
    if list(v.shape) != sh:
        v = gallery._downsample(v, max(sh))
        if list(v.shape) != sh:
            raise ValueError(f"the shown grid {sh} is not the payload's of this map ({list(v.shape)})")
    v = np.ascontiguousarray(v, np.float32)
    o = np.asarray(mrc_origin(path, apix), np.float64)                    # x, y, z A of file voxel 0
    # shown voxel j (axis a, z y x) centre = file voxel cs + (j + 0.5) cz / sh - 0.5
    step = [cz[a] / sh[a] for a in range(3)]                             # z, y, x
    o_sh = o + np.array([(cs[2 - a] + 0.5 * step[2 - a] - 0.5) * apix for a in range(3)])
    return v, apix * max(step), o_sh, apix, [s * apix for s in step], tuple(v0.shape)


def _write(path: str, v, apix: float, origin):
    from .maputil import write_mrc
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_mrc(path, np.asarray(v, np.float32), apix, origin_a=[float(x) for x in origin])


def _new_name(prj, sub: str, name: str, ext: str = ".mrc") -> str:
    """A file name under sub (studio/maps, studio/masks) that is not taken: name.mrc, name_2.mrc, ..."""
    from . import studio
    stem = re.sub(r"[^\w.-]+", "_", str(name or "map")).strip("._")[:60] or "map"
    d = os.path.join(prj.root, sub)
    if os.path.islink(d) or os.path.islink(os.path.dirname(d)):
        raise ValueError(f"{sub} is a link: the Studio writes only into the project's own folders")
    os.makedirs(d, exist_ok=True)
    with _NAMES_LOCK:       # (two requests at once: each its own name - a name handed out stays taken in this process)
        k, out = 1, os.path.join(d, stem + ext)
        while os.path.exists(out) or out in _NAMES_GIVEN:
            k += 1
            out = os.path.join(d, f"{stem}_{k}{ext}")
        if not studio.NAME.match(os.path.basename(out)):
            raise ValueError(f"{name!r}: not a plain file name")
        _NAMES_GIVEN.add(out)
    return out


_NAMES_LOCK = threading.Lock()
_NAMES_GIVEN: set = set()


# ---------------------------------------------------------------------------------------------- electrostatics
def _charges(prj, models) -> tuple:
    """[(rel path, transform or None)] -> (xyz (n, 3) A, formal charges (n,)) of their heavy, non-water atoms."""
    from . import interfaces as ifc
    from . import molcolor, studio
    from .studio_align import moved
    xs, qs = [], []
    for rel, T in models:
        full = studio._in(prj, rel)
        if full is None:
            raise ValueError(f"the model {rel} is not in the project")
        A = ifc.Atoms(moved(studio.read_model(full), T), "merge")
        keep = A.heavy & ~A.water
        q = molcolor.formal_charges(A.res, A.name, A.chain, A.seq, xyz=A.xyz)[keep]
        xs.append(A.xyz[keep])
        qs.append(q)
    if not xs:
        raise ValueError("colour by electrostatics: the scene has no model (the potential is the models' charges')")
    return np.concatenate(xs), np.concatenate(qs)


def potential_field(prj, map_rel: str, crop, level: float, models, filt=None, cache: str = "",
                    cells: int = FIELD_CELLS) -> dict:
    """The models' Coulombic potential (kT/e at 298 K) at the drawn map's surface at `level`, on a grid of at most
    `cells` across the shown box (module docstring). {size [x, y, z], values (int16, 0.01 kT/e, z y x), lo, hi (of the
    surface points), points, charges, net, seconds, units, method}; cached in cache/fields (the same map, grid, level,
    filter and models: read back)."""
    from . import molcolor, studio
    full = studio._in(prj, map_rel)
    if full is None:
        raise ValueError(f"no map {map_rel} in the project")
    models = [(str(rel), list(T) if T else None) for rel, T in models]
    cs, cz, sh = _crop(crop)
    key = None
    if cache:
        import hashlib
        stamp = [(rel, os.path.getmtime(studio._in(prj, rel) or full)) for rel, _ in models]
        key = hashlib.sha1(json.dumps([full, os.path.getmtime(full), cs, cz, sh, round(float(level), 6), models, stamp,
                                       list(filt or []), cells]).encode()).hexdigest()[:20]
        p = os.path.join(cache, "fields", key + ".npz")
        if os.path.isfile(p):
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                return dict(meta, values=z["values"], cached=True)
    t0 = time.perf_counter()
    X, Q = _charges(prj, models)
    v, apix_s, o_sh, apix, step, _ = _shown(full, dict(crop_start=cs, crop_size=cz, shape=sh), filt)
    # the shown grid (anisotropic steps when crop / shape differ per axis: the box's largest)
    shell, pts = molcolor.surface_points(v, float(level), apix_s, o_sh, int(cells))
    del v
    if not len(pts):
        raise ValueError(f"no surface at level {level:g} in the shown box: lower the threshold")
    phi = molcolor.coulombic(pts, X, Q)
    grid = molcolor.fill_nearest(shell, phi)
    vals = np.clip(np.round(grid * 100), -32000, 32000).astype(np.int16)
    meta = dict(size=[int(shell.shape[2]), int(shell.shape[1]), int(shell.shape[0])], scale=0.01,
                lo=round(float(phi.min()), 2), hi=round(float(phi.max()), 2),
                p02=round(float(np.percentile(phi, 2)), 2), p98=round(float(np.percentile(phi, 98)), 2),
                points=int(len(pts)), charges=int((np.abs(Q) > 0).sum()), net=round(float(Q.sum()), 2),
                seconds=round(time.perf_counter() - t0, 2), units="kT/e at 298 K", level=float(level),
                method="Coulomb's law, distance-dependent dielectric 4r, formal charges, 1.4 A outside the map's "
                       "surface at the drawn level")
    if key:
        d = os.path.join(cache, "fields")
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, key + ".part.npz")
        np.savez(tmp, values=vals, meta=json.dumps(meta))
        pathmap.replace(tmp, os.path.join(d, key + ".npz"))
    return dict(meta, values=vals)


# ---------------------------------------------------------------------------------------------- live sharpen / blur
MAX_EXP = 60.0          # the largest exponent of a sharpening weight (e^60 ~ 1e26: float32 sums stay finite)
def _filter_weights(shape, apix: float, bfac: float, lowpass: float, smooth_a: float, apix_file: float) -> np.ndarray:
    """rfftn weights of display_filter (B, low-pass with its cosine edge, a sharpened map's 0.95 Nyquist of the file)
    times the payload's smoothing (a Gaussian of smooth_a A) on a grid of `apix` A."""
    fz = np.fft.fftfreq(shape[0], apix).astype(np.float32)[:, None, None]
    fy = np.fft.fftfreq(shape[1], apix).astype(np.float32)[None, :, None]
    fx = np.fft.rfftfreq(shape[2], apix).astype(np.float32)[None, None, :]
    s2 = fz * fz + fy * fy + fx * fx
    e = np.zeros_like(s2)
    if bfac:
        e -= np.float32(bfac / 4.0) * s2
    if smooth_a:
        e -= np.float32(2 * math.pi ** 2 * smooth_a ** 2) * s2
    cut = 1.0 / float(lowpass) if lowpass else (0.95 / (2 * apix_file) if bfac < 0 else 0.0)
    if cut:     # (frequencies the cut removes weigh 0 before the exponential: a strong sharpening there overflowed to inf x 0)
        e[np.sqrt(s2) >= np.float32(1.1 * cut)] = -np.inf
    w = np.exp(np.minimum(e, np.float32(MAX_EXP), out=e), out=e)
    if cut:
        s = np.sqrt(s2) / np.float32(cut)
        w *= np.where(s <= 0.9, 1.0, np.where(s >= 1.1, 0.0, 0.5 * (1 + np.cos(np.pi * (s - 0.9) / 0.2)))).astype(np.float32)
    return w


def preview(path: str, crop, bfac: float = 0.0, lowpass: float = 0.0, smooth: bool = False) -> tuple:
    """The shown grid filtered again for the view while the sharpen / blur slider is dragged: the crop's spectrum
    (cached per map file and grid: the first call reads and transforms, ~1 s at 256^3; the next ones only weight and
    transform back, ~0.1 - 0.3 s) times exp(-B s^2 / 4), the low-pass and (smooth) the payload's one-voxel Gaussian,
    quantised as volume_payload quantises (0 .. 255 over [min(1st percentile, 0), the 99.995th percentile]).
    Returns (header {shape, min, max, rms, filter, preview_s}, uint8 bytes)."""
    from scipy import fft
    cs, cz, sh = _crop(crop)
    t0 = time.perf_counter()
    key = (os.path.abspath(path), os.path.getmtime(path), tuple(cs), tuple(cz), tuple(sh))
    with _lock:
        hit = _spectra.get(key)
        if hit is not None:
            _spectra.move_to_end(key)
    if hit is None:
        v, apix_s, _o, apix_f, step, _ = _shown(path, dict(crop_start=cs, crop_size=cz, shape=sh))
        hit = (fft.rfftn(v, workers=-1), apix_s, apix_f, step)
        del v
        with _lock:
            _spectra[key] = hit
            while len(_spectra) > PREVIEW_CACHE:
                _spectra.popitem(last=False)
    F, apix_s, apix_f, step = hit
    w = _filter_weights(sh, apix_s, float(bfac or 0.0), float(lowpass or 0.0), apix_s if smooth else 0.0, apix_f)
    v = fft.irfftn(F * w, s=sh, workers=-1).astype(np.float32, copy=False)
    sub = v[::2, ::2, ::2]
    lo = float(min(np.percentile(sub, 1), 0.0))
    hi = float(np.percentile(sub, 99.995))
    rms = float(np.sqrt(np.mean(sub.astype(np.float64) ** 2)))
    v -= lo
    v *= np.float32(255.0 / max(hi - lo, 1e-12))
    np.clip(v, 0, 255, out=v)
    q = v.astype(np.uint8)
    head = dict(shape=sh, min=lo, max=hi, rms=rms, filter=dict(bfactor=float(bfac or 0.0), lowpass_a=float(lowpass or 0.0)),
                preview_s=round(time.perf_counter() - t0, 3), smooth=bool(smooth))
    return head, q.tobytes(order="C")


# ---------------------------------------------------------------------------------------------- map arithmetic
def _on_grid(a_path: str, b_path: str):
    """Map b sampled on map a's grid (trilinear in A from both files' origins and pixel sizes; 0 outside b): (va, vb on
    a's grid, a's apix, a's origin, whether the grids were the same)."""
    from .maputil import mrc_origin, read_mrc
    va, pa = read_mrc(a_path)
    vb, pb = read_mrc(b_path)
    oa, ob = np.asarray(mrc_origin(a_path, pa)), np.asarray(mrc_origin(b_path, pb))
    if va.shape == vb.shape and abs(pa - pb) < 1e-4 * pa and np.allclose(oa, ob, atol=1e-3 * pa):
        return np.asarray(va, np.float32), np.asarray(vb, np.float32), pa, oa, True
    import torch
    import torch.nn.functional as F
    n = va.shape                                                            # z, y, x
    # a's voxel centres in b's normalised coordinates (align_corners=True: -1 .. 1 = b's first .. last voxel centre)
    axes = []
    for a in range(3):                                                      # z, y, x
        xa = 2 - a
        f = (oa[xa] + np.arange(n[a]) * pa - ob[xa]) / pb
        axes.append(torch.as_tensor(2 * f / max(vb.shape[a] - 1, 1) - 1, dtype=torch.float32))
    out = torch.empty(n, dtype=torch.float32)
    B = torch.as_tensor(np.asarray(vb, np.float32))[None, None]
    yy, xx = torch.meshgrid(axes[1], axes[2], indexing="ij")
    k = max(1, int(4e6 // (n[1] * n[2])))
    for z0 in range(0, n[0], k):
        zs = axes[0][z0:z0 + k]
        g = torch.stack([xx[None].expand(len(zs), -1, -1), yy[None].expand(len(zs), -1, -1),
                         zs[:, None, None].expand(-1, n[1], n[2])], -1)[None]
        out[z0:z0 + k] = F.grid_sample(B, g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    return np.asarray(va, np.float32), out.numpy(), pa, oa, False


def arithmetic(prj, op: str, a_rel: str, b_rel: str, scale="auto", name: str = "") -> dict:
    """op of two maps of the project on the first one's grid (_on_grid): add, subtract (a - s b; scale 'auto': the s
    that minimises the difference's rms over the box, ChimeraX's minRms; a number: that s), maximum, minimum, multiply.
    Written into studio/maps/ (MAPS). Returns {path (project-relative), op, scale, same_grid, seconds, shape, apix}."""
    from . import studio
    if op not in OPS:
        raise ValueError(f"volume {op}: one of {', '.join(OPS)}")
    t0 = time.perf_counter()
    a, b = studio._in(prj, a_rel), studio._in(prj, b_rel)
    if a is None or b is None:
        raise ValueError("volume arithmetic: both maps must be files of the project")
    va, vb, apix, origin, same = _on_grid(a, b)
    s = 1.0
    if op == "subtract":
        if str(scale).lower() == "auto":
            a1, b1 = va.ravel(), vb.ravel()
            ab = bb = 0.0
            for i in range(0, len(b1), 1 << 22):               # (float64 sums: in float32 the scale was off 0.5 %)
                x, y = a1[i:i + (1 << 22)].astype(np.float64), b1[i:i + (1 << 22)].astype(np.float64)
                ab, bb = ab + float(np.dot(x, y)), bb + float(np.dot(y, y))
            s = ab / bb if bb > 0 else 1.0
        else:
            s = float(scale)
            if not math.isfinite(s):
                raise ValueError("volume subtract: scale auto or a number")
        out = va - np.float32(s) * vb
    elif op == "add":
        out = va + vb
    elif op == "maximum":
        out = np.maximum(va, vb)
    elif op == "minimum":
        out = np.minimum(va, vb)
    else:
        out = va * vb
    base = os.path.splitext(os.path.basename(a))[0], os.path.splitext(os.path.basename(b))[0]
    dst = _new_name(prj, MAPS, name or f"{base[0]}_{op}_{base[1]}")
    _write(dst, out, apix, origin)
    return dict(path=prj.rel(dst), op=op, scale=round(s, 6), same_grid=same, shape=list(out.shape), apix=apix,
                seconds=round(time.perf_counter() - t0, 2))


ZONE_CUBE_MAX = 3e8     # zone_copy: atoms x cube offsets above this go to a k-d tree over the atoms' box


def zone_copy(prj, map_rel: str, atoms_a, radius: float, name: str = "", invert: bool = False) -> dict:
    """A copy of a map with every voxel farther than radius (A) from the given atoms (x, y, z A, the map's frame) set
    to 0 (invert: those within it set to 0), into studio/maps/. {path, voxels_kept, seconds}."""
    from . import studio
    from .maputil import mrc_origin, read_mrc
    t0 = time.perf_counter()
    full = studio._in(prj, map_rel)
    if full is None:
        raise ValueError(f"no map {map_rel} in the project")
    X = np.asarray(atoms_a, np.float64).reshape(-1, 3)
    if not len(X) or not np.isfinite(X).all():
        raise ValueError("volume copy zone: no atoms selected")
    r = float(radius)
    if not 0.5 <= r <= 50:
        raise ValueError("volume copy zone: radius 0.5 .. 50 A")
    v, apix = read_mrc(full)
    o = np.asarray(mrc_origin(full, apix))
    n = np.array(v.shape)
    p = ((X - o) / apix)[:, ::-1]                                          # z, y, x voxels (exact)
    base = np.floor(p).astype(np.int64)
    # every voxel within r of an atom: the offsets of a cube about each atom's voxel, kept when the voxel's centre is
    # within r of the atom (no distance transform of the whole box: 9.5 -> 0.4 s for 6CVM chain A in EMD-7770)
    k = int(math.ceil(r / apix)) + 1
    keep = np.zeros(v.shape, bool)
    rv2 = (r / apix) ** 2
    lo = np.clip(np.floor(p.min(0) - r / apix).astype(np.int64), 0, n)
    hi = np.clip(np.ceil(p.max(0) + r / apix).astype(np.int64) + 1, 0, n)
    if (2 * k) ** 3 * len(p) > ZONE_CUBE_MAX:
        # (a wide zone of many atoms on a fine grid - 50 A at 0.5 A/voxel: 200^3 offsets per atom - the voxels of the
        # atoms' box asked of a k-d tree instead, slab by slab)
        from scipy.spatial import cKDTree
        tree = cKDTree(p)
        yy, xx = np.meshgrid(np.arange(lo[1], hi[1]), np.arange(lo[2], hi[2]), indexing="ij")
        for z in range(lo[0], hi[0]):
            q = np.column_stack([np.full(yy.size, z), yy.ravel(), xx.ravel()]).astype(np.float64)
            d, _ = tree.query(q, k=1, distance_upper_bound=math.sqrt(rv2) * (1 + 1e-9))
            keep[z, lo[1]:hi[1], lo[2]:hi[2]] = np.isfinite(d).reshape(yy.shape)
    else:
        rng = np.arange(-k + 1, k + 1)
        for dz in rng:
            for dy in rng:
                for dx in rng:
                    q = base + (dz, dy, dx)
                    d2 = ((q - p) ** 2).sum(1)
                    ok = (d2 <= rv2) & np.all((q >= 0) & (q < n), 1)
                    if ok.any():
                        keep[tuple(q[ok].T)] = True
    if not keep.any():
        raise ValueError("volume copy zone: the atoms lie outside the map's box")
    if invert:
        keep = ~keep
    out = np.where(keep, v, 0).astype(np.float32)
    base = os.path.splitext(os.path.basename(full))[0]
    dst = _new_name(prj, MAPS, name or f"{base}_zone{r:g}")
    _write(dst, out, apix, o)
    return dict(path=prj.rel(dst), voxels_kept=int(keep.sum()), radius=r, seconds=round(time.perf_counter() - t0, 2))


# ---------------------------------------------------------------------------------------------- segmentation
_OFFS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]


def _climb(v: np.ndarray, mask: np.ndarray) -> tuple:
    """Steepest ascent over 26 neighbours within mask: (labels (v.shape, int32, 0 outside), n regions, each one's peak
    (index 0: none)). Ties go to the higher voxel number, so a flat top climbs to one voxel."""
    Z, Y, X = v.shape
    P = np.full((Z + 2, Y + 2, X + 2), -np.inf, np.float32)
    P[1:-1, 1:-1, 1:-1] = np.where(mask, v, -np.inf)
    Pf = P.ravel()
    sz, sy = (Y + 2) * (X + 2), X + 2
    zz, yy, xx = np.nonzero(mask)
    idx = ((zz + 1) * sz + (yy + 1) * sy + (xx + 1)).astype(np.int64)
    del zz, yy, xx
    best, bestv = idx.copy(), Pf[idx]
    for dz, dy, dx in _OFFS:
        nb = idx + (dz * sz + dy * sy + dx)
        nv = Pf[nb]
        up = (nv > bestv) | ((nv == bestv) & (nb > best))
        best[up] = nb[up]
        bestv[up] = nv[up]
    pos = np.full(P.size, -1, np.int32 if len(idx) < 2 ** 31 else np.int64)
    pos[idx] = np.arange(len(idx))
    par = pos[best].astype(np.int64)
    del best, bestv, pos
    for _ in range(64):                                     # pointer jumping: every voxel to its maximum
        nxt = par[par]
        if np.array_equal(nxt, par):
            break
        par = nxt
    roots, lab = np.unique(par, return_inverse=True)
    out = np.zeros(v.shape, np.int32)
    out[mask] = (lab + 1).astype(np.int32)                  # (np.nonzero's order is the mask's raster order)
    peak = np.zeros(len(roots) + 1, np.float32)
    peak[1:] = Pf[idx[roots]]                               # (a region's peak: its maximum, where every voxel climbed)
    return out, len(roots), peak


def _saddles(v: np.ndarray, lab: np.ndarray) -> tuple:
    """Each pair of touching regions (26-connected) and its saddle: the highest min(v_i, v_j) over the voxel pairs
    across their boundary. (a, b, saddle) arrays, a < b."""
    A, B, S = [], [], []
    Z, Y, X = v.shape
    for dz, dy, dx in _OFFS:
        if (dz, dy, dx) <= (0, 0, 0):                       # (13 of the 26: each pair once)
            continue
        s1 = (slice(max(0, -dz), Z - max(0, dz)), slice(max(0, -dy), Y - max(0, dy)), slice(max(0, -dx), X - max(0, dx)))
        s2 = (slice(max(0, dz), Z + min(0, dz)), slice(max(0, dy), Y + min(0, dy)), slice(max(0, dx), X + min(0, dx)))
        l1, l2 = lab[s1], lab[s2]
        m = (l1 != l2) & (l1 > 0) & (l2 > 0)
        if not m.any():
            continue
        a, b = l1[m], l2[m]
        s = np.minimum(v[s1][m], v[s2][m])
        A.append(np.minimum(a, b))
        B.append(np.maximum(a, b))
        S.append(s)
    if not A:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    a, b, s = np.concatenate(A).astype(np.int64), np.concatenate(B).astype(np.int64), np.concatenate(S)
    k = a * (int(lab.max()) + 1) + b
    o = np.lexsort((-s, k))                                 # by pair, the highest saddle first
    k, a, b, s = k[o], a[o], b[o], s[o]
    first = np.r_[True, k[1:] != k[:-1]]
    return a[first], b[first], s[first]


def _merge(peak: np.ndarray, a, b, s, regions: int, tau: float) -> np.ndarray:
    """The join tree (edges by saddle, highest first; the lower-peaked side joins the other) -> the joins of lowest
    persistence kept: down to `regions` regions, or (regions 0) those below tau. Returns the new label of every region
    (index 0 = background)."""
    n = len(peak) - 1
    parent = np.arange(n + 1)
    top = peak.copy()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ev = []
    for i in np.argsort(-s, kind="stable"):
        ra, rb = find(a[i]), find(b[i])
        if ra == rb:
            continue
        young, old = (ra, rb) if top[ra] < top[rb] or (top[ra] == top[rb] and ra > rb) else (rb, ra)
        ev.append((float(top[young] - s[i]), int(a[i]), int(b[i])))
        parent[young] = old
    ev.sort(key=lambda e: e[0])
    take = ev[:max(0, n - regions)] if regions else [e for e in ev if e[0] < tau]
    parent = np.arange(n + 1)
    for _, x, y in take:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
    return np.array([find(i) for i in range(n + 1)])


def segment(path: str, crop, level: float, regions: int = 0, smooth: float = 0.0, filt=None, shown_smooth: bool = False) -> dict:
    """The drawn map's shown grid (_shown) cut into regions at `level` (module docstring); smooth: a Gaussian of this
    width (A, sigma) before the climb (fewer, larger regions); shown_smooth: the payload's own one-voxel smoothing first
    (the page's map is drawn so: its level means the same voxels, and a hidden region leaves no fragments). Returns {labels (uint16, shape; 0 = none), regions [{id,
    voxels, volume_a3, centre_a [x, y, z], peak}] by size (1 = the largest), n_maxima, seconds, level, ...}; cached per
    map, grid and settings (labels for region_mask)."""
    from scipy import ndimage
    cs, cz, sh = _crop(crop)
    regions, smooth = int(regions or 0), float(smooth or 0.0)
    if not 0 <= regions <= 1000 or not 0 <= smooth <= 20:
        raise ValueError("segment: regions 0 .. 1000 (0: by the density's peaks), smooth 0 .. 20 A")
    key = (os.path.abspath(path), os.path.getmtime(path), tuple(cs), tuple(cz), tuple(sh), round(float(level), 6),
           regions, round(smooth, 3), tuple(filt or ()), bool(shown_smooth))
    with _lock:
        if key in _segments:
            _segments.move_to_end(key)
            return _segments[key]
    t0 = time.perf_counter()
    v, apix_s, o_sh, apix, step, box = _shown(path, dict(crop_start=cs, crop_size=cz, shape=sh), filt)
    if shown_smooth:
        v = ndimage.gaussian_filter(v, 1.0)
    w = ndimage.gaussian_filter(v, [smooth / x for x in step]) if smooth else v
    mask = v >= float(level)
    if not mask.any():
        raise ValueError(f"segment: nothing at level {level:g} in the shown box")
    # dust: pieces of the level's surface too small to be a region (under MIN_REGION_VOXELS, or 0.2 % of the largest)
    pieces, _ = ndimage.label(mask, np.ones((3, 3, 3), bool))
    psize = np.bincount(pieces.ravel())
    psize[0] = 0
    small = psize < max(MIN_REGION_VOXELS, 0.002 * psize.max())
    small[0] = True
    mask &= ~small[pieces]
    del pieces
    if not mask.any():
        raise ValueError(f"segment: only dust at level {level:g} in the shown box (pieces under {MIN_REGION_VOXELS} voxels)")
    lab, nmax, peak = _climb(w, mask)
    t_climb = time.perf_counter() - t0
    a, b, s = _saddles(w, lab)
    pk = float(np.percentile(w[mask], 99.9))
    newl = _merge(peak, a, b, s, regions, PERSIST * max(pk - float(level), 1e-12))
    lab = newl[lab]
    # numbered by size, the largest first
    fl = lab[mask]
    cnt = np.bincount(fl, minlength=nmax + 1)
    cnt[0] = 0
    order = [int(i) for i in np.argsort(-cnt, kind="stable") if cnt[i] > 0]
    remap = np.zeros(nmax + 1, np.int64)
    remap[order] = np.arange(1, len(order) + 1)
    k = len(order)
    lab = remap[lab].astype(np.uint16 if k < 65535 else np.uint32)
    fl = remap[fl]
    zz, yy, xx = np.nonzero(mask)
    vox = np.bincount(fl, minlength=k + 1)[1:]
    cen = np.stack([np.bincount(fl, weights=c, minlength=k + 1)[1:] for c in (zz, yy, xx)], 1) / np.maximum(vox, 1)[:, None]
    pks = np.full(k + 1, -np.inf)
    np.maximum.at(pks, fl, v[mask])
    vol_a3 = float(np.prod(step))
    out = dict(labels=lab, level=float(level), regions_asked=regions, smooth=smooth, n_maxima=int(nmax),
               shape=sh, crop_start=cs, crop_size=cz, box=list(box),
               regions=[dict(id=int(i + 1), voxels=int(vox[i]), volume_a3=round(float(vox[i]) * vol_a3, 1),
                             centre_a=[round(float(o_sh[0] + cen[i, 2] * step[2]), 2), round(float(o_sh[1] + cen[i, 1] * step[1]), 2),
                                       round(float(o_sh[2] + cen[i, 0] * step[0]), 2)], peak=round(float(pks[i + 1]), 5))
                        for i in range(k)],
               seconds=round(time.perf_counter() - t0, 2), climb_s=round(t_climb, 2), voxels=int(mask.sum()),
               method="steepest ascent to the density's maxima (26 neighbours), regions joined across their saddles "
                      "by persistence" + (f", smoothed by a {smooth:g} A Gaussian" if smooth else ""))
    with _lock:
        _segments[key] = out
        while len(_segments) > 4:
            _segments.popitem(last=False)
    return out


def region_mask(prj, map_rel: str, seg: dict, keep, name: str = "") -> dict:
    """The regions `keep` (numbers) of a segmentation (segment's result) as a binary mask on the map file's own grid
    (each file voxel takes its shown voxel's region; 0 outside the shown box), into studio/masks/. {path, voxels}."""
    from . import studio
    from .maputil import mrc_origin
    import mrcfile
    full = studio._in(prj, map_rel)
    if full is None:
        raise ValueError(f"no map {map_rel} in the project")
    keep = sorted({int(k) for k in keep})
    if not keep:
        raise ValueError("segment mask: name the regions (1, 2, ...)")
    lab = seg["labels"]
    if max(keep) > int(lab.max()):
        raise ValueError(f"segment mask: the segmentation has {int(lab.max())} regions")
    with mrcfile.open(full, header_only=True, permissive=True) as fh:
        apix = float(fh.voxel_size.x)
    n = tuple(seg["box"])                                   # (the map as read: z, y, x whatever the file's axis order)
    cs, cz, sh = seg["crop_start"], seg["crop_size"], seg["shape"]
    sel = np.isin(lab, keep)
    out = np.zeros(n, np.float32)
    ix = [np.minimum(((np.arange(cz[a]) + 0.5) * sh[a] / cz[a]).astype(np.int64), sh[a] - 1) for a in range(3)]
    sub = sel[np.ix_(*ix)]
    out[cs[0]:cs[0] + cz[0], cs[1]:cs[1] + cz[1], cs[2]:cs[2] + cz[2]] = sub
    base = os.path.splitext(os.path.basename(full))[0]
    dst = _new_name(prj, MASKS, name or f"{base}_regions_{'_'.join(map(str, keep[:6]))}")
    _write(dst, out, apix, mrc_origin(full, apix))
    return dict(path=prj.rel(dst), voxels=int(out.sum()), regions=keep)


# ---------------------------------------------------------------------------------------------- the routes
def _binary(head: dict, data: bytes, gz: bool = True):
    """The page's binary answer (web/studiomaps.js fetchBin): uint32 header length, JSON header, zeros to the next 8
    bytes, the data; gzip when it helps (labels and fields are mostly runs)."""
    import gzip
    import struct
    from fastapi.responses import Response
    h = json.dumps(head).encode()
    pad = (8 - (4 + len(h)) % 8) % 8
    body = struct.pack("<I", len(h)) + h + b"\0" * pad + data
    if gz and len(body) > 65536:
        return Response(gzip.compress(body, 1), media_type="application/octet-stream",
                        headers={"Content-Encoding": "gzip", "Cache-Control": "no-store"})
    return Response(body, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


def add_routes(r, task, bad, cache_of, project_of, refuse_view_only) -> None:
    """studio_api.router's routes of the map tools and the fitting (studio_fit.py). Changing routes: access.ROUTES."""
    from fastapi import Body, HTTPException
    from . import studio, studio_fit

    def map_file(prj, rel):
        full = studio._in(prj, str(rel or ""))
        if full is None or not full.lower().endswith(studio.MAP_EXT + (".mrcs",)):
            raise ValueError(f"no map {rel!r} in the project")
        return full

    def filt_of(body):
        f = body.get("filt") or None
        if f is None:
            return None
        if not isinstance(f, (list, tuple)) or len(f) != 2:
            raise ValueError("filt: [B, low-pass A]")
        b, lp = float(f[0] or 0), float(f[1] or 0)
        if not (-1000 <= b <= studio.BFAC_MAX) or not (lp == 0 or 1 <= lp <= 100):
            raise ValueError(f"filt: B -1000 .. {studio.BFAC_MAX:g}, low-pass 0 or 1 .. 100 A")
        return (round(b, 2), round(lp, 2)) if (b or lp) else None

    @r.post("/api/project/studio/mapfield")
    async def studio_mapfield(body: dict = Body(...)):
        """{map, crop {crop_start, crop_size, shape}, level, models [[path, transform]], filt}: the models' Coulombic
        potential at the drawn map's surface (potential_field), binary: header {size, lo, hi, ...} + int16 values."""
        def run(prj):
            map_file(prj, body.get("map"))
            f = potential_field(prj, str(body.get("map")), body.get("crop") or {}, float(body.get("level")),
                                body.get("models") or [], filt_of(body), cache_of(prj))
            v = f.pop("values")
            return _binary(f, v.astype("<i2").tobytes())
        return await task("mapfield", body, "computing the potential at the map's surface", bad(run))

    @r.get("/api/project/studio/preview")
    def studio_preview(path: str, cs: str, cz: str, shape: str, bfac: float = 0.0, lowpass: float = 0.0, smooth: int = 0):
        """The drawn map's shown grid filtered again (preview: the sharpen / blur sliders while dragged), binary:
        header {shape, min, max, rms, preview_s} + uint8 voxels."""
        prj = project_of()
        try:
            full = map_file(prj, path)
            crop = dict(crop_start=cs.split(","), crop_size=cz.split(","), shape=shape.split(","))
            if not (-1000 <= bfac <= studio.BFAC_MAX) or not (lowpass == 0 or 1 <= lowpass <= 100):
                raise ValueError(f"bfac: -1000 .. {studio.BFAC_MAX:g}; lowpass: 0 or 1 .. 100 A")
            head, data = preview(full, crop, bfac, lowpass, bool(smooth))
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))
        return _binary(head, data, gz=False)

    @r.post("/api/project/studio/segment")
    async def studio_segment(body: dict = Body(...)):
        """{map, crop, level, regions, smooth, filt}: the drawn map's shown grid cut into regions (segment), binary:
        header {regions [...], n_maxima, seconds, dtype} + labels (uint16 / uint32, the shown grid)."""
        def run(prj):
            full = map_file(prj, body.get("map"))
            s = segment(full, body.get("crop") or {}, float(body.get("level")), int(body.get("regions") or 0),
                        float(body.get("smooth") or 0), filt_of(body), bool(body.get("shown_smooth")))
            lab = s["labels"]
            head = {k: v for k, v in s.items() if k != "labels"}
            head["dtype"] = "uint32" if lab.dtype == np.uint32 else "uint16"
            return _binary(head, lab.astype("<u4" if lab.dtype == np.uint32 else "<u2").tobytes())
        return await task("segment", body, "segmenting the map", bad(run))

    @r.post("/api/project/studio/segment/mask")
    async def studio_segment_mask(body: dict = Body(...)):
        """{map, crop, level, regions, smooth, filt, keep [region numbers], name}: those regions as a mask on the map's
        own grid in studio/masks/ (region_mask)."""
        refuse_view_only("saving a mask")

        def run(prj):
            full = map_file(prj, body.get("map"))
            s = segment(full, body.get("crop") or {}, float(body.get("level")), int(body.get("regions") or 0),
                        float(body.get("smooth") or 0), filt_of(body), bool(body.get("shown_smooth")))
            return region_mask(prj, str(body.get("map")), s, body.get("keep") or [], str(body.get("name") or ""))
        return await task("segmask", body, "saving the regions as a mask", bad(run), changes=True)

    @r.post("/api/project/studio/maparith")
    async def studio_maparith(body: dict = Body(...)):
        """{op, a, b (map paths), scale (auto | number), name}: a new map of two in studio/maps/ (arithmetic)."""
        refuse_view_only("making a map")

        def run(prj):
            map_file(prj, body.get("a"))
            map_file(prj, body.get("b"))
            return arithmetic(prj, str(body.get("op")), str(body.get("a")), str(body.get("b")), body.get("scale", "auto"),
                              str(body.get("name") or ""))
        return await task("maparith", body, "making the map", bad(run), changes=True)

    @r.post("/api/project/studio/mapzone")
    async def studio_mapzone(body: dict = Body(...)):
        """{map, atoms [[x, y, z] A], radius, invert, name}: the map within radius of the atoms, in studio/maps/."""
        refuse_view_only("making a map")

        def run(prj):
            map_file(prj, body.get("map"))
            return zone_copy(prj, str(body.get("map")), body.get("atoms") or [], float(body.get("radius") or 3.0),
                             str(body.get("name") or ""), bool(body.get("invert")))
        key = dict(body, atoms=len(body.get("atoms") or []), h=hash(json.dumps(body.get("atoms") or [])[:100000]))
        return await task("mapzone", key, "making the zone's map", bad(run), changes=True)

    @r.post("/api/project/studio/fit")
    def studio_fit_start(body: dict = Body(...)):
        """{model, map (project paths), transform, resolution, level}: a local rigid-body fit started in a worker
        process (studio_fit.start_local): {id, state, stage, ...} to poll."""
        refuse_view_only("fitting a model")
        prj = project_of()
        try:
            return studio_fit.start_local(prj, cache_of(prj), body)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @r.get("/api/project/studio/fit/status")
    def studio_fit_status(id: str):
        """A local fit's state; each request keeps its worker going (a fit no page asks about ends itself)."""
        try:
            return studio_fit.run_status(id, cache_of(project_of()))
        except KeyError as e:
            raise HTTPException(404, str(e.args[0] if e.args else e))

    @r.post("/api/project/studio/fit/cancel")
    def studio_fit_cancel(body: dict = Body(...)):
        refuse_view_only("cancelling a fit")
        try:
            return studio_fit.cancel(str(body.get("id") or ""), cache_of(project_of()))
        except KeyError as e:
            raise HTTPException(404, str(e.args[0] if e.args else e))

    @r.post("/api/project/studio/fit/global")
    def studio_fit_global(body: dict = Body(...)):
        """{model, map, map_job, resolution, symmetric, sym, copies}: a Fit model job queued (studio_fit.queue_global)."""
        refuse_view_only("queueing a job")
        prj = project_of()
        try:
            return studio_fit.queue_global(prj, body)
        except (ValueError, OSError, KeyError) as e:
            raise HTTPException(400, str(e))

    @r.post("/api/project/studio/fit/candidates")
    async def studio_fit_candidates(body: dict = Body(...)):
        """{job, model, frame {apix, origin}}: a Fit model job's placements as transforms of the model object."""
        def run(prj):
            try:
                return studio_fit.candidates(prj, body.get("job"), str(body.get("model") or ""), body.get("frame"))
            except KeyError as e:
                raise ValueError(str(e))
        return await task("fitcands", dict(body, t=int(time.time() // 3)), "reading the fit's placements", bad(run))
