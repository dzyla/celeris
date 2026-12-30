# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data the dashboard shows directly (not figures): class galleries to choose classes from, and maps for the 3D
viewer.

class_gallery(project, job): the classes of a Class2D job (its class averages) or of a HeteroRefine / Class3D /
ModeMaps / InitialModel-with-several-classes job (three projections of each class map), largest first, with particles,
share and resolution; for a Select job, the classes of its source and which it keeps.

map_views(path): projections and central sections of a map, as pictures for the job page.

volume_payload(path, size, color): a map downsampled to <= size^3 as 8-bit voxels for the browser's raymarcher -
bytes: uint32 header length, JSON header (shape, apix, value range, suggested isosurface levels - "clean" the
default, _clean_level - colour range), with dust (small isolated pieces of noise at that level) hidden unless dust=False;
the voxels (z, y, x order, uint8), then optionally a colour volume (e.g. local resolution) on the same grid.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import io
import json
import math
import re
import os
import struct
import threading
import time

import numpy as np

from .maputil import read_mrc
from .project import Project, class_table, has_classes


_thumb_cache: "collections.OrderedDict[tuple, str]" = collections.OrderedDict()
_thumb_lock = threading.Lock()
THUMB_CACHE = 3000                                   # data URIs kept (~5 - 15 kB each)


def _thumb(img: np.ndarray, px: int = 128) -> str:
    """The image as a PNG data URI (scaled to px, grey levels from the particle circle). Kept by content: encoding is
    most of a gallery's answer (a Class2D of 50 classes: 100 PNGs, 0.24 of 0.35 s on every load of its page)."""
    a = np.ascontiguousarray(img, np.float32)
    key = (a.shape, px, hashlib.blake2b(a.tobytes(), digest_size=16).digest())
    with _thumb_lock:
        got = _thumb_cache.get(key)
        if got is not None:
            _thumb_cache.move_to_end(key)
            return got
    got = _thumb_png(a, px)
    with _thumb_lock:
        _thumb_cache[key] = got
        while len(_thumb_cache) > THUMB_CACHE:
            _thumb_cache.popitem(last=False)
    return got


def _thumb_png(a: np.ndarray, px: int) -> str:
    from PIL import Image
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    inside = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2     # the particle circle sets the scale:
    lo, hi = np.percentile(a[inside], [1, 99.5])                                 # masked-out corners stay dark
    a = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)
    im = Image.fromarray((a * 255).astype(np.uint8))
    if max(im.size) > px:
        im = im.resize((px, px), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_one_way_cache: dict = {}


def _one_way(path: str, imgs: np.ndarray, pops: np.ndarray):
    """The "one way" view: each class turned to match the largest (angles, turned images). Kept per class file and
    populations: searching the angles took most of every gallery load (12 of 15 s on a busy machine, for 30 classes),
    and the Class2D and Select pages load it each time they open."""
    try:
        st = os.stat(path)
    except OSError:                              # (a kept Live round removed since it was read: not cached)
        from .orient2d import class_angles, rotate
        turn = class_angles(imgs, pops)
        return turn, rotate(imgs, turn)
    key = (path, st.st_mtime_ns, st.st_size, pops.tobytes())
    if key not in _one_way_cache:
        from .orient2d import class_angles, rotate
        turn = class_angles(imgs, pops)
        if len(_one_way_cache) >= 16:
            _one_way_cache.pop(next(iter(_one_way_cache)))
        _one_way_cache[key] = (turn, rotate(imgs, turn))
    return _one_way_cache[key]


SORTS = ("size", "number", "resolution", "quality", "signal", "neighbours", "edge")


# the class facts (classevidence.py) as columns: sort name -> (class field, +1 lowest first / -1 highest first)
FACT_SORTS = {"signal": ("signal_nats", -1), "neighbours": ("near_pick_share", 1), "edge": ("edge_r2", 1)}


def class_gallery(project: Project, job, sort: str = "size", frame: str = "particle") -> dict:
    """The classes of a classification for the gallery (largest first; sort: size, number, resolution or quality -
    the predicted quality of classquality.py, highest first, 2D classes of a Class2D)."""
    if sort not in SORTS:
        raise ValueError(f"sort {sort!r}: one of {', '.join(SORTS)}")
    out = _class_gallery(project, job, frame)
    cs = out["classes"]
    if sort == "number":
        cs.sort(key=lambda c: c["cls"])
    elif sort == "resolution":
        cs.sort(key=lambda c: (c.get("res") is None, c.get("res") or 0.0, -c["n"]))
    elif sort == "quality":
        cs.sort(key=lambda c: (c.get("quality") is None, -(c.get("quality") or 0.0), -c["n"]))
    elif sort in FACT_SORTS:                      # a measured fact: its value, classes without it last
        key, sign = FACT_SORTS[sort]
        cs.sort(key=lambda c: (c.get(key) is None, sign * (c.get(key) or 0.0), -c["n"]))
    out["sort"] = sort
    return out


def _live_snapshot(project: Project, j, src) -> dict | None:
    """The kept round of a continuous Class2D a gallery shows (jobs.live_round): a finished Select's own round
    (source_round) while it is kept, else the newest kept round; None for a Class2D with no round kept with its
    images (then its files are read as for any Class2D)."""
    from .jobs_class2d import live_classes
    if j.type == "Select" and j.status != "waiting" and j.params.get("source_round"):
        snap = live_classes(src, int(j.params["source_round"]))
        if snap is not None:
            return snap
    return live_classes(src)


def _class_gallery(project: Project, job, frame: str) -> dict:
    j = project.job(job)
    chosen, waiting = None, False
    if j.type == "Select" and j.params.get("mapscore"):     # particles above a MapScore threshold: kept per class
        from .mapscore import select_gallery
        return select_gallery(project, j)
    if j.type == "Select":
        chosen = [int(k) for k in (j.params.get("classes") or [])]
        waiting = j.status == "waiting"
        src = project.job(j.params["source"])
    else:
        src = j
    summ = project.summary_of(src)
    out = dict(job=j.name, source=src.name, source_type=src.type, waiting=waiting, chosen=chosen, classes=[])
    if j.type == "Select" and j.params.get("rejected_of"):    # the left-out output: "chosen" = what its selection left out
        out["rejected_of"] = project.job(j.params["rejected_of"]).name
    snap = _live_snapshot(project, j, src) if src.type == "Class2D" else None
    if snap is not None:
        # a continuous (Live) Class2D: a kept round (jobs.keep_live_round - its images, labels and table in one file),
        # never the job's table / classes.mrcs / summary, which are a round apart while a round is written; the round
        # shown goes with the choice (complete_select applies it to that round's labels)
        cls_ = snap["cls"]
        path, imgs, apix = snap["path"], snap["images"], snap["apix"]
        pops = np.bincount(cls_[cls_ >= 0].astype(int), minlength=len(imgs))
        n = max(int(pops.sum()), 1)
        out.update(kind="2d", apix=apix, particles=n, round=int(snap["round"]))
        tab = {int(r["cls"]): r for r in snap["table"] if isinstance(r, dict) and "cls" in r}
    elif src.type == "Class2D":
        from . import lastiter
        rec = lastiter.class2d_record(src)
        if rec is not None:                                  # stopped: the classes of its last kept iteration
            t, path = lastiter.particles(rec), rec["paths"]["classes"]
            out["partial"] = dict(it=rec.get("it"), n_iter=rec.get("n_iter"), note=lastiter.note(src, rec),
                                  written=rec.get("written"))
        else:
            t = project.table(src, "particles").read(["cls"])
            path = src.find("classes.mrcs")
        if not path:
            raise ValueError(f"{src.name} has no class averages")
        imgs, apix = read_mrc(path)
        cls_ = np.asarray(t["cls"]).astype(int)
        pops = np.bincount(cls_[cls_ >= 0], minlength=len(imgs))
        n = max(int(pops.sum()), 1)
        out.update(kind="2d", apix=apix, particles=n)
        if summ.get("round"):                    # a continuous (Live) Class2D with no round kept: the summary's round
            out["round"] = int(summ["round"])
        tab = {int(r["cls"]): r for r in summ.get("table", []) if isinstance(r, dict) and "cls" in r}
    if src.type == "Class2D":
        turn, turned = _one_way(path, imgs, pops)
        # (the class scores are of the job's own classes: not shown on a kept round that is not the job's last, nor on
        # a stopped job's last iteration - scores need the finished job's table)
        qual = _quality(project, src) if "partial" not in out and (
            snap is None or int(snap["round"]) == int(summ.get("round") or 0)) else None
        if qual:
            out["quality_model"] = qual.get("model_version")
        q = {int(c["cls"]): c for c in (qual or {}).get("classes", [])}
        from . import classevidence
        facts = classevidence.read(src)          # (kept file only: nothing is computed here)
        for k in np.argsort(-pops):
            r = tab.get(int(k) + 1, {})
            qk = q.get(int(k) + 1) or {}
            out["classes"].append(dict(cls=int(k) + 1, n=int(pops[k]), share=round(float(pops[k]) / n, 4),
                                       res=r.get("res_a"), conf=r.get("conf"), images=[_thumb(imgs[k])],
                                       images_one_way=[_thumb(turned[k])], turn_deg=round(float(turn[k]), 1),
                                       quality=qk.get("score"), quality_judged=qk.get("judged"),
                                       quality_why=qk.get("why"),
                                       **{f: facts[int(k) + 1][f] for f in ("signal_nats", "near_pick_share", "edge_r2")
                                          if f in facts.get(int(k) + 1, {})}))
    elif src.type == "ClassAverages":                # class averages from 2D alignments (classavg.py): to look at, not to select
        path = src.find("classes.mrcs")
        if not path:
            raise ValueError(f"{src.name} has no class averages")
        imgs, apix = read_mrc(path)
        imgs = imgs[None] if imgs.ndim == 2 else imgs
        tab = {int(r["cls"]): r for r in summ.get("table", []) if isinstance(r, dict) and "cls" in r}
        pops = np.array([int(tab.get(k + 1, {}).get("particles", 0)) for k in range(len(imgs))])
        n = max(int(pops.sum()), 1)
        out.update(kind="2d", apix=apix, particles=n, readonly=True)
        turn, turned = _one_way(path, imgs, pops)
        for k in np.argsort(-pops, kind="stable"):
            r = tab.get(int(k) + 1, {})
            out["classes"].append(dict(cls=int(k) + 1, n=int(pops[k]), share=round(float(pops[k]) / n, 4),
                                       images=[_thumb(imgs[k])], images_one_way=[_thumb(turned[k])],
                                       turn_deg=round(float(turn[k]), 1), rot=r.get("rot"), tilt=r.get("tilt")))
    elif has_classes(src):
        rows = {int(r["cls"]): r for r in class_table(summ)}
        out.update(kind="3d", particles=int(summ.get("particles", 0)))
        if src.type in ("TomoClass3D", "SubtomoRefine"):   # classes of tilt stacks / of 3D subtomograms (nref > 1):
            out["readonly"] = True                # a Select job cannot hold them; a later tomography job takes classes
                                                  # by its Classes setting / a class card
        if summ.get("consensus"):                 # an InitialModel's: the map the classes were classified from
            out["consensus"] = summ["consensus"]
        out["refine_each"] = _refine_takes(project, src)
        order = sorted(rows, key=lambda c: -rows[c].get("particles", 0))
        for c in order:
            r = rows[c]
            p = src.find(f"class{c:02d}_map_nomask.mrc") or src.find(f"class{c:02d}_map.mrc")
            ims, shown = [], None
            if p and r.get("particles", 0) > 0:
                from .viewframe import choose
                side, info = choose(project, p, frame, job=src)
                v, apix = read_mrc(p)
                proj = [v.sum(a) for a in (0, 1, 2)]
                cut = _view_square(proj, v.shape[0], apix, side)
                ims = [_thumb(im[cut, cut]) for im in proj]
                shown = _frame_head(info, v.shape[0], cut.stop - cut.start, apix)
            out["classes"].append(dict(cls=c, frame=shown, n=int(r.get("particles", 0)), share=r.get("share"),
                                       res=r.get("resolution_solvent_mask_a") or r.get("resolution_a"),
                                       res_sharpened=r.get("sharpened_resolution_a"), images=ims,
                                       map=project.rel(p) if p else None,
                                       **({} if ims else {"no_image": "no particles in this class" if not r.get("particles", 0)
                                                          else "its map file is not in the job's folder"})))
    else:
        raise ValueError(f"{src.name} is not a classification (Class2D, HeteroRefine, Class3D, ModeMaps, InitialModel "
                         "with several classes)")
    return out


def _refine_takes(project: Project, src) -> bool:
    """Whether Refine3D takes this classification's classes as its particles (jobinputs.input_refusal, the form's own
    rule): the gallery's Refine each class... button is shown only then."""
    try:
        from .jobinputs import input_refusal
        from .jobs import registry
        sp = registry()["Refine3D"]
        i = next(x for x in sp.inputs if x.name == "particles")
        return input_refusal(project, sp, i, src) is None
    except Exception:                                # noqa: BLE001 - no button rather than no gallery
        return False


def _quality(project: Project, src) -> dict | None:
    """The class-quality record of a finished Class2D (kept, or computed now: seconds); None when it cannot be made."""
    from . import classquality
    try:
        return classquality.for_job(project, src)
    except Exception as e:                           # noqa: BLE001 - a gallery shows without the scores
        print(f"[gallery] class quality of {src.name} not available ({e!r})", flush=True)
        return None


def class_preview(project: Project, job, px: int = 76, cols: int = 4, rows: int = 2) -> tuple[bytes, str]:
    """A small picture of a Class2D job's or a 2D Select job's classes for the input chooser's cards: its largest classes
    (a Select: only its own) side by side on the snapshot's 2:1 shape; a Generate projections job: projections evenly
    through its stack. Returns (PNG bytes, the classes file it read)."""
    from PIL import Image
    from .plotstyle import _TOKENS
    j = project.job(job)
    src = project.job(j.params["source"]) if j.type == "Select" else j
    if src.type == "Projections":                       # (volproj.py; the Pick form's template cards)
        path = src.find("projections.mrcs")
        if not path:
            raise ValueError(f"{j.name} has no projections")
        import mrcfile
        with mrcfile.mmap(path, permissive=True, mode="r") as m:
            d = m.data[None] if m.data.ndim == 2 else m.data
            idx = np.unique(np.linspace(0, len(d) - 1, min(len(d), cols * rows)).round().astype(int))
            imgs = np.array(d[idx], np.float32)
        if (src.params or {}).get("invert"):
            imgs = -imgs
        path_k = path
    else:
        path_k = None
    from . import lastiter
    rec = lastiter.class2d_record(src)                  # a stopped Class2D: its last kept iteration (as its gallery)
    path = rec["paths"]["classes"] if rec is not None else \
        src.find("classes.mrcs") if src.type in ("Class2D", "ClassAverages") else path_k
    if not path:
        raise ValueError(f"{j.name} has no 2D class averages")
    if path_k is None:
        imgs, _ = read_mrc(path)
        imgs = imgs[None] if imgs.ndim == 2 else imgs
    if src.type == "Projections":
        pops = np.ones(len(imgs), int)
    elif src.type == "ClassAverages":                     # (the Pick form's template cards)
        from .picktemplates import _pops
        pops = np.maximum(_pops(project, src, len(imgs)), 1)
    else:
        cls = np.asarray((lastiter.particles(rec) if rec is not None else
                          project.table(src, "particles").read(["cls"]))["cls"]).astype(int)
        pops = np.bincount(cls[cls >= 0], minlength=len(imgs))
    ks = np.argsort(-pops) if j.type != "Select" else \
        sorted((k - 1 for k in j.params.get("classes", []) if 0 < k <= len(imgs)), key=lambda k: -pops[k])
    ks = [int(k) for k in ks if pops[k] > 0][:cols * rows]
    if not ks:
        raise ValueError(f"{j.name} has no classes to show")
    tok = _TOKENS["dark"]
    bg = tuple(int(tok["well"][i:i + 2], 16) for i in (1, 3, 5))
    gap = 2
    sheet = Image.new("RGB", (cols * px + (cols - 1) * gap, rows * px + (rows - 1) * gap), bg)
    for n, k in enumerate(ks):
        a = np.asarray(imgs[k], np.float32)
        h, w = a.shape
        yy, xx = np.ogrid[:h, :w]
        lo, hi = np.percentile(a[(yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2], [1, 99.5])
        im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8))
        sheet.paste(im.resize((px, px), Image.BILINEAR).convert("RGB"), ((n % cols) * (px + gap), (n // cols) * (px + gap)))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), path


def _view_square(projections, b, apix, frame_a):
    """The same centred square for the gallery, projections and real-space sections."""
    if frame_a is not None:
        return _cube_a((b,), apix, frame_a)[0]
    r = 0
    for im in projections:
        h, w = im.shape
        yy, xx = np.ogrid[:h, :w]
        d = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
        bg = np.median(im[d > 0.45 * min(h, w)]) if (d > 0.45 * min(h, w)).any() else 0.0
        a = im - bg
        on = a > 0.06 * max(float(a.max()), 1e-12)
        if on.any():
            r = max(r, float(d[on].max()))
    half = int(min(b / 2, max(b * 0.2, r * 1.12 + 2)))
    return slice(b // 2 - half, b // 2 + half)


def map_views(path: str, px: int = 384, frame_a: float | None = None) -> dict:
    """Projections along z, y, x and central sections of a map (as in plots3d.map_views_figure), large PNG data URIs
    for the job page's preview before the 3D viewer is opened (and a running 3D job's live maps). frame_a: the square
    shown, in Å (viewframe: the particle frame, including the current 3D sphere; inf: the whole box); None: around this
    map's own density in its projections."""
    v, apix = read_mrc(path)            # (z, y, x) whatever the file's MAPC / MAPR / MAPS
    b = v.shape[0]
    ims = [v.sum(0), v.sum(1), v.sum(2), v[b // 2], v[:, b // 2], v[:, :, b // 2]]
    names = ["projection z", "projection y", "projection x", "section z", "section y", "section x"]
    cut = _view_square(ims[:3], b, apix, frame_a)
    crop = cut.stop - cut.start
    # central sections of the map's Fourier transform (= the 2D transforms of the projections): even, round
    # amplitudes out to the edge mean isotropic detail; streaks, a missing wedge or a lopsided disc mean preferred views
    four = []
    for im in ims[:3]:
        f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(im - im.mean()))))
        lo, hi = np.percentile(f, [5, 99.8])
        four.append(np.clip((f - lo) / max(hi - lo, 1e-9), 0, 1))
    ims = [im[cut, cut] for im in ims]
    return dict(name=os.path.basename(path), box=list(v.shape), apix=apix, crop=crop,
                box_a=round(b * apix, 1), shown_a=round(crop * apix, 1),
                views=[dict(label=n, src=_thumb(im, px)) for n, im in zip(names, ims)],
                fourier=[dict(label=f"Fourier section {a}", src=_thumb(f, px)) for a, f in zip("zyx", four)],
                nyquist_a=round(2 * apix, 2))


def _downsample(v: np.ndarray, size: int) -> np.ndarray:
    import torch
    from . import gpu
    n = max(v.shape)
    if n <= size:
        return v
    t = torch.as_tensor(np.array(v, np.float32))[None, None]
    out = gpu.adaptive_avg_pool(t, (round(v.shape[0] * size / n), round(v.shape[1] * size / n),
                                                      round(v.shape[2] * size / n)))
    return out[0, 0].numpy()


def map_sd(v: np.ndarray) -> tuple:
    """(mean, standard deviation) of a map as its file holds it: every voxel, the float values, in float64 (summed a
    z plane at a time, no float64 copy of the map). This is the viewers' sigma: a level "k sd" is k times it, whatever
    part of the box is shown, the load size, the 8-bit packing or the dust hidden."""
    v = np.asarray(v)
    n = int(v.size)
    if not n:
        return 0.0, 0.0
    planes = v.reshape(v.shape[0], -1) if v.ndim > 1 else v.reshape(1, -1)
    s1 = s2 = 0.0
    for z in range(planes.shape[0]):
        p = planes[z].astype(np.float64)
        s1 += float(p.sum())
        s2 += float(np.dot(p, p))
    mean = s1 / n
    return mean, float(np.sqrt(max(s2 / n - mean * mean, 0.0)))


def _pieces(m: np.ndarray):
    """Connected pieces of m: labels (ndimage.label's) and their sizes. Labelled inside the bounding box of m and
    counted over m's voxels only: the same labels (a sub-box keeps the raster order that numbers them) at a fraction of
    the time - _clean_level labels a few dozen thresholds of a mostly empty grid per payload."""
    from scipy import ndimage
    m = np.asarray(m, bool)
    lab = np.zeros(m.shape, np.int32)
    ix = [np.flatnonzero(m.any(axis=tuple(j for j in range(m.ndim) if j != a))) for a in range(m.ndim)]
    if any(len(i) == 0 for i in ix):
        return lab, np.zeros(0, int)
    box = tuple(slice(int(i[0]), int(i[-1]) + 1) for i in ix)
    sub = m[box]
    lab_s, k = ndimage.label(sub)
    lab[box] = lab_s
    return lab, (np.bincount(lab_s[sub])[1:] if k else np.zeros(0, int))


def _clean_level(v: np.ndarray, default: float, floor: float, peak: float):
    """The isosurface level that shows the map in one piece: the usual default (5 sigma, 20 % of the peak) when its
    surface is >= 98 % one connected body, else the level where the largest body holds the largest share of the
    surface (a sharpened map: INX-6 at 6 % of the peak, the volume of the unsharpened map at 20 %, instead of 1,600
    speckles at 20 %). Also the region to keep when dust is hidden: pieces >= 1 % of the largest, dilated by 2
    voxels (so lowering the level a little still shows their edges), less the small pieces."""
    def share(t):
        lab, sz = _pieces(v >= t)
        return (float(sz.max() / sz.sum()) if sz.size else 0.0), lab, sz
    best, lab, sz = share(default)
    level = default
    if best < 0.98:
        for t in np.linspace(floor, floor + 0.5 * (peak - floor), 24):
            f, l2, s2 = share(t)
            if f > best + 1e-3:
                best, level, lab, sz = f, float(t), l2, s2
    return level, _body_of(lab, sz, v.shape)


def _body_of(lab: np.ndarray, sz: np.ndarray, shape) -> np.ndarray:
    """The region dust hiding keeps (_pieces' labels and sizes at one level): pieces >= 1 % of the largest, dilated by
    2 voxels, less the small pieces themselves; everything when nothing is above the level."""
    from scipy import ndimage
    if not sz.size:
        return np.ones(shape, bool)
    keep = np.isin(lab, np.flatnonzero(sz >= max(0.01 * sz.max(), 8)) + 1)
    return ndimage.binary_dilation(keep, iterations=2) & ~((lab > 0) & ~keep)    # without the small pieces themselves


def _roughness(v: np.ndarray, level: float) -> float:
    """Surface area / volume^(2/3) of the large pieces above `level` (voxel faces): ~20 for a refined map on the
    viewer's grid, ~80 for an over-sharpened one (INX-6, B -220), whose surface is noise at any level."""
    lab, sz = _pieces(v >= level)
    if not sz.size:
        return 0.0
    m = np.isin(lab, np.flatnonzero(sz >= 0.01 * sz.max()) + 1).astype(np.int8)
    area = sum(np.count_nonzero(np.diff(m, axis=a)) for a in range(3))
    return float(area / max(m.sum(), 1) ** (2 / 3))


MASKED_CORNERS = 0.1   # corners whose sd is below this x the map's own spread below their mean are a mask's, not noise
SURFACE_RULE = 2       # the default level's rule: 2 = corners judged against the map (MASKED_CORNERS); 1 = the earlier
                       # rule (corners with sd > 1e-4 of the peak are noise). Jobs that store meshes keep
                       # the rule they were made with (PlaceMoleculesSettings.surface_rule); snapshots cache by it.
                       # (rt-quality's interim limit, sd > 5e-3 x the peak, unversioned, is replaced by rule 2: it
                       # called a density-modified unmasked beta-gal map masked - corners 3.75e-3 of the peak, ratio
                       # to the map 0.17 - and gave 20 % of the peak, 0.26 M A^3, where 5 sigma encloses 0.57 M A^3,
                       # the molecule's volume; on the aligned 80S, the masked synthetic map and unmasked half maps
                       # both rules agree)


def _noise_levels(noise: np.ndarray, peak: float, values: np.ndarray | None = None):
    """Suggested levels: multiples of the noise at the box corners (unmasked maps), or - masked maps, no noise there -
    fractions of the strongest density; with the default and the lowest level the clean-level search may go to.
    values: the map on the same grid. A masked map resampled (rotated, shifted, re-boxed: VolumeTools align) keeps a
    trace of interpolation in its corners, sd ~1e-4 of the peak, which read as noise: its 5 sigma was 4.4e-5 for an
    aligned 80S map (EMD-4474; 0.004 encloses the molecule) and the surface was the mask's sphere. Corners are the
    map's noise only when their sd is at least MASKED_CORNERS x the rms below their mean over the whole map (the
    solvent's negative half: ~1 x for an unmasked map, 0.002 for that map, where the solvent inside the mask is
    the noise)."""
    sd = float(noise.std()) if noise.size else 0.0
    mu = float(noise.mean()) if noise.size else 0.0
    noisy = sd > 1e-4 * max(abs(peak), 1e-12)
    if noisy and values is not None:
        below = np.asarray(values, np.float32)
        below = below[below < mu] - mu
        if below.size and sd < MASKED_CORNERS * float(np.sqrt(np.mean(below.astype(np.float64) ** 2))):
            noisy = False
    if noisy:
        return {f"{k}σ": mu + k * sd for k in (3, 5, 8)}, "5σ", mu + 3 * sd
    return {f"{int(f * 100)}%": f * peak for f in (0.1, 0.2, 0.35)}, "20%", 0.02 * peak


PREVIEW_BOX = 128           # a preview payload reads every k-th plane of the map: the whole box at <= this many voxels


class _StagedRead:
    """A big map read in two passes on a thread of its own: every k-th z plane first (the preview: those planes
    averaged in k x k blocks), then the others. The viewer asks for the preview and the full payload at once; both
    wait on one read of the file instead of two reads competing for the disk (beta-gal 512^3 on a Windows drive
    under WSL, cold: preview 5.3 s, full 14.0 s with two reads; full 11.4 s with one plain read)."""

    def __init__(self, path: str, n, dt, off: int, apix: float, k: int):
        self.preview = self.full = self.key = None
        self.path, self.n, self.dt, self.off, self.apix, self.k = path, n, dt, off, apix, k
        self.error = None
        self.pre_done, self.full_done = threading.Event(), threading.Event()
        self.fh = open(path, "rb", buffering=0)      # (opened now: a path that names an open descriptor, filesend.pinned,
        threading.Thread(target=self._run, daemon=True, name="map-read").start()     # is good only while it is open)

    def _run(self):
        n, k, dt = self.n, self.k, self.dt
        try:
            plane = n[1] * n[2] * dt.itemsize
            full = np.empty(n, dt)
            mv = memoryview(full.reshape(-1).view(np.uint8))
            ny, nx = n[1] // k * k, n[2] // k * k
            first = list(range(0, n[0], k))
            with self.fh as fh:
                for zs in (first, [z for z in range(n[0]) if z % k]):
                    for z in zs:
                        fh.seek(self.off + z * plane)
                        got = 0
                        while got < plane:
                            r = fh.readinto(mv[z * plane + got:(z + 1) * plane])
                            if not r:
                                raise ValueError(f"{self.path}: the file ends inside plane {z}")
                            got += r
                    if zs is first:
                        sub = full[first, :ny, :nx].astype(np.float32)
                        self.preview = sub.reshape(len(first), ny // k, k, nx // k, k).mean((2, 4))
                        self.pre_done.set()
            self.full = full.astype(np.float32, copy=False)
        except Exception as e:                       # noqa: BLE001 - given to the waiting requests
            self.error = e
        finally:
            try:
                self.fh.close()                      # (also when the read failed before its with: no memory)
            except OSError:
                pass
            self.pre_done.set()
            self.full_done.set()
            with _reads_lock:
                if _reads.get(self.key) is self:
                    _reads.pop(self.key, None)

    def wait(self, which: str):
        (self.pre_done if which == "preview" else self.full_done).wait()
        if self.error is not None:
            raise self.error
        return self.preview if which == "preview" else self.full


_reads: dict = {}              # (device, inode, mtime, size, box) -> its _StagedRead while it runs
_reads_lock = threading.Lock()


def _staged(path: str, box: int = PREVIEW_BOX):
    """The staged read of a big map (one per file version, joined while it runs), or None for a small one (k = 1)."""
    import mrcfile
    from .maputil import mrc_axes
    with mrcfile.mmap(path, "r", permissive=True) as f:
        n, dt = f.data.shape, f.data.dtype
        off = f.header.nbytes + f.extended_header.nbytes
        apix = float(f.voxel_size.x)
        axes = mrc_axes(f.header)
    k = max(1, -(-max(n) // box))
    if k == 1 or len(n) != 3 or axes != (1, 2, 3):      # (another axis order: read_mrc transposes it whole)
        return None
    st = os.stat(path)
    key = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, box)      # (the file, whatever path names it)
    with _reads_lock:
        r = _reads.get(key)
        if r is None:
            r = _StagedRead(path, n, dt, off, apix, k)
            r.key = key
            _reads[key] = r
    return r


def read_preview(path: str, box: int = PREVIEW_BOX) -> tuple[np.ndarray, float, int]:
    """A quick coarse look at a big map: every k-th z plane (k = ceil(n / box)), each averaged in k x k blocks, from
    the map's staged read (the full map follows from the same read). Returns (the map at ~box^3, its pixel size, k);
    k = 1: the whole map."""
    r = _staged(path, box)
    if r is None:
        v, apix = read_mrc(path)
        return v, apix, 1
    return r.wait("preview"), r.apix * r.k, r.k


def display_filter(v: np.ndarray, apix: float, bfactor: float = 0.0, lowpass_a: float = 0.0) -> np.ndarray:
    """A map as the Studio shows it with sharpen / lowpass (display only, never written): the amplitudes times
    exp(-B s^2 / 4) (B < 0 sharpens; s in 1/A) and, with lowpass_a, a low-pass at 1 / lowpass_a with a cosine edge
    from 0.9 to 1.1 of it. A sharpened map is also low-passed at Nyquist's 0.95 (its corners would only add noise)."""
    from scipy import fft
    v = np.asarray(v, np.float32)
    F = fft.rfftn(v, workers=-1)
    fz = np.fft.fftfreq(v.shape[0], apix).astype(np.float32)[:, None, None]
    fy = np.fft.fftfreq(v.shape[1], apix).astype(np.float32)[None, :, None]
    fx = np.fft.rfftfreq(v.shape[2], apix).astype(np.float32)[None, None, :]
    s2 = fz * fz + fy * fy + fx * fx
    w = np.ones_like(s2)
    cut = 1.0 / float(lowpass_a) if lowpass_a else (0.95 / (2 * apix) if bfactor < 0 else 0.0)
    if bfactor:     # (beyond the cut the weight is 0 before the exponential, which is capped: no inf x 0)
        e = np.minimum(-float(bfactor) * s2 / 4.0, 60.0)
        if cut:
            e[np.sqrt(s2) >= 1.1 * cut] = -np.inf
        w *= np.exp(e).astype(np.float32)
    if cut:
        s = np.sqrt(s2) / cut
        w *= np.where(s <= 0.9, 1.0, np.where(s >= 1.1, 0.0, 0.5 * (1 + np.cos(np.pi * (s - 0.9) / 0.2)))).astype(np.float32)
    F *= w
    return fft.irfftn(F, s=v.shape, workers=-1).astype(np.float32)


def read_map(path: str) -> tuple[np.ndarray, float]:
    """read_mrc for the viewer: a big map through its staged read, so a preview asked for meanwhile shares it."""
    r = _staged(path)
    if r is None:
        return read_mrc(path)
    return r.wait("full"), r.apix


def _coarse_look(v0: np.ndarray, smooth: bool | None, rule: int = SURFACE_RULE, lowest: float | None = None) -> dict:
    """A map on a 128 grid of its whole box: smooth (rough surface: _roughness > 40, unless given), the coarse grid
    (vc, smoothed when smooth), its clean level and body, and reach (how far the particle extends: 1 = half the box).
    lowest: a level the view draws below the default (map units): the reach holds its large pieces too."""
    from scipy import ndimage
    vc = _downsample(v0, 128)
    pkc = float(np.percentile(vc, 99.9))
    if smooth is None:
        smooth = _roughness(vc, 0.2 * pkc) > 40 if pkc > 0 else False
    if smooth:
        vc = ndimage.gaussian_filter(vc, 1.0)
    k = max(2, min(vc.shape) // 8)
    corners = np.concatenate([vc[z:z + k if z == 0 else None, y:y + k if y == 0 else None, x:x + k if x == 0 else None]
                              .ravel() for z in (0, -k) for y in (0, -k) for x in (0, -k)])
    lv_c, dflt_c, floor_c = _noise_levels(corners, float(np.percentile(vc, 99.9)), vc if rule >= 2 else None)
    level_c, body_c = _clean_level(vc, lv_c[dflt_c], floor_c, float(np.percentile(vc, 99.9)))
    on = np.argwhere(body_c & (vc >= level_c))
    reach = reach_clean = 1.0
    if len(on):
        cc = (np.array(vc.shape) - 1) / 2
        reach = float(np.sqrt((((on - cc) / (max(vc.shape) / 2)) ** 2).sum(1)).max())
        reach_clean = reach
        # the crop must hold what the lowest level the viewer offers shows (its large pieces, not the noise's specks):
        # cut at the clean level's reach, an icosahedral virus (box 200) came as a 74 px cube and its
        # outer shell, at r 56 - 78 px in the half maps, ran into the cube's faces as the level was lowered
        lo = min(lv_c[dflt_c], level_c)            # (the default: 5 sigma unmasked - at 3 the noise joins up -, 20 % masked)
        if lowest is not None:                      # (the level drawn, when lower: a crop at the default's reach cut it)
            lo = min(lo, float(lowest))
        lab, sz = _pieces(vc >= lo)
        if sz.size:
            big = np.flatnonzero(sz >= 0.01 * sz.max()) + 1
            far = np.argwhere(np.isin(lab, big))
            reach = max(reach, float(np.sqrt((((far - cc) / (max(vc.shape) / 2)) ** 2).sum(1)).max()))
    return dict(vc=vc, smooth=bool(smooth), level=float(level_c), body=body_c, reach=min(reach, 1.0),
                reach_clean=min(reach_clean, 1.0))


def _cube(shape, reach: float) -> tuple:
    """The particle's cube about the box centre (slices z, y, x), reach (of _coarse_look) plus a margin."""
    n0 = max(shape)
    hw = int(min(n0 // 2, np.ceil(reach * 1.08 * n0 / 2) + 4))
    return tuple(slice(max(n // 2 - hw, 0), min(n // 2 + hw, n)) for n in shape)   # inside the file on every axis


def _cube_a(shape, apix: float, side_a: float) -> tuple:
    """A cube of side side_a (Å; inf: the whole box) about the box centre (slices z, y, x): viewframe's fixed frame,
    the same Å for every map of the same particles whatever their pixel size."""
    n0 = max(shape)
    if not np.isfinite(side_a) or side_a >= n0 * apix - 1e-5:
        return tuple(slice(0, n) for n in shape)          # include the last plane of an odd box
    # Round to the nearest centred pair of voxels, but never spend more than the margin on a coarse grid.
    from .viewframe import FRAME_MARGIN
    half = side_a / (2 * apix)
    hw = max(4, round(half), math.ceil(half / FRAME_MARGIN))
    return tuple(slice(max(n // 2 - hw, 0), min(n // 2 + hw, n)) for n in shape)   # inside the file on every axis


def _frame_head(frame_info, n0: int, crop: int, apix: float) -> dict:
    """The header's frame: the rule used (particle / tight / box), the box and the cube shown in Å."""
    f = dict(frame_info or dict(rule="tight"))
    f.update(box_a=round(n0 * apix, 1), shown_a=round(crop * apix, 1))
    return f


def _fixed_extent(head: dict, crop: int, apix: float):
    """In the particle frame the viewer's first zoom (head extent: the particle's radius / half the shown cube) is
    the larger of the mask and 3D sphere diameters, independent of the density at this map's level."""
    f = head.get("frame") or {}
    d = f.get("diameter_a")
    if f.get("rule") == "particle" and d:
        head["extent"] = round(min(1.0, float(d) / max(crop * apix, 1e-9)), 3)


def _outside_value(c: np.ndarray):
    """The value a local-resolution map holds at all eight corners of its box (outside its mask), else None."""
    if c.ndim != 3:
        return None
    k = [c[z, y, x] for z in (0, -1) for y in (0, -1) for x in (0, -1)]
    f = float(k[0])
    return f if np.isfinite(f) and f > 0 and all(abs(float(x) - f) <= 1e-3 * f for x in k) else None


def volume_payload(path: str, size: int = 256, color: str | None = None, dust: bool = True,
                   smooth: bool | None = None, mask: str | None = None, preview: bool = False,
                   crop: bool = True, frame_a: float | None = None, frame_info: dict | None = None,
                   rule: int = SURFACE_RULE, filt: tuple | None = None, dust_level: float | None = None,
                   name: str | None = None, color_file: str | None = None, color_mask: str | None = None,
                   mask_name: str | None = None) -> bytes:
    """The map cropped to the particle (a cube about the box centre, so symmetry axes stay central) and only then
    downsampled to <= size^3: INX-6 (box 240, particle in the middle half) is shown at its full 1.23 A/px instead of
    1.85 A for the whole box at 160. smooth: Gaussian of one shown voxel, for the view only (None: when the surface
    is rough - _roughness > 40 on a 128 grid of the whole box; sharpened maps, the INX-6 one goes from 1,600 pieces to
    one). color: a local-resolution map, sent as a second volume (0..255 of its range on the surface); mask: a solvent
    mask, a third volume (0..1 -> 0..255), both on the shown grid. preview: the map from read_preview (every k-th
    plane), without colour or mask, for the viewer to show while the full payload comes; the header's box, crop and
    file pixel size stay the map file's (preview = k). crop=False: the whole box (the mask editor, maskedit.py: a
    mask reaches beyond the particle's cube). frame_a: the cube's side in Å (viewframe.choose: the particle frame, the
    larger of the mask and 3D sphere with a margin; inf: the whole box); None: the automatic "tight"
    crop to this map's own density (_coarse_look). frame_info: the header's frame (rule, diameter_a, source). rule:
    the default level's rule (SURFACE_RULE; 1: the earlier one, for a PlaceMolecules job made with it). filt: (B, low-pass
    A) for the view only (display_filter: the Studio's sharpen / lowpass; the header's filter says it); None: the map.
    dust_level: the level the view draws (map units; None: the clean level): dust is judged at it - the pieces above
    it that are large, so a lower level is not cut where the clean level's body ends and a higher one drops the
    specks that come apart from the body - and the tight crop reaches its large pieces when it is lower (header
    dust_level). name: the map's name in the header (default: the file's); color_file: the colour map's own path,
    where its solvent mask is looked for (default: color); color_mask: that mask, already found (a path that names an
    open descriptor); mask_name: the mask's name in the header - these for paths of filesend.pinned.
    The header's sd and mean are the map file's (map_sd: whole map, float values, before filt, the crop, dust and
    the 8-bit packing): a level given in sd is that many times sd in every viewer."""
    from scipy import ndimage
    if preview:
        v0, apix, kp = read_preview(path)
        color = mask = None
    else:
        v0, apix = read_map(path)
        kp = 1
    stats = None if preview else map_sd(v0)       # (the file's values: before a display filter, the crop, the 8 bits)
    if filt and not preview and any(filt):
        v0 = display_filter(v0, apix, *filt)
    n0 = max(v0.shape)
    # 1. a coarse look at the whole box: is it rough, how far does the particle reach
    look = _coarse_look(v0, smooth, rule, dust_level)
    smooth, reach = look["smooth"], look["reach"]
    # 2. the particle's cube at up to `size` voxels
    whole = not crop
    if whole:                                   # every voxel (_cube's n // 2 +- n0 // 2 drops the last plane of an
        cut = tuple(slice(0, n) for n in v0.shape)     # odd box: 65 -> 0:64)
    elif frame_a is not None:
        cut = _cube_a(v0.shape, apix, frame_a)
    else:
        cut = _cube(v0.shape, reach)
    v = _downsample(v0[cut], size)
    shown = max(v.shape)
    apix_d = apix * max(sl.stop - sl.start for sl in cut) / shown      # (crop / shown)
    if smooth:
        v = ndimage.gaussian_filter(v, 1.0)
    crop = max(sl.stop - sl.start for sl in cut)
    d = crop / shown                            # original voxels per shown voxel: the corners' noise on the shown grid
    kk = max(4, int(min(v0.shape) // 8))
    noise = []
    for z in (0, -kk):
        for y in (0, -kk):
            for x in (0, -kk):
                cub = v0[z:z + kk if z == 0 else None, y:y + kk if y == 0 else None, x:x + kk if x == 0 else None]
                cub = _downsample(cub, max(2, round(kk / d)))
                noise.append((ndimage.gaussian_filter(cub, 1.0) if smooth else cub).ravel())
    peak = float(np.percentile(v, 99.9))
    noise = np.concatenate(noise)
    levels, default, floor = _noise_levels(noise, peak, v if rule >= 2 else None)
    noise_ms = (float(noise.mean()), float(noise.std())) if any(k.endswith("σ") for k in levels) else None
    vs = v if v.size <= 6e6 else _downsample(v, max(v.shape) // 2)      # the level search on <= 6 M voxels
    level, _ = _clean_level(vs, levels[default], floor, float(np.percentile(vs, 99.9)))
    lo = float(min(np.percentile(v, 1), 0.0))
    hi = float(np.percentile(v, 99.995))
    q = np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1)
    data = (q * 255).astype(np.uint8)
    if dust_level is None:
        _, body = _clean_level(v, level, level, peak)                    # dust at that level, on the shown grid
    else:                                                                # dust at the level drawn, on the bytes drawn
        l8 = np.ceil((float(dust_level) - lo) / max(hi - lo, 1e-12) * 255 - 1e-6)   # (a piece the 8 bits part is one)
        body = _body_of(*_pieces(data >= l8), v.shape)
    levels = {"clean": level, **levels}
    head = dict(shape=list(data.shape), apix=apix_d, apix_file=apix, box=n0, crop=crop,
                crop_start=[int(sl.start) for sl in cut], crop_size=[int(sl.stop - sl.start) for sl in cut],   # z, y, x
                min=lo, max=hi, levels=levels, level=level, name=name or os.path.basename(path), dust=bool(dust),
                smooth_a=round(apix_d, 2) if smooth else 0,
                frame=_frame_head(dict(rule="box") if whole else frame_info, n0, crop, apix))
    try:                                        # Å of voxel 0: the structure's frame of a view string (web/viewmatrix.js)
        from .maputil import mrc_origin
        head["origin"] = [round(x, 4) for x in mrc_origin(path, apix / kp)]   # (a preview: apix is k x the file's)
    except Exception:                           # (not an MRC header: the file's corner)
        head["origin"] = [0.0, 0.0, 0.0]
    if stats:                                   # the map file's mean and standard deviation: the unit of a level in sd
        head.update(mean=stats[0], sd=stats[1])  # (a preview has none: its planes are averaged; the full payload follows)
    if dust_level is not None:                  # (only when asked: the payload without it is as before)
        head["dust_level"] = float(dust_level)
    if filt and not preview and any(filt):      # (display only: the map file is not changed)
        head["filter"] = dict(bfactor=float(filt[0] or 0.0), lowpass_a=float(filt[1] or 0.0))
    if noise_ms:                                # the box corners' noise on the shown grid: the viewer's 1 / 3 / 5 sigma marks
        head["noise"] = dict(mean=noise_ms[0], sd=noise_ms[1])
    if kp > 1:                                  # in the map file's voxels (pick() reads them)
        head.update(preview=kp, apix_file=apix / kp, box=n0 * kp, crop=crop * kp,
                    crop_start=[x * kp for x in head["crop_start"]], crop_size=[x * kp for x in head["crop_size"]])
    if dust:                                    # hide dust: only the density near the surface's large pieces
        data[~body] = 0
    on = np.argwhere(body & (v >= level))       # the particle's radius / half the shown box: the viewer's first zoom
    if len(on):
        c = (np.array(v.shape) - 1) / 2
        head["extent"] = round(float(np.sqrt((((on - c) / (max(v.shape) / 2)) ** 2).sum(1)).max()), 3)
    _fixed_extent(head, crop, apix)
    rc = look["reach_clean"]                    # the clean level's body past the particle frame: said in the corner
    if head["frame"].get("rule") == "particle" and rc * n0 > crop + 2:
        head["frame"]["beyond_a"] = round(rc * n0 * apix, 1)
    payload = [data.tobytes(order="C")]
    if color:
        c0, c_apix = read_mrc(color)
        # the value a local-resolution map holds outside its mask (INX-6: the global 3.6 A; others 10 x Nyquist, 27 A):
        # the one at all eight box corners. Shown voxels that mix any of it are left out of the colour range: an
        # unmasked map (a locally filtered one keeps faint low-passed density outside the mask) has its surface there
        # too, and the range ran from 3.8 to 27 A, the particle in one colour (2.7 - 5 A on the masked map)
        # The job's solvent mask beside it (jNNN[_classNN]_mask.mrc), when there is one, bounds it further: inside the
        # local-resolution map's own mask the solvent holds values up to 27 A too, and the filtered map's halo is there.
        fill = _outside_value(c0)
        inside = None if fill is None else (np.abs(c0[cut] - fill) > 1e-3 * abs(fill)).astype(np.float32)
        cf = color_file or color
        mpath = color_mask or re.sub(r"localres\.mrc$", "mask.mrc", cf)
        if mpath != cf and os.path.exists(mpath):
            try:
                sm_, _ = read_mrc(mpath)
                if sm_.shape == c0.shape:
                    sm_ = (sm_[cut] > 0.5).astype(np.float32)
                    inside = sm_ if inside is None else inside * sm_
            except (OSError, ValueError):
                pass
        inside = None if inside is None else _downsample(inside, size) > 0.999
        c = _downsample(c0[cut], size)
        del c0
        if c.shape == data.shape:
            # the range from the values on the surface (a shell about the shown level, inside the particle) - not
            # the whole box, where a local-resolution map holds the global value outside its mask (INX-6: 3.6 A
            # everywhere outside; on the surface 2.8 - 6.9 A)
            shell = body & (v >= 0.6 * level) & (v <= 1.6 * level) & np.isfinite(c) & (c > 0)
            if inside is not None:                  # (a surface all in the halo: the particle's values inside)
                shell = shell & inside if (shell & inside).sum() > 100 else inside & np.isfinite(c) & (c > 0)
            vals = c[shell] if shell.sum() > 100 else c[np.isfinite(c) & (c > 0)]
            qlo, lo2, hi2, qhi = (np.percentile(vals, [0.5, 2, 98, 99.5]) if vals.size else (0.0, 0.0, 1.0, 1.0))
            cq = np.clip((np.nan_to_num(c, nan=qhi) - qlo) / max(qhi - qlo, 1e-12), 0, 1)
            payload.append((cq * 255).astype(np.uint8).tobytes(order="C"))
            head.update(color=dict(name=os.path.basename(color_file or color), lo=float(qlo), hi=float(qhi), min=float(lo2),
                                   max=float(hi2), nyquist=round(2 * float(c_apix), 3)))   # local values at it are bounds
    if mask:
        m, _ = read_mrc(mask)
        if m.shape == v0.shape:
            m = _downsample(m[cut], size)
            payload.append((np.clip(np.nan_to_num(m), 0, 1) * 255).astype(np.uint8).tobytes(order="C"))
            head["mask"] = dict(name=mask_name or os.path.basename(mask))
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h + b"".join(payload)


MAX_COMPARE = 8             # maps in one comparison payload: two RGBA textures in the viewer
MAX_FRAMES = 32             # a motion's frames in one payload (volume.js loadFrames: crossfaded into the one map)
FRAME_VOXELS = 128 * 2 ** 20    # the frames' shown voxels in all (bytes on the GPU): fewer per frame for long series


def frames_size(n: int, size: int) -> int:
    """The shown size of each of n frames asked for at `size` voxels across: at most FRAME_VOXELS in all (3 frames
    keep 355, 11 frames 230, 32 frames 161; a map whose particle's cube is smaller is shown as it is)."""
    return max(48, min(int(size), int((FRAME_VOXELS / max(int(n), 1)) ** (1 / 3))))
DIFF_LOWPASS_A = 8.0        # a difference map is of the maps smoothed by a Gaussian of sigma = this / 4


def _on_grid(v: np.ndarray, apix: float, shape, apix0: float) -> np.ndarray:
    """A map on another map's grid (box and pixel size): exact Fourier crop / pad (jobs.map_to_box, on the CPU: the
    dashboard opens no GPU context), centred. Not aligned: maps of one job share their frame."""
    if tuple(v.shape) == tuple(shape) and abs(apix / apix0 - 1) < 1e-6:
        return v
    from .jobs import map_to_box
    return map_to_box(v, apix, int(shape[0]), apix0).numpy()


def compare_payload(paths: list, size: int = 160, dust: bool = True, smooth: bool | None = None,
                    diff: bool = False, max_maps: int = MAX_COMPARE, frame_a: float | None = None,
                    frame_info: dict | None = None, names: list | None = None) -> bytes:
    """Several maps (the classes of a classification, a series of a mode) in one payload for the viewer's
    comparison: each map scaled to the first by least squares (s v + o, inside the union of their clean-level bodies
    on the coarse grid), all cropped to one cube (the largest particle) and quantised with one range, so one level
    means the same density in each and the 8-bit volumes can be crossfaded (morph). Maps of another box or pixel size
    are put on the first's grid (_on_grid). diff (two maps A, B): the channels are A, max(A - B', 0) and
    max(B' - A, 0) (B' = B scaled to A), the differences only near the particle (its body dilated by 3 voxels).
    Binary: JSON header length, header (shape, n, names, levels / lo / hi per channel, scale / offset per map, ...),
    then ceil(n / 4) blocks of uint8 RGBA voxels (z, y, x, 4). max_maps: MAX_FRAMES for a motion's frames. frame_a /
    frame_info: as volume_payload (None: the largest of the maps' tight cubes)."""
    from scipy import ndimage
    paths = list(paths)[:2 if diff else max_maps]
    if len(paths) < 2:
        raise ValueError("a comparison needs two maps or more")
    v0, apix = read_map(paths[0])
    maps = [v0]
    sds = [map_sd(v0)[1]]                           # each map file's own standard deviation (before any regridding)
    for p in paths[1:]:
        v, a = read_map(p)
        sds.append(map_sd(v)[1])
        maps.append(_on_grid(v, a, v0.shape, apix))
    looks = [_coarse_look(v, smooth) for v in maps]
    smooth = any(lk["smooth"] for lk in looks)
    if smooth:                                      # one smoothing for all: the same detail in each
        looks = [_coarse_look(v, True) if not lk["smooth"] else lk for v, lk in zip(maps, looks)]
    # 1. scale every map to the first, inside the union of the bodies (coarse grid)
    union = np.zeros(looks[0]["vc"].shape, bool)
    for lk in looks:
        union |= lk["body"] & (lk["vc"] >= lk["level"])
    if union.sum() < 50:
        union[:] = True
    ref = looks[0]["vc"][union]
    fits = [(1.0, 0.0)]
    for lk in looks[1:]:
        x = lk["vc"][union]
        A = np.stack([x, np.ones_like(x)], 1).astype(np.float64)
        sc, of = np.linalg.lstsq(A, ref.astype(np.float64), rcond=None)[0]
        fits.append((float(sc) if sc > 0 else 1.0, float(of) if sc > 0 else 0.0))
    # 2. one cube, every map on the shown grid
    cut = _cube_a(v0.shape, apix, frame_a) if frame_a is not None else _cube(v0.shape, max(lk["reach"] for lk in looks))
    crop = max(sl.stop - sl.start for sl in cut)
    shown = []
    for v, (sc, of) in zip(maps, fits):
        w = _downsample(v[cut], size) * sc + of
        shown.append(ndimage.gaussian_filter(w, 1.0) if smooth else w)
    n_sh = max(shown[0].shape)
    apix_d = apix * crop / n_sh
    # 3. each map's level and body on the shown grid (in the common units: its coarse clean level, scaled)
    levels, bodies = [], []
    for w, lk, (sc, of) in zip(shown, looks, fits):
        lvl0 = lk["level"] * sc + of
        peak = float(np.percentile(w, 99.9))
        ws = w if w.size <= 6e6 else _downsample(w, max(w.shape) // 2)
        lvl, _ = _clean_level(ws, lvl0, 0.5 * lvl0, float(np.percentile(ws, 99.9)))
        _, body = _clean_level(w, lvl, lvl, peak)
        levels.append(float(lvl))
        bodies.append(body)
    names = list(names or [])[:len(paths)] or [os.path.basename(p) for p in paths]   # (names: for pinned paths)
    head = dict(kind="diff" if diff else "maps", shape=list(shown[0].shape), apix=apix_d, apix_file=apix,
                box=max(v0.shape), crop=crop, crop_start=[int(sl.start) for sl in cut],
                crop_size=[int(sl.stop - sl.start) for sl in cut], names=names,
                scale=[round(f[0], 5) for f in fits], offset=[f[1] for f in fits], dust=bool(dust),
                # each map file's standard deviation in the payload's common units (x its scale): a level in sd
                sd=[abs(float(f[0])) * sd for f, sd in zip(fits, sds)],
                smooth_a=round(apix_d, 2) if smooth else 0, frame=_frame_head(frame_info, max(v0.shape), crop, apix))
    if diff:
        a, b = shown
        region = ndimage.binary_dilation(bodies[0] | bodies[1], iterations=3)
        sig = max(1.0, DIFF_LOWPASS_A / 4 / apix_d)     # the differences at ~8 A: class maps differ in noise at Nyquist
        dd = (ndimage.gaussian_filter(a, sig) - ndimage.gaussian_filter(b, sig)) * region
        inside = dd[bodies[0] | bodies[1]]
        sd = 1.4826 * float(np.median(np.abs(inside - np.median(inside)))) if inside.size else float(dd.std())
        hi_d = float(np.percentile(np.abs(inside), 99.99)) if inside.size else 1.0
        hi_d = max(hi_d, 4 * sd, 1e-12)
        lo_a, hi_a = float(min(np.percentile(a, 1), 0.0)), float(np.percentile(a, 99.995))
        qa = np.clip((a - lo_a) / max(hi_a - lo_a, 1e-12), 0, 1)
        if dust:
            qa = qa * bodies[0]
        chans = [qa, np.clip(dd / hi_d, 0, 1), np.clip(-dd / hi_d, 0, 1)]
        lv_d = min(max(4 * sd, 0.15 * hi_d), 0.6 * hi_d)
        head["diff_lowpass_a"] = round(4 * sig * apix_d, 1)
        head.update(n=3, lo=[lo_a, 0.0, 0.0], hi=[hi_a, hi_d, hi_d], levels=[levels[0], lv_d, lv_d],
                    level_b=levels[1], noise_sd=sd, labels=[names[0], f"{names[0]} − {names[1]}",
                                                            f"{names[1]} − {names[0]}"])
    else:
        lo = float(min(min(np.percentile(w, 1) for w in shown), 0.0))
        hi = float(max(np.percentile(w, 99.995) for w in shown))
        chans = []
        for w, body in zip(shown, bodies):
            q = np.clip((w - lo) / max(hi - lo, 1e-12), 0, 1)
            chans.append(q * body if dust else q)
        head.update(n=len(chans), lo=[lo] * len(chans), hi=[hi] * len(chans), levels=levels)
    on = np.argwhere(np.any([b for b in bodies], 0) & (shown[0] >= levels[0]))
    if len(on):
        c = (np.array(shown[0].shape) - 1) / 2
        head["extent"] = round(float(np.sqrt((((on - c) / (n_sh / 2)) ** 2).sum(1)).max()), 3)
    _fixed_extent(head, crop, apix)
    blocks = []
    for g in range(0, len(chans), 4):
        grp = chans[g:g + 4] + [np.zeros_like(chans[0])] * (4 - len(chans[g:g + 4]))
        blocks.append((np.stack(grp, -1) * 255).astype(np.uint8).tobytes(order="C"))
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h + b"".join(blocks)


def _shade(v: np.ndarray, level: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    """A map seen along axis 0 (from index 0) as its lit surface at `level`: (intensity 0..1, coverage 0..1), each
    size x size. Normals from the map's own gradient at the first voxel above the level on each ray."""
    from PIL import Image
    n = v.shape[0]
    m = v >= level
    hit = m.any(0)
    z = m.argmax(0)
    gz, gy, gx = np.gradient(v)
    yy, xx = np.indices(hit.shape)
    nrm = -np.stack([gz[z, yy, xx], gy[z, yy, xx], gx[z, yy, xx]], -1)          # outward: down the density
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    light = np.array([-0.75, -0.45, -0.35])                                     # toward the viewer, upper left
    light /= np.linalg.norm(light)
    lam = np.clip((nrm * light).sum(-1), 0, 1)
    spec = lam ** 24
    fog = 1 - 0.5 * np.clip(z / max(n, 1), 0, 1)                                # nearer is brighter
    out = np.where(hit, (0.16 + 0.74 * lam) * fog + 0.25 * spec, 0)
    im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    hm = Image.fromarray(hit.astype(np.uint8) * 255).resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255, np.asarray(hm, np.float32) / 255


def map_snapshot(path: str, px: int = 150, theme: str = "dark", frame_a: float | None = None) -> tuple[bytes, dict]:
    """A small picture of a map for the input chooser's cards: its surface at the viewer's default level ("clean":
    one piece, dust hidden; smoothed by one voxel), lit, from the front (along z) and tilted 60 degrees about x, side
    by side on the dashboard's dark panel colour (theme "light": on white, for printed reports). Returns (PNG bytes, info: box, apix, level, file). A larger px (the
    job page's still picture of its map) samples the map finer too: 112 voxels across for the cards, up to 192.
    frame_a: the cube shown, in Å (viewframe's particle frame; inf: the whole box); None: around the surface."""
    from PIL import Image
    from scipy import ndimage
    from .plotstyle import _TOKENS
    v0, apix = read_mrc(path)
    v = ndimage.gaussian_filter(_downsample(v0, int(np.clip(px * 0.6, 112, 192))), 1.0)
    k = max(2, min(v.shape) // 8)
    corners = np.concatenate([v[z:z + k if z == 0 else None, y:y + k if y == 0 else None, x:x + k if x == 0 else None]
                              .ravel() for z in (0, -k) for y in (0, -k) for x in (0, -k)])
    peak = float(np.percentile(v, 99.9))
    lv, dflt, floor = _noise_levels(corners, peak, v)
    level, body = _clean_level(v, lv[dflt], floor, peak)
    lo_v = float(v.min())
    v = np.where(ndimage.binary_dilation(body, iterations=1), v, lo_v)          # dust hidden
    on = np.argwhere(v >= level)
    sampled_apix = apix * max(v0.shape) / max(v.shape)
    if frame_a is not None:
        v = v[_cube_a(v.shape, sampled_apix, frame_a)]
    elif len(on):                                                     # the cube about the centre that holds it
        c = (np.array(v.shape) - 1) / 2
        r = int(np.ceil(np.abs(on - c).max() * 1.08)) + 2
        lo = np.maximum(np.floor(c - r).astype(int), 0)
        v = v[lo[0]:lo[0] + 2 * r, lo[1]:lo[1] + 2 * r, lo[2]:lo[2] + 2 * r]
    tilted = ndimage.rotate(v, 60, axes=(0, 1), reshape=False, order=1, cval=lo_v)
    tok = _TOKENS["light" if theme == "light" else "dark"]
    hexrgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    bg, tint = (hexrgb("#ffffff"), hexrgb(tok["ramp"][3])) if theme == "light" else (hexrgb(tok["well"]), hexrgb(tok["ramp"][4]))
    panels = []
    for vol in (v, tilted):
        lit, hit = _shade(vol, level, px)
        panels.append(bg[None, None] * (1 - hit[..., None]) + (tint[None, None] * lit[..., None]) * hit[..., None])
    gap = np.broadcast_to(bg, (px, 4, 3))
    img = np.concatenate([panels[0], gap, panels[1]], 1)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return buf.getvalue(), dict(box=int(v0.shape[0]), apix=round(apix, 4), level=float(level),
                                box_a=round(max(v0.shape) * apix, 1), shown_a=round(max(v.shape) * sampled_apix, 1),
                                file=os.path.basename(path))


def live_classes(clf, job, started: float) -> dict:
    """A running 2D classification as it is now (written by the Class2D job every iteration as live.json; the job
    page draws it): class averages largest first, their sizes, the iteration statistics."""
    from .session import history_rows
    h = clf.history[-1]
    imgs = clf.class_images()
    pops = clf.pop_live.numpy() if hasattr(clf.pop_live, "numpy") else np.asarray(clf.pop_live)
    n = max(float(pops.sum()), 1.0)
    order = np.argsort(-pops)
    return dict(job=job.name, it=int(h["it"]), n_iter=int(max(int(clf.p.n_iter), h["it"])), res=round(float(h["res"]), 1),
                changed=round(100 * float(h["changed"]), 1), elapsed=round(time.time() - started, 1),
                history=history_rows(clf.history), updated=time.time(),
                classes=[dict(cls=int(k) + 1, n=round(float(pops[k])), share=round(float(pops[k]) / n, 4),
                              images=[_thumb(imgs[k])]) for k in order if k < len(imgs)])
