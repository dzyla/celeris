# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Extract page's micrograph viewer (web/dash.js stageMicPanel, Extract mode): one micrograph's extracted
particles - where each box was cut, where its pick was (re-centred jobs), and the picks that were not extracted and
why - and one particle's image from the stack.

Per micrograph only: a request reads the catalog rows of that micrograph (movie, chunk, micrograph) and the shard of
the job's particle table that holds it, never the whole table (1M particles, 2.5k micrographs). Positions are the
table's x_a / y_a: Angstrom on the micrograph as written (MotionCtf's flip_y already applied), x along the columns,
y along the rows, pixel index = x_a / apix; a box of raw_box micrograph pixels spans [x - raw_box / 2, x + raw_box / 2)
(picking.extract). The page's preview is the micrograph block-binned by `preview_bin` (micview._bin: cropped to a
multiple of it), so a box sits at x_a / (apix * preview_bin) there.

While the Extract job runs, a micrograph counts once its chunks row is in the catalog (Project.add_particles appends
the rows first): until then it has no particles here.
"""
from __future__ import annotations

import collections
import math
import os
import threading

import numpy as np

from .project import STACK_LIST, Project, particle_uids, stack_list
from .tables import ShardedTable

PREVIEW_SIZE = 1024          # micview.raw_png bins the micrograph to at most this many pixels on its long side
_sel_cache: "collections.OrderedDict" = collections.OrderedDict()    # (root, Select job id, updated) -> sorted uids
_lock = threading.Lock()


def _table(path: str) -> "ShardedTable | None":
    """A job's table to read, None when it has none yet (ShardedTable() would make an empty one: never from a page)."""
    return ShardedTable(path) if os.path.exists(os.path.join(path, "index.json")) else None


def _f(v, k: int = 1):
    return None if v is None or not math.isfinite(float(v)) else round(float(v), k)


def _rows(project, job, stem: str):
    """(movie row, chunk row, micrograph row) of one micrograph of an Extract job, from one catalog connection."""
    with project._db() as c:
        mv = c.execute("SELECT id, fingerprint FROM movies WHERE stem=? ORDER BY id LIMIT 1", (stem,)).fetchone()
        if mv is None:
            raise KeyError(f"no micrograph {stem}")
        ch = c.execute("SELECT n, box, apix, stack_path FROM chunks WHERE job_id=? AND movie_id=?",
                       (job.id, int(mv[0]))).fetchone()
        mic = c.execute("SELECT apix, nx, ny FROM micrographs WHERE job_id=? AND movie_id=?",
                        (int(job.params.get("micrographs") or -1), int(mv[0]))).fetchone()
    return mv, ch, mic


def _particle_a(project, j) -> float | None:
    """The particle's diameter (A) the page draws its circles at: the Extract job's particle size, else its picks job's
    diameter; None when neither is known (the page then draws boxes)."""
    for v in (j.params.get("particle_a"),):
        try:
            if v and float(v) > 0:
                return round(float(v), 1)
        except (TypeError, ValueError):
            pass
    try:
        p = j.params.get("picks")
        if p not in (None, "", 0):
            d = project.job(p).params.get("diameter_a")
            if d and float(d) > 0:
                return round(float(d), 1)
    except (KeyError, ValueError, TypeError):
        pass
    return None


COVER_CIRCLES = 0.4     # boxes covering more than this share of the job's median micrograph: circles of the particle


def draw_auto(project: Project, j, raw: int, particle_a, box_a: float | None = None) -> dict:
    """How the page draws the particles of EVERY micrograph of the job when the user leaves it on auto: {"mode":
    "circles" (of the particle size) or "boxes" (as cut), "cover": the share of a micrograph its boxes cover, the
    median over the job's extracted micrographs}. Circles when the boxes would hide the micrograph (cover >
    COVER_CIRCLES) and the particle size is known. One answer per job - decided per micrograph, a crowded micrograph
    showed circles and the next one squares. raw: the job's box in micrograph pixels (src_box_of); box_a (imported
    particles, whose box is known in A): each micrograph's box from its OWN pixel size, so micrographs of several
    pixel sizes give one answer whichever of them is shown. One catalog query, no table read."""
    with project._db() as c:
        rows = c.execute("SELECT c.n, m.nx, m.ny, m.apix FROM chunks c JOIN micrographs m ON m.movie_id = c.movie_id "
                         "AND m.job_id = ? WHERE c.job_id = ? AND c.n > 0",
                         (int(j.params.get("micrographs") or -1), j.id)).fetchall()
    cover = []
    for n, nx, ny, apix in rows:
        side = int(round(float(box_a) / float(apix))) if box_a and apix else raw      # (the box as it is drawn)
        if nx and ny:
            cover.append(n * side * side / (nx * ny))
    med = float(np.median(cover)) if cover else None
    circles = med is not None and med > COVER_CIRCLES and bool(particle_a)
    return dict(mode="circles" if circles else "boxes", cover=None if med is None else round(med, 3))


def preview_bin(nx: int, ny: int, size: int = PREVIEW_SIZE) -> int:
    """micview._bin's factor: the preview's pixel = this many micrograph pixels."""
    return max(1, int(math.ceil(max(nx, ny) / size)))


def _selected(project, ref) -> np.ndarray:
    """A Select job's uids, sorted (read once per change of the job)."""
    j = project.job(ref)
    rows = project.jobs()
    upd = float(rows.set_index("id")["updated"].get(j.id, 0)) if len(rows) else 0.0
    key = (project.root, j.id, upd)
    with _lock:
        hit = _sel_cache.get(key)
    if hit is None:
        t = _table(os.path.join(j.path, "particles"))
        hit = np.sort(t.read(["uid"])["uid"].astype(np.int64)) if t is not None else np.zeros(0, np.int64)
        with _lock:
            _sel_cache[key] = hit
            while len(_sel_cache) > 4:
                _sel_cache.popitem(last=False)
    return hit


def _isin_sorted(u: np.ndarray, sorted_: np.ndarray) -> np.ndarray:
    if not len(sorted_):
        return np.zeros(len(u), bool)
    pos = np.clip(np.searchsorted(sorted_, u), 0, len(sorted_) - 1)
    return sorted_[pos] == u


def extracted(project: Project, job, stem: str, dropped: bool = False) -> dict:
    """One micrograph of an Extract job: {extracted (its chunk is in the catalog), n, xy (A, box centres), pick (A,
    the picks they were cut for: re-centred jobs only), dxy_a (A, shift from the pick), uid (strings: int64), score,
    defocus_a (per particle, when the table has it), raw_box (micrograph px), box (saved px), out_apix, apix (the
    micrograph's), shape [ny, nx], preview_bin, recentred, draw_auto / cover_job (draw_auto: the job's one automatic
    way of drawing, the same on every micrograph)}. dropped: also the picks of this micrograph that were not
    extracted, each with its reason - re-centred jobs: "duplicate" (within the de-duplication distance of a better
    particle) or "edge" (its aligned centre left the micrograph); other jobs: "not selected" (not in the job's
    Select) or "not extracted"."""
    j = project.job(job)
    if j.type != "Extract":
        raise ValueError(f"{j.name} is not an Extract job")
    mv, ch, mic = _rows(project, j, stem)
    mid = int(mv[0])
    from .pipeline import src_box_of
    try:
        raw = int(src_box_of(project, j))
    except (KeyError, ValueError, TypeError):
        raw = int(ch[1]) if ch else int(j.params.get("box") or 0)
    raw_job = raw                                     # (raw below: the box on THIS micrograph)
    out = dict(job=j.name, stem=stem, movie_id=mid, extracted=ch is not None, n=0, xy=[], raw_box=raw,
               box=int(ch[1]) if ch else j.params.get("box"), out_apix=float(ch[2]) if ch else j.params.get("out_apix"),
               recentred=bool(j.params.get("recenter")), particle_a=_particle_a(project, j))
    from .miclimits import left_out
    why = left_out(j).get(stem)
    if why is not None:                               # outside the micrograph panel's limits: not extracted
        out["left_out"] = why or "outside the limits"
    if mic is not None and mic[0]:
        apix, nx, ny = float(mic[0]), int(mic[1] or 0), int(mic[2] or 0)
        out.update(apix=apix, shape=[ny, nx], preview_bin=preview_bin(nx, ny) if nx and ny else None)
        if j.params.get("imported") and j.params.get("box_a_used"):     # an import's src_box is in particle pixels:
            out["raw_box"] = raw = int(round(float(j.params["box_a_used"]) / apix))   # the box on the micrograph
    else:                                             # imported particles on stand-in micrographs: no pixel grid
        apix = float(j.params.get("out_apix") or 0) * (int(j.params.get("box") or 1)) / max(raw, 1)
        out.update(apix=apix or None, shape=None, preview_bin=None)
    imp = float(j.params.get("box_a_used") or 0) if j.params.get("imported") else 0.0
    da = draw_auto(project, j, raw_job, out["particle_a"], imp or None)   # the job's, not this micrograph's: all alike
    out.update(draw_auto=da["mode"], cover_job=da["cover"])
    if ch is None:                                    # not extracted (yet): nothing of it is read
        if dropped:
            out["dropped"] = []
        return out
    tab = _table(os.path.join(j.path, "particles"))
    if tab is None:
        out["extracted"] = False
        if dropped:
            out["dropped"] = []
        return out
    have = tab.columns
    cols = [k for k in ("uid", "x_a", "y_a", "dx_a", "dy_a", "score", "defocus_u", "defocus_v") if k in have]
    z = tab.read(cols, movies=[mid])
    n = len(z["x_a"]) if "x_a" in z else 0
    out["n"] = n
    if n:
        xy = np.stack([z["x_a"], z["y_a"]], 1).astype(np.float64)
        out["xy"] = np.round(xy, 1).tolist()
        if "uid" in z:
            out["uid"] = [str(int(u)) for u in z["uid"]]
        if "dx_a" in z:
            d = np.stack([z["dx_a"], z["dy_a"]], 1).astype(np.float64)
            out["pick"] = np.round(xy - d, 1).tolist()
            out["dxy_a"] = np.round(np.hypot(d[:, 0], d[:, 1]), 1).tolist()
        if "score" in z:
            out["score"] = [_f(v, 4) for v in z["score"]]
        if "defocus_u" in z:
            out["defocus_a"] = [_f(v, 0) for v in 0.5 * (z["defocus_u"].astype(np.float64) + z["defocus_v"])]
    if dropped:
        out["dropped"] = _dropped(project, j, mid, str(mv[1]), z.get("uid", np.zeros(0, np.int64)), out.get("shape"),
                                  apix)
    from .jobview import _clean                       # NaN -> None: a column its older micrographs lack reads NaN there
    return _clean(out)                                # (tables.py _missing: dx_a of a re-centring), JSON has no NaN


def _dropped(project, j, mid: int, fingerprint: str, have_uid, shape, apix) -> list:
    """The picks of one micrograph that the job did not extract, each {xy (A: where its box would have been), reason}."""
    have = np.sort(np.asarray(have_uid, np.int64))
    p = j.params
    if p.get("recenter"):                            # the alignment's particles of this micrograph (cached per alignment)
        from .pipeline import _aligned_centres, pick_uids
        rj = project.job(p["recenter"])
        uid, centre, _pick, _s, _x, mv, ex0 = _aligned_centres(project, rj)
        on = np.flatnonzero(np.asarray(mv, np.int64) == mid)
        uid, centre = uid[on], centre[on]
        keep = np.ones(len(uid), bool)
        if int(project.job(ex0).params.get("picks") or -1) != int(p.get("picks") or -1):
            keep &= _isin_sorted(uid, pick_uids(project, p["picks"]))
        if p.get("select"):
            keep &= _isin_sorted(uid, _selected(project, p["select"]))
        gone = keep & ~_isin_sorted(uid, have)
        out = []
        for (x, y) in centre[gone]:
            inside = shape is None or (0 <= x < shape[1] * apix and 0 <= y < shape[0] * apix)
            out.append(dict(xy=[round(float(x), 1), round(float(y), 1)], reason="duplicate" if inside else "edge"))
        return out
    if not p.get("picks"):                            # imported particles: no picks
        return []
    pj = project.job(p["picks"])
    t = _table(os.path.join(pj.path, "picks"))
    if t is None:
        return []
    z = t.read(["x_a", "y_a", "keep"], movies=[mid])
    k = np.asarray(z["keep"], bool)
    xy = np.stack([z["x_a"], z["y_a"]], 1)[k]
    if not len(xy):
        return []
    gone = ~_isin_sorted(particle_uids(fingerprint, xy), have)
    why = "not selected" if p.get("select") else "not extracted"
    return [dict(xy=[round(float(a), 1), round(float(b), 1)], reason=why) for a, b in xy[gone]]


def particle_png(project: Project, job, stem: str, uid: str, lowpass_a: float = 0.0, size: int = 192) -> bytes:
    """One extracted particle as the stack holds it (sign applied), low-passed to lowpass_a when given, as a PNG."""
    from PIL import Image
    j = project.job(job)
    mv, ch, _ = _rows(project, j, stem)
    if ch is None:
        raise KeyError(f"{stem} has no particles in {j.name} yet")
    tab = _table(os.path.join(j.path, "particles"))
    if tab is None:
        raise KeyError(f"{j.name} has no particles yet")
    cols = [k for k in ("uid", "slice", "stack_id") if k in tab.columns]
    z = tab.read(cols, movies=[int(mv[0])])
    hit = np.flatnonzero(np.asarray(z["uid"], np.int64) == int(uid))
    if not len(hit):
        raise KeyError(f"no particle {uid} on {stem}")
    i = int(hit[0])
    stack, sign = str(ch[3]), 1.0
    if stack.endswith(STACK_LIST):                    # imported: a file per stack_id, a sign per file
        info = stack_list(project.abs(stack))
        sid = int(z["stack_id"][i]) if "stack_id" in z else 0
        stack = info["stacks"][sid]
        sign = float(info["signs"][sid]) if info.get("signs") else float(info.get("sign", 1.0))
    from .particlestore import read_images
    a = read_images(project.abs(stack), int(z["slice"][i])) * np.float32(sign)
    if lowpass_a > 0 and ch[2]:
        from scipy import ndimage
        a = ndimage.gaussian_filter(a, 0.1874 * lowpass_a / float(ch[2]))
    lo, hi = np.percentile(a, [1, 99])
    im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8))
    if im.width != size:
        im = im.resize((size, size), Image.LANCZOS if im.width > size else Image.BICUBIC)
    import io
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()
