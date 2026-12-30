# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt series, tomograms and 3D picks of the tomography jobs for the dashboard (web/tomoview.js, endpoints in
tomoview_api.py). Read-only for the jobs' own files; what it makes is cached in the data folders:

    data/NNN/TiltPreview/<key>.png       a tilt image binned to <= 1024 px, 8 bits (median +- 4 sd), unfiltered: the
                     <key>.ps.png        page low-passes and stretches it itself; its power spectrum beside the fitted
                     <key>.json          CTF^2, and the 1D fit (rotational averages), as micview does for micrographs
                                         (NNN: the job whose data folder holds the tilt image, else the oldest job of
                                         the lineage with the tilt series; key: hash of the image's path)
    data/NNN/TomoView/<name>.u8.npy      a tomogram as 8 bits (z, y, x), binned so that x and y are <= VIEW_XY voxels:
                     <name>.u8.json      slices of any orientation are read from it (memory-mapped), never the whole
                                         float tomogram (that one is streamed once, slab by slab, to make it)
                     <name>.<id>.coarse.npy  the view volume binned (x, y <= COARSE_XY), named by the view volume's
                                         identity (view_id): the page's first pictures while it fetches the view
                                         volume in bricks and cuts planes itself (web/tomovol.js)
                     <name>.3d<n>.bin    the volume.js payload (inverted: dense = bright, smoothed, <= n voxels)

The dashboard's preview worker (warm) makes them ahead (newest tomography jobs first); a page asking first makes them.
Coordinates: picks are Å from the tomogram centre in the alignment frame (tomo_io); voxel (iz, iy, ix) of a tomogram
is at ((ix - nx//2), (iy - ny//2), (iz - nz//2)) apix + (0, 0, z_offset_a) (tomo_reconstruct.backproject).
"""
from __future__ import annotations

import functools
import glob
import hashlib
import io
import json
import math
import os
import re
import struct
import threading
import time

import numpy as np

from . import pathmap
from .jobrules import TOMO_PARTICLE_JOBS
from .project import Project
from .pickjobs import PICK_JOB_TYPES

VIEW_XY = 1024                  # the 8-bit view volume: x and y at most this (binned by whole voxels)
VIEW_VOXELS = 400e6             # ... and at most this many voxels
PREVIEW_PX = 1024               # tilt-image previews: the long side
PICK_TABLES = {**{t: "picks" for t in PICK_JOB_TYPES}, "TomoRefine3D": "picks", "TomoReconstructParticle": "picks", "TomoClass3D": "picks",
               "TomoExtract": "particles"}
TILT_TYPES = ("TomoImport", "TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoCtfRefine", "TomoPolish")
LIVE_TYPES = ("TomoMotionCtf", "TomoAlign", "TomoReconstruct")
SERIES_LIVE = ("TomoPick", "TomoExtract")   # live per finished series (tomo_live.LiveSeries: picks / particles so far)
PER_TILT = ("TomoMotionCtf",)          # live types that make the tilt images one by one (`done` counts them); the others
                                       # work on the input's images a whole series at a time     # pages shown while they run (tomo_live)
TOMO_TYPES = TILT_TYPES + PICK_JOB_TYPES + TOMO_PARTICLE_JOBS
# per-tilt columns the page knows by name: label, unit (any other numeric column is offered under its own name)
COLUMNS = dict(tilt_deg=("Tilt angle", "°"), pre_exposure=("Pre-exposure", "e/Å²"), dose=("Dose", "e/Å²"),
               defocus=("Defocus", "Å"), astigmatism=("Astigmatism", "Å"), defocus_angle=("Astigmatism angle", "°"),
               ctf_fit_res_a=("CTF fit resolution", "Å"), ctf_score=("CTF fit score", ""), drift_a=("Drift", "Å"),
               ctf_scale=("CTF scale", ""), x_shift_a=("Shift x", "Å"), y_shift_a=("Shift y", "Å"),
               z_rot=("Tilt axis", "°"), y_tilt=("Refined tilt", "°"), tilt_offset=("Tilt angle offset", "°"),
               resid_a=("Landmark residual", "Å"), last_move_a=("Last shift update (no landmarks)", "Å"), jump_a=("Jump out of line with the neighbouring tilts", "Å"),
               step_a=("Step from the neighbouring tilt", "Å"),
               ctf_refine_delta_a=("Defocus change", "Å"),
               ctf_refine_gain=("CTF fit gain", ""), ctf_refine_astig_a=("Astigmatism change", "Å"),
               ctf_bfactor=("B-factor", "Å²"), polish_dx_a=("Shift change x", "Å"), polish_dy_a=("Shift change y", "Å"),
               polish_shift_a=("Shift change", "Å"), slope_perp=("Defocus slope across the axis", ""),
               frames=("Frames", ""), defocus_nominal_um=("Nominal defocus", "µm"))
_SKIP = {"tilt_uid", "ts", "order", "z_value", "enabled", "has_movie", "axis_deg", "x_tilt", "defocus_u", "defocus_v"}
_lock = threading.RLock()


# ------------------------------------------------------------------------------------------------ helpers
def _clean(d):
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_clean(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return float(d) if math.isfinite(d) else None
    if isinstance(d, np.integer):
        return int(d)
    if isinstance(d, np.bool_):
        return bool(d)
    if isinstance(d, np.ndarray):
        return _clean(d.tolist())
    return d


def _mtime(p: str) -> float:
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0.0


def _write(p: str, data: bytes):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(data)
    pathmap.replace(tmp, p)


def _live_file(j) -> str | None:
    """A job's live tilt series (tomo_live: written while it runs) when it has no tilt_series.json yet."""
    from .tomo_live import live_path
    if os.path.exists(os.path.join(j.path, "tilt_series.json")):
        return None
    p = live_path(j)
    return p if os.path.exists(p) else None


_series_lives: dict = {}        # series live file -> (identity, (head, columns)): the last one read whole


def series_live(j):
    """A running TomoPick / TomoExtract job's results so far (tomo_live.LiveSeries): (head, columns) - columns of the
    finished series' rows with `ser` the series' index into head["names"] - or None once its tables are written (or
    before its first file), and for a job not running: a failed / stopped one's file (a stop's SIGKILL or a crash
    removes nothing) holds a run that ended, not one in progress. A file that cannot be read now gives the last one
    read."""
    from .tomo_live import read_series, series_live_path
    if j.type not in SERIES_LIVE or j.status != "running" or os.path.isdir(os.path.join(j.path, PICK_TABLES[j.type])):
        return None
    p = series_live_path(j)
    try:
        st = os.stat(p)
    except OSError:
        return None
    mt = (st.st_ino, st.st_mtime_ns, st.st_size)
    with _lock:
        got = _series_lives.get(p)
    if got and got[0] == mt:
        return got[1]
    try:
        v = read_series(p)
    except (OSError, ValueError):
        return got[1] if got else None
    with _lock:
        if len(_series_lives) > 16:
            _series_lives.clear()
        _series_lives[p] = (mt, v)
    return v


def _live_rows(project: Project, j, s) -> tuple[dict, dict] | None:
    """A running TomoPick / TomoExtract's live head and its columns re-indexed to the tilt series set s the page shows
    (`movie` = the index in s, as the finished job's table), or None."""
    v = series_live(j)
    if v is None:
        return None
    head, c = v
    idx = {ser["name"]: i for i, ser in enumerate(s.series)}
    m = np.array([idx.get(n, -1) for n in head["names"]], np.int64)
    mv = m[np.asarray(c.get("ser", np.zeros(0)), np.int64)] if len(m) else np.zeros(0, np.int64)
    cols = {k: np.asarray(x) for k, x in c.items() if k != "ser"}
    cols["movie"] = mv
    return head, cols


def _live_pick_progress(head: dict) -> dict:
    """What the live card shows: per series (in the job's order) state and its summary row; the order they finished
    in; counts and the time left from the rate so far (several GPUs: wall clock)."""
    st = head["state"]
    done = sum(x == "done" for x in st)
    left = sum(x in ("pending", "running") for x in st)
    el = max(0.0, (time.time() if left else float(head.get("t", 0))) - float(head.get("t0", 0)))
    rows = head.get("rows", {})
    out = dict(kind=head.get("kind"), names=head["names"], state=st, rows=[rows.get(n) for n in head["names"]],
               order=head.get("order", []), done=done, left=left, total=len(st) - sum(x == "skipped" for x in st),
               picks=int(sum((r or {}).get("picks", (r or {}).get("particles", 0)) for r in rows.values())),
               candidates=int(sum((r or {}).get("candidates", 0) for r in rows.values())),
               elapsed_s=round(el, 1), t=head.get("t"))
    out["left_s"] = round(el / done * left, 1) if done and left else (0.0 if not left else None)
    return out


def _tilts_job(project: Project, job):
    """The job whose tilt series a job shows: itself when it has one (every tomography job writes its copy; a running
    one its live file); a running TomoMotionCtf / TomoAlign / TomoReconstruct before its first: none (not its input's)."""
    j = project.job(job)
    if os.path.exists(os.path.join(j.path, "tilt_series.json")) or _live_file(j):
        return j
    if j.type in LIVE_TYPES and j.status in ("running", "queued"):
        return None
    if j.type == "TomoHandPick" and j.params.get("tomograms"):    # (waiting: the tomograms it is picked on)
        return _tilts_job(project, int(j.params["tomograms"]))
    return next((project.job(n) for n in project.lineage(j)
                 if os.path.exists(os.path.join(project.job(n).path, "tilt_series.json"))), None)


@functools.lru_cache(maxsize=32)
def _ts_cached(root: str, job_id: int, mt: float):
    from .tomo_io import TiltSeriesSet
    return TiltSeriesSet.load(Project(root), job_id)


_live_sets: dict = {}           # live file -> (mtime, its TiltSeriesSet): the last one read whole


def _live_set(p: str):
    """A live file's TiltSeriesSet (attribute `live`: state / done / rev per series), read again when it changed; a
    file that cannot be read now (cut short on a network mount) gives the last one read."""
    from .tomo_io import TiltSeriesSet
    from .tomo_live import read
    try:
        st = os.stat(p)
        mt = (st.st_ino, st.st_mtime_ns, st.st_size)       # (replaced whole each time: a new inode)
    except OSError:
        mt = None
    with _lock:
        got = _live_sets.get(p)
    if got and got[0] == mt:
        return got[1]
    try:
        series, tilts, live = read(p)
    except (OSError, ValueError):
        if got:
            return got[1]
        raise ValueError("the job's tilt series are not readable yet")
    tilts = dict(tilts)
    tilts["ts"] = np.asarray(tilts["ts"], np.int32)
    s = TiltSeriesSet(series, tilts)
    s.live = live
    with _lock:
        if len(_live_sets) > 16:
            _live_sets.clear()
        _live_sets[p] = (mt, s)
    return s


def tilt_set(project: Project, job):
    j = _tilts_job(project, job)
    if j is None:
        raise ValueError(f"{project.job(job).name} has no tilt series" + (" yet" if project.job(job).type in LIVE_TYPES
                                                                            else ""))
    lp = _live_file(j)
    if lp:
        return j, _live_set(lp)
    return j, _ts_cached(project.root, j.id, _mtime(os.path.join(j.path, "tilt_series.json")))


def live_of(s) -> dict | None:
    """A tilt series set's live state (a running job's: state, done, rev per series) or None (a finished job's)."""
    return getattr(s, "live", None)


def _series_state(s, ts: int) -> tuple[str, int]:
    """(state, tilts done) of a series: ("done", all) for a finished job's."""
    lv = live_of(s)
    if not lv:
        return "done", len(s.rows(ts))
    return lv["state"][ts], int(lv["done"][ts])


def live_state(project: Project, job) -> dict:
    """What a running job's page polls (cheap: a stat, the live file parsed again only when it changed): rev (0 before
    the first write), per series state and tilts done, the catalog's status."""
    j = project.job(job)
    out = dict(job=j.name, status=j.status, rev=0, state=[], done=[], names=[])
    sl = series_live(j)
    if sl is not None:                                 # (TomoPick / TomoExtract: the series' results so far)
        head = sl[0]
        out.update(rev=int(head.get("rev", 0)), t=head.get("t"), state=head["state"], names=head["names"])
        return _clean(out)
    lp = _live_file(j)
    if lp:
        try:
            s = _live_set(lp)
        except ValueError:
            return out
        lv = s.live
        out.update(rev=int(lv.get("rev", 0)), t=lv.get("t"), state=lv["state"], done=lv["done"],
                   names=[x["name"] for x in s.series], tilts=[int(len(s.rows(i))) for i in range(len(s.series))])
    elif os.path.exists(os.path.join(j.path, "tilt_series.json")):
        out["rev"] = -1                                # (written: the job's own tilt series)
    return _clean(out)


def _base_job(project: Project, job):
    """The tilt series a TomoCtfRefine / TomoPolish job corrected (its tilts input, else its extraction's)."""
    j = project.job(job)
    if j.type not in ("TomoCtfRefine", "TomoPolish"):
        return None
    for k in ("tilts", "extract"):
        ref = j.params.get(k)
        if ref not in (None, "", 0):
            try:
                b = _tilts_job(project, int(ref))
                if b is not None and b.id != j.id:
                    return b
            except (KeyError, ValueError):
                continue
    return None


def _columns(ts_set, rows) -> dict:
    """Per-tilt numbers of some rows (derived ones added: defocus, astigmatism, tilt offset, polish shift)."""
    t = ts_set.tilts
    out = {}
    for k, v in t.items():
        v = np.asarray(v)
        if k in _SKIP or v.dtype.kind not in "fiub" or re.match(r"^warp_([xy]\d+|n|m)$|^polish_grid$", k):
            continue
        x = v[rows].astype(np.float64)
        if np.all(~np.isfinite(x)):
            continue
        out[k] = x
    if "defocus_u" in t:
        du, dv = np.asarray(t["defocus_u"], np.float64)[rows], np.asarray(t["defocus_v"], np.float64)[rows]
        if np.isfinite(du).any():
            out["defocus"], out["astigmatism"] = 0.5 * (du + dv), np.abs(du - dv)
    if "y_tilt" in out and np.isfinite(out["y_tilt"]).any():
        out["tilt_offset"] = out["y_tilt"] - np.asarray(t["tilt_deg"], np.float64)[rows]
    if "polish_dx_a" in out and "polish_dy_a" in out:
        out["polish_shift_a"] = np.hypot(out["polish_dx_a"], out["polish_dy_a"])
    return out


def _series_columns(ts_set, ts: int) -> dict:
    """_columns of a series, with the residual column named for what it holds: a series aligned without landmarks by
    a job that still wrote its last pass's shift updates there (projection matching) shows them as last_move_a."""
    out = _columns(ts_set, ts_set.rows(ts))
    al = ts_set.series[ts].get("alignment") or {}
    if "resid_a" in out and "landmarks" in al and not al["landmarks"]:
        out["last_move_a"] = out.pop("resid_a")
    return out


# ------------------------------------------------------------------------------------------------ overview
def tomograms(project: Project, job) -> dict:
    """{series name: tomogram info} a job can be shown over: its own tilt series' tomograms, else those of the
    nearest job of its lineage that has them, else the newest finished TomoReconstruct of the project with that
    series name (info: path, half1, half2, apix, shape (z, y, x), z_offset_a, job: where it came from)."""
    out = {}
    j = project.job(job)
    names = []
    for n in project.lineage(j):
        jj = project.job(n)
        if not os.path.exists(os.path.join(jj.path, "tilt_series.json")) and not _live_file(jj):
            continue
        _, s = tilt_set(project, jj)
        for ser in s.series:
            if ser["name"] not in names:
                names.append(ser["name"])
            t = ser.get("tomogram")
            if t and t.get("path") and ser["name"] not in out and os.path.exists(project.abs(t["path"])):
                out[ser["name"]] = dict(t, job=jj.name, own=jj.id == j.id)
    missing = [n for n in names if n not in out]
    if missing and j.type == "TomoReconstruct" and _live_file(j):    # (its own come as it makes them)
        missing = []
    if missing:
        jobs = project.jobs()
        rec = jobs[(jobs["type"] == "TomoReconstruct") & (jobs["status"] == "finished")].sort_values("id", ascending=False)
        for r in rec.itertuples():
            try:
                _, s = tilt_set(project, int(r.id))
            except (ValueError, KeyError, OSError):
                continue
            for ser in s.series:
                t = ser.get("tomogram")
                if ser["name"] in missing and t and t.get("path") and os.path.exists(project.abs(t["path"])):
                    out[ser["name"]] = dict(t, job=r.name, own=False, other=True)
                    missing.remove(ser["name"])
            if not missing:
                break
    _denoised(project, j, out)
    return out


def _denoised(project: Project, j, out: dict):
    """Each tomogram's denoised copy (key denoised, denoise_job): the page's own Denoise job, else the newest Denoise
    job of the TomoReconstruct job that made it (denoise.latest_for) - for looking at only (denoise.py); and its
    wedge-filled copy (dewedged, dewedge_job) the same way from TomoDewedge jobs (dewedge.py)."""
    from .denoise import latest_for
    from .dewedge import latest_for as latest_dewedge
    made, filled = {}, {}
    from .pickjobs import PICK_JOB_TYPES
    from .tomo_pick import COPY_JOBS
    chosen = None                                    # a TomoPick / TomoHandPick made on (or set to) a job's copies,
    if j.type in PICK_JOB_TYPES and j.params.get("tomogram_job"):      # of the kind it picks in now
        try:
            chosen = project.job(int(j.params["tomogram_job"]))
        except (KeyError, ValueError):
            chosen = None
        if chosen is not None and COPY_JOBS.get(chosen.type) != j.params.get("tomogram"):
            chosen = None
    # a copy on another grid is said only on a page of a job that chose such copies (a picking job made on a copy job
    # or set to pick in copies; the Denoise / TomoDewedge job itself), of that kind - not on a TomoReconstruct's page
    noted = {COPY_JOBS.get(j.type)} | ({j.params.get("tomogram")} if j.type in PICK_JOB_TYPES else set())
    for name, t in out.items():
        try:
            src = project.job(t["job"])
        except (KeyError, ValueError):
            continue
        if src.type != "TomoReconstruct":
            continue
        mine = lambda t_: chosen if chosen is not None and chosen.type == t_ and \
            int(chosen.params.get("tomograms") or 0) == src.id else None
        if src.id not in made:
            own = j.type == "Denoise" and int(j.params.get("tomograms") or 0) == src.id
            made[src.id] = j if own else mine("Denoise") or latest_for(project, src, "tomograms")
        dj = made[src.id]
        p = os.path.join(dj.data_path, "Tomograms", name + ".mrc") if dj is not None else ""
        if p and os.path.exists(p):                  # (a coarser Denoise: not on this page, said so)
            if _same_grid(project.abs(t["path"]), p):
                t["denoised"], t["denoise_job"] = p, dj.name
            elif "denoised" in noted:
                t.setdefault("copy_notes", []).append(other_grid_note(project.abs(t["path"]), p, dj, "denoised"))
        if src.id not in filled:
            own = j.type == "TomoDewedge" and int(j.params.get("tomograms") or 0) == src.id
            filled[src.id] = j if own else mine("TomoDewedge") or latest_dewedge(project, src)
        wj = filled[src.id]
        p = os.path.join(wj.data_path, "Tomograms", name + ".mrc") if wj is not None else ""
        if p and os.path.exists(p):
            if _same_grid(project.abs(t["path"]), p):
                t["dewedged"], t["dewedge_job"] = p, wj.name
            elif "wedge_filled" in noted:
                t.setdefault("copy_notes", []).append(other_grid_note(project.abs(t["path"]), p, wj, "wedge-filled"))


def other_grid_note(raw: str, copy: str, job, what: str) -> str:
    """Why a copy is not shown: the page draws the picks on the tomogram's grid and shows only copies on it (a box of
    another size: the voxel too when it differs as well)."""
    import mrcfile

    def head(path):
        try:
            with mrcfile.open(path, header_only=True, permissive=True) as m:
                return float(m.voxel_size.x), (int(m.header.nx), int(m.header.ny), int(m.header.nz))
        except (OSError, ValueError):
            return 0.0, (0, 0, 0)
    (a, ba), (b, bb) = head(copy), head(raw)
    box = lambda n: " x ".join(str(x) for x in n) + " voxels"
    if abs(a - b) > 1e-3 * max(a, b, 1e-9):
        where = f"is at {a:.3g} Å/voxel, {box(ba)}, the tomogram at {b:.3g} Å/voxel, {box(bb)}"
    else:
        where = f"is {box(ba)}, the tomogram {box(bb)}"
    return (f"the {what} copy ({job.name}) {where}: showing the reconstructed tomogram (this page shows copies on the "
            "tomogram's own grid only)")


def _same_grid(a: str, b: str) -> bool:
    import mrcfile
    try:
        with mrcfile.open(a, header_only=True, permissive=True) as fa, \
                mrcfile.open(b, header_only=True, permissive=True) as fb:
            return (int(fa.header.nx), int(fa.header.ny), int(fa.header.nz)) == \
                (int(fb.header.nx), int(fb.header.ny), int(fb.header.nz))
    except (OSError, ValueError):
        return False


def overview(project: Project, job) -> dict:
    """What the page can show of a job: its tilt series (numbers per series), the tomograms, the picks (count per
    series), the alignment's landmarks."""
    j = project.job(job)
    if _tilts_job(project, j) is None:                 # a running job before its first live file
        return _clean(dict(job=j.name, type=j.type, tilts_job=None, series=[], columns={}, base=None, picks=False,
                           pick_kind=None, landmarks_job=None, diameter_a=None, membranes=False, exclude_ok=False,
                           removal=None, live=dict(rev=0, state=[], done=[])))
    tj, s = tilt_set(project, j)
    lv = live_of(s)
    tomos = tomograms(project, j)
    counts = {}
    pt = pick_table(project, j)
    lr = _live_rows(project, j, s) if pt is None else None
    if lr is not None:
        mv = lr[1]["movie"]
        keep = np.asarray(lr[1].get("keep", np.ones(len(mv), bool)), bool)
        for i in np.unique(mv[mv >= 0]):
            counts[int(i)] = [int(((mv == i) & keep).sum()), int((mv == i).sum())]
    if pt is not None:
        try:
            z = project.table(pt[0], pt[1]).read()
            mv = np.asarray(z["movie"], np.int64)
            keep = np.asarray(z.get("keep", np.ones(len(mv), bool)), bool)
            for i in np.unique(mv):
                counts[int(i)] = [int(((mv == i) & keep).sum()), int((mv == i).sum())]
        except (OSError, KeyError, ValueError):
            pass
    lm = landmark_job(project, j)
    base = _base_job(project, j)
    series = []
    for i, ser in enumerate(s.series):
        r = s.rows(i)
        tilt = np.asarray(s.tilts["tilt_deg"], np.float64)[r]
        en = np.asarray(s.tilts["enabled"], bool)[r]
        mics = ser.get("files", {}).get("micrograph") or []
        state, done = _series_state(s, i)
        if lr is not None:
            k = lr[0]["names"].index(ser["name"]) if ser["name"] in lr[0]["names"] else -1
            state, done = (lr[0]["state"][k] if k >= 0 else "skipped"), 0
        series.append(dict(ts=i, name=ser["name"], tilts=len(r), enabled=int(en.sum()), state=state, done=done,
                           tilt_range=[float(np.nanmin(tilt)), float(np.nanmax(tilt))] if len(r) else None,
                           apix=ser.get("mic_apix") or ser.get("apix"), ctf=bool(ser.get("ctf")),
                           aligned=bool(ser.get("aligned")), alignment=ser.get("alignment"),
                           micrographs=bool(mics and any(mics)), hand=ser.get("hand"),
                           tomogram=tomos.get(ser["name"]), picks=counts.get(i),
                           landmarks=bool(lm and os.path.exists(lm.find(f"landmarks_{ser['name']}.npz") or "")),
                           gold=_gold_of(ser)))
    cols = set()
    for i in range(len(s.series)):
        cols |= set(_series_columns(s, i))
    labels = {k: list(COLUMNS.get(k, (k.replace("_", " "), "a" if k.endswith("_a") else ""))) for k in sorted(cols)}
    target = None if lv else removal_target(project, j, s)      # (no new job from a running one's tilts)
    out = dict(job=j.name, type=j.type, tilts_job=tj.name, series=series, columns=labels,
               base=base.name if base else None, picks=pt is not None or lr is not None,
               pick_kind=_pick_kind(project, j) or (("particles" if j.type == "TomoExtract" else "picks")
                                                   if lr is not None else None),
               landmarks_job=lm.name if lm else None, diameter_a=_diameter(project, j),
               membranes=j.type == "MembraneSegment",          # (membranes.py: the page's Membranes panel)
               exclude_ok=target is not None, removal=target,
               live=dict(rev=lv.get("rev", 0), state=lv["state"], done=lv["done"]) if lv else None)
    if lr is not None:                                 # a running TomoPick / TomoExtract: its series so far
        out["live"] = dict(rev=lr[0].get("rev", 0), state=[x["state"] for x in series], done=[0] * len(series))
        out["live_series"] = _live_pick_progress(lr[0])
    return _clean(out)


# ------------------------------------------------------------------------------------------------ tilts left out
def _exclude_list(v) -> list[str]:
    """A TomoImport / TomoAlign `exclude` setting as a list of strings (a tuple, a list or "a, b")."""
    if v in (None, ""):
        return []
    if isinstance(v, str):
        v = v.split(",")
    return [str(x).strip() for x in v if str(x).strip()]


def _exclude_keys(exclude, s) -> list[str]:
    """An exclude setting as explicit "series:ZValue" keys: a bare ZValue becomes one key per series of s that has
    such a tilt (tomo_io._apply_exclude applies it to every series); keys of other series are kept as they are."""
    z = np.asarray(s.tilts["z_value"])
    out = []
    for e in _exclude_list(exclude):
        name, _, zv = e.rpartition(":")
        try:
            zi = int(zv)
        except ValueError:
            continue
        if name:
            out.append(f"{name}:{zi}")
            continue
        for i, ser in enumerate(s.series):
            if (z[s.rows(i)] == zi).any():
                out.append(f"{ser['name']}:{zi}")
    return list(dict.fromkeys(out))


def removal_target(project: Project, job, s=None) -> dict | None:
    """The job that leaves tilts out for a job's page, as the New job form takes it: type, params (its settings and
    input, `exclude` left out), exclude (the tilts it leaves out now, as series:ZValue keys), job (the job it is made
    again from, if any), verb. A new alignment (TomoAlign) of the alignment's own input when the job's lineage has
    one, of the job's tilt images when they are not aligned yet; an import again (TomoImport) for tilt series
    imported aligned (a RELION AlignTiltSeries star) or as movies only. Every later job - tomograms, picks, particles
    - made from that job then goes without them (every stage reads only the enabled tilts)."""
    j = project.job(job)
    if s is None:
        _, s = tilt_set(project, j)
    al = project.ancestor(j, "TomoAlign")
    base, typ, params = None, None, None
    if al is not None and al.params.get("tilts") not in (None, "", 0):
        typ, base, params = "TomoAlign", al, dict(al.params)
    else:
        aligned = all(ser.get("aligned") for ser in s.series)
        images = all(any(ser.get("files", {}).get("micrograph") or []) for ser in s.series)
        src = project.ancestor(j, ("TomoMotionCtf", "TomoImport"))
        if src is not None and images and not aligned:
            typ, params = "TomoAlign", dict(tilts=src.id)
        else:
            imp = project.ancestor(j, "TomoImport")
            if imp is None:
                return None
            typ, base, params = "TomoImport", imp, dict(imp.params)
    import dataclasses
    from .jobspec import version_of
    from .tomojobs import tomo_registry
    spec = tomo_registry()[typ]
    if base is not None:          # the job made again as it ran: an older job's settings migrated to this version
        v = int(params.get("settings_version", 1))      # (a version-2 import keeps its 3 x 3 Warp grid, a version-1
        if v < version_of(spec.settings) and hasattr(spec.settings, "migrate"):    # its own pre-exposures)
            params = spec.settings.migrate(params, v)
    known = {f.name for f in dataclasses.fields(spec.settings)} | {i.name for i in spec.inputs}
    params = {k: v for k, v in params.items() if k in known and k not in ("exclude", "exclude_series")}   # (no run
    series_ok = typ == "TomoAlign"                                                                   # bookkeeping)
    return dict(type=typ, params=params, exclude=_exclude_keys(base.params.get("exclude") if base else (), s),
                series_ok=series_ok,   # whole series left out too (exclude_series: an alignment's setting)
                exclude_series=_exclude_list(base.params.get("exclude_series")) if series_ok and base else [],
                job=base.name if base else None,
                verb="Align again without them…" if typ == "TomoAlign" else "Import again without them…")


def left_out(project: Project, job, s, ts: int) -> list:
    """Why each tilt of a series is not used (None where it is): removed by hand in a job of the lineage (its
    `exclude`), beyond an alignment's max_tilt_deg, left out by an alignment's reject_tilts (with its reason), or
    without an image (TomoMotionCtf left it out)."""
    r = s.rows(ts)
    name = s.series[ts]["name"]
    en = np.asarray(s.tilts["enabled"], bool)[r]
    if en.all():
        return [None] * len(r)
    z = np.asarray(s.tilts["z_value"])[r]
    tilt = np.asarray(s.tilts["tilt_deg"], np.float64)[r]
    mics = s.series[ts].get("files", {}).get("micrograph") or [""] * len(r)
    lin = [project.job(n) for n in project.lineage(job)]
    lin = [x for x in lin if x.type in ("TomoImport", "TomoAlign")]
    keys = {x.name: set(_exclude_keys(x.params.get("exclude"), s)) for x in lin}
    rej = {}                                            # reject_tilts: {job: {ZValue: why}} from its summary
    for x in lin:
        if x.type == "TomoAlign":
            try:
                rej[x.name] = {int(t["z_value"]): t["why"] for t in
                               ((project.summary_of(x) or {}).get("rejected") or {}).get(name, ())}
            except (OSError, ValueError, KeyError, TypeError):
                rej[x.name] = {}
    out = []
    for k in range(len(r)):
        if en[k]:
            out.append(None)
            continue
        key, why = f"{name}:{int(z[k])}", None
        for x in lin:                                   # (nearest first: the job whose choice holds now)
            if key in keys[x.name]:
                why = f"removed in {x.name}"
            elif x.type == "TomoAlign" and float(x.params.get("max_tilt_deg") or 0) > 0 and \
                    abs(tilt[k]) > float(x.params["max_tilt_deg"]):
                why = f"beyond ±{float(x.params['max_tilt_deg']):g}° in {x.name}"
            elif int(z[k]) in rej.get(x.name, {}):
                why = f"does not follow the series ({x.name}): {rej[x.name][int(z[k])]}"
            if why:
                break
        out.append(why or ("no image (no movie or micrograph)" if not mics[k] else "left out upstream"))
    return out


# ------------------------------------------------------------------------------------------------ broken tilts
CHECK_STRIDE_PX = 512           # tilt statistics: every k-th pixel of every k-th row, the long side ~ this
CHECK_THUMB = 64                # the low-resolution thumbnail compared with the neighbouring tilts
CHECK_BLOCKS = 16               # the flatness grid (blocks per side)
FLAT_REL = 0.2                  # a block is flat below this share of the series' typical block sd
FLAT_FRAC = 0.2                 # a tilt with at least this share of flat blocks is suggested
NEIGHBOUR_REL = 0.5             # ... with its best neighbour correlation below this share of the series' median
INTENSITY_FACTOR = 1.7          # ... with its mean (per dose) this many times off the series' trend with 1 / cos


def _tilt_stats(project: Project, job, path: str) -> dict:
    """Statistics of a tilt image for the broken-tilt checks (cached beside its preview): mean and sd, the block sd
    on a CHECK_BLOCKS grid, a CHECK_THUMB thumbnail (block means, zero mean, unit sd). Reads every k-th row only."""
    def make():
        import mrcfile
        with mrcfile.mmap(path, mode="r", permissive=True) as m:
            d = m.data
            if d.ndim == 3:
                d = d[0]
            st = max(1, int(max(d.shape) // CHECK_STRIDE_PX))
            a = np.asarray(d[::st, ::st], np.float32)
        a = np.where(np.isfinite(a), a, 0.0)

        def blocks(n):
            n = max(1, min(n, *a.shape))
            by, bx = a.shape[0] // n, a.shape[1] // n
            return a[:n * by, :n * bx].reshape(n, by, n, bx)
        b = blocks(CHECK_BLOCKS)
        th = blocks(CHECK_THUMB).mean((1, 3))
        th = (th - th.mean()) / max(float(th.std()), 1e-12)
        return dict(mean=float(a.mean()), sd=float(a.std()), block_sd=np.round(b.std((1, 3)), 6).tolist(),
                    thumb=np.round(th, 3).tolist(), stride=st)
    cache = os.path.join(_cache_dir(project, job, path, "TiltPreview"), _key(path) + ".stats.json")
    return _cached(cache, path, make, binary=False)


def _neighbour_cc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation peak of two thumbnails over shifts up to a quarter of their size (edges
    tapered): neighbouring tilts look alike once shifted, a broken tilt looks like neither neighbour."""
    if a.shape != b.shape:
        return float("nan")
    n0, n1 = a.shape
    w = np.outer(np.hanning(n0), np.hanning(n1))
    a, b = (a - a.mean()) * w, (b - b.mean()) * w
    den = math.sqrt(float((a * a).sum())) * math.sqrt(float((b * b).sum())) or 1e-12
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), a.shape) / den
    c = np.fft.fftshift(c)
    cy, cx = n0 // 2, n1 // 2
    return float(c[cy - n0 // 4:cy + n0 // 4 + 1, cx - n1 // 4:cx + n1 // 4 + 1].max())


def tilt_checks(project: Project, job, ts: int) -> dict:
    """Tilts of a series that look broken, as suggestions to leave them out (the user decides): a large flat (blank)
    area, a mean intensity per dose far off the series' trend with 1 / cos(tilt), an image unlike both neighbouring
    tilts (thumbnail correlation), a CTF fit that failed at a low tilt, a jump in the alignment's shifts or a high
    landmark residual. suggest: per tilt (acquisition order) None or the reasons; metrics: the numbers behind them."""
    j = project.job(job)
    tj, s = tilt_set(project, j)
    if not 0 <= ts < len(s.series):
        raise ValueError(f"no tilt series {ts}")
    r = s.rows(ts)
    ser = s.series[ts]
    n = len(r)
    if _series_state(s, ts)[0] != "done":             # (a running job's series: checked once it is done)
        return _clean(dict(name=ser["name"], checked=0, suggest=[None] * n, metrics={}, pending=True))
    t = s.tilts
    tilt = np.asarray(t["tilt_deg"], np.float64)[r]
    en = np.asarray(t["enabled"], bool)[r]
    mics = ser.get("files", {}).get("micrograph") or [""] * n
    reasons = [[] for _ in range(n)]
    flat = np.full(n, np.nan)
    ncc = np.full(n, np.nan)
    ratio = np.full(n, np.nan)
    stats = [None] * n
    for k, row in enumerate(r):
        p = s.file(project, ts, "micrograph", int(row)) if mics[k] else None
        if p and os.path.exists(p):
            try:
                stats[k] = _tilt_stats(project, tj, p)
            except (OSError, ValueError):
                stats[k] = None
    have = [k for k in range(n) if stats[k] is not None]
    if len(have) >= 3:
        bsd = {k: np.asarray(stats[k]["block_sd"], np.float64) for k in have}
        ref = float(np.median([np.median(v) for v in bsd.values()]))
        for k in have:
            flat[k] = float(np.mean(bsd[k] <= FLAT_REL * ref)) if ref > 0 else float(np.mean(bsd[k] == 0))
            if flat[k] >= FLAT_FRAC:
                reasons[k].append(f"{flat[k]:.0%} of the image is flat (blank)")
        # intensity per dose against the series' trend: ln(mean / dose) = a + b / cos(tilt) (thicker ice at high tilt)
        mean = np.array([stats[k]["mean"] for k in have])
        sd = np.array([stats[k]["sd"] for k in have])
        if (mean > 0).all() and np.median(mean / np.maximum(sd, 1e-12)) > 1 and len(have) >= 6:
            dose = np.asarray(t["dose"], np.float64)[r][have] if "dose" in t else np.ones(len(have))
            dose = np.where(np.isfinite(dose) & (dose > 0), dose, 1.0)
            y = np.log(mean / dose)
            x = np.c_[np.ones(len(have)), 1 / np.cos(np.radians(np.clip(tilt[have], -80, 80)))]
            ok = np.ones(len(have), bool)
            for _ in range(2):
                coef = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
                res = y - x @ coef
                ok = np.abs(res - np.median(res[ok])) < max(0.3, 3 * 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok]))))
                if ok.sum() < 4:
                    break
            for i, k in enumerate(have):
                ratio[k] = float(np.exp(res[i]))
                if abs(res[i]) > math.log(INTENSITY_FACTOR):
                    reasons[k].append(f"mean intensity {ratio[k]:.2g}× that of its neighbours in tilt (per dose)")
        # like its neighbours in tilt angle? (the best of the two thumbnail correlations)
        by_angle = sorted(have, key=lambda k: tilt[k])
        th = {k: np.asarray(stats[k]["thumb"], np.float64) for k in have}
        for i, k in enumerate(by_angle):
            nb = [by_angle[q] for q in (i - 1, i + 1) if 0 <= q < len(by_angle)]
            cs = [_neighbour_cc(th[k], th[m]) for m in nb]
            cs = [c for c in cs if np.isfinite(c)]
            if cs:
                ncc[k] = max(cs)
        med = float(np.nanmedian(ncc[have])) if np.isfinite(ncc[have]).any() else float("nan")
        if np.isfinite(med) and med > 0.15:
            for k in have:
                if np.isfinite(ncc[k]) and ncc[k] < NEIGHBOUR_REL * med:
                    reasons[k].append(f"unlike its neighbouring tilts (correlation {ncc[k]:.2f}, series median {med:.2f})")
    # the CTF fit: failed or far worse than the series' at a tilt low enough to have rings
    if ser.get("ctf") and "defocus_u" in t:
        du = np.asarray(t["defocus_u"], np.float64)[r]
        fr = np.asarray(t["ctf_fit_res_a"], np.float64)[r] if "ctf_fit_res_a" in t else np.full(n, np.nan)
        fs = np.asarray(t["ctf_from_series"], np.float64)[r] if "ctf_from_series" in t else np.zeros(n)
        low = np.isfinite(fr) & (np.abs(tilt) <= 30)
        fmed = float(np.median(fr[low])) if low.sum() >= 3 else float("nan")
        for k in range(n):
            if not mics[k] or abs(tilt[k]) > 40:
                continue
            if not np.isfinite(du[k]):
                reasons[k].append("no CTF fit")
            elif fs[k] > 0:
                reasons[k].append("CTF fit failed (the series' defocus is used)")
            elif np.isfinite(fmed) and np.isfinite(fr[k]) and fr[k] > max(20.0, 2.5 * fmed):
                reasons[k].append(f"CTF fitted only to {fr[k]:.0f} Å (series median {fmed:.0f} Å)")
    # the alignment: a shift far off the line through its neighbours', a high landmark residual
    if ser.get("aligned") and "x_shift_a" in t:
        sh = np.c_[np.asarray(t["x_shift_a"], np.float64)[r], np.asarray(t["y_shift_a"], np.float64)[r]]
        ks = [k for k in sorted(range(n), key=lambda k: tilt[k]) if en[k] and np.isfinite(sh[k]).all()]
        if len(ks) >= 5:
            jump = {ks[i]: float(np.linalg.norm(sh[ks[i]] - 0.5 * (sh[ks[i - 1]] + sh[ks[i + 1]])))
                    for i in range(1, len(ks) - 1)}
            jm = float(np.median(list(jump.values())))
            for k, v in jump.items():
                if v > max(6 * jm, 100.0):
                    reasons[k].append(f"its shift jumps {v:.0f} Å off its neighbours' (median {jm:.0f} Å)")
        # (only a series with landmarks has a residual: a projection-matched one of an older job holds its last shift
        # updates in this column)
        if "resid_a" in t and ((ser.get("alignment") or {}).get("landmarks") or 0) > 0:
            ra = np.asarray(t["resid_a"], np.float64)[r]
            ok = en & np.isfinite(ra)
            if ok.sum() >= 5:
                rm = float(np.median(ra[ok]))
                for k in np.flatnonzero(ok):
                    if ra[k] > max(3 * rm, 8.0):
                        reasons[k].append(f"landmark residual {ra[k]:.1f} Å (series median {rm:.1f} Å)")
    return _clean(dict(name=ser["name"], checked=len(have), suggest=[x or None for x in reasons],
                       metrics=dict(flat=flat, neighbour_cc=ncc, intensity=ratio)))


def tilts(project: Project, job, ts: int) -> dict:
    """One tilt series' tilts (acquisition order): their numbers (and the corrected-from series' numbers for a
    TomoCtfRefine / TomoPolish job, matched by tilt_uid), enabled, which have an image."""
    j = project.job(job)
    _, s = tilt_set(project, j)
    if not 0 <= ts < len(s.series):
        raise ValueError(f"no tilt series {ts}")
    r = s.rows(ts)
    ser = s.series[ts]
    mics = ser.get("files", {}).get("micrograph") or [""] * len(r)
    cols = _series_columns(s, ts)
    if "defocus_angle" in cols:                       # (a strip fit's angle stored in its strip's frame: the image's)
        cols["defocus_angle"] = _image_angles(project, j, s, r, cols["defocus_angle"])
    out = dict(name=ser["name"], rows=[int(x) for x in r], tilt_uid=[str(int(x)) for x in np.asarray(s.tilts["tilt_uid"])[r]],
               order=np.asarray(s.tilts["order"])[r], z_value=np.asarray(s.tilts["z_value"])[r],
               enabled=np.asarray(s.tilts["enabled"], bool)[r], image=[bool(m) for m in mics],
               columns={k: np.round(v, 4) for k, v in cols.items()}, apix=ser.get("mic_apix") or ser.get("apix"),
               axis_deg=ser.get("axis_deg"), shape=_image_shape(project, s, ts))
    state, done = _series_state(s, ts)
    out["state"], out["done"] = state, done
    out["pending"] = [state != "done" and k >= done and j.type in PER_TILT for k in range(len(r))]   # (not made yet)
    target = None if live_of(s) else removal_target(project, j, s)
    out["left_out"] = left_out(project, j, s, ts)
    keys = set(target["exclude"]) if target else set()
    out["removable"] = [bool(target) and (bool(e) or f"{ser['name']}:{int(z)}" in keys)
                        for e, z in zip(out["enabled"], out["z_value"])]
    if "warp_n" in s.tilts:                           # per-tilt image warp: control values (Å), row-major (y, x)
        from .tomo_warp import grid_dims, read_warp  # on (nx, ny) nodes (TomoPolish: n x n; a Warp import: M's 6 x 4)
        ws = read_warp(s, r)
        out["warp"] = [None if f is None else np.round(f[1], 3) for f in ws]
        out["warp_dims"] = [None if f is None else list(grid_dims(f[0])) for f in ws]
    b = _base_job(project, j)
    if b is not None:
        _, bs = tilt_set(project, b)
        bi = next((i for i, x in enumerate(bs.series) if x["name"] == ser["name"]), None)
        if bi is not None:
            br = bs.rows(bi)
            bc = _columns(bs, br)
            if "defocus_angle" in bc:
                bc["defocus_angle"] = _image_angles(project, b, bs, br, bc["defocus_angle"])
            uid = {int(u): k for k, u in enumerate(np.asarray(bs.tilts["tilt_uid"])[br])}
            idx = np.array([uid.get(int(u), -1) for u in np.asarray(s.tilts["tilt_uid"])[r]])
            out["base"] = {k: np.round(np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan), 4) for k, v in bc.items()}
            out["base_job"] = b.name
    return _clean(out)


# ------------------------------------------------------------------------------------------------ tilt images
def _image_shape(project: Project, s, ts: int):
    """(ny, nx) of a series' tilt images: recorded, else the first image's header (None without images)."""
    ser = s.series[ts]
    if ser.get("shape"):
        return [int(x) for x in ser["shape"]][-2:]
    for row in s.rows(ts):
        p = s.file(project, ts, "micrograph", int(row))
        if p and os.path.exists(p):
            import mrcfile
            with mrcfile.open(p, header_only=True, permissive=True) as m:
                return [int(m.header.ny), int(m.header.nx)]
    return None


def _tilt_file(project: Project, job, ts: int, row: int):
    j, s = tilt_set(project, job)
    p = s.file(project, ts, "micrograph", row)
    if not p or not os.path.exists(p):
        raise FileNotFoundError(f"no tilt image for row {row} of {s.series[ts]['name']}")
    return j, s, p


def _cache_dir(project: Project, job, path: str, kind: str) -> str:
    """The data folder a file derived from `path` is cached in: that of the job whose data holds it, else of the
    oldest job of the lineage that has a tilt series."""
    rel = os.path.relpath(os.path.abspath(path), os.path.join(project.root, "data"))
    head = rel.split(os.sep)[0]
    if not rel.startswith("..") and head.isdigit():
        return os.path.join(project.root, "data", head, kind)
    owner = None
    for n in project.lineage(job):
        if os.path.exists(os.path.join(project.job(n).path, "tilt_series.json")):
            owner = project.job(n)
    owner = owner or project.job(job)
    return os.path.join(owner.data_path, kind)


def _key(path: str) -> str:
    return hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:16]


def _cached(cache: str, src: str, make, binary=True):
    from .access import cache_path                     # (a view-only server's: its own folder, access.cache_path)
    cache = cache_path(cache)
    if os.path.exists(cache) and _mtime(cache) >= _mtime(src):
        with open(cache, "rb") as f:
            d = f.read()
        return d if binary else json.loads(d)
    out = make() if binary else _clean(make())       # (JSON-ready also the first time, as read from the cache)
    _write(cache, out if binary else json.dumps(out).encode())
    return out


def _read_mrc(path: str) -> tuple[np.ndarray, float]:
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        a = np.asarray(m.data, np.float32)
        apix = float(m.voxel_size.x)
    if a.ndim == 3:
        a = a[0]
    return a, apix


def tilt_png(project: Project, job, ts: int, row: int, aligned: bool = False) -> bytes:
    """A tilt image binned to <= PREVIEW_PX, 8 bits (median +- 4 sd), unfiltered (cached). aligned: as in an aligned
    stack - turned so that the job's tilt axis is vertical and its shift taken out (tomo_align.aligned_view), so that
    stepping through the tilts shows what the alignment left."""
    from .micview import _bin
    j, s, p = _tilt_file(project, job, ts, row)
    if aligned:
        al = [float(np.asarray(s.tilts[k], np.float64)[row]) if k in s.tilts else np.nan
              for k in ("z_rot", "x_shift_a", "y_shift_a")]
        if not np.isfinite(al).all():
            raise ValueError(f"tilt {row} of {s.series[ts]['name']} has no alignment in this job")
        from .tomo_align import aligned_view, mic_apix, prepare

        def make_al():
            img, _ = _read_mrc(p)
            apix = mic_apix(project, s, ts)
            f = max(1, int(math.ceil(max(img.shape) / PREVIEW_PX)))
            x = prepare(img, apix, apix * f, "cpu")
            h, w = x.shape                               # the turned image's bounding box
            c, sn = abs(math.cos(math.radians(al[0]))), abs(math.sin(math.radians(al[0])))
            shape = (int(sn * w + c * h) // 2 * 2, int(c * w + sn * h) // 2 * 2)
            a = aligned_view(x, apix * f, al[0], al[1:], shape=shape).numpy()
            inside = a[a != 0]
            m, sd = (float(np.median(inside)), float(inside.std())) if inside.size else (0.0, 1.0)
            return _png_bytes((np.clip((a - (m - 4 * sd)) / max(8 * sd, 1e-12), 0, 1) * 255).astype(np.uint8))
        tag = hashlib.sha1(json.dumps([round(v, 3) for v in al]).encode()).hexdigest()[:10]
        return _cached(os.path.join(_cache_dir(project, j, p, "TiltPreview"), f"{_key(p)}_al2{tag}.png"), p, make_al)

    def make():
        img, _ = _read_mrc(p)
        small, _ = _bin(img, PREVIEW_PX)
        m, sd = float(np.median(small)), float(small.std())
        a = np.clip((small - (m - 4 * sd)) / max(8 * sd, 1e-12), 0, 1)
        return _png_bytes((a * 255).astype(np.uint8))
    return _cached(os.path.join(_cache_dir(project, j, p, "TiltPreview"), _key(p) + ".png"), p, make)


def _png_bytes(a: np.ndarray, level: int = 6) -> bytes:
    """An 8-bit picture as PNG. level: zlib's compression; 1 for pictures made per request (a 1024 x 1024 slice of a
    tomogram: 20 ms and 494 kB at 1, 160 ms and 431 kB at PIL's default 6)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", compress_level=int(level))
    return buf.getvalue()


@functools.lru_cache(maxsize=16)
def _tilt_spectrum(path: str, mt: float, tilt_deg: float, axis_deg: float, tile: int = 512):
    """The tilt's power spectrum (amplitudes, full centred plane) on a strip along the tilt axis, as its CTF was fitted
    (tomo_preprocess.tilt_ctf: strip_spread / tan(tilt) wide)."""
    import torch
    from .micview import _full_plane
    from .preprocess import power_spectrum
    from .tomo_io import strip_fitted
    from .tomo_preprocess import TomoMotionCtfSettings, strip
    img, apix = _read_mrc(path)
    tile = int(min(tile, 2 ** int(math.log2(max(16, min(img.shape))))))     # small images: a smaller tile
    mic = torch.as_tensor(img)
    t = abs(math.tan(math.radians(tilt_deg or 0.0)))
    spread = TomoMotionCtfSettings().strip_spread_a
    turn = 0.0
    if strip_fitted(tilt_deg or 0.0, min(mic.shape) * apix, spread) and axis_deg is not None:
        mic = strip(mic, apix, float(axis_deg), spread / t, tile)
        turn = float(axis_deg)
    ps = power_spectrum(mic, apix, tile).sqrt()
    return _full_plane(ps.numpy(), tile), apix, tile, turn


_TURNS: dict = {}                                   # (root, job id) -> (the tilt sets' files and mtimes, turns)
_TURNS_MAX = 64


def _strip_turns(project: Project, j, s) -> dict:
    """tomo_io.strip_frame_turns of the tilt set a page shows (s, job j): the tilts whose stored astigmatism angle is
    a CTF strip's (a TomoMotionCtf before CTF_ANGLE_MODEL 2, followed through the jobs that carried it). Nothing to
    look up when every series is recorded with the model; else memoised per job and keyed by the identity (path,
    mtime) of every tilt set the lookup read - the job's own (tilt_series.json or a running job's live file) and its
    lineage's -, so a tilt request walks no lineage once the first one has, and a changed ancestor is looked up
    again."""
    from .tomo_io import CTF_ANGLE_MODEL, strip_frame_turns
    if all(int(ser.get("ctf_angle_model") or 0) >= CTF_ANGLE_MODEL for ser in s.series):
        return {}
    key = (project.root, j.id)
    hit = _TURNS.get(key)
    if hit is not None and all(_mtime(f) == m for f, m in hit[0]):
        return hit[1]
    own = _live_file(j) or os.path.join(j.path, "tilt_series.json")
    rep = {}
    try:
        turns = strip_frame_turns(project, j, s, rep)
    except Exception:                                # noqa: BLE001 - a lineage that cannot be read: as stored
        turns = {}
    stamps = tuple((f, _mtime(f)) for f in [own] + list(rep.get("files", ())))
    if len(_TURNS) >= _TURNS_MAX:
        _TURNS.pop(next(iter(_TURNS)))
    _TURNS[key] = (stamps, turns)
    return turns


def _fit_axis(project: Project, j, s, row: int) -> float | None:
    """The tilt axis a tilt's stored angle is relative to (_strip_turns: a strip fit stored in the strip's frame), or
    None (stored in the image's frame)."""
    turns = _strip_turns(project, j, s)
    if not turns:
        return None
    from .tomo_io import _row_uids
    t = turns.get(int(_row_uids(s)[row]))
    return None if t is None else float(t[0])


def _image_angles(project: Project, j, s, rows, values) -> np.ndarray:
    """Stored astigmatism angles of some rows in the image frame (+ the strip's axis for a strip fit stored in its
    strip's frame, _strip_turns; mod 180): the values the page plots."""
    turns = _strip_turns(project, j, s)
    v = np.asarray(values, np.float64).copy()
    if turns:
        from .tomo_io import _row_uids
        uid = _row_uids(s)[rows]
        for k, u in enumerate(uid.tolist()):
            t = turns.get(int(u))
            if t is not None and np.isfinite(v[k]):
                v[k] = (v[k] + t[0]) % 180.0
    return v


def _on_spectrum(c: dict | None, turn: float, fit_axis: float | None = None) -> dict | None:
    """The CTF in the frame of the spectrum drawn. Its image-frame angle: as stored, or + fit_axis for a strip fit
    stored in its strip's frame (a TomoMotionCtf before CTF_ANGLE_MODEL 2); a strip's spectrum (turn = the axis it was
    cut along, vertical) shows it less the turn."""
    if not c or (not turn and fit_axis is None):
        return c
    return dict(c, angle=float((c["angle"] + (fit_axis or 0.0) - (turn or 0.0)) % 180.0))


def _tilt_ctf_params(s, ts: int, row: int):
    ser = s.series[ts]
    t = s.tilts
    if "defocus_u" not in t or not np.isfinite(t["defocus_u"][row]):
        return None
    return dict(defocus_u=float(t["defocus_u"][row]), defocus_v=float(t["defocus_v"][row]),
                angle=float(t["defocus_angle"][row]), fit_res_a=float(t["ctf_fit_res_a"][row])
                if "ctf_fit_res_a" in t and np.isfinite(t["ctf_fit_res_a"][row]) else None,
                kv=ser.get("kv", 300.0), cs_mm=ser.get("cs_mm", 2.7), amp_contrast=ser.get("amp_contrast", 0.1))


def _ctf2(c: dict | None, tile: int, apix: float):
    import torch
    from .engine import Optics, ctf_2d
    if not c:
        return None
    p = torch.zeros(1, 6)
    p[0, 0], p[0, 1], p[0, 2], p[0, 5] = c["defocus_u"], c["defocus_v"], c["angle"], 1.0
    g = torch.as_tensor(np.arange(tile) - tile // 2, dtype=torch.float32)
    return ctf_2d(p, Optics(c["kv"], c["cs_mm"], c["amp_contrast"]), g, g, tile * apix)[0].pow(2).numpy()


def _axis_of(s, ts: int, row: int):
    t = s.tilts
    for k in ("z_rot", "axis_deg"):
        if k in t and np.isfinite(t[k][row]):
            return float(t[k][row])
    return s.series[ts].get("axis_deg")


def tilt_ctf(project: Project, job, ts: int, row: int) -> dict:
    """The 1D CTF fit of a tilt: rotational average of its spectrum (background subtracted) and of the fitted CTF^2
    scaled to it, against resolution (cached; as micview.mic_detail)."""
    from scipy import ndimage
    from .micview import _flat
    j, s, p = _tilt_file(project, job, ts, row)
    c = _tilt_ctf_params(s, ts, row)
    fa = _fit_axis(project, j, s, row)
    key = _key(p) + "_" + hashlib.sha1(json.dumps(dict(c or {}, fit_axis=fa), sort_keys=True).encode()).hexdigest()[:8]

    def make():
        full, apix, tile, turn = _tilt_spectrum(p, _mtime(p), float(s.tilts["tilt_deg"][row]), _axis_of(s, ts, row))
        flat, r, ri = _flat(full, tile, apix)
        idx = np.arange(1, tile // 2)
        meas = ndimage.mean(flat, labels=ri, index=idx)
        k = idx / (tile * apix)
        out = dict(res_a=np.round(1 / k, 3), measured=np.round(meas, 5), ctf=c, apix=apix)
        c2 = _ctf2(_on_spectrum(c, turn, fa), tile, apix)
        if c2 is not None:
            fit = ndimage.mean(c2, labels=ri, index=idx)
            w = 15
            mf = ndimage.uniform_filter1d(fit, w)
            sf = np.sqrt(ndimage.uniform_filter1d((fit - mf) ** 2, w)) + 1e-9
            mm = ndimage.uniform_filter1d(meas, w)
            sm = np.sqrt(ndimage.uniform_filter1d((meas - mm) ** 2, w))
            out["fit"] = np.round(mm + (fit - mf) / sf * sm, 5)
        return out
    return _cached(os.path.join(_cache_dir(project, j, p, "TiltPreview"), key + ".json"), p, make, binary=False)


def tilt_ps_png(project: Project, job, ts: int, row: int) -> bytes:
    """The tilt's spectrum (left) beside the CTF^2 of its fit (right), zoomed to 1.25 x the fit resolution, a ring at
    the fit resolution (as micview.ps_png)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    from .micview import _flat, _png
    j, s, p = _tilt_file(project, job, ts, row)
    c = _tilt_ctf_params(s, ts, row)
    fa = _fit_axis(project, j, s, row)
    key = _key(p) + "_" + hashlib.sha1(json.dumps(dict(c or {}, fit_axis=fa), sort_keys=True).encode()).hexdigest()[:8]

    def make():
        full, apix, tile, turn = _tilt_spectrum(p, _mtime(p), float(s.tilts["tilt_deg"][row]), _axis_of(s, ts, row))
        flat, r, _ = _flat(full, tile, apix)
        flat = ndimage.gaussian_filter(flat, 1.0)
        band = (r > tile * apix / 30) & (r < tile * apix / 4)
        lo, hi = np.percentile(flat[band], [1, 99])
        left = np.clip((flat - lo) / max(hi - lo, 1e-12), 0, 1)
        out = left
        c2 = _ctf2(_on_spectrum(c, turn, fa), tile, apix)
        fr = (c or {}).get("fit_res_a")
        if c2 is not None:
            kf = tile * apix / max(float(fr or 0), 2 * apix)
            w = np.exp(-np.clip((r - kf) / (0.15 * kf), 0, None) ** 2)
            out = np.where((np.arange(tile) >= tile // 2)[None, :], 0.5 + (c2 - 0.5) * w, left)
        rc = int(min(tile // 2, 1.25 * tile * apix / max(float(fr or 0), 6.0)))
        out = out[tile // 2 - rc:tile // 2 + rc, tile // 2 - rc:tile // 2 + rc]
        im = _png(out, (0, 100)).convert("RGB").resize((512, 512), Image.BICUBIC)
        d = ImageDraw.Draw(im)
        if c2 is not None:
            d.line([(256, 0), (256, 512)], fill=(60, 60, 60), width=1)
        if fr:
            rr = tile * apix / float(fr) * 512 / (2 * rc)
            if rr < 256:
                d.ellipse([256 - rr, 256 - rr, 256 + rr, 256 + rr], outline=(250, 178, 25), width=1)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    return _cached(os.path.join(_cache_dir(project, j, p, "TiltPreview"), key + ".ps.png"), p, make)


# ------------------------------------------------------------------------------------------------ alignment
def landmark_job(project: Project, job):
    """The TomoAlign job whose landmarks a job's tilt series carries (the job itself, or the nearest of its lineage)."""
    try:
        return project.ancestor(job, "TomoAlign")
    except (KeyError, ValueError):
        return None


def landmarks(project: Project, job, ts: int) -> dict:
    """The alignment's landmarks of one series: per tilt (its global row) the observed positions, the model's
    projections of the fitted 3D points (Å from the image centre, x = column, y = row) and the residuals."""
    from .tomo_io import tilt_matrices
    lm = landmark_job(project, job)
    if lm is None:
        return dict(tilts={})
    _, s = tilt_set(project, lm)
    name = s.series[ts]["name"]
    p = lm.find(f"landmarks_{name}.npz")
    if not p:
        return dict(tilts={})
    z = np.load(p)
    rows, P, obs, used, resid = z["rows"], z["points"], z["obs"], z["used"], z["resid"]
    t = s.tilts
    A = tilt_matrices(np.asarray(t["x_tilt"], np.float64)[rows], np.asarray(t["y_tilt"], np.float64)[rows],
                      np.asarray(t["z_rot"], np.float64)[rows])
    sh = np.c_[np.asarray(t["x_shift_a"], np.float64)[rows], np.asarray(t["y_shift_a"], np.float64)[rows]]
    out = {}
    for k, row in enumerate(rows):
        m = obs[:, 1].astype(int) == k
        lid = obs[m, 0].astype(int)
        model = (A[k, :2] @ P[lid].T).T + sh[k]
        out[str(int(row))] = dict(obs=np.round(obs[m, 2:4], 1), model=np.round(model, 1), id=lid,
                                  resid=np.round(resid[m], 2), used=used[m])
    return _clean(dict(job=lm.name, tilts=out, points=len(P), fiducial_nm=lm.params.get("fiducial_nm")))


def _gold_of(ser: dict) -> dict | None:
    """A series' gold-bead record for the overview (goldmask.series_gold): beads, marks, erased or not, why."""
    g = ser.get("gold") or {}
    if not g:
        return None
    return dict(mode=g.get("mode"), erase=bool(g.get("erase")), beads=g.get("beads"), marks=g.get("marks"),
                single=g.get("single"), mask_radius_a=g.get("mask_radius_a"), why=g.get("why"))


def gold_marks(project: Project, job, ts: int) -> dict:
    """The gold disks erased in each tilt of one series (goldmask.series_marks: centre Å from the image centre, x =
    column, y = row, as the landmarks; radius Å), by global tilt row; empty without a record that erases."""
    from . import goldmask
    _, s = tilt_set(project, job)
    ser = s.series[ts]
    m = goldmask.series_marks(project, ser)
    uid = np.asarray(s.tilts["tilt_uid"])
    out = {}
    for row in s.rows(ts):
        hit = m.get(int(uid[row]))
        if hit is not None:
            out[str(int(row))] = dict(xy=np.round(hit[0], 1), r=np.round(hit[1], 1))
    return _clean(dict(tilts=out, **(_gold_of(ser) or {})))


# ------------------------------------------------------------------------------------------------ tomograms
def _tomo_cache(project: Project, path: str) -> str:
    rel = os.path.relpath(path, os.path.join(project.root, "data"))
    head = rel.split(os.sep)[0]
    base = os.path.join(project.root, "data", head) if not rel.startswith("..") and head.isdigit() else \
        os.path.join(project.root, "data", "tomoview")
    from .access import cache_path                     # (a view-only server's: its own folder, access.cache_path)
    return cache_path(os.path.join(base, "TomoView", os.path.splitext(os.path.basename(path))[0] + "_" + _key(path)[:8]))


def _path_lock(path: str) -> threading.Lock:
    """One lock per tomogram file: making one view volume never waits for another's (the preview worker making a
    job's five while the page asks for the fifth waited behind all of them: 42 s for one first view on a network file
    system read at 13-40 MB/s)."""
    with _lock:
        lk = _path_locks.get(path)
        if lk is None:
            lk = _path_locks[path] = threading.Lock()
        return lk


_path_locks: dict = {}


def view_volume(project: Project, path: str):
    """A tomogram as the 8-bit view volume (memory-mapped (z, y, x) uint8) and its header (shape, apix of the view,
    bin, the file's shape and apix, lo / hi of the quantisation). Made once (TomoReconstruct makes it from the tomogram
    it has in memory: write_view): the float tomogram is read slab by slab (memory-mapped), block-averaged by `bin` in
    x, y and z, scaled from its 0.1 / 99.9 percentiles."""
    import mrcfile
    path = project.abs(path)
    base = _tomo_cache(project, path)
    npy, js = base + ".u8.npy", base + ".u8.json"
    with _path_lock(path):
        if os.path.exists(npy) and os.path.exists(js):
            try:
                with open(js, encoding="utf-8") as f:
                    head = json.load(f)
            except (OSError, ValueError):
                head = None
            # made from this file: its size and mtime as recorded (a file dated in the future - clock skew, another
            # machine's disk - would otherwise be newer than any view made from it, and be made again at every call)
            if head is not None and (head["src"] == _src_id(path) if "src" in head else _mtime(npy) >= _mtime(path)):
                return np.load(npy, mmap_mode="r"), head
        t0 = time.perf_counter()
        with mrcfile.mmap(path, permissive=True, mode="r") as m:
            head = _make_view(m.data, float(m.voxel_size.x) or 1.0, npy, path, t0)
        head["src"] = _src_id(path)
        _write(js, json.dumps(head).encode())
        v = np.load(npy, mmap_mode="r")
    _coarse_of(v, npy)
    return v, head


def _src_id(path: str) -> list:
    """A tomogram file's identity as a view volume records it (size, mtime in ns)."""
    st = os.stat(path)
    return [int(st.st_size), int(st.st_mtime_ns)]


def _coarse_of(v, npy: str):
    """The coarse copy made with its view volume (coarse_volume makes it otherwise). Never raises."""
    try:
        with _path_lock(npy):
            vid = view_id(npy, v.shape)
            out = coarse_path(npy, vid)
            _make_coarse(v, coarse_bin(v.shape), out)
            if view_id(npy, v.shape) != vid:           # (replaced meanwhile by another process: not this one's copy)
                os.remove(out)
    except Exception as e:                             # noqa: BLE001 - a cache: made when first asked for
        print(f"[tomoview] coarse copy of {os.path.basename(npy)} not made now ({e!r})", flush=True)


def write_view(project: Project, path: str, vol, apix: float):
    """The view volume of a tomogram just written to `path` (an MRC file), made from the same values in memory (numpy
    or torch, any device) - what view_volume would make from the file, without reading it back: the job page's first
    view is then a cached one (it was the file read again on the dashboard's machine). Never raises: the page makes it
    from the file then."""
    try:
        path = project.abs(path)
        base = _tomo_cache(project, path)
        with _path_lock(path):
            t0 = time.perf_counter()
            head = _make_view(vol, float(apix) or 1.0, base + ".u8.npy", path, t0)
            head["src"] = _src_id(path)
            _write(base + ".u8.json", json.dumps(head).encode())
        _coarse_of(np.load(base + ".u8.npy", mmap_mode="r"), base + ".u8.npy")
        return head
    except Exception as e:                             # noqa: BLE001 - a cache: the page makes it from the file
        print(f"[tomoview] view volume of {os.path.basename(path)} not made now ({e!r}): the page makes it",
              flush=True)
        return None


def _f32(x) -> np.ndarray:
    """A block of a numpy / memory-mapped / torch volume as float32 numpy on the host."""
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, np.float32)


ORPHAN_S = 86400                # a temporary file of a writer that died (pid / thread in its name) is removed this late:
                                # a day, so a clock that is off or a network file system's mtimes do not take a live one


def _pid_alive(pid: int) -> bool:
    """project.is_process_alive (OpenProcess on Windows: os.kill(pid, 0) there sends a console Ctrl+C); no way to tell:
    alive (the file kept)."""
    from .project import is_process_alive
    try:
        return is_process_alive(int(pid))
    except (OSError, ValueError, AttributeError):
        return True


def sweep_orphans(folder: str, older_s: float = ORPHAN_S) -> int:
    """Removes the temporary files writers left in a view-volume folder (*.tmp<pid>_<tid>*, *.part<pid>_<tid>) older
    than older_s whose writer (the pid in the name) is not running on this host - a process killed while writing.
    Returns how many."""
    n, now = 0, time.time()
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    for nm in names:
        mt = re.search(r"\.(tmp|part)(\d+)_\d+", nm)
        if not mt or _pid_alive(int(mt.group(2))):
            continue
        p = os.path.join(folder, nm)
        try:
            if now - os.path.getmtime(p) > older_s:
                os.remove(p)
                n += 1
        except OSError:
            pass
    return n


def _make_view(v, apix: float, npy: str, path: str, t0: float) -> dict:
    sweep_orphans(os.path.dirname(npy))
    nz, ny, nx = v.shape
    f = max(1, math.ceil(max(nx, ny) / VIEW_XY), math.ceil((nx * ny * nz / VIEW_VOXELS) ** (1 / 3)))
    sample = _f32(v[:: max(1, nz // 24)][:, :: max(1, ny // 256), :: max(1, nx // 256)])
    if f > 1:                                 # binned values are smoother: the range from a binned sample
        s2 = _f32(v[nz // 2 - nz // 2 % f: nz // 2 - nz // 2 % f + f])
        hh, ww = (ny // f) * f, (nx // f) * f
        sample = s2[:, :hh, :ww].reshape(f, hh // f, f, ww // f, f).mean((0, 2, 4))
    lo, hi = (float(x) for x in np.percentile(sample[np.isfinite(sample)], [0.1, 99.9]))
    oz, oy, ox = nz // f, ny // f, nx // f
    os.makedirs(os.path.dirname(npy), exist_ok=True)
    part = f"{npy}.part{os.getpid()}_{threading.get_ident()}"     # (the job's process and the dashboard may both write it)
    out = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(oz, oy, ox))
    for z in range(oz):
        blk = _f32(v[z * f:(z + 1) * f, :oy * f, :ox * f])
        if f > 1:
            blk = blk.reshape(f, oy, f, ox, f).mean((0, 2, 4))
        else:
            blk = blk[0]
        out[z] = np.clip((blk - lo) / max(hi - lo, 1e-12) * 255 + 0.5, 0, 255).astype(np.uint8)
    out.flush()
    del out
    pathmap.replace(part, npy)
    return dict(shape=[oz, oy, ox], bin=f, apix=apix * f, apix_file=apix, file_shape=[nz, ny, nx], lo=lo, hi=hi,
                name=os.path.basename(path), seconds=round(time.perf_counter() - t0, 2))


def tomo_info(project: Project, job, ts: int) -> dict:
    """The tomogram of a series as the page shows it: the view volume's header, its origin (Å of voxel 0) and which
    file it is."""
    j = project.job(job)
    _, s = tilt_set(project, j)
    name = s.series[ts]["name"]
    t = tomograms(project, j).get(name)
    if not t:
        raise FileNotFoundError(f"no tomogram of {name} (a Reconstruct tomograms job makes one)")
    _, head = view_volume(project, t["path"])
    nz, ny, nx = head["file_shape"]
    a0 = head["apix_file"]
    return _clean(dict(head, ts=ts, series=name, path=t["path"], job=t.get("job"), other=bool(t.get("other")),
                       z_offset_a=float(t.get("z_offset_a") or 0.0), ctf=t.get("ctf"),
                       halves=bool(t.get("half1")), denoised=bool(t.get("denoised")),
                       denoise_job=t.get("denoise_job"), dewedged=bool(t.get("dewedged")),
                       dewedge_job=t.get("dewedge_job"), copy_notes=t.get("copy_notes"),
                       # Å (alignment frame) of the file's voxel (0, 0, 0): voxel i at origin + i apix
                       origin_a=[-(nx // 2) * a0, -(ny // 2) * a0, -(nz // 2) * a0 + float(t.get("z_offset_a") or 0)],
                       wedge=wedge_lines(s, ts)))


def wedge_lines(s, ts: int) -> dict | None:
    """Where the used (enabled) tilts lie in the y- and x-plane spectra (slice_spec_png): each tilt's central section
    is the plane normal to its beam direction n = A[2] (image = A X); its trace in the (kx, kz) plane runs along
    (n_z, -n_x), in (ky, kz) along (n_z, -n_y) - as angles in the pictures' own axes (degrees, x right, y down: the
    y plane's spectrum has kx across and kz down, the x plane's kz across and ky down). The
    data lie between the outermost lines, the missing wedge outside them (about kz). None without an alignment."""
    try:
        rows, A, _ = s.geometry(ts)
    except (KeyError, IndexError, ValueError):
        return None
    if not len(rows) or not np.isfinite(A).all():
        return None
    n = A[:, 2, :]
    xz = np.degrees(np.arctan2(-n[:, 0], n[:, 2]))           # (dx, dy) = (kx, kz) = (n_z, -n_x)
    yz = np.degrees(np.arctan2(n[:, 2], -n[:, 1]))           # (dx, dy) = (kz, ky) = (-n_y, n_z)
    t = np.asarray(s.tilts["tilt_deg"], float)[rows]
    lo, hi = float(np.nanmin(t)), float(np.nanmax(t))
    return dict(tilt_min=lo, tilt_max=hi, n=int(len(rows)), wedge_deg=float(180 - (hi - lo)),
                xz=np.round(xz, 2).tolist(), yz=np.round(yz, 2).tolist())


def slice_png(project: Project, path: str, axis: str, index: int, thick: int = 1, fmt: str = "png") -> bytes:
    """One plane of the view volume (axis z: an xy plane, y: xz, x: yz; index in view voxels), the mean of `thick`
    planes about it, stretched by its 0.5 / 99.5 percentiles, as an 8-bit picture (slice_u8; PNG, or for display
    only WebP: _picture): rows y, columns x (z planes); rows z, columns x (y planes); rows y, columns z (x planes)."""
    return _picture(slice_u8(project, path, axis, index, thick), fmt)


def slice_u8(project: Project, path: str, axis: str, index: int, thick: int = 1) -> np.ndarray:
    """slice_png's pixels. web/tomovol.js plane() cuts the same picture in the browser from the view volume's bricks,
    with the same arithmetic (float32 slab mean, float64 percentiles and stretch, truncation to 8 bits): byte for byte
    (tests/test_tomovol.py)."""
    a = _plane(project, path, axis, index, thick)
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


DISPLAY_FORMATS = ("png", "webp", "jpeg")


def _picture(a: np.ndarray, fmt: str = "png") -> bytes:
    """An 8-bit picture for display: PNG (exact; zlib level 1), or WebP / JPEG at quality 80 - about half PNG's
    bytes for a noisy tomogram slice (a 500 x 518 z plane of the RELION 5 HIV tutorial's TS_01 at 10 Å: PNG 233 kB in 18
    ms, WebP 115 kB in 13 ms, JPEG 124 kB in 2 ms) - for pictures only looked at (the page filters them itself). A
    Pillow without WebP answers JPEG."""
    fmt = (fmt or "png").lower()
    if fmt not in DISPLAY_FORMATS or fmt == "png":
        return _png_bytes(a, level=1)
    from PIL import Image, features
    if fmt == "webp" and not features.check("webp"):
        fmt = "jpeg"
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format=fmt.upper(), quality=80, **({"method": 2} if fmt == "webp" else {}))
    return buf.getvalue()


def picture_type(fmt: str) -> str:
    """The media type _picture answers for fmt."""
    fmt = (fmt or "png").lower()
    if fmt == "webp":
        from PIL import features
        return "image/webp" if features.check("webp") else "image/jpeg"
    return "image/jpeg" if fmt == "jpeg" else "image/png"


def _plane(project: Project, path: str, axis: str, index: int, thick: int = 1) -> np.ndarray:
    v, head = view_volume(project, path)
    ax = {"z": 0, "y": 1, "x": 2}[axis]
    n = v.shape[ax]
    index = int(min(max(index, 0), n - 1))
    h = max(0, int(thick) // 2)
    sl = [slice(None)] * 3
    sl[ax] = slice(max(0, index - h), min(n, index + h + 1))
    a = np.asarray(v[tuple(sl)], np.float32).mean(ax)
    return a.T if axis == "x" else a                  # (z, y) -> y rows, z across (the view right of the xy one)


def slice_spec_png(project: Project, path: str, axis: str, index: int, thick: int = 1, fmt: str = "png") -> bytes:
    """The 2D power spectrum of slice_png's plane (same rows / columns): edges tapered, padded square (the same
    frequency step across and down, so a y or x plane shows the missing wedge at its true angle), log amplitude,
    centred, the edge at the view volume's Nyquist."""
    a = _plane(project, path, axis, index, thick)
    a = a - a.mean()
    for ax in (0, 1):                                 # cosine taper over the outer 8 % (no cross from the edges)
        n = a.shape[ax]
        m = max(1, int(0.08 * n))
        w = np.ones(n, np.float32)
        w[:m] = w[-m:][::-1] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
        a = a * (w[:, None] if ax == 0 else w[None, :])
    n = max(a.shape)
    pad = np.zeros((n, n), np.float32)
    pad[(n - a.shape[0]) // 2:(n - a.shape[0]) // 2 + a.shape[0], (n - a.shape[1]) // 2:(n - a.shape[1]) // 2 + a.shape[1]] = a
    f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(pad))))
    lo, hi = np.percentile(f, [5, 99.9])
    return _picture((np.clip((f - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8), fmt)


# ------------------------------------------------------------------------------------------------ oblique planes
OBLIQUE_MAX_PX = 2048           # an oblique picture: at most this many pixels on a side
OBLIQUE_PLANES = 9              # a slab is the mean of at most this many planes across it (spread evenly)
OBLIQUE_THREADS = 4             # map_coordinates on row blocks in this many threads (it releases the GIL: 1024 x 1024
                                # points 26 ms in one thread, 8 ms in four)
_oblique_pool = None
_prefetched: set = set()


def _sample(v, P: np.ndarray) -> np.ndarray:
    """Trilinear values of the (z, y, x) volume v at the points P (3, N), float32 (points outside take the nearest edge
    value), in blocks on threads."""
    global _oblique_pool
    from concurrent.futures import ThreadPoolExecutor
    from scipy import ndimage
    n = P.shape[1]
    out = np.empty(n, np.float32)
    k = max(1, min(OBLIQUE_THREADS, n // 65536))

    def block(i):
        s = slice(i * n // k, (i + 1) * n // k)
        ndimage.map_coordinates(v, P[:, s], order=1, mode="nearest", output=out[s], prefilter=False)
    if k == 1:
        block(0)
    else:
        with _lock:
            if _oblique_pool is None:
                _oblique_pool = ThreadPoolExecutor(OBLIQUE_THREADS, thread_name_prefix="oblique")
        list(_oblique_pool.map(block, range(k)))
    return out


def _prefetch(path: str):
    """Asks the kernel to read the whole view volume ahead (posix_fadvise WILLNEED: returns at once), once per file:
    an oblique plane touches pages all through the file, and cold scattered reads (a network disk) are the slow part."""
    key = (path, _mtime(path))
    if key in _prefetched or not hasattr(os, "posix_fadvise"):
        return
    _prefetched.add(key)
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def oblique_frame(rot: float, tilt: float, psi: float) -> np.ndarray:
    """The oblique plane's frame M = Rz(rot) Ry(tilt) Rz(psi) (degrees), its columns u (along the picture's rows), v
    (down its columns) and the normal n = u x v, in view voxels (x, y, z). (0, 0, 0) is the XY slice; tilt is the
    normal's angle from z, rot its direction in xy, psi turns the picture in its plane: RELION's Euler angles of a
    particle whose z axis is n (web/tomoslice.js frame, the same arithmetic)."""
    a, b, g = (math.radians(float(x)) for x in (rot, tilt, psi))
    rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return rz(a) @ ry @ rz(g)


def oblique_rect(centre, M: np.ndarray, shape_zyx, size: int = 1024, step: float = 0.0) -> dict | None:
    """The picture of the plane through `centre` (view voxels x, y, z) with frame M that covers where it meets the box of
    the view volume's voxel centres (0 .. n - 1): {a0, b0, step, w, h}, pixel (i, j) at centre + (a0 + i step) u +
    (b0 + j step) v; step >= 1 (or the given step) with at most `size` pixels on the long side. None when the plane
    misses the box. web/tomoslice.js rect is the same (the page sends what it computed)."""
    c = np.asarray(centre, float)
    n = M[:, 2]
    hi = np.array([shape_zyx[2], shape_zyx[1], shape_zyx[0]], float) - 1
    corners = np.array([[hi[0] * (k & 1), hi[1] * ((k >> 1) & 1), hi[2] * ((k >> 2) & 1)] for k in range(8)])
    pts = []
    for k in range(8):
        for bit in (1, 2, 4):
            if k & bit:
                continue
            P, Q = corners[k], corners[k | bit]
            dp, dq = float((P - c) @ n), float((Q - c) @ n)
            if dp == 0 and dq == 0:
                pts += [P, Q]
            elif (dp <= 0 <= dq) or (dq <= 0 <= dp):
                pts.append(P + (Q - P) * dp / (dp - dq))
    if len(pts) < 3:
        return None
    ab = (np.asarray(pts) - c) @ M[:, :2]
    (a0, b0), (a1, b1) = ab.min(0), ab.max(0)
    s = max(step or 1.0, max(a1 - a0, b1 - b0) / max(1, int(size) - 1))
    r = lambda x: round(float(x), 3)
    return dict(a0=r(a0), b0=r(b0), step=r(s), w=max(1, int(math.floor((a1 - a0) / s)) + 1),
                h=max(1, int(math.floor((b1 - b0) / s)) + 1))


def slice_oblique(project: Project, path: str, centre, angles, thick: int = 1, size: int = 1024,
                  rect: dict | None = None) -> np.ndarray:
    """A plane of the view volume at any angle: (h, w) float32, rows along v, columns along u (oblique_frame of
    angles = (rot, tilt, psi)), sampled trilinearly (scipy map_coordinates on the memory-mapped volume) at the pixels
    of `rect` (oblique_rect's dict; default: the whole plane inside the box, `size` px on the long side); a slab of
    `thick` view voxels across the plane is the mean of min(thick, OBLIQUE_PLANES) planes spread evenly over it. NaN
    outside the volume."""
    v, _ = view_volume(project, path)
    if getattr(v, "filename", None):
        _prefetch(v.filename)
    M = oblique_frame(*angles)
    c = np.asarray(centre, float)
    if rect is None:
        rect = oblique_rect(c, M, v.shape, size)
        if rect is None:
            raise ValueError("the plane misses the tomogram")
    w, h, step = int(rect["w"]), int(rect["h"]), float(rect["step"])
    if not (1 <= w <= OBLIQUE_MAX_PX and 1 <= h <= OBLIQUE_MAX_PX) or not 0 < step <= 1e4:
        raise ValueError(f"an oblique picture of at most {OBLIQUE_MAX_PX} px a side")
    a = float(rect["a0"]) + step * np.arange(w, dtype=np.float64)
    b = float(rect["b0"]) + step * np.arange(h, dtype=np.float64)
    t = max(1, int(thick))
    k = min(t, OBLIQUE_PLANES)
    offs = np.linspace(-(t - 1) / 2, (t - 1) / 2, k) if k > 1 else np.zeros(1)
    # the mid plane's positions per pixel, as (z, y, x) for the (z, y, x) volume
    X = c[:, None, None] + M[:, 0, None, None] * a[None, None, :] + M[:, 1, None, None] * b[None, :, None]
    Xr = np.ascontiguousarray(X[::-1]).reshape(3, -1)
    nr = M[::-1, 2][:, None]
    acc = np.zeros(h * w, np.float32)
    cnt = np.zeros(h * w, np.float32)
    top = np.array(v.shape, float)[:, None] - 1
    for d in offs:
        P = Xr + nr * float(d) if d else Xr
        # inside = within the voxel centres' box, to rounding (a preset's cos 90 deg = 6e-17 puts a face 1e-15 out)
        ok = ((P > -1e-3) & (P < top + 1e-3)).all(0).astype(np.float32)
        acc += _sample(v, P) * ok                    # (mode nearest: points outside read the edge, weighted 0)
        cnt += ok
    acc, cnt = acc.reshape(h, w), cnt.reshape(h, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(np.float32)


def slice_oblique_png(project: Project, path: str, centre, angles, thick: int = 1, size: int = 1024,
                      rect: dict | None = None, fmt: str = "png") -> bytes:
    """slice_oblique as an 8-bit picture (PNG, or WebP / JPEG for display: _picture) stretched by its 0.5 / 99.5
    percentiles inside the volume, black outside."""
    return _picture(oblique_u8(slice_oblique(project, path, centre, angles, thick, size, rect)), fmt)


def oblique_u8(a: np.ndarray) -> np.ndarray:
    """An oblique plane (slice_oblique, NaN outside) as 8 bits, stretched by the 0.5 / 99.5 percentiles of a sample of
    its pixels inside (every k-th, k = n // 250000: same numbers, faster); web/tomovol.js oblique() repeats it."""
    ok = np.isfinite(a)
    if not ok.any():
        return np.zeros(a.shape, np.uint8)
    vals = a[ok]
    lo, hi = np.percentile(vals[::max(1, vals.size // 250_000)], [0.5, 99.5])     # (a sample: same numbers, faster)
    q = np.clip((np.where(ok, a, lo) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    q[~ok] = 0
    return q


def payload3d(project: Project, path: str, size: int = 256, lowpass_a: float = 0.0) -> bytes:
    """The tomogram for the 3D viewer (volume.js): from the view volume, binned to <= size voxels on the long side,
    inverted (dense matter bright, as a map), smoothed by one shown voxel (or to lowpass_a), 8 bits; the header as
    gallery.volume_payload's (shape, apix, min / max, levels, crop_start / crop_size in the file's voxels)."""
    from scipy import ndimage
    v, head = view_volume(project, path)
    size = int(min(max(size, 64), 512))
    base = _tomo_cache(project, project.abs(path))
    cache = f"{base}.3d{size}_{int(lowpass_a)}.bin"
    if os.path.exists(cache) and _mtime(cache) >= _mtime(base + ".u8.npy"):
        with open(cache, "rb") as f:
            return f.read()
    f = max(1, math.ceil(max(v.shape) / size))
    sh = [n // f for n in v.shape]
    a = np.asarray(v[:sh[0] * f, :sh[1] * f, :sh[2] * f], np.float32)
    if f > 1:
        a = a.reshape(sh[0], f, sh[1], f, sh[2], f).mean((1, 3, 5))
    a = 255.0 - a
    apix = head["apix"] * f
    sig = max(1.0, (lowpass_a / apix / 2.355) if lowpass_a else 1.0)
    a = ndimage.gaussian_filter(a, sig)
    lo, hi = (float(x) for x in np.percentile(a, [1, 99.98]))
    q = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    data = (q * 255).astype(np.uint8)
    p50, p99, p995 = (float(x) for x in np.percentile(q, [50, 99, 99.5]))
    level = lo + (p50 + 0.62 * (p99 - p50)) * (hi - lo)
    fb = head["bin"] * f
    hd = dict(shape=list(data.shape), apix=apix, apix_file=head["apix_file"], box=max(head["file_shape"]),
              crop=max(n * fb for n in data.shape), crop_start=[0, 0, 0], crop_size=[n * fb for n in data.shape],
              min=lo, max=hi, level=level, levels={"clean": level, "1%": lo + p99 * (hi - lo),
                                                   "0.5%": lo + p995 * (hi - lo)},
              name=head["name"], dust=False, smooth_a=round(sig * apix * 2.355, 1), extent=1.0, tomogram=True)
    h = json.dumps(hd).encode()
    out = struct.pack("<I", len(h)) + h + data.tobytes(order="C")
    _write(cache, out)
    return out


# ------------------------------------------------------------------------------------------------ bricks
# The page cuts planes itself (web/tomovol.js): it fetches the view volume as z bricks (full x and y, BRICK_BYTES each)
# and a coarse copy (binned by `bin` in x, y and z: x and y <= COARSE_XY, <= COARSE_VOXELS voxels) that shows every plane
# at once while the bricks come. Each answer is keyed by the view volume's identity (view_id: its path, size and mtime),
# so the browser keeps them (HTTP cache, IndexedDB) until the tomogram is made again.
BRICK_BYTES = 4 << 20           # a brick: about this many bytes (planes of the view volume; 4 MB = 16 planes of 518 x 500)
BRICK_MAX = 32                  # ... and at most this many planes
COARSE_XY = 512                 # the coarse copy: x and y at most this many voxels ...
COARSE_VOXELS = 8e6             # ... and at most this many voxels (the HIV tutorial's 500 x 518 x 270 view: bin 3, 2.6 MB)


class StaleView(Exception):
    """A brick asked for by an identity (view_id) the view volume no longer has: the tomogram was made again."""


def _view_files(project: Project, path: str):
    """(view volume, header, its .npy path) of a tomogram (view_volume)."""
    v, head = view_volume(project, path)
    return v, head, _tomo_cache(project, project.abs(path)) + ".u8.npy"


BRICK_FORMAT = 1                # the bricks' and the coarse copy's layout: a change makes every identity new (URLs, ETags,
                                # the browsers' IndexedDB keys), so no cache keeps bricks of another layout


def view_id(npy: str, shape=None) -> str:
    """The identity of a view volume file and of the layout it is served in: its path, size and modification time, the
    format, planes per brick and the coarse bin (a remade file or another layout gets a new one)."""
    st = os.stat(npy)
    if shape is None:
        shape = np.load(npy, mmap_mode="r").shape
    lay = f"{BRICK_FORMAT}|{brick_planes(shape)}|{coarse_bin(shape)}"
    return hashlib.sha1(f"{os.path.abspath(npy)}|{st.st_size}|{st.st_mtime_ns}|{lay}".encode()).hexdigest()[:16]


def coarse_path(npy: str, vid: str) -> str:
    """The coarse copy's file of the view volume `npy` with identity vid (named by it: a copy made from an older view
    volume - another process, a remade tomogram - is never taken for this one's)."""
    return f"{npy[:-len('.u8.npy')]}.{vid}.coarse.npy"


def brick_planes(shape) -> int:
    """Planes (z) per brick of a (z, y, x) view volume."""
    return int(max(1, min(BRICK_MAX, round(BRICK_BYTES / max(1, int(shape[1]) * int(shape[2]))))))


def coarse_bin(shape) -> int:
    """The coarse copy's bin: the least with x, y <= COARSE_XY and at most COARSE_VOXELS voxels."""
    nz, ny, nx = (int(x) for x in shape)
    f = 1
    while max(ny, nx) / f > COARSE_XY or nz * ny * nx / f ** 3 > COARSE_VOXELS:
        f += 1
    return f


def _make_coarse(v, f: int, out: str) -> np.ndarray:
    """The coarse copy of a view volume: block means of f^3 voxels (the remainder left out), rounded to 8 bits."""
    sweep_orphans(os.path.dirname(out))
    sh = [n // f for n in v.shape]
    c = np.empty(sh, np.uint8)
    for z in range(sh[0]):
        blk = np.asarray(v[z * f:(z + 1) * f, :sh[1] * f, :sh[2] * f], np.float32)
        c[z] = np.round(blk.reshape(f, sh[1], f, sh[2], f).mean((0, 2, 4))).astype(np.uint8)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}_{threading.get_ident()}.npy"
    np.save(tmp, c)
    pathmap.replace(tmp, out)
    return c


def coarse_volume(project: Project, path: str) -> tuple[np.ndarray, int]:
    """(coarse copy, bin) of a tomogram's view volume, made once (data/NNN/TomoView/<name>.<view_id>.coarse.npy)."""
    v, _, npy = _view_files(project, path)
    vid = view_id(npy, v.shape)
    out = coarse_path(npy, vid)
    f = coarse_bin(v.shape)
    with _path_lock(npy):
        if os.path.exists(out):
            try:
                c = np.load(out)
                if list(c.shape) == [n // f for n in v.shape]:
                    return c, f
            except (OSError, ValueError):
                pass
        c = _make_coarse(v, f, out)
        if view_id(npy, v.shape) != vid:           # (the view volume replaced meanwhile: this copy is of the old one)
            raise StaleView(view_id(npy))
        for o in glob.glob(glob.escape(npy[:-len(".u8.npy")]) + ".*coarse.npy"):     # (older identities' copies)
            if o != out:
                try:
                    os.remove(o)
                except OSError:
                    pass
        return c, f


def bricks_head(project: Project, path: str) -> dict:
    """What the page needs to fetch a tomogram's view volume itself: shape (z, y, x), planes per brick, bricks, bytes,
    identity, the coarse copy's shape / bin / bytes, the view's bin and voxel size."""
    for _ in range(3):                  # (the view volume made again by another process meanwhile: read it again)
        v, head, npy = _view_files(project, path)
        vid = view_id(npy, v.shape)
        try:
            c, f = coarse_volume(project, path)
        except StaleView:
            continue
        if view_id(npy, v.shape) != vid:
            continue
        b = brick_planes(v.shape)
        return dict(shape=list(v.shape), planes=b, n=int(math.ceil(v.shape[0] / b)), bytes=int(v.size), id=vid,
                    format=BRICK_FORMAT,
                    coarse=dict(shape=list(c.shape), bin=f, bytes=int(c.size)), bin=head["bin"], apix=head["apix"],
                    name=head.get("name"))
    raise StaleView(view_id(npy))


def _check_id(npy: str, vid: str | None, shape=None) -> str:
    now = view_id(npy, shape)
    if vid and vid != now:
        raise StaleView(now)
    return now


def brick(project: Project, path: str, i: int, vid: str | None = None) -> tuple[bytes, str]:
    """(bytes, identity) of brick i: planes i * planes ... (i + 1) * planes - 1 of the view volume, (z, y, x) uint8 in C
    order. Raises StaleView when vid is given and is not the view volume's identity any more."""
    v, _, npy = _view_files(project, path)
    now = _check_id(npy, vid, v.shape)
    b = brick_planes(v.shape)
    i = int(i)
    if not 0 <= i * b < v.shape[0]:
        raise IndexError(f"no brick {i} (0 .. {int(math.ceil(v.shape[0] / b)) - 1})")
    return np.ascontiguousarray(v[i * b:(i + 1) * b]).tobytes(), now


def coarse_bytes(project: Project, path: str, vid: str | None = None) -> tuple[bytes, str]:
    """(bytes, identity) of the coarse copy, (z, y, x) uint8 in C order (StaleView as brick)."""
    v, _, npy = _view_files(project, path)
    now = _check_id(npy, vid, v.shape)
    c, _ = coarse_volume(project, path)
    return np.ascontiguousarray(c).tobytes(), now


# ------------------------------------------------------------------------------------------------ picks
def pick_table(project: Project, job):
    """(job, table name) of the 3D picks / particles a job shows (its own, or a TomoCtfRefine / TomoPolish job's
    refinement's), or None."""
    j = project.job(job)
    if j.type == "TomoHandPick" and j.status != "finished":     # (reopened: its models are on the page, not the old table)
        return None
    if j.type in PICK_TABLES and os.path.isdir(os.path.join(j.path, PICK_TABLES[j.type])):
        return j, PICK_TABLES[j.type]
    if j.type in ("TomoCtfRefine", "TomoPolish") and j.params.get("stacks"):
        return pick_table(project, int(j.params["stacks"]))
    return None


def _pick_kind(project, j) -> str | None:
    pt = pick_table(project, j)
    if pt is None:
        return None
    return "picks" if pt[0].type in PICK_JOB_TYPES else {"TomoExtract": "particles"}.get(pt[0].type, "refined")


def _diameter(project: Project, job) -> float | None:
    """The particle diameter (Å) a job's picks are drawn at: its own setting or its lineage's."""
    for n in project.lineage(job):
        jj = project.job(n)
        for k in ("diameter_a", "particle_diameter_a"):
            v = jj.params.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        if jj.type == "TomoPick":
            p = jj.params
            if p.get("mode") == "spheres":
                return float(p.get("spacing_a") or 60.0)
            if p.get("mode") == "annotations":
                return float(p.get("spacing_a") or 60.0)
    return None


def picks(project: Project, job, ts: int) -> dict:
    """The 3D picks / particles of one series: position (Å, alignment frame), score, kept, orientation (the
    particle's z axis in the tomogram, from the subtomogram and particle angles: Ms Mp e_z), half set, sphere, uid;
    the threshold (TomoPick), the diameter."""
    from .tomo_pick import matrices
    j = project.job(job)
    pt = pick_table(project, j)
    if pt is None:
        lr = _live_rows(project, j, tilt_set(project, j)[1])
        if lr is None:
            return dict(n=0)
        pj, z = j, dict(lr[1])                         # (a running job: the finished series' rows so far)
    else:
        pj, name = pt
        z = project.table(pj, name).read()
    mv = np.asarray(z.pop("movie"), np.int64)
    k = mv == ts
    c = {key: np.asarray(v)[k] for key, v in z.items()}
    n = int(k.sum())
    out = dict(n=n, job=pj.name, kind=_pick_kind(project, j), diameter_a=_diameter(project, pj),
               xyz=np.round(np.c_[c["x_a"], c["y_a"], c["z_a"]], 1) if n else [],
               uid=[str(int(u)) for u in c.get("uid", np.zeros(n, np.int64))])
    for key in ("score", "fit"):
        if key in c and np.isfinite(np.asarray(c[key], np.float64)).any():
            out["score"] = np.round(np.asarray(c[key], np.float64), 4)
            break
    out["keep"] = np.asarray(c.get("keep", np.ones(n, bool)), bool).astype(int)
    for key, dst in (("subset", "half"), ("sphere", "sphere"), ("n_frames", "frames")):
        if key in c:
            out[dst] = np.asarray(c[key]).astype(int)
    if all(x in c for x in ("rot", "tilt", "psi")) and n:
        Mp = matrices(np.c_[c["rot"], c["tilt"], c["psi"]])
        Ms = matrices(np.c_[c["sub_rot"], c["sub_tilt"], c["sub_psi"]]) if "sub_rot" in c else np.eye(3)[None]
        M = Ms @ Mp
        out["axis"] = np.round(M[:, :, 2], 3)
        out["angles"] = np.round(np.c_[c["rot"], c["tilt"], c["psi"]], 1)
        if "sub_rot" in c:
            out["sub_angles"] = np.round(np.c_[c["sub_rot"], c["sub_tilt"], c["sub_psi"]], 1)
    if pj.type == "TomoPick":
        summ = project.summary_of(pj) or {}
        if pt is None:                                 # (running: its rows so far in the live file)
            summ = dict(series=[r for r in lr[0].get("rows", {}).values() if r])
        name = _series_name(project, pj, ts)
        per = next((p for p in summ.get("series", []) if p.get("name") == name), None)
        if per is None and pt is not None:             # (the summary lists the first 50 series: the series' own record)
            per = tilt_set(project, pj)[1].series[ts].get("pick_stats")
        per = per or {}
        out["threshold"] = per.get("threshold")
        out["mode"] = pj.params.get("mode")
        out["can_rethreshold"] = pt is not None and pj.params.get("mode") not in ("star", "annotations")
        try:
            from .tomo_pick import load_spheres
            sp = load_spheres(project, pj).get(ts)
            if sp is not None:
                out["spheres"] = dict(xyz=np.round(np.c_[sp["x_a"], sp["y_a"], sp["z_a"]], 1),
                                      radius_a=np.round(sp["radius_a"], 1), keep=np.asarray(sp["keep"], bool).astype(int))
        except (OSError, KeyError, ValueError):
            pass
    if pj.type in ("TomoRefine3D", "TomoReconstructParticle"):
        try:
            from .tomo_refine import read_poses
            ps = read_poses(project, pj)
            m = ps["ts"] == ts
            out["origin_a"] = np.round(np.c_[ps["origin_x_a"][m], ps["origin_y_a"][m], ps["origin_z_a"][m]], 2)
        except (OSError, KeyError, ValueError):
            pass
    return _clean(out)


def _series_name(project, job, ts):
    _, s = tilt_set(project, job)
    return s.series[ts]["name"]


def extraction_of(project: Project, job):
    """The TomoExtract job whose stacks a job's particles are in (the job itself, or its refinement's extraction)."""
    j = project.job(job)
    if j.type == "TomoExtract":
        return j
    if j.type in ("TomoRefine3D", "TomoReconstructParticle", "TomoCtfRefine", "TomoPolish"):
        ref = j.params.get("extract") or j.params.get("stacks")
        if ref:
            return extraction_of(project, int(ref))
    return None


def stacks_gone(ex) -> str:
    """Why an extraction's stacks cannot be shown ('' when they are there): purged (data cleared) or missing."""
    if ex.params.get("purged"):
        return ("the particle stacks of this extraction were cleared (" + str(ex.params.get("purged_note") or "purged")
                + "): Run again to remake them")
    if not any(os.path.isdir(os.path.join(ex.data_path, d)) for d in ("Stacks", "Subtomograms")):
        if getattr(ex, "status", "") in ("running", "queued", "waiting"):
            return ""                                  # (not written yet: the page says no particles yet)
        return "the particle stacks of this extraction are not on disk: Run again to remake them"
    return ""


def _stack_file(ex, layout: str, name: str, number: int, gen: int) -> str:
    """A particle row's stack file, or a sentence when it is not there (a generation removed after a newer pass, or
    the job writing it): never the raw path as the page's error."""
    from .tomo_extract import stack_name
    f = os.path.join(ex.data_path, stack_name(layout, name, number, gen))
    if os.path.exists(f):
        return f
    raise ValueError(_stack_missing(ex, name))


def _stack_missing(ex, name: str) -> str:
    if getattr(ex, "status", "") in ("running", "queued", "waiting"):
        return f"the particle images of {name} are not written yet (the job is running)"
    return f"the particle images of {name} are not on disk (cleared, or the job was run again): open the view again, or Run again"


def _read_stack(ex, name: str, f: str, frames) -> tuple:
    """(apix, images at frames) of a stack file; a file removed between the check and the read (an old generation
    dropped by a newer pass: drop_old_generations) is the same sentence as one not there."""
    import mrcfile
    try:
        with mrcfile.mmap(f, permissive=True, mode="r") as mm:
            return float(mm.voxel_size.x) or 1.0, [np.asarray(mm.data[int(k)], np.float32) for k in frames]
    except FileNotFoundError:
        raise ValueError(_stack_missing(ex, name)) from None


def particle_png(project: Project, job, uid: int, n: int = 12, lowpass_a: float = 20.0) -> bytes:
    """A particle's tilt images (its extracted stack: up to n, the lowest tilts first, in angle order), low-passed,
    in a row: what the 3D jobs see of it."""
    from .plots_preprocess import display_blur
    ex = extraction_of(project, job)
    if ex is None:
        raise ValueError("no extracted stacks for these particles")
    if stacks_gone(ex):
        raise FileNotFoundError(stacks_gone(ex))
    with _tables_read(project, ex):
        p = project.table(ex, "particles").read()
        t = _with_cols(project.table(ex, "ptilts").read())
    if "uid" not in p:
        raise ValueError(_no_particles(project, ex))
    k = np.flatnonzero(np.asarray(p["uid"], np.int64) == int(uid))
    if not len(k):
        raise KeyError(f"particle {uid} is not in {ex.name}")
    i = int(k[0])
    ts = int(p["movie"][i])
    _, s = tilt_set(project, ex)
    name = s.series[ts]["name"]
    layout = ex.params.get("layout", "series")
    m = np.flatnonzero(np.asarray(t["uid"], np.int64) == int(uid))
    if not len(m):
        raise ValueError(f"no tilt images of particle {uid} written yet")
    f = _stack_file(ex, layout, name, int(p["number"][i]), int(p["gen"][i]) if "gen" in p else 0)
    tu = np.asarray(t["tilt_uid"], np.int64)[m]
    frame = np.asarray(t["frame"], np.int64)[m]
    tuid = np.asarray(s.tilts["tilt_uid"], np.int64)
    ang = np.array([float(s.tilts["tilt_deg"][np.flatnonzero(tuid == u)[0]]) if (tuid == u).any() else 0.0 for u in tu])
    sel = np.argsort(np.abs(ang))[:n]
    sel = sel[np.argsort(ang[sel])]
    first = int(p["first"][i]) if layout != "relion" else 0
    apix, ims = _read_stack(ex, name, f, [first + int(frame[q]) for q in sel])
    tiles = []
    for im in ims:
        im = display_blur(im, apix, lowpass_a)
        lo, hi = np.percentile(im, [1, 99])
        tiles.append(np.clip((im - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8))
    if not tiles:
        raise ValueError("no tilt images")
    b = tiles[0].shape[0]
    gap = np.full((b, 2), 0, np.uint8)
    row = np.concatenate(sum(([x, gap] for x in tiles), [])[:-1], 1)
    from PIL import Image, ImageDraw
    im = Image.fromarray(row).convert("RGB")
    d = ImageDraw.Draw(im)
    for q, a in enumerate(ang[sel]):
        d.text((q * (b + 2) + 3, 2), f"{a:+.0f}°", fill=(250, 178, 25))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# the columns of an extraction's ptilts table its readers use: present (empty) also while nothing is written yet - a
# running TomoExtract with no series done, or one whose series is not cut yet, is "no particles yet", not a KeyError
PTILT_COLS = {"uid": np.int64, "tilt_uid": np.int64, "frame": np.int64, "defocus_u": np.float32, "defocus_v": np.float32,
              "depth_a": np.float32, "pre_exposure": np.float32}
NO_PARTICLES = "no particles extracted for this series yet"


def _with_cols(t: dict) -> dict:
    n = len(t.get("movie", t.get("ts", [])))
    for k, dt in PTILT_COLS.items():
        if k not in t:
            t[k] = np.zeros(n, dt) if n == 0 else np.full(n, -1 if np.issubdtype(dt, np.integer) else np.nan, dt)
    return t


BUSY = "the extraction is writing its tables: try again in a moment"


class _TablesRead:
    """The extraction's tables read together (TomoExtract writes particles, ptilts and the series under an exclusive
    lock, after every stack file of the pass is closed: rows read under the shared lock name stacks that are written).
    Never waited for long - a dashboard thread is not held while the job writes: a few non-blocking tries (~0.25 s),
    then ValueError(BUSY). No data folder yet: nothing written, no lock taken (and a reader makes no folder)."""

    def __init__(self, ex):
        self.ex, self.cm = ex, None

    def __enter__(self):
        from .tomo_extract import job_lock
        if not os.path.isdir(getattr(self.ex, "data_path", "") or ""):
            return None
        for k in range(5):
            cm = job_lock(self.ex, "tables", exclusive=False, blocking=False)
            got = cm.__enter__()
            if got is not False:
                self.cm = cm
                return got
            cm.__exit__(None, None, None)
            time.sleep(0.05)
        raise ValueError(BUSY)

    def __exit__(self, *a):
        if self.cm is not None:
            self.cm.__exit__(*a)
        return False


def _tables_read(project: Project, ex):
    return _TablesRead(ex)


@functools.lru_cache(maxsize=8)
def _ptilts(root: str, job_id: int, mt: float):
    p = Project(root)
    try:
        lock = _tables_read(p, p.job(job_id))
    except Exception:                          # (the job not found here: read unlocked)
        import contextlib
        lock = contextlib.nullcontext()
    with lock:
        t = _with_cols(p.table(job_id, "ptilts").read())
    t["ts"] = np.asarray(t.pop("movie"), np.int32)
    return t


def _no_particles(project: Project, ex) -> str:
    """The note for a series with no particle rows: while the extraction runs, they may still come."""
    running = getattr(ex, "status", "") in ("running", "queued", "waiting")
    return NO_PARTICLES + (" (the job is running)" if running else "")


def extract_tilts(project: Project, job, ts: int) -> dict:
    """Per tilt of a series, what the extraction cut there: particles seen, their defocus (mean, 5 / 95 %), depth
    spread, pre-exposure; and a sample of (depth, defocus) per tilt for the page's scatter."""
    ex = extraction_of(project, job)
    if ex is None:
        raise ValueError("no extracted particles")
    t = _ptilts(project.root, ex.id, _mtime(os.path.join(ex.path, "ptilts", "index.json")))
    m = t["ts"] == ts
    tu = np.asarray(t["tilt_uid"], np.int64)[m]
    df = 0.5 * (np.asarray(t["defocus_u"], np.float64)[m] + np.asarray(t["defocus_v"], np.float64)[m])
    dep = np.asarray(t["depth_a"], np.float64)[m]
    pre = np.asarray(t["pre_exposure"], np.float64)[m]
    _, s = tilt_set(project, ex)
    r = s.rows(ts)
    uids = np.asarray(s.tilts["tilt_uid"], np.int64)[r]
    tilt = np.asarray(s.tilts["tilt_deg"], np.float64)[r]
    rng = np.random.default_rng(0)
    out = []
    for u, a in zip(uids, tilt):
        k = tu == u
        if not k.any():
            continue
        idx = np.flatnonzero(k)
        smp = rng.choice(idx, min(len(idx), 600), replace=False)
        out.append(dict(tilt_uid=str(int(u)), tilt_deg=a, particles=int(k.sum()), defocus_mean=df[k].mean(),
                        defocus_p5=np.percentile(df[k], 5), defocus_p95=np.percentile(df[k], 95),
                        depth_p5=np.percentile(dep[k], 5), depth_p95=np.percentile(dep[k], 95),
                        pre_exposure=float(np.median(pre[k])),
                        sample=dict(depth=np.round(dep[smp], 0), defocus=np.round(df[smp], 0))))
    out.sort(key=lambda x: x["tilt_deg"])
    why = left_out(project, ex, s, ts)
    gone = [dict(tilt_deg=a, why=w) for a, w in sorted(zip(tilt, why), key=lambda x: x[0]) if w]
    return _clean(dict(job=ex.name, series=s.series[ts]["name"], tilts=out, apix=(project.summary_of(ex) or {}).get("apix"),
                       gone=stacks_gone(ex), left_out=gone, note=None if out else _no_particles(project, ex)))


def gallery_png(project: Project, job, ts: int, tilt_uid: int, n: int = 24, lowpass_a: float = 20.0,
                seed: int = 0) -> bytes:
    """n particles' images at one tilt (random, the same ones for every tilt of a seed), low-passed, in a grid."""
    from .plots_preprocess import display_blur
    ex = extraction_of(project, job)
    if ex is None:
        raise ValueError("no extracted particles")
    if stacks_gone(ex):
        raise FileNotFoundError(stacks_gone(ex))
    t = _ptilts(project.root, ex.id, _mtime(os.path.join(ex.path, "ptilts", "index.json")))
    with _tables_read(project, ex):
        p = project.table(ex, "particles").read()
    pm = np.flatnonzero(np.asarray(p["movie"]) == ts) if "movie" in p else np.zeros(0, np.int64)
    if not len(pm) or not (t["ts"] == ts).any():
        raise ValueError(_no_particles(project, ex))
    rng = np.random.default_rng(seed)
    pick = rng.choice(pm, min(len(pm), 4 * n), replace=False) if len(pm) else pm
    m = (t["ts"] == ts) & (np.asarray(t["tilt_uid"], np.int64) == int(tilt_uid))
    seen = {int(u): int(fr) for u, fr in zip(np.asarray(t["uid"], np.int64)[m], np.asarray(t["frame"], np.int64)[m])}
    _, s = tilt_set(project, ex)
    name = s.series[ts]["name"]
    layout = ex.params.get("layout", "series")
    tiles, why = [], ""
    for i in pick:
        u = int(p["uid"][i])
        if u not in seen:
            continue
        try:
            f = _stack_file(ex, layout, name, int(p["number"][i]), int(p["gen"][i]) if "gen" in p else 0)
        except ValueError as e:
            why = str(e)                                # (a missing file: the others still shown)
            continue
        first = int(p["first"][i]) if layout != "relion" else 0
        try:
            apix, (im,) = _read_stack(ex, name, f, [first + seen[u]])
        except ValueError as e:
            why = str(e)
            continue
        im = display_blur(im, apix, lowpass_a)
        lo, hi = np.percentile(im, [1, 99])
        tiles.append(np.clip((im - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8))
        if len(tiles) >= n:
            break
    if not tiles:
        raise ValueError(why or "no particle is seen in this tilt")
    b = tiles[0].shape[0]
    cols = int(math.ceil(math.sqrt(len(tiles) * 1.5)))
    rows = int(math.ceil(len(tiles) / cols))
    g = np.zeros((rows * (b + 2) - 2, cols * (b + 2) - 2), np.uint8)
    for k, x in enumerate(tiles):
        rr, cc = divmod(k, cols)
        g[rr * (b + 2):rr * (b + 2) + b, cc * (b + 2):cc * (b + 2) + b] = x
    return _png_bytes(g)


def rethreshold(project: Project, job, threshold: float, label: str = ""):
    """A new TomoPick job keeping the candidates at or above `threshold` (tomo_pick.rethreshold)."""
    from .tomo_pick import rethreshold as rt
    j = project.job(job)
    if j.type != "TomoPick":
        raise ValueError(f"{j.name} is not a TomoPick job")
    if j.params.get("mode") in ("star", "annotations"):
        raise ValueError("RELION picks have no scores to threshold")
    return rt(project, j, float(threshold), label)


def histogram(project: Project, job, ts: int | None = None, bins: int = 60) -> dict:
    """Score histogram of a job's picks (one series or all): kept and not."""
    pt = pick_table(project, job)
    if pt is None:
        return {}
    z = project.table(pt[0], pt[1]).read()
    sc = np.asarray(z.get("score", z.get("fit", [])), np.float64)
    if not len(sc):
        return {}
    keep = np.asarray(z.get("keep", np.ones(len(sc), bool)), bool)
    if ts is not None:
        m = np.asarray(z["movie"]) == ts
        sc, keep = sc[m], keep[m]
    ok = np.isfinite(sc)
    if not ok.any():
        return {}
    lo, hi = np.percentile(sc[ok], [0.2, 99.8])
    if hi <= lo:
        hi = lo + 1e-6
    edges = np.linspace(lo, hi, bins + 1)
    return _clean(dict(edges=np.round(edges, 5), kept=np.histogram(np.clip(sc[ok & keep], lo, hi), edges)[0],
                       other=np.histogram(np.clip(sc[ok & ~keep], lo, hi), edges)[0]))


# ------------------------------------------------------------------------------------------------ preview worker
_done: dict = {}


def warm(project: Project, budget_s: float = 4.0, max_jobs: int = 6) -> int:
    """The dashboard's preview worker: tilt-image previews of the newest finished tilt-series jobs and the view
    volumes of the newest tomograms, for at most budget_s seconds. Remembers what it finished per job (by the job's
    catalog row) so a pass with nothing to do costs a catalog read."""
    t0, n = time.time(), 0
    try:
        jobs = project.jobs()
    except Exception:                                 # noqa: BLE001 - no catalog yet
        return 0
    running = jobs["type"].isin(LIVE_TYPES) & (jobs["status"] == "running")      # (their series done so far)
    rows = jobs[(jobs["type"].isin(TOMO_TYPES) & (jobs["status"] == "finished")) | running]
    rows = rows.sort_values(["status", "id"], ascending=[False, False])          # (running first, then newest)
    for r in list(rows.itertuples())[:max_jobs]:
        key = (project.root, int(r.id))
        token = float(r.updated)
        if r.status == "running":
            lp = _live_file(project.job(int(r.id)))
            if not lp:
                continue
            token = (token, _mtime(lp))
        if _done.get(key) == token:
            continue
        left = False
        try:
            if r.type == "TomoReconstruct":
                _, s = tilt_set(project, int(r.id))
                for ser in s.series:
                    t = ser.get("tomogram")
                    if t and t.get("path") and os.path.exists(project.abs(t["path"])):
                        if time.time() - t0 > budget_s:
                            return n
                        base = _tomo_cache(project, project.abs(t["path"]))
                        if not os.path.exists(base + ".u8.npy"):
                            view_volume(project, t["path"])
                            n += 1
            elif r.type in TILT_TYPES:
                _, s = tilt_set(project, int(r.id))
                for i in range(len(s.series)):
                    state, done = _series_state(s, i)          # (a running job: the tilts it has made so far)
                    for k, row in enumerate(s.rows(i)):
                        if time.time() - t0 > budget_s:
                            return n
                        if state != "done" and k >= done and r.type in PER_TILT:
                            continue
                        p = s.file(project, i, "micrograph", int(row))
                        if not p or not os.path.exists(p):
                            continue
                        c = os.path.join(_cache_dir(project, int(r.id), p, "TiltPreview"), _key(p))
                        if not os.path.exists(c + ".png"):
                            tilt_png(project, int(r.id), i, int(row))
                            n += 1
                        if state == "done" and not os.path.exists(c + ".stats.json"):   # (broken-tilt checks)
                            _tilt_stats(project, _tilts_job(project, int(r.id)), p)
                            n += 1
        except Exception:                             # noqa: BLE001 - the page tries again itself
            left = True
        if not left:
            _done[key] = token
    return n
