# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle sources of the particle-level jobs: a job's particles and their stacks, duplicates, the Session of a 2D / 3D
job, contrast, the shared result tables, a refinement's poses and halves by place. Moved from jobs.py;
celeris.jobs re-exports every name.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .jobrules import LIVE_REFINE, PICK2D_JOB_TYPES
from .maputil import read_mrc
from .project import PARTICLE_JOBS, Job, Project, has_classes, particle_uids


# ------------------------------------------------------------------------------------------ particle sources
def particle_source(project: Project, ref, reset=(), tilt_images: int = 1):
    """The particles a job works on: an Extract job's, or a Select / Class2D job's (their uids, in the Extract job
    they descend from). Returns a source whose parts carry celUid / celMovie. reset: optics families dropped from the
    chain (export.job_source). Tomography particles (a tilt-stack job, or a Select / Class2D of one): one 2D image per
    particle, its tilt_images tilts nearest 0 deg (tomo_class2d.TomoSource)."""
    from .export import job_source
    job = project.job(ref)
    from .tomo_class2d import is_tomo, tomo_source
    if is_tomo(project, job):           # tilt-stack particles: one 2D image each (tomo_class2d.TomoSource)
        return tomo_source(project, job, tilt_images=tilt_images)
    if job.type in PARTICLE_JOBS:
        src = job_source(job.path, reset=reset)
        src.path = f"{project.root}#{job.id:03d}"
        return src
    try:                    # the extraction of the images it holds (not of another input: a poses job's extraction)
        from .jobinputs import images_of
        im = images_of(project, job)
        ex = im if im.type in PARTICLE_JOBS else project.ancestor(im, PARTICLE_JOBS)
    except (ValueError, KeyError):
        ex = project.ancestor(job, PARTICLE_JOBS)
    if job.type == "Select":
        uids = project.selected_uids(job)
    else:                   # (a SymExpand job: every copy of a particle is the same image)
        uids = np.unique(project.table(job, "particles").read(["uid"])["uid"])
    src = job_source(ex.path, uids=uids, reset=reset)
    src.path = f"{project.root}#{ex.id:03d}#{job.id:03d}"    # by number: a renamed job keeps its saved 2D results
    return src


def rows_by(key, order=None) -> tuple[np.ndarray, list]:
    """(the values of key in np.unique order, per value its rows): one sort for all values, where a scan of every
    row per value (`key == v` in a loop over np.unique(key)) cost values x rows. Rows of a value are in rising order,
    as np.flatnonzero(key == v) gives them; with order (a permutation of the rows) in that order's sequence, as
    order[key[order] == v]."""
    key = np.asarray(key)
    o = np.argsort(key, kind="stable") if order is None else np.asarray(order)[np.argsort(key[order], kind="stable")]
    if not len(o):
        return key[:0], []
    u, first = np.unique(key[o], return_index=True)
    return u, np.split(o, first[1:])


def lookup(keys, values, x, default) -> np.ndarray:
    """values[i] where x equals keys[i] (keys: no value twice), default where no key does - a dict lookup per row of x
    as one sorted search. The result has values' dtype."""
    keys, values, x = np.asarray(keys), np.asarray(values), np.asarray(x)
    if not len(keys):
        return np.full(len(x), default, values.dtype)
    o = np.argsort(keys, kind="stable")
    pos = np.searchsorted(keys[o], x).clip(0, len(o) - 1)
    return np.where(keys[o[pos]] == x, values[o[pos]], default).astype(values.dtype)


def match_rows(uid_t, copy_t, uid_q, copy_q=None) -> np.ndarray:
    """Rows of a table (uid_t, copy_t) holding each queried particle (uid_q, copy_q); -1 where none. copy: the
    symmetry-expansion index of a Subtract (or Class3D) job's copies (None: not expanded). A table without copies
    holds the one value of every copy of its particles (matched on uid only); a query without copies takes the
    particle's lowest copy in the table (copy 0, unless the table was filtered, e.g. to a Class3D class)."""
    uid_t, uid_q = np.asarray(uid_t, np.int64), np.asarray(uid_q, np.int64)
    if copy_t is None or copy_q is None:
        o = np.argsort(uid_t, kind="stable") if copy_t is None else np.lexsort((np.asarray(copy_t, np.int64), uid_t))
        pos = np.searchsorted(uid_t[o], uid_q).clip(0, max(len(o) - 1, 0))
        if not len(o):
            return np.full(len(uid_q), -1, np.int64)
        return np.where(uid_t[o[pos]] == uid_q, o[pos], -1)
    import pandas as pd
    idx = pd.MultiIndex.from_arrays([uid_t, np.asarray(copy_t, np.int64)])
    return np.asarray(idx.get_indexer(pd.MultiIndex.from_arrays([uid_q, np.asarray(copy_q, np.int64)])), np.int64)


def template_match_uids(project: Project, t: dict, have: np.ndarray) -> np.ndarray:
    """The uids of a TemplateMatch particles table's rows as an Extract of its picks has them (have: that
    extraction's uids). Jobs made by older versions stored uids hashed from the float64 search positions; the picks
    table holds float32 ones, which an Extract hashes, and the two differ at 0.05 Å rounding edges (1.35 Å/px: 38 %
    of picks, 0.83: 10 %), so those particles had no pose in a Reconstruct / Refine3D at these poses.
    A row whose stored uid the extraction lacks takes the hash of its float32 centre when the
    extraction has that one; newer jobs store it already."""
    out = np.asarray(t["uid"], np.int64).copy()
    have = np.asarray(have, np.int64)
    miss = np.flatnonzero(~np.isin(out, have))
    if not len(miss):
        return out
    mv = np.asarray(t["movie"], np.int64)[miss]
    fp = project.movies().set_index("id")["fingerprint"]
    xy = np.stack([np.asarray(t["x_a"], np.float32)[miss], np.asarray(t["y_a"], np.float32)[miss]], 1)
    new = np.empty(len(miss), np.int64)
    for m in np.unique(mv):
        k = mv == m
        new[k] = particle_uids(fp.loc[int(m)], xy[k])
    ok = np.isin(new, have)
    out[miss[ok]] = new[ok]
    return out


def _centres(project: Project, particle_job, uids: np.ndarray, copies: np.ndarray | None = None) -> np.ndarray:
    """Box centres (n, 2) in A of these particles in a particle job (by uid, and copy for a symmetry-expanded
    Subtract job; a Select job: its extraction's)."""
    pj = project.job(particle_job)
    if pj.type not in PARTICLE_JOBS and pj.type != "TemplateMatch":     # TemplateMatch: its picks' centres
        pj = project.ancestor(pj, PARTICLE_JOBS)
    tab = project.table(pj, "particles")
    t = tab.read(["uid", "x_a", "y_a"] + (["copy"] if "copy" in tab.columns else []))
    row = match_rows(t["uid"], t.get("copy"), uids, copies)
    if (row < 0).any():
        raise ValueError(f"{pj.name} lacks some of the particles")
    return np.stack([t["x_a"][row], t["y_a"][row]], 1).astype(np.float64)



def polish_track_offsets(project: Project, particle_job, uids: np.ndarray, copies: np.ndarray | None = None,
                         poses_on=None) -> np.ndarray | None:
    """Polish jobs made by older versions (params without centres = "refined") recorded each box centre as the refined
    centre plus the particle's track mean, while the polished image holds the particle at the refined centre (the frames
    were moved back along the whole track): at poses found on other images (poses_on: the particle job the poses' shifts
    are relative to) the particle sat off by the track mean (0.71 A rms on beta-gal bgal24; Polish at a Refine3D's
    poses: mean FSC 3.58-2.86 A 0.198, 0.330 at the refined centres). Returns recorded - refined centres (n, 2) A to
    take off particle_job's centres (zero rows: particles its refinement lacks), or None: not such a Polish's particles,
    poses found on them, or its refinement gone. Newer Polish jobs record the refined centres (polish.CENTRES)."""
    pj = project.job(particle_job)
    P = pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)
    if P is None or P.type != "Polish" or P.params.get("centres") == "refined":
        return None
    if poses_on is not None:
        q = project.job(poses_on)
        Q = q if q.type in PARTICLE_JOBS or q.type == "TemplateMatch" else project.ancestor(q, PARTICLE_JOBS)
        if Q is not None and Q.id == P.id:          # poses found on these images: recorded centres, as they were
            return None
    uids = np.asarray(uids, np.int64)
    try:
        r = refinement_poses(project, project.job(P.params["refine"]), int(P.params.get("cls") or 0))
        ru = np.asarray(r["uid"], np.int64)
        o = np.argsort(ru)
        pos = np.searchsorted(ru[o], uids).clip(0, max(len(ru) - 1, 0))
        ok = ru[o[pos]] == uids if len(ru) else np.zeros(len(uids), bool)
        sh = np.zeros((len(uids), 2))
        sh[ok] = np.stack([np.asarray(r["shift_x_a"], np.float64), np.asarray(r["shift_y_a"], np.float64)], 1)[o[pos[ok]]]
        cut = np.zeros((len(uids), 2))
        cut[ok] = _centres(project, P.params["particles"], uids[ok]) + sh[ok]      # where its frames were cut
        rec = _centres(project, P, uids, copies)
    except (KeyError, ValueError, OSError):
        return None
    off = np.where(ok[:, None], rec - cut, 0.0)
    return off if np.abs(off).max(initial=0.0) > 1e-4 else None

def duplicates_warning(n_dup: int, n_kept: int, dist: float) -> list[str]:
    """A warning when many particles went as duplicates: the picks may be too dense (T20S picked at 120 A with narrow spacing:
    10,963 removed, 3.87 A reported, FSC 0.5 to the deposited map 42-59 A; at 150 A with default spacing the map was right)."""
    if n_dup < 0.25 * (n_dup + n_kept):
        return []
    return [f"{n_dup:,} of {n_dup + n_kept:,} particles were duplicates (centres < {dist:.0f} A apart): the picks may be too "
            "dense, and the reported resolution can look fine on a wrong map. Check the map against a known one, or pick "
            "again with a larger diameter or spacing"]


START_AGREE_MIN = 0.85     # InitialModel start_check: the two routes' maps (aligned, either hand) correlate less: a
                           # warning. EMPIAR panel, one route wrong each time: 10028 0.64 / 0.58, 10216 (near-spherical)
                           # 0.82 / 0.79; two right maps not yet measured on the panel


def start_check_warning(rec) -> str | None:
    """InitialModel start_check's warning: the 2D-class route and the particle route gave different maps."""
    if not rec or rec.get("map_agreement") is None or rec["map_agreement"] >= START_AGREE_MIN:
        return None
    other = "particles alone" if rec.get("chosen") == "classes" else "2D classes"
    return (f"the map from the 2D classes and the map from the particles alone differ (correlation "
            f"{rec['map_agreement']:.2f} after alignment, either hand): one of them is wrong. The {rec.get('chosen')} "
            f"route's was kept, as the particles fit it better (cross-validated fit {rec.get('fit_classes')} classes, "
            f"{rec.get('fit_particles')} particles); a run from the {other} gives the other. Compare both with "
            f"what is known about the particle, and check the 2D class choice (centred classes, every view)")


def class_check(project: Project, job: Job, summ: dict, map_file: str, dev=None, log=print, refined: bool = False):
    """mapcheck.for_job on a finished 3D job's map (map_file in its folder): summary key class_check, and its warning
    first in the summary's warnings (a wrong map that the half-set FSC cannot show; refined: a refinement's map,
    mapcheck.verdict's stricter rule)."""
    from . import mapcheck
    try:
        f = job.find(map_file)
        if f is None:
            return
        v, apix = read_mrc(f)
        out = mapcheck.for_job(project, job, v, apix, log=log, dev=dev,
                               sym=str(summ.get("sym") or job.params.get("sym") or "C1"), refined=refined)
    except Exception as e:                       # noqa: BLE001 - a check never fails the job
        log(f"[check] the map was not compared with the 2D classes ({type(e).__name__}: {e})")
        return
    if not out:
        return
    w = out.pop("warning", None)
    summ["class_check"] = out
    if w:
        summ["warnings"] = [w] + list(summ.get("warnings") or [])
    elif out.get("not_measurable"):              # abstained: said as a note (lower severity), never silent
        from .diagnostics import NOTE
        summ["warnings"] = list(summ.get("warnings") or []) + [NOTE + out["not_measurable"]]


PICK_ANCESTORS = PICK2D_JOB_TYPES     # the picks job a particle job's duplicate distance comes from


_TM_DEPTHS: dict = {}       # TemplateMatch job (its folder, its tables' stamps) -> (uids, depths A, depth_sep A)


def _template_match_depths(project: Project, tm) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(sorted uids, depths, depth_sep) of a TemplateMatch's KEPT picks (its picks table holds every candidate), by the
    uid an Extract of them has (the float32 picks centre's hash; also the particles table's stored uid where its rows
    are the kept picks' - older jobs hashed float64 centres); a uid with two depths gets NaN. None: no depths (no
    defocus_offset column, depth_sep_frac 0). Read once per job and kept while its tables are unchanged (re-centring
    asks per micrograph)."""
    sep = float(tm.params.get("depth_sep_frac", 0.6) or 0) * float(tm.params.get("diameter_a") or 0)
    if not sep > 0:
        return None

    def stamp(name):                                         # (a stat, no index read: asked per micrograph)
        try:
            st = os.stat(os.path.join(tm.path, name, "index.json"))
        except OSError:
            return None
        return st.st_ino, st.st_mtime_ns, st.st_size
    key = (os.path.realpath(tm.path), stamp("picks"), stamp("particles"), sep)
    if key in _TM_DEPTHS:
        return _TM_DEPTHS[key]
    ptab, qtab = project.table(tm, "picks"), project.table(tm, "particles")
    have = ptab.columns
    out = None
    if "defocus_offset" in have:
        pk = ptab.read([c for c in ("x_a", "y_a", "defocus_offset", "keep") if c in have])
        k = np.asarray(pk["keep"], bool) if "keep" in pk else np.ones(len(pk["x_a"]), bool)
        mv = np.asarray(pk["movie"], np.int64)[k]
        xy = np.stack([np.asarray(pk["x_a"], np.float32)[k], np.asarray(pk["y_a"], np.float32)[k]], 1)
        dz = np.asarray(pk["defocus_offset"], np.float64)[k]
        tu = np.empty(len(dz), np.int64)
        if len(dz):
            fp = project.movies().set_index("id")["fingerprint"]
            for m in np.unique(mv):
                s_ = mv == m
                tu[s_] = particle_uids(fp.loc[int(m)], xy[s_])
        us, ds = [tu], [dz]
        if "uid" in qtab.columns:                    # (the two tables' rows written together: every candidate, or
            t = qtab.read(["uid", "x_a", "y_a"])     # the kept ones)
            tq = (np.asarray(t["movie"], np.int64), np.asarray(t["x_a"], np.float32), np.asarray(t["y_a"], np.float32))
            every = (np.asarray(pk["movie"], np.int64), np.asarray(pk["x_a"], np.float32),
                     np.asarray(pk["y_a"], np.float32))
            for ref, sel in ((every, k), ((mv, xy[:, 0], xy[:, 1]), slice(None))):
                if len(tq[0]) == len(ref[0]) and all(np.array_equal(x, y) for x, y in zip(tq, ref)):
                    us.append(np.asarray(t["uid"], np.int64)[sel])
                    ds.append(dz)
                    break
        u, d = np.concatenate(us), np.concatenate(ds)
        out = (u, d, sep)
        if len(u):
            o = np.lexsort((d, u))
            u, d = u[o], d[o]
            first = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
            lo, hi = np.minimum.reduceat(d, first), np.maximum.reduceat(d, first)
            out = (u[first], np.where(lo == hi, lo, np.nan), sep)
    if len(_TM_DEPTHS) > 16:
        _TM_DEPTHS.clear()
    _TM_DEPTHS[key] = out
    return out


def pick_depths(project: Project, particle_job, uid) -> tuple[np.ndarray, np.ndarray] | None:
    """(depth, depth_sep) per particle (A) for the duplicate rule when particles were picked by TemplateMatch
    (single-image template matching: a pick's defocus offset, > 0 lower in the ice; depth_sep its depth_sep_frac x
    diameter): looked up by uid among the KEPT picks of every TemplateMatch in the particle job's history (particle_job
    may be a list: a join's inputs), so each joined part takes its own picker's depths. NaN (judged in the image) for a
    uid no TemplateMatch there picked, or picked by two with other depths; None when no particle has a depth (other
    pickers) or the depths cannot be read. unique_points / near_duplicates then call two particles close in the image
    one particle unless their centres with their depths are depth_sep or more apart in 3D - TemplateMatch's own rule
    (final_picks): picks overlapping in the image far apart in depth (two ribosomes stacked in a lamella) are no
    duplicates; picks closer than that stay duplicates as in the image (a pair the image rule drops and the picker's
    3D rule would too is dropped, whichever version of TemplateMatch picked it)."""
    if project is None or particle_job is None:
        return None
    try:
        jobs = particle_job if isinstance(particle_job, (list, tuple)) else [particle_job]
        tms, seen = [], set()
        for j in jobs:
            j = j if isinstance(j, Job) else project.job(j)      # (a TemplateMatch given: no catalog look at all)
            for name in ([j.name] if j.type == "TemplateMatch" else project.lineage(j)):
                tm = project.job(name)
                if tm.type == "TemplateMatch" and tm.name not in seen:
                    seen.add(tm.name)
                    tms.append(tm)
        uid = np.asarray(uid, np.int64).reshape(-1)
        dz = np.full(len(uid), np.nan)
        sep = np.full(len(uid), np.nan)
        hits = np.zeros(len(uid), np.int64)
        for tm in tms:
            m = _template_match_depths(project, tm)
            if m is None or not len(m[0]):
                continue
            u, d, s = m
            i = np.minimum(np.searchsorted(u, uid), len(u) - 1)
            f = u[i] == uid
            same = f & (hits > 0) & (dz == d[i]) & (sep == s)
            dz = np.where(f & (hits == 0), d[i], np.where(f & ~same, np.nan, dz))
            sep = np.where(f & (hits == 0), s, sep)
            hits += f
        if not np.isfinite(dz).any():
            return None
        return dz, np.where(np.isfinite(dz), sep, np.nan)
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return None


def duplicate_distance(project: Project, particle_job) -> float:
    """Two particles whose aligned centres are closer than this are one particle picked twice: half the picking
    diameter (the particle's short dimension; two distinct particles cannot be that close)."""
    if project.ancestor(particle_job, "SubParticles") is not None:
        return 0.0          # sub-particles: their particles' duplicates were left out there (a particle's sub-particles
                            # are its copies; two particles' first ones close together are no duplicate)
    pick = project.ancestor(particle_job, PICK_ANCESTORS)
    if pick is not None:
        return pick_duplicate_distance(pick.type, pick.params)
    step = _imported_segment_step(project, particle_job)     # imported helical segments overlap on purpose too: their
    if step is not None:                                     # own spacing
        return 0.5 * step
    j = project.job(particle_job)
    ex = j if j.type in PARTICLE_JOBS else project.ancestor(j, PARTICLE_JOBS)
    if ex is not None and ex.type == "Extract":
        from .pipeline import particle_size
        return particle_size(project, ex) / 4
    return float((ex.params if ex is not None else j.params).get("particle_a") or 0) / 4


def pick_duplicate_distance(pick_type: str, params: dict) -> float:
    """duplicate_distance of a picks job's particles from its parameters (A): filament segments half a step (they
    overlap on purpose, a step apart); TemplateMatch half its spacing (its diameter is the longest dimension);
    ImportPicks / MergePicks their min_distance_a when given; else half the picking diameter. ImportPicks judges its own picks by it,
    Extract (_extract_unique, re-centring) and the 3D jobs by duplicate_distance: one rule."""
    if float(params.get("filament_width_a") or 0) > 0:
        return 0.5 * filament_step(params)
    if pick_type == "TemplateMatch":
        return 0.5 * float(params.get("min_dist_frac", 0.4)) * params["diameter_a"]
    if pick_type in ("ImportPicks", "MergePicks") and float(params.get("min_distance_a") or 0) > 0:
        return float(params["min_distance_a"])      # (MergePicks: the distance it merged at, so Extract keeps its picks)
    return 0.5 * params["diameter_a"]


def _imported_segment_step(project: Project, particle_job) -> float | None:
    """Filament segments no picking job describes (imported from RELION): the median distance (A) between neighbours
    along a filament, from their track lengths (0 without them: nothing is called a duplicate). None: not segments."""
    j = project.job(particle_job)
    ex = j if j.type == "Extract" else project.ancestor(j, ("Extract",))
    if ex is None:
        return None
    t = project.table(ex, "particles")
    if "filament_id" not in t.columns:
        return None
    if "track_len_a" not in t.columns:
        return 0.0
    z = t.read(["filament_id", "track_len_a"])
    mv, fil, tr = np.asarray(z["movie"]), np.asarray(z["filament_id"]), np.asarray(z["track_len_a"], np.float64)
    o = np.lexsort((tr, fil, mv))
    d = np.diff(tr[o])[(mv[o][1:] == mv[o][:-1]) & (fil[o][1:] == fil[o][:-1])]
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 0.0


def filament_step(pick_params: dict) -> float:
    """Distance (A) between the segment centres of a filament Pick job (filament_step_a, default half the width)."""
    return float(pick_params.get("filament_step_a") or 0) or 0.5 * float(pick_params["filament_width_a"])


def drop_duplicates(centres: np.ndarray, movie: np.ndarray, fit: np.ndarray, dist: float) -> np.ndarray:
    """Mask of particles kept: per micrograph, of aligned centres closer than dist only the best-fitting one. Must run
    before particles are split into gold-standard halves - two copies of one particle in different halves inflate
    the FSC."""
    return unique_points(centres, movie, fit, dist)


def apart_in_depth(depth, a, b, r2) -> np.ndarray:
    """Of row pairs (a[i], b[i]) close in the image (r2: their squared distance there, A^2), those that are two
    particles at other depths: both depths known and the centres with their depths at least depth_sep apart in 3D
    (the larger of the two rows' depth_sep) - TemplateMatch's own rule (tm2d_search.final_picks). depth: pick_depths'
    (depth, depth_sep)."""
    dz, sep = (np.asarray(x, np.float64).reshape(-1) for x in depth)
    s = np.fmax(sep[a], sep[b])
    with np.errstate(invalid="ignore"):
        return (dz[a] - dz[b]) ** 2 + np.asarray(r2, np.float64) >= s * s    # (NaN: False - judged in the image)


def unique_points(points, block, fit, dist: float, group=None, tie=None, depth=None) -> np.ndarray:
    """Mask of rows kept by the duplicate rule: within one block (micrograph, tilt series), two rows closer than dist
    in ANY of the given centre sets (points: (n, d) or a list of them - picked and aligned centres) are one particle,
    and of each such cluster greedily the best fit is kept (ties: the smaller `tie`, default the row; NaN fits last);
    rows of one `group` (a filament's segments, which overlap on purpose) are never duplicates of each other.
    depth: pick_depths' (depth (n,), depth_sep (n,)) A - single-image template matching's picks: a pair close in the
    image whose centres with their depths are depth_sep or more apart in 3D (the larger of the two rows') is two
    particles (apart_in_depth: TemplateMatch's own rule); a pair with a NaN depth is judged in the image. The cutoff
    is inclusive (a pair exactly dist apart is close) with or without depths. Deterministic for the same rows and
    fits."""
    from scipy.spatial import cKDTree
    fit = np.asarray(fit, np.float64).reshape(-1)
    n = len(fit)
    keep = np.ones(n, bool)
    if n < 2 or not dist > 0:
        return keep
    _, b = np.unique(np.asarray(block), return_inverse=True)
    b = b.reshape(-1).astype(np.float64)
    found = []
    for P in (points if isinstance(points, (list, tuple)) else [points]):
        P = np.asarray(P, np.float64).reshape(n, -1)
        ok = np.isfinite(P).all(1)
        if ok.sum() < 2:
            continue
        idx = np.flatnonzero(ok)
        Q = P[idx].copy()
        span = float(np.abs(Q).max())
        Q[:, 0] += b[idx] * (4.0 * (span + dist) + 1.0)      # blocks further apart than dist: one tree for all
        pr = cKDTree(Q).query_pairs(dist, output_type="ndarray")
        if len(pr):
            pr = idx[pr]
            if depth is not None:
                pr = pr[~apart_in_depth(depth, pr[:, 0], pr[:, 1], ((P[pr[:, 0]] - P[pr[:, 1]]) ** 2).sum(1))]
            found.append(pr)
    if not found:
        return keep
    pr = np.concatenate(found)
    if group is not None:
        g = np.asarray(group)
        pr = pr[g[pr[:, 0]] != g[pr[:, 1]]]
    if not len(pr):
        return keep
    a = np.concatenate([pr[:, 0], pr[:, 1]])
    c = np.concatenate([pr[:, 1], pr[:, 0]])
    o = np.argsort(a, kind="stable")
    a, c = a[o], c[o]
    lo, hi = np.searchsorted(a, np.arange(n), "left"), np.searchsorted(a, np.arange(n), "right")
    f = np.where(np.isnan(fit), -np.inf, fit)
    t = np.arange(n) if tie is None else np.asarray(tie)
    for i in np.lexsort((t, -f)):
        if hi[i] > lo[i] and keep[i]:
            keep[c[lo[i]:hi[i]]] = False
    return keep


def duplicates_kept(job) -> bool:
    """The expert override `keep_duplicates` of a job: duplicates are counted and logged but kept; the half-set record
    (validation.py) then judges the near duplicates across the halves (compromised above NEAR_DUP_MAX)."""
    p = getattr(job, "params", None)
    return bool(p.get("keep_duplicates")) if isinstance(p, dict) else False


def filament_groups(parts, rows=None) -> np.ndarray | None:
    """One key per row for filament segments (micrograph, tube id: segments of one filament overlap on purpose and are
    never duplicates of each other); None for other particles."""
    if "rlnHelicalTubeID" not in parts:
        return None
    rows = slice(None) if rows is None else np.asarray(rows, np.int64)
    return (parts["celMovie"].to_numpy(np.int64)[rows] * (1 << 32)
            + parts["rlnHelicalTubeID"].to_numpy(np.int64)[rows])


def remove_duplicates(project: Project, job, pj, uid, movie, fit, aligned=None, picked=None, copies=None, group=None,
                      dist: float | None = None, log=print, what: str = "particles",
                      depth=None) -> tuple[np.ndarray, dict]:
    """The one duplicate rule of the jobs that split gold-standard halves, reconstruct, refine or classify particles
    (the strict duplicate rule): per micrograph, rows whose picked centres (in particle job pj) OR aligned centres (when
    given) are closer than dist (default duplicate_distance: half the picking diameter) are one particle picked twice,
    and only the best fit is kept (ties by uid). Filament segments: only across filaments (group). Particles picked by
    template matching with a depth each (depth, default pick_depths: (depth, depth_sep) from TemplateMatch's picks):
    a close pair whose centres with their depths are depth_sep apart in 3D is two particles (apart_in_depth). Run it
    before any half split. Returns (keep mask, summary keys {duplicates_removed,
    duplicate_distance_a}; with the job's keep_duplicates override every row is kept and duplicates_kept counts
    them)."""
    uid = np.asarray(uid, np.int64)
    n = len(uid)
    try:
        dist = float(duplicate_distance(project, pj) if dist is None else dist)
    except (ValueError, KeyError, TypeError) as e:
        log(f"[dup] duplicates not checked: no duplicate distance ({e})")
        return np.ones(n, bool), dict(duplicates_removed=0, duplicate_distance_a=0.0)
    if picked is None:
        try:
            picked = _centres(project, pj, uid, copies)
        except (ValueError, KeyError) as e:
            if aligned is None:
                log(f"[dup] duplicates not checked: no centres ({e})")
    sets = [x for x in (picked, aligned) if x is not None]
    if not sets or not dist > 0:
        return np.ones(n, bool), dict(duplicates_removed=0, duplicate_distance_a=round(dist, 1))
    if depth is None:
        depth = pick_depths(project, pj, uid)
    keep = unique_points(sets, movie, fit, dist, group=group, tie=uid, depth=depth)
    nd = int((~keep).sum())
    info = dict(duplicates_removed=nd, duplicate_distance_a=round(dist, 1))
    how = ("picked or aligned" if len(sets) == 2 else "picked" if picked is not None else "aligned") + " centres"
    if depth is not None:
        how = "template-matched particles' " + how + " not separated in depth"
    if duplicates_kept(job):
        if nd:
            log(f"[dup] warning: {nd:,} {what} are duplicates ({how} < {dist:.0f} A apart on one micrograph) and are "
                "KEPT (keep_duplicates): pairs in different half sets inflate the FSC (the half-set record says so)")
        return np.ones(n, bool), dict(info, duplicates_removed=0, duplicates_kept=nd)
    if nd:
        log(f"[dup] {nd:,} duplicate {what} left out ({how} < {dist:.0f} A apart on one micrograph; best fit kept)")
    return keep, info


def near_duplicates(centres: np.ndarray, movie: np.ndarray, dist: float, group: np.ndarray | None = None,
                    depth: np.ndarray | None = None) -> np.ndarray:
    """Mask of rows with another row on the same micrograph closer than dist (A) - in another group when group is given
    (another half set, another input): one physical particle picked twice under two uids. depth (pick_depths): in 3D,
    as unique_points judges them (apart_in_depth; a NaN depth: in the image)."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(centres), bool)
    if not dist > 0 or len(centres) < 2:
        return out
    movie = np.asarray(movie)
    o = np.argsort(movie, kind="stable")
    cut = np.flatnonzero(np.diff(movie[o])) + 1
    for i in np.split(o, cut):
        if len(i) < 2:
            continue
        pairs = cKDTree(centres[i]).query_pairs(dist, output_type="ndarray")
        if not len(pairs):
            continue
        a, b = i[pairs[:, 0]], i[pairs[:, 1]]
        if depth is not None:
            c = ~apart_in_depth(depth, a, b, ((centres[a] - centres[b]) ** 2).sum(1))
            a, b = a[c], b[c]
        if group is not None:
            d = group[a] != group[b]
            a, b = a[d], b[d]
        out[a] = out[b] = True
    return out


def unique_source(project: Project, job, pj, src, log=print, what: str = "particles") -> dict:
    """remove_duplicates on a source without poses (picked centres; fit = the pick score where the extraction has
    one), the source subset in place to the kept particles. Symmetry-expanded copies (celCopy) are left alone: copies
    of one uid. Returns the summary keys."""
    parts = src.parts
    if "celCopy" in parts or not len(parts):
        return dict(duplicates_removed=0, duplicate_distance_a=0.0)
    uid = parts["celUid"].to_numpy(np.int64)
    fit = _pick_scores(project, pj, uid)
    keep, info = remove_duplicates(project, job, pj, uid, parts["celMovie"].to_numpy(np.int64), fit,
                                   group=filament_groups(parts), log=log, what=what)
    if not keep.all():
        src.subset(np.flatnonzero(keep))
    return info


def _pick_scores(project: Project, pj, uid) -> np.ndarray:
    """Each particle's pick score in its extraction (ones where there is none: ties then go by uid)."""
    try:
        j = project.job(pj)
        if j.type not in PARTICLE_JOBS:
            j = project.ancestor(j, PARTICLE_JOBS)
        tab = project.table(j, "particles")
        if "score" not in tab.columns:
            return np.ones(len(uid))
        t = tab.read(["uid", "score"])
        row = match_rows(t["uid"], None, uid)
        return np.where(row >= 0, np.asarray(t["score"], np.float64)[np.maximum(row, 0)], np.nan)
    except (ValueError, KeyError, AttributeError):
        return np.ones(len(uid))


def spill_dirs_for(project: Project, job: Job) -> str:
    """Params.spill_dir for a project job: the scratch folder (a local disk, when set), then the job's own data folder
    (purgeable, on the project's disk), then $TMPDIR; engine.spill_dirs drops RAM file systems. The file is unlinked
    as soon as it is mapped, so nothing is left behind."""
    import tempfile
    from . import scratch
    ds = []
    try:
        c = scratch.config(project)
        if c.dir:
            os.makedirs(c.dir, exist_ok=True)
            ds.append(c.dir)
    except Exception:                                # noqa: BLE001 - no scratch: the job's folder
        pass
    try:
        os.makedirs(job.data_path, exist_ok=True)
        ds.append(job.data_path)
    except (OSError, AttributeError):
        pass
    ds.append(tempfile.gettempdir())
    return os.pathsep.join(ds)


def _session(project: Project, job: Job, src, diameter_a, max_res_a, gpus, log, workdir=None, **params):
    from .session import Session
    s = Session(workdir or os.path.join(job.path, "session"), log=log)
    _migrate_session(s.workdir, src.path)
    if not params.get("spill_dir"):                 # disk-backed spectra (too big for GPU and RAM) on a real disk
        params["spill_dir"] = spill_dirs_for(project, job)
    info = s.load(src, diameter=diameter_a or None, max_res=max_res_a, gpus=gpus, **params)
    return s, info


def size_from_box(project: Project, ex) -> str | None:
    """Whether an Extract's particle size is the import's box fallback (ImportParticles particle_a 0: importparticles.
    NO_SIZE_SHARE x the box): "box" when its record says so - particle_a_from "box", or (imports made before that key)
    the ImportParticles job that made it (made_by) was given particle_a 0; "maybe" when an older record holds only
    particle_a = that share of box_a_used (rounded to 0.1 A there: a size given as exactly that value reads the same);
    None otherwise (a size given, or particles not imported)."""
    from .importparticles import NO_SIZE_SHARE
    p = getattr(ex, "params", None) or {}
    if not p.get("imported"):
        return None
    if "particle_a_from" in p:
        return "box" if p["particle_a_from"] == "box" else None
    if p.get("made_by"):                             # the ImportParticles job's own settings
        try:
            given = float(project.job(int(p["made_by"])).params.get("particle_a") or 0)
            return "box" if given <= 0 else None
        except (KeyError, ValueError, TypeError):
            pass
    box_a, part = float(p.get("box_a_used") or 0), float(p.get("particle_a") or 0)
    return "maybe" if box_a > 0 and abs(part - NO_SIZE_SHARE * box_a) <= 0.05 + 1e-3 * box_a else None


def fallback_mask_warning(project: Project, particles, diameter_a: float) -> str | None:
    """Class2D's warning when its mask comes from an import without a particle size (diameter_a as class2d_diameter
    resolved it: 0 = the source's mask); None otherwise (a mask given, a filament mask, picked particles)."""
    if diameter_a:
        return None
    try:
        pj = project.job(particles)
        ex = pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)
    except (KeyError, ValueError):
        return None
    how = size_from_box(project, ex) if ex is not None else None
    if how is None:
        return None
    from .importparticles import no_size_warning
    return no_size_warning(float(ex.params.get("box_a_used") or 0), certain=how == "box")


FILAMENT_MASK_BOX = 0.86     # Class2D's mask on filament segments, as a share of the box (MAVS, 302 A box: see below)


def class2d_diameter(src, diameter_a: float = 0.0) -> float:
    """The circular mask of a Class2D (A): the one asked for; else 0 (the extraction's 1.25 x particle size) except on
    filament segments, where the width-based size leaves a disc of filament with no lattice to align by. MAVS, 26,667
    segments in a 302 A box, width 90 A, classes with the 18 A layer line above 2 sd: 146 A (the width-based size) 1 of 30,
    200 A 11 of 30, 260 A 17 of 29 (and the junk / carbon-edge classes separate). TMV (320 A box, 225 -> 275 A): median
    peak over the ring's median at 23 A 152 -> 243, at 11.5 A 222 -> 294."""
    if diameter_a or not len(src.parts):
        return diameter_a
    if "rlnAnglePsiPrior" in src.parts or "rlnHelicalTubeID" in src.parts:
        return round(FILAMENT_MASK_BOX * src.box * src.apix, 1)
    return diameter_a


STORE_BITS_3D = 8     # session_3d: the 3D jobs' particle spectra as the packed int8 disc (engine Params.store_bits;
                      # 0 = the square fp16 store of older versions). Refine3D, same inputs and settings, against the
                      # square store (map-model FSC band mean against a fixed docked model; cc / FSC of the half-map
                      # average with the square store's, in its mask): EMPIAR-10204 beta-gal 4,604 box 450 D2: 2.892 vs
                      # 2.893 A, 0.6028 = 0.6028, cc 0.99972, host 1.9 -> 0.7 GB, 140 -> 137 s; beta-gal 153k box 320 D2
                      # (6CVM, 3.5-2.8 A): 2.668 vs 2.669 A, 0.8237 vs 0.8233 (a repeat of the square store 0.8232),
                      # 31.6 -> 12.6 GB, 247 -> 216 s (rescue 48 -> 27 s: a cropped read takes only its prefix); an
                      # our set, 88k box 360 C1: 3.923 vs 3.92 A, 0.5036 vs 0.5037, cc 0.99990, 23.0 -> 9.1 GB


HOST_RESERVE_3D = 12_000   # session_3d: host bytes per particle a 3D job keeps free of its packed store (engine
                           # Params.host_reserve_b; its reservation in the host ledger, hostmem.py). Measured on 58k / 241k
                           # CB1 particles (box 360), after the rescue's tables went per block: ~5 GB fixed
                           # (volumes 2 GB, CUDA, libraries) + 5.9 kB per particle quiet, + 5.4 kB at the rescue's peak
                           # (the particle table 1.4 kB of it). With whole tables: 60 kB (the rescue held 29 kB per particle to the
                           # round's end, ~75 kB transient: 44.5 GB at 865,383 - an out-of-memory kill)


LIVE_PAD2_FLOOR = 0.8          # session_3d: a Live round's padded working box keeps Nyquist at least this x finer than
                             # its reference's resolution (engine.pad2_box: room for the round to improve on it)
GPU_STORE_3D_GB = 1.5       # session_3d: the packed particle store goes on the GPU only under this (max_c64_gb); a 3D
                             # job's planning (livesession refine_budget) leaves it out of the GPU memory a refinement has


LIVE_CONTEXT_GB = 0.5          # pipeline_jobs.live_refine_box: GPU memory a round's process holds before its loader reads
                             # gpu_free (the CUDA context and libraries) that engine.planned_free - an idle card - does
                             # not see; an allowance, so a box binned to fit is not cropped again by its rounds
LIVE_RESIDENT_B3 = 24.0       # live_round_fit: bytes per working-box voxel a refinement holds on the GPU before refine_pad
                             # reads the free memory - the two starting half maps, the particle and FSC spheres,
                             # a mask, the reference (6 float32 volumes)


def live_round_fit(job: Job) -> dict:
    """engine Params for a Live continuous refinement's round (Refine3D param live): fit_pad2_b3 / fit_pad2_gb so that
    abinitio.refine_pad's later test - refine_peak < 0.9 x (free at load - the particle store - what the refinement
    holds before it) - is planned to pass at the box the loader keeps: the round's own refine_peak at pad 2
    (local_reg, a reference prior with ref_denmod, the active set's accumulators when this round's particles turn it
    on: jobs_refine3d.large_args / active_arg) + 0.9 x (GPU_STORE_3D_GB + LIVE_RESIDENT_B3 b^3); fit_pad2_min_a:
    LIVE_PAD2_FLOOR x the reference's resolution (live_ref_res_a). The settings as the round runs them (settings_of:
    migrated). {} for any other job, a round after the session ended the refinement (live_end: the whole box), a
    stated pad (the user's: 1 keeps the box, 2 runs as it is) and helical rounds (their slab and rise need the box:
    helical.symmetrize_helical)."""
    if not (job.params.get("live") and job.type == LIVE_REFINE) or job.params.get("live_end"):
        return {}                                # (after the collection: the whole box, jobs_refine3d._needs_full_round)
    from .jobs_refine3d import Refine3DSettings, large_args
    from .jobspec import settings_of
    st = settings_of(job, Refine3DSettings)
    if int(float(st.pad or 0)) or float(st.helical_rise_a or 0) > 0:
        return {}
    n = int((job.params.get("live_round") or {}).get("n") or 0)
    act = large_args(st, n)["active_set"]
    active = act is not None and n >= int(act.get("min_particles") or 0)
    b3, gb = live_pad2_footprint(bool(st.local_reg), bool(st.ref_denmod), active)
    try:
        ref = float(job.params.get("live_ref_res_a") or 0)
    except (TypeError, ValueError):
        ref = 0.0
    return dict(fit_pad2_b3=b3, fit_pad2_gb=gb,
                fit_pad2_min_a=LIVE_PAD2_FLOOR * ref if math.isfinite(ref) and ref > 0 else 0.0)


def live_pad2_footprint(local_reg: bool, prior: bool, active: bool) -> tuple[float, float]:
    """A Live refinement's padded footprint (bytes per working-box voxel, GB) as engine.pad2_need reads it against 90 %
    of gpu_free: its own refine_peak at pad 2 (local_reg, a reference prior with ref_denmod, the active set's
    accumulators) + 0.9 x (GPU_STORE_3D_GB + LIVE_RESIDENT_B3 b^3). One rule for a round's crop (live_round_fit) and
    the extraction's binned box (pipeline_jobs.live_refine_box), so a box binned to fit is not cropped again."""
    from .abinitio import REFINE_FIXED, refine_peak
    peak = refine_peak(256, 1, 2, local_reg=local_reg, prior=prior, own=True, active=active)
    return ((peak - REFINE_FIXED) / 256.0 ** 3 + 0.9 * LIVE_RESIDENT_B3,
            REFINE_FIXED / 1e9 + 0.9 * GPU_STORE_3D_GB)


def session_3d(project: Project, job: Job, src, diameter_a, max_res_a, gpus, log, footprint: dict | None = None):
    """_session as the 3D jobs load their particles: the box-edge window instead of
    the particle mask (image_mask_a=-1: they reconstruct from the unmasked images, alignment reads _fetch_align),
    working box to Nyquist, spectra packed (STORE_BITS_3D: the int8 disc, specstore), on the GPU only under 1.5 GB
    and with room kept there for an unpadded refinement's volumes (abinitio.REFINE_BYTES b^3) twice over plus 1.5 GB of
    batches; returns once every particle is loaded. footprint: the job's own refine_peak arguments (local_reg, prior,
    share) for the working box the GPU must hold; default a refinement's with local regularisation. A fixed-pose job
    (Reconstruct, ParticleCurve, Sieve) passes its own, the same as its padding rule (ab.refine_pad), and min_b3: the
    peak per b^3 of another phase when it is larger (Reconstruct particle_weights: pweights.PEAK_B3): with the
    refinement's it was given a coarser box than it needs (EMPIAR-10216, 640 px at 0.7755 A/px: Reconstruct worked at
    546 px on a 24 GB card and would have at 604 px on a 32 GB one, where its own peak at 640 px fits). (session, its
    Classifier2D, load info)."""
    from .abinitio import REFINE_BYTES, REFINE_FIXED, REFINE_PADS, refine_peak
    extra = {}
    # the working box the GPU can hold at a refinement's smallest footprint (pad 1, one model, local regularisation /
    # a reference prior counted: refine_peak per b^3), so no 3D job runs out of memory from its box alone; a job with
    # more volumes (Class3D, HeteroRefine, ...) lowers it further by its own rule (abinitio.working_box)
    fp = dict(local_reg=True) if footprint is None else dict(footprint)
    floor_b3 = float(fp.pop("min_b3", 0.0) or 0.0)        # (another phase's own peak per b^3: particle_weights' maps)
    extra["fit_box_b3"] = max((refine_peak(256, 1, REFINE_PADS[-1], **fp) - REFINE_FIXED) / 256.0 ** 3, floor_b3)
    extra["fit_box_gb"] = REFINE_FIXED / 1e9
    extra.update(live_round_fit(job))                   # (a Live continuous refinement's round: padded, engine.pad2_box)
    rf = float(job.params.get("refocus_a", 0) or 0)       # EXPERIMENTAL compact box (engine Params.refocus_a)
    if rf > 0:
        if float(job.params.get("helical_rise_a", 0) or 0) > 0:
            raise ValueError("refocus_a: not for helical refinements (a filament is not confined to the compact box)")
        if str(job.params.get("ewald", "off")).lower() not in ("off", "", "0"):
            raise ValueError("refocus_a: not together with the Ewald sphere correction (ewald off)")
        extra["refocus_a"] = rf
    for k in ("store_mem_gb",):                          # (a continuous refinement's round: _live_refine3d sets it)
        v = float(job.params.get("live_" + k) or 0)
        if v > 0:
            extra[k] = v
    shrink = int(job.params.get("oom_shrink") or 0)
    if shrink:                                           # run again after an out-of-memory kill (livesession._oom_wait):
        from .engine import _host_available              # the packed store's host part halved per retry, the rest on disk
        cap = max(1.0, 0.6 * _host_available() / 1e9 * 0.5 ** shrink)
        extra["store_mem_gb"] = min(cap, extra.get("store_mem_gb") or cap)
        log(f"[3d] retry {shrink} after an out-of-memory kill: at most {extra['store_mem_gb']:.1f} GB of the particle "
            "store in host memory")
    ses, info = _session(project, job, src, diameter_a, max_res_a, gpus, log, nyquist_margin=1.0,
                         max_c64_gb=GPU_STORE_3D_GB, image_mask_a=-1.0, gpu_reserve_b3=2 * REFINE_BYTES,
                         gpu_reserve_gb=1.5, store_bits=STORE_BITS_3D, host_reserve_b=HOST_RESERVE_3D, **extra)
    ses.clf.align_window = True             # the tight-box window in alignment (engine._fetch_align); LocalRefine: off
    ses.clf._wait_loaded(ses.clf.N)
    decide_contrast(project, job, ses.clf, log)
    return ses, ses.clf, info


def _stack_of(project: Project, job) -> Job | None:
    """The particle-stack job (Extract, Polish, CtfRefine, Subtract) whose images a job works on, or None."""
    try:
        from .jobinputs import images_of
        im = images_of(project, project.job(job))
        return im if im.type in PARTICLE_JOBS else project.ancestor(im, PARTICLE_JOBS)
    except (ValueError, KeyError):
        return None


def decide_contrast(project: Project, job: Job, clf, log=print) -> bool:
    """The contrast a 3D job uses (the protein must be white, as in 2D). A project's stacks are white as written
    (Extract inverts dark particles as it cuts them out; Polish, CtfRefine, Subtract write white; imports carry their
    sign), so nothing is guessed: white, unless a Class2D on the same stack before this job was told to invert (its
    setting invert yes - a stack extracted with the wrong dark setting). A Class2D's
    automatic guess (summary `inverted`) is not followed: it inverted good stacks now and then. Particles from outside a project:
    decided from the data (engine ensure_polarity). Recorded in the job's params (contrast_inverted). Returns whether
    the images are inverted."""
    stack = _stack_of(project, job)
    if stack is None:
        clf.ensure_polarity()
        how = "from the data"
    else:
        flip, how = False, f"white as written by {stack.name}"
        for n in project.lineage(job)[1:]:
            a = project.job(n)
            if a.type == "Class2D" and str(a.params.get("invert", "auto")).lower() == "yes" \
                    and getattr(_stack_of(project, a), "id", None) == stack.id:
                flip, how = True, f"inverted, as {a.name} was set to (invert yes)"
                break
        clf.flip, clf._polarity_done = flip, True
    flip = bool(clf.flip)
    log(f"[contrast] {how}: " + ("protein dark in the images - inverted" if flip else "protein white"))
    if job.params.get("contrast_inverted") != flip:
        project.update_params(job, contrast_inverted=flip)
    return flip


def _ids(key: str) -> list[str]:
    """Job numbers in a session input key: '<root>#004#005' (now) or '<root>/jobs/004_extract_x#005_class2d_y' (older
    versions, which broke when a job was renamed)."""
    return [os.path.basename(k)[:3] for k in key.split("#")[1:]] + ([os.path.basename(key.split("#")[0])[:3]]
                                                                     if "/jobs/" in key.split("#")[0] else [])


def _migrate_session(workdir: str, key: str):
    """Results a job's session saved under an older input key (folder names) are re-keyed to the current one (job
    numbers), so they are restored."""
    if not os.path.isdir(workdir):
        return
    for fn in os.listdir(workdir):
        f = os.path.join(workdir, fn, "summary.json") if os.path.isdir(os.path.join(workdir, fn)) else \
            os.path.join(workdir, fn)
        if not (f.endswith(".result.json") or f.endswith("summary.json")) or not os.path.isfile(f):
            continue
        meta = json.load(open(f, encoding="utf-8"))
        old = meta.get("input")
        if isinstance(old, str) and old != key and "#" in old and sorted(_ids(old)) == sorted(_ids(key)):
            meta["input"] = key
            from .project import put_json     # (rewritten in place: a crash in the write cut the old record off)
            put_json(f, meta, indent=1, default=str)


def iteration_columns(job: Job, box_a: float, it=None) -> dict:
    """save_iterations: the last refine_particles run's per-iteration record (iter_stats; or `it`, a record kept from
    an earlier run) -> particle-table columns (d_angle_itNN deg, d_shift_itNN A, fit_itNN) and
    data/<job>_iterations.json (every iteration's FSC curve per model, by shell; iteration NN's curve is that of the
    poses found in it)."""
    from . import abinitio as ab
    if it is None:
        it = getattr(ab.refine_particles, "last_iters", None)
    if not it:
        return {}
    n_sh = next((len(c) for its in it["fsc"] for c in its if c is not None), 0)
    with open(job.out("iterations.json"), "w", encoding="utf-8") as f:
        json.dump(dict(shell_res_a=[None] + [round(box_a / k, 3) for k in range(1, n_sh)],
                       fsc=[[None if c is None else [round(float(v), 4) for v in c] for c in its] for its in it["fsc"]]),
                  f)
    cols = {}
    for i in range(len(it["angle"])):
        cols.update({f"d_angle_it{i + 1:02d}": it["angle"][i], f"d_shift_it{i + 1:02d}": it["shift"][i],
                     f"fit_it{i + 1:02d}": it["fit"][i]})
    return cols


def class_outputs(job: Job, history: list, table: list, tag: str) -> list:
    """The record every multi-class 3D job (Class3D, HeteroRefine, InitialModel with n_models > 1) keeps of its
    classes per iteration: data/jNNN_class_history.json (per iteration it, pops, share, res per class, and res_limit_a
    when the iterations' resolution is capped by their box) and figures/jNNN_class_history.png (class distribution and
    per-class resolution, the final maps' values after the last iteration). history: per iteration it, pops, res (in
    the table's class numbering); table: the summary's class_table. Returns the history as written (the summary's
    class_history)."""
    from . import plots3d
    hist = []
    for h in history:
        pops = [int(x) for x in h["pops"]]
        n = max(sum(pops), 1)
        e = dict(it=int(h["it"]), pops=pops, share=[round(x / n, 4) for x in pops],
                 res=[None if r is None or r != r else round(float(r), 2) for r in (h.get("res") or [None] * len(pops))])
        if h.get("res_limit_a"):
            e["res_limit_a"] = h["res_limit_a"]
        hist.append(e)
    final = [r.get("resolution_solvent_mask_a") or r.get("resolution_a") for r in table]
    with open(job.out("class_history.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(classes=len(table), iterations=hist,
                       final=[dict(cls=r["cls"], particles=r["particles"], share=r.get("share"), resolution_a=f)
                              for r, f in zip(table, final)]), fh)
    if hist:
        plots3d.class_history_figure(job.out("class_history.png"), hist, tag,
                                     final_res=[np.nan if f is None else f for f in final])
    return hist


def posterior_hist(post, z, k: int, bins: int = 10) -> list:
    """How sure the assignments to class k are: the particles of class k (z == k) counted by their largest posterior
    in `bins` bins over 0..1 (the class table's max_posterior_hist; the job page draws it)."""
    pm = np.asarray(post).max(1)[np.asarray(z) == k]
    return np.histogram(np.clip(pm, 0, 1), bins=bins, range=(0.0, 1.0))[0].astype(int).tolist()


def class_summary(project: Project, job: Job, table: list, history: list) -> dict:
    """The summary keys every multi-class 3D job shares: classes (K), class_table (rows: cls 1-based, particles,
    share, resolution_a, resolution_solvent_mask_a, map - the class's masked map, ...), best_resolution_a (the best
    class's corrected solvent-masked resolution), class_history (class_outputs)."""
    for r in table:
        p = job.find(f"class{r['cls']:02d}_map.mrc")
        r["map"] = project.rel(p) if p else None
    best = [r.get("resolution_solvent_mask_a") or r.get("resolution_a") for r in table if r.get("particles")]
    best = [x for x in best if x]
    return dict(classes=len(table), class_table=table, best_resolution_a=min(best) if best else None,
                class_history=history)


def _write_results(project: Project, job: Job, src, idx, cols: dict, name="particles"):
    parts = src.parts.iloc[np.asarray(idx)]
    if "celCopy" in parts:                           # symmetry-expanded particles: one row per (uid, copy)
        cols = dict(cols, copy=parts["celCopy"].to_numpy(np.int16))
    project.table(job, name).write(dict(uid=parts["celUid"].to_numpy(np.int64), **cols),
                                   parts["celMovie"].to_numpy(np.int64))


def refinement_poses(project: Project, rj: Job, cls: int = 0, log=None) -> dict:
    """A refinement's per-particle poses (its particle table; only class cls, 1-based, of a job with classes), one row
    per particle. Symmetry-expanded rows (several copies per particle, e.g. a LocalRefine of a SymExpand): each
    particle's best-fitting copy (fit, else maxprob; ties: the lowest copy) - every copy's pose aligns the particle to
    the refinement's own map, so CtfRefine / Polish (one pose per image) can use the best one."""
    poses = project.table(rj, "particles").read()
    if "copy" in poses and (np.asarray(poses["copy"]) > 0).any():
        uid = np.asarray(poses["uid"])
        score = np.asarray(poses["fit"] if "fit" in poses else poses["maxprob"] if "maxprob" in poses
                           else np.zeros(len(uid)), np.float64)
        order = np.lexsort((np.asarray(poses["copy"]), -score, uid))        # per uid: best score first, then copy 0
        first = order[np.r_[True, uid[order][1:] != uid[order][:-1]]]
        if log is not None:
            log(f"{rj.name} holds symmetry-expanded poses ({len(uid):,} rows for {len(first):,} particles): the "
                f"best-fitting copy of each particle is used")
        poses = {k: np.asarray(v)[first] for k, v in poses.items()}
    if has_classes(rj):
        if not cls:
            raise ValueError(f"{rj.name} has classes: choose one (cls)")
        if "cls" not in poses:
            raise ValueError(f"{rj.name} has no class per particle")
        sel = np.asarray(poses["cls"]).astype(np.int64) == int(cls) - 1
        poses = {k: v[sel] for k, v in poses.items()}
    return poses


def filament_halves(src, img, half, log=print):
    """Gold-standard halves of filament segments (particles with rlnHelicalTubeID: a Pick job's filament mode, or
    imported helical segments): every group a new split keeps together - a filament (micrograph, tube id), the tubes
    that touch it and the collinear pieces of one filament traced with a gap (filament.split_groups) - in one half
    (filament.half_sets). A filament's segments overlap and share signal and noise, and so do the boxes of two pieces
    across a gap shorter than the box, so such a group split over both halves inflates the FSC. img: the source image
    of each row. Halves given (e.g. the poses' refinement's) are kept when they keep every such group together, else
    replaced by a new split - by the same groups the half-set record checks (validation.filament_checks), so an
    inherited split never carries a group into both halves. Returns (halves per row or None for other particles,
    replaced)."""
    if "rlnHelicalTubeID" not in src.parts:
        return half, False
    from .filament import half_sets, split_groups
    img = np.asarray(img, np.int64)
    key, ginfo = split_groups(src.parts, img, float(getattr(src, "box", 0) or 0) * float(getattr(src, "apix", 0) or 0))
    if ginfo.get("touching"):
        log(f"[3d] {ginfo['touching']} pairs of filaments touch (segments closer than half a step): each pair kept in "
            f"one half set")
    if ginfo.get("collinear"):
        log(f"[3d] {ginfo['collinear']} pairs of filaments are collinear pieces within a box length (one filament "
            f"traced in pieces): each pair kept in one half set")
    if half is not None:
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        nf = int(inv.max()) + 1 if len(inv) else 0
        lo, hi = np.full(nf, 2), np.full(nf, -1)
        np.minimum.at(lo, inv, np.asarray(half, np.int64))
        np.maximum.at(hi, inv, np.asarray(half, np.int64))
        n_split = int((lo != hi).sum())
        if not n_split:
            return half, False
        log(f"[3d] {n_split} of {nf} filaments were in both half sets (touching filaments and collinear pieces "
            f"counted as one): halves made again by filament")
    new = half_sets(key)
    if half is None:
        log(f"[3d] gold-standard halves by filament ({len(np.unique(key, axis=0))} filaments, "
            f"{int((new == 0).sum())} / {int((new == 1).sum())} segments)")
    return new, half is not None


def empty_half_refusal(half) -> str | None:
    """The refusal of a job whose rows fill one half set only (no gold-standard FSC; filament segments that are all one
    group of touching or collinear tubes cannot be split by filament), else None."""
    if half is None or len(np.unique(np.asarray(half))) >= 2:
        return None
    return ("every particle is in one half set, so no gold-standard FSC can be measured: filament segments that form "
            "one group of touching or collinear filaments cannot be split by filament - add particles of other "
            "filaments")


def particle_places(project: Project, particle_job, uids) -> tuple[np.ndarray, np.ndarray]:
    """(movie id, box centre (n, 2) A) of these particles by uid in a particle job (a Select: its extraction's); a uid
    not there: movie -1, centre NaN."""
    pj = project.job(particle_job)
    if pj.type not in PARTICLE_JOBS and pj.type != "TemplateMatch":
        pj = project.ancestor(pj, PARTICLE_JOBS)
    uids = np.asarray(uids, np.int64)
    m, xy = np.full(len(uids), -1, np.int64), np.full((len(uids), 2), np.nan)
    if pj is None or not len(uids):
        return m, xy
    t = project.table(pj, "particles").read(["uid", "x_a", "y_a"])
    tu = np.asarray(t["uid"], np.int64)
    o = np.argsort(tu, kind="stable")
    pos = np.minimum(np.searchsorted(tu[o], uids), max(0, len(tu) - 1))
    ok = (tu[o][pos] == uids) if len(tu) else np.zeros(len(uids), bool)
    r = o[pos[ok]]
    m[ok] = np.asarray(t["movie"], np.int64)[r]
    xy[ok] = np.stack([np.asarray(t["x_a"])[r], np.asarray(t["y_a"])[r]], 1)
    return m, xy
