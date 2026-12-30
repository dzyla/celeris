# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Join, split or filter particles (ParticleSets): one or more particle jobs in, one particle job out.

Steps, in this order, each optional:

1. inputs: any jobs holding particle images or poses ("25:2" = class 2 of job 25; "40:3" = subset 3 of a ParticleSets
   job split into subsets), each read as the particles it holds (an alignment job: those with a pose there);
2. filter: `rules` on the particles' values (filtersel.Values of each input: pick score, defocus, CTF fit, ice, class
   probability ... - the format of the Live particle filter and of "Select particles by their values");
3. join: union by particle uid, the first input naming a particle wins (`overlap` = particles in more than one input);
4. duplicates (on by default, `remove_duplicates`): per micrograph only the best of particles whose picked or aligned
   centres are closer than `duplicate_a`, across the joined inputs too (jobs.remove_duplicates: the strict rule);
5. subset: at most `per_optics_group` / `per_micrograph`, then `fraction`, then `max_particles`, chosen at random
   (seeded: the same seed gives the same particles);
6. split: into subsets, `n_sets` of them or `set_size` particles each, at random, by micrograph, by movie order (the
   order the movies were imported), by optics group, or by filament; a filament's segments always stay in one subset.
   Each subset is a ParticleSets job of its own (made by this one, finished at once) and "job:k" names it, so every
   particle input takes a subset without new code; the parent holds them all with a column `subset` (1-based).

The result is an ordinary particle job, held like a Select: a table "particles" of uids (grouped by micrograph) over the
particle job holding the images (params `source`, its first input: Project.ancestor(job, PARTICLE_JOBS) finds it).
Images are never copied by default. When the inputs come from different extractions, or `stacks` is "write", the job
makes an Extract job of its own (params `joined`, `imported`: not purged or rebuilt) whose table lists every particle
(uid kept, centres, CTF, per-particle columns of its source) and whose images are referenced in place (stacks.json, a
sign per file) or written anew (`n_stacks` files, or `per_stack` particles per file; white protein, sign 1). Inputs
from different MotionCtf jobs get a stand-in MotionCtf job with their micrograph rows (first one wins), so
Project.particles, the optics and the exports work as for any extraction; their optics (kV, Cs, amplitude contrast,
CTF mode) must agree, as must box and pixel size.

Poses: kept (params `poses`) only when every input has the poses of one job - a join of selections of one refinement,
a subset of it; then its half sets and validation record go with them. Otherwise the result holds images only and the
summary says why: a refinement of it finds poses and half sets anew (validation "unknown" here: no claim)."""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import pathmap
from .jobspec import Input, JobSpec, params_of, settings_of
from .project import PARTICLE_JOBS, STACK_LIST, Job, Project, logged

SPLITS = ("none", "random", "micrograph", "time", "optics_group", "filament")
STACK_MODES = ("reference", "write")
MAX_SETS = 100                  # subsets are jobs of their own: more would bury the job list
_COPY_COLS = ("score", "dx_a", "dy_a", "phase_shift", "ctf_bfactor", "ctf_scale", "filament_id", "track_len_a",
              "psi_prior_deg", "seg_score", "bend_deg", "local_std")       # per-particle columns a joined extraction keeps (where a source has them)


def _filament_keys(rows) -> np.ndarray | None:
    """(micrograph, filament) per row of filament segments (never duplicates of one another), else None."""
    if "filament_id" not in rows:
        return None
    f = pd.to_numeric(rows["filament_id"], errors="coerce").fillna(-1).to_numpy(np.int64)
    return rows["movie_id"].to_numpy(np.int64) * (1 << 32) + f


@dataclass
class ParticleSetsSettings:
    particles: tuple = ()           # the particle jobs to join: "12", "25:2" (class 2 of job 25), "40:3" (subset 3 of a
                                    # ParticleSets job); the first input naming a particle wins
    rules: tuple = ()               # keep only particles inside every range: "score >= 0.2", "defocus 5000..25000",
                                    # "ctf_fit_res <= 6" or {col, min, max} (the values of "Select particles by their values")
    remove_duplicates: bool = True  # per micrograph, of particles whose box centres (or aligned centres, when the
                                    # poses are kept) are closer than duplicate_a only the best-fitting one - also
                                    # across the joined inputs; off: an expert override (the half-set record of a
                                    # refinement then judges duplicates across its halves)
    duplicate_a: float = 0.0        # duplicate distance (A); 0: half the picking diameter, as the refinements use
    per_optics_group: int = 0       # at most this many particles per optics group, chosen at random (0: no limit)
    per_micrograph: int = 0         # at most this many particles per micrograph, chosen at random (0: no limit)
    fraction: float = 1.0           # keep this share of the particles, chosen at random (1: all)
    max_particles: int = 0          # keep at most this many particles, chosen at random (0: all)
    split: str = "none"             # into subsets: none, random, micrograph (whole micrographs), time (movies in the
                                    # order they were imported), optics_group (one subset per group), filament (whole
                                    # filaments; random also keeps filaments whole)
    n_sets: int = 0                 # split into this many subsets of about equal size (or give set_size)
    set_size: int = 0               # split into subsets of this many particles each, the last one smaller
    seed: int = 1                   # random choices: the same seed gives the same particles and subsets
    stacks: str = "reference"       # reference: no image is copied (the particles are read where they are); write:
                                    # new image files (n_stacks / per_stack), white protein
    n_stacks: int = 0               # stacks write: this many image files (0: per_stack, or one file per micrograph)
    per_stack: int = 0              # stacks write: this many particles per image file (0: n_stacks, or per micrograph)
    dtype: str = "auto"             # stacks write: float16, float32, or auto (float16 when every image read is float16)


# ------------------------------------------------------------------------------------------------- rules
_GE = re.compile(r"([A-Za-z_]\w*)\s*(>=|<=|>|<)\s*(\S+)")
_RANGE = re.compile(r"([A-Za-z_]\w*)\s+(\S+?)\s*\.\.\s*(\S+)")


def parse_rules(rules) -> list[dict]:
    """The rules as {col, min, max} (a missing bound: None) from text ("score >= 0.2", "defocus 5000..25000") or dicts."""
    out = []
    for r in rules or ():
        if isinstance(r, dict):
            col, lo, hi = str(r.get("col") or "").strip(), r.get("min"), r.get("max")
        else:
            t = str(r).strip()
            if not t:
                continue
            m, g = _GE.fullmatch(t), _RANGE.fullmatch(t)
            try:
                if m:
                    col, v = m.group(1), float(m.group(3))
                    lo, hi = (v, None) if m.group(2).startswith(">") else (None, v)
                elif g:
                    col, lo, hi = g.group(1), float(g.group(2)), float(g.group(3))
                else:
                    raise ValueError
            except ValueError:
                raise ValueError(f"rule {t!r}: write 'value >= number', 'value <= number' or 'value min..max'") from None
        lo = None if lo in (None, "") else float(lo)
        hi = None if hi in (None, "") else float(hi)
        if not col:
            raise ValueError(f"rule {r!r} names no value")
        if lo is None and hi is None:
            continue
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"rule {r!r}: the lower limit is above the upper one")
        out.append(dict(col=col, min=lo, max=hi))
    return out


def rule_text(r: dict) -> str:
    f = lambda x: f"{float(x):.6g}"
    if r.get("min") is not None and r.get("max") is not None:
        return f"{r['col']} {f(r['min'])}..{f(r['max'])}"
    return f"{r['col']} >= {f(r['min'])}" if r.get("min") is not None else f"{r['col']} <= {f(r['max'])}"


# ------------------------------------------------------------------------------------------------- make
def _check(s: ParticleSetsSettings):
    if not s.particles:
        raise ValueError("ParticleSets: give at least one particle job (particles)")
    if s.split not in SPLITS:
        raise ValueError(f"ParticleSets split {s.split!r}: one of {', '.join(SPLITS)}")
    if s.stacks not in STACK_MODES:
        raise ValueError(f"ParticleSets stacks {s.stacks!r}: reference or write")
    if s.dtype not in ("auto", "float16", "float32"):
        raise ValueError(f"ParticleSets dtype {s.dtype!r}: auto, float16 or float32")
    if s.split not in ("none", "optics_group") and (s.n_sets > 0) == (s.set_size > 0):
        raise ValueError("ParticleSets: a split needs n_sets (that many subsets) or set_size (particles each), not both")
    if s.split == "none" and (s.n_sets > 0 or s.set_size > 0):
        raise ValueError("ParticleSets: n_sets / set_size need a split (random, micrograph, time or filament)")
    from .jobspec import refuse
    if s.split == "optics_group" and (s.n_sets > 0 or s.set_size > 0):   # (one subset per group: they were ignored)
        refuse("ParticleSets split optics_group makes one subset per optics group: leave n_sets and "
               "set_size at 0")
    if s.n_sets > MAX_SETS:
        raise ValueError(f"ParticleSets: at most {MAX_SETS} subsets")
    if s.n_stacks > 0 and s.per_stack > 0:
        raise ValueError("ParticleSets: give n_stacks or per_stack, not both")
    if (s.n_stacks > 0 or s.per_stack > 0) and s.stacks != "write":
        raise ValueError("ParticleSets: n_stacks / per_stack write new image files: set stacks to write")
    if not 0 < s.fraction <= 1:
        raise ValueError("ParticleSets fraction: above 0, at most 1")
    if min(s.max_particles, s.per_micrograph, s.per_optics_group, s.n_sets, s.set_size, s.n_stacks, s.per_stack) < 0:
        raise ValueError("ParticleSets: counts are 0 (off) or more")
    parse_rules(s.rules)


def particlesets_job(project: Project, s: ParticleSetsSettings, label: str = "") -> Job:
    _check(s)
    refs = [str(r) for r in s.particles]
    ins = []
    from .jobinputs import parse_ref
    for r in refs:
        j = project.job(parse_ref(r)[0])
        if j.id not in ins:
            ins.append(j.id)
    lab = label or ("join_" + "_".join(f"{i:03d}" for i in ins[:4]) if len(ins) > 1 else f"of{ins[0]:03d}")
    return project.new_job("ParticleSets", params_of(s), ins, lab)


# ------------------------------------------------------------------------------------------------- inputs
def _stack_of(project: Project, im: Job) -> Job:
    """The particle job holding the images of an images job (itself, or the one a Select / ParticleSets descends from)."""
    if im.type in PARTICLE_JOBS:
        return im
    if im.type == "ParticleSets" and im.params.get("source"):
        return project.job(im.params["source"])
    st = project.ancestor(im, PARTICLE_JOBS)
    if st is None:
        raise ValueError(f"{im.name} descends from no extraction")
    return st


def _resolve(project: Project, ref) -> dict:
    """One input: the job chosen, its images / poses jobs and classes (jobinputs.resolve_particles), the job holding
    its images, and its particles' uids (an alignment job: those it has a pose for, in its classes)."""
    from .jobinputs import resolve_particles
    r = resolve_particles(project, ref)
    im, q = r["images"], r["poses"]
    st = _stack_of(project, im)
    u = np.unique(np.asarray(project.table(im, "particles").read(["uid"])["uid"], np.int64))
    if q is not None and (q.id == r["job"].id or r["classes"]):     # the alignment job itself: its particles
        t = project.table(q, "particles").read(["uid"] + (["cls"] if r["classes"] else []))
        pu = np.asarray(t["uid"], np.int64)
        if r["classes"]:
            pu = pu[np.isin(t["cls"], np.asarray(r["classes"], int) - 1)]
        u = np.intersect1d(u, pu)
    return dict(r, ref=str(ref), stack=st, uids=u)


def _filter(project: Project, r: dict, rules: list[dict]) -> tuple[np.ndarray, dict]:
    """The uids of an input inside every rule, and per rule how many of its particles fall outside it."""
    from .filtersel import Values, can_rule, mask
    df = Values(project, r["job"])
    bad = [x["col"] for x in rules if not can_rule(df, x["col"])]
    if bad:
        raise ValueError(f"{r['job'].name} has no value {', '.join(bad)} (rules); its values: "
                         f"{', '.join(c for c in df.columns if c != 'uid')}")
    inside = np.isin(np.asarray(df.uids, np.int64), r["uids"])
    per = {rule_text(x): int((inside & ~mask(df, [x])).sum()) for x in rules}
    keep = inside & mask(df, rules)
    return np.intersect1d(r["uids"], np.asarray(df.uids, np.int64)[keep]), per


def _rows(project: Project, stack: Job, uids: np.ndarray) -> pd.DataFrame:
    """Project.particles rows of these particles of a particle job, one per uid (a Subtract's copies: copy 0)."""
    p = project.particles(stack)
    p = p[np.isin(p["uid"].to_numpy(np.int64), uids)]
    if "copy" in p:
        p = p.sort_values(["uid", "copy"], kind="stable")
    return p.drop_duplicates("uid").reset_index(drop=True)


def _pending_optics(project: Project, stack: Job, uids) -> bool:
    """Whether a reader corrects these images on the fly (a CtfRefine's optics, polish.particle_optics)."""
    from .polish import particle_optics
    po = particle_optics(project, stack, lambda: np.asarray(uids, np.int64))
    return any(po.get(k) is not None for k in ("fit", "even", "ctf_mag"))


def _optics_groups(project: Project, rows: pd.DataFrame, stacks: list) -> np.ndarray:
    """Optics group (from 1) of every row: an import's per-particle groups, else the movies' beam-tilt groups (Import),
    else one per micrographs job - groups of different MotionCtf jobs are never merged."""
    from .export import movie_optics_groups
    key = np.zeros((len(rows), 2), np.int64)
    si = rows["_src"].to_numpy(np.int64)
    for i, st in enumerate(stacks):
        k = np.flatnonzero(si == i)
        if not len(k):
            continue
        key[k, 0] = int(st.params.get("micrographs") or 0)
        # this input's own groups (an imported set's), judged per input: the column exists in the joined rows as
        # soon as one input has it, and a plain extraction's NaN rows became group 1 instead of its movies' groups
        g = np.asarray(rows["optics_group"].to_numpy()[k], np.float64) if "optics_group" in rows else None
        if st.type == "Extract" and g is not None and np.isfinite(g).any():
            key[k, 1] = np.nan_to_num(g, nan=1).astype(np.int64)
        else:
            mg = movie_optics_groups(project, rows["movie_id"].to_numpy(np.int64)[k])
            key[k, 1] = 1 if mg is None else mg[0]
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1).astype(np.int64) + 1


def _choose(rng, idx: np.ndarray, n: int) -> np.ndarray:
    return idx if len(idx) <= n else np.sort(rng.choice(idx, n, replace=False))


def _subset(rows: pd.DataFrame, og: np.ndarray, s: ParticleSetsSettings, rng) -> tuple[np.ndarray, dict]:
    """Mask of the rows kept by the per-group / per-micrograph limits, the fraction and max_particles (in that order)."""
    keep = np.ones(len(rows), bool)
    out = {}
    for name, lim, grp in (("per_optics_group", s.per_optics_group, og),
                           ("per_micrograph", s.per_micrograph, rows["movie_id"].to_numpy(np.int64))):
        if lim > 0:
            before = int(keep.sum())
            # one sorted pass: the groups in np.unique's order, each one's rows ascending (a compare of every row per
            # micrograph took minutes at millions of particles; the draws, and so a seed's subset, are the same)
            rows_ = np.flatnonzero(keep)
            g_ = grp[rows_]
            order = np.argsort(g_, kind="stable")
            g_ = g_[order]
            for i in np.split(rows_[order], np.flatnonzero(g_[1:] != g_[:-1]) + 1):
                if len(i) > lim:
                    keep[np.setdiff1d(i, _choose(rng, i, lim))] = False
            out[name] = before - int(keep.sum())
    n = int(keep.sum())
    want = n
    if s.fraction < 1:
        want = int(round(s.fraction * n))
    if s.max_particles > 0:
        want = min(want, s.max_particles)
    if want < n:
        i = np.flatnonzero(keep)
        keep[:] = False
        keep[_choose(rng, i, want)] = True
        out["random"] = n - want
    return keep, out


def _groups(rows: pd.DataFrame, mode: str) -> np.ndarray:
    """Group index of every row, the unit a split never cuts: a filament (its segments), a micrograph, an optics group,
    else the particle."""
    mv = rows["movie_id"].to_numpy(np.int64)
    if mode in ("micrograph", "time"):
        return np.unique(mv, return_inverse=True)[1].reshape(-1)
    if mode == "optics_group":
        return np.unique(rows["_og"].to_numpy(np.int64), return_inverse=True)[1].reshape(-1)
    fid = rows["filament_id"].to_numpy() if "filament_id" in rows else None
    fid = None if fid is None else np.nan_to_num(np.asarray(fid, np.float64), nan=0).astype(np.int64)
    if mode == "filament" and (fid is None or not (fid > 0).any()):
        raise ValueError("ParticleSets split filament: these particles are not filament segments (no filament_id)")
    key = np.stack([mv, np.arange(len(rows))], 1)
    if fid is not None:
        on = fid > 0
        key[on, 1] = -fid[on]                       # (negative: never a row number) one key per (micrograph, filament)
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)


def _split(rows: pd.DataFrame, s: ParticleSetsSettings, rng) -> np.ndarray:
    """Subset (0-based) of every row: groups (_groups) in random order (time: movie order; optics_group: one subset per
    group) cut into n_sets parts of about equal size, or into parts of set_size particles (the last smaller)."""
    g = _groups(rows, s.split)
    n_g = int(g.max()) + 1 if len(g) else 0
    if s.split == "optics_group":
        if n_g > MAX_SETS:
            raise ValueError(f"ParticleSets: {n_g} optics groups, at most {MAX_SETS} subsets")
        return g
    cnt = np.bincount(g, minlength=n_g)
    if s.split == "time":                           # micrographs in movie order (the order they were imported)
        first = pd.Series(rows["movie_id"].to_numpy(np.int64)).groupby(g).first().to_numpy()
        order = np.argsort(first, kind="stable")
    else:
        order = rng.permutation(n_g)
    c = cnt[order]
    start = np.cumsum(c) - c
    n = int(c.sum())
    if s.set_size > 0:
        k = max(1, math.ceil(n / s.set_size))
        if k > MAX_SETS:
            raise ValueError(f"ParticleSets: {n:,} particles in sets of {s.set_size:,} make {k} subsets, at most {MAX_SETS}")
        part = np.minimum(k - 1, ((start + c / 2) // s.set_size).astype(np.int64))
    else:
        k = s.n_sets
        part = np.minimum(k - 1, np.floor((start + c / 2) * k / max(n, 1)).astype(np.int64))
    if s.set_size <= 0 and len(np.unique(part)) < k <= n_g:
        # n_sets: the midpoint rule left a subset empty though there are groups enough (micrographs of 4, 1, 1
        # particles in 3 sets: 1, 2, 2): cuts in the same order that keep at least one group for every subset still
        # to come, at most one subset further per group
        q, prev = np.empty_like(part), -1
        for i, p_ in enumerate(part):
            prev = q[i] = min(max(int(p_), k - n_g + i), prev + 1)
        part = q
    sets = np.empty(n_g, np.int64)
    sets[order] = part
    out = sets[g]
    used = np.unique(out)
    if len(used) < k:
        unit = {"micrograph": "micrographs", "time": "micrographs"}.get(s.split, "groups")
        raise ValueError(f"ParticleSets: {n_g:,} {unit} cannot fill {k} subsets")
    return out


# ------------------------------------------------------------------------------------------------- outputs
def _set_inputs(project: Project, job: Job, ids: list[int]):
    """The job's inputs (the job holding its images first: Project.ancestor finds it before the jobs it came from)."""
    ids = list(dict.fromkeys(int(i) for i in ids if int(i) != job.id))
    with project._db() as c:
        c.execute("UPDATE jobs SET inputs=?, updated=? WHERE id=?", (json.dumps(ids), time.time(), job.id))
    j = project.job(job.id)
    project._write_job_json(j)
    return j


def _write_uids(project: Project, job: Job, rows: pd.DataFrame, subset=None):
    cols = dict(uid=rows["uid"].to_numpy(np.int64))
    if subset is not None:
        cols["subset"] = np.asarray(subset, np.int32) + 1
    project.table(job, "particles").write(cols, rows["movie_id"].to_numpy(np.int64).astype(np.uint32))


def _joined_micrographs(project: Project, job: Job, mcs: list, log) -> Job:
    """A stand-in MotionCtf job holding the micrograph rows of several MotionCtf jobs (the first one's row of a movie
    two of them have), so a joined extraction has one micrographs job. Their optics must agree."""
    from .pipeline import finish, optics_of
    o = [optics_of(project, m) for m in mcs]
    for m, x in zip(mcs[1:], o[1:]):
        if (abs(x.voltage_kv - o[0].voltage_kv) > 1e-3 or abs(x.cs_mm - o[0].cs_mm) > 1e-3 or abs(x.q0 - o[0].q0) > 1e-4
                or x.no_ctf != o[0].no_ctf or x.phase_flip != o[0].phase_flip
                or bool(m.params.get("stain")) != bool(mcs[0].params.get("stain"))):
            raise ValueError(f"ParticleSets: {mcs[0].name} and {m.name} have different optics (kV, Cs, amplitude contrast "
                             f"or CTF mode): particles of both cannot be one extraction")
    p0 = mcs[0].params
    params = dict(imported=True, joined=job.id, made_by=job.id, source="joined " + ", ".join(m.name for m in mcs),
                  kv=p0["kv"], cs_mm=p0["cs_mm"], amp_contrast=p0["amp_contrast"], apix=p0.get("apix"),
                  bin=p0.get("bin", 1.0), figures="none", stain=bool(p0.get("stain")))
    if "ctf" in p0:
        params["ctf"] = p0["ctf"]
    # Sources that all fit the phase plate's shift (phase_shift fit, one search range): the join too, so a refit "as the
    # source" fits it as theirs would. Any other join with fitted phases stays off and its refit must name a mode
    # (ctfrefit.refit_params).
    ranges = {(m.params.get("phase_min_deg"), m.params.get("phase_max_deg")) for m in mcs}
    if all(m.params.get("phase_shift") == "fit" for m in mcs) and len(ranges) == 1:
        params["phase_shift"] = "fit"
        params.update({k: p0[k] for k in ("phase_min_deg", "phase_max_deg") if p0.get(k) is not None})
    from .ctfrefit import motion_source               # (a CTF refit: how its source read the movies)
    flips = {bool(motion_source(project, m).params.get("flip_y")) for m in mcs}
    if len(flips) == 1 and all("flip_y" in m.params or not m.params.get("imported") for m in mcs):
        params["flip_y"] = flips.pop()                   # how its micrographs' movies were read (deeppick.frame_mismatch)
    mc = project.new_job("MotionCtf", params, [m.id for m in mcs], f"joined{job.id:03d}")
    with project._db() as c:
        for m in mcs:
            c.execute("INSERT OR IGNORE INTO micrographs SELECT ?, movie_id, path, apix, ny, nx, defocus_u, defocus_v, "
                      "defocus_angle, ctf_fit_res, meta, created FROM micrographs WHERE job_id=?", (mc.id, m.id))
        # Inspect the rows actually retained by the join. Auto sources may have no
        # plate at all. A mixed join needs a zero-filled particle column on plain rows.
        has_phase = supplied = False
        for (raw,) in c.execute("""SELECT meta FROM micrographs WHERE job_id=? AND instr(meta, '"phase_shift_deg"')""",
                                (mc.id,)):
            meta = json.loads(raw)
            if meta.get("phase_shift_deg"):
                has_phase = True
                if meta.get("ctf_source") in ("relion", "cryosparc"):
                    supplied = True
                    break
    if has_phase:
        project.update_params(mc, catalog_phase=True, given_phase=supplied)
    finish(project, mc)
    log(f"[particlesets] micrographs of {', '.join(m.name for m in mcs)} in {mc.name}")
    return project.job(mc.id)


def _out_dtype(project: Project, rows: pd.DataFrame, s: ParticleSetsSettings) -> str:
    if s.dtype != "auto":
        return s.dtype
    from . import scratch
    from .particlestore import open_stack
    for f in pd.unique(rows["stack"]):
        with open_stack(scratch.local_path(project.abs(f))) as m:
            if m.stored not in (np.float16, np.int8):      # (a compact stack's values fit float16)
                return "float32"
    return "float16"


def _write_stacks(project: Project, ex: Job, rows: pd.DataFrame, s: ParticleSetsSettings, log,
                  batch: int = 1024) -> tuple[list, np.ndarray, np.ndarray]:
    """New image files of the rows (in their order): n_stacks files, per_stack particles each, or one per micrograph;
    white protein (each image times its sign), in the Extract job ex's particle_format. Returns (paths, stack_id per
    row, slice per row)."""
    from . import scratch
    from .particlestore import StackWriter, ext_for, job_format, open_stack
    n = len(rows)
    box = int(rows["box"].iloc[0])
    apix = float(rows["apix"].iloc[0])
    if s.n_stacks > 0:
        per = math.ceil(n / s.n_stacks)
        sid = np.arange(n) // per
        if math.ceil(n / per) < min(s.n_stacks, n):     # (5 particles in 4 files: 2 per file made 3 files) - this
            sid = np.arange(n) * s.n_stacks // n        # many files, sizes differing by one at most
    elif s.per_stack > 0:
        sid = np.arange(n) // s.per_stack
    else:
        sid = np.unique(rows["movie_id"].to_numpy(np.int64), return_inverse=True)[1].reshape(-1)
    fmt = job_format(ex)
    dtype = _out_dtype(project, rows, s) if fmt == "mrcs" else "float16"
    folder = os.path.join(ex.data_path, "Particles")
    os.makedirs(folder, exist_ok=True)
    src = rows["stack"].to_numpy(object)
    sl = rows["slice"].to_numpy(np.int64)
    sign = rows["sign"].to_numpy(np.float32) if "sign" in rows else np.ones(n, np.float32)
    paths, slices = [], np.zeros(n, np.int64)
    t0, done = time.perf_counter(), 0
    for k in range(int(sid.max()) + 1 if n else 0):
        at = np.flatnonzero(sid == k)
        path = os.path.join(folder, f"stack_{k + 1:05d}{ext_for(fmt)}")
        out = StackWriter(path, len(at), box, apix, fmt, dtype)
        try:
            for f in pd.unique(src[at]):
                rr = at[src[at] == f]
                with open_stack(scratch.local_path(project.abs(f))) as m:
                    for a in range(0, len(rr), batch):
                        r = rr[a:a + batch]
                        o = np.argsort(sl[r], kind="stable")
                        img = m.read(sl[r][o]) * sign[r][o][:, None, None]
                        out.put(np.searchsorted(at, r[o]), img)
                done += len(rr)
            out.close()
        except BaseException:
            out.abort()
            raise
        slices[at] = np.arange(len(at))
        paths.append(path)
        log(f"[particlesets] {done:,} of {n:,} images written ({time.perf_counter() - t0:.0f} s)")
    return paths, sid, slices


def _joined_extract(project: Project, job: Job, rows: pd.DataFrame, stacks: list, s: ParticleSetsSettings,
                    log) -> Job:
    """An Extract job of its own for particles of several extractions, or for new image files (stacks write): every
    row with its uid, centre, CTF and per-particle columns; images referenced in place (stacks.json, a sign per file)
    or written (_write_stacks)."""
    from .pipeline import ExtractSettings, finish
    if s.stacks != "write" and "sign" in rows:      # (one sign per referenced file: checked before anything is made)
        code, u = pd.factorize(rows["stack"])                   # (hashing: linear in the rows)
        fcode, files = pd.factorize(pd.Series([project.abs(x) for x in u], dtype=object))
        per = pd.DataFrame({"f": fcode[code], "s": rows["sign"].to_numpy(np.float32)})
        n_sign = per.groupby("f", sort=False)["s"].nunique()
        mixed = [files[int(f)] for f in n_sign.index[n_sign.to_numpy() > 1]]
        if mixed:                   # (the rows read with the other sign would be inverted)
            raise ValueError(f"{len(mixed)} image file(s) are read with both contrast signs by the inputs (e.g. "
                             f"{os.path.basename(str(mixed[0]))}: imported once with protein dark, once white): "
                             f"stacks \"reference\" keeps one sign per file; use stacks \"write\" (new files, "
                             f"white protein)")
    mcs = []
    for st in stacks:
        m = int(st.params["micrographs"])
        if m not in mcs:
            mcs.append(m)
    mc = project.job(mcs[0]) if len(mcs) == 1 else _joined_micrographs(project, job, [project.job(m) for m in mcs], log)
    base = next((x if x.type == "Extract" else project.ancestor(x, "Extract") for x in stacks), None)
    bp = base.params if base is not None else {}
    box, apix = int(rows["box"].iloc[0]), float(rows["apix"].iloc[0])
    write = s.stacks == "write"
    particle_a = float(bp.get("particle_a") or 0) or 0.7 * box * apix
    es = ExtractSettings(particle_a=particle_a, raw_box=int(bp.get("src_box") or box), box_px=0,
                         dtype="float32" if not write else (s.dtype if s.dtype != "auto" else "float16"), dark=True)
    params = dict(params_of(es), imported=True, joined=job.id, made_by=job.id, micrographs=mc.id, picks=0,
                  src_box=int(bp.get("src_box") or box), box=box, out_apix=apix,
                  box_a_used=float(bp.get("box_a_used") or box * apix), in_place=not write,
                  source="joined " + ", ".join(x.name for x in stacks))
    from .particlestore import job_format
    params["particle_format"] = job_format(job)          # (the ParticleSets job's: recorded when it was made)
    ex = project.new_job("Extract", params, [mc.id, *[x.id for x in stacks]],
                         f"{job.id:03d}_{'stacks' if write else 'joined'}")
    try:
        cols = dict(uid=rows["uid"].to_numpy(np.int64), x_a=rows["x_a"].to_numpy(np.float32),
                    y_a=rows["y_a"].to_numpy(np.float32))
        for k in ("defocus_u", "defocus_v", "defocus_angle"):
            cols[k] = rows[k].to_numpy(np.float32)
        for k in _COPY_COLS:
            if k in rows:
                cols[k] = pd.to_numeric(rows[k], errors="coerce").to_numpy(np.float32)
        cols.setdefault("score", np.full(len(rows), np.nan, np.float32))
        if "_og" in rows and rows["_og"].nunique() > 1:
            cols["optics_group"] = rows["_og"].to_numpy(np.float32)
        movie = rows["movie_id"].to_numpy(np.int64)
        if write:
            paths, sid, sl = _write_stacks(project, ex, rows, s, log)
            sign = None
        else:
            paths, sid = np.unique(rows["stack"].map(project.abs).to_numpy(object), return_inverse=True)
            sid = sid.reshape(-1)
            sl = rows["slice"].to_numpy(np.int64)
            sign = (rows["sign"].to_numpy(np.float32) if "sign" in rows else np.ones(len(rows), np.float32))
            per_file = np.ones(len(paths), np.float32)
            per_file[sid] = sign
            sign = per_file
        cols.update(slice=sl.astype(np.uint32), stack_id=sid.astype(np.uint32))
        project.write_particles(ex, movie, cols, box, apix, stacks=list(paths), sign=1.0)
        if sign is not None and (sign != 1).any():          # a sign per file (Project.particles reads "signs")
            lst = os.path.join(ex.path, STACK_LIST)
            with open(lst, encoding="utf-8") as f:
                body = json.load(f)
            body["signs"] = [float(x) for x in sign]
            tmp = f"{lst}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(body, f)
            pathmap.replace(tmp, lst)
        summ = finish(project, ex)
        project.set_status(ex, "finished", dict(summ, joined_by=job.name, images="written" if write else "read in place",
                                                stacks=len(paths)))
    except BaseException as e:
        project.set_status(project.job(ex.id), "failed", dict(error=f"made by {job.name}, which failed: {e!r}"[:500]))
        raise
    return project.job(ex.id)


def _subset_jobs(project: Project, job: Job, rows: pd.DataFrame, sets: np.ndarray, base: dict) -> list[Job]:
    """One finished ParticleSets job per subset (params subset_of / subset), its table that subset's particles."""
    out = []
    lab = job.label or f"{job.id:03d}"
    for k in range(int(sets.max()) + 1):
        sel = sets == k
        p = dict(params_of(ParticleSetsSettings(particles=(f"{job.id}:{k + 1}",))), **base, subset_of=job.id,
                 subset=k + 1, made_by=job.id)
        sj = project.new_job("ParticleSets", p, [base["source"], job.id], f"{lab}_set{k + 1}")
        _write_uids(project, sj, rows[sel])
        project.table(sj, "particles").close()
        project.set_status(sj, "finished", dict(particles=int(sel.sum()), subset=f"{k + 1} of {int(sets.max()) + 1}",
                                                subset_of=job.name, share=round(float(sel.mean()), 4)))
        out.append(project.job(sj.id))
    return out


# ------------------------------------------------------------------------------------------------- run
@logged
def run_particlesets(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, ParticleSetsSettings)
    _check(s)
    t0 = time.time()
    rules = parse_rules(s.rules)
    ins = [_resolve(project, r) for r in s.particles]
    summ = dict(inputs=[], particles_in=int(sum(len(r["uids"]) for r in ins)))
    # ---- filter
    kept, filtered = [], {}
    for r in ins:
        if rules:
            u, per = _filter(project, r, rules)
            for k, v in per.items():
                filtered[k] = filtered.get(k, 0) + v
        else:
            u = r["uids"]
        kept.append(u)
        summ["inputs"].append(dict(job=r["job"].name, ref=r["ref"], particles=len(r["uids"]), kept=len(u),
                                   images=r["stack"].name))
        log(f"[particlesets] {r['ref']} ({r['job'].name}): {len(r['uids']):,} particles"
            + (f", {len(u):,} inside the rules" if rules else ""))
    if rules:
        summ["filtered"] = filtered
        summ["filtered_out"] = int(summ["particles_in"] - sum(len(u) for u in kept))
        summ["rules"] = [rule_text(x) for x in rules]
    # ---- join: the first input naming a particle wins
    U = np.concatenate(kept) if kept else np.zeros(0, np.int64)
    I = np.concatenate([np.full(len(u), i) for i, u in enumerate(kept)]) if kept else np.zeros(0, np.int64)
    uniq, first = np.unique(U, return_index=True)
    summ["overlap"] = int(len(U) - len(uniq))
    owner = I[first]
    stacks, sidx = [], np.zeros(len(ins), np.int64)
    for i, r in enumerate(ins):
        ids = [x.id for x in stacks]
        if r["stack"].id not in ids:
            stacks.append(r["stack"])
            ids.append(r["stack"].id)
        sidx[i] = ids.index(r["stack"].id)
    parts = []
    for k, st in enumerate(stacks):
        u = uniq[np.isin(owner, np.flatnonzero(sidx == k))]
        p = _rows(project, st, u)
        if len(p) < len(u):
            raise ValueError(f"ParticleSets: {st.name} lacks {len(u) - len(p):,} of the particles")
        p["_src"] = k
        parts.append(p)
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not len(rows):
        raise ValueError("ParticleSets: no particle left" + (" inside the rules" if rules else ""))
    rows = rows.sort_values("uid", kind="stable").reset_index(drop=True)      # (random choices: by uid, reproducible)
    rows["sign"] = pd.to_numeric(rows["sign"], errors="coerce").fillna(1.0) if "sign" in rows else 1.0
    joined = len(stacks) > 1
    for name, col in (("box sizes", "box"), ("pixel sizes", "apix")):
        v = rows[col].to_numpy(np.float64)
        if np.ptp(v) > 1e-4 * max(abs(v[0]), 1):
            raise ValueError(f"ParticleSets: the inputs have different {name} ({', '.join(f'{x:g}' for x in np.unique(v))}): "
                             "extract them with the same box and pixel size first")
    write = s.stacks == "write"
    if joined or write:
        for st in stacks:
            u = rows["uid"][rows["_src"] == stacks.index(st)].to_numpy(np.int64)
            if _pending_optics(project, st, u):
                raise ValueError(f"ParticleSets: {st.name}'s images are corrected for fitted optics as they are read "
                                 f"(CtfRefine on the fly): they cannot be joined with others or written anew. Join before "
                                 f"the CTF refinement, or refine with stacks = corrected images")
            if st.type == "Subtract" and "copy" in project.table(st, "particles").columns:
                raise ValueError(f"ParticleSets: {st.name} holds symmetry-expanded copies: it cannot be joined or written anew")
    # ---- poses: kept when every input has the poses of one job
    q = [r["poses"] for r in ins]
    poses = q[0] if q[0] is not None and all(x is not None and x.id == q[0].id for x in q) else None
    # poses found upstream of an input (jobinputs.poses_lineage: a selection of 2D classes of refined particles) are
    # not this set's own: recorded as poses_inherited_from, so they stay a default start for the jobs made on it (the
    # start-map and export guards of jobinputs.apply still apply) and never become "the poses it kept"
    from .jobinputs import POSES_INHERITED, poses_inherited
    upstream = poses is not None and any(poses_inherited(project, r["job"]) for r in ins)
    if poses is not None and upstream:
        pcls = []
        summ["poses"] = f"none of its own; 3D poses found upstream: {poses.name}"
    elif poses is not None:
        pcls = sorted({c for r in ins for c in r["classes"]}) if all(r["classes"] for r in ins) else []
        summ["poses"] = f"kept: {poses.name}" + (f" (classes {', '.join(map(str, pcls))})" if pcls else "")
    else:
        pcls = []
        if any(x is not None for x in q):
            why = ("poses of different jobs: " + ", ".join(sorted({x.name for x in q if x is not None}))
                   if len({x.id for x in q if x is not None}) > 1 else "some inputs have no poses")
            summ["poses"] = f"dropped ({why}): images only"
            summ["warnings"] = [f"Poses dropped ({why}): this job holds images only, a refinement of it finds poses and "
                                "half sets anew"]
            summ["validation"] = dict(status="unknown", job=job.name, reasons=[],
                                      summary=f"A join of particles with {why}: no half-set history is carried.")
    # ---- duplicates
    mv = rows["movie_id"].to_numpy(np.int64)
    if s.remove_duplicates:
        from .jobs import _centres, duplicate_distance, match_rows, pick_depths, pose_particles, remove_duplicates
        uid = rows["uid"].to_numpy(np.int64)
        cen = rows[["x_a", "y_a"]].to_numpy(np.float64)
        fit = pd.to_numeric(rows["score"], errors="coerce").fillna(0).to_numpy(np.float64) if "score" in rows \
            else np.ones(len(rows))
        aligned = None
        if poses is not None:
            t = project.table(poses, "particles").read()
            row = match_rows(t["uid"], None, uid)
            ok = row >= 0
            if ok.all() and "shift_x_a" in t:
                aligned = _centres(project, pose_particles(project, poses), uid) + np.stack(
                    [t["shift_x_a"][row], t["shift_y_a"][row]], 1)
                if "fit" in t or "maxprob" in t:
                    fit = np.asarray(t["fit"] if "fit" in t else t["maxprob"], np.float64)[row]
        try:
            dist = float(s.duplicate_a) or duplicate_distance(project, stacks[0])
        except (ValueError, KeyError, TypeError):
            dist = 0.0
        if not dist > 0:
            if float(s.duplicate_a or 0) > 0 or len(ins) > 1:
                raise ValueError("ParticleSets remove_duplicates: no picking diameter is known here: set duplicate_a")
            log("[particlesets] duplicates not checked: no picking diameter is known (set duplicate_a)")
        else:
            keep, dinfo = remove_duplicates(project, job, stacks[0], uid, mv, fit, aligned=aligned, picked=cen,
                                            group=_filament_keys(rows), dist=dist, log=log,
                                            depth=pick_depths(project, stacks, uid))   # (each input's own picker)
            summ["duplicates_removed"] = int(dinfo["duplicates_removed"])
            summ["duplicate_a"] = round(dist, 1)
            rows = rows[keep].reset_index(drop=True)
    elif len(ins) > 1:              # a join of several pickers' particles: the same particle picked twice?
        from .jobs import duplicate_distance, near_duplicates, pick_depths
        try:
            dist = float(s.duplicate_a) or duplicate_distance(project, stacks[0])
        except (ValueError, KeyError):
            dist = 0.0
        if dist > 0:
            own = owner[np.searchsorted(uniq, rows["uid"].to_numpy(np.int64))]
            near = near_duplicates(rows[["x_a", "y_a"]].to_numpy(np.float64), mv, dist, group=own,
                                   depth=pick_depths(project, stacks, rows["uid"].to_numpy(np.int64)))
            if near.any():
                summ["near_duplicates"] = int(near.sum())
                w = (f"{int(near.sum()):,} particles of different inputs lie within {dist:.0f} A of each other on one "
                     "micrograph (the same particle picked twice?) and remove_duplicates is off: if both go into one "
                     "refinement they can land in both half sets and inflate its FSC. Turn on remove_duplicates, or check "
                     "the half-set record of the refinement")
                summ["warnings"] = list(summ.get("warnings") or []) + [w]
                log(f"[particlesets] warning: {w}")
    # ---- subset, split
    rng = np.random.default_rng(int(s.seed))
    rows["_og"] = _optics_groups(project, rows, stacks)
    keep, dropped = _subset(rows, rows["_og"].to_numpy(np.int64), s, rng)
    if dropped:
        summ["subset_dropped"] = dropped
        rows = rows[keep].reset_index(drop=True)
        log(f"[particlesets] {len(rows):,} particles after the limits ({', '.join(f'{k} -{v:,}' for k, v in dropped.items())})")
    if not len(rows):
        raise ValueError("ParticleSets: the limits left no particle")
    sets = _split(rows, s, rng) if s.split != "none" else None
    # ---- outputs
    src = _joined_extract(project, job, rows, stacks, s, log) if joined or write else stacks[0]
    if src is not stacks[0]:
        summ["extraction"] = src.name
        summ["images"] = "written anew" if write else "read in place"
        if write:
            summ["stacks_written"] = int(project.summary_of(src).get("stacks") or 0)
    job = _set_inputs(project, job, [src.id] + ([poses.id] if poses is not None else []) + list(job.inputs))
    base = dict(source=src.id, poses=poses.id if poses is not None and not upstream else None, poses_classes=pcls,
                **{POSES_INHERITED: poses.id if upstream else None})
    project.update_params(job, **base)
    _write_uids(project, job, rows, sets)
    project.table(job, "particles").close()
    summ["particles"] = int(len(rows))
    summ["micrographs"] = int(rows["movie_id"].nunique())
    if sets is not None:
        subs = _subset_jobs(project, job, rows, sets, base)
        project.update_params(job, subsets=[x.id for x in subs])
        n = np.bincount(sets)
        summ["subsets"] = len(subs)
        summ["subset_table"] = [dict(subset=k + 1, job=x.name, particles=int(n[k]), share=round(float(n[k] / n.sum()), 4))
                                for k, x in enumerate(subs)]
        for k, x in enumerate(subs[:12]):
            summ[f"subset_{k + 1}"] = f"{int(n[k]):,} particles ({x.name}; {job.id}:{k + 1})"
        log(f"[particlesets] {len(subs)} subsets ({s.split}): " + ", ".join(f"{int(c):,}" for c in n))
    if poses is not None and not upstream:
        from .validation import carried
        v = carried(project, poses)
        if v is not None:
            summ["validation"] = v
    summ["seconds"] = round(time.time() - t0, 1)
    log(f"[particlesets] {len(rows):,} particles of {summ['micrographs']:,} micrographs in {job.name}"
        + (f" (overlap {summ['overlap']:,})" if summ["overlap"] else ""))
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if not s.get("particles"):
        return ""
    out = f"{int(s['particles']):,} ptcls"
    if s.get("subsets"):
        out += f" · {s['subsets']} sets"
    if s.get("subset"):
        out += f" · set {s['subset']}"
    if s.get("stacks_written"):
        out += f" · {s['stacks_written']} stacks"
    return out


def spec():
    """The ParticleSets entry of jobs.registry()."""
    return JobSpec("ParticleSets", "join particle jobs, filter them by their values, take a random subset or split "
                   "them into subsets (random, by micrograph, by time, by optics group, by filament), optionally into "
                   "new image files", ParticleSetsSettings,
                   (Input("particles", (), kind="particles", many=True, setting=True, exclude=("SymExpand",),
                          doc="the particle jobs (an Extract, Select, refinement, 'job:class' ...); the first one naming "
                              "a particle wins"),),
                   particlesets_job, run_particlesets, key=key, holds=("images",))
