# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MicrographSubset job ("Micrograph subset"): a set of one Motion & CTF job's micrographs made from other sets, the
micrographs' statistics, their picks and a random draw.

    j = subset_job(project, None, MicrographSubsetSettings(sets=(curate.id, starred.id), operation="union",
                                                          limits=("ctf_fit_a<=5",), random_n=200, seed=3))
    run_subset(project, j)                                       data/jNNN_set.json, subset.csv, subset.png

The steps, always in this order (each on what the step before kept; the summary's `steps` records the count after
each one):
    1. sets       the micrographs of the `sets` jobs (a Motion & CTF job: all of its micrographs; a Curate, Starred,
                  Best micrographs or another Micrograph subset job: those it accepts, curate.rejected) combined by
                  `operation`: intersection (in every set), union (in any), difference (in the first set and in none
                  of the others; a Motion & CTF job first: every micrograph not in the other sets)
    2. limits     each "statistic<=value" / ">=" / "<" / ">" of `limits` on curate.micrograph_table's columns (the
                  values a Curate job judges); a micrograph without the value fails the limit (counted per limit)
    3. picks      min_picks / max_picks: the kept picks of the `picks` job on the micrograph (a picking job's picks
                  table), or its particles (an Extract's, a Select's); a micrograph that job has no row for fails
    4. random     random_n micrographs, or random_fraction of them, drawn with `seed` from what is left (the same
                  inputs and seed give the same set)
The set is a snapshot (data/jNNN_set.json: the movie ids): micrographs made after the run are not in it. As every
micrograph set job (project.SET_JOBS) it is stored with micrographs = its Motion & CTF job; given as the micrographs of
a picking job it is that job's `curate`, and curate.accepted asks accepted() here - the pickers, an Extract of their
picks, the scheduler's chain (pipeline._takes) and the Live session read it the same way. A LIGHT_JOB on the CPU.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import pathmap
from .jobrules import PICK2D_JOB_TYPES
from .jobspec import Input, JobSpec, params_of, settings_of
from .plotstyle import STATUS, T, grid_y, note, plt, themed, title, top
from .project import SET_JOBS, Job, Project, logged

SET = "set.json"
OPERATIONS = ("intersection", "union", "difference")
SET_TYPES = ("MotionCtf",) + SET_JOBS
COUNT_PICKS = PICK2D_JOB_TYPES                       # kept picks per micrograph (the picks table's n_kept)
COUNT_PARTICLES = ("Extract", "Select")              # particles per micrograph
STATISTICS = ("ctf_fit_a", "defocus_a", "astigmatism_a", "ctf_score", "phase_shift_deg", "ctf_tilt_deg", "drift_a",
              "local_rms_a", "ice_a", "ice_ring", "ctf_rings")     # curate.micrograph_table's numeric columns
_OPS = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater}
_LIMIT = re.compile(r"^\s*([a-z_]+)\s*(<=|>=|<|>)\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


@dataclass
class MicrographSubsetSettings:
    sets: tuple = ()                    # the micrograph sets combined first (1 or more, all of one Motion & CTF job): a
                                        # Motion & CTF job (all its micrographs), Curate, Starred, Best micrographs or
                                        # another Micrograph subset job (the micrographs it accepts)
    operation: str = "intersection"     # how the sets combine: intersection (in every set), union (in any set),
                                        # difference (in the first set and in none of the others)
    limits: tuple = ()                  # limits on the micrographs' statistics, applied second, each "statistic<=value"
                                        # (or >=, <, >): ctf_fit_a, defocus_a, astigmatism_a (Å), ctf_score,
                                        # phase_shift_deg, ctf_tilt_deg, drift_a, local_rms_a (Å), ice_a (Å above the
                                        # thinnest), ice_ring (%), ctf_rings; a micrograph without the value fails it
    min_picks: int = 0                  # applied third: at least this many kept picks (an Extract or Select: particles)
                                        # of the picks input on the micrograph; 0: no lower limit
    max_picks: int = -1                 # at most this many picks on the micrograph (0: micrographs picked with none);
                                        # -1: no upper limit
    random_n: int = 0                   # applied last: this many micrographs drawn at random from what is left; 0: all
    random_fraction: float = 0.0        # or this share of them (0 - 1), drawn at random; 0: all. Not with random_n
    seed: int = 1                       # the random draw's seed: the same inputs and seed give the same micrographs


def parse_limits(limits) -> list[tuple[str, str, float]]:
    """("ctf_fit_a<=5", ...) -> [(statistic, operator, value)]; ValueError names what is wrong."""
    out = []
    for x in limits or ():
        m = _LIMIT.match(str(x))
        if not m:
            raise ValueError(f"limits: {x!r} is not statistic<=value (or >=, <, >), e.g. ctf_fit_a<=5")
        if m.group(1) not in STATISTICS:
            raise ValueError(f"limits: {m.group(1)!r} is not a micrograph statistic (one of {', '.join(STATISTICS)})")
        out.append((m.group(1), m.group(2), float(m.group(3))))
    return out


def check(s: MicrographSubsetSettings):
    if s.operation not in OPERATIONS:
        raise ValueError(f"operation {s.operation!r}: one of {', '.join(OPERATIONS)}")
    parse_limits(s.limits)
    if int(s.min_picks) < 0:
        raise ValueError("min_picks: 0 or more")
    if int(s.max_picks) < -1:
        raise ValueError("max_picks: -1 (no limit) or 0 or more")
    if int(s.max_picks) >= 0 and int(s.max_picks) < int(s.min_picks):
        raise ValueError(f"max_picks {s.max_picks} is below min_picks {s.min_picks}: no micrograph could pass")
    if int(s.random_n) < 0:
        raise ValueError("random_n: 0 or more")
    if not 0.0 <= float(s.random_fraction) <= 1.0:
        raise ValueError("random_fraction: a share from 0 to 1")
    if int(s.random_n) and float(s.random_fraction):
        raise ValueError("give random_n or random_fraction, not both")
    if int(s.seed) < 0:
        raise ValueError("seed: 0 or more")


def _ref(r) -> int | str:
    t = str(r).split(":")[0].strip()
    return int(t) if t.lstrip("-").isdigit() else t


def motion_of(project: Project, j: Job) -> Job | None:
    """The Motion & CTF job whose micrographs a set job holds (a MotionCtf job: itself)."""
    if j.type == "MotionCtf":
        return j
    mid = j.params.get("micrographs")
    if mid in (None, "", 0):
        return None
    try:
        return project.job(int(mid))
    except (KeyError, ValueError, LookupError):
        return None


def resolve(project: Project, picks, s: MicrographSubsetSettings) -> tuple[list[Job], Job, Job | None]:
    """Every check of a subset's settings and inputs, nothing made (make, jobs.check_job, a settings change and the
    run ask it; an input made again: scheduler._set_moves): (the set jobs, their Motion & CTF job, the picks job or
    None). ValueError says what is wrong."""
    check(s)
    if not s.sets:
        raise ValueError("sets: give one or more micrograph sets (a Motion & CTF job stands for all its micrographs)")
    sets = []
    for r in s.sets:
        j = project.job(_ref(r))
        if j.type not in SET_TYPES:
            raise ValueError(f"sets: {j.name} is a {j.type} job; a micrograph set is a {'/'.join(SET_TYPES)} job")
        if j.id in (x.id for x in sets):
            raise ValueError(f"sets: {j.name} is given twice")
        sets.append(j)
    mcs = {getattr(motion_of(project, j), "id", None) for j in sets}
    if None in mcs:
        bad = next(j for j in sets if motion_of(project, j) is None)
        raise ValueError(f"sets: {bad.name} holds no micrographs yet")
    if len(mcs) != 1:
        raise ValueError("sets: every set must hold micrographs of one Motion & CTF job (" + ", ".join(
            f"{j.name}: {motion_of(project, j).name}" for j in sets) + ")")
    mc = project.job(mcs.pop())
    pj = None
    if picks not in (None, "", 0, "0"):
        pj = project.job(_ref(picks))
        if pj.type not in COUNT_PICKS + COUNT_PARTICLES:
            raise ValueError(f"picks: {pj.name} is a {pj.type} job; picks are counted on a "
                             f"{'/'.join(COUNT_PICKS + COUNT_PARTICLES)} job")
    elif int(s.min_picks) > 0 or int(s.max_picks) >= 0:
        raise ValueError("min_picks / max_picks count the picks of a job: give it as the picks input")
    return sets, mc, pj


def subset_job(project: Project, picks, s: MicrographSubsetSettings, label: str = "") -> Job:
    """A MicrographSubset job (queued). picks: the job whose picks (or particles) per micrograph min_picks / max_picks
    count (None: no such limit)."""
    sets, mc, pj = resolve(project, picks, s)
    params = dict(params_of(s), sets=[j.id for j in sets], micrographs=mc.id, picks=pj.id if pj is not None else 0)
    ins = [j.id for j in sets] + ([pj.id] if pj is not None and pj.id not in (j.id for j in sets) else [])
    return project.new_job("MicrographSubset", params, ins,
                           label or (s.operation[:5] + "_" + "_".join(f"{j.id:03d}" for j in sets[:4])))


# ------------------------------------------------------------------------------------------------- the steps
def members(project: Project, j: Job, ids: list[int]) -> set[int]:
    """The micrographs among ids that a set job holds now (a Motion & CTF job: all of them)."""
    if j.type == "MotionCtf":
        return set(ids)
    from .curate import rejected
    out = rejected(project, j, ids, strict=True)     # (a set job that has not run: refused, not read as empty)
    return set(ids) - out


def combine(parts: list[set], operation: str) -> set:
    """The sets combined: intersection (in every one), union (in any), difference (in the first, in none of the rest)."""
    if not parts:
        return set()
    if operation == "intersection":
        return set.intersection(*parts)
    if operation == "union":
        return set.union(*parts)
    if operation == "difference":
        return parts[0].difference(*parts[1:])
    raise ValueError(f"operation {operation!r}: one of {', '.join(OPERATIONS)}")


def apply_limits(df: pd.DataFrame, ids: list[int], lims, reached: dict | None = None) -> tuple[list[int], list[dict]]:
    """Each limit in turn on the micrographs left: (kept ids, one record per limit: what, before, kept, no_value).
    reached: {limit index: the micrographs that reached it} filled in."""
    v_of = df.set_index("movie_id")
    out = list(ids)
    rec = []
    for n, (col, op, val) in enumerate(lims):
        if reached is not None:
            reached[n] = set(out)
        v = v_of[col].reindex(out).to_numpy(float) if len(out) else np.zeros(0)
        have = np.isfinite(v)
        ok = have & _OPS[op](np.where(have, v, 0.0), val)
        rec.append(dict(step="limit", what=f"{col} {op} {val:g}", statistic=col, op=op, value=val, before=len(out),
                        kept=int(ok.sum()), no_value=int((~have).sum())))
        out = [m for m, k in zip(out, ok) if k]
    return out, rec


def pick_counts(project: Project, pj: Job) -> dict[int, int]:
    """{movie id: kept picks} of a picking job, {movie id: particles} of an Extract / Select job; micrographs the job
    has no row for are not in it."""
    with project._db() as c:
        if pj.type in COUNT_PICKS:
            return {int(m): int(n or 0) for m, n in c.execute("SELECT movie_id, n_kept FROM picks WHERE job_id=?",
                                                               (pj.id,))}
        n = {int(m): int(k or 0) for m, k in c.execute("SELECT movie_id, n FROM chunks WHERE job_id=?", (pj.id,))}
    if pj.type == "Select" and not n and os.path.isdir(os.path.join(pj.path, "particles")):   # its own table's
        # segments (an Extract's rows count only once its chunks row is in: a row without one is an unfinished write)
        sid, cnt = project.table(pj, "particles").segments()
        n = {int(m): int(k) for m, k in zip(sid.tolist(), cnt.tolist())}
    return n


def apply_picks(counts: dict, ids: list[int], lo: int, hi: int) -> tuple[list[int], dict]:
    """min / max picks per micrograph (hi -1: none); a micrograph without a row fails."""
    keep = [m for m in ids if m in counts and counts[m] >= lo and (hi < 0 or counts[m] <= hi)]
    what = f"picks ≥ {lo}" if hi < 0 else f"picks ≤ {hi}" if lo <= 0 else f"{lo} ≤ picks ≤ {hi}"
    return keep, dict(step="picks", what=what, before=len(ids), kept=len(keep),
                      no_value=sum(m not in counts for m in ids))


def draw(ids: list[int], n: int, fraction: float, seed: int) -> tuple[list[int], dict | None]:
    """A random n (or fraction) of ids, by seed, from the sorted ids: the same ids and seed give the same draw."""
    ids = sorted(int(m) for m in ids)
    if not (n or fraction):
        return ids, None
    k = min(int(n) if n else int(round(float(fraction) * len(ids))), len(ids))
    rng = np.random.default_rng(int(seed))
    pick = sorted(ids[i] for i in rng.choice(len(ids), size=k, replace=False)) if k else []
    what = f"random {int(n)}" if n else f"random {100 * float(fraction):g} %"
    return pick, dict(step="random", what=f"{what} (seed {int(seed)})", before=len(ids), kept=len(pick))


def _write_set(job: Job, mc: Job, ids, steps):
    data = dict(version=1, micrographs=mc.id, movie_ids=[int(m) for m in sorted(ids)], steps=steps, made=time.time())
    p = job.out(SET)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    pathmap.replace(tmp, p)


@logged
def run_subset(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, MicrographSubsetSettings)
    t0 = time.perf_counter()
    sets, mc, pj = resolve(project, job.params.get("picks") or None, s)   # (as made: the sets' Motion & CTF job now -
    if int(job.params.get("micrographs") or 0) != mc.id:                  # a set job edited after this one was made)
        log(f"[subset] the sets hold micrographs of {mc.name}: the set is of those")
        project.update_params(job, micrographs=mc.id)
    for j in sets + ([pj] if pj is not None else []):
        if j.id not in (job.inputs or []):
            project.add_inputs(job, j.id)
    every = [int(m) for m in project.micrographs(mc)["movie_id"]]
    warnings = []
    # 1. the sets
    parts = []
    for j in sets:
        m = members(project, j, every)
        parts.append(m)
        log(f"[subset] {j.name}: {len(m):,} of {len(every):,} micrographs")
    ids = sorted(combine(parts, s.operation))
    names = ", ".join(j.name for j in sets)
    steps = [dict(step="sets", what=f"{s.operation} of {names}" if len(sets) > 1 else names,
                  before=len(every), kept=len(ids), per_set={j.name: len(m) for j, m in zip(sets, parts)})]
    # 2. the statistics
    lims = parse_limits(s.limits)
    df = None
    if every:                                        # one universe: the micrographs listed above (also the thinnest ice
        from .curate import micrograph_table         # the thickness is measured from: none made since counts)
        df = micrograph_table(project, mc, movies=every, job_ice=False)
        df = df[df["movie_id"].isin(every)].reset_index(drop=True)
    else:
        df = pd.DataFrame({"movie_id": pd.Series([], dtype=np.int64)})
    reached = {}                                     # each limited step's micrographs before it (the figure's histograms)
    if lims:
        ids, rec = apply_limits(df, ids, lims, reached)
        steps += rec
        for r in rec:
            if r["no_value"]:
                warnings.append(f"{r['no_value']:,} micrographs have no {r['statistic']} value and fail {r['what']}")
    # 3. the picks
    counts = None
    if pj is not None:
        counts = pick_counts(project, pj)
        pm = motion_of(project, pj) if pj.type in COUNT_PICKS else project.ancestor(pj, "MotionCtf")
        if pm is not None and pm.type == "MotionCtf" and pm.id != mc.id:
            warnings.append(f"{pj.name} counts micrographs of {pm.name}, matched to {mc.name} by movie")
        if pj.status != "finished":                  # (a stopped picker that kept its picks: an input as finished)
            warnings.append(f"{pj.name} is {pj.status}: the picks it holds were counted")
    if pj is not None and (int(s.min_picks) > 0 or int(s.max_picks) >= 0):
        reached["picks"] = set(ids)
        ids, rec = apply_picks(counts, ids, int(s.min_picks), int(s.max_picks))
        rec["what"] += f" of {pj.name}"
        steps.append(rec)
        if rec["no_value"]:
            warnings.append(f"{rec['no_value']:,} micrographs not done by {pj.name} fail {rec['what']}")
    # 4. the random draw
    ids, rec = draw(ids, int(s.random_n), float(s.random_fraction), int(s.seed))
    if rec is not None:
        steps.append(rec)
        if s.random_n and s.random_n > rec["before"]:
            warnings.append(f"random_n {s.random_n} is more than the {rec['before']:,} micrographs left: all kept")
    _write_set(job, mc, ids, steps)
    files = {}
    if ids:
        try:
            from .export import _relion_micrographs
            files["relion"] = project.rel(_relion_micrographs(project, mc, movies=list(ids), into=job,
                                                              prefix="subset_"))
        except Exception as e:                       # noqa: BLE001 - the set stands without its RELION file
            log(f"[subset] RELION file not written: {e}")
    if df is not None:                               # (no micrographs: the table's header and the steps' bars)
        out = df.reindex(columns=["movie_id", "stem"] + [c for c in STATISTICS if c in df or not len(df)]).copy()
        if counts is not None:
            out["picks"] = [counts.get(int(m), np.nan) for m in out["movie_id"]]
        out["in_set"] = out["movie_id"].isin(ids)
        out.to_csv(job.out("subset.csv"), index=False, float_format="%.5g")
        try:
            figure(job.out("subset.png"), steps, out, lims, s, pj.name if pj is not None else "", reached)
        except Exception as e:                       # noqa: BLE001 - a figure only
            log(f"[subset] figure not drawn: {e}")
    summ = dict(micrographs=len(every), set_micrographs=len(ids), micrographs_job=mc.name, operation=s.operation,
                sets=[j.name for j in sets], steps=steps, files=files)
    if pj is not None:
        summ["picks_job"] = pj.name
    if warnings:
        summ["warnings"] = warnings
    log(f"[subset] {len(ids):,} of {len(every):,} micrographs of {mc.name}: "
        + " -> ".join(f"{r['what']}: {r['kept']:,}" for r in steps) + f" ({time.perf_counter() - t0:.1f} s)")
    project.set_status(job, "finished", summ)
    return summ


@themed
def figure(path: str, steps: list, df: pd.DataFrame, lims, s, picks_name: str = "", reached: dict | None = None):
    """The micrographs after each step (bars), then each limited statistic (and the picks) of the micrographs that
    reached its step (reached: {limit index or "picks": movie ids}; none: all): in the subset or not, the limit dashed."""
    reached = reached or {}
    panels = [(n, c, op, v) for n, (c, op, v) in enumerate(lims) if c in df][:3]
    show_picks = "picks" in df and (int(s.min_picks) > 0 or int(s.max_picks) >= 0)
    n = 1 + len(panels) + int(show_picks)
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n + 1.0, 3.4), squeeze=False)
    title(fig, "Micrograph subset", f"{steps[-1]['kept']:,} of {steps[0]['before']:,} micrographs")
    fig.subplots_adjust(top=top(fig, 0.85), bottom=0.2, left=0.08, right=0.98, wspace=0.35)
    ax = axes[0, 0]
    labels = ["all"] + [r["what"] if len(r["what"]) <= 28 else r["what"][:27] + "…" for r in steps]
    vals = [steps[0]["before"]] + [r["kept"] for r in steps]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=T.series[0])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("micrographs")
    for yy, v in zip(y, vals):
        ax.text(v, yy, f" {v:,}", va="center", fontsize=8, color=T.ink)
    ax.set_xlim(0, max(vals + [1]) * 1.25)
    ins = df["in_set"].to_numpy(bool)
    mid = df["movie_id"].to_numpy(np.int64)

    def at(k):                                       # the micrographs that reached step k
        return np.isin(mid, list(reached[k])) if k in reached else np.ones(len(mid), bool)
    for ax, (k, c, op, v) in zip(axes.flat[1:], panels):
        x = df[c].to_numpy(float)
        f = np.isfinite(x) & at(k)
        if not f.any():
            note(ax, f"no {c} values")
            continue
        bins = np.histogram_bin_edges(x[f], bins=40)
        ax.hist([x[f & ins], x[f & ~ins]], bins=bins, stacked=True, color=[T.series[0], T.ink3],
                label=["in the subset", "not in it"])
        ax.axvline(v, color=STATUS["warning"], lw=1.2, ls="--")
        ax.set(xlabel=f"{c} ({op} {v:g})", ylabel="micrographs")
        grid_y(ax)
    if show_picks:
        ax = axes.flat[n - 1]
        x = df["picks"].to_numpy(float)
        f = np.isfinite(x) & at("picks")
        if f.any():
            bins = np.histogram_bin_edges(x[f], bins=min(40, max(1, int(np.nanmax(x[f]) - np.nanmin(x[f]) + 1))))
            ax.hist([x[f & ins], x[f & ~ins]], bins=bins, stacked=True, color=[T.series[0], T.ink3],
                    label=["in the subset", "not in it"])
            for lim in (int(s.min_picks) if int(s.min_picks) > 0 else None,
                        int(s.max_picks) if int(s.max_picks) >= 0 else None):
                if lim is not None:
                    ax.axvline(lim, color=STATUS["warning"], lw=1.2, ls="--")
        ax.set(xlabel=f"picks of {picks_name}" if picks_name else "picks", ylabel="micrographs")
        grid_y(ax)
    if n > 1:
        axes.flat[1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(path)


# ------------------------------------------------------------------------------------------- the set as an input
def set_data(job: Job) -> dict:
    p = job.find(SET)
    if p is None:
        raise ValueError(f"{job.name} has no micrograph set yet")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


_acc: dict = {}


def accepted(project: Project, job, movie_id: int) -> bool:
    """Is this micrograph in the job's set (curate.accepted for a Micrograph subset job)? A Job given is used as it is
    (no catalog read per micrograph)."""
    if not isinstance(job, Job):
        job = project.job(job)
    if job.status != "finished":
        raise ValueError(f"{job.name} has not run yet")
    p = job.find(SET)
    key = (os.path.realpath(project.root), job.id)
    stamp = os.stat(p).st_mtime_ns if p else 0
    hit = _acc.get(key)
    if hit is None or hit[0] != stamp:
        hit = (stamp, set(int(m) for m in set_data(job)["movie_ids"]))
        if len(_acc) > 16:
            _acc.clear()
        _acc[key] = hit
    return int(movie_id) in hit[1]


def key(s: dict) -> str:
    if s.get("set_micrographs") is None or s.get("micrographs") is None:
        return ""
    return f"{s['set_micrographs']:,} of {s['micrographs']:,} micrographs"


def spec():
    """The MicrographSubset entry of jobs.registry()."""
    return JobSpec("MicrographSubset", "a micrograph set made from other sets (intersection, union, difference), "
                   "limits on the micrographs' statistics, their number of picks and a random draw, in that order: "
                   "an input of picking jobs as any micrograph set", MicrographSubsetSettings,
                   (Input("sets", SET_TYPES, many=True, setting=True, min_count=1,
                          doc="the micrograph sets combined (a Motion & CTF job: all its micrographs; a Curate, Starred, "
                              "Best micrographs or Micrograph subset job: those it keeps), all of one Motion & CTF job"),
                    Input("picks", COUNT_PICKS + COUNT_PARTICLES, optional=True, no_default=True,
                          doc="the job whose kept picks (an Extract or Select: particles) per micrograph min_picks / "
                              "max_picks count")),
                   subset_job, run_subset, key=key, figures=("subset.png",), holds=("micrographs",))
