# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""MergePicks job: the picks of several picking jobs on the same micrographs as one set (merged by best peak). Two
pickers that find different particles (a blob picker and a learned network, two
templates) are run side by side and their picks merged before extraction:

    per micrograph, every input's kept picks are pooled; picks closer than `min_distance_a` (0: half the particle
    diameter, as Extract's duplicate rule) are one particle, and the pick with the best peak stands for it
    (picking.dedup: greedy, best first)

Scores of different pickers are on different scales (a blob's correlation, a network's probability), so the best peak is
judged by `rule`:
    rank   each pick's score as its percentile among every candidate of its own input on that micrograph, kept or
           not (default; independent of the inputs' thresholds; shrunk towards 0.5 for an input with fewer than
           SMALL_N candidates there). An input without scores (hand or imported picks) and a pick marked `manual`
           win every particle they share
    score  the raw scores (inputs of one picker with other settings)
    first  the input listed first wins, then the next (a priority order); within one input the higher score

`min_sources` 2 or more keeps only particles found by at least that many inputs (a consensus of pickers). The result
is a picks table like any picking job's (score = the kept pick's percentile under rank, else its raw score; columns
raw_score, source (0-based input), n_sources, and `manual` when an input has it), so Extract, Review picks and Export
picks take it unchanged. Under rank the score is a share within one input on one micrograph: a threshold on it removes
about the same share of every micrograph's picks of that input - cut on raw_score for a picker's own scale.

Every input must pick the micrographs of one Motion & CTF job. A micrograph is merged once every input has picked it."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np

from . import pathmap
from .jobspec import Input, JobSpec, params_of
from .project import Job, Project, logged

SOURCES = ("Pick", "DeepPick", "ManualPick", "ReviewPicks", "ImportPicks", "MergePicks")   # (not TemplateMatch:
# its picks carry a 3D pose and defocus each that a merge would mix with posed-less picks; not filament pickers: their
# segments belong to filaments, which a per-pick merge would cut)
RULES = ("rank", "score", "first")
INHERIT = ("micrographs", "diameter_a", "dark")      # read downstream from the first input (Extract's box, contrast)


@dataclass
class MergePicksSettings:
    picks: tuple = ()               # the picking jobs to merge (2 or more), all on the micrographs of one Motion & CTF
                                    # job; listed first = first in the "first" rule and the source of the diameter
    min_distance_a: float = 0.0     # picks closer than this are one particle (A); 0: half the first input's diameter
    rule: str = "rank"              # best peak by: rank (percentile within each input per micrograph, among all its
                                    # candidates), score (raw), first (the order of the inputs); under rank and score
                                    # hand / imported picks without scores and picks marked manual win
    min_sources: int = 1            # keep a particle only when at least this many inputs found it (1: every pick)


def _check(s: MergePicksSettings):
    if s.rule not in RULES:
        raise ValueError(f"rule {s.rule!r}: one of {', '.join(RULES)}")
    if not (isinstance(s.min_sources, int) and 1 <= s.min_sources <= max(1, len(s.picks))):
        raise ValueError(f"min_sources {s.min_sources!r}: from 1 to the number of inputs ({len(s.picks)})")
    if not (float(s.min_distance_a) >= 0):
        raise ValueError(f"min_distance_a {s.min_distance_a!r}: 0 or more")
    if len(s.picks) < 2:
        raise ValueError("give two or more picking jobs to merge")


def _motion(project: Project, j: Job) -> Job | None:
    return project.ancestor(j, ("MotionCtf",))


def mergepicks_job(project: Project, s: MergePicksSettings, label: str = "") -> Job:
    _check(s)
    srcs = []
    for r in s.picks:
        j = project.job(int(str(r).split(":")[0]))
        if j.type not in SOURCES:
            raise ValueError(f"{j.name} is a {j.type} job: Merge picks takes {', '.join(SOURCES)}")
        if j.id in (x.id for x in srcs):
            raise ValueError(f"{j.name} is given twice")
        if float(j.params.get("filament_width_a") or 0) > 0:
            raise ValueError(f"{j.name} picks filaments: its segments belong to filaments, which a merge per pick "
                             "would cut - Merge picks takes particle picks only")
        srcs.append(j)
    mcs = {getattr(_motion(project, j), "id", None) for j in srcs}
    if len(mcs) != 1 or None in mcs:
        raise ValueError("every input must pick the micrographs of one Motion & CTF job (" +
                         ", ".join(f"{j.name}: {getattr(_motion(project, j), 'name', 'none')}" for j in srcs) + ")")
    first = srcs[0]
    params = dict(params_of(s), picks=[j.id for j in srcs],
                  **{k: first.params[k] for k in INHERIT if k in first.params})
    cur = {str(j.params.get("curate")) for j in srcs}
    if len(cur) == 1 and first.params.get("curate") not in (None, ""):
        params["curate"] = first.params["curate"]       # (one micrograph gate for all: kept; else each input's own)
    return project.new_job("MergePicks", params, [j.id for j in srcs],
                           label or "merge_" + "_".join(f"{j.id:03d}" for j in srcs[:4]))


# --------------------------------------------------------------------------------------------------- the merge
def percentile(score: np.ndarray) -> np.ndarray:
    """Each score's rank among these as a share in (0, 1] (ties: their mean rank); NaN scores rank lowest."""
    n = len(score)
    if n == 0:
        return np.zeros(0, np.float64)
    from scipy.stats import rankdata
    s = np.where(np.isfinite(score), score, -np.inf)
    return rankdata(s, method="average") / n


SMALL_N = 10        # rank: an input with fewer candidates than this on a micrograph has its percentile shrunk towards
#                     0.5 by n / SMALL_N - 3 weak picks ranked 0.33 / 0.67 / 1.0 beat a blob's 0.31 / 0.36 / 0.48 on
#                     every shared particle: the percentile alone rewards an input for having few picks
HAND = 2.0          # rank / score: the value of an unscored input's pick (hand picks, imported picks: no score or one
#                     constant score) and, + HAND, of a pick marked `manual` - above every percentile, so the user's pick
#                     is never replaced by a scored pick beside it (its 0.525 lost 12 of 20 shared particles: P1-5 a)


def rank_in(score: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Each score's percentile among ref (one input's every candidate on the micrograph, kept or not: the value does
    not depend on its threshold, so a threshold changed on one input never changes which pick wins a shared particle
    - it changed the winner for 5 of 10 true particles), in (0, 1], ties their mean rank, shrunk
    towards 0.5 when ref holds fewer than SMALL_N."""
    s = np.where(np.isfinite(score), score, -np.inf)
    r = np.sort(np.where(np.isfinite(ref), ref, -np.inf))
    n = len(r)
    if n == 0:
        return np.full(len(s), 0.5)
    lo, hi = np.searchsorted(r, s, "left"), np.searchsorted(r, s, "right")
    p = np.clip((lo + 1 + np.maximum(hi, lo + 1)) / 2.0 / n, 1.0 / n, 1.0)   # (mean rank of ties; a score outside ref: its place)
    return 0.5 + (p - 0.5) * min(1.0, n / SMALL_N)


def merge(xy: list, score: list, dist: float, rule: str = "rank", min_sources: int = 1, ref: list | None = None,
          unscored: list | None = None, manual: list | None = None) -> dict:
    """One micrograph: xy[i] (n_i, 2) and score[i] (n_i,) of input i's kept picks -> the merged picks: xy, score (the
    value the best peak was judged by; rank: the percentile, at most 1), raw_score, source, n_sources, manual (0 / 1),
    index (of each into the inputs' picks in order). ref[i]: input i's every candidate score on the micrograph (rank;
    None: its kept picks'). unscored[i]: input i has no usable score (None: no finite score) - under rank and score
    its picks win every shared particle; manual[i]: per pick, 1 for a pick by hand (it wins as well)."""
    from scipy.spatial import cKDTree
    from .picking import dedup
    n_in = len(xy)
    xs = [np.asarray(a, np.float64).reshape(-1, 2) for a in xy]
    ss = [np.asarray(b, np.float64).reshape(-1) for b in score]
    refs = [np.asarray(r, np.float64).reshape(-1) for r in ref] if ref is not None else ss
    hand = list(unscored) if unscored is not None else [not np.isfinite(r).any() for r in refs]
    mans = [np.asarray(m, np.float64).reshape(-1) if m is not None else np.zeros(len(a))
            for m, a in zip(manual, xs)] if manual is not None else [np.zeros(len(a)) for a in xs]
    if rule == "rank":
        vs = [np.full(len(b), HAND) if h else rank_in(b, r) for b, r, h in zip(ss, refs, hand)]
    elif rule == "score":
        vs = [np.full(len(b), np.inf) if h else np.where(np.isfinite(b), b, -np.inf) for b, h in zip(ss, hand)]
    else:                                            # first: the input order, then the score within an input
        vs = [(n_in - i) + 0.5 * percentile(b) for i, b in enumerate(ss)]
    if rule != "first":                              # (a pick by hand wins a close pair, as in Extract)
        vs = [np.where(m > 0, (HAND + v if rule == "rank" else np.inf), v) for v, m in zip(vs, mans)]
    allxy = np.concatenate(xs) if xs else np.zeros((0, 2))
    allv = np.concatenate(vs) if vs else np.zeros(0)
    raw = np.concatenate(ss) if ss else np.zeros(0)
    src = np.concatenate([np.full(len(a), i, np.int32) for i, a in enumerate(xs)]) if xs else np.zeros(0, np.int32)
    # each pick: how many inputs have a pick within the distance (its own included) - counted before any pick is
    # dropped, so a consensus (min_sources) is judged on every input's picks, then the best peak among those agreed on
    nsrc = np.zeros(len(allxy), np.int32)
    for a in xs:
        if len(a) and len(allxy):
            d, _ = cKDTree(a).query(allxy, k=1, distance_upper_bound=max(dist, 1e-6))
            nsrc += np.isfinite(d).astype(np.int32)
    ok = np.flatnonzero(nsrc >= int(min_sources))
    keep = dedup(allxy[ok], allv[ok], dist) if len(ok) else np.zeros(0, bool)
    sel = ok[keep]
    value = allv[sel]
    if rule == "first":                              # (the stored score: the percentile, not the priority offset)
        value = value - (n_in - src[sel])
        value = value / 0.5
    elif rule == "rank":                             # (the stored score: a share, at most 1 - a hand pick's is 1)
        value = np.minimum(value, 1.0)
    else:                                            # (score: a hand pick keeps its own value)
        value = np.where(np.isfinite(value), value, raw[sel])
    allman = np.concatenate(mans) if mans else np.zeros(0)
    return dict(xy=allxy[sel], score=value, raw_score=raw[sel], source=src[sel], n_sources=nsrc[sel],
                manual=(allman[sel] > 0).astype(np.int8), index=sel)


def _distance(project: Project, job: Job, srcs: list) -> float:
    d = float(job.params.get("min_distance_a") or 0)
    if d > 0:
        return d
    dia = float(srcs[0].params.get("diameter_a") or 0)
    if dia <= 0:
        raise ValueError(f"{srcs[0].name} has no particle diameter (diameter_a): set min_distance_a")
    return 0.5 * dia


OWN = ("xy_a", "keep", "threshold", "score", "raw_score", "source", "n_sources")   # (the merge's own columns)


def _kept(project: Project, j: Job, mid: int) -> dict:
    """One input's kept picks on a micrograph: xy_a, score and its other per-pick columns; _all: every candidate's
    score (kept or not: rank_in's reference), _hand: no usable score (none finite, or one value for every candidate -
    hand or imported picks)."""
    z = project.picks(j, mid)
    k = np.asarray(z["keep"], bool)
    n = len(k)
    out = {c: np.asarray(v)[k] for c, v in z.items() if c not in ("keep", "threshold") and np.ndim(v) >= 1
           and len(v) == n}
    out["xy_a"] = np.asarray(z["xy_a"], np.float64)[k]
    every = np.asarray(z.get("score", np.full(n, np.nan)), np.float64).reshape(-1)
    out["score"] = every[k]
    fin = every[np.isfinite(every)]
    out["_all"] = every
    from .jobrules import HAND_PICK_TYPES
    out["_hand"] = not len(fin) or (np.ptp(fin) == 0 and (len(fin) >= 2 or j.type in HAND_PICK_TYPES))
    return out


def merge_movies(project: Project, job: Job, movie_ids, log=print) -> dict:
    """Merge these micrographs (each picked by every input) into the job's picks table; returns counts."""
    srcs = [project.job(i) for i in job.params["picks"]]
    dist = _distance(project, job, srcs)
    rule = job.params.get("rule", "rank")
    need = int(job.params.get("min_sources") or 1)
    n_in = n_out = 0
    per_src = np.zeros(len(srcs), np.int64)
    for mid in movie_ids:
        ins = [_kept(project, j, int(mid)) for j in srcs]
        n_in += sum(len(z["xy_a"]) for z in ins)
        has_man = any("manual" in z for z in ins)
        m = merge([z["xy_a"] for z in ins], [z["score"] for z in ins], dist, rule, need,
                  ref=[z["_all"] for z in ins], unscored=[z["_hand"] for z in ins],
                  manual=[z.get("manual") for z in ins] if has_man else None)
        n_out += len(m["xy"])
        per_src += np.bincount(m["source"], minlength=len(srcs))
        cols = dict(xy_a=m["xy"], score=m["score"], raw_score=m["raw_score"], source=m["source"],
                    n_sources=m["n_sources"])
        if has_man:                                  # (ManualPick's flag carried through, 0 for the other inputs:
            cols["manual"] = m["manual"]             # Extract's "the user's pick wins a close pair" still applies)
        # the winning pick's other values (local_std, region, membrane columns ...): columns every input has
        for c in set.intersection(*(set(z) for z in ins)) - set(OWN) - {"movie", "x_a", "y_a", "manual", "_all",
                                                                         "_hand"}:
            if all(np.asarray(z[c]).ndim == 1 for z in ins):
                cols[c] = np.concatenate([np.asarray(z[c], np.float64) for z in ins])[m["index"]]
        cols.setdefault("local_std", np.ones(len(m["xy"])))   # (Extract reads it; picks by hand may lack it)
        project.add_picks(job, int(mid), cols, np.ones(len(m["xy"]), bool), float("nan"))
    if len(movie_ids):                                # what each was merged from (todo: merged again when it changes)
        sig = _signatures(project, srcs)
        rec = _record(job)
        rec.update({str(int(m)): sig[int(m)] for m in movie_ids if int(m) in sig})
        path = job.out(REC)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f)
        pathmap.replace(path + ".tmp", path)
    return dict(n_in=n_in, n_out=n_out, per_src=per_src)


def _signatures(project: Project, srcs: list) -> dict:
    """{micrograph: what every input holds for it (kept picks, threshold, time written)} for the micrographs every
    input has picked: a threshold changed on an input or its picks made again changes the signature."""
    tabs = [project.pick_table(j) for j in srcs]
    sets = [set(int(x) for x in tb["movie_id"]) for tb in tabs]
    both = set.intersection(*sets) if sets else set()
    out = {m: [] for m in both}
    for tb in tabs:
        for r in tb.itertuples():
            m = int(r.movie_id)
            if m in out:
                th = float(r.threshold) if r.threshold is not None and np.isfinite(float(r.threshold)) else None
                out[m].append([int(r.n_kept), th, round(float(r.created or 0), 3)])
    return out


REC = "merged_from.json"                     # micrograph -> the inputs' signatures it was merged from (todo)


def _record(job: Job) -> dict:
    try:
        with open(job.find(REC), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return {}


def todo(project: Project, job: Job) -> list[int]:
    """Micrographs every input has picked and this job has not merged yet - or merged from picks that have changed
    since (an input's threshold changed, its micrograph picked again): merged again, replacing their rows."""
    srcs = [project.job(i) for i in job.params["picks"]]
    sig = _signatures(project, srcs)
    done = set(int(x) for x in project.pick_table(job)["movie_id"])
    rec = _record(job)
    return sorted(m for m in sig if m not in done or rec.get(str(m)) != sig[m])


def _wait_states(project: Project, srcs: list, dead: dict) -> dict:
    """Each input's state as a follower sees it (pipeline.follow_state): running / finished / failed / cancelled."""
    from . import pipeline as pl
    out = {}
    for j in srcs:
        u = project.job(j.id)
        if u.status == "finished":
            out[j.id] = "finished"
            continue
        out[j.id], dead[j.id] = pl.follow_state(project, u, dead.get(j.id))
    return out


@logged
def run_mergepicks(project: Project, job, log=print) -> dict:
    """Merge every micrograph all inputs have picked. With `follow` (scheduler.FOLLOWS: the job started beside picking
    jobs still running - a Live session's pick stage): each micrograph as soon as every input has picked it, until the
    inputs have ended; an input stopped or failed stops this job too, its merged picks kept."""
    from . import pipeline as pl
    job = project.job(job)
    srcs = [project.job(i) for i in job.params["picks"]]
    follow = bool(job.params.get("follow"))
    from .scheduler import input_status
    usable = input_status(project)                    # (a stopped picker that kept its picks counts as finished)
    for j in srcs:
        if usable.get(j.id) != "finished" and not (follow and j.status in ("running", "queued", "waiting", "suspended")):
            raise ValueError(f"{j.name} is {j.status}: its picks are not all there yet")
    t0 = time.perf_counter()
    r = dict(n_in=0, n_out=0, per_src=np.zeros(len(srcs), np.int64))
    dead: dict = {}
    if follow and any(j.status != "finished" for j in srcs):
        log(f"[merge] beside {', '.join(j.name for j in srcs if j.status != 'finished')} (running): each micrograph "
            f"once every input has picked it; this job ends after them")
    while True:
        st = _wait_states(project, srcs, dead) if follow else {j.id: "finished" for j in srcs}
        ending = all(s != "running" for s in st.values())
        got = merge_movies(project, job, todo(project, job), log)
        for k in r:
            r[k] = r[k] + got[k]
        if ending or any(s in ("failed", "cancelled") for s in st.values()):
            break                                     # (one input gone: it makes no more micrographs for every input)
        if project.job(job.id).params.get("live_stop"):
            st = {j.id: "cancelled" for j in srcs}
            break
        time.sleep(pl.FOLLOW_POLL_S)
    project.consolidate(job)
    bad = [project.job(i) for i, s in st.items() if s in ("failed", "cancelled")]
    tab = project.pick_table(job)
    total = int(tab["n_kept"].sum()) if len(tab) else 0
    every = set().union(*[set(int(x) for x in project.pick_table(j)["movie_id"]) for j in srcs])
    left = sorted(every - set(int(x) for x in tab["movie_id"]))
    summ = dict(micrographs=len(tab), picks=total, input_picks=r["n_in"],
                picks_per_micrograph=round(total / len(tab), 2) if len(tab) else 0.0,
                per_input={j.name: int(n) for j, n in zip(srcs, r["per_src"])}, rule=job.params.get("rule", "rank"),
                min_distance_a=_distance(project, job, srcs), not_in_every_input=len(left),
                diameter_a=job.params.get("diameter_a"))
    log(f"[merge] {total:,} picks on {summ['micrographs']:,} micrographs from {r['n_in']:,} picks of "
        f"{len(srcs)} jobs ({', '.join(f'{k}: {v:,}' for k, v in summ['per_input'].items())} kept), "
        f"{summ['min_distance_a']:g} A, rule {summ['rule']}; {len(left)} micrographs not picked by every input left out "
        f"({time.perf_counter() - t0:.1f} s)")
    if bad:
        u = bad[0]
        why = "was stopped" if st[u.id] == "cancelled" else "failed"
        log(f"[merge] {u.name} {why}: this job stops too, its merged picks kept (resume {u.name} and this job)")
        raise RuntimeError(f"{u.name} {why}: resume it and this job")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if s.get("picks") is None:
        return "picks to merge"
    return f"{s['picks']:,} picks · {s.get('micrographs', 0):,} micrographs"


def spec():
    """The MergePicks entry of jobs.registry()."""
    return JobSpec("MergePicks", "the picks of several picking jobs on the same micrographs as one set: picks closer "
                   "than a distance are one particle, the one with the best peak kept", MergePicksSettings,
                   (Input("picks", SOURCES, many=True, setting=True,
                          doc="the picking jobs to merge (2 or more, on one Motion & CTF job's micrographs)"),),
                   mergepicks_job, run_mergepicks, key=key, holds=("picks",))
