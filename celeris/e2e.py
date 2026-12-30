# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The End to end page's numbers: one project's chain from movies to the final map, from catalog rows and job summaries only.

`overview(rows, summaries)` is a pure function: the route = the chosen end job and all its ancestors, ordered as made (inputs
come before a job in the catalog); every other job is a branch, listed under its stage with the job it left the route from.
Each job gets what went in and what was kept, its wall time and share of the route's, its key quality number and its warnings.
A stage that lost everything (finished with nothing out, such as an Extract with 0 particles) is marked `lost`.

webapp's /api/project/e2e feeds it from _rows + _summaries, which do not walk the project on a poll;
`thumb` looks at a few fixed paths of a job once per (job, catalog `updated`), and only for jobs on the route.
Report.py's chain() is the same idea for final jobs; the Flow view draws the graph; this page is the table of numbers.
"""
from __future__ import annotations

import json
import os
import re
import time

from . import pathmap
from .notes import NOTE, is_note
from .jobrules import MODEL_JOBS, MOVIE_JOBS
from .pickjobs import PICK_JOB_TYPES

STAGES = (                  # (stage, job types), in processing order; a type in none of them: "Other"
    ("Movies", ("Import", "TomoImport", "ImportParticles", "ImportMicrographs")),
    ("Motion and CTF", ("MotionCtf", "TomoMotionCtf", "Curate", "MicrographSubset", "TomoAlign", "TomoReconstruct")),
    ("Picking", ("Pick", "DeepPick", "ManualPick", "ReviewPicks", "MergePicks", "FilamentPick", "FilamentNet", "TemplateMatch", "ImportPicks",
                 *PICK_JOB_TYPES)),
    ("Extraction", ("Extract", "TomoExtract", "Subtract", "SymExpand", "SubParticles")),
    ("2D classes", ("Class2D",)),
    ("Selection", ("Select", "MapScore")),
    ("First 3D model", ("InitialModel", "TomoReconstructParticle")),
    ("3D classes", ("Class3D", "HeteroRefine", "Modes3D", "ModeMaps")),
    ("Refinement", ("Refine3D", "LocalRefine", "MultiBody", "CtfRefine", "Polish", "Reconstruct", "Sieve", "TomoRefine3D", "TomoCtfRefine", "TomoPolish")),
    ("Final map", ("Sharpen", "DensityModify", "VolumeTools", "ImportMap", "MaskCreate", "HelicalSearch",
                   "HelicalSymmetry")),
    ("Atomic models", ("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelMap")),
    ("Validation", ("ModelValidate",)),
)
STAGE_OF = {t: i for i, (_, ts) in enumerate(STAGES) for t in ts}
OTHER = len(STAGES)


def stage_of(r: dict, s: dict) -> int:
    """A job's stage: its type's (STAGE_OF), except a Helical symmetry job that holds no map (it read filament
    segments only: layer lines, the scan of their class averages) - with the 2D classes, not a final map. A finished
    one holds a map when its summary has the map search's best family (rise_a), an unfinished one when it was given a
    map to search (jobinputs._optional_held reads map.mrc; this page reads catalog rows and summaries only)."""
    if r["type"] == "HelicalSymmetry":
        p = r.get("params") or {}
        searched = isinstance(s.get("rise_a"), (int, float)) if r.get("status") == "finished" else \
            bool(p.get("map") not in (None, "", 0) or p.get("map_path")) and \
            str(p.get("map_search", True)).lower() not in ("false", "0", "no")
        if not searched:
            return STAGE_OF["Class2D"]
    return STAGE_OF.get(r["type"], OTHER)
# what comes out of a job, by the summary keys that hold it: (unit, keys in order)
OUT = {"Import": ("movies", ("movies",)), "TomoImport": ("tilt series", ("series", "tilt_series", "movies")),
       "MotionCtf": ("micrographs", ("micrographs",)), "ImportMicrographs": ("micrographs", ("micrographs",)),
       "TomoMotionCtf": ("tilt series", ("series", "tilt_series")),
       "Curate": ("micrographs", ("accepted", "kept", "micrographs")),
       "MicrographSubset": ("micrographs", ("set_micrographs",)),
       "Pick": ("picks", ("picks",)), "DeepPick": ("picks", ("picks",)), "ManualPick": ("picks", ("picks",)),
       "ReviewPicks": ("picks", ("picks",)), "MergePicks": ("picks", ("picks",)),
       "TemplateMatch": ("picks", ("picks",)), "ImportPicks": ("picks", ("picks",)),
       "FilamentPick": ("picks", ("segments", "picks")), "FilamentNet": ("picks", ("segments", "picks")),
       # CtfRefine: what it passes on, its table (`particles`). On a whole refinement that is every image of the
       # extraction's selection, also the duplicates the refinement left out (they keep their defocus: more out than
       # the refinement used, no share kept); on one class (class_output) the class's particles it fitted. `refined`
       # (fitted) read 22,990 for a CtfRefine of one class made before class_output, which passed 126,851 on
       "CtfRefine": ("particles", ("particles", "refined")),
       **{t: ("picks", ("picks", "particles")) for t in PICK_JOB_TYPES}}
NO_COUNT = {"Sharpen", "DensityModify", "VolumeTools", "MaskCreate", "ImportMap", "HelicalSearch", "HelicalSymmetry", "ModelValidate",
            "FitModel", "RefineModel", "ModelFromSequence", "Structor", "ModelMap", "ExportParticles", "ExportPicks"}
ENDS = ("Sharpen", "DensityModify", "Refine3D", "LocalRefine", "Reconstruct", "Sieve", "TomoRefine3D", "HeteroRefine", "Class3D",
        "InitialModel", "TomoReconstructParticle", "ImportMap", "FitModel", "ModelFromSequence", "Structor", "RefineModel",
        "ModelValidate")                                   # what a route ends on when no job is marked final
FAMILY = {"movies": "images", "micrographs": "images", "tilt series": "images", "picks": "particles", "particles": "particles"}
MOVIE_CHAIN = MOVIE_JOBS


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _median(x):
    return _num(x.get("median")) if isinstance(x, dict) else _num(x)


def expanded_counts(s: dict):
    """(unique particles, symmetry copies) of a job whose rows are symmetry copies, else None. The summaries' three
    conventions: a refinement of copies (refinecore: `particles` = rows, `images` = particles), a Class3D / SymExpand
    of copies (`particles` = particles, `rows` = rows), a Select of copies (`particles`, `copies` = rows; a SymExpand's
    `copies` is the number per particle)."""
    p, im, rows, cp = (_num(s.get(k)) for k in ("particles", "images", "rows", "copies"))
    if p is not None and im is not None and 0 < im < p:
        return int(im), int(p)
    if p is not None and rows is not None and 0 < p < rows:
        return int(p), int(rows)
    if p is not None and cp is not None and 0 < p < cp:
        return int(p), int(cp)
    return None


def count_out(job_type: str, s: dict):
    """(number that came out, its unit), or (None, ""): a job with no such number, or one not done yet. Particles are
    counted once each: a job of symmetry copies gives its particles (expanded_counts; copies_out its copies)."""
    if job_type in NO_COUNT:
        return None, ""
    unit, keys = OUT.get(job_type, ("particles", ("particles_used", "particles", "rows", "picks")))
    if unit == "particles":
        e = expanded_counts(s)
        if e is not None:
            return e[0], unit
    for k in keys:
        v = _num(s.get(k))
        if v is not None:
            return v, unit
    return None, unit


# job types that reconstruct no map of their own (dash.js NO_OWN_RESOLUTION): a resolution in their summary is their
# source's, never their key number
NO_OWN_RESOLUTION = ("Subtract", "SymExpand")


def at_nyquist(s: dict, res=None) -> bool:
    """A resolution within 1.1 x Nyquist (2.2 x the pixel; abinitio.nyquist_note's rule) or marked so by its job: a bound
    set by the pixel size, not a measurement."""
    try:
        r = float(res if res is not None else s.get("resolution_a") or 0)
        a = float(s.get("apix") or 0)
    except (TypeError, ValueError):
        return False
    return bool(s.get("resolution_at_nyquist")) or (r > 0 and a > 0 and r <= 2.2 * a + 1e-6)


def copies_out(job_type: str, s: dict):
    """The symmetry copies of a job's particles (expanded_counts), else None (SubParticles' rows are parts of a
    particle, not copies)."""
    if job_type in NO_COUNT or job_type == "SubParticles" or OUT.get(job_type, ("particles",))[0] != "particles":
        return None
    e = expanded_counts(s)
    return e[1] if e is not None else None


def quality(job_type: str, s: dict) -> dict | None:
    """The stage's key number: {v, u, c}, the same words as the job pages' key numbers."""
    if not s:
        return None
    sh = s.get("sharpened") if isinstance(s.get("sharpened"), dict) else {}
    res = _num(s.get("resolution_solvent_mask_a")) or _num(s.get("resolution_a")) or _num(sh.get("resolution_a"))   # as dash.js resolution()
    if job_type in ("MotionCtf", "TomoMotionCtf"):
        v = _median(s.get("ctf_fit_res_a"))
        if v:
            return dict(v=round(v, 2), u="Å", c="CTF fit, median")
    if job_type == "Curate" and _num(s.get("rejected")) is not None:
        return dict(v=int(s["rejected"]), u="", c="micrographs rejected")
    if job_type in ("Pick", "DeepPick", "ManualPick", "ReviewPicks", "MergePicks", "TemplateMatch", "ImportPicks") and \
            _num(s.get("picks_per_micrograph")):
        return dict(v=round(s["picks_per_micrograph"], 1), u="", c="picks per micrograph")
    if job_type in ("Extract", "TomoExtract") and _num(s.get("box")):
        return dict(v=f"{int(s['box'])} px", u="", c=f"box, {s.get('apix', '?')} Å/px")
    if job_type == "Class2D" and _num(s.get("classes")):
        return dict(v=int(s["classes"]), u="", c=f"classes, to {s['max_res_a']} Å" if s.get("max_res_a") else "classes")
    if job_type == "Select" and _num(s.get("particles")) is not None and _num(s.get("rejected")) is not None:
        tot = s["particles"] + s["rejected"]
        return dict(v=round(100 * s["particles"] / tot) if tot else 0, u="%", c="of the particles kept")
    if res and job_type not in NO_OWN_RESOLUTION:
        c = ("cross-validated, density-modified, FSC 0.143" if job_type == "DensityModify" else "resolution, FSC 0.143") \
            + (f", {s['sym']}" if s.get("sym") else "")
        # within 1.1 x Nyquist the number is a bound (dash.js atNyquist, jobdata.nyquist_note): said with it, never as a
        # measurement (the home card headlined DensityModify's 1.70 Å while its own page called it a bound)
        if at_nyquist(s, res):
            return dict(v=round(res, 2), u="Å", c=c + " (Nyquist-limited)", bound=True)
        return dict(v=round(res, 2), u="Å", c=c)
    if _num(s.get("best_resolution_a")):               # a multi-class job (jobs.class_summary)
        return dict(v=round(s["best_resolution_a"], 2), u="Å", c=f"best of {s.get('classes', '?')} classes")
    if _num(s.get("classes")):
        return dict(v=int(s["classes"]), u="", c="classes")
    if _num(s.get("b_factor")) is not None:
        return dict(v=round(s["b_factor"], 1), u="Å²", c="B-factor")
    return None


def seconds(s: dict, params: dict, status: str, now: float):
    """Wall time: start to finish (summary `seconds` / `seconds_total`, else the run's clock); a running job's so far."""
    t0 = _num(params.get("run_started"))
    if status == "running":
        return max(0.0, now - t0) if t0 else None
    v = _num(s.get("seconds")) or _num(s.get("seconds_total"))
    if v is not None:
        return float(v)
    t1 = _num(params.get("run_finished"))
    return max(0.0, t1 - t0) if t0 and t1 else None


CHAIN_SAME_S = 2.0          # jobs of one movie chain end within this of each other (each reports the process's time)
CHAIN_START_S = 60.0        # ... and the scheduler marks them started within this


def _run_process(params: dict):
    """(host, pid, started) of the process that ran a job, from the scheduler's record; None without one."""
    pid, t0 = _num(params.get("run_pid")), _num(params.get("run_started"))
    return (str(params.get("run_host") or ""), int(pid), float(t0)) if pid and t0 else None


def _same_run(a, b, sec_a: float, sec_b: float) -> bool:
    """Two finished movie jobs ran as one chain: the same process when both have its record, else the same time."""
    if a is not None and b is not None:
        return a[:2] == b[:2] and abs(a[2] - b[2]) <= CHAIN_START_S
    return abs(sec_a - sec_b) <= CHAIN_SAME_S


def _warnings(j: dict, s: dict) -> list:
    out = []
    if j["status"] in ("failed", "cancelled"):
        err = s.get("error") or j.get("error") or ""
        out.append((("Failed: " if j["status"] == "failed" else "Stopped: ") + str(err)).strip().rstrip(":"))
    w = s.get("warnings")
    if isinstance(w, list):                          # notes (diagnostics.NOTE) apart: _notes
        out += [str(x) for x in w if isinstance(x, str) and not is_note(x)]
    if _num(s.get("ctf_failed")):
        out.append(f"{int(s['ctf_failed'])} micrographs with an untrusted CTF fit")
    return out


def _notes(s: dict) -> list:
    """The summary's notes (diagnostics.NOTE: a check that could not decide), without the prefix: shown apart from
    the warnings, at lower severity."""
    w = s.get("warnings")
    return [str(x)[len(NOTE):] for x in w if is_note(x)] if isinstance(w, list) else []


def _short(funnel: list[dict]) -> list[dict]:
    """A long run of one unit (a project with many refinements) as its first and last, the last saying how many it stands for."""
    out, i = [], 0
    while i < len(funnel):
        k = i
        while k + 1 < len(funnel) and funnel[k + 1]["unit"] == funnel[i]["unit"]:
            k += 1
        if k - i >= 5:
            out += [funnel[i], dict(funnel[k], skipped=k - i - 1)]
        else:
            out += funnel[i:k + 1]
        i = k + 1
    return out


FIRST_MAPS = ("InitialModel", "TomoReconstructParticle")


def depth(job_type: str) -> int:
    """How far a job's result goes: 5 atomic model, 4 refined map, 3 first 3D model, 2 2D classes / selection,
    1 particles (picks, extraction, particle refinements), 0 micrographs; -1 a job beside the chain (a mask, a
    comparison)."""
    if job_type in MODEL_TYPES:
        return 5
    if job_type in FIRST_MAPS:
        return 3
    if job_type in ENDS:
        return 4
    st = STAGE_OF.get(job_type, OTHER)
    if st in (STAGE_OF["Class2D"], STAGE_OF["Select"]):
        return 2
    if st in (STAGE_OF["Pick"], STAGE_OF["Extract"]) or job_type in ("Polish", "CtfRefine", "TomoPolish", "TomoCtfRefine"):
        return 1
    if st in (STAGE_OF["Import"], STAGE_OF["MotionCtf"]):
        return 0
    return -1


def model_map_resolution(r: dict, summaries: dict):
    """The resolution of the map a model job was made on, when that map is a class of a job with classes: the class its
    "map" setting names ("job:class"), else its cls setting, else the class with most particles - the class the map
    loader reads (jobinputs.map_class); None for a class without a resolution. False when the map is not a class (the
    map job's own number applies)."""
    from .project import class_table
    p = r.get("params") or {}
    ref = p.get("map")
    if ref in (None, "", 0):
        return False
    jid, _, k = str(ref).partition(":")
    try:
        jid = int(jid)
    except ValueError:
        return False
    cl = [c for c in class_table(summaries.get(jid) or {}) if isinstance(c, dict)]
    if not cl:
        return False
    try:
        cls = int(k) if k.strip() else int(p.get("cls") or 0)
    except (TypeError, ValueError):
        cls = 0
    if not cls:
        cls = int(max(cl, key=lambda c: c.get("particles") or 0).get("cls") or 1)
    row = next((c for c in cl if int(c.get("cls") or 0) == cls), None)
    if row is None:
        return None
    return _num(row.get("resolution_solvent_mask_a")) or _num(row.get("resolution_a"))


def furthest(rows: list[dict], ends: list[dict], summaries: dict):
    """The automatic target with no job marked final: the map or model that got furthest (depth), then the best map
    resolution (a model's: the map it was made on), then the newest; with no map, the furthest of the jobs nothing
    used. Finished maps and models come first: a queued or running one is the target only when none has finished (a
    queued Structor on a 14 A map does not hide a finished 3 A refinement). A comparison made from a map is not a
    chain's end. None for no rows."""
    live = [r for r in rows if r["status"] not in ("failed", "cancelled")]
    pool = [r for r in live if r["type"] in ENDS and r["status"] == "finished"] or [r for r in live if r["type"] in ENDS]
    if not pool:
        pool = [r for r in ends if r["status"] not in ("failed", "cancelled")] or ends or rows
        if not pool:
            return None
        return max(pool, key=lambda r: (not (r.get("params") or {}).get("rejected_of"), depth(r["type"]), r["id"]))["id"]
    top = max(depth(r["type"]) for r in pool)
    pool = [r for r in pool if depth(r["type"]) == top]
    mres = {}                                          # a job's map resolution: its own, else its first input's
    for r in rows:                                     # (catalog order: inputs first)
        if r["type"] in ENDS and r["type"] not in MODEL_TYPES:
            q = quality(r["type"], summaries.get(r["id"]) or {})
            mres[r["id"]] = q["v"] if q and q.get("u") == "Å" else None
        else:
            own = model_map_resolution(r, summaries) if r["type"] in MODEL_TYPES else False
            mres[r["id"]] = own if own is not False else \
                next((mres[i] for i in r["inputs"] if mres.get(i) is not None), None)
    return max(pool, key=lambda r: (-(mres.get(r["id"]) or float("inf")), r["id"]))["id"]


def overview(rows: list[dict], summaries: dict, target=None, finals=(), now: float | None = None) -> dict:
    """rows: {id, name, type, label, status, inputs (ids), params (dict), lane?, cluster?} in catalog order, deleted jobs
    left out or marked; summaries: {id: summary}. target: an end job's id (default: the newest final job, else the
    furthest one, `furthest`). Returns {route, branches, ends, target, totals, funnel}."""
    now = time.time() if now is None else now
    rows = [r for r in rows if r.get("status") != "deleted"]
    by = {r["id"]: r for r in rows}
    used = {i for r in rows for i in r["inputs"]}
    ends = [r for r in rows if r["id"] not in used and r["type"] not in ("ExportParticles", "ExportPicks")]

    def rank(r):                                       # choosable ends, most useful first: maps, then the newest
        return (r["status"] in ("failed", "cancelled"), r["type"] not in ENDS, -r["id"])
    if target not in by:
        final = [r["id"] for r in rows if r["id"] in set(finals)]
        if final:
            target = final[-1]
        elif rows:
            target = furthest(rows, ends, summaries)
    if target in by and all(r["id"] != target for r in ends):
        ends = [by[target], *ends]                     # (the list always holds the end being shown)
    route_ids = set()
    todo = [target] if target in by else []
    while todo:
        i = todo.pop()
        if i in route_ids or i not in by:
            continue
        route_ids.add(i)
        todo += by[i]["inputs"]

    counts = {}
    for r in rows:
        counts[r["id"]] = count_out(r["type"], summaries.get(r["id"]) or {})

    def job_row(r):
        s = summaries.get(r["id"]) or {}
        out, unit = counts[r["id"]]
        came, came_unit = None, ""
        for i in r["inputs"]:                          # the main input's number: the first input that has one
            v, u = counts.get(i, (None, ""))
            if v is not None:
                came, came_unit = v, u
                break
        if r["type"] in ("Select", "Curate") and _num(s.get("rejected")) is not None and out is not None:
            came, came_unit = out + s["rejected"], unit       # (what this job really judged: maybe a subset of its input)
        if r["type"] == "MicrographSubset" and _num(s.get("micrographs")) is not None:
            came, came_unit = s["micrographs"], unit         # (the micrographs it chose from: its sets' MotionCtf job's)
        done = r["status"] == "finished"
        warns = _warnings(r, s)
        lost = done and ((out == 0) or (out is None and unit != "" and bool(s) and came not in (None, 0)
                                        and r["type"] in ("Pick", "Extract", "Select", "Class2D")))
        if lost:
            warns.insert(0, f"Nothing came out of this stage: {came:,} in, 0 {unit or 'out'}" if came else f"0 {unit or 'out'}: nothing came out")
        return dict(id=r["id"], name=r["name"], n=r["name"][:3], type=r["type"], label=r.get("label") or "", status=r["status"],
                    stage=stage_of(r, s), came=came if unit else None, came_unit=came_unit,
                    out=out if done or r["status"] == "running" else None, unit=unit,
                    copies=copies_out(r["type"], s) if done else None,
                    # (a share only of the same kind of thing: not picks per micrograph)
                    # ... and only of what came in: a job that put out more than its first input held (a join, a
                    # symmetry expansion) kept no share of it
                    kept=round(100 * out / came, 1) if done and out is not None and came and out <= came
                    and FAMILY.get(unit) == FAMILY.get(came_unit) else None,
                    seconds=seconds(s, r.get("params") or {}, r["status"], now), quality=quality(r["type"], s),
                    warnings=warns[:6], notes=_notes(s)[:4], lost=bool(lost), lane=r.get("lane"), cluster=r.get("cluster"), inputs=list(r["inputs"]),
                    final=r["id"] in set(finals))

    route = [job_row(by[i]) for i in sorted(route_ids)]
    # a movie chain runs as one process and its jobs report that process's time: counted once, on the first of them.
    # The same process = the same run_pid on the same host, started together (the scheduler's record); jobs without that
    # record (older catalogs): times within CHAIN_SAME_S of the first's. Times rounded into 2 s buckets split a chain
    # whose times fell either side of a bucket edge (98.8 / 99.4 / 99.8 s: its time counted twice) and joined two
    # movie jobs run apart that happened to take the same time.
    chains = []
    for j in route:
        if j["type"] in MOVIE_CHAIN and j["seconds"] and j["status"] == "finished":
            proc = _run_process(by[j["id"]].get("params") or {})
            first = next((f for fp, f in chains if _same_run(proc, fp, j["seconds"], f["seconds"])), None)
            if first is None:
                chains.append((proc, j))
            else:
                j["with"] = first["n"]
    # records another job made in its own process (ImportParticles: Import, MotionCtf, Extract; params made_by): their own
    # times are parts of that job's, so its whole time counts once, on the first of them (the others: ran with it)
    made = {}
    for j in route:
        m = (by[j["id"]].get("params") or {}).get("made_by")
        if m in by and m not in route_ids and not j.get("with"):
            made.setdefault(m, []).append(j)
    for m, js in made.items():
        mk = by[m]
        ms = seconds(summaries.get(m) or {}, mk.get("params") or {}, mk["status"], now)
        if ms is None:
            continue
        js[0].update(seconds=ms, made_by=mk["name"][:3], made_by_type=mk["type"])
        for j in js[1:]:
            j["with"] = js[0]["n"]
    total = sum(j["seconds"] or 0 for j in route if not j.get("with"))
    for j in route:
        j["share"] = round(100 * j["seconds"] / total, 1) if total and j["seconds"] and not j.get("with") else None
    branches = []
    for r in rows:
        if r["id"] in route_ids:
            continue
        b = job_row(r)
        off = next((i for i in r["inputs"] if i in route_ids), None)
        b["from"] = by[off]["name"][:3] if off is not None else (by[r["inputs"][0]]["name"][:3] if r["inputs"] and r["inputs"][0] in by else "")
        b["on_route"] = off is not None
        branches.append(b)
    branch_s = sum(b["seconds"] or 0 for b in branches)

    funnel = []                                       # movies -> micrographs -> picks -> particles ..., last of each kind
    for j in route:
        if j["out"] is None or not j["unit"]:
            continue
        if funnel and funnel[-1]["unit"] == j["unit"] and funnel[-1]["out"] == j["out"]:
            continue                                  # the same number again
        funnel.append(dict(n=j["n"], unit=j["unit"], out=j["out"], type=j["type"],
                           **({"copies": j["copies"]} if j.get("copies") else {})))
    funnel = _short(funnel)
    best = None
    for j in route:
        q = j["quality"]
        if q and q.get("u") == "Å" and j["stage"] >= 6 and j["status"] == "finished" \
                and j["type"] not in MODEL_JOBS:
            best = dict(v=q["v"], n=j["n"], type=j["type"])     # the last on the route: the map the chain ends on

    def end_row(r):
        q = quality(r["type"], summaries.get(r["id"]) or {})
        return dict(id=r["id"], n=r["name"][:3], type=r["type"], label=r.get("label") or "", status=r["status"],
                    res=q["v"] if q and q.get("u") == "Å" else None)
    state = ("failed" if any(j["status"] == "failed" for j in route) else
             "waiting" if any(j["status"] == "waiting" for j in route) else
             "running" if any(j["status"] == "running" for j in route) else
             "queued" if any(j["status"] == "queued" for j in route) else
             "finished" if route else "empty")
    return dict(route=route, branches=branches, target=target, state=state, funnel=funnel, map=best,
                totals=dict(route_s=total, branch_s=branch_s, jobs=len(rows), route_jobs=len(route),
                            running=sum(r["status"] == "running" for r in rows), lost=sum(j["lost"] for j in route)),
                ends=[end_row(r) for r in sorted(ends, key=rank)[:40]],
                stages=[n for n, _ in STAGES] + ["Other"])


MODEL_TYPES = MODEL_JOBS
MAP_TYPES = ("Refine3D", "LocalRefine", "Reconstruct", "Sieve", "Sharpen", "DensityModify", "InitialModel", "HeteroRefine",
             "Class3D", "TomoRefine3D", "TomoReconstructParticle", "ImportMap", "ModeMaps", "MultiBody")


RECONSTRUCTIONS = ("Refine3D", "LocalRefine", "Reconstruct", "Sieve", "InitialModel", "HeteroRefine", "Class3D",
                   "TomoRefine3D", "TomoReconstructParticle", "ModeMaps", "MultiBody")   # maps made from particles


def _behind_map(mp: dict, by: dict, summaries: dict):
    """The job whose particles made a map: the map's job when it is a reconstruction with a particle count, else the
    nearest such job among its inputs (breadth first: a Sharpen's / DensityModify's refinement); None for a map not
    made from particles here (ImportMap)."""
    todo, seen = [mp["id"]], set()
    while todo:
        i = todo.pop(0)
        if i in seen or i not in by:
            continue
        seen.add(i)
        r = by[i]
        if r["type"] in RECONSTRUCTIONS and r.get("status") == "finished" \
                and count_out(r["type"], summaries.get(i) or {})[0] is not None:
            return r
        todo += list(r.get("inputs") or [])
    return None


def home_overview(rows: list[dict], summaries: dict, target=None, finals=()) -> dict:
    """The dashboard's stage cards, all from one target's ancestry and structured summary values. No file reads."""
    d = overview(rows, summaries, target=target, finals=finals)
    by = {r["id"]: r for r in rows if r.get("status") != "deleted"}
    route = [r for r in d["route"] if r["status"] == "finished"
             and not (by[r["id"]].get("params") or {}).get("rejected_of")]

    def latest(kinds):
        return next((r for r in reversed(route) if r["type"] in kinds), None)

    def last_made(kinds):                            # the one no other of these kinds descends from (the micrographs that
        hits = [r for r in route if r["type"] in kinds]     # went on), not the highest number: a set made again gets a
        ups = {}                                     # higher one than the subset made from it

        def above(i):
            if i not in ups:
                seen, todo = set(), list((by.get(i) or {}).get("inputs") or [])
                while todo:
                    k = todo.pop()
                    if k not in seen and k in by:
                        seen.add(k)
                        todo += by[k].get("inputs") or []
                ups[i] = seen
            return ups[i]
        ends = [r for r in hits if not any(r["id"] in above(o["id"]) for o in hits if o is not r)]
        return max(ends, key=lambda r: r["id"]) if ends else None

    def summary(r):
        return summaries.get(r["id"], {}) if r else {}

    def selection_2d(r):
        seen = set()
        while r and r["id"] not in seen:
            seen.add(r["id"])
            if r["type"] == "Class2D":
                return True
            if r["type"] != "Select":
                break
            r = by.get(r["inputs"][0]) if r["inputs"] else None
        return False

    mc = last_made(("MotionCtf", "Curate", "MicrographSubset", "ImportMicrographs"))
    ts = latest(("TomoImport", "TomoMotionCtf", "TomoAlign")) if not mc else None
    ex = latest(("Extract", "TomoExtract", "Polish", "CtfRefine"))
    c2 = next((r for r in reversed(route) if r["type"] in ("Class2D", "Select") and selection_2d(by[r["id"]])), None)
    mp = latest(("Refine3D", "LocalRefine", "Reconstruct", "Sieve", "Sharpen", "DensityModify", "InitialModel",
                 "HeteroRefine", "Class3D", "TomoRefine3D", "TomoReconstructParticle", "ImportMap", "ModeMaps"))
    model = latest(("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelValidate"))

    def card(key, title, r, value=None, unit="", note="", **more):
        return dict(key=key, title=title, job=r["name"] if r else None, type=r["type"] if r else None,
                    label=r.get("label", "") if r else "", value=value, unit=unit, note=note, **more)

    mic = ts or mc
    # Particles: those behind the map of the 3D map card (the reconstruction it comes from: itself, or the nearest one
    # among its inputs - a Sharpen's refinement), each particle once with its symmetry copies apart; without a map,
    # what the newest particle job passes on. (The newest particle job's own count misled: a CtfRefine of one class
    # read 22,990 while the map at the end of the branch was made from 126,851 particles.)
    pc, p_val, p_unit = ex, (ex["out"] if ex else None), ""
    rec = _behind_map(mp, by, summaries) if mp else None
    if rec is not None:
        s_ = summary(rec)
        e_ = expanded_counts(s_)
        pc, p_val = rec, (e_[0] if e_ else count_out(rec["type"], s_)[0])
        p_unit = f"particles ({e_[1]:,} copies)" if e_ else "particles"
    s2 = summary(c2)
    res = (mp.get("quality") or {}) if mp else {}
    sm = summary(model)
    atoms = _num(sm.get("atoms"))
    if atoms is None:
        atoms = _num(sm.get("n_atoms"))
    cards = [
        card("mic", "Tilt series" if ts else "Micrographs", mic, mic["out"] if mic else None,
             note="Import movies or micrographs"),
        card("ptc", "Particles", pc, p_val, p_unit, note="Pick and extract particles"),
        card("d2", "2D classes", c2, c2["out"] if c2 and c2["type"] == "Select" else _num(s2.get("classes")),
             "kept particles" if c2 and c2["type"] == "Select" else "classes", "Classify and select particles"),
        # a bound (within 1.1 x Nyquist) and a density-modified map's cross-validated number say so on the card
        card("d3", "3D map", mp, res.get("v") if res.get("u") == "Å" else None,
             "Å" if res.get("u") == "Å" else "", "Reconstruct or import a map",
             bound=bool(res.get("bound")) and res.get("u") == "Å",
             qual=", ".join(q for q in ("cross-validated, density-modified" if mp and mp["type"] == "DensityModify" else "",
                                        "Nyquist-limited" if res.get("bound") else "") if q) if res.get("u") == "Å" else ""),
        card("map", "Atomic model", model, atoms,
             "atoms", "Build, fit or refine a model"),
    ]
    # An available result without a recorded number remains a result; a dash means missing evidence, never zero.
    if model and cards[-1]["value"] is None:
        cards[-1].update(value="Ready", unit="")
    # What can be followed: results a branch is worth following to - jobs marked final, maps, atomic models and
    # particle selections - newest first, each with its group and key number, even after another job has used them
    # (a comparison made from a map). Not every job: a list of a hundred mixed jobs was hard to choose from.
    fin = set(finals)
    ql = {r["id"]: r["quality"] for r in d["route"]}

    def group(r):
        if r["id"] in fin:
            return "Marked final"
        if r["type"] in MODEL_TYPES:
            return "Atomic models"
        if r["type"] in ENDS or r["type"] in MAP_TYPES:
            return "Maps"
        if r["type"] == "Select" and selection_2d(r) or r["type"] in ("ParticleSets", "Sieve"):
            return "Particle selections"
        return ""

    def end(r):
        q = ql.get(r["id"]) or quality(r["type"], summaries.get(r["id"]) or {})
        return dict(id=r["id"], n=r["name"][:3], type=r["type"], label=r.get("label") or "", status=r["status"],
                    group=group(r) or "Other", final=r["id"] in fin,
                    value=q["v"] if q and q.get("u") == "Å" and r["type"] not in MODEL_TYPES else None)   # (a model's Å is its map's)
    ends = [end(r) for r in sorted(by.values(), key=lambda r: -r["id"])
            if group(r) and r["status"] not in ("failed", "cancelled")
            and not (r.get("params") or {}).get("rejected_of")][:200]
    if d["target"] in by and not any(r["id"] == d["target"] for r in ends):
        ends.insert(0, end(by[d["target"]]))
    evidence = dict(name=mp["name"], type=mp["type"], summary={k: v for k, v in summary(mp).items()
                    if k in ("validation", "validation_scope", "warnings", "resolution_a", "apix", "resolution_at_nyquist")}) if mp else None
    return dict(target=d["target"], ends=ends, stages=cards, jobs=[r["name"] for r in route], evidence=evidence,
                map=mp["name"] if mp else None, model=model["name"] if model else None,
                suggest=next((r["name"] for r in reversed(route) if r["id"] == d["target"]), None))


def thumb(root: str, name: str, job_type: str, data_path: str = "", main: str = "") -> str:
    """A picture that exists already for this job (path relative to the project), or "": nothing is made here. A few fixed
    paths, one listing of the map snapshots (`map_snapshot`: the snapshot of the map - `main`, its file name, when the
    caller knows it - never a mask's or a half map's) and one step into the micrograph previews."""
    n = name.split("_")[0]                          # the job's number as its folders write it (1000 and up: 4 digits)
    jobdir = os.path.join(root, "jobs", name)
    data = data_path or os.path.join(root, "data", n)
    if job_type in MOVIE_CHAIN:                       # a micrograph says more here than a page of small plots
        try:
            with os.scandir(os.path.join(data, "Preview")) as it:
                for e in it:
                    if e.name.endswith(".png") and not e.name.endswith(".ps.png"):
                        return pathmap.rel(e.path, root)
        except OSError:
            pass
    for f in ("gallery.png", f"figures/j{n}_gallery.png", f"figures/j{n}_classes.png", "figures/kept.png", "kept.png",
              f"figures/j{n}_overview.png"):
        if os.path.exists(os.path.join(jobdir, f)):
            return f"jobs/{name}/{f}"
    p = map_snapshot(os.path.join(data, "snapshots"), main, job_type)
    return pathmap.rel(p, root) if p else ""


# a volume that is not the map itself (its snapshot is not the job's picture): masks (not "map_masked"), half maps,
# local-resolution / local B / NU cutoff volumes, maps computed from a model; and Results' particle sheets
# (particles_v<N>_<time>.png), cached in the same folder
_NOT_MAP = re.compile(r"(^|_)(mask|msk|half[12]|half_[12]|half_map_[12]|localres(?!_filtered)|local_res|local_reg_res|local_b|local_scale"
                      r"|nu_cutoff|map_from_model|model_map|particles)(_|\.|$)", re.I)


_CLASS = re.compile(r"(j\d+_)?class\d+_", re.I)       # classNN_<volume> (Class3D, HeteroRefine, ...)


def main_map(job) -> str:
    """The file name of a job's map (jobinputs.map_file: the masked map first, as the viewer shows it; a job with
    classes: its largest class's), or "": what `thumb(main=)` takes when the caller holds the Job, and the map the
    Results card's 3D button opens."""
    try:
        from .jobinputs import map_file
        f = map_file(job)
    except Exception:                                   # noqa: BLE001 - a job without a map, an unreadable summary
        return ""
    return os.path.basename(f) if f else ""


def map_snapshot(folder: str, main: str = "", job_type: str = "") -> str:
    """The dashboard's cached snapshot (webapp_views._snapshot: data/NNN/snapshots/<volume stem>_..._r<rule>.png + .json
    naming the volume) of the job's map, or "". The folder holds a snapshot of every volume a user looked at - mask,
    half maps, class maps - so it is chosen by the volume it shows: `main` (the map's file name, jobinputs.map_file) when
    given (then never another class's map), else any map that is not a mask / half map / local-resolution volume (a
    MaskCreate job: its mask); the newest of them. Never the last file by name: the mask's 'mask_...' sorts after
    'map_...'."""
    try:
        names = os.listdir(folder)
    except OSError:
        return ""
    main_name = os.path.basename(main or "")
    main_stem = os.path.splitext(main_name)[0]
    found = []                                         # (rank, -mtime, path): rank 0 = the main map, 1 = another map
    for f in names:
        if not f.endswith(".png") or ".tmp" in f:
            continue
        path = os.path.join(folder, f)
        vol = ""
        try:
            with open(path[:-4] + ".json", encoding="utf-8") as fh:
                vol = str(json.load(fh).get("file") or "")
        except (OSError, ValueError, AttributeError):
            pass
        if vol and not vol.lower().endswith((".mrc", ".map", ".mrcs", ".ccp4")):
            continue                                   # (a sidecar of something else than a volume)
        stem = os.path.splitext(vol)[0] if vol else f[:-4]
        if main_stem and (vol == main_name if vol else
                          (f.startswith(main_stem + "_") and not _NOT_MAP.search(f[len(main_stem):]))):
            rank = 0
        elif main_stem and _CLASS.match(stem) and _CLASS.match(stem).group(0) != (_CLASS.match(main_stem) or [""])[0]:
            continue                                   # another class's map: the job's picture is its largest class's
        elif not _NOT_MAP.search(stem) or (job_type == "MaskCreate" and re.search(r"(^|_)mask(_|$)", stem, re.I)):
            rank = 1
        else:
            continue
        try:
            found.append((rank, -os.path.getmtime(path), path))
        except OSError:
            pass
    return min(found)[2] if found else ""


def rows_of(frame) -> list[dict]:
    """Catalog rows (webapp._rows' frame) in the form overview takes, with a cluster lane's words as the job list has them."""
    out = []
    for r in frame.itertuples():
        pp = json.loads(r.params) if isinstance(r.params, str) else (r.params or {})
        d = dict(id=int(r.id), name=r.name, type=r.type, label=r.label, status=r.status, updated=float(r.updated),
                 inputs=[int(i) for i in json.loads(r.inputs)], params=pp)
        if "cluster_id" in pp or "cluster_state" in pp or "lane" in pp:
            ln = pp.get("lane") if isinstance(pp.get("lane"), dict) else {}
            d["lane"] = pp.get("cluster_lane") or ln.get("name")
            d["cluster"] = dict(state=pp.get("cluster_state"), where=pp.get("cluster_where") or "", note=pp.get("cluster_note") or "")
        out.append(d)
    return out
