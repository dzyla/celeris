# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The public record of a simulated live collection (scripts/e2e_bench.py live with live_replay.py's arrivals log):
when each stage first produced something, how far each movie stage lagged behind the arriving movies, every 2D round,
selection and refinement round against the movies collected by then, the interventions, errors, stalls and retries,
the final map. No paths, host names or job numbers: jobs are named by type and order.

    python scripts/live_sim_record.py ROOT LIVE.json --case "CB1-Gi EMPIAR-10288" --out record.json \\
        [--scores SCORES.json] [--conditions CONDITIONS.jsonl] [--note "..."]

ROOT: the session's project (its arrivals.tsv beside project.db, or --arrivals). LIVE.json: e2e_bench.py live's
result (snapshots every --every s, interventions, events). SCORES.json: csbench_score.py's output for the final map.
Prints the timeline / lag / rounds tables (Markdown) for the benchmark note.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from public_record import leftovers, public_arguments          # noqa: E402

STAGE_TYPES = ("Import", "MotionCtf", "Curate", "Pick", "Extract", "Class2D", "Select", "InitialModel", "Refine3D")
_JOBNAME = re.compile(r"\b\d{3}_[A-Za-z0-9_.+-]+|\b(?:job )?\d{3}\b")


_PATH = re.compile(r"(?<![\w.])(?:~|\.{1,2})?/[^\s,;:)]+|[\w.-]+\.(?:py|mrcs?|star|json|tiff?|db)\b")


def anon(text) -> str:
    """Job names / numbers and paths out of a status or event text (kept: the words; a slash between numbers spaced,
    "12 / 40", so that it reads as prose to public_record)."""
    t = _PATH.sub("<path>", str(text or ""))
    t = _JOBNAME.sub("<job>", t)
    return re.sub(r"\s*/\s*", " / ", t)


def arrivals(path: str) -> list[tuple[str, float]]:
    out = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                out.append((os.path.splitext(p[1])[0], float(p[2])))
    return out


def q(c, sql, *a):
    return c.execute(sql, a).fetchall()


def pct(v, p):
    return None if not len(v) else round(float(np.percentile(v, p)), 1)


def lag_stats(lags: np.ndarray) -> dict:
    return dict(n=int(len(lags)), median_s=pct(lags, 50), p90_s=pct(lags, 90), max_s=pct(lags, 100))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("live")
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arrivals", default="")
    ap.add_argument("--scores", action="append", default=[], help="csbench_score.py outputs (several: each kept)")
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--revision", default="", help="the code's commit (the run's copy may not be a git checkout)")
    ap.add_argument("--needed", default="", help="a JSON list of the interventions a person would have had to make, "
                    "classified after the run by the pre-registered rule (stage, kind, what, t_s, evidence)")
    ap.add_argument("--what", default="", help="the run's description (default: a simulated collection at a constant pace)")
    a = ap.parse_args()
    res = json.load(open(a.live))
    arr = arrivals(a.arrivals or os.path.join(a.root, "arrivals.tsv"))
    t0 = arr[0][1]
    arr_t = {s: t for s, t in arr}
    arr_sorted = np.array(sorted(t for _, t in arr))
    collected = lambda t: int(np.searchsorted(arr_sorted, t, side="right"))     # movies there at time t
    rel = lambda t: None if t is None else round(float(t) - t0, 1)
    c = sqlite3.connect(f"file:{os.path.join(a.root, 'project.db')}?mode=ro", uri=True)
    jobs = q(c, "SELECT id, type, name, status, params, created, updated FROM jobs ORDER BY id")
    order, label = {}, {}
    for jid, typ, name, *_ in jobs:                        # Refine3D #1, #2 ... (no job numbers)
        order[typ] = order.get(typ, 0) + 1
        label[jid] = f"{typ} #{order[typ]}"

    def summary(jid):
        name = next(n for i, _, n, *_ in jobs if i == jid)
        f = os.path.join(a.root, "jobs", name, "summary.json")
        try:
            return json.load(open(f))
        except (OSError, ValueError):
            return {}

    movies = {mid: (stem, added) for mid, stem, added in q(c, "SELECT id, stem, added FROM movies")}
    first = {}
    lags = {}

    def per_movie(rows, key):
        """rows (movie_id, created): lag after the movie appeared; first output time."""
        ls_ = []
        for mid, t in rows:
            stem = movies.get(mid, (None,))[0]
            if stem in arr_t and t is not None:
                ls_.append(float(t) - arr_t[stem])
        if rows:
            first[key] = rel(min(float(t) for _, t in rows if t is not None))
        lags[key] = np.asarray(ls_)
    stage = res.get("stage_jobs") or {}
    mc, pk, ex = stage.get("motion"), stage.get("pick"), stage.get("extract")
    fm_path = os.path.join(a.root, "first_made.json")     # (e2e_bench live: when each was FIRST made; the catalog
    fm = json.load(open(fm_path)) if os.path.exists(fm_path) else {}   # holds the last time, after a remake)
    cat = dict(motion=q(c, "SELECT movie_id, created FROM micrographs WHERE job_id=?", mc),
               pick=q(c, "SELECT movie_id, created FROM picks WHERE job_id=?", pk),
               extract=q(c, "SELECT movie_id, created FROM chunks WHERE job_id=?", ex))
    made = {k: ([(int(m), t) for m, t in fm[k].items()] if fm.get(k) else cat[k]) for k in cat}
    remade = {k: sum(1 for m, t in cat[k] if fm.get(k, {}).get(str(m)) is not None
                     and float(t) - float(fm[k][str(m)]) > 1.0) for k in cat}
    per_movie([(m, t) for m, (_, t) in movies.items()], "import")
    for k in ("motion", "pick", "extract"):
        per_movie(made[k], k)
    lag_rows = {k: lag_stats(v) for k, v in lags.items()}
    # lag by hour of the collection (movie arrival hour)
    by_hour = {}
    for k, rows in (("motion", made["motion"]), ("extract", made["extract"])):
        h = {}
        for mid, t in rows:
            stem = movies.get(mid, (None,))[0]
            if stem in arr_t:
                h.setdefault(int((arr_t[stem] - t0) // 3600), []).append(float(t) - arr_t[stem])
        by_hour[k] = {f"hour {i + 1}": lag_stats(np.asarray(v)) for i, v in sorted(h.items())}
    # backlog from the snapshots (done counts against movies collected then)
    backlog = {}
    t_start = float((res.get("replay") or {}).get("started") or t0)
    for s in res.get("snapshots", []):
        t = t_start + float(s["t_s"])
        n = collected(t)
        for k in ("motion", "pick", "extract"):
            d = (s.get(k) or {}).get("done")
            if isinstance(d, (int, float)):
                b = backlog.setdefault(k, dict(max_movies=0, at_s=None))
                if n - d > b["max_movies"]:
                    b.update(max_movies=int(n - d), at_s=rel(t), collected=n)
    last_arrival = float(arr_sorted[-1])
    caught_up = {}                                         # the last movie's output, after the last movie came
    for k in ("motion", "pick", "extract"):
        ts = [float(t) for _, t in made[k] if t is not None]
        caught_up[k] = round(max(ts) - last_arrival, 1) if ts else None
    # 2D rounds, selections, ab initio, refinement rounds
    c2_rounds, sels, ab, rf_rounds, finals = [], [], [], [], {}
    for jid, typ, name, status, params, created, updated in jobs:
        sm = summary(jid)
        if typ == "Class2D":
            for r in sm.get("rounds") or []:
                t = r.get("t")
                c2_rounds.append(dict(job=label[jid], round=r.get("round"), particles=r.get("particles"),
                                      extracted=r.get("extracted"), seconds=r.get("seconds"), t_s=rel(t),
                                      movies_collected=collected(t) if t else None))
        elif typ == "Select" and status == "finished":
            p = json.loads(params or "{}")
            sels.append(dict(job=label[jid], t_s=rel(updated), movies_collected=collected(updated),
                             round=p.get("source_round"), mode=p.get("mode"), rule=p.get("live_rule") or p.get("rule"),
                             particles=sm.get("particles") or sm.get("n_particles") or sm.get("kept_particles"),
                             classes_kept=len(sm.get("kept") or sm.get("classes") or []) or sm.get("n_kept")))
        elif typ == "InitialModel":
            ab.append(dict(job=label[jid], status=status, t_s=rel(updated), movies_collected=collected(updated),
                           seconds=sm.get("seconds"), particles=sm.get("particles"),
                           resolution_a=sm.get("resolution_a")))
        elif typ == "Refine3D":
            for r in (sm.get("live") or {}).get("history") or []:
                rf_rounds.append(dict(job=label[jid], round=r.get("round"), particles=r.get("particles"),
                                      resolution_a=r.get("resolution_a"), seconds=r.get("seconds"), t_s=rel(r.get("t")),
                                      movies_collected=collected(r["t"]) if r.get("t") else None,
                                      worse=bool(r.get("worse"))))
            keys = ("resolution_a", "resolution_interp_a", "resolution_unmasked_a", "resolution_tight_a",
                    "resolution_loose_a", "resolution_spherical_a", "particles", "box", "apix", "warnings", "cfar",
                    "sphericity", "bfactor", "status")
            finals[label[jid]] = dict({k: sm.get(k) for k in keys if sm.get(k) is not None}, status=status,
                                      seconds=sm.get("seconds"))
    all_jobs = []
    for jid, typ, name, status, params, created, updated in jobs:
        sm = summary(jid)
        all_jobs.append(dict(job=label[jid], status=status, made_s=rel(created), ended_s=rel(updated),
                             seconds=sm.get("seconds"), retries=sm.get("resumed") and len(sm.get("resumed")) or None,
                             warnings=[anon(w)[:300] for w in (sm.get("warnings") or [])],
                             error=anon(sm.get("error"))[:300] if sm.get("error") else None))
    first.update({"2D round": c2_rounds[0]["t_s"] if c2_rounds else None,
                  "selection": min((s["t_s"] for s in sels), default=None),
                  "ab initio map": min((x["t_s"] for x in ab if x["status"] == "finished"), default=None),
                  "refined map": min((r["t_s"] for r in rf_rounds), default=None)})
    rec = dict(arguments=public_arguments(dict(root=a.root, live=a.live, scores=list(a.scores)), a.case),
               what=a.what or "a collection simulated by copying the movies into the watched folder at a constant pace "
                    "(each written under a temporary name and renamed when complete), the Live page's defaults otherwise",
               revision=a.revision or (res.get("env") or {}).get("commit"),
               hardware=[", ".join(x.strip() for x in g.split(",") if not x.strip().startswith("GPU-"))
                         for g in (res.get("env") or {}).get("gpus_on_host") or []],
               gaps=[dict(resumed_s=g.get("resumed_s"), last_snapshot_s=g.get("last_snapshot_s"))
                     for g in res.get("gaps") or []],
               config={k: v for k, v in (res.get("config") or {}).items() if k not in (
                   "movies", "gain_note", "name", "title", "source", "with_files", "reference")},
               replay={k: v for k, v in (res.get("replay") or {}).items() if k in ("movies", "per_hour", "per_min",
                                                                                  "copy", "first", "seconds")},
               movies_arrived=len(arr), collection_s=round(last_arrival - t0, 1),
               collection_over_s=res.get("collection_over_s"), collection_finished_s=res.get("collection_finished_s"),
               end=anon(res.get("end")),
               first_output_s=first, lag=lag_rows, lag_by_hour=by_hour, max_backlog=backlog,
               after_last_movie_s=caught_up, remade=remade, class2d_rounds=c2_rounds, selections=sels, ab_initio=ab,
               refine_rounds=rf_rounds, refinements=finals, jobs=all_jobs,
               interventions=list({(i["stage"], anon(i["what"])[:160]): dict(
                   stage=i["stage"], kind=i["kind"], what=anon(i["what"])[:300], t_s=i.get("t_s"))
                   for i in res.get("interventions", [])}.values()),
               events=[dict(t_s=rel(e.get("t")), text=anon(e.get("text"))[:240]) for e in res.get("events", [])],
               notes=a.note + [anon(n)[:300] for n in res.get("notes", [])])
    if a.needed:                                           # (no paths or job numbers in it either)
        rec["interventions_needed"] = [dict(x, what=anon(x.get("what"))[:400], evidence=anon(x.get("evidence"))[:400])
                                       for x in json.load(open(a.needed))]
    holds = [s["review"]["hold"] for s in res.get("snapshots", []) if (s.get("review") or {}).get("hold")]
    rec["review_holds"] = list({anon(h.get("text")): dict(kind=h.get("kind"), origin=h.get("origin"),
                                                          text=anon(h.get("text"))[:300]) for h in holds}.values())
    flags = [f for s in res.get("snapshots", []) for f in (s.get("review") or {}).get("flags") or ()]
    rec["review_flags"] = list({anon(f.get("text")): dict(stage=f.get("stage"), kind=f.get("kind"),   # (gate off: a
                                                          text=anon(f.get("text"))[:300])            # warning only)
                                for f in flags}.values())
    rec["scores"] = []
    for f in a.scores:                                     # (one common mask per file: compare within a file)
        sc = json.load(open(f))
        one = {k: v for k, v in sc.items() if k not in ("maps_files", "model_path", "config")}
        if isinstance(one.get("maps"), dict):
            one["maps"] = {anon(k): {kk: vv for kk, vv in v.items() if not (isinstance(vv, str) and "/" in vv)}
                           for k, v in one["maps"].items()}
        rec["scores"].append(one)
    bad = leftovers(rec)
    if bad:
        print("path-like values left:", bad)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    # tables for the note
    print("| milestone | s after the first movie | movies collected then |\n|---|---|---|")
    for k, v in first.items():
        print(f"| {k} | {v} | {collected(t0 + v) if v is not None else ''} |")
    print("\n| stage | movies | lag median s | p90 s | max s | max backlog (movies) | done after the last movie s |")
    print("|---|---|---|---|---|---|---|")
    for k, v in lag_rows.items():
        b = backlog.get(k, {})
        print(f"| {k} | {v['n']} | {v['median_s']} | {v['p90_s']} | {v['max_s']} | {b.get('max_movies', '')} | "
              f"{caught_up.get(k, '')} |")
    print("\n| 2D round | particles | s | t s | movies |\n|---|---|---|---|---|")
    for r in c2_rounds:
        print(f"| {r['round']} | {r['particles']} | {r['seconds']} | {r['t_s']} | {r['movies_collected']} |")
    print("\n| refine round | particles | resolution A | s | t s | movies | worse |\n|---|---|---|---|---|---|---|")
    for r in rf_rounds:
        print(f"| {r['round']} | {r['particles']} | {r['resolution_a']} | {r['seconds']} | {r['t_s']} | "
              f"{r['movies_collected']} | {r['worse']} |")


if __name__ == "__main__":
    main()
