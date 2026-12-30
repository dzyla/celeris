# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The project's jobs as a node graph: a node per job, an input socket per
input of its type (jobspec.Input), output sockets from what the type holds (jobinputs_core.HOLDS / the registry's
holds), a wire per reference a job's inputs store. Read from the catalog rows (`Project.jobs()` or the dashboard's
`_rows` snapshot) and the registries: no job folder is opened, so the dashboard can poll it.

Wiring (phase 5): a wire dragged from an output to an input changes that job's input - a job that has not started is
made again with it (scheduler.edit_job), a stopped / failed one runs again with it, a finished or running one is never
changed: a draft copy with the new input is made. A draft (project.json "graph": {"drafts", "next"}) is a job not made
yet - type, inputs, settings, label - drawn as a node; Run makes it through the queue as the New job form does. A wire is
legal exactly when jobinputs_core.input_refusal says so; its words are the refusal the page shows.

Socket kinds, the user-facing names of what flows: movies, micrographs, locations (picks), particles (images), poses,
classes, maps (map + half maps), masks, models; tomography and the rarer kinds keep their HOLDS names (tilts, tomograms,
helix, modes). One kind per colour in the page (web/jobgraph.js)."""
from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager

# HOLDS term -> socket kind
SOCKET = {"movies": "movies", "micrographs": "micrographs", "picks": "locations", "images": "particles",
          "stacks": "particles", "poses": "poses", "map": "maps", "halves": "maps", "mask": "masks", "classes2d": "classes",
          "classes": "classes", "templates": "classes", "model": "models", "helix": "helix", "tilts": "tilts",
          "tomograms": "tomograms", "modes": "modes"}
KINDS = ("movies", "micrographs", "locations", "particles", "poses", "classes", "maps", "masks", "models", "helix",
         "tilts", "tomograms", "modes", "results")
RESULTS = "results"                      # the socket of a job that holds none of the kinds above and that an input drawn
                                         # with no kind names (a MembraneSegment's labels)
# What an input takes is jobinputs_core.input_refusal's answer alone (wire, targets, drafts). The two tables below name
# the socket kinds an input is DRAWN with (its colour, its tooltip, which of a job's output sockets a wire leaves from):
# they never refuse a job the input's types name (tests/test_job_rule_copies.py: the graph takes exactly what
# input_refusal takes).
# Input.kind -> the socket kinds it takes, best first
INPUT_KIND = {"particles": ("particles", "poses"), "poses": ("poses",), "map": ("maps",), "mask": ("masks",),
              "helix": ("helix",), "tilts": ("tilts",)}
# a kind "job" input, by its name (jobspec.Input.name) -> the socket kinds it takes, best first
INPUT_NAME = {"movies": ("movies",), "micrographs": ("micrographs",),
              "picks": ("locations", "particles", "poses"),           # Extract: picks, or an alignment job (re-extraction)
              "positives": ("locations", "particles"), "traces": ("locations",), "candidates": ("locations",),
              "class2d": ("classes", "particles", "poses"), "source": ("classes", "particles", "poses"),
              "class3d": ("classes",), "index": ("classes", "particles"), "segments": ("particles",),
              "extracted": ("particles",), "start": ("models", "maps"), "model_job": ("models",),
              "models": ("models",), "compare": ("models",), "refine": ("poses", "maps"),
              "tomograms": ("tomograms",), "modes3d": ("modes",), "latent": ("modes",), "variability": ("modes",),
              "frames": ("modes",)}
OTHER = "_other"                         # the socket of a stored input no declared input names (older jobs)
COL_W, ROW_H = 250, 130                  # default layout: a column per depth, a row per job in it


def _reg():
    from .jobinputs_core import _reg as reg
    return reg()


def _json(v) -> dict | list:
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v) if v else {}
    except (TypeError, ValueError):
        return {}


def _ids(v) -> list[int]:
    """Job ids in an input's value: 12, "12", "12:3" (a class of job 12) or a list of those."""
    out = []
    for x in (v if isinstance(v, (list, tuple)) else [v]):
        if isinstance(x, bool) or x is None:
            continue
        s = str(x).split(":")[0].strip()
        if s.isdigit():
            out.append(int(s))
    return out


def outputs(job_type: str, params: dict | None = None, src_type: str | None = None, reg=None) -> list[str]:
    """The output socket kinds of a job of this type, in KINDS order. A Select carries the poses of a source that has
    them (jobinputs_core.holds); Class2D also offers particles - each particle with its class - (the owner's socket
    table; a reference of the job resolves as all its classes)."""
    from .jobinputs_core import type_holds, POSE_TYPES_ALL
    reg = reg or _reg()
    held = set(type_holds(job_type, reg))
    if job_type == "Select" and src_type in POSE_TYPES_ALL:
        held.add("poses")
    if job_type == "ParticleSets" and (params or {}).get("poses") not in (None, "", 0):
        held.add("poses")
    kinds = {SOCKET[h] for h in held if h in SOCKET}
    if job_type == "Class2D":
        kinds.add("particles")
    if not kinds:                                # holds nothing with a socket, yet inputs name its type: what they
        kinds = set(_taken_as(job_type, reg))    # take it as (a wire needs a socket to leave from)
    return [k for k in KINDS if k in kinds]


def input_kinds(inp) -> tuple:
    """The socket kinds a jobspec.Input is drawn with, best first (empty: any)."""
    return INPUT_KIND.get(inp.kind) or INPUT_NAME.get(inp.name, ())


_TAKEN: dict = {}                        # id(registry) -> (registry, {job type: socket kinds its consumers take it as})


def _taken_as(job_type: str, reg) -> tuple:
    """The socket kinds of a type by the inputs that name it (jobspec.Input.types): each such input's first kind, or
    "results" for an input drawn with no kind. From the registry, so a type an input takes always has a socket."""
    global _TAKEN
    hit = _TAKEN.get(id(reg))
    if hit is None or hit[0] is not reg:
        by = {}
        for sp in reg.values():
            for inp in sp.inputs:
                k = (input_kinds(inp) or (RESULTS,))[0]
                for t in inp.types:
                    by.setdefault(t, set()).add(k)
        for t, ks in by.items():                 # ("results" only where no input says more)
            if len(ks) > 1:
                ks.discard(RESULTS)
        hit = (reg, {t: tuple(k for k in KINDS if k in ks) for t, ks in by.items()})
        _TAKEN = {id(reg): hit}                  # (the latest registry only, replaced whole: callers build a new
                                                 # one per call; a thread reading the old dict keeps its own)
    return hit[1].get(job_type, ())


def important(job_type: str, params: dict, limit: int = 4) -> list[dict]:
    """The settings shown on a node: the form's basic fields (uimeta level "basic") that have a value, with their
    labels; every other setting stays on the job's page."""
    from . import uimeta
    m = uimeta.TYPES.get(job_type) or {}
    out = []
    for k, f in (m.get("fields") or {}).items():
        if f.get("level") != "basic" or k not in params:
            continue
        v = params[k]
        if v in (None, "", [], {}) or isinstance(v, (dict, list)):
            continue
        if isinstance(v, float):
            v = round(v, 3)
        out.append(dict(key=k, label=f.get("label") or k, value=v))
        if len(out) >= limit:
            break
    return out


def _shown(job_type: str, settings: dict, reg) -> list[dict]:
    """important() over the type's defaults with these settings on top: a draft / Live node made with few settings
    still shows (and lets the panel change) its basic ones."""
    from dataclasses import asdict
    spec = reg.get(job_type)
    try:
        base = asdict(spec.settings()) if spec is not None else {}
    except Exception:                            # noqa: BLE001 - a settings class that needs arguments: given ones
        base = {}
    return important(job_type, dict(base, **(settings or {})))


def build(rows, live_ids=(), reg=None, drafts=(), stages=None, branches=()) -> dict:
    """{nodes, edges, kinds} of the project from its catalog rows (a DataFrame of Project.jobs() or a list of dicts
    with id, type, name, label, status, params, inputs). live_ids: the jobs of the running Live session (marked).
    drafts: the project's drafts (drafts()), nodes with ids "d<n>" and status "draft". stages / branches
    (livebranch.graph_info): a stage's job gets its stage, state and trigger; a Live node ("b<n>") is drawn with its
    rounds (and their particle snapshots) folded into it - wires from a round leave the node."""
    from .uimeta import display_name
    reg = reg or _reg()
    recs = rows.to_dict("records") if hasattr(rows, "to_dict") else list(rows)
    jobs = {}
    for r in recs:
        jid = int(r["id"])
        jobs[jid] = dict(r, id=jid, params=_json(r.get("params")), inputs=_ids(_json(r.get("inputs")) or []))
    live_ids = {int(i) for i in live_ids}
    nodes, edges = [], []
    for jid, j in jobs.items():
        t, p = j["type"], j["params"]
        spec = reg.get(t)
        src = jobs.get((_ids(p.get("source")) or [None])[0]) if t == "Select" else None
        outs = outputs(t, p, src and src["type"], reg)
        ins, seen = [], set()
        stored = {}                              # each input as wiring and a rerun read it (jobspec.input_refs: an
        if spec is not None:                     # InitialModel made from a Select has the Select as class2d) - drawn
            try:                                 # from the raw params it showed the Class2D wired and the Select on
                from .jobspec import input_refs, make_inputs     # a grey "other" socket, and a disconnect of it
                stored = dict(zip([i.name for i in make_inputs(spec)], input_refs(spec, p)))   # changed nothing
            except (KeyError, ValueError, TypeError):            # (settings no longer readable)
                stored = {}
        for inp in (spec.inputs if spec is not None else ()):
            refs = [(i, r) for r in _refs(stored.get(inp.name, p.get(inp.name))) for i in _ids(r) if i in jobs]
            ins.append(dict(name=inp.name, kinds=list(input_kinds(inp)), many=bool(inp.many),
                            optional=bool(inp.optional), doc=inp.doc or ""))
            for k, (s, r) in enumerate(refs):
                seen.add(s)
                edges.append(_edge(jobs[s], j, inp.name, input_kinds(inp), reg, k, r))
        rest = [s for s in j["inputs"] if s in jobs and s not in seen]
        if rest:
            ins.append(dict(name=OTHER, kinds=[], many=True, optional=True, doc="other inputs it was made from"))
            for k, s in enumerate(rest):
                edges.append(_edge(jobs[s], j, OTHER, (), reg, k))
        nodes.append(dict(id=jid, name=j.get("name"), type=t, title=display_name(t), label=j.get("label") or "",
                          status=j.get("status"),
                          live=bool(p.get("live")), session=jid in live_ids, inputs=ins, outputs=outs,
                          settings=important(t, p)))
    for d in drafts:
        spec = reg.get(d["type"])
        if spec is None:
            continue
        ins, given = [], d.get("inputs") or {}
        dj = dict(id=d["id"], status="draft")
        for inp in spec.inputs:
            ins.append(dict(name=inp.name, kinds=list(input_kinds(inp)), many=bool(inp.many),
                            optional=bool(inp.optional), doc=inp.doc or ""))
            refs = [(i, r) for r in _refs(given.get(inp.name)) for i in _ids(r) if i in jobs]
            for k, (s_, r) in enumerate(refs):
                edges.append(_edge(jobs[s_], dj, inp.name, input_kinds(inp), reg, k, r))
        src = jobs.get((_ids(given.get("source")) or [None])[0]) if d["type"] == "Select" else None
        nodes.append(dict(id=d["id"], name=d["id"], type=d["type"], title=display_name(d["type"]),
                          label=d.get("label") or "", status="draft", draft=True, copy_of=d.get("from"), live=False,
                          session=False, inputs=ins,
                          outputs=outputs(d["type"], d.get("settings") or {}, src and src["type"], reg),
                          settings=_shown(d["type"], d.get("settings") or {}, reg),
                          given=given, values=d.get("settings") or {}, lane=d.get("lane"),
                          during_ok=_draft_during(d, stages or {}),
                          **({"sym_auto": True} if d.get("sym_from") else {})))   # (its sym follows its inputs)
    _mark_stale(nodes, edges, jobs)
    for n in nodes:                              # the session's stages: their trigger, state and line
        info = (stages or {}).get(n["id"]) if isinstance(n["id"], int) else None
        if info:
            n.update(stage=info["stage"], stage_name=info["stage_name"], state=info["state"], why=info["why"],
                     trigger=info["trigger"], trigger_text=info["text"], modes=info["modes"], fields=info["fields"])
    if branches:
        nodes, edges = _fold(nodes, edges, jobs, branches, reg)
    _layout(nodes, edges)
    return dict(nodes=nodes, edges=edges, kinds=list(KINDS), modes=_mode_names())


def _mark_stale(nodes: list, edges: list, jobs: dict):
    """An input made again since a job ran on it (inputver): its wire stale (amber), the job stale with why; a job
    whose input is stale or out of date itself is out of date (Run to here makes them again)."""
    from .inputver import stale
    st = {}
    for jid, j in jobs.items():
        if j.get("status") in ("finished", "running") and j["params"].get("input_seen"):
            x = stale(j["params"], {i: jobs[i]["params"] for i in j["inputs"] if i in jobs})
            if x:
                st[jid] = x
    for e in edges:
        if isinstance(e["target"], int) and e["source"] in st.get(e["target"], {}):
            e["stale"] = True
    behind = set(st)
    changed = True
    while changed:                               # (downstream of a stale job: out of date too)
        changed = False
        for jid, j in jobs.items():
            if jid not in behind and j.get("status") == "finished" and any(i in behind for i in j["inputs"]):
                behind.add(jid)
                changed = True
    for n in nodes:
        if n["id"] in st:
            n["stale"] = "; ".join(f"{jobs[i].get('name')} was made again since it ran" for i in st[n["id"]])
        elif n["id"] in behind:
            n["stale"] = "an input it was made from is out of date"


def stale_chain(project, ref) -> list:
    """The jobs Run to here makes again for job ref, inputs first: ref and every job between it and an input made again
    since (inputver), each out of date. [] when ref is up to date."""
    from .inputver import stale
    memo: dict = {}

    def behind(j) -> bool:
        if j.id in memo:
            return memo[j.id]
        memo[j.id] = False
        ins = []
        for i in j.inputs or []:
            try:
                ins.append(project.job(int(i)))
            except (KeyError, ValueError, LookupError):
                continue
        own = bool(stale(j.params, {x.id: x.params for x in ins})) if j.params.get("input_seen") else False
        memo[j.id] = own | any([behind(x) for x in ins if x.status == "finished"])
        return memo[j.id]
    j = project.job(ref)
    if not behind(j):
        return []
    order, seen = [], set()

    def walk(x):
        if x.id in seen or not memo.get(x.id):
            return
        seen.add(x.id)
        for i in x.inputs or []:
            try:
                walk(project.job(int(i)))
            except (KeyError, ValueError, LookupError):
                continue
        order.append(x)
    walk(j)
    return order


def run_to_here(project, ref) -> dict:
    """Make again what job ref needs: each out-of-date job (stale_chain) as a new job with its settings, on the new
    jobs made before it in place of the old ones; queued together (each waits for its inputs). A stream of a Live
    session (a movie job) is not made so: change it on the Live page. A job already made again by an earlier Run to
    here (remade_from) that waits, runs, or finished up to date - on the jobs this call uses in place of its inputs -
    is taken, not made a second time: pressed twice, one chain (it was two, each a GPU job per link); with nothing
    left to make the call is refused, naming them. Returns {queued: [names made now], replaces: {old: new},
    already: [names taken]}."""
    from . import scheduler
    from .jobs import registry
    from .jobspec import input_refs, make_inputs, settings_of
    from .moviejobs import movie_registry
    from dataclasses import asdict
    order = stale_chain(project, ref)
    if not order:
        raise ValueError(f"{project.job(ref).name} is up to date: nothing to run")
    reg = dict(movie_registry(), **registry())
    for x in order:
        if x.type in movie_registry() or x.params.get("live"):
            raise ValueError(f"{x.name} is a stream of the movies (or a Live job): change it on the Live page")
        if x.type not in reg:
            raise ValueError(f"{x.name}: a {x.type} job is not made again here")
    new: dict = {}
    made, taken = [], []
    with scheduler.HOLD, _one_at_a_time(project):
        again: dict = {}                                      # old job -> its jobs made again, newest first
        rows = project.jobs()
        for jid, status, pr in zip(rows["id"][::-1], rows["status"][::-1], rows["params"][::-1]):
            if '"remade_from"' in str(pr) and status not in ("deleted", "failed", "cancelled"):
                r = project.job(int(jid))            # (as it is now: one stopped or failed since the rows were read
                if r.params.get("remade_from") and r.status not in ("deleted", "failed", "cancelled"):   # is not taken)
                    again.setdefault(int(r.params["remade_from"]), []).append(r)
        for x in order:
            spec = reg[x.type]
            refs = {h for i in spec.inputs for h in _heads(x.params.get(i.name))}
            want = {new[u] for u in refs if u in new}         # (the jobs made again it must read)
            got = next((r for r in again.get(x.id, []) if r.type == x.type
                        and want <= {h for i in spec.inputs for h in _heads(r.params.get(i.name))}
                        and (r.status != "finished" or not stale_chain(project, r.id))), None)
            if got is not None:
                new[x.id] = got.id
                taken.append(got.name)
                continue

            def moved(v):
                many = isinstance(v, (list, tuple))           # (settings_of gives list settings back as tuples)
                vals = [_moved(a, new) for a in (v if many else [v])]
                return vals if many else vals[0]
            # make()'s inputs as a rerun reads them (input_refs: an InitialModel made from a Select takes the Select
            # again, a CtfRefine its particle job), and the inputs kept as settings - each on its job made again
            ins = {i.name: moved(v) for i, v in zip(make_inputs(spec), input_refs(spec, x.params))
                   if v not in (None, "", 0, "0")}
            st = asdict(settings_of(x, spec.settings))
            for i in spec.inputs:
                if i.setting and st.get(i.name) not in (None, "", 0, "0", []):
                    st[i.name] = moved(st[i.name])
            from .jobinputs_core import REFERENCE_SETTINGS
            for k in REFERENCE_SETTINGS.get(x.type, ()):      # settings that name a job (Class2D poses_from)
                if k in st and st[k] not in (None, "", 0, "0", []) and not any(i.name == k for i in spec.inputs):
                    st[k] = moved(st[k])
            n = scheduler.queue_job(project, x.type, ins, st, label=x.label, params=dict(remade_from=x.id))
            new[x.id] = n.id
            made.append(n.name)
    if not made:
        raise ValueError(f"already made again: {', '.join(taken)} - nothing more to run")
    return dict(queued=made, replaces={project.job(o).name: project.job(n_).name for o, n_ in new.items()},
                already=taken)


@contextmanager
def _one_at_a_time(project):
    """Run to here by one caller at a time on a project, across processes (a lock file beside the catalog):
    scheduler.HOLD is this process's alone, and two dashboards on one project each looked for the jobs made again
    before either had made one - two chains."""
    from . import flocks as fcntl
    with open(os.path.join(project.root, ".run_to_here.lock"), "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _heads(v) -> set:
    """The job numbers an input value names ("42" / 42 / "42:2" / a list of them)."""
    out = set()
    for a in (v if isinstance(v, (list, tuple)) else [v]):
        head = str(a).partition(":")[0]
        if head.isdigit():
            out.add(int(head))
    return out


def _moved(ref, new: dict):
    """An input reference on the job made again in place of its old one ("42" / 42 / "42:2" - a class or round of it)."""
    head, _, tail = str(ref).partition(":")
    if not head.isdigit() or int(head) not in new:
        return ref
    return f"{new[int(head)]}:{tail}" if tail else new[int(head)]


def _mode_names() -> dict:
    from .livebranch import MODE_NAMES
    return dict(MODE_NAMES)


def _draft_during(d: dict, stages: dict) -> bool:
    """Whether a draft, wired as it is, may be added with "Run during collection" (livebranch.pose_refusal on its
    inputs as the node would follow them: the session's stage a job is, else the job)."""
    from .livebranch import SOURCE_STAGES, pose_refusal
    of = {}                                      # (a stage's job or the one before it: livebranch._ref_of)
    for jid, info in stages.items():
        for i in (jid, info.get("prev")):
            if i not in (None, "", 0) and info["stage"] in SOURCE_STAGES:
                of[int(i)] = info["stage"]
    ins = {}
    for name, v in (d.get("inputs") or {}).items():
        rs = [{"stage": of[i]} if i in of and ":" not in str(r) else {"job": str(i)}    # (a class of a stage's job,
              for r in _refs(v) for i in _ids(r)]                                       # "42:1", is fixed: _ref_of)
        if rs:
            ins[name] = rs if len(rs) > 1 else rs[0]
    try:
        return pose_refusal(d["type"], ins) is None
    except (KeyError, ValueError):
        return False


def _fold(nodes: list, edges: list, jobs: dict, branches, reg) -> tuple[list, list]:
    """The Live nodes added; their rounds and the rounds' particle snapshots (and a continuous refinement's rounds taken
    as map jobs: live_map_round, or as particles with their poses: live_pose_round) taken out of the graph, wires from a round
    leaving its node instead (one wire per target input)."""
    from .uimeta import display_name
    fold, snap = {}, set()
    for b in branches:
        for jid in b.get("jobs") or []:
            fold[int(jid)] = b["id"]
    ids = {b["id"] for b in branches}
    fixed = {s_.get("node") for b in branches for L_ in (b.get("sources") or {}).values() for s_ in L_
             if s_.get("of") is None}            # (a node's input fixed to that job: kept, its wire has a source)
    for jid, j in jobs.items():                  # a round's snapshot, used by rounds only (another job on it: kept)
        if (j["params"].get("live_snapshot") in ids or j["params"].get("live_map_round")
                or j["params"].get("live_pose_round")) and jid not in fixed and \
                all(e["target"] in fold for e in edges if e["source"] == jid):
            snap.add(jid)
    out_edges, seen = [], set()
    for e in edges:
        if e["target"] in fold or e["target"] in snap or e["source"] in snap:
            continue
        if e["source"] in fold:
            e = dict(e, source=fold[e["source"]])
            key = (e["source"], e["target"], e["socket"], e.get("ref"))     # (two classes of rounds: two wires)
            e["id"] = f"{e['source']}>{e['target']}:{e['socket']}:{e['id'].rsplit(':', 1)[-1]}"
            if key in seen:
                continue
            seen.add(key)
        out_edges.append(e)
    keep = [n for n in nodes if n["id"] not in fold and n["id"] not in snap]
    for b in branches:
        spec = reg.get(b["type"])
        if spec is None:
            continue
        rounds = [jobs[int(i)] for i in reversed(b.get("jobs") or []) if int(i) in jobs]
        newest = next((r for r in rounds if r.get("status") == "finished"), None)
        me = dict(id=b["id"], type=b["type"], params=b.get("settings") or {}, status="branch")
        ins = []
        for inp in spec.inputs:
            ins.append(dict(name=inp.name, kinds=list(input_kinds(inp)), many=bool(inp.many),
                            optional=bool(inp.optional), doc=inp.doc or ""))
            for k, src in enumerate((b.get("sources") or {}).get(inp.name) or []):
                sid = src.get("node")
                if isinstance(sid, int) and sid in fold:     # (a fixed reference to another node's round, "42:2")
                    sid = fold[sid]
                s_ = jobs.get(sid) if isinstance(sid, int) else next(
                    (dict(id=x["id"], type=x["type"], params=x.get("settings") or {}) for x in branches
                     if x["id"] == sid), None)
                if s_ is None:
                    continue
                e = _edge(s_, me, inp.name, input_kinds(inp), reg, k, src.get("ref"))
                e.update(plan=False, follows=src.get("of"))
                out_edges.append(e)
        last = rounds[0] if rounds else None
        if last is not None:                     # (what its rounds give: a Select of posed particles has poses)
            src = jobs.get((_ids(last["params"].get("source")) or [None])[0]) if b["type"] == "Select" else None
            outs = outputs(b["type"], last["params"], src and src["type"], reg)
        else:
            outs = outputs(b["type"], b.get("settings") or {}, None, reg)
        keep.append(dict(id=b["id"], name=last["name"] if last else b["id"], type=b["type"],
                         title=display_name(b["type"]), label=b.get("label") or "", status=b.get("state"),
                         branch=True, live=False, session=True, inputs=ins,
                         outputs=outs, settings=_shown(b["type"], b.get("settings") or {}, reg),
                         values=b.get("settings") or {},
                         state=b.get("state"), trigger=b.get("trigger"), trigger_text=b.get("text") or "",
                         modes=[m for m in _modes() if m not in ("live", "each_round")],
                         fields=["n", "t_min", "x", "start_after", "min_final", "last_at_end", "min_grow",
                                 "better_than_a", "min_gain_a", "max_rounds",
                                 *(["during_collection"] if b.get("during_ok") else [])],
                         why=b.get("error") or b.get("why") or "", stall=bool(b.get("stall")),
                         locked=list(b.get("locked") or []), template=b.get("from_template") or "",
                         rounds=[dict(id=r["id"], name=r["name"], status=r.get("status")) for r in rounds[:8]],
                         n_rounds=len(rounds), round_ids=[r["id"] for r in rounds], newest=newest["id"] if newest else None,
                         round_status=last.get("status") if last else None))
    return keep, out_edges


def _modes() -> tuple:
    from .livebranch import MODES
    return MODES


def _edge(src: dict, dst: dict, socket: str, kinds: tuple, reg, k: int, ref=None) -> dict:
    """A wire; ref: the reference the input stores ("12", "25:2" a class of job 25) - Disconnect takes out that one."""
    outs = outputs(src["type"], src["params"], None, reg)
    kind = next((x for x in kinds if x in outs), None) or (outs[0] if outs else None)
    return dict(id=f"{src['id']}>{dst['id']}:{socket}:{k}", source=src["id"], target=dst["id"], socket=socket,
                kind=kind, plan=dst.get("status") in ("queued", "waiting", "draft"),
                ref=str(ref if ref is not None else src["id"]))


def _order(nid) -> tuple:
    """Jobs by number, then drafts ("d<n>") by theirs, then Live nodes ("b<n>")."""
    return ((2 if nid[0] == "b" else 1), int(nid[1:])) if isinstance(nid, str) else (0, int(nid))


def _layout(nodes: list, edges: list):
    """x, y of every node: column = longest path from a job without inputs (inputs always come before a job: ids grow),
    row = order within the column."""
    by = {n["id"]: n for n in nodes}
    depth = {k: 0 for k in by}
    pairs = [(e["source"], e["target"]) for e in edges if e["source"] in by and e["target"] in by
             and e["source"] != e["target"]]
    for _ in range(len(by)):                     # (longest path; a Live node may feed jobs numbered before it)
        moved = False
        for a, b in pairs:
            if depth[a] + 1 > depth[b]:
                depth[b] = depth[a] + 1
                moved = True
        if not moved:
            break
    rows = {}
    for jid in sorted(by, key=_order):
        c = depth[jid]
        r = rows.get(c, 0)
        rows[c] = r + 1
        by[jid].update(x=float(c * COL_W), y=float(r * ROW_H))



# ------------------------------------------------------------------------------------- wiring and drafts (phase 5)
NOT_STARTED = ("queued", "waiting")
ENDED = ("failed", "cancelled")
LIVE_REFUSAL = ("{name} is a Live session's job: its inputs follow the session - change them on the Live page, or end "
                "the stage and make a new job")
_DRAFT = re.compile(r"^d\d+$")


def is_draft(ref) -> bool:
    return isinstance(ref, str) and bool(_DRAFT.match(ref))


def drafts(project) -> list[dict]:
    """The project's drafts, oldest first: [{id "d<n>", type, inputs {name: ref or [refs]}, settings, label, made,
    from (the job it copies), lane}]."""
    from . import projectfile
    g = projectfile.read(project.root).get("graph")
    L = g.get("drafts") if isinstance(g, dict) else None
    return [d for d in (L if isinstance(L, list) else []) if isinstance(d, dict) and is_draft(d.get("id"))
            and d.get("type")]


def draft(project, did: str) -> dict:
    d = next((x for x in drafts(project) if x["id"] == did), None)
    if d is None:
        raise KeyError(f"there is no draft {did}: it was run or removed meanwhile")
    return d


def _change_drafts(project, fn):
    """fn(drafts list, graph dict) under project.json's lock, the list written back; fn's answer is returned."""
    from . import projectfile
    out = {}

    def go(d):
        g = d.get("graph") if isinstance(d.get("graph"), dict) else {}
        L = [x for x in (g.get("drafts") or []) if isinstance(x, dict)]
        out["v"] = fn(L, g)
        g["drafts"] = L
        d["graph"] = g
    projectfile.change(project.root, go)
    return out.get("v")


def _input(spec, name: str):
    i = next((x for x in spec.inputs if x.name == name), None)
    if i is None:
        raise ValueError(f"{spec.type} has no input {name!r} (inputs: {', '.join(x.name for x in spec.inputs)})")
    return i


def _refs(v) -> list[str]:
    """An input's value as references ("12", "25:2"): a list, "1, 4", one value; none / empty -> []."""
    from .jobinputs import ref_list
    if v in (None, "", 0, "0") or (isinstance(v, str) and v.strip().lower() == "none"):
        return []
    return [str(x).strip() for x in (v if isinstance(v, (list, tuple)) else ref_list(v)) if str(x).strip()]


def _with(inp, cur, sid: int, remove: bool, ref: str | None = None):
    """The input's value with job sid wired in (a `many` input: added; else: it replaces the one there) or out (ref:
    that reference only - one class of a job given twice, "25:1" and "25:3" -, else every reference to sid)."""
    L = _refs(cur)
    one = remove and ref not in (None, "")
    gone = (lambda x: x == str(ref)) if one else (lambda x: x.split(":")[0] == str(sid))
    if inp.many:
        if remove and one:                           # (the same map given twice - HeteroRefine -: one at a time)
            k = next((n for n, x in enumerate(L) if gone(x)), None)
            return L if k is None else L[:k] + L[k + 1:]
        if remove:
            return [x for x in L if not gone(x)]
        return L if any(x.split(":")[0] == str(sid) for x in L) else L + [str(sid)]
    if remove:
        return None if any(gone(x) for x in L) else cur
    return str(sid)


UNUSABLE = ("deleted", "failed", "cancelled")


def _unusable(src) -> str | None:
    if src.status in UNUSABLE:
        return f"{src.name} is {src.status}: a job reads only a job that finished or will (queued, running)"
    return None


def _refusal(project, spec, inp, src, reg) -> str | None:
    from .jobinputs_core import input_refusal
    if why := _unusable(src):
        return why
    why = input_refusal(project, spec, inp, src, reg)
    if why is None:                              # the one rule: what the form and the API make, a wire makes
        return None
    ks = input_kinds(inp)
    outs = outputs(src.type, src.params, _select_source_type(project, src), reg)
    if ks and not set(ks) & set(outs):           # (another kind of thing altogether: said in the sockets' words)
        return (f"{display(spec.type)}'s {inp.name.replace('_', ' ')} takes {' or '.join(ks)}; {src.name} gives "
                f"{', '.join(outs) or 'nothing it can take'}")
    return why


def display(t: str) -> str:
    from .uimeta import display_name
    return display_name(t)


def _select_source_type(project, j):
    if j.type != "Select":
        return None
    ids = _ids((j.params or {}).get("source"))
    try:
        return project.job(ids[0]).type if ids else None
    except (KeyError, ValueError):
        return None


def current_inputs(spec, params: dict) -> dict:
    """A made job's inputs as the forms send them ({name: reference(s)}; inputs it has not left out)."""
    from .jobspec import input_refs, make_inputs
    stored = dict(zip([i.name for i in make_inputs(spec)], input_refs(spec, params)))
    out = {}
    for i in spec.inputs:
        v = stored.get(i.name, params.get(i.name))
        if _refs(v):
            out[i.name] = v
    return out


def _given(v) -> bool:
    """An input value a job is made with: references, or "none" (an input switched off on purpose - InitialModel's
    poses "none" is not the same as left out, which takes the particles' own)."""
    return bool(_refs(v)) or (isinstance(v, str) and v.strip().lower() == "none")


def _norm(v):
    """References as one spelling ("007:2" -> "7:2", 12 -> "12"); a list stays a list, "none" and paths as given."""
    def one(r):
        a, _, k = str(r).strip().partition(":")
        return (str(int(a)) + (":" + k if k else "")) if a.isdigit() else str(r).strip()
    if isinstance(v, (list, tuple)):
        return [one(r) for r in v]
    if isinstance(v, str) and v.strip().lower() == "none":
        return "none"
    rs = _refs(v)
    return one(rs[0]) if len(rs) == 1 else [one(r) for r in rs]


def _job_settings(t: str) -> list:
    """The settings of a job type that name a job (uimeta: job_types)."""
    from .uimeta import TYPES
    return [k for k, f in (TYPES.get(t) or {}).get("fields", {}).items() if f.get("job_types")]


def _clear_classes(settings: dict, inp) -> None:
    """The classes a changed input named go with it (scheduler._input_plan's rule; the new reference brings its own)."""
    from .jobinputs import class_fields_of
    for f in class_fields_of(inp) + (("reference_class",) if inp.kind in ("particles", "poses") else ()):
        if f in settings:
            settings[f] = type(settings[f])() if isinstance(settings[f], (list, tuple)) else 0


def repoint_drafts(project, old: int, new: int) -> None:
    """A job made again under a new number (scheduler._remake): the drafts that read it read the new one."""
    def move(v):
        rs = _refs(v)
        hit = [r.split(":")[0].isdigit() and int(r.split(":")[0]) == int(old) for r in rs]
        if not any(hit):
            return v
        rs = [str(new) + (":" + r.partition(":")[2] if ":" in r else "") if h else r for r, h in zip(rs, hit)]
        return rs if isinstance(v, (list, tuple)) else ", ".join(rs)

    def go(L, g):
        for d in L:
            ins = d.get("inputs") or {}
            for k, v in list(ins.items()):
                ins[k] = move(v)
            st = d.get("settings") or {}
            for k in _job_settings(d.get("type", "")):
                if k in st and not isinstance(st[k], (bool, float)):
                    st[k] = move(st[k])
    if any(str(int(old)) in json.dumps([d.get("inputs"), d.get("settings")]) for d in drafts(project)):
        _change_drafts(project, go)


@contextmanager
def put_back_if_refused(project, d: dict | None):
    """with put_back_if_refused(prj, taken): a draft taken to be made goes back when the block raises - the block
    being the job's making only (a step after the job exists must not give the draft back: a second job)."""
    try:
        yield
    except BaseException:
        if d is not None:
            restore_draft(project, d)
        raise


def restore_draft(project, d: dict) -> None:
    """A draft taken to be made, put back (the job was refused)."""
    _change_drafts(project, lambda L, g: None if any(x.get("id") == d["id"] for x in L) else L.append(d))


def _check_inputs(project, spec, inputs: dict, reg):
    for name, v in (inputs or {}).items():
        inp = _input(spec, name)
        for r in _refs(v):
            if r in getattr(inp, "special", ()):
                continue
            jid = r.split(":")[0]
            if not jid.isdigit():                    # (a file path some inputs take - PlaceMolecules' maps -: the
                continue                             # job's own make judges it)
            why = _refusal(project, spec, inp, project.job(int(jid)), reg)
            if why:
                raise ValueError(why)


def poses_note(project, did: str) -> str:
    """Where a draft's 3D poses come from when its particles bring none of their own and its poses input is not wired
    (jobinputs.inherited_poses_note: found upstream of the particles, the rule the job is made by), else ""."""
    from .jobinputs_cards import inherited_poses_note
    try:
        d = draft(project, did)
        return inherited_poses_note(project, d["type"], d.get("inputs") or {}, d.get("settings") or {})
    except (KeyError, ValueError, TypeError, LookupError):
        return ""


def add_draft(project, job_type: str, inputs: dict | None = None, settings: dict | None = None, label: str = "",
              from_job: int | None = None, lane=None) -> dict:
    """A new draft: its inputs checked as a wire is (the job's own make checks the rest when it is run), its settings
    as the form would send them (jobspec.coerce: an unknown setting is refused now, not at Run)."""
    from .jobspec import coerce
    reg = _reg()
    spec = reg.get(job_type)
    if spec is None:
        raise ValueError(f"unknown job type {job_type!r}")
    inputs = {k: _norm(v) for k, v in (inputs or {}).items() if _given(v)}   # ("none": switched off, kept)
    _check_inputs(project, spec, inputs, reg)
    settings = coerce(spec.settings, dict(settings or {}))
    rec = dict(type=job_type, inputs=inputs, settings=settings, label=str(label or "")[:200], made=time.time())
    _draft_sym(project, rec)
    if from_job is not None:
        rec["from"] = int(from_job)
    if lane not in (None, "", "local"):
        rec["lane"] = lane

    def put(L, g):
        n = max([int(g.get("next") or 1)] + [int(x["id"][1:]) + 1 for x in L if is_draft(x.get("id"))])
        g["next"] = n + 1
        d = dict(id=f"d{n}", **rec)
        L.append(d)
        return d
    return _change_drafts(project, put)


def _draft_sym(project, x: dict) -> None:
    """A draft's symmetry from its inputs (jobinputs.with_input_symmetry: the refinement they come from) while it is
    not the user's own: filled when it has none, followed when its inputs change (`sym_from` says where it came from;
    a symmetry set in the node's panel stays)."""
    from .jobinputs import with_input_symmetry
    st = dict(x.get("settings") or {})
    if x.pop("sym_from", None):
        st.pop("sym", None)
    if "sym" not in st:
        try:
            st, note = with_input_symmetry(project, x["type"], x.get("inputs") or {}, st)
        except (KeyError, ValueError, TypeError):
            note = ""
        if note:
            x["sym_from"] = note
    x["settings"] = st


def set_draft_settings(project, did: str, settings: dict) -> dict:
    """These settings of a draft changed (jobspec.coerce over the ones it has: the node's panel sends one field)."""
    from .jobspec import coerce

    def go(L, g):
        d = next((x for x in L if x.get("id") == did), None)
        if d is None:
            raise KeyError(f"there is no draft {did}: it was run or removed meanwhile")
        spec = _reg().get(d["type"])
        d["settings"] = coerce(spec.settings, dict(d.get("settings") or {}, **(settings or {})))
        if "sym" in (settings or {}):                # (the user's own now: no longer follows the inputs)
            d.pop("sym_from", None)
        return d
    return _change_drafts(project, go)


def drop_draft(project, did: str) -> dict:
    """Remove a draft (KeyError: none such); its record is answered."""
    def take(L, g):
        d = next((x for x in L if x.get("id") == did), None)
        if d is None:
            raise KeyError(f"there is no draft {did}: it was run or removed meanwhile")
        L.remove(d)
        return d
    return _change_drafts(project, take)


def carries_found_poses(project, d: dict | None, inputs: dict) -> bool:
    """Whether a job made from draft d (a copy of a job, its record "from") with these inputs keeps the poses its job
    found for itself (not named by the user): then made under jobs.poses_carried - checked at its run."""
    from .jobinputs_apply import POSES_NAMED, _truthy
    try:
        o = project.job(int(d["from"])) if d and d.get("from") not in (None, "") else None
        pz = (inputs or {}).get("poses")
        return o is not None and pz not in (None, "", 0, "none") and str(pz).split(":")[0] == str(
            o.params.get("poses")).split(":")[0] and not _truthy(o.params.get(POSES_NAMED, False))
    except (KeyError, ValueError, TypeError):
        return False


def run_draft(project, did: str):
    """Make a draft's job through the queue (as the New job form: livesession.queue_user_job); the draft goes once
    the job exists - taken first, so two clicks make one job, and put back when the job is refused."""
    from .livesession import queue_user_job
    from .jobinputs import with_input_symmetry
    from .jobs import poses_carried
    d = drop_draft(project, did)
    try:
        st = dict(d.get("settings") or {})
        if d.get("sym_from"):                    # (filled from its inputs: read again now, as their jobs are)
            st.pop("sym", None)
        st, _ = with_input_symmetry(project, d["type"], d.get("inputs") or {}, st)
        with poses_carried(carries_found_poses(project, d, d.get("inputs") or {})):
            return queue_user_job(project, d["type"], d.get("inputs") or {}, st, d.get("label") or "",
                                  lane=d.get("lane"))
    except BaseException:
        restore_draft(project, d)
        raise


def wire(project, target, input_name: str, source: int, remove: bool = False, live_ids=(), ref=None) -> dict:
    """Wire job `source` into `target`'s input (remove: take it out; ref: only that reference). target a draft: its input
    changes. A job that has not started: made again with it (scheduler.edit_job: under a new number, jobs queued on it
    follow); a stopped / failed one: runs again with it (edit_job); a finished or running one is not changed - a draft
    copy with the new input is made, planned by scheduler._input_plan (copy=True: the settings an input change resets
    are reset, a CTF refit is copied as one). A Live session's job is refused (its inputs follow the session). Answer
    {action, job | draft, note}."""
    from .scheduler import _as_made, _input_plan
    from .livebranch import is_branch
    if is_branch(target):
        raise ValueError(f"{target} is a Live node: its inputs change with Edit as draft (in its panel)")
    reg = _reg()
    src = project.job(int(source))
    if is_draft(target):
        d = draft(project, target)
        spec = reg.get(d["type"])
        inp = _input(spec, input_name)
        if not remove and (why := _refusal(project, spec, inp, src, reg)):
            raise ValueError(why)

        def ch(L, g):
            x = next((y for y in L if y.get("id") == target), None)
            if x is None:
                raise KeyError(f"there is no draft {target}: it was run or removed meanwhile")
            ins = dict(x.get("inputs") or {})
            v = _with(inp, ins.get(inp.name), src.id, remove, ref)
            if _refs(v) == _refs(ins.get(inp.name)):
                return
            if _refs(v):
                ins[inp.name] = v
            else:
                ins.pop(inp.name, None)
            x["inputs"] = ins
            st = dict(x.get("settings") or {})
            _clear_classes(st, inp)
            if inp.setting:                          # (an input kept as a setting - helix, VolumeTools maps -: the
                st.pop(inp.name, None)               # setting is the input's old value; the input says it now)
            x["settings"] = st
            _draft_sym(project, x)                   # (a symmetry from the old input follows the new one)
        _change_drafts(project, ch)
        return dict(action="draft", draft=target, note=poses_note(project, target))
    j = project.job(int(target))
    if (j.params or {}).get("live") or j.id in {int(i) for i in live_ids}:
        raise ValueError(LIVE_REFUSAL.format(name=j.name))
    if j.status == "deleted":
        raise ValueError(f"{j.name} is deleted")
    if jm_refit(j):
        raise ValueError(REFIT_REFUSAL.format(name=j.name))
    jm = _as_made(j)
    spec = reg.get(jm.type)
    if spec is None:
        raise ValueError(f"{j.name}: {jm.type} jobs cannot be changed here")
    inp = _input(spec, input_name)
    in_place = j.status in NOT_STARTED + ENDED
    if not remove:
        if why := _refusal(project, spec, inp, src, reg):
            raise ValueError(why)
        if in_place and j.id == src.id:
            raise ValueError(f"{j.name} cannot be its own input")
        if in_place and j.name in project.lineage(src.id):
            raise ValueError(f"{src.name} was made from {j.name}: it cannot be its input (a loop)")
    now = current_inputs(spec, jm.params or {})
    new = _with(inp, now.get(inp.name), src.id, remove, ref)
    if _refs(new) == _refs(now.get(inp.name)):
        return dict(action="none", job=j.name, note="nothing changed")
    sent = new if _refs(new) else ""
    if in_place:
        if inp.setting and not _refs(new):           # (edit_job keeps an emptied input kept as a setting: its form)
            raise ValueError(f"{j.name}: its {inp.name.replace('_', ' ')} is taken out in its form (Change settings…)")
        from .scheduler import edit_job
        notes = []
        n = edit_job(project, j.id, inputs={inp.name: sent}, notes=notes)
        return dict(action="remake" if j.status in NOT_STARTED else "rerun", job=n.name, note="; ".join(notes))
    p = _input_plan(project, j.id, {inp.name: sent}, copy=True)
    if p["want"] == p["now"]:
        return dict(action="none", job=j.name, note="nothing changed")
    from .jobspec import when_reset
    settings = when_reset(p["spec"].type, p["spec"].settings, p["settings"])
    for i in p["spec"].inputs:                       # (an input kept as a setting, taken out: out of the settings too)
        if i.setting and p["want"].get(i.name) in (None, []):
            settings.pop(i.name, None)
    ins = {k: v for k, v in p["want"].items() if v is not None and v != []}
    d = add_draft(project, p["j"].type, ins, settings, p["label"], from_job=j.id, lane=(j.params or {}).get("lane"))
    return dict(action="copy", draft=d["id"], note=f"{j.name} stays as it is: draft {d['id']} is a copy with the change")


REFIT_REFUSAL = "{name} is a CTF refit: its inputs are changed in its form (Change settings…), not here"


def jm_refit(j) -> bool:
    """A CTF refit (a MotionCtf job with params refit_from): its form (RefitCtf) has other inputs than the node shows."""
    return j.type == "MotionCtf" and bool((j.params or {}).get("refit_from"))


def _action(j, inp, live_ids) -> tuple[str, str]:
    """What a drop on this job's input does, in words: (action, note); action "refused": the note says why."""
    how = "added to its" if inp.many else "as its"
    what = f"{how} {inp.name.replace('_', ' ')}"
    if (j.params or {}).get("live") or j.id in live_ids:
        return "refused", LIVE_REFUSAL.format(name=j.name)
    if jm_refit(j):
        return "refused", REFIT_REFUSAL.format(name=j.name)
    if j.status in NOT_STARTED:
        return "remake", f"{j.name} is made again with it {what} (a new number; jobs queued on it follow)"
    if j.status in ENDED:
        return "rerun", f"{j.name} runs again with it {what}"
    return "copy", f"{j.name} stays as it is: a draft copy takes it {what}"


def targets(project, source: int, live_ids=(), rows=None) -> dict:
    """Where a wire from job `source` can go, for the page while it is dragged: {source, kinds (its output sockets),
    targets: [{node, input, ok, why, action, note}] - every input of every job / draft that takes one of those kinds,
    with input_refusal's words when it cannot -, types: [{type, title, inputs: [{name, kinds}]}] - the job types a new draft dropped
    on empty space can be (the inputs that can take it) -, next: the job page's suggestions (jobinputs.suggest_next)}."""
    from .jobinputs_core import Cached, input_refusal
    from .uimeta import HIDDEN
    reg = _reg()
    cp = Cached(project, rows=rows)
    src = cp.job(int(source))
    outs = outputs(src.type, src.params, _select_source_type(cp, src), reg)
    up = set(cp.lineage(src.id)) - {src.name}
    live_ids = {int(i) for i in live_ids}
    memo = {}
    bad = _unusable(src)

    def why(t, inp):                            # False: not a candidate (another kind); "": it can; else the reason
        k = (t, inp.name)
        if k not in memo:
            ks = input_kinds(inp)
            if src.type not in inp.types and ks and not set(ks) & set(outs):
                memo[k] = False                 # (a type the input names is always asked: the kinds only colour)
            elif bad:
                memo[k] = bad
            else:
                try:
                    memo[k] = input_refusal(cp, reg[t], inp, src, reg) or ""
                except Exception as e:          # noqa: BLE001 - one odd check must not hide the other targets
                    memo[k] = f"cannot be checked ({e})"
        return memo[k]

    out = []
    for jid in cp.rows["id"].tolist():
        j = cp.job(int(jid))
        spec = reg.get(j.type)
        if spec is None or j.status == "deleted" or (j.id == src.id and j.status in NOT_STARTED + ENDED):
            continue
        for inp in spec.inputs:
            w = why(j.type, inp)
            if w is False:
                continue
            act, note = _action(j, inp, live_ids)
            if not w and src.id in _ids((j.params or {}).get(inp.name)):
                w = f"{src.name} is already its {inp.name.replace('_', ' ')}"
            if not w and j.name in up and act in ("remake", "rerun"):      # (a copy is a new job: no loop)
                w = f"{src.name} was made from {j.name}: a wire back would be a loop"
            if not w and act == "refused":
                w = note
            out.append(dict(node=j.id, input=inp.name, ok=not w, why=w or "", action="" if w else act,
                            note="" if w else note))
    for d in drafts(project):
        spec = reg.get(d["type"])
        for inp in (spec.inputs if spec is not None else ()):
            w = why(d["type"], inp)
            if w is False:
                continue
            if not w and src.id in _ids((d.get("inputs") or {}).get(inp.name)):
                w = f"{src.name} is already its {inp.name.replace('_', ' ')}"
            out.append(dict(node=d["id"], input=inp.name, ok=not w, why=w or "", action="" if w else "draft",
                            note="" if w else f"draft {d['id']} takes it as its {inp.name.replace('_', ' ')}"))
    types = []
    for t, spec in reg.items():
        if t in HIDDEN:
            continue
        ok = [dict(name=i.name, kinds=list(input_kinds(i))) for i in spec.inputs if why(t, i) == ""]
        if ok:
            types.append(dict(type=t, title=display(t), inputs=ok))
    types.sort(key=lambda x: x["title"].lower())
    try:
        from .jobinputs import suggest_next
        nxt = [] if bad else [x for x in suggest_next(project, src.id) if x.get("type") in reg
                              and x.get("type") not in HIDDEN]
    except Exception:                           # noqa: BLE001 - the suggestions are a convenience
        nxt = []
    return dict(source=src.id, kinds=outs, targets=out, types=types, next=nxt)
