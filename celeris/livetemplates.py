# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live templates: a saved set of Live nodes and extra pickers that a session takes in one step. Built
in: "Default line" (the stages alone), "Two pickers merged" (a general
DeepPick beside the pick stage's picker, merged by best peak), "Default + local refinement" (a mask from each refine
round, a local refinement in it). A user saves the session's nodes as a template of their own (live_templates.yaml in
the user's Celeris folder, as presets.yaml); a node's `locked` settings are shown on it and not changed there.

A template node: {key, type, label, settings, inputs {name: "stage:<k>" | "node:<key>" | a plain value}, trigger,
locked [setting names]}; its inputs follow the session's stages and the template's other nodes, never fixed jobs - a
session whose node takes a job of its own is saved without that node, and the answer says so."""
from __future__ import annotations

import json
import os
import time
import uuid

from . import pathmap

BUILT_IN = {
    "Default line": dict(about="the stages alone: movies to a refined map", pickers=[], nodes=[]),
    "Two pickers merged": dict(
        about="a general DeepPick beside the pick stage's picker; their picks merged by the best peak at each place",
        pickers=[dict(type="DeepPick", label="second", settings={})], nodes=[]),
    "Default + local refinement": dict(
        about="a mask from each refinement round better than 8 Å, and a local refinement in it once better than 4 Å",
        pickers=[],
        nodes=[dict(key="mask", type="MaskCreate", inputs={"map": "stage:refine"}),
               dict(key="local", type="LocalRefine", inputs={"particles": "stage:refine", "poses": "stage:refine",
                                                             "reference": "stage:refine", "mask": "node:mask"})]),
}


def user_path() -> str:
    d = os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris")
    return os.path.join(os.path.expanduser(d), "live_templates.yaml")


def _read_user() -> dict:
    p = user_path()
    if not os.path.exists(p):
        return {}
    import yaml
    try:
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return {str(k): v for k, v in d.items() if isinstance(v, dict)} if isinstance(d, dict) else {}


def listing() -> list:
    """Every template: name, about, built_in, what it adds (pickers, nodes by type)."""
    out = []
    for name, t in [*((n, dict(t, built_in=True)) for n, t in BUILT_IN.items()), *_read_user().items()]:
        out.append(dict(name=name, about=t.get("about") or "", built_in=bool(t.get("built_in")),
                        pickers=[p.get("type") for p in t.get("pickers") or []],
                        nodes=[n.get("type") for n in t.get("nodes") or []],
                        locked=sorted({k for n in t.get("nodes") or [] for k in n.get("locked") or []})))
    return out


def get(name: str) -> dict:
    if name in BUILT_IN:
        return BUILT_IN[name]
    t = _read_user().get(name)
    if t is None:
        raise KeyError(f"there is no Live template {name!r}")
    return t


def save(project, name: str, about: str = "", locked: dict | None = None) -> dict:
    """The session's nodes and extra pickers as the user's template `name` (a built-in name refused; an own one
    replaced). locked: {node id: [setting names]} fixed on the nodes made from it. Returns the template and what was
    left out (a node on a fixed job, a node fed by one left out)."""
    from . import livebranch as B
    from . import livesession as L
    name = str(name or "").strip()
    if not name or len(name) > 80:
        raise ValueError("give the template a name (at most 80 characters)")
    if name in BUILT_IN:
        raise ValueError(f"{name} is a built-in template: choose another name")
    d = L.load(project)
    pickers, left = [], []
    for i in (d["stages"]["pick"].get("options") or {}).get("also") or []:
        try:
            j = project.job(int(i))
        except (KeyError, ValueError, LookupError):
            continue
        st = _settings(j)
        own = [i.name for i in L._spec(j.type).inputs if i.name != "micrographs" and j.params.get(i.name)] + \
              [k for k in ("network", "positives", "templates") if st.get(k) not in (None, "", 0, "0", [], ())]
        if own:                                  # (a trained network, its good particles, templates: jobs of this
            left.append(f"{j.name}: its {', '.join(sorted(set(own)))} "                   # project, not portable)
                        f"{'is a job' if len(set(own)) == 1 else 'are jobs'} of this project")
            continue
        st.pop("curate", None)                   # (the session's micrograph gate: the gate gives it to the picker)
        pickers.append(dict(type=j.type, label=j.label or "", settings=_plain(st)))
    bs = {k: v for k, v in B._all(d).items() if B.is_branch(k) and isinstance(v, dict)}
    nodes = []
    for bid in sorted(bs, key=lambda k: int(k[1:])):          # (made in order: a node's input nodes come first)
        b = bs[bid]
        ins, bad = {}, None
        for nm, v in (b.get("inputs") or {}).items():
            refs = []
            for r in B._refs_of(v):
                if "stage" in r:
                    refs.append(f"stage:{r['stage']}")
                elif "branch" in r and r["branch"] in {n["key"] for n in nodes}:
                    refs.append(f"node:{r['branch']}")
                elif "value" in r:
                    refs.append(str(r["value"]))
                else:
                    bad = f"{B._title(b)}: its {nm.replace('_', ' ')} is a job of this project"
                    break
            if bad:
                break
            ins[nm] = refs if isinstance(v, list) else refs[0]
        spec = L._spec(b["type"])
        for i in spec.inputs:                    # inputs kept as settings (a HeteroRefine's references): job numbers
            v = (b.get("settings") or {}).get(i.name)                      # of this project, not portable
            if i.setting and v not in (None, "", 0, "0", [], ()) and \
                    any(B._REF.match(str(x).strip()) for x in (v if isinstance(v, (list, tuple)) else [v])):
                bad = bad or f"{B._title(b)}: its {i.name.replace('_', ' ')} is a job of this project"
        if bad:
            left.append(bad)
            continue
        lk = [k for k in (locked or {}).get(bid) or [] if k in (b.get("settings") or {})]
        nodes.append(dict(key=bid, type=b["type"], label=b.get("label") or "", settings=_plain(b.get("settings") or {}),
                          inputs=ins, trigger=dict(b.get("trigger") or {}), locked=lk))
    if not nodes and not pickers:
        raise ValueError("nothing to save: the session has no Live nodes or extra pickers that can go in a template"
                         + (f" ({'; '.join(left)})" if left else ""))
    t = dict(about=str(about or "")[:300], pickers=pickers, nodes=nodes, saved=time.strftime("%Y-%m-%d"))
    import tempfile

    import yaml
    from . import flocks
    p = user_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".lock", "a+", encoding="utf-8") as lk:  # (one writer at a time: read, change, write)
        flocks.flock(lk, flocks.LOCK_EX)
        try:
            allt = _read_user()
            allt[name] = t
            fd, tmp = tempfile.mkstemp(prefix=".live_templates.", dir=os.path.dirname(p))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.safe_dump(allt, f, sort_keys=False, allow_unicode=True)
            pathmap.replace(tmp, p)
        finally:
            flocks.flock(lk, flocks.LOCK_UN)
    return dict(name=name, template=t, left_out=left)


def _settings(j) -> dict:
    from dataclasses import asdict

    from .jobspec import settings_of
    from .livesession import _spec
    return asdict(settings_of(j, _spec(j.type).settings))


def _plain(v):
    """YAML-safe: tuples as lists, numpy scalars as numbers."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        return v.item()
    return v


def apply(project, name: str) -> dict:
    """The template's nodes added to the session (each as livebranch.add would make it: settings coerced, trigger
    its own or the type's usual one), its extra pickers on the pick stage (made now when the motion stage has a job,
    else once it has one: the pick stage's tpl_pickers, livestream.tick). Everything is checked before anything is added."""
    from . import livebranch as B
    from . import livesession as L
    from .jobspec import coerce
    t = get(name)
    d = L.load(project)
    have = {(b.get("type"), b.get("from_template")) for b in B._all(d).values() if isinstance(b, dict)}
    if any(tp == name for _, tp in have):
        raise ValueError(f"the session already has the nodes of {name}")
    recs = []
    keys = set()
    for n in t.get("nodes") or []:
        spec = L._spec(n["type"])
        ins = {}
        for inp in spec.inputs:
            v = (n.get("inputs") or {}).get(inp.name)
            if v in (None, "", []):
                if not inp.optional and (n.get("settings") or {}).get(inp.name) in (None, "", [], 0):
                    raise ValueError(f"template {name}: {n['type']} needs its {inp.name.replace('_', ' ')}")
                continue
            refs = []
            for r in (v if isinstance(v, list) else [v]):
                r = str(r)
                if r.startswith("stage:"):
                    if r[6:] not in B.SOURCE_STAGES:
                        raise ValueError(f"template {name}: {B.STREAM_REFUSAL.format(stage=L.NAMES.get(r[6:], r[6:]))}")
                    refs.append({"stage": r[6:]})
                elif r.startswith("node:"):
                    if r[5:] not in keys:
                        raise ValueError(f"template {name}: {n['type']} takes node {r[5:]}, which comes after it")
                    refs.append({"node": r[5:]})
                else:
                    refs.append({"value": r})
            ins[inp.name] = refs if inp.many else refs[0]
        if not any("stage" in r or "node" in r for v in ins.values() for r in B._refs_of(v)):
            raise ValueError(f"template {name}: {n['type']} follows nothing of the session")
        settings = dict(n.get("settings") or {})
        if n["type"] == "Select" and "mode" not in settings:
            settings["mode"] = "auto"
        settings = coerce(spec.settings, settings)
        tr = B.coerce_trigger(n.get("trigger") or {}, B.default_trigger(n["type"]))
        recs.append((n.get("key") or f"n{len(recs)}", dict(
            type=n["type"], label=str(n.get("label") or "")[:200], settings=settings, lane="", inputs=ins,
            trigger=tr, state="running", jobs=[], last_n=0, last_t=0.0, made=time.time(), from_template=name,
            locked=[k for k in n.get("locked") or [] if k in settings])))
        keys.add(recs[-1][0])
    pickers = [dict(type=p["type"], label=str(p.get("label") or ""), settings=dict(p.get("settings") or {}))
               for p in t.get("pickers") or []]
    for p in pickers:
        if p["type"] not in L.MERGE_PICKERS:
            raise ValueError(f"template {name}: a merged picker is a {' or '.join(L.MERGE_PICKERS)}")
        coerce(L._spec(p["type"]).settings, {k: v for k, v in p["settings"].items() if k not in ("micrographs",)})

    made = {}

    def put(d2, bs):
        if any(isinstance(b, dict) and b.get("from_template") == name for b in bs.values()) or \
                (pickers and _has_pickers(project, d2, name)):   # (read again under the lock: two requests at once
            raise ValueError(f"the session already has the nodes of {name}")   # added the same template twice)
        out = []
        for key, rec in recs:
            for v in rec["inputs"].values():
                for r in B._refs_of(v):
                    if "node" in r:
                        r["branch"] = made[r.pop("node")]
            n = max([int(d2.get("branch_next") or 1)] + [int(k[1:]) + 1 for k in bs if B.is_branch(k)])
            d2["branch_next"] = n + 1
            bid = f"b{n}"
            bs[bid] = dict(id=bid, **rec)
            made[key] = bid
            L.event(d2, f"Live: {B._title(bs[bid])} added from the template {name} - {B.trigger_text(rec['trigger'])}")
            out.append(bs[bid])
        if pickers:
            d2["stages"]["pick"].setdefault("tpl_pickers", []).extend(
                dict(p, template=name, key=uuid.uuid4().hex[:12]) for p in pickers)   # (key: one entry, made once)
            L.event(d2, f"Live: the template {name} adds {len(pickers)} picker(s) merged on the Pick stage")
        return out
    nodes = B._change(project, put)
    for b in nodes:
        B._audit(project, "added", b, trigger=b["trigger"], settings=b["settings"], inputs=b["inputs"], template=name)
    return dict(template=name, nodes=[b["id"] for b in nodes], pickers=len(pickers))


def _has_pickers(project, d: dict, name: str) -> bool:
    """The pick stage has the template's pickers already: waiting to be made (tpl_pickers) or made and at work (its
    extra pickers, live_template = name) - applied again it would pick the same micrographs twice."""
    ps = d["stages"]["pick"]
    if any(x.get("template") == name for x in ps.get("tpl_pickers") or []):
        return True
    for i in (ps.get("options") or {}).get("also") or []:
        try:
            j = project.job(int(i))
        except (KeyError, ValueError, LookupError, TypeError):
            continue
        if j.params.get("live_template") == name and j.status != "deleted":
            return True                          # (failed, yielded or stopped: the stage holds it and retries it)
    return False


def _key(p: dict) -> str:
    """A pending template picker's identity: its key (one per entry added), else its content."""
    return str(p.get("key") or json.dumps(p, sort_keys=True, default=str))


def make_pending_pickers(t) -> None:
    """The pickers a template added (the pick stage's tpl_pickers), made while the pick stage runs and the motion stage
    has a MotionCtf job: each on its micrographs, an extra picker of the pick stage (options also, written under the
    live.json lock before it is made live; merged by _merge_tick). Runs in the chain's tick (livestream.tick) under the
    scheduler's HOLD, so none starts before it is the session's; only the entries handled here leave the list (a
    template applied meanwhile keeps its own)."""
    from . import livesession as L
    from .scheduler import queue_job
    s = t.st["pick"]
    pend = s.get("tpl_pickers") or []
    mc, pk = t.job("motion"), t.job("pick")
    if not pend or mc is None or mc.type != "MotionCtf" or pk is None or s.get("state") != "running":
        return
    now = L.load(t.p)["stages"]                  # (read again: a stop / pause or other stage jobs since the tick
    if now["pick"].get("state") != "running" or now["motion"].get("job") != mc.id or \
            now["pick"].get("job") != pk.id:     # read it - the next tick, on what is there then)
        return
    made, done = [], []
    for p in pend:
        done.append(_key(p))
        try:
            st = dict(p.get("settings") or {})
            fields = set(L._spec(p["type"]).settings.__dataclass_fields__)
            for k in ("diameter_a",):            # (the particle's size: the stage's picker's, unless the template's)
                if k in fields and not st.get(k) and pk.params.get(k):
                    st[k] = pk.params[k]
            j = queue_job(t.p, p["type"], dict(micrographs=mc.id), st,
                          label=p.get("label") or "", params=dict(L._share_params(t.p, mc, "movies", new=True),
                                                                  live_template=str(p.get("template") or "")))
            L._gate_one(t.p, t.p.job(j.id), mc, L._gate_job(t.p, t.d))   # (the session's micrograph gate from its
            #                                                              first micrograph on, as the gate gives it)
            made.append((j, p))
        except (ValueError, KeyError, LookupError, TypeError) as e:
            t.note(f"Pick: the template {p.get('template')}'s {p.get('type')} was not made: {e}")
    from .scheduler import cancel
    with L._locked(t.p):                         # (one write: the stage's state read again - stopped or paused
        d = L.load(t.p)                          # since this tick read it: the pickers made are cancelled and wait)
        ps = d["stages"]["pick"]
        if ps.get("state") != "running" or d["stages"]["motion"].get("job") != mc.id or ps.get("job") != pk.id:
            for j, _ in made:                    # (changed in the moments since the read above: these wait; a
                try:                             # cancelled job of the template is deleted, not left in the list)
                    cancel(t.p, t.p.job(j.id))
                    t.p.delete_job(t.p.job(j.id))
                except (ValueError, PermissionError, KeyError, AttributeError):
                    pass
            return
        ps["tpl_pickers"] = [x for x in ps.get("tpl_pickers") or [] if _key(x) not in done]
        ps["options"] = dict(ps.get("options") or {})
        ps["options"]["also"] = [*(int(x) for x in ps["options"].get("also") or []), *(j.id for j, _ in made)]
        L.save(t.p, d)
        for j, _ in made:                        # (live, under the same lock as set_stage's pause / stop)
            L._make_live(t.p, "pick", t.p.job(j.id), "running")
    s["tpl_pickers"] = list(ps["tpl_pickers"])   # (the tick's copy as written: its flush writes no older)
    s["options"] = dict(ps["options"])
    for j, p in made:
        t.note(f"Pick: {j.name} picks beside the stage's picker, merged (the template {p.get('template')})")
