# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Live branches: nodes the session runs in rounds beside its stages.

A branch is one node of the Jobs view: a job type, its settings, its inputs and a trigger - when a new round (a new job)
is made. It lives in live.json `branches` {"b<n>": record}; its rounds are jobs with the param `live_branch`. An input
refers to a stage ({"stage": "extract"}: follows the session's stage), another branch ({"branch": "b2"}: its newest
finished round), a fixed job ({"job": "12"} or a class "12:3") or a plain value ({"value": "none"}, a path).

One trigger menu for every node (TRIGGER, MODES): every N new particles, every T minutes, N or T, when grown x times,
once at N (or min_final at the end), at the end of the collection, after each new round of its input ("after": the
chain - DensMod after each Refine round), or by hand (▶). start_after holds the first round back; last_at_end runs one
more round on everything once the collection is over. Conditions on any round mode (0 = off): min_grow (the input's
particles grew at least x times since the last round), better_than_a (the input's map better than this, Å) and
min_gain_a (the input's map at least this many Å better than the one the last round took). A new input round that
fails a condition is skipped (said once on the node and in the events) and the next one is looked at. `live` belongs to the stream stages
(shown on them, not choosable here). during_collection (off by default; pose_refusal says which nodes take it): a
node that needs particles with their poses from the Refine stage (3D classes, a local refinement) runs on the
continuous refinement's best round so far - kept as a job of its own, a pose round (_pose_round) - and once more on
the finished refinement; off, it waits for the finished refinement. A round reads a frozen input: the Extract
stage's particles as a Select of those extracted so far (of micrographs the gate passes), as batch 2D rounds do; a
later stage's newest finished job.

The stages show the same menu (stage_trigger), read from and written to their own options (stage_options), so one
badge reads the same on every node of the graph. The tick's branch pass (tick) runs after the stages, each branch on
its own: an error shows on that node and the others go on."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import time
from types import SimpleNamespace

from . import jobrules, pathmap

MODES = ("every_n", "every_t", "n_or_t", "grow", "once_at", "at_end", "after", "by_hand")
ROUND_MODES = ("every_n", "every_t", "n_or_t", "grow")
TRIGGER = dict(mode="by_hand", n=10000, t_min=5.0, x=1.2, start_after=0, min_final=2000, last_at_end=True,
               min_grow=0.0, better_than_a=0.0, min_gain_a=0.0, max_rounds=0, during_collection=False)
CONDITIONS = ("min_grow", "better_than_a", "min_gain_a")
MODE_NAMES = {"every_n": "every N new particles", "every_t": "every T minutes", "n_or_t": "every N or T, first",
              "grow": "when grown x times", "once_at": "once, at N particles", "at_end": "once, at the end",
              "by_hand": "by hand (▶)", "after": "after each new round of its input", "live": "live (stream)",
              "each_round": "with each 2D round"}
# the inputs a round may follow: the stages whose finished job is a whole result (Extract: a snapshot of it)
SOURCE_STAGES = ("extract", "gate", "select", "class2d", "abinitio", "refine", "reconstruct")
STREAM_REFUSAL = ("{stage} runs live for the session: a round needs a finished input - take the Extract stage's "
                  "particles, or a later stage's job (an extra picker goes on the Pick card, merged live)")
ROUNDS_3D = ("Refine3D", "LocalRefine", "Class3D", "HeteroRefine", "MultiBody", "Modes3D", "Reconstruct",
             "SubParticles", "SymExpand")
# what follows a map round by round (the chain after Refine): (min_gain_a, better_than_a); a map job's "new round" is a
# newer finished job of its input
AFTER_MAP = {"DensityModify": (0.1, 0.0), "Sharpen": (0.0, 0.0), "Structor": (0.2, 4.0), "ModelValidate": (0.0, 0.0),
             "LigandReport": (0.0, 0.0), "MapScore": (0.0, 0.0), "LocalRefine": (0.0, 4.0), "MaskCreate": (0.0, 8.0)}
AT_END = ("Polish", "AttributeGains", "RebalanceViews")
# once, after the first refinement round that passes (owner's design, 12-19): CTF refinement on a map better than 4 Å
ONCE_AFTER = {"CtfRefine": 4.0}
POSE_KINDS = ("particles", "poses")                # the inputs a pose round stands in for (a map: a map round)
DURING_TEXT = ("Runs on the best refinement round so far while movies come in, and again on the final refinement, "
               "unless the round it took ended as the best. "
               "Uses GPU time beside the streams.")
BUSY = ("queued", "running", "waiting")
_ID = re.compile(r"^b\d+$")
_REF = re.compile(r"^\d+(:\d+)?$")


def is_branch(ref) -> bool:
    return isinstance(ref, str) and bool(_ID.match(ref))


# ------------------------------------------------------------------ triggers
START_3D = 50000            # a 3D node's first round (default trigger): the refine stage's own min_particles


def default_trigger(job_type: str) -> dict:
    """The trigger a new branch of this type starts with (the session's stages' defaults)."""
    if job_type == "Class2D":
        return dict(TRIGGER, mode="n_or_t", n=10000, t_min=5.0)
    if job_type == "InitialModel":
        return dict(TRIGGER, mode="once_at", n=50000, min_final=2000)
    if job_type in ONCE_AFTER:
        return dict(TRIGGER, mode="after", better_than_a=ONCE_AFTER[job_type], max_rounds=1)
    if job_type in AFTER_MAP:
        gain, better = AFTER_MAP[job_type]
        return dict(TRIGGER, mode="after", min_gain_a=gain, better_than_a=better)
    if job_type == "Select":
        return dict(TRIGGER, mode="after")
    if job_type in ("Class3D", "HeteroRefine"):
        return dict(TRIGGER, mode="grow", x=2.0, start_after=150000)
    if job_type in ROUNDS_3D:                    # (first at the refine stage's own start, min_particles 50,000: from
        return dict(TRIGGER, mode="grow", x=1.2, start_after=START_3D)   # 0 it was due at 1, 2, 3 ... particles, 36
    #                                              GPU rounds by 2,000, each holding the chain)
    if job_type in AT_END or job_type.startswith("Export"):
        return dict(TRIGGER, mode="at_end")
    return dict(TRIGGER)


def coerce_trigger(tr: dict | None, base: dict | None = None, usual: dict | None = None) -> dict:
    """A trigger as stored: base (or TRIGGER) with these fields on top, each checked. A field given as None (emptied in
    the node's panel) goes back to its usual value: usual's (the node type's or the stage's default trigger), else
    base's."""
    out = dict(TRIGGER, **{k: v for k, v in (base or {}).items() if k in TRIGGER})
    for k, v in (tr or {}).items():
        if k not in TRIGGER:
            raise ValueError(f"unknown trigger setting {k!r} ({', '.join(TRIGGER)})")
        if v is None and k != "mode":
            v = dict(out, **(usual or {}))[k]
        if k == "mode":
            if v not in MODES:
                raise ValueError(f"trigger {v!r}: one of {', '.join(MODES)} (live is the stream stages' own)")
        elif k in ("last_at_end", "during_collection"):
            if type(v) is not bool:
                raise ValueError(f"{k} must be true or false")
        else:
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"trigger {k} must be a number, not {v!r}") from None
            if not math.isfinite(f) or f < 0:
                raise ValueError(f"trigger {k} must be a number of 0 or more")
            if k == "n" and f < 1:
                raise ValueError("trigger n must be at least 1")
            if k == "t_min" and f <= 0:
                raise ValueError("trigger t_min must be more than 0 minutes")
            if k == "x" and f <= 1.0:
                raise ValueError("trigger x (grow) must be more than 1")
            if k == "min_grow" and 0 < f <= 1.0:
                raise ValueError("trigger min_grow must be more than 1 (or 0: off)")
            v = f if k in ("t_min", "x", *CONDITIONS) else int(round(f))
        out[k] = v
    return out


def trigger_text(tr: dict) -> str:
    """One line for the node's badge: "every 10,000 new or 5 min, first at 20,000 · last round at the end"."""
    m = tr.get("mode")
    n, t = f"{int(tr.get('n') or 0):,}", f"{float(tr.get('t_min') or 0):g} min"
    text = {"every_n": f"every {n} new", "every_t": f"every {t} with new", "n_or_t": f"every {n} new or {t}",
            "grow": f"when grown ×{float(tr.get('x') or 0):g}", "once_at": f"once at {n}",
            "at_end": "once, at the end of the collection", "by_hand": "on ▶ only", "live": "live",
            "each_round": "with each 2D round", "after": "after each new round of its input"}.get(m, str(m))
    if m == "once_at" and int(tr.get("min_final") or 0):
        text += f" (or {int(tr['min_final']):,} at the end)"
    if m in ROUND_MODES and int(tr.get("start_after") or 0):
        text += f", first at {int(tr['start_after']):,}"
    if m in ROUND_MODES and tr.get("last_at_end"):
        text += " · last round at the end"
    if m in (*ROUND_MODES, "after"):
        text += conditions_text(tr)
    if int(tr.get("max_rounds") or 0) and m != "by_hand":
        text += " · once" if int(tr["max_rounds"]) == 1 else f" · at most {int(tr['max_rounds'])} rounds"
    if tr.get("during_collection"):
        text += " · during the collection too"
    return text


def conditions_text(tr: dict) -> str:
    out = []
    if float(tr.get("min_grow") or 0) > 1:
        out.append(f"if grown ×{float(tr['min_grow']):g}")
    if float(tr.get("better_than_a") or 0) > 0:
        out.append(f"if better than {float(tr['better_than_a']):g} Å")
    if float(tr.get("min_gain_a") or 0) > 0:
        out.append(f"if {float(tr['min_gain_a']):g} Å better")
    return (", " + ", ".join(out)) if out else ""


def failed_condition(tr: dict, b: dict, n: int, counted: bool, res) -> str | None:
    """Why a round that is due is skipped by the trigger's conditions (None: it runs). res: the input's resolution
    (Å; None when it has none); b's last_n / last_res: what the last round took."""
    rounds = len(b.get("jobs") or [])
    g = float(tr.get("min_grow") or 0)
    if g > 1 and counted and rounds and int(b.get("last_n") or 0) and int(b["last_n"]) <= n < g * int(b["last_n"]):
        # (an input smaller than the last round's - replaced or shrunk - is counted from zero: due)
        return f"{n:,} particles, under ×{g:g} of the last round's {int(b['last_n']):,}"
    better = float(tr.get("better_than_a") or 0)
    if better > 0 and (res is None or res >= better):
        return "its input has no resolution yet" if res is None else f"{res:.2f} Å, not better than {better:g} Å"
    gain = float(tr.get("min_gain_a") or 0)
    if gain > 0 and rounds and b.get("last_res") and res is not None and float(b["last_res"]) - res < gain:
        return f"{res:.2f} Å, {float(b['last_res']) - res:.2f} Å better than the last round's input, under {gain:g} Å"
    return None


def due(tr: dict, b: dict, n: int, counted: bool, fresh: bool, over: bool, now: float) -> tuple:
    """(make a round now, why not - the node's line -, seconds until it is due or None). b: the branch's record
    (jobs, last_n, last_t, made, end_done, run_now); n: the input's particles now (counted: the input has a count; else
    fresh says its result is newer than the last round's); over: the collection is over."""
    m = tr["mode"]
    rounds = len(b.get("jobs") or [])
    last_n = int(b.get("last_n") or 0) if rounds else 0
    anew = rounds == 0
    if counted and n < last_n:                   # (the input shrank or was replaced - a re-extraction, a smaller
        last_n, anew = 0, True                   # selection: counted from zero as a first round, not from the
        #                                          retired job's count, which held every count trigger and the end
        #                                          round)
    last_t = float(b.get("last_t") or 0) if rounds else float(b.get("made") or now)
    if b.get("run_now"):
        return True, None, None
    if int(tr.get("max_rounds") or 0) and rounds >= int(tr["max_rounds"]):
        return False, f"has run its {int(tr['max_rounds'])} round{'s' * (int(tr['max_rounds']) > 1)} (▶: one more)", None
    if m == "by_hand":
        return False, "runs on ▶", None
    if m == "after":
        if not fresh:
            return False, ("waiting for a new round of its input" if rounds else "waiting for its input's first round"), None
        return True, None, None
    if m == "at_end":
        if b.get("end_done"):
            return False, "ran at the end of the collection", None
        if not over:
            return False, "runs once the collection is over", None
        return (n > 0 or not counted), "no particles", None
    if m == "once_at":
        if rounds:
            return False, "ran once", None
        if counted and n >= int(tr["n"]):
            return True, None, None
        if over and (not counted or n >= max(1, int(tr["min_final"]))):
            return True, None, None
        if over:
            return False, f"the collection is over with {n:,} particles (fewer than {int(tr['min_final']):,})", None
        return False, f"once at {int(tr['n']):,} particles ({n:,} now)", None
    if not counted:                              # (a map: a newer result is the "new" of the menu)
        if not fresh:
            return False, "waiting for a newer result of its input", None
        wait = last_t + float(tr["t_min"]) * 60 - now if m == "every_t" else 0.0
        return (wait <= 0), (None if wait <= 0 else f"next round in {_ago(wait)}"), (None if wait <= 0 else wait)
    if over and n > last_n and tr.get("last_at_end") and not b.get("end_done"):
        return True, None, None                  # (the end round: also of a node that never reached start_after - a
    if anew and n < max(1, int(tr["start_after"])):            # short collection left it without any round)
        return False, (f"the collection is over with {n:,} particles (fewer than its first round's "
                       f"{max(1, int(tr['start_after'])):,}): ▶ runs it on them" if over else
                       f"first round at {max(1, int(tr['start_after'])):,} particles ({n:,} now)"), None
    new = n - last_n
    by_n = new >= int(tr["n"])
    wait = last_t + float(tr["t_min"]) * 60 - now
    by_t = new > 0 and wait <= 0
    if m == "every_n":
        return by_n, None if by_n else f"next round at {last_n + int(tr['n']):,} particles ({n:,} now)", None
    if m == "every_t":
        if by_t:
            return True, None, None
        return False, ("waiting for new particles" if new <= 0 else f"next round in {_ago(wait)}"), \
            (None if new <= 0 else wait)
    if m == "n_or_t":
        if by_n or by_t:
            return True, None, None
        return False, (f"next round at {last_n + int(tr['n']):,} particles ({n:,} now)" +
                       ("" if new <= 0 else f" or in {_ago(wait)}")), (None if new <= 0 else wait)
    target = max(last_n + 1, math.ceil(float(tr["x"]) * last_n)) if not anew else max(1, int(tr["start_after"]))
    if n >= target:
        return True, None, None
    return False, f"next round at {target:,} particles ({n:,} now)", None


def _ago(s: float) -> str:
    from .livesession import _ago as ago
    return ago(s)


# ------------------------------------------------------------------ the stages' triggers (their own options)
def stage_trigger(stage: str, o: dict) -> dict:
    """The trigger menu's view of a stage's options: {trigger, text, modes (choosable), fields (editable)}."""
    from .livesession import STREAM_STAGES
    if stage in STREAM_STAGES:
        tr = dict(TRIGGER, mode="live")
        return dict(trigger=tr, text="live", modes=[], fields=[])
    if stage in ("gate", "select"):
        tr = dict(TRIGGER, mode="each_round")
        return dict(trigger=tr, text="with each 2D round", modes=[], fields=[])
    if stage == "class2d":
        tr = dict(TRIGGER, mode="n_or_t" if o.get("continuous", True) else "grow", n=int(o["step"]),
                  t_min=round(float(o["every_s"]) / 60, 2), x=float(o["grow"]), start_after=int(o["min_particles"]),
                  last_at_end=True)               # (both modes' values: a switch keeps the other's)
        return dict(trigger=tr, text=trigger_text(tr), modes=["n_or_t", "grow"],
                    fields=["n", "t_min", "x", "start_after"])
    if stage == "abinitio":
        tr = dict(TRIGGER, mode="once_at", n=int(o["min_particles"]), min_final=int(o["min_final"]))
        return dict(trigger=tr, text=trigger_text(tr), modes=["once_at"], fields=["n", "min_final"])
    if stage == "refine":
        tr = dict(TRIGGER, mode="grow", x=float(o["grow"]), start_after=int(o["min_particles"]),
                  min_final=int(o["min_final"]), last_at_end=True)
        return dict(trigger=tr, text=trigger_text(tr), modes=["grow"], fields=["x", "start_after", "min_final"])
    if stage == "reconstruct":
        tr = dict(TRIGGER, mode="n_or_t", n=int(o["step"]), t_min=round(float(o["every_s"]) / 60, 2),
                  last_at_end=True)
        return dict(trigger=tr, text=trigger_text(tr), modes=["n_or_t"], fields=["n", "t_min"])
    return dict(trigger=dict(TRIGGER), text="", modes=[], fields=[])


def stage_options(stage: str, o: dict, tr: dict, usual: dict | None = None) -> dict:
    """The stage options a trigger edited on the stage's node stands for (set_stage options). Refused: a mode the
    stage has not, a field it does not take. usual: the stage's options a field given as None goes back to."""
    view = stage_trigger(stage, o)
    if not view["modes"]:
        raise ValueError(f"{stage}: its trigger is fixed ({view['text']})")
    want = coerce_trigger(tr, view["trigger"], usual=stage_trigger(stage, usual)["trigger"] if usual else None)
    if want["mode"] not in view["modes"]:
        raise ValueError(f"{stage} runs {' or '.join(MODE_NAMES[m] for m in view['modes'])}, not {MODE_NAMES[want['mode']]}")
    for k in tr or {}:
        if k != "mode" and k not in view["fields"] and want[k] != view["trigger"][k]:
            raise ValueError(f"{stage}: {k} is not one of its trigger's settings ({', '.join(view['fields'])})")
    if stage == "class2d":
        out = dict(continuous=want["mode"] == "n_or_t", min_particles=int(want["start_after"]))
        if want["mode"] == "n_or_t":
            out.update(step=int(want["n"]), every_s=float(want["t_min"]) * 60)
        else:
            out.update(grow=float(want["x"]))
        return out
    if stage == "abinitio":
        return dict(min_particles=int(want["n"]), min_final=int(want["min_final"]))
    if stage == "refine":
        return dict(grow=float(want["x"]), min_particles=int(want["start_after"]), min_final=int(want["min_final"]))
    return dict(step=int(want["n"]), every_s=float(want["t_min"]) * 60)     # reconstruct


def set_stage_trigger(project, stage: str, trigger: dict) -> dict:
    from . import livesession as L
    if stage not in L.ALL_STAGES:
        raise ValueError(f"no live stage {stage!r}")
    d = L.load(project)
    o = d["stages"][stage]["options"]
    return L.set_stage(project, stage, options=stage_options(stage, o, trigger, L.state.usual_options(d, stage)))


# ------------------------------------------------------------------ the branches in live.json
def _all(d: dict) -> dict:
    b = d.get("branches")
    if not isinstance(b, dict):
        b = d["branches"] = {}
    return b


def branches(project) -> dict:
    import os
    from . import livesession as L
    if not os.path.exists(L.path(project)):
        return {}
    return {k: v for k, v in _all(L.load(project)).items() if is_branch(k) and isinstance(v, dict)}


def queued_gpu_rounds(project) -> list:
    """The nodes' rounds that wait in the queue for a GPU of this machine (not a CPU round, not a lane's): session
    jobs like the stages' - they follow the session's jobs per GPU (configure, _one) and idle movie workers make
    room for them (livesession.gpus._yield_movies)."""
    out = []
    for b in branches(project).values():
        j = _last(project, b)
        if j is not None and j.status in ("queued", "waiting") and not b.get("lane") and \
                _gpu_round(b["type"], b.get("settings")):
            out.append(j)
    return out


def _change(project, fn):
    """fn(live.json dict, branches dict) under live.json's lock, written back; fn's answer is returned."""
    from . import livesession as L
    with L._locked(project):
        d = L.load(project)
        out = fn(d, _all(d))
        L.save(project, d)
    return out


def _get(bs: dict, bid: str) -> dict:
    b = bs.get(bid)
    if not isinstance(b, dict):
        raise KeyError(f"there is no Live node {bid}: it was removed meanwhile")
    return b


def _ref_of(project, d: dict, ref) -> dict:
    """A draft's input reference as a branch's: the session's stage it is the job of, a branch it is a round of, else
    the job itself (or a plain value: a path, "none")."""
    from . import livesession as L
    s = str(ref).strip()
    if re.match(r"^\d+_\w", s):                 # a job by its name ("004_extract_...")
        try:
            s = str(project.job(s).id)
        except (KeyError, ValueError, LookupError):
            pass
    if not _REF.match(s):
        return {"value": s}
    jid = int(s.split(":")[0])
    if ":" not in s:
        for k in L.ALL_STAGES:
            st = d["stages"].get(k) or {}
            if jid in (st.get("job"), st.get("prev")):
                if k not in SOURCE_STAGES:
                    raise ValueError(STREAM_REFUSAL.format(stage=L.NAMES[k]))
                return {"stage": k}
        try:
            b = project.job(jid).params.get("live_branch")
        except (KeyError, ValueError, LookupError):
            b = None
        if b and b in _all(d):
            return {"branch": b}
    return {"job": s}


def _follows(ref: dict) -> bool:
    return "stage" in ref or "branch" in ref


def _refs_of(v) -> list:
    return v if isinstance(v, list) else [v]


def pose_refusal(job_type: str, inputs: dict | None) -> str | None:
    """Why a node of this type with these inputs cannot run during the collection (trigger during_collection), or
    None. It can when an input takes particles or poses from the Refine stage and each such input accepts a particle
    table with poses kept as a job of its own (a pose round: an ImportParticles job). A job that needs the poses and
    the half maps in one job (CtfRefine, Polish) cannot: it runs on the finished refinement."""
    from . import livesession as L
    from .jobrules import POSE_ROUND
    from .uimeta import display_name
    kinds = {i.name: i for i in L._spec(job_type).inputs}
    took = False
    for name, v in (inputs or {}).items():
        inp = kinds.get(name)
        if inp is None or not any(isinstance(r, dict) and r.get("stage") == "refine" for r in _refs_of(v)):
            continue
        if inp.kind == "map":
            continue
        if inp.kind not in POSE_KINDS or POSE_ROUND not in inp.types or POSE_ROUND in inp.exclude:
            if "map" in (inp.require or ()):
                return (f"{display_name(job_type)} takes the refinement's particles, poses and half maps as one "
                        f"job: it runs on the finished refinement")
            return (f"{display_name(job_type)} cannot take a refinement round's particles on its "
                    f"{name.replace('_', ' ')} input: it runs on the finished refinement")
        pin = next((i for i in kinds.values() if i.kind == "poses"), None)
        if inp.kind == "particles" and pin is not None and pin.name != name and \
                (POSE_ROUND not in pin.types or POSE_ROUND in pin.exclude):
            # (particles that hold poses are checked as the job's poses too: jobinputs.input_refusal)
            return (f"{display_name(job_type)} cannot take a refinement round's particles on its "
                    f"{name.replace('_', ' ')} input (its poses are not ones it works on): it runs on the finished "
                    f"refinement")
        took = True
    if not took:
        return (f"{display_name(job_type)} takes no particles with poses from the Refine stage: nothing changes "
                f"for it during the collection")
    return None


def add(project, draft_id: str, trigger: dict | None = None) -> dict:
    """A draft made a Live node: its type, settings, label and lane, its inputs following the session's stages /
    nodes they are jobs of, and a trigger (default_trigger of the type, these fields on top). The draft goes - taken
    first and put back when the node is refused. Refused: an input on a stream stage (STREAM_REFUSAL), no input that
    follows the session (it would never get new particles: Run it as a job), a required input not connected."""
    from . import jobgraph
    from . import livesession as L
    from .jobspec import coerce
    dr = jobgraph.drop_draft(project, draft_id)
    with jobgraph.put_back_if_refused(project, dr):
        spec = L._spec(dr["type"])
        tr = coerce_trigger(trigger, default_trigger(dr["type"]))
        d0 = L.load(project)
        given, inputs = dr.get("inputs") or {}, {}
        for inp in spec.inputs:
            raw = given.get(inp.name)
            refs = jobgraph._refs(raw)
            if not refs:
                if isinstance(raw, str) and raw.strip().lower() == "none":
                    inputs[inp.name] = {"value": "none"}
                elif not inp.optional and (dr.get("settings") or {}).get(inp.name) in (None, "", [], 0):
                    raise ValueError(f"connect its {inp.name.replace('_', ' ')} first")   # (given as a setting: ok)
                continue
            if len(refs) > 1 and not inp.many:
                raise ValueError(f"its {inp.name.replace('_', ' ')} takes one job")
            mapped = [_ref_of(project, d0, r) for r in refs]
            inputs[inp.name] = mapped if inp.many else mapped[0]
        if not any(_follows(r) for v in inputs.values() for r in _refs_of(v)):
            raise ValueError("none of its inputs follows the Live session: connect one to a session job (Extract, "
                             "Select classes, Refine ...), or ▶ Run it once as a job")
        why = pose_refusal(dr["type"], inputs) if tr.get("during_collection") else None
        if why:
            raise ValueError(why)
        given_settings = dict(dr.get("settings") or {})
        if dr.get("sym_from"):                   # (filled from the draft's inputs: their refinement's, read now)
            given_settings.pop("sym", None)
        from .jobinputs import with_input_symmetry
        # (not given: its input refinement's, read again for each round from that round's inputs: _round_settings)
        sym_auto = "sym" in {f.name for f in dataclasses.fields(spec.settings)} and \
            not str(given_settings.get("sym") or "").strip()
        given_settings, sym_note = with_input_symmetry(project, dr["type"], given, given_settings)
        if dr["type"] == "Select" and "mode" not in given_settings:
            given_settings["mode"] = "auto"      # (a Live node chooses by the rule each round; "wait": yours each time)
        settings = coerce(spec.settings, given_settings)
        rec = dict(type=dr["type"], label=str(dr.get("label") or "")[:200], settings=settings,
                   lane=dr.get("lane") or "", inputs=inputs, trigger=tr, state="running", jobs=[], last_n=0,
                   last_t=0.0, made=time.time(), since=time.time(), from_draft=draft_id,
                   **({"sym_auto": True, "sym_from": sym_note} if sym_auto else {}))

        def put(d, bs):
            n = max([int(d.get("branch_next") or 1)] + [int(k[1:]) + 1 for k in bs if is_branch(k)])
            d["branch_next"] = n + 1
            bid = f"b{n}"
            bs[bid] = dict(id=bid, **rec)
            L.event(d, f"Live: {_title(bs[bid])} added - {trigger_text(tr)}")
            return bs[bid]
        b = _change(project, put)
    _audit(project, "added", b, trigger=b["trigger"], settings=b["settings"], inputs=b["inputs"])
    return b


def _audit(project, change: str, b: dict, **details):
    """A change to a Live node in the project's audit trail (who changed which node, and to what)."""
    from . import audit
    audit.record(project, "live.node_changed", None, node=b.get("id"), type=b.get("type"), change=change, **details)


def _title(b: dict) -> str:
    from .uimeta import display_name
    return f"{display_name(b['type'])}{' ' + b['label'] if b.get('label') else ''} ({b['id']})"


def set_trigger(project, bid: str, trigger: dict) -> dict:
    from . import livesession as L

    def go(d, bs):
        b = _get(bs, bid)
        new = coerce_trigger(trigger, b.get("trigger") or default_trigger(b["type"]), usual=default_trigger(b["type"]))
        why = pose_refusal(b["type"], b.get("inputs")) if new.get("during_collection") and \
            not (b.get("trigger") or {}).get("during_collection") else None
        if why:
            raise ValueError(why)
        off = bool((b.get("trigger") or {}).get("during_collection")) and not new.get("during_collection")
        b["trigger"] = new
        b.pop("why", None)
        L.event(d, f"Live: {_title(b)} runs {trigger_text(b['trigger'])}")
        if off:                                  # (under the same lock as the tick's round record)
            _take_back(project, d, b)
        return b
    b = _change(project, go)
    _audit(project, "trigger", b, trigger=b["trigger"])
    return b


def _take_back(project, d: dict, b: dict):
    """"Run during collection" switched off (inside live.json's lock, b: the node's record): the node's round on a
    refinement round that is queued and has not started is cancelled (one that runs goes on) and marked replaced - the
    node's numbers are then those of the round before it (_baseline) and it waits for the finished refinement, as a
    node without the switch."""
    from . import livesession as L
    from .scheduler import cancel
    last = _last(project, b)
    if last is None or last.status not in ("queued", "waiting") or not last.params.get("live_pose"):
        return
    try:
        cancel(project, last.id)                 # (refused once it has started: it runs)
    except (ValueError, PermissionError, KeyError):
        return
    project.set_params(last, live_replaced=True)
    _numbers_into(b, _baseline(SimpleNamespace(p=project), node_rounds(SimpleNamespace(p=project), b["id"], b,
                                                                         gone=True)))
    L.event(d, f"Live: {_title(b)}: {last.name} had not started - cancelled, it runs on the finished refinement")


def set_settings(project, bid: str, settings: dict) -> dict:
    """The settings of the node's next rounds (jobspec.coerce over the ones it has: one field may change)."""
    from . import livesession as L
    from .jobspec import coerce

    def go(d, bs):
        b = _get(bs, bid)
        fixed = [k for k in b.get("locked") or [] if k in (settings or {}) and
                 (settings or {})[k] != (b.get("settings") or {}).get(k)]
        if fixed:                                # (a facility's template: these stay as it set them)
            raise ValueError(f"{', '.join(k.replace('_', ' ') for k in fixed)}: locked by the template "
                             f"{b.get('from_template') or ''}".rstrip())
        spec = L._spec(b["type"])
        old = dict(b.get("settings") or {})
        b["settings"] = coerce(spec.settings, dict(old, **(settings or {})))
        # a setting pointed at another job (a mask, templates): the next round's input, as an edit of a job takes it
        # (scheduler.moved_between); its make checks it then - a job number that is not there is refused now
        from types import SimpleNamespace
        from .scheduler import moved_between, moved_refusal
        given = {k: b["settings"][k] for k in (settings or {}) if k in b["settings"]}
        if why := moved_refusal(project, moved_between(project, b["type"], SimpleNamespace(**old), given)):
            raise ValueError(why)
        if "sym" in (settings or {}):            # (the user's own now: no longer read from the inputs)
            b.pop("sym_from", None)
            b.pop("sym_auto", None)
        L.event(d, f"Live: {_title(b)}: its next round takes the changed settings")
        return b
    b = _change(project, go)
    _audit(project, "settings", b, settings=b["settings"])
    return b


def set_state(project, bid: str, state: str, now: bool = False) -> dict:
    """▶ running (now: one round at the next tick whatever the trigger says - also after a failed round), ❚❚ paused
    (no new round; one under way goes on), ■ stopped (its round under way is stopped too)."""
    from . import livesession as L
    if state not in ("running", "paused", "stopped"):
        raise ValueError("state: running, paused or stopped")

    went_on = []

    def go(d, bs):
        b = _get(bs, bid)
        if state == "running" and d.get("kind", "spa") != "spa":
            raise ValueError("the session is one of subtomogram averaging: switch it back to single particles to "
                             "start its nodes")
        was_review = bool(b.pop("review_paused", None))     # (paused for review, livereview._node_gate: any choice
        keys = list(b.pop("review_keys", None) or [])       # of the user's ends that pause; ▶ goes on with the round)
        recs = b.pop("review_recs", None) or {}             # (what the pause asked about: its reasons, its run)
        b["state"] = state
        b["since"] = time.time()                 # (a round stopped after this was stopped on its own page: _one)
        b.pop("paused_why", None)
        if state == "running" and was_review and keys:
            from .livereview import of as _review_of
            rv = _review_of(d)
            for k in keys:                       # (with the reasons the pause asked about: one come since asks again)
                rv["continued"][k] = recs.get(k) or {}
                went_on.append((k, rv["continued"][k]))
            d["review"] = rv
            L.event(d, f"Review: {_title(b)} goes on with its flagged round as it is (▶)")
        if state == "running":
            last = _last(project, b)             # (an end round stopped by ■ is due again: _baseline)
            if last is not None:                 # ▶ is stamped after its last round's end, also when the wall clock
                ended = L.jobs._ended_at(project, last)        # has stepped back since that stop (the stop read as
                b["since"] = max(b["since"], min(ended + 1e-3, b["since"] + L.movies.PLAY_SKEW_S))   # later than the
                #                                              ▶ and paused the node again) - by at most PLAY_SKEW_S
            ran = last is not None and last.status == "cancelled" and not _replaced(last) and \
                bool((last.params or {}).get("run_started"))     # (a round stopped once it ran - on its page, by ■:
            #   it stands for the trigger's counts (_baseline), so without this ▶ made none until the next step of
            #   particles, and an end round stopped so never came)
            if now or ran or (last is not None and last.status == "failed") or \
                    ((b.get("trigger") or {}).get("mode") == "by_hand" and not went_on):   # (▶ on a by-hand node: a
                b["run_now"] = True                                                        # round; not a continue)
        else:
            b["run_now"] = False
        for f in ("why", "eta_at", "stall", "error"):
            b.pop(f, None)
        L.event(d, f"Live: {_title(b)} {dict(running='started', paused='paused', stopped='stopped')[state]}"
                   + (" - a round at the next tick" if b.get("run_now") else ""))
        return b
    if state == "running":                       # (its round on the finished refinement stopped by ■ / Stop all:
        try:                                     # due again - _final_due counts a cancelled one as the user's choice
            last = _last(project, _get(branches(project), bid))   # only while the node went on running)
            if last is not None and last.status == "cancelled" and last.params.get("live_final"):
                project.set_params(last, live_final_stopped=last.params["live_final"], _remove=("live_final",))
            if last is not None and last.status == "failed" and not _answered(last):
                # the user's ▶ on a failed round: the failures in a row are counted from here (_failure) - marked with
                # the attempt it answers (its run's start), so the same job run again on its page and failing counts
                project.set_params(last, live_retry=float(last.params.get("run_started") or 0))
        except KeyError:
            pass
    b = _change(project, go)
    _audit(project, "state", b, state=state, round_now=bool(b.get("run_now")))
    if went_on:                                  # (the continue recorded: a finished round marked as checked; a round
        _went_on(project, b, went_on)            # still running is marked so when it has finished, livereview)
    if state == "stopped":
        _halt(project, _last(project, b))
    return b


def _went_on(project, b: dict, keys: list):
    """▶ on a node paused for review (livereview._node_gate): the rounds it was paused for used as they are - a
    finished one marked as checked (review.accept) when it has no reason or run the pause did not ask about, a
    running one recorded now (and marked when it has finished); the continue in the audit trail. keys: [(result key,
    its continue record)]."""
    from . import audit
    from .review import accept, current_reasons, reasons, result_key, went_on_with
    for k, rec in keys:
        try:
            j = project.job(int(str(k).split(":")[0]))
        except (KeyError, ValueError, LookupError, TypeError):
            continue
        if j.status == "finished":
            if result_key(j, project.summary_of(j)) != k or not went_on_with(j, current_reasons(project, j), rec, k):
                continue                         # (more than was asked: asked again at the next look)
            try:
                accept(project, j, f"continued in the Live session ({_title(b)}, ▶)")
            except ValueError:                   # (not flagged any more)
                pass
        else:
            rs = reasons(j.type, project.summary_of(j))
            audit.record(project, "review.accepted", j, codes=sorted(str(r.get("code")) for r in rs),
                         reasons=[r.get("text") for r in rs], note=f"continued in the Live session ({_title(b)}, ▶)")
    audit.record(project, "live.session_changed", None, review="continue", node=b.get("id"),
                 held=[k for k, _ in keys], by="▶")


def _halt(project, j):
    """A round cancelled (queued) or stopped (running): its status read again when the queue started it meanwhile."""
    from .scheduler import cancel, stop
    if j is None:
        return
    for _ in range(3):
        try:
            j = project.job(j.id)
        except (KeyError, ValueError, LookupError):
            return
        try:
            if j.status in ("queued", "waiting"):
                cancel(project, j)
            elif j.status == "running":
                stop(project, j)
            return
        except (ValueError, PermissionError, KeyError):
            continue                             # (started / ended between the read and the call)


def set_all(project, state: str) -> list:
    """Every Live node to this state (the session's Start all / Pause all / Stop all)."""
    if state not in ("running", "paused", "stopped"):
        raise ValueError("state: running, paused or stopped")
    from . import livesta
    out = []
    if state == "running" and livesta.kind(project) != "spa":
        return out                               # (the session's kind has no nodes: the single-particle ones wait)
    for bid, b in branches(project).items():
        if b.get("state") != state or b.get("review_paused"):     # (paused for review: Pause all makes it the
            out.append(set_state(project, bid, state)["id"])       # user's pause - the review does not start it)
    return out


def save(project, bid: str, trigger: dict | None = None, settings: dict | None = None) -> dict:
    """The panel's Save: settings first, then the trigger (a round the new trigger makes due takes the new settings)."""
    b = None
    if settings:
        b = set_settings(project, bid, settings)
    if trigger:
        b = set_trigger(project, bid, trigger)
    return b or _get(branches(project), bid)


def drop(project, bid: str) -> dict:
    """The node taken out of the session: no more rounds (one under way is stopped); its rounds stay as jobs."""
    from . import livesession as L

    def go(d, bs):
        b = bs.pop(bid, None)
        if b is None:
            raise KeyError(f"there is no Live node {bid}: it was removed meanwhile")
        L.event(d, f"Live: {_title(b)} removed (its {len(b.get('jobs') or [])} jobs stay)")
        return b
    b = _change(project, go)
    _audit(project, "removed", b, rounds=list(b.get("jobs") or []))
    _halt(project, _last(project, b))
    return b


def to_draft(project, bid: str) -> dict:
    """The node back to a draft (its inputs the jobs they point to now: a stage's job, a node's newest round) to rewire
    it or run it once; the node is taken out of the session (a round under way goes on)."""
    from . import jobgraph
    from . import livesession as L
    d = L.load(project)
    b = _get(_all(d), bid)
    ins = {}
    for name, v in (b.get("inputs") or {}).items():
        vals = [x for x in (_now_value(project, d, r) for r in _refs_of(v)) if x is not None]
        if vals:
            ins[name] = vals if isinstance(v, list) else vals[0]
    st = {k: v for k, v in (b.get("settings") or {}).items() if not (k == "sym" and b.get("sym_auto"))}
    dr = jobgraph.add_draft(project, b["type"], ins, st, b.get("label") or "",      # (a symmetry read from the
                            lane=b.get("lane") or None)                             # inputs: the draft follows them)

    def go(d2, bs):
        if bs.pop(bid, None) is None:
            raise KeyError(f"there is no Live node {bid}: it was removed meanwhile")
        L.event(d2, f"Live: {_title(b)} is draft {dr['id']} again")
    try:
        _change(project, go)
    except BaseException:
        jobgraph.drop_draft(project, dr["id"])
        raise
    _audit(project, "made a draft", b, draft=dr["id"], rounds=list(b.get("jobs") or []))
    return dr


def _now_value(project, d: dict, ref: dict):
    if "value" in ref:
        return ref["value"]
    if "job" in ref:
        return ref["job"]
    if "stage" in ref:                           # (its job, or the one before when that is unusable)
        st = d["stages"].get(ref["stage"]) or {}
        for jid in (st.get("job"), st.get("prev")):
            try:
                if jid is not None and project.job(int(jid)).status not in ("failed", "cancelled", "deleted"):
                    return str(jid)
            except (KeyError, ValueError, LookupError):
                pass
        return None
    b = _all(d).get(ref["branch"])
    if not b:
        return None
    fin = []
    for i in b.get("jobs") or []:
        try:
            if project.job(int(i)).status == "finished":
                fin.append(int(i))
        except (KeyError, ValueError, LookupError):
            pass
    return str(fin[-1]) if fin else None         # (none finished: the input left for the user to wire)


def _last(project, b: dict):
    ids = b.get("jobs") or []
    if not ids:
        return None
    try:
        return project.job(int(ids[-1]))
    except (KeyError, ValueError, LookupError, TypeError):      # (a node record that cannot be read: no round)
        return None


# ------------------------------------------------------------------ the tick's branch pass
class _Wait(Exception):
    """An input not ready: the node's line says why (failed: the input's job failed)."""

    def __init__(self, why: str, failed: bool = False):
        super().__init__(why)
        self.why, self.failed = why, failed


def _summary_now(project, j) -> dict:
    """A job's summary; a finished continuous refinement's as the file says now (inside the tick's batch the summary
    read while it ran is kept: its best round and particle count would be the round before the last)."""
    import os
    if j.status == "finished" and j.params.get("live"):
        return project._summary_file(os.path.join(j.path, "summary.json"))
    return project.summary_of(j)


def _count(project, j) -> tuple[int, bool]:
    s = _summary_now(project, j)
    for k in ("particles", "micrographs"):
        if s.get(k):
            return int(s[k]), True
    return 0, False


def _status(project, jid) -> str:
    try:
        return project.job(int(jid)).status
    except (KeyError, ValueError, LookupError):
        return "deleted"


def _ver(j, project=None) -> str:
    """Which result of a job a round took: its finish - a continuous refinement's best round (the same map while it
    runs and once it has finished: not taken twice)."""
    if project is not None and j.params.get("live"):
        sm = _summary_now(project, j)            # (finished: its final map is its best round - as the file says now)
        b = int((sm.get("live") or {}).get("best_round") or 0)
        if b:
            return f"{j.id}:r{b}"
    return f"{j.id}:{j.params.get('run_finished') or ''}"


def _stage_look(t, k: str) -> dict:
    """One look at a stage for every input of a node that follows it: {cur (its job), live (a continuous refinement
    under way, between its rounds, yielded or stopped), round (its best round so far: _live_round, or None), fin (the
    stage's finished job - its own, else the one before - as a source, or None)}. Each input reading the stage for
    itself could see two rounds: the poses of round N and, a moment later, the map of round N + 1 or of the
    refinement that has finished meanwhile."""
    from . import livesession as L
    p = t.p
    cur = t.job(k)
    live = cur is not None and L._is_live(cur) and cur.status in ("running", "queued", "cancelled", "stopped")
    cands = [cur]
    if t.st[k].get("prev"):
        try:
            cands.append(p.job(int(t.st[k]["prev"])))
        except (KeyError, ValueError, LookupError):
            pass
    fin = next((j for j in cands if j is not None and j.status == "finished"), None)
    src = None
    if fin is not None:
        n, c = _count(p, fin)
        src = dict(value=str(fin.id), job=fin, n=n, counted=c, ver=_ver(fin, p), fin_live=bool(fin.params.get("live")))
    return dict(cur=cur, live=live, round=_live_round(t, cur) if live else None, fin=src)


def _source(t, ref: dict, kind: str | None = None, during: bool = False, seen: dict | None = None,
            posed=()) -> dict:
    """What an input reference gives a round now: {value (the job id / ref given), job, n, counted, ver, snap (an
    Extract stage's job: a snapshot is made), map_round (a map input on a continuous refinement: its best round as a
    map job), pose_round (during: a particles / poses input on a continuous refinement - its best round's particle
    table with its poses as a job of its own), res}. kind: the input's kind (jobspec Input.kind). seen: the node's
    looks at its stages so far (_stage_look: one per stage for all its inputs); posed: the stages the node takes
    particles or poses from - without `during` such a node takes the stage's finished job on every input (its map
    too: not the running refinement's round beside an older job's poses). _Wait when it has nothing finished yet."""
    from . import livesession as L
    p = t.p
    if "value" in ref:
        return dict(value=ref["value"], n=0, counted=False, ver="")
    if "job" in ref:
        j = p.job(int(str(ref["job"]).split(":")[0]))
        if j.status != "finished":
            raise _Wait(f"waiting for {j.name} ({j.status})", j.status in ("failed", "cancelled", "deleted"))
        _review_wait(t, j)
        n, c = _count(p, j)
        return dict(value=str(ref["job"]), job=j, n=n, counted=c, ver=_ver(j, p))
    if "stage" in ref:
        k = ref["stage"]
        if k == "extract":
            ex = t.job("extract")
            if ex is None:
                raise _Wait("waiting for the Extract stage's job")
            n = L._so_far(p, ex)[1]              # (the particles so far: "after" follows the growing extraction)
            return dict(value=None, job=ex, n=n, counted=True, ver=f"{ex.id}:n{n}", snap=True)
        if (t.st.get(k) or {}).get("review_paused") and _review_gate(t)[0] and _review_gate(t)[2]:
            raise _Wait(f"waiting: {L.NAMES[k]} is paused for review - answer on the Live page")
        seen = {} if seen is None else seen
        look = seen[k] if k in seen else seen.setdefault(k, _stage_look(t, k))
        cur = look["cur"]
        as_pose = during and kind in POSE_KINDS
        if (kind == "map" or as_pose) and look["live"] and (during or k not in posed):
            if look["round"] is not None:        # (a continuous refinement, also between its rounds or yielded: its
                r = dict(look["round"])          # best round so far, as a map job - or, for a node that runs during
                if as_pose:                      # the collection, its particles and poses as a job)
                    r["pose_round"] = r.pop("map_round")
                _review_wait(t, r["job"])
                return r
            if as_pose and cur.status in ("running", "queued"):
                raise _Wait(f"waiting for the first round of {cur.name}")
        if look["fin"] is None:
            raise _Wait(f"waiting for a finished {L.NAMES[k]} job" + (f" ({cur.name} {cur.status})" if cur else ""))
        _review_wait(t, look["fin"]["job"])
        return dict(look["fin"])
    bs = _all(t.d)
    b = bs.get(ref.get("branch"))
    if not isinstance(b, dict):
        raise _Wait(f"its input node {ref.get('branch')} was removed: Edit as draft to wire it again", True)
    js = [p.job(int(i)) for i in b.get("jobs") or []]
    fin = [j for j in js if j.status == "finished"]
    if not fin:
        last = js[-1] if js else None
        raise _Wait(f"waiting for {_title(b)}" + (f": {last.name} {last.status}" if last is not None and
                                                    last.status in ("failed", "cancelled") else ""),
                    last is not None and last.status == "failed")
    if b.get("review_paused") and _review_gate(t)[0]:
        raise _Wait(f"waiting: {_title(b)} is paused for review")      # (until ▶ on it, or its round checked)
    _review_wait(t, fin[-1])
    n, c = _count(p, fin[-1])
    return dict(value=str(fin[-1].id), job=fin[-1], n=n, counted=c, ver=_ver(fin[-1], p))


def _review_gate(t, d: dict | None = None) -> tuple:
    """(the project's review gate, the results the session went on with: live.json review.continued, the review's
    hold or None), read once a tick - after its review step, which may have paused or answered something. d: read
    now from this live.json (and the gate from project.json), not the tick's."""
    g = None if d is not None else getattr(t, "_review_gate", None)
    if g is None:
        from . import livesession as L
        from .livereview import of
        from .review import project_gate
        on = project_gate(t.p)
        rv = of(L.load(t.p) if d is None else d) if on else {}
        g = (on, dict(rv.get("continued") or {}), rv.get("hold"))
        if d is None:
            try:
                t._review_gate = g
            except AttributeError:               # (a view without attributes of its own: read at each look)
                pass
    return g


def _review_wait(t, j, gate: tuple | None = None, fresh: bool = False, summary: dict | None = None):
    """_Wait while the project's review gate holds back what is made from j's result (review.held_back: the rule a
    queued job's inputs follow - a flagged result not marked as checked, a continuous refinement's flagged best
    round), unless the session went on with it. fresh: the job and its summary read from their files now (the
    round's last look before it is made: another process may have written a warning since the tick read them);
    summary: the summary as that look read it (one read for the round number and the reasons)."""
    on, went_on, hold = gate or _review_gate(t)
    if not on or j is None:
        return
    import os
    from .review import held_back, result_key
    if fresh:
        try:
            j = t.p.job(j.id)
        except (KeyError, ValueError, LookupError):
            return
        if summary is None:
            summary = t.p._summary_file(os.path.join(j.path, "summary.json"))
        rs = held_back(t.p, j, summary=summary, continued=went_on)
    else:
        rs = held_back(t.p, j, continued=went_on)
    if rs:
        if j.status == "finished":
            here = "mark it as checked on its page"
        elif (hold or {}).get("key") == result_key(j, t.p.summary_of(j)):
            here = "answer its review on the Live page"      # (the 3D branch's pause on it: Continue anyway there)
        else:
            here = "mark it as checked on its page once it has finished"
        raise _Wait(f"waiting for review of {j.name} ({rs[0]['text'].rstrip('.')}): {here}")


def _review_recheck(t, b: dict, now_: dict, d: dict):
    """The round's last look under live.json's lock, just before it is made (after its snapshots): the gate (switched
    under the same lock, review.set_gate) and the answers as they are now (d: live.json as read under the lock), each
    source's job and summary from their files - a warning written since the tick's look is not passed over - and the
    node's own round in use (finished flagged during the tick: the next review step pauses the node). _Wait as
    _source's."""
    from . import livesession as L
    import os
    g = _review_gate(t, d)
    if not g[0]:
        return
    for i in reversed(list(b.get("jobs") or ())):        # (its own newest finished round: _node_flags' rule)
        try:
            own = t.p.job(int(i))
        except (KeyError, ValueError, LookupError, TypeError):
            continue
        if own.status == "finished":
            try:
                _review_wait(t, own, g, fresh=True)
            except _Wait:
                raise _Wait(f"{own.name} needs review: the node is paused at the next look") from None
            break
    bs = _all(d)
    for name, v in (b.get("inputs") or {}).items():
        for r, s_ in zip(_refs_of(v), now_["srcs"].get(name) or ()):
            if not isinstance(r, dict) or s_.get("snap"):
                continue
            if "stage" in r and (d["stages"].get(r["stage"]) or {}).get("review_paused") and g[2]:
                raise _Wait(f"waiting: {L.NAMES.get(r['stage'], r['stage'])} is paused for review - answer on the "
                            "Live page")
            if "branch" in r and isinstance(bs.get(r["branch"]), dict) and bs[r["branch"]].get("review_paused"):
                raise _Wait(f"waiting: {_title(bs[r['branch']])} is paused for review")
            rnd = s_.get("map_round") or s_.get("pose_round")
            now_s = None
            if rnd and s_.get("job") is not None:          # (a continuous refinement's round: the one looked at is the
                now_s = t.p._summary_file(os.path.join(s_["job"].path, "summary.json")) or {}   # one taken - its
                if int((now_s.get("live") or {}).get("best_round") or 0) != int(rnd):          # reasons from this
                    raise _Wait(f"waiting: {s_['job'].name} has a newer round - taken at the next look")   # same read)
            _review_wait(t, s_.get("job"), g, fresh=True, summary=now_s)


def _live_round(t, rf) -> dict | None:
    """A running continuous refinement's best round so far as an input (None: no round yet): taken as a map job of its
    own when a round is made (_map_round) - the refinement keeps going and rewrites its results each round."""
    s = t.p.summary_of(rf)
    b = int((s.get("live") or {}).get("best_round") or 0)
    res = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    if not b or not res:
        return None
    return dict(value=None, job=rf, n=int(s.get("particles") or 0), counted=bool(s.get("particles")),
                ver=f"{rf.id}:r{b}", res=float(res), map_round=b)


MAP_FILES = ("map_nomask.mrc", "map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc")


def _kept_file(job, base: str, name: str) -> str | None:
    """A result file of job in a copy of its folder (base: data/NNN/live/best): Job.find's layout, else flat."""
    import os
    from .project import _subdir
    for p in (os.path.join(base, _subdir(name) or "", job.prefix + name), os.path.join(base, name)):
        if os.path.isfile(p):
            return p
    return None


def _round_mark(base: str) -> int | None:
    import os
    from .jobs_refine3d import ROUND_MARK
    try:
        with open(os.path.join(base, ROUND_MARK)) as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


_HALVES: dict = {}               # (project root, refinement, round) -> (its two half-map files' size and time, digests)


def _half_files(rf, b: int):
    """(the kept round's two half-map files, their identity: device, inode, size, time) while data/NNN/live/best holds
    round b, else None - a file replaced by one of the same size and time is another inode."""
    import os
    src = os.path.join(rf.data_path, "live", "best")
    if _round_mark(src) != b:
        return None
    paths = [_kept_file(rf, src, n) for n in ("half1_unfil.mrc", "half2_unfil.mrc")]
    if None in paths:
        return None
    try:
        return paths, [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in (os.stat(x) for x in paths)]
    except OSError:
        return None


def _read_halves(t, rf, b: int):
    """The digests of round b's two half maps (jobs_refine3d.map_digest: what a map round is checked against when a
    refinement starts from it), read BEFORE live.json's lock is taken - two 512^3 half maps are a gigabyte to read,
    and the Live page's controls wait for that lock - and once per round: kept by the files' size and time, so a node
    that waits for another input does not read them again at every tick. _map_round takes them under the lock when
    the files are still those."""
    import os
    from .jobs_refine3d import map_digest
    key = (os.path.abspath(t.p.root), int(rf.id), int(b))
    if _status(t.p, (t.d.get("map_rounds") or {}).get(f"{rf.id}:{b}") or 0) in ("queued", "waiting", "running", "finished"):
        return                                   # (the round has its map job)
    was = _half_files(rf, b)
    if was is None or (key in _HALVES and _HALVES[key][0] == was[1]):
        return
    try:
        dig = [map_digest(x) for x in was[0]]
    except (OSError, ValueError):                # (replaced while read: looked at again)
        return
    now = _half_files(rf, b)
    if now is not None and now[1] == was[1]:
        while len(_HALVES) >= 16:
            _HALVES.pop(next(iter(_HALVES)))
        _HALVES[key] = (was[1], dig)


def _not_round(rf, b: int, mark) -> str:
    if mark is None:
        return f"{rf.name}'s kept round has no round number now (it is being replaced): looked at again"
    return f"{rf.name}'s round {b} is no longer its best: the newer one is taken next"


def _map_round(t, rf, b: int, snaps: dict, d: dict) -> int:
    """Round b of a continuous refinement as an ImportMap of its own: the best round's map, half maps and mask copied
    out of the refinement's data/NNN/live/best (written whole, with its round number: jobs_refine3d._keep_round) into
    data/NNN/live/map_rNN, and copied into the ImportMap when it runs (the staging copy goes once it has finished:
    tick). Once for every node that takes it: recorded in live.json map_rounds at once (d: live.json under its lock,
    in _one), found again by its param live_map_round after a crash."""
    import os
    import shutil
    from . import livesession as L
    from .symalign import applied_sym
    key = f"{rf.id}:{b}"
    if key in snaps:
        return snaps[key]
    have = [x for x in [(d.get("map_rounds") or {}).get(key)] if x]
    have += [int(r.id) for r in t.p.jobs("ImportMap").itertuples() if '"live_map_round"' in (r.params or "")
             and json.loads(r.params or "{}").get("live_map_round") == key]
    old = next((int(x) for x in have if _status(t.p, x) not in ("failed", "cancelled", "deleted")), None)
    if old is not None:
        if _status(t.p, old) != "finished":      # (finished: it holds its own copy, nothing staged to drop later -
            d.setdefault("map_rounds", {})[key] = old     # found again by its mark, not kept in live.json: _drop_staging)
        snaps[key] = old
        return old
    src = os.path.join(rf.data_path, "live", "best")
    dst = os.path.join(rf.data_path, "live", f"map_r{b:02d}")
    mark = _round_mark(src)
    if mark != b:                                # (also no number: the folder is being replaced, or was kept before
        raise _Wait(_not_round(rf, b, mark))     # rounds were numbered - looked at again at the next tick)
    files = {n: _kept_file(rf, src, n) for n in MAP_FILES}
    if not (files["map_nomask.mrc"] or files["map.mrc"]) or not (files["half1_unfil.mrc"] and files["half2_unfil.mrc"]):
        raise _Wait(f"waiting for {rf.name}'s round {b} map files")
    seen, read = _half_files(rf, b), _HALVES.get((os.path.abspath(t.p.root), int(rf.id), int(b)))
    if seen is None or read is None or read[0] != seen[1]:     # (_read_halves, before the lock: not read yet, or the
        raise _Wait(f"{rf.name}'s round {b}: its half maps are read first")     # files are others since)
    os.makedirs(dst, exist_ok=True)
    try:
        for n, path in files.items():
            if path:
                shutil.copy2(path, os.path.join(dst, "." + n))
                pathmap.replace(os.path.join(dst, "." + n), os.path.join(dst, n))
    except OSError as e:                         # (the round replaced while copied: its folder renamed away)
        raise _Wait(f"{rf.name}'s best round changed while it was copied ({e.__class__.__name__}): again") from None
    s = t.p.summary_of(rf)
    if _round_mark(src) != mark or int((s.get("live") or {}).get("best_round") or 0) != b:
        raise _Wait(f"{rf.name} has a newer best round: it is taken next")     # (copied while the round was replaced)
    res = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    put = (lambda n: os.path.join(dst, n) if files[n] else "")
    if _half_files(rf, b) != seen:               # (the half maps as they were read: jobs.round_pair checks the map
        raise _Wait(f"{rf.name} has a newer best round: it is taken next")     # job's against these digests)
    halves = list(read[1])
    j = L._make(t.p, "ImportMap", None,
                dict(path=put("map_nomask.mrc") or put("map.mrc"), half1=put("half1_unfil.mrc"),
                     half2=put("half2_unfil.mrc"), mask=put("mask.mrc"), sym=applied_sym(t.p, rf),
                     resolution_a=float(res or 0), link=False),
                None, params=dict(live_map_round=key, live_halves=halves,
                                  # (the round's band: a refinement from these half maps carries it, refinecore.job_band)
                                  **({"live_fsc_shared_band": s["fsc_shared_band"]}
                                     if isinstance(s.get("fsc_shared_band"), dict) else {})))
    d.setdefault("map_rounds", {})[key] = j.id
    L.save(t.p, d)                               # (at once: a round refused after it still finds this map job)
    snaps[key] = j.id
    t.note(f"Refine: round {b} of {rf.name} taken as {j.name} for the nodes that follow it")
    return j.id


def _drop_staging(t):
    """The staging copies of map rounds whose ImportMap has finished (it holds its own copy) or failed: removed, and
    the round's entry in live.json map_rounds with it (kept, every round ever taken was looked up at every tick for the
    rest of the session; a node that takes the round later finds its ImportMap by the job's own mark: _map_round)."""
    import os
    import shutil
    done = []
    for key, jid in list((t.d.get("map_rounds") or {}).items()):
        try:
            rf, b = key.split(":")
            st = _status(t.p, jid)               # (read now, not the tick's: an ImportMap restarted in place since
            #                                      needs its staged maps)
            if st not in ("finished", "failed", "cancelled", "deleted"):
                continue
            dst = os.path.join(t.p.job(int(rf)).data_path, "live", f"map_r{int(b):02d}")
        except (KeyError, ValueError, LookupError):
            done.append((key, jid))              # (its refinement is gone: nothing staged to look for)
            continue
        if os.path.isdir(dst):
            shutil.rmtree(dst, ignore_errors=True)
        if not os.path.isdir(dst):
            done.append((key, jid))
    if done:
        def forget(d, bs):                       # (only an entry still naming that job: one made again since stays)
            m = d.get("map_rounds") or {}
            for key, jid in done:
                if m.get(key) == jid:
                    m.pop(key)
            return True
        _change(t.p, forget)
        for key, jid in done:
            if (t.d.get("map_rounds") or {}).get(key) == jid:
                t.d["map_rounds"].pop(key)


def _pose_round(t, rf, b: int, snaps: dict, d: dict) -> int:
    """Round b of a continuous refinement's particles and poses as a job of their own, for a node that runs during the
    collection: an ImportParticles job holding the round's particle table (uid, poses, half sets - the table only, no
    images: its `particles` is the round's particle job, as an import's is the Extract job it made), copied whole out
    of data/NNN/live/best. The refinement rewrites its own table each round; this one never changes, so the node's
    input is the round it took. Made finished, once for every node that takes the round: recorded in live.json
    pose_rounds (d: live.json under its lock, in _one), found again by its param live_pose_round after a crash."""
    import os
    import shutil
    from dataclasses import asdict
    from . import livesession as L
    from .importparticles import ImportParticlesSettings, images_stamp, pose_round_refusal, table_digest
    from .jobs_refine3d import _kept_record
    import numpy as np
    from .tables import ShardedTable
    from .symalign import applied_sym
    key = f"{rf.id}:{b}"
    if ("pose", key) in snaps:
        return snaps[("pose", key)]
    have = [x for x in [(d.get("pose_rounds") or {}).get(key)] if x]
    for r in t.p.jobs("ImportParticles").itertuples():
        if '"live_pose_round"' in (r.params or ""):
            try:
                if json.loads(r.params or "{}").get("live_pose_round") == key:
                    have.append(int(r.id))
            except (TypeError, ValueError, AttributeError):
                continue
    old = next((int(x) for x in have if _status(t.p, x) == "finished"), None)
    if old is not None:
        try:
            refused = pose_round_refusal(t.p, t.p.job(old))
        except ValueError as e:                  # (cannot be checked now: looked at again)
            raise _Wait(str(e)) from None
        if refused:
            raise _Wait(f"the particle images of {rf.name}'s round {b} were made again: waiting for its next round")
        d.setdefault("pose_rounds", {})[key] = old
        snaps[("pose", key)] = old
        return old
    src = os.path.join(rf.data_path, "live", "best")
    dst = os.path.join(rf.data_path, "live", f"pose_r{b:02d}")
    mark = _round_mark(src)
    if mark != b:
        raise _Wait(_not_round(rf, b, mark))
    if not os.path.isdir(os.path.join(src, "particles")):
        raise _Wait(f"waiting for {rf.name}'s round {b} particle table")
    j = None
    try:
        shutil.rmtree(dst, ignore_errors=True)
        try:
            shutil.copytree(os.path.join(src, "particles"), os.path.join(dst, "particles"))
            kept = _kept_record(src)
        except OSError as e:                     # (the round replaced while copied: its folder renamed away)
            raise _Wait(f"{rf.name}'s best round changed while it was copied ({e.__class__.__name__}): again") from None
        s = t.p.summary_of(rf)
        if _round_mark(src) != mark or int((s.get("live") or {}).get("best_round") or 0) != b:
            raise _Wait(f"{rf.name} has a newer best round: it is taken next")
        cols = ShardedTable(os.path.join(dst, "particles")).read()
        if "rot" not in cols or not len(cols["uid"]):
            raise _Wait(f"{rf.name}'s round {b} has no poses yet")
        rec = (kept or {}).get("rec") or {}
        pid = rec.get("source") if int(rec.get("round") or 0) == b else None
        try:                                     # the images these poses are on: the round's particle job
            pj = t.p.job(int(pid or rf.params.get("particles")))
        except (KeyError, ValueError, LookupError, TypeError):
            raise _Wait(f"{rf.name}'s round {b}: its particle job is not known yet") from None
        if pj.status != "finished":
            raise _Wait(f"waiting for {pj.name} ({pj.status})")
        res = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
        sym = applied_sym(t.p, rf)
        # the images the round's poses were found on, as they are now (checked again by every job that runs on the
        # round: importparticles.pose_round_refusal) - and not made again since the round began
        pin = images_stamp(t.p, pj, np.unique(cols["movie"]), cols["uid"])
        if pin["missing"]:                       # (forgotten since the round: micrographs to be made again)
            raise _Wait(f"particle images of {rf.name}'s round {b} are being made again: waiting for its next round")
        # the round's own start, in its record (jobs_refine3d: the newest stack's time when it began, on the stacks'
        # own clock - importparticles.images_time): a stack written up to then was there for it; one written after it
        # may not have been
        began = rec.get("began") if int(rec.get("round") or 0) == b else None
        if not isinstance(began, (int, float)) or isinstance(began, bool):
            raise _Wait(f"{rf.name}'s round {b}: its record is not written yet")
        if pin["newest"] > float(began):
            raise _Wait(f"particle images of {rf.name}'s round {b} were made again while it ran: waiting for its "
                        f"next round")
        pin = {k: pin[k] for k in ("job", "stamp")}
        j = t.p.new_job("ImportParticles", dict(asdict(ImportParticlesSettings(sym=sym)), particles=pj.id,
                                                 live_pose_round=key, live_images=pin,
                                                 live_table=table_digest(cols)), [pj.id],
                        f"round{b:02d}_of{rf.id:03d}")
        shutil.copytree(os.path.join(dst, "particles"), os.path.join(j.path, "particles"))
        t.p.set_status(j, "finished", dict(particles=int(len(cols["uid"])), poses=True, half_sets="half" in cols,
                                           particles_job=pj.name, sym=sym, resolution_a=float(res or 0),
                                           round=b, round_of=rf.name))
    except BaseException as e:
        if j is not None and not isinstance(e, _Wait):
            try:
                t.p.set_status(t.p.job(j.id), "failed",
                               dict(error=f"the round's particle table was not kept: {e!r}"[:500]))
            except Exception:                    # noqa: BLE001 - the first error is the one to show
                pass
        raise
    finally:
        shutil.rmtree(dst, ignore_errors=True)
    d.setdefault("pose_rounds", {})[key] = j.id
    L.save(t.p, d)                               # (at once: a round refused after it still finds this job)
    snaps[("pose", key)] = j.id
    t.note(f"Refine: the particles and poses of round {b} of {rf.name} kept as {j.name} for the nodes that run "
           f"during the collection")
    return j.id


def _resolution(p, j) -> float | None:
    """The resolution (Å) of a finished job's map: as model jobs read it (jobinputs.map_resolution), else its
    summary's (corrected, solvent-masked first); None for a job without a map."""
    if j is None or j.status != "finished":
        return None
    try:
        from .jobinputs import map_resolution
        r = map_resolution(p, j.id)
        if isinstance(r, (int, float)) and not isinstance(r, bool) and r > 0:
            return float(r)
    except Exception:                            # noqa: BLE001 - a job with no map: no resolution
        pass
    from .livesession import _res
    return _res(p, j)


def _src_name(src: dict) -> str:
    j = src.get("job")
    if j is not None and (src.get("map_round") or src.get("pose_round")):
        return f"round {src.get('map_round') or src['pose_round']} of {j.name}"
    return j.name if j is not None else "its input's newest round"


def _round_settings(project, b: dict, ins: dict) -> dict:
    """A round's settings: the node's, with its symmetry read from this round's inputs while the user has not set one
    (`sym_auto`, jobinputs.with_input_symmetry: the refinement a stage's newest job ran in; none says - a helical
    input, inputs that disagree: the job's default, never the group an earlier round read)."""
    st = dict(b.get("settings") or {})
    if not b.get("sym_auto"):
        return st
    from .jobinputs import with_input_symmetry
    st.pop("sym", None)
    try:
        st, _ = with_input_symmetry(project, b["type"], ins, st)
    except (KeyError, ValueError, TypeError):
        pass
    return st


def _uids_key(uids) -> str:
    import hashlib

    import numpy as np
    return hashlib.sha1(np.sort(np.asarray(uids, np.int64)).tobytes()).hexdigest()


def _snap_read(t, ex, snaps: dict):
    """Before the session's lock: the particles a snapshot of the Extract stage's job would take (of micrographs the
    gate passes) and the count they go with - the particle table and the gate are read here, not while a press on the
    Live page waits for the lock (_snapshot takes them when the count has not changed since)."""
    from . import livesession as L
    if ex.id in snaps or ("read", ex.id) in snaps:
        return
    n = L._so_far(t.p, ex)[1]
    for _ in range(3):                           # (the count and the particles read alike: an extraction growing between
        uids, gated = L._gated(t, ex, L._extracted_uids(t.p, ex))   # them would leave particles taken twice - the next
        n2 = L._so_far(t.p, ex)[1]               # round, on the same Select, looking new)
        if n2 == n:
            break
        n = n2
    snaps[("read", ex.id)] = (n, uids, gated)


def _snapshot(t, ex, snaps: dict, bid: str) -> int:
    """The particles the Extract stage's job has extracted so far (of micrographs the gate passes) as a Select, once
    a tick for all the nodes that take them (the particles as _snap_read found them, when the count is the same)."""
    from . import livesession as L
    if ex.id in snaps:
        return snaps[ex.id]
    n = L._so_far(t.p, ex)[1]
    pre = snaps.pop(("read", ex.id), None)
    if pre is not None and pre[0] != n:          # (grown since it was read: read again here)
        pre = None
    old = _snap_cache.get(t.p.root)              # (the last one, while nothing new came: a round refused after it
    if old and old[:2] == (ex.id, n):            # was made - a lane removed - makes no new Select every tick)
        try:                                     # - and while the micrograph gate passes the same particles: with
            #                                      the count unchanged, limits changed since left the next round on
            #                                      particles of micrographs the gate no longer passes)
            if t.p.job(old[2]).status == "finished" and \
                    _uids_key(pre[1] if pre is not None else L._gated(t, ex, L._extracted_uids(t.p, ex))[0]) == old[3]:
                snaps[ex.id], snaps[("n", ex.id)], snaps[("kept", ex.id)] = old[2], n, old[4]
                return old[2]
        except (KeyError, ValueError, LookupError):
            pass
    if pre is not None:
        uids, gated = pre[1], pre[2]
    else:
        for _ in range(3):                       # (as _snap_read)
            uids, gated = L._gated(t, ex, L._extracted_uids(t.p, ex))
            n2 = L._so_far(t.p, ex)[1]
            if n2 == n:
                break
            n = n2
    snaps[("n", ex.id)] = n
    snaps[("kept", ex.id)] = int(len(uids))     # (what the round holds: the gate's left-out particles not counted)
    if not len(uids):
        raise _Wait("no particles yet" if not gated else "every particle so far is of micrographs the micrograph "
                    "gate leaves out")
    sel = t.p.select(ex, uids, label=f"live_of{ex.id:03d}",
                     note=f"the {len(uids):,} particles of {ex.name} extracted so far (a Live node's round)")
    t.p.set_params(sel, live_snapshot=bid)
    snaps[ex.id] = sel.id
    _snap_cache[t.p.root] = (ex.id, n, sel.id, _uids_key(uids), int(len(uids)))
    return sel.id


_snap_cache: dict = {}                           # project root -> (Extract job, particles extracted, its snapshot
#                                                  Select, its uids' hash, the particles it holds)


def _put(t, bid: str, **kw):
    """These fields of the branch written (only when they change: nothing written at a quiet tick)."""
    b = _all(t.d).get(bid) or {}
    kw = {k: v for k, v in kw.items() if b.get(k) != v and not (v is None and k not in b)}
    if not kw:
        return

    def go(d, bs):
        x = bs.get(bid)
        if not isinstance(x, dict):
            return
        for k, v in kw.items():
            if v is None:
                x.pop(k, None)
            else:
                x[k] = v
    _change(t.p, go)
    b.update(kw)


def tick(t):
    """One look at every branch of the session (after the stages): a round made where its trigger says so."""
    bs = {k: v for k, v in _all(t.d).items() if is_branch(k) and isinstance(v, dict)}
    if not bs:
        return
    snaps, over = {}, {}
    names = dict(zip(t.jobs["id"].astype(int), t.jobs["name"])) if len(t.jobs) else {}
    chain = _chain(t, bs)
    try:
        _drop_staging(t)
    except OSError:
        pass
    for bid in sorted(bs, key=lambda x: int(x[1:])):
        b = bs[bid]
        try:
            if _adopt(t, bid, b, names) and _review_gate(t)[0]:
                continue                         # (a round taken back: the review step looks at it first, next tick)
            _one(t, bid, b, snaps, over, chain)
            _put(t, bid, settled=True if over.pop(("settled", bid), False) else None)
            if b.get("error"):
                _put(t, bid, error=None)
        except Exception as e:                   # noqa: BLE001 - one node's trouble must not stop the others
            from .livesession import _Halted
            if isinstance(e, _Halted):
                continue
            msg = f"{type(e).__name__}: {e}"
            if b.get("error") != msg:
                t.note(f"{_title(b)}: {msg}")
            _put(t, bid, error=msg)
    t.flush()


def _same(x, b: dict) -> bool:
    """The node in live.json as this tick read it: running, the same rounds, trigger, settings, inputs, lane, type."""
    return isinstance(x, dict) and x.get("state") == "running" and \
        [int(i) for i in x.get("jobs") or []] == [int(i) for i in b.get("jobs") or []] and \
        all(x.get(k) == b.get(k) for k in ("trigger", "settings", "inputs", "lane", "type"))


def _replace(t, bid: str, b: dict, last, why: str = "") -> bool:
    """A queued round that has not started, taken back for a newer input round: cancelled and marked replaced (the
    node's numbers are then the round before it's: _baseline - the newer one compares itself with what last ran).
    False: it started meanwhile, or the node was paused or changed since this tick read it (the round stays)."""
    from . import livesession as L
    from .scheduler import cancel
    with L._locked(t.p):                         # (a ❚❚ or a changed trigger meanwhile: nothing cancelled)
        if not _same(_all(L.load(t.p)).get(bid), b):
            return False
        try:
            cancel(t.p, last.id)                 # (refused once it has started: it runs, the node waits for it)
        except ValueError:
            return False
    t.p.set_params(last, live_replaced=True)
    _sync(t, bid, b)
    t.note(f"{_title(b)}: {last.name} had not started - " + (why or "a newer round of its input takes its place"))
    return True


def _gpu_round(job_type: str, settings: dict | None = None) -> bool:
    """A round that takes a GPU (the chain's unit): not a job the CPU runs beside them (scheduler.LIGHT_JOBS)."""
    from .scheduler import LIGHT_JOBS
    return job_type not in LIGHT_JOBS or str((settings or {}).get("gpus") or "").strip().lower() not in ("", "cpu")


def _chain(t, bs: dict) -> dict:
    """The session's round jobs in a chain (live.json rounds, default) or in parallel: {on, busy: what runs now -
    a node's GPU round queued or running, the ab initio job, a refinement made per round (not the continuous one,
    which waits between its rounds on its own)}. One GPU round at a time; the streams (movies to 2D) keep theirs."""
    from . import livesession as L
    out = dict(on=t.d.get("rounds", "chain") == "chain", busy=None)
    if not out["on"]:
        return out
    for k in ("abinitio", "refine"):
        j = t.job(k) if k in t.st else None
        if j is not None and j.status in ("queued", "running") and not L._is_live(j) and not _never_placed(t, j):
            out["busy"] = (None, j.name)         # (one the quota can never place holds nothing either: its card
            return out                           # says why it waits)
    for bid in sorted(bs, key=lambda x: int(x[1:])):
        last = _last(t.p, bs[bid])
        if last is not None and last.status in ("queued", "running") and _gpu_round(last.type, last.params) and \
                _here(last) and not _never_placed(t, last):
            out["busy"] = (bid, last.name)
            return out
    return out


def _never_placed(t, j) -> str | None:
    """Why the session's GPU quota can never place this queued round (livequota.never_placed), or None: such a round
    holds no chain - otherwise it would hold ab initio, the per-round refinement and every other node, saying only
    "queued". Read once a tick per round."""
    if j is None or getattr(j, "status", None) != "queued" or not _here(j):   # (a cluster lane's: no local quota)
        return None
    memo = t.__dict__.setdefault("_never_placed", {})
    if j.id not in memo:
        from .livequota import never_placed
        memo[j.id] = never_placed(t.p, j)
    return memo[j.id]


def _here(j) -> bool:
    """A round on this machine's GPUs, not on a cluster lane: only those take turns in the chain (a lane round waiting
    in its cluster's queue held every local round, as queued_gpu_rounds leaves it out)."""
    from .cluster import lane_of
    return lane_of(j) is None


def chain_holder(t) -> str | None:
    """For the stages' own round jobs (ab initio, a refinement made per round): the node round that holds the chain
    now (its name), or None - rounds in parallel, or none queued / running."""
    if t.d.get("rounds", "chain") != "chain":
        return None
    for bid, b in sorted(((k, v) for k, v in _all(t.d).items() if is_branch(k) and isinstance(v, dict)),
                         key=lambda kv: int(kv[0][1:])):
        last = _last(t.p, b)
        if last is not None and last.status in ("queued", "running") and _gpu_round(last.type, last.params) and \
                _here(last) and not _never_placed(t, last):
            return last.name
    return None


def round_waiters(t) -> list:
    """The nodes' rounds queued for a GPU (livesession's GPU yielding: a continuous job between rounds may give its
    GPU to one of them, as to the ab initio job)."""
    out = []
    for b in _all(t.d).values():
        if isinstance(b, dict) and is_branch(b.get("id")):
            last = _last(t.p, b)
            if last is not None and last.status == "queued":
                out.append(last)
    return out


def _movies_since(t, over: dict, when) -> bool:
    """Movies came in after `when` (a round's time): the collection went on."""
    if "added" not in over:
        with t.p._db() as c:
            over["added"] = float(c.execute("SELECT max(added) FROM movies").fetchone()[0] or 0)
    return over["added"] > float(when or 0)


def _over(t, over: dict) -> bool:
    """The collection is over and the Extract stage's job has done all of it (as batch 2D's last round): an end
    round on a half-extracted collection would leave the rest unused."""
    if "v" not in over:
        from .livesession import _collection_over
        ex = t.job("extract")
        over["v"] = _collection_over(t) and (ex is None or ex.status not in BUSY)
    return over["v"]


END_SETTLE_S = 120.0         # a stage with no job under way and nothing changed for this long makes no more rounds
SNAP_REPLACE_S = 300.0       # a queued round on the growing extraction is made again on newer particles this often
_END_STAGES = ("class2d", "select", "abinitio", "reconstruct", "refine")   # the stages whose last round follows the
#                                                                           extraction's end, in the session's order
_end_quiet: dict = {}        # (project root, node, stage) -> (what the stages up to it looked like, since when)


def _stage_final(t, bid: str, k: str) -> str | None:
    """None when the stage's result is its last (the collection being over), else what a node on it waits for. The
    Extract stage's end is _over's. A later stage has a last round still to come while a job of it or of a stage
    before it is queued or running; then it is final once the session says so (the 2D stage: every particle was in
    its last round; the select stage: the selection of that round), else once the jobs of the stages up to it have
    stood unchanged for END_SETTLE_S - a stage that is paused, stopped or waits for the user makes no last round by
    itself, and its node takes what there is."""
    from . import livesession as L
    order = [x for x in L._stages(t.d) if x in _END_STAGES and x in t.st]
    if k not in order:
        return None
    upto = order[:order.index(k) + 1]
    jobs = {x: t.job(x) for x in upto}
    for x in upto:
        if jobs[x] is not None and jobs[x].status in BUSY:
            return f"{L.NAMES[x]} ({jobs[x].name} {jobs[x].status})"
    key = (t.p.root, bid, k)
    if (k == "class2d" and L._no_more_rounds(t, jobs[k])) or (k == "select" and L._final_selection(t, jobs[k])):
        _end_quiet.pop(key, None)
        return None
    sig = "|".join(f"{x}:{j.id}:{j.status}:{j.params.get('run_finished') or ''}" if j is not None else f"{x}:"
                   for x, j in jobs.items())
    old = _end_quiet.get(key)
    if old is None or old[0] != sig:
        old = _end_quiet[key] = (sig, time.time())
    return None if time.time() - old[1] >= END_SETTLE_S else L.NAMES[k]


def _not_final(t, bid: str, b: dict) -> str | None:
    """The collection is over: what the node's end round still waits for - the last round of a stage it follows
    (_stage_final), or of a node it follows (that node has a round under way, or has not yet looked at its own final
    inputs and found nothing more to do: `settled`) - or None. Without this the end round took whatever its input had
    finished at the first tick after the extraction's end, and never ran on the last round's result."""
    bs = _all(t.d)
    for v in (b.get("inputs") or {}).values():
        for r in _refs_of(v):
            if not isinstance(r, dict):
                continue
            if "stage" in r and r["stage"] != "extract":
                w = _stage_final(t, bid, r["stage"])
                if w:
                    return w
            elif "branch" in r:
                x = bs.get(r["branch"])
                if not isinstance(x, dict) or x.get("state") != "running":
                    continue                     # (removed, paused or stopped: what it has is what there is)
                for i in reversed(x.get("jobs") or []):
                    try:
                        j = t.p.job(int(i))
                    except (KeyError, ValueError, LookupError):
                        continue
                    if j.status in BUSY:
                        return f"{_title(x)} ({j.name} {j.status})"
                    break
                if not x.get("settled"):
                    return _title(x)
    return None


def _adopt(t, bid: str, b: dict, status: dict):
    """Rounds of the node its record lost (made just before a crash; made again under a new number on its page: the
    queue keeps live_branch): listed again, so the node waits for them instead of making another. What the node
    compares its inputs with comes from the jobs themselves (_baseline), so the same input is not taken once more."""
    known = {int(i) for i in b.get("jobs") or []}
    lost = sorted(i for i, st, prm in _marked(t.p) if i not in known and st != "deleted" and prm.get("live_branch") == bid)
    if not lost:
        return False
    newest = lost[-1] > max(known, default=0)

    def go(d, bs):
        x = bs.get(bid)
        if isinstance(x, dict):
            x["jobs"] = sorted({int(i) for i in x.get("jobs") or []} | set(lost))
            if newest:
                x["run_now"] = False             # (a ▶ that made it: answered - not one more round after it)
            return dict(x)
    x = _change(t.p, go)
    if isinstance(x, dict):
        b.clear()
        b.update(x)
    else:
        b["jobs"] = sorted(known | set(lost))
    t.note(f"{_title(b)}: {', '.join(str(status.get(i, i)) for i in lost)} taken back as its round")
    return True


BASE = ("last_n", "last_t", "last_ver", "last_res", "last_src", "end_done")   # what a round compares itself with


def _marked(p) -> list:
    """(id, status, params) of every job of the catalog marked as a node's round (param live_branch), read now - not
    from a tick's earlier copy of the catalog: a round made again on its page meanwhile (a new number, the old one
    deleted) is found. A row whose parameters do not parse is passed over."""
    with p._db() as c:
        rows = c.execute("SELECT id, status, params FROM jobs WHERE instr(params, '\"live_branch\"') > 0").fetchall()
    out = []
    for i, st, prm in rows:
        try:
            d = json.loads(prm or "{}")
        except (TypeError, ValueError):
            continue
        if isinstance(d, dict):
            out.append((int(i), str(st), d))
    return out


def _ref_id(v) -> int | None:
    """The job number of a round mark ("<refinement>:r<round>"); None for one that does not read as such."""
    try:
        return int(str(v).split(":")[0])
    except (TypeError, ValueError):
        return None


def _replaced(j) -> bool:
    """A round taken back for another (live_replaced: a newer input round, the switch off) or replaced by an edit of
    it (replaced_by: made again under a new number, the old one kept cancelled)."""
    p = j.params or {}
    return bool(p.get("live_replaced") or p.get("replaced_by"))


def _answered(j) -> bool:
    """The user answered this failed attempt with ▶ (param live_retry: the start of the run it answered)."""
    v = (j.params or {}).get("live_retry")
    if v is None or isinstance(v, bool):
        return False
    try:
        return float(v) == float((j.params or {}).get("run_started") or 0)
    except (TypeError, ValueError):
        return False


def _numbers_into(x: dict, base: dict):
    for k in BASE:
        if base.get(k) is None:
            x.pop(k, None)
        else:
            x[k] = base[k]

ALIVE = ("queued", "waiting", "running", "finished")
STALE_KIND = "stale_images"                      # a failed job's summary error_kind (errorhelp.error_kind): the particle
#                                                  images were written again under it - sources.StackChanged,
#                                                  importparticles.StaleRound


def _baseline(t, rounds: list, but: int | None = None) -> dict:
    """What the node compares its inputs with (BASE: the particles, time, input versions, resolution of its last
    round, and whether that was the collection's end round), read from its jobs: the newest one (deleted ones
    included: rounds from node_rounds(gone=True)) that stands - each carries the numbers as they were after it (param
    live_base). Not one taken back before it ran (live_replaced: a newer input took its place, the switch went off),
    not one passed over because its images were made again (_stale), not one made again on other particles (no
    live_base: scheduler.REMAKE_DROPS), not one stopped or deleted before it started (an edit's old job, deleted
    beside its replacement), not `but`. A round the user stopped once it ran stands, but is no end round. The node's
    record in live.json holds a copy for the pages (_sync); nothing reads the copy to decide."""
    for j in reversed(rounds):
        p = j.params or {}
        if j.id == but or _replaced(j) or not isinstance(p.get("live_base"), dict) or _stale(t.p, j):
            continue
        if j.status in ("cancelled", "deleted") and not p.get("run_started"):
            continue                             # (stopped or replaced before it ran: it took nothing)
        base = {k: p["live_base"].get(k) for k in BASE}
        if j.status in ("cancelled", "deleted"):
            base["end_done"] = None
        return base
    return {k: None for k in BASE}


def _sync(t, bid: str, b: dict) -> list:
    """The node's rounds read from the catalog (deleted ones too) and its numbers set from them (_baseline) in b and,
    when they differ, in its record."""
    rounds = node_rounds(t, bid, b, gone=True)
    _put(t, bid, **_baseline(t, rounds))
    return rounds


def _jobs_now(p, ids: list) -> list:
    """These jobs as the catalog has them now, in the order given (as project.job reads each; a number not in the
    catalog is left out): one query per 500 numbers."""
    from .project import Job
    rows = {}
    for k in range(0, len(ids), 500):
        part = [int(i) for i in ids[k:k + 500]]
        with p._db() as c:
            for r in c.execute(f"SELECT id, type, name, label, params, inputs, status FROM jobs WHERE id IN "
                               f"({','.join('?' * len(part))})", part):
                rows[int(r[0])] = r
    return [Job(r[0], r[1], r[2], r[3], json.loads(r[4]), json.loads(r[5]), r[6], p.root)
            for r in (rows.get(int(i)) for i in ids) if r is not None]


def node_rounds(t, bid: str, b: dict | None = None, gone: bool = False) -> list:
    """The node's rounds as the catalog has them, oldest first: every job made for it (param live_branch - a job made
    again on its page keeps it) that is not deleted, read now. What the node did and owes is read from these jobs -
    their status, what each took (params live_pose / live_final: "<refinement>:r<best round>", _ver), what the user
    did with it (live_replaced, live_final_stopped, live_retry) and how it failed (_stale) - and not from fields
    of the node's record in live.json: a crash between the queue and the record, or a job edited on its page, cannot
    make the two disagree (_final_due, _failure, _baseline, the rounds a trigger counts). gone: deleted ones too."""
    listed = {int(i) for i in (b or {}).get("jobs") or []}
    ids = listed | {i for i, st, prm in _marked(t.p) if (gone or st != "deleted") and prm.get("live_branch") == bid}
    out = []
    for j in _jobs_now(t.p, sorted(ids)):         # (one catalog read for all of them, not one per round at every tick)
        mark = (j.params or {}).get("live_branch")     # (one of its record's jobs that lost the mark: still its own)
        if (gone or j.status != "deleted") and (mark == bid or (mark is None and i in listed)):
            out.append(j)
    return out


def _error(p, j) -> dict:
    """A failed job's summary as its file says now (the tick's batch may hold the one read while it ran)."""
    import os
    try:
        return p._summary_file(os.path.join(j.path, "summary.json")) or {}
    except (OSError, ValueError):
        return p.summary_of(j) or {}


def _stale(p, j) -> bool:
    """The job failed because the particle images were written again under it (its summary's error_kind, set from the
    exception's class: never its words): not a failure of the node - the round is passed over."""
    return j.status == "failed" and _error(p, j).get("error_kind") == STALE_KIND


def counted_rounds(t, rounds: list) -> list:
    """The ids of the rounds a trigger counts (max_rounds, once_at, the first round): those queued, running or
    finished - not one stopped before it ran, nor one that failed (made again by itself, or by ▶: _failure), nor one
    passed over because its images were made again (_stale). A failed round whose retry was taken back for a newer
    input round does not use up max_rounds."""
    return [j.id for j in rounds if j.status in ALIVE]


def _failure(t, b: dict, rounds: list) -> dict | None:
    """The node's newest round failed (not _stale): {job, error, fails (failed rounds in a row up to it - one the user
    answered with ▶ - param live_retry, the attempt it answered: run again on its page, it counts - and those before
    it not counted; rounds passed over as stale, or taken back for a newer input round, not counted either), retry (it is made again by itself)}. One rule and one count for every round, the run on the finished
    refinement included: made again while the failures in a row are at most livesession.MAX_RETRIES for an error that
    may pass (livesession._transient: out of memory, a lost or busy GPU), at most 1 for any other error - then the
    node shows the failure and waits for ▶."""
    from . import livesession as L
    mine = [j for j in rounds if not (j.status == "cancelled" and _replaced(j))]   # (a retry taken back for a newer
    last = mine[-1] if mine else None                                              # input round: not a break)
    if last is None or last.status != "failed" or _stale(t.p, last):
        return None
    fails = 0
    for j in reversed(mine):
        if j.status != "failed" or _answered(j):
            break
        fails += 0 if _stale(t.p, j) else 1
    err = str(_error(t.p, last).get("error") or "failed")
    return dict(job=last, error=err, fails=fails, retry=fails <= (L.MAX_RETRIES if L._transient(err) else 1))


def _final_due(t, b: dict, now_: dict, rounds: list, every: list | None = None) -> bool:
    """A node that runs during the collection took a round of the refinement, and the refinement has finished: one
    round on the finished refinement, whatever the trigger and its conditions say - the final answer comes from it.
    Read from the node's rounds in the catalog (node_rounds), so it is made once: not again after a crash between the
    queue and live.json, and again when its job was deleted, replaced or failed (_failure says how often).
    Not when a round that is queued, running or finished already took the round that ended as the refinement's best
    (the same poses: nothing new to classify); not when the user stopped the final round itself while the node went
    on running (▶ on the stopped node makes it due again: set_state); not on an older job the stage fell back to
    (older than the refinement a round took). What it took is read from every round, deleted ones too (`every`): a
    collection round deleted keeps the node owed its final run, and still says which refinement it took. Only with the
    switch on - but a round the node's ordinary trigger made
    on the finished refinement is marked live_final too, so switching on afterwards asks for no second one."""
    fin = now_.get("final")
    if not fin or not (b.get("trigger") or {}).get("during_collection"):
        return False
    every = rounds if every is None else every
    if not any(_ref_id(j.params.get("live_pose")) is not None for j in every):
        return False
    if any((_ref_id(v) or 0) > int(fin["job"].id) for j in every
           for v in (j.params.get("live_pose"), j.params.get("live_final")) if v):
        return False
    for j in rounds:
        if j.params.get("live_final") == fin["ver"] and (
                j.status in ALIVE or (j.status == "cancelled" and not _replaced(j))):
            return False
        if j.params.get("live_pose") == fin["ver"] and j.status in ALIVE:
            return False
    return True


def _inputs_now(t, b: dict) -> dict:
    """The node's inputs as they are now: {srcs: {name: [source]}, ver (every followed input's), src (their job ids),
    n / counted (the first followed input with a count), res (the first followed map input's resolution), first,
    pose (the refinement round a node that runs during the collection takes now), final (the finished continuous
    refinement its particles / poses come from now, with or without the switch: a round on it is marked as having
    taken it)}. _Wait from _source."""
    from . import livesession as L
    kinds = {i.name: i.kind for i in L._spec(b["type"]).inputs}
    during = bool((b.get("trigger") or {}).get("during_collection"))
    srcs, fol, seen = {}, [], {}
    posed = {r["stage"] for name, v in (b.get("inputs") or {}).items() if kinds.get(name) in POSE_KINDS
             for r in _refs_of(v) if isinstance(r, dict) and "stage" in r}
    for name, v in (b.get("inputs") or {}).items():
        srcs[name] = [_source(t, r, kinds.get(name), during, seen, posed) for r in _refs_of(v)]
        fol += [(kinds.get(name), s) for r, s in zip(_refs_of(v), srcs[name]) if _follows(r)]
    if not fol:
        return dict(srcs=srcs, first=None)
    first = next((s for _, s in fol if s["counted"]), fol[0][1])
    mp = next((s for k, s in fol if k == "map"), None)
    res = None
    if mp is not None or any(float(b["trigger"].get(k) or 0) for k in ("better_than_a", "min_gain_a")):
        m = mp or fol[0][1]
        res = m["res"] if "res" in m else _resolution(t.p, m.get("job"))
    return dict(srcs=srcs, first=dict(first, res=res), ver="|".join(s["ver"] for _, s in fol),
                src=[int(s["job"].id) if s.get("job") is not None else 0 for _, s in fol],
                snapf=[bool(s.get("snap")) for _, s in fol],
                n=int(first["n"]), counted=bool(first["counted"]), res=res,
                name=_src_name(mp or first), pose=next((s for _, s in fol if s.get("pose_round")), None),
                final=next((s for k, s in fol if k in POSE_KINDS and s.get("fin_live")), None))


def _busy_why(t, last) -> str:
    """The node's line while its round is under way: queued for a GPU says so (the queue's gpu_wait: which jobs hold
    the cards - during the collection, the session's own movie, 2D and refinement jobs; GPU yielding lets a continuous
    job give its card between rounds)."""
    if last.status == "queued":                  # (gpu_wait: the GPUs it waits for, or a cluster lane's approval / limit)
        w = str(t.p.summary_of(last).get("gpu_wait") or "")
        if w:
            return f"{last.name} queued, waiting: {w.split(', {t:')[0][:160]}"
    return f"{last.name} {last.status}"


def _only_snaps_new(b: dict, now_: dict) -> bool:
    """What is new in the node's inputs since its last round is only the growing extraction (snapshot inputs)."""
    old, new = str(b.get("last_ver") or "").split("|"), str(now_["ver"]).split("|")
    f = now_.get("snapf") or []
    return len(old) == len(new) == len(f) and old != new and all(o == n or s for o, n, s in zip(old, new, f))


def _fresh(b: dict, now_: dict) -> bool:
    """A result of its inputs the node has not taken, and no older one: a stage falling back to its previous job (a
    continuous refinement yielded, stopped) is not "new"."""
    if now_["ver"] == b.get("last_ver"):
        return False
    old = b.get("last_src") or []
    return not (len(old) == len(now_["src"]) and any(a < o for a, o in zip(now_["src"], old)))


WAITS = "due: waits its turn"                    # (a node due while another round holds the chain: live.js reads it)


def _last_made(b) -> int:
    """The newest round a node has made (its job number; 0 before its first): who waited longer for the chain."""
    return max((int(i) for i in (b.get("jobs") or []) if str(i).isdigit()), default=0) if isinstance(b, dict) else 0


def _one(t, bid: str, b: dict, snaps: dict, over: dict, chain: dict | None = None):
    from . import livesession as L
    chain = chain if chain is not None else dict(on=False, busy=None)
    if b.get("state") != "running":
        _put(t, bid, why=b.get("paused_why"), eta_at=None, stall=None)
        return
    tr = b["trigger"]
    last = _last(t.p, b)
    busy = last is not None and last.status in BUSY
    if b.get("since") is None:                   # (a node made by older code: rounds stopped from now on)
        _put(t, bid, since=time.time())
    elif last is not None and last.status == "cancelled" and not _replaced(last):
        # its round stopped on the job's own page (not by the node's ■, which leaves the node stopped, nor taken back
        # for a newer input round or made again by an edit, _replaced): the node is paused and says so - ▶ makes that round again (set_state). Left
        # running it waited, without a word, for particles newer than the ones the stopped round never worked on.
        if L.jobs._ended_at(t.p, last) > float(b["since"]):
            why = f"{last.name} was stopped on its page - the node is paused (▶ makes that round again)"

            def pause(d, bs):                    # only as the tick read it: a ▶ pressed since (a newer `since`)
                x = bs.get(bid)                  # is not paused over
                if not isinstance(x, dict) or x.get("since") != b["since"] or x.get("state") != "running":
                    return False
                x.update(state="paused", paused_why=why, why=why)
                for f in ("eta_at", "stall"):
                    x.pop(f, None)
                return True
            if _change(t.p, pause):
                b.update(state="paused", paused_why=why, why=why)
                t.note(f"{_title(b)}: {why}")
            return
    if busy and last.status == "queued" and last.params.get("live_pose_job"):
        from .importparticles import pose_round_refusal
        try:                                     # (micrographs made again since: its poses are of the old images)
            stale = pose_round_refusal(t.p, t.p.job(int(last.params["live_pose_job"])))
        except (KeyError, ValueError, LookupError):
            stale = None
        if stale and _replace(t, bid, b, last, "the particle images of its refinement round were made again: it "
                                               "runs on the next round"):
            if chain.get("busy") and chain["busy"][0] == bid:
                chain["busy"] = None
            busy, last = False, None
    if busy and last.status == "queued" and not b.get("lane") and _gpu_round(b["type"], b.get("settings")):
        L.gpus._share_queued(t, None, last, "three_d")     # (the session's share as it is now: lowered since the round
                                                           # was made, it took a slot the limit no longer gives)
    never = _never_placed(t, last) if busy else None
    if never:                                    # (it holds no chain: the others run; the node says why it cannot)
        stall = f"{last.name} cannot start: {never}"
        if b.get("stall") != stall:
            t.note(f"{_title(b)}: {stall}")
        _put(t, bid, why=stall, eta_at=None, stall=stall)
        return
    if busy and not (last.status == "queued" and tr.get("mode") == "after"):
        _put(t, bid, why=_busy_why(t, last), eta_at=None, stall=None)
        return
    every = _sync(t, bid, b)                     # (the node's numbers: from its jobs, at every look)
    rounds = [j for j in every if j.status != "deleted"]
    retry = None
    if not busy and last is not None and _stale(t.p, last) and not last.params.get("live_skipped"):
        t.p.set_params(last, live_skipped=True)  # (its images were made again: the round is passed over - said once)
        t.note(f"{_title(b)}: {last.name} was not run - the particle images of its refinement round were made "
               f"again; it runs on the next round")
    elif not busy and last is not None and last.status == "failed":
        f = _failure(t, b, rounds)
        if f is not None and f["job"].id == last.id:
            retry = f if f["retry"] else None
            if not b.get("run_now") and L.jobs._disk_full(f["error"]):
                # a full disk, as for the stages (livesession.jobs._disk_wait): waited for, then the round is made
                # again by itself (at most MAX_RETRIES in a row) - an unattended session went on once space was
                # freed, its nodes stayed at "▶ to try again"
                where, free = L.jobs._disk_of(t.p, f["error"])
                if free is not None and free < L.state.DISK_RESUME_GB:
                    stall = f"{last.name} stopped: the disk is full"
                    if b.get("stall") != stall:
                        t.note(f"{_title(b)}: {last.name} stopped - the disk is full ({free:.1f} GB free)")
                    _put(t, bid, why=f"{stall} ({free:.1f} GB free at {where}) - free space there; the round is made "
                                     f"again by itself once {L.state.DISK_RESUME_GB:g} GB are free", eta_at=None, stall=stall)
                    return
                retry = f if f["fails"] <= L.MAX_RETRIES else None
            if retry is None and not b.get("run_now"):
                stall = f"{last.name} failed"
                if b.get("stall") != stall:
                    t.note(f"{_title(b)}: {last.name} failed - not started again ({f['error']})")
                _put(t, bid, why=f"{last.name} failed{' again' if f['fails'] > 1 else ''}: ▶ to try again",
                     eta_at=None, stall=stall)
                over[("settled", bid)] = True    # (nothing more comes from it by itself)
                return
    try:
        now_ = _inputs_now(t, b)
    except _Wait as w:
        _put(t, bid, why=_busy_why(t, last) if busy else w.why, eta_at=None,
             stall=w.why if w.failed and not busy else None)
        over[("settled", bid)] = bool(w.failed and not busy)
        return
    if now_["first"] is None:
        _put(t, bid, why="none of its inputs follows the session: Edit as draft", stall="no session input")
        return
    n, counted, res = now_["n"], now_["counted"], now_["res"]
    now = time.time()
    kept_turn = False
    end = _over(t, over)
    hold = _not_final(t, bid, b) if end else None    # (the end round: on the last result of what the node follows)
    if hold:
        end = False
    if busy:                                     # a queued round not started yet: a newer input round that passes the
        base = dict(b, **_baseline(t, every, but=last.id))   # node's conditions against the round before it takes
        base["jobs"] = [i for i in counted_rounds(t, rounds) if i != last.id]     # its place
        # (only the extraction grew - a round each tick with new particles: made again at most every SNAP_REPLACE_S,
        # not at every tick; each remake reads the particle table and leaves a snapshot Select)
        soon = _only_snaps_new(b, now_) and now - float(b.get("last_t") or 0) < SNAP_REPLACE_S and not end
        if soon or not _fresh(b, now_) or failed_condition(tr, base, n, counted, res) or not _replace(t, bid, b, last):
            _put(t, bid, why=_busy_why(t, last), eta_at=None, stall=None)
            return
        if chain.get("busy") and chain["busy"][0] == bid:
            chain["busy"] = None
        kept_turn = True                         # (its queued round taken back for a newer input: it keeps its place)
        every = node_rounds(t, bid, b, gone=True)        # (the round taken back: cancelled now)
        rounds = [j for j in every if j.status != "deleted"]
    fresh = _fresh(b, now_)
    ran = counted_rounds(t, rounds)              # (■ before it ran, or passed over as stale: not a round)
    shrunk = counted and n < int(b.get("last_n") or 0)     # (its counted input replaced by a smaller job - a
    # re-extraction, a new picker's Extract - or a smaller selection: counted from zero (due), and its end round comes
    # again. A larger replacement is counted from the retired job's count: a select stage's next
    # Select is the same kind of newer job, and its count does grow from the last one's)
    done = bool(b.get("end_done")) and end and not _movies_since(t, over, b.get("last_t")) and not shrunk   # (the
    go, why, eta = due(tr, dict(b, jobs=ran, end_done=done), n, counted, fresh, end, now)   # collection went on after
    #                                                                                 its end round: a new end comes)
    final = _final_due(t, b, now_, rounds, every)   # (it ran during the collection: once on the finished refinement)
    if not go and not final and retry is None:
        if hold and (tr.get("mode") in ("at_end", "once_at") or tr.get("last_at_end")) and not b.get("end_done"):
            why, eta = f"the collection is over: waiting for the last round of {hold}", None
        _put(t, bid, why=why, eta_at=None if eta is None else now + eta, stall=None)
        over[("settled", bid)] = bool(end)       # (its inputs final and nothing due: a node on it takes its last round)
        return
    skip = None if b.get("run_now") or final or retry is not None else \
        failed_condition(tr, dict(b, jobs=ran), n, counted, res)
    if skip:
        if tr["mode"] == "after":                # (this input round is passed over; the next one is looked at)
            msg = f"skipped {now_['name']}: {skip}"
            if b.get("why") != msg:
                t.note(f"{_title(b)}: skipped {now_['name']} - {skip}")
            _put(t, bid, why=msg, eta_at=None, stall=None)
        else:
            _put(t, bid, why=f"due, but {skip}", eta_at=None, stall=None)
        over[("settled", bid)] = bool(end)
        return
    gpu = _gpu_round(b["type"], b.get("settings"))
    local = gpu and str(b.get("lane") or "local") == "local"    # (a round on this machine's GPUs: the chain's unit)
    if local:                                    # (a round the quota can never place is not made: it would wait for
        from types import SimpleNamespace        # ever - the node says why and what to change)
        from .livequota import never_placed
        never = never_placed(t.p, SimpleNamespace(id=None, type=b["type"], params=dict(b.get("settings") or {})))
        if never:
            stall = f"due, but its round cannot run: {never}"
            if b.get("stall") != stall:
                t.note(f"{_title(b)}: {stall}")
            _put(t, bid, why=stall, eta_at=None, stall=stall)
            return
    if chain["on"] and local and chain.get("busy") and chain["busy"][0] != bid:
        _put(t, bid, why=f"{WAITS} while {chain['busy'][1]} runs (round jobs in a chain)", eta_at=None,
             stall=None)
        return
    if chain["on"] and local and not chain.get("busy") and not kept_turn:
        # (the chain free: a node that waited for it at the last look and ran its last round before this one goes
        # first - by node number alone, a low-numbered node due again after each of its rounds took the chain every
        # time and the others never ran)
        mine = _last_made(b)
        first = next((x for k_, x in sorted(_all(t.d).items(), key=lambda kv: _last_made(kv[1]))
                      if k_ != bid and is_branch(k_) and isinstance(x, dict) and x.get("state") == "running"
                      and str(x.get("why") or "").startswith(WAITS) and _last_made(x) < mine), None)
        if first is not None:
            _put(t, bid, why=f"{WAITS} after {_title(first)}, which has waited longer (round jobs in a chain)",
                 eta_at=None, stall=None)
            return
    L._can_make(t.p, b["type"], None, b.get("settings") or {}, b.get("lane") or None)   # (refused: no snapshot made)
    pose = now_.get("pose")
    # the map that goes with a pose round's poses - a pose round holds none: the same round as a map job, whose half
    # maps each half set starts from (jobs.half_maps_start); not beside a wired reference or a reference map file
    with_map = bool(pose) and "reference" not in (b.get("inputs") or {}) and any(
        i.name == "reference" and i.kind == "map" for i in L._spec(b["type"]).inputs) and \
        not str((b.get("settings") or {}).get("reference_map") or "").strip()
    for rf_, b_ in [(s_["job"], s_["map_round"]) for v_ in now_["srcs"].values() for s_ in v_ if s_.get("map_round")] \
            + ([(pose["job"], pose["pose_round"])] if with_map else []):
        if f"{rf_.id}:{b_}" not in snaps:        # (a map round to be made: its half maps are read before the lock)
            _read_halves(t, rf_, int(b_))
    for v_ in now_["srcs"].values():             # (the extraction's particles and the gate: read before the lock)
        for s_ in v_:
            if s_.get("snap"):
                _snap_read(t, s_["job"], snaps)
    wait, j = None, None
    with L._locked(t.p):                         # the state read, the round made and recorded as one step: a ❚❚ / ■
        d = L.load(t.p)                          # (set_state, same lock) comes before it - nothing made - or after it -
        x = _all(d).get(bid)                     # the round is in the record for it to stop
        if not _same(x, b):
            return                               # (stopped, removed or changed meanwhile: the next tick looks again)
        if [(j.id, j.status) for j in node_rounds(t, bid, b, gone=True)] != [(j.id, j.status) for j in every]:
            return                               # (a round made again, ended or deleted on its page meanwhile)
        if d.get("kind", "spa") != "spa":
            return                               # (switched to subtomogram averaging meanwhile: no node round)
        ins = {}
        try:
            _review_recheck(t, b, now_, d)       # (the last look, before any snapshot is made)
            for name, v in (b.get("inputs") or {}).items():
                vals = []
                for s_ in now_["srcs"][name]:
                    vals.append(_snapshot(t, s_["job"], snaps, bid) if s_.get("snap") else
                                _map_round(t, s_["job"], s_["map_round"], snaps, d) if s_.get("map_round") else
                                _pose_round(t, s_["job"], s_["pose_round"], snaps, d) if s_.get("pose_round") else
                                int(s_["value"]) if str(s_["value"]).isdigit() else s_["value"])
                ins[name] = vals if isinstance(v, list) else vals[0]
            if with_map:
                ins["reference"] = _map_round(t, pose["job"], pose["pose_round"], snaps, d)
        except _Wait as w:
            wait = w
        shown = n                                # (the particles the round holds: a snapshot's net of the gate -
        for name in (now_["srcs"] if wait is None else ()):   # n stays in the trigger's units, the extraction's count)
            for s_ in now_["srcs"][name]:                     # (a snapshot holds what was extracted when it was made:
                n_s = snaps.get(("n", s_["job"].id)) if s_.get("snap") else None   # its count is the round's)
                if n_s is not None and n_s != s_["n"]:
                    now_["ver"] = now_["ver"].replace(s_["ver"], f"{s_['job'].id}:n{n_s}")
                    if now_["first"].get("job") is s_["job"] and now_["first"].get("snap"):
                        n = shown = n_s
                if s_.get("snap") and now_["first"].get("job") is s_["job"] and now_["first"].get("snap") and \
                        snaps.get(("kept", s_["job"].id)) is not None:
                    shown = snaps[("kept", s_["job"].id)]
        if wait is None:
            # (a GPU round shares the session's cards as its stages' 3D jobs do - gpu_share: with the machine's own
            # limit, one job a card, it fitted only an empty card, which the movie job holds for the whole
            # collection; a continuous 2D / refinement was stopped "to make room" at every wait and the round still
            # ran only after the collection)
            share = L._share_params(t.p, None, "three_d", new=True) if gpu and not b.get("lane") else {}
            new = dict(last_n=n, last_t=now, last_ver=now_["ver"], last_src=now_["src"], last_res=res,
                       end_done=True if end else None)
            mark = dict(live_branch=bid, live_n=shown, live_base=new)   # (live_base: the node's numbers after it, _baseline)
            if now_.get("pose"):                 # the refinement round it takes / the finished refinement (_final_due)
                mark.update(live_pose=now_["pose"]["ver"],
                            live_pose_job=snaps.get(("pose", f"{now_['pose']['job'].id}:{now_['pose']['pose_round']}")))
            elif now_.get("final"):
                mark.update(live_final=now_["final"]["ver"])
            more = L._budget(t.p) if b["type"] == jobrules.LIVE_BINNED else {}
            j = L._make(t.p, b["type"], None, _round_settings(t.p, b, ins), b.get("lane") or None,
                        params=dict(mark, **share, **more), **ins)
            if j.type == jobrules.LIVE_BINNED:   # (as the session's own extractions: pipeline_jobs.live_box)
                j = L._binned(t.p, j)
            x["jobs"] = [*(x.get("jobs") or []), j.id]
            x.update(run_now=False, why=f"{j.name} queued")
            for k, v in new.items():
                if v is None:
                    x.pop(k, None)
                else:
                    x[k] = v
            for f in ("eta_at", "stall", "error"):
                x.pop(f, None)
            L.save(t.p, d)
            b.clear()
            b.update(x)
    if wait is not None:
        _put(t, bid, why=wait.why, eta_at=None, stall=None)
        return
    if local and chain["on"]:
        chain["busy"] = (bid, j.name)
    if retry is not None:
        t.note(f"{_title(b)}: {retry['job'].name} failed - tried again")
    t.note(f"{_title(b)}: {j.name} queued" + (f" on {shown:,} particles" if counted else "")
           + (f" of {now_['name']}, the best so far" if now_.get("pose") else "")
           + (" (the finished refinement)" if final else " (the collection is over)" if end else ""))


# ------------------------------------------------------------------ for the Jobs view
def _shown_jobs(project, d: dict) -> dict:
    """{stage: the job that stands for it in the job graph}: its job, else - cleared (yielded, made again) or deleted -
    the one before it, as a node's input takes it (_stage_look: a deleted stage job is never a source); a stage whose
    jobs are both gone has none. The jobs' statuses in one catalog read (the graph is polled)."""
    ids = {int(v) for s in (d.get("stages") or {}).values() if isinstance(s, dict)
           for v in (s.get("job"), s.get("prev")) if str(v or "").isdigit()}
    status = {}
    if ids:
        with project._db() as c:
            q = ",".join("?" * len(ids))
            status = {int(i): str(st) for i, st in c.execute(f"SELECT id, status FROM jobs WHERE id IN ({q})",
                                                               sorted(ids)).fetchall()}
    out = {}
    for k, s in (d.get("stages") or {}).items():
        if not isinstance(s, dict):
            continue
        for v in (s.get("job"), s.get("prev")):
            if str(v or "").isdigit() and status.get(int(v), "deleted") != "deleted":
                out[k] = int(v)
                break
    return out


def graph_info(project) -> tuple[dict, list]:
    """(stages: {job id: {stage, name, state, why, trigger, text, modes, fields}}, branches: [record + text and the
    node each input comes from]) for jobgraph.build."""
    import os
    from . import livesession as L
    if not os.path.exists(L.path(project)):
        return {}, []
    try:
        d = L.load(project)
    except L.state.Damaged:                      # (the job graph opens all the same: the Live page says why)
        return {}, []
    shown = _shown_jobs(project, d)
    stages = {}
    for k in (L._stages(d) if d.get("kind", "spa") == "spa" else ()):   # (a tomography session's stages are livesta's)
        s = d["stages"][k]
        jid = shown.get(k)
        if jid is None:
            continue
        v = stage_trigger(k, s["options"])
        stages[int(jid)] = dict(stage=k, stage_name=L.NAMES[k], state=s.get("state"), why=s.get("why") or "",
                                     trigger=v["trigger"], text=v["text"], modes=v["modes"], fields=v["fields"],
                                     prev=s.get("prev"))
    out = []
    for bid, b in _all(d).items():
        if not is_branch(bid) or not isinstance(b, dict):
            continue
        src = {}
        for name, v in (b.get("inputs") or {}).items():
            L_ = []
            for r in _refs_of(v):
                if "stage" in r:
                    jid = shown.get(r["stage"])
                    L_.append(dict(node=None if jid is None else int(jid), ref=str(jid), of=r["stage"]))
                elif "branch" in r:
                    L_.append(dict(node=r["branch"], ref=r["branch"], of=r["branch"]))
                elif "job" in r:
                    L_.append(dict(node=int(str(r["job"]).split(":")[0]), ref=str(r["job"]), of=None))
            src[name] = L_
        try:                                     # (the panel offers "Run during collection" where it applies)
            ok = pose_refusal(b["type"], b.get("inputs")) is None
        except (KeyError, ValueError):
            ok = False
        out.append(dict(b, text=trigger_text(b.get("trigger") or TRIGGER), sources=src, during_ok=ok))
    return stages, out
