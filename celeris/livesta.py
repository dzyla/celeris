# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live for subtomogram averaging (a Live session of kind "sta", live.json `kind`): tilt movies to a refined
subtomogram average while the microscope collects, the way the SPA session (livesession.py) works - every stage an
ordinary job of its type that keeps running for the session, fed as its input grows:

    tomo_import       TomoImport        the .mdoc folder's tilt series, each taken in once complete
                                        (tomo_stream.complete_series: its .mdoc and every movie it names unchanged for
                                        stable_s; with movies missing, the .mdoc unchanged for missing_s); the tick
                                        appends them to the job (no process), in the order they complete
    tomo_motion       TomoMotionCtf     \\
    tomo_align        TomoAlign          |  each one job (param live, tomo_stream.run): a pass whenever its input's
    tomo_reconstruct  TomoReconstruct    |  tilt series grew or changed, the series done before kept (tomo_stream.Carry);
    tomo_pick         TomoPick           |  it waits between passes and ends once the collection is over and its input
    tomo_extract      TomoExtract       /   has finished
    tomo_refine       TomoRefine3D      continuous rounds (tomo_refine._live_refine): the first at min_particles from
                                        your reference with your symmetry, later ones from the best round as the
                                        particles grow; a worse round is kept apart; a final round on everything

A stage's job is one you choose (made with its form, the input any earlier job), or - with none chosen - the tick
makes it on the stage before's job with the stage's `settings` option (the job's own settings by name); the import
stage makes its TomoImport job from its settings (mdoc folder, frames, pixel size, dose, ...) once the first series is
complete. The reference and the symmetry are yours: the refine stage makes no job without a reference (settings
reference_map, or a TomoRefine3D job you made with one), and the symmetry is its settings' (sym, default C1).

The SPA session's rules hold: one tick at a time (live.json.tick), each stage's tick on its own (an error shows on its
card), pause / stop / ▶ per stage (a paused job takes nothing new; a job stopped on its page pauses its stage), a
failed job started again up to MAX_RETRIES times in a row for a transient failure (else the card says what failed),
stalls (queued with its input there for STALL_QUEUED_S, a running log silent for STALL_SILENT_S), the collection over
after end_after_s without a new complete series (live_end: each job ends once its input has finished and it has done
everything; the refinement makes a final round on everything). All GPU jobs of the session share the queue's GPUs
(jobs_per_gpu: share()).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager

from .project import Job, Project
from . import livesession as ls

KIND = "sta"
STAGES = ("tomo_import", "tomo_motion", "tomo_align", "tomo_reconstruct", "tomo_pick", "tomo_extract", "tomo_refine")
TYPES = {"tomo_import": ("TomoImport",), "tomo_motion": ("TomoMotionCtf",), "tomo_align": ("TomoAlign",),
         "tomo_reconstruct": ("TomoReconstruct",), "tomo_pick": ("TomoPick",), "tomo_extract": ("TomoExtract",),
         "tomo_refine": ("TomoRefine3D",)}
NAMES = {"tomo_import": "Import tilt series", "tomo_motion": "Motion & CTF", "tomo_align": "Align",
         "tomo_reconstruct": "Tomograms", "tomo_pick": "Pick", "tomo_extract": "Extract", "tomo_refine": "Refine"}
INPUT = {"tomo_motion": "tilts", "tomo_align": "tilts", "tomo_reconstruct": "tilts", "tomo_pick": "tomograms",
         "tomo_extract": "picks", "tomo_refine": "stacks"}
OPTIONS = {
    "tomo_import": dict(stable_s=60.0, missing_s=0.0, end_after_s=1800.0, settings={}),
    "tomo_motion": dict(settings={}), "tomo_align": dict(settings={}), "tomo_reconstruct": dict(settings={}),
    "tomo_pick": dict(settings={}), "tomo_extract": dict(settings={}),
    "tomo_refine": dict(min_particles=1000, grow=0.5, settings={}),
}
HELP = {"stable_s": "a tilt series is taken in once its .mdoc and every movie it names have not changed for this "
                    "long (s)",
        "missing_s": "a series whose .mdoc names movies that are not there is taken in (those tilts flagged) once "
                     "its .mdoc has not changed for this long (s); 0: 3 x stable_s",
        "end_after_s": "no new complete tilt series for this long (s), and none being written: the collection counts "
                       "as over - every job ends once it has done everything, and refine makes a final round",
        "settings": "the settings of the job the session makes for the stage (by the job form's names); import: the "
                    ".mdoc folder (mdoc), frames, apix, dose_per_tilt, tilt_axis_deg, hand, kv, ...; refine: "
                    "reference_map and sym - your reference and symmetry",
        "min_particles": "the first refinement round once this many particles are extracted",
        "grow": "a new round once the particles have grown by this share (0.5: x 1.5)"}
MAX_RETRIES = ls.MAX_RETRIES
GPU_STAGES = STAGES[1:]


# ---------------------------------------------------------------------------------------------------- state
def fill(d: dict) -> dict:
    """live.json of an STA session with every STA stage's defaults."""
    st = d.setdefault("stages", {})
    for k in STAGES:
        s = st.setdefault(k, {})
        s.setdefault("job", None)
        s.setdefault("state", "stopped")
        s.setdefault("auto", True)
        s["options"] = dict(OPTIONS[k], **{o: v for o, v in (s.get("options") or {}).items() if o in OPTIONS[k]})
    d.setdefault("events", [])
    return d


def kind(project: Project) -> str:
    """The session's kind: "sta" or "spa" (live.json `kind`; none: spa)."""
    try:
        with open(ls.path(project), encoding="utf-8") as f:
            return str(json.load(f).get("kind") or "spa")
    except (OSError, ValueError, AttributeError):    # (not a JSON object: livesession.state.load says why)
        return "spa"


def kind_refusal(d: dict):
    """ValueError while a stage or a Live node of the session in d runs: its kind changes only with all stopped."""
    on = [n for n, s in d["stages"].items() if isinstance(s, dict) and s.get("state") == "running"]
    bs = d.get("branches") if isinstance(d.get("branches"), dict) else {}
    on += [n for n, b in bs.items() if isinstance(b, dict) and b.get("state") == "running"]
    if on:
        raise ValueError(f"stop the session first ({', '.join(on)} running)")


def kind_rev(project: Project) -> int:
    """The revision of the session's kind / route choice (live.json kind_rev; livesession.set_kind_route)."""
    try:
        return int(_raw(project).get("kind_rev") or 0)
    except (TypeError, ValueError, AttributeError):
        return 0


def set_kind_in(d: dict, k: str):
    """d's kind changed (asked first: kind_refusal), the choice's revision counted (livesession.set_kind_route)."""
    d["kind"] = k
    d["kind_rev"] = int(d.get("kind_rev") or 0) + 1
    ls.event(d, "Live session: subtomogram averaging (STA)" if k == "sta" else "Live session: single particles")


def set_kind(project: Project, k: str) -> dict:
    """The session's kind (spa / sta); refused while a stage of the other kind runs. The Live page changes kind and
    route together (livesession.set_kind_route)."""
    if k not in ("spa", "sta"):
        raise ValueError(f"kind {k!r}: spa or sta")
    with ls._locked(project):
        d = ls.load(project) if kind(project) == "spa" else fill(_raw(project))
        if d.get("kind", "spa") != k:
            kind_refusal(d)
            set_kind_in(d, k)
            ls.save(project, d)
            from . import audit
            audit.record(project, "live.session_changed", None, kind=k)
    return d


def _raw(project: Project) -> dict:
    try:
        with open(ls.path(project), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def load(project: Project) -> dict:
    return fill(_raw(project))


def running_stages(project: Project) -> list:
    d = load(project)
    return [k for k in STAGES if d["stages"][k].get("state") == "running"]


MEMORY_SHARE = 2                                # session jobs computing at once on a GPU, for their memory budget


def _gpus(project: Project | None = None) -> int:
    from .livequota import gpu_count
    from .scheduler import queue_gpus
    try:
        return max(1, gpu_count(project, queue_gpus()))   # (the session's GPU quota: livequota.py)
    except Exception:                            # noqa: BLE001 - nvidia-smi missing: one
        return 1


def share(project: Project | None = None) -> int:
    """Jobs per GPU for the session's GPU jobs (six; each holds a slot while it runs, waiting or working): all of them
    on the queue's GPUs, e.g. 6 on one GPU, 3 on two."""
    return max(1, -(-len(GPU_STAGES) // _gpus(project)))


def memory_share(project: Project | None = None) -> int:
    """The memory budget's divisor of a session job (param memory_share, scheduler._start): the six jobs hold a slot
    each, but at most this many of them compute on one GPU at once - each pass, each tilt corrected as it arrives and
    each refinement round takes one of the GPU's memory_share work slots (tomo_stream.work_slot) and the others wait
    for it, holding no GPU memory. A budget of a sixth of the card each (5 GB on 32 GB) left TomoPick's spheres out of
    memory in its first piece; two at once at half the card each."""
    return max(1, min(share(project), MEMORY_SHARE))


# ---------------------------------------------------------------------------------------------------- set_stage
def set_stage(project: Project, stage: str, job=None, state: str | None = None, auto: bool | None = None,
              options: dict | None = None, once: bool = False) -> dict:
    """livesession.set_stage for an STA stage: its job (any job of the stage's type; "" clears it), state (running /
    paused / stopped: a stop ends its running job, a pause holds it), auto, options, once."""
    if stage not in STAGES:
        raise ValueError(f"no STA live stage {stage!r} ({', '.join(STAGES)})")
    with ls._locked(project):
        d = load(project)
        if d.get("kind", "spa") != KIND:         # (an STA stage asked of a single-particle session: the kind changes
            kind_refusal(d)                      # as by the kind menu - every stage stopped, its revision counted)
            set_kind_in(d, KIND)
        s = d["stages"][stage]
        if job is not None:
            former = s.get("job")
            if job == "":
                s["job"] = None
                if former and stage != "tomo_import":
                    ls._retire(project, former)      # (the session makes a new one; this one stops, its output kept)
            else:
                j = project.job(job)
                if j.type not in TYPES[stage]:
                    raise ValueError(f"{j.name} is a {j.type} job, not {' or '.join(TYPES[stage])}")
                if j.status == "deleted":
                    raise ValueError(f"{j.name} was deleted: choose another job")
                if s["job"] != j.id:
                    for f in ("why", "pending", "eta_at", "fails", "gave_up", "stall"):
                        s.pop(f, None)
                    if former and stage != "tomo_import":
                        ls._retire(project, former)
                nj = _fresh(project, stage, j, d) if stage != "tomo_import" else j
                s["job"] = (nj or j).id          # (None: a batch job that has run, no job before it yet - kept as
                s["assigned"] = time.time()      # chosen; the tick makes the new job once the stage before has one)
                ls.mark_seen(s, nj or j)
                if nj is not None and stage != "tomo_import":
                    j = nj
                    _make_live(project, stage, j, s["state"], d)
                ls.event(d, f"{NAMES[stage]}: {j.name}" + (f" ({j.status})" if j.status != "finished" else ""))
        if state is not None:
            if state not in ("running", "paused", "stopped"):
                raise ValueError(f"state {state!r}: running, paused or stopped")
            j = _stage_job(project, s)
            if state == "stopped":
                s["stopped_at"] = time.time()
                if j is not None and stage != "tomo_import":
                    from .scheduler import cancel, stop
                    try:
                        if j.status == "running":
                            stop(project, j)
                        elif j.status == "queued":
                            cancel(project, j)
                    except (ValueError, PermissionError):
                        pass
            if state == "running":
                s["resumed"] = time.time()
                ls.mark_seen(s, j)
                for f in ("fails", "gave_up", "auto_paused"):
                    s.pop(f, None)
            s["state"] = state
            if j is not None and stage != "tomo_import" and j.params.get("live"):
                if bool(j.params.get("live_paused")) != (state == "paused"):
                    project.set_params(j, live_paused=state == "paused")
            ls.event(d, f"{NAMES[stage]} {state}")
        if auto is not None:
            s["auto"] = bool(auto)
        if once:
            s["once"] = True
        if options:
            for k, v in options.items():
                if k not in OPTIONS[stage]:
                    raise ValueError(f"{stage} has no option {k!r}")
                d0 = OPTIONS[stage][k]
                s["options"][k] = dict(v) if isinstance(d0, dict) else type(d0)(v)
        ls.save(project, d)
        return d


def _stage_job(project: Project, s: dict) -> Job | None:
    return ls._stage_job(project, s)


def _fresh(project: Project, stage: str, j: Job, d: dict) -> Job | None:
    """The job a stage takes for j: j itself when it is still to run (queued / waiting / running) or a session job
    (param live); a batch job that has run (finished, failed, cancelled) is never revived in place - its maps, poses
    and picks are what other jobs used - so a new job like it (its settings and inputs, live) takes the stage, as the
    SPA session does - on the stage before's job (on the batch job's own input it started a round on other particles
    first). None while the stage before has no job: made at a tick once it has (_t_stage)."""
    if j.params.get("live") or j.status in ("queued", "waiting", "running"):
        return j
    spec = ls._spec(j.type)
    ins = {i.name: j.params.get(i.name) for i in spec.inputs}
    up = d["stages"][STAGES[STAGES.index(stage) - 1]].get("job")
    if not up:
        return None
    ins[INPUT[stage]] = int(up)
    st = d["stages"][stage]
    params = dict(live=True, live_paused=st.get("state") == "paused", jobs_per_gpu=share(project), live_share=True,
                  memory_share=memory_share(project), live_from=j.id)
    if stage == "tomo_refine":
        o = st["options"]
        params.update(live_min_particles=int(o.get("min_particles") or 1000), live_grow=float(o.get("grow") or 0.5))
    nj = ls._make(project, j.type, j, None, params=params, **ins)
    ls.event(d, f"{NAMES[stage]}: {nj.name}, a new job like {j.name} ({j.status}: kept as it is)")
    return nj


def _make_live(project: Project, stage: str, j: Job, state: str, d: dict | None = None):
    """A stage's job made one that keeps running for the session (tomo_stream.run / tomo_refine._live_refine): live,
    paused as its stage, the end of the collection, its GPU share; refine: its round thresholds."""
    want = dict(live=True, live_paused=state == "paused")
    if j.status not in ("running", "queued"):
        want.update(live_stop=False)
    if not j.params.get("jobs_per_gpu") or j.params.get("live_share"):
        want.update(jobs_per_gpu=share(project), live_share=True, memory_share=memory_share(project))
    if stage == "tomo_refine" and d is not None:
        o = d["stages"]["tomo_refine"]["options"]
        want.update(live_min_particles=int(o.get("min_particles") or 1000), live_grow=float(o.get("grow") or 0.5))
    upd = {k: v for k, v in want.items() if j.params.get(k) != v}
    if upd:
        project.set_params(j, **upd)


# ---------------------------------------------------------------------------------------------------- tick
class _Tick(ls._Tick):
    """livesession._Tick over the STA stages."""

    def __init__(self, project: Project, log):
        self.p, self.log = project, log
        self.d = load(project)
        self.st = self.d["stages"]
        self.put = {k: {} for k in STAGES}
        self.did, self.sent = [], 0
        self.jobs = project.jobs()
        self.made_room = set()
        self.t0 = time.time()
        self.resumed0 = {k: float(v.get("resumed") or 0) for k, v in self.st.items()}   # (flush: a ▶ since)
        self.plays0 = {k: int(v.get("plays") or 0) for k, v in self.st.items()}

    @property
    def names(self) -> dict:
        return NAMES

    def act(self, k) -> bool:
        s = self.st[k]
        if s["state"] != "running" or not (s["auto"] or bool(s.get("once"))):
            return False
        cur = load(self.p)["stages"][k]
        if cur.get("state") != "running":
            s["state"] = cur.get("state")
            return False
        return True

    def flush(self, always: bool = False):
        if not always and self.sent == len(self.did) and not any(self.put.values()):
            return
        with ls._locked(self.p):
            d = load(self.p)
            for k, fields in self.put.items():
                for f, v in fields.items():
                    if f in ("state", "auto_paused") and fields.get("state") == "paused" and self.played(d, k):
                        continue                 # ▶ pressed since this tick read the file: it stands
                    if f in ("seen_end", "fails", "gave_up") and self.played(d, k):
                        continue                 # (▶ / a job chosen since: what the user saw then stands)
                    if f == "state" and d["stages"][k]["state"] != "running":
                        continue                 # paused / stopped meanwhile: that stands
                    if f == "state" or v is not None or f in ("why", "eta_at", "pending", "error"):
                        d["stages"][k][f] = v
                    elif f in d["stages"][k]:
                        d["stages"][k].pop(f, None)
            for text in self.did[self.sent:]:
                ls.event(d, text)
            d["ticked"] = time.time()
            ls.save(self.p, d)
        self.put = {k: {} for k in STAGES}
        self.sent = len(self.did)

    @contextmanager
    def acting(self, k):
        with ls._locked(self.p):
            yield self.act(k)


def tick(project: Project, log=print) -> list[str]:
    """One look at every running STA stage (livesession.tick for a session of kind sta)."""
    with ls._ticking(project) as mine:
        if not mine:
            return []
        with project.batch():
            return _tick(project, log)


def _tick(project: Project, log) -> list[str]:
    t = _Tick(project, log)
    # Older SPA sessions could leave a cancelled worker marked for resumption after switching to STA.
    if ids := ls._yield_requests(t.jobs[t.jobs["status"] == "cancelled"]):
        from .scheduler import HOLD
        with HOLD, ls._locked(project):
            if kind(project) == KIND:
                for jid in ids:
                    project.set_params(jid, live_yield=False)
    for k in STAGES:
        try:
            (_t_import if k == "tomo_import" else _t_stage)(t, k)
            if t.st[k].get("error"):
                t.set(k, error=None)
        except ls._Halted:                       # stopped / paused while its job was queued (ls._Tick.confirm)
            pass
        except Exception as e:                   # noqa: BLE001 - one stage's trouble must not stop the others
            msg = f"{type(e).__name__}: {e}"
            if t.st[k].get("error") != msg:
                t.note(f"{NAMES[k]}: {msg}")
            t.set(k, error=msg)
        t.flush()
    t.flush(always=True)
    return t.did


def _import_settings(opts: dict):
    from .jobspec import coerce
    from .tomo_io import TomoImportSettings
    return TomoImportSettings(**coerce(TomoImportSettings, dict(opts.get("settings") or {})))


def _t_import(t: _Tick, k: str = "tomo_import"):
    """The import stage: its TomoImport job made once the first tilt series is complete (from the stage's settings),
    then every new complete series appended (tomo_stream.import_new); the collection over after end_after_s without
    one (and none being written)."""
    from . import tomo_stream as tst
    s = t.st[k]
    o = s["options"]
    if s["state"] != "running":
        return
    stable = float(o.get("stable_s") or 60.0)
    missing = float(o.get("missing_s") or 0.0) or None
    imp = t.job(k)
    now = time.time()
    if imp is None:
        st = o.get("settings") or {}
        if not st.get("mdoc"):
            t.why(k, "give the .mdoc folder (the stage's settings: mdoc, frames, apix, dose_per_tilt, ...) or choose a "
                     "TomoImport job", stall=True)
            return
        if not t.act(k):
            t.why(k, None, pending="take in the first complete tilt series")
            return
        sett = _import_settings(o)
        parts, waits = tst.complete_series(sett, set(), stable, missing)
        t.set(k, waiting=waits or None)
        if not parts:
            t.why(k, "waiting for the first complete tilt series" + (f" ({len(waits)} being written)" if waits else
                                                                     ": no .mdoc yet"))
            return
        j = tst.new_import_job(t.p, sett, stable, missing)
        if j is None:
            return
        t.use(k, j)
        t.set(k, last_new=now, over=None, started=s.get("started") or now, once=False)   # (one ▶ = one import)
        t.note(f"{NAMES[k]}: {j.name} with {len(parts)} tilt series")
        t.why(k, None)
        return
    acting = t.act(k)
    if acting:
        r = tst.import_new(t.p, imp, stable, missing, log=lambda m: None)
        if s.get("once"):                        # (one ▶ = one import, as the first series': not auto from then on)
            t.set(k, once=False)
    else:                                        # (auto off: complete series wait for ▶ / once - and count as not
        r = tst.import_new(t.p, imp, stable, missing, log=lambda m: None, dry=True)   # taken: no end meanwhile)
        ready = r["added"] + r.get("grown", [])
        r = dict(added=[], grown=[], waiting=dict(r["waiting"], **{n: "complete: taken in on ▶" for n in ready}))
        t.why(k, None, pending=f"take in {len(ready)} complete tilt series" if ready else None)
    t.set(k, waiting=r["waiting"] or None)
    if r["added"] or r.get("grown"):
        t.set(k, last_new=now, over=None)
    if r["added"]:
        t.note(f"{NAMES[k]}: {', '.join(r['added'])}")
    if r.get("grown"):
        t.note(f"{NAMES[k]}: {', '.join(r['grown'])} grew after a pause - taken in again, every stage does it again")
    last = float(s.get("last_new") or s.get("assigned") or now)
    end = float(o.get("end_after_s") or 0)
    if end > 0 and not r["waiting"] and now - last > end and not s.get("over"):
        t.set(k, over=now)
        t.note(f"{NAMES[k]}: no new tilt series for {ls._ago(now - last)} - the collection is over; every stage ends "
               "once it has done everything, refine makes a final round")
    if acting:
        t.why(k, None if not r["waiting"] else f"{len(r['waiting'])} tilt series being written")


def _series_done(project: Project, j: Job | None) -> int:
    """Tilt series a tomo job holds now (its tilt_series.json; TomoImport: all it took in)."""
    if j is None:
        return 0
    try:
        with open(os.path.join(j.path, "tilt_series.json"), encoding="utf-8") as f:
            return len(json.load(f).get("series") or [])
    except (OSError, ValueError):
        return 0


def _default(k: str, field: str):
    from dataclasses import fields
    spec = ls._spec(TYPES[k][0])
    return next((f.default for f in fields(spec.settings) if f.name == field), None)


def _reference_given(project: Project, j: Job | None, settings: dict) -> bool:
    if j is not None:
        return bool(j.params.get("reference_map") or j.params.get("reference"))
    return bool(settings.get("reference_map") or settings.get("reference"))


def _t_stage(t: _Tick, k: str):
    """A stage after import: its job made (none chosen) on the stage before's job, made live; queued again when it
    is not running and the collection is not over with everything done; a failure retried (transient, MAX_RETRIES)."""
    s = t.st[k]
    prev = STAGES[STAGES.index(k) - 1]
    up = t.job(prev)
    j = t.job(k)
    over = bool(t.st["tomo_import"].get("over"))
    if j is None:
        if s["state"] != "running":
            t.why(k, None)
            return
        if up is None:
            t.why(k, f"waiting for the {NAMES[prev]} stage's job")
            return
        st = dict(s["options"].get("settings") or {})
        if k == "tomo_refine":
            ref = st.pop("reference", None)
            if not _reference_given(t.p, None, dict(st, reference=ref)):
                t.why(k, "give your reference (settings: reference_map, a map file) and symmetry (sym), or choose a "
                         "TomoRefine3D job made with them - the session neither makes nor guesses either", stall=True)
                return
            if _series_done(t.p, up) == 0:
                t.why(k, f"waiting for {up.name}'s first particles")
                return
        else:
            ref = None
        if k == "tomo_pick" and str(st.get("mode") or _default(k, "mode")) == "template" and not st.get("reference"):
            t.why(k, "choose how to pick (settings: mode spheres / blob with its sizes, or template with your map as "
                     "reference), or choose a TomoPick job made with them", stall=True)
            return
        if not t.act(k):
            t.why(k, None, pending=f"make a {TYPES[k][0]} job on {up.name}")
            return
        params = dict(live=True, jobs_per_gpu=share(t.p), live_share=True, memory_share=memory_share(t.p))
        if k == "tomo_refine":
            params.update(live_min_particles=int(s["options"].get("min_particles") or 1000),
                          live_grow=float(s["options"].get("grow") or 0.5))
        ins = {INPUT[k]: up.id}
        if k == "tomo_refine" and ref:
            ins["reference"] = ref
        j = ls._make(t.p, TYPES[k][0], None, st, params=params, **ins)
        t.use(k, j)
        t.note(f"{NAMES[k]}: {j.name} on {up.name} (live)")
        t.why(k, None)
        return
    if up is not None and int(j.params.get(INPUT[k]) or 0) != up.id:
        _rewire(t, k, j, up)
        return
    if not j.params.get("live") and j.status not in ("queued", "waiting", "running"):
        if up is None:                           # (a batch job that has run: a new job like it, on the job before)
            t.why(k, f"waiting for the {NAMES[prev]} stage's job: a new job like {j.name} is made on it")
            return
        with t.acting(k) as ok:                  # (a batch job that has run, put in live.json by hand: never revived)
            if not ok:
                t.why(k, None, pending=f"make a {j.type} job like {j.name} (live)")
                return
            nj = _fresh(t.p, k, j, t.d)
        t.use(k, nj)
        t.note(f"{NAMES[k]}: {nj.name}, a new job like {j.name} ({j.status}: kept as it is)")
        t.why(k, None)
        return
    _make_live(t.p, k, j, s["state"], t.d)
    j = t.p.job(j.id)
    if j.status in ("running", "queued", "waiting"):
        if bool(j.params.get("live_end")) != over:
            t.p.set_params(j, live_end=over)
        if j.status == "running" and ls._ran(j):
            t.set(k, fails=None, gave_up=None)
        t.why(k, None)
        return
    if s["state"] != "running":
        t.why(k, None)
        return
    if ls._user_stopped(t.p, j, s):
        t.set(k, state="paused", auto_paused=True)
        t.note(f"{NAMES[k]}: {j.name} was stopped on its page - the stage is paused (▶ resumes it)")
        return
    up_done = up is None or up.status in ("finished", "deleted")
    if j.status == "finished" and over and up_done and not _behind(t.p, k, j, up) and (
            _refine_caught_up(t.p, j, up) if k == "tomo_refine" else _series_done(t.p, j) >= _series_done(t.p, up)):
        # (a refinement holds no tilt_series.json: compared by series it was started again every tick, for ever)
        t.why(k, None)
        return
    fails = _retry(t, k, j)
    if fails is None:
        t.why(k, None)
        return
    with t.acting(k) as ok:
        if not ok:
            t.why(k, None, pending=f"start {j.name} again (live)")
            return
        t.p.set_status(j, "queued")
        t.p.set_params(t.p.job(j.id), live=True, live_end=over, live_stop=False)
    t.set(k, fails=fails or None)
    t.note(f"{NAMES[k]}: {j.name} started again (live)")
    t.why(k, None)


def _rewire(t: _Tick, k: str, j: Job, up: Job):
    """The stage before has another job than the one this stage's job reads (the user gave it a new one, e.g. a
    TomoPick with a threshold of their own): a new job like this one (its settings, the stage's settings over them,
    its reference) on the new job, live, takes the stage, and the old one stops (what it made is kept) - the next
    stage then follows the same way. A refinement starts again from its reference: rounds on other particles."""
    old = int(j.params.get(INPUT[k]) or 0)
    if not t.act(k):
        t.why(k, f"{j.name} takes job {old:03d}, not the {NAMES[STAGES[STAGES.index(k) - 1]]} stage's {up.name}",
              pending=f"make a {j.type} job like {j.name} on {up.name}")
        return
    st = dict(t.st[k]["options"].get("settings") or {})
    st.pop("reference", None)
    params = dict(live=True, jobs_per_gpu=share(t.p), live_share=True, memory_share=memory_share(t.p))
    if k == "tomo_refine":
        o = t.st[k]["options"]
        params.update(live_min_particles=int(o.get("min_particles") or 1000), live_grow=float(o.get("grow") or 0.5))
    ins = {INPUT[k]: up.id}
    if k == "tomo_refine" and j.params.get("reference"):
        ins["reference"] = j.params.get("reference")
    new = ls._make(t.p, j.type, j, st, params=params, **ins)
    ls._retire(t.p, j.id)
    t.use(k, new)
    t.set(k, assigned=time.time(), seen_end=[int(new.id), ls._end_stamp(new)], fails=None, gave_up=None)
    t.note(f"{NAMES[k]}: {new.name} on {up.name} (the {NAMES[STAGES[STAGES.index(k) - 1]]} stage's job changed; "
           f"{j.name} stopped)")
    t.why(k, None)


def _behind(project: Project, k: str, j: Job, up: Job | None) -> bool:
    """The stage before's output changed after j last used it - a threshold applied on the pick job once the
    collection was over (pickthreshold re-flags it in place and writes its tilt_series.json): j runs again (its
    extraction re-cuts the series whose picks changed; the refinement makes a new final round). By the input's stamp
    j recorded (tomo_stream.run: live.input_stamp; a refinement round: input_stamp); a job without one: never."""
    from .tomo_stream import _stamp
    now = _stamp(project, up)
    if now is None:
        return False
    lv = project.summary_of(j).get("live") or {}
    if k == "tomo_refine":
        h = lv.get("history") or []
        had = h[-1].get("input_stamp") if h else None
    else:
        had = lv.get("input_stamp")
    return had is not None and list(had) != list(now)


def _refine_caught_up(project: Project, j: Job, ex: Job | None) -> bool:
    """The refinement's last round took every particle the extraction holds."""
    from .tomo_refine import _extracted
    lv = project.summary_of(j).get("live") or {}
    h = [r for r in lv.get("history") or [] if not r.get("error")]       # (a failed round took nothing)
    if lv.get("gave_up_at"):                     # (its final round failed LIVE_MAX_RETRIES times: done with it)
        return True
    return ex is None or (bool(h) and int(h[-1].get("extracted") or 0) >= _extracted(project, ex))


def _retry(t: _Tick, k: str, j: Job) -> int | None:
    """livesession._retry for an STA stage: the failure count with this one, or None when it is not started again."""
    s = t.st[k]
    if j.status != "failed" or ls._never_ran(t.p, j) or not ls._ended_since(t.p, j, s):
        return int(s.get("fails") or 0)
    err = t.p.summary_of(j).get("error") or "failed"
    fails = int(s.get("fails") or 0) + 1
    if not ls._transient(err):
        msg = (f"{j.name} failed: {err} - not started again (it would fail the same way): change what it says, or "
               "choose another job for the stage, then ▶")
    elif fails > MAX_RETRIES:
        msg = f"{j.name} failed {fails} times in a row, not started again: {err} (fix it, then ▶ to retry)"
    else:
        return fails
    if s.get("gave_up") != msg:
        t.set(k, gave_up=msg)
        t.note(f"{NAMES[k]}: {j.name} failed - not started again" + ("" if ls._transient(err) else f" ({err})"))
    return None


# ---------------------------------------------------------------------------------------------------- status
def _best_compare(lv: dict):
    """The best round's resolution in the rounds' one fixed mask (tomo_refine._live_score: unmasked unless the job
    names a mask) - the number the rounds are ranked by; each round's own masked resolution is not comparable."""
    for r in lv.get("history") or []:
        if r.get("round") == lv.get("best_round"):
            return r.get("compare_a")
    return None


def _count(project: Project, k: str, j: Job | None) -> dict:
    if j is None:
        return {}
    s = project.summary_of(j)
    if k == "tomo_refine":
        lv = s.get("live") or {}
        return dict(done=s.get("resolution_solvent_mask_a") or s.get("resolution_a"), unit="Å",
                    particles=s.get("particles"), rounds=lv.get("rounds"), best_round=lv.get("best_round"),
                    compare_a=_best_compare(lv))
    out = dict(done=_series_done(project, j), unit="tilt series")
    if k == "tomo_pick":
        out["picks"] = s.get("picks")
    if k == "tomo_extract":
        out["particles"] = s.get("particles")
        h = s.get("halves")
        if h and len(h) == 2 and sum(h):
            from .tomo_extract import HALF_WARN_RATIO
            out["halves"] = h
            if min(h) < HALF_WARN_RATIO * max(h):
                out["warn"] = next((w for w in s.get("warnings") or [] if w.startswith("half sets")),
                                   f"half sets {h[0]:,} / {h[1]:,} particles - unequal")
    if k == "tomo_import":
        out["tilts"] = s.get("tilts")
    return out


def _per_series_s(project: Project, j: Job | None) -> float | None:
    """Median seconds a tomo job took per tilt series (its summary's series records), for the cards' ETA."""
    if j is None:
        return None
    sm = project.summary_of(j)
    xs = [float(x["seconds"]) for x in (sm.get("series") or []) if isinstance(x, dict) and x.get("seconds")]
    if not xs and sm.get("seconds") and _series_done(project, j):
        xs = [float(sm["seconds"]) / _series_done(project, j)]
    if not xs:
        return None
    xs.sort()
    return xs[len(xs) // 2]


def _live_text(k: str, lv: dict, j: Job) -> str:
    st = lv.get("state")
    if j.params.get("live_paused") or st == "paused":
        return "paused: takes no new tilt series (▶ goes on where it was)"
    if st == "slot":
        return (f"waiting for a GPU slot: {int(lv.get('slot_n') or 2)} of the session's jobs compute on a GPU at once, "
                "the others wait")
    if k == "tomo_refine":
        if st == "refining":
            return f"refining round {lv.get('round')} on {int(lv.get('extracted') or 0):,} particles"
        if st == "waiting_particles":
            return f"waiting for {int(lv.get('need') or 0):,} particles ({int(lv.get('extracted') or 0):,} so far)"
        if st == "retrying":
            h = lv.get("history") or []
            err = (h[-1].get("error") if h else "") or "failed"
            return f"round {len(h)} failed ({err[:120]}): tried again in {int(lv.get('retry_in') or 0)} s"
        return (f"waiting for {int(lv.get('need') or 0):,} particles for the next round" if lv.get("need") else
                "running: a new round as particles come")
    if st == "working":
        return "working on the new tilt series"
    if st == "ending":
        return "the collection is over: it ends once it has done what came"
    if st == "waiting":
        return "caught up - waiting for new tilt series"
    return "running"


def status(project: Project) -> dict:
    with project.batch():
        return _status(project)


def _status(project: Project) -> dict:
    from .jobspec import key_of
    from .jobs import registry
    d = load(project)
    jobs = project.jobs()
    now = time.time()
    out, prev_done = [], None
    for k in STAGES:
        s = d["stages"][k]
        j = _stage_job(project, s)
        c = _count(project, k, j)
        row = dict(stage=k, name=NAMES[k], types=list(TYPES[k]), state=s["state"], auto=s["auto"],
                   options=s["options"], help={o: HELP.get(o, "") for o in s["options"]},
                   job=j.name if j else None, job_type=j.type if j else None, job_status=j.status if j else None,
                   key=None, why=s.get("why"), eta_s=None, pending=s.get("pending") if not s["auto"] else None,
                   error=s.get("error"), stall=s.get("gave_up") or (s.get("stall") if s["state"] == "running" else None),
                   **c)
        if j is not None:
            js = project.summary_of(j)
            row["key"] = key_of(j.type, js, registry())
            if j.params.get("live"):
                lv = js.get("live") or {}
                row["live"] = dict(state=lv.get("state") if j.status == "running" else j.status,
                                   round=lv.get("rounds"), since_s=lv.get("since") and now - lv["since"],
                                   paused=bool(j.params.get("live_paused")), ending=bool(j.params.get("live_end")))
                if j.status == "running" and not row["why"]:
                    row["why"] = _live_text(k, lv, j)
                if lv.get("error") and j.status == "running":
                    row["why"] = f"{row['why'] or ''} - last pass: {lv['error']}".strip(" -")
            stall, err = ls._job_state(project, j, jobs)
            row["stall"] = row["stall"] or stall
            if err and j.status == "failed":
                row["error"] = err
                row["log_tail"] = ls._tail(j)
            elif err and j.status == "cancelled":
                row["why"] = row["why"] or err
        if k not in ("tomo_import", "tomo_refine") and prev_done is not None and c:
            row["waiting"] = max(0, int(prev_done) - int(c.get("done") or 0))
            per = _per_series_s(project, j)
            if row["waiting"] and per:
                row["eta_s"] = round(row["waiting"] * per, 0)
        if k == "tomo_import":
            row["waiting_series"] = s.get("waiting") or {}
            row["over"] = bool(s.get("over"))
        out.append(row)
        prev_done = c.get("done") if k != "tomo_extract" else None
    try:
        disk = shutil.disk_usage(project.root).free / 1e9
    except OSError:
        disk = None
    return dict(kind=KIND, kind_rev=int(d.get("kind_rev") or 0), stages=out, events=d["events"][:40],
                series=_series_stats(project, d, now),
                disk_free_gb=disk, low_disk=disk is not None and disk < ls.LOW_DISK_GB,
                ticked_s=None if not d.get("ticked") else now - d["ticked"],
                tick_error=ls.tick_error(project.root, now),
                running=any(d["stages"][k]["state"] == "running" for k in STAGES))


def _series_stats(project: Project, d: dict, now: float) -> dict:
    """The page's header: tilt series taken in, tilts per series, being written, the last tomogram, the map now."""
    st = d["stages"]
    out = dict(total=0, tilts_per_series=None, last_s=None, being_written=len(st["tomo_import"].get("waiting") or {}),
               over=bool(st["tomo_import"].get("over")), last_tomogram=None, map=None)
    imp = _stage_job(project, st["tomo_import"])
    if imp is not None:
        sm = project.summary_of(imp)
        out["total"] = int(sm.get("tilt_series") or 0)
        if out["total"]:
            out["tilts_per_series"] = round(float(sm.get("tilts") or 0) / out["total"], 1)
        if st["tomo_import"].get("last_new"):
            out["last_s"] = now - float(st["tomo_import"]["last_new"])
    rec = _stage_job(project, st["tomo_reconstruct"])
    if rec is not None:
        try:
            with open(os.path.join(rec.path, "tilt_series.json"), encoding="utf-8") as f:
                ser = [x for x in json.load(f).get("series") or [] if x.get("tomogram")]
            if ser:
                out["last_tomogram"] = dict(name=ser[-1]["name"], job=rec.name, tomograms=len(ser))
        except (OSError, ValueError):
            pass
    ref = _stage_job(project, st["tomo_refine"])
    if ref is not None:
        sm = project.summary_of(ref)
        lv = sm.get("live") or {}
        if sm.get("resolution_a") or sm.get("resolution_solvent_mask_a"):
            out["map"] = dict(job=ref.name, resolution_a=sm.get("resolution_solvent_mask_a") or sm.get("resolution_a"),
                              particles=sm.get("particles"), round=lv.get("best_round"), rounds=lv.get("rounds"),
                              compare_a=_best_compare(lv))
    return out
