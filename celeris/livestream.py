# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Changing a running stream of a Live session (live-nodes-plan.md step B): the motion, pick or extract stage's job
given new settings while it runs. Two ways, asked once on Save:

- "new" - new items from now on: the same job takes the settings from its next item; the items it has done keep
  theirs (the job's params live_revisions record where each change began). A running job is stopped and goes on as
  itself (live_restart, the session's own stop: its process read its settings when it started).
- "again" - every item again: a new job with the settings does every item so far in the background, then follows the
  new ones (the stage's catchup); the old job keeps feeding the line until the new one has caught up with it, then
  the stage switches to it once (tick): after a motion switch the pick stage's pickers start again on the new
  micrographs (Extract follows its picker, _rewire_extract), after an extract switch the 2D rounds start on the new
  particles.

The default follows what the setting does (AGAIN): a setting that changes every item (the dose, the pixel size, the
template, the box) asks every item again; one that leaves the items done usable (patches, CTF search range) new items
from now on. A picker's threshold and limits are no question: every micrograph is cut again from its stored scores
(livesession.set_pick_limits). Round jobs (2D, refinement, nodes) take changed settings at their next round."""
from __future__ import annotations

import json
import time
from dataclasses import asdict

from . import jobrules
from .project import Job, Project

STAGES = ("motion", "pick", "extract")
# settings whose change alters every item: every item again by default
AGAIN = {
    "MotionCtf": {"apix", "dose_total", "bin", "gain", "gain_movies", "gain_base", "kv", "cs_mm", "amp_contrast",
                  "flip_y", "mode", "eer_grouping", "eer_upsampling", "first_frame", "last_frame", "stain"},
    "Pick": {"diameter_a", "dark", "blob_shape", "diameter_max_a", "templates", "template_classes", "template_file",
             "template_ctf", "n_projections", "angle_step", "pick_on", "membrane", "membrane_bilayer_a",
             "membrane_offset_a", "filament_width_a", "filament_step_a"},
    "TemplateMatch": {"template", "template_class", "template_file", "sym", "diameter_a", "res_a", "angle_step",
                      "psi_step", "defocus_range_a", "defocus_step_a", "mode", "bfactor", "template_box_a", "dark",
                      "membrane"},
    "DeepPick": {"diameter_a", "network", "start", "steps", "loss", "train_micrographs", "retrain_route",
                 "expected_per_micrograph", "seed", "multiscale", "dark", "pick_on"},
    "Extract": {"particle_a", "raw_box", "box_px", "box_res_a", "dark", "refocus", "recenter", "junk_mask",
                "membrane_subtract", "select", "dtype", "particle_format"},
}
# settings that change an item's geometry (pixel size, orientation, box): every item again only - old and new items
# could not be used together (one particle stack, one box; one micrograph frame for the picks)
# (and settings read once for the whole job: the CTF model of the micrographs, the refocused images)
# (and settings read for the whole job later - Polish reads dose_total and the frame window from the MotionCtf job for
# every movie it revisits - or that change what an item is: its contrast, its picking method, its particle selection)
ONLY_AGAIN = {"MotionCtf": {"apix", "bin", "flip_y", "eer_upsampling", "ctf", "kv", "cs_mm", "amp_contrast",
                            "dose_total", "first_frame", "last_frame", "eer_grouping", "gain", "gain_movies",
                            "gain_base", "phase_shift", "stain"},
              "Pick": AGAIN["Pick"],
              "TemplateMatch": {"template", "template_class", "template_file", "sym", "diameter_a", "dark", "membrane",
                                "mode", "template_box_a"},
              "DeepPick": {"diameter_a", "network", "dark", "pick_on"},
              "Extract": {"particle_a", "raw_box", "box_px", "box_res_a", "refocus", "dark", "select", "recenter",
                          "membrane_subtract"}}
RECUT = {"Pick": {"threshold", "max_std", "max_mean"}, "DeepPick": {"threshold", "max_std", "max_mean"}}
# inputs a catch-up job is made without when one of these settings is set (the rule book's)
DROPPED_BY = jobrules.CATCHUP_DROPPED_BY
WHY = {"MotionCtf": "it sets how every movie is aligned, weighted or corrected, so old and new micrographs would not "
                    "match",
       "Pick": "picks from the two settings differ in place and size",
       "TemplateMatch": "picks from two searches differ in place and pose",
       "DeepPick": "picks from two networks differ in place and score",
       "Extract": "the particles' box or images change, so old and new particles would not match"}
ITEM_S = dict(MotionCtf=6.0, Pick=1.0, TemplateMatch=12.0, DeepPick=1.5, Extract=0.5)   # (no measure yet: a guess,
# but TemplateMatch: the default search's median over ten data sets, 2.7 - 28 s per micrograph on an RTX 4500 Ada)
NOUN = dict(motion="movie", pick="micrograph", extract="micrograph")


def _job(project: Project, d: dict, stage: str) -> Job:
    from . import livesession as L
    if stage not in STAGES:
        raise ValueError(f"only a stream's settings are applied so ({', '.join(STAGES)}); a round job takes them at "
                         "its next round")
    j = L._stage_job(project, d["stages"][stage])
    if j is None:
        raise ValueError(f"the {L.NAMES[stage]} stage has no job")
    if j.type not in AGAIN:
        raise ValueError(f"{j.name}: a {j.type} job is not changed while it runs")
    return j


def _same(a, b) -> bool:
    """Equal as stored: a tuple setting comes back from the catalog as a list, a whole number as an int or a float."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _pickers_fit(project: Project, mic_apix: float) -> None:
    """The pick stage's pickers (its job and the extra ones) see their particle on micrographs of mic_apix A/px."""
    from . import livesession as L
    from .pipeline_jobs import MIN_DIAMETER_PX
    st = L.load(project)["stages"]["pick"]
    for i in [st.get("job"), *((st.get("options") or {}).get("also") or [])]:
        try:
            pk = project.job(int(i))
        except (KeyError, ValueError, LookupError, TypeError):
            continue
        f = float(pk.params.get("filament_width_a") or 0)
        d = f if f > 0 else float(pk.params.get("diameter_a") or 0)
        if d > 0 and d < MIN_DIAMETER_PX * mic_apix:
            raise ValueError(f"{pk.name} picks {d:g} A particles: {d / mic_apix:.1f} pixels across on micrographs of "
                             f"{mic_apix:.3g} A/px - change its particle size first")


def checked(project: Project, j: Job, ch: dict) -> None:
    """The checks a job's settings get when it is made or changed while queued (scheduler.change_settings), on the
    job's settings with ch applied: a combination no job runs with is refused now, not found when the job starts
    again. A setting pointed at another job (a network, templates) is a change of the job's inputs, as in edit_job:
    preview offers only every item again for it (a new job, made and checked as at make)."""
    from dataclasses import replace

    from .jobspec import coerce, settings_of, when_refusal
    from .livesession import _spec
    if not ch:
        return
    spec = _spec(j.type)
    old = settings_of(j, spec.settings)
    pend = (j.params.get("live_new_settings") or {}).get("values") or {}   # (a change still waiting: both together)
    new = replace(old, **coerce(spec.settings, dict(pend, **{k: v[1] for k, v in ch.items()})))
    if why := when_refusal(j.type, new):
        raise ValueError(f"{j.type}: {why}")
    if j.type == "MotionCtf" and {"apix", "bin"} & set(ch):    # (the stage's pickers start again on the new
        _pickers_fit(project, float(new.apix) * max(float(new.bin), 1.0))   # micrographs: refused there, half switched)
    from .scheduler import _settings_checks          # (make's refusals that read the settings: a diameter the
    _settings_checks(project, j, j.type, new)        # micrographs cannot hold, a MotionCtf's frame window, ...)


def moved(project: Project, j: Job, ch: dict) -> dict:
    """The settings of a change (changed()) pointed at another job: scheduler.moved_between, edit_job's rule."""
    from types import SimpleNamespace

    from .scheduler import moved_between
    return moved_between(project, j.type, SimpleNamespace(**{k: v[0] for k, v in ch.items()}),
                         {k: v[1] for k, v in ch.items()})


def changed(project: Project, j: Job, settings: dict) -> dict:
    """{setting: [now, new]} of what differs (the new values checked as the form's: jobspec.coerce); now = the job's
    settings with a change still waiting for it to stop (live_new_settings) - that is what it would run with."""
    from .jobspec import coerce, settings_of
    from .livesession import _spec
    spec = _spec(j.type)
    cur = dict(asdict(settings_of(j, spec.settings)), **((j.params.get("live_new_settings") or {}).get("values") or {}))
    want = coerce(spec.settings, dict(cur, **(settings or {})))
    return {k: [cur.get(k), v] for k, v in want.items() if k in (settings or {}) and not _same(cur.get(k), v)}


def _done(project: Project, j: Job) -> int:
    from .pipeline import _done_ids
    try:
        return len(_done_ids(project, j))
    except Exception:                                # noqa: BLE001 - (an input gone: nothing to count)
        return 0


def cost(project: Project, j: Job, n: int) -> dict:
    """Doing n items again: seconds per item as the job measured it (its live summary item_s), else a guess per type;
    GPU minutes and the wall time on the GPUs the session may use."""
    from .livequota import narrow
    from .scheduler import queue_gpus
    lv = project.summary_of(j).get("live") or {}
    s = float(lv.get("item_s") or 0)
    measured = s > 0
    s = s if measured else ITEM_S.get(j.type, 2.0)
    try:
        mine, _ = narrow(project, j, queue_gpus())
        g = max(1, len(mine or ()))
    except Exception:                                # noqa: BLE001 - (no GPU listing here)
        g = 1
    return dict(items=n, s_per_item=round(s, 2), measured=measured, gpu_min=round(n * s / 60, 1),
                wall_min=round(n * s / 60 / g, 1), gpus=g)


def preview(project: Project, stage: str, settings: dict) -> dict:
    """What Save would ask (the Live page's dialog): changed, ask (False: nothing to ask - no change, or a picker's
    threshold / limits, cut again from stored scores), default ("again" / "new"), why, done (items done so far),
    cost of every item again."""
    from . import livesession as L
    d = L.load(project)
    j = _job(project, d, stage)
    ch = changed(project, j, settings)
    out = dict(stage=stage, job=j.id, name=j.name, type=j.type, status=j.status, changed=ch, ask=False,
               default=None, why="", done=0, noun=NOUN[stage], catchup=d["stages"][stage].get("catchup"))
    if not ch:
        return out
    if out["catchup"] and not set(ch) <= RECUT.get(j.type, set()):   # one change at a time: a second one while the
        try:                                                           # first is caught up with raced its switch
            c = project.job(int(out["catchup"]))
            left = d["stages"][stage].get("catchup_left")
            out.update(ask=True, busy=f"{c.name} is still doing every {NOUN[stage]} again with the last change"
                       + (f" ({int(left):,} left)" if left is not None else "") + ": change the settings again once "
                       f"the stage has switched to it, or cancel {c.name} on its page first")
            return out
        except (KeyError, ValueError, LookupError):
            pass
    if set(ch) <= RECUT.get(j.type, set()):
        out.update(recut=True, why="every micrograph is cut again from its stored scores, without picking again")
        return out
    refs = moved(project, j, ch)                 # (another job as templates, a network: new inputs - a new job)
    again = sorted(k for k in ch if k in AGAIN[j.type] or k in refs)
    only = sorted(k for k in ch if k in ONLY_AGAIN.get(j.type, ()))
    n = _done(project, j)
    no_new = None
    if refs:
        no_new = f"{', '.join(refs)} set to another job change{'s' if len(refs) == 1 else ''} the job's inputs: a " \
                 f"new job does every {NOUN[stage]} with {'it' if len(refs) == 1 else 'them'}"
    elif only:
        no_new = f"{', '.join(only)} change{'s' if len(only) == 1 else ''} every item's geometry: old and new items " \
                 "could not be used together"
    elif j.status == "running" and not L._local(j):
        no_new = "it runs on a cluster lane, which takes new settings only when it starts: do every item again"
    out.update(ask=True, default="again" if again else "new", again_keys=again, done=n, cost=cost(project, j, n),
               why=(no_new if refs and not set(again) - set(refs) else WHY[j.type]) if again
               else "the items done so far stay usable", no_new=no_new)
    return out


def apply(project: Project, stage: str, settings: dict, how: str) -> dict:
    """Save: how "new" (from the next item on, the same job) or "again" (a new job does every item, then the stage
    switches to it); a picker's threshold / limits go through set_pick_limits whatever how says."""
    from . import livesession as L
    from .livequota import making
    if how not in ("new", "again"):
        raise ValueError('how must be "new" (new items from now on) or "again" (every item again)')
    pv = preview(project, stage, settings)
    if not pv["changed"]:
        return dict(pv, applied=None)
    j = project.job(pv["job"])
    if pv.get("recut"):
        new = {k: v[1] for k, v in pv["changed"].items()}
        L._pick_catchup(project, L.load(project)["stages"]["pick"], j)     # (its refusal before anything is written)
        _unpend(project, j, new)                 # (a limit also waiting in a from-now-on change: this one wins)
        r = L.set_pick_limits(project, threshold=new.get("threshold", "same"), max_std=new.get("max_std"),
                              max_mean=new.get("max_mean"), apply="new")     # (its catch-up job's too)
        return dict(pv, applied="recut", result=r)
    if pv.get("busy"):
        raise ValueError(f"not now: {pv['busy']}")
    checked(project, project.job(pv["job"]), pv["changed"])
    new = {k: v[1] for k, v in pv["changed"].items()}
    if how == "again":                           # (a change still waiting for the job to stop: the new job has it too)
        new = dict((j.params.get("live_new_settings") or {}).get("values") or {}, **new)
    if how == "new" and pv.get("no_new"):
        raise ValueError(f"not from now on: {pv['no_new']}")
    with making("spa"):
        out = dict(pv, applied=how, **(_from_now_on if how == "new" else _every_item_again)(project, stage, j, new, pv))
    from . import audit                                  # (who changed a running stream, how, and from which item)
    audit.record(project, "live.stream_changed", j, stage=stage, how=how, changed=pv["changed"], at_item=pv["done"],
                 catchup=out.get("catchup"))
    return out


def _from_now_on(project: Project, stage: str, j: Job, new: dict, pv: dict) -> dict:
    """A job not running takes the settings at once; a running one is stopped first and takes them when the session
    queues it again (take_new_settings) - written while its process ran, they could be written back by it (it holds
    its old settings), and the item they start at is counted once it has stopped."""
    from . import livesession as L
    from .scheduler import HOLD, stop
    what = ", ".join(f"{k} {a} → {b}" for k, (a, b) in pv["changed"].items())
    with HOLD:                                       # (a queued job is not started between the check and the write)
        j = project.job(j.id)
        checked(project, j, pv["changed"])           # (again, on what is pending now: two changes at once each
        was = j.params.get("live_new_settings") or {}  # passed alone and made one no job runs with together)
        ch = dict(was.get("changed") or {})
        for k, (a, b) in pv["changed"].items():
            ch[k] = [ch[k][0] if k in ch else a, b]
        ch = {k: v for k, v in ch.items() if not _same(v[0], v[1])}  # (set back to what it runs with: no change)
        pend = dict(values=dict(was.get("values") or {}, **new), changed=ch, t=time.time())
        if j.status != "running":
            project.set_params(j, live_new_settings=pend)
            rev = take_new_settings(project, project.job(j.id))
            note = (f"takes {what} from {NOUN[stage]} {rev['at'] + 1:,} on; the {rev['at']:,} done keep their settings"
                    if rev else "keeps its settings (the change waiting for it was set back)")
            restarted = False
        else:
            project.set_params(j, live_new_settings=pend, live_restart=True)
            if was and j.params.get("live_stop"):    # (already stopping for the first change)
                rev, restarted = None, True
            else:
                try:
                    stop(project, j)
                except (ValueError, PermissionError) as e:
                    project.set_params(j, live_restart=False, _remove=("live_new_settings",))
                    raise ValueError(f"{j.name} could not be stopped to take the new settings: {e}") from e
                rev, restarted = None, True
            note = (f"stops and takes {what} when it starts again, from its next {NOUN[stage]} on; the "
                    f"{NOUN[stage]}s done keep their settings")
    with L._locked(project):
        d = L.load(project)
        L.event(d, f"{L.NAMES[stage]}: {j.name} {note}")
        L.save(project, d)
    return dict(revision=rev, restarted=restarted)


def _unpend(project: Project, j: Job, keys) -> None:
    """These settings taken out of a change still waiting for the job to stop (another way set them since)."""
    from .scheduler import HOLD
    with HOLD:                                   # (as _from_now_on writes it: read and written in one turn)
        pend = project.job(j.id).params.get("live_new_settings")
        if not pend or not set(keys) & set(pend.get("values") or {}):
            return
        vals = {k: v for k, v in (pend.get("values") or {}).items() if k not in keys}
        ch = {k: v for k, v in (pend.get("changed") or {}).items() if k not in keys}
        project.set_params(j, live_new_settings=dict(pend, values=vals, changed=ch) if vals else None)


def take_new_settings(project: Project, j: Job) -> dict | None:
    """The settings a stream was given "from now on" (live_new_settings), written while it does not run: its
    live_revisions record the item they start at (its items done now). None when it has none waiting."""
    pend = j.params.get("live_new_settings")
    if not pend:
        return None
    if not pend.get("changed"):                      # (every change set back before it stopped: nothing to record)
        project.set_params(j, live_new_settings=None)
        return None
    rev = dict(at=_done(project, j), t=time.time(), changed=pend.get("changed") or {})
    project.set_params(j, **(pend.get("values") or {}), live_revisions=[*(j.params.get("live_revisions") or []), rev],
                       _remove=("live_new_settings",))
    return rev


def _job_ref(v):
    """A setting's job reference as an input: None for none (0, "0", "", "none")."""
    return None if v in (None, "", 0, "0", "none") else v


def _every_item_again(project: Project, stage: str, j: Job, new: dict, pv: dict) -> dict:
    from . import livesession as L
    from .scheduler import HOLD
    spec = L._spec(j.type)
    was = {i.name: j.params.get(i.name) for i in spec.inputs}
    # a setting that is also an input (TemplateMatch's template) is given as the input: the job makers let the input
    # win; an input another setting excludes (DeepPick's positives beside a trained network) is left out
    drop = DROPPED_BY.get(j.type) or {}
    gone = set(drop.get("inputs", ())) if any(_job_ref(new.get(x)) for x in drop.get("by", ())) else set()
    ins = {k: None if k in gone else _job_ref(new[k]) if k in new else v for k, v in was.items()}
    moved_ins = {k: v for k, v in was.items() if str(v) != str(ins[k])}   # (tick: these differ from the stage's on purpose)
    with HOLD, L._locked(project):                   # (queued and made live before the queue can start it)
        d = L.load(project)
        s = d["stages"][stage]
        old_c = s.get("catchup")
        c = L._make(project, j.type, j, new, params=dict(L._share_params(project, j, "movies", new=True),
                                                         live_catchup_of=j.id, live_catchup_inputs=moved_ins),
                    **ins)
        L._make_live(project, stage, project.job(c.id), s.get("state") or "running")
        c = project.job(c.id)                        # (made live: an Extract binned and renamed - pipeline_jobs.live_box)
        s["catchup"] = c.id
        s["catchup_at"] = time.time()
        s["catchup_need"] = int(pv["done"])          # (items it must have done: a freed input is not "caught up")
        L.event(d, f"{L.NAMES[stage]}: {c.name} does every {NOUN[stage]} again with the new settings "
                   f"({pv['done']:,} so far, about {pv['cost']['gpu_min']:g} GPU-min); {j.name} keeps feeding the "
                   "line until it has caught up, then the stage switches to it")
        L.save(project, d)
    if old_c:                                        # (a catch-up job asked before: this one takes its place)
        L._retire(project, int(old_c), any_job=True)
    return dict(catchup=c.id, catchup_name=c.name)


def waiters(t) -> list:
    """The stages' catch-up jobs queued for a GPU: a continuous 2D or refinement between its rounds gives its GPU to
    one (livesession._yield_to), as to a Live node's round - else on a full card it waited for the end."""
    out = []
    for k in STAGES:
        cid = (t.st.get(k) or {}).get("catchup")
        try:
            c = t.p.job(int(cid)) if cid else None
        except (KeyError, ValueError, LookupError):
            c = None
        if c is not None and c.status == "queued":
            out.append(c)
    return out


def tick(t) -> None:
    """Each stage with a catch-up job: its progress kept (catchup_left), the switch once it is as far as the stage's
    job; a catch-up job that failed or was stopped is dropped (the stage keeps its job)."""
    from . import livesession as L
    from .livetemplates import make_pending_pickers
    from .pipeline import pending
    make_pending_pickers(t)                      # (a template's extra pickers, once the motion stage has a job)
    _owed_switches(t)                            # (a switch a press cut short: finished first)
    now = L.load(t.p)["stages"]                  # (under HOLD: a catch-up asked after this tick read live.json - the
    for k in STAGES:                             # one asked before it retired - is the one to look at, next tick)
        s = t.st.get(k) or {}
        cid = s.get("catchup")
        if str((now.get(k) or {}).get("catchup") or "") != str(cid or ""):
            continue
        if not cid:
            continue
        old = t.job(k)
        try:
            c = t.p.job(int(cid))
        except (KeyError, ValueError, LookupError):
            c = None
        if c is None or old is None or old.id == c.id:
            if c is not None and old is None:       # (the stage's job cleared or deleted: its catch-up goes too)
                L._retire(t.p, c.id, any_job=True)
            t.set(k, catchup=None, catchup_left=None, catchup_need=None)
            continue
        ins = [i.name for i in L._spec(c.type).inputs]
        moved_ins = c.params.get("live_catchup_inputs") or {}     # (inputs it was made to change: the stage job's then)
        if int(c.params.get("live_catchup_of") or 0) != old.id or \
                any(str(old.params.get(i)) != str(moved_ins[i] if i in moved_ins else c.params.get(i)) for i in ins):
            L._retire(t.p, c.id, any_job=True)       # the stage has another job, or its job other inputs, since:
            t.set(k, catchup=None, catchup_left=None, catchup_need=None)                # this one is out of date
            t.note(f"{L.NAMES[k]}: {c.name} stopped - the stage's job is {old.name} now, which it was not made to "
                   "replace")
            continue
        if c.status in ("failed", "cancelled", "deleted"):
            err = str(t.p.summary_of(c).get("error") or c.status)
            t.set(k, catchup=None, catchup_left=None, catchup_need=None)
            t.note(f"{L.NAMES[k]}: {c.name} ended ({err[:160]}) before it had caught up - the stage keeps {old.name}")
            continue
        try:
            from .pipeline import _done_ids          # (the stage job's items first: one it does after this read is
            old_done = {int(i) for i in _done_ids(t.p, old)}   # in the catch-up's input by then - to do, done or
            pc, po = pending(t.p, c), pending(t.p, old)        # left out - never "missing")
        except Exception:                            # noqa: BLE001 - (an input gone meanwhile: the next tick)
            continue
        left = int((pc or {}).get("todo") or 0)
        if left != s.get("catchup_left"):
            t.set(k, catchup_left=left)
        done, need = _done(t.p, c), int(s.get("catchup_need") or 0)
        ids = (pc or {}).get("left_out_ids") or {}
        meant = {int(i) for r in ("gate", "limits") for i in ids.get(r) or []}    # (left out on purpose by the
        try:                                                                        # new settings: caught up)
            missing = old_done - {int(i) for i in _done_ids(t.p, c)} - meant - \
                {int(i) for i in (pc or {}).get("ids") or []}   # (items it will not do: neither done nor to do nor
            #                                                      left out on purpose)
        except Exception:                            # noqa: BLE001 - (an input gone meanwhile: the next tick)
            continue
        if missing and (not left or c.status == "finished"):                     # nothing left it can do, items the stage's job had done that it
            L._retire(t.p, c.id, any_job=True)       # has not, and not left out on purpose: inputs gone since
            #                                          (micrographs freed) - not caught up
            t.set(k, catchup=None, catchup_left=None, catchup_need=None)
            t.note(f"{L.NAMES[k]}: {c.name} could do {done:,} of the {need:,} {NOUN[k]}s {old.name} had done "
                   f"({len(missing):,} are no longer there) - the stage keeps {old.name}")
            continue
        if c.status == "finished" and s.get("state") == "running" and not missing and (done or meant):
            _switch(t, k, old, c)                    # (a batch job - a cluster lane - ended with all done: the stage
            continue                                 # gives its job the items that came since, as any stage job's)
        if s.get("state") != "running" or c.status not in ("running", "queued", "finished") or \
                left > int((po or {}).get("todo") or 0) + 1 or (done == 0 and not meant) or missing or \
                (left and done < need):
            continue
        _switch(t, k, old, c)


def _switch(t, k: str, old: Job, c: Job):
    from . import livesession as L
    if L.load(t.p)["stages"][k].get("state") != "running":   # (paused or stopped while this tick ran: read again
        return                                       # before the old job is retired - the press found by t.use() left
    #                                                  the switch half done: the old job stopped, the pickers / 2D
    #                                                  rounds still on it, and nothing made them follow later)
    L._retire(t.p, old.id)
    t.set(k, catchup=None, catchup_left=None, catchup_need=None, switched=dict(old=old.id, new=c.id, t=time.time()),
          switch_owed=dict(old=old.id, new=c.id))   # (written with the stage's new job: a press found by t.use() -
    t.use(k, c)                                     # _Halted - or a crash before the end leaves the rest to the next
    _switch_rest(t, k, old, c)                      # tick, _owed_switches)


def _switch_rest(t, k: str, old: Job, c: Job):
    """What follows a switch once the stage has its new job: the pickers on the new micrographs (motion), the 2D rounds
    on the new particles (extract); the note."""
    from . import livesession as L
    after = ""
    if k == "motion":
        after = _pickers_on(t, old, c)
    elif k == "extract":
        gone = L._retire_2d(t.p, t.d, old.id)
        after = "; the 2D rounds start on its particles" + (f" ({gone})" if gone else "")
    t.set(k, switch_owed=None)
    t.note(f"{L.NAMES[k]}: {c.name} has caught up - the stage takes it from now on ({old.name} stopped, what it made "
           f"kept){after}")


def _owed_switches(t):
    """A switch cut short after the stage was given its new job (a Pause / Stop found by t.use(), a crash): its rest
    made now, while the stage still has that job; given another job since, nothing is owed."""
    for k in STAGES:
        ow = (t.st.get(k) or {}).get("switch_owed")
        if not ow:
            continue
        if str((t.st.get(k) or {}).get("job")) != str(ow.get("new")):
            t.set(k, switch_owed=None)
            continue
        try:
            old, c = t.p.job(int(ow["old"])), t.p.job(int(ow["new"]))
        except (KeyError, ValueError, LookupError, TypeError):
            t.set(k, switch_owed=None)
            continue
        _switch_rest(t, k, old, c)


def _pickers_on(t, old_mc: Job, mc: Job) -> str:
    """After a motion switch: the pick stage's picker and its extra pickers start again on the new micrographs (the
    same settings, the gate left to the micrograph gate stage, which follows the new job's panel)."""
    from . import livesession as L
    s = t.st["pick"]
    pk = t.job("pick")
    made = []

    def again(j: Job) -> Job:
        over = {"curate": 0} if "curate" in {f for f in L._spec(j.type).settings.__dataclass_fields__} else {}
        ins = {i.name: (mc.id if i.name == "micrographs" else j.params.get(i.name)) for i in L._spec(j.type).inputs}
        n = L._make(t.p, j.type, j, over, params=dict(L._share_params(t.p, j, "movies", new=True),
                                                      **({"live_template": j.params["live_template"]}
                                                         if j.params.get("live_template") else {})), **ins)
        L._retire(t.p, j.id)
        made.append(n.name)
        return n
    held = s.get("state") == "stopped"               # (a stopped Pick stage: its new pickers are made, not left
    #                                                  queued - the queue started one and the stage ran again; ▶
    #                                                  resumes them)

    def hold(n: Job):
        if held:
            from .scheduler import cancel
            try:
                cancel(t.p, t.p.job(n.id))
            except ValueError:
                pass
    newer = None                                     # (the pick stage's own catch-up, made to replace its picker with
    if pk is not None and s.get("catchup"):          # new settings: the new picker takes those - made from the old
        try:                                         # picker, the user's change was lost with the catch-up retired)
            newer = t.p.job(int(s["catchup"]))
        except (KeyError, ValueError, LookupError):
            newer = None
        if newer is not None and (int(newer.params.get("live_catchup_of") or 0) != pk.id or
                                  newer.status in ("failed", "cancelled", "deleted")):
            newer = None
    if pk is not None and int(pk.params.get("micrographs") or 0) == old_mc.id:
        n = again(newer if newer is not None else pk)
        if newer is not None:
            L._retire(t.p, pk.id)
            t.set("pick", catchup=None, catchup_left=None, catchup_need=None)
        t.use("pick", n)
        t.make_live("pick", t.p.job(n.id))
        hold(n)
    also = []
    for i in (s.get("options") or {}).get("also") or []:
        try:
            x = t.p.job(int(i))
        except (KeyError, ValueError, LookupError):
            continue
        if int(x.params.get("micrographs") or 0) == old_mc.id:
            x = again(x)
            hold(x)
        also.append(x.id)
    if also != list((s.get("options") or {}).get("also") or []):
        t.set("pick", options=dict(s.get("options") or {}, also=also))   # (a new dict: set() skips a value equal to
        #                                                                  the tick's own copy)
    return f"; picking starts again on its micrographs ({', '.join(made)})" if made else ""
