# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the micrograph viewers' Denoised switch (web/denoiseui.js, used by the manual picker
web/picker.js and the micrograph panel dash.js stageMicPanel):

    GET  /api/project/denoise/state?job=&stem=   the Denoise job of the viewer's micrographs (its MotionCtf job) and
                                                 where it is - {mc, job: {...} | null, has, last}; `has`: this
                                                 micrograph's denoised picture exists (micraw.png?denoised=1 serves it)
    POST /api/project/denoise/start {job, again?} the Denoise jobs of these micrographs made and queued now - a quick
                                                 pass (denoise.QUICK_SETTINGS, params quick) and the full default job
                                                 (params full_of), both beside a running MotionCtf - or the one there
                                                 is: a queued / running / finished one is returned, never a second
                                                 (make_pair, under the router's lock); a pair half made is completed;
                                                 again: the job the line offers to recover (the full model's when it
                                                 failed / was stopped / cleared) resumed or run again -> {job, made}
    POST /api/project/denoise/want {job, stems}  the micrographs a page shows (on screen, next): the running Denoise
                                                 job denoises them first (denoise.want: a file in its data folder)
    POST /api/project/denoise/cpu {job, stems, viewer, force?}  the micrograph on screen and the next one denoised on
                                                 the CPU with the general network (cpudenoise.py: one worker process
                                                 of the dashboard, at most 2 per viewer, a newer request replacing
                                                 the older) - each only while it has no Denoise job's picture and no
                                                 Denoise job of these micrographs is denoising (gpu_imminent), unless
                                                 force; the state's `cpu` says where it is

A dashboard older than this module answers 404 to the first three: the pages then show no switch (an older one ignored
micraw.png's denoised=1 and sent the raw picture, so the switch could not be told from it). The state is a pure read:
a few small files of the Denoise job (summary.json, progress.json) and one stat for the micrograph shown.
"""
from __future__ import annotations

import json
import os
import threading
import time


def _progress(job) -> dict:
    try:
        with open(os.path.join(job.path, "progress.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def jobs_of(project, mc) -> list:
    """Every Denoise job of a MotionCtf job's micrographs (not deleted), oldest first."""
    rows = project.jobs()
    if not len(rows):
        return []
    out = []
    for r in rows[(rows["type"] == "Denoise") & (rows["status"] != "deleted")].sort_values("id").itertuples():
        j = project.job(int(r.id))
        if int(j.params.get("micrographs") or 0) == mc.id:
            out.append(j)
    return out


def current(project, mc):
    """(the job whose pictures the viewers show - denoise.latest_for -, the job to report): a queued / running one
    before a finished one without pictures, the newest failed / stopped one only when there is nothing else."""
    from .denoise import is_quick, latest_for
    shown = latest_for(project, mc)
    js = jobs_of(project, mc)
    active = [j for j in js if j.status in ("queued", "waiting", "running")]
    if shown is not None and shown.status == "finished" and not (active and active[-1].id > shown.id):
        return shown, shown
    if active:                                       # (the switch's quick pass while it stands in: that one)
        q = [j for j in active if is_quick(j)]
        return shown, q[-1] if q and (shown is None or is_quick(shown)) else active[-1]
    if shown is not None:
        return shown, shown
    done = [j for j in js if j.status == "finished"]
    return shown, (done or js or [None])[-1]


def cleared(job) -> bool:
    """A job whose heavy files a clear moved away (clearing.state 'cleared'): its pictures are not there."""
    from .clearing import state
    return job is not None and state(job) == "cleared"


def make_pair(project, mc) -> tuple:
    """The switch's two jobs of these micrographs (under the router's lock): the existing quick pass (params quick)
    and full job (params full_of) found, whichever is missing made - (quick, full, made). Both marks go into the job's
    first catalog row (project.new_job_params), so a process ending inside queue_job leaves a job that is the
    switch's, never one 'made by hand'. A quick pass is made only while the full job has not finished; nothing when a
    Denoise job of these micrographs not made by the switch exists (made by hand: that one). Two dashboards toggling
    at the same moment may each make one (known limit: the newest full job is shown, and the line says so)."""
    from . import audit
    from . import denoise as dn
    from .project import new_job_params
    from .scheduler import queue_job
    js = jobs_of(project, mc)
    if any(not dn.is_quick(j) and not j.params.get("full_of") for j in js):
        return None, None, False                     # (a job made by hand)
    qs = [j for j in js if dn.is_quick(j)]
    fs = [j for j in js if j.params.get("full_of")]
    q, f = (qs[-1] if qs else None), (fs[-1] if fs else None)
    beside = dict(follow=True) if project.job(mc.id).status == "running" else {}
    made = False
    with audit.making(preset=None):
        if q is None and (f is None or f.status != "finished"):
            with new_job_params(**beside, quick=True):
                q = queue_job(project, "Denoise", {"micrographs": mc.id}, dict(dn.QUICK_SETTINGS), dn.QUICK_LABEL)
            made = True
        if f is None:
            with new_job_params(**beside, full_of=q.id if q is not None else -1):
                f = queue_job(project, "Denoise", {"micrographs": mc.id}, {}, "")
            made = True
    return q, f, made


def fulls(project, mc) -> list:
    """The switch's full jobs of these micrographs (not deleted): one, unless two dashboards made one each."""
    return [j for j in jobs_of(project, mc) if j.params.get("full_of")]


def full_of(project, mc):
    """The newest Denoise job of these micrographs that is not a quick pass (the full model, or one made by hand)."""
    from .denoise import is_quick
    js = [j for j in jobs_of(project, mc) if not is_quick(j)]
    return js[-1] if js else None


def _has(project, dj, stem: str) -> bool:
    """This micrograph's denoised picture exists (a pure read: a missing folder is "not made yet")."""
    if dj is None or not stem:
        return False
    if os.path.exists(os.path.join(dj.data_path, "Preview", stem + ".png")):
        return True
    from .denoise import output_path
    mv = project.movie_by_stem(stem)
    return mv is not None and os.path.exists(output_path(dj, mv))


def picture_jobs(project, mc, js: list | None = None) -> list:
    """The Denoise jobs of these micrographs that may hold pictures (not cleared; ran at least once). js: jobs_of's
    list when the caller has it (one catalog read per request)."""
    return [j for j in (jobs_of(project, mc) if js is None else js)
            if j.status in ("finished", "running", "cancelled", "failed") and not cleared(j)]


def job_picture(project, mc, stem: str, js: list | None = None):
    """The newest Denoise job of these micrographs that has a picture of this micrograph, or None - the one rule the
    state (has / src), the CPU request (skipped) and micraw.png (served before the CPU picture) share where the
    switch's own choice (current / full_of / quick) has none."""
    for j in reversed(picture_jobs(project, mc, js)):
        if _has(project, j, stem):
            return j
    return None


def gpu_imminent(project, mc, js: list | None = None) -> bool:
    """A Denoise job of these micrographs is running in its denoising phase: it takes the micrograph on screen next
    (the want file) and makes it in well under a second on a GPU, so the CPU fallback waits for it. Queued (for a GPU,
    or for training micrographs), starting, loading, training, ended: not imminent (cpudenoise.py)."""
    return any(j.status == "running" and _progress(j).get("stage") == "apply"
               for j in (jobs_of(project, mc) if js is None else js))


def cpu_state(project, mc, stem: str, job_has: bool, js: list | None = None) -> dict:
    """The CPU fallback for the micrograph shown (a pure read: a stat or two, the catalog row, the dashboard's worker
    in memory): has (its fresh CPU picture exists), state (running / queued / failed / ''), est_s, error, advised (it
    is used now: no Denoise job's picture, no CPU picture yet, no Denoise job denoising these micrographs), refused
    (why it cannot be: a cluster node's copy, no network, no or a too coarse pixel, the file gone). Nothing is loaded:
    the network's pixel is a constant (cpudenoise.network_apix)."""
    from . import cpudenoise as cd
    out = dict(has=False, state="", est_s=cd.EST_S, threads=cd.threads())
    if not stem:
        return out
    try:
        row = project.micrograph(mc, stem=stem)
    except KeyError:
        return dict(out, refused="no such micrograph")
    out["has"] = cd.fresh(cd.cache_path(mc, stem), project.abs(row["path"]))
    out["advised"] = not job_has and not out["has"] and not gpu_imminent(project, mc, js)
    why = cd.refusal(project, mc, row)
    if why:
        return dict(out, refused=why)
    w = cd.worker(create=False)
    if w is not None:
        out.update(w.status(cd.cache_path(mc, stem)))
    if out["has"] and out.get("state") == "failed":
        out.pop("error", None)
        out["state"] = ""
    return out


def describe(project, dj, mc) -> dict | None:
    """A Denoise job as the switch tells it: status, phase (queued / starting / waiting / training / denoising /
    finished / failed / cancelled), micrographs done of the MotionCtf job's, time left when known, the held-out gain
    and the error."""
    if dj is None:
        return None
    from .denoise import FINETUNE_TIME_S, DenoiseSettings
    from .jobspec import settings_of
    s = project.summary_of(dj) or {}
    st = dj.status
    from .denoise import is_quick
    out = dict(name=dj.name, id=dj.id, status=st, phase=st if st in ("finished", "failed", "cancelled") else "queued",
               done=int(s.get("denoised") or 0), total=int((project.summary_of(mc) or {}).get("micrographs") or 0),
               quick=is_quick(dj))
    if cleared(dj):                                  # (its pictures moved away: not done - Run again makes them)
        out.update(status="cleared", phase="cleared", cleared=True)
        return out
    try:
        ds = settings_of(dj, DenoiseSettings)
        from .denoise import _defaults, train_count
        out["train_s"] = float(ds.time_s or (FINETUNE_TIME_S if ds.start in ("auto", "general") else
                                             _defaults(ds, 2)["time_s"]))
        out["train_items"] = train_count(ds, 2)
    except Exception:                                # noqa: BLE001 - an older job's settings: no estimate
        pass
    if st == "running":
        p = _progress(dj)
        stage, lp = p.get("stage"), p.get("loop") or {}
        if stage == "data":
            out["phase"] = "waiting" if s.get("follows_status") == "running" else "loading"
            out["waiting_for"] = int(s.get("follows_done") or 0)
        elif stage == "train":
            out["phase"] = "training"
            if lp.get("left") is not None:
                out["left_s"] = round(float(lp["left"]))
        elif stage == "apply":
            out["phase"] = "denoising"
            if lp.get("n"):
                out["done"] = int(s.get("denoised") or 0) + int(lp.get("it") or 0)
                out["todo"] = int(s.get("denoised") or 0) + int(lp["n"])
                if lp.get("left") is not None:
                    out["left_s"] = round(float(lp["left"]))
        else:
            out["phase"] = "starting"
    elif st in ("queued", "waiting"):
        if s.get("gpu_wait"):
            out["gpu_wait"] = s["gpu_wait"]          # (dash.js gpuWaitText reads it)
        if dj.params.get("follow"):
            out["follow"] = True
    h = s.get("heldout") or {}
    if isinstance(h, dict) and isinstance(h.get("gain_db"), (int, float)):
        out["gain_db"] = round(float(h["gain_db"]), 2)
    if st in ("failed", "cancelled"):
        out["error"] = str(s.get("error") or dj.params.get("error") or "")[:400]
    return out


def router(project_of, kick=lambda: None):
    from fastapi import APIRouter, Body, HTTPException

    from . import denoise as dn
    from .figjson import _clean
    from .jobspec import settings_of
    from .micview import family

    r = APIRouter()
    lock = threading.Lock()                          # (two clicks at once: one job)
    asked: dict = {}                                 # Denoise job id -> (stems last written to its want file, when)

    def mc_of(prj, job):
        try:
            mc = family(prj, prj.job(job))["mc"]
        except (KeyError, ValueError, LookupError) as e:
            raise HTTPException(404, str(e))
        if mc is None:
            raise HTTPException(400, f"{job}: no motion-corrected micrographs behind it")
        return mc

    @r.get("/api/project/denoise/state")
    def denoise_state(job: str, stem: str = ""):
        prj = project_of()
        mc = mc_of(prj, job)
        shown, cur = current(prj, mc)
        stem = os.path.basename(stem)
        has = _has(prj, shown, stem)
        quick = None                                 # the quick pass whose pictures stand in while the full model
        if shown is not None and not dn.is_quick(shown) and not has:     # has not reached this micrograph
            q = [j for j in jobs_of(prj, mc) if dn.is_quick(j) and _has(prj, j, stem)]
            quick = q[-1] if q else None
        full = full_of(prj, mc)
        if shown is not None and dn.is_quick(shown) and full is not None and not cleared(full) and \
                _has(prj, full, stem):               # (the full model has made this one: its picture, at once)
            shown, has, quick = full, True, None
        src = quick.name if quick is not None else (shown.name if has else None)      # whose picture this one is
        out = dict(mc=mc.name, mc_status=mc.status, job=describe(prj, cur, mc), src=src,
                   shown=shown.name if shown is not None else None, has=has or quick is not None,
                   shown_quick=bool(shown is not None and dn.is_quick(shown)) or quick is not None)
        js = jobs_of(prj, mc)                        # (once for the lookups below)
        if not out["has"] and stem:                  # another of these micrographs' jobs made it (an older full model
            other = job_picture(prj, mc, stem, js)   # while the newest has not reached it): its picture
            if other is not None:
                out.update(has=True, src=other.name)
        out["cpu"] = cpu_state(prj, mc, stem, out["has"], js)  # (the CPU fallback: its picture, or where it is)
        if not out["has"] and out["cpu"].get("has"):
            out["src"] = "cpu"                       # (micraw.png denoised=1 serves it after every job's picture)
        nf = len(fulls(prj, mc))
        if nf > 1:                                   # (two dashboards toggled at once: the newest is shown)
            out["full_models"] = nf
        if out["shown_quick"] or (cur is not None and dn.is_quick(cur)):     # the full model pending
            out["full"] = describe(prj, full, mc) if full is not None else None
            waits = full is not None and full.status in ("queued", "waiting") and mc.status == "running"
            if waits:                                # (the queue starts it at its training micrographs)
                from .scheduler import done_count
                out["full"]["waiting_for"] = done_count(prj, mc)
                out["full"]["need"] = dn.train_count(settings_of(full, dn.DenoiseSettings), 2)
        return _clean(out)

    @r.post("/api/project/denoise/start")
    def denoise_start(body: dict = Body(...)):
        prj = project_of()
        mc = mc_of(prj, body.get("job") or "")
        from .scheduler import resume_job

        def stuck(j):
            return j is not None and (j.status in ("failed", "cancelled") or cleared(j))
        with lock:
            try:                                     # first: the pair made, or a half one completed (whatever the
                q, f, made = make_pair(prj, mc)      # quick pass's state)
            except (ValueError, TypeError, KeyError, LookupError) as e:
                raise HTTPException(400, str(e))
            if made:
                j = q if q is not None else f
                kick()
                return dict(job=j.name, made=True, status=prj.job(j.id).status)
            if body.get("again"):                    # (a job its process left running - a crash before it was
                prj.reap_stale()                     # queued, killed: failed, as the dashboard's reaper marks it)
            _, cur = current(prj, mc)
            full = full_of(prj, mc)
            if stuck(full):                          # the job the line offers to recover: the full model's first,
                cur = full                           # whatever the quick pass is doing
            if stuck(cur):
                if not body.get("again"):
                    return dict(job=cur.name, made=False, status="cleared" if cleared(cur) else cur.status)
                try:
                    if cleared(cur):                 # (the clearing lifecycle: its files made again, in place)
                        from .clearing import run_again
                        j = prj.job(run_again(prj, cur.id, log=lambda *a: None)["queued"][-1])
                    else:
                        j = resume_job(prj, cur)
                except ValueError as e:
                    raise HTTPException(400, str(e))
                kick()
                return dict(job=j.name, made=False, status=prj.job(j.id).status, resumed=True)
            if cur is not None:
                return dict(job=cur.name, made=False, status=cur.status)
            return dict(job=None, made=False, status="queued")

    @r.post("/api/project/denoise/want")
    def denoise_want(body: dict = Body(...)):
        prj = project_of()
        mc = mc_of(prj, body.get("job") or "")
        _, cur = current(prj, mc)
        act = [j for j in jobs_of(prj, mc) if j.status in ("queued", "waiting", "running")]
        if cur is None or not act:
            return dict(ok=False)
        asked_for = [os.path.basename(str(x)) for x in body.get("stems") or [] if x][:4]
        ok, need = True, set()
        for j in act:                                # each working job, for the ones it has not made (the full model
            stems = [x for x in asked_for if not _has(prj, j, x)]       # too where the quick pass's picture shows)
            need.update(stems)
            last = asked.get(j.id)
            if not stems or (last and last[0] == stems and time.time() - last[1] < dn.WANT_TTL_S / 2):
                continue
            try:
                ok = dn.want(prj, j, stems) and ok
            except OSError as e:
                raise HTTPException(500, str(e))
            asked[j.id] = (stems, time.time())
        return dict(ok=ok, job=cur.name, stems=[x for x in asked_for if x in need])

    @r.post("/api/project/denoise/cpu")
    def denoise_cpu(body: dict = Body(...)):
        """The micrograph on screen and the next one (stems, first first) denoised on the CPU in the background: those
        without a Denoise job's picture or a fresh CPU picture, while no Denoise job of these micrographs is denoising
        (force: even then). The viewer's pending ones are replaced (at most 2). Nothing is computed here."""
        from . import cpudenoise as cd
        prj = project_of()
        if getattr(prj, "remote", False):
            raise HTTPException(409, "CPU denoising is not offered on a cluster node's copy of the project")
        mc = mc_of(prj, body.get("job") or "")
        viewer = str(body.get("viewer") or "page")[:64]
        force = bool(body.get("force"))
        stems = [os.path.basename(str(x)) for x in body.get("stems") or [] if x][:cd.PER_VIEWER]
        js = jobs_of(prj, mc)
        imminent = gpu_imminent(prj, mc, js)
        tasks, why = [], {}
        for st in stems:
            if job_picture(prj, mc, st, js) is not None:
                why[st] = "denoised by a Denoise job"
                continue
            if imminent and not force:
                why[st] = "a Denoise job is denoising these micrographs"
                continue
            try:
                tasks.append(cd.task_for(prj, mc, st))
            except cd.Refused as e:
                why[st] = str(e)
        w = cd.worker()
        w.request(viewer, tasks, force=force)
        return _clean(dict(queued=[t["stem"] for t in tasks], skipped=why, est_s=w.est_s(), threads=cd.threads()))

    return r
