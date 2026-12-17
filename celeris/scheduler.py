# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Job queue of a project for the dashboard: jobs are made at once with status "queued" and run one at a time (one GPU
job) as soon as every input has finished; a job whose input failed fails too, with the reason. So a whole pipeline can
be scheduled ahead: each job queued on jobs that are themselves queued (placeholders until they run). Jobs that need
the user are queued like any other and, when their inputs have finished, wait for the user (status waiting) or
decide by themselves: a Select job (mode wait / auto - autoselect.py), a Curate job (mode review / auto). Jobs queued
on a waiting job run after the user's choice. A queued job's settings and inputs can change until it starts
(change_settings, change_inputs). After a classification run from the queue without such a Select job, a waiting
one may be made (auto_select: off in the dashboard, whose gallery makes the Select job).
Agents (MCP) and scripts call the jobs directly and get no waiting selections.

Statuses: queued (waits for its inputs / the GPU), waiting (waits for the user), running, finished, failed,
cancelled. With the project's review gate on (off by default), a queued job whose input a check flagged (review.py: the
result may be wrong) stays queued, held, its summary's review_hold saying why, until the user marks that result as
checked or turns the gate off. Each queued job runs in a process of its own (start), so a running job can be stopped (stop). The queue is the project's catalog itself, so it survives a restart of the dashboard.

A job's "lane" parameter (lanes.py; set by queue_job / change_lane) sends it to a batch cluster instead: it is
submitted there when its inputs have finished (cluster.submit_ready: no GPU of this machine taken, any number at
once), runs with status running and run_device "cluster", and cluster.poll follows it; stop() cancels it there.

Every local GPU job also takes slots in the machine's GPU ledger (gpulock.py, claim_job), so jobs of other projects and
other users' dashboards count too; its process holds them, the kernel frees them when it ends. A job with no slot stays
queued, its summary's gpu_wait says for what, and it has a place in the line between projects.

Beside a running input (FOLLOWS, beside()): a queued job with `follow` on (a Pick on a running MotionCtf, an Extract on
a running Pick, ...) starts once its input has made its first micrograph (a Denoise: its training micrographs,
denoise.follow_min), on a GPU of its own (claim_job, as any job:
the GPU of its input only when jobs_per_gpu allows it), does what is there and then what its input adds (pipeline.run
follows it: pipeline._follow), and finishes after its input has finished and it has caught up; an input that fails or is
stopped ends it the same way, its work kept. A streaming Class2D (stream=True) is the same rule for 2D on a running
Extract. Not on a cluster lane (a node works on a copy of the catalog). Queued on a queued MotionCtf, a Pick / Extract
runs in the same process as before (movie_chain).

Resume (resume_job): a failed or stopped movie job (RESUMABLE; also a DownloadEMPIAR, which keeps its partial files and
goes on from them) is queued again under its own number with its settings:
what it has done stays (catalog rows, table shards: a micrograph done again replaces its own rows, so nothing is
duplicated), the last ones it wrote are checked first (pipeline.verify_tail) and made again when unreadable or short,
and the jobs that ended with it (its movie chain's process, jobs following it, jobs queued on it that failed for it) are
resumed or queued again with it.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

from . import envs, lanes, pathmap
from .jobrules import MOVIE_JOBS
from .project import SET_JOBS, Job, Project, Superseded, has_classes, proc_record

AUTO_SELECT = ("Class2D", "HeteroRefine", "Class3D")    # and an InitialModel with several classes (has_classes)
ONE_GPU = ("PlaceMolecules", "ImportMicrographs", "ManualPick", "FilamentNet", "DensityModify", "MapScore", "ParticleCurve", "AttributeGains", "Sieve", "RefineModel", "Structor", "ModelMorph", "StatePathway", "BestMicrographs", "Projections", "SimulateParticles", "SymmetryHint", "Denoise", "TomoDewedge", "TomoCropSubvolumes", "SubtomoRefine",
           "AmyloidInitialModel")          # jobs that use one GPU (AmyloidInitialModel: gpu.default()): given all
                                           # free ones, MotionCtf (5,040 movies) and Polish (4,768) kept the others
                                           # idle for hours while particle jobs waited
# jobs that share their movies / micrographs / tilt series among the GPUs their gpus setting asks for (one worker per
# GPU: pipeline._run, multigpu.map_devices; Polish: both passes per movie; the tomography jobs: one tilt series per
# GPU at a time, TomoPick in template mode, TomoCtfRefine / TomoPolish their per-tilt fits without the image warp);
# "auto" is one GPU, as for ONE_GPU types (job_count, own_hold)
TOMO_SHARED = ("TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoPick", "TomoExtract", "TomoCtfRefine", "TomoPolish")
SHARED_GPU = MOVIE_JOBS + ("DeepPick", "Polish") + TOMO_SHARED
DONE_OK = ("finished",)
DONE_BAD = ("failed", "cancelled", "deleted")
# a stopped (cancelled) or failed movie job keeps what it made: its micrographs / picks / particles so far are an input
# like a finished job's (otherwise the micrographs of a stopped live MotionCtf could not be used by any other job, and
# its dependents failed "input ... did not finish" although outputs were present).
# Its catalog table holds a row only for a finished micrograph, so what a later job reads is whole; Resume goes on
# from there (jobs that took it meanwhile keep the micrographs they had).
KEPT_WHEN_STOPPED = {"MotionCtf": "micrographs", "Pick": "picks", "DeepPick": "picks", "FilamentNet": "picks",
                     "TemplateMatch": "picks", "MergePicks": "picks", "Extract": "chunks"}


def stopped_kept(project: Project, jobs=None) -> set:
    """Ids of the stopped (cancelled) or failed MotionCtf / Pick / Extract jobs with at least one finished micrograph:
    usable as inputs (`input_status`). One query per table."""
    if jobs is None:
        jobs = project.jobs(include_deleted=True)
    return _movie_inputs(project, jobs)[0]


def job_status(job, project=None):
    """A release between Live passes ends a process, not the job."""
    if job.status != "cancelled":
        return job.status
    params = json.loads(job.params) if isinstance(job.params, str) else job.params
    if not params.get("live_yield") or params.get("live_replaced"):
        return job.status
    # Only SPA resumes yielded workers. Standalone API callers may never run a cleanup tick.
    from . import livesession, livesta
    owner = project if project is not None else job  # Job carries root, catalog tuples need their project
    d = livesta._raw(owner) if getattr(owner, "root", None) else {}
    if d.get("kind") == livesta.KIND:
        return job.status
    # Keep a temporary release when the session file is unavailable. A stopped
    # stage or one that now owns another job cannot resume this round.
    if "stages" in d and job.type in ("Class2D", "Refine3D"):
        key = "class2d" if job.type == "Class2D" else "refine"
        stage = d["stages"].get(key, {})
        if key not in livesession._stages(d) or stage.get("job") != job.id or stage.get("state") == "stopped":
            return job.status
    return "suspended"


def _movie_inputs(project, jobs):
    # Status and release flag must come from one catalog snapshot, for every
    # stage including continuous classification and refinement.
    stopped = jobs[jobs["status"].isin(("cancelled", "failed"))]
    from .livesession import pending_failures
    pending = dict.fromkeys(pending_failures(project, jobs), "waiting")
    pending.update({int(r.id): "suspended" for r in stopped.itertuples() if job_status(r, project) == "suspended"})
    out = set()
    for typ, table in KEPT_WHEN_STOPPED.items():
        ids = [int(i) for i in stopped.loc[stopped["type"] == typ, "id"] if int(i) not in pending]
        if not ids:
            continue
        with project._db() as c:
            out |= {int(r[0]) for r in c.execute(f"SELECT DISTINCT job_id FROM {table} WHERE job_id IN "
                                                 f"({','.join(str(i) for i in ids)})")}
    return out, pending


def input_status(project: Project, jobs=None) -> dict:
    """{job id: status} as inputs see it: a stopped or failed movie job that kept micrographs counts as finished."""
    if jobs is None:
        jobs = project.jobs(include_deleted=True)
    status = dict(zip(jobs["id"].astype(int), jobs["status"]))
    kept, pending = _movie_inputs(project, jobs)
    status.update(dict.fromkeys(kept, "finished"))
    status.update(pending)
    return status
# job type -> the input types it may start beside while they still run (follow on; Class2D: stream=True). Each of these
# inputs writes its results micrograph by micrograph (catalog rows), which the job takes as they come (pipeline._follow;
# Curate judges what is there and the micrographs that come later by its limits, curate.accepted)
FOLLOWS = {"TemplateMatch": ("MotionCtf",), "Pick": ("MotionCtf",), "DeepPick": ("MotionCtf",),
           "FilamentNet": ("MotionCtf",), "Curate": ("MotionCtf",),
           "Extract": ("Pick", "DeepPick", "TemplateMatch", "FilamentNet", "MergePicks"), "Class2D": ("Extract",),
           "MergePicks": ("Pick", "DeepPick"),
           "Denoise": ("MotionCtf", "TomoReconstruct"),
           "MotionCtf": ("MotionCtf",), "RefitCtf": ("MotionCtf",)}   # (MotionCtf: a CTF refit, params refit_from,
# beside its running source - ctfrefit.py; RefitCtf: the form type that makes it, queue_job keeps its follow)
FOLLOW_MIN = {"Curate": 20}     # micrographs its running input must have made first (Curate: its automatic limits need
                                # some; 1 for the others)
def follow_types(job_type: str) -> tuple:
    """The input types a job of this type may start beside by its `follow` param (the forms' tick, the job page's
    Start beside: queue_job, change_follow); () for the others. Class2D starts beside its Extract by its `stream`
    setting, not by `follow`. Served with the job types (uimeta.annotate `follows`), which the pages read."""
    return () if job_type == "Class2D" else tuple(FOLLOWS.get(job_type, ()))


RESUMABLE = ("MotionCtf", "Pick", "DeepPick", "FilamentNet", "Extract", "TemplateMatch", "MergePicks", "Denoise",   # jobs that skip the
             "DownloadEMPIAR", "TomoDewedge")      # micrographs they have: resume_job (and the files it has: empiar.py, .part / .part.json)
RESTART_COPY = tuple(dict.fromkeys(RESUMABLE + MOVIE_JOBS + ("Import", "ManualPick")))   # never run again as
# themselves from the start (replace_refusal: they resume, or Pick all again): new inputs make a new job; the job types
# the dashboard reads (uimeta.annotate "restart_copy") so its pages and forms say the same
# held while jobs that run together are queued one after another (the Live session's movie chain), and by the
# dashboard's queue pass while it starts jobs: a MotionCtf started between its Pick and Extract being queued ran alone
HOLD = threading.RLock()
# the lane of the job queue_job is making now: a make function that queues a job its job needs first (ModelMorph
# frame_kind bins: a ModeMaps bins job) queues it on the same lane (queueing_lane)
_QUEUE_LANE: contextvars.ContextVar = contextvars.ContextVar("celeris_queue_lane", default=None)


def queueing_lane():
    """The lane value of the job being made (None for a local job or outside job creation)."""
    return _QUEUE_LANE.get()


@contextlib.contextmanager
def _making_on_lane(lane):
    token = _QUEUE_LANE.set(lane)
    try:
        yield
    finally:
        _QUEUE_LANE.reset(token)


def queue_job(project: Project, job_type: str, inputs: dict, settings: dict | None = None, label: str = "",
              lane=None, params: dict | None = None, *, queue: bool = True, made: list | None = None) -> Job:
    """A new job of any registered type, queued (inputs may themselves be queued or waiting). lane: where it runs -
    None / "local" this machine, a lane's name, or {name, queue, gpus, cpus, mem_gb, mem_per_cpu_gb, time, extra, hosts} (lanes.py). params:
    more parameters of the job, written before it is queued (written after, they could overwrite what the queue's
    start() has just recorded: its process, its GPUs). queue=False: made with its lane and params but not queued (it
    stays as a new row is - running, by this process - until queue_made; jobeach makes a set this way first). made: a
    list the job is appended to as soon as it exists (a caller taking back a set also takes back a job whose params
    could not be written)."""
    from .cluster import check_queueable
    from .jobs import new_job
    lv = check_queueable(project, job_type, lane, settings)       # (before the job is made: a bad lane makes none)
    if params and "follow" in params:            # start beside a running input: only types that can follow one
        params = {k: v for k, v in params.items() if k != "follow" or follow_types(job_type)}
        if "follow" in params:
            params["follow"] = bool(params["follow"])
    with project.batch():                       # (one catalog connection: jobs.new_job)
        with _making_on_lane(lv):
            j = new_job(project, job_type, inputs, settings or {}, label)
        if made is not None:
            made.append(j)
        from .webtasks import say
        say("queueing it")
        try:
            with project.transaction():         # its parameters and status: one commit
                if lv is not None or params:
                    project.update_params(j, **({"lane": lv} if lv is not None else {}), **(params or {}))
                if queue:
                    queue_made(project, j)
        except BaseException as e:              # made, not queued, and no caller takes it back (made): its row is
            if made is None:                    # "running" under this process - for as long as this process lives
                _UNQUEUED.add(_here_key(project, j.id))     # (Project._never_started: the reaper fails it)
                try:
                    project.set_status(project.job(j.id), "failed", dict(
                        error=f"The job was made but could not be queued ({type(e).__name__}: {e}): run it again."),
                        _when=("running",))
                    _UNQUEUED.discard(_here_key(project, j.id))
                except Exception:               # noqa: BLE001 - (the catalog still refuses: the reaper's turn)
                    pass
            raise
    return j


_UNQUEUED: set = set()                          # (project root, job id) queue_job made and could neither queue nor fail


def queue_made(project: Project, j: Job) -> None:
    """A job made by queue_job(queue=False) into the queue (an Import is done when made; a ManualPick waits for the
    user: they stay as they are)."""
    if j.status not in ("finished", "waiting"):
        project.set_status(j, "queued")


NOT_STARTED = ("queued", "waiting")


def change_gpu_params(project: Project, job, values: dict) -> Job:
    """A job that has not started: its own jobs per GPU (0: the machine's) and whether it may share a GPU with another
    program."""
    new = gpu_options(values)
    j = project.job(job)
    if j.status not in ("queued", "waiting"):
        raise ValueError(f"{j.name} is {j.status}: only a job that has not started can change this")
    old = {k: j.params.get(k) for k in GPU_PARAMS}
    if "jobs_per_gpu" in new and j.params.get("live_share"):
        old["live_share"] = True
        new["live_share"] = False                # an explicit limit now belongs to the user
    project.set_params(j, _audit=("job.gpu_params_changed", dict(before=old, after={**old, **new})), _when=NOT_STARTED,
                       **new)                       # (only these keys, and only while it has not started: a queue that
    return project.job(j.id)                        # started it since wrote its process and GPUs into the params)


def change_lane(project: Project, job, lane) -> Job:
    """Where a job that has not started runs (queued or waiting): a lane's name / {name, resources...}, or local."""
    from .cluster import check_queueable
    j = project.job(job)
    if j.status not in ("queued", "waiting"):
        raise ValueError(f"{j.name} is {j.status}: only a job that has not started can move to another lane")
    lv = check_queueable(project, j.type, lane, j.params)
    before = j.params.get("lane")
    project.set_params(j, _audit=("job.lane_changed", dict(before=before, after=lv)), _when=NOT_STARTED, lane=lv)
    return project.job(j.id)


def replaced_refusal(project: Project, j: Job) -> str | None:
    """Why a job an edit replaced cannot run again: params replaced_by = the job made again with new inputs, when the
    jobs queued on the old one could not be moved to it (scheduler._remake keeps the old one, cancelled). Restart,
    Resume or Run again would run it on the inputs the edit replaced (and Resume would queue those jobs again on it)."""
    nid = (j.params or {}).get("replaced_by")
    if not nid:
        return None
    try:
        name = project.job(int(nid)).name
    except (KeyError, ValueError, TypeError):
        name = str(nid)
    return (f"{j.name} was replaced by {name} (new inputs): it does not run again - make the jobs still queued on it "
            f"again on {name}")


def retired_refusal(project: Project, j: Job) -> str | None:
    """Why a job made by an older version does not run again (Restart, Run again, Change settings, a copy); None when
    it may: a job type this version does not have, InitialModel seeds joint, Modes3D with a method other than
    covariance or on subtomogram particles - the refusals of make / run, checked before anything of the job is cleared
    or moved (its results stay as they are)."""
    from .project import type_available, unavailable_refusal
    if not type_available(j.type):
        return unavailable_refusal(j)
    if j.type not in ("InitialModel", "Modes3D"):
        return None
    from .jobs import registry
    from .jobspec import settings_as_stored
    spec = registry().get(j.type)
    try:                                         # (as stored: a Modes3D without `method` ran an earlier method)
        s = settings_as_stored(j, spec.settings)
    except (ValueError, TypeError) as e:         # (refused here, before anything is cleared: not left to the run)
        return f"{j.name}: its stored settings cannot be read ({e}): it does not run again - make a new job"
    return _retired_settings(project, j, j.type, s)


def _retired_settings(project: Project, j: Job, type_: str, s) -> str | None:
    """retired_refusal's settings part, on the settings given (Change settings: the new ones)."""
    if type_ == "InitialModel":
        from .jobs_initial import SEEDS_JOINT
        if str(getattr(s, "seeds", "") or "").strip().lower() == "joint":
            return SEEDS_JOINT
    elif type_ == "Modes3D":
        from .modes import method_refusal
        return method_refusal(s.method)
    return None


def replace_refusal(project: Project, j: Job) -> str | None:
    """Why a stopped / failed job cannot run again as itself (restart_in_place); None when it can. Movie jobs resume
    instead (what they made is kept); a job whose outputs another job has used (running or finished on them) is
    copied to a new job, so that job's inputs stay what they were. A job an edit replaced: replaced_refusal."""
    if why := replaced_refusal(project, j):
        return why
    if j.status not in ("failed", "cancelled"):
        return f"{j.name} is {j.status}: only a stopped or failed job runs again as itself"
    from .cluster import submission_unsettled, unsettled
    if submission_unsettled(project, j) is not None:
        return (f"{j.name} was stopped while it was being submitted to the cluster: the cluster is still asked for a "
                "job of that submission, which is cancelled when found (a few minutes at most) - its folder is not "
                "cleared and it is not run again before that")
    if unsettled(j):
        return (f"{j.name} was marked failed while its cluster job {j.params.get('cluster_id')} was not over: it may "
                "still run there and write into its folder, so it is followed again (in a few seconds it shows how it "
                "goes; Stop cancels it there)")
    if j.type in RESTART_COPY:
        return f"{j.type} jobs resume (what they made is kept)"
    if j.params.get("live"):
        return f"{j.name} is a Live session's job"
    # used: running / finished, and a stopped or failed job that resumes from what it made of this run (RESUMABLE:
    # its outputs are kept and skipped when it runs again)
    used = [d for d in (project.job(n) for n in project.dependents(j)) if d.status in ("running", "finished")
            or resumes_from(d)]
    if used:
        names = ", ".join(f"{d.name} ({d.status})" for d in used)
        return (f"{names} used what {j.name} made: running {j.name} again as itself would change their input under "
                f"them, so it runs again as a new job with the same inputs and settings (they keep theirs; delete "
                f"{j.name} with the jobs after it to start that part again)")
    if _process_ending(project, j):
        return f"{j.name}'s process {j.params.get('run_pid')} is still ending: in a moment"
    return None


def resumes_from(d) -> bool:
    """A stopped or failed job that keeps what it made and skips it when it runs again (RESUMABLE, started): its input
    is in use as much as a finished job's - changing that input in place would leave its kept outputs stale."""
    return d.type in RESUMABLE and d.status in ("failed", "cancelled") and bool(d.params.get("run_started"))


def _pin_settings(project: Project, jobs) -> None:
    """Settings an older job's upgrade reads from its record (jobs.pin_anneal_policy: the annealing policy of a
    Refine3D stored before it was) written into its parameters, before a new run adds to that record."""
    from .jobs import pin_anneal_policy
    for c in jobs:
        try:
            pin_anneal_policy(project, project.job(c.id))
        except Exception as e:                    # noqa: BLE001 - the run refuses an unknown policy itself
            print(f"[settings] {getattr(c, 'name', c)}: {e!r}", flush=True)


def restart_in_place(project: Project, ref, log=print, queue: bool = True) -> Job:
    """A stopped or failed job run again as itself: same number, inputs, label and place in the flow (the jobs queued
    on it stay queued on it); what the last run wrote goes to Trash/<name>_runK (Project.clear_run), then it is queued.
    Refused (replace_refusal) for movie jobs, Live jobs and jobs whose outputs were used."""
    j = project.job(ref)
    why = retired_refusal(project, j) or replace_refusal(project, j)
    if why:
        raise ValueError(why)
    _pin_settings(project, [j])                  # (what its earlier runs tell, before their run log goes)
    with project.reserve(j, "restarted") as held:    # (cleared and queued under one reservation: no Change settings,
        dst = project.clear_run(j, reason="restart in place", reserved=held)      # second Restart or delete between)
        log(f"[restart] {j.name}: the last run's files are in {project.rel(dst)}")
        from .inputver import remade
        remade(project, project.job(j.id))       # (its results made again: the jobs made from it see a newer input)
        j = project.job(j.id)
        if queue:                                # (change_settings queues it after its new settings are written)
            project.set_status(j, "queued", _when=("failed", "cancelled"))     # (not over a run started since)
            back = requeue_blocked(project, project.job(j.id), log)
            project.update_params(project.job(j.id), requeued_with=back or None)     # (the job page says which)
    return project.job(j.id)


def requeue_blocked(project: Project, j: Job, log=print) -> list[str]:
    """The jobs that failed only because j had ("input <j> did not finish", written by the queue while they were
    queued on it), and theirs in turn: queued again, as they were - same job, settings and inputs; j runs again. A job
    that failed in its own run, was stopped, has been edited into a new job or is not run by this version stays as it
    is. Returns their names. Without this, every job queued behind a failed job would stay failed, to be run again one
    by one."""
    out, todo = [], [j]
    rows = project.jobs()
    failed = [int(r.id) for r in rows[rows["status"] == "failed"].itertuples()]
    while todo:
        k = todo.pop()
        for cid in failed:
            c = project.job(cid)
            if c.status != "failed" or k.id not in c.inputs or c.name in out or c.params.get("replaced_by"):
                continue
            summ = project.summary_of(c)
            err = str(summ.get("error") or "")
            if not (err.startswith("input ") and "did not finish" in err and k.name in err):
                continue                         # (its own failure: not this one's doing)
            if retired_refusal(project, c):
                continue
            try:                                 # (still failed for that reason: one run again meanwhile stays)
                project.set_status(c, "queued", {x: v for x, v in summ.items() if x != "error"}, _when=("failed",))
            except ValueError:
                continue
            out.append(c.name)
            todo.append(c)
    if out:
        log(f"[restart] {j.name} runs again: {', '.join(out)} queued again with it")
    return out


def queue_rerun(project: Project, ref, queue: bool = True) -> Job:
    """Run a job again through the queue: a movie job carries on with new movies, a stopped / failed particle job
    runs again as itself (restart_in_place) when nothing used it, any other particle job is copied to a new job with
    the same inputs and settings (jobs.rerun)."""
    from .jobs import registry
    old = project.job(ref)
    if why := retired_refusal(project, old):         # (before anything is cleared, moved or copied)
        raise ValueError(why)
    if why := replaced_refusal(project, old):        # (not copied either: the copy would run on the replaced inputs)
        raise ValueError(why)
    if old.status in ("failed", "cancelled") and replace_refusal(project, old) is None:
        return restart_in_place(project, old, log=lambda *a: None)
    if old.type == "Import":                                  # Continue with new movies: the same job takes them in
        from .moviejobs import import_more
        import_more(project, old, log=lambda *a: None)
        return project.job(old.id)
    if old.type in RESUMABLE and (old.status in ("failed", "cancelled")      # what it did stays: resumed (a finalized
                                  or (old.status == "finished" and old.params.get("finalized"))):   # one: if unused)
        return resume_job(project, old)
    if old.type == "Pick" and old.params.get("learned"):     # (a re-threshold of a DeepPick / FilamentNet job)
        from .pipeline_movie import learned_rethreshold_refusal
        raise ValueError(learned_rethreshold_refusal(old))
    if old.type in MOVIE_JOBS or old.type == "ManualPick":     # ManualPick: Pick all again (with its picks now)
        if project.is_running(old):                          # (queued again now, a second process would write its files)
            raise ValueError(f"{old.name} is running: it can run again when it has ended")
        # Only over the status read (another request may have queued it, and the queue started it, meanwhile). A
        # "running" row whose process is gone: only over that run - one started since by the reaper and Resume keeps
        # its status - and also when the reaper has marked that same run failed meanwhile, as main queued it then.
        # Its lane stays: a parameter of the job.
        run = (old.params.get("run_pid"), old.params.get("run_started")) if old.status == "running" else None
        when = ("running", "failed") if run else (old.status,)
        try:
            project.set_status(old, "queued", _when=when, _run=run)
        except ValueError as e:
            raise ValueError(f"{old.name} changed meanwhile: {e}") from e
        return project.job(old.id)
    from .jobspec import input_refs, settings_as_stored
    spec = registry().get(old.type)
    if spec is None:
        from .project import type_available, unavailable_refusal
        raise ValueError(f"{old.type} jobs are not run again (make a new one)" if type_available(old.type)
                         else unavailable_refusal(old))
    j = spec.make(project, *input_refs(spec, old.params), settings_as_stored(old, spec.settings),
                  old.label)                                   # the user's label stays
    _carry_named_poses(project, old, j, (j.params or {}).get("poses") == old.params.get("poses"))
    from .maputil import job_bridge_rule, job_fsc_leakage, job_fsc_relion   # the FSC bridge rule it ran
    from .jobspec import retired_carry
    project.update_params(j, fsc_bridge_rule=job_bridge_rule(old.params),     # with (not a setting: settings_of drops
                          fsc_leakage=job_fsc_leakage(old.params),            # it; none = 1), its leakage correction
                          fsc_relion=job_fsc_relion(old.params),   # and the RELION curve (0); a removed setting value's
                          **retired_carry(old.params))             # note (jobspec.RETIRED_VALUES)
    from .tomo_io import CTF_ANGLE_READERS                    # the frame it read astigmatism angles in (none = 1:
    if j.type in CTF_ANGLE_READERS:                           # as stored; tomo_io.image_frame_angles)
        project.update_params(j, ctf_angle_read=int(old.params.get("ctf_angle_read", 1)))
    if old.params.get("lane"):                                # where it ran: the same lane, the same resources,
        from .cluster import check_queueable                  # unless the job may no longer run there (a job that
        try:                                                  # makes jobs as it runs: RebalanceViews, auto_select;
            check_queueable(project, j.type, old.params["lane"], j.params)   # a lane gone, its nodes refused)
            project.update_params(j, lane=old.params["lane"])
        except ValueError as e:                               # runs here, as before - but never silently: the
            lv = old.params["lane"]                           # notice in its parameters (the API's answer) and its
            name = lv.get("name") if isinstance(lv, dict) else lv     # run log
            note = (f"{j.name} runs on this machine, not on {name} as {old.name} did: {e} (Change settings while it "
                    f"is queued to choose where it runs)")
            project.update_params(j, lane_dropped=note)
            try:
                from .project import log_stamp
                os.makedirs(j.path, exist_ok=True)
                with open(j.log_path, "a", encoding="utf-8") as f:
                    f.write(f"{log_stamp()} NOTE: {note}\n")
            except OSError:
                pass
    if any(k in old.params for k in GPU_PARAMS):
        project.update_params(j, **{k: old.params[k] for k in GPU_PARAMS if k in old.params})
    if queue:                                                 # (queue=False: the caller queues it - clearing.run_again
        project.set_status(j, "queued")                       # with a chain, all or nothing)
    return j


def _ended_with(project: Project, j: Job, left: list | None = None) -> list[Job]:
    """The jobs that ended because `j` did, to resume with it: the other jobs of its process (a movie chain: failed with
    it, or "stopped with" one of them), jobs that followed it ("follows" in their summary) and jobs queued on it that
    failed for it ("input ... did not finish"), and theirs in turn. A job this version does not run again
    (retired_refusal) stays as it is, with the jobs after it: (job, why) appended to left."""
    out, todo, seen = [], [j], {j.id}
    rows = project.jobs()
    while todo:
        k = todo.pop()
        for r in rows[rows["status"].isin(["failed", "cancelled"])].itertuples():
            if int(r.id) in seen:
                continue
            c = project.job(int(r.id))
            if c.params.get("replaced_by"):      # (an edit replaced it: never run again - replaced_refusal)
                continue
            s = project.summary_of(c)
            err = str(s.get("error") or "")
            cs, ks = c.params.get("run_started"), k.params.get("run_started")     # (both ran: new_job records its
            same = (bool(cs and ks) and c.params.get("run_pid") is not None       # maker's pid too)
                    and c.params.get("run_pid") == k.params.get("run_pid")
                    and c.params.get("run_host") == k.params.get("run_host") and abs(float(cs) - float(ks)) < 60)
            mine = same and (c.status == k.status or "stopped with" in err)
            follower = s.get("follows") == k.name and (k.id in c.inputs or k.id in (c.params.get("micrographs"),
                                                                                   c.params.get("picks")))
            blocked = k.id in c.inputs and err.startswith("input ") and "did not finish" in err and k.name in err
            if mine or follower or blocked:
                seen.add(c.id)
                if why := retired_refusal(project, c):
                    if left is not None:
                        left.append((c, why))
                    continue
                out.append(c)
                todo.append(c)
    return out


def _process_ending(project: Project, j: Job) -> bool:
    """The process a stopped / failed job ran in is still there (a stop sends SIGTERM, SIGKILL after 15 s; a movie chain
    ends its writes first): a second process now would write the same files."""
    if project.is_running(j):
        return True
    if unrecorded_child(project.root, j.id) is not None:     # its pid never recorded: the child start() made
        return True
    pid = j.params.get("run_pid")
    if pid is None or j.params.get("run_host") != socket.gethostname() or int(pid) == os.getpid():
        return False
    rel = j.params.get("live_released")
    if j.status == "cancelled" and isinstance(rel, dict) and rel.get("pid") == pid and \
            rel.get("started") == j.params.get("run_started"):
        return False                            # one live job of a shared movie chain stopped (live_stop): that run's
                                                # process let it go (pipeline._live) and goes on with the others - it
                                                # was read as ending, and ▶ on its Live stage waited for ever
    return project._process_lives(j)            # (with its start time checked: a pid used again by a later job's
                                                # process of this project is not this job's)


def resume_job(project: Project, job, log=print, alone: bool = False) -> Job:
    """Resume a failed or stopped (cancelled) movie job (RESUMABLE): the same job - number, settings, inputs - queued
    again. Every micrograph / particle stack it has done stays (its catalog rows and table shards: done ones are
    skipped, one made again replaces its own rows); the last ones it wrote are checked first (pipeline.verify_tail:
    readable, the size their header and catalog row say, their table rows there) and made again when not; temporary
    files of the dead process go. The jobs that ended with it (_ended_with: its chain, the jobs following it, jobs queued
    on it that failed for it) are resumed / queued again too, so a movie chain resumes as one. Refused while its process
    is still ending. What was checked and redone is in its summary (`resumed`). alone (a Live session's live job,
    which starts whatever its input does): this job only - no input resumed first, no job resumed with it; a
    micrograph made again is forgotten in the jobs made from it (their picks / particles came from the old file)."""
    from . import pipeline as pl
    j = project.job(job)
    if why := replaced_refusal(project, j):
        raise ValueError(why)
    if j.type not in RESUMABLE:
        raise ValueError(f"{j.type} jobs do not resume (Restart makes a new job): only {', '.join(RESUMABLE)}")
    if j.status == "running" and not project.is_running(j):
        project.reap_stale()                      # its process died without a word (killed, the machine restarted)
        j = project.job(j.id)
    for i in ([] if alone else j.inputs):        # an input it followed or ran with ended too: that one first, this
        u = project.job(i)                        # one resumes with it (it would fail at once on a stopped input)
        if u.type in RESUMABLE and u.status in ("failed", "cancelled"):
            resume_job(project, u, log)
            j = project.job(j.id)
            if j.status == "queued":
                return j
    if j.status == "finished" and j.params.get("finalized"):    # finalized with what it had done: opened again
        return _reopen(project, j, log)                        # only while nothing used it (finalize.py)
    if j.status not in ("failed", "cancelled"):
        raise ValueError(f"{j.name} is {j.status}: only a failed or stopped job resumes"
                         + (" (Continue with new movies runs a finished one on the movies it lacks)"
                            if j.status == "finished" else ""))
    left = []
    with_it = [] if alone else _ended_with(project, j, left)
    for c, why in left:
        log(f"[resume] {c.name} is not queued again with {j.name}: {why}")
    for c in [j] + with_it:
        if _process_ending(project, c):
            raise ValueError(f"{c.name}'s process {c.params.get('run_pid')} is still ending: resume in a moment")
    from .cluster import before_rerun
    for c in [j] + with_it:                       # ran on a cluster: still running there -> followed again, not run
        if c.params.get("run_device") == "cluster":   # twice; else what its run left is taken in before the check
            back = before_rerun(project, c, log)
            if back is not None and c.id == j.id:
                return back
    out, checks = None, {}
    group = [project.job(c.id) for c in [j] + with_it]
    group = [c for c in group if c.status in ("failed", "cancelled")]
    for c in group:
        if c.type in RESUMABLE and c.status in ("failed", "cancelled") and _has_run(project, c):
            checks[c.id] = pl.verify_tail(project, c, log=log)
            if checks[c.id]["redone"]:
                log(f"[resume] {c.name}: made again: {', '.join(checks[c.id]['redone'])} "
                    f"({'; '.join(checks[c.id]['why'].values())})")
    # a micrograph made again: what the jobs resumed with it made from it (picks, particles) is made again too
    remade = {i: set(ch["redone_ids"]) for i, ch in checks.items()}
    for _ in range(len(group)):                   # down the group's own input links (MotionCtf -> Pick -> Extract)
        for c in group:
            got = set().union(*(remade.get(int(i), set()) for i in c.inputs)) - remade.get(c.id, set())
            if got and c.type in RESUMABLE:
                project.forget(c, sorted(got))
                remade.setdefault(c.id, set()).update(got)
    if alone and remade.get(j.id):                # the jobs made from it, wherever they run
        rows = project.jobs()
        down, seen = [j.id], set()
        while down:
            u = down.pop()
            for r in rows[rows["type"].isin(RESUMABLE)].itertuples():
                d = project.job(int(r.id))
                if u in d.inputs and d.id not in seen:
                    seen.add(d.id)
                    project.forget(d, sorted(remade[j.id]))
                    down.append(d.id)
    if not alone:                                 # resumed by the user: a job no running stage owns is no longer live
        from .livesession import release
        for c in group:
            upd = release(project, project.job(c.id))
            if upd:
                log(f"[resume] {c.name}: no live stage runs it - resumed as an ordinary job ({', '.join(upd)} reset)")
    for c in group:
        c = project.job(c.id)
        old = project.summary_of(c)
        summ = {k: v for k, v in old.items() if k not in ("error", "gpu_wait")}
        if c.id in checks:
            chk = checks[c.id]
            summ["resumed"] = dict(t=time.time(), was=c.status, kept=chk["kept"], checked=chk["checked"],
                                   redone=chk["redone"], why=chk["why"], tmp_removed=chk["tmp_removed"],
                                   error=old.get("error") or c.params.get("cluster_error") or "")   # (why it ended)
            extra = len(remade.get(c.id, set()) - set(chk["redone_ids"]))
            if extra:                              # its input's micrographs that were made again: redone here too
                summ["resumed"]["after_input"] = extra
        with project.transaction():               # never expose a suspended input as stopped during resume
            # A Stop of a suspended job can arrive while we verify its last outputs.
            if alone and isinstance(job, Job) and job.params.get("live_yield") and not project.job(c.id).params.get("live_yield"):
                raise ValueError(f"{c.name} is no longer suspended")
            try:                                  # still stopped: another resume (a second click, the Live tick)
                # A follower may miss the whole failure between polls. Record
                # the ending even for an empty producer (no tail to verify).
                ended = job_status(c)
                project.set_status(c, "queued", summ, _when=("failed", "cancelled"))
                project.set_params(c, run_resumed_from=ended, live_yield=False, _when=("queued",))
            except ValueError as e:
                log(f"[resume] {e}")
        if c.id == j.id:
            out = project.job(c.id)
    if with_it:
        log(f"[resume] {j.name}: with it {', '.join(c.name for c in with_it)}")
    return out


def _reopen(project: Project, j: Job, log=print) -> Job:
    """A finalized job (finalize.py) resumed: refused once a started job used it (finalize.reopen_refusal: it is final,
    a new job does the rest); else queued again as itself - what it made kept, the rest of its input done - its record
    moved to params finalized_before and its summary's finalized / warning dropped (the run's own end writes anew)."""
    from .finalize import reopen_refusal
    why = reopen_refusal(project, j)
    if why:
        raise ValueError(why)
    rec = j.params.get("finalized") or {}
    project.update_params(j, finalized=None, finalized_before=list(j.params.get("finalized_before") or []) + [rec])
    old = project.summary_of(j)
    summ = {k: v for k, v in old.items() if k not in ("finalized", "finalized_partial", "gpu_wait")}
    summ["warnings"] = [w for w in (old.get("warnings") or []) if not str(w).startswith("finalized ")]
    summ["resumed"] = dict(t=time.time(), was="finalized", kept=int(rec.get("done") or 0), checked=0, redone=[], why={},
                           tmp_removed=0, error=str(rec.get("error") or ""))
    project.set_status(j, "queued", summ, _when=("finished",))
    log(f"[resume] {j.name}: finalized with {rec.get('done')} {rec.get('unit') or 'micrographs'} - opened again for the rest")
    return project.job(j.id)


def _has_run(project: Project, j: Job) -> bool:
    """The job has per-micrograph rows (it ran; a job that failed before starting has nothing to check)."""
    from .project import PER_MOVIE
    t = PER_MOVIE.get(j.type)
    if t is None:
        return False
    with project._db() as c:
        return c.execute(f"SELECT 1 FROM {t} WHERE job_id=? LIMIT 1", (j.id,)).fetchone() is not None


def resumable(project: Project, j: Job) -> bool:
    """A Resume button for it: a failed or stopped job of a RESUMABLE type."""
    return j.type in RESUMABLE and j.status in ("failed", "cancelled")


def change_follow(project: Project, job, follow: bool) -> Job:
    """Whether a job that has not started may start beside its running input (follow) or waits for it to finish."""
    j = project.job(job)
    if j.status not in ("queued", "waiting"):
        raise ValueError(f"{j.name} is {j.status}: only a job that has not started can change this")
    if not follow_types(j.type) or (j.type == "MotionCtf" and not j.params.get("refit_from")):
        raise ValueError(f"{j.type} jobs do not start beside a running input" + (" (Class2D: its stream setting)"
                                                                                  if j.type == "Class2D" else
                                                                                  " (only a CTF refit does)"
                                                                                  if j.type == "MotionCtf" else ""))
    project.set_params(j, _when=NOT_STARTED, follow=bool(follow))
    return project.job(j.id)


def done_count(project: Project, j: Job) -> int:
    """Micrographs a job has done so far (its catalog rows; MotionCtf: micrographs, pickers: picks, Extract: stacks)."""
    from .project import PER_MOVIE
    t = PER_MOVIE.get(j.type)
    if j.type == "TomoReconstruct":                 # its tomograms as written (the half tomograms last): a Denoise beside it
        d = os.path.join(j.data_path, "Tomograms")
        last = "_half2.mrc" if j.params.get("halves", True) else ".mrc"
        return sum(f.endswith(last) and (last != ".mrc" or not f.endswith(("_half1.mrc", "_half2.mrc")))
                   for f in (os.listdir(d) if os.path.isdir(d) else ()))
    if t is None:
        return 0
    with project._db() as c:
        return int(c.execute(f"SELECT COUNT(*) FROM {t} WHERE job_id=?", (j.id,)).fetchone()[0])


def beside(project: Project, j: Job, status: dict | None = None) -> Job | None:
    """The running input a queued job may start beside now (FOLLOWS), or None: the job follows (its `follow` param;
    Class2D: stream), is for this machine, every input has finished or runs, each running one is of a type it can
    follow, and (but for a streaming Class2D, which waits inside) that input has made its first micrograph."""
    from .cluster import lane_of
    ups = FOLLOWS.get(j.type)
    if not ups or not (streaming(j) if j.type == "Class2D" else bool(j.params.get("follow"))):
        return None
    if lane_of(j) is not None:                 # a cluster node runs on a copy of the catalog, fed by the inbox on a lane
        from .cluster import long_lane          # with live_long on (cluster.feed); else it cannot follow
        if j.type == "Denoise" or not long_lane(project, j):    # (Denoise: not fed there - it waits for its input's
            return None                                          # end, as any job queued on it)
    if status is None:
        jobs = project.jobs(include_deleted=True)
        status = dict(zip(jobs["id"].astype(int), jobs["status"]))
    if any(status.get(i) not in ("running", "finished") for i in j.inputs):
        return None
    run = [project.job(i) for i in j.inputs if status.get(i) == "running"]
    if not run or any(u.type not in ups for u in run):
        return None
    if not j.params.get("live") and j.type not in CPU_JOBS:   # (a CPU job holds no GPU: a Live pick stage's merge)
        # An ordinary follower cannot yield. It could strand the Live chain
        # when the dashboard allows more slots than Live, or when streaming
        # Class2D borrows an Extract slot. Include already-running followers.
        pending, seen = list(run), set()
        while pending:
            u = pending.pop()
            if u.id in seen:
                continue
            seen.add(u.id)
            if u.params.get("live"):
                return None
            pending.extend(project.job(i) for i in u.inputs if status.get(i) in ("running", "queued", "suspended"))
    need = FOLLOW_MIN.get(j.type, 1)
    if j.type == "Denoise":                    # (its training items first: no GPU held while it waits for them)
        from .denoise import follow_min
        need = follow_min(j)
    if j.type != "Class2D" and done_count(project, run[0]) < need:
        return None
    return run[0]


def _waiting_select_of(project: Project, src: Job) -> Job | None:
    """The oldest Select job of a queued chain (waiting_select: a workflow's, the tutorial's) that waits for a choice of
    `src`'s classes, or None. A Live session's waiting Select (live_hand) is not one: a choice made on the 2D page
    is the session's choice and its waiting Select is cancelled (livesession). A chain's Select made as a job (the
    tutorial's, a workflow's: mode "wait", no "waiting" parameter) waits as waiting_select's does; one made by
    waiting_select comes first (a Select of mode "wait" made earlier on its own does not take the chain's choice). A
    MapScore's waiting Select waits for a threshold on its page, not for classes."""
    made_as_job = None
    for r in project.jobs("Select").itertuples():
        if r.status == "waiting":
            k = project.job(int(r.id))
            kp = k.params or {}
            if kp.get("source") != src.id or kp.get("live_hand") or kp.get("source_round"):
                continue
            if kp.get("waiting"):
                return k
            if made_as_job is None and kp.get("mode") == "wait" and src.type != "MapScore":
                made_as_job = k
    return made_as_job


def waiting_select(project: Project, source) -> Job:
    """A Select job of `source`'s classes that waits for the user's choice."""
    src = project.job(source)
    j = project.new_job("Select", dict(source=src.id, waiting=True, note="choose the classes to keep"), [src],
                        f"of{src.id:03d}")
    project.set_status(j, "waiting", dict(waiting=f"choose the classes of {src.name} to keep"))
    return j


def complete_select(project: Project, job, classes: list[int], note: str = "", round: int | None = None) -> Job:
    """The user's choice for a waiting Select job (or a new Select job on a classification job). A continuous (Live)
    Class2D's classes are numbered anew each round (class 3 of round 5 is not class 3 of round 6), and its particle
    table, class images and summary are written one after the other: for seconds they are a round apart. So a choice
    on it is applied to a kept round's labels (jobs.keep_live_round: one file per round, written whole, with the
    class images the gallery shows from it), never to the table being written. round: the round the gallery showed
    (its file; None: the newest kept). The newest kept round: taken as it is. An older kept round, when the Live
    session carries choices forward (its select stage's carry option; a Class2D of no session counts as carry on): the
    choice is applied to that round's labels and moved to the newest kept round by its particles
    (livesession.vote_classes on that round's labels: a class is kept when most of its particles were chosen); with
    carry off, or a round no longer kept, refused. The Select records chosen_round / chosen_classes / moved_to_round /
    moved_classes / moved_how and source_round (the round whose labels it holds), its own data folder keeps the chosen
    round's kept / left-out uids (moved_voters.npz: the voters of a later carry, livesession), and the returned job's
    params say it, for the page to show. In Live a 2D round can come every 1-2 minutes (EMPIAR-10671: 80-120 s at
    10,000 particles a step), shorter than a person takes to look at 50 classes: four choices in a row were refused
    there before choices were moved."""
    from .jobs import live_round_table, newest_live_round, select_classes
    j = project.job(job)
    if j.type != "Select":                          # a choice on a classification a Select job waits on (a chain's,
        j = _waiting_select_of(project, j) or j     # the tutorial's): that job gets it - a new Select left the chain
    src = project.job(j.params["source"]) if j.type == "Select" else j      # waiting behind the one nobody filled
    moved = voters = None
    at = None                                       # the kept round the selection reads
    newest = newest_live_round(src) if src.type == "Class2D" else 0
    if newest:
        rnd = newest if round is None else int(round)
        old = live_round_table(src, rnd)
        again = (f"{src.name} finished round {newest} while you chose (you saw round {rnd}); its classes are "
                 "numbered anew each round - look at the gallery again and choose")
        if old is None:
            raise ValueError(again if rnd < newest else f"{src.name} round {rnd} is not kept: look at the gallery "
                                                        "again and choose")
        at = rnd
        if rnd < newest:                            # (a round kept while you chose: newest is read once - its file is
            from .livesession import carry_on, vote_classes          # written whole, so the move and the selection
            if carry_on(project, src) is False:                       # read the same labels)
                raise ValueError(again + " (Carry my choice is off for this session: each round is chosen by you)")
            import numpy as np
            uid, cls = old
            chosen = sorted({int(k) for k in classes})
            pick = np.isin(cls, np.asarray(chosen, np.int64) - 1)
            new, how = vote_classes(project, src, uid[pick], uid[~pick], round=newest)
            if not new:
                raise ValueError(f"{src.name} finished round {newest} while you chose (you saw round {rnd}), "
                                 "and no class of the new round holds mostly the particles you chose: choose again")
            moved = dict(chosen_round=rnd, chosen_classes=chosen, moved_to_round=newest,
                         moved_classes=[int(k) for k in new], moved_how=how)
            voters = (uid[pick], uid[~pick])
            note = ((note + " - ") if note else "") + (f"chosen on round {rnd} (classes {chosen}), moved to round "
                                                       f"{newest} by their particles: classes {moved['moved_classes']} "
                                                       f"({how})")
            classes, at = new, newest
    elif round is not None and src.type == "Class2D" and int(project.summary_of(src).get("round") or 0) not in (
            0, int(round)):                         # (a continuous Class2D with no round kept: the summary's round)
        raise ValueError(f"{src.name} finished round {int(project.summary_of(src).get('round'))} while you chose "
                         f"(you saw round {int(round)}); look at the gallery again and choose")
    if j.type == "Select":
        if j.status != "waiting":
            raise ValueError(f"{j.name} is {j.status}, not waiting for a choice")
        out = select_classes(project, j.params["source"], classes, note=note, job=j, round=at)
    else:
        out = select_classes(project, j, classes, note=note, round=at)
    if moved:
        import numpy as np
        os.makedirs(out.data_path, exist_ok=True)
        np.savez(os.path.join(out.data_path, "moved_voters.npz"), kept=np.asarray(voters[0], np.int64),
                 rejected=np.asarray(voters[1], np.int64))
        project.update_params(out, **moved)
        out = project.job(out.id)
    return out


_KEEP = object()                                 # (edit_job / _remake: where the job runs stays)
REMAKE_KEEPS = ("follow", "live", "stream", "workflow", "workflow_key")   # params (not settings) a job made again
                                                                          # on new inputs keeps, with every live_* one
REMAKE_DROPS = ("live_pose", "live_pose_job", "live_final", "live_final_stopped", "live_base")   # ... but these, when
# its particles or poses come from another job (source_changed): which refinement round / finished refinement a Live
# node's round took and the node's numbers after it (livebranch) - they were true of the old particles and poses; on
# new ones the round would count as the node's run on a result it did not take. Another reference or mask: kept
ROUND_SOURCE_KINDS = ("particles", "poses")      # (livebranch.POSE_KINDS: the inputs a refinement round stands behind)


def source_changed(p: dict) -> bool:
    """An edit's plan (_input_plan) gives the job other particles or poses."""
    return any(p["now"].get(i.name) != p["want"].get(i.name) for i in p["spec"].inputs if i.kind in ROUND_SOURCE_KINDS)


def kept_marks(params: dict, moved: bool) -> dict:
    """The parameters (not settings) a job made again keeps of the one it is made from: what follows it and the Live
    session's marks; with other particles or poses (moved) not the round it took (REMAKE_DROPS). One rule for a queued
    job made again under a new number (_remake) and a stopped / failed one run again (_carry_run_params)."""
    return {k: v for k, v in (params or {}).items()
            if k in REMAKE_KEEPS or (k.startswith("live_") and not (moved and k in REMAKE_DROPS))}


def round_job_refusal(j: Job, values: dict | None = None) -> str | None:
    """A continuous refinement's round kept as a job for the Live nodes (its poses: an ImportParticles job, its map
    and half maps: an ImportMap job) is not changed: the nodes' jobs take it as that round, and a refinement on it
    starts each half set from the half map its poses were refined against. values: settings a form sends - refused
    only when one differs from the job's (where it runs is not its contents: the form's lane goes through)."""
    p = j.params or {}
    if not (p.get("live_map_round") or p.get("live_pose_round")):
        return None
    if values is not None:
        from dataclasses import asdict
        from .jobs import registry
        from .jobspec import coerce, settings_as_stored
        spec = registry()[j.type]
        old = asdict(settings_as_stored(j, spec.settings))
        if all(old.get(k) == v for k, v in coerce(spec.settings, values).items()):
            return None
    return (f"{j.name} is a refinement round kept for the Live nodes: its settings and inputs stay as they are "
            f"(make a new import to use other files)")


def _named_jobs(project: Project, v, missing: bool = False) -> set:
    """The ids of the jobs a setting's value names (jobinputs.parse_ref words: 12, "12", "12:3", "012_name", one of
    "12, 15", a list); a word that names no job (auto, static, halves, a path) none. missing: a job number that no
    job of the project has counts too (as minus the number)."""
    import re
    from .jobinputs import parse_ref
    if isinstance(v, bool) or v is None:
        return set()
    if isinstance(v, str):                      # items by commas; one with a path separator is a file path (a space
        words = []                              # in it is not a word list: "/data/run 12 mask.mrc" names no job 12)
        for item in re.split(r"[,;\n]+", v):
            if "/" not in item and "\\" not in item:
                words += item.split()
    else:
        words = list(v) if isinstance(v, (list, tuple)) else [v]
    out = set()
    for w in words:
        if isinstance(w, bool) or w in ("", None, 0, "0"):
            continue
        try:
            jr, _ = parse_ref(w)
        except (TypeError, ValueError):
            continue
        if isinstance(jr, str):
            if not (jr.split("_")[0].isdigit() and "/" not in jr and not jr.endswith(".mrc")):
                continue
            jr = int(jr.split("_")[0])
        try:
            out.add(project.job(int(jr)).id)
        except (KeyError, ValueError, TypeError):
            if missing and isinstance(jr, int) and not isinstance(jr, bool) and jr > 0:
                out.add(-jr)
            continue
    return out


def _drop_inputs(project: Project, j, ids: set) -> None:
    """Job ids taken out of j's inputs (a reference cleared in place), each one that no other input or setting of j
    still names (jobinputs.reference_keys)."""
    import json as _json
    from .jobinputs import reference_keys
    keep = set()
    for k in reference_keys(j.type):
        keep |= _named_jobs(project, j.params.get(k))
    drop = {i for i in ids if i not in keep}
    if not drop:
        return
    from .project import _begin_immediate
    with project._db() as c:
        _begin_immediate(c)                         # (the write lock before the read: an input added meanwhile stays)
        r = c.execute("SELECT inputs FROM jobs WHERE id=?", (j.id,)).fetchone()
        have = _json.loads(r[0] or "[]") if r else []
        c.execute("UPDATE jobs SET inputs=?, updated=? WHERE id=?",
                  (_json.dumps([i for i in have if i not in drop]), time.time(), j.id))
    project._write_job_json(project.job(j.id))


def _initial_model_classes(project: Project, j, spec, s):
    """An InitialModel's classes changed in place, checked as make checks them: whole numbers from 1, in range of its
    input's 2D or 3D classes (none for an input without classes), the start that goes with them; stored as numbers."""
    from dataclasses import replace
    from .jobinputs_apply import check_class_range, classes_2d, pending_class
    from .jobinputs_core import _class_list
    from .jobs_initial import check_start
    from .project import has_classes
    ks = _class_list(s.classes)
    src = j.params.get("select") or j.params.get("class2d")
    if not src:                                     # (a record without its input: nothing to check them against)
        return replace(s, classes=tuple(ks))
    c = project.job(src)
    if ks and c.type == "Select":                   # (a selection's own classes are used: as make, other classes are
        own = sorted(int(k) for k in c.params.get("classes") or [])     # refused, the same ones dropped)
        if own and sorted(ks) != own:
            raise ValueError(f"InitialModel: classes {', '.join(map(str, ks))}, but {c.name} is a selection of "
                             f"classes {', '.join(map(str, own))}: its classes are used. Leave it empty, or choose "
                             f"the classified job itself with the classes listed")
        ks = []
    if ks and c.type != "Select":
        pending_class(c, ks)                        # (a 3D class of a classification still to run: as make)
        if c.type == "Class2D":
            check_class_range(project, spec, "classes", ks, c, classes_2d(project, c)[0], two_d=True)
        elif has_classes(c):
            check_class_range(project, spec, "classes", ks, c)
        else:
            raise ValueError(f"InitialModel: classes {', '.join(map(str, ks))}, but {c.name} has no classes: leave "
                             "them empty (all of its particles)")
    s = replace(s, classes=tuple(ks))
    check_start(project, c, s)
    return s


def _follow_classes(project: Project, was, now) -> None:
    """InitialModel `was` -> `now` (the same job, other classes): the refinements queued on it take the particles of
    its new classes (_implicit_particles)."""
    plans = []
    for r in project.jobs().itertuples():
        k = project.job(int(r.id))
        if k.status in ("queued", "waiting") and k.params.get("poses") == now.id \
                and k.params.get("particles") not in (None, "", 0):
            pid, ins = _implicit_particles(project, was, now, k.params["particles"], list(k.inputs))
            if pid != k.params["particles"]:
                plans.append((k.id, ins, dict(k.params, particles=pid)))
    _repoint_apply(project, plans)
    _write_job_files(project, plans)


def _settings_checks(project: Project, j, type_: str, s) -> None:
    """The make functions' refusals that read only the settings (and at most the job's own catalog row): run on an
    edit in place, which never calls make (scheduler.change_settings). A type without one: coerce and WHEN decide."""
    from . import pipeline as pl
    if why := _retired_settings(project, j, type_, s):     # (InitialModel seeds joint, Modes3D's method / particles)
        raise ValueError(why)
    if type_ == "Pick":
        pl.check_pick(s)
        from .pipeline_jobs import diameter_refusal, pick_size
        try:
            mics = project.job(int(j.params.get("micrographs") or 0)) if j is not None else None
        except (KeyError, ValueError, LookupError, TypeError):
            mics = None
        if mics is not None and (why := diameter_refusal(project, mics, pick_size(s))):
            raise ValueError(why)
    elif type_ == "MotionCtf":
        from .pipeline_jobs import check_motion
        from .pipeline_settings import legacy_phase
        check_motion(s, legacy_phase=legacy_phase(j.params, s))
    elif type_ == "Refine3D":
        from .jobs import check_refine3d
        check_refine3d(s)
    elif type_ == "LocalRefine":
        from .jobs import regulariser_refusal
        from .subtract import parse_fulcrum
        regulariser_refusal(s)
        parse_fulcrum(s.fulcrum)
    elif type_ == "Reconstruct":
        from .reconstruct import check_reconstruct
        check_reconstruct(s)
    elif type_ == "Class3D":
        from .class3d import check_class3d, relax_input_refusal
        check_class3d(s)
        if why := relax_input_refusal(project, j.params.get("particles") or None, j.params.get("poses") or None, s):
            raise ValueError(why)
    elif type_ == "HeteroRefine":
        from .jobs import check_hetero_refine
        check_hetero_refine(s)
    elif type_ == "Class2D":
        from .jobs import class2d_combinations
        class2d_combinations(s)
    elif type_ == "Polish":
        from .polish import check_polish
        check_polish(s)
    elif type_ == "CtfRefine":
        from .ctfrefine import check_ctf_refine
        check_ctf_refine(s)
    elif type_ == "Sharpen":
        from .sharpen import check_sharpen
        check_sharpen(s)
    elif type_ == "ExportParticles":
        from .exportjob import settings_refusal
        why = settings_refusal(project, j, s)
        if why:
            raise ValueError(why)
    elif type_ == "TomoRefine3D":
        from .tomo_refine import POSE_JOBS, check_combinations, check_helical
        check_helical(s)
        ref = j.params.get("reference")
        check_combinations(s, ref)
        if getattr(s, "half_start", False):
            try:
                rj = project.job(ref) if ref not in (None, "", 0) else None
            except KeyError:
                rj = None
            if rj is None or rj.type not in POSE_JOBS or s.reference_map:
                raise ValueError("half_start: choose a reference job with half maps (a TomoRefine3D / "
                                 "TomoReconstructParticle these particles were refined in), not a map file or none")
    elif type_ == "TomoReconstructParticle":
        from .tomo_refine import check_helical
        check_helical(s)
    elif type_ == "TomoHandPick":
        from .tomohandpick import _check_settings
        _check_settings(s)
    elif type_ == "MembraneSegment":
        from .membranes import check_settings
        check_settings(s)
    elif type_ == "Subtract":
        from .jobspec import settings_of
        from .subtract import SubtractSettings, check_subtract
        check_subtract(s, settings_of(j, SubtractSettings))
    elif type_ == "DownloadEMPIAR":
        from .empiar import dest_for
        dest_for(project, s)
    from .modelrefine import RefineModelSettings, check_adp
    if isinstance(s, RefineModelSettings):      # (the B-fit options the job would not use: refused as at make)
        check_adp(s)


# _settings_checks branches that read the job (its inputs, its stored settings): not run for a job not yet made
_CHECKS_NEED_JOB = ("Pick", "MotionCtf", "Class3D", "ExportParticles", "TomoRefine3D", "Subtract", "DownloadEMPIAR")


def make_settings_refusal(project: Project, type_: str, s) -> None:
    """_settings_checks for a job that is not made yet (jobs.check_job): the refusals a type's make gives from the
    settings alone, raised in make's words. Types whose check reads the job itself are left to make."""
    if type_ not in _CHECKS_NEED_JOB:
        _settings_checks(project, None, type_, s)


def _reference_settings(type_: str) -> set:
    """The settings of a job type that name another job: those the form draws as a job choice (uimeta job_types: a
    mask, templates, a network, a selection) and the free-text ones (jobinputs.REFERENCE_SETTINGS)."""
    from .jobinputs import REFERENCE_SETTINGS
    from .uimeta import TYPES
    return ({k for k, f in TYPES.get(type_, {}).get("fields", {}).items() if f.get("job_types")}
            | set(REFERENCE_SETTINGS.get(type_, ())))


def _moved_references(project: Project, j: Job, values: dict | None) -> dict:
    """{setting: [now, new]} of the job-naming settings (_reference_settings) that `values` point at another job
    than the one the job names now: a mask set to a MaskCreate job, or moved from one to another. One cleared, a mode
    word (auto, static) or a file path names no job and is not among them. Such a change is a change of the job's
    inputs (edit_job): its make checks the job named and puts it among the job's inputs, so the queue runs the job
    after it. Values no setting takes are left to the caller's own checks."""
    from .jobs import registry
    from .jobspec import coerce, settings_as_stored
    from .moviejobs import movie_registry
    if not values:
        return {}
    made = _as_made(j)
    spec = registry().get(made.type) or movie_registry().get(made.type)
    refs = _reference_settings(made.type) & set(values) if spec is not None else set()
    if not refs:
        return {}
    try:
        given = coerce(spec.settings, {k: values[k] for k in refs})
    except (ValueError, TypeError):             # (refused in the caller's words, with every other value)
        return {}
    if j.type == "Extract":
        from . import pipeline as pl
        old = pl.extract_settings(project, j)
    else:
        old = settings_as_stored(made, spec.settings)
    return moved_between(project, made.type, old, given)


def moved_between(project: Project, type_: str, old, given: dict) -> dict:
    """{setting: [now, new]} of the job-naming settings of a job type (_reference_settings) that the values `given`
    (coerced) point at another job than `old` (its settings) does - the one rule edit_job and the Live stream editor
    (livestream.preview) share. A number no job has counts (refused as at make, never stored); cleared, a mode word or
    a file path names no job and is not among them."""
    out = {}
    for k in sorted(_reference_settings(type_) & set(given)):
        new = _named_jobs(project, given[k], missing=True)
        if new and new != _named_jobs(project, getattr(old, k, None), missing=True):
            out[k] = [getattr(old, k, None), given[k]]
    return out


def moved_refusal(project: Project, moved: dict) -> str:
    """Why settings moved to other jobs (moved_between) cannot be taken where no make checks them now (a Live node's
    next rounds): a number no job has, a job in the Trash. "" when none."""
    for k, (_, v) in moved.items():
        for i in sorted(_named_jobs(project, v, missing=True)):
            if i < 0:
                return f"{k}: there is no job {-i} in this project"
            if project.job(i).status == "deleted":
                return f"{k}: {project.job(i).name} is in the Trash"
    return ""


def change_settings(project: Project, job, values: dict) -> Job:
    """New settings for a job that has not started (queued, or waiting for the user - e.g. a Pick job without a
    particle size, made before the micrographs could be seen), or for a stopped / failed one, which then runs again as
    itself (restart_in_place: same number, the last run's files to Trash). A setting pointed at another job (a mask,
    templates, a selection, ...) changes the job's inputs: the change goes through edit_job, as new inputs do (a job
    that has not started is made again under a new number, a stopped / failed one runs again as itself where it may)
    - the job returned is the one that runs. A stopped / failed job another job used: the settings go to a new job, the
    old one stays (edit_job's rule, one for every entry point). A waiting Pick job that now has a size is queued; a
    default label follows the new settings."""
    return edit_job(project, job, settings=values)


def _change_settings(project: Project, job, values: dict) -> Job:
    """change_settings for values that point no job-naming setting at another job."""
    from dataclasses import asdict, replace
    from .jobs import registry
    from .jobspec import coerce, settings_as_stored
    from .moviejobs import movie_registry
    from .uimeta import TYPES
    from . import pipeline as pl
    j = project.job(job)
    if round_job_refusal(j):                    # (a kept refinement round: nothing of it changes)
        if why := round_job_refusal(j, values or {}):
            raise ValueError(why)
        return j
    ended = j.status in ("failed", "cancelled")
    if ended and (why := replace_refusal(project, j)):
        raise ValueError(f"{why}: its settings change in a new job (the job page's Edit and restart… or Duplicate with changes… makes one)")
    if not ended and (j.status not in ("queued", "waiting") or (j.type == "Select" and j.status != "queued")):
        raise ValueError(f"{j.name} is {j.status}: only the settings of a queued or waiting job can be changed")
    made = _as_made(j)                          # (a CTF refit: its own form's settings, written against its source)
    refit = made is not j
    spec = registry().get(made.type) or movie_registry().get(made.type)
    if spec is None:
        raise ValueError(f"{j.type} jobs have no settings to change")
    old = pl.extract_settings(project, j) if j.type == "Extract" else settings_as_stored(made, spec.settings)
    if j.type == "FilamentNet" and "region_filter" not in j.params:     # (made before the setting: as it runs - off
        from .filamentnet import cuts_at_junk                           # on negative stain, not the form's default)
        old = replace(old, region_filter=cuts_at_junk(project, j))
    given = coerce(spec.settings, values)
    from .jobspec import when_refusal, when_reset    # (the values given are judged; one of another mode kept from
    new = spec.settings(**when_reset(made.type, spec.settings,     # before goes back to its default)
                                     dict(asdict(old), **given), keep=given))
    if why := when_refusal(made.type, new):
        raise ValueError(f"{made.type}: {why}")
    if made.type == "Structor":
        from .jobinputs_apply import check_exclusive
        check_exclusive(spec, new, made.params)
    if made.type == "MicrographSubset":             # (its make's checks; the sets are its inputs: a new job for others)
        if [str(x) for x in new.sets] != [str(x) for x in old.sets]:
            raise ValueError("sets names other jobs: make a new job for that")
        from .micsubset import resolve
        resolve(project, j.params.get("picks") or None, new)
    if made.type == "ReviewPicks" and j.find("review.json") and new.threshold != old.threshold:
        raise ValueError(f"{j.name}'s review has started (review.json): its threshold is set on the review page, which "
                         "this setting no longer changes")
    refs = {k for k in _reference_settings(made.type) if hasattr(new, k)}
    no_job = lambda v: v in (None, "", 0, "0", "none")      # (the form sends 0 for "none" of a job field)
    for k in refs:                              # no job before and after: the stored value stays (a TomoPick's surfaces
        if no_job(getattr(new, k)) and no_job(getattr(old, k)):     # "" came back "0": refused as "names another job")
            new = replace(new, **{k: getattr(old, k)})
    named = lambda v: _named_jobs(project, v)  # (the jobs a value names: auto / static / a path / halves name none)
    moved = [k for k in refs if named(getattr(new, k)) and named(getattr(new, k)) != named(getattr(old, k))]
    if moved:                                   # (only past edit_job's own routing: a caller of _change_settings)
        raise ValueError(f"{', '.join(moved)} names another job, which changes {j.name}'s inputs: use Change settings "
                         "or inputs… (scheduler.edit_job), which makes the job again with it")
    cleared = set().union(*[named(getattr(old, k)) - named(getattr(new, k)) for k in refs]) if refs else set()
    if j.type == "TomoPick":                    # made on a Denoise / TomoDewedge job: its input says which copies (a
        from .tomo_pick import tomogram_after_change        # value the form sent is ignored, as at make)
        new = replace(new, tomogram=tomogram_after_change(project, j, new.tomogram))
    dn_fix = None                               # Pick / DeepPick pick_on changed to denoised: checked and fixed as at
    if j.type in ("Pick", "DeepPick") and hasattr(new, "pick_on"):      # make (pickon.fix: the newest finished
        from . import pickon                                            # Denoise job, a copy of every micrograph)
        new = replace(new, pick_on=pickon.check(new.pick_on))
        if new.pick_on != pickon.check(old.pick_on) and not ended:
            from .project import PER_MOVIE           # picks already made on the other image: one job, one image
            with project._db() as c:
                done = c.execute(f"SELECT COUNT(*) FROM {PER_MOVIE[j.type]} WHERE job_id=?", (j.id,)).fetchone()[0]
            if done:
                raise ValueError(f"pick_on: {j.name} has picked {done} micrographs on the {old.pick_on} ones - make a "
                                 "new job to pick on the other")
        if new.pick_on == "denoised" and (old.pick_on != "denoised" or not j.params.get("denoise_job")):
            why = pl.pick_on_refusal(new) if j.type == "Pick" else ""
            if why:
                raise ValueError(why)
            dn_fix = pickon.fix(project, project.job(int(j.params["micrographs"])), int(new.curate or 0) or None)
    if ((j.type == "FilamentNet" or j.type == "Pick" and float(getattr(new, "filament_width_a", 0) or 0) > 0)
            and not ended and bool(new.region_filter) != bool(old.region_filter) and project.pick_table(j).shape[0]):
        raise ValueError(f"region_filter: {j.name} has traced filaments on {project.pick_table(j).shape[0]} "
                         "micrographs with the traces cut at contamination "
                         f"{'on' if old.region_filter else 'off'} - make a new job to trace them the other way")
    if made.type == "InitialModel":             # its classes as make checks them (1-based, whole, in range), stored
        new = _initial_model_classes(project, j, spec, new)     # as numbers
    _settings_checks(project, j, made.type, new)    # (make's own refusals that read only the settings: no make)
    if j.type == "Extract":                     # (make's box and refocus refusals: the box as it would be written)
        from .pipeline_jobs import check_extract
        pj = project.job(j.params["picks"])
        check_extract(pj, project.job(pj.params["micrographs"]), new, pl.extract_box(project, pj, new) or {})
    own_ctf = None                              # (checked before a restart clears the old run)
    if j.type == "Extract" and getattr(new, "refocus", 0):       # refocus: the particles' own CTF (pipeline.ctf_source)
        own_ctf = pl.ctf_source(project, new.recenter, new.select, j.params.get("micrographs"))
        why = pl.refocus_optics_refusal(project, own_ctf) if own_ctf is not None else ""
        if why:
            raise ValueError(why)
    if not ended:
        out = _change_settings_now(project, j, spec, made, refit, old, new, dn_fix=dn_fix,
                                   cleared=cleared, own_ctf=own_ctf, ended=False)
        if made.type == "InitialModel" and tuple(old.classes) != tuple(new.classes):
            _follow_classes(project, j, project.job(j.id))      # (its queued refinements' particles follow)
        return out
    # checked: the old run's files go (restart_in_place's steps), then the new settings - any failure from here on puts
    # the row and the run back (as _remake_in_place does): before, a refused catalog write left the job with its run
    # in the Trash and, past the settings write, new settings beside no run. All of it, undo included, under one
    # reservation of the job (Project.reserve): a Restart between the clear and the queueing cleared, queued and
    # started it, and this then wrote queued over the run
    _pin_settings(project, [j])
    with project.reserve(j, "changed") as held:
        j = project.job(j.id)
        snap = (j.name, j.label, dict(j.params), list(j.inputs), j.status)
        dst = project.clear_run(j, reason="restart in place", reserved=held)
        try:
            out = _change_settings_now(project, project.job(j.id), spec, made, refit, old, new,
                                       dn_fix=dn_fix, cleared=cleared, own_ctf=own_ctf, ended=True)
        except BaseException as e:
            problems = []
            for what, f in (("put its catalog row back", lambda: project._put_row(j.id, *snap)),
                            ("put its last run back",
                             lambda: project.restore_run(j.id, dst, reason="settings change refused"))):
                try:
                    f()
                except Exception as x:          # noqa: BLE001 - said with the refusal
                    problems.append(f"{what}: {type(x).__name__}: {x}")
            if problems:
                raise ValueError(f"{j.name} was not changed: {type(e).__name__}: {e} "
                                 f"(undo: {'; '.join(problems)})") from e
            raise
    return project.job(out.id)                   # (as the catalog has it: the reservation released)


def _change_settings_now(project: Project, j, spec, made, refit, old, new, dn_fix, cleared, own_ctf,
                         ended: bool) -> Job:
    """change_settings once checked (and, for a stopped / failed job, its last run cleared): the settings written."""
    from dataclasses import asdict
    from . import pipeline as pl
    from .manualpick import manualpick_label
    labels = {"Pick": pl.pick_label, "ManualPick": manualpick_label}
    auto = labels[j.type](old) if j.type in labels else None
    vals = asdict(new)
    if refit:                                   # empty values: the source's, as when it was made (ctfrefit)
        from .ctfrefit import settings_params
        vals = settings_params(project, j, new)
    elif j.type == "MotionCtf":
        from .pipeline_settings import legacy_phase
        # An unrelated edit must neither migrate a saved phase search to the new
        # sign convention nor replace an old import's Boolean provenance marker.
        if j.params.get("given_ctf") or legacy_phase(j.params, new):
            vals.pop("phase_shift", None)
    thr = None
    if j.type == "Pick" and project.pick_table(j).shape[0]:       # a Pick queued again with picks already made: a new
        from . import pickthreshold as pt                          # threshold re-flags those too (pickthreshold)
        fil = float(getattr(new, "filament_width_a", 0) or 0) > 0     # (filament segments have no P(ice): their
        o_ice = old.region_min if old.region_filter and not fil else 0.0     # region_filter cuts the traces instead)
        n_ice = new.region_min if new.region_filter and not fil else 0.0
        if new.threshold != old.threshold or n_ice != o_ice:
            thr = (new.threshold, n_ice)
        for k in ("threshold", "region_filter", "region_min"):
            vals.pop(k, None)
    if dn_fix is not None:                      # the Denoise job fixed in the same guarded write as the settings
        vals.update(dn_fix[0])
    if j.type == "DownloadEMPIAR":              # (the run downloads to dest_path, resolved at make: a dest edited
        from .empiar import dest_for            # after it went to the old folder)
        vals["dest_path"] = dest_for(project, new)
    cur = project.job(j.id)                     # the whole parameters are written: those of the job as it is now (a
    if cur.status != j.status:                  # queue that started it since wrote its process, host and GPUs into
        raise ValueError(f"{j.name} is {cur.status}: it started before its settings could change")   # them)
    j = cur
    before = asdict(old)
    diff = {k: [before.get(k), v] for k, v in asdict(new).items() if before.get(k) != v}
    # only these keys, and only while it has the status checked above (one statement): the whole parameters written
    # from that read lost run_gpus / run_device / run_pid a queue wrote when it started the job meanwhile
    if j.type == "Denoise":                      # vals: every setting as migrated and edited (an older job's own values
        from .jobspec import version_of          # written out): the current version reads them as they are - a 0 the
        vals["settings_version"] = version_of(spec.settings)    # form shows is today's; in the same guarded write
    project.set_params(j, _audit=("job.settings_changed", dict(changed=diff, restarted=bool(ended))),
                       _when=(j.status,), **vals)
    if dn_fix is not None:                       # ... and an input of the job (lineage)
        project.add_inputs(project.job(j.id), dn_fix[1])
    if cleared:                                  # a reference cleared: no longer an input, unless named still
        _drop_inputs(project, project.job(j.id), cleared)
    if thr is not None:
        pt.set_threshold(project, project.job(j.id), thr[0], thr[1], choice="here")
    if j.type == "Extract":                      # the box follows the particle size
        from .miclimits import _defaults_version     # a job made before the flags keeps its gate's defaults
        gv = _defaults_version(project, cur)
        keep = dict(gate_defaults=gv) if gv is not None else {}
        if "raw_box" in diff and j.params.get("live_auto_raw_box"):   # a raw box changed by the user is typed, also
            keep["live_auto_raw_box"] = 0                              # one back at the Live session's carried value
        if "box_px" in diff and j.params.get("live_auto_box_px"):     # (so is a saved box)
            keep["live_auto_box_px"] = 0
        project.update_params(j, settings_version=pl.ExtractSettings.VERSION,     # (vals: settings as migrated)
                              ctf_from=own_ctf.id if own_ctf is not None else 0,
                              **keep, **pl.extract_box(project, project.job(j.params["picks"]), new) or dict(box=0))
    if j.type == "Pick":                         # Extract jobs queued on a Pick job: their box from its new size
        _extracts_follow(project, project.job(j.id), old)
    j = project.job(j.id)
    if auto is not None and j.label == auto and labels[j.type](new) != auto:
        j = project.rename(j, labels[j.type](new))
    if j.type == "Pick" and j.status == "waiting" and new.diameter_a > 0:
        summ = {k: v for k, v in project.summary_of(j).items() if k != "waiting"}
        project.set_status(j, "queued", summ)
    elif j.type == "Pick" and j.status == "queued" and not new.diameter_a > 0:
        project.set_status(j, "waiting", dict(project.summary_of(j), waiting="set the particle size"))
    if ended:                                    # cleared and set: now it may run (over the status it had: not
        project.set_status(project.job(j.id), "queued", _when=("failed", "cancelled"))     # over a run started since)
    return project.job(j.id)


def _extracts_follow(project: Project, pick: Job, old) -> None:
    """Extract jobs queued on a Pick job: their box from its size now; an automatic particle size (stored resolved,
    1.3 x the diameter of `old`, its settings before) follows the new diameter."""
    from . import pipeline as pl
    for e in project.jobs("Extract").itertuples():
        ej = project.job(int(e.id))
        if ej.status == "queued" and int(ej.params.get("picks", -1)) == pick.id:
            es = pl.extract_settings(project, ej)
            if old.diameter_a > 0 and abs(es.particle_a - 1.3 * old.diameter_a) < 1e-6:
                from dataclasses import replace
                es = replace(es, particle_a=0.0)
            project.update_params(ej, **pl.extract_box(project, pick, es) or dict(box=0))


def _repoint_words(v, old: int, new: int):
    """A free-text reference setting (jobinputs.REFERENCE_SETTINGS) with every word naming job `old` ("12",
    "12:3", one of "12, 15", an int, a list of them) naming `new`; anything else as it was."""
    import re
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return new if v == old else v
    if isinstance(v, (list, tuple)):
        return type(v)(_repoint_words(x, old, new) for x in v)
    if isinstance(v, str):                       # "12", "12:3", "012_name" (zero-padded name: the new job's id)
        return re.sub(rf"(?<![\w./-])0*{old}(_\w+)?(?=(:\d+)?(?![\w./-]))", str(new), v)
    return v


def _naming_keys(type_: str) -> tuple:
    """The parameters of a job type that name other jobs: (by number, lists of "12" / "12:3", free text "12, 15")."""
    from .jobs import registry
    from .moviejobs import movie_registry
    from .uimeta import TYPES
    from .jobinputs import REFERENCE_SETTINGS
    spec = registry().get(type_) or movie_registry().get(type_)
    names = {i.name for i in spec.inputs} if spec else set()
    names |= {k for k, f in TYPES.get(type_, {}).get("fields", {}).items() if f.get("job_types")}
    names |= {"source", "micrographs", "picks", "particles", "select", "class2d", "refit_from"}
    many = {i.name for i in spec.inputs if i.many} if spec else set()
    free = set(REFERENCE_SETTINGS.get(type_, ()))      # (settings naming a job in free text: "12", "12, 15", [..])
    return names, many, free


def _jobs_named_by(project: Project, job: Job) -> set:
    """The jobs a job's job-naming parameters (_naming_keys) name - job references only (_named_jobs: 12, "12:3",
    "012_name"; a file path such as .../data/012/mask.mrc names none) - and its inputs."""
    names, many, free = _naming_keys(job.type)
    names = names | {"poses", "refine", "reference", "reference_map", "map"}
    if job.type in ("Select", "ParticleSets"):           # (their "particles" is the particle count, "source" the job)
        names = names - {"particles"}
    out = {int(i) for i in job.inputs}
    for k, v in (job.params or {}).items():
        if k in names or k in many or k in free:
            out |= _named_jobs(project, v)
    return out


def _derived_from(project: Project, j: Job, want: dict | None = None) -> list[Job]:
    """The jobs after `j` (its dependents, any status) that name a job behind it as well as it - values their make
    took from its inputs when they were made (a CtfRefine on a refinement: its particles' extraction and Select; a
    Refine3D at its poses: its particles). Run again as itself with other inputs, j would leave them with the old
    inputs' values: queued (or restarted when they failed for it) they would run on those at poses found on the new
    ones. A job that names only j (a Sharpen), or besides it only jobs that j names now and goes on naming with the new
    inputs `want` (a MaskCreate both use, a reference map kept) and, when the particles are kept, their lineage (a
    CtfRefine naming the extraction behind them), is not among them."""
    behind = {project.job(n).id for n in project.lineage(j)} - {j.id}
    if want:                                           # (kept: named by j directly, before and after the edit)
        now = _jobs_named_by(project, j)
        then = set().union(*(_named_jobs(project, v) for v in want.values()))
        behind -= now & then
        was = _named_jobs(project, (j.params or {}).get("particles"))
        if was and was == _named_jobs(project, want.get("particles")):     # the particles kept (a new reference or
            behind -= {project.job(n).id for n in project.lineage(next(iter(was)))}   # mask only): their own chain
            # (the extraction behind a kept Select) is still what jobs after it took; another kept input's lineage
            # (a reference map's: the old particles too) is not left out
    out = []
    for n in project.dependents(j):
        d = project.job(n)
        if _jobs_named_by(project, d) & behind:
            out.append(d)
    return out


def _implicit_particles(project: Project, was: Job, now: Job, pid, ins: list) -> tuple:
    """A refinement's particles made on InitialModel `was` (jobinputs.make_drawn: its drawn Select, or what its input
    gives) as they follow the InitialModel `now` (another input or class): (particles, inputs). Particles chosen apart
    are kept."""
    from .jobinputs import drawn_from, drawn_select, images_of
    try:
        pj = project.job(pid)
        implicit = {images_of(project, was).id}
        d = drawn_from(project, was)
        if d is not None:
            implicit.add(d.id)
    except (KeyError, ValueError):
        return pid, ins
    if pj.params.get("drawn_for") != was.id and pj.id not in implicit:
        return pid, ins
    sel, _ = drawn_select(project, now)
    new_pid = sel.id if sel is not None else images_of(project, now).id
    return new_pid, [new_pid if i == pj.id else i for i in ins]


def _repoint_plan(project: Project, job: Job, old: int, new: int, old_pick=None, moves: dict | None = None) -> tuple:
    """A queued job's input `old` becomes `new` (its inputs list and the parameters naming it), computed and not
    written: (job id, inputs, parameters) for _repoint_apply. Everything that can fail is here (what its make function
    derived from the job replaced, an Extract's box from the new Pick job's micrographs), so _remake does it before the
    old job is unqueued. old_pick: the Pick job's settings before (an Extract's automatic particle size, stored
    resolved, follows the new diameter: _extracts_follow)."""
    import dataclasses
    names, many, free = _naming_keys(job.type)
    was, now = project.job(old), project.job(new)
    params = dict(job.params)
    ins = [new if i == old else i for i in job.inputs]
    if params.get("poses") == old and params.get("particles") == was.params.get("particles") \
            and now.params.get("particles"):     # particles and poses both came from the job replaced (jobinputs.apply)
        ins = [now.params["particles"] if i == params["particles"] else i for i in ins]
        params["particles"] = now.params["particles"]
    if str(params.get("poses")).split(":")[0] == str(old):
        params.pop("poses_named", None)          # (poses of another job now: checked again at its run)
    elif params.get("particles") == old and params.get("poses") not in (None, "", 0) \
            and not params.get("poses_named"):
        params["poses_carried"] = True           # (poses found for the particles replaced: checked at its run, also
        #                                          when no longer upstream of the new ones)
    for k in list(params):
        if k in names and isinstance(params[k], int) and params[k] == old:
            params[k] = new
        elif k in many and isinstance(params[k], list):      # "12" / "12:3" references in a list
            params[k] = [f"{new}{str(r)[len(str(old)):]}" if str(r).split(":")[0] == str(old) else r
                         for r in params[k]]
        elif k in free or (k in names and isinstance(params[k], (str, list, tuple))):   # a mask "12", init_refs,
            params[k] = _repoint_words(params[k], old, new)                             # positives "12, 15"
    # what the job's make function derived from the job replaced (the old job, in the Trash, must not stay in them)
    if moves and job.id in moves:                     # a micrograph subset following a set made again (_set_moves)
        params["micrographs"] = moves[job.id]
    if was.type in SET_JOBS and str(params.get("curate")) == str(new) and _int_job(params.get("micrographs")) \
            and _int_job(params["micrographs"]) != _int_job(now.params.get("micrographs")):   # (also a job queued on
        to = _int_job(now.params.get("micrographs"))                                         # the set while it was
        raise ValueError(f"{job.name} takes {was.name} as its micrograph set on the micrographs of "     # made again)
                         f"{project.job(_int_job(params['micrographs'])).name}; made again it holds "
                         + (f"those of {project.job(to).name}" if to else "no micrographs")
                         + f": change {job.name} first, or make a new set")
    if job.type == "MicrographSubset" and not (moves and job.id in moves):   # (one queued while the set was made
        from .micsubset import _ref, motion_of                                # again: _set_moves did not see it)

        def after(x):
            if x.id == new:
                return new if now.type == "MotionCtf" else _int_job(now.params.get("micrographs"))
            m = motion_of(project, x)
            m = m.id if m is not None else None
            return new if was.type == "MotionCtf" and m == old and x.status in ("queued", "waiting") else m
        try:
            ms = {after(project.job(_ref(r))) for r in params.get("sets") or []}
        except (KeyError, ValueError, LookupError):
            ms = set()
        if ms and (None in ms or len(ms) != 1 or ms != {_int_job(params.get("micrographs"))}):
            raise ValueError(f"{job.name}'s sets would not hold the micrographs it was made on after {was.name} is "
                             "made again: make a new set")
    # what the job's make function derived from the job replaced (the old job, in the Trash, must not stay in them)
    if job.type == "Extract" and params.get("picks") == new:
        params["micrographs"] = now.params["micrographs"]
    if job.type == "InitialModel" and params.get("select") == new:
        params["class2d"] = now.params["source"]
    if was.type == "InitialModel" and params.get("poses") == new and params.get("particles") not in (None, "", 0):
        # a refinement queued on the InitialModel whose input changed: particles that came with the old one (its drawn
        # Select, params drawn_for; the fixed set or images job behind its input) follow the new one's input - its
        # class -, a particle job the user chose apart stays
        params["particles"], ins = _implicit_particles(project, was, now, params["particles"], ins)
    if job.type == "MotionCtf" and params.get("refit_from") == new:     # a CTF refit: the new source's motion
        from .ctfrefit import RefitCtfSettings, form_view, refit_params    # settings, its own CTF settings
        from .jobspec import settings_of
        params.update(refit_params(now, settings_of(form_view(dataclasses.replace(job, params=params)),
                                                      RefitCtfSettings)))
    if job.type == "Extract" and params.get("picks") == new:   # the box comes from the micrographs' pixel size
        from . import pipeline as pl
        es = pl.extract_settings(project, dataclasses.replace(job, params=params, inputs=ins))
        if old_pick is not None and job.status == "queued" and old_pick.diameter_a > 0 \
                and abs(es.particle_a - 1.3 * old_pick.diameter_a) < 1e-6:
            es = dataclasses.replace(es, particle_a=0.0)
        params.update(pl.extract_box(project, now, es) or dict(box=0))
    return job.id, ins, params


def _int_job(v) -> int | None:
    """A job number from a parameter (an ImportMicrographs job's micrographs is a path: None)."""
    try:
        return int(v) if v not in (None, "", 0) and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _set_moves(project: Project, old: Job, new: Job) -> dict:
    """Job `old` made again as `new` (change_inputs): {Micrograph subset job id: the MotionCtf job it will hold
    micrographs of} for the subsets that have not started and follow it (a set made on other micrographs; a subset of
    such a subset, any depth), computed before anything is written. Refused (ValueError) when a subset would combine
    micrographs of two MotionCtf jobs, or a job that has not started takes a following set as its micrograph set
    (curate) on other micrographs - it would judge those by another job's movie numbers. A MotionCtf job made again:
    the jobs queued on it are repointed in the same change (their micrographs follow; nothing moves here)."""
    from .micsubset import _ref, motion_of
    if old.type != "MotionCtf" and old.type not in SET_JOBS:
        return {}
    live = {}
    for r in project.jobs().itertuples():
        if r.status in ("queued", "waiting") and int(r.id) not in (old.id, new.id):
            live[int(r.id)] = project.job(int(r.id))
    base = {old.id: new.id} if old.type == "MotionCtf" else {}
    to = new.id if old.type == "MotionCtf" else _int_job(new.params.get("micrographs"))
    moves: dict = {}

    def now_of(x: Job):                               # its MotionCtf job before the change
        m = motion_of(project, x)
        return m.id if m is not None else None

    def after(x: Job):                                # ... and after it
        if x.id == old.id:
            return to
        if x.id in moves:
            return moves[x.id]
        m = now_of(x)
        return base.get(m, m) if x.id in live else m

    def refs(k: Job) -> list:
        try:
            return [project.job(_ref(r)) for r in k.params.get("sets") or []]
        except (KeyError, ValueError, LookupError):
            return []
    subsets = [k for k in live.values() if k.type == "MicrographSubset"]

    def touched(rs):
        return any(x.id == old.id or x.id in moves or (x.id in live and now_of(x) in base) for x in rs)
    for _ in range(len(subsets) + 1):                # to a fixed point first (a set made later than the subset made
        changed = False                              # from it: met after it in number order), then judged
        for k in subsets:
            rs = refs(k)
            ms = {after(x) for x in rs} if touched(rs) else set()
            if len(ms) != 1 or None in ms:
                continue
            m = ms.pop()
            cur = _int_job(k.params.get("micrographs"))
            if m != base.get(cur, cur) and moves.get(k.id) != m:
                moves[k.id] = m
                changed = True
        if not changed:
            break
    for k in subsets:
        rs = refs(k)
        ms = {after(x) for x in rs} if touched(rs) else {0}
        if None in ms:
            bad = next(x for x in rs if after(x) is None)
            raise ValueError(f"{k.name} combines {bad.name}, which would hold no micrographs after this change: "
                             "make a new set")
        if len(ms) != 1:
            raise ValueError(f"{k.name} would combine micrographs of more than one Motion & CTF job after this "
                             "change (" + ", ".join(f"{x.name}" for x in rs) + "): make a new set")
    following = dict(moves)
    if old.type in SET_JOBS and to != _int_job(old.params.get("micrographs")):
        following[old.id] = to                        # (None: it would hold no micrographs)
    for k in live.values():                           # the jobs taking a following set as their micrograph set
        c, km = _int_job(k.params.get("curate")), _int_job(k.params.get("micrographs"))
        if c in following and km is not None and base.get(km, km) != following[c]:
            f = following[c]
            raise ValueError(f"{k.name} takes {project.job(c).name} as its micrograph set on the micrographs of "
                             f"{project.job(km).name}; with this change {project.job(c).name} would hold "
                             + (f"those of {project.job(f).name}" if f else "no micrographs")
                             + f": change {k.name} first, or make a new set")
    return moves


def _repoint_apply(project: Project, plans, check=None) -> None:
    """The plans of _repoint_plan written into the catalog: every job's inputs and parameters in one transaction (all
    repointed or none). Their job.json files: _write_job_files. check: called under the write lock before anything is
    written (raises to refuse: nothing written) - what the plans were made from, asked again where no job can be
    queued meanwhile."""
    import json as _json
    if not plans and check is None:
        return
    from .project import _begin_immediate, _keep_marks
    with project._db() as c:
        _begin_immediate(c)                    # (the rows read under the write lock: the plans were made from older reads)
        if check is not None:
            check()
        for jid, ins, params in plans:
            r = c.execute("SELECT params FROM jobs WHERE id=?", (jid,)).fetchone()
            params = _keep_marks(dict(params), _json.loads(r[0] or "{}") if r else {})   # (a Delete's reservation of
            c.execute("UPDATE jobs SET inputs=?, params=?, updated=? WHERE id=?",        # the job since the plan
                      (_json.dumps(ins), _json.dumps(params, default=str), time.time(), jid))   # stays)


def _write_job_files(project: Project, plans) -> None:
    """The job.json of every repointed job (_repoint_apply); a failure is raised after the others were written."""
    bad = []
    for jid, _, _ in plans:
        try:
            project._write_job_json(project.job(jid))
        except Exception as e:                    # noqa: BLE001 - the catalog has it; the others are written
            bad.append(f"job {jid}: {type(e).__name__}: {e}")
    if bad:
        raise RuntimeError("job.json not written: " + "; ".join(bad))


def effective_settings(project: Project, job) -> dict | None:
    """A job's settings as its version reads them (settings_of: migrated, missing ones at that version's values) -
    what change_settings starts from - for the forms that edit or copy it: its raw parameters lack settings added
    since, which a form would fill with today's defaults. None: a type without registered settings."""
    from dataclasses import asdict
    from .jobs import registry
    from .jobspec import settings_as_stored
    from .moviejobs import movie_registry
    from . import pipeline as pl
    j = project.job(job)
    made = _as_made(j)
    if made is not j:                             # (a CTF refit: its form's values are written against its source)
        return None
    spec = registry().get(j.type) or movie_registry().get(j.type)
    if spec is None:
        return None
    s = pl.extract_settings(project, j) if j.type == "Extract" else settings_as_stored(j, spec.settings)
    return asdict(s)


def _as_made(j: Job) -> Job:
    """A job as the form that made it sees it: a CTF refit (a MotionCtf job with params refit_from) as a RefitCtf job on
    its source (ctfrefit.form_view), every other job as it is. Its copies, new inputs and new settings go through that
    form, so they fit the CTF again instead of correcting the motion of the movies."""
    if j.type == "MotionCtf" and (j.params or {}).get("refit_from"):
        from .ctfrefit import form_view
        return form_view(j)
    return j


def change_inputs(project: Project, job, inputs: dict) -> Job:
    """New inputs for a job that has not started: it is made again with them (same type, settings and label, a new
    number - its make function derives values from its inputs), the jobs queued on it take the new one, and the old
    one goes to the project's Trash. A stopped / failed job runs again with them (edit_job: as itself where
    restart_in_place may, else as a new job). New settings with them: edit_job (one change, all or nothing)."""
    if project.job(job).status in ("failed", "cancelled"):
        return edit_job(project, job, inputs=inputs)
    p = _input_plan(project, job, inputs)
    if p["want"] == p["now"]:
        return p["j"]
    from .jobspec import when_reset                   # (settings that did nothing there: defaults, not refused)
    return _remake(project, p, when_reset(p["spec"].type, p["spec"].settings, p["settings"]), p["label"])


def _input_plan(project: Project, job, inputs: dict, ended: bool = False, copy: bool = False,
                moved: dict | None = None, whole: bool = False) -> dict:
    """What change_inputs would make, nothing written: dict(old_job, j - the job as its form sees it, _as_made -, spec,
    now / want - its inputs before and after, normalised -, old - its settings as they are -, settings - those the job
    is made again with: class fields of a changed input cleared, a changed helix holder's values to be filled again,
    curate of other micrographs cleared -, label). Refusals (a job that started, its own input, a cycle) raise.
    ended: a stopped / failed job is planned too (edit_job runs it again with the new inputs). copy: any job, planned
    as a new job made from it with these inputs (the Jobs graph's draft copy, jobgraph.wire): its status not asked.
    moved: the job-naming settings pointed at another job (_moved_references), the plan's `moved`. whole (and with
    moved): the job is planned whole also with the inputs it has (a job type without inputs too) - edit_job makes it
    again with new settings (a default label then follows them, as with new inputs)."""
    whole = whole or bool(moved)
    from .jobs import registry
    from .moviejobs import movie_registry
    from dataclasses import asdict
    j = project.job(job)
    if not copy and (why := round_job_refusal(j)):
        raise ValueError(why)
    if not copy and not (ended and j.status in ("failed", "cancelled")) and (
            j.status not in ("queued", "waiting") or (j.type == "Select" and j.status != "queued")):
        raise ValueError(f"{j.name} is {j.status}: only the inputs of a job that has not started (or of a stopped or "
                         "failed one, run again) can change")
    from . import livequota              # (a stage's job without the live mark too - an ab initio job, a round: made
    if not copy and j.id in livequota.stage_job_ids(project):   # again under a new number, the stage kept the old one)
        raise ValueError(f"{j.name} is a Live session's job: its inputs follow the session - change them there, or "
                         "end the stage and make a new job")
    if (j.params or {}).get("live"):     # (a Live stage's job: the session names it by its number - restart_in_place too)
        if moved and not inputs:
            raise ValueError(f"{j.name} is a Live session's job: {', '.join(moved)} set to another job changes its "
                             "inputs - change it on the Live page (the stage's or node's ⚙): a new job takes it")
        raise ValueError(f"{j.name} is a Live session's job: its inputs follow the session - change them there, or "
                         "end the stage and make a new job")
    old_job, j = j, _as_made(j)          # (a CTF refit: made again by its own form, not as a MotionCtf of movies)
    spec = registry().get(j.type) or movie_registry().get(j.type)
    if spec is None or not (spec.inputs or whole):
        raise ValueError(f"{j.type} jobs have no inputs to change")
    from .jobinputs import join_list, parse_ref, ref_list

    def norm(i, v):                     # a reference as compared and passed on: job id, "id:class", a list, "none"
        if i.many:
            return [r if r in i.special else (lambda jr, k: f"{project.job(jr).id}:{k}" if k else
                                              str(project.job(jr).id))(*parse_ref(r)) for r in ref_list(v)] or None
        L = join_list(v)                # several particle jobs, joined (jobinputs.make_join, in new_job)
        if L is not None and len(L) > 1:
            return [(lambda jr, k: f"{project.job(jr).id}:{k}" if k else str(project.job(jr).id))(*parse_ref(r))
                    for r in L]
        if L is not None:
            v = L[0] if L else None
        if v in (None, "", 0):
            return None
        if str(v).strip().lower() == "none":
            return "none"
        jr, k = parse_ref(v)
        return f"{project.job(jr).id}:{k}" if k else project.job(jr).id
    from .jobspec import input_refs, make_inputs, settings_as_stored
    stored = dict(zip([i.name for i in make_inputs(spec)], input_refs(spec, j.params)))   # (InitialModel: its Select)
    now = {i.name: norm(i, stored.get(i.name, j.params.get(i.name))) for i in spec.inputs}
    for i in spec.inputs:               # an input kept as its job with the classes it took in a setting (InitialModel
        v = now.get(i.name)             # from "job:2" of a 3D classification): that scope, so the same job given whole
        if getattr(i, "any_particles", False) and v not in (None, "none") and not isinstance(v, list) \
                and ":" not in str(v) and j.params.get("classes"):      # is a change (its class goes)
            try:
                src = project.job(int(v))
            except (KeyError, ValueError):
                continue
            from .project import has_classes
            if has_classes(src):
                now[i.name] = f"{src.id}:{','.join(str(int(k)) for k in j.params['classes'])}"
    want = {i.name: (norm(i, inputs[i.name]) if i.name in inputs else now[i.name]) for i in spec.inputs}
    if want == now and not whole:
        return dict(old_job=old_job, j=j, spec=spec, now=now, want=want, settings=None, label=j.label)
    ids = [int(str(v).split(":")[0]) for v in want.values() if v not in (None, "none") and not isinstance(v, list)]
    # the jobs a setting is moved to are inputs too: a MaskCreate made on this job as its mask would wait for it
    ids += sorted(i for k in (moved or {}) for i in _named_jobs(project, moved[k][1]) if i > 0)
    if j.id in ids and not copy:                  # (a copy may read the job it copies)
        raise ValueError(f"{j.name} cannot be its own input")
    for i in [] if copy else ids + [int(str(r).split(":")[0]) for v in want.values() if isinstance(v, list) for r in v
                                    if str(r).split(":")[0].isdigit()]:     # (a copy is a new job: no loop)
        if j.name in project.lineage(i):      # each would wait for the other, queued for ever
            d = project.job(i)
            if d.status in ("queued", "waiting"):
                raise ValueError(f"{d.name} is queued on {j.name}: it cannot be its input")
            raise ValueError(f"{d.name} was made from {j.name}'s earlier output: {j.name} cannot take it as an "
                             f"input in its place - make a new job with these inputs and settings (Duplicate with "
                             f"changes…)")
    settings = {k: v for k, v in asdict(settings_as_stored(j, spec.settings)).items()}
    old = dict(settings)
    from .jobinputs import class_fields_of
    pin = next((i for i in spec.inputs if i.kind == "poses"), None)
    if pin is not None and pin.name not in inputs and want.get("particles") != now.get("particles") and (
            ":" in str(want.get("particles") or "") or settings.get("classes")):
        want[pin.name] = None           # poses that came with a class (of the old particles) go with it; the new
        #                                 class reference brings its own (jobinputs.apply)
    for i in spec.inputs:               # a class the old input named goes with it (the new reference's class is put
        if want[i.name] != now[i.name]:  # back by jobinputs.apply; a whole job: none - as the form's chooser does)
            for f in class_fields_of(i) + (("reference_class",) if i.kind in ("particles", "poses") else ()):
                if f in settings:
                    settings[f] = type(settings[f])() if isinstance(settings[f], (list, tuple)) else 0
    for i in spec.inputs:               # a deleted helix holder: as cleared (its values stay, typed)
        if i.kind == "helix" and i.setting and want.get(i.name) not in (None, "", "none", 0):
            try:
                if project.job(int(str(want[i.name]).split(":")[0])).status == "deleted":
                    want[i.name] = None
            except (KeyError, ValueError):
                want[i.name] = None
    for i in spec.inputs:               # a helix input changed: its symmetry is filled again (the old one's values
        if i.kind == "helix" and i.setting and want.get(i.name) != now.get(i.name):     # would be refused with it);
            if want.get(i.name) not in (None, "", "none", 0):                                # cleared: they stay, typed
                for f in ("helical_rise_a", "helical_twist_deg", "helical_sym"):
                    settings.pop(f, None)
            else:
                settings[i.name] = 0
    if j.params.get("tomograms_input") and "tomogram" in settings and want.get("tomograms") not in (None, "none") \
            and want.get("tomograms") != now.get("tomograms"):    # made on a Denoise / TomoDewedge job, now on another
        from .tomo_pick import COPY_JOBS                   # input: its copies' kind goes with the old input (a copy job
        if project.job(int(str(want["tomograms"]).split(":")[0])).type not in COPY_JOBS:   # sets its own again)
            settings["tomogram"] = "raw"
    if settings.get("curate") and "micrographs" in inputs and want.get("micrographs") != now.get("micrographs"):
        settings["curate"] = 0                        # all micrographs of the new job chosen; a set (SET_JOBS) brings
        #                                               its own (jobinputs.apply; the old one's would conflict); none: none
    label = j.label                                   # a default label naming an old input ("on004"): made anew
    if any(f"{int(str(v).split(':')[0]):03d}" in (label or "") for v in now.values()
           if v not in (None, "", 0, "none") and not isinstance(v, list)):
        label = ""
    from .pickjobs import PICK_JOB_TYPES
    if j.type in PICK_JOB_TYPES and want != now:      # a picking job in tomograms' own label (its copy kind's _dn /
        from .tomo_pick import default_label          # _dw): made again for the new input; the user's own stays
        if label == default_label(project, j):
            label = ""
    return dict(old_job=old_job, j=j, spec=spec, now=now, want=want, old=old, settings=settings, label=label,
                moved=dict(moved or {}))


def _make_edited_job(project: Project, p: dict, settings: dict, label: str, lane) -> Job:
    from .jobs import new_job

    j = p["j"]
    inputs = {k: v for k, v in p["want"].items() if v is not None}
    # A MotionCtf remade with new movies can still use a gain visible only to its worker.
    if j.type == "MotionCtf":
        from .cluster import lane_of
        with _making_on_lane(lane_of(j) if lane is _KEEP else lane):
            return new_job(project, j.type, inputs, settings, label)
    from .jobs import poses_carried
    with poses_carried(carries_found_poses(j, p["want"], p["now"])):
        nj = new_job(project, j.type, inputs, settings, label)
    _carry_named_poses(project, j, nj, p["want"].get("poses") == p["now"].get("poses"))
    return nj


def carries_found_poses(old: Job, want: dict, now: dict) -> bool:
    """Whether a job made again from old's inputs (an edit, a graph copy) keeps poses old found for itself (not named
    by the user, jobinputs.POSES_NAMED) unchanged: then made under jobs.poses_carried, checked at its run."""
    from .jobinputs_apply import POSES_NAMED, _truthy
    return want.get("poses") not in (None, "", 0, "none") and want.get("poses") == now.get("poses") \
        and not _truthy((old.params or {}).get(POSES_NAMED, False))


def _carry_named_poses(project: Project, old: Job, nj: Job, same: bool) -> None:
    """A job made again with its poses input as it was (an edit of another input, a rerun): named by the user only if
    the old job's were (jobinputs.POSES_NAMED) - poses found upstream and stored stay checked when it runs."""
    from .jobinputs_apply import POSES_CARRIED, POSES_NAMED, _truthy
    if not same or "poses" not in (nj.params or {}):
        return
    named = _truthy((old.params or {}).get(POSES_NAMED, False))
    carried = not named and (old.params or {}).get("poses") not in (None, "", 0) and (
        _truthy((old.params or {}).get(POSES_CARRIED, False)) or _truthy(nj.params.get(POSES_CARRIED, False)))
    want = {POSES_NAMED: named, POSES_CARRIED: carried}
    if any(v != _truthy(nj.params.get(k, False)) for k, v in want.items()):
        project.update_params(nj, **want)


def _remake(project: Project, p: dict, settings: dict, label: str, lane=_KEEP, gpu: dict | None = None,
            problems: list | None = None) -> Job:
    """change_inputs' second half: the job of plan `p` (_input_plan) made with `settings` under a new number - status
    as made, so no queue starts it before it is complete -, where it runs (`lane`: a lane value checked by the caller,
    None this machine; by default the old job's) and its GPU parameters (the old job's, then `gpu`); the repoints of
    the jobs queued on the old one computed (_repoint_plan: everything that can fail); then the old job unqueued. Any
    failure up to there (the queue started it meanwhile, a plan, the catalog) deletes the new job and a join made for
    it and refuses the edit (ValueError, with the error's own words). From there the change is made: the new one
    queued, the jobs queued on the old one repointed, the old one cancelled and to the Trash, the audit entry - each
    step tried, a failure printed, recorded in the audit entry and the new job's summary warnings and appended to
    `problems` (the caller's answer), nothing raised. When the repoint failed the old job stays, cancelled: the jobs
    still queued on it show why they wait."""
    from . import audit
    old_job, j, now, want = p["old_job"], p["j"], p["now"], p["want"]
    # a job queued again whose last run another job used (a Pick run again with an Extract finished on its picks):
    # made again under a new number, the old one would go to the Trash under them
    used = [d for d in (project.job(i) for i in project.dependents(old_job)) if d.status in ("running", "finished")
            or resumes_from(d)]
    if used:
        raise ValueError(f"{', '.join(f'{d.name} ({d.status})' for d in used)} used what {j.name} made: it cannot be "
                         f"made again under a new number - make a new job with these inputs and settings (Duplicate "
                         f"with changes…)")
    ids = project.jobs()["id"]
    top = int(ids.astype(int).max()) if len(ids) else 0
    n = _make_edited_job(project, p, settings, label, lane)
    made = [i for i in n.inputs if i > top]          # a join / a drawn selection new_job made for it (jobinputs)

    def drop():                                      # the new job and what was made for it, as if never made
        from .jobinputs import undo_join
        try:
            cur = project.job(n.id)
            if cur.status != "cancelled":
                project.set_status(cur, "cancelled", dict(error=f"{j.name}'s edit was refused"))
            project.delete_job(cur, force=True)
        finally:
            undo_join(project, made)
    try:
        lane = j.params.get("lane") if lane is _KEEP else lane
        if lane:                                       # where it runs (a parameter, not a setting) stays
            project.update_params(n, lane=lane)
        marks = kept_marks(old_job.params, source_changed(p))
        if marks:                                      # what follows it and the Live session's marks stay with it
            project.update_params(n, **marks)
        gp = dict({k: j.params[k] for k in GPU_PARAMS if k in j.params}, **{k: v for k, v in (gpu or {}).items()
                                                                            if k in GPU_PARAMS})
        if gp:
            project.update_params(n, **gp)
        _keep_fsc_leakage(project, n, old_job.params)  # (the correction its numbers follow, as queue_rerun's)
        old_pick = None
        if j.type == "Pick" and p.get("old"):          # its Extract jobs' automatic particle size: from the new size
            from .pipeline import PickSettings
            old_pick = PickSettings(**p["old"])
        moves = _set_moves(project, project.job(j.id), project.job(n.id))   # (subsets following a set made again)
        plans = []                                     # the jobs queued on it take the new one (an Extract names its
        for r in project.jobs().itertuples():          # Pick job's micrographs, an InitialModel its Select job's
            k = project.job(int(r.id))                 # classification: not its inputs)
            if k.id != n.id and k.status in ("queued", "waiting") and (
                    j.id in k.inputs or j.id in (k.params.get("micrographs"), k.params.get("class2d"))):
                plans.append(_repoint_plan(project, k, j.id, n.id, old_pick=old_pick, moves=moves))
        have = {q[0] for q in plans}                   # subsets following through another subset: their micrographs
        for sid, m in moves.items():
            if sid not in have:
                k = project.job(sid)
                plans.append((k.id, list(k.inputs), dict(k.params, micrographs=m)))
        what = "new inputs" if want != now or not p.get("moved") else f"{', '.join(p['moved'])} set to another job"
        why = dict(project.summary_of(old_job), error=f"replaced by {n.name} ({what})")
        if not _unqueue(project, old_job, why):        # the queue started it meanwhile (its folder into the Trash would
            raise ValueError(f"{j.name} is {project.job(j.id).status}: it started before its inputs could change")
    except BaseException as e:                         # (end its run, with the new one queued beside it)
        drop()
        if isinstance(e, Exception) and not isinstance(e, ValueError):     # a refusal the page shows in words (400)
            raise ValueError(f"{j.name} was not changed: {type(e).__name__}: {e}") from e
        raise
    # the old job is out of the queue: the change is made, every step below runs whatever another one did
    problems = problems if problems is not None else []

    def step(what, f):
        try:
            f()
        except Exception as e:                         # noqa: BLE001 - finished anyway; said and recorded
            problems.append(f"{what}: {type(e).__name__}: {e}")
            print(f"[edit] {j.name} -> {n.name}: {what} failed: {e!r}", flush=True)
    if n.status not in ("finished", "waiting"):        # as queue_job (a Pick job without a size waits by itself)
        step("queue the new job", lambda: project.set_status(project.job(n.id), "queued"))
    fm = project.final_marks().get(old_job.id)
    if fm is not None:                                 # marked final: the mark goes to the new job (final.json)
        step("move the final mark", lambda: (project.mark_final(n, note=fm.get("note", "")),
                                             project.mark_final(old_job, final=False)))
    before = len(problems)

    def repoint():                                     # the jobs on it listed again now it is out of the queue: one
        with project.transaction():                    # queued on it after the first list (another tab, the Live
            _repoint_locked()                          # session) would wait on a job in the Trash. Under the
        #                                                catalog's write lock from the check to the write: no job is
        #                                                queued between them (one made from a read before - its
        #                                                micrographs then - is refused when it runs: pipeline._takes)

    def _repoint_locked():
        have = {q[0] for q in plans}
        later = _set_moves(project, project.job(j.id), project.job(n.id))   # the subsets following it and the jobs
        #                                                taking them as their micrograph set checked again with them
        #                                                (refused: the old job stays, cancelled - why they wait)
        for r in project.jobs().itertuples():
            k = project.job(int(r.id))
            if k.id not in have and k.id != n.id and k.status in ("queued", "waiting") and (
                    j.id in k.inputs or j.id in (k.params.get("micrographs"), k.params.get("class2d"))):
                plans.append(_repoint_plan(project, k, j.id, n.id, old_pick=old_pick, moves=later))
        have = {q[0] for q in plans}
        for sid, m in later.items():                   # (a subset made meanwhile, following through another)
            if sid not in have:
                k = project.job(sid)
                plans.append((k.id, list(k.inputs), dict(k.params, micrographs=m)))

        def same():                                    # under the write lock (also where transaction() could not
            if _set_moves(project, project.job(j.id), project.job(n.id)) != later:   # hold one): nothing queued since
                raise ValueError(f"the jobs made from {j.name} changed while it was made again: change it again")
        _repoint_apply(project, plans, check=same)
    step("repoint the jobs queued on it", repoint)
    repointed = len(problems) == before

    def drafts():                                      # the Jobs graph's drafts on it follow it too (jobgraph.py)
        from .jobgraph import repoint_drafts
        repoint_drafts(project, j.id, n.id)
    if repointed:
        step("repoint the drafts made on it", drafts)
        repointed = len(problems) == before           # (not moved: the old job stays, cancelled, as below)
    if repointed:
        step("write the repointed jobs' job.json", lambda: _write_job_files(project, plans))
    if not repointed:                                  # (the old job stays, cancelled: why the jobs on it wait;
        why = dict(why, error=f"replaced by {n.name} ({what}); the jobs queued on it could not be moved to it: "
                              f"{problems[-1]}")       # never run again: replaced_refusal)
        step("mark the old job replaced", lambda: project.update_params(project.job(old_job.id), replaced_by=n.id))
    step("cancel the old job", lambda: project.set_status(project.job(old_job.id), "cancelled", why))
    if repointed:
        step("move the old job to the Trash", lambda: project.delete_job(old_job, force=True))
    if problems:
        def warn():
            cur = project.job(n.id)
            summ = project.summary_of(cur)
            project.write_summary(cur, dict(summ, warnings=list(summ.get("warnings") or [])
                                            + [f"made from {j.name} with new inputs: {x}" for x in problems]))
        step("note the problems on the new job", warn)
    try:
        audit.record(project, "job.inputs_changed", n, replaces=j.name, before=now, after=want,
                     **({"settings": p["moved"]} if p.get("moved") else {}),
                     **({"problems": problems} if problems else {}))
    except Exception as e:                             # noqa: BLE001
        print(f"[edit] {j.name} -> {n.name}: audit entry failed: {e!r} (problems: {problems})", flush=True)
    return project.job(n.id)


def _setting_inputs(project: Project, j: Job, settings: dict | None, inputs: dict | None) -> dict:
    """An input stored as a setting of the same name (jobspec Input.setting: HeteroRefine's references) given among
    the settings and pointed at other jobs: {name: value}, to go as the input it is (it was written in place, the job's
    inputs left as they were). One the inputs also give is theirs."""
    from .jobs import registry
    from .moviejobs import movie_registry
    made = _as_made(j)
    spec = registry().get(made.type) or movie_registry().get(made.type)
    if spec is None or not settings:
        return {}
    out = {}
    for i in spec.inputs:
        if i.setting and i.name in settings and i.name not in (inputs or {}) and \
                _named_jobs(project, settings[i.name]) != _named_jobs(project, j.params.get(i.name)):
            out[i.name] = settings[i.name]
    return out


def edit_job(project: Project, job, inputs: dict | None = None, settings: dict | None = None, lane=_KEEP,
             gpu_share: dict | None = None, problems: list | None = None, notes: list | None = None) -> Job:
    """The dashboard's Change settings or inputs…: new inputs, settings, lane (a lane's name / {name, resources}, None
    this machine; by default where it runs now) and GPU parameters of a job in one change, all or nothing. Inputs the
    same: change_settings (a stopped / failed job runs again as itself), then change_lane / change_gpu_params, the lane
    checked first. New inputs: the job is made again under a new number with its settings, those given over them (the
    form wins, as when the two were separate calls), and only once every value has been checked against the new
    inputs (jobs.check_job, the lane by cluster.check_queueable): a refusal leaves the job as it was, queued under its
    number, and makes nothing. Before, the dashboard sent the inputs first (the job made again and queued with its old
    settings) and the settings after: a refused setting, or a page closed in between, left the remade job to run with
    the old ones. Under HOLD: the dashboard's queue starts nothing meanwhile. problems: a list the steps after the old
    job left the queue append their failures to (the change is made anyway: _remake)."""
    from .cluster import check_queueable
    from .jobs import check_job
    from .jobspec import coerce
    from .uimeta import TYPES
    gpu_share = gpu_options(gpu_share) or None        # (checked before anything changes)
    with HOLD:
        j = project.job(job)
        inputs = dict(inputs or {}, **_setting_inputs(project, j, settings, inputs))
        if inputs and round_job_refusal(j) and all(str(j.params.get(k) or "") == str(v or "") for k, v in inputs.items()):
            inputs = None                            # (a kept refinement round, its inputs as they are: where it runs
                                                     # may change, nothing of it)
        # a job-naming setting pointed at another job (a mask set to a MaskCreate job): as new inputs - the job is
        # made again with it, checked as at make (it was refused "names another job: make a new job for that" on the
        # form that offered the choice). A job that started says so in change_settings' words
        moved = _moved_references(project, j, settings) if j.status in ("queued", "waiting", "failed",
                                                                        "cancelled") else {}
        # a stopped / failed job another job used runs again as a new job (_restart_with_inputs): that one may read
        # a job made from the old one's output (a MaskCreate on its maps as its mask) - no loop
        copies = j.status in ("failed", "cancelled") and _runs_as_copy(project, j)
        p = _input_plan(project, j.id, inputs, ended=True, moved=moved, copy=copies) if inputs else None
        if p is None or p["want"] == p["now"]:
            # a stopped / failed job that cannot run again as itself because a job used what it made: its new
            # settings go to a new job, the old one stays - what the form's note says, and what new inputs did (it
            # was refused "its settings change in a new job"). Job types that resume keep their own form (a copy)
            copy = (not moved and settings and j.status in ("failed", "cancelled") and not (j.params or {}).get("live")
                    and j.type not in RESTART_COPY and replace_refusal(project, j) is not None)
            if not moved and not copy:
                if lane is not _KEEP:                # (before a stopped / failed job is restarted in place)
                    check_queueable(project, j.type, lane, dict(j.params, **(settings or {})))
                j = _change_settings(project, j.id, settings or {})
                if lane is not _KEEP:
                    j = change_lane(project, j.id, lane)
                if gpu_share:
                    j = change_gpu_params(project, j.id, gpu_share)
                return j
            p = _input_plan(project, j.id, inputs or {}, ended=True, moved=moved, whole=True, copy=copies)
        spec, made = p["spec"], p["j"]
        form = coerce(spec.settings, settings or {})
        want = {k: v for k, v in p["want"].items() if v is not None}
        no_job = lambda v: v in (None, "", 0, "0", "none")
        same = lambda a, b: a == b or (no_job(a) and no_job(b))
        ins = {i.name for i in spec.inputs}
        refs = [k for k, f in TYPES.get(made.type, {}).get("fields", {}).items() if f.get("job_types") and k in form]
        if refs:                                    # as the job would be made without the form's values (a Curate
            first = check_job(project, made.type, want, p["settings"])  # input brings its curate setting)
            resolved = first["settings"] if first["ok"] else {}
        for k in refs:                              # settings naming a job: the inputs say them (an input's own
            if k in ins or same(form[k], p["settings"].get(k)) or same(form[k], resolved.get(k)):    # setting too)
                form.pop(k)
            # else the form's value is used: cleared, a mode word, a file path, or another job (checked below as at
            # make - a job that holds no mask, templates, ... is refused in make's words, and nothing is made)
        from .jobspec import when_reset             # (the form's values merged first, then what the merged mode switches
        merged = when_reset(made.type, spec.settings, dict(p["settings"], **form), keep=form)    # off: its default)
        label = p["label"]
        from .manualpick import manualpick_label
        from . import pipeline as pl
        auto = {"Pick": pl.pick_label, "ManualPick": manualpick_label}.get(made.type)
        if auto is not None and label and label == auto(spec.settings(**p["old"])):
            label = auto(spec.settings(**merged))   # a default label follows the new settings
        lv = check_queueable(project, made.type, lane, merged) if lane is not _KEEP else _KEEP
        if p["want"] == p["now"]:                   # make's refusals that read the settings (a helical rise with a mask
            _settings_checks(project, p["old_job"], made.type,      # job), before a stopped job's last run is cleared
                             spec.settings(**coerce(spec.settings, merged)))
        ok = check_job(project, made.type, want, merged)
        if not ok["ok"]:
            raise ValueError(ok["error"])
        if p["old_job"].status in ("failed", "cancelled"):
            return _restart_with_inputs(project, p, merged, label, lane=lv, gpu=gpu_share, notes=notes)
        return _remake(project, p, merged, label, lane=lv, gpu=gpu_share, problems=problems)


def _runs_as_copy(project: Project, old: Job) -> bool:
    """Whether a stopped / failed job made again by an edit becomes a new job (_restart_with_inputs: a job used its
    outputs, or its type resumes) rather than raising or running as itself."""
    from .cluster import unsettled
    if replace_refusal(project, old) is None:
        return False
    return not (replaced_refusal(project, old) or unsettled(old) or (old.params or {}).get("live")
                or _process_ending(project, old))


def _restart_with_inputs(project: Project, p: dict, settings: dict, label: str, lane=_KEEP,
                         gpu: dict | None = None, notes: list | None = None) -> Job:
    """edit_job's new inputs for a stopped / failed job (plan p of _input_plan, settings and label checked): run
    again as itself where restart_in_place may (_remake_in_place: same number, the last run to the Trash), else - its
    outputs used by a running / finished job, a job after it that took values from its inputs (_derived_from), or a job
    type that resumes - as a new job with these inputs and settings,
    the old one kept as it is (queue_rerun's copy). Refusals that hold for a copy too (a job an edit replaced, a cluster
    job not over, a Live session's job, a process still ending) raise. notes: why it was made as a new job is
    appended (the page says why it has a new number: not a problem, the edit is made)."""
    from .cluster import unsettled
    old = project.job(p["old_job"].id)
    why = replace_refusal(project, old)
    kept = {f"setting {k}": settings[k] for k in _reference_settings(p["j"].type) if k in (settings or {})}
    derived = _derived_from(project, old, dict(p["want"], **kept)) if why is None else []   # (a mask kept: both use it)
    if why is None and not derived:
        n = _remake_in_place(project, p, settings, label, lane=lane, gpu=gpu)
        if p.get("moved"):                     # (make_into's entry lists inputs and parameters: the settings moved too)
            from . import audit
            try:
                audit.record(project, "job.settings_changed", n, changed=p["moved"], restarted=True)
            except Exception as e:             # noqa: BLE001
                print(f"[edit] {n.name}: audit entry failed: {e!r}", flush=True)
        return n
    if derived:          # (they keep the old job, as they were made; the new one has nothing after it)
        why = (f"{', '.join(d.name for d in derived)} took values from {old.name}'s inputs: it runs as a new job with "
               f"the new inputs, they stay on {old.name}")
    if replaced_refusal(project, old) or unsettled(old) or (old.params or {}).get("live") \
            or _process_ending(project, old):
        raise ValueError(why)
    from . import audit
    n = _make_edited_job(project, p, settings, label, lane)
    _carry_run_params(project, old, n, lane, gpu, moved=source_changed(p))
    _keep_fsc_leakage(project, project.job(n.id), old.params)  # (as queue_rerun's copy)
    if project.job(n.id).status not in ("finished", "waiting"):
        project.set_status(project.job(n.id), "queued")
    if notes is not None:
        notes.append(f"a new job, not {old.name} run again: {why}")
    try:
        audit.record(project, "job.inputs_changed", n, copy_of=old.name, before=p["now"], after=p["want"],
                     why=why, **({"settings": p["moved"]} if p.get("moved") else {}))
    except Exception as e:                             # noqa: BLE001
        print(f"[edit] {old.name} -> {n.name}: audit entry failed: {e!r}", flush=True)
    return project.job(n.id)


def _keep_fsc_leakage(project: Project, n: Job, old_params: dict | None) -> None:
    """A job made again from another one keeps the version of the FSC leakage correction its numbers follow
    (maputil.job_fsc_leakage, none = 0), as queue_rerun's and jobs.rerun's copies and _remake_in_place do: new_job
    gave it today's, and it depends on no input. (Its bridge rule is new_job's, as before.)"""
    from .maputil import job_fsc_leakage, job_fsc_relion
    project.update_params(project.job(n.id), fsc_leakage=job_fsc_leakage(old_params),
                          fsc_relion=job_fsc_relion(old_params))


def _carry_run_params(project: Project, old: Job, n: Job, lane=_KEEP, gpu: dict | None = None,
                      params: dict | None = None, moved: bool = False) -> None:
    """Where a job made again from `old` runs (lane: the old one's by default), its GPU parameters (the old ones, then
    `gpu`) and the marks that follow it (kept_marks; moved: it has other particles or poses - source_changed), as
    _remake gives them. params: the old job's parameters (default: as the catalog has them now)."""
    op = dict(old.params if params is None else params)
    lane = op.get("lane") if lane is _KEEP else lane
    if lane:
        project.update_params(project.job(n.id), lane=lane)
    marks = kept_marks(op, moved)
    if marks:
        project.update_params(project.job(n.id), **marks)
    gp = dict({k: op[k] for k in GPU_PARAMS if k in op}, **{k: v for k, v in (gpu or {}).items() if k in GPU_PARAMS})
    if gp:
        project.update_params(project.job(n.id), **gp)


def _remake_in_place(project: Project, p: dict, settings: dict, label: str, lane=_KEEP,
                     gpu: dict | None = None) -> Job:
    """_remake_now under one reservation of the job (Project.reserve), its undo included: no Restart, Change settings
    or delete between the clear, the make and the queueing."""
    with project.reserve(p["old_job"].id, "made again with new inputs") as held:
        n = _remake_now(project, p, settings, label, lane, gpu, held)
    return project.job(n.id)                     # (as the catalog has it: the reservation released)


def _remake_now(project: Project, p: dict, settings: dict, label: str, lane=_KEEP,
                gpu: dict | None = None, held: float | None = None) -> Job:
    """A stopped / failed job made again with new inputs under its own number: its last run to the Trash
    (Project.clear_run, as restart_in_place), then its make() with the new inputs and settings writes into its own row
    (project.make_into: parameters, inputs, label - the folder renamed with it), the run parameters carried, queued. The
    jobs queued on it stay on it (only jobs naming nothing behind it: _derived_from, checked by the caller). Any failure puts it back as it was (row, folder, last run: Project.restore_run) and
    removes a join made for it."""
    from .jobinputs import undo_join
    from .project import make_into
    old = project.job(p["old_job"].id)
    _pin_settings(project, [old])
    old = project.job(old.id)
    snap = (old.name, old.label, dict(old.params), list(old.inputs), old.status)
    ids = project.jobs(include_deleted=True)["id"]
    top = int(ids.astype(int).max()) if len(ids) else 0
    registered = _setting_files(project, old.id)
    dst = project.clear_run(old, reason="restart in place with new inputs", reserved=held)
    n = None
    try:
        with make_into(old) as rec:
            n = _make_edited_job(project, p, settings, label, lane)
        if not rec["used"] or n.id != old.id:
            raise RuntimeError(f"{old.name} was not made again as itself ({n.name} was made)")
        _carry_run_params(project, old, n, lane, gpu, params=snap[2], moved=source_changed(p))
        # the rules its numbers follow and the format of its stacks stay the job's own, as queue_rerun's copy keeps
        # them (new_job took today's): they depend on no input, and one job number reads one way in every run
        from .maputil import job_bridge_rule, job_fsc_leakage, job_fsc_relion
        keep = dict(fsc_bridge_rule=job_bridge_rule(snap[2]), fsc_leakage=job_fsc_leakage(snap[2]),
                    fsc_relion=job_fsc_relion(snap[2]))
        if snap[2].get("particle_format") and "particle_format" not in (settings or {}):
            keep["particle_format"] = snap[2]["particle_format"]
        if snap[2].get("micrograph_format") and "micrograph_format" not in (settings or {}):
            keep["micrograph_format"] = snap[2]["micrograph_format"]
        project.update_params(project.job(n.id), **keep)
        n = project.job(n.id)
        if n.status not in ("finished", "waiting"):
            project.set_status(n, "queued")
    except BaseException as e:
        made = [] if n is None else [i for i in project.job(n.id).inputs if i > top]
        problems = []

        def attempt(what, f):                          # each step of the undo tried whatever another one did
            try:
                f()
            except Exception as x:                     # noqa: BLE001 - said with the refusal
                problems.append(f"{what}: {type(x).__name__}: {x}")
                print(f"[edit] {old.name}: undo, {what} failed: {x!r}", flush=True)

        def clear_made():
            cur = project.job(old.id)
            if os.path.isdir(cur.path) and not os.path.islink(cur.path):
                shutil.rmtree(cur.path)                # (what the make wrote; the run's own folder is in the Trash)
            if os.path.lexists(cur.data_path):
                shutil.rmtree(cur.data_path) if not os.path.islink(cur.data_path) else os.unlink(cur.data_path)

        def as_it_was():                               # (_put_row failed: at least not "running" under this process)
            import json as _json
            from .project import _begin_immediate, _keep_marks
            with project._db() as c:
                _begin_immediate(c)
                r = c.execute("SELECT params FROM jobs WHERE id=?", (old.id,)).fetchone()
                prm = _keep_marks(dict(snap[2]), _json.loads(r[0] or "{}") if r else {})   # (the reservation as it is)
                c.execute("UPDATE jobs SET status=?, params=?, updated=? WHERE id=?",
                          (snap[4], _json.dumps(prm, default=str), time.time(), old.id))
        try:
            if n is not None and n.id != old.id:       # (a job made beside it: not this one)
                attempt("delete the job made beside it", lambda: project.delete_job(n, force=True))
            put = len(problems)
            attempt("put its catalog row back", lambda: project._put_row(old.id, *snap))
            if len(problems) > put:
                attempt("mark it as it was", as_it_was)
            attempt("remove what the make wrote", clear_made)
            attempt("put its last run back", lambda: project.restore_run(old.id, dst, reason="edit refused"))
            attempt("drop the files the make registered", lambda: _drop_setting_files(project, old.id, registered))
        finally:
            undo_join(project, made)
        more = f" (undo: {'; '.join(problems)})" if problems else ""
        if isinstance(e, Exception) and not isinstance(e, ValueError) or problems:
            raise ValueError(f"{old.name} was not changed: {type(e).__name__}: {e}{more}") from e
        raise
    return project.job(n.id)


def _setting_files(project: Project, jid: int) -> set:
    """The outside files registered as a job's setting inputs (integrity.register_param_inputs)."""
    with project._db() as c:
        return {r[0] for r in c.execute("SELECT path FROM files WHERE job_id=? AND role='input' AND kind='setting'",
                                        (int(jid),))}


def _drop_setting_files(project: Project, jid: int, keep: set) -> None:
    """The setting-input rows registered for a job since `keep` (_setting_files) removed: an edit that was undone."""
    import json as _json
    with project._db() as c:
        c.execute("DELETE FROM files WHERE job_id=? AND role='input' AND kind='setting' AND path NOT IN "
                  "(SELECT value FROM json_each(?))", (int(jid), _json.dumps(sorted(keep))))


def _unqueue(project: Project, j: Job, summary: dict) -> bool:
    """A queued / waiting job cancelled in one transaction (its status read and set under the write lock, with its audit
    entry), as _claim takes one in: False, nothing changed, when it is no longer queued or waiting (the queue started
    it meanwhile). The caller then writes the summary (set_status: the same status again, no second audit entry)."""
    from . import audit
    from .project import _status_details
    with project._db() as c:
        audit._begin(c)
        r = c.execute("SELECT status FROM jobs WHERE id=?", (j.id,)).fetchone()
        if r is None or r[0] not in ("queued", "waiting"):
            return False
        c.execute("UPDATE jobs SET status='cancelled', updated=? WHERE id=?", (time.time(), j.id))
        audit.append(c, "job.cancelled", j.id, _status_details(j, r[0], "cancelled", summary), remote=project.remote)
    return True


def _stop_yielded(project: Project, j: Job) -> Job:
    # The process already left. A tick may have queued this same run since
    # the read, but a new run must never be stopped on the old one's behalf.
    with project.transaction():
        project.set_status(j, "cancelled", dict(project.summary_of(j), error="stopped by the user"),
                           _when=("cancelled", "queued"), _run=(j.params.get("run_pid"), j.params.get("run_started")))
        project.set_params(j, live_yield=False)
    return j


def cancel(project: Project, job) -> Job:
    j = project.job(job)
    if j.status == "cancelled" and j.params.get("live_yield"):
        return _stop_yielded(project, j)
    why = dict(project.summary_of(j), error="cancelled")
    try:
        # one catalog transaction: the status (only while still queued / waiting, read under the write lock), its audit
        # entry, when it ended and its reason. In two steps (the status, then the rest) a Live tick between them read a
        # cancelled job with no reason and no time - a stop it had to resume - and the second write then put
        # "cancelled" over the run it had queued or started.
        if j.status not in ("queued", "waiting"):
            raise ValueError("not queued")
        project.set_status(j, "cancelled", why, _when=("queued", "waiting"))
    except ValueError:
        j = project.job(j.id)           # (started since it was read: a running job marked cancelled failed the jobs
        raise ValueError(f"{j.name} is {j.status}: only queued or waiting jobs can be cancelled") from None   # queued on it)
    return j


def streaming(j: Job) -> bool:
    """A Class2D job that classifies while its particles are still being extracted (Class2D stream=True; not a Live
    session's continuous one, param live: an ordinary GPU job, started by live_ready whatever its Extract does)."""
    return j.type == "Class2D" and bool(j.params.get("stream")) and not j.params.get("live")


# quick jobs on one map that run on the CPU beside a running GPU job (seconds: Sharpen with local resolution at box
# 240 took 9 s), so they do not wait for a refinement, nor take GPU memory it planned on
LIGHT_JOBS = ("Sharpen", "MaskCreate", "Select", "Curate", "ReviewPicks", "MergePicks", "FilamentPick", "ImportMap", "ExportParticles", "ExportPicks",
              "ImportPicks", "Starred", "MicrographSubset",
              "ParticleSets", "RebalanceViews", "DownloadEMPIAR", "DownloadCZPortal", "Interfaces", "LigandReport", "LigandRestraints", "ImportParticles", "PlaceMolecules",
              "TomoImportDynamo", "TomoExportDynamo", "TomoExportWarp", "TomoHandPick")   # (Select / Curate / ReviewPicks: seconds,
                                                                          # or straight to waiting)
CPU_JOBS = ("Select", "Curate", "ReviewPicks", "MergePicks", "ImportMap", "ExportParticles", "ExportPicks", "ImportPicks", "Starred", "MicrographSubset", "ParticleSets", "RebalanceViews",
            "DownloadEMPIAR", "DownloadCZPortal", "Interfaces", "LigandReport", "LigandRestraints", "ImportParticles", "PlaceMolecules",
            "TomoImportDynamo", "TomoExportDynamo", "TomoExportWarp", "TomoHandPick")   # never on a GPU: the queue starts them on
                                                              # the CPU even with a GPU free (an ImportMap fetching an
                                                              # EMDB entry for minutes held the only GPU, a TemplateMatch
                                                              # queued behind; ImportParticles - torch on the CPU only -
                                                              # held a GPU slot for its ~60 s)

GPU_OPTIONAL = ("PlaceMolecules",)     # a LIGHT / CPU job that takes a GPU when its gpus setting asks for one (default
                                      # "cpu": it starts at once beside GPU jobs). PlaceMolecules on beta-gal, 24
                                      # micrographs: images 16 s on the CPU, 4 s on an RTX 5090 (the job 36 / 12 s)


def wants_gpu(j: Job) -> bool:
    """A GPU_OPTIONAL job whose gpus setting names a GPU ("auto", a number, any:n), not "cpu"."""
    return j.type in GPU_OPTIONAL and str(j.params.get("gpus") or "cpu").strip().lower() not in ("cpu", "none")


def _table_only(j: Job) -> bool:
    """A job that does a table's work only (reads tables, writes one and a figure, no image, no GPU): a Subtract
    reverting to the original particles, a SymExpand (it waited for a GPU claim behind GPU jobs),
    a Best micrographs job that ranks without measuring (measure off: no reconstruction), a ManualPick that returns
    the hand picks alone (picks_from manual: no templates, no micrograph read)."""
    p = j.params or {}
    return (j.type == "Subtract" and bool(p.get("revert"))) or j.type == "SymExpand" \
        or (j.type == "BestMicrographs" and p.get("measure", True) is False) \
        or (j.type == "ManualPick" and p.get("picks_from") == "manual")     # (the hand picks alone: nothing matched)


# LigandRestraints embeds each SMILES / SDF compound `conformers` times (ETKDG + MMFF94, about 0.1 - 0.5 s per embedding
# for a drug-sized molecule on one core): up to this many embeddings (20 compounds x the default 10) it is a light job
# beside the GPU jobs; a longer list is an ordinary CPU job (no GPU, but it waits its turn like any CPU job and does
# not start beside a running one as a seconds-long job would)
LIGAND_LIGHT_EMBEDDINGS = 200


def ligand_embeddings(j: Job) -> int:
    """Embeddings a LigandRestraints job makes: its SMILES / file compounds x conformers (a CCD entry makes none)."""
    p = j.params or {}
    try:
        from .ligandrestraints import parse_compounds, source_kind
        n = sum(1 for _c, src in parse_compounds(p.get("compounds", "")) if source_kind(src)[0] != "ccd")
        return n * max(1, int(p.get("conformers", 10) or 10))
    except (ValueError, TypeError, ImportError):
        return 0


def _long_ligand_list(j: Job) -> bool:
    return j.type == "LigandRestraints" and ligand_embeddings(j) > LIGAND_LIGHT_EMBEDDINGS


def light(j: Job) -> bool:
    """Runs on the CPU beside GPU jobs (LIGHT_JOBS, less a GPU_OPTIONAL job given a GPU and a LigandRestraints list of
    more than LIGAND_LIGHT_EMBEDDINGS embeddings; a reverting Subtract)."""
    return (j.type in LIGHT_JOBS and not wants_gpu(j) and not _long_ligand_list(j)) or _table_only(j)


def cpu_only(j: Job) -> bool:
    """Never on a GPU (CPU_JOBS, less a GPU_OPTIONAL job given a GPU; a reverting Subtract)."""
    return (j.type in CPU_JOBS and not wants_gpu(j)) or _table_only(j)


LIVE_ANY_INPUT = ("MotionCtf", "Pick", "TemplateMatch", "DeepPick", "FilamentNet", "Extract", "Class2D",
                  # a Live STA session's tomography jobs (tomo_stream.run, tomo_refine._live_refine)
                  "TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoPick", "TomoExtract", "TomoRefine3D")
# Fixed inputs needed before a live job can start. The micrographs or picks it follows can be empty.
LIVE_NEEDS = {"TemplateMatch": ("template",), "Pick": ("templates",), "Extract": ("select", "recenter"),
              "DeepPick": ("positives", "network"), "FilamentNet": ("positives", "network"),
              "TomoRefine3D": ("reference",), "TomoPick": ("reference",)}     # (a map file there: no job)


def _live_any(j: Job, project: Project | None = None) -> bool:
    """A live job of a type that starts whatever its input does: on this machine, or on a cluster lane with live_long
    on (project given: one long cluster job fed by the dashboard's inbox, cluster.feed)."""
    from .cluster import lane_of, long_lane
    if j.type not in LIVE_ANY_INPUT or not j.params.get("live"):
        return False
    return lane_of(j) is None or (project is not None and long_lane(project, j))


def live_ready(j: Job, status: dict, project: Project | None = None) -> bool:
    """A Live session's movie job or continuous Class2D (param live, this machine) starts whatever state its input is
    in - running, finished, paused, stopped, failed or not started yet: it does what its input has made and waits for
    more (pipeline._live, jobs._live_class2d), so stopping one stage never holds back, fails or stops the others. Not
    when an input is gone, nor before its LIVE_NEEDS inputs have finished (a DeepPick's good particles, the job whose
    network it takes) - a network job still running (itself live: it picks on after training) counts once its network
    is written (network_written; project given)."""
    if j.type == "Refine3D" and j.params.get("live") and j.params.get("live_tm_extract"):
        # jobinputs resolves the reconstruction to its image source (still extracting).
        # The worker reads only the frozen uid set of the finished live_round, not all of Extract.
        ex = j.params["live_tm_extract"]
        snapshot = (j.params.get("live_round") or {}).get("particles")
        return status.get(snapshot) in DONE_OK and all(
            status.get(i) in DONE_OK or (i == ex and status.get(i) in ("running", "suspended")) for i in j.inputs)
    if j.type == "Reconstruct" and j.params.get("live_snapshot"):
        # Only the session's Extract and its TM poses may still be growing. Both publish
        # per micrograph. Other inputs (e.g. a mask) must have finished normally.
        stream = {j.params.get("particles"), j.params.get("poses")}
        return len(stream) == 2 and stream.issubset(j.inputs) and all(
            status.get(i) in DONE_OK or (i in stream and status.get(i) in ("running", "suspended")) for i in j.inputs)
    if j.type == "Extract" and j.params.get("live_snapshot"):
        # A fixed selection of particles already extracted from a still-running picker.
        return (status.get(j.params.get("picks")) in ("running", "suspended") and
                all(i == j.params["picks"] or status.get(i) in DONE_OK for i in j.inputs))
    if not _live_any(j, project) or not all(status.get(i) not in (None, "deleted") for i in j.inputs):
        return False
    return live_waiting_for(j, status, project) is None


def live_waiting_for(j, status, project):
    """First fixed input still needed, unlike the live stream which may start empty."""
    for k in LIVE_NEEDS.get(j.type, ()):
        try:
            i = int(j.params.get(k) or 0)
        except (TypeError, ValueError):          # (a reference given as a file, not a job)
            i = 0
        if i and status.get(i) not in DONE_OK and not (
                k == "network" and project is not None and status.get(i) in ("running", "suspended")
                and network_written(project, j.type, i)):
            return k, i
    return None


def network_written(project: Project, type_: str, src) -> bool:
    """Whether a learned picker (DeepPick / FilamentNet job src, or the job whose network it reuses) has written the
    network a job of type_ picking with src's network loads (picknet.pt / filamentnet.pt, and what else that load
    needs: reused_network(need_weights=True) - a DeepPick's threshold)."""
    try:
        if type_ == "DeepPick":
            from .deeppick import reused_network
        elif type_ == "FilamentNet":
            from .filamentnet import reused_network
        else:
            return False
        return bool(reused_network(project, src, need_weights=True).get("path"))
    except (ValueError, KeyError, LookupError):
        return False



def _fail_queued(project: Project, j: Job, summary: dict) -> bool:
    """next_job's "it cannot run" for a job of its snapshot, written only while it is still queued / waiting: another
    queue (a second dashboard with other GPUs, api's _drive) may have started it since, and a failed status over a
    running job failed its dependents."""
    try:
        project.set_status(j, "failed", summary, _when=("queued", "waiting"))
        return True
    except ValueError:
        return False

def missing_live_snapshot(project: Project, j: Job, status: dict) -> bool:
    """Later template rounds can depend on a different snapshot than the original inputs."""
    if j.type != "Refine3D" or not j.params.get("live") or not j.params.get("live_tm_extract"):
        return False
    src = (j.params.get("live_round") or {}).get("particles")
    if status.get(src, "deleted") != "deleted":
        return False
    if src and src not in status:                 # added since the queue read its catalog snapshot
        try:
            if project.job(src).status != "deleted":
                return True                       # wait for a fresh pass
        except (KeyError, ValueError, LookupError):
            pass
    error = f"The particle snapshot for this round ({src}) was deleted or is missing."
    if _fail_queued(project, j, dict(project.summary_of(j), error=error)):
        status[j.id] = "failed"
    return True


def cleared_hold(project: Project, j: Job, marked: set, status: dict) -> bool:
    """A queued job one of whose inputs' files were cleared (clearing.py; marked = clearing.marked_ids of the catalog):
    True when it may not start now - it waits while they are made again, or is failed saying so (status updated).
    The one check of both queue drivers (next_job, api's _drive): input_status counts a failed rebuild that kept a
    row as finished, and the Python driver started a job on its partial micrographs."""
    from .clearing import blocked_text, job_needs
    gone = [x for x in job_needs(project, j, marked) if x["id"] != j.id]
    if any(x["state"] == "rerunning" for x in gone):
        return True
    if gone:
        if _fail_queued(project, j, dict(project.summary_of(j), error=blocked_text(gone))):
            status[j.id] = "failed"
        return True
    return False


def next_job(project: Project, stream_only: bool = False, light_only: bool = False, accept=None,
             where: str | None = None, claim=None) -> Job | None:
    """The oldest queued job whose inputs have all finished - or, for a streaming Class2D, whose Extract job is
    running (it runs beside that job; stream_only: only such jobs, for when another job holds the GPU; light_only:
    only LIGHT_JOBS, for the CPU beside it); queued jobs with a failed / cancelled input fail. where: "local" only
    jobs for this machine, "cluster" only jobs on a cluster lane, None any. claim(job): called on a job that could run
    now, the last word (it takes its GPU slots: claim_job): False goes on to the next job."""
    from .cluster import lane_of
    jobs = project.jobs(include_deleted=True)
    status = input_status(project, jobs)
    from .clearing import marked_ids
    from .review import check_queued, project_gate
    gate = project_gate(project)                 # (read once per pass: project.json)
    marked = marked_ids(jobs)                    # cleared jobs (clearing.py): none in most projects
    for r in jobs[jobs["status"] == "queued"].itertuples():
        j = project.job(int(r.id))
        if marked and cleared_hold(project, j, marked, status):   # files it reads were cleared: it waits while
            continue                                                 # they are made again, else fails
        if missing_live_snapshot(project, j, status):
            continue
        live = live_ready(j, status, project)
        if live and j.type == "Class2D" and not j.params.get("stream") and lanes.user_clusters() \
                and not all(status.get(i) in DONE_OK for i in j.inputs):
            live = False                         # (streaming unchecked on its page: a regular job, after its input)
        bad = [] if live else [i for i in j.inputs if status.get(i, "deleted") in DONE_BAD]
        if bad and _live_any(j, project):           # a stream can resume, but a deleted input cannot
            need = {int(j.params[k]) for k in LIVE_NEEDS.get(j.type, ()) if str(j.params.get(k)).isdigit()}
            bad = [i for i in bad if i in need or status.get(i, "deleted") == "deleted"]
        if bad:
            names = ", ".join(project.job(i).name for i in bad if i in status)
            if _fail_queued(project, j, dict(error=f"input {names or bad} did not finish")):
                status[j.id] = "failed"
            continue
        if where is not None and (lane_of(j) is not None) != (where == "cluster"):
            continue
        if streaming(j) and beside(project, j, status) is not None:
            if light_only and not light(j):
                continue  # the dashboard's CPU pass cannot take this GPU stream (refused its GPU: it waits)
            if claim is not None and not claim(j):
                continue
            return j
        if light_only and not light(j) and not (accept is not None and cpu_only(j)):
            continue                 # (the CPU pass takes any CPU job: a long LigandRestraints list is not light but never needs a GPU)
        done = live or all(status.get(i) in DONE_OK for i in j.inputs)
        # A template refinement still needs review of its finished map when the project gate is on.
        if done and (not live or j.params.get("live_tm_extract")) and not check_queued(project, j, gate):
            continue
        up = None if done or stream_only or streaming(j) else beside(project, j, status)
        if not stream_only and not done and up is None:
            continue
        try:
            if accept is not None and not accept(j):      # e.g. its GPUs are taken: a later job may still run
                continue
        except ValueError as e:                           # it can never start (place): it fails, the others still run
            if _fail_queued(project, j, dict(project.summary_of(j), error=str(e))):
                status[j.id] = "failed"
            continue
        if not stream_only and (done or up is not None):
            if claim is not None and not claim(j):
                continue
            return j
    return None


def movie_chain(project: Project, job, claimed_only: bool = False) -> list[Job]:
    """A movie job and the queued movie jobs right after it (MotionCtf -> Pick -> Extract) whose other inputs have
    finished: pipeline.run does them together, overlapped, reading each movie once. In the chain's own process the
    jobs start() marked running for it (run_pid = this process) count as queued; claimed_only (a process the queue
    started): only those - a job queued after start() chose the chain is the queue's to start (taken here too, the
    queue could start it beside it at the same time). A job on another lane is left to that lane."""
    from .cluster import lane_of
    j = project.job(job)
    chain = [j]
    where = (lane_of(j) or {}).get("name")
    jobs = project.jobs()
    status = dict(zip(jobs["id"].astype(int), jobs["status"]))
    nxt = {"MotionCtf": ("Pick", "micrographs"), "Pick": ("Extract", "picks")}
    mine = lambda c: (c.status == "queued" and not claimed_only) or (
        c.status == "running" and c.params.get("run_pid") == j.params.get("run_pid") and j.status == "running"
        and c.params.get("run_host") == j.params.get("run_host"))
    while chain[-1].type in nxt:
        typ, key = nxt[chain[-1].type]
        cand = [project.job(int(r.id)) for r in jobs[jobs["status"].isin(["queued", "running"]) & (jobs["type"] == typ)].itertuples()]
        cand = [c for c in cand if mine(c) and (lane_of(c) or {}).get("name") == where]
        # A chain shares one lifetime: a batch member would never receive the session's end signal.
        cand = [c for c in cand if not c.params.get("live_snapshot") and int(c.params.get(key, -1)) == chain[-1].id
                and (c.status == "running" or bool(c.params.get("live")) == bool(j.params.get("live")))
                and all(i == chain[-1].id or status.get(i) in DONE_OK for i in c.inputs)]
        if not cand:
            break
        chain.append(cand[0])
    return chain


_RUNNING_HERE: set = set()                      # (project root, job id) that run_job runs in this process now: stop()
                                                # tells a job inside this process from one only marked with its pid


def run_job(project: Project, job, log=print, auto_select: bool = True, chain=None):
    """Run a queued job (on the caller's thread); after a classification, a waiting Select job. chain: the movie
    jobs to run together (default movie_chain; a cluster node gets the chain submitted with it)."""
    keys = {_here_key(project, project.job(job).id)}
    _RUNNING_HERE.update(keys)
    try:
        return _run_job(project, job, log, auto_select, chain, keys)
    finally:
        _RUNNING_HERE.difference_update(keys)
        from .project import OWN_RUNS
        for k in keys:                            # (_here_key and own_run_key: the same (root, id) key)
            OWN_RUNS.pop(k, None)
        try:                    # what the job's objects still hold on the GPU goes before the next job of this process
            if "torch" in sys.modules:      # plans its memory (cluster chain segments, api inline, MCP): gpu.py
                from . import gpu           # (no torch imported: nothing held, and none imported for it)
                gpu.release_between_jobs()
        except Exception as e:  # noqa: BLE001 - never the job's outcome
            log(f"[gpu] memory not released after the job: {type(e).__name__}: {e}")


def _here_key(project: Project, job_id: int) -> tuple:
    return os.path.normcase(os.path.abspath(project.root)), int(job_id)


# Processes start() made whose pid it could not record (set_run_pid failed: the catalog locked past BUSY_S, say), by
# (root, job id): their jobs stay marked running under this process's pid until the child writes its own (run_job's
# set_status; a movie chain after OWN_PID_WAIT_S), which can come after the reaper's 60 s - and _never_started read
# such a job as a start that failed, marked it failed, and a resume started a second process beside the first.
# While the child lives (poll() is None) the job is not reaped, a resume is refused and stop() ends
# the child. An entry goes only when the child has ended or a job of it records the child's pid (the retry below, or
# the child's own write) - a job stopped before the retry keeps it through its process's SIGTERM grace. Accepted
# limit: the map is this process's memory; a dashboard restarted in the few seconds before the child writes its own
# pid (run_job's first write; a movie chain after OWN_PID_WAIT_S) sees the job under the old dashboard's pid again.
_UNRECORDED: dict = {}
_UNRECORDED_LOCK = threading.Lock()
RECORD_RETRY_S = 3.0


def unrecorded_child(root: str, job_id: int):
    """The live process start() made for this job whose pid it could not record, else None."""
    key = (os.path.normcase(os.path.abspath(root)), int(job_id))
    with _UNRECORDED_LOCK:
        proc = _UNRECORDED.get(key)
    if proc is None:
        return None
    if proc.poll() is None:
        return proc
    with _UNRECORDED_LOCK:
        if _UNRECORDED.get(key) is proc:
            _UNRECORDED.pop(key, None)
    return None


def _forget_unrecorded(root: str, ids, proc):
    with _UNRECORDED_LOCK:
        for i in ids:
            key = (os.path.normcase(os.path.abspath(root)), int(i))
            if _UNRECORDED.get(key) is proc:
                _UNRECORDED.pop(key, None)


def _record_later(project: Project, chain: list, proc, kills_then):
    """set_run_pid once more on a thread, RECORD_RETRY_S later (better to end with the child's pid recorded): for the
    chain's jobs still recorded under this process's pid, whatever their status now (one stopped meanwhile ran in that
    child too, which may still be in its SIGTERM grace) - the child may have written its own by then. The map entry
    goes only when the child has ended or one of the jobs records its pid."""
    def retry():
        time.sleep(RECORD_RETRY_S)
        try:
            if proc.poll() is None:
                mine = [c for c in (project.job(c.id) for c in chain)
                        if c.params.get("run_pid") == os.getpid() and c.params.get("run_host") == socket.gethostname()]
                if mine:
                    project.set_run_pid(mine, proc.pid, oom_kills=kills_then)
                    print(f"[queue] {', '.join(c.name for c in mine)}: process {proc.pid} recorded", flush=True)
            if proc.poll() is not None or any(project.job(c.id).params.get("run_pid") == proc.pid for c in chain):
                _forget_unrecorded(project.root, [c.id for c in chain], proc)
        except Exception as e:                   # noqa: BLE001 - the map keeps it alive until the child writes its pid
            print(f"[queue] {', '.join(c.name for c in chain)}: recording process {proc.pid} failed again: {e!r}",
                  flush=True)
    threading.Thread(target=retry, name="record-pid", daemon=True).start()


def _run_job(project: Project, job, log, auto_select, chain, keys):
    from . import pipeline as pl
    from .jobs import registry
    j = project.job(job)
    if chain:
        chain = [project.job(c) for c in chain]
    elif j.type in MOVIE_JOBS:
        j = _own_pid(project, j)
        chain = movie_chain(project, j, claimed_only=_FROM_QUEUE and j.status == "running")
        _not_mine(project, chain, log)
    else:
        chain = [j]
    new = {_here_key(project, c.id) for c in chain} - keys     # a movie chain: every job of it runs here
    keys |= new
    _RUNNING_HERE.update(new)
    hold = own_hold(project, j, log)              # (run here, not by the queue: its slots, waited for)
    from .gpulock import chain as job_chain, release_process_holds
    tok = getattr(hold, "token", None)
    try:                                          # from here on the lease goes back however the run ends (setup too)
        with job_chain(tok) if tok is not None else contextlib.nullcontext():
            live = any(c.params.get("live") for c in chain)
            with contextlib.nullcontext() if live else project.job_catalog():
                return _run_job_held(project, j, chain, log, auto_select, hold)
    finally:
        if hold is not None:
            release_process_holds(hold)


def _run_job_held(project, j, chain, log, auto_select, hold):
    """_run_job from its GPU lease on (given back early by its own finally, and by the caller's on a setup error)."""
    from . import pipeline as pl
    from .jobs import registry
    apply_share()
    from . import audit
    summaries = {}
    if _FROM_QUEUE:                               # started for a claim: only while the rows still carry it (a Stop that
        tokens = _started_for()                   # came while the queue was starting this process marks the job, and
        for c in list(chain):                     # this run must not write "running" over it)
            summaries[c.id] = {k: v for k, v in project.summary_of(c).items() if k not in _RUN_NOTES}
            try:
                project.set_status(c, "running", summaries[c.id], _when=("running",), _run_attempt=tokens.get(c.id))
                if tokens.get(c.id) and project.job(c.id).params.get("stop_requested") == tokens[c.id]:
                    raise ValueError("stop requested")
            except ValueError:
                if c.id == j.id:
                    raise StoppedBeforeRun(f"{j.name} was stopped while it was being started: not run") from None
                chain.remove(c)                   # (a chain member stopped meanwhile: the others run without it)
    env = audit.run_environment(j)                # (job.started: where and on what code it runs)
    _pin_settings(project, chain)                 # (before this run records its code)
    for c in chain:
        cj = project.job(c.id)
        audit.record(project, "job.started", cj, **env, params={k: v for k, v in cj.params.items()
                                                                  if k not in ("run_pid", "run_host", "run_proc")})
    for c in chain:                               # an error from an earlier attempt no longer applies (nor an input it
        if c.id not in summaries:                 # followed then: pipeline._follow notes it again)
            project.set_status(c, "running", {k: v for k, v in project.summary_of(c).items() if k not in _RUN_NOTES})
    from .project import OWN_RUNS, own_run_key
    for c in chain:                               # the run this process carries out: its end is written only while the
        cp = project.job(c.id).params             # row still names it (Project._run_moved)
        OWN_RUNS[own_run_key(project.root, c.id)] = (cp.get("run_pid"), cp.get("run_started"))
    live = any(project.job(c.id).params.get("live") for c in chain)    # this run obeys the Live session (pause, end,
    for c in chain:                               # stop): one the session took over while it ran as an ordinary job,
        project.set_params(c, run_live=live)      # not (livesession._status says so; pipeline.run: live as it starts)
    try:
        if j.type in MOVIE_JOBS:
            pl.run(project, chain, log=log)
        else:
            from .moviejobs import movie_registry
            spec = registry().get(j.type) or movie_registry().get(j.type)    # ManualPick: its Pick all
            if spec is None:
                raise ValueError(f"{j.type} jobs cannot run from the queue")
            from .diagnostics import collection
            from .live import live_maps
            with live_maps(project, j), collection(project, j):   # 3D jobs: their maps as they change, for the
                spec.run(project, j, log=log)                     # dashboard; their micrographs' tilt (3DFSC)
    except BaseException as e:                    # noqa: BLE001 - recorded on the job, re-raised for the caller
        from .cluster import TimeUp, WALLTIME_TEXT
        from .errorhelp import error_text, hint
        if isinstance(e, TimeUp) or WALLTIME_TEXT in str(e):    # (a cluster node near its time limit, between rounds:
            for c in chain:                                     # queued again as itself - cluster._continue)
                c = project.job(c.id)
                if c.status == "running" or (c.status == "failed" and WALLTIME_TEXT in str(
                        project.summary_of(c).get("error") or "")):
                    n = int(c.params.get("walltime_continued") or 0) + 1
                    project.update_params(c, walltime_continued=n)
                    project.set_status(project.job(c.id), "queued", dict(
                        {k: v for k, v in project.summary_of(c).items() if k not in ("error", "hint")},
                        continued=f"ended between rounds near the cluster job's time limit ({n} time"
                                  f"{'s' if n > 1 else ''}): one new submission goes on with it"))
            raise
        from .errorhelp import error_kind         # (what kind of failure, for who reads it by rule: a Live node)
        why = dict(error=error_text(e), error_kind=error_kind(e), **({"hint": h} if (h := hint(e)) else {}))
        for c in chain:
            c = project.job(c.id)                 # (as it is now: what the job has written to its parameters stays)
            if c.status == "running":
                try:
                    project.set_status(c, "failed", {k: v for k, v in dict(project.summary_of(c), **why).items()
                                                     if not (k == "error_kind" and v is None)})
                except Superseded as e2:          # (another run of it since: that run's row stays as it is)
                    log(f"[queue] {e2}")
        raise
    finally:
        if hold is not None:
            from .gpulock import release_process_holds
            release_process_holds(hold)
    from .clearing import after_run
    from .frames import after_run as frame_after
    from .particleindex import after_run as index_after
    for c in chain:                               # a run again after a clear: checked against what it was
        after_run(project, c)
        index_after(project, c, log)              # (the Extract form's indices: particleindex.py)
        try:                                      # made on a map in a region's frame: its files on the consensus too
            frame_after(project, project.job(c.id))
        except Exception as e:                    # noqa: BLE001 - a header note, never the job's result
            log(f"note: map origins not set ({e!r})")
    j = project.job(j.id)
    if auto_select and (j.type in AUTO_SELECT or (j.type == "InitialModel" and has_classes(j))) and j.status == "finished" \
            and not _has_select(project, j):
        waiting_select(project, j)
    return j


_RUN_NOTES = ("error", "error_kind", "gpu_wait", "follows", "follows_done", "follows_total", "follows_status")


class StoppedBeforeRun(ValueError):
    """The job's process, started by a queue, found its job stopped since the claim it was started for: it runs
    nothing and writes nothing."""


def _started_for() -> dict:
    """{job id: run_attempt} this process was started for (start() passes it: RUN_ATTEMPT_ENV)."""
    try:
        return {int(k): v for k, v in json.loads(os.environ.get(RUN_ATTEMPT_ENV) or "{}").items()}
    except (ValueError, TypeError, AttributeError):
        return {}


OWN_PID_WAIT_S = 30.0
_FROM_QUEUE = False             # this process was started by start() (main): its jobs get its number just after it began


def _own_pid(project: Project, j: Job) -> Job:
    """The job as recorded once start() has written this process as its own (set_run_pid, just after the process
    began). Its chain is the jobs start() claimed for it, which then have this process's number too: read before, the
    job could carry the new number and its Pick / Extract still the dashboard's, and the chain was the MotionCtf alone
    while the Pick and Extract stayed marked running for this process - reaped as failed when it ended (a live session
    counted that as a failure and resumed them)."""
    t0 = time.perf_counter()
    while (_FROM_QUEUE and j.params.get("run_pid") == os.getppid() and j.params.get("run_host") == socket.gethostname()
           and time.perf_counter() - t0 < OWN_PID_WAIT_S):
        time.sleep(0.2)
        j = project.job(j.id)
    return j


def _not_mine(project: Project, chain: list[Job], log=print):
    """Movie jobs marked running for this process that its chain does not run (claimed by start() but no longer
    queued after its input, e.g.): back in the queue, never left "running" under a process that does not run them -
    except one another thread of this process runs (run_job's _RUNNING_HERE: an inline job)."""
    ids = {c.id for c in chain}
    rows = project.jobs()
    for r in rows[(rows["status"] == "running") & rows["type"].isin(MOVIE_JOBS)].itertuples():
        c = project.job(int(r.id))
        if c.id not in ids and c.params.get("run_pid") == os.getpid() and c.params.get("run_host") == socket.gethostname():
            if _here_key(project, c.id) in _RUNNING_HERE:      # another thread of this process runs it (api inline):
                continue                                       # not a claim left over
            try:                                               # only the claim read: an inline run that ended between
                project.set_status(c, "queued", {k: v for k, v in project.summary_of(c).items() if k != "error"},
                                   _when=("running",), _run=(c.params.get("run_pid"), c.params.get("run_started")))
            except ValueError:                                 # the look and here (finished) or a new run is not put
                continue                                       # back in the queue
            log(f"{c.name} was marked running for this process, which does not run it: queued again")


def _has_select(project: Project, job: Job) -> bool:
    """A Select job of this classification made ahead (queued / waiting) or already done."""
    sel = project.jobs("Select")
    return any(project.job(int(r.id)).params.get("source") == job.id for r in sel.itertuples()
               if r.status in ("queued", "waiting", "running", "finished"))


def queue_state(project: Project, jobs=None) -> dict:
    """Queued, waiting and running jobs (names, oldest first) for the dashboard. jobs: project.jobs() read already."""
    jobs = project.jobs() if jobs is None else jobs
    pick = lambda st: [n for n in jobs[jobs["status"] == st]["name"]]
    return dict(running=pick("running"), queued=pick("queued"), waiting=pick("waiting"))


def job_gpus(job: Job) -> list[int] | None:
    """The GPUs a job names (its gpus setting: nvidia-smi indices), None when the queue chooses."""
    from . import gpu
    return gpu.named(job.params.get("gpus", "auto"))


def job_count(job: Job) -> int | None:
    """How many GPUs the queue finds for a job that names none: one by default ("auto", and always for ONE_GPU types),
    n for "any:n", None for "all" (every free one)."""
    from . import gpu
    return 1 if getattr(job, "type", "") in ONE_GPU else gpu.wanted(job.params.get("gpus", "auto"))


@functools.lru_cache(maxsize=8)
def _nvidia_index(ids: tuple) -> list[int] | None:
    """nvidia-smi numbers of GPU UUIDs (or their prefixes, as CUDA_VISIBLE_DEVICES takes them); None if unknown."""
    from .gpulock import gpu_table
    table = [(r["index"], r["uuid"]) for r in gpu_table(0.0)]
    if not table:
        return None
    got = []
    for x in ids:
        hit = [i for i, u in table if u.startswith(x)]
        if len(hit) != 1:
            return None
        got.append(hit[0])
    return got


def queue_gpus() -> list[int]:
    """_queue_gpus_main's GPUs and, when envs.yaml names worker environments (envs.py), their slots (1000 * k + i) - unless
    CELERIS_QUEUE_GPUS / CELERIS_GPUS lists the GPUs itself (it may name those slots too)."""
    return _with_env_slots(_queue_gpus_main())


def _with_env_slots(gs: list[int]) -> list[int]:
    """gs (the main environment's GPUs) and the slots of the environments that answer now."""
    if not envs.configured() or (os.environ.get("CELERIS_QUEUE_GPUS") or os.environ.get("CELERIS_GPUS") or "").strip():
        return gs
    from .gpulock import gpu_table
    return [g for g in gs if g < envs.STRIDE] + sorted(r["index"] for r in gpu_table() if r.get("env"))


def _queue_gpus_main() -> list[int]:
    """The GPUs (nvidia-smi numbers) the local queue places jobs on: CELERIS_QUEUE_GPUS / CELERIS_GPUS (e.g. "0,2,3":
    a shared machine whose other GPUs are someone else's; UUIDs or their prefixes too, as CUDA_VISIBLE_DEVICES), else
    the GPUs this process was given in CUDA_VISIBLE_DEVICES (numbers or UUIDs: the dashboard started on GPUs 0, 2, 3
    sees them as its 0, 1, 2, but its jobs are started with physical numbers), else every GPU. A list naming a GPU
    nvidia-smi does not know raises ValueError (before UUIDs were read, int() of one ended the dashboard's queue
    thread without a word)."""
    if lanes.user_clusters():
        from . import gpu
        from .gpulock import gpu_table
        # Numeric masks and the legacy synthetic slot are not devices on a login node.
        if not (table := gpu_table()) and gpu.machine_count(table) == 0:
            return []
    env = (os.environ.get("CELERIS_QUEUE_GPUS") or os.environ.get("CELERIS_GPUS")
           or "").replace(" ", "")
    if env:
        ids = [x for x in env.split(",") if x]
        if all(x.isdigit() for x in ids):
            return sorted({int(x) for x in ids})
        got = _nvidia_index(tuple(ids))
        if got is None:
            raise ValueError(f"CELERIS_QUEUE_GPUS / CELERIS_GPUS {env!r}: GPU numbers, or UUIDs (or their prefixes) "
                             "that name one GPU of nvidia-smi's each")
        return sorted(set(got))
    vis = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").replace(" ", "")
    if os.environ.get("HIP_VISIBLE_DEVICES") is not None or os.environ.get("ROCR_VISIBLE_DEVICES") is not None:
        from .gpulock import gpu_table, visible_indices       # (ROCm: ROCR, then HIP / CUDA among those)
        got = visible_indices(gpu_table())
        if got is not None:
            return got
    if vis and not os.environ.get("CELERIS_MIG_PICKED"):       # (gpu.settle_slices chose it for this process's own use)
        ids = [x for x in vis.split(",") if x]
        if ids and all(x.lstrip("-").isdigit() for x in ids):
            ids = ids[:next((k for k, x in enumerate(ids) if int(x) < 0), len(ids))]   # CUDA stops at a negative
            if ids or os.environ.get("CELERIS_DEVICE") != "cpu":                       # (the CPU: one place, as below)
                return [int(x) for x in ids]
            return [0]
        got = _nvidia_index(tuple(ids))
        if got is not None:
            return got
    from .gpulock import gpu_table, own_rows
    table = own_rows(gpu_table())
    if any(r.get("parent_uuid") or r.get("vendor") in ("amd", "intel") for r in table):  # MIG: the slices it may use,
        # of which CUDA would show it one; AMD / Intel: the GPUs this process may use (amdgpu / intelgpu.table: no GPU
        # context needed; Intel: those ZE_AFFINITY_MASK names, when it is set)
        from .gpulock import visible_indices
        vis = visible_indices(table) if any(r.get("vendor") == "intel" for r in table) else None
        return [r["index"] for r in table if vis is None or r["index"] in vis]
    from . import gpu
    return list(range(max(1, gpu.machine_count(table))))     # (the dashboard: nvidia-smi's, no GPU context of its own)


class QueueGpuList:
    """queue_gpus() as a long-running queue keeps it (the dashboard's): read once, and read again before the next
    claim when nvidia-smi starts answering after a start without it - then the list was places in an inherited UUID
    mask (or the backend's numbers), which nvidia-smi's numbers would read as other GPUs. now() raises ValueError while
    the new list cannot be read: the queue starts nothing meanwhile."""

    def __init__(self):
        from .gpulock import gpu_table
        self.gpus = queue_gpus()
        self.with_smi = bool(gpu_table())

    def now(self) -> list[int]:
        from .gpulock import gpu_table
        if not self.gpus and lanes.user_clusters():
            self.gpus = queue_gpus()
        if not self.with_smi and gpu_table():
            _nvidia_index.cache_clear()          # (its answer without nvidia-smi, None, was kept)
            self.gpus, self.with_smi = queue_gpus(), True
        if envs.configured():                    # (a worker environment that answers later, or no longer: its slots)
            self.gpus = _with_env_slots(self.gpus)
        return self.gpus


def gpus_in_use(project: Project, gpus, slotted=()) -> dict[int, int]:
    """Job processes on each GPU of gpus (nvidia-smi numbers; an int n: GPUs 0 .. n-1). A running job that did not
    record its GPUs - started by an older dashboard or a script - counts on all of them. A movie chain's jobs share
    one process: counted once. A job stopped (or just finished, failed) whose process has not ended yet still holds
    its GPU's memory: its GPUs stay taken until then."""
    import json as _json
    use = {g: 0 for g in (range(gpus) if isinstance(gpus, int) else gpus)}
    seen = set()

    def add(params):
        key = (params.get("run_pid"), params.get("run_host"))
        if key in seen:
            return
        seen.add(key)
        for g in params.get("run_gpus") or list(use):
            if g in use:
                use[g] += 1
    jobs = project.jobs()
    for r in jobs[jobs["status"] == "running"].itertuples():
        j = project.job(int(r.id))
        if not j.params.get("run_gpus") and int(r.id) in slotted:
            continue                           # (an inline job holding its own slots: the ledger says where it runs;
            #                                    counted on every GPU, its project's ticket kept free cards nobody took)
        if j.params.get("run_device") not in ("cpu", "cluster") and j.params.get("run_host") == socket.gethostname() \
                and project.is_running(j):     # (cluster, another machine: their GPUs; asked first - no file reads)
            add(j.params)
    for r in jobs[(jobs["status"] != "running") & (jobs["updated"] > time.time() - 3600)].itertuples():
        params = _json.loads(r.params)
        if "run_gpus" in params and params.get("run_device") != "cpu" and _job_process_alive(project, params):
            add(params)
    return use


def _windows_command_line(pid: int) -> str | None:
    """A process's command line on Windows (NtQueryInformationProcess, ProcessCommandLineInformation); None when it cannot
    be read."""
    import ctypes
    from ctypes import wintypes as w

    class UnicodeString(ctypes.Structure):
        _fields_ = [("Length", w.USHORT), ("MaximumLength", w.USHORT), ("Buffer", ctypes.c_void_p)]
    k32, nt = ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll")
    k32.OpenProcess.restype, k32.OpenProcess.argtypes = w.HANDLE, [w.DWORD, w.BOOL, w.DWORD]
    k32.CloseHandle.argtypes = [w.HANDLE]
    ask = nt.NtQueryInformationProcess
    ask.restype, ask.argtypes = ctypes.c_long, [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.ULONG, ctypes.POINTER(w.ULONG)]
    h = k32.OpenProcess(0x1000, False, pid)              # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        buf = ctypes.create_string_buffer(ctypes.sizeof(UnicodeString) + 65536 + 2)      # (a command line: < 32768 characters)
        if ask(h, 60, buf, len(buf), ctypes.byref(w.ULONG())) != 0:
            return None
        u = UnicodeString.from_buffer(buf)
        return ctypes.wstring_at(u.Buffer, u.Length // 2) if u.Buffer else None
    finally:
        k32.CloseHandle(h)


def _windows_argv(cmd: str) -> list[str]:
    """A Windows command line's arguments, split as the program itself gets them (CommandLineToArgvW)."""
    import ctypes
    from ctypes import wintypes as w
    split, free = ctypes.WinDLL("shell32").CommandLineToArgvW, ctypes.WinDLL("kernel32").LocalFree
    split.restype, split.argtypes = ctypes.POINTER(w.LPWSTR), [w.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    free.argtypes = [ctypes.c_void_p]
    n = ctypes.c_int()
    v = split(cmd, ctypes.byref(n))
    if not v:
        return []
    try:
        return [v[i] for i in range(n.value)]
    finally:
        free(v)


def _runs_job_of(argv: list[str], root: str) -> bool:
    """argv is start()'s `python -m celeris.scheduler <root> <job>` (root compared as pathmap.key does: Windows ignores
    the letter case, and C:\\proj is not C:\\proj-other)."""
    k = argv.index("celeris.scheduler") if "celeris.scheduler" in argv else len(argv)
    return k + 1 < len(argv) and pathmap.key(os.path.abspath(argv[k + 1])) == pathmap.key(os.path.abspath(root))


def _job_process_alive(project: Project, params: dict) -> bool:
    """The process start() ran a job in is still there (on this host; its command line names this module and the
    project, so a process id used again by another program does not count)."""
    pid, host = params.get("run_pid"), params.get("run_host")
    if pid is None or host != socket.gethostname() or int(pid) == os.getpid():
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            cmd = f.read().split(b"\0")
        return b"celeris.scheduler" in cmd and project.root.encode() in cmd
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x00100000, False, int(pid))
            if h:
                res = ctypes.windll.kernel32.WaitForSingleObject(h, 0)
                ctypes.windll.kernel32.CloseHandle(h)
                if res == 0x00000102:
                    rec = params.get("run_proc")
                    if isinstance(rec, dict) and rec.get("pid") == int(pid) and rec.get("start") is not None:
                        now = proc_record(int(pid))
                        if now is not None and now["start"] != rec["start"]:
                            return False                     # reused pid, even if its command line is unreadable
                    cmd = _windows_command_line(int(pid))          # (not readable: taken for the job's)
                    return cmd is None or _runs_job_of(_windows_argv(cmd), project.root)
        except Exception:
            pass
        return False
    try:
        out = subprocess.check_output(["ps", "-p", str(int(pid)), "-o", "command="], text=True)
        return f"celeris.scheduler {project.root} " in out
    except Exception:
        return False


@functools.lru_cache(maxsize=64)
def _log_auto_gpu_skip(index: int, name: str) -> None:
    logging.getLogger(__name__).warning(
        "Skipping GPU %d%s for automatic placement. It cannot run this install's PyTorch build. "
        "Run install again if the GPUs have changed.",
        index, f" ({name})" if name else "")


def _auto_cuda_rule(job: Job):
    """installer.cuda_blocked_rule for an automatic queue job on CUDA, else None (a job's own GPUs are its choice)."""
    from . import gpu

    setting = str(job.params.get("gpus") or "auto").replace(" ", "").lower()
    if setting != "auto" or gpu._env_kind() not in ("", "cuda"):
        return None
    from .installer import cuda_blocked_rule
    return cuda_blocked_rule()


def _held_on_mask(hold, gpus, selectors) -> bool:
    """Whether a queue hold's GPU numbers index the inherited UUID mask (claim_job without nvidia-smi), not the
    nvidia-smi numbers: each held device is the mask's entry at its number (the mask may name it by a UUID prefix)."""
    uu = list(getattr(hold, "uuids", None) or [])
    if not selectors or not gpus or len(uu) != len(gpus) or any(not 0 <= g < len(selectors) for g in gpus):
        return False
    norm = lambda u: str(u).strip().lower().removeprefix("gpu-")       # noqa: E731
    return all(norm(selectors[g]) and norm(u).startswith(norm(selectors[g])) for g, u in zip(gpus, uu))


def _held_cuda_uuids(hold, gpus) -> list[str]:
    """The UUIDs a queue hold took for these GPUs, in their order, when each is a CUDA card's or slice's; else []."""
    uu = list(getattr(hold, "uuids", None) or [])
    if not gpus or len(uu) != len(gpus) or any(not str(u).startswith(("GPU-", "MIG-")) for u in uu):
        return []
    hg = list(getattr(hold, "gpus", None) or [])
    if sorted(hg) == sorted(gpus) and hg != list(gpus):
        uu = [uu[hg.index(g)] for g in gpus]
    return uu


def queue_positional() -> bool:
    """Whether the queue's GPU numbers are places in an inherited CUDA UUID mask (queue_gpus read them from it: no
    CELERIS_QUEUE_GPUS / CELERIS_GPUS, no ROCm mask) rather than physical numbers. Only then may a number be read as
    an entry of that mask; an explicit numeric override keeps the release candidate's physical numbers."""
    if (os.environ.get("CELERIS_QUEUE_GPUS") or os.environ.get("CELERIS_GPUS") or "").strip():
        return False
    if os.environ.get("HIP_VISIBLE_DEVICES") is not None or os.environ.get("ROCR_VISIBLE_DEVICES") is not None:
        return False
    return bool(_cuda_uuid_mask())


def _rocm_mask_numbers() -> bool:
    """Whether this process inherited a ROCm mask (ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES) of numbers only (a
    mask of UUIDs: left as it was)."""
    vals = [os.environ.get(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")]
    if all(v is None for v in vals):
        return False
    ids = [x for v in vals if v for x in v.replace(" ", "").split(",") if x]
    return bool(ids) and all(x.lstrip("-").isdigit() for x in ids)


def _rocm_backend() -> bool:
    """Whether this machine's GPUs are ROCm's (the probe's vendor, as gpulock.claim_table reads it): a batch scheduler
    sets ROCR / HIP masks beside CUDA_VISIBLE_DEVICES on NVIDIA nodes too, where they must change nothing."""
    from . import gpu
    try:
        vendor = str(gpu.probe().get("vendor") or "")
    except Exception:                          # noqa: BLE001 - not known: not ROCm (the release candidate's way)
        return False
    return "AMD" in vendor or "ROCm" in vendor


def _cuda_uuid_mask() -> list[str]:
    """The inherited CUDA visibility selectors when the mask contains UUIDs."""
    vis = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").replace(" ", "")
    ids = [x for x in vis.split(",") if x]
    return ids if any(not x.lstrip("-").isdigit() for x in ids) else []


def _auto_gpu_pool(job: Job, pool, table=None):
    """Skip cards known to be incompatible. An install under a visibility mask only probes the cards it sees."""
    if envs.configured():                         # (worker environments: not where envs.yaml keeps this type away)
        pool = [g for g in pool if envs.allowed(job.type, g)]
    blocked_uuid = _auto_cuda_rule(job) if pool else None
    if blocked_uuid is None:
        return pool
    from . import gpu, gpulock
    rows = gpulock.gpu_table() if table is None else table
    if not rows:
        rows = gpu.probe()["gpus"]
        visible = [] if _cuda_uuid_mask() else gpulock.visible_indices([])
        if visible:
            rows = [dict(r, index=g) for r, g in zip(rows, visible)]
    blocked = {r["index"]: r.get("name") or "" for r in rows
               if blocked_uuid([r.get("uuid"), r.get("parent_uuid")])}
    for g in pool:
        if g in blocked:
            _log_auto_gpu_skip(g, blocked[g])
    return [g for g in pool if g not in blocked]


def place(job: Job, use: dict[int, int], per_gpu: int = 1, others_waiting: bool | int = False,
          free_gb=None, *, eligible=None, exclusive=()) -> list[int] | None:
    """The GPUs to start a job on now, or None: its own (a list in its gpus setting) when each has room; else job_count's
    number of free ones, the idle first, then the most free memory, or None until that many are free; "all" takes the
    idle GPUs but one for each other ready job (others_waiting a count; True: just one). A GPU has room while it runs
    fewer than per_gpu jobs (per_gpu > 1: sharing, and only with free_gb(g) >= 4 GB when the GPU already runs a job).
    For auto placement the installer can restrict the eligible GPUs. claim_job reads that list before the ledger gate.
    exclusive: GPUs in exclusive-process mode (gpu.exclusive_gpus): one job each, whatever per_gpu says (a second process
    there fails "busy or unavailable")."""
    def room(g):
        n = use.get(g, 0)
        return n == 0 or (g not in exclusive and n < per_gpu and (free_gb is None or free_gb(g) >= 4.0))
    want = job_gpus(job)
    if want is not None:
        return want if all(g in use and room(g) for g in want) else None
    if eligible is None:
        eligible = _auto_gpu_pool(job, use)
    free = [g for g in sorted(use) if g in eligible and room(g)]
    free.sort(key=lambda g: (use[g], envs.order_of(g), -(free_gb(g) if free_gb is not None else 0.0)))
    if not free:
        return None
    k = job_count(job)
    groups = {}                                # one environment's GPUs only (a torch build is CUDA or XPU, not both)
    for g in free:
        groups.setdefault(envs.order_of(g), []).append(g)
    if k is not None:
        return next((grp[:k] for grp in groups.values() if len(grp) >= k), None)
    free = next(iter(groups.values()))
    if others_waiting is True or use[free[0]] > 0:
        return free[:1]
    idle = [g for g in free if use[g] == 0]
    return idle[:max(1, len(idle) - int(others_waiting or 0))]


def can_ever_start(job: Job, use: dict[int, int]) -> bool:
    """True, or ValueError for a gpus setting this queue can never give (next_job's accept: the job fails with this
    reason; it waited in the queue for ever, without a word)."""
    if (job.type in GPU_OPTIONAL and not wants_gpu(job)) or _table_only(job):
        return True                            # (gpus "cpu": no GPU asked for; a revert asks for none)
    if not use and (light(job) or lanes.user_clusters()):
        return True                            # (a queue without GPUs, CUDA_VISIBLE_DEVICES=-1: the CPU takes it)
    want = job_gpus(job)
    if want is not None:
        envs.one_env(want)
    if want is not None and not all(g in use for g in want):
        why = " ".join(envs.problems()) if any(g >= envs.STRIDE for g in want) and envs.configured() else ""
        raise ValueError(f"it asks for GPU {','.join(map(str, want))}; the queue here has GPU "
                         f"{','.join(map(str, sorted(use)))}: change its gpus setting" + (f". {why}" if why else ""))
    k = None if want is not None else job_count(job)
    if k is not None and k > len(use):
        raise ValueError(f"it asks for {k} GPUs; the queue here has {len(use)}: change its gpus setting")
    return True


def ready_count(project: Project) -> int:
    """Queued jobs of this machine that could start now (every input finished; not the quick CPU ones)."""
    from .cluster import lane_of
    jobs = project.jobs()
    status = input_status(project, jobs)
    n = 0
    for r in jobs[jobs["status"] == "queued"].itertuples():
        j = project.job(int(r.id))
        if light(j) or lane_of(j) is not None:
            continue
        n += live_ready(j, status, project) or all(status.get(i) in DONE_OK for i in j.inputs) or (
            not streaming(j) and beside(project, j, status) is not None)
    return n


def gpu_inventory(n_gpus) -> list[dict]:
    """The GPUs the queue places jobs on (queue_gpus's list; an int n: 0 .. n-1; nvidia-smi numbers), with name, memory and use from
    nvidia-smi (the dashboard does not open a CUDA context of its own); names from the GPU backend otherwise."""
    rows = {}
    from .gpulock import gpu_table, own_rows
    all_rows = gpu_table()
    table = own_rows(all_rows)
    if any(r.get("parent_uuid") or r.get("vendor") in ("amd", "intel") for r in table):  # MIG: slices, with their own
        # memory (no utilisation on a slice); AMD: the amdgpu driver's files (amdgpu.table); Intel: intelgpu.table
        rows = {r["index"]: dict(name=r["name"], total_gb=r["total_gb"], free_gb=r["free_gb"], util=r.get("util"))
                for r in table if r.get("vendor") != "intel" or r["total_gb"] is not None}   # (Intel without xpu-smi:
                                                                                             # the backend's, below)
    try:
        from . import gpu as _gpu
        if rows or not _gpu.nvidia_ours():            # (an XPU / ROCm build: the backend's names below)
            raise ValueError
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 5 and p[0].isdigit():
                f = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None  # noqa: E731 - "[N/A]" on some
                rows[int(p[0])] = dict(name=p[1], total_gb=(f(p[2]) or 0) / 1024 or None,
                                       free_gb=(f(p[3]) or 0) / 1024 if f(p[3]) is not None else None, util=f(p[4]))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    rows.update({r["index"]: dict(name=f"{r['name']} ({r['env']})", total_gb=r["total_gb"], free_gb=r["free_gb"],
                                  util=None, env=r["env"]) for r in all_rows if r.get("env")})
    out = []
    for g in (range(n_gpus) if isinstance(n_gpus, int) else n_gpus):
        r = rows.get(g)
        if r is None:
            try:
                from . import gpu
                pr = gpu.probe()                      # (the dashboard: from a process of its own, kept a minute)
                if pr["gpus"]:
                    p = next((x for x in pr["gpus"] if x["index"] == g), None)
                    tot_gb, fr_gb = (p["total_gb"], p["free_gb"]) if p else (None, None)
                    u = round(100.0 * (tot_gb - fr_gb) / max(tot_gb, 1e-9), 1) if tot_gb and fr_gb is not None else None
                    r = dict(name=p["name"] if p and p["name"] else "GPU", total_gb=tot_gb, free_gb=fr_gb, util=u)
                else:
                    r = dict(name="CPU (no GPU used)", total_gb=None, free_gb=None, util=None)
            except Exception:                         # noqa: BLE001
                r = dict(name=f"GPU {g}", total_gb=None, free_gb=None, util=None)
        out.append(dict(index=g, **r))
    return out


def free_gb_nvidia(g: int) -> float:
    """Free memory (GB) of GPU g from nvidia-smi (the dashboard does not open a CUDA context of its own); 99 when it
    cannot tell."""
    from .gpulock import gpu_table
    table = gpu_table()
    if any(r["index"] == g and r.get("env") for r in table):             # a worker environment's GPU: its own probe
        return next((r["free_gb"] for r in table if r["index"] == g and r["free_gb"] is not None), 99.0)
    if any(r.get("parent_uuid") or r.get("vendor") == "amd" for r in table):  # MIG: the slice's, not its card's
        return next((r["free_gb"] for r in table if r["index"] == g and r["free_gb"] is not None), 99.0)
    if any(r["index"] == g and r.get("vendor") == "intel" and r["free_gb"] is not None for r in table):
        return next(r["free_gb"] for r in table if r["index"] == g)     # (xpu-smi's; without it the backend's, below)
    try:
        from . import gpu as _gpu
        if not _gpu.nvidia_ours():                    # (an XPU / ROCm build: the backend's answer below)
            raise ValueError
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(g)],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    try:
        from . import gpu
        p = next((x for x in gpu.probe()["gpus"] if x["index"] == g), None)   # (the dashboard: from a process of its own)
        if p is not None and p["free_gb"] is not None:
            return float(p["free_gb"])
    except Exception:
        pass
    return 99.0


# ------------------------------------------------------------------------- the machine's GPU ledger (gpulock.py)
GPU_PARAMS = ("jobs_per_gpu", "gpu_busy_ok")   # a job's own: its limit on a GPU (0: the machine's), another program's GPU


class Placed:
    """Where a job may start: its GPUs (None: unrestricted), and the slots it holds there (None without the ledger)."""

    def __init__(self, gpus=None, hold=None, limit=None):
        self.gpus, self.hold, self.limit = gpus, hold, limit

    def release(self):
        if self.hold is not None:
            self.hold.release()


def gpu_options(values) -> dict:
    """A request's GPU options of a job (the form's gpu_share): only GPU_PARAMS, jobs_per_gpu a whole number >= 0 and
    gpu_busy_ok a boolean; anything else is refused (ValueError). Before, every key was merged into the job's params
    after its settings had been checked (a setting overwritten unchecked) and gpu_busy_ok "false" was true."""
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"gpu_share: {{jobs_per_gpu, gpu_busy_ok}}, not {values!r}")
    other = sorted(set(values) - set(GPU_PARAMS))
    if other:
        raise ValueError(f"gpu_share: only {', '.join(GPU_PARAMS)}, not {', '.join(map(str, other))}")
    n, busy = values.get("jobs_per_gpu"), values.get("gpu_busy_ok")
    if "jobs_per_gpu" in values and (isinstance(n, bool) or not isinstance(n, int) or n < 0):
        raise ValueError(f"gpu_share: jobs_per_gpu a whole number >= 0 (0: the machine's), not {n!r}")
    if "gpu_busy_ok" in values and not isinstance(busy, bool):
        raise ValueError(f"gpu_share: gpu_busy_ok true or false, not {busy!r}")
    return dict(values)


def job_limit(job: Job, machine: int) -> int:
    """The most jobs this job accepts on its GPU: its own jobs_per_gpu, else the machine's."""
    from .gpulock import MAX_SLOTS
    try:
        own = int(job.params.get("jobs_per_gpu") or 0)
    except (TypeError, ValueError):
        own = 0
    return max(1, min(MAX_SLOTS, own or int(machine)))


def machine_jobs_per_gpu(default: int = 1) -> int:
    """The machine's jobs per GPU (machine.json); without the ledger `default` (a dashboard's own setting)."""
    from .gpulock import ledger
    led = ledger()
    return led.settings()["jobs_per_gpu"] if led is not None else int(default)


_wait_noted = {}                               # (project, job) -> the reason last written, to write only a change


def note_wait(project: Project, job: Job, why: str):
    """The job's card says what it waits for (summary gpu_wait; "GPU 2: project X job 012, {t:...}", the page turns the
    time into a duration). Written only when it changes: the job list re-reads a summary when its row changes."""
    k = (project.root, job.id)
    if _wait_noted.get(k) == why:
        return
    if why and project.job(job.id).status != "queued":
        return                  # started meanwhile (by another dashboard on this project: its claim said "it already
                                # holds its GPU"): a note written now stayed on the running job's card
    summ = project.summary_of(job)
    if (summ.get("gpu_wait") or "") != (why or ""):
        rest = {a: b for a, b in summ.items() if a != "gpu_wait"}
        project.write_summary(project.job(job.id), dict(rest, gpu_wait=why) if why else rest)
    _wait_noted[k] = why


def one_slice(gpus: list[int] | None, table: list[dict] | None = None) -> list[int] | None:
    """A job's GPUs, with a MIG slice among them: the first alone. CUDA gives a process one slice, so more would be slots
    held on GPUs it cannot see. table: gpulock.gpu_table() read beforehand (claim_job: never nvidia-smi under the
    ledger's gate)."""
    if not gpus or len(gpus) < 2:
        return gpus
    from .gpulock import is_slice
    return gpus[:1] if any(is_slice(g, table) for g in gpus) else gpus


def catalog_gpu_use(project: Project, pool, also=(), led=None):
    """Count the same served projects for placement and Live's check of a refused slot. led: the machine's ledger -
    a running job without run_gpus that holds slots there is counted by its slots, not on every GPU."""
    slotted = (lambda p: led.jobs_with_slots(p.root)) if led is not None else (lambda p: ())
    catalog = gpus_in_use(project, pool, slotted(project))
    for p in also:
        for g, n in gpus_in_use(p, pool, slotted(p)).items():
            catalog[g] = catalog.get(g, 0) + n
    return catalog


def place_in_quota(job: Job, use: dict, limit: int, others, free_gb, pool, trim, table=None,
                   exclusive=()) -> list[int] | None:
    """place() trimmed to a Live session's GPU quota (livequota.capper). When the plain placement takes more new cards
    than the quota has room for, the placements on the session's own cards plus each set of `room` other cards are
    tried too: a held card with a free slot can do where place() chose idle ones."""
    g = trim(one_slice(place(job, use, limit, others, free_gb, eligible=pool, exclusive=exclusive), table))
    held = getattr(trim, "held", None)
    if g is not None or not held:
        return g
    import itertools
    cards = pool if pool is not None else _auto_gpu_pool(job, use)
    mine, new = [x for x in cards if x in held], [x for x in cards if x not in held]
    for extra in [()] + list(itertools.combinations(new, min(trim.room, len(new)))):
        g = trim(one_slice(place(job, use, limit, others, free_gb, eligible=mine + list(extra), exclusive=exclusive),
                           table))
        if g is not None:
            return g
    return None


def claim_job(project: Project, job: Job, pool: list[int], others: int = 0, per: int = 1, also=()) -> Placed | None:
    """The GPUs for a queued job and, atomically with every other Celeris process of this machine, its slots there -
    all or none - or None: it waits (its gpu_wait says for what, its ticket keeps its place). The placement is place()'s
    on what the ledger shows plus this project's catalog (a job started by an older dashboard holds no slot). A LIGHT_JOB
    that gets none waits for no one: the CPU takes it. Without the ledger (off): place() on the catalog alone, as ever,
    per = the dashboard's own jobs per GPU; also: other projects whose running jobs count too (the dashboard's other
    served projects, the ledger off). A streaming Class2D goes where its running extraction runs."""
    from . import gpulock, livequota
    if (job.type in GPU_OPTIONAL and not wants_gpu(job)) or _table_only(job):
        return None                            # (gpus "cpu" or a revert: the CPU takes it)
    narrowed, why = livequota.narrow(project, job, pool)   # (a Live session's job: within the session's GPU quota)
    quota_cut = narrowed != list(pool)
    pool = narrowed
    if why:
        if not light(job):
            note_wait(project, job, why)
        if (led := gpulock.ledger()) is not None:   # (its ticket of an earlier pass kept freed cards for it)
            led.drop_ticket(gpulock.job_key(project.root, job.id))
        return None
    trim = livequota.capper(project, job)
    if not pool and lanes.user_clusters():
        if not light(job):
            note_wait(project, job, "this machine has no GPU: choose a cluster lane under Run on")
        return None
    led = gpulock.ledger()
    stream = streaming(job) and beside(project, job) is not None
    catalog = catalog_gpu_use(project, pool, also) if led is None else catalog_gpu_use(project, pool, also, led=led)
    if led is None:                            # (a job's own jobs_per_gpu: a Live session's jobs sharing one GPU)
        limit = job_limit(job, per)
        free = {}

        def free_gb(i):
            if i not in free:
                free[i] = free_gb_nvidia(i)
            return free[i]

        from . import gpu
        excl = gpu.exclusive_gpus()            # (one process per GPU there: a streaming Class2D waits for its turn too -
        if stream and excl and any(project.job(u).status == "running" and   # beside an input on such a GPU, or one
                                   set(project.job(u).params.get("run_gpus") or excl) & excl      # whose GPUs are
                                   for u in job.inputs):                                           # not known)
            stream = False
        g = place_in_quota(job, catalog, limit, others, free_gb, None, trim, exclusive=excl)
        if stream and excl and g is None:      # (placed nowhere it would start with every GPU visible: an occupied
            stream = False                     # exclusive one among them)
        if not stream and not light(job):
            reason = ""
            if g is None:
                cards = job_gpus(job) or sorted(catalog)
                reason = ", ".join((f"GPU {i}: in exclusive-process mode, one job at a time ({catalog.get(i, 0)} "
                                    "running)" if i in excl and catalog.get(i, 0) else
                                    f"GPU {i}: {catalog.get(i, 0)} of {limit} slots used") +
                                   (f" ({free[i]:.1f} GB free, need 4 GB)" if i in free and free[i] < 4 else "")
                                   for i in cards) or "no GPU available"
            note_wait(project, job, reason)
        if g and excl and set(g) <= excl:
            limit = 1                          # (alone on its cards: their whole memory, CELERIS_GPU_SHARE unset)
        return Placed(g, limit=limit) if g is not None or stream else None
    limit = job_limit(job, led.settings()["jobs_per_gpu"])
    # the GPU table read now, outside the gate: choose() runs under it, and an expired cache there ran nvidia-smi (up to
    # 8 s, twice) while every other Celeris process of the machine waited on the gate (GATE_WAIT_S 10 s: TimeoutError)
    tbl = gpulock.gpu_table()
    want = job_gpus(job)
    selectors = _cuda_uuid_mask() if not tbl and queue_positional() else []
    if not tbl:
        # No nvidia-smi: the backend's UUIDs name the GPUs, as in the CLI's and a Session's holds (claim_table), so a
        # queue under a number mask and one under a UUID mask lock one card by one name. GPU-A is index 0 under
        # GPU-A,GPU-B and index 1 under GPU-B,GPU-A: a UUID mask without UUIDs to go by waits.
        tbl = gpulock.claim_table(tbl, positional_ok=queue_positional())
        known = {r["index"] for r in tbl}
        if selectors and not set(pool).union(want or []) <= known:
            if not light(job):
                note_wait(project, job, "Check CUDA_VISIBLE_DEVICES and nvidia-smi so Celeris can identify the GPUs.")
            return None
    want = one_slice(want, tbl)
    info = dict(job=job.name, job_id=job.id, type=job.type, root=project.root,
                project=os.path.basename(project.root.rstrip("/")))
    key = gpulock.job_key(project.root, job.id)
    if stream:                                 # beside its extraction, on its GPUs, and on them after it ends
        ups = [project.job(i) for i in job.inputs]
        running = [u for u in ups if u.status == "running" and u.params.get("run_device") not in ("cpu", "cluster")]
        on = [g for u in running for g in (u.params.get("run_gpus") or [])]
        held = led.uuids_held_by([gpulock.job_key(project.root, u.id) for u in running]) if running else []
        if held:
            # its extraction's GPUs by the names its slots hold (its run_gpus may be numbers of another table: places in
            # a UUID mask while nvidia-smi did not answer), each found in the table read now - or it waits
            found = [_index_in(u, tbl) for u in held]
            if any(g is None for g in found):
                if not light(job):
                    note_wait(project, job, "Waiting until the extraction's GPU can be identified in the current "
                                            "GPU list (nvidia-smi and CUDA_VISIBLE_DEVICES).")
                return None
            on = sorted(set(found))
        if on:
            if selectors and not set(on) <= known:
                return None
            if quota_cut and not set(on) <= set(pool):   # (the session's GPU quota has lost its extraction's card)
                if not light(job):
                    note_wait(project, job, "session GPU quota: its extraction runs on GPU "
                                            f"{','.join(map(str, sorted(set(on))))}, outside the quota")
                return None
            hold, why = led.claim(key, info, sorted(set(on)), None, 1, force=sorted(set(on)), table=tbl)
            if hold is None and why and not light(job):      # (its extraction's GPU in exclusive-process mode)
                note_wait(project, job, why)
            return Placed(hold.gpus, _mark_backend(hold, tbl)) if hold is not None else None

    pool = _auto_gpu_pool(job, pool, tbl)

    def choose(use, free_gb, later):
        merged = {g: max(n, catalog.get(g, 0)) for g, n in use.items()}
        return place_in_quota(job, merged, limit, int(others) + int(later), lambda g: free_gb.get(g, 99.0), pool,
                              trim, tbl)
    hold, why = led.claim(key, info, pool, choose, limit, want=want, busy_ok=bool(job.params.get("gpu_busy_ok")),
                          ticket=not light(job), table=tbl)
    if hold is None:
        if not light(job):
            note_wait(project, job, why or "no GPU free")
        return None
    return Placed(hold.gpus, _mark_backend(hold, tbl))


def _index_in(name: str, tbl: list[dict]) -> int | None:
    """The number of the GPU a ledger name (a UUID, or index-N) is in this table: its row's; index-N only on a table
    without rows (no nvidia-smi, no backend identity: the numbers it was claimed in); else None (not sure)."""
    for r in tbl:
        if r.get("uuid") == name:
            return r["index"]
    m = re.fullmatch(r"index-(\d+)", name)
    return int(m.group(1)) if m and not tbl else None


def _mark_backend(hold, tbl):
    """A hold claimed on the backend's identities (no nvidia-smi): its numbers are not nvidia-smi's, so _start gives
    the child its held UUIDs even when nvidia-smi answers by then (its PCI order may name another card)."""
    hold.backend = any(r.get("backend") for r in tbl)
    return hold


def tidy_tickets(project: Project):
    """This process's tickets of the project's jobs that no longer wait (started elsewhere, cancelled, deleted, moved to
    a cluster lane)."""
    from . import gpulock
    from .cluster import lane_of
    led = gpulock.ledger()
    if led is None or not led._tickets:
        return
    pre = gpulock.project_key(project.root) + "_"
    jobs = project.jobs()
    keep = set()
    for r in jobs[jobs["status"] == "queued"].itertuples():
        k = gpulock.job_key(project.root, int(r.id))
        if k in led._tickets and lane_of(project.job(int(r.id))) is None:
            keep.add(k)
    led.keep_tickets(pre, keep)


def forget_other_tickets(projects):
    """This process runs the queues of `projects` only (a dashboard's served projects: a Project, a list of them, or
    None / [] for none): the tickets of any other project's jobs go, so nobody waits behind jobs nothing will start. A
    process_hold's (proc...: this process itself waits, not a queue) stays: dropped on every pass it went behind later
    jobs each time."""
    from . import gpulock
    led = gpulock.ledger()
    if led is None:
        return
    if projects is None:
        projects = []
    elif not isinstance(projects, (list, tuple, set)):
        projects = [projects]
    pres = tuple(gpulock.project_key(p.root) + "_" for p in projects)
    for k in list(led._tickets):
        if not k.startswith("proc") and not (pres and k.startswith(pres)):
            led.drop_ticket(k)


def own_hold(project: Project, job: Job, log=print):
    """A job run in this process without the queue's slots (api inline=True, an MCP job): takes them itself, waiting and
    saying so. A process the queue started holds its own; quick map jobs and CPU runs do not lock; a job that names its
    GPUs takes those; a ONE_GPU job the first this process sees; a SHARED_GPU job as many as its gpus setting asks for
    (auto: one); any other may use every GPU visible, so holds them all - unless this process holds GPUs already (a
    script's eval_gpu.held_gpu): then the job runs on those (cli.pick_devices) under a Lease on them. None when nothing
    is held."""
    from . import gpu, gpulock
    if gpulock.held_by_job() or light(job) or gpulock.ledger() is None or not gpu.available():
        return None
    table = gpulock.gpu_table(0.0)
    want = job_gpus(job)
    tok = gpulock.current_chain() or gpulock.new_chain()     # (a nested inline job: its parent's chain)
    info = dict(job=job.name, job_id=job.id, type=job.type, root=project.root,
                project=os.path.basename(project.root.rstrip("/")))
    limit = job_limit(job, gpulock.ledger().settings()["jobs_per_gpu"])
    busy_ok = bool(job.params.get("gpu_busy_ok"))
    if want is None and gpulock.held_here():     # a script holding its GPU (eval_gpu.held_gpu) runs the job there
        lease = gpulock.borrow(log=log, token=tok)    # (cli.pick_devices): asking for all of them waited on itself for
        if lease is not None:                         # ever; a lease keeps them until the job ends, whoever lets go first
            return lease
    if want is not None:                         # GPUs named: borrowed where held, taken where not - covering every one
        return _named_lease(gpulock, want, table, tok, info, limit, busy_ok, log)     # (a thread may take one meanwhile)
    else:
        n = gpu.count()
        k = gpu.wanted(job.params.get("gpus", "auto")) if job.type in SHARED_GPU else None
        ids = [0] if job.type in ONE_GPU else list(range(min(k, n) if k else n))
        vis = gpulock.visible_indices(table)
        uuids = [gpu.uuid(i) or gpulock.uuid_of_index(vis[i] if vis and i < len(vis) else i, table) for i in ids]
    h = gpulock.process_hold(uuids=uuids, info=info, log=log, limit=limit, busy_ok=busy_ok, turn=tok)
    if h is None:                                # (covered meanwhile by holds of this process: borrowed)
        return gpulock.borrow(log=log, token=tok)
    return _own_lease(gpulock, h, tok)


def _own_lease(gpulock, h, tok):
    """A lease owning a slot the job took itself (its turn reserved when the slot was taken)."""
    lease = gpulock.Lease([], own=[h], token=tok)
    if h.share <= 1:
        lease.turns.append(h)
    return lease


def _named_lease(gpulock, want, table, tok, info, limit, busy_ok, log):
    """A job naming GPUs some of which this process holds: those borrowed, the others taken beside them; another thread
    taking one of those meanwhile is borrowed too. The lease covers every GPU named, or GpuBusy (nothing kept)."""
    lease = gpulock.Lease([], token=tok)
    try:
        for _ in range(4):
            rest = [g for g in want if g not in lease.gpus]
            if not rest:
                return lease
            more = gpulock.borrow(rest, log=log, token=tok)
            if more is not None:
                lease.absorb(more)
                continue
            h = gpulock.process_hold(uuids=[gpulock.uuid_of_index(g, table) for g in rest], log=log, info=info,
                                     limit=limit, busy_ok=busy_ok, turn=tok)
            if h is not None:
                lease.absorb(_own_lease(gpulock, h, tok))
        rest = [g for g in want if g not in lease.gpus]
        if rest:
            raise gpulock.GpuBusy(f"GPU {', '.join(map(str, rest))}: neither held by this process nor free to take")
        return lease
    except BaseException:
        gpulock.release_process_holds(lease)
        raise


def apply_share():
    """A job on a shared GPU: its memory budget in force from the start on every GPU it sees, whichever code path it
    takes (engine.cap_memory; only some job types make a Classifier2D): over it the job gets a clean out-of-memory error."""
    if int(os.environ.get("CELERIS_GPU_SHARE") or 1) <= 1:
        return
    from . import gpu
    if gpu.available():
        from .engine import cap_memory
        for i in range(gpu.count()):
            cap_memory(gpu.device(i))


def _claim(project: Project, job: Job, inline: bool = False) -> bool:
    """queued -> running in one statement, this process as the job's: of two queues on one project (a second dashboard,
    a script's wait) one gets it, and a job cancelled meanwhile stays cancelled. The claim's token: _claim_token.
    inline: the caller runs the job itself (run_job in this process), no process is started for it."""
    return _claim_token(project, job, starting=not inline) is not None


def _claim_token(project: Project, job: Job, starting: bool = True) -> str | None:
    """_claim, returning the claim's run_attempt (a token written with it; None: not claimed): the start that follows
    writes only while the row still carries it (_start, Project.set_status _run_attempt), so a Stop between the claim and
    the process - which marks the job cancelled, there being no process to end - is not written over by the start it
    raced. starting: a process is being started for it (run_starting = the token, until the row carries that process's
    number): what a Stop from another process reads (_stop: it asks the starting process to end what it makes,
    stop_requested)."""
    import uuid
    token = uuid.uuid4().hex
    now = time.time()
    # run_claimed: when (Project._never_started counts from it - a job queued again with its last run's run_started,
    # resume_job, read to the reaper as a start that failed long ago between the claim and the start's status write;
    # run_started itself stays the last run's until the start: a claim stopped before it is no run). The start's
    # status write (Project.set_status "running") takes it out again.
    with project._db() as c:
        got = c.execute("UPDATE jobs SET status='running', updated=?, params=json_set(params, '$.run_pid', ?, "
                        "'$.run_host', ?, '$.run_proc', json(?), '$.run_attempt', ?, '$.run_starting', json(?), "
                        "'$.run_claimed', ?, '$.run_child', json('null')) WHERE id=? AND status='queued'",
                        (now, os.getpid(), socket.gethostname(), json.dumps(proc_record(os.getpid())), token,
                         json.dumps(token if starting else None), now, job.id)).rowcount == 1
    return token if got else None


RUN_ATTEMPT_ENV = "CELERIS_RUN_ATTEMPT"     # {job id: run_attempt} of the jobs a process was started for (start -> main)


def _stop_asked(project: Project, job_id: int, token) -> bool:
    """A Stop reached this job since the claim `token` (from this or another process: the row is no longer that
    claim's running job, or carries the request, stop_requested)."""
    if not token:
        return False
    now_ = project.job(job_id)
    return now_.params.get("stop_requested") == token or now_.params.get("run_attempt") != token or (
        now_.status == "cancelled")


def _end_stopped_child(project: Project, j: Job, chain, tokens, proc, grace: float = 15.0) -> bool:
    """The process start() has just made, ended when its job was stopped while it was being started (a Stop from
    another dashboard: it finds no process of the job's to signal, marks the row and leaves the request - _stop). The
    other jobs of the chain still marked for this start are stopped with it. True: ended."""
    try:
        if not _stop_asked(project, j.id, tokens.get(j.id)):
            return False
    except Exception:                            # noqa: BLE001 - (not readable now: the job's own first write refuses)
        return False
    for c in chain:
        if c.id == j.id or not tokens.get(c.id):
            continue
        try:
            project.set_status(project.job(c.id), "cancelled", dict(project.summary_of(c), error=f"stopped with {j.name}"),
                               _when=("running",), _run_attempt=tokens[c.id])
        except Exception:                        # noqa: BLE001 - (stopped itself, or another run's by now)
            pass
    print(f"[queue] {j.name} was stopped while it was being started: its process {proc.pid} is ended", flush=True)
    term = getattr(signal, "SIGTERM")

    def send(sig):
        try:
            if sys.platform != "win32" and hasattr(os, "killpg"):
                os.killpg(proc.pid, sig)         # (its own process group: start_new_session)
            else:
                proc.terminate() if sig == term else proc.kill()
        except (ProcessLookupError, OSError):
            pass

    def finish():
        try:
            proc.wait(timeout=grace)
        except Exception:                        # noqa: BLE001
            send(getattr(signal, "SIGKILL", term))
    if proc.poll() is None:
        send(term)
        threading.Thread(target=finish, daemon=True, name=f"stop-started-{j.id}").start()
    return True


_STARTING: dict = {}                        # (project root, job id) -> Event: start() is between its claim's check and
_STARTING_LOCK = threading.Lock()           # the job's process being known here (stop() waits for it: _wait_started)
START_WAIT_S = 20.0


def _wait_started(project: Project, job_id: int, timeout: float | None = None) -> bool:
    """Waits while this process is starting the job (start(): claimed, its process not made or not known yet). A stop
    in that window had no process to end: it marked the job cancelled and the start went on. True: no start is under
    way (any more); False: still starting after `timeout` (START_WAIT_S)."""
    with _STARTING_LOCK:
        ev = _STARTING.get(_here_key(project, job_id))
    return ev is None or ev.wait(START_WAIT_S if timeout is None else timeout)


def safe_path_env(env: dict) -> dict:
    """For a `python -m celeris.X` child: python -m puts its working folder (the dashboard's: often the project folder,
    which others may write) first on sys.path, so a celeris/ package planted there ran instead of Celeris.
    PYTHONSAFEPATH (Python >= 3.11) leaves it out; a process run from a checkout without an install found Celeris only
    there, so that folder goes on PYTHONPATH. env is changed in place (os.environ: every child of the process)."""
    env["PYTHONSAFEPATH"] = "1"
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        cwd = os.path.realpath(os.getcwd())
    except OSError:
        cwd = ""
    if os.path.realpath(here) == cwd:
        old = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        if here not in old:
            env["PYTHONPATH"] = os.pathsep.join([here] + old)
    return env


def job_python(env: dict) -> str:
    """The interpreter a job's process is started with, so that Popen's pid is the job's own. A Windows venv's
    python.exe (sys.executable) is a launcher that runs the base Python as a child: the recorded run_pid was the
    launcher's, never os.getpid() in the job, and every movie job waited OWN_PID_WAIT_S for it. Started as
    multiprocessing starts its workers there (popen_spawn_win32): the base Python, told its venv in env (changed)."""
    base = getattr(sys, "_base_executable", None)
    if sys.platform != "win32" or not base or os.path.normcase(base) == os.path.normcase(sys.executable):
        return sys.executable
    env["__PYVENV_LAUNCHER__"] = sys.executable
    return base


def start(project: Project, job, auto_select: bool = True, device: str | None = None, gpus: list[int] | None = None,
          claimed: bool = False, hold=None, limit: int | None = None, **popen) -> subprocess.Popen:
    """Run a queued job in a process of its own (main() below), so that stop() can end it - GPU memory and the
    movie reader processes with it. The caller waits for the process; the job records its status itself. ValueError
    if the job is no longer queued (claimed: the caller has already taken it from the queue). hold: the GPU slots the
    queue claimed for it (claim_job): passed to the job's process, which keeps them until it ends; on any failure here
    they are released."""
    import celeris
    try:
        return _start(project, job, auto_select, device, gpus, claimed, hold, celeris, popen, limit)
    except BaseException:
        if hold is not None:
            hold.release()
        raise


def _start(project, job, auto_select, device, gpus, claimed, hold, celeris, popen, limit):
    j = project.job(job)
    env = dict(os.environ)
    c_file = getattr(celeris, "__file__", None)
    if c_file:
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(c_file)))
    elif hasattr(celeris, "__path__"):
        pkg = os.path.dirname(os.path.abspath(list(celeris.__path__)[0]))
    else:
        pkg = ""
    if pkg:
        env["PYTHONPATH"] = os.pathsep.join([pkg] + [p for p in [env.get("PYTHONPATH")] if p])
    if device:                                  # e.g. "cpu": a light job beside a running GPU job (gpu.kind)
        env["CELERIS_DEVICE"] = device
    foreign = None                               # a worker environment (envs.py): its interpreter and visibility variables
    if gpus is not None and gpus and envs.configured():
        from .gpulock import gpu_table as _all_rows
        foreign = envs.launch(list(gpus), _all_rows())
    if foreign is not None:
        env.update(foreign["env"])
        for k in foreign["drop"]:
            env.pop(k, None)
    elif gpus is not None:                       # the job sees only the GPUs it was given; its own gpus setting
        env["CELERIS_GPU_MAP"] = ",".join(str(g) for g in gpus)
        from .gpulock import cuda_ids, gpu_table, own_rows
        table = own_rows(gpu_table())
        selectors = _cuda_uuid_mask() if gpus and queue_positional() else []   # (an explicit numeric override: physical)
        if table and not _held_on_mask(hold, gpus, selectors):    # (a hold claimed on the mask's numbers while
            selectors = []                                         # nvidia-smi did not answer keeps them)
        held = _held_cuda_uuids(hold, gpus)
        if held and (getattr(hold, "backend", False) or _cuda_uuid_mask() or not table):
            # claimed on the backend's identities, nvidia-smi gone since the claim, or a UUID mask: the child sees the
            # cards (or MIG slices) it holds, by their UUIDs - never a number read in another order (PCI, the mask's)
            env["CUDA_VISIBLE_DEVICES"] = ",".join(held)
        elif selectors:
            # no nvidia-smi and an inherited UUID mask (the ledger off, or a hold by number): the queue's numbers are
            # places in that mask - the child gets those entries of it, never a number CUDA reads as another card
            if any(not 0 <= g < len(selectors) for g in gpus):
                raise ValueError("The selected GPU is outside the visible CUDA device list. "
                                 "Check CUDA_VISIBLE_DEVICES and try again.")
            env["CUDA_VISIBLE_DEVICES"] = ",".join(selectors[g] for g in gpus)
        else:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"    # (physical, nvidia-smi numbers) is translated by gpu.local
            env["CUDA_VISIBLE_DEVICES"] = cuda_ids(gpus, table)     # (MIG: UUIDs; the map stays the queue's numbers)
        if not table and _rocm_mask_numbers() and _rocm_backend():
            # ROCm without its table: the queue's numbers are those of the inherited ROCR / HIP masks (visible_indices:
            # numbers among all GPUs); the child gets exactly them in ROCR_VISIBLE_DEVICES, and the inherited HIP /
            # CUDA masks - read among ROCR's and before CUDA_VISIBLE_DEVICES - go, so none overrides it
            env["ROCR_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
            for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
                env.pop(k, None)
        if any(r.get("vendor") == "amd" for r in table):    # ROCm: HIP reads HIP_VISIBLE_DEVICES before
            env["HIP_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]   # CUDA_VISIBLE_DEVICES, and both count among
            env.pop("ROCR_VISIBLE_DEVICES", None)                     # ROCR_VISIBLE_DEVICES' GPUs: the queue's
            # numbers are the machine's (amdgpu.table; ROCR's choice was applied by queue_gpus)
        if gpus and any(r.get("vendor") == "intel" for r in table):  # Intel (XPU): the queue's numbers: PCI order
            env["ZE_ENABLE_PCI_ID_DEVICE_ORDER"] = "1"      # (intelgpu.table); Level Zero shows the job only its own,
            env["ZE_AFFINITY_MASK"] = ",".join(str(g) for g in gpus)   # numbered from 0 (gpu.local: CELERIS_GPU_MAP)
    from .lanes import local_env
    env.update(local_env(project))               # the scratch disk in effect (scratch.config), unless env says it
    env.pop("CELERIS_GPU_HELD", None)            # (a queue driven from under a hold: the hold is not its jobs')
    env.pop("CELERIS_GPU_SHARE", None)
    if hold is not None:
        env.update(hold.env())                   # the job's process: gpulock.adopt
        popen["pass_fds"] = tuple(hold.fds)
    # Without flock (Windows), placement knows the dashboard's inherited limit.
    share = hold.share if hold is not None else (limit or job_limit(j, 1))
    if hold is not None or (not device and (gpus or limit) and share > 1):
        ms = int(j.params.get("memory_share") or 0)   # its memory budget shared among fewer jobs than its slot: jobs
        if 0 < ms < share:                       # that hold a slot while they wait (a Live STA session's six:
            env["CELERIS_GPU_SHARE"] = str(ms)        # livesta.share) and rarely work at once
        elif hold is None:
            env["CELERIS_GPU_SHARE"] = str(share)
    safe_path_env(env)
    cmd = [foreign["python"] if foreign else job_python(env), "-u", "-m", "celeris.scheduler", project.root, str(j.id)]
    if not auto_select:
        cmd.append("--no-auto-select")
    # a movie chain runs its queued Pick / Extract too: none starts alone. The jobs are marked running before the
    # process exists, with this process as theirs until its own is known: it reads them as they stay (marked after it
    # started, its own first write of their parameters could drop run_gpus, and its chain could differ from ours)
    chain = movie_chain(project, j) if j.type in MOVIE_JOBS else [j]
    tokens = {}
    if claimed:                                  # (claimed by the queue, claim_job: its token as the row has it now)
        now_ = project.job(j.id)
        if now_.status != "running" or now_.params.get("run_pid") != os.getpid():
            raise ValueError(f"{j.name} is {now_.status}, stopped since the queue took it: not started")
        tokens[j.id] = now_.params.get("run_attempt")
    else:
        tokens[j.id] = _claim_token(project, j)
        if not tokens[j.id]:
            raise ValueError(f"{j.name} is {project.job(j.id).status}, no longer queued: not started")
    for c in chain:
        if c.id != j.id:
            tokens[c.id] = _claim_token(project, c)
    chain = [c for c in chain if c.id == j.id or tokens.get(c.id)]
    out = None
    events = {}
    with _STARTING_LOCK:                         # (stop() waits for the process from here: _wait_started)
        for c in chain:
            events[_here_key(project, c.id)] = _STARTING[_here_key(project, c.id)] = threading.Event()
    env[RUN_ATTEMPT_ENV] = json.dumps({str(c.id): tokens[c.id] for c in chain if tokens.get(c.id)})
    try:
        return _start_claimed(project, j, chain, tokens, cmd, env, device, gpus, hold, popen, foreign, out)
    finally:
        with _STARTING_LOCK:
            for k, ev in events.items():
                if _STARTING.get(k) is ev:
                    _STARTING.pop(k)
                ev.set()


def _start_claimed(project, j, chain, tokens, cmd, env, device, gpus, hold, popen, foreign, out):
    started = []                                 # (the jobs this start marked: what a failure puts back in the queue)
    claimed = [c for c in chain if tokens.get(c.id)]   # (and those it claimed: a head stopped before it was marked left
    #                                                    its claimed Pick / Extract "running" under this process)
    try:                                         # anything failing before the process exists puts the chain back in the
        for c in list(chain):                    # queue (a file write refused here left a job "running" with no process)
            for k in [k for k in c.params if k.startswith("cluster_")]:    # a previous run on a cluster lane
                c.params.pop(k)
            c.params.pop("run_env", None)        # (a previous run's environment)
            try:                                 # only while the row is still this claim's (stopped since: cancelled,
                project.set_status(c, "running", pid=os.getpid(), _when=("running",),      # and it stays so)
                                   _run_attempt=tokens.get(c.id) if tokens.get(c.id) else None)
                if not tokens.get(c.id) and project.job(c.id).params.get("run_pid") != os.getpid():
                    raise ValueError(f"{c.name} was taken by another process")
            except ValueError:
                if c.id == j.id:
                    raise ValueError(f"{j.name} is {project.job(j.id).status}, stopped while it was being started: "
                                     "not started") from None
                chain.remove(c)                  # (a chain member stopped meanwhile: the others start without it)
                continue
            started.append(c)
            project.set_params(c, run_gpus=list(gpus) if gpus is not None else None, run_device=device or "",
                               _when=("running",), **({"run_env": foreign["name"]} if foreign else {}))
            # (these keys only: the whole parameters from this start's read put back a claim and a stop request
            # written since by another process)
            summ = project.summary_of(c)
            if "gpu_wait" in summ:               # (the card's reason, not this run's: run_job's own write may come late)
                project.write_summary(c, {k: v for k, v in summ.items() if k != "gpu_wait"})
            _wait_noted.pop((project.root, c.id), None)
        if "stdout" not in popen:               # a file, not a pipe: the job outlives a restart of the dashboard
            out = open(process_log(j), "ab")
            popen.update(stdout=out, stderr=subprocess.STDOUT)
        if sys.platform == "win32":
            popen["creationflags"] = popen.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
        else:
            from .users import group_shared       # a group-shared project (lab group, setgid folders): what the job
            if group_shared(project.root):         # writes stays group-readable and -writable (docs/multi-user.md)
                popen.setdefault("umask", 0o002)
        from .oomguard import adj_for, child_env   # (the kernel's first choice when memory runs out, not the
        proc = subprocess.Popen(cmd, env=child_env(env, adj=adj_for(j.type)),   # dashboard; the movie chain last)
                                start_new_session=True, **popen)               # own process group: stop() ends all
    except BaseException:
        back = started + [c for c in claimed if c not in started]
        for c in back:                           # not started: back in the queue (one stopped since stays stopped)
            try:
                project.set_status(project.job(c.id), "queued", _when=("running",),
                                   _run_attempt=tokens.get(c.id) if tokens.get(c.id) else None)
            except ValueError:
                pass
        raise
    finally:
        if out is not None:
            out.close()
    # the process runs: no error from here on reaches the caller - one putting the job back in the queue would start it
    # a second time beside this one (api _drive did when set_run_pid met a catalog locked past BUSY_S).
    # The job records its own pid as it starts (run_job's set_status "running"; a movie chain's
    # _own_pid goes on after OWN_PID_WAIT_S with its jobs as claimed here). An interrupt (not an Exception) carries
    # started_pid, so a caller can tell.
    try:
        if hold is not None:
            try:
                hold.handed_over(proc.pid)       # from here the slots live and die with the job's process
            except Exception as e:               # noqa: BLE001 - (the job's process adopts its copies itself)
                print(f"[queue] {j.name}: GPU slots not handed over to process {proc.pid}: {e!r}", flush=True)
        kills_then = None
        try:
            from .oomguard import kills
            kills_then = kills()
            project.set_run_pid(chain, proc.pid, oom_kills=kills_then,   # (the reaper's "out of memory": kills since
                                tokens=tokens)                           # then; a job claimed again since: not ours)
        except Exception as e:                   # noqa: BLE001
            with _UNRECORDED_LOCK:               # alive for the reaper, resume and stop until its pid is recorded
                for c in chain:
                    _UNRECORDED[_here_key(project, c.id)] = proc
            print(f"[queue] {', '.join(c.name for c in chain)}: started as process {proc.pid}, which records its own "
                  f"pid; recording it here failed: {e!r} (tried again in {RECORD_RETRY_S:g} s)", flush=True)
            _record_later(project, chain, proc, kills_then)
        _end_stopped_child(project, j, chain, tokens, proc)   # (a Stop from another process during this start)
    except BaseException as e:
        e.started_pid = proc.pid
        raise
    return proc


def process_log(job: Job) -> str:
    """Everything the job's process prints (its run log, plus tracebacks)."""
    return os.path.join(job.path, f"j{job.id:03d}_process.log")


class _StartingNow(Exception):
    """stop() met a job this process is starting: it waits for the start and stops what it made."""


def stop(project: Project, job, grace: float = 15.0) -> Job:
    """End a suspension or stop a running job. Its process and its children get SIGTERM, SIGKILL after `grace`
    seconds. The job becomes cancelled ("stopped by the user"). Only processes on this host, and
    not the dashboard / an MCP server itself (a job run inside it cannot be stopped without stopping that).
    A job this process is starting at that moment (claimed, its process not made yet) is stopped once the start is
    over - the process it made, or the mark alone when it made none (the start itself refuses a job stopped since
    its claim: _start)."""
    jid = project.job(job).id
    for _ in range(3):
        if not _wait_started(project, jid):
            break
        try:
            return _stop(project, jid, grace)
        except _StartingNow:
            continue
    raise ValueError(f"{project.job(jid).name} is being started: stop it again in a moment")


def _stop(project: Project, job, grace: float = 15.0) -> Job:
    j = project.job(job)
    if j.status == "cancelled" and j.params.get("live_yield"):
        return _stop_yielded(project, j)
    own = j.params.get("made_by")                  # a job another job's process makes (an ImportParticles' Import /
    if own is not None and int(own) != j.id:       # MotionCtf / Extract): stopping it stops that process
        o = project.job(int(own))
        if o.status == "running" and o.params.get("run_pid") == j.params.get("run_pid"):
            stop(project, o, grace)
            return project.job(j.id)
    if j.status != "running":
        raise ValueError(f"{j.name} is {j.status}, not running")

    def mark_stopped(error):
        # A yield can arrive during the process checks. Clear it together with
        # the explicit cancellation, only for the run that was checked.
        with project.transaction():
            current = project.job(j.id)
            movie = current.type in KEPT_WHEN_STOPPED or current.type == "Denoise" or streaming(current)
            yielded = movie and current.params.get("live_yield")
            ended = current.status == "cancelled" and yielded
            project.set_status(j, "cancelled", dict(project.summary_of(j), error=error),
                               _when=("cancelled",) if ended else ("running",),
                               _run=(j.params.get("run_pid"), j.params.get("run_started")))
            if yielded:
                project.set_params(j, live_yield=False)
            return not ended

    if j.params.get("live") and j.params.get("run_live") is not False and j.type in MOVIE_JOBS and \
            j.params.get("run_device") != "cluster" and j.params.get("run_pid") is not None and any(
            o.id != j.id and o.params.get("run_pid") == j.params["run_pid"] and o.params.get("run_host") == j.params.get(
                "run_host") and o.params.get("live") and not o.params.get("live_stop")
            for o in (project.job(int(i)) for i, t, st in project.jobs()[["id", "type", "status"]].itertuples(index=False)
                      if t in MOVIE_JOBS and st == "running")):
        # a live movie job in one process with others of its session: that job ends (pipeline._live sees it within
        # LIVE_POLL_S); the process goes on with the others. Not on a cluster: there the submission's folder is its
        # first job's, so the stopped job could not run again in a submission of its own while the others go on in
        # the old one - the whole cluster job is cancelled (the others "stopped with" it: the session resumes them)
        with project.transaction():
            current = project.job(j.id)
            if any(current.params.get(k) != j.params.get(k) for k in ("run_pid", "run_started")):
                return current
            if current.status == "running":
                project.set_params(current, live_stop=True, live_yield=False, _when=("running",))
            elif current.status == "cancelled" and current.params.get("live_yield"):
                # The group finished yielding while we scanned its peers.
                return _stop_yielded(project, current)
        return project.job(j.id)
    if j.params.get("run_device") == "cluster":   # cancelled on its cluster (scancel / bkill / qdel)
        from .cluster import stop as cluster_stop
        return cluster_stop(project, j)
    pid, host = j.params.get("run_pid"), j.params.get("run_host")
    if pid is not None and host and host != socket.gethostname():
        # it cannot be reached, or told from a job that died there or on a machine since renamed ("running" for ever,
        # with no stop and no delete): marked, and it says so
        mark_stopped(f"marked stopped here; its process {pid} on {host} was not signalled: end it there if it still runs")
        return j
    if pid is None or host != socket.gethostname():
        raise ValueError(f"{j.name} runs on {host or 'an unknown host'}: stop it there")
    pid = int(pid)
    child = unrecorded_child(project.root, j.id) if pid == os.getpid() else None
    if child is not None:                        # started, its pid not recorded yet: that process is the job's
        pid = child.pid
    if pid == os.getpid():
        if _here_key(project, j.id) in _RUNNING_HERE:
            raise ValueError(f"{j.name} runs inside the dashboard itself: it cannot be stopped from here")
        # marked running by this process (start() marks a job before its process exists) but run by nothing here: its
        # start failed in between (Windows refused a file rename for a moment) - nothing to end, only the mark
        try:
            mark_stopped("stopped by the user; its process had never started (the job was marked running, then its start failed)")
        except ValueError:                       # (no longer running: left as it is now)
            now_ = project.job(j.id)
            with _STARTING_LOCK:
                starting = _here_key(project, j.id) in _STARTING
            if now_.status == "running" and (starting or unrecorded_child(project.root, j.id) is not None
                                             or now_.params.get("run_pid") != os.getpid()):
                raise _StartingNow() from None   # (its start went on meanwhile: stopped as what it has become)
        return project.job(j.id)
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmdline = f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        cmdline = ""
    if not cmdline and sys.platform == "win32":
        try:
            cmdline = _windows_command_line(int(pid)) or ""
        except Exception:                             # noqa: BLE001 - not readable: as before
            cmdline = ""
    elif not cmdline:
        try:
            cmdline = subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True)
        except Exception:
            cmdline = ""
    token = j.params.get("run_attempt")
    if token and j.params.get("run_starting") == token and "celeris.scheduler" not in cmdline:
        # another process (a second dashboard, a script's wait) is starting the job: run_pid names that queue until
        # the job's own process exists, so there is nothing of the job's to signal. Marked stopped under the claim it
        # is started for, with the request (stop_requested): the start refuses its own write, or ends the process it
        # has made (_end_stopped_child), and that process refuses its first write (_run_job_held)
        try:
            with project.transaction():
                if mark_stopped("stopped by the user"):
                    project.set_params(j, stop_requested=token)
        except ValueError:                       # (the row moved on: the job's process is known by now, or it ended)
            raise _StartingNow() from None
        return project.job(j.id)
    if "mcp" in cmdline and "celeris.scheduler" not in cmdline:
        raise ValueError(f"{j.name} runs inside the MCP server (process {pid}): stop it from there")   # (scheduler: the
    alive = project.is_running(j) or child is not None                # project's own path may have "mcp" in it)
    born = proc_record(pid) if alive else None    # the process to signal: never another that got its number since
    job_proc = "celeris.scheduler" in cmdline     # a process start() made
    if alive and cmdline and not job_proc and any(w in cmdline for w in ("celeris-web", "celeris.webapp", "celeris web")):
        # a dashboard: run_pid names the queue that is starting the job until the job's own process exists. Signalled
        # as a process group, another dashboard went with its queue and Live ticks
        raise ValueError(f"{j.name} is being started by the dashboard in process {pid}: stop it again in a moment")
    group = False
    if sys.platform == "win32":
        def kill(s):
            if not alive:
                return
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            except Exception:
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
    else:
        try:
            group = alive and job_proc and hasattr(os, "getpgid") and os.getpgid(pid) == pid    # a process started by start(): its group
        except ProcessLookupError:                    # (ended since it was looked at)
            group = alive = False
        # (its process gone, and its number perhaps some other program's now: only the job is marked, nothing signalled)
        kill = (lambda s: os.killpg(pid, s)) if group else (lambda s: os.kill(pid, s)) if alive else (lambda s: None)
    # cancelled before the signal: the dashboard's thread waiting on the process marks a job that ends while still
    # "running" as failed (exit code -15), which a stop by the user is not
    # (only while it is still running: a job that finished between the read above and this write - a /proc read, a `ps`
    # call - stays finished, and the jobs queued on it run; nothing is signalled then)
    try:
        if not mark_stopped("stopped by the user"):
            return project.job(j.id)             # yielded while we checked: no process to signal
    except ValueError:
        return project.job(j.id)
    other = lambda: bool(born) and proc_record(pid) not in (born, None)      # noqa: E731 - (its number another's now)
    try:
        if not other():
            kill(signal.SIGTERM)
    except (ProcessLookupError, PermissionError):     # already gone: just record it (macOS: EPERM for a group whose
        pass                                          # leader has exited but is not yet reaped)
    if sys.platform == "win32":                       # (ended at once there: no handler of the job says its download stopped)
        summ = project.summary_of(j)
        if isinstance(summ.get("download"), dict) and project.job(j.id).status == "cancelled":
            project.write_summary(j, dict(summ, error="stopped by the user", download=dict(
                summ["download"], state="stopped", active=[], n_active=0, eta_s=None)))
    for r in project.jobs().itertuples():       # the other jobs of the same process (a movie chain)
        if r.status == "running" and int(r.id) != j.id:
            o = project.job(int(r.id))
            if (o.params.get("run_pid") == pid and o.params.get("run_host") == host) or (
                    child is not None and unrecorded_child(project.root, o.id) is child):
                try:                            # (only over the run read: a member that finished meanwhile stays
                    project.set_status(o, "cancelled", dict(project.summary_of(o), error=f"stopped with {j.name}"),
                                       _when=("running",), _run=(o.params.get("run_pid"), o.params.get("run_started")))
                except ValueError:              # finished, and the jobs queued on it run)
                    pass

    def finish():
        from .project import is_process_alive
        deadline = time.perf_counter() + grace
        while (left := deadline - time.perf_counter()) > 0:
            if other():
                return
            if group:
                # A child can ignore SIGTERM after the job leader exits. Wait on the original process group.
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    return
                except PermissionError:
                    pass
            elif not is_process_alive(pid):
                return
            time.sleep(min(0.5, left))
        try:
            if not other():
                kill(getattr(signal, "SIGKILL", signal.SIGTERM))
        except (ProcessLookupError, OSError):
            pass
    if alive:
        threading.Thread(target=finish, daemon=True, name=f"stop-{j.id}").start()
    return j


def main(argv=None):
    """python -m celeris.scheduler <project> <job id> [--no-auto-select]: run one queued job (start())."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("project")
    ap.add_argument("job", type=int)
    ap.add_argument("--no-auto-select", action="store_true")
    a = ap.parse_args(argv)
    from .oomguard import apply
    apply()                                     # (child_env: memory runs out - the kernel kills this job, not the dashboard)
    from .gpulock import adopt
    global _FROM_QUEUE
    _FROM_QUEUE = True
    adopt()                                     # the GPU slots the queue claimed: this process's until it ends
    from . import audit
    audit.set_default("queue")                  # (its entries: a job's process the queue started)
    run_job(Project(a.project), a.job, auto_select=not a.no_auto_select)


if __name__ == "__main__":
    main()
