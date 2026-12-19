# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live processing: the pipeline from movies to a refined map running while the microscope collects. Every stage is an
ordinary job of its type (its settings are that job's settings, its page the job's page). The stages run continuously:
one job per stage for the whole session, which takes new data as it comes (param `live`):

  import    new movies in the Import job's folder, once their size has been stable for a while (a movie still being
            written, or a truncated MRC file, is not taken in)
  motion    MotionCtf / Pick / Extract (on this machine): each is a live job (pipeline._live) that does what its input
  pick      has made so far and waits for more, polling its input's catalog rows every few seconds, whatever that
  extract   input does - running (in the same process or another), finished, paused, stopped or not started -, so
            stopping one stage holds back, fails or stops none of the others (scheduler.live_ready: it starts even on a
            stopped input). Its pause (live_paused) and the end of the collection (live_end: it ends once its input has
            ended and it has done everything; an input that failed or was stopped has not ended: pipeline.input_done)
            are handed to the running job; a job stopped on its own page pauses the stage (`_user_stopped`: by the
            user, after the job was chosen or resumed), ▶ resumes that same job (scheduler.resume_job alone=True: what
            it did kept, its last outputs checked), and another job chosen for a stage the session paused runs at once.
            A job that ends while its stage runs is started again only when its error is transient (`TRANSIENT`: a
            locked database, out of memory, a killed process ...; up to MAX_RETRIES times in a row; one reaped without
            having run is no failure); any other error stops the stage with the reason ("not started again: it would
            fail the same way"). A job that ended is started again only for what it would take by its own rules
            (pipeline.pending: not what its micrograph gate, an Extract's panel limits, purging or unreadable movies
            leave out - the card's left_out line says which and why), and never more than IDLE_RESTARTS times in a
            row with nothing done (_idle_brake). A job running beside a stopped stage is adopted when the user
            restarted it (`_adopt`; the tick's own check and queueing are one step under the live.json lock,
            _Tick.acting, so a Stop never lands between them). The Pick's threshold changed on its page is applied by the
            running job itself (pickthreshold.catch_up): the session never makes another pick job nor writes its
            threshold. TemplateMatch also runs continuously. ManualPick and short cluster jobs run in batches. The pick
            stage's job may be a blob / template / filament Pick or a learned picker with a trained network (DeepPick,
            FilamentNet: _learned_picker); filament segments keep their filament rules downstream (Extract's columns,
            helical 2D, halves by filament). A job that cannot run on the stage is refused when it is chosen, with the
            reason on the card (`_stage_problem`: picks of another MotionCtf, a learned picker whose positives were
            stopped / failed / hold nothing on these micrographs, an input that can never start, an Extract of other
            picks); a learned picker on a running live Extract trains on a snapshot of its particles so far
            (deeppick.usable_positives). A new pick job gets an Extract (`_rewire_extract`); the old Extract is stopped
            as replaced (`_retire`: param live_replaced, never read as "stopped by the user"), and 2D follows the new
            one (a queued Class2D of the old one cancelled: `_retire_2d`; a Class2D the user made on the live Extract
            becomes the stage's continuous job). A stage whose input waits (a ManualPick waiting for picks, a Pick
            waiting for its particle size, a stopped or failed job) says "waiting for <job>: <why>" (`_upstream`).
  micgate   the micrograph gate, between Motion & CTF and Pick: the pick stage's job takes only the micrographs it
            passes (its `curate` job). By default a Curate job in mode "panel" (curate.py) on the motion stage's
            MotionCtf job, made by the session: the limits and the micrographs kept or left out by hand on that job's
            micrograph panel (Motion & CTF page, Every micrograph: miclimits.py), read whenever a micrograph is judged -
            limits changed mid-session apply at once to every micrograph not picked yet, also in a picking job already
            running (it reads its curate job again on every pass: pipeline._live, deeppick.LiveGate; a job whose
            process read it only when it started - code of before the gate - is started again once: _regate), and a
            micrograph held back that now passes is picked within a pass. A Curate (review / auto), Starred or Best
            micrographs job on these micrographs may be chosen instead (a picking job's own curate job is adopted).
            Micrographs picked before the limits left them out: not extracted any more, and their particles are left
            out of the next 2D rounds (Class2D param live_gate: jobs._live_round_source; a batch round's selection).
            Stopped: off (the pick job's curate cleared: every micrograph). A live.json of before the gate: the stage
            starts in the pick stage's state
  The template route replaces gate through abinitio with a reconstruction after each particle or time interval.
  reconstruct  A Reconstruct at TemplateMatch poses on the growing extraction. Its finished particle table holds
            the images' uids after min_fit. The latest set feeds continuous refinement, which starts at the best
            reconstruction's map and poses, then continues from its own best round.
  On the classical route (default):
  gate      "Particle filter": the user's rules on any particle / micrograph value (filtersel: pick score, CTF fit,
            drift, defocus, ...)
            and regions drawn on 2D plots of two values (filtersel.region_mask; invert: the particles outside them):
            continuous 2D applies them to every round (live_rules / live_regions / live_invert); batch 2D: a Select
            job of the particles that pass
  class2d   continuous (default): one Class2D job (stream + live, jobs._live_class2d) on the live Extract job, round
            after round - the first at min_particles, the next once `step` new particles have come or `every_s` has
            passed with any, each from the last round's classes; each round's classes, table and gallery are the job's
            results as it goes. Batch (continuous off, or a cluster lane): a new Class2D job per round at grow x
  select    the classes of each round kept by a rule (a continuous Class2D's rounds as they come: source_round):
            resolution and share of the particles, "auto" (autoselect.py: resolution + contrast, Otsu split), or
            "hand" (negative stain always): a Select job waiting for the user's choice (status waiting, chosen on the
            2D page), one at a time - while it waits no other is made (the card says when a newer round is there; the
            gallery shows the newest round, and the choice is refused when a round ends while it is made); once
            chosen, the next waiting one comes from the next round. Ab initio and refine take the newest FINISHED
            selection (_selection): a waiting one never holds them back
  abinitio  an InitialModel from the newest selection once it holds enough particles; once - again only when the
            refinement could not start from it (its job from that map failed before finishing a round: _start_unusable).
            The symmetry is the user's setting, never looked for
  refine    continuous (Refine3D): one job (jobs._live_refine3d) with a round each time the newest selection has grown
            grow x (or the last one, once the collection is over): the first from the ab initio job's poses and map,
            later ones from its own best round (map, each half set from its own half map, poses), the particles
            selected since searching all orientations first (search_new). Half sets are fixed per particle: the one of
            its first round, a newcomer jobs.uid_half(uid) (never the order of arrival), kept in data/NNN/live/
            halves.npz and noted in the validation record. A worse round (corrected FSC) does not replace the best: it
            is kept in data/NNN/live/rNN and the best round's results stay the job's. reextract_box_a > 0: each round on
            a re-extraction of the selection at the micrographs' pixel size in a box this large (Å). Batch (continuous
            off, a HeteroRefine, a cluster lane): a new job per round, as before. Helical with a lattice (or cylinder)
            start in the stage's settings: the first round needs no ab initio map (it starts from the lattice on the
            segments' priors), later ones go on from the best round's map and poses (helical_start map) - MAVS CARD
            (EMPIAR-10031, 32 micrographs): from the ab initio map of its thin segments 13.4 A (FSC 0.5 against
            EMD-6428 at 24 A), from the lattice 3.9 A (5.4 A against EMD-6428)

  review    (livereview.py) before ab initio and refine: a selection with a small-selection warning, or a map a
            "may be wrong" check flagged (review.py), is a warning - on the Live page and the stage's card, once in
            the events - and the session goes on (the default). With the project's review gate on it pauses those
            two stages - not the session - with the reasons; the Live page offers the class selection again with the
            automatic rule, other limits, or going on as it is (recorded); unattended: the first one is retried with
            the automatic rule by itself, then it pauses. Either way, unattended, a last 2D round no class of which
            passes the resolution rule takes that one retry, instead of a Select waiting for a choice nobody gives

A stage is running, paused (its live job takes nothing new; ▶ goes on where it was) or stopped (its running job is
stopped); auto off: it shows what it would do and waits for the user (set_stage(once=True): one run). Stage
options.settings apply on top of the settings of the stage's job when the session makes the next one.

GPUs (gpu_share: jobs_per_gpu on every job the session makes, each holding a slot while it runs): 3 GPUs or more, the
movie jobs share one, 2D and 3D one each; 2, up to 3 jobs a GPU; 1, all five share it (each its share of the memory).

The GPU queue (scheduler.py) runs the jobs. The state is live.json in the project; webapp.py ticks it every few seconds.
live.json has one writer at a time (_locked), one tick runs at a time, a movie chain is queued under scheduler.HOLD (the
queue starts none of it before all of it is queued), and a tick writes each stage's new job as soon as it makes it. The
tick and status() each read the catalog through one connection (Project.batch). status() is the Live page: counts from
the catalog, what each stage does or waits for (a live job's summary `live`), stalls, errors with the job's log."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import socket
import threading
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

from . import flocks as fcntl
from . import pathmap
from .project import Job, Project

STREAM_STAGES = ("import", "motion", "micgate", "pick", "extract")
STAGES = STREAM_STAGES + ("gate", "class2d", "select", "abinitio", "refine")
TEMPLATE_STAGES = STREAM_STAGES + ("reconstruct", "refine")
ALL_STAGES = STAGES + ("reconstruct",)
TYPES = {"reconstruct": ("Reconstruct",), "import": ("Import",), "motion": ("MotionCtf",), "micgate": ("Curate", "Starred", "BestMicrographs"),
         "pick": ("Pick", "ManualPick", "DeepPick", "FilamentNet", "TemplateMatch"),
         "extract": ("Extract",),
         "gate": ("Select",), "class2d": ("Class2D",), "select": ("Select",), "abinitio": ("InitialModel",),
         "refine": ("Refine3D", "HeteroRefine")}
NAMES = {"reconstruct": "Reconstruct", "import": "Import movies", "motion": "Motion & CTF", "micgate": "Micrograph gate", "pick": "Pick",
         "extract": "Extract", "gate": "Particle filter",
         "class2d": "2D classes", "select": "Select classes", "abinitio": "Ab initio", "refine": "Refine"}
# what each stage waits for before it runs again, editable on the Live page
OPTIONS = {
    "reconstruct": dict(step=10000, every_s=300.0, min_fit=0.0, pose_defocus=True, sym="", lane=""),
    "import": dict(stable_s=30.0, end_after_s=600.0),     # a new movie is taken in once its size has not changed for
                                                          # stable_s; no new movie for end_after_s: collection over
    "motion": dict(free_micrographs=False),         # micfree.auto_free at each tick (free_tick); off by default
    "micgate": {}, "pick": {}, "extract": {},
    "gate": dict(rules=[], regions=[], invert=False),   # [{col, min, max}] on filtersel's values, and regions drawn
                                              # on its 2D plots (filtersel.region_mask); none: 2D takes every particle
    "class2d": dict(min_particles=20000, first_after_s=180.0, min_first=2000, continuous=True, step=10000,
                    every_s=300.0, grow=1.5, subset_cap=0, settings={}, lane=""),
                                                # first round at min_particles - or on what there is (at least
                                                # min_first) once no particle has been extracted for first_after_s:
                                                # the collection paused or ended (_first_round); continuous: one Class2D
                                                # job that keeps
                                                # classifying - a new round once step new particles have come (or
                                                # every_s has passed with any), each from the last round's classes;
                                                # else (batch) a new job at grow x the last one's; settings: of the
                                                # first job (no template)
    "select": dict(rule="resolution", max_res_a=10.0, min_share=0.005, carry=True),   # resolution: classes at least
                                                # this good and this large are kept; auto: autoselect; hand: you choose
                                                # (a waiting Select), carry: your choice goes on to later rounds
    "abinitio": dict(min_particles=50000, min_final=2000, settings={}, lane=""),   # once, from the newest selection
                                                # holding min_particles; or, the collection over, from the last 2D
                                                # round's selection if it holds min_final (not 5,000: the
                                                # 24-movie beta-gal collection's chosen classes hold 3,500-3,900
                                                # particles; the batch chain made 2.97 A of 3,532, the Live replay's
                                                # first refinement 3.06 A of 3,866)
    "refine": dict(min_particles=50000, min_final=2000, grow=1.2, continuous=True, settings={}, reextract_box_a=0.0,
                   lane=""),
}                                               # again when the selection has grown by this factor (continuous: a
                                                # round of the same Refine3D job). lane: where the stage's first job
                                                # runs (lanes.py; "" this machine); later jobs run where its job ran
HELP = {"stable_s": "a movie is taken in when its size has not changed for this long (s)",
        "free_micrographs": "delete each motion-corrected micrograph once it has been picked and extracted (and no "
                            "other job may read it), to save disk space; its statistics, previews, picks and particles "
                            "stay. Picking or extracting it again needs a rebuild from its movie (Project > Compute & "
                            "storage). Not while refine re-extracts the selection (reextract_box_a > 0)",
        "end_after_s": "no new movie for this long (s): the collection counts as over, and 2D and refine run once "
                       "more on everything (if it has grown since their last run)",
        "min_particles": "particles needed before the first run",
        "first_after_s": "2D: or the first round on what there is once no particle has been extracted for this long "
                         "(s) - the collection paused or ended; 0: only at min_particles (or the collection over)",
        "min_first": "2D: ... if at least this many particles have been extracted",
        "min_final": "the collection over and the last 2D round selected: the first run starts with this many "
                     "particles when min_particles was never reached",
        "grow": "run again when the input has grown x this",
        "continuous": "one job that keeps going (a new round as the input grows) instead of a new job per round",
        "step": "continuous: the next round once this many new particles have come",
        "every_s": "continuous: ... or once this long has passed with any new particle (s)",
        "subset_cap": "continuous: at most this many particles classified a round - every one not classified yet and "
                      "a sample of the others; the rest keep the class of the round that last classified them; the "
                      "last round after the collection classifies all (0: every round all)",
        "rule": "resolution: the two limits below; auto: resolution + contrast of each class (as a Select job's auto); "
                "hand: you choose the classes of each round on the 2D page (a Select job waits for you; ab initio and "
                "refine take your newest choice)",
        "max_res_a": "keep classes at this resolution (Å) or better", "min_share": "and holding at least this share",
        "carry": "rule hand: your choice of classes goes on to each new 2D round by its particles (a class is kept "
                 "when most of its particles that were in your choice's round were in the classes you kept) - "
                 "change it at any time; off: a Select waits for your choice every round",
        "rules": "keep particles inside these ranges (any value of Select by values)",
        "micgate": "the pick stage takes only the micrographs this gate passes: the limits and hand verdicts of the "
                   "Motion & CTF page's micrograph panel (changed there, they apply at once to every micrograph not "
                   "picked yet)",
        "regions": "and inside these regions drawn on the 2D plots of Select by values",
        "invert": "keep the particles outside the regions instead",
        "settings": "the settings of the stage's next job (on top of its current job's)",
        "lane": "where its first job runs: empty for this machine, or a cluster's name (Project > Compute & storage); "
                "later rounds run where the stage's job ran",
        "reextract_box_a": "0: refine on the 2D extraction; > 0: re-extract the selection at the micrographs' pixel "
                           "size in a box this large (Å) for each refinement"}
MAX_RETRIES = 3                                 # a job failing this many times in a row is not started again
IDLE_RESTARTS = 3                               # a movie stage's job started again this many times in a row that did
                                                # nothing (its done count and its input's the same each time) is left
                                                # alone, the card says why, ▶ tries again (_idle_brake): an
                                                # Extract was started 230+ times, each run "0 of 0 movies to do"
PENDING_TTL_S = 15.0                            # pipeline.pending (what a movie job has left by its own rules) kept
                                                # this long per job, counts and gate revision (_pending)
TRANSIENT = ("database is locked", "out of memory", "outofmemoryerror", "the process ended without finishing", "killed",
             "cuda error", "illegal memory access", "cufft", "busy or unavailable", "brokenprocesspool",
             "resource temporarily unavailable", "connection reset", "timed out", "stale file handle",
             # GPU memory other programs held past the wait (engine.GpuMemoryShort): it may be free by the next try
             "not enough free gpu memory",
             # SIGKILL: the kernel's out-of-memory killer (a memory limit: "the job's process ended (exit code -9)" read
             # as "would fail the same way", which stopped 2D for good) or a kill
             "exit code -9",
             # a particle stack written again while the job read it (sources.StackChanged: a micrograph made again)
             "written again after its particle table was read",
             # a cluster job ended under it (cluster.py: a node lost, cancelled there, its time / memory limit, the node
             # shutting down): started again as itself - one new submission
             "the node runner was sent", "no longer lists it", "ended without reporting back",
             "ended on the node without finishing", "time limit",
             # ... and the same by the cluster's own reason (lanes._WHY), for a node runner the scheduler ended before
             # it had set its signal handlers (still starting: on a busy node, the import) or before it wrote its
             # exit.json: the error then has the cluster's reason, not the runner's line, and a lost node read as
             # "would fail the same way" was never submitted again (tests/test_live_cluster.py
             # test_a_node_lost_costs_one_submission, failing on a loaded machine). Time and memory limits are above.
             "its node failed", "its node did not start", "preempted by another job", "cancelled on the cluster")
# failures that may not happen again (a lock, memory taken by another job, a crash): retried up to MAX_RETRIES times.
# Any other (a ValueError: an input without particles, "input ... did not finish", a setting) fails the same way every
# time (retrying a DeepPick whose input "did not finish" or "has no particles" fails again): the stage stops at
# once and says what to change
RESUMABLE = ("MotionCtf", "Pick", "DeepPick", "FilamentNet", "Extract", "TemplateMatch")   # scheduler.RESUMABLE: a
                                                                                         # Resume button on the card
STALL_QUEUED_S = 300.0                          # a job queued (inputs done) longer than this: a stall
STALL_SILENT_S = 900.0                          # a running job whose run log has not changed for this long
LOW_DISK_GB = 20.0
DISK_RESUME_GB = 5.0                            # a job that failed on a full disk (DISK_FULL) waits until its disk has
                                                # this much free, then goes on by itself; never counted as a failure
DISK_REFAIL_S = 1800.0                          # ... and failing on the disk again within this long of going on
                                                # counts: past MAX_RETRIES such in a row it waits for ▶
DISK_FULL = ("no space left on device", "disk quota exceeded", "database or disk is full", "[errno 28]",
             "[errno 122]")
# a full disk is not "would fail the same way: change what it says": as that, every stage that wrote stopped
# for good, and freeing space left the session stopped until ▶ on each card


def path(project: Project) -> str:
    return os.path.join(project.root, "live.json")


def load(project: Project) -> dict:
    try:
        with open(path(project), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d["gpu_yield"] = d.get("gpu_yield") is True
    st = d.setdefault("stages", {})
    if "micgate" not in st and "pick" in st:         # a session of before the micrograph gate: it runs as its pick
        st["micgate"] = dict(state=st["pick"].get("state") or "stopped", added=time.time())   # stage does
    for k in ALL_STAGES:
        s = st.setdefault(k, {})
        s.setdefault("job", None)
        s.setdefault("state", "stopped")
        s.setdefault("auto", True)
        s["options"] = dict(OPTIONS[k], **{o: v for o, v in (s.get("options") or {}).items() if o in OPTIONS[k]})
    d.setdefault("events", [])
    from .livereview import of as _review_of
    d["review"] = _review_of(d)
    return d


def _stages(d):
    return TEMPLATE_STAGES if d.get("route") == "template" else STAGES


def configure(project: Project, *, route=None, jobs_per_gpu=None, gpu_yield=None):
    """SPA session choices. Zero restores automatic sizing. Never change a running worker's GPU claim."""
    from .gpulock import MAX_SLOTS
    from .scheduler import HOLD
    if gpu_yield is not None and type(gpu_yield) is not bool:
        raise ValueError("gpu_yield must be true or false")
    if jobs_per_gpu is not None and (type(jobs_per_gpu) is not int or not 0 <= jobs_per_gpu <= MAX_SLOTS):
        raise ValueError(f"jobs_per_gpu must be 0 (automatic) or an integer from 1 to {MAX_SLOTS}")
    with HOLD, _locked(project):
        d = load(project)
        st = d["stages"]
        if route is not None and route != d.get("route", "classical"):
            if route not in ("template", "classical"):
                raise ValueError("Choose classical or template")
            pick = _stage_job(project, st["pick"])
            if route == "template" and pick and pick.type != "TemplateMatch":
                raise ValueError("Choose TemplateMatch on the Pick card before switching to Template poses")
            downstream = _stages(d)[len(STREAM_STAGES):]
            for k in downstream:
                j = _stage_job(project, st[k])
                # A hand selection stays "waiting" even after Stop. It holds no worker.
                if j and j.status in ("queued", "running"):
                    raise ValueError(f"Stop {NAMES[k]} before changing routes")
            for k in downstream:
                st[k]["state"] = "stopped"
            # Keep each route's settings and results separate, including its best refinement.
            d["other_refine"], st["refine"] = st["refine"], d.get("other_refine") or dict(
                state="stopped", job=None, auto=True,
                options=dict(OPTIONS["refine"], min_particles=1, min_final=1, grow=1.0))
            d["route"] = route
            event(d, "Route: " + ("Template poses" if route == "template" else "Classical"))
        if jobs_per_gpu is not None:
            d["jobs_per_gpu"] = jobs_per_gpu
        if gpu_yield is not None:
            d["gpu_yield"] = gpu_yield
        save(project, d)
        if gpu_yield is False:
            _clear_yields(project, d, _yield_requests(project.jobs()), reset_rounds=True)
        if jobs_per_gpu is not None:
            for k in _stages(d):
                if k not in MOVIE_STAGES + ("class2d", "abinitio", "reconstruct", "refine"):
                    continue
                j = _stage_job(project, st[k])
                if j and j.status in ("queued", "waiting"):
                    key = "movies" if k in MOVIE_STAGES else k if k in ("class2d", "reconstruct") else "three_d"
                    want = _share_params(project, j, key)
                    if want:
                        project.set_params(j, **want)


def running_stages(project: Project) -> list:
    """The stages of this project's live session that run now (state "running"): the header's Live button glows while
    any does. Reads live.json alone (a small file), never the catalog: it is asked on every queue poll."""
    if not os.path.exists(path(project)):
        return []
    from . import livesta
    if livesta.kind(project) == livesta.KIND:   # (a session of subtomogram averaging: livesta.py)
        return livesta.running_stages(project)
    d = load(project)
    return [k for k in _stages(d) if d["stages"][k].get("state") == "running"]


def save(project: Project, d: dict):
    tmp = f"{path(project)}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    pathmap.replace(tmp, path(project))


_lock = threading.Lock()
_tick_locks: dict = {}                          # project root -> threading.Lock (one tick at a time in this process)


@contextmanager
def _locked(project: Project):
    """live.json read, changed and written by one writer at a time (threads of this process, and other processes)."""
    with _lock:
        with open(path(project) + ".lock", "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


@contextmanager
def _ticking(project: Project):
    """Yields True when this caller may tick (no other tick of this project runs, in this process or another), else
    False: two dashboards (or a dashboard and a script) ticking one project made every new job twice."""
    lk = _tick_locks.setdefault(project.root, threading.Lock())
    if not lk.acquire(blocking=False):
        yield False
        return
    try:
        with open(path(project) + ".tick", "a", encoding="utf-8") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        lk.release()


def event(d: dict, text: str):
    d["events"] = ([dict(t=time.time(), text=text)] + d.get("events", []))[:200]


def set_stage(project: Project, stage: str, job=None, state: str | None = None, auto: bool | None = None,
              options: dict | None = None, once: bool = False) -> dict:
    """Change one stage: its job (any job of the stage's types; "" clears it; the micrograph gate: "panel" = a Curate
    job following the motion stage's micrograph panel, made now), state (running / paused / stopped), auto and options;
    once: run the stage at the next tick as if auto were on (for a stage with auto off). Stopping stops the stage's
    running job (the micrograph gate: the pick stage's job takes every micrograph again); starting clears its failure
    count (a stage that gave up retries)."""
    from . import livesta
    if stage in livesta.STAGES:                  # (a stage of subtomogram averaging: livesta.py)
        return livesta.set_stage(project, stage, job, state, auto, options, once)
    if stage not in ALL_STAGES:
        raise ValueError(f"no live stage {stage!r} ({', '.join(ALL_STAGES)})")
    from .scheduler import HOLD
    guard = HOLD if job and stage in MOVIE_STAGES else nullcontext()
    with guard, _locked(project):
        return _set_stage(project, stage, job, state, auto, options, once)


@contextmanager
def form_stage(project, stage, *, new=False):
    """Keep the dashboard queue out between making/editing a movie job and assigning its Live parameters."""
    if not stage:
        yield lambda j: None
        return
    if stage not in MOVIE_STAGES:
        raise ValueError(f"Unknown live movie stage {stage!r}")
    from .scheduler import HOLD, cancel

    def assign(j):
        try:
            set_stage(project, stage, job=j.id)
        except (ValueError, KeyError, LookupError):
            if new and project.job(j.id).status in ("queued", "waiting"):
                cancel(project, j)
                project.set_params(j, request_id=None)    # the corrected form retries with the same request id
            raise

    with HOLD:
        yield assign


def set_pick_limits(project: Project, threshold="same", min_ice=None, max_std=None, max_mean=None,
                    apply: str = "new") -> dict:
    """The pick stage's job's threshold and limits changed from the Live page (pickthreshold.set_threshold on that job:
    from its stored candidates, every micrograph picked so far and every new one - no picking again). apply "new":
    the particles the extract stage's job has cut stay as they are, the micrographs it extracts from now on use the
    new picks; "all": also every micrograph extracted again with the new picks (request_reextract: a new Extract job
    of the stage, made once the running pick job has applied the change). threshold "same": as it is; None:
    automatic per micrograph. Returns pickthreshold's answer + reextract (the request, or None)."""
    from . import pickthreshold as pt
    if apply not in ("new", "all"):
        raise ValueError(f"apply {apply!r}: new or all")
    d = load(project)
    pk = _stage_job(project, d["stages"]["pick"])
    if pk is None or pk.type not in pt.TYPES:
        raise ValueError("the pick stage has no Pick / DeepPick / FilamentNet / TemplateMatch job: its threshold is set on that job")
    cur = pt.values(pk)
    th = cur["threshold"] if threshold == "same" else (None if threshold is None else float(threshold))
    r = pt.set_threshold(project, pk, th, min_ice, choice="here", max_std=max_std, max_mean=max_mean)
    req = request_reextract(project, project.job(pk.id)) if apply == "all" else None
    with _locked(project):
        d = load(project)
        if r.get("changed"):
            event(d, f"Pick: {pk.name} keeps {pt._text(pt.values(project.job(pk.id)))}"
                  + (f", max local std {max_std:g}" if max_std is not None else "")
                  + (f", max |local mean| {max_mean:g}" if max_mean is not None else "")
                  + (" - every micrograph extracted again" if req else
                     " - micrographs extracted from now on use it; what was extracted stays"))
        save(project, d)
    return dict(r, reextract=req)


def request_reextract(project: Project, pk: Job) -> dict:
    """Every micrograph of the extract stage extracted again from the pick stage's job's picks as they are now (after
    a threshold change): noted in live.json (stage extract, `reextract`); the tick makes a new Extract job like the
    stage's on the same picks once the pick job has applied its threshold revision (_extract_again). A new job, not the
    same one cutting again: the particles of the old one stay as they are - its Select jobs, 2D rounds and
    refinements keep reading them - and the uids of unchanged picks are the same in both (project.particle_uids:
    the movie and the position)."""
    with _locked(project):
        d = load(project)
        s = d["stages"]["extract"]
        ex = _stage_job(project, s)
        if ex is None or ex.type != "Extract":
            raise ValueError("the extract stage has no Extract job to extract again")
        if int(ex.params.get("picks") or 0) != pk.id:
            raise ValueError(f"{ex.name} cuts the picks of job {int(ex.params.get('picks') or 0):03d}, not {pk.name}'s")
        req = dict(pick=pk.id, rev=int(pk.params.get("threshold_rev") or 0), t=round(time.time(), 1), old=ex.id)
        s["reextract"] = req
        s.pop("why", None)
        event(d, f"Extract: every micrograph to be extracted again from {pk.name}'s picks (a new Extract job once "
                 f"{pk.name} has applied its new threshold; {ex.name} keeps its particles)")
        save(project, d)
    return req


def _extract_again(t, ex: Job, pick: Job) -> Job:
    """The re-extraction asked for (request_reextract): once the pick job has applied the threshold revision of the
    request, a new Extract job like the stage's (same settings and lane) on the same picks takes the stage, live; the
    old one is stopped as replaced (its particles kept). Continuous 2D then starts again on the new job from the old
    2D job's last classes (_class2d_live: live_start_classes). Returns the stage's job (the old one while it waits)."""
    from . import pickthreshold as pt
    s = t.st["extract"]
    req = s.get("reextract") or {}
    if int(req.get("old") or 0) != ex.id or int(req.get("pick") or 0) != pick.id:
        t.set("extract", reextract=None)
        t.note(f"Extract: the re-extraction asked for is dropped (the stage's jobs changed since: {ex.name} on "
               f"{pick.name}'s picks)")
        return ex
    if s["state"] == "stopped":
        t.why("extract", "every micrograph is to be extracted again: start the stage (▶)")
        return ex
    p = t.p.job(pick.id)
    if pt._applied(p.params) < int(req.get("rev") or 0) or pt.pending(p):
        t.why("extract", f"every micrograph is to be extracted again once {pick.name} has applied its new threshold "
                         "(it does before its next micrograph, or within a few seconds while it waits)")
        return ex
    n_old = _so_far(t.p, ex)
    new = _extract_successor(t.p, ex, pick, params=dict(live_reextract_of=ex.id))
    _retire(t.p, ex.id)
    t.use("extract", new)
    t.set("extract", reextract=None, assigned=time.time(), fails=None, gave_up=None,
          reextracted=dict(old=ex.id, new=new.id, t=round(time.time(), 1), old_micrographs=n_old[0],
                           old_particles=n_old[1], threshold=pt._text(pt.values(p))))
    t.make_live("extract", new)
    t.note(f"Extract: {new.name} extracts every micrograph again from {pick.name}'s picks ({pt._text(pt.values(p))}); "
           f"{ex.name} is stopped and keeps its {n_old[1]:,} particles of {n_old[0]:,} micrographs")
    gone = _retire_2d(t.p, t.d, ex.id)
    if gone:
        t.note(gone)
    return t.p.job(new.id)


def _stage_job(project: Project, s: dict) -> Job | None:
    """A stage's job; None when it has none, or its job was deleted (the card asks for another: a deleted job is never
    queued or resumed again by the session)."""
    try:
        j = project.job(s["job"]) if s.get("job") else None
    except (KeyError, ValueError, LookupError):
        return None
    return None if j is None or j.status == "deleted" else j


def _set_stage(project: Project, stage: str, job, state, auto, options, once=False, retire=None) -> dict:
    d = load(project)
    if stage not in _stages(d):
        raise ValueError(f"{NAMES[stage]} is not on this Live route")
    s = d["stages"][stage]
    if d.get("route") == "template" and job and stage in ("reconstruct", "refine"):
        raise ValueError("The template route creates its own reconstruction and refinement jobs")
    if job is not None:
        if job == "":
            s["job"] = None
        else:
            if stage == "micgate" and job == "panel":
                mc = _stage_job(project, d["stages"]["motion"])
                if mc is None or mc.type != "MotionCtf":
                    raise ValueError("choose the Motion & CTF stage's job first: the gate follows its micrograph panel")
                job = panel_gate(project, mc).id
            j = project.job(job)
            if d.get("route") == "template" and stage == "pick" and j.type != "TemplateMatch":
                raise ValueError("Template poses requires a TemplateMatch picker")
            if j.type not in TYPES[stage]:
                raise ValueError(f"{j.name} is a {j.type} job, not {' or '.join(TYPES[stage])}")
            if j.status == "deleted":
                raise ValueError(f"{j.name} was deleted: choose another job")
            why = _stage_problem(project, d, stage, j)
            if why:
                raise ValueError(why)
            if stage == "pick" and j.type in LEARNED:       # a trained network: on the motion stage's micrographs
                made = _learned_picker(project, d, j)
                if made.id != j.id:
                    event(d, f"{NAMES[stage]}: {made.name} picks with {j.name}'s network (nothing trained again)")
                j = made
            old = s["job"]
            if s["job"] != j.id and "settings" in s["options"] and not (options or {}).get("settings"):
                s["options"]["settings"] = {}      # its own settings now (the form made it with the ones wanted)
            if s["job"] != j.id:
                for f in ("why", "pending", "eta_at", "fails", "gave_up", "idle"):  # (about the old one)
                    s.pop(f, None)
            if stage == "class2d" and old not in (None, j.id) and _cluster_forms() and \
                    (why := _shares_submission(project, _stage_job(project, s))):
                raise ValueError(why)               # (refused before anything is written: the chosen job keeps its mark)
            s["job"] = j.id
            s["assigned"] = time.time()             # (a stop before this is not "stopped on its page": _user_stopped)
            if j.params.get("live_replaced"):        # (chosen again after the session replaced it)
                j = project.set_params(j, live_replaced=False)
            if old not in (None, j.id) and stage == "micgate":
                try:                                # the former gate: an ordinary (one-time) job again
                    oj = project.job(old)
                    if oj.type == "Curate" and oj.params.get("live"):
                        project.set_params(oj, live=False)
                except (KeyError, ValueError, LookupError):
                    pass
            if old not in (None, j.id) and stage in MOVIE_STAGES:
                _retire(project, old)               # the stage's former live job: not on beside its successor
                if stage == "extract":
                    _retire_2d(project, d, old)
            elif old not in (None, j.id) and stage in ("class2d", "refine"):
                if stage == "refine":
                    s["replaced"] = old             # (its best round: the start of the job that replaces it)
                if stage == "class2d" and _cluster_forms():   # (cluster lanes: a failed stop said; the tick's sweep
                    retire = retire or _replace_here(d)       # stops the jobs listed here that are still at work)
                    s["retired"] = sorted({*(int(x) for x in s.get("retired") or []), int(old)})
                (retire or _retire)(project, old)   # a continuous 2D / refinement replaced (⚙: a new job from its
                                                    # settings): stopped, its rounds' results kept - else
                                                    # it would wait for rounds that never come, holding its GPU
            if state is None and (s["state"] == "stopped" and j.status in ("running", "queued")
                                  or s["state"] == "paused" and s.get("auto_paused") and old != j.id):
                s["state"] = "running"              # its job runs: the card says so, not "stopped"; a stage the session
                s["resumed"] = time.time()          # paused because its job was stopped on its page goes on with the
                event(d, f"{NAMES[stage]} running")  # job chosen in its place
            beside = _follow_on(project, stage, j)
            _make_live(project, stage, project.job(j.id), s["state"])
            event(d, f"{NAMES[stage]}: {j.name}" + (f" ({j.status})" if j.status not in ("finished",) else "")
                  + (f", starts beside {beside.name} (running)" if beside is not None else ""))
    if state is not None:
        if state not in ("running", "paused", "stopped"):
            raise ValueError(f"state {state!r}: running, paused or stopped")
        if state == "running":                  # (a stage fed on a cluster lane whose nodes run other code: refused)
            from .cluster import lane_code_problem
            sj = _stage_job(project, s)
            why = lane_code_problem(project, sj if sj is not None else s["options"].get("lane"))
            if why:
                raise ValueError(f"{NAMES[stage]}: {why}")
        if state == "stopped":
            s["stopped_at"] = time.time()           # (a job started after this is adopted: _adopt)
        j = _stage_job(project, s)
        if state == "stopped" and j is not None:  # its job ends; one not started yet is cancelled (else it would
            if j.params.get("live_yield"):
                project.set_params(j, live_yield=False)
            from .scheduler import cancel, stop   # start once a GPU frees and the stage would adopt it: _adopt)
            try:
                if j.status == "running":
                    stop(project, j)
                elif j.status == "queued":
                    cancel(project, j)
            except (ValueError, PermissionError):
                pass
        s.pop("auto_paused", None)
        if state == "running" and all(x["state"] == "stopped" for x in d["stages"].values()):
            d["review"]["auto_retried"] = False  # a new session (every stage stopped): its one unattended retry again
        if state == "running":                  # ▶ is a "go on" even when it already ran: a job the user stopped on its
            s["resumed"] = time.time()           # page just before no longer pauses the stage at the next tick - also
            if j is not None:                    # when the wall clock has stepped back since that stop (WSL steps it
                now = s["resumed"]               # ~1.8 s back every ~25 s on a loaded machine: the stop read as later
                s["resumed"] = max(now, min(float(j.params.get("run_finished") or 0) + 1e-3, now + PLAY_SKEW_S))
                # than the ▶ and paused the stage again, tests/test_live_cluster.py test_a_node_lost_costs_one_
                # submission) - by at most PLAY_SKEW_S: an end stamped by a node whose clock runs ahead must not make
                # a failure after the ▶ read as one before it (_retry: not counted, started again for ever)
            s.pop("fails", None)
            s.pop("gave_up", None)
            s.pop("terminal_failure", None)
            s.pop("idle", None)                  # (a job that did nothing when started again: once more)
            s.pop("disk_resumed", None)
            s.pop("disk_failure", None)
        s["state"] = state
        if j is not None:                        # a live job: paused takes nothing new, ▶ goes on (no Resume)
            _pause_live(project, j, state == "paused")
        if state == "running" and j is not None and j.params.get("live_stop") and _local(j):
            try:                                 # ▶ before its chain's process let it go (it reads live_stop between
                project.set_params(j, live_stop=False, _when=("running",))   # passes): the stop taken back, it runs
            except ValueError:                   # on - else it ended after the ▶, read as stopped on its page, and the
                pass                             # stage paused again. (Ended by then: resumed by the tick.)
        event(d, f"{NAMES[stage]} {state}")
    if auto is not None:
        s["auto"] = bool(auto)
    if once:
        s["once"] = True
        event(d, f"{NAMES[stage]}: run once")
    if options:
        for k, v in options.items():
            if k not in OPTIONS[stage]:
                raise ValueError(f"{stage} has no option {k!r}")
            d0 = OPTIONS[stage][k]
            if k == "lane" and isinstance(v, dict) and _cluster_forms():   # Run on of a Live form, with its resources
                from .lanes import job_lane
                s["options"][k] = job_lane(project, v) or "local"
                continue
            s["options"][k] = list(v) if isinstance(d0, list) else dict(v) if isinstance(d0, dict) else \
                (str(v).lower() not in ("false", "0", "no", "off", "") if isinstance(d0, bool) else type(d0)(v))
        if stage == "reconstruct" and (s["options"]["step"] < 1 or s["options"]["every_s"] < 0):
            raise ValueError("Choose a positive particle step and a non-negative interval")
        if stage == "select" and s["options"]["rule"] not in ("resolution", "auto", "hand"):
            raise ValueError(f"select rule {s['options']['rule']!r}: resolution, auto or hand")
        s.pop("checked", None)                   # an option changed: what was found wanting is looked at again
        if stage == "gate":
            s.pop("rejected_at", None)
            from .filtersel import check_regions
            s["options"]["regions"] = check_regions(None, s["options"].get("regions"))   # (refused: none set)
    if stage in ("micgate", "pick", "motion") and (job is not None or state is not None):
        msg = apply_gate(project, d)              # the pick stage's job takes the gate now (or every micrograph)
        if msg:
            event(d, msg)
    save(project, d)
    return d


GATE_PICKERS = TYPES["pick"]   # pick-stage jobs that take a curate job
REGATE_S = 60.0         # a running learned picker that has not said it applies the gate this long after it was given
                        # it (summary gate_applied: code of before the gate reads its curate job when it starts) is
                        # started again once (_regate)


def panel_gate(project: Project, mc: Job) -> Job:
    """The micrograph gate that follows a MotionCtf job's micrograph panel: a finished Curate job in mode panel on it
    (an existing one, else a new one, run here: it finishes at once and saves the limits the panel shows for that
    job - curate.run_curate)."""
    from . import curate as cu
    rows = project.jobs("Curate")
    for r in rows.sort_values("id", ascending=False).itertuples():
        if r.status != "finished":
            continue
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if str(pr.get("mode") or "") == "panel" and int(pr.get("micrographs") or 0) == mc.id:
            return project.job(int(r.id))
    j = cu.curate_job(project, mc, cu.CurateSettings(mode="panel"), label=f"panel_of{mc.id:03d}")
    cu.run_curate(project, j, log=lambda *a, **k: None)
    return project.job(j.id)


def gate_numbers(project: Project, g: Job | None, mc: Job | None, pick: Job | None = None,
                 ex: Job | None = None) -> dict:
    """The micrograph gate's numbers now: micrographs (of the motion job), passed, rejected, rejected_unpicked (left
    out before the pick job reached them: never picked), picked_rejected (picked before the limits left them out),
    picked_rejected_unextracted (of those, not extracted: never will be), extracted_rejected (extracted: their
    particles left out of the next 2D rounds). {} without a gate or micrographs."""
    from . import curate as cu
    if g is None or mc is None:
        return {}
    with project._db() as c:
        ids = [int(r[0]) for r in c.execute("SELECT movie_id FROM micrographs WHERE job_id=?", (mc.id,))]
        picked = {int(r[0]) for r in c.execute("SELECT DISTINCT movie_id FROM picks WHERE job_id=?",
                                               (pick.id,))} if pick is not None else set()
        done = {int(r[0]) for r in c.execute("SELECT DISTINCT movie_id FROM chunks WHERE job_id=?",
                                             (ex.id,))} if ex is not None else set()
    try:
        rej = cu.rejected(project, g, ids)
    except (KeyError, ValueError, LookupError, OSError):
        return {}
    pr = rej & picked
    return dict(micrographs=len(ids), passed=len(ids) - len(rej), rejected=len(rej),
                rejected_unpicked=len(rej - picked), picked_rejected=len(pr),
                picked_rejected_unextracted=len(pr - done), extracted_rejected=len(pr & done))


def _gate_job(project: Project, d: dict) -> Job | None:
    """The micrograph gate the pick stage's job should take now: the gate stage's job while that stage runs or is
    paused (stopped: none). Only a finished one (a Curate job waiting for your review passes nothing yet)."""
    s = d["stages"]["micgate"]
    if s.get("state") not in ("running", "paused"):
        return None
    g = _stage_job(project, s)
    return g if g is not None and g.status == "finished" else None


def apply_gate(project: Project, d: dict) -> str | None:
    """The pick stage's job given the micrograph gate (its curate setting, and the gate among its inputs) - or, with
    the gate stopped, its curate cleared when the session had set it (a curate job of the user's own stays). Written
    with Project.set_params (one key, also on a running job, which reads it on its next pass). Returns an event's
    text when something changed."""
    pk = _stage_job(project, d["stages"]["pick"])
    mc = _stage_job(project, d["stages"]["motion"])
    if pk is None or pk.type not in GATE_PICKERS or mc is None:
        return None
    if int(pk.params.get("micrographs") or 0) != mc.id:
        return None                              # (a picking job of other micrographs: not the stage's yet)
    g = _gate_job(project, d)
    cur = int(pk.params.get("curate") or 0) if str(pk.params.get("curate") or "0").isdigit() else 0
    if g is None:
        if cur and int(pk.params.get("live_gate") or 0) == cur:
            project.set_params(pk, curate=0, live_gate=0)
            return f"Pick: {pk.name} takes every micrograph again (the micrograph gate is stopped)"
        return None
    if int(g.params.get("micrographs") or 0) not in (0, mc.id):
        return None
    if cur == g.id:
        return None
    project.set_params(pk, curate=g.id, live_gate=g.id, live_gate_at=time.time(), live_regate=False)
    project.add_inputs(project.job(pk.id), g)
    return (f"Pick: {pk.name} takes only the micrographs {g.name} passes"
            + (" (it runs: from its next micrograph on)" if pk.status == "running" else ""))


def _follow_on(project: Project, stage: str, j: Job) -> Job | None:
    """A Pick / Extract stage job that has not started: set to start beside its input while that runs in another
    process (scheduler.FOLLOWS; a job started by hand and adopted keeps running). Returns that input when it runs now."""
    from .scheduler import FOLLOWS
    if stage not in ("pick", "extract") or j.type not in FOLLOWS or j.status not in ("queued", "waiting", "finished",
                                                                                      "failed", "cancelled"):
        return None
    if not j.params.get("follow"):
        project.set_params(j, follow=True)
    key = "picks" if stage == "extract" else "micrographs"
    try:
        up = project.job(int(j.params[key])) if j.params.get(key) not in (None, "", 0) else None
    except (KeyError, ValueError, LookupError):
        up = None
    return up if up is not None and up.status == "running" else None


LEARNED = ("DeepPick", "FilamentNet")          # pick-stage jobs with a trained network (_learned_picker)


def _stage_problem(project: Project, d: dict, stage: str, j: Job) -> str | None:
    """Why j cannot be the stage's job, in plain words (set_stage refuses it; the card shows this), or None. A picking
    job on other micrographs than the motion stage's (a learned picker excepted: its network picks them), one waiting
    for a job that ended without finishing (it can never start), an Extract of another picking job than the pick
    stage's. Asked when the user chooses: a DeepPick made on an Extract stopped before it had extracted anything would
    otherwise be queued, fail and be queued again."""
    from .scheduler import LIVE_NEEDS, input_status
    from .cluster import lane_code_problem
    why = lane_code_problem(project, j) if j.status not in ("finished",) else None
    if why:
        return f"{j.name}: {why}"
    st = input_status(project)
    stage_job = lambda k: d["stages"][k].get("job")                                   # noqa: E731

    def name(i):
        try:
            return project.job(i).name
        except (KeyError, ValueError, LookupError):
            return f"job {int(i):03d}"
    if stage == "pick":
        mc, mic = stage_job("motion"), int(j.params.get("micrographs") or 0)
        if mc and mic and mic != int(mc) and j.type not in LEARNED:
            return (f"{j.name} picks the micrographs of {name(mic)}; the motion stage has {name(mc)}: choose a picking "
                    "job on its micrographs (+ new), or set the motion stage first")
        if j.type == "DeepPick" and int(j.params.get("positives") or 0) and j.status not in ("finished", "running"):
            from .deeppick import positives_problem   # (finished without particles: it fails the same way each time)
            try:
                why = positives_problem(project, project.job(int(j.params["positives"])),
                                        project.job(int(j.params.get("micrographs") or 0)), st.get(int(j.params["positives"])))
            except (KeyError, ValueError, LookupError):
                why = None
            if why:
                return f"{j.name} cannot run: {why}"
        needs = LIVE_NEEDS.get(j.type, ()) if j.type in LEARNED else ()
        for key in needs:
            i = int(j.params.get(key) or 0)
            if i and st.get(i) in ("failed", "cancelled", "deleted", None):
                what = "trains on the particles of" if key == "positives" else "picks with the network of"
                return (f"{j.name} {what} {name(i) if st.get(i) else f'job {i:03d}'}, which "
                        f"{st.get(i) or 'is gone'} before it made them: it can never start - make a new learned "
                        "picker on particles you trust (a Select of good 2D classes, a ManualPick that has picked, the "
                        "running Extract: its particles so far)")
    if stage == "micgate":
        mc, mic = stage_job("motion"), int(j.params.get("micrographs") or 0)
        if mc and mic and mic != int(mc):
            return (f"{j.name} judges the micrographs of {name(mic)}; the motion stage has {name(mc)}: choose a gate on "
                    "its micrographs (or the micrograph panel's)")
        if j.status in ("failed", "cancelled"):
            return f"{j.name} {j.status}: it passes no micrograph - choose another gate"
    if stage == "extract":
        pk, p = stage_job("pick"), int(j.params.get("picks") or 0)
        if pk and p and p != int(pk):
            return (f"{j.name} cuts the picks of {name(p)}; the pick stage has {name(pk)}: choose an Extract of its "
                    "picks (+ new), or set the pick stage first")
    return None


def _retire_2d(project: Project, d: dict, old_ex) -> str | None:
    """The extract stage's job replaced: the 2D stage's job made by hand on the old Extract (queued or waiting, not
    continuous) can never run - its input was stopped - and the queue would fail it ("input ... did not finish": one Live
    session's 006): it is cancelled, and continuous 2D starts on the new Extract with its settings. A running
    continuous job is left to the tick. A yielded one has no worker left to finish on the old input."""
    try:
        c2 = project.job(d["stages"]["class2d"]["job"]) if d["stages"]["class2d"].get("job") else None
        ox = project.job(old_ex)
    except (KeyError, ValueError, LookupError):
        return None
    if c2 is None or not _on_extract(project, c2, ox):
        return None
    if _is_live(c2) or c2.status not in ("queued", "waiting"):
        if c2.status == "cancelled" and c2.params.get("live_yield"):
            _retire(project, c2.id)
        return None
    _retire(project, c2.id, any_job=True)
    return f"2D classes: {c2.name} cancelled (it waited for {ox.name}, replaced); continuous 2D uses its settings"


def _learned_picker(project: Project, d: dict, j: Job) -> Job:
    """A Learned picking job (DeepPick; FilamentNet: learned filament picking) chosen for the pick stage picks the
    motion stage's micrographs as they come: the job itself when it was made on them (trained on them, or made with
    another job's network), else a new job of its type on them with its network (network = it: nothing trained again),
    its picking settings (a FilamentNet: its width, step, contrast and threshold as set on its page), the Curate /
    Starred job of the stage's former job and that job's lane. ("Train once, pick many": the network of a DeepPick
    trained on the good 2D classes, or of a FilamentNet trained on filaments drawn by hand, of an earlier session or of
    another MotionCtf job.)"""
    from .jobs import registry
    from .scheduler import queue_job
    mc = d["stages"]["motion"].get("job")
    if not mc or int(j.params.get("micrographs") or 0) == int(mc):
        return j
    mj = project.job(mc)
    old = d["stages"]["pick"].get("job")
    oj = None
    try:
        oj = project.job(old) if old else None
    except (KeyError, ValueError, LookupError):
        pass
    cur = int(oj.params.get("curate") or 0) if oj is not None and int(oj.params.get("micrographs") or 0) == mj.id else 0
    if j.type == "FilamentNet":
        th = j.params.get("threshold")
        from .filamentnet import cuts_at_junk           # (a job made before region_filter: as it runs - off on
        rf = cuts_at_junk(project, j)                    # stain)
        over = dict(network=j.id, curate=cur, region_filter=bool(rf), **({} if th is None else {"threshold": float(th)}))
    else:
        over = dict(network=j.id, threshold=None, diameter_a=0.0, curate=cur)
    st = _settings(registry()[j.type], j, over)
    lane = (oj.params.get("lane") if oj is not None else None) or None
    return queue_job(project, j.type, dict(micrographs=mj.id), st, f"net{j.id:03d}_live", lane=lane,
                     params=dict(gpu_busy_ok=bool(j.params.get("gpu_busy_ok")), **_share_params(project, j, "movies", new=True)))


def _retire(project: Project, jid, any_job: bool = False, keep=None):
    """A stage's former job (the stage given another one): a live job of the session (any_job: any) is stopped
    (queued: cancelled), so it does not go on picking or extracting beside its successor; what it made is kept. Marked
    live_replaced first: the session's own stop, never read as the user's (_user_stopped). keep (cluster lanes, a
    replaced 2D job checked as marked by _stop_replaced): its cluster stop asks it after the bkill (cluster.stop)."""
    try:
        j = project.job(jid)
    except (KeyError, ValueError, LookupError):
        return
    if not _is_live(j) and not any_job:
        return
    from .scheduler import cancel, stop
    if keep is not None and j.status == "running" and j.params.get("run_device") == "cluster" and \
            not j.params.get("live_yield"):
        from .cluster import stop as cluster_stop   # (= scheduler.stop for it; not marked again: a choice made since
        try:                                        # would be undone)
            cluster_stop(project, j, keep=keep)
        except (ValueError, PermissionError) as e:
            return str(e)
        return None
    if j.params.get("live_yield"):
        project.set_params(j, live_yield=False, live_replaced=True)
    elif j.status in ("running", "queued", "waiting"):
        project.set_params(j, live_replaced=True)
    try:
        if j.status == "running":
            stop(project, j)
        elif j.status in ("queued", "waiting"):
            cancel(project, j)
    except (ValueError, PermissionError) as e:
        return str(e)                               # (why it was not stopped: said only with cluster lanes)


def _rewire_extract(t, ex: Job, pick: Job) -> Job | None:
    """The pick stage has another job than the one the extract stage's job cuts from (e.g. a learned picker put in its
    place): a new Extract job like it (same box and settings, its lane) on the new job's picks takes the stage, live,
    and the old one stops. Only while the extract stage runs (auto, or Run once); None when it waits for that."""
    s = t.st["extract"]
    old = int(ex.params.get("picks") or 0)
    back = _replaced_extract(t, pick)
    if not t.act("extract"):
        t.why("extract", f"{ex.name} cuts the picks of job {old:03d}, the pick stage has {pick.name}",
              pending=f"take {back.name} back" if back is not None else f"make a new Extract job on {pick.name}'s picks")
        return None
    if back is not None:                                 # the pick job chosen again: its Extract back (what it cut kept)
        new = back
        t.p.set_params(new, live_replaced=False)
    else:
        new = _extract_successor(t.p, ex, pick)
    _retire(t.p, ex.id)
    t.use("extract", new)
    t.set("extract", assigned=time.time(), fails=None, gave_up=None)
    t.make_live("extract", new)
    t.note(f"Extract: {new.name} " + ("goes on with" if back is not None else "cuts") +
           f" {pick.name}'s picks (the pick stage's job changed; {ex.name} stopped)")
    gone = _retire_2d(t.p, t.d, ex.id)
    if gone:
        t.note(gone)
    return t.p.job(new.id)


def _replaced_extract(t, pick: Job) -> Job | None:
    """The newest Extract of these picks that this session replaced (live_replaced: stopped or never started, on this
    machine): a pick job chosen again gets its Extract back - resumed, what it cut kept - instead of a new job cutting
    the same picks again (one Live session's 004 / 008)."""
    rows = t.jobs[(t.jobs["type"] == "Extract") & t.jobs["status"].isin(("cancelled", "queued", "waiting"))]
    for r in rows.sort_values("id", ascending=False).itertuples():
        try:
            j = t.p.job(int(r.id))
        except (KeyError, ValueError, LookupError):
            continue
        if int(j.params.get("picks") or 0) == pick.id and j.params.get("live_replaced") and _local(j) \
                and not j.params.get("recenter"):
            return j
    return None


def _typed_boxes(project: Project, ex: Job) -> dict:
    """The boxes the user typed on an Extract job (its settings raw_box / box_px; 0 = automatic): a raw box a Live
    successor carried over from an automatic one (param live_auto_raw_box, _extract_successor; cleared when Change
    settings changes the raw box: scheduler.change_settings) is automatic - a later successor on picks of another size
    gives it the box of that size."""
    from .pipeline import extract_settings
    s = extract_settings(project, ex)
    raw, box = int(s.raw_box or 0), int(s.box_px or 0)
    if raw and raw == int(ex.params.get("live_auto_raw_box") or 0):
        raw = 0
    return dict(raw_box=raw, box_px=box)


def _extract_successor(project: Project, ex: Job, pick: Job, params: dict | None = None) -> Job:
    """A new Extract job like `ex` on `pick`'s picks (_rewire_extract, _extract_again): ex's settings with
    _extract_overrides on top. A raw box it keeps from an automatic one of ex is marked automatic (param
    live_auto_raw_box = that box), so it stays automatic for the next successor."""
    over = _extract_overrides(project, ex, pick)
    raw = int(over.get("raw_box", ex.params.get("raw_box")) or 0)
    if raw and not _typed_boxes(project, ex)["raw_box"]:
        params = dict(params or {}, live_auto_raw_box=raw)
    params = dict(_share_params(project, ex, "movies", new=True), **(params or {}))
    return _make(project, "Extract", ex, over, params=params, picks=pick.id)


def _extract_overrides(project: Project, ex: Job, pick: Job) -> dict:
    """The settings changed from the old Extract's for its successor on another pick job's picks (_rewire_extract):
    neither its selection nor its re-centring; and when the new picks are of another kind or size (particles vs
    filament segments, another diameter or width) the particle size follows the new picks (their diameter: a
    filament's width), and so does each box the user left automatic: a raw box or saved box typed on the old Extract
    job (_typed_boxes: its settings raw_box / box_px, 0 = automatic; a raw box carried over by a successor is
    automatic) stays as typed - only an automatic box follows the diameter.
    Picks of the same kind and size: the old job's fixed boxes (src_box, box) as raw_box / box_px, so the session keeps
    its first box (the automatic one follows the measured defocus, pipeline.measured_box_defocus, and 2D classes started
    on the old particles stay valid); _extract_successor marks a raw box kept so from an automatic one."""
    over = dict(select=0, recenter=0)
    try:
        old = project.job(int(ex.params.get("picks")))
    except (KeyError, ValueError, LookupError, TypeError):
        return over
    fw = lambda j: float(j.params.get("filament_width_a") or 0) > 0                          # noqa: E731
    d_old, d_new = (float(j.params.get("diameter_a") or 0) for j in (old, pick))
    if fw(old) == fw(pick) and abs(d_old - d_new) <= 0.01 * max(d_old, d_new):
        from .pipeline import src_box_of
        try:
            src, box = (src_box_of(project, ex), int(ex.params["box"])) if ex.params.get("box") else (0, 0)
        except (KeyError, ValueError, LookupError, TypeError, ZeroDivisionError):
            src, box = 0, 0
        if src > 0 and box > 0:                          # (a saved box typed at or over the raw box kept as typed)
            over.update(raw_box=src, box_px=box if box != src else _typed_boxes(project, ex)["box_px"])
        return over
    from dataclasses import replace
    from .pipeline import box_inputs, box_numbers, extract_settings
    s_old = extract_settings(project, ex)
    typed = _typed_boxes(project, ex)
    if not d_new > 0:                                    # the new picks have no size yet (a Pick waiting for one):
        over.update(particle_a=0.0, **typed)             # the box follows it once measured (pipeline.ensure_box)
        return over
    try:
        b = box_numbers(replace(s_old, particle_a=0.0, **typed), **box_inputs(project, pick))
    except (KeyError, ValueError, LookupError):          # (no box from them: the old settings stand)
        return over
    if not b:
        return over
    over.update(particle_a=0.0, **typed)                 # 0 = automatic: from the new picks' size
    return over


MOVIE_STAGES = ("motion", "pick", "extract")
LIVE_MOVIE = ("MotionCtf", "Pick", "DeepPick", "FilamentNet", "TemplateMatch", "Extract")   # movie stages' jobs that run live
                                            # (pipeline._live; a DeepPick / FilamentNet: deeppick._live_loop, a process
                                            # of its own)
LIVE_JOBS = LIVE_MOVIE + ("Class2D", "Refine3D")            # types that run live (param `live`)


def _local(j: Job) -> bool:
    from .cluster import lane_of
    return lane_of(j) is None


def _cluster_row(project: Project, j: Job, js: dict, now: float) -> dict | None:
    """What a stage's job on a cluster lane does there, for its card: {lane, state, text} - queued (and why: the lane's
    daily limit, waiting for its inputs, about to be submitted), pending in the cluster's queue (its reason), running
    on node X since, when the node last took new work from the inbox, how often it went on past a time limit. None for
    a job on this machine or one that has ended."""
    from .cluster import fed, inbox_state, lane_of
    lv = lane_of(j)
    if lv is None or j.status not in ("queued", "running"):
        return None
    P = j.params
    name = lv.get("name")
    out = dict(lane=name, state=j.status, continued=int(P.get("walltime_continued") or 0) or None)
    if j.status == "queued":
        wait = str(js.get("gpu_wait") or "")
        out["text"] = (f"queued for the cluster lane {name}: " + (wait if wait else "submitted as soon as its inputs "
                       "allow (one cluster job for the session)" if fed(j) else "submitted when its inputs have "
                       "finished"))
    else:
        since = float(P.get("run_started") or P.get("cluster_submitted") or 0)
        where = str(P.get("cluster_where") or "")
        st = str(P.get("cluster_state") or "")
        if st == "pending" or P.get("cluster_waiting"):
            out["text"] = f"waiting in the queue of the lane {name}" + (f": {where}" if where else "")
        else:
            out["text"] = (f"one cluster job on {name}" + (f", {where}" if where else "")
                           + (f", since {_ago(now - since)} ago" if since else ""))
        out["since_s"] = since and now - since
        if fed(j):
            ib = inbox_state(project, j)
            if ib.get("acked") is not None:
                out["inbox_s"] = ib["acked"]
                out["merged"] = ib.get("merged")
                out["text"] += (f"; new work last delivered {_ago(ib['acked'])} ago" if ib.get("merged") else
                                "; fed new work as it comes (none needed yet)")
            elif st != "pending":
                out["text"] += "; the node has not reported its catalog yet (starting)"
        live = js.get("live") or {}
        if live.get("next_at") or live.get("next_t"):
            out["next"] = dict(at=live.get("next_at"), in_s=live.get("next_t") and max(0.0, live["next_t"] - now))
    if out["continued"]:
        out["text"] += f" - went on past the cluster's time limit {out['continued']} time" + \
            ("s" if out["continued"] > 1 else "") + " (one new submission each)"
    return out


def _keeps_running(project: Project, j: Job) -> bool:
    """The job can run for the whole session as one job fed new work: on this machine, or on a cluster lane with
    live_long on (one long cluster job fed by the dashboard's inbox: cluster.feed)."""
    from .cluster import long_lane
    return _local(j) or long_lane(project, j)


def _is_live(j: Job | None) -> bool:
    """A job that keeps running for the session (param live): it waits for new input instead of ending."""
    return j is not None and bool(j.params.get("live"))


def gpu_share(project: Project | None = None) -> dict:
    """How the session's jobs that keep running share the queue's GPUs (each holds a slot while it runs): jobs per GPU
    for the movie jobs (MotionCtf, Pick, Extract: a process each when started apart, light between movies), 2D and 3D
    (ab initio, refine). 3 GPUs or more: the movie jobs share one, 2D and 3D one each; 2: up to 3 jobs a GPU (the queue
    puts each where fewest run: the movie jobs spread over both, 2D and 3D beside them); 1: all five share it (each
    with its share of the memory: engine.gpu_share). Never more jobs on a card than hold SHARE_MIN_GB each (_fits): five
    on one 16 GB card were capped at 2.86 GiB each, and MotionCtf of 0.66 A/px movies failed. A limit explicitly
    chosen on the Live page overrides that calculation. None: as the job or machine says."""
    if project is not None and (limit := load(project).get("jobs_per_gpu")):
        return dict(movies=limit, class2d=limit, three_d=limit)
    from .scheduler import queue_gpus
    try:
        gpus = queue_gpus()
        n = len(gpus)
    except Exception:                            # noqa: BLE001 - nvidia-smi missing: one
        gpus, n = [], 1
    if n >= 3:                                   # (the three movie jobs, each a process of its own, on one GPU)
        return dict(movies=min(3, _fits(gpus)), class2d=None, three_d=None)
    k = min(3 if n == 2 else 5, _fits(gpus))
    return dict(movies=k, class2d=k, three_d=k)


SHARE_MIN_GB = 6.0      # the least a session job gets of a shared card: a 0.66 A/px movie's frame stack alone is 4.39 GiB


def _fits(gpus) -> int:
    """How many session jobs a GPU of the queue holds at SHARE_MIN_GB each (engine.gpu_share caps each at the card less
    its headroom over the share): 2 on a 16 GB card, 3 on 24 GB, 5 (the session's five jobs) on 32, 48, 72 or 96 GB -
    each then has 6.2, 9.3, 13.8 or 18.5 GB; the smallest card of the queue sets it; 5 when the size is unknown."""
    from . import gpulock
    try:
        rows = {r["index"]: r for r in gpulock.gpu_table()}
        sizes = [rows[g]["total_gb"] for g in gpus if g in rows and rows[g].get("total_gb")]
    except Exception:                            # noqa: BLE001 - nvidia-smi missing
        sizes = []
    if not sizes:
        return 5
    total = min(sizes) * 2 ** 30
    usable = (total - max(0.1 * total, 1.5e9)) / 1e9
    return max(1, int(usable // SHARE_MIN_GB))


def _share_params(project: Project, j: Job | None, key: str, new: bool = False, *, pending_map: bool = False) -> dict:
    """jobs_per_gpu for a session job (gpu_share; live_share: set by the session), unless the user set the job's own:
    what to write on j (nothing when it has it already), or (new) the params of a new job made from template j."""
    if j is not None and j.params.get("jobs_per_gpu") and not j.params.get("live_share"):
        return {"jobs_per_gpu": j.params["jobs_per_gpu"]} if new else {}
    n = gpu_share(project).get("three_d" if key == "reconstruct" else key)
    if n and key != "movies" and not (d := load(project)).get("jobs_per_gpu") and _movies_over(project):
        # A continuous refinement holds its slot until the last selection or reconstruction arrives.
        upstream = key in ("class2d", "reconstruct")
        rf = _stage_job(project, d["stages"]["refine"]) if upstream else None
        # The ledger cannot widen an exclusive hold once the older refinement starts.
        if not new and key == "three_d" and _is_live(j) and j.type == "Refine3D":
            pending_map = d.get("route") == "template" and not j.params.get("live_end")
        if not pending_map and not (_is_live(rf) and rf.status == "running" and _local(rf)):
            n = None                             # otherwise the finished movie chain frees the whole card
    if not n and not new and j is not None and j.params.get("live_share"):
        return {"jobs_per_gpu": None, "live_share": None}
    want = {"jobs_per_gpu": n, "live_share": True} if n else {}
    if new:
        return want
    return {} if j is not None and all(j.params.get(k) == v for k, v in want.items()) else want


def _movies_over(project: Project) -> bool:
    """The collection is over (the import stage's over) and no movie job of the project runs or waits to: 2D and 3D
    jobs made (or started again) from then on take the whole card instead of a share. On one 24 GB GPU the share is a
    third (gpu_share), and the 24-movie beta-gal replay's first refinement (box 450, D2) ran out of memory at 7.04 GiB
    after the collection had ended, with nothing else on the card."""
    if not load(project)["stages"]["import"].get("over"):
        return False
    rows = project.jobs()
    busy = rows[rows["type"].isin(LIVE_MOVIE) & rows["status"].isin(("running", "queued"))]
    return len(busy) == 0


def _share_queued(t, k: str, j: Job | None, key: str):
    """A queued session job without its GPU share (made before it, or by hand) gets it: else it waits for a GPU of
    its own beside the session's running jobs."""
    if j is not None and j.status == "queued":
        want = _share_params(t.p, j, key)
        if want:
            t.p.set_params(j, **want)


def _chain_gpu(project: Project, j: Job) -> str:
    """The GPU a movie job of the session goes to when it starts on its own (resumed, beside a running input): where
    another live movie job runs, when the movie jobs share one GPU (gpu_share, 3 GPUs or more). The queue put it on
    an idle GPU, which it then kept for the session: with motion on one, a restarted Pick on another and 2D on the
    third, ab initio and refine waited for the end of the collection. '' when it is free to go anywhere (fewer GPUs,
    its gpus set by the user, no other movie job running)."""
    if gpu_share().get("movies") != 3 or (load(project).get("jobs_per_gpu") or 3) < 3:
        return ""
    own = str(j.params.get("gpus") or "auto").strip().lower()
    if own not in ("", "auto") and not j.params.get("live_gpus"):
        return ""                                    # the user's own choice
    rows = project.jobs()
    for r in rows[rows["status"] == "running"].itertuples():
        if int(r.id) == j.id or r.type not in LIVE_MOVIE:
            continue
        o = project.job(int(r.id))
        g = o.params.get("run_gpus") or []
        if o.params.get("live") and g and o.params.get("run_device") not in ("cpu", "cluster") and \
                _room(int(g[0]), j.params.get("jobs_per_gpu") or 3):
            return ",".join(str(int(x)) for x in g[:1])
    return ""


def _room(g: int, share) -> bool:
    """GPU g has a slot for one more job sharing it (the machine's GPU ledger: holders + 1 within the smallest share of
    those holding it and this job's). A MotionCtf started as an ordinary job before the session took it holds its GPU
    alone (share 1, recorded when it claimed it): a DeepPick and an Extract pinned to that GPU would wait for it for
    hours. True when the ledger cannot be read (it decides when the job starts)."""
    try:
        from . import gpulock
        led = gpulock.ledger()
        if led is None:
            return True
        from .scheduler import queue_positional        # (g is the queue's number: the table its claims use)
        table = gpulock.claim_table(positional_ok=queue_positional())
        row = next((r for r in led.snapshot(table=table, indices=[g])["gpus"] if r["index"] == g), None)
    except Exception:                                # noqa: BLE001 - no nvidia-smi, no ledger: as before
        return True
    if row is None:
        return True
    return not row.get("excluded") and int(row.get("used") or 0) + 1 <= min(int(share or 1), int(row.get("limit") or 1))


def _make_live(project: Project, stage: str, j: Job, state: str = "running"):
    """A movie stage's job (MotionCtf / Pick / Extract on this machine) made live: it keeps running for the session,
    taking each new movie / micrograph as it lands (pipeline._live), instead of ending when it has caught up and being
    queued again. Not a ManualPick, nor a job on a cluster lane with live_long off (submitted again in batches
    instead: _cluster_wait); on a lane with it on the job is one long cluster job, fed by the inbox (cluster.feed)."""
    if stage not in MOVIE_STAGES or j.type not in LIVE_MOVIE or not _keeps_running(project, j):
        return
    want = dict(live=True, live_paused=state == "paused", **_share_params(project, j, "movies"))
    if j.params.get("live_snapshot"):
        want["live_snapshot"] = False
    if j.status not in ("running", "queued"):   # (to be started again: a fresh run)
        want.update(live_end=False, live_stop=False)
    if stage in ("pick", "extract"):
        want["follow"] = True
    if j.status not in ("running", "queued"):
        g = _chain_gpu(project, j)
        if g:
            want.update(gpus=g, live_gpus=True)
        elif j.params.get("live_gpus"):              # the session's own pin, nothing to share now: anywhere again
            want.update(gpus="auto", live_gpus=False)
    elif j.status == "queued" and j.params.get("live_gpus") and project.summary_of(j).get("gpu_wait"):
        try:                                         # pinned, and waiting for that GPU: anywhere when it has no room
            g = int(str(j.params.get("gpus")).split(",")[0])
        except (TypeError, ValueError):
            g = None
        if g is not None and ((j.params.get("jobs_per_gpu") or 3) < 3 or not _room(g, j.params.get("jobs_per_gpu"))):
            want.update(gpus="auto", live_gpus=False)
    upd = {k: v for k, v in want.items() if j.params.get(k) != v}
    if upd:
        project.set_params(j, **upd)


def in_session(project: Project, j: Job) -> bool:
    """j is the job of a stage that runs or is paused: the session still owns its live / share settings."""
    try:
        d = load(project)
    except Exception:                               # noqa: BLE001 - no session, or an unreadable live.json: none
        return False
    return any(s.get("job") == j.id and s.get("state") in ("running", "paused") for s in d.get("stages", {}).values())


def release(project: Project, j: Job) -> dict:
    """A job the session made live, resumed while no running or paused stage has it (the stages stopped, the stage given
    another job): an ordinary job again - not live (it would wait for new movies for ever), without the session's GPU
    share (jobs_per_gpu 5 on one GPU capped a resumed MotionCtf at a fifth of the card: a 0.66 A/px movie's 4.39 GiB
    frame stack never fitted in 2.86 GiB) and without its GPU pin. The user's own jobs_per_gpu / gpus stay. Returns what
    changed. A stage run again makes its job live as before (_make_live at the tick)."""
    if in_session(project, j):
        return {}
    upd = {}
    if j.params.get("live"):
        upd["live"] = False
        if j.params.get("live_yield"):
            upd["live_yield"] = False
    if j.params.get("live_share"):
        upd.update(jobs_per_gpu=None, live_share=False)
    if j.params.get("live_gpus"):
        upd.update(gpus="auto", live_gpus=False)
    if upd:
        project.set_params(j, **upd)
    return upd


def unstage(project: Project, j: Job) -> list:
    """A job finalized (finalize.py) stops being the job of the (stopped) stages that had it: the card asks for another
    job, and starting the stage again never queues a finished, final job for new movies. Returns those stages."""
    if not os.path.exists(path(project)):
        return []
    with _locked(project):
        d = load(project)
        out = [k for k, s in d["stages"].items() if s.get("job") == j.id]
        for k in out:
            d["stages"][k]["job"] = None
            event(d, f"{NAMES.get(k, k)}: {j.name} was finalized with what it had done - choose a job for the stage")
        if out:
            save(project, d)
    return out


def _pause_live(project: Project, j: Job, paused: bool):
    """A live job paused (it takes nothing new; it goes on where it was when ▶ clears it) or going on."""
    if _is_live(j) and bool(j.params.get("live_paused")) != paused:
        project.set_params(j, live_paused=paused)


# ---------------------------------------------------------------------------------------------------- numbers
def _so_far(project: Project, j: Job) -> tuple[int, int]:
    """(micrographs, picks / particles) of a MotionCtf / Pick / ManualPick / Extract job now: its catalog rows, one per
    micrograph as each is done (its summary has the numbers of the end of its last run, refreshed only now and then
    while it runs)."""
    from .project import PER_MOVIE
    table, col = dict(micrographs=("micrographs", "0"), picks=("picks", "n_kept"),
                      chunks=("chunks", "n"))[PER_MOVIE[j.type]]
    with project._db() as c:
        k, n = c.execute(f"SELECT COUNT(*), COALESCE(SUM({col}), 0) FROM {table} WHERE job_id=?", (j.id,)).fetchone()
    return int(k), int(n)


def _extracted_uids(project: Project, ex: Job):
    """The uids of an Extract job's particles whose micrograph's stack is in the catalog (its chunks row). A job on a
    cluster writes its particle table into the shared folder before the dashboard takes its catalog rows in (every
    poll); a selection holding particles of the micrographs in between gave the next job, which runs on a catalog copy
    made now, particles without a stack (path "nan": its particle loading failed)."""
    import numpy as np
    p = project.table(ex, "particles").read(["uid"])
    with project._db() as c:
        done = [r[0] for r in c.execute("SELECT movie_id FROM chunks WHERE job_id=?", (ex.id,))]
    return p["uid"][np.isin(p["movie"], np.asarray(done, dtype=np.int64))]


def _rate(project: Project, j: Job | None, window_s: float = 900.0) -> float | None:
    """Particles per second the Extract job has added lately (catalog rows of the last window), None if unknown."""
    if j is None:
        return None
    with project._db() as c:
        rows = c.execute("SELECT created, n FROM chunks WHERE job_id=? AND created>? ORDER BY created",
                         (j.id, time.time() - window_s)).fetchall()
    if len(rows) < 2:
        return None
    span = max(rows[-1][0] - rows[0][0], 60.0)
    return sum(r[1] for r in rows[1:]) / span


def _count(project: Project, stage: str, j: Job | None) -> dict:
    """What a stage's job has done: movies / micrographs / picks / particles / classes / resolution."""
    if j is None:
        return {}
    if stage == "import":
        with project._db() as c:
            n = c.execute("SELECT COUNT(*) FROM movies WHERE import_job=?", (j.id,)).fetchone()[0]
        return dict(done=int(n), unit="movies")
    if stage in ("motion", "pick", "extract"):
        if j.type not in set(TYPES[stage]) | set(LIVE_MOVIE) | {"ManualPick"}:
            return dict(done=0, unit="micrographs")
        k, n = _so_far(project, j)
        return dict(done=k, unit="micrographs", **({"picks": n} if stage == "pick" else
                                                    {"particles": n} if stage == "extract" else {}))
    if stage == "micgate":                       # (status: the passed / rejected counts of gate_numbers)
        return {}
    s = project.summary_of(j)
    if stage == "class2d":
        return dict(done=int(s.get("particles") or 0), unit="particles", classes=s.get("classes"))
    if stage in ("select", "gate"):
        return dict(done=int(s.get("particles") or 0), unit="particles kept", rejected=s.get("rejected"))
    return dict(done=s.get("resolution_solvent_mask_a") or s.get("resolution_a"), unit="Å",
                particles=s.get("particles_used") or s.get("particles"))


def _tail(j: Job, n: int = 8) -> list[str]:
    """The last lines of a job's run log (or of its process's output, which also has a crash's traceback)."""
    from .scheduler import process_log
    out = []
    for p in (process_log(j), j.log_path):
        try:
            with open(p, errors="replace", encoding="utf-8") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                lines = [x.rstrip() for x in f.read().splitlines() if x.strip()]
        except OSError:
            continue
        if lines:
            out = lines[-n:]
            if any("Traceback" in x or "Error" in x for x in lines[-40:]):
                break                            # the process log has the crash: show that one
    return out


def _ago(s: float) -> str:
    s = max(0.0, s)
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def _job_state(project: Project, j: Job, jobs) -> tuple[str | None, str | None]:
    """(stall, error) of a stage's job: queued long with its inputs done, running without log output, failed."""
    now = time.time()
    if j.status == "failed":
        return None, project.summary_of(j).get("error") or "failed"
    if j.status == "cancelled":
        return None, project.summary_of(j).get("error") or "cancelled"
    row = jobs[jobs["id"] == j.id]
    since = float(row["updated"].iloc[0]) if len(row) else now
    if j.status == "queued":
        status = dict(zip(jobs["id"].astype(int), jobs["status"]))
        if all(status.get(i) == "finished" for i in j.inputs) and now - since > STALL_QUEUED_S:
            run = list(jobs[jobs["status"] == "running"]["name"])
            wait = project.summary_of(j).get("gpu_wait")
            return (f"queued for {_ago(now - since)} with its inputs done: "
                    + (f"no GPU free - {wait}" if wait else f"the GPUs run {', '.join(run[:3])}" if run else
                       "nothing runs - is the dashboard's queue on?")), None
    idle = _is_live(j) and (project.summary_of(j).get("live") or {}).get("state") in ("waiting", "paused", "ending", None)
    if j.status == "running" and not idle:       # (a live job waiting for input writes nothing: not a stall)
        try:
            quiet = now - os.path.getmtime(j.log_path)
        except OSError:
            quiet = 0.0
        if quiet > STALL_SILENT_S:
            return f"running, but its log has not changed for {_ago(quiet)}", None
    return None, None


def _live_text(stage: str, lv: dict, j: Job) -> str:
    """A live movie job's line on its card: what it does now."""
    st = lv.get("state")
    if stage in ("class2d", "refine"):
        if j.params.get("live_paused") or st == "paused":
            return "paused: no new round until ▶ (it keeps its classes / map)"
        return "running: a new round as particles come"
    unit = "movies" if stage == "motion" else "micrographs"
    if j.params.get("live_paused") or st == "paused":
        return f"paused: takes no new {unit} (▶ goes on where it was)"
    if st == "working":
        return f"working on {int(lv.get('todo') or 0):,} new {unit}"
    if st == "gain":                             # (pipeline._live: the MotionCtf's gain estimate holds the chain)
        n, need = int(lv.get("movies") or 0), int(lv.get("need") or 0)
        if lv.get("estimating"):
            what = f"estimating the gain from the {n:,} movies so far"
            return what + ("" if stage == "motion" else " (Motion & CTF): micrographs follow")
        what = f"{n:,} of the {need:,} movies the gain is estimated from are here"    # ("waiting for 17 of the 20
        if stage != "motion":                                                       # movies" read as 17 to come)
            return f"waiting for Motion & CTF's gain estimate ({what})"
        more = max(0, need - n)
        return f"waiting for {more:,} more movie{'s' * (more != 1)}: {what}"
    if st in ("waiting", "ending"):
        last = lv.get("last_new")
        return (("the collection is over: it ends once it has done what came" if st == "ending" else
                 f"caught up - waiting for new {unit}") + (f" (last done {_ago_txt(last)})" if last else ""))
    return "running"


_folder: dict = {}                              # project root -> what the last tick saw in the Import job's folder


def _helical_hint(project: Project, d: dict, s: dict, j, jobs) -> dict | None:
    """The refine stage of a session of filament segments without a helical symmetry yet: the C1 refinement to find it
    on (the best round, else the stage's finished job) - the Live page offers a HelicalSymmetry on it (with the 2D
    stage's classification as its segments) that queues the helical refinement itself (then_refine auto), unless one
    (or an earlier HelicalSearch) is already there."""
    try:
        ex = d["stages"]["extract"]["job"]
        if not ex or "psi_prior_deg" not in project.table(project.job(ex), "particles").columns:
            return None
        rid = s.get("best") or (j.id if j is not None and (j.status == "finished" or (    # a live one's best
            j.status == "running" and project.summary_of(j).get("resolution_a"))) else None)        # round so far
        if rid is None:
            return dict(text="filament segments: the refinement runs without symmetry (C1); once it has a map, find "
                             "the helical symmetry on it")
        rj = project.job(rid)
        if float(rj.params.get("helical_rise_a") or 0) > 0 or (s.get("options", {}).get("settings") or {}).get(
                "helical_rise_a"):
            return None
        for r in jobs.itertuples():
            if r.type in ("HelicalSymmetry", "HelicalSearch") and r.status not in ("failed", "cancelled", "deleted") and \
                    json.loads(r.params or "{}").get("map") == rj.id:
                return dict(text=f"helical symmetry search {int(r.id):03d} on {rj.name}: {r.status}", search=int(r.id))
        c2 = d["stages"]["class2d"]["job"]            # (the index only when finished: a job waits for its inputs)
        c2 = c2 if c2 and project.job(c2).status == "finished" else None
        return dict(text=f"filament segments refined without symmetry ({rj.name}): find the helical symmetry on its "
                         "map, then refine with it", map=rj.id, index=c2)
    except (KeyError, ValueError, LookupError, OSError, TypeError):
        return None


def status(project: Project) -> dict:
    """The Live page: every stage with its job, state, options and numbers (from the catalog), what it waits for and
    roughly when it runs next, a stall or error (with the job's log tail); the movies' arrival, disk, last tick. One
    catalog connection for all of it (Project.batch: a connection opened per query cost ~60 ms each on a Windows
    drive through WSL - 21 of them, 1.4 s a poll)."""
    from . import livesta
    if livesta.kind(project) == livesta.KIND:   # (a session of subtomogram averaging: livesta.py)
        return livesta.status(project)
    with project.batch():
        return dict(_status(project), kind="spa")


def _slot_help(wait):
    if not wait:
        return ""
    full = any(int(used) >= int(limit) for used, limit in re.findall(r"(\d+) of (\d+) slots used", wait))
    if not full and not re.search(r": project [^;]+ job \d+|no GPU free|GPU \S+ full", wait):
        if "GB free" in wait:
            return ". Stop a stage to free GPU memory."
        return ""
    return ". Raise Live → Jobs per GPU if memory permits, or stop a stage to free a slot."


def _status(project: Project) -> dict:
    from .jobspec import key_of
    from .jobs import registry
    from .scheduler import input_status, live_waiting_for
    d = load(project)
    jobs = project.jobs()
    status = input_status(project, jobs)
    from . import lanes
    cluster_forms = _cluster_forms()           # the forms' prefill: only with cluster lanes in the user's lanes.yaml
    if cluster_forms:
        from .cluster import long_lane
        default = lanes.default_lane(project) or lanes.LOCAL
        view = SimpleNamespace(p=project, st=d["stages"])
        view.job = lambda k: _Tick.job(view, k)
        selected = _selection(view) if d.get("route") != "template" else None
    out = []
    prev = None
    gate: dict = {}
    now = time.time()
    from .review import project_gate
    review_gate = project_gate(project)
    flags = {} if review_gate else {f.get("stage"): f for f in d["review"].get("flags") or ()}   # (livereview._warn)
    for k in _stages(d):
        s = d["stages"][k]
        j = _stage_job(project, s)
        c = _count(project, k, j)
        row = dict(stage=k, name=NAMES[k], types=list(TYPES[k]), state=s["state"], auto=s["auto"],
                   options=s["options"], help={o: HELP.get(o, "") for o in s["options"]},
                   job=j.name if j else None, job_type=j.type if j else None, job_status=j.status if j else None,
                   key=None, why=s.get("why"), eta_s=s.get("eta_at") and max(0.0, s["eta_at"] - now),
                   pending=s.get("pending") if not s["auto"] else None, error=s.get("error"), stall=None, **c)
        if cluster_forms:
            lane = s["options"].get("lane") or default
            if (j.type if j else TYPES[k][0]) in lanes.LOCAL_ONLY:
                lane = lanes.LOCAL
            form = row["form"] = dict(lane=lane if isinstance(lane, dict) else dict(name=lane))
            if k == "class2d":
                form["stream"] = s["options"]["continuous"] and long_lane(project, form["lane"])  # (batches: no)
                if (ex := d["stages"]["extract"]["job"]) and running_live_extract(project, dict(particles=ex)):
                    form["particles"] = ex      # (else the stage's settings: its first continuous job's, as before)
            elif k in ("pick", "extract"):
                form["follow"] = True
            elif selected and k in ("abinitio", "refine"):
                form["class2d" if k == "abinitio" else "particles"] = selected.id
                start = s.get("best") or d["stages"]["abinitio"]["job"]
                if k == "refine" and status.get(start) == "finished":
                    form.update(poses=start, reference=start)
        if d.get("route") == "template":
            row["template_route"] = True
            if k == "pick":
                row["types"] = ["TemplateMatch"]
            if k == "refine":
                row["types"] = ["Refine3D"]
                row["help"].update(min_particles="Start with this many particles in a reconstruction.",
                                   grow="Refine again when the number of particles grows by this factor.",
                                   min_final="Minimum particle count for a first round at the end of collection.")
            if k == "reconstruct":
                row["help"].update(sym="Point group. Leave blank to use the template picker’s symmetry.",
                                   min_fit="Minimum template match score (z). Zero keeps every extracted match.",
                                   pose_defocus="Use each match’s best defocus plane.",
                                   step="New extracted particles before the next reconstruction.",
                                   every_s="With new particles, run after this interval. Zero turns off the timer.")
        if s.get("job") and j is None and (k == "import" or k in MOVIE_STAGES):   # (later stages make their own)
            row["why"] = f"its job {int(s['job']):03d} was deleted: choose another"
        if flags.get(k):                                  # a "may be wrong" check flagged the result this stage
            row["flag"] = dict(text=flags[k]["text"], job=flags[k]["name"],     # uses: a warning, the stage goes on
                               reasons=[r.get("text") for r in flags[k].get("reasons") or ()])
        if s.get("gave_up"):
            row["stall"] = s["gave_up"]
        elif s.get("stall") and (s["state"] == "running" or s.get("review_paused")):   # (the tick's: a wait that
            row["stall"] = s["stall"]                     # cannot end by itself; paused for review: livereview)
        if j is not None and j.status != "finished" and s.get("prev") and k not in ("motion", "pick", "extract"):
            try:
                pj = project.job(s["prev"])
                row["last"] = dict(job=pj.name, **_count(project, k, pj))
            except (KeyError, ValueError, LookupError):
                pass
        if k in ("refine", "reconstruct") and s.get("best") and s.get("best") != (j.id if j else None):
            try:                                 # the best map so far, when the stage's job is not it
                bj = project.job(s["best"])
                row["last"] = dict(job=bj.name + " (best)", **_count(project, k, bj))
            except (KeyError, ValueError, LookupError):
                pass
        if j is not None:
            js = project.summary_of(j)
            row["key"] = key_of(j.type, js, registry())
            if j.status == "cancelled" and j.params.get("live_replaced"):   # (not "failed: stopped by the user")
                row["key"] = "stopped by the session: the job before it in the session was replaced"
            elif j.status == "cancelled" and j.params.get("live_regate"):
                row["key"] = "stopped by the session to take the micrograph gate: it goes on"
            elif j.status == "cancelled" and j.params.get("live_yield"):
                where = "in host memory" if j.params.get("live_yield_mem") else "on its GPU"
                row["key"] = (f"made room {where} for a job of the session: goes on from its best round when the "
                              "next round is due" if j.type == "Refine3D" else
                              f"made room {where} for a job of the session: goes on once particles come")
            if k in ("abinitio", "refine", "reconstruct") and not row.get("warn"):
                from .symalign import frame_warning_of   # (a group imposed in a weak symmetry frame: the job's
                if w := frame_warning_of(js):            # warning on the card too)
                    row["warn"] = w
            if j.type == "MotionCtf":                # the fixed-pattern check / estimated gain (gainest.py)
                from .pipeline import gain_line
                row["gain"] = gain_line(js, j.params)
            if j.status == "cancelled" and j.params.get("live_yield") and j.type in LIVE_MOVIE:
                row["yielded"] = True
                row["key"] = "released the GPU between passes, resumes when new data arrives"
            row["resumable"] = j.type in RESUMABLE and j.status in ("failed", "cancelled") and not row.get("yielded")
            row["follow"] = bool(j.params.get("follow"))
            if js.get("follows") and j.status == "running" and js.get("follows_status") == "running":
                try:
                    ft = project.job(js["follows"]).type
                except (KeyError, ValueError, LookupError):
                    ft = None
                row["beside"] = dict(job=js["follows"], done=js.get("follows_done"), total=js.get("follows_total"),
                                     type=ft)
            elif j.status == "queued" and j.params.get("follow") and k in ("pick", "extract"):
                up = _follow_on(project, k, j)
                if up is not None:              # (waits for a GPU, or for its input's first micrograph)
                    row["why"] = row["why"] or (f"starts beside {up.name} (running) when a GPU is free"
                                                + (f": {js['gpu_wait']}" if js.get("gpu_wait") else ""))
            from .cluster import CAP_WAIT
            if j.status == "queued" and str(js.get("gpu_wait") or "").startswith(CAP_WAIT):
                row["why"] = js["gpu_wait"]            # (its cluster lane's daily limit of submissions: cluster.under_cap)
            elif j.status == "queued" and js.get("gpu_wait") and js["gpu_wait"] not in (row["why"] or ""):   # (every GPU held by other jobs or
                row["why"] = f"{j.name} queued for a GPU: {js['gpu_wait']}"      # programs: the motion card said
                                                                                  # nothing)
            if j.status == "queued" and _is_live(j) and (need := live_waiting_for(j, status, project)):
                key, src = need
                up = _stage_job(project, {"job": src})
                row["why"] = f"waiting for {key} from {up.name if up else src} ({status.get(src, 'missing')})"
            elif j.status == "queued" and _local(j) and js.get("gpu_wait"):
                row["why"] += _slot_help(js["gpu_wait"])
            cl = _cluster_row(project, j, js, now)
            if cl:
                row["cluster"] = cl
            if j.status == "running" and s["state"] == "stopped":
                row["why"] = f"stopping: {j.name} ends within a few seconds" if (
                    j.params.get("live_stop") or float(j.params.get("run_started") or 0) <= float(
                        s.get("stopped_at") or 0)) else row["why"]
            elif j.status == "running" and j.params.get("run_live") is False and k in MOVIE_STAGES:
                row["why"] = (f"{j.name} runs as an ordinary job (it was started before the session took it): it does "
                              "the movies it had and ends, and the session starts it again live for the ones that "
                              "came since - pause has no hold on it until then")
            if _is_live(j) and not row["why"]:    # a job that keeps running: what it does now
                lv = js.get("live") or {}
                last = lv.get("last_new") or lv.get("round_t")
                row["live"] = dict(state=lv.get("state") if j.status == "running" else j.status,
                                   round=lv.get("round") or lv.get("rounds"), since_s=lv.get("since") and now - lv["since"],
                                   last_s=last and now - last, paused=bool(j.params.get("live_paused")),
                                   ending=bool(j.params.get("live_end")))
                if j.status == "running" and not row["why"]:
                    row["why"] = _live_text(k, lv, j)
            stall, err = _job_state(project, j, jobs)
            row["stall"] = row["stall"] or stall
            if err and j.status == "failed":
                row["error"] = err
                row["log_tail"] = _tail(j)
            elif err and j.status == "cancelled":
                row["why"] = row["why"] or err
        if k == "refine" and not row.get("template_route"):
            hint = _helical_hint(project, d, s, j, jobs)
            if hint:
                row["helical"] = hint
        if k == "micgate":
            _gate_row(project, d, row, j)
        if k == "select" and j is not None and j.status == "waiting":    # (no "0 particles kept": the choice is yours)
            row.update(done=None, choose=j.name, rule=s["options"].get("rule"))
        if k == "select":
            _select_row(project, d, row, j)
        if k == "pick" and j is not None:
            from . import pickthreshold as pt
            if j.type in pt.TYPES:               # the card's threshold editor
                row["limits"] = dict(pt.values(j), pending=pt.pending(j), kind=pt.kind(j),
                                     text=pt._text(pt.values(j)))
        if k == "extract":
            row["reextract"] = s.get("reextract")
            row["reextracted"] = s.get("reextracted")
            if j is not None and js.get("steep_planes_warning"):    # (pipeline.steep_record: a lost tilt verdict)
                row["steep"] = js["steep_planes_warning"]
        if k == "gate":
            _filter_row(project, d, row)
        if k in ("motion", "pick", "extract") and prev is not None and prev.get("done") is not None and c:
            left = int(gate.get("rejected_unpicked" if k == "pick" else "picked_rejected_unextracted") or 0) \
                if k in ("pick", "extract") else 0          # (what the gate left out is not waiting)
            row["waiting"] = max(0, int(prev["done"] or 0) - left - int(c.get("done") or 0))
            if row["waiting"] and j is not None:     # by its own rules: what its gate / the panel's limits leave out,
                pv = _pending(project, j, int(c.get("done") or 0), int(prev["done"] or 0))   # purged, unreadable
                if pv is not None:                   # ones are not waiting - the card says how many and why
                    from .pipeline import left_out_text
                    row["waiting"] = pv["todo"]
                    row["left_out"] = left_out_text(pv) or None
            if j is not None and j.status in ("running", "queued"):
                row["pending"] = None               # its job is on them now (one adopted as it runs: all its movies)
            elif row["waiting"] and (s["state"] != "running" or not s["auto"]) and j is not None:
                row["stall"] = row["stall"] or (f"{row['waiting']} waiting: the stage is "
                                                f"{s['state'] if s['state'] != 'running' else 'on auto off'}")
        if k in ("motion", "pick", "extract") and j is not None:    # its numbers in the user's terms: done of what
            from . import pipeline as pl                            # its gate passes, made, left out and why
            if j.type in pl.VERB:
                pv = _pending(project, j, int(c.get("done") or 0) if c else 0,
                              int((prev or {}).get("done") or 0))
                lc = pl.live_counts(project, j, pv=pv) if pv is not None else None
                if lc is not None:
                    row["counts"] = lc
        for key in ("why", "stall"):                 # a GPU wait's times (gpulock: {t:...}) as durations
            if "{t:" in str(row.get(key) or ""):
                from .gpulock import format_wait
                row[key] = format_wait(row[key])
        if k == "motion" and j is not None and j.params.get("changed_movies"):
            n_ch = len(j.params["changed_movies"])
            row["why"] = ((row.get("why") or "") + f" ({n_ch} movie file{'s' * (n_ch > 1)} changed after "
                          "processing: not made again - see the events)").strip()
        if k in ("motion", "pick") and j is not None:
            from .livepreview import attach
            attach(project, row, j)
        out.append(row)
        if k == "micgate":
            gate = row.pop("_numbers", {})
            continue                                 # (the pick stage's input is the motion stage's micrographs)
        prev = c
    _upstream(out)
    if d.get("route") != "template":
        _blocked_3d(out)
    imp = next((r for r in out if r["stage"] == "import"), {})
    with project._db() as c:
        last = c.execute("SELECT MAX(added), COUNT(*) FROM movies").fetchone()
        recent, first = c.execute("SELECT COUNT(*), MIN(added) FROM movies WHERE added>?", (now - 900,)).fetchone()
    f = _folder.get(project.root, {})
    movies = dict(total=int(last[1] or 0), last_s=None if last[0] is None else now - float(last[0]),
                  per_min=round((recent - 1) / max(1.0, (now - first) / 60), 2) if recent and recent > 1 else 0.0,
                  growing=f.get("growing", []),
                  skipped=f.get("skipped", []), folder=f.get("files"), newest_file_s=None if not f.get("newest") else
                  now - f["newest"], duplicates=list(d["stages"]["import"].get("duplicates") or []))
    if imp and imp.get("state") == "running" and movies["last_s"] and movies["last_s"] > 600 and not movies["growing"]:
        imp["why"] = f"no new movie for {_ago(movies['last_s'])}"
    try:
        disk = shutil.disk_usage(project.root).free / 1e9
    except OSError:
        disk = None
    ex = next(r for r in out if r["stage"] == "extract")
    gpu_warning = None
    if d.get("jobs_per_gpu"):
        from .scheduler import queue_gpus
        try:
            if d["jobs_per_gpu"] > _fits(queue_gpus()):
                gpu_warning = (f"Each job may get less than {SHARE_MIN_GB:g} GB of GPU memory. "
                               "Choose Auto or fewer jobs per GPU if motion correction fails.")
        except ValueError:                       # invalid GPU list: the queue reports it
            pass
    return dict(stages=out, route=d.get("route", "classical"), jobs_per_gpu=d.get("jobs_per_gpu", 0),
                gpu_yield=d["gpu_yield"], gpu_warning=gpu_warning,
                events=d["events"][:40], movies=movies, disk_free_gb=disk,
                review=dict(d["review"], gate=review_gate, **({} if not review_gate else {"flags": []})),
                low_disk=disk is not None and disk < LOW_DISK_GB,
                particles_per_min=d["stages"]["extract"].get("rate"),
                ticked_s=None if not d.get("ticked") else now - d["ticked"],
                running=any(d["stages"][k]["state"] == "running" for k in _stages(d)))


def _filter_row(project: Project, d: dict, row: dict):
    """The particle filter's card: its rules (editable on the card), and what passed it in the 2D stage's last
    round (the round's summary `gate`: passed of how many) - a change applies from the next round on."""
    o = d["stages"]["gate"]["options"]
    row["rules"] = list(o.get("rules") or [])
    row["regions_n"] = len(o.get("regions") or [])
    row["invert"] = bool(o.get("invert"))
    c2 = _stage_job(project, d["stages"]["class2d"])
    if c2 is not None and c2.type == "Class2D":
        sc = project.summary_of(c2)
        g = sc.get("gate") or {}
        if g:
            row["last_round"] = dict(job=c2.name, round=sc.get("round"), passed=g.get("passed"), of=g.get("of"),
                                     rules=g.get("rules") or [])


def _select_row(project: Project, d: dict, row: dict, sel: Job | None):
    """The select stage's card and its gallery on the Live page: the 2D stage's job and its newest round, the classes
    chosen for that round (yours, or carried forward from your last choice: carried_from), per round what was kept
    (rounds: the session's selections of this 2D job, newest first)."""
    c2 = _stage_job(project, d["stages"]["class2d"])
    if c2 is None or c2.type != "Class2D":
        return
    sc = project.summary_of(c2)
    rnd = int(sc.get("round") or 0) or None
    g = dict(class2d=c2.name, round=rnd, live=_is_live(c2), classes=len(sc.get("table") or []) or None)
    if sel is not None and int(sel.params.get("source") or 0) == c2.id:
        g.update(select=sel.name, status=sel.status, select_round=sel.params.get("source_round"),
                 chosen=[int(x) for x in sel.params.get("classes") or []] if sel.status == "finished" else None,
                 carried=bool(sel.params.get("carried_from")), carried_round=sel.params.get("carried_round"),
                 how=sel.params.get("carried_how"))
        if sel.params.get("moved_to_round"):
            g["moved"] = {k: sel.params.get(k) for k in ("chosen_round", "chosen_classes", "moved_to_round",
                                                          "moved_classes", "moved_how")}
        if g["carried"]:
            own = _own_choice(project, sel)
            if own.id != sel.id:
                g["carried_from"] = own.name
                g["carried_round"] = own.params.get("chosen_round") or own.params.get("source_round")
    rows = project.jobs("Select")
    hist = []
    for r in rows.sort_values("id", ascending=False).itertuples():
        if r.status != "finished":
            continue
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if int(pr.get("source") or 0) != c2.id or pr.get("rejected_of"):
            continue
        hist.append(dict(job=str(r.name), round=pr.get("source_round"), classes=len(pr.get("classes") or []),
                         particles=int((project.summary_of(project.job(int(r.id))) or {}).get("particles") or 0),
                         carried=bool(pr.get("carried_from")),
                         by=("carried" if pr.get("carried_from") else "you" if pr.get("live_hand") or not
                             str(r.label or "").startswith("live_of") else "rule")))
        if len(hist) >= 8:
            break
    g["rounds"] = hist
    row["gallery"] = g
    if d["stages"]["select"]["state"] == "stopped" and rnd and not row.get("why"):
        row["why"] = (f"stopped: ▶ selects the classes of every round of {c2.name} (round {rnd} is done) by the rule "
                      f"{d['stages']['select']['options'].get('rule')}")


LIMIT_TEXT = {"ctf_fit_a": ("CTF fit", "Å"), "defocus_a": ("defocus", "Å"), "astigmatism_a": ("astigmatism", "Å"),
              "phase_shift_deg": ("phase shift", "°"),
              "ctf_score": ("CTF score", ""), "ctf_tilt_deg": ("CTF tilt", "°"), "drift_a": ("drift", "Å"),
              "local_rms_a": ("local motion", "Å"), "ice_a": ("ice", "Å"), "ice_ring": ("water ring", "%")}


def _limits_text(lim: dict) -> list[str]:
    """The panel's limits in words ("CTF fit ≤ 8 Å", "defocus 3,000–40,000 Å")."""
    out = []
    for c, (lo, hi) in lim.items():
        if c == "ctf_failed":                        # (curate drop_failed_ctf: a rule, not a range)
            if hi is not None:
                out.append("failed CTF fits left out")
            continue
        name, unit = LIMIT_TEXT.get(c, (c, ""))
        f = lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:g}"          # noqa: E731
        u = f" {unit}" if unit and unit != "%" else unit
        if lo is not None and hi is not None:
            out.append(f"{name} {f(lo)}–{f(hi)}{u}")
        elif hi is not None:
            out.append(f"{name} ≤ {f(hi)}{u}")
        elif lo is not None:
            out.append(f"{name} ≥ {f(lo)}{u}")
    return out


def _gate_row(project: Project, d: dict, row: dict, g: Job | None):
    """The micrograph gate's card: passed of made, left out (by the limits / by hand), the limits it judges by, what
    was picked before it left a micrograph out. row["_numbers"]: gate_numbers for the pick / extract rows."""
    from .pipeline import gate_of
    mc = _stage_job(project, d["stages"]["motion"])
    pk = _stage_job(project, d["stages"]["pick"])
    ex = _stage_job(project, d["stages"]["extract"])
    row["about"] = HELP["micgate"]
    row["motion_job"] = mc.name if mc is not None else None
    applied = gate_of(project, [pk]) if pk is not None else None
    row["applied"] = applied is not None and g is not None and applied.id == g.id
    if g is None or mc is None:
        return
    n = gate_numbers(project, g, mc, pk, ex if ex is not None and pk is not None
                     and int(ex.params.get("picks") or 0) == pk.id else None)
    row["_numbers"] = n if row["applied"] else {}
    if not n:
        return
    row.update(done=n["passed"], unit=f"of {n['micrographs']:,} micrographs pass", rejected=n["rejected"],
               micrographs=n["micrographs"])
    from . import curate as cu
    if cu.is_panel(g):
        ps = cu.panel_summary(project, g)
        row["limits"] = _limits_text(ps["limits"])
        row["rejected_by"] = ps["rejected_by"]
        row["by_hand"] = dict(kept=ps["kept_by_you"], left_out=ps["rejected_by_you"])
        row["flagged"], row["flag_note"] = ps.get("flagged") or {}, ps.get("flag_note") or ""
        row.update({k: ps[k] for k in ("ctf_failed_by", "ctf_failed_note") if ps.get(k)})
        row["panel"] = True
    elif g.type == "Curate" and g.status == "finished":
        gs = project.summary_of(g)
        row["limits"] = _limits_text({c: v for c, v in (gs.get("limits") or {}).items() if v != [None, None]})
        row["rejected_by"] = gs.get("rejected_by") or {}
        row["by_hand"] = dict(kept=int(gs.get("kept_by_you") or 0), left_out=int(gs.get("rejected_by_you") or 0))
        row["flagged"] = gs.get("flagged") or {}         # (kept, counted: curate.FLAGS)
        row["flag_note"] = gs.get("flag_note") or ""
        row.update({k: gs[k] for k in ("ctf_failed_by", "ctf_failed_note") if gs.get(k)})
    if g.type == "Curate":                       # the card's editor: the limits as settings, editable at any time
        row["mode"] = str(g.params.get("mode") or "review")
        row["editable"] = cu.is_live(g) or cu.is_panel(g)
        try:
            row["settings"] = cu.current_settings(project, g)
        except (KeyError, ValueError, LookupError):
            pass
        if g.params.get("live") and g.status == "finished":
            row["live"] = dict(state="judging", paused=d["stages"]["micgate"].get("state") == "paused")
    if n.get("picked_rejected") and row["applied"]:       # (the gate off: nothing of this happens)
        row["late"] = (f"{n['picked_rejected']:,} micrograph{'s' * (n['picked_rejected'] > 1)} picked before the limits "
                       "left them out: " + (f"{n['extracted_rejected']:,} extracted - their particles are left out of "
                                            "the next 2D rounds" if n.get("extracted_rejected") else "")
                       + ("; " if n.get("extracted_rejected") and n.get("picked_rejected_unextracted") else "")
                       + (f"{n['picked_rejected_unextracted']:,} not extracted" if n.get("picked_rejected_unextracted")
                          else ""))
    if pk is not None and not row["applied"] and d["stages"]["micgate"].get("state") in ("running", "paused"):
        row["why"] = row.get("why") or f"{pk.name} does not take the gate yet (the next look gives it)"


def _blocked_3d(rows: list):
    """Select, ab initio and refine waiting on a stage before them that stalled (the user must act there) say so on
    their own card ("waiting for Ab initio: ...") instead of their usual wait line; the stall stays with that stage."""
    by = {r["stage"]: r for r in rows}
    for k, u in (("select", "class2d"), ("abinitio", "select"), ("refine", "abinitio")):
        r, up = by[k], by[u]
        if r.get("stall") or r.get("error") or r.get("job_status") in ("running", "queued", "waiting"):
            continue
        reason = up.get("stall") or (up.get("why") if up.get("blocked_by") else None)
        if reason and str(r.get("why") or "").startswith("waiting for"):
            r["why"] = f"waiting for {NAMES[u]}: {reason}"
            r["blocked_by"] = up.get("blocked_by") or u


def _upstream(rows: list):
    """A stage whose job has nothing to do because the stage before it waits for the user, failed or was stopped says
    so (an Extract following a Pick that waits for its particle size read "caught up - waiting for new micrographs";
    2D "the first round at 20,000 particles (0 now)")."""
    by = {r["stage"]: r for r in rows}
    for k, u in (("pick", "motion"), ("extract", "pick"), ("class2d", "extract")):
        if k not in by:
            continue
        r, up = by[k], by[u]
        if not r.get("job") or not up.get("job") or r.get("error") or r.get("job_status") in ("failed", "cancelled"):
            continue
        stuck = up.get("job_status") in ("waiting", "failed", "cancelled") or (
            up.get("job_type") == "ManualPick" and up.get("job_status") == "queued") or (
            up.get("stall") and up.get("job_status") != "running")
        idle = r.get("job_status") in ("queued", "waiting") or (r.get("live") or {}).get("state") in (
            "waiting", None, "running", "queued")
        if stuck and idle and not up.get("yielded"):
            reason = up.get("error") or up.get("stall") or up.get("why") or up.get("job_status")
            if "killed for lack of memory" in str(up.get("stall") or ""):   # (its retry's wait, not the kill's text
                reason = up["stall"]                                          # "the process ended without finishing")
            r["why"] = f"waiting for {up['job']}: {reason}"
            r["blocked_by"] = up["stage"]


# ---------------------------------------------------------------------------------------------------- the ticks
_sizes: dict = {}                               # movie path -> (size, first seen at that size)


def _new_movies(project: Project, imp: Job, stable_s: float) -> list[str]:
    """Movies in the Import job's folder not in the project yet whose size has been stable for stable_s (a truncated
    MRC file never is); what was seen is kept for status (growing / skipped files)."""
    from .moviejobs import movie_paths, truncated
    try:
        paths = movie_paths(imp.params["movies"])
    except (ValueError, KeyError, OSError):
        _folder[project.root] = dict(files=0)
        return []
    from . import pathmap                           # (a project made on WSL, live on Windows: its movies recorded
    have = {pathmap.key(p) for p in project.movies()["path"]}   # as /mnt/e/..., the folder listed as E:\...)
    now, out, growing, skipped, newest = time.time(), [], [], [], 0.0
    for p in paths:
        if pathmap.key(p) in have or pathmap.key(pathmap.absolute(p)) in have:
            continue
        try:
            st = os.stat(p)
        except OSError:
            continue
        n = st.st_size
        newest = max(newest, st.st_mtime)
        old = _sizes.get(p)
        if old is None or old[0] != n:
            _sizes[p] = (n, now)
            growing.append(os.path.basename(p))
        elif now - old[1] >= stable_s:
            if truncated(p):
                skipped.append(os.path.basename(p))
            else:
                out.append(p)
        else:
            growing.append(os.path.basename(p))
    _folder[project.root] = dict(files=len(paths), growing=growing[:20], skipped=skipped[:20], newest=newest or None)
    return out


_keys: dict = {}                                # (path, size, mtime_ns) -> content_key (a file read once per state)
_keyed: dict = {}                               # project root -> stems of imported movies looked at (_duplicates)
CONTENT_FILE = "content_keys.json"              # in the Import job's folder: {content key: movie stem}
KEYS_PER_TICK = 50                              # movies imported before (no key yet) given one a tick at most (2 MiB
                                                # each: ~1 s a tick from a hard disk)


def content_key(path: str, chunk: int = 1 << 20) -> str | None:
    """A movie's content without its name: SHA-256 of its size and its first and last MiB (the catalog's fingerprint
    holds the name, so a copy under another name has another). None: not readable."""
    import hashlib
    try:
        st = os.stat(path)
        k = (path, st.st_size, st.st_mtime_ns)
        if k not in _keys:
            h = hashlib.sha256(str(st.st_size).encode())
            with open(path, "rb") as f:
                h.update(f.read(chunk))
                if st.st_size > chunk:
                    f.seek(max(chunk, st.st_size - chunk))
                    h.update(f.read(chunk))
            if len(_keys) > 100_000:
                _keys.clear()
            _keys[k] = h.hexdigest()
        return _keys[k]
    except OSError:
        return None


def _duplicates(project: Project, imp: Job, new: list[str]) -> tuple[list[str], dict]:
    """(the new movies to take in, {left-out path: the stem of the movie it is a copy of}): a movie with the content of
    one taken in already (content_key) under another name - a folder copied twice into the watched one, a transfer
    sent again with a suffix. Taken in, its micrograph's particles were the same images as the first one's, one copy
    in each half set of a refinement (duplicates are removed per micrograph only). The keys are kept in the
    Import job's folder (CONTENT_FILE); movies imported before get theirs KEYS_PER_TICK a tick."""
    from .project import movie_stem
    fn = os.path.join(imp.path, CONTENT_FILE)
    try:
        with open(fn, encoding="utf-8") as f:
            known = dict(json.load(f))
    except (OSError, ValueError, TypeError):
        known = {}
    changed = False
    tried = _keyed.setdefault(project.root, set())   # (looked at: a copy or an unreadable file has no key of its own)
    rows = project.movies(imp)
    stems = set(rows["stem"])
    for k in [k for k, st in known.items() if st not in stems]:     # (a key kept for a movie never taken in - before
        del known[k]                                 # the fix a movie seen while the stage waited: "a copy of itself")
        changed = True
    have = set(known.values()) | tried
    todo = [(p, st) for p, st in zip(rows["path"], rows["stem"]) if st not in have][-KEYS_PER_TICK:]
    for p, st in todo:
        k = content_key(p)
        tried.add(st)
        if k is not None and k not in known:
            known[k], changed = st, True
    keep, dup, batch = [], {}, {}
    for p in new:
        k = content_key(p)
        if k is not None and (k in known or k in batch):
            dup[p] = known.get(k) or batch[k]
            continue
        keep.append(p)
        if k is not None:
            batch[k] = movie_stem(p)                 # (a copy within this batch; kept in the file only once the movie
                                                     # is in the catalog: remember_keys)
    if changed:
        _write_keys(fn, known)
    return keep, dup


def _write_keys(fn: str, known: dict):
    try:
        tmp = fn + f".tmp{os.getpid()}_{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(known, f)
        pathmap.replace(tmp, fn)
    except OSError:
        pass


def remember_keys(project: Project, imp: Job, paths: list[str]):
    """The content keys of movies just taken in, kept in the Import job's key file (CONTENT_FILE) at once, so a copy
    arriving at the next tick is left out (_duplicates). Only movies the catalog holds: a key kept for a movie that was
    not taken in made it a copy of itself."""
    from .project import movie_stem
    fn = os.path.join(imp.path, CONTENT_FILE)
    try:
        with open(fn, encoding="utf-8") as f:
            known = dict(json.load(f))
    except (OSError, ValueError, TypeError):
        known = {}
    rows = project.movies(imp)
    by_path = dict(zip(rows["path"], rows["stem"]))
    changed = False
    for p in paths:
        st = by_path.get(p) or by_path.get(os.path.abspath(p))
        k = content_key(p) if st is not None else None
        if k is not None and k not in known:
            known[k], changed = st, True
    if changed:
        _write_keys(fn, known)


def _settings(spec, template: Job | None, overrides: dict | None):
    """The settings of a new job: the template job's, with the stage's settings option on top."""
    from dataclasses import asdict
    from .jobspec import coerce, settings_of, when_reset
    base = asdict(settings_of(template, spec.settings)) if template is not None else {}
    want = coerce(spec.settings, dict(overrides or {}))
    if template is None:
        return want
    return when_reset(spec.type, spec.settings, dict(base, **want), keep=want)   # (what does nothing in the new mode)


def _spec(type_: str):
    """A job type's spec, particle or movie job (Extract is a movie job: moviejobs.movie_registry)."""
    from .jobs import registry
    from .moviejobs import movie_registry
    return registry().get(type_) or movie_registry()[type_]


def _login_lane(project):
    """The first automatic GPU job may use a compatible long lane on a GPU-less login node."""
    from . import cluster, lanes, scheduler
    name = lanes.default_lane(project)
    if not name or scheduler.queue_gpus():
        return None
    try:
        lane = lanes.job_lane(project, name)
        if lanes.resolved(project, lane)["gpus"] > 0 and cluster.long_lane(project, lane) and not cluster.lane_code_problem(project, lane):
            return lane
    except lanes.LaneError:
        pass  # not usable by this account
    return None


def _make(project: Project, type_: str, template: Job | None, overrides: dict | None, lane=None, params=None,
          **inputs) -> Job:
    """A new job of this type, queued: the template job's settings (if any) with the stage's settings on top; its
    inputs exactly these (an input left out is not taken from the template); where the template job ran (its lane),
    else on the stage's lane option. params: session numbers kept with the job, there before it can start."""
    from .scheduler import queue_job
    spec = _spec(type_)
    if lane == "" and template is None and _cluster_forms():   # automatic: a GPU-less host may use a GPU long lane
        lane = _login_lane(project)
    lane = (template.params.get("lane") if template is not None else None) or lane or None
    if template is not None and template.params.get("gpu_busy_ok"):   # the user's "GPU in use by another program" on
        params = dict(params or {}, gpu_busy_ok=True)                  # the job it follows (a rerun keeps it too)
    return queue_job(project, type_, {k: v for k, v in inputs.items() if v is not None},
                     _settings(spec, template, overrides), lane=lane, params=params)


def _can_make(project: Project, type_: str, template: Job | None, overrides: dict | None, lane=None):
    """Raises what _make would raise over its settings or lane - asked before a job is made for its input: a lane
    removed made a new selection (or a full re-extraction) at every tick, and then no 2D round or refinement."""
    from .cluster import check_queueable
    want = _settings(_spec(type_), template, overrides)
    check_queueable(project, type_, (template.params.get("lane") if template is not None else None) or lane or None, want)


def _like(project: Project, template: Job, **inputs) -> Job:
    """A new job of the template's type, settings, lane and (those not given) inputs, queued."""
    spec = _spec(template.type)
    ins = {i.name: inputs.get(i.name, template.params.get(i.name)) for i in spec.inputs}
    return _make(project, template.type, template, None, **ins)


def _busy(j: Job | None) -> bool:
    return j is not None and j.status in ("queued", "running", "waiting")


def _user_stopped(project: Project, j: Job, s: dict) -> bool:
    """The stage's job was stopped by the user on its own page since it became the stage's job and since the stage was
    last started: not by the session (a job it replaced: live_replaced; the stage stopped), not with its chain's other
    job. The time is the stop's own (run_finished): the catalog row's `updated` moves with every parameter written, so
    a job stopped before it was chosen for the stage would read as stopped just now ("stopped on its page - the stage
    is paused" a second after the user chose it)."""
    if j.status != "cancelled" or s.get("state") != "running" or j.params.get("live_replaced") or \
            j.params.get("live_yield") or j.params.get("live_regate"):
        return False
    err = str(project.summary_of(j).get("error", ""))
    if j.params.get("run_device") == "cluster" and j.params.get("cluster_state") == "cancelled" and \
            j.params.get("cluster_error"):    # stopped here on a cluster lane: the stop's reason as this machine kept
        err = str(j.params["cluster_error"])  # it (cluster.stop). summary.json is shared with the node, whose runner,
        # ended by the cancel, wrote its own error there ("the node runner was sent SIGTERM") - after the stop's on a
        # busy node, and the job read as not stopped by the user: submitted again at once instead of the stage paused
        # (tests/test_live_cluster.py test_a_node_lost_costs_one_submission, on a loaded machine)
    if "stopped with" in err or not (err.startswith("stopped by the user") or err == "cancelled"):
        return False
    return _ended_at(project, j) > _since(s)


def _ended_at(project: Project, j: Job) -> float:
    """When a job ended (failed, stopped): run_finished, else its catalog row's time (it never ran)."""
    when = j.params.get("run_finished")
    if when is None:
        rows = project.jobs()
        row = rows[rows["id"] == j.id]
        when = float(row["updated"].iloc[0]) if len(row) else 0.0
    return float(when)


def _since(s: dict) -> float:
    """The last time the user started the stage (▶) or chose its job: what ended before was seen by them."""
    return max(float(s.get("resumed") or 0), float(s.get("assigned") or 0))


def _transient(err) -> bool:
    e = str(err or "").lower()
    return any(w in e for w in TRANSIENT)


def _disk_full(err) -> bool:
    e = str(err or "").lower()
    return any(w in e for w in DISK_FULL)


def _disk_of(project: Project, err: str) -> tuple[str, float | None]:
    """The disk a full-disk error names (the path in "[Errno 28] ...: '<path>'", else the project's) and its free GB."""
    m = re.search(r"""(?:space left on device|quota exceeded)[^'"]*['"]([^'"]+)['"]""", err, re.I)
    p = m.group(1) if m else project.root
    while p and not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    try:
        return p, shutil.disk_usage(p or project.root).free / 1e9
    except OSError:
        return p, None


def _disk_wait(t, k: str, j: Job, err: str) -> bool:
    """A job that failed on a full disk: True (not started again now) while its disk has less than DISK_RESUME_GB free,
    the card saying so; once it has, the stage goes on by itself and the failure is not counted."""
    where, free = _disk_of(t.p, err)
    s = t.st[k]
    head = f"{j.name} stopped: the disk is full"
    was = str(s.get("gave_up") or "").startswith(head)
    if free is not None and free < DISK_RESUME_GB:
        msg = (f"{head} ({free:.1f} GB free at {where}) - free space there (Project > Disk space); the stage goes on "
               f"by itself once {DISK_RESUME_GB:g} GB are free")
        if s.get("gave_up") != msg:
            t.set(k, gave_up=msg)
            if not was:
                t.note(f"{NAMES[k]}: {j.name} stopped - the disk is full ({free:.1f} GB free)")
        return True
    now, (t0, n) = time.time(), tuple(s.get("disk_resumed") or (0.0, 0))
    # Rechecking the same failure while another resource is unavailable costs no retry.
    failure = [j.id, j.params.get("run_started"), j.params.get("run_finished")]
    if s.get("disk_failure") != failure:
        n = n + 1 if now - float(t0) < DISK_REFAIL_S else 1      # (failed on the disk again soon after it went on)
    if n > MAX_RETRIES:
        t.give_up(k, j)
        msg = (f"{head} again {n - 1} times after it went on with {DISK_RESUME_GB:g} GB free - it needs more: free "
               f"more space at {where}, then ▶")
        if s.get("gave_up") != msg:
            t.set(k, gave_up=msg)
            t.note(f"{NAMES[k]}: {j.name} - the disk filled up again {n - 1} times: not started again")
        return True
    if s.get("disk_failure") != failure:
        t.set(k, disk_resumed=[now, n], disk_failure=failure)
    if was:
        t.set(k, gave_up=None)
        t.note(f"{NAMES[k]}: disk space again ({'?' if free is None else f'{free:.0f}'} GB free) - {j.name} goes on")
    return False


OOM_WAIT_S = 60.0                               # the movie chain killed for memory, memory still short: started again
                                                # after this long x 2^(kill - 1), at most 4 min (1, 2, 4 min)
OOM_RESET_S = 900.0                             # kills this long apart count afresh (the wait starts at 1 min again)
LIVE_NEED_GB = {"Class2D": 2.5, "InitialModel": 2.5, "Reconstruct": 3.0, "Refine3D": 3.5}
LIVE_MARGIN_GB = 1.0                            # free beyond that: page cache being written, the kernel's own, the
# estimates' error (replay 13: 2D started with 3.0 GB free beside the chain's 6.1 GB reservation; the
# chain's remakes after its gain re-estimate took it to 6.5 GB and the kernel killed both with 9.9 GB anon + shmem
# and 0.6 GB of page cache in the 10.7 GB limit)
# host memory a new 2D / ab initio / refinement process of the session needs at least before Live starts it (its runtime,
# GPU context and working arrays: 2.0 - 2.5 GB seen, and the smallest store; a store sizes itself to what is free
# beyond that - hostmem). Replay 10
# (a 10 GB limit): processes of 2D 2.2 GB, ab initio 2.0 GB, refinements 3.8 / 7.0 GB beside the movie
# chain's 6.3 GB and the dashboard's 1.1 GB - every start beside them was a kill, the chain's 17 times


def _chain_down(t) -> str | None:
    """A movie stage's job killed for memory and not running again yet: new heavy downstream work (an ab initio job,
    a refinement or its next round, a new 2D job) waits for it - the chain goes first, and downstream jobs size their
    memory around its reservation once it runs (pipeline._chain_reserved). Jobs already running are left alone."""
    for k in MOVIE_STAGES:
        s = t.st[k]
        oom, j = s.get("oom") or {}, t.job(k)
        if j is None or oom.get("job") != j.id or j.status not in ("failed", "queued"):
            continue
        gave = str(s.get("gave_up") or "")
        if s.get("state") != "running" or (gave and not gave.startswith(f"{j.name} was killed for lack of memory")):
            continue                             # (paused / stopped, or given up - "not started again": it does not
        return f"{j.name} ({NAMES[k]}) was killed for lack of memory and runs again first"   # come back by itself,
    return None                                  # nothing waits for it, its memory is not held)


SETTLE_S = 120.0                                # a job of the session queued or started less than this long ago counts
                                                # what it will need against the free memory (_starting_gb): its
                                                # process starts, loads and reserves in the ledger meanwhile
CHAIN_NEED_GB = 6.0                             # the movie chain's need when pipeline.chain_peak_bytes cannot tell


def _need_gb(t, k: str, j: Job) -> float:
    """Host memory a stage's job is expected to need (GB): the movie chain its largest sampled peak (an out-of-memory
    kill's, x 1 - its retry runs smaller - or a finished run's x 1.1), else pipeline.chain_peak_bytes' estimate;
    others LIVE_NEED_GB."""
    if k in MOVIE_STAGES:
        oom = t.st[k].get("oom") or {}
        seen = [float(oom.get("peak") or 0) if oom.get("job") == j.id else 0.0,
                1.1 * float(j.params.get("mem_peak_gb") or 0)]
        if max(seen) > 0:
            return max(seen)
        try:
            from .pipeline import chain_peak_bytes
            return chain_peak_bytes(t.p, [j]) / 1e9
        except Exception:                        # noqa: BLE001 - an estimate
            return CHAIN_NEED_GB
    return LIVE_NEED_GB.get(j.type, 0.0)


def _starting_gb(t, own: str = "") -> float:
    """GB the session's jobs queued or started in the last SETTLE_S will still take (their need less what they hold),
    plus what this tick has let start (t.promised), but for `own`'s: replay 11 - 2D and ab initio
    started again in one tick on the same "4.9 GB free", the ab initio again 10 s after the chain, before either had
    loaded: killed together."""
    from . import hostmem
    total, seen = 0.0, set()
    try:                                         # processes with a reservation in the host ledger: hostmem.available
        d = hostmem.folder()                     # counts it already (else the chain's 6 GB twice)
        reserved = {int(r["pid"]) for r in hostmem._records(d)} if d else set()
    except Exception:                            # noqa: BLE001
        reserved = set()
    for k in MOVIE_STAGES + ("class2d", "abinitio", "reconstruct", "refine"):
        j = t.job(k)
        if j is None or j.status not in ("queued", "running"):
            continue
        key = "chain" if k in MOVIE_STAGES else j.type
        if key == own or key in t.promised:
            continue
        pid = j.params.get("run_pid") if j.status == "running" else None
        if j.status == "running" and time.time() - float(j.params.get("run_started") or 0) > SETTLE_S:
            continue
        if key in seen or (pid and int(pid) in reserved):   # (the chain's stages: one process, counted once)
            continue
        seen.add(key)
        held = hostmem._resident(int(pid)) / 1e9 if pid else 0.0
        total += max(0.0, _need_gb(t, k, j) - held)
    return total + sum(v for k, v in t.promised.items() if k != own)


def _free_gb(t=None, own: str = "") -> float:
    """Host memory free to plan with (hostmem.available: the memory limit's when tighter, less what running jobs have
    reserved and not taken yet; less what jobs just started will still take: _starting_gb), GB; inf when it cannot
    be told."""
    from . import hostmem
    try:
        free = hostmem.available() / 1e9
    except Exception:                            # noqa: BLE001
        return float("inf")
    if t is not None:
        try:
            free -= _starting_gb(t, own)
        except Exception:                        # noqa: BLE001 - an estimate: never stops the session
            pass
    return free


def _mem_down(t, typ: str) -> str | None:
    """Why a new process of the session's 2D / ab initio / refinement (typ) is not started now, else None: the movie
    chain was killed for memory and runs again first (_chain_down), or less host memory is free than the process
    needs at least (LIVE_NEED_GB, beyond LIVE_MARGIN_GB) - it starts once a job has ended or the movie chain is done
    (a 10 GB limit: none of them beside the chain). A round of a running one needs no new process: its store sizes itself."""
    down = _chain_down(t)
    if down:
        return down
    need = LIVE_NEED_GB.get(typ)
    free = _free_gb(t, typ)
    if not need or free >= need + LIVE_MARGIN_GB:
        if need:
            t.promised[typ] = need               # (what else starts in this tick plans without it)
        return None
    return (f"{max(0.0, free):.1f} GB of host memory free, a new {TYPE_WORDS.get(typ, typ)} process needs ~{need:g} GB "
            f"and {LIVE_MARGIN_GB:g} GB to spare - it starts once another job has ended or made room")


TYPE_WORDS = {"Class2D": "2D", "InitialModel": "ab initio", "Refine3D": "refinement"}

_chain_held: dict = {}                          # project root -> host-ledger token: the down chain's memory (_hold_chain)


def _hold_chain(t) -> None:
    """While the movie chain, killed for memory, waits to start again, the dashboard holds its expected peak in the
    host ledger for it (hostmem.reserve): a continuous 2D or refinement beginning a round meanwhile sizes its store
    around it, not into the memory the chain needs back (its own reservation went with its process)."""
    from . import hostmem
    root = t.p.root
    tok = _chain_held.get(root)
    peak = None
    if _chain_down(t):
        peak = max([float((t.st[k].get("oom") or {}).get("peak") or 0) for k in MOVIE_STAGES] + [0.0])
    if peak and tok is None:
        mine = hostmem._resident(os.getpid())    # (the ledger counts a holder's resident memory as taken)
        _chain_held[root] = hostmem.reserve(peak * 1e9 + mine, "the movie chain, killed for memory (held for it)")
    elif not peak and tok is not None:
        hostmem.release(_chain_held.pop(root))


def _oom_wait(t, k: str, j: Job) -> bool:
    """A job the kernel killed for memory: True while its retry should wait - the same run 10 s later was killed
    again (replay 6: three retries 10 s apart, then given up), and two killed jobs started again in the
    same tick were killed together again (replay 10: the movie chain 17 times). The movie chain (it must keep up
    with the movies, and the kernel takes it last: oomguard.MOVIE_OOM_SCORE_ADJ) goes once its last peak is free
    (hostmem.available), meanwhile 2D or a refinement waiting between rounds makes room (_yield_to); with memory still
    short, after OOM_WAIT_S x 2^(kill - 1), at most 4 min. Any other job waits for the chain to run again first and
    then for LIVE_NEED_GB of its type free (its store sizes itself to the rest) - no timer: started short, the
    kernel takes it again. Each retry runs smaller where the type can (param oom_shrink = n: oomguard.SHRINK)."""
    from .oomguard import SHRINK
    s = t.st[k]
    at = _ended_at(t.p, j)
    oom = dict(s.get("oom") or {})
    if oom.get("job") != j.id or float(oom.get("at") or 0) != at:     # a kill not seen yet
        same = oom.get("job") == j.id
        n = int(oom.get("n") or 0) + 1 if same and at - float(oom.get("at") or 0) < OOM_RESET_S else 1
        peaks = [float(x) for x in (oom.get("peak") if same else None, j.params.get("oom_peak_gb")) if x]
        oom = dict(job=j.id, at=at, n=n, peak=max(peaks) if peaks else None)   # (the largest seen: a later, shorter
        t.set(k, oom=oom)                                                       # run never relaxes the wait)
    n, peak = int(oom["n"]), oom.get("peak")
    own = "chain" if k in MOVIE_STAGES else j.type
    free = _free_gb(t, own)
    head = f"{j.name} was killed for lack of memory" + (f" ({n} times)" if n > 1 else "")
    if k in MOVIE_STAGES:
        need = float(peak or 0)                  # (the retry runs smaller than the run that reached it)
        wait = OOM_WAIT_S * 2 ** (min(n, 3) - 1)
        left = wait - (time.time() - at)
        why = (f"{free:.1f} GB free, its peak was {need:.1f} GB" if free >= need else
               f"waited {wait / 60:.0f} min" if left <= 0 else None)
        if why is None:
            t.mem_for = j                        # (2D / the refinement between rounds make room: _yield_to)
            room = ", 2D or a refinement can make room between rounds"
            msg = (f"{head}: it starts again once {need:.1f} GB are free ({max(0.0, free):.1f} GB now{room}), "
                   f"or in {max(0.0, left) / 60:.1f} min")
    else:
        need = LIVE_NEED_GB.get(j.type, 0.0)
        spare = LIVE_MARGIN_GB if need else 0.0
        down = _chain_down(t)
        why = None if down or free < need + spare else (f"{free:.1f} GB free" if need else "")
        if why is None:
            msg = f"{head}: it starts again " + (f"after the movie chain - {down}" if down else
                                                 f"once {need + spare:g} GB are free ({max(0.0, free):.1f} GB now)")
    if why is None:
        if s.get("gave_up") != msg:
            t.set(k, gave_up=msg)
        return True
    if need:
        t.promised[own] = need                   # (what else starts in this tick plans without it)
    shrink = SHRINK.get(j.type, "")
    if int(j.params.get("oom_shrink") or 0) != n:
        t.p.update_params(j, oom_shrink=n)
    if str(s.get("gave_up") or "").startswith(head.split(" (")[0]):
        t.set(k, gave_up=None)
    t.note(f"{NAMES[k]}: {j.name} started again after an out-of-memory kill" + (f" ({n} kills)" if n > 1 else "")
           + (f" ({why})" if why else "")
           + (f" - with {shrink}" if shrink else " - as before: this job type has no smaller run"))
    return False


def _failure_id(j):
    params = json.loads(j.params) if isinstance(j.params, str) else j.params
    return [int(j.id), params.get("run_started"), params.get("run_finished")]


def pending_failures(project, rows):
    """Live owns the retry decision, including the gap before its next tick."""
    failed = rows[rows["status"] == "failed"]
    if failed.empty:
        return set()
    d = load(project)
    present = set(rows.loc[rows["status"] != "deleted", "id"])
    owners = {}
    for k in MOVIE_STAGES:
        s = d["stages"][k]
        if s["job"] not in present:
            break  # _t_chain_ cannot retry stages beyond a gap. Their retained output is usable now.
        if s["state"] != "stopped":
            owners[s["job"]] = s
    return {int(r.id) for r in failed.itertuples() if r.id in owners
            and owners[r.id].get("terminal_failure") != _failure_id(r)}


def _retry(t, k: str, j: Job) -> int | None:
    """A stage's job that ended failed (or stopped): the stage's failure count with this one, or None when it is not to
    be started again - its failure is not transient (it would fail the same way: the card says what failed and what
    to do), or it failed MAX_RETRIES + 1 times in a row. A job reaped without having run is no failure. A full disk
    (DISK_FULL) is no failure either: the job waits for space (_disk_wait) and goes on by itself."""
    s = t.st[k]
    if j.status != "failed" or _never_ran(t.p, j) or _ended_at(t.p, j) <= _since(s):
        return int(s.get("fails") or 0)          # (failed before ▶ / before it was chosen: the user's retry)
    err = t.p.summary_of(j).get("error") or "failed"
    if _disk_full(err):
        return None if _disk_wait(t, k, j, str(err)) else int(s.get("fails") or 0)
    from .oomguard import killed_for_memory
    # Each reconstruction retry creates a new job, so per-job kill counts cannot
    # bound it. Count it here and let _mem_down check memory before the new start.
    if k != "reconstruct" and killed_for_memory(err) and int(s.get("fails") or 0) < MAX_RETRIES:
        if _oom_wait(t, k, j):
            return None
        return int(s.get("fails") or 0)          # (its kills are counted and spaced by _oom_wait and bounded by
        # _idle_brake, not as failures in a row: those are reset only once a job has run LOCAL_RAN_S (_ran), and a job
        # killed for memory soon after each start would be given up where the wait for memory is the answer)
    fails = int(s.get("fails") or 0) + 1
    if not _transient(err):
        msg = (f"{j.name} failed: {err} - not started again (it would fail the same way): change what it says, or "
               "choose another job for the stage, then ▶")
    elif fails > MAX_RETRIES:
        msg = f"{j.name} failed {fails} times in a row, not started again: {err} (fix it, then ▶ to retry)"
    else:
        return fails
    t.give_up(k, j)
    if s.get("gave_up") != msg:
        t.set(k, gave_up=msg)
        t.note(f"{NAMES[k]}: {j.name} failed - not started again" + ("" if _transient(err) else f" ({err})"))
    return None


class _Halted(Exception):
    """A stage stopped or paused by the user while the tick was making or queueing its job (_Tick.confirm): what the
    tick queued is cancelled, the rest of the stage's step is left out. Not an error of the stage."""


class _Tick:
    """One tick's view of live.json: the stages' state as read, what changed (merged at the end) and the events."""

    def __init__(self, project: Project, log, also=(), per=1):
        self.p, self.log = project, log
        self.also, self.per = also, per          # other served projects and dashboard slot limit
        self.d = load(project)
        self.st = self.d["stages"]
        self.put: dict = {k: {} for k in ALL_STAGES}       # stage -> fields to write
        self.did: list[str] = []                       # what it did (events: those from self.sent on not written yet)
        self.sent = 0
        self.jobs = project.jobs()
        self.terminal: set[int] = set()              # retry refused this tick, excluding temporary resource waits
        self.made_room: set = set()                    # queued jobs a waiting continuous job was stopped for (_yield_to)
        self.mem_for: Job | None = None                # the movie chain or next reconstruction waiting for host memory
        self.promised: dict = {}                       # "chain" / job type -> GB of a job let start this tick
        self.t0 = time.time()                          # (confirm: a job started since)
        self.resumed0 = {k: float(v.get("resumed") or 0) for k, v in self.st.items()}   # (flush: a ▶ since)
        self.job0 = {k: v.get("job") for k, v in self.st.items()}        # (flush / confirm: a job chosen since)

    def make_live(self, k, j: Job):
        """_make_live with the stage's state read again under the live.json lock and the job's parameters written
        there (set_stage writes live_paused under the same lock): a Pause pressed after this tick read the file was
        undone - live_paused False written from the tick's copy - and the job took new movies under a paused card.
        Nothing when the stage has another job by now."""
        with _locked(self.p):
            cur = load(self.p)["stages"].get(k) or {}
            if cur.get("job") not in (None, j.id):
                return
            st = cur.get("state") or self.st[k]["state"]
            if st != self.st[k]["state"]:
                self.st[k]["state"] = st
            _make_live(self.p, k, self.p.job(j.id), st)

    def job(self, k) -> Job | None:
        try:
            return _stage_job(self.p, self.st[k])
        except (KeyError, ValueError, LookupError):
            return None

    def give_up(self, k, j):
        self.terminal.add(j.id)
        if k in MOVIE_STAGES:
            self.set(k, terminal_failure=_failure_id(j))

    def act(self, k) -> bool:
        """Whether the stage may start / make a job now. Its state is read again from live.json: a Stop or Pause
        pressed while this tick runs (after it read the file) must stop what the tick does, not only its final merge -
        a failed job resumed on the stale copy was adopted by the next tick and the stage ran again."""
        s = self.st[k]
        if s["state"] != "running" or not (s["auto"] or bool(s.get("once"))):
            return False
        d = load(self.p)
        if k not in STREAM_STAGES and _stages(d) != _stages(self.d):
            return False
        cur = d["stages"][k]
        if cur.get("state") != "running":
            s["state"] = cur.get("state")
            return False
        return True

    @contextmanager
    def acting(self, k):
        """act(k) and what the tick then does for the stage (resume / queue its job) as one step under the live.json
        lock, so a Stop (set_stage) comes before it - act says no - or after it - the job it queued is there for the
        Stop to cancel. Between the two, a Stop of the whole session (one request per stage, the first waking
        the tick) found an Extract finished (nothing to stop), the tick queued it, the queue started it and the next
        tick adopted it as started after the Stop (_adopt): the stage ran again. Nothing in the step may flush."""
        with _locked(self.p):
            yield self.act(k)

    def set(self, k, **kw):
        kw = {f: v for f, v in kw.items() if self.st[k].get(f) != v}
        self.st[k].update(kw)
        self.put[k].update(kw)

    def use(self, k, j: Job):                    # the stage's job from now on: written at once (no duplicate after a
        old = self.job(k)                        # crash between making the job and the end of the tick)
        if old is not None and old.status == "finished":
            self.set(k, prev=old.id)             # (its numbers stay on the page until the new one has finished)
        self.set(k, job=j.id)
        if old is None or old.id != j.id:        # (a new job: the old one's failures in a row are not its own - the
            self.set(k, fails=None, gave_up=None)  # refinement made after one was given up inherited "4 in a row")
        if self.st[k].get("once"):
            self.set(k, once=False)
        self.flush()
        self.confirm(k, j)

    def confirm(self, k, j: Job):
        """After the tick made or queued the stage's job j (its number is in live.json by now): the stage's state read
        again. A Stop or Pause pressed between act() and the queueing found no job to cancel (the old one finished, the
        new one not made yet), the tick queued the job after it, the queue started it and the next tick adopted it as
        started after the stop - the stage ran again. The user's press wins: the job is cancelled (stopped, when the
        queue has started it in these moments) and _Halted ends the stage's step. A press after this read finds the
        job's number in live.json and cancels it itself (_set_stage)."""
        if self.st[k].get("state") != "running":
            return
        now = load(self.p)["stages"].get(k) or {}
        cur = now.get("state")
        other = now.get("job") != j.id                 # (the user gave the stage another job meanwhile, or cleared it -
        if cur in ("running", None) and not other:     # flush kept that; j's number is in live.json by now otherwise)
            return
        if other:
            self.st[k]["job"] = now.get("job")
            self.put[k].pop("job", None)
            if cur in ("running", None):
                cur = f"given {self.p.job(now['job']).name}" if now.get("job") is not None else "cleared"
        else:
            self.st[k]["state"] = cur
        try:
            j = self.p.job(j.id)
            from .scheduler import cancel, stop
            if j.status in ("queued", "waiting"):
                cancel(self.p, j)
            elif j.status == "running" and float(j.params.get("run_started") or 0) >= getattr(self, "t0", 0.0):
                stop(self.p, j)
        except (ValueError, PermissionError, KeyError):
            pass
        self.put[k].pop("state", None)
        self.note(f"{self.names.get(k, k)}: {cur} while {j.name} was being queued - it is not started")
        self.set(k, why=None, pending=None)
        raise _Halted(k)

    @property
    def names(self) -> dict:
        return NAMES

    def note(self, text):
        self.did.append(text)

    def adopt(self, k):
        """A stopped stage whose job runs again (started on its page after the stop, or before the session was
        started): running - written only if the stage was not stopped again meanwhile (flush)."""
        self.st[k]["state"] = "running"
        self.put[k].update(state="running", adopt=float(self.st[k].get("stopped_at") or 0))

    def why(self, k, text: str | None, eta_s: float | None = None, pending: str | None = None, stall: bool = False):
        """What a stage waits for (shown on its card), when it should run next, what it would do (auto off). stall:
        the wait cannot end by itself (its input will not grow, its condition is unmet: the user must act) - the card
        and status() say so (field stall), until a tick finds the stage waiting for something else."""
        self.set(k, why=text, eta_at=None if eta_s is None else time.time() + eta_s, pending=pending,
                 stall=text if stall else None)

    def flush(self, always: bool = False):
        if not always and self.sent == len(self.did) and not any(self.put.values()):
            return
        with _locked(self.p):                    # into live.json as it is now
            d = load(self.p)
            for k, fields in self.put.items():
                if fields and k not in STREAM_STAGES and _stages(d) != _stages(self.d):
                    continue                    # switched routes during this tick: keep the new route's state
                for f, v in fields.items():
                    if f == "adopt":
                        continue
                    if f == "job" and d["stages"][k].get("job") != self.job0.get(k):
                        continue                 # the user gave the stage a job since this tick read the file: that
                    if f == "job":               # stands (confirm gives up the tick's own)
                        self.job0[k] = v
                    if f in ("state", "auto_paused") and fields.get("state") == "paused" and \
                            float(d["stages"][k].get("resumed") or 0) > self.resumed0.get(k, 0.0):
                        continue                 # ▶ pressed since this tick read the file: the tick's own pause
                        # (its job was stopped on its page) was decided before it and does not undo it
                    if f == "state" and d["stages"][k]["state"] != "running" and not (
                            "adopt" in fields and d["stages"][k]["state"] == "stopped"
                            and float(d["stages"][k].get("stopped_at") or 0) == fields["adopt"]):
                        continue                 # paused / stopped meanwhile (set_stage): that stands - a tick's
                    if f == "state" or v is not None or f in ("why", "eta_at", "pending", "error"):  # "paused" never
                        d["stages"][k][f] = v                                                       # undoes a stop
                    elif f in d["stages"][k]:
                        d["stages"][k].pop(f, None)
            for text in self.did[self.sent:]:
                event(d, text)
            d["ticked"] = time.time()
            save(self.p, d)
        self.put = {k: {} for k in ALL_STAGES}
        self.sent = len(self.did)


def tick(project: Project, log=print, *, also=(), per=1) -> list[str]:
    """One look at every running stage; returns what it did (also kept as events). An error in one stage is shown on
    that stage and the others still run. Changes are merged into live.json as it is at the time (set_stage may have
    changed it meanwhile); a tick already running for this project (another thread or process): nothing done."""
    from . import livesta
    if livesta.kind(project) == livesta.KIND:   # (a session of subtomogram averaging: livesta.py)
        return livesta.tick(project, log)
    with _ticking(project) as mine:
        if not mine:
            return []
        with project.batch():                    # (one catalog connection for the tick: see status)
            return _tick(project, log, also, per)


def _yield_requests(rows):
    return [int(r.id) for r in rows.itertuples() if '"live_yield"' in r.params and json.loads(r.params).get("live_yield")]


def _clear_yields(project, d, ids, *, reset_rounds=False):
    """Under HOLD and the session lock, recover old releases without reviving retired stages."""
    from .scheduler import resume_job
    active = {d["stages"][k]["job"]: d["stages"][k]["state"] for k in _stages(d)
              if d["stages"][k]["state"] in ("running", "paused")}
    for jid in ids:
        j = project.job(jid)
        if not j.params.get("live_yield"):
            continue
        if j.status == "cancelled" and j.id in active and not j.params.get("live_replaced"):
            if active[j.id] == "paused":
                continue  # Keep the suspension until Play.
            if j.type in LIVE_MOVIE:
                try:
                    resume_job(project, j, alone=True)   # verify the last published files before reuse
                except ValueError:
                    pass                                # the chain tick retries after process shutdown
                else:
                    continue
            elif j.type in ("Class2D", "Refine3D"):
                # Normally the stage resumes its own round when work is due.
                if reset_rounds:
                    _queue_live_round(project, j, ("error", "hint", "gpu_wait"))
                continue
        project.set_params(j, live_yield=False)


def _tick(project: Project, log, also=(), per=1) -> list[str]:
    t = _Tick(project, log, also, per)
    if not t.d["gpu_yield"] and (ids := _yield_requests(t.jobs)):
        from .scheduler import HOLD
        with HOLD, _locked(project):
            d = load(project)
            if not d["gpu_yield"]:
                _clear_yields(project, d, ids)
    middle = (("reconstruct", _t_reconstruct),) if t.d.get("route") == "template" else (
        ("select", _t_select), ("class2d", _t_class2d), ("abinitio", _t_abinitio))
    for k, fn in (("import", _t_import), ("micgate", _t_micgate), ("motion", _t_chain), *middle, ("refine", _t_refine)):
        if k == "abinitio":                  # a weak selection or a flagged map: a warning (gate on: a pause of the
            try:                             # 3D branch; livereview.py)
                from .livereview import step as _review_step
                _review_step(t)
            except Exception as e:           # noqa: BLE001 - the review step never stops the session
                t.note(f"Review: {type(e).__name__}: {e}")
            t.flush()
        try:
            fn(t)
            if t.st[k].get("error"):
                t.set(k, error=None)
            j = t.job(k) if k in ("class2d", "abinitio", "refine") and (t.st[k].get("gave_up") or
                                                                        t.st[k].get("fails")) else None
            if j is not None and j.status == "running":   # (started again - a retry, ▶, new code: the old failure is
                if t.st[k].get("gave_up"):                # no stall any more; the 2D card kept it while it ran)
                    t.set(k, gave_up=None)
                lv = t.p.summary_of(j).get("live") or {}  # a round done since it started: its failures are not "in a
                if t.st[k].get("fails") and float(lv.get("round_t") or 0) > float(j.params.get("run_started") or 1e18):
                    t.set(k, fails=None)                  # row" any more (a refinement killed 3 times by a memory
                                                          # limit across 3 good rounds was one failure from given up)
        except _Halted:                      # stopped / paused by the user while its job was queued: no error
            pass
        except Exception as e:               # noqa: BLE001 - one stage's trouble must not stop the others
            msg = f"{type(e).__name__}: {e}"
            if t.st[k].get("error") != msg:
                t.note(f"{NAMES[k]}: {msg}")
            t.set(k, error=msg)
        t.flush()
    try:
        _hold_chain(t)                       # (the down movie chain's memory held for it: other jobs' stores)
    except Exception:                        # noqa: BLE001 - the ledger never stops the session
        pass
    t.flush(always=True)                     # (ticked: the page shows when the session last looked)
    return t.did


def _t_import(t: _Tick):
    imp = t.job("import")
    if imp is None:
        t.why("import", None)
        return
    if t.st["import"]["state"] != "running":
        return
    new = _new_movies(t.p, imp, t.st["import"]["options"]["stable_s"])
    if new:
        new, dup = _duplicates(t.p, imp, new)
        listed = list(t.st["import"].get("duplicates") or [])     # ["name (= stem of the movie it copies)"]
        seen = {x.split(" (= ")[0] for x in listed}
        fresh = [os.path.basename(p) for p in dup if os.path.basename(p) not in seen]
        if fresh:
            t.set("import", duplicates=(listed + [f"{os.path.basename(p)} (= {dup[p]})" for p in dup
                                                  if os.path.basename(p) in fresh])[-200:])
            t.note(f"Import: {len(fresh)} movie{'s' * (len(fresh) > 1)} left out - the same file as one taken in "
                   f"already, under another name: " + ", ".join(f"{os.path.basename(p)} (= {dup[p]})" for p in dup
                                                               if os.path.basename(p) in fresh)[:300])
    if not new:
        t.why("import", None)
        return
    if not t.act("import"):
        t.why("import", None, pending=f"take in {len(new)} new movie{'s' * (len(new) > 1)}")
        return
    t.p.import_movies(new, job=imp, live=True)
    remember_keys(t.p, imp, new)
    t.note(f"Import: {len(new)} new movie{'s' if len(new) > 1 else ''}")
    t.why("import", None)
    if t.st["import"].get("once"):
        t.set("import", once=False)


def _t_micgate(t: _Tick):
    """The micrograph gate: a gate job for the stage (the pick stage's job's own curate job on these micrographs, else
    one following the motion stage's micrograph panel: panel_gate), given to the pick stage's job (apply_gate); a
    running learned picker that does not take it is started again once (_regate). Stopped: the pick job takes every
    micrograph again."""
    s = t.st["micgate"]
    mc, pk = t.job("motion"), t.job("pick")
    if s["state"] == "stopped":
        msg = apply_gate(t.p, t.d)
        if msg:
            t.note(msg)
        t.why("micgate", "off: the pick stage takes every micrograph" if pk is not None else None)
        return
    if mc is None or mc.type != "MotionCtf":
        t.why("micgate", "waiting for the Motion & CTF stage's job")
        return
    g = t.job("micgate")
    if g is not None and int(g.params.get("micrographs") or 0) not in (0, mc.id):
        g = None                                 # (the motion stage has another job: a gate on its micrographs)
    if g is None:
        own = int(pk.params.get("curate") or 0) if pk is not None and str(pk.params.get("curate") or "0").isdigit()             else 0
        try:
            oj = t.p.job(own) if own else None
        except (KeyError, ValueError, LookupError):
            oj = None
        if oj is not None and oj.type in TYPES["micgate"] and oj.status not in ("failed", "cancelled", "deleted")                 and int(oj.params.get("micrographs") or 0) == mc.id:
            g = oj                               # the pick job's own curate job: the gate it already has
            t.note(f"Micrograph gate: {g.name} (the curate job of {pk.name})")
        else:
            g = panel_gate(t.p, mc)
            t.note(f"Micrograph gate: {g.name} follows the micrograph panel of {mc.name} - its limits and the "
                   "micrographs kept or left out there decide what is picked")
        t.use("micgate", g)
        t.d["stages"]["micgate"]["job"] = g.id
    msg = apply_gate(t.p, t.d)
    if msg:
        t.note(msg)
    pk = t.job("pick")
    if g.status != "finished":
        t.why("micgate", f"{g.name} is {g.status}: "
              + ("go through the micrographs on its page and confirm" if g.status == "waiting" else
                 "it passes micrographs once it has run") + " - until then the pick stage's job takes every micrograph")
        return
    if pk is not None and int(pk.params.get("curate") or 0) == g.id and t.st["pick"]["state"] == "running":
        _regate(t, pk, g)                        # (a paused stage would not resume it)
    if g.type == "Curate":                       # live: its limits change at any time on the Live page / its page,
        from . import curate as cu               # applied to every micrograph; its numbers follow the new ones
        if not g.params.get("live"):
            t.p.set_params(g, live=True)
            t.note(f"Micrograph gate: {g.name} is live - it judges each micrograph as Motion & CTF makes it, and its "
                   "limits and your verdicts can be changed at any time (applied to every micrograph)")
            g = t.p.job(g.id)
        try:
            cu.refresh_live(t.p, g)
        except (KeyError, ValueError, OSError):
            pass
    t.why("micgate", None)


def _regate(t: _Tick, pk: Job, g: Job):
    """A running learned picker (DeepPick, FilamentNet: a process of its own) given the gate while it ran, whose code
    read its curate job only when it started (no summary gate_applied for this gate REGATE_S after it was given): it is
    stopped and resumed (what it picked kept; scheduler.resume_job), once - its new run reads the gate on every pass.
    A Pick job's chain reads its curate job on every pass in any version: nothing to do."""
    if pk.type not in LEARNED or pk.status != "running" or pk.params.get("live_regate") or not _local(pk):
        return
    if int(t.p.summary_of(pk).get("gate_applied", -1)) == g.id:
        return
    given = float(pk.params.get("live_gate_at") or 0)
    if not given or time.time() - given < REGATE_S or float(pk.params.get("run_started") or 0) > given:
        return                                   # (started after it was given: it read the gate when it started)
    from .scheduler import stop
    t.p.set_params(pk, live_regate=True)
    try:
        stop(t.p, pk)
    except (ValueError, PermissionError) as e:
        t.p.set_params(pk, live_regate=False)
        t.note(f"Micrograph gate: {pk.name} could not be started again to take it ({e})")
        return
    t.note(f"Micrograph gate: {pk.name} is started again so that it takes the gate (its process was started before "
           "the gate existed and reads its micrograph set only when it starts); what it picked stays")


def free_tick(project: Project, mc: Job | None, opts: dict, refine_opts: dict) -> dict | None:
    """The motion stage's option free_micrographs: free what micfree allows now (its previews made first). Held while
    the refine stage re-extracts selections from the micrographs (reextract_box_a > 0). None: off, or nothing freed."""
    if mc is None or mc.type != "MotionCtf" or not opts.get("free_micrographs"):
        return None
    if float(refine_opts.get("reextract_box_a") or 0) > 0:
        return dict(held="refine re-extracts the selection from the micrographs (reextract_box_a)")
    from . import micfree
    return micfree.auto_free(project, mc, log=lambda *a: None)


def _t_free(t: _Tick):
    out = free_tick(t.p, t.job("motion"), t.st["motion"].get("options") or {},
                    t.st["refine"].get("options") or {})
    if out and out.get("freed"):
        t.note(f"{NAMES['motion']}: {out['freed']:,} micrographs freed ({out['bytes'] / 1e9:.1f} GB): picked and "
               "extracted")


def _t_chain(t: _Tick):
    """The movie chain. Its jobs are live (pipeline._live): each keeps running and takes the new movies / micrographs
    as they land, so in a running session this only checks them - their pause, and their end once the collection is
    over (live_end: each ends when the job before it has ended and it has done everything). A job that is not running
    and lags the stage before it (and the ones after it) is queued again, live, one chain at once (scheduler.HOLD: the
    queue starts none of it before all of it is queued); a failed job again up to MAX_RETRIES times in a row; a job the
    user stopped on its page pauses its stage."""
    from .scheduler import HOLD
    with HOLD:
        _t_chain_(t)
    _yield_movies(t)  # inspect other queues outside HOLD, recheck the owner in its transaction
    if (t.st["motion"].get("options") or {}).get("free_micrographs"):
        _t_free(t)


def _full_extract(t):
    """The refinement's fixed-size selection may have a GPU job of its own outside the stage list."""
    rf = t.job("refine")
    if rf is not None:
        parts = (rf.params.get("live_round") or {}).get("particles") or rf.params.get("particles")
        full = _stage_job(t.p, {"job": parts})
        if full and full.params.get("live_snapshot"):
            return full
    return None


def _wait_key(t, job):
    """Keep local job numbers. A different project can have the same number."""
    from .gpulock import job_key
    return job.id if job.root == t.p.root else job_key(job.root, job.id)


def _wait_name(t, job):
    return job.name if job.root == t.p.root else "another project"


def _waiters(t, jobs, peers):
    """Only the queue claims slots. Look for its refusals in other served
    catalogs too, rechecking readiness without starting or failing jobs there."""
    from . import scheduler as q
    from .review import hold
    for j in jobs:
        if j is not None:
            yield t.p, j
    for p in peers:
        try:
            rows = p.jobs()
            queued = rows[rows["status"] == "queued"]
            if queued.empty:
                continue
            status = q.input_status(p, rows)
            for jid in queued["id"]:
                j = p.job(int(jid))
                if j.status != "queued" or not p.summary_of(j).get("gpu_wait"):
                    continue
                live = q.live_ready(j, status, p)
                done = live or all(status.get(i) in q.DONE_OK for i in j.inputs)
                if not done and q.beside(p, j, status) is None:
                    continue
                if done and (not live or j.params.get("live_tm_extract")) and hold(p, j):
                    continue
                yield p, j
        except (OSError, ValueError, LookupError):
            continue  # another served project closed or changed during the pass


def _gpu_waiter(t, jobs, held, *, local_only=False):
    """A local job denied its slot, with work to do and no other eligible GPU free."""
    from . import gpulock, scheduler as q
    pool = None
    for project, j in _waiters(t, jobs, () if local_only else t.also):
        if j.status != "queued" or not _local(j) or j.params.get("live_paused") or \
                _wait_key(t, j) in t.made_room or not project.summary_of(j).get("gpu_wait"):
            continue
        if pool is None:
            pool = q.queue_gpus()
        want = q.job_gpus(j)
        cards = set(want if want is not None else q._auto_gpu_pool(j, pool))
        if not cards.issubset(pool) or not cards.intersection(held):
            continue
        if len(cards) > 1:
            # gpu_wait can be stale. Count shared processes once, including other
            # projects when the ledger is available. Never claim a slot here.
            led = gpulock.ledger()
            use = q.catalog_gpu_use(t.p, cards, t.also if led is None else ())
            limit = q.job_limit(j, q.machine_jobs_per_gpu(t.per))
            if led is not None:
                table = gpulock.claim_table(positional_ok=q.queue_positional())
                for r in led.snapshot(table=table, indices=list(cards))["gpus"]:
                    g = r["index"]
                    if g not in cards:
                        continue
                    use[g] = max(use[g], r["used"])
                    if r["excluded"] or (r["foreign"] and not j.params.get("gpu_busy_ok")):
                        cards.remove(g)
                        use.pop(g)
                    elif r["used"] and r["used"] >= r["limit"]:
                        use[g] = limit
            if not cards.intersection(held) or q.place(j, use, limit, free_gb=q.free_gb_nvidia, eligible=cards):
                continue
        if j.type in LIVE_MOVIE and _is_live(j) and not j.params.get("live_end"):
            from .pipeline import pending
            pv = pending(project, j)
            if pv is not None and not pv["todo"]:
                continue
        t.made_room.add(_wait_key(t, j))
        return j
    return None


def _yield_movies(t):
    """No room for all the workers: let one idle process return its slot between passes.
    Never change a GPU claim or kill a writer. A shared movie process yields as a unit."""
    if not t.d["gpu_yield"]:
        return
    from .scheduler import _process_ending
    stages = [j for j in (t.job(k) for k in MOVIE_STAGES) if j is not None and _local(j)]
    for j in stages:
        target = j.params.get("live_yield")
        if not target:
            continue
        # The queue still shows its previous refusal until it has tried the returned slot.
        if j.status == "running" or (j.status == "cancelled" and
                                     (time.time() - _ended_at(t.p, j) < 15 or _process_ending(t.p, j))):
            t.made_room.add(target)
            return
    workers = [j for j in stages if j.status == "running" and j.type in LIVE_MOVIE and _is_live(j)
               and j.params.get("run_live") and j.params.get("run_gpus")
               and j.params.get("run_host") == socket.gethostname() and j.params.get("run_pid")]
    if not workers:
        return
    candidates = stages + [t.job("reconstruct"), t.job("class2d"), t.job("abinitio"), _full_extract(t), t.job("refine")]
    manual = {t.st[k].get("job") for k in MOVIE_STAGES if not t.st[k]["auto"]}
    for pid in dict.fromkeys(j.params["run_pid"] for j in workers):
        group = [j for j in workers if j.params["run_pid"] == pid]
        if not all((t.p.summary_of(j).get("live") or {}).get("state") in ("waiting", "paused", "ending")
                   and j.id not in manual and not j.params.get("live_stop") for j in group):
            continue
        wait = _gpu_waiter(t, candidates, group[0].params["run_gpus"])
        if wait is None:
            continue
        with _locked(t.p), t.p.transaction():
            if not load(t.p)["gpu_yield"]:
                return
            # Stop or a new run can win while we look up GPU occupancy. Check
            # every member before writing any of them under the catalog lock.
            current = [t.p.job(j.id) for j in group]
            identity = ("run_host", "run_pid", "run_started", "run_gpus")
            if any(now.status != "running" or not _is_live(now) or not now.params.get("run_live")
                   or any(now.params.get(k) for k in ("live_stop", "live_replaced", "live_yield"))
                   or any(now.params.get(k) != old.params.get(k) for k in identity)
                   for old, now in zip(group, current)):
                return
            for j in current:
                t.p.set_params(j, live_yield=_wait_key(t, wait), _when=("running",))
        target = _wait_name(t, wait)
        t.note(f"{group[0].name} releases the GPU between passes for {target}")
        return


def _t_chain_(t: _Tick):
    imp = t.job("import")
    over = _collection_over(t)
    if over != bool(t.st["import"].get("over")):     # (one event when it changes, not one per job told)
        t.set("import", over=over or None)
        t.note("Import: no new movie for a while - the collection counts as over: each movie job ends once the job "
               "before it has finished and it has done everything" if over else
               "Import: new movies - the collection goes on")
    n_prev = _count(t.p, "import", imp)["done"] if imp is not None else None
    mc0 = t.job("motion")
    cm = dict(mc0.params.get("changed_movies") or {}) if mc0 is not None else {}
    fresh = sorted(set(cm) - set(t.st["motion"].get("changed_noted") or []))
    if fresh:                                    # (pipeline.changed_since_made: refused a remake of these)
        t.set("motion", changed_noted=sorted(set(t.st["motion"].get("changed_noted") or []) | set(fresh)))
        t.note(f"Motion & CTF: {len(fresh)} movie file{'s' * (len(fresh) > 1)} changed after {'their' if len(fresh) > 1 else 'its'} "
               f"micrograph{'s were' if len(fresh) > 1 else ' was'} made - not made again with the new gain (the file "
               "is not the movie that was processed): " + ", ".join(f"{k} ({cm[k]})" for k in fresh[:5]))
    queued, up = [], None
    for k in MOVIE_STAGES:
        j = t.job(k)
        if j is None:
            t.why(k, f"choose a {' / '.join(TYPES[k])} job")
            break
        _adopt(t, k, j)
        if k == "extract" and up is not None and up.type in TYPES["pick"] and j.type == "Extract" \
                and int(j.params.get("picks") or 0) != up.id:      # the pick stage's job was replaced
            j = _rewire_extract(t, j, up)
            if j is None:
                break
        elif k == "extract" and up is not None and j.type == "Extract" and t.st["extract"].get("reextract"):
            j = _extract_again(t, j, up)                             # (the Live page's "Apply to all and re-extract")
        c = _count(t.p, k, j).get("done", 0)
        if k in ("pick", "extract") and n_prev is not None:     # what the micrograph gate left out is not "left"
            n_prev = max(0, n_prev - _gate_left(t, k, j))
        if _can_live(t.p, j):                     # one job for the session, on its own (whatever its input does)
            r = _chain_live(t, k, j, over, n_prev, c)
            if r is not None:
                queued.append(r)
            n_prev, up = c, t.p.job(j.id)
            continue
        bad = [m for m, n in (j.params.get("unreadable") or {}).items() if int(n) >= 2] if k == "motion" else []
        # behind the stage before it, or that stage queued now for new movies (in one process with it: the chain)
        lag = (n_prev is not None and c + len(bad) < n_prev) or (up is not None and up.status == "queued")
        if lag and not (up is not None and up.status == "queued") and j.status in ("finished", "failed", "cancelled"):
            pv = _pending(t.p, j, c, n_prev)         # behind by its own rules (not by micrographs it leaves out)
            if pv is not None:
                lag = pv["todo"] > 0
        s = t.st[k]
        if j.type == "ManualPick" and j.status in ("waiting", "queued"):   # (not live: it picks every micrograph once,
            t.why(k, f"{j.name} waits for you: pick by hand on its page, then Pick all" if j.status == "waiting" else
                  f"{j.name} picks every micrograph once {up.name} has finished (a ManualPick is not live: for "
                  "micrographs as they come, choose a learned picker trained on its picks)"
                  if up is not None and up.status == "running" else None)          # after its MotionCtf)
            n_prev, up = c, j
            continue
        if up is not None and up.status not in ("finished", "queued", "running"):
            t.why(k, f"waiting for {up.name} ({up.status})")         # its input stopped: queued now, it would fail
            n_prev, up = c, j
            continue
        if _user_stopped(t.p, j, s):
            t.set(k, state="paused", auto_paused=True)
            t.note(f"{NAMES[k]}: {j.name} was stopped on its page - the stage is paused (▶ to go on)")
            n_prev, up = c, j
            continue
        if k in ("pick", "extract") and j.status in ("queued", "finished", "failed", "cancelled") \
                and not j.params.get("follow") and up is not None and _follow_on(t.p, k, j) is not None:
            t.note(f"{NAMES[k]}: {j.name} starts beside {up.name}, which runs (no waiting for it to finish)")
            j = t.p.job(j.id)
        if not lag:
            if j.status == "finished":
                t.set(k, fails=None)
            t.why(k, None)
        elif j.status in ("finished", "failed", "cancelled"):
            fails = 0 if j.status == "finished" else _retry(t, k, j)
            if fails is None:
                t.why(k, None)
            elif _idle_brake(t, k, j, c, n_prev):
                pass
            elif (cw := _cluster_wait(t, j, max(0, (n_prev or 0) - c), over,
                                      joined=up is not None and up.status == "queued")) is not None:
                t.why(k, cw[0], eta_s=cw[1])              # (a cluster lane: a submission per batch, not per movie)
            else:
                with t.acting(k) as ok:                   # (a Stop meanwhile: before this or after the queueing)
                    if not ok:
                        t.why(k, None, pending=f"queue {j.name} for {max(0, (n_prev or 0) - c)} new")
                    elif j.type == "ManualPick" and not t.p.summary_of(j).get("picks"):
                        t.why(k, f"{j.name} waits for you: pick by hand on its page, then Pick all")
                        break
                    else:
                        _make_live(t.p, k, j, s["state"])     # (live again: it stays running for the new movies)
                        j = t.p.job(j.id)
                        if j.status in ("failed", "cancelled") and j.type in RESUMABLE:
                            from .scheduler import resume_job    # what it did kept, its last outputs checked
                            try:
                                resume_job(t.p, j, log=t.log)
                            except ValueError as e:              # e.g. its process is still ending: the next tick
                                t.why(k, str(e))
                                n_prev, up = c, t.p.job(j.id)
                                continue
                        else:
                            t.p.set_status(j, "queued")
                        t.set(k, fails=fails or None, once=False if s.get("once") else s.get("once"))
                        _started_again(t, k, j, c, n_prev)
                        queued.append((k, j, max(0, (n_prev or 0) - c)))
                        t.why(k, None)
        n_prev, up = c, t.p.job(j.id)
    for k in MOVIE_STAGES:                         # (resume_job queues the jobs that ended with one too: live as well)
        j = t.job(k)
        if j is not None and j.status == "queued":
            t.make_live(k, j)
    if queued:
        k0, j0, n0 = queued[0]
        names = " → ".join(NAMES[k] for k, _, _ in queued)
        retry = [NAMES[k] for k, _, _ in queued if t.st[k].get("fails")]
        t.note(f"{names}: queued for {n0} new" if n0 else f"{names}: queued")
        if retry:
            t.note(f"{', '.join(retry)}: retry {max(int(t.st[k].get('fails') or 0) for k, _, _ in queued)} of {MAX_RETRIES}")


PLAY_SKEW_S = 5.0          # ▶ is stamped after its job's last end, by at most this much past now (set_stage: a wall
                           # clock stepped back since the stop; never a node clock far ahead)
CLUSTER_RAN_S = 300.0      # a stage's job on a cluster lane counts as having run (its failures in a row reset) once the
                           # node has run it this long: marked running at submission, a node that died at once would
                           # otherwise reset the count at every submission and be submitted again without end
CLUSTER_RESTART_S = 600.0  # a live job on a cluster lane that ended finished (not failed: _retry counts those) is
                           # submitted again at most this long after its last submission


LOCAL_RAN_S = 120.0        # the same on this machine: running this long since its start. "Running" alone reset the
                           # count at the first tick that saw the job, so one that died 15 - 30 s after every start
                           # (a GPU fault at its first movie, a start that cannot work) was started again without end


def _ran(j: Job) -> bool:
    """The job runs and has really run: on this machine, for LOCAL_RAN_S since its start; on a cluster lane, the node
    started it at least CLUSTER_RAN_S ago (its run_started after its submission)."""
    if j.status != "running":
        return False
    if _local(j):
        st = float(j.params.get("run_started") or 0)
        return st > 0 and time.time() - st >= LOCAL_RAN_S
    sub, st = float(j.params.get("cluster_submitted") or 0), float(j.params.get("run_started") or 0)
    return sub > 0 and st >= sub - 60 and time.time() - st >= CLUSTER_RAN_S


def _cluster_brake(t: _Tick, j: Job) -> tuple[str, float] | None:
    """A live job on a cluster lane that ended finished soon after its submission (a node that does nothing, a session
    ended and started again): submitted again only CLUSTER_RESTART_S after its last submission - (why, seconds) - else
    None. Failures are counted by _retry; the lane's max_submits_day bounds the rest."""
    from .cluster import lane_of
    if j.status != "finished" or lane_of(j) is None:
        return None
    left = float(j.params.get("cluster_submitted") or 0) + CLUSTER_RESTART_S - time.time()
    if left <= 0:
        return None
    return (f"{j.name} ended on the cluster lane {lane_of(j)['name']} soon after it was submitted: submitted again at "
            f"{time.strftime('%H:%M', time.localtime(time.time() + left))} (at most every "
            f"{CLUSTER_RESTART_S / 60:.0f} min)", left)


def _cluster_wait(t: _Tick, j: Job, new: int, over: bool, joined: bool = False) -> tuple[str, float] | None:
    """A movie stage's finished job on a cluster lane with `new` movies / micrographs to do: (why it waits, seconds until
    it goes) - or None: queue it now. Every run there is a submission (with movie_parts, several), and a job there
    cannot run live (its node works on a copy of the catalog): queued again as soon as its last run had ended and one
    movie had come, MotionCtf -> Pick -> Extract of EMPIAR-13411 on a cluster's LSF lane were submitted about once a
    minute while a DownloadEMPIAR added movies (108 submissions, 4 parts each). So it goes again
    once the lane's live_batch new ones wait, or live_every_s after its last submission, and once more for the rest
    when the collection is over; with the stage before it (joined: queued now, one submission) at once."""
    from . import lanes
    from .cluster import lane_of
    if _local(j) or over or joined or j.status != "finished" or new <= 0:
        return None
    try:
        lane = lanes.get(t.p, lane_of(j)["name"])
    except lanes.LaneError:
        return None                                  # (queued: submit() fails it with the lane's reason)
    every, batch = int(lane.get("live_every_s") or 0), int(lane.get("live_batch") or 0)
    last = float(j.params.get("cluster_submitted") or 0)
    left = last + every - time.time()
    if (batch and new >= batch) or left <= 0:
        return None
    return (f"{new:,} new: on the cluster lane {lane['name']} it is submitted again at most every {every / 60:.0f} min "
            f"(next at {time.strftime('%H:%M', time.localtime(last + every))})"
            + (f" or once {batch:,} new wait" if batch else "") + ", and for the rest when the collection is over", left)


def _adopt(t: _Tick, k: str, j: Job | None):
    """A stopped stage whose job runs - started on its own page after the stop, or running before the stage was ever
    started (a MotionCtf on a card that said "stopped") - runs with it: its card says so, and the
    session hands it pause and end. Not a job still stopping (live_stop, or started before the stop)."""
    s = t.st[k]
    if s["state"] != "stopped" or j is None or j.status != "running" or j.params.get("live_stop") or \
            float(j.params.get("run_started") or 0) <= float(s.get("stopped_at") or 0):
        return
    t.adopt(k)
    t.note(f"{NAMES[k]}: {j.name} runs - the stage runs with it")


def _can_live(project: Project, j: Job) -> bool:
    return j.type in LIVE_MOVIE and _keeps_running(project, j)


def _gate_left(t: _Tick, k: str, j: Job) -> int:
    """Micrographs the stage before k made that k will never take, by the pick job's Curate / Starred / Best
    micrographs job (the micrograph gate): for the Pick, the motion job's micrographs it rejects that were not picked
    before (the chain never writes picks for them); for the Extract, the micrographs picked before the gate rejected
    them and not extracted yet (they never will be). Counting them as left re-queued a finished live Pick at every
    tick once the collection was over, and its Extract, the last 2D round and the last refinement never came. 0 when
    there is no such job or it has not run."""
    from .pipeline import gate_of
    pk = j if k == "pick" else t.job("pick")
    if pk is None or (k == "extract" and int(j.params.get("picks") or 0) != pk.id):
        return 0
    g = gate_of(t.p, [pk])
    n = gate_numbers(t.p, g, t.job("motion"), pk, j if k == "extract" else None)
    return int(n.get("rejected_unpicked" if k == "pick" else "picked_rejected_unextracted") or 0)


def _chain_live(t: _Tick, k: str, j: Job, over: bool, n_prev, c: int):
    """A movie stage whose job runs live (pipeline._live): one job for the whole session that does what its input has
    made so far and waits for more, whatever its input does - running, finished, paused, stopped or not started -, so
    a stopped stage holds back, fails or stops none of the others. While the stage runs its job runs: started, or the
    same job resumed (scheduler.resume_job: what it did kept) when it has ended (finished, failed, stopped with
    another job) - unless the collection is over and it has done all its input has. Its pause, and the end of the
    collection (live_end: it ends once its input has finished and it has done everything), are handed to the running
    job. A job stopped on its own page pauses the stage (▶ resumes that same job); one that failed is started again only
    for a transient failure (_retry). Returns (stage, job, new) when it was queued again."""
    s = t.st[k]
    t.make_live(k, j)
    j = t.p.job(j.id)
    if j.status in ("running", "queued"):
        if bool(j.params.get("live_end")) != over:
            t.p.set_params(j, live_end=over)
        if _ran(j):
            t.set(k, fails=None, gave_up=None)
        t.why(k, None)
        return None
    if s["state"] != "running":                       # paused / stopped: its job is not started again
        t.why(k, None)
        return None
    if _user_stopped(t.p, j, s):
        t.set(k, state="paused", auto_paused=True)
        t.note(f"{NAMES[k]}: {j.name} was stopped on its page - the stage is paused (▶ resumes it)")
        return None
    bad = [m for m, n in (j.params.get("unreadable") or {}).items() if int(n) >= 2] if k == "motion" else []
    left = max(0, (n_prev or 0) - c - len(bad)) if n_prev is not None else 0
    if left and j.status in ("finished", "failed", "cancelled"):     # what it has left by its own rules: not the
        pv = _pending(t.p, j, c, n_prev)          # micrographs its gate / panel limits leave out, purged, unreadable
        if pv is not None:                        # ones (pipeline.pending; the card says which and why)
            left = pv["todo"]
    if j.status == "cancelled" and j.params.get("live_yield"):
        from .pipeline import input_done
        up = t.job({"pick": "motion", "extract": "pick"}.get(k, "import"))
        if not left and not (over and input_done(up)):
            t.why(k, f"{j.name} released the GPU and will resume when new data arrives")
            return None
    if j.status == "finished" and over and not left:
        t.why(k, None)
        return None
    if j.status not in ("finished", "failed", "cancelled"):            # waiting (e.g. a Pick without a diameter)
        w = t.p.summary_of(j).get("waiting")
        t.why(k, f"{j.name} waits for you" + (f": {w}" if w else f" ({j.status})"))
        return None
    fails = _retry(t, k, j)
    if fails is None:
        t.why(k, None)
        return None
    if _idle_brake(t, k, j, c, n_prev):
        return None
    wait = _cluster_brake(t, j)
    if wait is not None:
        t.why(k, wait[0], eta_s=wait[1])
        return None
    with t.acting(k) as ok:                                # (a Stop meanwhile: before this or after the queueing)
        if not ok:
            t.why(k, None, pending=f"start {j.name} again (live)")
            return None
        if j.type in RESUMABLE and j.status in ("failed", "cancelled"):
            from .scheduler import resume_job              # the same job: what it did kept, its last outputs checked
            try:                                           # (failed - killed for memory, its process gone: with the
                resume_job(t.p, j, log=t.log, alone=not _killed_with_chain(t, j))   # jobs that ran in its process, as ONE
                # chain process again; one process per stage held three copies of the runtime - 3.6 + 2.1 + 1.4 GB
                # in a 10 GB limit, a fault replay)
            except ValueError as e:                        # e.g. its process is still ending: the next tick
                t.why(k, str(e))
                return None
        else:
            t.p.set_status(j, "queued")
        _make_live(t.p, k, t.p.job(j.id), s["state"])     # (under acting: its state read there)
        t.p.set_params(t.p.job(j.id), live_end=over, live_stop=False, live_replaced=False, live_yield=False,
                       **({"live_regate": False} if j.params.get("live_regate") else {}))
    t.set(k, fails=fails or None, once=False if s.get("once") else s.get("once"))
    _started_again(t, k, j, c, n_prev)
    t.why(k, None)
    return (k, t.p.job(j.id), left)


def _killed_with_chain(t, j: Job) -> bool:
    """j's process was killed (for memory, or it ended without finishing) and other movie-stage jobs of the session
    ran in that same process (one chain): they are resumed together, as one process again (resume_job not alone)."""
    from .oomguard import killed_for_memory
    if j.status != "failed":
        return False
    err = str(t.p.summary_of(j).get("error") or "")
    if not (killed_for_memory(err) or err.startswith("the process ended without finishing")):
        return False
    pid = j.params.get("run_pid")
    for k in MOVIE_STAGES:
        o = t.job(k)
        if o is not None and o.id != j.id and pid and o.params.get("run_pid") == pid and o.status == "failed":
            return True
    return False


def _pending(project: Project, j: Job, *counts) -> dict | None:
    """pipeline.pending (what a movie stage's job has left by its own rules), kept PENDING_TTL_S for the same job,
    counts (its done, its input's) and gate revision (the panel's limits saved, the gate's verdicts): the tick and the
    cards ask it every few seconds. None when it cannot tell (another job type, an error): the counts decide, as before."""
    from . import pipeline as pl
    try:
        key = counts + (pl._gate_revision(project, [j], pl.gate_of(project, [j])),)
    except Exception:                               # noqa: BLE001 - (a gate job gone: judged below without caching)
        key = None
    ck, now = (project.root, j.id), time.time()
    e = _pend.get(ck)
    if key is not None and e is not None and e[1] == key and now - e[0] < PENDING_TTL_S:
        return e[2]
    try:
        v = pl.pending(project, j)
    except Exception:                               # noqa: BLE001 - the counts decide (and _idle_brake is the floor)
        v = None
    if len(_pend) > 64:
        _pend.clear()
    _pend[ck] = (now, key, v)
    return v


_pend: dict = {}                                # (root, job id) -> (when, key, pipeline.pending)


def _started_again(t: _Tick, k: str, j: Job, c: int, n_in):
    """The stage's job started again by the session: counted in a row while its done count and its input's stay the
    same (_idle_brake)."""
    idle = t.st[k].get("idle") or {}
    same = idle.get("job") == j.id and idle.get("done") == c and idle.get("input") == n_in
    t.set(k, idle=dict(job=j.id, done=c, input=n_in, n=(int(idle.get("n") or 0) + 1) if same else 1))


def _idle_brake(t: _Tick, k: str, j: Job, c: int, n_in) -> bool:
    """True when the stage's job was started again IDLE_RESTARTS times in a row by the session and did nothing each
    time (its done count and its input's unchanged since): it is not started again - whatever the session and the job
    disagree about, never a restart loop -, and the card says so (gave_up: its stall line). ▶ clears it."""
    s = t.st[k]
    idle = s.get("idle") or {}
    if idle.get("job") != j.id or idle.get("done") != c or idle.get("input") != n_in or \
            int(idle.get("n") or 0) < IDLE_RESTARTS:
        return False
    if j.status == "failed":
        t.give_up(k, j)
    n = int(idle["n"])
    msg = (f"{j.name} was started again {n} times in a row and did nothing ({c:,} done"
           + (f" of {n_in:,}" if n_in is not None else "") + "): not started again - ▶ to try once more")
    if s.get("gave_up") != msg:
        t.set(k, gave_up=msg)
        t.note(f"{NAMES[k]}: {j.name} did nothing in {n} starts in a row - not started again (▶ to try once more)")
    t.why(k, None)
    return True


def _never_ran(project: Project, j: Job) -> bool:
    """A job marked failed by the reaper (its process gone) that never ran in that process: its run log not written
    since it was marked running - e.g. marked running under a chain's process that did not take it (the race of a chain
    queued while the queue started its first job). Not a failure of the stage: it is queued again, not counted."""
    if j.status != "failed" or not str(project.summary_of(j).get("error", "")).startswith(
            "the process ended without finishing"):
        return False
    t0 = j.params.get("run_started")
    try:
        return t0 is not None and os.path.getmtime(j.log_path) < float(t0)
    except OSError:
        return t0 is not None


def s_state(t: _Tick, k: str) -> str:
    return t.st[k]["state"]


def _quiet_s(project: Project, ex: Job) -> float | None:
    """Seconds since the Extract job last added particles (its newest catalog row), None while it has none."""
    with project._db() as c:
        last = c.execute("SELECT MAX(created) FROM chunks WHERE job_id=?", (ex.id,)).fetchone()[0]
    return None if last is None else max(0.0, time.time() - float(last))


def _first_round(t: _Tick, ex: Job, n: int, o: dict) -> tuple[int, str | None]:
    """(particles, reason) at which 2D's first round on ex starts: min_particles; or n, now, once no particle has been
    extracted for first_after_s and n >= min_first - the collection paused or ended (reason: what was seen). Sticky
    per extraction (stage field first_at): a round started on what there was is not put back to min_particles when
    particles come again. The 24-movie beta-gal replay (5,076 particles at 6 movies a minute, the last at 245 s) saw its
    first 2D classes at 905 s, after the end-of-collection wait (end_after_s 600), and none at all with a longer one."""
    need = max(1, int(o["min_particles"]))
    fa = t.st["class2d"].get("first_at")
    if isinstance(fa, list) and len(fa) == 2 and int(fa[0]) == ex.id and int(fa[1]) < need:
        return int(fa[1]), "earlier: the extraction had paused"
    if n >= need:
        return need, None
    lo, after = int(o.get("min_first") or 0), float(o.get("first_after_s") or 0)
    if after <= 0 or n < max(1, lo):
        return need, None
    q = _quiet_s(t.p, ex)
    if q is None or q < after:
        return need, None
    t.set("class2d", first_at=[ex.id, n])
    return n, f"no particle extracted for {_ago(q)}"


def _first_text(o: dict, n: int) -> str:
    """The card's line while 2D waits for its first round."""
    after, lo = float(o.get("first_after_s") or 0), int(o.get("min_first") or 0)
    return (f"the first round at {int(o['min_particles']):,} particles extracted ({n:,} now)"
            + (f", or on what there is (at least {lo:,}) once none has come for {_ago(after)}" if after > 0 else ""))


def _t_class2d(t: _Tick):
    """2D: a new round when the extraction has grown - counted from the catalog, so while movies keep arriving (the
    Extract job is queued again at every tick then, and its summary has the count of its last run's end). The round
    classifies a Select job of the particles extracted so far: that has finished, the Extract job may not; not those
    of micrographs the micrograph gate leaves out now (picked before it did: _gated). The particle filter (rules on any particle / micrograph value) makes that Select job when it has rules, so each round has one
    gate job and the rules may change between rounds; a gate with rules that is not running holds 2D back."""
    ex, c2 = t.job("extract"), t.job("class2d")
    if _cluster_forms():
        try:
            _sweep_replaced(t)              # (a replaced 2D job still at work: stopped)
            _sweep_errors.pop(t.p.root, None)
        except _Halted:
            raise
        except Exception as e:  # noqa: BLE001 - a cleanup's error never holds the 2D stage back; said once
            why = f"2D classes: the stop of replaced 2D jobs failed ({type(e).__name__}: {e}); the next tick tries again"
            if _sweep_errors.get(t.p.root) != why:
                _sweep_errors[t.p.root] = why
                t.note(why)
    _adopt(t, "class2d", c2)
    if t.st["class2d"]["state"] != "running":
        t.why("class2d", None)              # (stopped / paused: no stale "round N ..." line)
        return
    if ex is None:
        t.why("class2d", "waiting for the Extract stage's job")
        return
    n = _so_far(t.p, ex)[1]
    o = t.st["class2d"]["options"]
    rate = _rate(t.p, ex)
    t.set("extract", rate=None if rate is None else round(rate * 60, 1))
    if c2 is not None and c2.status == "cancelled" and _user_stopped(t.p, c2, t.st["class2d"]):
        t.set("class2d", state="paused", auto_paused=True)
        t.note(f"2D classes: {c2.name} was stopped on its page - the stage is paused (▶ to go on)")
        return
    if _continuous(t, "class2d", c2):
        return _class2d_live(t, ex, c2, n, o)
    if _busy(c2):
        t.why("class2d", f"{c2.name} {c2.status}")
        return
    last = int(c2.params.get("live_extracted") or t.p.summary_of(c2).get("particles") or 0) \
        if c2 is not None and c2.status in ("finished", "failed") and _on_extract(t.p, c2, ex) else 0
                                                 # failed: again once it has grown; on another extraction: from 0
    first, early = _first_round(t, ex, n, o) if last == 0 else (0, None)
    target = first if last == 0 else max(last + 1, math.ceil(o["grow"] * last))
    go = t.st["gate"]["options"]
    regions = go.get("regions") or []
    rules = go["rules"] or regions                  # (truthy: the gate has something to test)
    gate = t.st["gate"]
    rej = int(gate.get("rejected_at") or 0)
    if rules and rej:                            # nothing passed the gate at rej extracted: again once grown
        target = max(target, math.ceil(o["grow"] * rej))
    final = n > last and n > 0 and _collection_over(t) and ex.status == "finished"   # (the last round, or the only
                                                                   # one: a short collection never reached min_particles)
    if n < target and not final:
        eta = None if not rate else (target - n) / rate
        t.why("class2d", (_first_text(o, n) if last == 0 else f"next round at {target:,} particles extracted ({n:,} now)")
              + (" - nothing passed the particle filter last time" if rules and rej else ""), eta)
        return
    if not t.act("class2d"):
        t.why("class2d", None, pending=f"start a round on {n:,} particles")
        return
    if rules and gate["state"] != "running":
        t.why("class2d", f"{n:,} particles ready, but the particle filter (with rules) is {gate['state']}")
        return
    _can_make(t.p, "Class2D", c2, o["settings"], o.get("lane"))
    uids, gated = _gated(t, ex, _extracted_uids(t.p, ex))
    if gated:
        t.note(f"Micrograph gate: {gated:,} particles of micrographs it now leaves out are not classified")
    if rules:
        from .filtersel import select_by_values
        try:
            src = select_by_values(t.p, ex, go["rules"], label=f"gate_of{ex.id:03d}", regions=regions,
                                   invert=bool(go.get("invert")), within=uids if gated else None)
        except ValueError as e:
            if "no particle" not in str(e):
                raise
            t.set("gate", rejected_at=n)
            t.note(f"Particle filter: none of {n:,} particles pass - 2D waits for more")
            t.why("class2d", f"none of {n:,} particles pass the particle filter")
            return
        t.set("gate", rejected_at=None)
        t.use("gate", src)
        t.note(f"Particle filter: {t.p.summary_of(src)['particles']:,} of {n:,} particles pass")
    else:
        if len(uids) == 0:
            t.why("class2d", "no particles yet" if not gated else "every particle so far is of micrographs the "
                  "micrograph gate leaves out")
            return
        src = t.p.select(ex, uids, label=f"live_of{ex.id:03d}",
                         note=f"the {len(uids):,} particles of {ex.name} extracted so far (live 2D round)")
    new = _make(t.p, "Class2D", c2, o["settings"], o.get("lane"),
                params=dict(live_extracted=n, **_share_params(t.p, c2, "class2d", new=True)), particles=src.id)
    t.use("class2d", new)
    t.note(f"2D classes: {new.name} queued on {int(t.p.summary_of(src).get('particles') or n):,} particles"
           + (" (last round: the collection is over)" if n < target else
              f" (fewer than {int(o['min_particles']):,}: {early})" if early and last == 0 else ""))
    t.why("class2d", f"{new.name} queued")


def _gated(t: _Tick, ex: Job, uids):
    """The uids of these of the Extract job's particles whose micrograph the micrograph gate (the pick job's curate job)
    passes now, and how many were left out: a micrograph picked and extracted before the limits left it out gives no
    particle to the next 2D round."""
    import numpy as np
    from . import curate as cu
    from .pipeline import gate_of
    g = gate_of(t.p, [ex])
    if g is None or not len(uids):
        return uids, 0
    p = t.p.table(ex, "particles").read(["uid"])
    mv = np.asarray(p["movie"], np.int64)
    try:
        bad = cu.rejected(t.p, g, np.unique(mv).tolist())
    except (KeyError, ValueError, LookupError):
        return uids, 0
    if not bad:
        return uids, 0
    out = np.asarray(p["uid"], np.int64)[np.isin(mv, np.asarray(sorted(bad), np.int64))]
    keep = ~np.isin(np.asarray(uids, np.int64), out)
    return np.asarray(uids)[keep], int((~keep).sum())


def _continuous(t: _Tick, k: str, j: Job | None) -> bool:
    """The stage runs one job that keeps going (option continuous; on this machine, or on a cluster lane with live_long
    on: one long cluster job fed by the inbox), or a new job per round."""
    from .cluster import long_lane
    from .lanes import LOCAL
    o = t.st[k]["options"]
    if not o.get("continuous", True):
        return False
    lane = (j.params.get("lane") if j is not None else None) or o.get("lane") or None
    name = lane.get("name") if isinstance(lane, dict) else lane
    return name in (None, "", LOCAL) or long_lane(t.p, name)


def _ago_txt(t0) -> str:
    return "" if not t0 else f"{_ago(time.time() - float(t0))} ago"


def _queue_live_round(project, job, remove, **params):
    """Resume the same job unless Stop cleared its suspension while this tick was checking resources."""
    with project.transaction():
        current = project.job(job.id)
        if current.status != job.status or (job.params.get("live_yield") and not current.params.get("live_yield")):
            return False
        project.set_params(current, live_yield=False, live_end=False, live_paused=False, **params)
        project.set_status(current, "queued", {k: v for k, v in project.summary_of(current).items() if k not in remove})
    return True


def _cluster_forms() -> bool:
    """The Live 2D additions (a requested stream on the running Live extraction, the forms' prefill, automatic lanes)
    are on only with cluster lanes in the user's lanes.yaml; without them everything is as before."""
    from .lanes import user_clusters
    return user_clusters()


def running_live_extract(project, inputs):
    """Only a direct Extract input that is running Live now (None without cluster lanes: _cluster_forms)."""
    from .jobinputs import join_list, parse_ref
    if not _cluster_forms():
        return None
    ref = inputs.get("particles")
    refs = join_list(ref)
    if refs is not None:
        if len(refs) != 1:
            return None
        ref = refs[0]
    try:
        ex = project.job(parse_ref(ref)[0])
    except (LookupError, ValueError):
        return None
    return ex if ex.type == "Extract" and ex.status == "running" and _is_live(ex) else None


def requested_stream(project, job_type, inputs, settings):
    """Use the same boolean spellings as jobspec.coerce."""
    from .jobspec import TRUE_WORDS
    return (job_type == "Class2D" and str((settings or {}).get("stream")).strip().lower() in TRUE_WORDS
            and running_live_extract(project, inputs) is not None)


def queue_user_job(project, job_type, inputs, settings, label, lane=None, params=None):
    """queue_job, and a requested stream on the running Live extraction (requested_stream) made the 2D stage's job."""
    from .scheduler import queue_job
    if not requested_stream(project, job_type, inputs, settings):
        return queue_job(project, job_type, inputs, settings, label, lane=lane, params=params)
    settings = dict(settings, stream=True)
    with stream_stage(project, job_type, inputs, settings, lane, params) as (extra, assign), project.transaction():
        return assign(queue_job(project, job_type, inputs, settings, label, lane=lane, params=extra))


@contextmanager
def stream_stage(project, job_type, inputs, settings, lane, params):
    """A requested stream: checked (its lane, the current Live extraction) under the queue's
    hold and the session's lock; yields (params with the stage's controls, assign): assign(job) gives it the stage
    before a queue sees it. A stage job still at work (the running continuous 2D, ⚙ on its card) is replaced as the
    Live page's stage assignment replaces it: retired by assign once the new job is committed, never before it exists."""
    from .cluster import check_queueable, lane_code_problem
    from .scheduler import HOLD
    if why := lane_code_problem(project, check_queueable(project, job_type, lane, settings)):
        raise ValueError(why)
    later: list = []                                  # (run once the queue's hold and the session's lock are free)
    with HOLD, _locked(project):
        t = _Tick(project, None)
        ex = running_live_extract(project, inputs)
        if not ex or t.st["extract"]["job"] != ex.id or "class2d" not in _stages(t.d):
            raise ValueError("Choose the current Live extraction for continuous 2D")
        s = t.st["class2d"]
        if why := _shares_submission(project, _stage_job(project, s)):
            raise ValueError(why)
        n = _so_far(project, ex)[1]
        controls, hold, *_ = _class2d_controls(t, ex, None, n, s["options"])
        extra = {**_share_params(project, None, "class2d"), **(params or {}), **controls,
                 "live": True, "live_extracted": n, "live_paused": hold or s["state"] == "paused"}

        def assign(j):        # (the former job marked in the transaction, stopped after the commit: _replace_later)
            d = _set_stage(project, "class2d", j.id, None, None, dict(continuous=True),
                           retire=lambda p, old: _replace_later(p, old, later))
            if "first_at" in t.put["class2d"]:          # (an early first round earned now stays earned)
                d["stages"]["class2d"]["first_at"] = s["first_at"]
                save(project, d)
            return project.job(j.id)
        yield extra, assign
    for f in later:
        f()


_retiring: dict = {}     # (project root, job id) -> (since, failed stops, why): a replaced 2D job being stopped here
_sweep_errors: dict = {}  # project root -> the last error of _sweep_replaced said on the Live card (said once)
RETIRE_BUSY_S = 300.0    # a stop under way (or one its request never reached): the tick's sweep leaves it so long
RETIRE_RETRY_S = 60.0    # a stop that failed: tried again by the sweep after 1, 2, 4 ... min, at most 30 min apart
STOP_WARNING = "Replaced by the Live session but not stopped"


def _shares_submission(project, j) -> str | None:
    """Cluster lanes: why a running 2D job is not replaced - it runs in one cluster submission with other jobs still at
    work there (a lane's chain), and cancelling it (cluster.stop) would end them too. None otherwise."""
    if j is None or j.status != "running" or j.params.get("run_device") != "cluster":
        return None
    hid, cid = int(j.params.get("cluster_head") or j.id), j.params.get("cluster_id")
    try:                    # (its own submission's jobs only: a head submitted again without it is in another one -
        busy = [o.name for o in (project.job(int(c)) for c in j.params.get("cluster_chain") or [])   # cluster.py's
                if o.id != j.id and o.status == "running" and int(o.params.get("cluster_head") or o.id) == hid  # `own`)
                and o.params.get("cluster_id") == cid]
    except (KeyError, ValueError, LookupError):
        return None
    if not busy:
        return None
    one = len(busy) == 1
    return (f"{j.name} runs in one cluster submission{f' ({cid})' if cid else ''} with {', '.join(busy)}: replacing it "
            f"would stop {'that job' if one else 'those jobs'} too. To replace it: stop {j.name} on its page - that "
            f"cancels the whole submission, {'that job stops' if one else 'those jobs stop'} with it (the Live session "
            f"submits {'it' if one else 'them'} again) and the 2D stage pauses; once {', '.join(busy)} "
            f"{'runs' if one else 'run'} again, make the new 2D job with ⚙ on the 2D card: the stage goes on with it")


def _mark_replaced(project, jid):
    """Cluster lanes: the 2D stage's former job marked live_replaced where its successor is given the stage (in that
    transaction): if this process ends before the stop, the tick's sweep (_sweep_replaced) still stops it."""
    try:
        j = project.job(jid)
    except (KeyError, ValueError, LookupError):
        return
    if not _is_live(j):
        return
    if j.params.get("live_yield"):
        project.set_params(j, live_yield=False, live_replaced=True)
    elif j.status in ("running", "queued", "waiting"):
        project.set_params(j, live_replaced=True)
    _retiring[(project.root, int(jid))] = (time.time(), 0, None)


def _still_replaced(project, jid) -> bool:
    """A replaced 2D job neither chosen again for the stage nor unmarked: read under the session's lock (the caller
    holds no lock)."""
    with _locked(project):
        if load(project)["stages"].get("class2d", {}).get("job") == int(jid):
            return False
        try:
            return bool(project.job(jid).params.get("live_replaced"))
        except (KeyError, ValueError, LookupError):
            return False


def _stop_replaced(project, jid, check=False) -> str | None:
    """Cluster lanes: _retire of a replaced 2D job; a stop that failed (bkill / scancel without an answer, a job on
    another host) is written on the job's page and returned as the Live card's event (None when it stopped). check (a
    caller outside the session's lock - the tick's sweep, ⚙'s stop after the commit): the job chosen again on the Live
    page before the stop is left alone, and one chosen during its bkill is not marked stopped (it ends with its cluster
    job; the card says so and Live 2D starts it again)."""
    key = (project.root, int(jid))
    tries = _retiring.get(key, (0.0, 0, None))[1]
    if check and not _still_replaced(project, jid):
        _retiring.pop(key, None)
        try:
            _stop_warning(project, project.job(jid), None)
        except (KeyError, ValueError, LookupError):
            pass
        return None
    _retiring[key] = (time.time(), tries, None)
    j0, chosen = project.job(jid), []

    def keep():                                     # (asked after the bkill went through)
        if _still_replaced(project, jid):
            return False
        chosen.append(1)
        return True
    why = _retire(project, jid, keep=keep if check else None)
    try:
        j = project.job(jid)
    except (KeyError, ValueError, LookupError):
        _retiring.pop(key, None)
        return None
    if chosen:
        _retiring.pop(key, None)
        _stop_warning(project, j, None)
        cid = j0.params.get("cluster_id")
        if not cid:                                 # (still being submitted: nothing was cancelled, it goes on)
            return None
        return (f"2D classes: {j.name} was chosen again while the session was stopping it, after its cluster job "
                f"{cid} had been cancelled: it ends when the cluster reports that, and Live 2D then starts it again "
                "from its last round's classes, as after a crash")
    if why is None or j.status not in ("running", "queued", "waiting"):
        _retiring.pop(key, None)
        _stop_warning(project, j, None)
        return None
    _retiring[key] = (time.time(), tries + 1, why)
    cid, lane = j.params.get("cluster_id"), j.params.get("cluster_lane")
    yourself = f"; cancel cluster job {cid}{f' on {lane}' if lane else ''} yourself if it still runs" if cid else ""
    _stop_warning(project, j, f"{STOP_WARNING}: {why}{yourself}. The session tries again.")
    return f"2D classes: {j.name} (replaced) could not be stopped - {why}{yourself}; the session tries again"


def _stop_warning(project, j, text):
    """The replaced job's page: the failed stop's warning put in (text) or taken out (None)."""
    sm = project.summary_of(j)
    old = list(sm.get("warnings") or [])
    w = [x for x in old if not (isinstance(x, str) and x.startswith(STOP_WARNING))] + ([text] if text else [])
    if w != old:
        project.write_summary(j, dict(sm, warnings=w))


def _say(project, text):
    if text:
        with _locked(project):
            d = load(project)
            event(d, text)
            save(project, d)


def _replace_later(project, old, later):
    """stream_stage's retire: marked now (in the transaction), stopped once committed - a queued / local job under
    the queue's hold (never started in between), a cluster job's bkill / scancel after the hold and the session's lock
    (later); a failed stop said on the Live card."""
    _mark_replaced(project, old)

    def go():
        try:
            j = project.job(old)
        except (KeyError, ValueError, LookupError):
            return
        if j.status == "running" and j.params.get("run_device") == "cluster":
            later.append(lambda: _say(project, _stop_replaced(project, old, check=True)))
        else:
            text = _stop_replaced(project, old)
            if text:
                later.append(lambda: _say(project, text))
    project.after_commit(go)


def _replace_here(d):
    """_set_stage's retire of a 2D job with cluster lanes (the Live page's stage assignment): not a job sharing its
    cluster submission with others; a failed stop said in d's events."""
    def f(project, old):
        try:
            oj = project.job(old)
        except (KeyError, ValueError, LookupError):
            oj = None
        if why := _shares_submission(project, oj):
            raise ValueError(why)
        _mark_replaced(project, old)
        text = _stop_replaced(project, old)
        if text:
            event(d, text)
    return f


def _sweep_replaced(t):
    """Cluster lanes, every tick: a 2D job the stage replaced (its list `retired`, written with the new job's number)
    that is still marked live_replaced and at work is stopped - the dashboard ended before its stop, or the stop failed
    (tried again after a pause that doubles, said once per reason); one sharing its cluster submission with other jobs
    is only named. A job chosen again, or ended, leaves the list."""
    s = t.st["class2d"]
    stage, now, gone = s.get("job"), time.time(), []
    for jid in s.get("retired") or []:
        try:
            j = t.p.job(int(jid))
        except (KeyError, ValueError, LookupError):
            gone.append(jid)
            continue
        if j.id == stage or not j.params.get("live_replaced") or j.status not in ("running", "queued", "waiting"):
            gone.append(jid)
            continue
        key = (t.p.root, j.id)
        since, tries, err = _retiring.get(key, (0.0, 0, None))
        if since and now - since < (RETIRE_BUSY_S if not tries else min(RETIRE_RETRY_S * 2 ** (tries - 1), 1800.0)):
            continue
        shared = _shares_submission(t.p, j)
        if shared:
            _retiring[key] = (now, tries + 1, shared)
            if shared != err:
                t.note(f"2D classes: {j.name} (replaced) still runs: {shared}")
            continue
        text = _stop_replaced(t.p, j.id, check=True)
        if text is None:
            if t.p.job(j.id).status not in ("running", "queued", "waiting"):   # (else chosen again: left alone)
                t.note(f"2D classes: {j.name} (replaced) stopped")
        elif key not in _retiring or _retiring[key][2] != err:   # (chosen during its bkill: said; a failed stop: said
            t.note(text)                                         # once per reason)
    if gone:
        dropped = []
        with _locked(t.p):                  # (decided again on the file and the catalog read now, not the tick's copy:
            d = load(t.p)                   # a job listed again since - replaced once more - stays listed)
            c = d["stages"]["class2d"]
            left = []
            for x in c.get("retired") or []:
                (dropped if x in gone and _off_list(t.p, x, c.get("job")) else left).append(x)
            c["retired"] = left
            if not left:
                c.pop("retired", None)
            save(t.p, d)
        s["retired"] = left
        for x in dropped:                   # (chosen again, or ended on its own: no "not stopped" warning left)
            _retiring.pop((t.p.root, int(x)), None)
            try:
                _stop_warning(t.p, t.p.job(int(x)), None)
            except (KeyError, ValueError, LookupError):
                pass


def _off_list(project, jid, stage) -> bool:
    """A listed replaced 2D job the sweep no longer follows: gone, the stage's job, unmarked or ended."""
    try:
        j = project.job(int(jid))
    except (KeyError, ValueError, LookupError):
        return True
    return j.id == stage or not j.params.get("live_replaced") or j.status not in ("running", "queued", "waiting")


def _class2d_controls(t, ex, c2, n, o):
    """The same first round, gates and timing for a requested stream and the controller's own job."""
    go = t.st["gate"]["options"]
    rules, regions = go["rules"], go.get("regions") or []
    hold = bool(rules or regions) and t.st["gate"]["state"] != "running"   # a gate with rules not running holds 2D
    from .pipeline import gate_of
    g = gate_of(t.p, [ex])                        # the micrograph gate: particles of micrographs it now leaves out
    first, early = _first_round(t, ex, n, o)
    want = dict(live_rules=list(rules), live_min=first, live_step=int(o["step"]),   # are not
                live_every_s=float(o["every_s"]), live_gate=g.id if g is not None else 0,          # classified
                live_cap=int(o.get("subset_cap", 0) or 0))
    if regions or c2 is not None and (c2.params.get("live_regions") or c2.params.get("live_invert")):
        want.update(live_regions=list(regions), live_invert=bool(go.get("invert")) and bool(regions))
    return want, hold, g, first, early


def _class2d_live(t: _Tick, ex: Job, c2: Job | None, n: int, o: dict):
    """Continuous 2D: one Class2D job (live, stream) on the Extract job itself, classifying round after round: the first
    at min_particles, the next once `step` new particles have come or `every_s` has passed with any, each from the last
    round's classes, the gate's rules and regions applied to every round (params live_rules / live_regions /
    live_invert); every round's classes, table and
    gallery are the job's results as it goes (the Select stage takes each round). It ends when the collection is over
    and the extraction has ended (live_end: one more round on what came last), or when stopped. The session only keeps
    its params in step with the stage: options, gate, pause, end."""
    want, hold, g, first, early = _class2d_controls(t, ex, c2, n, o)
    from .pipeline import input_done
    over = _collection_over(t)
    if _is_live(c2) and c2.status in ("running", "queued") and not _on_extract(t.p, c2, ex):
        # the extract stage has a new job (the pick stage's changed): continuous 2D starts again on it. The old job ends
        # after a last round when its extraction has finished; one on an extraction that was stopped is stopped (it
        # would wait for that extraction for ever) - its rounds' classes stay its results
        old = _input_of(t.p, c2)
        if old is not None and input_done(old):
            if not c2.params.get("live_end"):
                t.p.set_params(c2, live_end=True)
                t.note(f"2D classes: {c2.name} ends (the extract stage now has {ex.name}); continuous 2D goes on there")
        else:
            _retire(t.p, c2.id)
            t.note(f"2D classes: {c2.name} stopped (the extract stage now has {ex.name}); continuous 2D goes on there")
        t.why("class2d", f"{c2.name} ends: continuous 2D starts again on {ex.name}'s particles")
        return
    if c2 is not None and not _is_live(c2) and c2.status in ("queued", "waiting") and \
            int(c2.params.get("particles") or 0) == ex.id and not c2.params.get("lane"):
        # a Class2D made by hand on the live Extract and chosen for the stage: it would wait for that Extract to finish,
        # which it never does while the session runs - it becomes the stage's continuous job, settings as made
        t.p.set_params(c2, live=True, stream=True, live_extracted=n, **want,
                       **_share_params(t.p, c2, "class2d"))
        t.note(f"2D classes: {c2.name} classifies continuously - round after round on {ex.name}'s particles")
        c2 = t.p.job(c2.id)
    if _is_live(c2) and c2.status in ("running", "queued"):
        end = over and input_done(ex)
        upd = {k: v for k, v in dict(want, live_end=end, live_paused=hold).items() if c2.params.get(k) != v}
        if "live_gate" in upd:
            upd["live_gate_at"] = time.time()
        if upd:
            t.p.set_params(c2, **upd)
            if upd.get("live_end"):
                t.note(f"2D classes: the collection is over - {c2.name} ends after a last round on what came last")
        lv = t.p.summary_of(c2).get("live") or {}
        rnd = lv.get("round") or 0
        if _regate_2d(t, t.p.job(c2.id), lv, g, ex):
            t.why("class2d", f"{c2.name} is started again so that its next rounds leave out the micrographs the "
                             f"micrograph gate leaves out; it goes on from round {rnd}")
            return
        mj = _yield_to(t, c2, lv)
        if mj is not None:                        # between rounds, on the GPU a movie job of the session waits for
            mem = mj is t.mem_for
            if not _release_round(t, c2, mem):
                return
            room = "host memory" if mem else "the GPU"
            t.note(f"2D classes: {c2.name} makes room for {_wait_name(t, mj)} ("
                   + ("waiting for host memory" if mem else "queued for its GPU") + ": the movie jobs first); it goes "
                   f"on from round {rnd} once {room} has room")
            t.why("class2d", f"{c2.name} made room for {_wait_name(t, mj)}: it goes on from round {rnd} once {room} has room")
            return
        if c2.status == "queued":
            wait = t.p.summary_of(c2).get("gpu_wait")
            t.why("class2d", f"{c2.name} queued" + (f": {wait}" if wait else "") + _held_by_movies(t, c2, wait))
        elif hold:
            t.why("class2d", f"{n:,} particles ready, but the particle filter (with rules) is {t.st['gate']['state']}")
        elif lv.get("state") == "classifying":
            t.why("class2d", f"round {lv.get('round')} on {int(lv.get('particles') or 0):,} particles, since "
                             f"{_ago_txt(lv.get('since'))}")
        elif rnd:
            t.why("class2d", f"round {rnd} done {_ago_txt(lv.get('round_t'))} ({int(lv.get('particles') or 0):,} "
                             f"particles); the next at {int(lv.get('next_at') or 0):,} particles extracted "
                             f"({n:,} now) or in {_ago(max(0.0, float(lv.get('next_t') or 0) - time.time()))}")
        else:
            t.why("class2d", _first_text(o, n) if first >= int(o["min_particles"]) else
                  f"the first round on {first:,} particles ({early})")
        return
    if _busy(c2):                                 # (a round of one run, e.g. from before continuous 2D: after it)
        t.why("class2d", f"{c2.name} {c2.status}: continuous 2D starts after it")
        return
    last = 0
    if c2 is not None and c2.status in ("finished", "failed", "cancelled") and _on_extract(t.p, c2, ex):
        last = int(c2.params.get("live_extracted") or 0) if not _is_live(c2) else \
            int((t.p.summary_of(c2).get("live") or {}).get("extracted") or c2.params.get("live_extracted") or 0)
    if last == 0 and n < first and not (over and input_done(ex) and n > 0):
        rate = _rate(t.p, ex)                     # (the collection over and all extracted: a round on what there is)
        dead = over and input_done(ex) and n == 0
        t.why("class2d", ("the collection is over and no particle was extracted: look at the Pick and Extract stages"
                          if dead else _first_text(o, n))
              + (f" - {ex.name} is {ex.status}" if ex.status not in ("running", "finished") else ""),
              None if not rate or dead else (int(o["min_particles"]) - n) / rate, stall=dead)
        return
    err2 = str(t.p.summary_of(c2).get("error") or "") if c2 is not None else ""
    killed = c2 is not None and c2.status == "failed" and _transient(err2)
    if last and n <= last and not ((c2.params.get("live_yield") or killed) and over and input_done(ex)):
        # (one that made room on its GPU - for a refinement too, which comes at any time - goes on once the collection
        # is over to end: else it stays stopped, never finished, and the refinement's last round waits for it; so does
        # one killed - out of memory - after the last particles came: no more would ever start it again)
        down = c2.status in ("failed", "cancelled") and not c2.params.get("live_yield")   # (replay 11: a 2D killed
        oom = "out of memory" in err2                                                    # for memory read as waiting)
        t.why("class2d", f"{c2.name} has classified all {last:,} particles: again when more come"
              + (f" (it {'was killed for lack of memory' if oom else c2.status}: started again then)" if down else ""))
        return
    if not t.act("class2d"):
        t.why("class2d", None, pending=f"start continuous 2D on {n:,} particles")
        return
    if hold:
        t.why("class2d", f"{n:,} particles ready, but the particle filter (with rules) is {t.st['gate']['state']}")
        return
    if _is_live(c2) and c2.status in ("failed", "cancelled", "finished") and c2.params.get("particles") == ex.id:
        # the same continuous job again (▶ on a stopped one, a new collection after it ended, a crash): it goes on
        # from its last round's classes and counts
        down = _mem_down(t, "Class2D")
        if down:
            t.why("class2d", f"{c2.name} starts again once there is memory for it: {down}")
            return
        fails = _retry(t, "class2d", c2)
        if fails is None:
            t.why("class2d", None)
            return
        with t.acting("class2d") as ok:
            if ok and not _queue_live_round(t.p, c2, ("error",), **want, live_regate=False,
                                            **_share_params(t.p, c2, "class2d")):
                return
        if not ok:
            t.why("class2d", None, pending=f"start {c2.name} again")
            return
        t.confirm("class2d", c2)                 # (a Stop pressed since act(): it is not started)
        t.set("class2d", fails=fails or None)
        t.note(f"2D classes: {c2.name} started again - it goes on from its round {_round_of(t.p, c2) or 0}")
        t.why("class2d", f"{c2.name} queued")
        return
    down = _mem_down(t, "Class2D")
    if down:
        t.why("class2d", f"a new 2D job waits for memory: {down}")
        return
    over = dict(o["settings"], stream=True)
    _can_make(t.p, "Class2D", c2, over, o.get("lane"))
    seed = {}                                    # a re-extraction of the extraction c2 classified: from c2's classes
    if c2 is not None and _is_live(c2) and ex.params.get("live_reextract_of") and \
            int(ex.params["live_reextract_of"]) == int(c2.params.get("particles") or 0) and c2.find("classes.mrcs"):
        seed = dict(live_start_classes=c2.id)
    new = _make(t.p, "Class2D", c2, over, o.get("lane"), params=dict(
        live=True, live_extracted=n, **want, **seed, **_share_params(t.p, c2, "class2d", new=True)), particles=ex.id)
    t.use("class2d", new)
    t.note(f"2D classes: {new.name} queued - continuous: round after round on {ex.name}'s particles as they come "
           f"({n:,} now)" + (f"; its first round starts from {c2.name}'s classes" if seed else "")
           + (f"; the first on {n:,} particles, fewer than {int(o['min_particles']):,}: {early}"
              if early and first < int(o["min_particles"]) else ""))
    t.why("class2d", f"{new.name} queued")


def _held_by_movies(t, c2: Job, wait) -> str:
    """Why a queued continuous 2D waits when the session's own movie jobs hold every slot of its GPU (one GPU of 24 GB:
    3 session jobs, gpu_share / _fits): it runs when one ends - at the latest when the collection is over."""
    if not wait:
        return ""
    share = int(c2.params.get("jobs_per_gpu") or 0)
    held = [j for j in (t.job(k) for k in MOVIE_STAGES) if j is not None and j.status == "running"
            and j.params.get("run_gpus")]
    if not share or len(held) < share or len({int(g) for j in held for g in j.params["run_gpus"]}) != 1:
        return ""
    return (f" - the session's movie jobs ({', '.join(f'{j.id:03d}' for j in held)}) hold the {share} slots of this "
            f"GPU (the most its memory holds); 2D goes on when one ends, at the latest when the collection is over")


def _regate_2d(t: _Tick, c2: Job, lv: dict, g: Job | None, ex: Job) -> bool:
    """A continuous Class2D whose process was started before the micrograph gate was given to it (code that does not
    read live_gate: its live summary never names the gate it applies, live.gate), REGATE_S after it was given, while
    particles of micrographs the gate now leaves out are extracted: stopped between rounds (waiting / paused) and started
    again as itself from its last round's classes (_class2d_live's restart, as after a crash), once - its next rounds
    leave those particles out. True when stopped now."""
    if g is None or c2.status != "running" or lv.get("state") not in ("waiting", "paused") or \
            c2.params.get("live_regate") or not _local(c2) or int(lv.get("gate") or 0) == g.id:
        return False
    given = float(c2.params.get("live_gate_at") or 0)
    if int(c2.params.get("live_gate") or 0) != g.id or not given or time.time() - given < REGATE_S or \
            float(c2.params.get("run_started") or 0) > given:
        return False
    pk = t.p.job(int(ex.params["picks"])) if str(ex.params.get("picks") or "").isdigit() else None
    mc = _stage_job(t.p, t.st["motion"])
    if not gate_numbers(t.p, g, mc, pk, ex).get("extracted_rejected"):
        return False                             # (nothing extracted that the gate leaves out: its rounds are right)
    from .scheduler import stop
    t.p.set_params(c2, live_regate=True)
    try:
        stop(t.p, c2)
    except (ValueError, PermissionError) as e:
        t.p.set_params(c2, live_regate=False)
        t.note(f"Micrograph gate: {c2.name} could not be started again to take it ({e})")
        return False
    t.note(f"Micrograph gate: {c2.name} is started again between rounds so that its rounds leave out the particles of "
           "micrographs the gate leaves out (its process was started before the gate existed); its classes stay")
    return True


def _release_round(t, j, mem):
    # A setting change while looking up the waiter must win over this tick.
    from .scheduler import stop
    with _locked(t.p):
        if t.d["gpu_yield"] and not load(t.p)["gpu_yield"]:
            return False
        try:
            t.p.set_params(j, live_yield=True, live_yield_mem=mem, _when=("running",))
            stop(t.p, j)
        except (ValueError, PermissionError):
            return False
    return True


def _yield_to(t, c2: Job, lv: dict, stages=MOVIE_STAGES + ("refine",)) -> Job | None:
    """A job of the session (a movie stage's: MotionCtf, Pick, Extract; or the continuous refinement with a round to
    run) refused a GPU slot that the running continuous job c2 (2D, or the refinement) holds while it waits between
    rounds: that job (c2 then stops and is queued again behind it), else None. On one 24 GB GPU the session runs 3 jobs
    (gpu_share); with the Extract stopped and started again, 2D took its slot, the Extract waited for it and 2D for new
    particles - for ever (an acceptance run). With two GPUs left to the session (the others held by other
    projects' jobs) the waiting refinement held one and 2D sat queued for it: they take turns."""
    if c2.status != "running" or lv.get("state") not in ("waiting", "paused") or not _local(c2):
        return None                               # (on a cluster lane: the node's GPU, not one of this machine's)
    # Keep the 0.4.1 turns between movie stages, 2D and refinement. Only the
    # additional waiters (including template reconstruction) are opt-in.
    extended = t.d["gpu_yield"]
    mj = t.mem_for                                # the chain or reconstruction cannot start yet
    if not extended and mj is not None and mj.type == "Reconstruct":
        mj = None
    if mj is not None and mj.id != c2.id and (mj.id, "memory") not in t.made_room:   # (_oom_wait): one job between
        t.made_room.add((mj.id, "memory"))        # rounds stops for it per tick (replay 10: 2D's 2.2 GB process
        return mj                                 # beside the chain in a 10 GB limit)
    mine = {int(g) for g in (c2.params.get("run_gpus") or [])}
    if not mine:
        return None
    for k in stages:
        if not extended and k == "reconstruct":
            continue
        j = t.job(k)
        if j is None or j.id == c2.id or j.status != "queued" or not t.p.summary_of(j).get("gpu_wait"):
            continue
        want = str(j.params.get("gpus") or "auto")
        try:
            gs = {int(x) for x in want.split(",")} if want.replace(",", "").isdigit() else None
        except ValueError:
            gs = None
        if gs is None:
            from .scheduler import queue_gpus
            try:
                gs = set(queue_gpus())
            except Exception:                    # noqa: BLE001 - nvidia-smi missing: no GPU to share
                gs = set()
        if gs & mine and j.id not in t.made_room:   # (one job stopped for it per tick: 2D and the refinement on two
            t.made_room.add(j.id)                     # GPUs, both waiting, both stopped for one Motion job)
            return j
    return _gpu_waiter(t, [t.job("abinitio"), _full_extract(t)], mine) if extended else None


def _input_of(project: Project, c2: Job) -> Job | None:
    """The Extract job a 2D job classifies (itself or through a selection)."""
    try:
        src = project.job(int(c2.params.get("particles")))
    except (KeyError, ValueError, LookupError, TypeError):
        return None
    return src if src.type == "Extract" else project.ancestor(src, ("Extract",))


def _on_extract(project: Project, c2: Job, ex: Job) -> bool:
    """A 2D job classifies the particles of this Extract job (itself, or a selection of it: a batch round)."""
    try:
        src = project.job(int(c2.params.get("particles")))
    except (KeyError, ValueError, LookupError, TypeError):
        return False
    if src.id == ex.id:
        return True
    a = project.ancestor(src, ("Extract",))
    return a is not None and a.id == ex.id


def _round_of(project: Project, j: Job | None) -> int | None:
    """The round of a live Class2D's classes now (its summary), None for a job of one run."""
    if j is None or not _is_live(j):
        return None
    return int(project.summary_of(j).get("round") or 0) or None


def _t_select(t: _Tick):
    """The rule on every finished round (once per round: a round no class of which passes is not looked at again);
    rule hand (and negative stain): a Select job waiting for the user's choice (_select_by_hand)."""
    c2, sel = t.job("class2d"), t.job("select")
    s = t.st["select"]
    if s["state"] != "running":
        return
    from .pipeline import is_stain
    hand = s["options"]["rule"] == "hand" or (c2 is not None and is_stain(t.p, c2))
    if not hand and sel is not None and sel.status == "waiting" and sel.params.get("live_hand") and (
            not sel.params.get("live_ask") or sel.params.get("live_ask_rule") not in (None, s["options"]["rule"])):
        _cancel_waiting(t, sel, f"the rule is {s['options']['rule']} now")
        if sel.params.get("live_ask"):
            t.set("select", checked=None, asked=None)
        sel = t.job("select")
    rnd = _round_of(t.p, c2)                          # a continuous 2D job: each of its rounds, as it runs
    if c2 is None or (c2.status != "finished" and not (rnd and c2.status == "running")):
        if sel is None:
            t.why("select", "waiting for a finished 2D round")
        elif hand and sel.status == "waiting":
            t.why("select", f"waiting for your choice of classes in {sel.name}")
        return
    if hand:
        return _select_by_hand(t, c2, sel, rnd)
    key = f"{c2.id}:{rnd}" if rnd else c2.id
    if sel is not None and sel.status == "waiting" and sel.params.get("live_ask"):
        if int(sel.params.get("source") or 0) == c2.id:     # the rule could not choose: your choice is waited for
            mine = _user_select(t, c2, sel)
            if mine is not None:                 # (made on the 2D page instead: that is the choice)
                _cancel_waiting(t, sel, f"you chose {c2.name}'s classes in {mine.name}")
                t.use("select", mine)
                t.note(f"Select classes: your choice {mine.name} "
                       f"({int(t.p.summary_of(mine).get('particles') or 0):,} particles)")
                t.why("select", None)
                return
            t.why("select", f"{sel.params['live_ask']} - choose the classes to keep in {sel.name}", stall=True)
            return
        _cancel_waiting(t, sel, f"the 2D stage has {c2.name} now")
        t.set("select", asked=None)
        sel = t.job("select")
    if sel is not None and sel.status == "finished" and sel.params.get("source") == c2.id \
            and sel.params.get("source_round") == rnd and not s.get("redo"):   # (redo: the review asked for it again)
        if s.get("stall"):                       # (chosen: no longer waiting for you)
            t.why("select", None)
        return
    last = _no_more_rounds(t, c2)              # no 2D round will come after this one: too few classes asks you
    if s.get("checked") == key and not (last and s.get("asked") != key):
        return
    if not t.act("select"):
        t.why("select", None, pending=f"select the classes of {c2.name}")
        return
    from .jobs import select_classes
    from .project import class_table
    o = s["options"]
    sc = t.p.summary_of(c2)
    rows = sc.get("table") or class_table(sc)      # Class2D: "table" (cls, particles, res_a); 3D: class_table
    tot = sum(int(r.get("particles") or 0) for r in rows) or 1
    res = lambda r: float(r.get("res_a") or r.get("resolution_a") or 99)
    stain = False
    dropped: list = []                           # classes the detector position check took out
    if o["rule"] == "auto":
        from .autoselect import auto_classes
        try:
            a_ = auto_classes(t.p, c2)
            keep = a_["classes"]
            for w in a_.get("warnings") or ():
                t.note(f"Select classes: {w}")
        except ValueError:
            keep = []
        rule = "auto (resolution + contrast)"
    else:
        keep = [int(r["cls"]) for r in rows if res(r) <= o["max_res_a"]
                and int(r.get("particles") or 0) / tot >= o["min_share"]]
        rule = f"{o['max_res_a']:g} A or better, at least {o['min_share'] * 100:g} %" + (" (negative stain)" if stain else "")
        if keep:                                 # a class at one detector position is a defect line / spot the picker
            from .autoselect import detector_classes          # picked along (EMPIAR-10345: rows of dots at 9-10 A):
            try:                                 # the automatic rule leaves it out
                det = detector_classes(t.p, c2)
            except (OSError, ValueError, KeyError) as e:
                t.note(f"Select classes: detector position check skipped ({e!r})")
                det = {}
            dropped = sorted(set(keep) & set(det))
            for k in dropped:
                t.note(f"Select classes: class {k} of {c2.name} left out - {det[k]['message']}")
            keep = [k for k in keep if k not in det]
            rule += ", classes at one detector position out" if det else ""
    need = _ab_min_classes(t)
    if s.get("redo"):                            # (looked at again once: livereview)
        t.set("select", redo=None)
    if not keep or (last and len(keep) < need):
        best = min((res(r) for r in rows if int(r.get("particles") or 0) / tot >= o["min_share"]
                    and int(r["cls"]) not in dropped), default=None)     # (not a detector artefact's resolution)
        t.set("select", checked=key)
        msg = (f"no class of {c2.name}" + (f" round {rnd}" if rnd else "") + f" passes ({rule}" if not keep else
               f"the rule kept {len(keep)} of {len(rows)} classes of {c2.name}" + (f" round {rnd}" if rnd else "")
               + f", fewer than the {need} ab initio needs ({rule}") + (f"; best {best:.1f} Å" if best else "") + ")"
        if dropped:
            msg += (f"; {len(dropped)} class{'es' if len(dropped) > 1 else ''} that passed "
                    f"({', '.join(map(str, dropped))}) left out as detector artefacts: their particles lie on one "
                    "detector row, column or spot")
        nyq = 2 * float(sc.get("apix") or 0)         # the classes' own Nyquist: a limit finer than it never passes
        if o["rule"] != "auto" and nyq > o["max_res_a"]:
            msg += (f" - the classes' pixel is {nyq / 2:.2f} Å (Nyquist {nyq:.1f} Å), so no class can reach "
                    f"{o['max_res_a']:g} Å: set the limit coarser than {nyq:.1f} Å, or the rule to auto")
        if last and o["rule"] == "resolution" and _unattended_auto(t):
            # unattended (the Live page's switch: nobody will choose): the resolution rule's dead end gets the
            # session's one retry with the automatic rule, as a flagged selection does with the review gate on (livereview). Asked
            # instead, the session waited for a choice no one gave: a public 200-movie apoferritin collection
            # (prospective panel) ended without a map at best class 10.5 A; with the automatic rule 2.57 A
            t.note(f"Select classes: {msg} - unattended: the classes are chosen again with the automatic rule, once")
            t.why("select", None)
            return
        if last and o["rule"] == "auto" and _unattended_used(t):
            msg += (" - unattended: the one automatic retry was already used (the automatic rule chose too few "
                    "classes too); a choice of classes is needed")
        if last:                                 # nothing more will come: the choice is yours (the rule is not
            t.set("select", asked=key)           # loosened into an automatic one: class choices stay the user's)
            _ask_classes(t, c2, rnd, msg, rule=o["rule"])
            return
        t.note(f"Select classes: {msg}")
        t.why("select", msg + " - the next 2D round is looked at")
        return
    from .autoselect import small_selection_warning     # few particles kept: the picks / picker are likely wrong -
    kept = sum(int(r.get("particles") or 0) for r in rows if int(r["cls"]) in set(keep))     # in the summary the
    small = small_selection_warning(t.p, c2, kept, tot,                                      # Select finishes with
                                    rule="automatic rule" if o["rule"] == "auto" else "resolution rule")
    new = select_classes(t.p, c2, keep, label=f"live_of{c2.id:03d}" + (f"r{rnd}" if rnd else ""),
                         note=f"live rule: {rule}" + (f" (round {rnd})" if rnd else ""), warnings=[small] if small else ())
    if rnd:
        t.p.update_params(new, source_round=rnd)
    t.use("select", new)
    t.set("select", checked=None)
    t.why("select", None)
    t.note(f"Select classes: {len(keep)} of {len(rows)} classes of {c2.name}" + (f" round {rnd}" if rnd else "")
           + f" ({t.p.summary_of(new)['particles']:,} particles)")
    if small:
        t.note(f"Select classes: {small}")


def _unattended_auto(t: _Tick) -> bool:
    """The review switch is unattended and the session's one automatic retry is unused (livereview): it is used now -
    the select stage's rule becomes auto (recorded in live.json review.auto_retried and the stage options) and the
    same round is looked at again on the next tick. False: attended, or the retry was used already."""
    from . import livereview
    used = [False]

    def change(r, d):
        s = d["stages"]["select"]                    # (as written now: a user's choice made during the tick wins)
        if (r["unattended"] and not r["auto_retried"] and s.get("state") == "running"
                and (s.get("options") or {}).get("rule") == "resolution"):
            r["auto_retried"] = True
            s["options"]["rule"] = "auto"
            s.pop("checked", None)
            event(d, "Select classes: no class passes the resolution rule at the last 2D round - unattended: the "
                     "automatic rule chooses them, once")
            used[0] = True
    livereview._write(t.p, change)
    if used[0]:
        now = load(t.p)["stages"]["select"]
        t.st["select"].clear()
        t.st["select"].update(now)
        t.put["select"].pop("checked", None)       # (this round is looked at again, with the new rule)
    return used[0]


def _unattended_used(t: _Tick) -> bool:
    """The review switch is unattended and its one automatic retry has been used (livereview)."""
    from . import livereview
    rv = livereview.of(load(t.p))
    return bool(rv["unattended"] and rv["auto_retried"])


def _cancel_waiting(t: _Tick, sel: Job, why: str):
    """The session's Select job waiting for the user's choice, no longer wanted (another rule, another 2D job, a choice
    made elsewhere): cancelled - the stage's selection is its last finished one again (_selection)."""
    from .scheduler import cancel
    try:
        cancel(t.p, sel)
    except ValueError:                           # (chosen meanwhile: it stays)
        return
    t.note(f"Select classes: {sel.name} cancelled ({why})")


def _ab_min_classes(t: _Tick) -> int:
    """The classes a selection must hold for the ab initio stage's InitialModel: abinitio.MIN_START_CLASSES from 2D
    classes (start auto / classes); 1 when its settings start from the particles, or when the ab initio stage does not
    run."""
    a = t.st["abinitio"]
    st = a["options"].get("settings") or {}
    if a["state"] != "running" or str(st.get("start") or "auto").lower() == "particles":
        return 1
    from .abinitio import MIN_START_CLASSES
    return MIN_START_CLASSES


def _no_more_rounds(t: _Tick, c2: Job | None) -> bool:
    """No 2D round will come after c2's newest: the collection is over, the 2D stage's job (on the extract stage's job)
    has finished and every particle extracted was in its last round."""
    if c2 is None or c2.status != "finished" or not _collection_over(t):
        return False
    ex = t.job("extract")
    if ex is None or not _on_extract(t.p, c2, ex):
        return ex is None
    sc = t.p.summary_of(c2)
    done = int((sc.get("live") or {}).get("extracted") or c2.params.get("live_extracted") or sc.get("particles") or 0)
    return _so_far(t.p, ex)[1] <= done


def _ask_classes(t: _Tick, c2: Job, rnd: int | None, reason: str, rule: str | None = None) -> Job:
    """A Select of c2's classes waiting for your choice (mode wait), made because the session cannot choose: the select
    rule kept too few classes for ab initio in the last 2D round there will be, or ab initio refused the selection
    (jobs.TooFewClasses). The reason (param live_ask) is the select card's stall until you choose; ab initio and refine
    then take your choice; the stage does not wait for a next round that cannot come."""
    lab = f"live_of{c2.id:03d}" + (f"r{rnd}" if rnd else "")
    new = t.p.new_job("Select", dict(source=c2.id, waiting=True, mode="wait", live_hand=True, live_ask=reason,
                                     **({"live_ask_rule": rule} if rule else {}), note=(
        f"choose the classes to keep (Live session, {c2.name}" + (f" round {rnd}" if rnd else "") + f"): {reason}"),
        **({"source_round": rnd} if rnd else {})), [c2], lab)
    t.p.set_status(new, "waiting", dict(waiting=f"choose the classes of {c2.name} to keep: {reason}"))
    t.use("select", new)
    t.why("select", f"{reason} - choose the classes to keep in {new.name}", stall=True)
    t.note(f"Select classes: {reason} - {new.name} waits for your choice of {c2.name}'s classes")
    return new


def _select_by_hand(t: _Tick, c2: Job, sel: Job | None, rnd: int | None):
    """Rule hand (and negative stain - stain.py: neither rule separates stain classes): each finished 2D round gets a
    Select job waiting for the user's choice (status waiting; chosen on the 2D page, or on its own page), one at a time:
    while it waits no other is made, and the card says when a newer round is there (the gallery shows the newest
    round; a choice is refused when a round ends while it is made: scheduler.complete_select). Once chosen, the next
    waiting one comes from the next round. A Select of these classes the user made on the 2D page is taken as the
    choice (a waiting one of the session then cancelled). Ab initio and refine take the newest finished selection."""
    from .pipeline import is_stain
    stain = is_stain(t.p, c2)
    tag = "negative stain: " if stain else ""
    if sel is not None and sel.status == "waiting" and sel.params.get("live_hand") and sel.params.get("source") != c2.id:
        _cancel_waiting(t, sel, f"the 2D stage has {c2.name} now")
        sel = t.job("select")
    mine = _user_select(t, c2, sel)
    if mine is not None:                         # chosen on the 2D page itself: that is the choice
        if sel is not None and sel.status == "waiting" and sel.params.get("live_hand"):
            _cancel_waiting(t, sel, f"you chose {c2.name}'s classes in {mine.name}")
        t.use("select", mine)
        t.note(f"Select classes: your choice {mine.name} ({int(t.p.summary_of(mine).get('particles') or 0):,} particles)")
        sel = mine
    if sel is not None and sel.status == "waiting":
        r0 = sel.params.get("source_round")
        t.why("select", f"{tag}waiting for your choice of {c2.name}'s classes in {sel.name}"
              + (f" (made at round {r0}; round {rnd} is done since - the gallery shows the newest)" if rnd and r0
                 and int(r0) != rnd else "") + (f": {sel.params['live_ask']}" if sel.params.get("live_ask") else ""),
              stall=bool(sel.params.get("live_ask")) or _no_more_rounds(t, c2))   # (nothing else will come)
        return
    if sel is not None and sel.status == "finished" and sel.params.get("source") == c2.id and \
            (not rnd or int(sel.params.get("source_round") or 0) >= rnd):
        carried = sel.params.get("carried_from")
        carry = t.st["select"]["options"].get("carry", True)
        own = _own_choice(t.p, sel) if carried else sel
        r_own = own.params.get("chosen_round") or own.params.get("source_round")    # (a moved choice: where you chose)
        t.why("select", f"{sel.name}: " + (f"your choice of round {r_own or '?'} ({own.name[:3]}) carried" if carried
                                            else _moved_text(sel) or "your choice")
              + (f" to round {sel.params.get('source_round')}" if rnd and carried else
                 f" from round {sel.params.get('source_round')}" if rnd and not _moved_text(sel) else "")
              + ((" - the next round gets it too (Carry my choice on); change it on the gallery" if carry else
                  " - a new choice is asked for when the next round is done")
                 if _is_live(c2) and c2.status == "running" else ""))
        return
    if not t.act("select"):
        t.why("select", None, pending=f"ask for your choice of {c2.name}'s classes")
        return
    lab = f"live_of{c2.id:03d}" + (f"r{rnd}" if rnd else "")
    base = _choice_before(t, c2, sel) if rnd and t.st["select"]["options"].get("carry", True) else None
    if base is not None:                         # your last choice, carried to this round's classes
        keep, how = carry_choice(t.p, base, c2)
        if keep:
            from .jobs import select_classes
            own = _own_choice(t.p, base)
            r0 = own.params.get("chosen_round") or own.params.get("source_round")
            new = select_classes(t.p, c2, keep, label=lab, note=(
                f"your choice of {t.p.job(own.params['source']).name} round {r0 or '?'} ({own.name}) carried to "
                f"round {rnd}: {how}"))
            t.p.update_params(new, source_round=rnd, live_hand=True, carried_from=base.id,
                              carried_round=int(r0 or 0), carried_how=how)
            t.use("select", new)
            t.set("select", checked=None)
            n = int(t.p.summary_of(new).get("particles") or 0)
            K = len(t.p.summary_of(c2).get("table") or []) or len(keep)
            t.why("select", f"{tag}round {rnd}: your choice of round {r0 or '?'} ({own.name[:3]}) carried forward ({len(keep)} of {K} "
                            f"classes, {n:,} particles) - change it on this page (Select classes: the gallery)")
            t.note(f"Select classes: {tag}{c2.name} round {rnd} - your choice of round {r0 or '?'} ({own.name}) carried forward: "
                   f"{len(keep)} of {K} classes, {n:,} particles ({how})")
            return
        t.note(f"Select classes: your choice of round {base.params.get('source_round') or '?'} keeps no class of round "
               f"{rnd} ({how}) - choose again")
    new = t.p.new_job("Select", dict(source=c2.id, waiting=True, mode="wait", live_hand=True, note=(
        f"choose the classes to keep (Live session, {c2.name}" + (f" round {rnd}" if rnd else "") + ")"),
        **({"source_round": rnd} if rnd else {})), [c2], lab)
    t.p.set_status(new, "waiting", dict(waiting=f"choose the classes of {c2.name} to keep"))
    t.use("select", new)
    t.set("select", checked=None)
    t.why("select", f"{tag}choose the classes of {c2.name}" + (f" (round {rnd})" if rnd else "") + f" in {new.name}")
    t.note(f"Select classes: {tag}{new.name} waits for your choice of {c2.name}'s classes" + (f" (round {rnd})" if rnd
                                                                                              else ""))


CARRY_MIN_SHARED = 10      # a class of the new round with fewer particles of the previous choice's round than this
                           # follows the class it started from (same number: init_from) instead of the vote


def carry_on(project: Project, c2: Job) -> bool | None:
    """The Live session's carry option (select stage: Carry my choice) when c2 is its 2D stage's job; None for a
    Class2D of no session."""
    try:
        d = load(project)
        if int(d["stages"]["class2d"].get("job") or 0) != c2.id:
            return None
        return bool(d["stages"]["select"]["options"].get("carry", True))
    except Exception:                            # noqa: BLE001 - no session
        return None


def _moved_text(sel: Job) -> str:
    """How a choice made on an older round's gallery was moved to the newest round (scheduler.complete_select), or ""."""
    pr = sel.params
    if not pr.get("moved_to_round"):
        return ""
    return (f"your choice of round {pr.get('chosen_round')} (classes {pr.get('chosen_classes')}) moved to round "
            f"{pr['moved_to_round']} by its particles: classes {pr.get('moved_classes') or pr.get('classes')} - check "
            "them on the gallery")


def _own_choice(project: Project, sel: Job) -> Job:
    """The Select you made yourself that a carried one goes back to (carried_from, followed back): "your choice of
    round 1 (011)", not of the round before, which was itself carried."""
    seen = set()
    while sel.params.get("carried_from") and sel.id not in seen:
        seen.add(sel.id)
        try:
            sel = project.job(int(sel.params["carried_from"]))
        except (KeyError, ValueError, LookupError):
            break
    return sel


def _choice_before(t: _Tick, c2: Job, sel: Job | None) -> Job | None:
    """The user's last choice of classes to carry to c2's newest round: the select stage's finished Select of c2 (yours
    or one carried from yours) of an earlier round, or of the 2D job whose classes started c2 (a re-extraction:
    live_start_classes). None for a rule's selection (resolution / auto) or with no choice yet."""
    if sel is None or sel.status != "finished" or sel.params.get("rejected_of"):
        return None
    src = int(sel.params.get("source") or 0)
    if src != c2.id and src != int(c2.params.get("live_start_classes") or 0):
        return None
    lab = str(sel.label or "")
    if lab.startswith("live_of") and not sel.params.get("live_hand"):
        return None                              # (a rule's: resolution / auto)
    if src == c2.id and int(sel.params.get("source_round") or 0) >= int(_round_of(t.p, c2) or 0):
        return None
    return sel if sel.params.get("classes") else None


def carry_choice(project: Project, base: Job, c2: Job) -> tuple[list[int], str]:
    """The classes of c2's newest round that carry a choice (base: a Select of an earlier round, or of another 2D job
    on the same picks) forward, and how. Each class is judged by its particles that were in base's round: kept when
    more of them were in base's kept classes than in its left-out ones (base's "particles" / "rejected" tables; uids
    are the same across extractions of the same picks). A class with fewer than CARRY_MIN_SHARED such particles (new
    particles only) follows the class of the same number in base's round when base is of c2 itself (each round starts
    from the last one's classes, class k from class k), else it is left out. Never a rule: the user's own choice,
    moved to the new round's numbers.

    The voters are the particles of YOUR choice (base followed back through carried_from: _own_choice), not of the
    carried selection of the round before: a carry keeps a whole class where most of its voters were kept, minority
    included, and voting with that selection next round counted the minority as kept - the kept set only grew, round
    by round (EMPIAR-10097 in Live: 17 of 50 classes chosen became all 50 and 100 % of the particles by round 4)."""
    import numpy as np
    voters = _own_choice(project, base)
    f = os.path.join(voters.data_path, "moved_voters.npz")
    if voters.params.get("moved_to_round") and os.path.exists(f):
        with np.load(f) as z:                    # a choice made on an older round and moved (scheduler.complete_select):
            kept, rej = np.asarray(z["kept"]), np.asarray(z["rejected"])    # the particles you judged, not the move's
    else:
        kept = np.asarray(project.selected_uids(voters))
        try:
            rej = np.asarray(project.selected_uids(voters, rejected=True))
        except Exception:                        # noqa: BLE001 - a Select without the rejected table
            rej = np.zeros(0, kept.dtype)
    before = {int(k) for k in (base.params.get("classes") or [])}
    same_job = int(base.params.get("source") or 0) == c2.id
    return vote_classes(project, c2, kept, rej, before if same_job else set())


def vote_classes(project: Project, c2: Job, kept, rej, lineage_classes=frozenset()) -> tuple[list[int], str]:
    """The classes (1-based) of c2's newest round kept by a choice given as particles: kept uids, left-out uids. A
    class is kept when more of its particles were kept than left out; one with fewer than CARRY_MIN_SHARED of them
    (new particles only) is kept when its number is in lineage_classes (it started from that class)."""
    import numpy as np
    t = project.table(c2, "particles").read(["uid", "cls"])
    uid, cls = np.asarray(t["uid"]), np.asarray(t["cls"], np.int64)
    K = len(project.summary_of(c2).get("table") or []) or (int(cls.max()) + 1 if len(cls) else 0)
    ink, inr = np.isin(uid, kept), np.isin(uid, rej)
    keep, voted, lineage = [], 0, 0
    for k in range(K):
        m = cls == k
        a, b = int((ink & m).sum()), int((inr & m).sum())
        if a + b >= CARRY_MIN_SHARED:
            voted += 1
            if a > b:
                keep.append(k + 1)
        elif (k + 1) in lineage_classes:
            lineage += 1
            keep.append(k + 1)
    how = (f"{voted} classes by their particles in the earlier choice (kept where most were kept)"
           + (f", {lineage} by the class they started from" if lineage else ""))
    return keep, how


def _user_select(t: _Tick, c2: Job, sel: Job | None) -> Job | None:
    """A finished Select of c2's classes the user made on the 2D page (not the left-out output of one, not a session
    rule's) newer than the stage's selection, or None."""
    rows = t.jobs[(t.jobs["type"] == "Select") & (t.jobs["status"] == "finished")]
    for r in rows.sort_values("id", ascending=False).itertuples():
        if sel is not None and int(r.id) <= sel.id:
            break
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if int(pr.get("source") or 0) == c2.id and not pr.get("rejected_of") and not pr.get("mapscore") and \
                not str(r.label or "").startswith("live_of") and pr.get("classes"):
            return t.p.job(int(r.id))
    return None


def _selection(t: _Tick) -> Job | None:
    """The selection ab initio and refine take: the select stage's job when it has finished, else the one before it
    (a Select waiting for the user's choice never holds them back - they go on with the last choice)."""
    sel = t.job("select")
    if sel is not None and sel.status == "finished":
        return sel
    try:
        prev = t.p.job(t.st["select"]["prev"]) if t.st["select"].get("prev") else None
    except (KeyError, ValueError, LookupError):
        prev = None
    return prev if prev is not None and prev.status == "finished" else None


CHOICE_DROP = 0.10         # a class choice of yours that leaves out this share of the last refinement round's particles
                           # starts a round of its own, whatever the selection's size (_choice_changed)
_choice_cache: dict = {}


def _choice_changed(project: Project, sel: Job | None, last_id) -> bool:
    """sel is a class choice the user made since the refinement's last round (theirs - not a rule's, not carried from
    the choice that round had) that leaves out at least CHOICE_DROP of that round's particles: junk classes taken out.
    Waiting for a selection of grow x the last round's particles instead, a smaller, cleaner
    choice would never reach the refinement (not even after the collection: the last round needs more particles than the one before),
    and the final map kept the classes the user had left out."""
    if sel is None or sel.type == "Reconstruct" or not last_id or sel.id == int(last_id) or sel.status != "finished":
        return False
    own = _own_choice(project, sel)
    if own.params.get("rejected_of") or (str(own.label or "").startswith("live_of") and not own.params.get("live_hand")):
        return False                             # (a rule's selection: resolution / auto)
    try:
        last = project.job(int(last_id))
    except (KeyError, ValueError, LookupError):
        return False
    if _own_choice(project, last).id == own.id:
        return False                             # (the same choice, carried to a later round)
    key = (project.root, sel.id, int(last_id))
    if key not in _choice_cache:
        import numpy as np
        try:
            a = np.asarray(project.selected_uids(last))
            b = np.asarray(project.selected_uids(sel))
        except Exception:                        # noqa: BLE001 - a selection without its table: no change seen
            return False
        _choice_cache[key] = bool(len(a)) and bool(len(b)) and float(1.0 - np.isin(a, b).mean()) >= CHOICE_DROP
    return _choice_cache[key]


def _ab_selection(ab: Job):
    """The Select job an InitialModel job was made on (its class2d input given a Select job is stored as the
    Class2D job + select)."""
    return ab.params.get("select") or ab.params.get("class2d")


def _collection_over(t: _Tick) -> bool:
    """No new movie for the import stage's end_after_s, and none being written: the microscope has stopped."""
    imp = t.job("import")
    if imp is None:
        return False
    with t.p._db() as c:
        last = c.execute("SELECT MAX(added) FROM movies WHERE import_job=?", (imp.id,)).fetchone()[0]
    if last is None or _folder.get(t.p.root, {}).get("growing"):
        return False
    return time.time() - float(last) >= float(t.st["import"]["options"]["end_after_s"])


MIN_FINAL = 2000


def _final_selection(t: _Tick, sel: Job | None) -> bool:
    """sel is the selection of the last 2D round there will be: the collection is over, the 2D stage's job has
    finished (a continuous one: after its last round) and sel was made from it (from that last round)."""
    if sel is not None and sel.type == "Reconstruct":
        ex = t.job("extract")
        return bool(ex and ex.status == "finished" and _collection_over(t) and
                    t.st["reconstruct"]["job"] == sel.id and sel.params.get("live_extracted", 0) >= _so_far(t.p, ex)[1])
    c2 = t.job("class2d")
    if sel is None or c2 is None or c2.status != "finished" or sel.params.get("source") != c2.id \
            or not _collection_over(t):
        return False
    rnd = _round_of(t.p, c2)
    return not rnd or sel.params.get("source_round") == rnd


def _below_need(t: _Tick, stage: str, sel: Job, n: int, need: int) -> bool:
    """n < need, unless the collection is over and sel is the last 2D round's selection with at least the stage's
    min_final particles: then the first run starts on what there is (a short collection never reached
    min_particles, and ab initio / refinement waited for ever: 10,595 of 50,000 selected)."""
    if n >= need:
        return False
    floor = int(t.st[stage]["options"].get("min_final", MIN_FINAL) or 0)
    return not (floor and n >= floor and _final_selection(t, sel))


def _sel_eta(t: _Tick, sel: Job | None, need: int) -> float | None:
    """Rough time until a selection holds `need` particles: the extraction's rate x the share the last round kept."""
    ex, c2 = t.job("extract"), t.job("class2d")
    rate = _rate(t.p, ex)
    if not rate or sel is None or c2 is None:
        return None
    of = int(t.p.summary_of(c2).get("particles") or 0)
    kept = int(t.p.summary_of(sel).get("particles") or 0)
    if not of or not kept:
        return None
    return max(0.0, (need - kept) / (rate * kept / of))


def _t_abinitio(t: _Tick):
    """Ab initio once, from the newest selection (one that failed on this selection is not made again)."""
    sel, ab = _selection(t), t.job("abinitio")
    s = t.st["abinitio"]
    if s["state"] != "running":
        return
    if ab is not None and ab.status == "finished" and not _start_unusable(t, ab, sel):
        t.why("abinitio", None)
        return
    if _busy(ab):
        _share_queued(t, "abinitio", ab, "three_d")
        t.why("abinitio", f"{ab.name} {ab.status}")
        return
    asking = t.job("select")
    if asking is not None and asking.status == "waiting" and asking.params.get("live_ask"):
        t.why("abinitio", f"waiting for your choice of classes in {asking.name} ({asking.params['live_ask']})",
              stall=True)
        return
    if sel is None:
        t.why("abinitio", "waiting for a 2D selection")
        return
    fails = None
    if ab is not None and ab.status == "failed" and _ab_selection(ab) == sel.id:
        err = t.p.summary_of(ab).get("error") or ""
        if _transient(err) or _disk_full(err):   # (killed, out of memory, particle stacks written again while it read
            fails = _retry(t, "abinitio", ab)    # them, a full disk: on the same selection again, MAX_RETRIES in a row)
            if fails is None:
                t.why("abinitio", None)
                return
    if ab is not None and ab.status == "failed" and _ab_selection(ab) == sel.id and fails is None:
        if t.st["abinitio"].get("failed_noted") != ab.id:      # (said once in the events: a failure the next
            t.set("abinitio", failed_noted=ab.id)              # selection's job recovered from left no trace there)
            t.note(f"Ab initio: {ab.name} failed ({str(t.p.summary_of(ab).get('error') or '')[:160]}) - again on the "
                   "next selection")
        t.why("abinitio", f"{ab.name} failed on {sel.name}: again on the next selection"
              + (" - none will come (the collection is over): change the ab initio settings or choose other classes, "
                 "then ▶" if _final_selection(t, sel) else ""), stall=_final_selection(t, sel))
        return
    if t.st["abinitio"].get("refused") == sel.id:
        t.why("abinitio", t.st["abinitio"].get("refused_why") or f"{sel.name} was refused", stall=True)
        return
    n = int(t.p.summary_of(sel).get("particles") or 0)
    need = int(s["options"]["min_particles"])
    if _below_need(t, "abinitio", sel, n, need):
        if _final_selection(t, sel):
            t.why("abinitio", f"the collection is over and {sel.name} holds {n:,} particles, fewer than min_final "
                              f"{int(s['options'].get('min_final', MIN_FINAL) or 0):,}: lower min_final ('At the end, "
                              f"from') to start on them, or choose more classes", stall=True)
            return
        t.why("abinitio", f"waiting for a selection of {need:,} particles ({sel.name}: {n:,})", _sel_eta(t, sel, need))
        return
    down = _mem_down(t, "InitialModel")
    if down:
        t.why("abinitio", f"waits for memory: {down} - then an ab initio map on {sel.name} ({n:,} particles)")
        return
    if not t.act("abinitio"):
        t.why("abinitio", None, pending=f"start an ab initio map on {sel.name} ({n:,} particles)")
        return
    from .jobs import TooFewClasses
    try:
        new = _make(t.p, "InitialModel", ab, s["options"]["settings"], s["options"].get("lane"),
                    params=_share_params(t.p, ab, "three_d", new=True), class2d=sel.id)
    except TooFewClasses as e:                   # (the InitialModel refuses it when made: your choice is asked for)
        return _refused(t, sel, str(e))
    t.use("abinitio", new)
    if fails is not None:                        # (a retry: the count goes on with the new job)
        t.set("abinitio", fails=fails or None)
        t.note(f"Ab initio: {ab.name} failed ({str(t.p.summary_of(ab).get('error') or '')[:120]}) - {new.name} on "
               "the same selection" + (f", retry {fails} of {MAX_RETRIES}" if fails else " (disk space again)"))
    t.note(f"Ab initio: {new.name} queued on {n:,} particles")
    t.why("abinitio", f"{new.name} queued")


def _refused(t: _Tick, sel: Job, err: str):
    """The InitialModel refused the stage's selection (jobs.TooFewClasses: fewer classes than ab initio starts from):
    a Select of the same 2D classes waits for your choice (as the select stage's when its rule keeps too few), the card
    says why; the refused selection is not tried again."""
    reason = f"ab initio refused {sel.name}: {err}"
    t.set("abinitio", refused=sel.id, refused_why=reason)
    t.note(f"Ab initio: {reason}")
    src = int(sel.params.get("source") or 0) if sel.type == "Select" else 0
    c2 = t.p.job(src) if src else None
    if c2 is None or c2.type != "Class2D" or t.st["select"]["state"] != "running":
        t.why("abinitio", reason, stall=True)
        return
    short = f"{sel.name} keeps {len(sel.params.get('classes') or [])} classes, fewer than ab initio starts from"
    new = _ask_classes(t, c2, _round_of(t.p, c2), short)
    t.why("abinitio", f"waiting for your choice of classes in {new.name} ({short})", stall=True)


def _start_unusable(t: _Tick, ab: Job, sel: Job | None) -> bool:
    """Ab initio runs once; again only when the refinement could not start from it: the refine stage's job from this
    ab initio map failed before it finished a single round (its first round raised: e.g. the map or poses unusable), and
    a newer selection is there to make it from. A refinement that ran but came out poor does not count: it goes on
    with more particles (the symmetry is the user's: never changed or looked for here)."""
    rf = t.job("refine")
    if rf is None or rf.status != "failed" or rf.params.get("reference") != ab.id or sel is None:
        return False
    if (t.p.summary_of(rf).get("live") or {}).get("rounds") or t.p.summary_of(rf).get("resolution_a"):
        return False
    err = t.p.summary_of(rf).get("error") or ""
    if _transient(err) or _disk_full(err):    # (killed, out of memory, a full disk: not the map's fault - a 844k
        return False                          # refinement killed by a memory limit read as "could not refine from"
                                              # the map, a new ab initio)
    if _ab_selection(ab) == sel.id:
        return False
    if t.st["abinitio"].get("redo") != rf.id:
        t.set("abinitio", redo=rf.id)
        t.note(f"Ab initio: {rf.name} could not refine from {ab.name}'s map - a new ab initio on {sel.name}")
    return True


def _reextract(t: _Tick, sel: Job, box_a: float) -> Job:
    """A full-size extraction of the selection's particles (the Extract stage's job's picks and settings at the
    micrographs' pixel size, in a box of box_a), queued: the refinement runs once it has finished. It runs where the
    Extract stage's job runs (else on the refine stage's lane): queued without one it ran on the dashboard machine,
    reading the micrographs and picks through its mount of the cluster's disk."""
    ex = t.job("extract")
    if ex is None:
        raise ValueError("re-extraction needs the Extract stage's job")
    from .pipeline import box_inputs
    from .scheduler import queue_job
    keep = {k: ex.params[k] for k in ("particle_a", "dtype", "dark", "box_res_a", "gpus") if k in ex.params}
    raw = int(round(float(box_a) / box_inputs(t.p, t.p.job(ex.params["picks"]), defocus=False)["mic_apix"]))   # px (Extract snaps it)
    lane = ex.params.get("lane") or t.st["refine"]["options"].get("lane") or None
    return queue_job(t.p, "Extract", dict(picks=ex.params["picks"]),
                     dict(keep, raw_box=raw, box_px=0, select=sel.id),
                     label=f"live_full_of{sel.id:03d}", lane=lane,
                     params=dict(live_snapshot=True, gpu_busy_ok=bool(ex.params.get("gpu_busy_ok")),
                                 **_share_params(t.p, ex, "three_d", new=True)))


def _tm_result(t: _Tick, field: str) -> Job | None:
    """A finished snapshot of this extraction at this picker's poses. Never seed from a replaced stream."""
    j = _stage_job(t.p, {"job": t.st["reconstruct"].get(field)})
    if j and j.status == "finished" and j.params.get("particles") == t.st["extract"]["job"] and \
            j.params.get("poses") == t.st["pick"]["job"]:
        return j
    return None


def _t_reconstruct(t: _Tick):
    k = "reconstruct"
    s, j = t.st[k], t.job(k)
    pk, ex = t.job("pick"), t.job("extract")
    if not pk or pk.type != "TemplateMatch" or not ex or ex.params.get("picks") != pk.id:
        t.why(k, "waiting for TemplateMatch and an extraction of its picks")
        return
    if s.get("source") != ex.id:
        # Re-extracting after a threshold change or changing picker starts a new cohort.
        # A previous refinement can have different uids, box size and even symmetry.
        if s.get("source"):
            if j is not None and _busy(j):
                _retire(t.p, j.id, any_job=True)
            if t.st["refine"].get("job"):
                _retire(t.p, t.st["refine"]["job"])
            t.set("refine", job=None, best=None, prev=None, why=None, pending=None)
            t.set(k, job=None, best=None, latest=None, prev=None, since=None)
            j = None
        t.set(k, source=ex.id)
    done = _tm_result(t, "job")
    if done:
        best = _tm_result(t, "best")
        r, rb = _res(t.p, done), _res(t.p, best)
        t.set(k, latest=done.id)
        if not rb or (r and r <= rb):
            t.set(k, best=done.id)
    if s["state"] != "running":
        return
    if j and j.status == "cancelled" and _user_stopped(t.p, j, s):
        t.set(k, state="paused", auto_paused=True)
        t.why(k, f"{j.name} was stopped on its page. Press ▶ to continue.")
        return
    if _busy(j):
        _share_queued(t, k, j, "reconstruct")
        t.why(k, f"{j.name} {j.status}")
        return
    o = s["options"]
    n = _so_far(t.p, ex)[1]
    settings = dict(sym=(o["sym"].strip() or pk.params.get("sym") or "C1").upper(), min_fit=o["min_fit"],
                    pose_defocus=o["pose_defocus"])
    same = j and j.params.get("particles") == ex.id and j.params.get("poses") == pk.id
    last = int(j.params.get("live_extracted") or 0) if same and j.status != "cancelled" else 0
    retry = same and j.status == "failed"
    fails = 0
    if retry and not s.get("once") and not any(j.params.get(key) != v for key, v in settings.items()):
        if n == last:
            fails = _retry(t, k, j)
            if fails is None:
                t.why(k, s.get("gave_up"))
                return
        else:
            retry = False                        # new particles: use the normal cadence
    if retry:
        last = 0
    now = time.time()
    if not n or n <= last:
        t.why(k, f"waiting for new particles ({n:,} extracted)")
        return
    if not s.get("since"):
        t.set(k, since=now)
    start = j.params.get("live_at") if same else None
    wait = o["every_s"] - (now - (start or s["since"])) if o["every_s"] else None
    final = ex.status == "finished" and _collection_over(t)
    if n - last < o["step"] and (wait is None or wait > 0) and not final and not retry and not s.get("once"):
        t.why(k, f"next map at {last + o['step']:,} particles ({n:,} extracted)", wait)
        return
    if not t.act(k):
        t.why(k, None, pending=f"reconstruct {n:,} particles at template poses")
        return
    down = _mem_down(t, "Reconstruct")
    if down:
        # No queued job can request a slot yet. Use the previous snapshot to
        # identify the stage, keeping a recovering movie chain first.
        if j is not None and t.mem_for is None and not _chain_down(t):
            t.mem_for = j
        t.why(k, f"Reconstruction waits for memory: {down}")
        return
    # (Automatic on the card: later rounds where the first one ran - its automatic lane; a lane chosen there wins)
    lane = (j.params.get("lane") if j is not None and not o["lane"] and _cluster_forms() else None) or o["lane"]
    new = _make(t.p, "Reconstruct", None, settings, lane, particles=ex.id, poses=pk.id,
                params=dict(live_snapshot=True, live_extracted=n, live_at=now,
                            **_share_params(t.p, None, "reconstruct", new=True)))
    t.set(k, since=None)
    t.use(k, new)
    if fails:                                    # another job, but the same failed snapshot
        t.set(k, fails=fails)
    t.note(f"Reconstruct: {new.name} queued on {n:,} extracted particles at {pk.name}'s poses")
    t.why(k, f"{new.name} queued")


def _t_refine(t: _Tick):
    """Refine the newest selection again when it has grown: the first from the ab initio job's poses and map, later
    ones from the best refinement's; particles without a pose there (selected since) search first (search_new), so
    the particles that arrived since count too. reextract_box_a: on a full-size re-extraction."""
    # A Reconstruct's particle table is the frozen set of uids passing min_fit. particle_source
    # reads just those images from Extract, even while that extraction continues to grow.
    template = t.d.get("route") == "template"
    sel, ab = (_tm_result(t, "latest"), _tm_result(t, "best")) if template else (_selection(t), t.job("abinitio"))
    rf = t.job("refine")
    s = t.st["refine"]
    _keep_best(t, rf)
    if s["state"] != "running":
        return
    if rf is not None and rf.status == "cancelled" and _user_stopped(t.p, rf, s):
        t.set("refine", state="paused", auto_paused=True)
        t.note(f"Refine: {rf.name} was stopped on its page - the stage is paused (▶ to go on)")
        return
    cont = _continuous(t, "refine", rf) and (rf is None or rf.type == "Refine3D")
    if cont and _is_live(rf) and rf.status in ("running", "queued"):
        return _refine_live(t, sel, rf)
    if cont and _is_live(rf) and rf.status == "failed" and rf.type == "Refine3D" and (
            not _local(rf) or _transient(t.p.summary_of(rf).get("error") or "")
            or _disk_full(t.p.summary_of(rf).get("error"))):
        # a continuous refinement on a cluster lane whose cluster job ended under it (a node lost, its time limit), or on
        # this machine after a failure that may not happen again (out of memory: after the collection it gets the whole
        # card, _share_params): the same job again - one new submission - going on from its best round
        # (jobs._live_refine3d), not a new one. Else a local one would wait for a next selection that, the
        # collection over, never comes (the 24-movie replay's first refinement, out of memory at a third of the card)
        down = _mem_down(t, rf.type)
        if down and not _disk_full(t.p.summary_of(rf).get("error")):
            t.why("refine", f"{rf.name} starts again once there is memory for it: {down}")
            return
        fails = _retry(t, "refine", rf)
        if fails is None and _disk_full(t.p.summary_of(rf).get("error")):
            t.why("refine", None)                # (waits for disk space: the card's stall says so - not a new job)
            return
        if fails is not None:
            with t.acting("refine") as ok:       # (as 2D: a Pause since the tick read the file is not undone)
                if ok:
                    t.p.set_params(rf, live_end=False, live_paused=False, **_share_params(t.p, rf, "three_d"))
                    t.p.set_status(t.p.job(rf.id), "queued", {k: v for k, v in t.p.summary_of(rf).items()
                                                              if k not in ("error", "hint")})
            if not ok:
                t.why("refine", None, pending=f"start {rf.name} again")
                return
            t.confirm("refine", rf)              # (a Stop pressed since act(): it is not started)
            t.set("refine", fails=fails or None)
            rd = (t.p.summary_of(rf).get("live") or {}).get("best_round")
            t.note(f"Refine: {rf.name} started again" + (f" - it goes on from its best round {rd}" if rd else ""))
            return _refine_live(t, sel, t.p.job(rf.id))
    if cont and _is_live(rf) and rf.status == "cancelled" and (template or rf.params.get("live_yield")):
        return _yielded_refine(t, sel, rf)
    if cont and _adoptable_refine(t, rf, sel, ab):
        return _adopt_refine(t, rf, sel, ab)
    if _busy(rf):
        _share_queued(t, "refine", rf, "three_d")
        t.why("refine", f"{rf.name} {rf.status}")
        return
    o = s["options"]
    lattice = _helical_lattice(dict(rf.params if rf is not None else {}, **(o.get("settings") or {})))
    if not lattice and (ab is None or ab.status != "finished"):
        t.why("refine", "waiting for a reconstructed map" if template else "waiting for the ab initio map")
        return
    if sel is None:
        t.why("refine", "waiting for a 2D selection")
        return
    if rf is not None and rf.status == "failed" and _rf_sel(rf) == sel.id:
        last = _final_selection(t, sel)
        t.why("refine", f"{rf.name} failed on {sel.name}: again on the next selection"
              + (" - none will come (the collection is over): see its error, change the refine settings, then ▶"
                 if last else ""), stall=last)
        return
    if rf is not None and _rf_sel(rf) == sel.id:
        t.why("refine", f"{rf.name} has {sel.name}: " + ("waiting for the next reconstruction" if template else
                                                         "again when a larger selection comes"))
        return
    n = int(t.p.summary_of(sel).get("particles") or 0)
    done = rf is not None and rf.status == "finished"
    last = int((rf.params.get("live_round") or {}).get("n") or rf.params.get("live_particles")
               or t.p.summary_of(rf).get("particles") or 0) if done else 0
    need = max(int(o["min_particles"]), math.ceil(o["grow"] * last) if last else 0)
    c2 = t.job("class2d")
    final = done and n > last and _collection_over(t) and c2 is not None and c2.status == "finished" \
        and sel.params.get("source") == c2.id         # the last 2D round's selection, after the collection
    if done and _choice_changed(t.p, sel, _rf_sel(rf)) and n >= int(o.get("min_final", MIN_FINAL) or 0):
        final = True                                  # (your new class choice: refined whatever its size)
    if not final and n < need and (done or _below_need(t, "refine", sel, n, need)):
        if not done and _final_selection(t, sel):     # (the first refinement: no larger selection will come)
            t.why("refine", f"the collection is over and {sel.name} holds {n:,} particles, fewer than min_final "
                            f"{int(o.get('min_final', MIN_FINAL) or 0):,}: lower min_final ('At the end, from') to "
                            "refine them", stall=True)
            return
        t.why("refine", f"waiting for a selection of {need:,} particles ({sel.name}: {n:,})", _sel_eta(t, sel, need))
        return
    down = _mem_down(t, rf.type if rf is not None else "Refine3D")
    if down:
        t.why("refine", f"waits for memory: {down} - then a refinement of {sel.name} ({n:,} particles)")
        return
    if not t.act("refine"):
        t.why("refine", None, pending=f"refine {sel.name} ({n:,} particles)")
        return
    typ = rf.type if rf is not None else "Refine3D"
    _can_make(t.p, typ, rf, o["settings"], o.get("lane"))
    parts = _reextract(t, sel, o["reextract_box_a"]) if o["reextract_box_a"] > 0 else sel
    prev = rf if done and rf.params.get("live_select") else None      # a refinement this session made
    extra = {}
    if prev is not None:                         # the best round's map and poses; the particles selected since have
        best = s.get("best")                     # none: they search first (search_new)
        poses = ref = best if best and _res(t.p, t.p.job(best)) else prev.id
        extra = dict(search_new=True)
        if lattice:                              # a lattice start again would throw those poses away
            extra["helical_start"] = "map"
    elif lattice:                                # helical, from the lattice on a cylinder: no map, no poses (the
        poses, ref, extra = "none", None, {}     # continuous job's later rounds go on from its map: jobs._live_refine3d)
    else:                                        # the ab initio job's poses (particles it did not see search first)
        poses = ref = ab.id
        extra = dict(search_new=True) if _ab_selection(ab) != sel.id else {}
    if template:
        extra["sym"] = o["settings"].get("sym") or ab.params.get("sym") or "C1"
    if typ == "Refine3D":
        inputs = dict(particles=parts.id, poses=poses, reference=ref)
    else:                                        # a HeteroRefine chosen by the user: its references, these particles
        from .jobs import registry
        inputs = {i.name: rf.params.get(i.name) for i in registry()[typ].inputs}
        inputs["particles"] = parts.id
        extra = {}
    live = {}
    if cont and typ == "Refine3D":               # one job that refines again as the selection grows (_refine_live)
        extra = dict(extra, search_new=True)
        live = dict(live=True, live_round=dict(select=sel.id, particles=parts.id, n=n, t=time.time()))
        if template:
            live["live_tm_extract"] = sel.params["particles"]
    new = _make(t.p, typ, rf, dict(o["settings"], **extra), o.get("lane"),
                params=dict(live_select=sel.id, live_particles=n, **live,
                            **_share_params(t.p, rf, "three_d", new=True,
                                            pending_map=bool(live) and template and not _final_selection(t, sel))), **inputs)
    t.use("refine", new)
    if live and template:
        t.note(f"Refine: {new.name} is continuous. Later rounds start from its best refinement so far.")
    elif live:
        t.note(f"Refine: {new.name} is continuous - a new round of the same job each time the selection has grown "
               f"x {o['grow']:g}, from its best map and poses")
    t.note(f"Refine: {new.name} queued on {n:,} particles" + (f" ({parts.name}, full size)" if parts is not sel else "")
           + (f" - from {t.p.job(poses).name}'s poses, the particles selected since searching first"
              if extra and poses != "none" else "")
           + (" - from the helical lattice (no ab initio map needed)" if poses == "none" else ""))
    t.why("refine", f"{new.name} queued")


def _adoptable_refine(t: _Tick, rf: Job | None, sel: Job | None, ab: Job | None) -> bool:
    """The refine stage's job is a Refine3D the user made for it (⚙ on the card: a new job from the continuous one's
    settings - another symmetry, say), queued, not the session's: it is to become the continuous refinement."""
    return (rf is not None and rf.type == "Refine3D" and rf.status == "queued" and not _is_live(rf)
            and not rf.params.get("live_select") and sel is not None and sel.status == "finished"
            and (_adopt_start(t, ab) is not None or _helical_lattice(rf.params)))


def _adopt_start(t: _Tick, ab: Job | None) -> Job | None:
    """The map and poses a refinement adopted for the stage starts from: the best refinement, else the continuous
    one it replaced (running or stopped, its best round's results its own: a continuous job is never "finished"
    while the session runs, so `best` has none), else the finished ab initio job."""
    st = t.st["refine"]
    for jid in (st.get("best"), st.get("replaced")):
        try:
            j = t.p.job(jid) if jid else None
        except (KeyError, ValueError, LookupError):
            j = None
        if j is not None and j.status in ("finished", "cancelled", "running") and \
                t.p.summary_of(j).get("resolution_a"):
            return j
    return ab if ab is not None and ab.status == "finished" else None


def _adopt_refine(t: _Tick, rf: Job, sel: Job, ab: Job | None):
    """A Refine3D made by the user for the refine stage becomes its continuous refinement with the user's settings, on
    the NEWEST selection, from the best round's map and poses (else the ab initio job's). Run as
    made, the form would carry the old job's inputs, so a symmetry changed with ⚙ refined round 1's selection from the ab
    initio map, once, before the session went on. A symmetry other than the start's: Refine3D's align_symmetry turns
    the start map and poses into the group's frame and every reconstruction is symmetrised; the halves are the start
    job's (each half from its own half map)."""
    o = t.st["refine"]["options"]
    if not t.act("refine"):
        t.why("refine", None, pending=f"make {rf.name} the continuous refinement on {sel.name}")
        return
    start = _adopt_start(t, ab)
    lattice = start is None and _helical_lattice(rf.params)      # (helical from the lattice: no map, no poses)
    n = int(t.p.summary_of(sel).get("particles") or 0)
    parts = _reextract(t, sel, o["reextract_box_a"]) if o["reextract_box_a"] > 0 else sel
    from .jobs import registry
    other = {i.name: rf.params.get(i.name) for i in registry()["Refine3D"].inputs
             if i.name not in ("particles", "poses", "reference")}            # (its masks and other inputs, as made)
    new = _make(t.p, "Refine3D", rf, dict(search_new=True), o.get("lane"),
                params=dict(live_select=sel.id, live_particles=n, live=True,
                            live_round=dict(select=sel.id, particles=parts.id, n=n, t=time.time()),
                            **_share_params(t.p, rf, "three_d", new=True,
                                            pending_map=sel.type == "Reconstruct" and not _final_selection(t, sel))),
                particles=parts.id, poses="none" if lattice else start.id, reference=None if lattice else start.id,
                **other)
    _retire(t.p, rf.id, any_job=True)            # (the user's job as made: cancelled, its settings live on in new)
    t.use("refine", new)
    from .symalign import applied_sym
    sym = new.params.get("sym") or "C1"
    t.note(f"Refine: your {rf.name} becomes the continuous refinement {new.name} ({sym}) on the newest selection "
           f"{sel.name} ({n:,} particles), "
           + ("from the helical lattice" if lattice else f"from {start.name}'s map and poses"
              + (f" (turned into the {sym} frame, reconstructions symmetrised)" if str(sym).upper() !=
                 applied_sym(t.p, start) else "")))
    t.why("refine", f"{new.name} queued")


def _helical_lattice(settings: dict) -> bool:
    """A helical refinement that starts from the lattice (or a featureless cylinder) on its segments' priors: it needs
    neither the ab initio map nor poses (jobs._helical_start)."""
    return float(settings.get("helical_rise_a") or 0) > 0 and \
        str(settings.get("helical_start") or "").strip().lower() in ("lattice", "cylinder")


def _rf_sel(rf: Job) -> int | None:
    """The selection a refinement (its last round, for a continuous one) was given."""
    return (rf.params.get("live_round") or {}).get("select") or rf.params.get("live_select")


def _final_map_failed(t: _Tick) -> bool:
    """End on the last successful round without presenting it as the final selection."""
    if t.d.get("route") != "template" or t.st["reconstruct"].get("job") not in t.terminal:
        return False
    ex, failed = t.job("extract"), t.job("reconstruct")
    return bool(ex and ex.status == "finished" and failed and failed.status == "failed" and
                failed.params.get("live_extracted") == _so_far(t.p, ex)[1] and _collection_over(t))


def _refine_target(t: _Tick, sel: Job | None, lr: dict):
    """A last selection can end refinement without qualifying for a new round.
    A smaller automatic choice keeps the best result. A new hand choice can still earn a round."""
    o = t.st["refine"]["options"]
    n = int(t.p.summary_of(sel).get("particles") or 0) if sel is not None else 0
    last = int(lr.get("n") or 0)
    need = max(int(o["min_particles"]), math.ceil(o["grow"] * last))
    new = sel is not None and sel.id != lr.get("select")
    changed = new and n >= int(o.get("min_final", MIN_FINAL) or 0) and _choice_changed(t.p, sel, lr.get("select"))
    template = t.d.get("route") == "template"
    over = _final_selection(t, sel)
    due = new and (n >= need or changed or (over and (template or n > last)))
    if not template and sel is not None and (not new or due):
        # A selection handed in directly (e.g. on a cluster lane) has no Class2D round to match.
        c2 = t.job("class2d")
        if c2 is not None and sel.params.get("source") != c2.id:
            over = c2.status == "finished" and _collection_over(t)
    return n, need, changed, due, over


def _refine_live(t: _Tick, sel: Job | None, rf: Job):
    """Continuous refinement: one Refine3D job (live) that runs a round each time it is given a selection (params
    live_round {select, particles, n}): the newest selection once it holds grow x the particles of the last round's
    (or any growth on the final selection), on a full-size re-extraction of it with reextract_box_a. The job
    starts each round from its best round's map, half maps and poses; particles selected since search first
    (search_new), each with a half set fixed by its uid; a worse round does not replace the best. The session only
    hands over the selections and the end (live_end) and keeps the pause in step."""
    s = t.st["refine"]
    o = s["options"]
    lr = rf.params.get("live_round") or {}
    template = t.d.get("route") == "template"
    n, need, changed, due, end = _refine_target(t, sel, lr)
    upd = {}
    why = None
    if sel is not None and sel.id != lr.get("select"):
        if not due:
            why = f"next round at a selection of {need:,} particles ({sel.name}: {n:,})"
        elif down := _chain_down(t):
            end = False                           # hand over the final round before signalling the end
            why = f"next round on {sel.name} ({n:,} particles) waits for memory: {down}"
        elif not t.act("refine"):
            t.why("refine", None, pending=f"a round of {rf.name} on {sel.name} ({n:,} particles)")
            return
        else:
            _can_make(t.p, rf.type, rf, o["settings"], o.get("lane"))
            parts = _reextract(t, sel, o["reextract_box_a"]) if o["reextract_box_a"] > 0 else sel
            upd["live_round"] = lr = dict(select=sel.id, particles=parts.id, n=n, t=time.time())
            t.note(f"Refine: {rf.name} - a new round on {sel.name} ({n:,} particles"
                   + (f", {parts.name} at full size" if parts is not sel else "")
                   + ("; your new class choice" if changed and n < need else "") + ")")
    end = end or _final_map_failed(t)
    if bool(rf.params.get("live_end")) != end:
        upd["live_end"] = end
    if upd:                                       # (only these keys: the running job's own writes since rf was read -
        t.p.set_params(rf, **upd)                 # its particles after a round - stay; a re-extraction comes between)
    _share_queued(t, "refine", rf, "three_d")      # use this tick's live_end
    lv = t.p.summary_of(rf).get("live") or {}
    hist = lv.get("history") or []                # a round handed over that the job has not done yet (it reads its
    handed = bool(lr.get("select")) and (hist[-1].get("select") if hist else None) != lr.get("select")   # params
    # every LIVE_3D_POLL_S: still "waiting" a tick later) - stopped then, it would wait for the NEXT selection
    stages = MOVIE_STAGES + (("reconstruct",) if template else ("class2d",))
    wj = None if "live_round" in upd or handed else _yield_to(t, rf, lv, stages=stages)
    if t.d["gpu_yield"] and handed and lv.get("state") == "waiting_particles" and _local(rf):
        # No round is computing yet. Its own full-size extraction may need this very slot.
        wj = _gpu_waiter(t, [_full_extract(t)], rf.params.get("run_gpus") or [], local_only=True)
    if wj is not None:                           # between rounds, on the GPU a job of the session waits for
        mem = wj is t.mem_for
        if not _release_round(t, rf, mem):
            return
        target = "the next reconstruction" if mem and wj.type == "Reconstruct" else _wait_name(t, wj)
        t.note(f"Refine: {rf.name} makes room for {target} ("
               + ("waiting for host memory" if mem else "queued for its GPU") + "); it goes on from its best round "
               "when the next round is due")
        t.why("refine", f"{rf.name} made room for {target}: it goes on from its best round when the next round is "
                        "due")
        return
    if rf.status == "queued":
        why = f"{rf.name} queued"
    elif handed and lv.get("state") not in ("refining", "waiting_particles"):    # ("round 2 done: waiting for a
        why = (f"round {int(lv.get('rounds') or 0) + 1} on {int(lr.get('n') or 0):,} particles handed over: it starts "  # larger
               "at the job's next look (seconds)")                                 # selection" beside the note
    elif lv.get("state") == "refining":                                            # of the round just handed)
        why = f"round {lv.get('round')} on {int(lv.get('particles') or 0):,} particles, since {_ago_txt(lv.get('since'))}"
    elif lv.get("state") == "waiting_particles":
        rd = lv.get("round") or int(lv.get("rounds") or 0) + 1      # ("round None waits for the full-size extraction
        why = (f"round {rd} waits: {lv['why']} (micrographs made again with a new gain estimate: the next 2D round's "  # 010",
               "selection has their particles again)" if lv.get("why") else       # with no re-extraction)
               f"round {rd} waits for {lv.get('waiting_for', '')} to finish")
        full = _full_extract(t)
        if full and full.status == "queued" and (wait := t.p.summary_of(full).get("gpu_wait")):
            why += f" ({wait})" + _slot_help(wait)
    elif end:
        why = f"{rf.name} is finishing"
    elif lv.get("rounds") and why is None:
        waiting = "the next reconstruction" if template else "a larger selection"
        why = f"round {lv['rounds']} done {_ago_txt(lv.get('round_t'))}: waiting for {waiting}"
    t.why("refine", why)


def _yielded_refine(t: _Tick, sel: Job | None, rf: Job):
    """A continuous refinement that made room on its GPU between rounds (live_yield): queued again as itself, going on
    from its best round, once a round is due or the worker needs to finish after the collection."""
    lr = rf.params.get("live_round") or {}
    template = t.d.get("route") == "template"
    n, need, _, due, end = _refine_target(t, sel, lr)
    full = _full_extract(t)
    history = (t.p.summary_of(rf).get("live") or {}).get("history") or []
    pending = not history or history[-1].get("select") != lr.get("select")
    if template and pending and sel is not None and sel.id == lr.get("select"):
        due = True                              # stopped before the worker completed its assigned snapshot
    if full and pending:
        if _busy(full):
            t.why("refine", f"waiting for {full.name} ({full.status})")
            return
        due = due or full.status == "finished"     # finish the round already handed over
    if not due and not end and not _final_map_failed(t):
        reason = "waiting for the next reconstruction" if template else f"next round at a selection of {need:,} particles"
        t.why("refine", f"{rf.name}: {reason}" + (f" ({sel.name}: {n:,})" if sel is not None else ""))
        return
    down = _mem_down(t, rf.type)
    if down:
        t.why("refine", f"{rf.name}'s next round waits for memory: {down}")
        return
    with t.acting("refine") as ok:               # (as 2D: a Pause since the tick read the file is not undone)
        if ok and not _queue_live_round(t.p, rf, ("error", "hint"), **_share_params(t.p, rf, "three_d")):
            return
    if not ok:
        t.why("refine", None, pending=f"start {rf.name} again")
        return
    t.confirm("refine", rf)                      # (a Stop pressed since act(): it is not started)
    rd = (t.p.summary_of(rf).get("live") or {}).get("best_round")
    purpose = "for its next round" if due else "to finish"
    t.note(f"Refine: {rf.name} started again {purpose}" + (f" - from its best round {rd}" if rd else ""))
    return _refine_live(t, sel, t.p.job(rf.id))


def _res(project: Project, j: Job | None) -> float | None:
    s = project.summary_of(j) if j is not None and j.status == "finished" else {}
    r = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    return float(r) if r else None


def _keep_best(t: _Tick, rf: Job | None):
    """The best refinement so far (`best`): a later round that came out worse (INX-6: 11.0 A on 35k particles after
    5.1 A on 20k - the restart from the map diverged, the selection kept most junk classes) is noted, and the next
    round starts from the best map, not from the worse one."""
    r = _res(t.p, rf)
    if r is None or t.st["refine"].get("best") == rf.id:
        return
    try:
        best = t.p.job(t.st["refine"]["best"]) if t.st["refine"].get("best") else None
    except (KeyError, ValueError, LookupError):
        best = None
    rb = _res(t.p, best)
    if rb is None or r <= rb:
        t.set("refine", best=rf.id)
    elif t.st["refine"].get("worse") != rf.id:
        t.set("refine", worse=rf.id)
        t.note(f"Refine: {rf.name} came out worse ({r:.2f} Å) than {best.name} ({rb:.2f} Å) - the best map stays "
               f"{best.name}, and the next round starts from it")


def _queue(type_: str, project: Project, settings: dict | None = None, lane: str | None = None, **inputs) -> Job:
    """A new job of the stage's type with the stage's template settings (its "settings" option), on its lane, and
    these inputs."""
    from .scheduler import queue_job
    return queue_job(project, type_, inputs, dict(settings or {}), lane=lane or None)
