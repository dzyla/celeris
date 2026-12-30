# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The session's state: live.json (load / save / its lock / events), the stages, their names, options and help, the
constants the parts share. Part of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager

from .. import flocks as fcntl
from .. import pathmap
from ..project import SET_JOBS, Job, Project

__all__ = ("ALL_STAGES", "Damaged", "_read", "DISK_FULL", "DISK_REFAIL_S", "DISK_RESUME_GB", "event", "FINISH_SETTLE_S", "HELP", "IDLE_RESTARTS",
           "LIVE_JOBS", "LIVE_MOVIE", "load", "_lock", "_locked", "LOW_DISK_GB", "MAX_RETRIES", "MOVIE_STAGES",
           "NAMES", "OPTIONS", "path", "PENDING_TTL_S", "running_stages", "save", "_stage_job",
           "STAGES", "_stages", "STALL_QUEUED_S", "STALL_SILENT_S", "STREAM_STAGES", "TEMPLATE_REFINE",
           "TEMPLATE_STAGES", "_tick_locks", "_ticking", "tick_error", "_tick_errors", "tick_failed", "TRANSIENT", "TYPES",
           "usual_options",)
# (the names this part owns: livesession/__init__.py forwards them)


STREAM_STAGES = ("import", "motion", "micgate", "pick", "extract")
STAGES = STREAM_STAGES + ("gate", "class2d", "select", "abinitio", "refine")
TEMPLATE_STAGES = STREAM_STAGES + ("reconstruct", "refine")
ALL_STAGES = STAGES + ("reconstruct",)
TYPES = {"reconstruct": ("Reconstruct",), "import": ("Import",), "motion": ("MotionCtf",), "micgate": SET_JOBS,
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
    # a new movie is taken in once its size has not changed for stable_s. The end of the collection is the user's
    # Collection finished (control.collection_finished); no new movie for pause_after_s marks the session paused
    # (nothing final: a dewar fill, a grid change, a slow transfer), for end_after_s - the fallback when nobody presses
    # it - over. (With end_after_s 600 as the only end, one 10-min pause would make the small selection of
    # that moment final and ab initio - run once - start on it at min_final instead of min_particles.)
    "import": dict(stable_s=30.0, pause_after_s=600.0, end_after_s=3600.0),
    "motion": dict(free_micrographs=False),         # micfree.auto_free at each tick (free_tick); off by default
    "micgate": {}, "extract": {},
    # more pickers beside the stage's job, their picks merged by best peak into what Extract cuts (mergepicks.py):
    # also = their job ids (Pick / DeepPick on the motion stage's micrographs); merge_rule / merge_min_sources as
    # MergePicks' rule / min_sources
    "pick": dict(also=[], merge_rule="rank", merge_min_sources=1),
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
    "select": dict(rule="resolution", max_res_a=10.0, min_share=0.005, carry=True, relax=True),   # resolution: classes at least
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
        "also": "other Pick / DeepPick jobs on the motion stage's micrographs: they run live beside the stage's picker "
                "and Extract cuts the picks of all of them merged by best peak (a Merge picks job). Empty: one picker",
        "merge_rule": "how picks of different pickers are compared: rank (each pick's percentile within its own "
                      "picker), score (raw scores) or first (the stage's picker wins)",
        "merge_min_sources": "keep a particle only when at least this many pickers found it (1: every pick)",
        "free_micrographs": "delete each motion-corrected micrograph once it has been picked and extracted (and no "
                            "other job may read it), to save disk space; its statistics, previews, picks and particles "
                            "stay. Picking or extracting it again needs a rebuild from its movie (Project > Compute & "
                            "storage). Not while refine re-extracts the selection (reextract_box_a > 0)",
        "pause_after_s": "no new movie for this long (s): the session counts as paused - nothing is made final; "
                         "press Collection finished when the collection is done",
        "end_after_s": "no new movie for this long (s) and Collection finished not pressed: the collection counts as "
                       "over, and 2D and refine run once more on everything (if it has grown since their last run)",
        "min_particles": "particles needed before the first run",
        "first_after_s": "2D: or the first round on what there is once no particle has been extracted for this long "
                         "(s) - the collection paused or ended; 0: only at min_particles (or the collection over)",
        "min_first": "2D: ... if at least this many particles have been extracted",
        "min_final": "the collection over and the last 2D round selected: the first run starts with this many "
                     "particles when min_particles was never reached; 0: with whatever that selection holds",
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
        "relax": "resolution rule: when fewer classes pass than ab initio needs, the limit is relaxed to 15 Å, then "
                 "20 Å, for that round (the event and the Select job say which limit passed)",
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
        "reextract_box_a": "0: refine on the 2D extraction; > 0: re-extract the selection in a box this large (Å) "
                           "for each refinement, at the micrographs' pixel size or, where a refinement would not fit "
                           "the GPU with padding, the finest pixel size that does"}
FINISH_SETTLE_S = 60.0                          # Collection finished pressed: the collection is over once no new movie
                                                # has come for this long (the last movies still being copied are taken)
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
             # as "would fail the same way", which stopped 2D for good) or a kill from outside - retried as a failure
             # in a row; only one with the out-of-memory kill count's evidence is waited for as one (jobs._oom_wait)
             "exit code -9", "ended by a signal (sigkill",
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
from ..scheduler import RESUMABLE              # noqa: E402  (the queue's list, no copy: a Resume button on the card)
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


class Damaged(ValueError):
    """live.json is there but cannot be read, nor its previous copy: nothing is written until it is fixed."""


def _read(p: str) -> dict:
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict) or not isinstance(d.get("stages", {}), dict) or \
            not isinstance(d.get("events", []), list) or not isinstance(d.get("branches", {}) or {}, dict) or \
            any(not isinstance(s, dict) for s in (d.get("stages") or {}).values()) or \
            any(not isinstance(b, dict) for b in (d.get("branches") or {}).values()):
        raise ValueError("not a Live session (its stages are not as written)")
    return d


def load(project: Project) -> dict:
    """The session (live.json; none yet: an empty one). A file that is there but cannot be read (a network file system
    hiccup, a damaged write) is read again, then its previous copy (save keeps live.json.prev) is used - read as empty,
    the next tick wrote an empty session over it: every stage lost its job while their processes ran on, unmanaged.
    Neither readable: Damaged (no tick, no change) with what to do."""
    p = path(project)
    if not os.path.exists(p):
        d = {}
    else:
        err = None
        for i in range(3):
            try:
                d = _read(p)
                break
            except (OSError, ValueError) as e:
                err = e
                time.sleep(0.1 * (i + 1))
        else:
            try:
                d = _read(p + ".prev")           # (one save older - a tick's 10 s at most: its states are kept; a
                d.setdefault("events", []).insert(0, dict(t=time.time(), text=(   # pause written over them would not
                    f"live.json could not be read ({type(err).__name__}: {err}); its previous copy is used (one "  # reach
                    "save older): check each card - a stop or change of the last seconds may need doing again")))  # jobs)
            except (OSError, ValueError):
                raise Damaged(f"the Live session file {p} cannot be read ({type(err).__name__}: {err}) nor its "
                              "previous copy: the session does nothing until it is fixed or moved away (a new "
                              "session then starts empty; the jobs it made stay in the project)") from err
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
    from ..livereview import of as _review_of
    d["review"] = _review_of(d)
    return d


def _stages(d):
    return TEMPLATE_STAGES if d.get("route") == "template" else STAGES


TEMPLATE_REFINE = dict(min_particles=1, min_final=1, grow=1.0)   # the template route's refine stage: from the first
#                                                                  reconstruction on, a round with each new one


def usual_options(d: dict, stage: str) -> dict:
    """A stage's options as a new session of d's route starts with them (a trigger field emptied on its node goes back
    to these: livebranch.set_stage_trigger)."""
    o = dict(OPTIONS.get(stage) or {})
    if stage == "refine" and d.get("route") == "template":
        o.update(TEMPLATE_REFINE)
    return o


def running_stages(project: Project) -> list:
    """The stages of this project's live session that run now (state "running"): the header's Live button glows while
    any does. Reads live.json alone (a small file), never the catalog: it is asked on every queue poll."""
    if not os.path.exists(path(project)):
        return []
    from .. import livesta
    try:
        sta = livesta.kind(project) == livesta.KIND
    except (AttributeError, TypeError, ValueError, OSError):   # (a live.json not a JSON object: load says why)
        sta = False
    if sta:   # (a session of subtomogram averaging: livesta.py)
        return livesta.running_stages(project)
    try:
        d = load(project)
    except (Damaged, AttributeError, TypeError):   # (the Live page says why; the queue's poll goes on)
        return []
    out = [k for k in _stages(d) if d["stages"][k].get("state") == "running"]
    if any(isinstance(b, dict) and b.get("state") == "running" for b in (d.get("branches") or {}).values()):
        out.append("Live nodes")               # (a session of Live nodes only is live too: kept served, ticked)
    return out


def save(project: Project, d: dict):
    p = path(project)
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    if os.path.exists(p):                        # (the copy load falls back on: the last version that was read whole)
        try:
            _read(p)
            prev = f"{p}.prev{os.getpid()}_{threading.get_ident()}"
            shutil.copyfile(p, prev)
            pathmap.replace(prev, p + ".prev")
        except (OSError, ValueError):
            pass
    pathmap.replace(tmp, p)


_lock = threading.Lock()
_tick_locks: dict = {}                          # project root -> threading.Lock (one tick at a time in this process)
_tick_errors: dict = {}                         # project root -> (error, since): every tick of it fails (tick_failed)


def tick_failed(root: str, e: BaseException | None) -> None:
    """A whole tick of the session failed (e), or one went through (None). While ticks fail - live.json cannot be
    written (a full disk, a disk quota, the folder's permissions), the catalog refuses - nothing of the session is
    done or written, and the page said only "not ticking (dashboard restarted? another project open?)"; the error is
    kept here, in this process, for status() (tick_error)."""
    if e is None:
        _tick_errors.pop(root, None)
        return
    msg = f"{type(e).__name__}: {e}"
    old = _tick_errors.get(root)
    _tick_errors[root] = (msg, old[1] if old and old[0] == msg else time.time())


def tick_error(root: str, now: float) -> dict | None:
    """The error every tick of this session ends with now ({text, since_s}), None while ticks go through."""
    v = _tick_errors.get(root)
    return None if v is None else dict(text=v[0], since_s=max(0.0, now - v[1]))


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


def _stage_job(project: Project, s: dict) -> Job | None:
    """A stage's job; None when it has none, or its job was deleted (the card asks for another: a deleted job is never
    queued or resumed again by the session)."""
    try:
        j = project.job(s["job"]) if s.get("job") else None
    except (KeyError, ValueError, LookupError):
        return None
    return None if j is None or j.status == "deleted" else j


MOVIE_STAGES = ("motion", "pick", "extract")
LIVE_MOVIE = ("MotionCtf", "Pick", "DeepPick", "FilamentNet", "TemplateMatch", "Extract")   # movie stages' jobs that run live
                                            # (pipeline._live; a DeepPick / FilamentNet: deeppick._live_loop, a process
                                            # of its own)
LIVE_JOBS = LIVE_MOVIE + ("Class2D", "Refine3D")            # types that run live (param `live`)
