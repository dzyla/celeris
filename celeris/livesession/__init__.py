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
the catalog, what each stage does or waits for (a live job's summary `live`), stalls, errors with the job's log.

The code is in parts, each owning its names (their __all__); this module forwards every name to its part, so
`livesession.tick` and `from .livesession import tick` work as before. A name is set (a test's monkeypatch) on its
part - `livesession.ticker.tick` - which every caller sees; setting it here is refused.
  state     The session's state
  jobs      The session's jobs
  gpus      GPU sharing and turns
  control   What the user changes
  counts    The Live page's numbers
  ticker    The tick
  movies    The movie streams
  replace   A stage's job replaced
  class2d   Continuous 2D classification
  select    Class selection
  refine    Ab initio, refinement (continuous or a job per selection), reconstruction, re-extraction.
  notify    What the session tells the user: it waits for a choice, has ended or failed (banner, browser, webhook).
"""
from __future__ import annotations

import sys
import types

from . import state  # noqa: I001  (first: the others read its constants when they load)
from . import jobs, gpus, control, counts, ticker, movies, replace, class2d, select, refine, notify

PARTS = (state, jobs, gpus, control, counts, ticker, movies, replace, class2d, select, refine, notify)
_OWNER = {n: m for m in PARTS for n in m.__all__}
__all__ = tuple(sorted(n for n in _OWNER if not n.startswith("_")))   # (from .livesession import *: the public names)


def __getattr__(name):
    try:
        return getattr(_OWNER[name], name)
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted({*globals(), *_OWNER})


class _Facade(types.ModuleType):
    def __setattr__(self, name, value):
        if name in _OWNER:
            part = _OWNER[name].__name__.rsplit(".", 1)[1]
            raise AttributeError(f"livesession.{name} belongs to livesession.{part}: set it there")
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Facade
