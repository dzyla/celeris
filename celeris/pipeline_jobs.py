# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Making the movie jobs (Motion, Pick, Extract: settings checks, templates, blob shape votes, box sizes) and
re-centring on the shifts of a 2D / 3D job.
Moved from pipeline.py; celeris.pipeline re-exports every name.
"""
from __future__ import annotations

import json
import math
import os
import threading
import zlib
from contextlib import contextmanager

import numpy as np

from . import picking as pk
from . import pickon
from . import preprocess as pp
from .jobrules import LIVE_BINNED, LIVE_REFINE, TEMPLATE_CLASS_JOBS
from .jobspec import params_of
from .project import PARTICLE_JOBS, Job, Project, has_classes
from .pipeline_settings import (MotionSettings, CTF_MODES, PHASE_PLATE_MODES, ctf_mode, PickSettings, ExtractSettings,
                                optics_of)


# ------------------------------------------------------------------------------------- creating jobs
PER_FRAME_LIKE = 2.5       # motion_job: a dose_total under this (e/A^2) on movies of PER_FRAME_FRAMES frames or
PER_FRAME_FRAMES = 20      # more, under PER_FRAME_MAX a frame, is a dose per frame entered as the total (single-
PER_FRAME_MAX = 0.06       # particle exposures are 30 - 80 e/A^2, frames 0.5 - 1.5; a tilt movie's 2 - 4 e/A^2 in 24
#                            frames: 0.08 - 0.17 a frame, not judged). EER is not judged: its raw frames (hundreds)
#                            are counted before grouping


def _eer(project: Project, movies: Job) -> bool:
    try:
        from .movieio import is_eer
        return any(is_eer(p) for p in project.movies(movies)["path"].head(3))
    except Exception:                                # noqa: BLE001 - (unknown: judged as not EER)
        return False


def motion_refusal(project: Project, movies: Job, s: MotionSettings) -> None:
    """The refusals of a MotionCtf job on these movies that need no lane, nothing made (motion_job, and
    jobs.check_job - api Project.check, MCP check_job -, so a check says what the make says): the settings and the
    total dose a movie needs. The gain file is checked by motion_job alone: a worker lane may see a gain file the
    dashboard does not (check_gain_file, scheduler.queueing_lane). Raises ValueError with the reason."""
    check_motion(s)
    from .moviejobs import import_frames
    if not s.dose_total > 0:                         # single images need no dose; movies do
        nf = import_frames(project, movies)
        if nf != 1:
            raise ValueError("total dose (dose_total) is needed for movies" + (f" ({nf} frames)" if nf else "")
                             + ": 0 is only for single images (micrographs)")
    elif s.dose_total < PER_FRAME_LIKE and not _eer(project, movies) and \
            (nf := import_frames(project, movies)) >= PER_FRAME_FRAMES and s.dose_total / nf < PER_FRAME_MAX:
        raise ValueError(f"dose_total {s.dose_total:g} e/A^2 over {nf} frames ({s.dose_total / nf:.3g} per frame) looks "
                         f"like the dose of one frame: dose_total is the whole exposure - {s.dose_total:g} per frame is "
                         f"{s.dose_total * nf:.4g} e/A^2 in all (the form's per-frame field converts it)")


def motion_job(project: Project, movies: Job, s: MotionSettings, label: str = "") -> Job:
    check_motion(s)                                  # (the order of the refusals as before: settings, gain, dose)
    check_gain_file(project, movies, s.gain)
    motion_refusal(project, movies, s)
    return project.new_job("MotionCtf", dict(params_of(s), movies=movies.id, dose_model=pp.DOSE_MODEL,
                                                exposure_model=pp.EXPOSURE_MODEL,
                                                gain_orient_model=pp.GAIN_ORIENT_MODEL,
                                                gain_defect_model=pp.GAIN_DEFECT_MODEL), [movies],
                           label or f"{s.apix * s.bin:.3g}apx" + ("" if s.patches else "_global"))


def check_gain_file(project: Project, movies, gain: str) -> None:
    """Check the exact gain path at creation when imported movies are present locally. Defer to the run on
    cluster workers, in tutorial projects whose download may still be running, or when movies have yet to arrive."""
    from . import gainest as ge
    from . import pathmap
    from .jobspec import refuse
    g = str(gain or "")
    if not g or g == ge.ESTIMATE or ge.gain_off(g) or project is None or movies is None:
        return
    from .scheduler import queueing_lane
    if queueing_lane() is not None:                  # a worker can see a gain file absent from the dashboard
        return
    from .tutorial import STATE                       # (tutorial.json)
    if os.path.exists(pathmap.native(g)) or os.path.exists(os.path.join(project.root, STATE)):
        return
    try:
        paths = project.movies(movies)["path"].head(3).tolist()
    except Exception:                                # noqa: BLE001 - no movies to judge by: the run checks
        return
    if any(os.path.exists(pathmap.native(str(p))) for p in paths):
        refuse(f"gain reference {g}: no such file - give the gain file's path (\"estimate\" estimates one from the "
               "movies, \"none\" runs without a gain)")


def check_motion(s: MotionSettings, *, legacy_phase=False) -> None:
    """MotionCtf's refusals that read only the settings: at make (motion_job) and on a settings change
    (scheduler._settings_checks, which does not call make)."""
    from .jobspec import refuse
    if not float(s.bin) >= 1:                        # (0: a division by zero on every movie; 0.5: frames are never
        refuse(f"bin {s.bin:g}: Fourier binning is at least 1 (1 keeps the pixel size, 2 halves super-resolution "
               "pixels) - the frames are never upsampled, so a bin under 1 would record a pixel size the "
               "micrographs do not have")             # upsampled, the recorded pixel size would be wrong)
    if str(s.gain or "").strip().lower() != "estimate" and (str(s.gain_base or "").strip()
                                                            or int(s.gain_movies) != MotionSettings.gain_movies):
        refuse("gain_base / gain_movies are read only by gain estimate (gain \"estimate\"): set gain to "
               "estimate, or leave them at their defaults")       # (ignored otherwise, unsaid)
    if int(s.last_frame or 0) > 0 and int(s.first_frame or 0) > int(s.last_frame):   # (failed on every movie)
        refuse(f"first_frame {s.first_frame} is after last_frame {s.last_frame}: no frame would be kept - frames are "
               "numbered from 0; set first_frame below last_frame, or last_frame 0 (through the last frame)")
    if s.ctf not in CTF_MODES:
        raise ValueError(f"ctf {s.ctf!r}: one of {', '.join(CTF_MODES)}")
    if s.ctf != "none":                              # (refused here, not in every micrograph's fit)
        pp.check_ctf_search((s.defocus_min_a, s.defocus_max_a), s.ctf_res_lo_a, s.ctf_res_hi_a)
        from .engine import Optics
        # (phase_shift auto / fit: a phase plate's shift moves the zeros, and auto is decided per movie from its
        #  acquisition metadata - those jobs are judged per micrograph, once the fit has or has no shift)
        why = pp.ctf_unmeasurable(float(s.apix) * float(s.bin), Optics(s.kv, s.cs_mm, s.amp_contrast),
                                  (s.ctf_res_lo_a, s.ctf_res_hi_a), (s.defocus_min_a, s.defocus_max_a)) \
            if s.phase_shift == "off" and s.apix > 0 else ""
        if why:                                      # (every micrograph's fit would be a number set by noise)
            refuse(f"CTF fit at {float(s.apix) * float(s.bin):.2f} A/px (bin {s.bin:g}): {why} - "
                   f"{pp.ctf_unmeasurable_fix(why)}, or set ctf none")
    if s.phase_shift not in PHASE_PLATE_MODES:
        raise ValueError(f"phase_shift {s.phase_shift!r}: one of {', '.join(PHASE_PLATE_MODES)}")
    if s.phase_shift != "off":
        if s.ctf == "none" and s.phase_shift == "fit":
            refuse("phase_shift fit fits the phase shift with the CTF: ctf none fits no CTF (choose ctf fit)")
        pp.check_phase_range((s.phase_min_deg, s.phase_max_deg), legacy=legacy_phase)


def pick_settings_of(params: dict) -> PickSettings:
    """A Pick job's settings from its stored parameters. A setting the job lacks (made before `template_ctf`,
    `blob_shape`, `noise_floor`, `min_score`, `pick_on`, `learned_confirm`) is at its current default: a job going on
    with more micrographs picks them as a new one would (the automatic blob, its floors, CTF-filtered templates)."""
    return PickSettings(**{k: v for k, v in params.items() if k in PickSettings.__dataclass_fields__})


def pick_label(s: PickSettings) -> str:
    if s.filament_width_a > 0:
        return f"fil{s.filament_width_a:g}" + ("" if s.threshold is None else f"_th{s.threshold:g}")
    kind = f"tmpl{int(s.templates):03d}_" if s.templates else "tmplfile" if s.template_file else \
        "log" if s.blob_shape == "log" else "blob"
    return ((f"{kind}{s.diameter_a:g}" if s.diameter_a > 0 else kind.rstrip("_"))
            + ("" if s.threshold is None else f"_th{s.threshold:g}") + ("_dn" if pickon.wanted(vars(s)) else ""))


def pick_on_refusal(s) -> str:
    """Why a Pick job cannot pick on denoised micrographs with these settings ("" when it can)."""
    if not pickon.wanted(vars(s)):
        return ""
    if s.filament_width_a > 0:
        return f"pick_on denoised: {pickon.DENOISED_MODES} only (filaments are traced on the raw micrographs)"
    if membrane_mode(s) != "off":
        return f"pick_on denoised: {pickon.DENOISED_MODES} only (membranes are traced on the raw micrographs)"
    return ""


def check_pick(s: PickSettings) -> None:
    """Pick's settings-only refusals (pick_job; an edit in place of a Pick queued with picks: scheduler)."""
    mem = str(s.membrane or "off").lower()          # (membrane_mode switched these off in the run, unsaid)
    from .jobspec import refuse
    if mem != "off" and s.filament_width_a > 0:
        refuse(f"membrane {mem}: not for filaments (filament_width_a > 0) - set membrane off")
    if mem == "along" and str(s.templates or "").strip() not in ("", "0", "none"):
        refuse("membrane along places the boxes along the membranes instead of blob or template picking: "
               "clear templates, or choose another membrane mode")


MIN_DIAMETER_PX = 3.0      # a particle below 3 micrograph pixels across is no particle the picker can see


def mic_geometry(project: Project, micrographs: Job) -> tuple[float, int]:
    """(pixel size A, shorter side px) of a job's micrographs: one catalog row, else (none yet: a Live session's
    MotionCtf before its first movie) its apix x bin and no size (0)."""
    try:                                         # (the finest sampling and the largest: one odd micrograph never
        with project._db() as c:                 # judges the rest)
            r = c.execute("SELECT MIN(apix), MAX(MIN(ny, nx)), 0 FROM micrographs WHERE job_id=? AND apix > 0",
                          (micrographs.id,)).fetchone()
    except Exception:                            # noqa: BLE001 - (no catalog row to read: the settings say)
        r = None
    if r and r[0] and float(r[0]) > 0:
        return float(r[0]), int(r[1] or 0)
    p = micrographs.params
    try:
        return float(p.get("apix") or 0) * max(float(p.get("bin") or 1), 1.0), 0
    except (TypeError, ValueError):
        return 0.0, 0


def pick_size(s) -> float:
    """The size picking works at: a filament's width (filament_width_a > 0), else the particle's diameter."""
    return float(s.filament_width_a) if float(s.filament_width_a or 0) > 0 else float(s.diameter_a or 0)


def diameter_refusal(project: Project, micrographs: Job, diameter_a: float) -> str | None:
    """A particle size the picker cannot see on these micrographs: below MIN_DIAMETER_PX of their pixels (a size in
    nm or px typed as A on fine sampling). None when it is at least that or not known. (No upper bound: one larger
    than the micrograph picks nothing, which the job says; a 10 x slip still fits a 4k micrograph.)"""
    d = float(diameter_a or 0)
    if not d > 0:
        return None
    apix, _ = mic_geometry(project, micrographs)
    if not apix > 0:
        return None
    if d < MIN_DIAMETER_PX * apix:
        return (f"a particle of {d:g} A is {d / apix:.1f} pixels across on {micrographs.name}'s micrographs "
                f"({apix:.3g} A/px): at least {MIN_DIAMETER_PX * apix:.3g} A - the size is in A (10 nm = 100 A)")
    return None


def pick_job(project: Project, micrographs: Job, s: PickSettings, label: str = "") -> Job:
    """Without a diameter the job waits for the user (status waiting) until one is set (scheduler.change_settings).
    Filaments (filament_width_a > 0): the diameter is the filament width unless given. pick_on denoised: the newest
    finished Denoise job of the micrographs is fixed now (params denoise_job, and an input of the job)."""
    from dataclasses import replace
    check_pick(s)
    if why := diameter_refusal(project, micrographs, pick_size(s)):
        raise ValueError(why)
    if s.filament_width_a > 0 and not s.diameter_a > 0:
        s = replace(s, diameter_a=float(s.filament_width_a))
    s = replace(s, pick_on=pickon.check(s.pick_on))
    why = pick_on_refusal(s)
    if why:
        raise ValueError(why)
    cur = int(s.curate) if str(s.curate).isdigit() else 0
    tmpl = int(s.templates) if str(s.templates).isdigit() else 0
    ins = [micrographs] + ([project.job(tmpl)] if tmpl > 0 else []) + ([project.job(cur)] if cur > 0 else [])
    extra = {}
    if s.pick_on == "denoised":
        extra, den = pickon.fix(project, micrographs, cur or None)
        ins.append(den)
    j = project.new_job("Pick", dict(params_of(s), micrographs=micrographs.id, **extra), ins, label or pick_label(s))
    if not s.diameter_a > 0:
        project.set_status(j, "waiting", dict(waiting="set the particle size (measure it on a micrograph)"))
    return j


_tmpl_cache: dict = {}


def pick_templates(project: Project, s: PickSettings) -> tuple[np.ndarray, float]:
    """Templates of a Pick job (white protein): class averages of a Class2D / Select job, a Generate projections job's
    projections (volproj.template_images), or projections of a map."""
    # (the project and the file's identity too: job numbers repeat across projects, a file may be written again - a
    # job's output too: a job run again under its number writes new class averages)
    path = s.template_file or _template_path(project, s)
    try:
        st = os.stat(path) if path else None
    except OSError:
        st = None
    key = (os.path.realpath(project.root) if project is not None else "", int(s.templates), s.template_file, path,
           (st.st_mtime_ns, st.st_size) if st else None, tuple(s.template_classes), s.n_projections, s.diameter_a)
    with _lock:                                      # (several GPU workers: made once)
        if key in _tmpl_cache:
            return _tmpl_cache[key]
        return _pick_templates(project, s, key)


def _template_path(project: Project, s: PickSettings) -> str | None:
    """The file a Pick job's templates job gives them from (as _pick_templates reads it), None when it has none (then
    _pick_templates says why)."""
    if project is None or not s.templates:
        return None
    try:
        from .jobinputs import map_paths, type_holds
        j = project.job(s.templates)
        if j.type in TEMPLATE_CLASS_JOBS:
            return j.find("selected_classes.mrcs") if j.type == "Select" else j.find("classes.mrcs")
        if "templates" in type_holds(j.type):
            return j.find("projections.mrcs")
        cls = int(s.template_classes[0]) if s.template_classes else (1 if has_classes(j) else 0)
        mp = map_paths(j, cls)
        return mp["masked"] or mp["map"]
    except Exception:                                # noqa: BLE001 - only a cache key: _pick_templates reports it
        return None


def _pick_templates(project: Project, s: PickSettings, key) -> tuple[np.ndarray, float]:
    import mrcfile

    def read(path):
        with mrcfile.open(path, permissive=True) as f:
            return np.array(f.data, np.float32), float(f.voxel_size.x)
    if s.template_file:
        imgs, apix = read(s.template_file)
        if not (np.isfinite(apix) and apix > 0):     # (mrcfile writes 0 unless told: templates resized by it are garbage)
            raise ValueError(f"the template file {os.path.basename(s.template_file)} has no pixel size in its header "
                             f"({apix:g} A/px): set it (e.g. relion_image_handler --angpix, or mrcfile) and pick again")
        if s.template_file.endswith(".mrcs") or imgs.ndim == 2:
            imgs = imgs.reshape(-1, *imgs.shape[-2:])
            if s.template_classes:
                imgs = imgs[np.asarray(s.template_classes, int) - 1]
            out = (imgs, apix)
        else:
            out = pk.templates_from_map(imgs, apix, s.n_projections, wa=s.diameter_a / 20)
        _tmpl_cache.clear()
        _tmpl_cache[key] = out
        return out
    from .jobinputs import type_holds
    j = project.job(s.templates)
    if j.type in TEMPLATE_CLASS_JOBS:
        path = j.find("selected_classes.mrcs") if j.type == "Select" else j.find("classes.mrcs")
        if path is None:
            raise ValueError(f"{j.name} has no class averages")
        imgs, apix = read(path)
        imgs = imgs.reshape(-1, *imgs.shape[-2:])
        if j.type in ("Class2D", "ClassAverages") and s.template_classes:
            imgs = imgs[np.asarray(s.template_classes, int) - 1]
        elif j.type == "Select" and s.template_classes:     # the classification's numbers: rows of its own file
            own = sorted(int(k) for k in j.params.get("classes") or [])
            rows = [own.index(int(k)) for k in s.template_classes if int(k) in own]
            if not rows:
                raise ValueError(f"template_classes {list(s.template_classes)}: none is one of {j.name}'s classes {own}")
            imgs = imgs[rows]
        out = (imgs, apix)
    elif "templates" in type_holds(j.type):       # a Generate projections job (volproj.py): its projections
        from .volproj import template_images
        out = template_images(j, s.template_classes)
    else:
        from .jobinputs import map_paths          # any job that holds a map (the masked one first)
        cls = int(s.template_classes[0]) if s.template_classes else (1 if has_classes(j) else 0)
        mp = map_paths(j, cls)
        path = mp["masked"] or mp["map"]
        if path is None:
            raise ValueError(f"{j.name} has no map for templates")
        vol, apix = read(path)
        out = pk.templates_from_map(vol, apix, s.n_projections, wa=s.diameter_a / 20)
    _tmpl_cache.clear()
    _tmpl_cache[key] = out
    return out


SHAPE_VOTES = 8             # micrographs that choose a Pick job's blob shape


def _chosen_shape(name: str) -> dict | None:
    """The one shape of a job that has chosen, None while its first micrographs still vote (all shapes tried)."""
    return {name: pk.BLOB_SHAPES[name]} if name in pk.BLOB_SHAPES else None


def _vote_shape(project: Project, job: Job, counts: dict):
    """A micrograph's say in the job's blob shape (its picking.shape_choice numbers); after SHAPE_VOTES micrographs the
    shape picking.shape_vote's sums choose stays, in the job's parameters: shape_votes {shape: sum}, shape_voted the
    micrographs counted (scores of different shapes do not pool: dz AP 0.42 mixed per micrograph, 0.49 one shape; T20S
    0.46, 0.54)."""
    with _lock:                                      # (several GPU workers: read, add, write as one step)
        job = project.job(job.id)
        votes, n = pk.shape_vote(job.params.get("shape_votes"), counts), votes_in(job.params) + 1
        if n >= SHAPE_VOTES:
            project.update_params(job, shape_votes=votes, shape_voted=n, blob_shape=max(votes, key=votes.get))
        else:
            project.update_params(job, shape_votes=votes, shape_voted=n)


def votes_in(params: dict) -> int:
    """Micrographs that have had their say in a Pick job's blob shape (shape_voted; jobs voting before it was kept:
    one vote each, the votes' sum)."""
    n = params.get("shape_voted")
    return int(n) if n is not None else int(round(sum((params.get("shape_votes") or {}).values())))


def raw_features(s: PickSettings, img, apix, ctf, optics, xy_a) -> tuple:
    """pick_on denoised: (local_std, local_mean) of the candidates at xy_a measured on the raw micrograph img, prepared
    as pick_candidates' picker prepares it (blob / disk: diameter / 16; LoG: the largest diameter's filter at the
    smallest / 16; templates: diameter / 20 and their 0.6-diameter window) - max_std / max_mean were set on raw
    micrographs (pickon.py)."""
    if optics is not None and optics.no_ctf:
        ctf = None
    if ctf is not None and (ctf.defocus_u or 0) + (ctf.defocus_v or 0) <= 0:
        ctf = None
    d = float(s.diameter_a)
    if s.templates or s.template_file:
        im, wa = pk.prepare(img, apix, d, ctf, optics, s.dark, work_apix=d / 20)
        return pk.window_features(im, wa, d, xy_a, window=1.2)
    if s.blob_shape == "log":
        dmax = max(d, float(s.diameter_max_a) or pk.LOG_RANGE * d)
        im, wa = pk.prepare(img, apix, dmax, ctf, optics, s.dark, work_apix=d / 16)
        return pk.window_features(im, wa, d, xy_a)
    im, wa = pk.prepare(img, apix, d, ctf, optics, s.dark)
    return pk.window_features(im, wa, d, xy_a)


def noise_seed(stem: str) -> int:
    """A micrograph's seed for the automatic blob's noise copies (picking.blob_auto_candidates seed): its own draws,
    the same on every run and device. One seed for every micrograph drew nearly the same copy for all of them, so a
    lucky or unlucky draw moved every threshold together and the job's picks by up to +-15 % (picking.BLOB_NULL_COPIES).
    The seed is the micrograph's name (crc32), so a re-pick, another GPU or a cluster part draws the same copies."""
    return zlib.crc32(str(stem).encode())


def pick_candidates(project: Project, s: PickSettings, img, apix, ctf, optics, keep_maps=False,
                    seed: int = 0, artefacts: bool = True, regions=None) -> pk.Candidates:
    """One micrograph's candidates by the job's picker. artefacts: the automatic blob's artefact mask (False on a
    denoised micrograph: picking.blob_auto_candidates). regions: filaments - the micrograph's region map, traces cut
    where they lie on contamination (filament.cut_at_junk)."""
    if optics is not None and optics.no_ctf:         # ctf none: the micrograph is not phase-flipped (no fit)
        ctf = None
    if ctf is not None and (ctf.defocus_u or 0) + (ctf.defocus_v or 0) <= 0:   # its fit failed (_distrust): not flipped
        ctf = None
    if s.filament_width_a > 0:                       # filament.FilamentCandidates (segments along traced filaments)
        from . import filament as fl
        return fl.filament_candidates(img, apix, s.filament_width_a, s.filament_step_a or 0.5 * s.filament_width_a,
                                      ctf, optics, s.dark, keep_maps=keep_maps, regions=regions)
    if s.templates or s.template_file:
        t, ta = pick_templates(project, s)
        return pk.template_candidates(img, apix, s.diameter_a, t, ta, ctf, optics, s.dark, s.min_dist_frac,
                                      s.angle_step, keep_maps=keep_maps, template_ctf=bool(getattr(s, "template_ctf", False)))
    if s.blob_shape == "log":
        return pk.log_candidates(img, apix, s.diameter_a, s.diameter_max_a, ctf, optics, s.dark, s.min_dist_frac,
                                 keep_maps=keep_maps)
    if s.blob_shape == "disk":
        return pk.blob_candidates(img, apix, s.diameter_a, ctf, optics, s.dark, s.min_dist_frac, keep_maps=keep_maps)
    return pk.blob_auto_candidates(img, apix, s.diameter_a, ctf, optics, s.dark, s.min_dist_frac, keep_maps=keep_maps,
                                   shapes=_chosen_shape(s.blob_shape), noise_floor=float(s.noise_floor or 0),
                                   min_score=float(s.min_score or 0), seed=seed, artefacts=artefacts)


def learned_confirm(s: PickSettings, c: pk.Candidates, img, apix, ctf, optics, regions=None) -> np.ndarray | None:
    """For the automatic blob's learned confirmation (PickSettings learned_confirm): which candidates the general
    learned picker (picknet.confirm_positions, on the raw micrograph img; regions: the micrograph's region map when
    the job filters by regions) picks too, within picking.CONFIRM_R diameters (picking.learned_ok makes the column
    from it); None when it does not apply (off, another picker, no automatic threshold)."""
    if not (getattr(s, "learned_confirm", False) and s.filament_width_a <= 0 and not (s.templates or s.template_file)
            and s.blob_shape not in ("disk", "log") and c.default_threshold is not None):
        return None
    if not len(c.score):
        return np.zeros(0, bool)
    if optics is not None and optics.no_ctf:         # (as pick_candidates: no CTF, or a failed fit, is not flipped)
        ctf = None
    if ctf is not None and (ctf.defocus_u or 0) + (ctf.defocus_v or 0) <= 0:
        ctf = None
    from . import picknet
    return pk.confirmed(c.xy_a, picknet.confirm_positions(img, apix, s.diameter_a, ctf, optics, s.dark, regions=regions),
                        s.diameter_a)


BOX_DEFOCUS_A = 20000.0                 # the automatic box holds the CTF-spread signal at this defocus (picking.box_for)
BOX_DEFOCUS_PCT = 90.0                  # ... or at this percentile of the micrographs' measured defocus when lower: a
BOX_DEFOCUS_MIN_MICS = 30               # session at 1.26 um (median, 90 % 1.65 um) with a 65 A particle at 0.4 A/px got
                                        # a 576 px (230 A) box from the nominal 2 um, 512 px at 1.65 um; at least this
                                        # many fitted micrographs (3 early ones at 0.8 um gave 360 px where later ones
                                        # needed 576), else the nominal; the box is fixed once, when the job is made
EVEN_BOXES = [b for b in pk.NICE if b % 2 == 0]
# boxes above EVEN_BOXES' 1,024 px that a typed raw box (or a preset's length in A) may take: a filament segment of two
# crossovers is over 1,024 px at the pixel sizes of high-resolution movies
# (an automatic box above EVEN_BOXES' last is refused in box_numbers, which asks for the raw box)
LONG_BOXES = sorted({2 ** a * 3 ** b * 5 ** c for a in range(1, 12) for b in range(3) for c in range(3)
                     if 1024 < 2 ** a * 3 ** b * 5 ** c <= 2048})


def box_inputs(project: Project, picks: Job, defocus: bool = True) -> dict:
    """What an Extract job's box depends on besides its settings (box_numbers; the Extract form gets them too).
    defocus False: without box_defocus_a (no catalog read; for callers that need the pixel size or diameter only)."""
    mic_job = project.job(picks.params["micrographs"])
    m = mic_job.params
    d = float(picks.params.get("diameter_a") or 0)
    if picks.type == "TemplateMatch":               # its diameter is the particle's longest dimension already (measured
        d /= 1.3                                    # on the template): not 1.3 x it again (beta-gal: a 510 A box, 576 px)
    o = optics_of(project, mic_job)                 # no CTF (ctf none): nothing is delocalised - 1.5 x the particle
    out = dict(mic_apix=m["apix"] * m["bin"], wavelength=0.0 if o.no_ctf else o.wavelength, pick_diameter=d)
    if defocus:
        meas = measured_box_defocus(project, mic_job)
        out["box_defocus_a"] = BOX_DEFOCUS_A if meas is None else meas
    return out


_box_df_cache: dict = {}            # (catalog, micrograph job, the catalog's numbers) -> measured_box_defocus
_box_df_lock = threading.Lock()


def measured_box_defocus(project: Project, mic_job: Job) -> float | None:
    """The defocus (A) the automatic box holds the CTF-spread signal at, from the micrographs: the BOX_DEFOCUS_PCT
    percentile of their larger defocus (max of u and v), failed CTF fits (ctf_failed) left out, at most BOX_DEFOCUS_A
    (the box never grows past the nominal one); None with fewer than BOX_DEFOCUS_MIN_MICS fitted micrographs (the
    nominal BOX_DEFOCUS_A then). Kept while the catalog's count and defocus sums for the job stay the same."""
    import sqlite3
    try:
        mj = int(mic_job.id)
        with project._db() as c:
            k = c.execute("SELECT COUNT(*), TOTAL(defocus_u), TOTAL(defocus_v), MAX(created) FROM micrographs "
                          "WHERE job_id=?", (mj,)).fetchone()
            key = (str(project.db_path), mj, tuple(k))
            with _box_df_lock:
                if key in _box_df_cache:
                    return _box_df_cache[key]
            rows = c.execute("SELECT defocus_u, defocus_v, meta FROM micrographs WHERE job_id=?", (mj,)).fetchall()
    except (KeyError, ValueError, LookupError, TypeError, AttributeError, sqlite3.Error):
        return None
    d = []
    for du, dv, meta in rows:
        try:
            if meta and json.loads(meta).get("ctf_failed"):
                continue
        except (ValueError, AttributeError):
            pass
        x = [float(v) for v in (du, dv) if v is not None and math.isfinite(float(v))]
        x = max(x) if x else 0.0
        if x > 0:
            d.append(x)
    v = None if len(d) < BOX_DEFOCUS_MIN_MICS else float(min(BOX_DEFOCUS_A, np.percentile(d, BOX_DEFOCUS_PCT)))
    with _box_df_lock:
        _box_df_cache[key] = v
        while len(_box_df_cache) > 64:
            _box_df_cache.pop(next(iter(_box_df_cache)))
    return v


def particle_size(project: Project, job) -> float:
    """An Extract job's particle size (A) as its box was made: particle_a, or 1.3 x its Pick job's diameter when
    particle_a is 0 (box_numbers: an Extract made before its Pick job had a size keeps particle_a 0, and the Pick
    job's diameter set later is what its box was fixed from: ensure_box); 0 when neither is known."""
    j = project.job(job)
    part = float(j.params.get("particle_a") or 0)
    if part > 0:
        return part
    try:
        return 1.3 * float(box_inputs(project, project.job(j.params["picks"]), defocus=False)["pick_diameter"] or 0)
    except (KeyError, TypeError, ValueError):
        return 0.0


def box_numbers(s: ExtractSettings, mic_apix: float, wavelength: float, pick_diameter: float = 0.0,
                box_defocus_a: float = BOX_DEFOCUS_A) -> dict:
    """The boxes of these Extract settings, in pixels: src_box, the box cut from the micrograph (micrograph pixels:
    raw_box, or the automatic one - the smallest FFT-friendly box holding the particle and its CTF-spread signal,
    picking.box_for at box_defocus_a: box_inputs, measured_box_defocus), and box, the box saved after Fourier
    cropping (box_px, at most src_box; 0: src_box); the
    pixel size follows (out_apix = mic_apix x src_box / box) and the box edge (box_a_used = src_box x mic_apix, A,
    for information). {} without a particle size or raw box. web/extractbox.js XBox.numbers is the same arithmetic
    for the Extract form (tests/test_extract_box.py runs both)."""
    particle_a = s.particle_a or 1.3 * pick_diameter            # as mcp_server
    if not particle_a > 0 and not s.raw_box:
        return {}
    if s.raw_box:
        raw = nice_box(s.raw_box, long=True)
    else:
        auto_a = pk.box_for(particle_a, box_defocus_a, max(s.box_res_a, 2 * mic_apix), wavelength)
        n = math.ceil(auto_a / mic_apix)
        raw = next((b for b in EVEN_BOXES if b >= n), 0)
        if not raw:
            raise ValueError(f"the automatic box ({auto_a:.0f} A) is over {EVEN_BOXES[-1]} px at the micrograph's "
                             f"{mic_apix:.4g} A/px: set the raw box (px)")
    box = min(nice_box(s.box_px), raw) if s.box_px else raw
    return dict(particle_a=particle_a, src_box=raw, box=box, out_apix=raw * mic_apix / box,
                box_a_used=round(raw * mic_apix, 1))


def extract_box(project: Project, picks: Job, s: ExtractSettings) -> dict:
    """The boxes (px), pixel size and particle size of an Extract job (box_numbers); {} while neither it nor its Pick
    job has a particle size (the job's box is then fixed when it starts, ensure_box)."""
    return box_numbers(s, **box_inputs(project, picks))


def nice_box(n: int, long: bool = False) -> int:
    """The FFT-friendly even box (2^a 3^b 5^c) nearest to n px (long: up to 2,048 px, for a typed raw box)."""
    return min(EVEN_BOXES + (LONG_BOXES if long and n > EVEN_BOXES[-1] else []), key=lambda b: (abs(b - n), -b))


def _legacy_box(p: dict, mic_apix: float, wavelength: float, pick_diameter: float) -> tuple[int, int] | None:
    """(raw box, saved box) in px of version-1 Extract settings (box_a / particle_apix / box_px, all optional): the
    arithmetic version 1 used; None without a particle size or box edge."""
    particle_a = float(p.get("particle_a") or 0) or 1.3 * pick_diameter
    box_a, apix, box_px = float(p.get("box_a") or 0), float(p.get("particle_apix") or 0), int(p.get("box_px") or 0)
    if not particle_a > 0 and not box_a:
        return None
    req = max(apix, mic_apix) if apix else mic_apix
    try:
        if box_px and box_a:
            box = nice_box(box_px)
            req = max(mic_apix, box_a / box)
            if req == mic_apix:
                box = pk.suggest_box(box_a, mic_apix)
        elif box_px:
            box = nice_box(box_px)
        else:
            a = box_a or pk.box_for(particle_a, BOX_DEFOCUS_A, max(float(p.get("box_res_a") or 5.0), 2 * req),
                                    wavelength)
            box = pk.suggest_box(a, req)
    except StopIteration:
        return None
    return pk.source_box(box, mic_apix, req), box


def extract_settings(project: Project, job) -> ExtractSettings:
    """An Extract job's settings (jobspec.settings_of), version-1 ones converted to pixel boxes: a box already fixed
    keeps its raw and saved size (raw = box x out_apix / micrograph pixel size); an automatic one stays automatic."""
    from types import SimpleNamespace
    from .jobspec import settings_of
    j = project.job(job)
    p = dict(j.params)
    if int(p.get("settings_version", 1)) < 2 and "raw_box" not in p:
        legacy = any(float(p.get(k) or 0) for k in ("box_a", "particle_apix", "box_px"))
        raw = out = 0
        if legacy and p.get("picks"):
            inp = box_inputs(project, project.job(p["picks"]), defocus=False)
            if p.get("box") and p.get("out_apix"):
                raw, out = int(round(p["box"] * p["out_apix"] / inp["mic_apix"])), int(p["box"])
            else:
                raw, out = _legacy_box(p, **inp) or (0, 0)     # (version 1's arithmetic: the nominal defocus)
        p.update(raw_box=raw, box_px=out if out != raw else 0, settings_version=2)
    return settings_of(SimpleNamespace(params=p), ExtractSettings)


def extract_preview(project: Project, picks: Job, s: ExtractSettings, n_mics: int = 0, per_mic: int = 0,
                    seed: int = 0, fov_a: float = 0.0, part: str = "all") -> dict:
    """The Extract form's preview (jobview.extract_preview): the boxes, what they depend on, picked particles (and
    their average) cut from the micrographs, as saved, and the CTF spread. n_mics / per_mic 0: the form's sample
    (jobview.PREVIEW_MICS x PREVIEW_PER_MIC); part "box": without the pictures that do not change with the box."""
    from . import jobview as jv
    picks, s = extract_input(project, picks, s)
    return jv.extract_preview(project, picks, s, n_mics=n_mics or jv.PREVIEW_MICS, per_mic=per_mic or jv.PREVIEW_PER_MIC,
                              seed=seed, fov_a=fov_a, part=part)


_TRUE, _FALSE = ("true", "yes", "on", "1", "dark", "invert"), ("false", "no", "off", "0", "white", "keep")


def picks_dark(project: Project, picks) -> bool:
    """Whether a picks job (Pick, ManualPick, DeepPick, ReviewPicks, TemplateMatch, filament pickers) looked for particles
    darker than the background: its own dark setting, else the nearest job before it that has one (True: none)."""
    for n in project.lineage(picks):
        p = project.job(n).params
        if "dark" in p and project.job(n).type != "Extract":
            return resolve_dark(p["dark"], True)
    return True


def resolve_dark(value, pick_dark: bool | None = None) -> bool:
    """An Extract job's dark setting as the value used: True / False as given (also "yes" / "no" / "true" / "false"
    from a form or a preset); "pick" (or empty / auto): pick_dark, the Pick job's."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    v = str(value).strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    if v in ("pick", "auto", "", "none"):
        if pick_dark is None:
            raise ValueError("dark 'pick': the Pick job is needed")
        return bool(pick_dark)
    raise ValueError(f"dark {value!r}: pick, true (dark particles, inverted) or false (kept as they are)")


def extract_label(s: ExtractSettings, b: dict) -> str:
    return ((f"{b['src_box']}px" + (f"_to{b['box']}" if b["box"] != b["src_box"] else "") + f"_{b['out_apix']:.3g}apx_"
             if b else "")
            + ('f16' if s.dtype == 'float16' else 'f32')
            + (f"_sel{s.select:03d}" if s.select else "") + (f"_rc{s.recenter:03d}" if s.recenter else ""))


def extract_input(project: Project, job: Job, s: ExtractSettings) -> tuple[Job, ExtractSettings]:
    """What an Extract job given a 2D / 3D alignment as its input cuts: that job's particles at their aligned centres, so
    (the picks they came from, recenter = the alignment); a picks job is returned as it is."""
    if job.type not in ALIGN_TYPES:
        return job, s
    from dataclasses import replace
    ex = project.aligned_particles(job)          # from its parameters: the alignment may still be queued / running
    if not ex.params.get("picks"):
        raise ValueError(f"{job.name}: its particles were imported ({ex.name}), there are no picks to cut them from again")
    return project.job(ex.params["picks"]), replace(s, recenter=job.id)


def extract_job(project: Project, picks: Job, s: ExtractSettings, label: str = "") -> Job:
    """The boxes (px) are fixed when the job is made (or, if the Pick job has no particle size yet, when it starts),
    so every micrograph of the job has the same ones. Re-centring (s.recenter) takes a job holding 2D / 3D shifts of
    these picks' particles (recenter_sources). Label by default: raw box (px), saved box, pixel size, precision, and
    the selection it extracts."""
    picks, s = extract_input(project, picks, s)
    mic_job = project.job(picks.params["micrographs"])
    if s.recenter and not _recenter_later(project, picks, s.recenter) and \
            recenter_source(project, picks, s.recenter) is None:
        raise ValueError(f"{project.job(s.recenter).name} holds no aligned shifts of the particles of {picks.name}: "
                         f"re-centre on a 2D / 3D alignment of particles extracted from these picks")
    b = extract_box(project, picks, s)              # (fixed now: the measured defocus with enough fitted micrographs,
                                                    # else the nominal - measured_box_defocus)
    check_extract(picks, mic_job, s, b)
    src = ctf_source(project, s.recenter, s.select, mic_job.id) if s.refocus else None
    if src is not None:
        why = refocus_optics_refusal(project, src)
        if why:
            raise ValueError(why)
    from dataclasses import replace
    s = replace(s, dark=resolve_dark(s.dark, picks_dark(project, picks)))     # stored as used (readers take a bool)
    return project.new_job("Extract", dict(params_of(s), picks=picks.id, micrographs=mic_job.id, **b,
                                           **(dict(ctf_from=src.id) if src is not None else {})),
                           [picks] + ([s.select] if s.select else []) + ([s.recenter] if s.recenter else []),
                           label or extract_label(s, b))


def check_extract(picks: Job, mic_job: Job, s: ExtractSettings, b: dict) -> None:
    """Extract's refusals on its box (b: extract_box) and refocus settings: at make, and again when a queued job's
    settings change (scheduler.change_settings, which does not call make) or its box is fixed later (ensure_box)."""
    box_too_small(b, float(picks.params.get("diameter_a") or 0), s)
    if s.refocus:
        if s.refocus not in (2, 3):
            raise ValueError("Extract refocus: 0 (off), 2 or 3 (the window as a multiple of the box)")
        if float(picks.params.get("filament_width_a") or 0) > 0:
            raise ValueError("Extract refocus: not for filament segments (a filament is not confined to the box)")
        if ctf_mode(mic_job.params) != "fit":
            raise ValueError(f"Extract refocus needs fitted CTFs ({mic_job.name} has ctf {ctf_mode(mic_job.params)})")
        if s.export:
            raise ValueError("Extract refocus: no export (RELION / cryoSPARC files would name the refocused images as "
                             "plain ones, rlnCtfDataAreCtfPremultiplied 0, and the CTF would be applied again): export "
                             "an extraction with refocus 0")


def box_too_small(b: dict, pick_diameter: float, s=None) -> None:
    """Refuse an extraction whose box cannot hold the particle: the raw box (A) under the picked diameter (or, without
    one, under the particle size set). A raw box of 64 px at 0.66 A/px cut 42 A boxes around 103 A picks: meant was a
    box SAVED at 64 px (binned for 2D), which is the saved-box field, the raw box left automatic."""
    if not b or not b.get("box_a_used"):
        return
    size = pick_diameter or float(getattr(s, "particle_a", 0) or 0)
    if size > 0 and b["box_a_used"] < size:
        raise ValueError(
            f"the raw box ({b.get('src_box')} px = {b['box_a_used']:.0f} A at {b['box_a_used'] / max(1, b.get('src_box') or 1):.3g} "
            f"A/px) is smaller than the particle ({size:.0f} A): every box would cut it. For small, binned particles "
            f"for 2D, leave the raw box automatic (0) and set the saved box (px), e.g. 64: the particle is cut whole and "
            f"Fourier-cropped to 64 px")


def _recenter_later(project: Project, picks: Job, recenter) -> bool:
    """A re-centring source not finished yet (queued / running: the Extract job waits for it, its shifts are read when
    it runs) that aligns particles extracted from these picks."""
    rj = project.job(recenter)
    if rj.status == "finished":
        return False
    try:
        return int(project.aligned_particles(rj).params.get("picks") or -1) == project.job(picks).id
    except (ValueError, KeyError):
        return False


def ensure_box(project: Project, job: Job) -> Job:
    """An Extract job made before its Pick job had a particle size: its box from that size now."""
    if job.params.get("box"):
        return job
    s = extract_settings(project, job)
    picks = project.job(job.params["picks"])
    b = extract_box(project, picks, s)
    if not b:
        raise ValueError(f"{job.name}: no particle size - set it on the Pick job (or the Extract job's Particle size)")
    check_extract(picks, project.job(picks.params["micrographs"]), s, b)
    project.update_params(job, **b, raw_box=s.raw_box, box_px=s.box_px,     # (a newer job keeps its version: only
                          settings_version=max(2, int(job.params.get("settings_version", 1))))   # the box is written)
    return project.job(job.id)


def _live_extract(project: Project, job: Job) -> bool:
    """An Extract job of a Live session: the extract stage's (param live, or the stage's job when it runs in batches on
    a cluster lane), the refine stage's full-size re-extraction (live_snapshot), a Live node's round (live_branch) or
    a job the session gave its refinement budget (live_box: live_budget)."""
    p = job.params
    if p.get("live") or p.get("live_snapshot") or p.get("live_branch") or p.get("live_budget"):
        return True
    try:
        from .livesession.jobs import in_session
        return bool(in_session(project, job))
    except Exception:                            # noqa: BLE001 - no session, or an unreadable live.json: not a session's
        return False


def _extracted_any(project: Project, job: Job) -> bool:
    """Whether the Extract job has cut particles from any micrograph (its chunks rows)."""
    from .project import PER_MOVIE
    with project._db() as c:
        return c.execute(f"SELECT 1 FROM {PER_MOVIE[LIVE_BINNED]} WHERE job_id=? LIMIT 1", (job.id,)).fetchone() is not None


class _Unknown(Exception):
    """The session's refine settings cannot be read now (live.json unreadable): nothing is decided."""


def _refine_settings(project: Project) -> tuple[dict, bool]:
    """The settings of the session's next refinement (the refine stage's Refine3D job, or Refine3D defaults, with the
    stage's settings option on top: livesession jobs._settings) and whether the session takes the template route.
    _Unknown when the session record cannot be read."""
    from dataclasses import asdict
    from .jobspec import settings_of
    from .livesession import jobs as _ljobs
    from .livesession import state as _lst
    try:
        d = _lst.load(project)
        s = d["stages"]["refine"]
        st = dict((s.get("options") or {}).get("settings") or {})
        rf = _lst._stage_job(project, s)
    except Exception as e:                       # noqa: BLE001 - unreadable now: decided later, not on defaults
        raise _Unknown(str(e)) from e
    template = d.get("route") == "template"
    rf = rf if rf is not None and rf.type == LIVE_REFINE else None
    try:
        return _ljobs._settings(_ljobs._spec(LIVE_REFINE), rf, st), template
    except Exception:                            # noqa: BLE001 - stage settings the job type refuses: as they are written
        base = asdict(settings_of(rf, _ljobs._spec(LIVE_REFINE).settings)) if rf is not None else {}
        return dict(base, **st), template


def live_refine_box(project: Project, raw: int, mic_apix: float, budget: dict) -> int:
    """The saved box (px) of a Live extraction cut raw px wide: raw itself when a refinement of the session at its working
    box fits pad 2 in budget["free"] bytes (livesession refine_budget), else the largest FFT-friendly even box below it
    that does - the particles Fourier-cropped to it (pixel raw x mic_apix / box). The refinement as the session's next
    one is set (_refine_settings), tested as its rounds test themselves (jobs_sources.live_pad2_footprint,
    engine.pad2_need: its own refine_peak - local regularisation, a reference prior with ref_denmod - and what it holds
    before refine_pad reads the free memory, against the card a round finds alone: the budget with the store, less
    the process's CUDA context), with the active set's accumulators unless large_set off and no active_set (a session
    grows past large_set's 50,000 particles); a stated max_res_a lowers the working box first (engine: Nyquist at it, + 4 px); a
    stated pad 1 is the user's choice (raw). On the template route Reconstruct's estimate at the whole box too (it
    reconstructs to b / 2 - 1; refine_pad's test). raw when no box fits: the refinement then runs at pad 1 and says so
    (review reason pad1_references) rather than on particles binned to nothing. _Unknown: the settings cannot be read."""
    from . import abinitio as ab
    from .engine import pad2_need
    from .jobs_sources import GPU_STORE_3D_GB, LIVE_CONTEXT_GB, live_pad2_footprint
    st, template = _refine_settings(project)
    if int(float(st.get("pad") or 0)) == 1:
        return raw
    lr = bool(st.get("local_reg", True))
    prior = bool(st.get("ref_denmod", False))
    active = float(st.get("active_set") or 0) > 0 or str(st.get("large_set", "auto")).strip().lower() != "off"
    free = 0.9 * float(budget["free"])          # (refine_pad's test: 90 % of the free memory)
    b3, gb = live_pad2_footprint(lr, prior, active)     # (a round's own test, engine.pad2_box: its gpu_free holds the
    round_free = 0.9 * (float(budget["free"]) + (GPU_STORE_3D_GB - LIVE_CONTEXT_GB) * 1e9)   # store; its context)
    mr = float(st.get("max_res_a") or 0)
    box_a = raw * mic_apix

    def working(b: int) -> int:
        if mr <= 0:
            return b
        w = int(math.ceil(2 * box_a / max(mr, 2 * box_a / b) / 2.0)) * 2 + 4
        return min(b, w + w % 2)

    def fits(b: int) -> bool:
        if pad2_need(working(b), b3, gb) >= round_free:
            return False
        return not template or ab.refine_peak(b, 1, 2) < free       # (Reconstruct, its refine_pad)

    if fits(raw):
        return raw
    return next((b for b in sorted((x for x in EVEN_BOXES if x < raw), reverse=True) if fits(b)), raw)


_said_bin: set = set()      # (project root, Extract job) whose binned box this process has said in the run log


def live_box(project: Project, job: Job, log=None, rename: bool = False, session: bool = False) -> Job:
    """A Live session's Extract job whose saved box is automatic (box_px 0): Fourier-cropped, before it cuts its first
    particle, to the finest pixel at which a refinement of the session fits the GPU at pad 2 (live_refine_box): at
    0.4-0.85 A/px the full-size boxes (450-546 px) refined at pad 1 in all six RC Live panel sessions (refine3d.md
    "Pad-1 honesty"). Decided once per job (_live_decide): the GPU budget (livesession refine_budget) is
    recorded in the param live_budget where the session makes the job (the dashboard: livesession _make_live, the
    re-extraction, a node's round - rename: the dashboard side, writing only while the job is queued; its automatic
    label follows its box), and the box in live_bin as soon as the job has one; later calls - the job's start
    (pipeline._run: log, the binned box said once), a restart, a cluster part, another GPU - keep both while the box
    is the one decided (an edit that makes the box again is decided again). A box_px the user set wins (also one as
    large as the raw box: the micrographs' pixel); a job that has cut particles keeps their box (recorded so); no GPU
    known now (no nvidia-smi, CELERIS_DEVICE=cpu) or the session record unreadable: not decided now. A part of a
    cluster job (cluster.ATTEMPT_ENV) plans only with a recorded budget - its node's GPU is not the session's, and
    the parts must agree. session: the caller knows it is the session's (livesession _make_live: before live.json
    lists it)."""
    if job.type != LIVE_BINNED or int(job.params.get("box_px") or 0) > 0 or \
            not (session or _live_extract(project, job)):
        return job
    job = _live_decide(project, job, rename)
    rec = job.params.get("live_bin")
    key = (os.path.abspath(project.root), job.id)
    if log is not None and _decided(job) and not rec.get("kept") and rec["box"] < rec["raw"] and key not in _said_bin:
        _said_bin.add(key)
        apix = float(job.params.get("out_apix") or 0)
        log(f"[{job.name}] Particles are Fourier-cropped from {rec['raw']} to {rec['box']} px ({apix:.3g} A/px) so "
            f"that a 3D refinement of them fits the {rec['gpu_gb']:g} GB GPU with padding; set the saved box (box_px) "
            "to choose the pixel size yourself.")
    return job


def _decided(job: Job) -> bool:
    """live_bin records the job's box as it is (raw box, saved box, pixel): not made again since (an edit, other
    micrographs, a successor)."""
    rec, p = job.params.get("live_bin"), job.params
    try:
        return bool(rec) and int(rec["box"]) == int(p.get("box") or 0) and \
            int(rec["raw"]) == int(p.get("src_box") or 0) and abs(float(rec["apix"]) - float(p.get("out_apix") or 0)) \
            <= 1e-3 * float(rec["apix"])
    except (KeyError, TypeError, ValueError):
        return False


def _live_decide(project: Project, job: Job, rename: bool) -> Job:
    """live_box's decision, recorded in the job's parameters (live_budget, then live_bin): only while it is queued
    when rename (the dashboard), its own run otherwise."""
    when = ("queued",) if rename else None
    if _decided(job):
        return job
    p = job.params
    budget = p.get("live_budget") or None
    try:
        if budget is None and (rename or not os.environ.get(_cluster_attempt_env())):
            from .livesession.gpus import refine_budget
            budget = refine_budget(project)
            if budget:                           # (recorded: the job's own process, which sees only its GPU, keeps it)
                job = project.set_params(job, _when=when, live_budget=budget)
        if not job.params.get("box"):
            return job
        mic = box_inputs(project, project.job(p["picks"]), defocus=False)["mic_apix"]
        raw = int(job.params.get("src_box") or src_box_of(project, job))
        old = int(job.params["box"])
        if _extracted_any(project, job):         # (cut at this box: it stays, whatever comes later)
            rec = p.get("live_bin") or {}
            if rec.get("raw") == raw and rec.get("box") and int(rec["box"]) != old and not rec.get("kept"):
                old = int(rec["box"])            # (an edit made the box again: its particles' sampling comes back)
            return project.set_params(job, _when=when, box=old, src_box=raw, out_apix=raw * mic / old,
                                      live_bin=dict(raw=raw, box=old, apix=raw * mic / old, kept=True))
        if not budget:
            return job
        try:
            box = live_refine_box(project, raw, mic, budget)
        except _Unknown:
            return job
        rec = dict(raw=raw, box=box, apix=raw * mic / box, gpu_gb=budget["gpu_gb"],
                   free_gb=round(budget["free"] / 1e9, 1))
        job = project.set_params(job, _when=when, box=box, src_box=raw, out_apix=raw * mic / box, live_bin=rec)
        if int(job.params.get("box_px") or 0) > 0:   # (the user's saved box written meanwhile: theirs, not this)
            job = project.set_params(job, _when=when, _remove=("live_bin",),
                                     **extract_box(project, project.job(p["picks"]), extract_settings(project, job)))
            return job
    except ValueError:                           # (Superseded: started meanwhile - its own run decides)
        return project.job(job.id)
    if rename and old != box:
        _relabel(project, job, raw, mic, old, box)
        job = project.job(job.id)
    return job


def _cluster_attempt_env() -> str:
    from .cluster import ATTEMPT_ENV
    return ATTEMPT_ENV


def _relabel(project: Project, job: Job, raw: int, mic: float, old: int, box: int):
    """A queued job's automatic label for its new box, unless the queue pass of this process is starting jobs now
    (scheduler.HOLD not to be had at once: its label stays) or the job left the queue."""
    from .scheduler import HOLD
    s = extract_settings(project, job)
    if job.label != extract_label(s, dict(src_box=raw, box=old, out_apix=raw * mic / old)):
        return
    if not HOLD.acquire(blocking=False):
        return
    try:
        project.rename(job, extract_label(s, dict(src_box=raw, box=box, out_apix=raw * mic / box)))
    except (ValueError, OSError):               # (started meanwhile, a folder of that name: the label stays)
        pass
    finally:
        HOLD.release()


def src_box_of(project: Project, job) -> int:
    """The raw box (micrograph px) an Extract job cut: stored since settings version 2, else box x out_apix / the
    micrograph pixel size."""
    j = project.job(job)
    if j.params.get("src_box"):
        return int(j.params["src_box"])
    m = project.job(j.params["micrographs"]).params
    return int(round(j.params["box"] * j.params["out_apix"] / (m["apix"] * m["bin"])))


# ------------------------------------------------------------------------------------- re-centring
ALIGN_TYPES = ("Class2D", "InitialModel", "Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "ModeMaps",
               "VolumeTools")   # VolumeTools: only one holding poses (move_poses: shift / crop_pad / align of a refinement's map)
_shift_cache: dict = {}       # (project root, alignment job id, aligned_stamps) -> _aligned_centres
_shift_lock = threading.Lock()
_ex_reads = threading.local()  # .cache: (extraction folder, its table's stamp, columns) -> those columns, the last
                               # one read, inside extraction_reads() only


@contextmanager
def extraction_reads():
    """Inside: _centres reads an extraction's columns once for all its alignments (recenter_sources making the
    indices of jobs made before them: 26 alignments of one 1.4 M-particle extraction)."""
    outer = getattr(_ex_reads, "cache", None)
    if outer is None:
        _ex_reads.cache = {}
    try:
        yield
    finally:
        if outer is None:
            _ex_reads.cache = None


def pick_uids(project: Project, picks) -> np.ndarray:
    """The uids (sorted) of a pick job's kept picks: the uids their particles get when extracted (kept in the job's
    index: particleindex.pick_uids)."""
    from .particleindex import pick_uids as kept
    return kept(project, picks)


def _centres(project: Project, rj: Job, movies=None):
    """An alignment job's particles (used ones) at their aligned centres: (uid, centre (n, 2), pick position (n, 2),
    score, extra columns, movie, id of the extraction they were aligned on); centre = centre in that extraction +
    shift. movies: only these micrographs' particles (both tables read for them only). Only the columns used are read
    (an extraction's whole table, read for every alignment of it, was most of the Extract form's 88 s)."""
    t = project.table(rj, "particles")
    have = set(t.columns)
    if not {"uid", "shift_x_a", "shift_y_a"} <= have:
        raise ValueError(f"{rj.name} holds no particle shifts")
    sc = "maxprob" if "maxprob" in have else "fit" if "fit" in have else None
    al = t.read(["uid", "shift_x_a", "shift_y_a"] + [k for k in ("used", sc) if k and k in have], movies)
    if "used" in al:
        al = {k: v[np.asarray(al["used"], bool)] for k, v in al.items()}
    ex0 = project.aligned_particles(rj)
    if ex0 is None:                              # (no particle job behind it: tomography's 2D classes)
        raise ValueError(f"{rj.name}: no extraction holds its particles")
    et = project.table(ex0, "particles")
    ec = set(et.columns)
    if "x_a" not in ec:
        raise ValueError(f"{rj.name}'s particles ({ex0.name}) have no positions on the micrographs")
    cols = (["uid", "x_a", "y_a"] + [k for k in ("dx_a", "dy_a") if k in ec]
            + (["score"] if sc is None and "score" in ec else []) + [c for c in FILAMENT_COLUMNS if c in ec])
    kept = getattr(_ex_reads, "cache", None)
    if movies is None and kept is not None:      # (one extraction behind many alignments: read once in a pass)
        from .particleindex import table_stamp
        key = ("extraction", ex0.path, table_stamp(ex0, "particles"), tuple(cols))
        e = kept.get(key)
        if e is None:
            for k in [k for k in kept if k[0] == "extraction"]:
                kept.pop(k)
            e = kept[key] = et.read(cols)
    else:
        e = et.read(cols, movies)
    o = np.argsort(e["uid"])
    pos = np.searchsorted(e["uid"][o], al["uid"])
    ok = pos < len(o)
    ok[ok] = e["uid"][o[pos[ok]]] == al["uid"][ok]
    r = o[pos[ok]]
    cx, cy = e["x_a"][r].astype(np.float64), e["y_a"][r].astype(np.float64)
    px = cx - (e["dx_a"][r] if "dx_a" in e else 0)
    py = cy - (e["dy_a"][r] if "dy_a" in e else 0)
    centre = np.stack([cx + al["shift_x_a"][ok], cy + al["shift_y_a"][ok]], 1)
    score = al[sc][ok] if sc else (e["score"][r] if "score" in e else np.zeros(len(r)))
    extra = {c: e[c][r] for c in FILAMENT_COLUMNS if c in e}     # filament segments keep their filament columns
    return al["uid"][ok], centre, np.stack([px, py], 1), score, extra, np.asarray(e["movie"])[r], ex0.id


def aligned_stamps(project: Project, rj) -> tuple:
    """The stamps of the tables an alignment's centres come from: its own particles and its extraction's
    (particleindex.table_stamp; None where there is none)."""
    from .particleindex import table_stamp
    rj = project.job(rj)
    try:
        ex0 = project.aligned_particles(rj)
    except (ValueError, KeyError):
        ex0 = None
    return table_stamp(rj, "particles"), None if ex0 is None else (ex0.id, table_stamp(ex0, "particles"))


def _aligned_centres(project: Project, rj: Job):
    """_centres of all an alignment job's particles, kept for the last few alignments read (by the stamps of both
    tables)."""
    key = (project.root, rj.id, aligned_stamps(project, rj))
    with _shift_lock:
        if key in _shift_cache:
            return _shift_cache[key]
    out = _centres(project, rj)
    with _shift_lock:
        _shift_cache.pop(key, None)
        _shift_cache[key] = out
        while len(_shift_cache) > 4:
            _shift_cache.pop(next(iter(_shift_cache)))
    return out


def recenter_sources(project: Project, picks) -> list[dict]:
    """The jobs an Extract job of these picks can re-centre on: finished 2D / 3D alignments (ALIGN_TYPES) holding
    per-particle shifts of particles extracted from these picks - their uids are (at least 90 % of them) uids of
    these kept picks (an extraction of these picks, or of a pick job at the same positions), one centre each (not
    symmetry-expanded). Each: how many of the picks it covers and how far its aligned centres are from the picks
    (median / 95 %, A). Read from the alignments' indices (particleindex.align_meta / cover), made from their tables
    when missing or stale."""
    with project.batch(), extraction_reads():
        pj = project.job(picks)
        jt = project.jobs()
        fin = jt[(jt["status"] == "finished") & jt["type"].isin(ALIGN_TYPES)]
        with project._db() as c:
            n_picks = int(c.execute("SELECT COALESCE(SUM(p.n_kept), 0) FROM picks p JOIN movies v ON v.id = p.movie_id "
                                    "WHERE p.job_id=?", (pj.id,)).fetchone()[0])
        out, stamps = [], {}
        for r in fin.sort_values("id", ascending=False).itertuples():   # (serial: 6 threads making the indices of
            d = _source_row(project, pj, project.job(int(r.id)), n_picks, stamps)   # 26 old jobs took 62 s on the
            if d is not None:                                            # cluster's file system, one 33 - 39 s)
                out.append(d)
    return out


def recenter_source(project: Project, picks, recenter) -> dict | None:
    """recenter_sources' entry of one job (None: it is not one), from its index alone."""
    with project.batch():
        pj, rj = project.job(picks), project.job(recenter)
        if rj.status != "finished" or rj.type not in ALIGN_TYPES:
            return None
        with project._db() as c:
            n_picks = int(c.execute("SELECT COALESCE(SUM(p.n_kept), 0) FROM picks p JOIN movies v ON v.id = p.movie_id "
                                    "WHERE p.job_id=?", (pj.id,)).fetchone()[0])
        return _source_row(project, pj, rj, n_picks, {})


def _source_row(project: Project, pj: Job, rj: Job, n_picks: int, stamps: dict) -> dict | None:
    from . import particleindex as pix
    try:
        m = pix.align_meta(project, rj, stamps)
    except OSError:
        return None
    if not m.get("ok") or not m.get("n") or not m.get("unique"):     # symmetry-expanded: several centres each
        return None
    if m["extraction_picks"] == pj.id:
        got = dict(particles=m["n"], shift_median_a=m["shift_median_a"], shift_p95_a=m["shift_p95_a"])
    else:
        try:
            got = pix.cover(project, rj, m, pj)
        except OSError:
            return None
        if got is None:
            return None
    return dict(id=rj.id, name=rj.name, type=rj.type, label=rj.label, particles=got["particles"], picks=n_picks,
                extraction=project.job(m["extraction"]).name, shift_median_a=got["shift_median_a"],
                shift_p95_a=got["shift_p95_a"])


def recentred_positions(project: Project, picks, recenter, select=0, movies=None) -> dict:
    """movie id -> (uid, new centre (n, 2), pick position (n, 2), score, extra) of a re-centring extraction: the
    alignment job's particles (used ones) that are kept picks of the Pick job (and in the selection); centre =
    centre in the extraction they were aligned on + shift. movies: only these micrographs (the Extract form's
    sample: the tables are read for them only)."""
    from .particleindex import kept_uids_at
    pj, rj = project.job(picks), project.job(recenter)
    uid, centre, pick, score, extra, mv, ex0 = (_aligned_centres(project, rj) if movies is None
                                                else _centres(project, rj, movies))
    keep = np.ones(len(uid), bool)
    if int(project.job(ex0).params.get("picks") or -1) != pj.id:      # only these picks' particles
        keep &= np.isin(uid, pick_uids(project, pj) if movies is None else kept_uids_at(project, pj, movies))
        have = set(project.table(pj, "picks").columns)
        cols = [c for c in FILAMENT_COLUMNS if c in have]  # (also when the aligned extraction has none of them)
        if cols:                                     # filament segments: their filament (number, track length, prior)
            pu, pv = pick_columns(project, pj, cols, movies)     # as these picks have it - the older extraction's
            pos = np.minimum(np.searchsorted(pu, uid), max(0, len(pu) - 1))    # from its own picks (a filament cut
            hit = (pu[pos] == uid) if len(pu) else np.zeros(len(uid), bool)    # since: one id, not one per piece)
            extra = dict(extra)                          # (not the cached alignment's own)
            for c in cols:
                v = np.asarray(extra[c]).copy() if c in extra else np.full(len(uid), np.nan, np.float32)
                v[hit] = np.asarray(pv[c])[pos[hit]].astype(v.dtype)
                extra[c] = v
    if select:
        keep &= np.isin(uid, project.selected_uids(select))
    i = np.flatnonzero(keep)
    i = i[np.argsort(mv[i], kind="stable")]          # (grouped once, not a mask over every row per micrograph)
    ids, starts = np.unique(mv[i], return_index=True)
    out = {}
    for m, a, b in zip(ids, starts, np.append(starts[1:], len(i))):
        k = i[a:b]
        out[int(m)] = (uid[k], centre[k], pick[k], score[k], {c: v[k] for c, v in extra.items()})
    return out


def pick_columns(project: Project, pj, cols, movies=None) -> tuple[np.ndarray, dict]:
    """(uids sorted, {col: values in that order}) of a pick job's kept picks (the uids their particles get:
    particleindex.pick_uids), with these columns of its picks table. movies: only these micrographs."""
    from .project import particle_uids
    z = project.table(pj, "picks").read(["x_a", "y_a", "keep", *cols], movies)
    keep = np.asarray(z["keep"], bool)
    if not keep.any():
        return np.zeros(0, np.int64), {c: np.zeros(0) for c in cols}
    mv = np.asarray(z["movie"])[keep]
    xy = np.stack([z["x_a"], z["y_a"]], 1)[keep]
    vals = {c: np.asarray(z[c])[keep] for c in cols}
    o = np.argsort(mv, kind="stable")
    mv, xy, vals = mv[o], xy[o], {c: v[o] for c, v in vals.items()}
    ids, starts = np.unique(mv, return_index=True)
    ends = np.append(starts[1:], len(mv))
    fp = project.movies().set_index("id")["fingerprint"]
    u = np.concatenate([particle_uids(fp.loc[int(m)], xy[a:b]) for m, a, b in zip(ids, starts, ends)])
    s = np.argsort(u, kind="stable")
    return u[s], {c: v[s] for c, v in vals.items()}


def _recentred(project: Project, job: Job) -> dict:
    p = job.params
    return recentred_positions(project, p["picks"], p["recenter"], p.get("select") or 0)


FILAMENT_COLUMNS = ("psi_prior_deg", "filament_id", "track_len_a")   # carried from filament picks to the particles
MEMBRANE_COLUMNS = ("membrane_dist_a", "membrane_normal_deg", "membrane_curve", "membrane_decided")   # ... and from Pick membrane modes


def _dedup(xy: np.ndarray, score: np.ndarray, dist: float) -> np.ndarray:
    return pk.dedup(xy, score, dist)


_lock = threading.RLock()  # several GPU workers (_run): a job's parameters (read, changed, written), the lazily
                           # filled caches below, the figure counters


def membrane_mode(s) -> str:
    """A Pick job's membrane mode (PickSettings.membrane; filaments: off)."""
    from .membranes2d import PICK_MODES
    m = str(getattr(s, "membrane", "off") or "off").lower()
    if m not in PICK_MODES:
        raise ValueError(f"membrane {m!r}: one of {', '.join(PICK_MODES)}")
    return "off" if getattr(s, "filament_width_a", 0) > 0 else m


def ctf_source(project: Project, recenter=0, select=0, micrographs=None) -> Job | None:
    """The particle job whose own CTF an Extract job with refocus multiplies its particles by (and writes into its
    table): the particles of the alignment it re-centres on (recenter: Project.aligned_particles - a CtfRefine, a
    Polish, ...), else those its Select job chose from (select); None when the particles have no CTF of their own: from
    picks, or a plain extraction of the same micrographs (its values are the MotionCtf job's, taken again at the new
    centres). An Extract that took a CtfRefine's CTF this way (param ctf_from) passes it on."""
    ref = recenter or select
    if not ref:
        return None
    try:
        j = project.job(ref)
        src = project.aligned_particles(j) if recenter else project.ancestor(j, PARTICLE_JOBS)
    except (ValueError, KeyError, LookupError):
        return None
    if src is None or (src.type == "Extract" and not src.params.get("ctf_from") and not src.params.get("joined")
                       and micrographs is not None and int(src.params.get("micrographs") or -1) == int(micrographs)):
        return None
    return src


def refocus_optics_refusal(project: Project, src: Job) -> str:
    """Why an Extract with refocus refuses the particles of src, or "": their images get (on the fly) or carry
    (corrected stacks) optics corrections - a CtfRefine's beam tilt, trefoil, magnification, even aberrations, an
    import's RELION optics. Extract cuts its window from the uncorrected micrograph and multiplies it by the plain CTF
    (defocus, astigmatism, phase shift, Cs, amplitude contrast: particleimage.refocus_cut); those terms would be lost,
    and refocused particles cannot go through CtfRefine again (jobs.REFOCUS_REFUSED)."""
    from .polish import chain_even, optics_chain, pending_optics
    try:
        jobs_ = [cj.name for cj, _ in pending_optics(project, src)] + \
                [cj.name for cj, _ in optics_chain(project, src, imported=True)]
        if chain_even(project, src) is not None and not jobs_:
            jobs_ = [src.name]
    except (ValueError, KeyError, LookupError):
        return ""
    if not jobs_:
        return ""
    return (f"Extract refocus: the images of {src.name}'s particles get optics corrections from "
            f"{', '.join(dict.fromkeys(jobs_))} (beam tilt / trefoil / magnification / even aberrations). A refocused "
            "extraction cuts the particles from the uncorrected micrographs and multiplies them by the plain CTF "
            "(defocus, astigmatism, phase shift), so those corrections would be lost, and refocused particles cannot "
            "be CtfRefined again. Extract from a CtfRefine with its optics off (fit_tilt, fit_trefoil, fit_mag off, "
            "no even terms), polish with refocus_box_a after a CtfRefine with optics_images stacks, or extract with "
            "refocus 0")
