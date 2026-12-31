# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D polishing (a Polish job): per-particle motion tracks and per-frame weights from the movies, against a
refined map.

For every particle of a Refine3D job, the frames of its movie are cut at the particle's position in each raw
frame (refined centre minus the frame's motion-correction shift there: whole-frame shift + local motion model).
Each particle then gets a smooth track d(t) = c0 + c1 (t - 1/2) + c2 ((t - 1/2)^2 - 1/12), fitted by maximising the
Gaussian log-likelihood of its frames given the CTF-modulated projection of its own half map (gold standard)
under a Gaussian prior on c0, c1, c2. The frames, moved back along the track, are summed with per-frame,
per-frequency weights a_i(k) / sigma2_i(k): a_i(k) = s_i exp(-B_i k^2 / 4) is the signal of frame i relative to
the reference (fitted on the particles, as RELION's per-frame B-factors) and sigma2_i(k) its noise power. The sums
are the polished particles: a particle job like an extraction (same uids). Moving the frames back along the whole
track (its mean c0 included) puts the particle at the box centre, which is the refined centre the frames were cut at:
that is the centre recorded (`CENTRES`), so the refinement's poses fit them with zero shifts, and so do the poses of any
other refinement on the same micrographs. Polish jobs made by older versions recorded the refined centre plus the
track's mean (params without `centres`): at poses found on other images their particles sat off by c0 (beta-gal
bgal24, Polish at a Refine3D's poses: mean FSC 3.58-2.86 A 0.198 as recorded, 0.330 at the refined centres, the
CTF-refined images before polishing 0.301; c0 0.71 A rms). `jobs.polish_track_offsets` reads them at the refined
centres.

    j = polish_job(project, refine, PolishSettings()); run_polish(project, j)
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, ClassVar, TYPE_CHECKING

import numpy as np
import torch

from . import gpu, splat
from .clock import since
from . import particleimage as pim
from . import picking as pk
from . import preprocess as pp
from . import gainest as ge
from .engine import ctf_2d, freqs, has_bfactor
from .optics import correct_images
from .jobspec import params_of
from .project import Job, PARTICLE_JOBS, Project, logged

if TYPE_CHECKING:
    from .optics import OpticsFit


CENTRES = "refined"   # params centres: the recorded box centres are the refined centres (module docstring)


@dataclass
class PolishSettings:
    VERSION: ClassVar[int] = 2          # 2: defocus_frames (per-frame defocus; version-1 jobs ran without it: off)
    max_res_a: float = 0.0          # finest frequency used for tracks and weights (0: the refinement's resolution)
    sigma_c0_a: float = 1.0         # prior on the track: offset of the mean position from the refined centre (A)
    sigma_c1_a: float = 2.0         # linear drift over the whole movie (A)
    sigma_c2_a: float = 4.0         # curvature coefficient (A): ~0.17 x this at the first and last frames
    stats_movies: int = 100         # movies used to fit the per-frame weights (random)
    box_a: float = 0.0              # box edge of the polished particles (A); 0: the extraction's. Polishing cuts the
                                    # particles from the movies again, so it can widen a box too small for the
                                    # CTF-delocalised high-resolution signal (lambda x defocus / d on each side)
    box_px: int = 0                 # the polished particles' box in pixels after Fourier cropping (even): their pixel
                                    # size is the box in A (box_a, else the extraction's) / box_px, as Extract's box_px
                                    # after its raw box. 0: the extraction's pixel size (as before: frames are cut at
                                    # the micrograph's pixel and cropped to it). A coarser pixel holds a wide box in
                                    # fewer pixels (480 A at 320 px: 1.5 A/px) - smaller stacks, faster refinements (GPU
                                    # memory only where the box is wider than the max_res_a band) - but its Nyquist
                                    # (2 x the pixel) limits the resolution: the run warns when it is within 1.2 x of
                                    # the refinement's
    refocus_box_a: float = 0.0      # EXPERIMENTAL CTF refocusing of the polished particles: the
                                    # compact box written (A; 0: off, or the input extraction's when that was refocused
                                    # - its window too; -1: off even then). Polishing works in its usual box (box_a,
                                    # else the extraction's: the window), multiplies each polished particle by its CTF
                                    # there and stores only this box (as Extract refocus; readers: engine
                                    # refocus_images stored). Not yet with optics a CtfRefine applies on the fly. -1 on
                                    # refocused particles writes the whole window (box_a, else the input's window) with
                                    # the plain CTF, so CtfRefine / Subtract / ... (jobs.REFOCUS_REFUSED) take them
    cache_gb: float = 0.0           # host RAM (GB) for the frame cuts of the first pass, reused by the second (no second
                                    # decoding of those movies); -1: a third of the available RAM, 0: none. Off: moving
                                    # the float16 cuts to the host and back cost more than reading those movies again
                                    # (GLP-1R, 49 of 100 movies cached: 78 + 62 s for ~45 s saved; beta-gal 24 movies:
                                    # 400 vs 336 s); the cached movies' particles also differed by float16 rounding
    batch: int = 24                 # particles per GPU batch
    dtype: str = "float16"         # precision of the polished particle stacks
    particle_format: str = "project"  # particle stacks written as: "project" = the project's setting (Compute &
                                    # storage), "mrcs" (MRC), "int8" (.npy, 2x smaller than float16), "int8-zstd" (.i8z,
                                    # ~2.6x); stored resolved when the job is made (particlestore.py)
    seed: int = 0                   # random seed (movies used for the weights)
    min_resolution_a: float = 0.0   # refused unless the refinement reaches this (A); 0 (default): no check.
                                    # Evidence (docs/guide-spa.md, Particle polishing; records/benchmarks/
                                    # polish-coarse-maps.md): EMPIAR-10204 at 3.0 A gained
                                    # +0.027 map-model FSC on shells the track fit did not use; the 4 - 4.5 A gains
                                    # (+0.03 - 0.07) were scored in the band the tracks were fitted on, where on
                                    # pure-noise frames the fit reproduces the reference, so they may partly be
                                    # reference bias; 6.8 - 8.9 A refinements did not improve, one at 8.6 A got worse
                                    # in a fixed mask. A refinement coarser than COARSE_NOTE_A gets a warning (log and summary)
    cls: int = 0                    # the refinement has classes (HeteroRefine, Class3D, InitialModel with several
                                    # models): the class (1-based) whose particles and half maps are used
    warp: bool = False              # frame warp (framewarp.py; Tegunov et al. 2021): a smooth displacement field per
                                    # micrograph fitted to its particles against their own half maps, grid size decided
                                    # by left-out particles; the tracks become residuals about it. Off: neutral (map-model
                                    # mean FSC after Refine3D beta-gal 0.7388 vs 0.7390, T20S 0.8546 vs 0.8547), though
                                    # the two half sets' fields agree (r 0.67, 0.88)
    warp_max_grid: int = 3          # largest spatial grid tried (n x n nodes over the micrograph); 0: no field, the
                                    # tracks fitted on correlation surfaces only (a control for the surfaces themselves)
    warp_knots: int = 3             # largest number of time knots tried over the movie
    warp_sigma_a: float = 2.0       # prior on the field's spread over the micrograph (A, per node)
    warp_per_half: bool = True      # one field per half set, each from that half's particles only (gold standard);
                                    # False: one field from all the particles
    warp_folds: int = 3             # folds of left-out particles deciding the grid
    warp_min_gain: float = 0.0      # a finer grid is kept when the left-out particles gain more than this (nats)
    warp_track_scale: float = 1.0   # the residual tracks' priors = this x sigma_c0_a, sigma_c1_a, sigma_c2_a (0: no
                                    # per-particle track, the field alone)
    warp_range_a: float = 6.0       # largest displacement the correlation surfaces hold (A)
    joint_rounds: int = 0           # prototype: this many rounds of the joint fit (framewarp.JointTerms: small pose
                                    # changes, track, defocus and field in one objective per micrograph, per half set);
                                    # needs warp. Off: 2 rounds beat Polish + Refine3D on T20S (0.8583 vs 0.8547 map-model
                                    # mean FSC), tie on beta-gal (0.7415 vs 0.7411 for RefineChain); two datasets only
    joint_sigma_rot_deg: float = 0.5    # the joint fit's prior on a particle's pose change (deg)
    joint_sigma_df_a: float = 100.0     # the joint fit's prior on a particle's defocus change (A)
    defocus_frames: str = "off"     # per-frame defocus (framedefocus.py): the specimen moving along the beam during the
                                    # exposure (doming of the ice), so each frame of a particle has its own defocus. off;
                                    # plane: a surface over the micrograph (its centre moving along z, a plane = the local
                                    # tilt, a curved dome: up to defocus_frames_degree) whose coefficients change smoothly
                                    # over the movie, per half set; particle: also each particle's own change (drift and
                                    # curvature over the movie, prior defocus_frames_sigma_particle_a). Fitted after the
                                    # motion (tracks, field, joint fit) on exact likelihood curves in defocus; each frame's
                                    # CTF corrected to the particle's defocus before the sum. Only the change over the
                                    # movie is fitted (zero mean over the frames, weighted by their signal): the particle's
                                    # defocus stays CtfRefine's / the joint fit's. Always per half set (also with
                                    # warp_per_half off); particle terms kept when left-out frames gain > 2 min_gain per
                                    # particle. Needs warp (or motion bayesian).
                                    # Off: real but neutral. Apoferritin EMPIAR-10216 (15,514, Refine3D 1.95 A, warp +
                                    # joint 2): surfaces on 73 of 190 half sets (mostly the whole micrograph along z),
                                    # centre change |median| 99 A over the movie, the two halves' changes r 0.90 (27
                                    # micrographs); Reconstruct at fixed poses 1.914 / 1.914 A, map-model (7A4M) 2.2-2.0 A
                                    # 0.7328 off / 0.7322 plane; Refine3D 1.905 / 1.906 A, 0.7475 / 0.7468. Beta-gal (79k,
                                    # 600 movies, 2.75 A): 274 of 1081, |median| 199 A, halves r 0.93 (113); fixed 2.549 /
                                    # 2.552 A, 6CVM 2.8-2.6 A 0.6131 / 0.6123; Refine3D 2.527 / 2.528 A, 0.6346 / 0.6346.
                                    # particle: no particle term passed its left-out frames. Polish +22 % time
    defocus_frames_degree: int = 2  # largest surface tried: 0 the micrograph moves as a whole, 1 a plane (+ tilt), 2 a
                                    # curved dome; each kept only when particles left out of its fit gain
    defocus_frames_knots: int = 3   # largest number of time knots over the movie (2: a change linear in time)
    defocus_frames_sigma_a: float = 200.0   # prior on the surface's coefficients (A of defocus per knot)
    defocus_frames_sigma_particle_a: float = 30.0   # particle: prior on a particle's own change, first to last frame
                                    # and the bow at mid-movie (A)
    defocus_frames_range_a: float = 400.0   # largest per-frame change the likelihood curves hold (A)
    defocus_frames_min_gain: float = 2.0    # a finer surface is kept when the left-out particles gain more than this
                                    # many nats per parameter it adds (synthetic frames without a change: at most 4 nats
                                    # for a 3-parameter surface)
    motion: str = "tracks"          # the particles' motion model. tracks: a smooth track per particle on its own (mean,
                                    # drift, curvature; priors sigma_c0_a / c1 / c2). bayesian: RELION's Bayesian
                                    # polishing model (bayesmotion.py; Zivanov et al. 2019) - a position per frame,
                                    # velocities with a Gaussian-process prior over the particles of each half set of a
                                    # micrograph (neighbours move alike) and an acceleration prior; hyperparameters
                                    # cross-validated on a subset of movies (cryoSPARC RBMC's scheme), kept only when
                                    # they also predict left-out frames better than the start. With warp: about the
                                    # field. Off by default: beta-gal tutorial (24 movies, 5,126 particles, Refine3D at
                                    # 3.0 A), map-model mean FSC vs 6CVM 4 - 2.95 / 3.5 - 2.8 A after a Refine3D from the
                                    # same poses: tracks 0.7212 / 0.5808 (2.979 A), bayesian 0.7231 / 0.5832 (2.962 A;
                                    # the search's own choice, sigma_vel 0.06 / sigma_acc 23, 0.7191 / 0.5774 before the
                                    # left-out-frame check), no polish 0.7014 / 0.5516 at fixed poses; 47 s vs 22 s
                                    # (RTX PRO 6000). One data set, a small gain
    bayes_sigma_vel: float = 0.5    # bayesian: velocity prior (A per e/A^2 of dose, RELION's s_vel); the search's start
    bayes_sigma_div: float = 5000.0     # bayesian: distance (A) over which neighbours' velocities decorrelate (s_div)
    bayes_sigma_acc: float = 2.0    # bayesian: acceleration prior (A per e/A^2, s_acc); 0: none
    bayes_fit: bool = True          # bayesian: fit the three hyperparameters (on bayes_particles particles' movies,
                                    # cross-validated); off: the values above as given
    bayes_particles: int = 4000     # bayesian: particles (whole movies of the first pass, random order) the
                                    # hyperparameter search uses (fewer when their surfaces do not fit half the GPU)
    bayes_fit_fraction: float = 0.5     # bayesian: share of the shift information the search's trajectories are fitted
                                    # on (low shells; the shells above a gap score them, against the other half map)
    bayes_refit_weights: bool = False   # bayesian: per-frame weights (scale, B) measured again on the search's movies
                                    # with the frames moved along their trajectories (on the score band's shells).
                                    # Off: neutral on the beta-gal tutorial (map-model 0.7231 vs 0.7228, 0.7191 vs
                                    # 0.7185 with the search's own choice), its B per frame noisier (17 movies), and
                                    # the search's movies decoded once more
    gpus: str = "auto"             # GPUs: "auto" one free GPU; "any:2", "all", "0,2": the movies shared among them, one
                                    # worker each (both passes; scheduler.SHARED_GPU), the same particles as on one GPU

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        params = dict(params)
        if from_version < 2:
            params.setdefault("defocus_frames", "off")
        return params


def movies_missing(project: Project, particles) -> str:
    """Why a particle job's particles cannot be polished for want of movies ("" when they can): micrographs imported as
    motion-corrected images (ImportMicrographs, or Import of single-image files through MotionCtf) or particles
    imported from RELION / cryoSPARC (their micrographs are registered, not their movies) have no frames to track the
    particles in. Polish and RefineChain's polish stage refuse them when made (CtfRefine works on them)."""
    pj = project.job(particles)
    ex = pj if pj.type == "Extract" else project.ancestor(pj, "Extract")
    if ex is None or ex.params.get("micrographs") in (None, "", 0):
        return ""
    try:
        from .ctfrefit import motion_source          # (a CTF refit: the job that read the movies, as its source)
        mc = motion_source(project, project.job(ex.params["micrographs"]))
    except KeyError:                                 # (a micrographs job deleted since: Polish says so when it runs)
        return ""
    if mc.params.get("from_micrographs"):
        return (f"Polish needs the movies: the micrographs of {ex.name} were imported as motion-corrected micrographs "
                f"({project.job(mc.params['from_micrographs']).name}), so there are no frames to track the particles in. "
                f"CtfRefine (per-particle defocus, beam tilt, magnification) works on them")
    if mc.params.get("imported"):
        return (f"Polish needs the movies: the particles of {ex.name} were imported from RELION / cryoSPARC with their "
                f"micrographs, not their movies. CtfRefine works on them")
    imp = project.job(mc.inputs[0]) if mc.inputs else None
    if imp is not None and imp.type == "Import" and project.summary_of(imp).get("single_images"):
        return (f"Polish needs the movies: {imp.name} imported single images (micrographs), so there are no frames to "
                f"track the particles in. CtfRefine works on them")
    from .storage import purged_movies
    gone = purged_movies(project, kinds=("movie",))  # raw movies purged (Best micrographs): no frames for those
    if gone:
        try:
            own = pj if os.path.isdir(os.path.join(pj.path, "particles")) else ex
            mv = np.unique(project.table(own, "particles").read(["uid"])["movie"]).astype(int)
        except (OSError, ValueError, KeyError):
            mv = np.zeros(0, int)
        hit = [int(m) for m in mv if int(m) in gone]
        if hit:
            tags = ", ".join(sorted({gone[m] for m in hit}))
            return (f"Polish needs the movies: the raw movies of {len(hit):,} of these particles' micrographs were purged "
                    f"({tags}). Restore that quarantine on its Best micrographs page, or polish a subset without them "
                    f"(the page's Make particle subset leaves purged micrographs out)")
    return ""


def _check_defocus_frames(s: PolishSettings):
    if s.defocus_frames not in ("off", "plane", "particle"):
        raise ValueError(f"Polish defocus_frames {s.defocus_frames!r}: off, plane or particle")
    if s.defocus_frames != "off" and not (s.warp or s.motion == "bayesian"):
        raise ValueError("Polish defocus_frames needs warp (or motion bayesian): the per-frame defocus is fitted on the "
                         "frames moved along the motion found per micrograph")
    if s.defocus_frames != "off" and s.defocus_frames_degree not in (0, 1, 2):
        raise ValueError(f"Polish defocus_frames_degree {s.defocus_frames_degree}: 0, 1 or 2")
    if s.defocus_frames != "off" and s.defocus_frames_knots < 2:
        raise ValueError(f"Polish defocus_frames_knots {s.defocus_frames_knots}: at least 2 (a change linear in time)")


def check_polish(s: PolishSettings) -> None:
    """Polish's settings-only refusals (polish_job; RefineChain checks its Polish stage with it before any job): the
    motion model, joint_rounds (quadratic tracks: not with bayesian; read only with warp or bayesian - run_polish refused
    the first after the movies were opened, ignored the second), defocus_frames."""
    if s.motion not in ("tracks", "bayesian"):
        raise ValueError(f"Polish motion {s.motion!r}: tracks or bayesian")
    if s.motion == "bayesian" and s.joint_rounds:
        raise ValueError("Polish joint_rounds fits the quadratic tracks: it does not go with motion bayesian")
    from .jobspec import refuse
    if s.joint_rounds and not s.warp:
        refuse("Polish joint_rounds is a round of the frame warp's fit: it needs warp on")
    _check_defocus_frames(s)


COARSE_NOTE_A = 4.5     # a refinement coarser than this gets a warning (log and summary, run_polish): gains there are
                        # not established


def coarse_note(res_a) -> str | None:
    """The warning a Polish of a refinement at res_a A carries (None at COARSE_NOTE_A or finer, or unknown): Polish has
    no resolution limit by default (min_resolution_a 0), so the evidence is stated where it is run."""
    if not res_a or float(res_a) <= COARSE_NOTE_A:
        return None
    return (f"the refinement ({float(res_a):.2f} A) is coarser than {COARSE_NOTE_A:g} A, where polishing gains are not "
            f"established: compare the next refinement with the current one in the same mask (min_resolution_a sets a "
            f"limit).")


def _polish_inputs(project: Project, refine, s: PolishSettings):
    """polish_job's checks of its input (ValueError: the refusal): (refinement, its particles job, the particle job
    whose particles are cut again from the movies)."""
    from .jobinputs import resolution
    from .jobs import refinement_input
    check_polish(s)
    rj = project.job(refine)
    pj = refinement_input(project, rj, s.cls, "polishing")
    res = resolution(project.summary_of(rj), s.cls) if s.cls else resolution(project.summary_of(rj))
    if s.min_resolution_a and project.summary_of(rj) and (res is None or res > s.min_resolution_a):
        raise ValueError(f"{rj.name} is at {res} A, worse than {s.min_resolution_a} A: polishing needs a "
                         f"high-resolution map (improve it first - classes, symmetry - or set min_resolution_a 0)")
    # a Select job: the extraction it descends from (only the refinement's own particles are polished: _particles)
    ex = pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)
    if ex is None:
        raise ValueError(f"{rj.name}: its particles ({pj.name}) do not descend from an extraction")
    if ex.type == "Subtract" and ex.params.get("revert"):
        raise ValueError(f"{rj.name} refined {ex.name}'s particles, the original images a Subtract job gave back: "
                         f"polish from a refinement whose particles are job {ex.params.get('source')}'s (a Refine3D of "
                         f"them at {rj.name}'s poses)")
    if ex.type in ("Subtract", "SubParticles"):
        raise ValueError(f"{rj.name} refined subtracted particles or sub-particles ({ex.name}): polishing cuts the particles from the "
                         f"movies again, whole - polish from the refinement of the whole particles")
    why = movies_missing(project, ex)
    if why:
        raise ValueError(why)
    return rj, pj, ex


def polish_refusal(project: Project, refine, s: PolishSettings) -> str:
    """Why a Polish of `refine` with these settings would be refused when made ("" when it would be made): polish_job's
    own checks (the suggestions ask this, jobinputs.suggest_next)."""
    try:
        _polish_inputs(project, refine, s)
    except ValueError as e:
        return str(e)
    return ""


def polish_job(project: Project, refine, s: PolishSettings, label: str = "") -> Job:
    """refine: the refinement whose particles, poses and half maps are used (Refine3D, LocalRefine on whole
    particles, a class of a HeteroRefine / Class3D / multi-model InitialModel: s.cls)."""
    rj, pj, ex = _polish_inputs(project, refine, s)
    e = ex.params
    keep = {k: e[k] for k in ("picks", "micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark")}
    if s.box_a:
        keep["box"] = pk.suggest_box(s.box_a, e["out_apix"])
        keep["box_a_used"] = round(keep["box"] * e["out_apix"], 2)
    if s.box_px and (int(s.box_px) != s.box_px or int(s.box_px) % 2 or s.box_px < 16):
        raise ValueError(f"Polish box_px {s.box_px}: an even number of pixels, at least 16 (0: the extraction's pixel "
                         f"size)")
    rf_in = float(e.get("refocus") or 0)
    if s.refocus_box_a < 0:                 # off: the window written whole, plain (the input's window: its compact box
        if rf_in and not s.box_a:           # x its refocus ratio)
            keep["box"] = 2 * int(round(rf_in * e["box"] / 2))
            keep["box_a_used"] = round(keep["box"] * e["out_apix"], 2)
    elif s.refocus_box_a or rf_in:         # the window polishing works in, and the compact box it writes
        work = keep["box"] if (s.box_a or not rf_in) else 2 * int(round(rf_in * e["box"] / 2))
        compact = pk.suggest_box(s.refocus_box_a, e["out_apix"]) if s.refocus_box_a else int(e["box"])
        if compact >= work:
            raise ValueError(f"Polish refocus_box_a ({compact} px) must be smaller than the box polishing works in "
                             f"({work} px: box_a, else the extraction's box)")
        keep.update(work_box=int(work), box=int(compact), box_a_used=round(compact * e["out_apix"], 2),
                    refocus=round(work / compact, 3))
    if s.box_px:                            # Fourier-cropped to box_px: the same box in A, coarser pixels
        win = int(keep.get("work_box") or keep["box"])
        from .ctfrefit import motion_source
        mic_apix = None
        try:
            mc = motion_source(project, project.job(e["micrographs"]))
            mic_apix = float(mc.params["apix"]) * float(mc.params.get("bin") or 1.0)
        except (KeyError, TypeError, ValueError):
            pass
        # the pixel size exactly as run_polish cuts it: the frames' box (source_box at the extraction's pixel) /
        # box_px, unrounded - a rounded value moved source_box's ceiling by 2 px in ~45 % of cases (micrographs 1.0066
        # A/px, frames' box 1420, box_px 592: 1422)
        ap = (pk.source_box(win, mic_apix, e["out_apix"]) * mic_apix if mic_apix else win * e["out_apix"]) \
            / int(s.box_px)
        if mic_apix and ap < mic_apix * (1 - 1e-6):
            most = int(win * e["out_apix"] / mic_apix) // 2 * 2
            raise ValueError(f"Polish box_px {s.box_px}: {ap:.3g} A/px, finer than the micrographs' {mic_apix:.3g} "
                             f"A/px - at most {most} px for a {win * e['out_apix']:.0f} A box")
        if keep.get("work_box"):            # (refocus: the compact box at the new pixel size too)
            compact = 2 * int(round(keep["box"] * e["out_apix"] / ap / 2))
            keep.update(work_box=int(s.box_px), box=compact, refocus=round(int(s.box_px) / compact, 3))
        else:
            keep["box"] = int(s.box_px)
        keep["out_apix"] = ap
        keep["box_a_used"] = round(keep["box"] * ap, 2)
    return project.new_job("Polish", dict(params_of(s), refine=rj.id, particles=ex.id, **keep),
                           [rj] + ([pj] if pj.id != rj.id else []),
                           label or f"{keep['box_a_used']:.0f}A_{keep['out_apix']:.3g}apx_on{rj.id:03d}"
                           + (f"c{s.cls}" if s.cls else ""))


# --------------------------------------------------------------------------------------------- helpers
class _Prof:
    """Section times of a Polish run, CELERIS_PROFILE_POLISH=1: the section's device synchronised at both ends (so
    a section's time is its GPU work), totals logged at the end. Off (default): no syncs, nothing kept."""

    def __init__(self):
        self.on = os.environ.get("CELERIS_PROFILE_POLISH", "") == "1"
        self.t, self.n, self.lock = {}, {}, threading.Lock()

    def __call__(self, name: str, dev=None):
        return _Section(self, name, dev) if self.on else _NO_SECTION

    def add(self, name: str, dt: float):
        with self.lock:
            self.t[name] = self.t.get(name, 0.0) + dt
            self.n[name] = self.n.get(name, 0) + 1

    def report(self, log, movies: int, several: bool = False):
        if self.on and self.t:
            log("[polish] profile (s total, s per movie, calls" + ("; the GPUs' threads added: their sections overlap"
                                                                   if several else "") + "): " + "; ".join(
                f"{k} {v:.1f} {v / max(movies, 1):.3f} {self.n[k]}" for k, v in sorted(self.t.items(), key=lambda x: -x[1])))
        self.t, self.n = {}, {}


class _Section:
    def __init__(self, p, name, dev):
        self.p, self.name, self.dev = p, name, dev

    def _sync(self):
        if self.dev is not None and gpu.is_gpu(self.dev):     # (this thread's stream: not _Upload's side stream)
            try:
                gpu._mod(self.dev).current_stream(self.dev).synchronize()
            except (AttributeError, TypeError, RuntimeError):
                gpu.synchronize(self.dev)

    def __enter__(self):
        self._sync()
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        self._sync()
        self.p.add(self.name, time.perf_counter() - self.t0)


class _NoSection:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


_NO_SECTION = _NoSection()
PROF = _Prof()


class _BandVolume:
    """A Volume built on a small box (Nyquist just past the band used) whose projections are zero-padded to the
    frame box bi: the same spectra (norm='forward': cropping / padding is exact resampling), at (b/bi)^3 of the
    memory. Two pad-2 volumes at bi = 360 held 6 GB and peaked at 18.7 GB while being built (GPU overflow).
    scale_box: the box whose pixels the projections' amplitude is for (the frames' cut, bi), when they are padded to
    a smaller working grid bi (Polish's spectra cropped after the cut: _cut crop); None: bi."""

    def __init__(self, vol, bi: int, scale_box: int | None = None):
        self.vol, self.bi, self.scale_box = vol, bi, scale_box or bi

    def project(self, A: torch.Tensor, kz: torch.Tensor | None = None, *, keep=None) -> torch.Tensor:
        """kz (bi, bi//2+1), cycles / box of the frame: each frequency sampled kz off the central plane (an Ewald
        sphere cap: optics.Particles with ewald). With keep on the small reference grid, kz is already selected
        and the compact projection needs only the same amplitude scaling as a padded one."""
        b, bi = self.vol.b, self.bi
        if keep is not None:
            p = self.vol.project(A, keep=keep, kz=kz)
            return p if self.scale_box == b else p * (self.scale_box / b)
        if kz is not None and b != bi:      # (the frame's grid cropped to the small box's; cycles / box are the same
            h = b // 2                      # number on both: the box in A is shared, only the pixels differ)
            kz = torch.cat([kz[:h, :b // 2 + 1], kz[bi - h:, :b // 2 + 1]])
        P = self.vol.project(A, kz=kz)                                # (n, b, b//2+1)
        if b == bi and self.scale_box == b:
            return P
        P = P * (self.scale_box / b)        # a projection sums along the ray: its amplitude scales with the box
        if b == bi:
            return P
        out = torch.zeros((len(P), bi, bi // 2 + 1), dtype=P.dtype, device=P.device)
        h = b // 2
        out[:, :h, :b // 2 + 1] = P[:, :h]
        out[:, bi - h:, :b // 2 + 1] = P[:, b - h:]
        return out


def n_shells(bi: int, bw: int) -> int:
    """Shells of the frame weights for frames cut at bi px with spectra cropped to bw: every coefficient of the bw grid
    in its own shell (radius up to bw / sqrt 2), the frame's Nyquist bi // 2 the last as without cropping - every
    coefficient the crop keeps in the shell it had uncropped. Shells past bw / 2 are only partly kept (the bw grid's
    corners): their sums hold fewer coefficients than an uncropped run's (beyond the band: the weights there are the
    fitted model's, not these sums')."""
    return min(bi // 2, int(math.ceil(bw / math.sqrt(2)))) + 1


def band_box(bi: int, apix: float, max_res: float) -> int:
    """The box of _half_maps' volumes for frames cut at bi px of apix A and a band to max_res: the smallest even box
    whose Nyquist is a little (4 px) beyond max_res, at most bi."""
    return min(bi, int(math.ceil(2 * bi * apix / max_res / 2)) * 2 + 8)


# ---- GPU memory (plan_memory): Polish sizes its half maps' padding and its batches from engine.gpu_free, as the 3D
# refinements do (abinitio.refine_pad). Every GPU is planned, all take the smallest padding any of them needs (the
# polished particles do not depend on which GPU a movie went to), each its own batch at that padding.
POLISH_PADS = (2, 1.75, 1.5, 1.25, 1)   # the half maps' paddings, best first: the first that fits with a batch of at
                                        # least MIN_PAD_BATCH particles. Below 2 the volumes are gridding-corrected
                                        # (Volume grid_correct, as refine_particles' smaller pads); pad 2 is not, as
                                        # before. Projection error against a direct DFT, all frequencies below 0.9
                                        # Nyquist (scripts/projection_accuracy.py 48): pad 2 uncorrected 3.3 %, 1.75 /
                                        # 1.5 / 1.25 / 1 corrected 2.7 / 3.7 / 5.5 / 9.3 % (uncorrected 4.4 / 5.7 / 8.0
                                        # / 12.4 %); 7.7 % at pad 2 vs 3.5 / 4.9 / 7.5 / 13.2 % at 0.5-0.75 Nyquist;
                                        # less for a particle small in its box (Polish's: widened for the CTF)
PAD_ERROR = {2: 3.3, 1.75: 2.7, 1.5: 3.7, 1.25: 5.5, 1: 9.3}     # % (above: pad 2 as Polish builds it, uncorrected)
MIN_PAD_BATCH = 4       # a smaller padding is taken before the batch falls below this (the batch only costs time)
BATCH_BYTES = 26        # bytes per particle, frame and spectrum coefficient (bw x (bw//2+1)) of a batch at its peak:
                        # the cuts (complex64, 8) and the products of the first pass's sums / the second's track terms and
                        # polished sums. Measured (RTX 5090, frames cut at 960 px, 59 frames of 4096^2, batch 8): pass 1
                        # 20.1, pass 2 tracks / warp 23.5 / 19.3 at a working grid of 640, 32.1 / 25.0 at 488 (the band
                        # fills the grid) - 24.5 / 19.1 (488 / 640) once _TrackBand.terms made its product in place;
                        # before (no crop, the last batch held while the next was cut) 24.1 / 24.7 at 960
WEIGHT_BYTES = 12       # per frame and coefficient: the second pass's a_full, wl_full and wsum (float32)
PLAN_FIXED = 0.6e9      # the frequency grids, cuFFT plans, the allocator's rounding, set_real's slabs
PLAN_SHARE = 0.9        # of engine.gpu_free planned for (as abinitio.refine_pad)


@dataclass
class MemoryPlan:
    pad: float              # the half maps' padding (Volume)
    batch: int              # particles per batch
    free: int               # bytes engine.gpu_free gave
    planned: int            # bytes this plan needs at its peak
    parts: dict             # GB of the parts (volumes, frames, batch, ...)
    upload: int = 0         # bytes left for the next movie's upload (one GPU: _Upload), 0: none

    def describe(self) -> str:
        return (f"pad {self.pad:g}, batch {self.batch}, {self.planned / 2**30:.1f} of {self.free / 2**30:.1f} GiB free "
                f"planned ({', '.join(f'{k} {v:.1f}' for k, v in self.parts.items())} GiB)")


def _device_free(dev):
    """Bytes Polish may plan for on dev (engine.gpu_free: CELERIS_VRAM_GB and a shared GPU's share included), None
    off the GPU (no limit known: pad 2 and the batch as set)."""
    from .engine import gpu_free
    return int(gpu_free(dev)) if gpu.is_gpu(dev) else None


def _frame_dims(project: Project, mc: Job, movies) -> dict | None:
    """What plan_memory needs of the movies: frames used (its micrographs' most common frame count, recorded after
    the MotionCtf job's frame window), pixels of a corrected frame (the micrographs' ny x nx) and of a raw one (x bin^2), bytes per
    frame pixel held (4; 8 when the motion is corrected again: no stored motion, its spectra kept too). None: not
    known."""
    if not len(movies):
        return None
    try:
        df = project.micrographs(mc, movies=[int(m) for m in movies[:50]])
    except Exception:                               # noqa: BLE001 - a plan without frames is still made
        return None
    if not len(df):
        return None
    nf = []
    for meta in df["meta"]:
        try:
            nf.append(int(json.loads(meta or "{}").get("frames") or 0))
        except (TypeError, ValueError, AttributeError):
            pass
    nf = [x for x in nf if x > 0]
    ny, nx = df["ny"].max(), df["nx"].max()
    if not nf or not (ny > 0 and nx > 0):
        return None
    vals, cnt = np.unique(nf, return_counts=True)
    kept = int(vals[np.argmax(cnt)])                # (meta "frames" counts the frames after the job's window already)
    bin_ = float(mc.params.get("bin") or 1.0)
    st = _stored_motion(mc, project.movie(int(df["movie_id"].iloc[0])))
    return dict(frames=kept, px=int(ny) * int(nx), raw_px=int(round(int(ny) * int(nx) * bin_ * bin_)),
                bytes=4 if st is not None else 8)


def volume_bytes(b: int, pad: float) -> int:
    """A Volume's spectrum (2 G^3 float32) at box b and padding pad."""
    from .abinitio import grid_size
    return 8 * grid_size(b, pad) ** 3


def half_maps_peak(b: int, pad: float) -> int:
    """_half_maps' peak (bytes) for volumes of box b: the first volume while the second is made - its map weighted in
    Fourier space (the map, its complex spectrum, the weights, cuFFT's work area: ~28 b^3) or its spectrum built by
    set_real (8 G^3, the map 4 b^3 and the slabs, in PLAN_FIXED) - and both volumes after."""
    v = volume_bytes(b, pad)
    return v + max(v + 4 * b ** 3, 28 * b ** 3)


def half_maps_pad(b: int, free: float | None) -> float:
    """The padding of _half_maps' volumes (box b) for a job that sizes its other work from what is left (CtfRefine):
    2 whenever its build fits in PLAN_SHARE x free (as before this plan), else the first of POLISH_PADS that does,
    else 1. free None (the CPU: no limit known): 2."""
    if free is None:
        return 2
    for pad in POLISH_PADS:
        if half_maps_peak(b, pad) + PLAN_FIXED <= PLAN_SHARE * free:
            return pad
    return POLISH_PADS[-1]


def plan_memory(free: float, b: int, bw: int, n_fr: int, frame_px: int, raw_px: int = 0, batch: int = 24,
                frame_bytes: int = 4, upload: bool = False, pads=POLISH_PADS, reserve: float = 0,
                per_extra: float = 0) -> MemoryPlan:
    """The padding and batch of a Polish worker on a GPU with `free` bytes (engine.gpu_free): half maps of box b
    (band_box), spectra on the working grid bw, movies of n_fr frames of frame_px pixels (frame_bytes each: 4 the real
    frames, 8 with their spectra when the motion is corrected again) and raw_px pixels as read (uploaded as <= 2-byte
    integers before the frames are made, while no batch is held). reserve: bytes held beside the batches (a
    micrograph's warp / joint correlation surfaces: surface_bytes); per_extra: more bytes per particle of a batch (the
    joint fit's reference derivatives). The first of pads that fits with a batch of at least min(batch,
    MIN_PAD_BATCH), at the largest batch <= batch that fits; else pad 1 at any batch >= 1; else ValueError with the
    numbers and what to change. upload: one GPU - what is left (if a raw movie fits) goes to uploading the next movie
    ahead (MemoryPlan.upload)."""
    budget = PLAN_SHARE * float(free)
    G = 2 ** 30
    Q = bw * (bw // 2 + 1)
    per = BATCH_BYTES * n_fr * Q + per_extra
    frames = n_fr * frame_px * frame_bytes
    raw = 2 * n_fr * raw_px
    fixed = PLAN_FIXED + WEIGHT_BYTES * n_fr * Q + reserve
    for k, pad in enumerate(pads):
        vols = 2 * volume_bytes(b, pad)
        build = half_maps_peak(b, pad) + PLAN_FIXED
        room = budget - vols - frames - fixed
        if build > budget or room < max(per, raw):      # (the raw upload in the worker comes before the batch)
            continue
        n = int(min(batch, room // per))
        if n < min(batch, MIN_PAD_BATCH) and k < len(pads) - 1:
            continue
        planned = int(max(build, vols + frames + fixed + max(n * per, raw)))
        parts = dict(volumes=vols / G, frames=frames / G, batch=n * per / G, other=(fixed - reserve) / G)
        if reserve:
            parts["surfaces"] = reserve / G
        plan = MemoryPlan(pad, n, int(free), planned, parts)
        if upload and raw > 0 and budget - planned >= raw:
            plan.upload = int(budget - planned)
            plan.planned += raw
            plan.parts["next movie"] = raw / G
        return plan
    p1 = min(pads)
    run = 2 * volume_bytes(b, p1) + frames + fixed + max(per, raw)
    build = half_maps_peak(b, p1) + PLAN_FIXED
    raise ValueError(
        f"Polish does not fit in this GPU's memory: {free / G:.1f} GiB free (engine.gpu_free), and even at padding "
        f"{p1:g} with one particle per batch it needs {max(run, build) / PLAN_SHARE / G:.1f} GiB (building the half "
        f"maps {build / G:.1f} GiB at box {b}; then the half maps {2 * volume_bytes(b, p1) / G:.1f} GiB, the movie's "
        f"{n_fr} frames {frames / G:.1f} GiB, a particle {per / G:.2f} GiB at the working box {bw}"
        + (f", correlation surfaces {reserve / G:.1f} GiB" if reserve else "") + "). Use a coarser max_res_a "
        f"(smaller half maps and working box), a smaller box_a or box_px, or a GPU with more memory")


def plan_devices(frees: list, *a, pads=POLISH_PADS, **k) -> list:
    """plan_memory for every GPU (frees: their free bytes; the other arguments plan_memory's), all at the same padding -
    the smallest any of them needs, so the polished particles do not depend on which GPU a movie went to - each with
    its own batch at that padding."""
    first = [plan_memory(f, *a, pads=pads, **k) for f in frees]
    pad = min(pl.pad for pl in first)
    return [pl if pl.pad == pad else plan_memory(f, *a, pads=(pad,), **k) for f, pl in zip(frees, first)]


def surface_bytes(n_part: int, n_fr: int, warp_range_a: float, max_res: float, joint: bool = False) -> int:
    """A micrograph's correlation surfaces on the GPU (framewarp: S and S_lo (N, n, P, P) float32 on grids of step
    res / 8 over +-warp_range_a, for the fit and the full band; the joint fit adds 4 surfaces per frame and particle:
    3 small rotations and defocus) - n_part: the most particles on one micrograph."""
    def side(res):
        return 2 * int(math.ceil(warp_range_a / max(0.2, res / 8))) + 1
    per = 4 * n_fr * (2 * side(max_res) ** 2 + 2 * side(max(10.0, 2 * max_res)) ** 2)
    if joint:
        per += 4 * n_fr * 4 * side(max_res) ** 2
    return int(n_part * per)


def _half_filter(
    n: int, apix: float, max_res: float, box_a: float, fsc: np.ndarray, dev: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared FSC weights in one octant and the FFT indices that unfold it on each axis.

    Preserve fftfreq rounding (arange would change some shells), the original order of
    operations and NumPy's double precision interpolation. Signs disappear on squaring.
    """
    k = (torch.fft.fftfreq(n, device=dev) * n)[:n // 2 + 1].square()
    kr = torch.sqrt(k[:, None, None] + k[None, :, None] + k[None, None, :]) / (n * apix)
    kk = (kr * box_a).cpu().numpy()
    f = np.interp(kk, np.arange(len(fsc)), np.clip(fsc, 0, 1), right=0.0)
    w = torch.as_tensor(np.sqrt(2 * f / (1 + f)), device=dev, dtype=torch.float32)
    i = torch.arange(n, device=dev)
    return w * (kr <= 1 / max_res), torch.minimum(i, n - i)


def _half_maps(project: Project, rj: Job, bi: int, apix: float, max_res: float, dev, cls: int = 0, pad: float = 2,
               scale_box: int | None = None, frame=None) -> list:
    """The refinement's two half maps (class cls of a job with classes), masked, FSC-weighted and low-passed to
    max_res, for projection at box bi and pixel size apix (built on the smallest box whose Nyquist is a little beyond
    max_res: _BandVolume). Any refinement: Refine3D, LocalRefine (its FSC is over its local box), a class of a
    HeteroRefine / Class3D / InitialModel (its classNN_fsc.json) - subtract._refinement_halves reads them. pad: the
    volumes' padding (Volume; plan_memory chooses it from the free memory); scale_box: _BandVolume's. Each map is
    weighted with its grids freed before its volume is built (the first volume, a full complex spectrum and the
    frequency grids together set the peak at pad 1)."""
    from .abinitio import Volume
    from .jobs import map_to_box
    from .subtract import _refinement_halves
    bi_full, apix_full = bi, apix
    bi = band_box(bi_full, apix_full, max_res)
    apix = bi_full * apix_full / bi                                   # same box in A, coarser pixels
    out = []
    h1, h2, mask, ap, fsc, box_a_r, _ = _refinement_halves(project, rj, cls)
    fsc = np.nan_to_num(np.asarray(fsc, np.float64))
    octant, idx = _half_filter(bi, apix, max_res, box_a_r, fsc, dev)
    for half, v in enumerate((h1, h2)):
        # frame (CtfRefine on a re-centring Subtract's images: a subtract.RecentredFrame on this band grid): the maps
        # about the region's centre, as the caller's shifts
        if frame is not None and (frame.b != bi or abs(frame.apix - apix) > 1e-6 * apix):
            raise ValueError("_half_maps: the frame is not on the band grid")
        v = (map_to_box(v * mask, ap, bi, apix) if frame is None else frame.map(v * mask, ap)).to(dev)
        # Broadcast advanced indexing would expand three full int64 grids on the GPU.
        w = octant.index_select(2, idx).index_select(1, idx).index_select(0, idx)
        if half == 1:
            del octant  # release before the second padded volume sets the peak
        F = torch.fft.fftn(v)
        del v
        F *= w
        del w
        v = torch.fft.ifftn(F).real.contiguous()
        del F
        vol = Volume(bi, dev, pad=pad, spectrum=False, grid_correct=pad < 2)     # (POLISH_PADS: corrected below 2)
        vol.set_real(v)
        del v
        out.append(_BandVolume(vol, bi_full, scale_box))
    return out


def _cut(R: torch.Tensor, pos_px: torch.Tensor, bi: int, sign: float = 1.0, crop: int | None = None) -> torch.Tensor:
    """Boxes (B, n, bi, bi) of frames R (n, ny, nx) centred at pos_px (B, n, 2) (x, y in pixels): integer cut
    (edges clamped) and the sub-pixel rest as a phase ramp, times sign. Returns their spectra (B, n, bi, bi//2+1), or
    with crop the spectra cropped to (B, n, crop, crop//2+1) (pp.crop_half: the same coefficients, the frequencies
    past the crop's Nyquist dropped). Cut and transformed a frame at a time: the batch's real boxes and their full
    spectra never exist together (they set Polish's peak: 24 bytes per frame and coefficient of a batch; now the
    spectra kept plus one frame's work). The ramp as its column and row factors (exp(2 pi i (kx dx + ky dy)) =
    exp(2 pi i kx dx) exp(2 pi i ky dy)): two in-place products instead of a complex exponential per frequency (the
    same values to float32 rounding)."""
    n, ny, nx = R.shape
    B = pos_px.shape[0]
    dev = R.device
    h = bi // 2
    bw = crop or bi
    i0 = torch.round(pos_px).long()
    X = torch.empty((B, n, bw, bw // 2 + 1), dtype=torch.complex64, device=dev)
    ky, kx = pp._grid(bi, bi, 1.0, dev)
    if bw != bi:                                                 # (the cut's frequencies the crop keeps)
        ky, kx = torch.cat([ky[:(bw + 1) // 2], ky[bi - bw // 2:]]), kx[:, :bw // 2 + 1]
    d = pos_px - i0.float()                                                         # (B, n, 2)
    px = torch.exp((2j * math.pi) * (kx[0] * d[..., 0, None])) * sign
    py = torch.exp((2j * math.pi) * (ky[:, 0] * d[..., 1, None]))
    if (gpu.uses_cuda(R.device) and R.dtype == torch.float32 and R.is_contiguous() and not R.requires_grad and not R.is_neg()
            and ny > 0 and nx > 0 and i0.shape == (B, n, 2) and i0.device == dev
            and px.shape == (B, n, bw // 2 + 1) and py.shape == (B, n, bw)
            and 0 < B <= 65535 and 0 < bw <= bi and B * bi * (bi // 2 + 1) < 2**30
            and 2**20 <= X.numel() < 2**30 and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("CELERIS_POLISH_FUSED", "1") != "0"
            and all(t.dtype == torch.complex64 and not t.requires_grad for t in (px, py))):
        if gpu.sm80_or_newer(dev) and splat.enabled(R):
            try:
                splat.cut_frames(R, i0.contiguous(), bi, px.contiguous(), py.contiguous(), X)
                return X
            except Exception as exc:
                if isinstance(exc, gpu.OutOfMemoryError) or _cuda_fault(exc):
                    raise
                gpu.kernel_fallback("polish cut", exc)
    r = torch.arange(bi, device=dev) - h
    for i in range(n):
        ys = (i0[:, i, 1, None] + r[None]).clamp(0, ny - 1)                       # (B, bi)
        xs = (i0[:, i, 0, None] + r[None]).clamp(0, nx - 1)
        f = torch.fft.rfft2(R[i][ys[:, :, None], xs[:, None, :]], norm="forward")
        X[:, i] = f if bw == bi else pp.crop_half(f, bw, bw)
        del f
    X *= px[..., None, :]
    X *= py[..., None]
    return X


def frame_fit_shells(k_a: torch.Tensor, max_res: float) -> torch.Tensor:
    """The shells (k_a in 1/A, index 0 = the origin) the frame weights are fitted on: 1/30 A to max_res, or for a
    refinement coarser than ~30 A every shell past the origin up to max_res. Never a shell past max_res (the half
    maps are low-passed there); may hold one shell (scales only) or none (the caller refuses)."""
    fit = (k_a >= 1 / 30.0) & (k_a <= 1 / max_res)
    if int(fit.sum()) < 2:
        idx = torch.arange(len(k_a), device=k_a.device)
        fit = (idx >= 1) & (k_a <= 1 / max_res)
    return fit


def frame_weights(s_fr, B_fr, c_all, k_a, sig2, log=print):
    """(s, B, c, a_mod, w) from a frame fit: a_mod (n, NS) = c(k) s_i exp(-B_i k^2 / 4) >= 0, the frames' signal model
    (the tracks' likelihood weights), and w the matched filter a_mod / sigma2 scaled so the weighted sum's noise power is
    a plain sum's. A fit with no frame of positive signal (no positive cross-correlation with the reference: zero
    weights would sum to blank particles) falls back to unit scales, B 0, c 1 and unweighted sums, with a log line."""
    a_mod = (c_all[None] * s_fr[:, None] * torch.exp(-B_fr[:, None] * k_a[None] ** 2 / 4)).clamp_min(0)
    if not bool((s_fr > 0).any()) or not bool((a_mod > 0).any()):
        log("[polish] no frame correlates positively with the reference: frames summed unweighted (scale 1, no "
            "relative B-factors)")
        s_fr, B_fr = torch.ones_like(s_fr), torch.zeros_like(B_fr)
        c_all = torch.ones_like(c_all)
        a_mod = torch.ones_like(sig2)
        return s_fr, B_fr, c_all, a_mod, torch.ones_like(sig2)
    w = a_mod / sig2.clamp_min(1e-30)                                                    # matched filter per frame
    # noise power of the weighted sum = that of a plain sum, at every frequency
    w = w * torch.sqrt((sig2.sum(0) / ((w ** 2) * sig2).sum(0).clamp_min(1e-30)))[None]
    return s_fr, B_fr, c_all, a_mod, w


def _frame_bfactors(y: torch.Tensor, wgt: torch.Tensor, k: torch.Tensor, iters: int = 20):
    """Per-frame signal y (n, K) on shells k (1/A) = c(k) s_i exp(-B_i k^2 / 4): alternating least squares, B on a
    5 A^2 grid, c(k) per shell. Returns s (best frame 1), B (lowest 0), c. The model is degenerate in a B common to
    all frames (it moves into c), hence relative B-factors. With one shell B and s are not separable: scales only
    (B 0, s_i = y_i / max y)."""
    if y.shape[1] < 2:
        s = y[:, 0].clamp_min(0)
        m = float(s.max()) if float(s.max()) > 0 else 1.0
        return s / m, torch.zeros(len(y), device=y.device), torch.full((y.shape[1],), m, device=y.device)
    Bs = torch.arange(-500.0, 3000.0, 5.0, device=y.device)
    E = torch.exp(-Bs[:, None] * (k ** 2)[None] / 4)                                 # (nB, K)
    E2 = E.square()
    c = y.mean(0)
    n = len(y)
    B = torch.zeros(n, device=y.device)
    for _ in range(iters):
        # Eliminate each candidate's scale analytically. The residual's y^T W y term is constant over B:
        # argmin RSS = argmax (y^T W cE)^2 / ((cE)^T W cE). GEMMs avoid n x nB x K temporaries.
        num = (y * (wgt * c)[None]) @ E.T
        den = (E2 @ (wgt * c.square())).clamp_min(1e-30)
        sc = num / den[None]
        err = -num.square() / den[None]
        b = err.argmin(1)
        s = sc[torch.arange(n, device=y.device), b]
        B_new = Bs[b] - Bs[b].min()
        e = s[:, None] * torch.exp(-B_new[:, None] * k[None] ** 2 / 4)
        c = (y * e).sum(0) / (e * e).sum(0).clamp_min(1e-30)
        if bool((B_new == B).all()):
            break
        B = B_new
    m = float(s.max()) if float(s.max()) > 0 else 1.0
    return s / m, B_new, c * m


def _basis(n: int, dev) -> torch.Tensor:
    t = torch.linspace(0, 1, n, device=dev) - 0.5
    return torch.stack([torch.ones_like(t), t, t * t - 1.0 / 12], 1)               # (n, 3)


class _AdamStep:
    """torch.optim.Adam's step for one tensor as its foreach implementation (torch/optim/adam.py _multi_tensor_adam,
    capturable off, no weight decay / amsgrad / maximize) does it: lerp, mul, addcmul, bias corrections from a float
    step count, sqrt, div, add eps, addcdiv. The parameter's .grad is read as Adam reads it."""

    def __init__(self, p: torch.Tensor, lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = p, lr, betas[0], betas[1], eps, 0
        self.m, self.v = torch.zeros_like(p), torch.zeros_like(p)

    def step(self):
        g, self.t = self.p.grad, self.t + 1
        torch._foreach_lerp_([self.m], [g], 1 - self.b1)
        torch._foreach_mul_([self.v], self.b2)
        torch._foreach_addcmul_([self.v], [g], [g], 1 - self.b2)
        bc1, bc2 = 1 - self.b1 ** float(self.t), 1 - self.b2 ** float(self.t)
        den = torch._foreach_sqrt([self.v])
        torch._foreach_div_(den, [bc2 ** 0.5])
        torch._foreach_add_(den, self.eps)
        torch._foreach_addcdiv_([self.p], [self.m], den, [(self.lr / bc1) * -1])


@torch.no_grad()
def _fit_tracks(G, basis, prior, ky, kx, lo):
    """MAP polynomial tracks, with the exact Fourier likelihood gradient (no per-iteration autograd tape).
    Keep the existing Adam schedule: 50 steps at low resolution, then 70 in the full fitting band.
    """
    cf = torch.zeros((len(G), 3, 2), device=G.device)
    from torch.utils._foreach_utils import _get_foreach_kernels_supported_devices
    if G.device.type in _get_foreach_kernels_supported_devices():
        # torch.optim.Adam(lr 0.15)'s own foreach step on this one tensor, without the optimizer's per-step Python
        # (param groups, hooks, a step tensor): the same kernels in the same order, bit for bit; 23 -> 16 ms a call
        opt = _AdamStep(cf, lr=0.15)
    else:                                       # the CPU: torch's single-tensor Adam, as before
        opt = torch.optim.Adam([cf], lr=0.15)
    for use, steps in ((lo, 50), (slice(None), 70)):
        g = G[..., use]
        gr, gi = g.real, g.imag
        xx, yy = kx[use], ky[use]
        for _ in range(steps):
            d = torch.einsum("nk,bkx->bnx", basis, cf)
            ph = 2 * math.pi * (d[..., 0, None] * xx + d[..., 1, None] * yy)
            # d(-log L)/d phase = Re(G) sin(phase) + Im(G) cos(phase).
            h = torch.sin(ph).mul_(gr)
            h.addcmul_(gi, torch.cos(ph))
            del ph
            gd = 2 * math.pi * torch.stack([(h * xx).sum(-1), (h * yy).sum(-1)], -1)
            cf.grad = torch.einsum("nk,bnx->bkx", basis, gd) + cf * prior[None, :, None]
            opt.step()
            del h, gd
    return cf


class _TrackBand:
    """The fitting band as a box of the spectrum: rows |ky| <= R (0..R and the last R rows), columns 0..R, the
    likelihood weights wl (n, rows, cols) zero outside the band (and the DC term); the low-resolution stage's own
    smaller box inside it (lo_rows, lo_cols, wl_lo). A phase ramp over the box factors into a row and a column ramp,
    exp(2 pi i (kx dx + ky dy)) = exp(2 pi i kx dx) exp(2 pi i ky dy), so _fit_tracks_box needs no transcendental per
    frequency and its sums are matrix products."""

    def __init__(self, wl_full, band, lo_r: float, fy, fx, box_a: float):
        bi, bh = band.shape

        def box(m):                                     # rows (indices) and columns (a count) holding the mask
            r = torch.nonzero(m.any(1)).squeeze(1)      # (an empty mask: no rows, no columns - lo_r < 1 px)
            return r, (int(torch.nonzero(m.any(0)).max()) + 1 if len(r) else 0)
        self.rows, self.cols = box(band)
        kb = band[self.rows][:, :self.cols]
        self.wl = wl_full[:, self.rows][..., :self.cols] * kb[None]                     # (n, rows, cols)
        self.ky, self.kx = fy[self.rows] / box_a, fx[:self.cols] / box_a                 # 1/A
        kr = torch.sqrt(fy[self.rows][:, None] ** 2 + fx[None, :self.cols] ** 2)
        lo = (kr <= lo_r) & kb
        self.lo_rows, self.lo_cols = box(lo)            # (indices into the box's rows)
        self.lo_mask = lo[self.lo_rows][:, :self.lo_cols]

    def terms(self, X, ref, out=None):
        """G (B, n, rows, cols) = X conj(C P) wl on the box (zero outside the band)."""
        rb = ref.index_select(1, self.rows)[..., :self.cols]
        # Gather only the columns we need. The box buffer is private to the fitter.
        G = torch.index_select(X[..., :self.cols], 2, self.rows, out=out)
        G *= rb.conj()[:, None]
        G *= self.wl[None]
        return G


def _ramp_grad(M, cf, basis, ky, kx):
    """d(-log L)/d c (B, 3, 2) of the tracks cf on the box terms M (B*n, rows, 2*cols) = [Re G, Im G]: per frame
    Im(sum_k G(k) exp(2 pi i k.d) k) (= sum Re G sin(phase) + Im G cos(phase), _fit_tracks' gradient) with the ramp
    split into its column and row factors, the column sums one batched matrix product."""
    B = cf.shape[0]
    n = basis.shape[0]
    d = torch.einsum("nk,bkx->bnx", basis, cf).reshape(B * n, 2)
    ax = (2 * math.pi) * d[:, 0, None] * kx                                           # (Bn, cols)
    ay = (2 * math.pi) * d[:, 1, None] * ky                                           # (Bn, rows)
    c, s = torch.cos(ax), torch.sin(ax)
    cx, sx = c * kx, s * kx
    # columns [c; -s], [s; c], [kx c; -kx s], [kx s; kx c]: (Re, Im) of sum_x G e^{i ax} and of sum_x G e^{i ax} kx
    W = torch.stack([torch.cat([c, -s], 1), torch.cat([s, c], 1), torch.cat([cx, -sx], 1), torch.cat([sx, cx], 1)], 2)
    Y = torch.bmm(M, W)                                                               # (Bn, rows, 4)
    p, q = torch.cos(ay), torch.sin(ay)
    gx = (p * Y[..., 3] + q * Y[..., 2]).sum(1)
    gy = ((p * Y[..., 1] + q * Y[..., 0]) * ky).sum(1)
    gd = (2 * math.pi) * torch.stack([gx, gy], 1).reshape(B, n, 2)
    return torch.einsum("nk,bnx->bkx", basis, gd)


def _ramp_grad_fused(g, cf, basis, ky, kx):
    """_ramp_grad by splat.ramp_grad (one fused kernel per step: G read once, nothing else in memory); g (B*n, rows,
    cols) complex."""
    B, n = cf.shape[0], basis.shape[0]
    d = torch.einsum("nk,bkx->bnx", basis, cf).reshape(B * n, 2)
    return torch.einsum("nk,bnx->bkx", basis, splat.ramp_grad(g, d, ky, kx).reshape(B, n, 2))


_FUSED: dict = {}          # (device, rows, cols) -> whether splat.ramp_grad compiled and ran for that box
_FUSED_LOCK = threading.Lock()


def _cuda_fault(e: BaseException) -> bool:
    """A sticky device fault, not a kernel that cannot be built or loaded (gpu.device_fault): the matrix products
    then."""
    return gpu.device_fault(e)


def _fused_ok(g, cf, basis, ky, kx) -> bool:
    """Whether the fused track kernel runs for this box (once per device and box size: R, C are its compile-time
    constants). Not available (no Triton, CELERIS_POLISH_FUSED=0, a build or launch error): the matrix products, logged
    once; out of memory and device faults are raised (they are not the kernel's absence, and a fault poisons the
    context for every later kernel)."""
    if os.environ.get("CELERIS_POLISH_FUSED", "1") == "0" or not splat.enabled(g):
        return False
    key = (str(g.device), g.shape[1], g.shape[2])
    with _FUSED_LOCK:
        ok = _FUSED.get(key)
    if ok is None:
        try:
            _ramp_grad_fused(g, cf, basis, ky, kx)
            ok = True
        except gpu.OutOfMemoryError:
            raise
        except Exception as e:                       # noqa: BLE001 - the matrix products for this box
            if _cuda_fault(e):
                raise
            ok = False
            print(f"[polish] fused track kernel unavailable for a {key[1]} x {key[2]} box ({type(e).__name__}: {e}): "
                  f"matrix products", flush=True)
        with _FUSED_LOCK:
            _FUSED[key] = ok
    return ok


@torch.no_grad()
def _fit_tracks_box(G, tb: _TrackBand, basis, prior):
    """_fit_tracks on the band's box (G from _TrackBand.terms): the same Adam schedule and steps (50 at low resolution,
    70 in the full band), the same gradient summed in another order (row x column ramps: a fused kernel on CUDA with
    Triton, splat.ramp_grad, else float32 matrix products - torch's default, no TF32). A stage whose box is empty (a
    band under 1 px) still takes its Adam steps on the prior alone, as _fit_tracks did on its empty band (the step
    count goes into the later steps' bias corrections)."""
    B, n, Rr, C = G.shape
    cf = torch.zeros((B, 3, 2), device=G.device)
    from torch.utils._foreach_utils import _get_foreach_kernels_supported_devices
    opt = (_AdamStep(cf, lr=0.15) if G.device.type in _get_foreach_kernels_supported_devices()
           else torch.optim.Adam([cf], lr=0.15))
    Gl = G.index_select(2, tb.lo_rows)[..., :tb.lo_cols] * tb.lo_mask
    stages = ((Gl, tb.ky[tb.lo_rows], tb.kx[:tb.lo_cols], 50), (G, tb.ky, tb.kx, 70))
    for g, ky, kx, steps in stages:
        g = g.reshape(B * n, g.shape[2], g.shape[3]).contiguous()
        if g.numel() == 0:
            grad = lambda: torch.zeros_like(cf)                          # noqa: E731
        elif _fused_ok(g, cf, basis, ky, kx):
            grad = lambda: _ramp_grad_fused(g, cf, basis, ky, kx)        # noqa: E731
        else:
            M = torch.cat([g.real, g.imag], -1).contiguous()             # (B*n, rows, 2 cols)
            grad = lambda: _ramp_grad(M, cf, basis, ky, kx)               # noqa: E731
        for _ in range(steps):
            cf.grad = grad() + cf * prior[None, :, None]
            opt.step()
        grad = M = None
    return cf


class _TrackFitter:
    """One worker, one set of immutable weights. Warm both gradient kernels on the first
    full batch, then record all 120 steps once. Reuse the graph for the final partial batch.
    """

    def __init__(self, tb: _TrackBand, basis: torch.Tensor, prior: torch.Tensor, batch: int, spare: float) -> None:
        self.args = tb, basis, prior
        self.batch = batch
        self.buffer = self.replay = None
        self.enabled = bool(gpu.sm80_or_newer(basis.device) and os.getenv("CELERIS_POLISH_GRAPH", "1") != "0"
                            and spare > 4 * batch * tb.wl.numel() * 8 + 256 * 2**20)

    def __call__(self, X: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        full = self.enabled and len(X) == self.batch
        with PROF("track_terms", X.device):
            out = self.buffer[:len(X)] if self.buffer is not None and len(X) <= self.batch else None
            G = self.args[0].terms(X, ref, out=out)
        with PROF("fit_tracks", X.device):
            # The graph starts from zero and each particle has its own fit.
            # terms() filled the prefix of the captured buffer. The remaining
            # rows are independent and their coefficients are discarded.
            if (self.replay is not None and 0 < len(X) < self.batch <= 32
                    and not torch.are_deterministic_algorithms_enabled()):
                return self.replay()[:len(X)]
            if not full:
                return _fit_tracks_box(G, *self.args)
            if self.buffer is None:
                result = _fit_tracks_box(G, *self.args)
                self.buffer = G
                return result
            if self.replay is None:
                try:
                    self.replay = gpu.capture_tensor(X.device, lambda: _fit_tracks_box(G, *self.args))
                except gpu.OutOfMemoryError:
                    raise
                except RuntimeError as e:
                    if _cuda_fault(e):
                        raise
                    self.enabled, self.buffer = False, None
                    print(f"[polish] track graph unavailable ({e}), using eager steps", flush=True)
                    return _fit_tracks_box(G, *self.args)
            return self.replay()


# --------------------------------------------------------------------------------------------- the job
def _particles(project: Project, job: Job, log=None):
    from .abinitio import euler_to_matrix
    from .export import job_source
    from .jobs import refinement_poses
    rj, ex = project.job(job.params["refine"]), project.job(job.params["particles"])
    r = refinement_poses(project, rj, int(job.params.get("cls") or 0), log=log)
    if not len(r["uid"]):                            # (an empty class: nothing to polish)
        k = int(job.params.get("cls") or 0)
        raise ValueError(f"{rj.name}{f' class {k}' if k else ''} holds no particles: choose a class with particles")
    e = project.table(ex, "particles").read(["uid", "x_a", "y_a"])
    o = np.argsort(e["uid"])
    pos = np.searchsorted(e["uid"][o], r["uid"]).clip(0, len(o) - 1)
    ok = e["uid"][o[pos]] == r["uid"]
    if not ok.all():
        raise ValueError(f"{(~ok).sum()} particles of {rj.name} are not in {ex.name}")
    j = o[pos]
    src = job_source(ex.path)
    su = src.parts["celUid"].to_numpy(np.int64)
    so = np.argsort(su)
    ctf = src.ctf[so[np.searchsorted(su[so], r["uid"])]]
    A = euler_to_matrix(torch.as_tensor(r["rot"]), torch.as_tensor(r["tilt"]), torch.as_tensor(r["psi"])).float()
    centre = np.stack([e["x_a"][j] + r["shift_x_a"], e["y_a"][j] + r["shift_y_a"]], 1)
    pick = np.stack([e["x_a"][j], e["y_a"][j]], 1)
    ex_t = project.table(ex, "particles")
    if "dx_a" in ex_t.columns:                                     # the pick position, kept through re-centring
        d = ex_t.read(["dx_a", "dy_a"])
        pick = pick - np.stack([d["dx_a"][j], d["dy_a"][j]], 1)
    if "half" not in r:
        raise ValueError(f"{rj.name} has no half sets (made by an older version: run the refinement again)")
    half = r["half"]
    import dataclasses
    from .ctflocal import extra_columns
    # (the frames are the detector's: a CTF evaluated in the corrected frame's k^4 terms - ctf_mag - does not apply)
    out = dict(particles_job=ex.name, uid=r["uid"], movie=e["movie"][j].astype(np.int64), centre=centre, pick=pick,
               A=A, half=half, ctf=torch.as_tensor(np.asarray(ctf, np.float32)),
               optics=dataclasses.replace(src.optics, ctf_mag=()),
               per_particle_ctf="defocus_u" in ex_t.columns, optics_fit=None, pose=(r["rot"], r["tilt"], r["psi"]),
               ctf_extra=tuple(extra_columns(ctf)),        # phase shift, CTF B-factor / scale the particles carry
               xy_ex=np.stack([e["x_a"][j], e["y_a"][j]], 1))
    chain = optics_chain(project, ex)
    if chain:
        # particles corrected for odd aberrations / magnification (CtfRefine, also further up: a Polish of corrected
        # particles, a CtfRefine of those): the frames are not - their reference carries all the corrections composed
        # (projection at M k, odd phase, the CTF in the detector's frame), the sums are corrected the same way
        from .optics import compose, transform_defocus
        fit, grp = compose([f for _, f in chain], [_groups_of(project, cj, r["uid"]) for cj, _ in chain])
        c = out["ctf"].numpy().copy()
        c[:, 0], c[:, 1], c[:, 2] = transform_defocus(c[:, 0], c[:, 1], c[:, 2], np.linalg.inv(np.asarray(fit.mag)))
        out.update(optics_fit=fit, ctf_detector=torch.as_tensor(c), optics_group=grp,
                   optics_jobs=[cj.name for cj, _ in chain])
    return out


def _resets(j) -> frozenset:
    """The corrections a job resets for itself and every job downstream of it (CtfRefine reset_*: optics.reset_terms)."""
    if j is None or j.type != "CtfRefine":
        return frozenset()
    from .optics import reset_terms
    return reset_terms(j.params)


def _read_as(project: Project, job):
    """The job whose images a particle job's images are as read: a Subtract that reverted to the original particles
    reads its source's stacks (and their pending optics), else the job itself."""
    while job is not None and job.type == "Subtract" and (job.params or {}).get("revert"):
        job = project.job(job.params["source"])
    return job


def optics_chain(project: Project, ex: Job, cut=(), imported: bool = False) -> list:
    """The optics corrections a particle job's images carry, first applied first: [(CtfRefine job, OpticsFit)] of the
    CtfRefine jobs that corrected their images, found through the particle jobs the images were made from (a CtfRefine's
    or a Polish's particles: a Polish of corrected particles corrects its sums the same way). Each fit without the
    families a job below it resets (reset_*; cut: reset for the reader too). imported: an imported set's RELION optics
    at the chain's start as its first entry (the extraction, its fit) when the walk ends at one."""
    from .optics import OpticsFit, masked
    cut = set(cut or ())
    out, seen = [], set()
    j = _read_as(project, ex)
    while j is not None and j.type in ("CtfRefine", "Polish") and j.id not in seen:
        seen.add(j.id)
        if j.type == "CtfRefine":
            o_ = project.summary_of(j).get("optics")
            if o_ and o_.get("corrected"):
                f = OpticsFit(**{k: v for k, v in o_.items() if k in OpticsFit.__dataclass_fields__})
                out.append((j, masked(f, cut)))
            cut |= _resets(j)
        nxt = j.params.get("particles")
        j = _read_as(project, project.job(nxt)) if nxt is not None else None
    ro = imported_optics(j) if imported and j is not None and j.id not in seen else None
    if ro is not None:
        out.append((j, masked(_fit_of(ro["fit"]), cut)))
    return out[::-1]


def _fit_of(o_: dict):
    from .optics import OpticsFit
    return OpticsFit(**{k: v for k, v in o_.items() if k in OpticsFit.__dataclass_fields__})


def _undo(project: Project, owner: Job, cut) -> list:
    """[(job, fit)], first applied first: what takes the families in cut out of the images of a job that owns its stacks
    (a CtfRefine that wrote corrected stacks, a Polish of corrected particles): its images carry T = f_n ... f_1
    (optics_chain, with an import's optics first), the reader wants T' = the same without cut, so T^-1 (each f's
    inverse, last first) then T' (each f masked). Empty when cut touches nothing there. Each entry's job gives its
    particles' groups (_groups_of)."""
    from .optics import inverse, masked
    if not cut:
        return []
    car = optics_chain(project, owner, imported=True)
    new = [(cj, masked(f, cut)) for cj, f in car]
    if all(json.dumps(f.to_json(), sort_keys=True) == json.dumps(m.to_json(), sort_keys=True)
           for (_, f), (_, m) in zip(car, new)):
        return []
    return [(cj, inverse(f)) for cj, f in car[::-1]] + new


def pending_optics(project: Project, job: Job, cut=()) -> list:
    """The optics corrections a particle job's images still need when they are read, first applied first:
    [(CtfRefine job, OpticsFit)] of the CtfRefine jobs that apply their optics on the fly (optics_images
    "on_the_fly": no stacks of their own), walking up the CtfRefine jobs to the job whose stacks the images are read
    from (a CtfRefine that wrote corrected stacks, a Polish, an extraction: its images carry what lies above it). Every
    fit without the families a CtfRefine below it resets (reset_*; cut: also reset for this reader - a CtfRefine reading
    its input), and, when the stacks' owner carries a reset family, the correction that takes it out first (_undo)."""
    from .optics import masked
    cut = set(cut or ())
    out, seen = [], set()
    j = _read_as(project, job)
    owner = None
    while j is not None and j.type == "CtfRefine" and j.id not in seen:
        seen.add(j.id)
        o_ = project.summary_of(j).get("optics")
        if o_ and o_.get("corrected"):
            if o_.get("images") != "on_the_fly":
                owner = j
                break
            out.append((j, masked(_fit_of(o_), cut)))
        cut |= _resets(j)
        nxt = j.params.get("particles")
        j = _read_as(project, project.job(nxt)) if nxt is not None else None
    if owner is None and j is not None and j.id not in seen and j.type == "Polish":
        owner = j
    if owner is not None:
        out += _undo(project, owner, cut)[::-1]
    else:
        ro = None if j is None or j.id in seen else imported_optics(j)
        if ro is not None:          # an imported set's RELION optics: the first correction of the images it reads
            out.append((j, masked(_fit_of(ro["fit"]), cut)))
    return out[::-1]


def imported_optics(job) -> dict | None:
    """The RELION optics an ImportParticles applies to its images (the Extract job's params relion_optics, made by
    optics.relion_import: fit, even_u4, even_s_max, mag_applied, ...), or None (not an imported set, none given, or
    imported with relion_optics keep / before the setting)."""
    if job is None or job.type != "Extract":
        return None
    ro = job.params.get("relion_optics")
    return ro if isinstance(ro, dict) and ro.get("applied") else None


_IMAGES_FROM = dict(Subtract="source", SubParticles="images")    # the param naming the job whose images it cut / read


def imported_in_chain(project: Project, job: Job) -> dict | None:
    """imported_optics of the extraction a particle job's chain (CtfRefine / Polish / Subtract jobs) starts from: whether
    its images carry an import's RELION optics, also through stacks a CtfRefine corrected."""
    seen, j = set(), job
    while j is not None and j.type in ("CtfRefine", "Polish", "Subtract", "SubParticles") and j.id not in seen:
        seen.add(j.id)
        nxt = j.params.get(_IMAGES_FROM.get(j.type, "particles"))
        j = project.job(nxt) if nxt is not None else None
    return imported_optics(j)


def chain_even(project: Project, job: Job, cut=()):
    """The even aberrations the CTF of a particle job's images carries: (u^4 (and u^6) coefficients, s_max) of the
    latest CtfRefine up the particle chain (CtfRefine / Polish jobs) that applies them (on the fly; its fit holds the
    whole even phase: a later fit starts from the earlier one's), without the families a CtfRefine below it resets
    (reset_*; cut: reset for this reader too), or None."""
    from .optics import masked_u4
    cut = set(cut or ())
    seen = set()
    j = job

    def found(u4, sm):
        u4 = masked_u4(u4, cut)
        return (u4, sm) if any(abs(v) > 0 for v in u4) else None
    while j is not None and j.type in ("CtfRefine", "Polish", "Subtract", "SubParticles") and j.id not in seen:
        seen.add(j.id)
        if j.type == "CtfRefine":
            o_ = project.summary_of(j).get("optics")
            if o_ and o_.get("corrected") and o_.get("even_applied"):
                return found([float(x) for x in o_["even"][3:]], float(o_["s_max"]))
            cut |= _resets(j)
        nxt = j.params.get(_IMAGES_FROM.get(j.type, "particles"))
        j = project.job(nxt) if nxt is not None else None
    ro = None if j is None or j.id in seen else imported_optics(j)
    if ro is not None and ro.get("even_u4"):        # an imported set's RELION even aberrations (their u^4 part)
        return found([float(x) for x in ro["even_u4"]], float(ro["even_s_max"]))
    return None


def particle_optics(project: Project, job: Job, uid, cut=()) -> dict:
    """What a reader of a particle job's images applies (export.job_source, Subtract): fit = the composed OpticsFit
    of pending_optics (None: nothing) with group = each particle's index into its odd terms, and even = chain_even.
    uid: the particles' uids, or a function giving them (called only when there is something to apply). An imported
    set's RELION optics (imported_optics) are the first pending correction; their magnification stays out of ctf_mag
    (RELION's CTF is at its q = M k already: the import put the defocus in the detector's frame, optics.defocus_rows);
    imported: imported_in_chain. cut: the families this reader resets (a CtfRefine with reset_* reading its input)."""
    from .optics import compose
    pend = pending_optics(project, job, cut)
    out = dict(fit=None, group=None, even=chain_even(project, job, cut), jobs=[cj.name for cj, _ in pend],
               ctf_mag=None, imported=imported_in_chain(project, job))
    if pend:
        uid = uid() if callable(uid) else uid
        out["fit"], out["group"] = compose([f for _, f in pend], [_groups_of(project, cj, uid) for cj, _ in pend])
    chain = optics_chain(project, job, cut)
    undone = len({cj.id for cj, _ in pend}) < len(pend)          # (an owner's reset taken out: _undo)
    if undone or any((project.summary_of(cj).get("optics") or {}).get("images") == "on_the_fly" for cj, _ in chain):
        # the images resampled for the whole chain's magnification: the CTF's k^4 terms at M^-1 k (engine.ctf_mag)
        M = np.eye(2)
        for _, f in chain:
            M = np.asarray(f.mag, np.float64) @ M
        out["ctf_mag"] = tuple(float(v) for v in np.linalg.inv(M).ravel())
    return out


def _groups_of(project: Project, cj: Job, uid: np.ndarray) -> np.ndarray:
    """Each particle's exposure group (index into the odd terms) in a CtfRefine job that corrected its images: its
    table's optics_group (by uid; 0 for a particle it does not hold or a table without the column). An imported
    extraction (imported_optics): its optics_group counts from 1 (the RELION groups; the odd terms by group - 1)."""
    t = project.table(cj, "particles")
    if "optics_group" not in t.columns:
        return np.zeros(len(uid), np.int64)
    d = t.read(["uid", "optics_group"])
    u, g = np.asarray(d["uid"], np.int64), np.asarray(d["optics_group"], np.int64)
    if cj.type == "Extract":
        g = np.maximum(g - 1, 0)
    if not len(u):
        return np.zeros(len(uid), np.int64)
    o = np.argsort(u)
    pos = np.searchsorted(u[o], uid).clip(0, len(o) - 1)
    hit = u[o[pos]] == uid
    return np.where(hit, g[o[pos]], 0)


def gain_orientation(project: Project, job: Job, mc: Job, fr: np.ndarray, log=print) -> str | None:
    """The gain orientation the frames of a MotionCtf job's movies are read with by a job downstream of it (Polish):
    the one the MotionCtf job recorded, else the one this job found earlier (its own params), else found now on these
    frames (flip_y applied) and kept in this job's params - never written into the MotionCtf job. (Several GPU workers:
    the first finds it, the others read it.) A CTF refit: the gain, rule and orientation of the job that corrected the
    motion, as they are now (ctfrefit.motion_source)."""
    from .ctfrefit import motion_source
    mc = motion_source(project, mc)
    if not mc.params.get("gain") or ge.gain_off(mc.params.get("gain")):     # ("none": the gain turned off)
        return None
    with _GAIN_LOCK:
        return _gain_orientation(project, job, mc, fr, log)


_GAIN_LOCK = threading.Lock()


def _gain_orientation(project: Project, job: Job, mc: Job, fr: np.ndarray, log=print) -> str | None:
    name = mc.params.get("gain_orientation") or job.params.get("gain_orientation")
    if not name and mc.params.get("gain") == "estimate":      # (gainest.py: the estimate is in the frames' orientation)
        name = "estimated"
    if not name:
        from .pipeline import gain_for, _jk
        name = gain_for(mc.params["gain"], fr, None, log, model=pp.gain_orient_model(mc.params),
                        flip=bool(mc.params.get("flip_y")), owner=_jk(mc))[1]
        project.update_params(job, gain_orientation=name)
        log(f"[polish] {mc.name} has no gain orientation recorded: {name!r} (found on the movies, kept in {job.name})")
    return name


def _movie_frames(project: Project, mc: Job, movie_id: int, frames=None, job: Job | None = None, log=print,
                  on_device=None):
    """The movie's gain-corrected, binned frames with the motion of its MotionCtf job: the job's own shifts and
    local motion model (its Stats file) when stored, else motion correction run again. job: the job reading them
    (where a gain orientation the MotionCtf job did not record is kept: gain_orientation). on_device: the same frames
    already on the GPU (_Upload: the movie's frame window, frames[first_frame:last_frame] as stored), used instead of
    uploading them (with stored motion; ignored if its shape is not the window's). A CTF refit's movies are read with
    the settings of the job that corrected their motion, as they are now (ctfrefit.motion_source: flip_y, frame
    window, pixel size, binning, gain; the refit's copies of them may be stale or missing)."""
    from .ctfrefit import motion_source
    from .pipeline import MotionSettings, _motion, movie_gain
    mc = motion_source(project, mc)
    mv = project.movie(movie_id)
    st = _stored_motion(mc, mv)
    s = MotionSettings(**{k: v for k, v in mc.params.items() if k in MotionSettings.__dataclass_fields__})
    if frames is None:
        frames = pp.read_movie(mv["path"], **pp.eer_args(mc.params))
    fr = frames[None] if frames.ndim == 2 else frames
    a, b = pp.frame_window(mc.params, len(fr))      # the MotionCtf job's first_frame / last_frame (_motion: the same)
    fr = fr[a:b]
    stored = st is not None and frames.ndim == 3 and len(st["shifts"]) == len(fr)
    uploaded = stored and on_device is not None and tuple(on_device.shape) == tuple(fr.shape)
    orient = None
    use_gain = bool(s.gain) and not ge.gain_off(s.gain)     # ("none": the MotionCtf job applied no gain, nor does this)
    if s.flip_y and not torch.is_tensor(fr):
        # A pre-uploaded window is flipped on device below. A recorded gain
        # orientation only needs the shape, so keep a host view in that case.
        fr = fr[:, ::-1]
        if not uploaded or (use_gain and (s.gain == ge.ESTIMATE or not mc.params.get("gain_orientation"))):
            fr = np.ascontiguousarray(fr)
    if use_gain:
        orient = gain_orientation(project, job, mc, fr, log) if job is not None else mc.params.get("gain_orientation")
        if orient is None:
            raise ValueError(f"{mc.name} recorded no gain orientation: pass the job reading its movies")
    if stored:
        src = None
        if uploaded:
            src = on_device
            if s.flip_y:                            # (torch.flip has no uint16 kernel: the same bits as int16)
                src = (src.view(torch.int16).flip(1).view(src.dtype) if src.dtype == torch.uint16
                       else torch.flip(src, [1]))
        with PROF("mf_gain"):
            gain = movie_gain(project, mc, mv, fr, orient, log)[0] if use_gain else None
        return _stored_frames(fr, gain, s.apix, s.bin, st, real_bin=s.mode in ("laptop", "screen"),
                              dev=src.device if src is not None else None, src=src,
                              gain_model=pp.gain_defect_model(mc.params), shape=_recorded_shape(project, mc, movie_id, st))
    _, _, mic, _, _ = _motion(project, mc, mv, frames, log=lambda *a: None, keep_frames=True, ctf=False,
                              gain_orientation=orient if orient is not None else "")
    return _Frames(mic.frames_ft, mic.shifts, mic.model, mic.apix)


def _recorded_shape(project: Project, mc: Job, movie_id: int, st: dict | None = None):
    """(ny, nx) of the MotionCtf job's micrograph of this movie: its catalog row, else its Stats JSON's shape (st: a
    repair that removed the row keeps the file), None when neither has one."""
    try:
        r = project.micrograph(mc, movie_id)
        return int(r["ny"]), int(r["nx"])
    except (KeyError, TypeError, ValueError):
        pass
    try:
        ny, nx = (st or {})["shape"][:2]
        return int(ny), int(nx)
    except (KeyError, TypeError, ValueError):
        return None


def _stored_motion(mc: Job, mv: dict):
    """Whole-frame shifts (n, 2) A and local motion (patch centres, measured patch shifts) a MotionCtf job stored for
    a movie (data/NNN/Stats/<stem>.json), or None."""
    f = os.path.join(mc.data_path, "Stats", mv["subdir"] or "", mv["stem"] + ".json")
    if not os.path.isfile(f):
        return None
    with open(f, encoding="utf-8") as fh:
        st = json.load(fh)
    patches = 0 if mc.params.get("mode") == "screen" else mc.params.get("patches", 5)
    if not st.get("shifts") or (patches and "measured" not in (st.get("local") or {})):
        return None                     # (MotionCtf jobs before the patch shifts were stored: motion run again)
    return st


class _Frames:
    """What _frame_positions and the cuts read of a motion correction: the frames (real, (n, ny, nx): _stored_frames)
    or their spectra (a motion correction run again), shifts, model, pixel size."""

    def __init__(self, frames_ft, shifts, model, apix, real=None):
        self._ft, self.real, self.shifts, self.model, self.apix = frames_ft, real, shifts, model, apix

    @property
    def shape(self) -> tuple:
        """(frames, ny, nx) of the frames."""
        if self.real is not None:
            return tuple(self.real.shape)
        n, ny, nh = self._ft.shape
        return n, ny, 2 * (nh - 1)

    @property
    def frames_ft(self):
        """The frame spectra (n, ny, nx//2+1), norm='forward' (made from the real frames on request)."""
        if self._ft is not None or self.real is None:
            return self._ft
        return torch.stack([torch.fft.rfft2(x, norm="forward") for x in self.real])

    def frames(self):
        """The real frames (n, ny, nx) the cuts read."""
        return self.real if self.real is not None else pp._frames(self._ft)


def _stored_frames(fr: np.ndarray, gain, apix: float, bin_: float, st: dict, dev=None,
                   real_bin: bool = False, src=None, gain_model: int = pp.GAIN_DEFECT_MODEL,
                   shape: tuple | None = None) -> _Frames:
    """The frames as preprocess.motion_correct makes them (gain, defect pixels to the mean of the good ones,
    binning in the MotionCtf job's mode) with the stored motion: the shifts as stored, the local model refitted to
    the stored patch shifts (MotionModel's least squares; the stored values are rounded to 0.01 A). Kept as real
    frames (what the cuts read): binned in Fourier space each frame goes through its cropped spectrum, at the movie's
    own size (bin 1, or binned in real space) it is the corrected frame itself - the rfft2 / irfft2 round trip of
    every frame (two full-frame FFTs, and the spectra and the frames held together) gave the same frame to float32
    rounding. shape: the (ny, nx) the MotionCtf job's micrograph has (its catalog row) - the grid its motion was
    measured on, kept for a job made before preprocess.binned_shape's rule (a 99-row movie at bin 1: 100 rows then,
    98 now); None or an unusable one: binned_shape's."""
    dev = dev or torch.device(gpu.default())
    n, NY, NX = fr.shape
    ny, nx = binned_shape_of(NY, NX, bin_, shape)
    if src is None:                                 # (src: fr already on the device)
        with PROF("mf_upload", dev):
            src = pp._stack_on(fr, dev)             # (one upload for both passes, as motion_correct)
    with PROF("mf_defects", dev):
        hot, g = pp.frame_defects(src, gain, dev, gain_model=gain_model)   # (the MotionCtf job's rule)
    with PROF("mf_fft", dev):
        R = torch.empty((n, ny, nx), device=dev)
        whole = torch.is_tensor(src) and (NY, NX) == (ny, nx) and not real_bin
        good = None if whole else pp._good_pixels(hot)
        for i in range(0 if whole else n):
            x = pp._correct_frame(src[i], hot, g, good)
            if real_bin and n > 1 and bin_ >= 2 and abs(bin_ - round(bin_)) < 1e-4:
                x = pp._bin_real(x, ny, nx, bin_)
            if x.shape == (ny, nx):
                R[i] = x
            else:
                R[i] = torch.fft.irfft2(pp.crop_half(torch.fft.rfft2(x, norm="forward"), ny, nx), s=(ny, nx),
                                        norm="forward")
        if whole:
            # _correct_frame for all frames at once (the movie at its own size): gain, then the defect pixels to the
            # mean of each frame's good pixels (that mean summed in another order: the same to float32 rounding)
            R.copy_(src)
            if g is not None:
                R.mul_(g)
            flat = R.view(n, -1)
            bad = torch.nonzero(hot.view(-1)).squeeze(1)
            if len(bad):
                flat.index_fill_(1, bad, 0.0)
                mean = flat.sum(1) / max(hot.numel() - len(bad), 1)
                flat[:, bad] = mean[:, None]
    src = x = good = None
    model = None
    if st.get("local"):
        loc = st["local"]
        model = pp.MotionModel(torch.as_tensor(loc["centres"], device=dev, dtype=torch.float32),
                               torch.linspace(0, 1, n, device=dev),
                               torch.as_tensor(loc["measured"], device=dev, dtype=torch.float32))
    return _Frames(None, np.asarray(st["shifts"], np.float32), model, apix * NY / ny, real=R)


def binned_shape_of(NY: int, NX: int, bin_: float, shape=None) -> tuple[int, int]:
    """The grid a replay of stored motion works on: the recorded micrograph's (ny, nx) when it is one motion_correct
    could have made from this frame (even, within one row / column of NY / bin), else preprocess.binned_shape."""
    rule = pp.binned_shape(NY, NX, bin_)
    try:
        ny, nx = (int(shape[0]), int(shape[1])) if shape is not None else rule
    except (TypeError, ValueError, IndexError):
        return rule
    if ny % 2 or nx % 2 or abs(ny - NY / bin_) > 1.5 or abs(nx - NX / bin_) > 1.5:
        return rule
    return ny, nx


def _frame_positions(mic, centre_a: np.ndarray, dev) -> torch.Tensor:
    """Position (B, n, 2) in pixels, in every raw frame, of what the aligned sum shows at centre_a (B, 2) (A)."""
    if isinstance(mic, _Frames):
        n, ny, nx = mic.shape
    else:                                           # (a preprocess.Micrograph with its frame spectra)
        n, ny, nh = mic.frames_ft.shape
        nx = 2 * (nh - 1)
    c = torch.as_tensor(centre_a, device=dev, dtype=torch.float32)
    s = torch.as_tensor(mic.shifts, device=dev, dtype=torch.float32)[None].expand(len(c), n, 2)
    if mic.model is not None:
        xy = torch.stack([c[:, 0] / mic.apix / nx * 2 - 1, c[:, 1] / mic.apix / ny * 2 - 1], 1)
        s = s + mic.model(xy, torch.linspace(0, 1, n, device=dev))
    return (c[:, None] - s) / mic.apix


DECODERS = 6          # movie-reading processes for one GPU (more GPUs: 2 each, at most 8). A K3 TIFF movie (75 LZW frames,
                      # 1364 strips each: tifffile's per-strip Python work, 2 threads) took 2.0 s per movie with 2 processes,
                      # 1.1 with 4, 0.76 with 6, 0.74 with 8 (GLP-1R, EMPIAR-10673) - with the GPU work at ~1 s per movie,
                      # two processes (the rule before) were the limit of the whole job


def _decoders(devs, paths, eer: dict | None = None) -> int:
    """How many processes decode movies ahead of the GPU workers: DECODERS for one GPU, 2 per GPU for several (at most
    8; the rule before), at most one per 2 CPUs this process may use (affinity and a cgroup CPU quota), and the
    decoded movies held at once - one per process plus, on one GPU, the movie being worked on and the one uploaded or
    handed over ahead of it, on several the one each worker holds (each in shared memory) - in a quarter of the available host memory (the largest of a few movies'
    decoded sizes); at least 2. paths: some of the job's movies."""
    from .engine import _host_available
    want = DECODERS if len(devs) == 1 else min(2 * len(devs), 8)
    # With fast parallel TIFF strip decoding, a smaller lookahead can
    # keep the GPU busy while holding fewer decoded movies in shared RAM.
    cap = os.environ.get("CELERIS_POLISH_READERS", "")
    if cap.isdecimal():
        want = min(want, max(2, int(cap)))
    n = min(want, _cpus() // 2)
    size = max([_movie_bytes(p, eer) for p in paths] or [0])
    if size:
        n = min(n, int(_host_available() / 4 // size) - max(2, len(devs)))
    return max(2, n)


CGROUP_CPU = None       # (path, 2 | 1) files to read instead of this process's own cgroups (tests)


def _cgroup_cpu_files(proc: str = "/proc/self/cgroup", sysroot: str = "/sys/fs/cgroup") -> list:
    """This process's cgroup CPU quota files, its own cgroup and every parent (the tightest counts): from
    /proc/self/cgroup - v2 "0::/path" -> /sys/fs/cgroup/path/cpu.max, v1 "N:cpu,...:/path" -> cfs_quota_us under the
    cpu controller's mount - then the mount roots (a container's namespace)."""
    out = []
    try:
        with open(proc, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        lines = []
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        rel = parts[2].strip("/")
        if parts[0] == "0" and parts[1] == "":
            roots = [(sysroot, "cpu.max", 2)]
        elif "cpu" in parts[1].split(","):
            roots = [(os.path.join(sysroot, parts[1]), "cpu.cfs_quota_us", 1),
                     (os.path.join(sysroot, "cpu"), "cpu.cfs_quota_us", 1)]
        else:
            continue
        for root, name, kind in roots:
            seg = rel.split("/") if rel else []
            for k in range(len(seg), -1, -1):
                out.append((os.path.join(root, *seg[:k], name), kind))
    out += [(os.path.join(sysroot, "cpu.max"), 2), (os.path.join(sysroot, "cpu", "cpu.cfs_quota_us"), 1)]
    return list(dict.fromkeys(out))


def _cpus() -> int:
    """CPUs this process may use: its affinity, and the tightest cgroup CPU quota over its cgroup and the parents
    (cgroup v2 cpu.max, v1 cfs_quota_us: limits a scheduler or container sets that affinity does not show)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 4
    for path, kind in (CGROUP_CPU if CGROUP_CPU is not None else _cgroup_cpu_files()):
        try:
            with open(path, encoding="utf-8") as fh:
                txt = fh.read().split()
            if kind == 2:
                quota, period = txt[0], float(txt[1]) if len(txt) > 1 else 100000.0
            else:
                quota = txt[0]
                with open(os.path.join(os.path.dirname(path), "cpu.cfs_period_us"), encoding="utf-8") as fh:
                    period = float(fh.read().split()[0])
            if quota not in ("max", "-1") and float(quota) > 0 and period > 0:
                n = min(n, max(1, int(math.ceil(float(quota) / period))))
        except (OSError, ValueError, IndexError):
            continue
    return n


def _movie_bytes(path: str, eer: dict | None = None) -> int:
    """A movie's decoded size from its header (TIFF, EER - the job's fractions and upsampling, as read_eer makes them -,
    MRC), 0 when unknown (unreadable). A compressed movie (x.eer.bz2) is decompressed in memory and decoded from there
    (preprocess.read_movie): the decompressed bytes and the frames, both held at once - before, 0 (no bound on the
    decoders by memory)."""
    from . import pathmap
    path = pathmap.native(path)                         # (a project made on WSL opened on Windows, or the reverse)
    try:
        packed = pp.compressed_movie(path)
        if packed is not None:
            import io
            raw = packed[1](path)
            return _decoded_bytes(path[: -len(packed[0])].lower(), io.BytesIO(raw), eer) + len(raw)
        return _decoded_bytes(path.lower(), path, eer)
    except Exception:                                   # noqa: BLE001 - only a bound on the count
        return 0


def _decoded_bytes(low: str, src, eer: dict | None) -> int:
    """_movie_bytes of the movie named low (lower case, compression suffix removed) read from src (a path or a file)."""
    if low.endswith(".eer"):
        import tifffile
        eer = eer or {}
        up = int(eer.get("eer_upsampling", 1) or 1)
        grouping = int(eer.get("eer_grouping", 40) or 40)
        with tifffile.TiffFile(src) as tf:
            ser = tf.series[0]
            n = ser.shape[0] if len(ser.shape) == 3 else 1
            ny, nx = (int(v) * up for v in ser.shape[-2:])
        edges = pp.eer_fractions(n, grouping)
        item = 1 if int(np.diff(edges).max()) <= 255 else 2
        return (len(edges) - 1) * ny * nx * item
    if low.endswith((".tif", ".tiff")):
        import tifffile
        with tifffile.TiffFile(src) as tf:
            ser = tf.series[0]
            return int(np.prod(ser.shape)) * np.dtype(ser.dtype).itemsize
    if low.endswith((".mrc", ".mrcs")):
        import mrcfile
        if isinstance(src, str):
            with mrcfile.mmap(src, permissive=True) as m:
                return int(m.data.nbytes)
        from mrcfile.mrcinterpreter import MrcInterpreter
        return int(MrcInterpreter(iostream=src, permissive=True).data.nbytes)
    return 0


def _tiff_page_allowance(count: int, available: float) -> int:
    """Per-movie share of reclaimable OS file cache for two-pass polishing.
    Leave large acquisitions on the streaming path, especially under cgroup limits.
    """
    if not count or not math.isfinite(available) or os.getenv("CELERIS_POLISH_PAGES", "1") == "0":
        return 0
    return int(min(4 * 2**30, available / 32) // count)


class _MovieReader:
    """Decoded movies for the workers of one pass (multigpu.map_devices hands the movies out in the order of ids): from
    the one a worker asks for, `ahead` of them decode in the worker processes, and each worker waits for its own. The
    worker frees a movie's shared block (pipeline._release) once its frames are on the GPU."""

    def __init__(self, pool, path_of, ids, ahead: int, eer: dict):
        from . import movieio
        from .pipeline import _decode_shm
        self.pool, self.path_of, self.ids, self.ahead, self.eer = pool, path_of, [int(m) for m in ids], max(1, ahead), eer
        self.fetch = movieio.Fetching(pool, _decode_shm)    # a spinning disk: one file at a time, whole (movieio)
        if self.ids and self.fetch.sequential(path_of(self.ids[0]), eer.get("movie_read")):
            self.ahead += 1                             # (the next file read while every process decodes)
        self.pos = {m: i for i, m in enumerate(self.ids)}
        self.futs, self.taken = {}, set()
        self.lock = threading.Lock()
        with self.lock:
            self._fill(0)                               # decoding starts now

    def _fill(self, i: int):
        for k in self.ids[i:i + self.ahead]:
            if k not in self.futs and k not in self.taken:
                self.futs[k] = self.fetch.submit(self.path_of(k), **self.eer)

    def get(self, m: int):
        """(shared block, frames) of movie m, read in place (a 1.2 GB copy of a K3 movie was 18 % of the time)."""
        from .pipeline import _open_decoded
        with self.lock:
            self._fill(self.pos[m])
            self.taken.add(m)
            fut = self.futs.pop(m)
        name, shape, dt = fut.result()
        return _open_decoded(name, shape, dt)

    def close(self):
        """The movies decoded but not asked for: their blocks freed."""
        from .pipeline import _release_name
        self.fetch.close()                              # (files not read yet: not read)
        with self.lock:
            futs, self.futs = list(self.futs.values()), {}
        for f in futs:
            if f.cancel():
                continue
            try:
                _release_name(f.result()[0])
            except Exception:                           # noqa: BLE001 - a movie that could not be read: nothing to free
                pass


UPLOAD_AHEAD = True   # one GPU: the next movie put on the GPU while the worker is on this one (_Upload)


class _Upload:
    """One GPU: the movies of a pass in the order the worker takes them, each put on the GPU (a side stream, from a
    thread of its own) while the worker is on the movie before - the upload of a K3 movie (1.8 GB of pageable shared
    memory) took 0.5 s of every movie's GPU time. One movie ahead at most. Only the frames _movie_frames uses go up:
    window(m, frames) gives that slice (the MotionCtf job's frame window), or None - no stored motion, motion corrected
    again from the host copy - and nothing is uploaded. A movie whose frames _stack_on would not upload, that do not fit
    beside the work (a fifth of gpu_free), or whose upload fails is handed over on the host as before; any failure
    other than out of memory (pinned memory refused, a CUDA error on the side stream) ends the uploads for the pass.
    Decoding errors are raised when the worker asks for that movie."""

    def __init__(self, reader: _MovieReader, ids, dev, window=None, log=print, limit: int | None = None):
        import queue
        from concurrent.futures import ThreadPoolExecutor
        self._cleanup = ThreadPoolExecutor(max_workers=1, thread_name_prefix="polish-unmap")
        self._pending = None
        self.limit = limit                              # bytes the memory plan left for a movie ahead (None: no plan)
        self.reader, self.ids, self.dev, self.window, self.log = reader, [int(m) for m in ids], dev, window, log
        self.q, self.slot, self.stop = queue.Queue(), threading.Semaphore(1), threading.Event()
        self.stream = gpu.stream(dev)
        self.off = None                                 # (why the uploads stopped)
        self.t = threading.Thread(target=self._run, daemon=True, name="polish-upload")
        self.t.start()

    def _run(self):
        for m in self.ids:
            self.slot.acquire()
            if self.stop.is_set():
                return
            try:
                blk, fr = self.reader.get(m)
            except BaseException as e:                  # noqa: BLE001 - raised when the worker asks for this movie
                self.q.put((m, None, None, None, e))
                continue
            try:
                t = self._upload(m, fr)
            except BaseException:                       # noqa: BLE001 - never leave the worker waiting on this movie
                t = None
            self.q.put((m, blk, fr, t, None))
            del blk, fr, t  # the queue owns the upload while we wait for a slot

    def _upload(self, m: int, fr: np.ndarray):
        """The frames of movie m that _movie_frames uses, on the GPU (None: on the host)."""
        from .engine import gpu_free
        if self.stream is None or self.off is not None or fr.dtype not in (np.uint8, np.int8, np.uint16, np.int16):
            return None
        try:                                            # (a bad Stats file: _movie_frames reports it for this movie)
            ab = self.window(m, fr) if self.window is not None else (0, len(fr))
        except Exception:                               # noqa: BLE001
            ab = None
        if ab is None:
            return None
        try:
            sub = np.ascontiguousarray(fr[ab[0]:ab[1]])
            if sub.nbytes > 0.2 * gpu_free(self.dev) or (self.limit is not None and sub.nbytes > self.limit):
                return None
            return self._put(sub)
        except gpu.OutOfMemoryError:
            return None
        except Exception as e:                          # noqa: BLE001 - an optimisation: the host path from now on
            self.off = f"{type(e).__name__}: {e}"
            self.log(f"[polish] uploading movies ahead stopped ({self.off}): frames uploaded by the worker")
            return None

    def _put(self, sub: np.ndarray) -> torch.Tensor:
        import warnings
        with gpu.on_stream(self.stream), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            t = self._staged(sub) if self.dev.type == "cuda" else torch.from_numpy(sub).to(self.dev)
        self.stream.synchronize()
        return t

    STAGE = 64 << 20                                    # bytes per pinned staging buffer (two)

    def _staged(self, fr: np.ndarray) -> torch.Tensor:
        """fr on the GPU through two pinned staging buffers (copied into one while the other's DMA runs): a copy from
        pageable memory holds the driver, so the worker's kernels waited for it - the upload overlapped nothing."""
        if not hasattr(self, "_pin"):
            self._pin = [torch.empty(self.STAGE, dtype=torch.uint8).pin_memory() for _ in range(2)]
            self._ev = [None, None]
        flat = torch.from_numpy(fr.reshape(-1).view(np.uint8))
        out = torch.empty(flat.numel(), dtype=torch.uint8, device=self.dev)
        for k, i in enumerate(range(0, flat.numel(), self.STAGE)):
            j, b = min(i + self.STAGE, flat.numel()), k % 2
            if self._ev[b] is not None:
                self._ev[b].synchronize()               # (that buffer's last DMA done)
            self._pin[b][:j - i].copy_(flat[i:j])
            out[i:j].copy_(self._pin[b][:j - i], non_blocking=True)
            self._ev[b] = gpu.event()
            self._ev[b].record(self.stream)
        return out.view(torch.from_numpy(fr[:0]).dtype).view(fr.shape)

    def release(self, blk: Any) -> None:
        """Unmap the consumed movie while kernels for that movie are submitted."""
        from .pipeline import _release
        if blk is not None:
            self._pending = self._cleanup.submit(_release, blk)

    def _drain(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    def get(self, m: int):
        """(shared block, frames on the host, frames on the GPU or None) of movie m (the next in the order)."""
        from .pipeline import _release
        # Finish the previous unmap before opening another decode slot.
        self._drain()
        k, blk, fr, t, err = self.q.get()
        self.slot.release()
        if k != int(m) or err is not None:
            if blk is not None:
                _release(blk)
            if k != int(m):
                raise RuntimeError(f"polish upload: movie {m} asked for, {k} next")
            raise err
        if t is not None and self.stream is not None and gpu.is_gpu(t.device):
            t.record_stream(gpu._mod(self.dev).current_stream(self.dev))   # (freed after the worker's own use)
        return blk, fr, t

    def close(self):
        from .pipeline import _release
        self.stop.set()
        self.slot.release()
        while self.t.is_alive() or not self.q.empty():
            try:
                k, blk, fr, t, err = self.q.get(timeout=0.2)
            except Exception:                           # noqa: BLE001 - queue.Empty
                continue
            self.slot.release()
            if blk is not None:
                _release(blk)
        self._cleanup.shutdown()
        self._drain()


class _Writer:
    """One GPU: the polished particles of a movie written on a thread of their own while the GPU works on the next
    (in the movies' order; at most two movies waiting). The first error is raised by put / close."""

    def __init__(self, done):
        import queue
        self.done, self.q, self.err = done, queue.Queue(maxsize=2), None
        self.t = threading.Thread(target=self._run, daemon=True, name="polish-writer")
        self.t.start()

    def _run(self):
        while True:
            x = self.q.get()
            if x is None:
                return
            if self.err is None:
                try:
                    self.done(*x)
                except BaseException as e:              # noqa: BLE001 - raised on the worker's thread
                    self.err = e
            del x  # release the images before waiting for the next movie

    def put(self, m, r):
        if self.err is not None:
            raise self.err
        self.q.put((m, r))

    def close(self, raise_error: bool = True, failing: BaseException | None = None):
        self.q.put(None)
        self.t.join()
        if self.err is not None:
            if raise_error:
                raise self.err
            if self.err is not failing:
                print(f"[polish] writing the particles failed too: {type(self.err).__name__}: {self.err}", flush=True)


def _polish_sum(x: torch.Tensor, weights: torch.Tensor | None, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """Move frames along fitted tracks and sum. Defocus-corrected inputs are already weighted."""
    b, n, h, w = x.shape
    if (weights is not None and gpu.uses_cuda(x.device) and 4 <= n <= 48 and n % 4 == 0
            and 4_000_000 <= x.numel() < 2**30 and weights.shape == (n, h, w)
            and px.shape == (b, n, w) and py.shape == (b, n, h)
            and weights.dtype == torch.float32 and x.dtype == px.dtype == py.dtype == torch.complex64
            and all(t.device == x.device and t.is_contiguous() and not t.requires_grad
                    and not t.is_conj() and not t.is_neg() for t in (x, weights, px, py))
            and os.environ.get("CELERIS_POLISH_FUSED", "1") != "0"
            and not torch.are_deterministic_algorithms_enabled()):
        if gpu.sm80_or_newer(x.device) and splat.enabled(x):
            with gpu.optional_kernel("polished frame sum", fallback_on_oom=True):
                return splat.polish_sum(x, weights, px, py)
    if weights is not None:
        x.mul_(weights[None])
    x *= px[..., None, :]
    x *= py[..., None]
    return x.sum(1)


class _OpticalCorrection:
    """One immutable fit per worker. Only full batches share graph storage."""

    def __init__(self, fit: OpticsFit, box_a: float, batch: int, spare: float) -> None:
        self.fit, self.box_a, self.batch = fit, box_a, batch
        self.spare = spare
        self.apply = self.replay = self.images = self.groups = None
        self.enabled = os.getenv("CELERIS_POLISH_GRAPH", "1") != "0"

    def __call__(self, img: torch.Tensor, group: torch.Tensor | np.ndarray) -> torch.Tensor:
        from .optics import _image_correction

        n, b, _ = img.shape
        # Allow for 44 complex Taylor grids, group phases, static input
        # and output batches, FFT work areas and the track graph.
        budget = b * b * (256 + 4 * len(self.fit.odd) + 40 * self.batch) + (512 << 20)
        if (self.enabled and gpu.uses_cuda(img.device) and img.dtype == torch.float32 and not img.requires_grad
                and 0 < n <= self.batch <= 64 and 64 <= b <= 512 and self.spare > budget
                and not torch.is_autocast_enabled() and not torch.are_deterministic_algorithms_enabled()
                and gpu.sm80_or_newer(img.device) and splat.enabled(img)):
            try:
                if self.apply is None:
                    self.apply = _image_correction(self.fit, self.box_a, b, img.device, reuse=True)
                if n != self.batch:
                    return self.apply(img, group)
                if self.images is None:
                    # Warm the FFT plans and the fused kernel before capture.
                    result = self.apply(img, group)
                    self.images = torch.empty_like(img)
                    self.groups = torch.empty(n, dtype=torch.long, device=img.device)
                    return result
                self.images.copy_(img)
                self.groups.copy_(torch.as_tensor(group))
                if self.replay is None:
                    self.replay = gpu.capture_tensor(img.device, lambda: self.apply(self.images, self.groups))
                return self.replay()
            except gpu.OutOfMemoryError:
                raise
            except Exception as exc:
                if _cuda_fault(exc):
                    raise
                self.apply = self.replay = self.images = self.groups = None
                self.enabled = False
                gpu.kernel_fallback("polish optical correction", exc)
        return correct_images(img, self.fit, self.box_a, group)


class _Worker:
    """One device's share of a Polish job, one per worker thread (multigpu.map_devices): the half maps built on its device,
    the frequency grids, the references (Volume.mag is set while projecting: never shared between threads) and, for the
    second pass, the fitted frame weights. Both passes are per movie: the first returns the movie's sums, the second its
    polished particles; the calling thread adds the sums (in the movies' order) and writes the particles, so the job's
    results do not depend on how many devices share it or which took which movie."""

    def __init__(self, dev, c, slot: int):
        self.dev, self.c, self.slot = dev, c, slot
        bi, box_a = c.bw, c.box_a           # (the spectra's working grid: the cuts cropped to it, _cut crop)
        plans = getattr(c, "plans", None) or {}
        plan = plans.get(str(dev)) or (next(iter(plans.values())) if plans else None)
        self.spare = plan.free - plan.planned if plan is not None else 0
        self.batch = plan.batch if plan is not None else c.s.batch
        apix_w = c.mic_apix if bi == c.bi else c.box_a / bi
        self.vols = _half_maps(c.project, c.rj, bi, apix_w, c.max_res, dev, c.s.cls,
                               **(dict(pad=plan.pad) if plan is not None and plan.pad != 2 else {}),
                               **(dict(scale_box=c.bi) if c.bi != bi else {}))
        self.fy, self.fx = fy, fx = freqs(bi, dev)
        self.kr = kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)                # cycles / box
        self.shell = torch.round(kr).long().clamp(max=n_shells(c.bi, bi) - 1)
        self.band = (kr >= 1) & (kr <= box_a / c.max_res)
        self.herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)               # rfft half plane: count twice
        ofit = c.P["optics_fit"]
        self.M_opt = self.odd_f = None
        if ofit is not None:
            self.M_opt = torch.tensor(ofit.mag, device=dev, dtype=torch.float32)
            u_ = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / box_a / ofit.s_max
            th_ = torch.atan2(fy[:, None].expand_as(u_), fx[None, :].expand_as(u_))
            self.odd_f = torch.exp(1j * torch.stack([ofit.odd_phase(u_, th_, q) for q in range(len(ofit.odd))]))
        self.weighted = False

    # ---- references and frame cuts
    def reference(self, j, A=None, dz=0.0, other: bool = False, ctf: bool = True):
        """C * P (B, bi, bh) of particles j: their half map's projection times their CTF (poses A, defocus + dz: the
        joint fit's derivatives; other: the OTHER half map's - only the bayesian search's held-out score uses it; ctf
        False: without the CTF, the odd optics kept - the per-frame defocus curves put the CTF on themselves)."""
        c, dev, P = self.c, self.dev, self.c.P
        bi = c.bw
        A = P["A"][j].to(dev) if A is None else A
        hv = torch.as_tensor(P["half"][j], device=dev)
        if other:
            hv = 1 - hv
        with PROF("ref_project", dev):
            ref = torch.zeros((len(j), bi, bi // 2 + 1), dtype=torch.complex64, device=dev)
            for v in self.vols:
                v.vol.mag = self.M_opt
            for h in (0, 1):
                k = torch.nonzero(hv == h).squeeze(1)
                if len(k):
                    ref[k] = self.vols[h].project(A[k])
            for v in self.vols:
                v.vol.mag = None

        def rows(name):
            c_ = P[name][j].to(dev)
            if dz:
                c_ = c_.clone()
                c_[:, :2] += dz
            return c_
        if P["optics_fit"] is None:
            return ref * ctf_2d(rows("ctf"), P["optics"], self.fy, self.fx, c.box_a) if ctf else ref
        g = torch.as_tensor(P["optics_group"][j], device=dev)
        if not ctf:
            return ref * self.odd_f[g]
        return ref * self.odd_f[g] * ctf_2d(rows("ctf_detector"), P["optics"], self.fy, self.fx, c.box_a)

    def ctf_rows(self, j) -> torch.Tensor:
        """The CTF rows (B, 6) the reference of particles j uses (the detector's frame with optics: ctf_detector)."""
        P = self.c.P
        return P["ctf" if P["optics_fit"] is None else "ctf_detector"][j].to(self.dev)

    def ctf_fn(self, p: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor) -> torch.Tensor:
        """The reference's CTF of rows p (m, 6) at frequencies ky (Ky,), kx (Kx,) in 1/A: (m, Ky, Kx), with the rows'
        B-factor envelope and scale (the likelihood curves keep them)."""
        box_a = self.c.box_a
        return ctf_2d(p, self.c.P["optics"], ky * box_a, kx * box_a, box_a, bfactor=self.has_b)

    @property
    def has_b(self) -> bool:
        """Whether any particle's CTF row has a B-factor (host table: ctf_2d then makes no GPU test per call)."""
        if getattr(self, "_has_b", None) is None:
            P = self.c.P
            t = P["ctf" if P["optics_fit"] is None else "ctf_detector"]
            self._has_b = bool(has_bfactor(t)) if t.device.type == "cpu" else bool(torch.any(t[:, 4] != 0))
        return self._has_b

    def ref_derivative(self, j):
        """d (C P) / d q (B, 4, bi, bh): three small rotations in the image frame (per degree), defocus (per 100 A)."""
        from .framewarp import rotvec_matrix
        A0, eps, out = self.c.P["A"][j].to(self.dev), 0.25, []
        for ax in range(3):
            v = torch.zeros((1, 3), device=self.dev)
            v[0, ax] = math.radians(eps)
            Rp, Rm = rotvec_matrix(v), rotvec_matrix(-v)
            out.append((self.reference(j, Rp @ A0) - self.reference(j, Rm @ A0)) / (2 * eps))
        out.append((self.reference(j, dz=50.0) - self.reference(j, dz=-50.0)))
        return torch.stack(out, 1)

    def batches(self, mic, sel, cached=None, other: bool = False, ctf: bool = True, *, need_ref=True):
        """Per batch of the movie's particles: (indices, frame spectra X (B, n, bi, bh), reference C*P (B, bi, bh)).
        cached: the batches' spectra kept from the first pass, [(indices, float16 view_as_real spectra)]; other: the
        references from the other half map (the bayesian search's held-out score); ctf False: P without the CTF.
        With tracks already fitted, need_ref=False skips the projection and returns None in its place."""

        def projection(j: torch.Tensor | np.ndarray) -> torch.Tensor | None:
            if not need_ref:
                return None
            with PROF("reference", dev):
                return self.reference(j, other=other, ctf=ctf)

        dev = self.dev
        if cached is not None:              # (cut as pass 1's device did: this device's plan may allow fewer)
            for jc, Xc in cached:
                for i in range(0, len(jc), self.batch):
                    j, Xh = jc[i:i + self.batch], Xc[i:i + self.batch]
                    with PROF("cache_to_gpu", dev):
                        X = torch.view_as_complex(Xh.to(dev).float())
                    ref = projection(j)
                    yield j, X, ref
                    X = ref = None          # (not held while the next batch is made: BATCH_BYTES)
            return
        c = self.c
        with PROF("frames_irfft", dev):
            R = mic.frames()                       # (spectra: inverse FFTs a frame at a time)
        for i in range(0, len(sel), self.batch):
            j = sel[i:i + self.batch]
            with PROF("cut", dev):
                pos = _frame_positions(mic, c.P["centre"][j], dev)
                X = _cut(R, pos, c.bi, c.sgn, crop=c.bw if c.bw != c.bi else None)
            ref = projection(j)
            yield j, X, ref
            X = ref = None                  # (not held while the next batch is cut: BATCH_BYTES)
        del R

    # ---- pass 1: a movie's sums for the per-frame signal and noise
    def first(self, mic, sel, keep: bool):
        """num (n, NS) = sum Re(X conj(ref)), pw (n, NS) = sum |X|^2 per frame and shell, den (NS) = sum |ref|^2 (float64,
        on the host), and the batches' spectra (float16) when keep."""
        NS = n_shells(self.c.bi, self.c.bw)
        n_fr = mic.shape[0]
        sh, herm = self.shell.reshape(-1), self.herm
        num = torch.zeros((n_fr, NS), device=self.dev, dtype=gpu.wide(self.dev))     # (float32 on MPS)
        pw = torch.zeros_like(num)
        den = torch.zeros(NS, device=self.dev, dtype=num.dtype)
        kept = [] if keep else None
        for j, X, ref in self.batches(mic, sel):
            with PROF("p1_sums", self.dev):
                num.index_add_(1, sh, ((X * ref.conj()[:, None]).real * herm).sum(0).reshape(n_fr, -1).to(num.dtype))
                pw.index_add_(1, sh, ((X.abs() ** 2) * herm).sum(0).reshape(n_fr, -1).to(num.dtype))
                den.index_add_(0, sh, ((ref.abs() ** 2) * herm).sum(0).reshape(-1).to(num.dtype))
            if kept is not None:
                with PROF("p1_cache_to_host", self.dev):
                    kept.append((j, torch.view_as_real(X).half().cpu()))
            X = ref = None                  # (the batch's arrays go before the next is cut)
        return num.cpu().double(), pw.cpu().double(), den.cpu().double(), kept

    # ---- pass 2: tracks and polished sums
    def weights(self, a_mod, sig2, w):
        """The second pass's terms on this device from the fitted frame model (host tensors); once per worker."""
        if self.weighted:
            return self
        c, dev, s = self.c, self.dev, self.c.s
        a_mod, sig2, w = (x.to(dev) for x in (a_mod, sig2, w))
        shell, herm, band, kr, fy, fx = self.shell, self.herm, self.band, self.kr, self.fy, self.fx
        box_a, box = c.box_a, c.box
        self.a_full = a_mod[:, shell]
        self.wl_full = (a_mod / sig2.clamp_min(1e-30))[:, shell] * herm[None]
        info = a_mod ** 2 / sig2.clamp_min(1e-30)                  # (the frames' shares: defocus_frames' correction)
        self.rho = (info / info.sum(0, keepdim=True).clamp_min(1e-30))[:, shell]
        self.basis = _basis(len(a_mod), dev)                                         # (n, 3)
        self.prior = torch.tensor([s.sigma_c0_a, s.sigma_c1_a, s.sigma_c2_a], device=dev) ** -2
        self.ky_1, self.kx_1 = fy / box_a, fx / box_a                                  # 1/A
        self.tband = _TrackBand(self.wl_full, band, box_a / max(10.0, 2 * c.max_res), fy, fx, box_a)
        self.fit_tracks = _TrackFitter(self.tband, self.basis, self.prior, self.batch, self.spare)
        self.wsum = w[:, shell]                                                        # (n, bi, bh)
        from .particleimage import background_ring
        self.bg = background_ring(box, c.out_apix, c.particle_a, dev)      # (the stored-image path: particleimage.py)
        fit = c.P["optics_fit"]
        self.correction = None if fit is None else _OpticalCorrection(fit, box * c.out_apix, self.batch, self.spare)
        self.weighted = True
        return self

    def second(self, m: int, mic, kept) -> dict:
        """Movie m's polished particles: images, centres and the particle table's columns (+ the frame warp's fields,
        recorded by the calling thread). mic: its frames (None: kept = the first pass's cuts)."""
        from . import framewarp as fw
        c, dev, s, P = self.c, self.dev, self.c.s, self.c.P
        bi, box, box_a, max_res = c.bw, c.box, c.box_a, c.max_res
        band = self.band
        sel = np.flatnonzero(P["movie"] == m)
        imgs, written = None, 0
        new_c, trk, mvd, coef = [], [], [], []
        field_rms, warp = None, None

        def polished(j, X, d, cf, dz=None):
            with PROF("polished", dev):
                _polished(j, X, d, cf, dz)

        def _polished(j, X, d, cf, dz=None):
            """The polished images of batch j: frames moved back along d (B, n, 2) A (by -d), weighted, summed; dz (B, n)
            A, host: each frame's defocus offset (defocus_frames), its CTF taken to the particle's before the sum."""
            nonlocal imgs, written
            trk.append((d - d.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).sqrt().cpu().numpy())
            mvd.append(d.mean(1).norm(dim=-1).cpu().numpy())
            coef.append(cf.reshape(len(j), 6).cpu().numpy())
            # the frames moved by -d: exp(2 pi i k.d) as its column and row factors (_cut), weighted and summed
            # batches() yields fresh spectra, including when unpacking the host cache.
            # This is their last use, so avoid another full particle-by-frame allocation.
            weights = self.wsum
            moved = None if dz is None else np.flatnonzero(np.any(dz != 0, axis=1))
            if moved is not None and len(moved):        # (particles whose frames all keep its defocus: not touched)
                from .framedefocus import correction
                X.mul_(weights[None])
                weights = None
                # the oscillation alone: a B-factor envelope / scale in the rows would put C C_n and sum rho C_m^2
                # far under beta at high resolution (E^2 ~ 0.002 at 2 A for B 150), r -> 1 where it should act
                rows_all, n_ = self.ctf_rows(j).clone(), X.shape[1]
                rows_all[:, 4], rows_all[:, 5] = 0.0, 1.0
                for q in range(0, len(moved), 2):       # (two particles at a time: n frames' CTFs on the whole grid)
                    b = torch.as_tensor(moved[q:q + 2], device=dev)
                    rows = rows_all[b]
                    rn = rows[:, None].repeat(1, n_, 1)
                    z = torch.as_tensor(dz[moved[q:q + 2]], dtype=rn.dtype, device=dev)
                    rn[..., 0] += z
                    rn[..., 1] += z
                    Cn = ctf_2d(rn.reshape(-1, rows.shape[1]), P["optics"], self.fy, self.fx, box_a, bfactor=False)
                    Cn = Cn.reshape(len(b), n_, *Cn.shape[1:])
                    X[b] *= correction(ctf_2d(rows, P["optics"], self.fy, self.fx, box_a, bfactor=False), Cn,
                                       self.rho)
                    del Cn
            # The track fit can return a frame-major view. Pack two offsets per
            # frame here so both much larger phase arrays are particle-major.
            d = d.contiguous()
            px = torch.exp((2j * math.pi) * (d[..., 0, None] * self.kx_1))
            py = torch.exp((2j * math.pi) * (d[..., 1, None] * self.ky_1))
            S = _polish_sum(X, weights, px, py)
            del px, py
            if bi != box:
                S = pp.crop_half(S, box, box)
            im = torch.fft.irfft2(S, s=(box, box), norm="forward")
            if self.correction is not None:
                im = self.correction(im, P["optics_group"][j])
            im = pim.normalise(im, self.bg)
            if c.box_keep != box:           # refocus: x its plain CTF in the window, the compact box kept
                im = pim.refocus_cut(im, pim.refocus_rows(P["ctf"][j], dev), P["optics"], c.out_apix, c.box_keep)
            # Each batch is already in output order. Copy once, preserving
            # the result dtype even when a larger refocus window was used.
            if imgs is None:
                imgs = pim.host_stack(len(sel), im.shape[-1], im.device, im.dtype)
            imgs[written:written + len(j)].copy_(im)
            written += len(j)
            new_c.append(P["centre"][j])                    # the particle is there: the frames moved back by all of d

        bt = self.batches(mic, sel, kept)
        bayes = s.motion == "bayesian"
        traj = dome = dz_all = None
        if (s.warp or bayes) and len(sel):
            xy_px = P["centre"][sel] / c.mic_apix
            half_ = np.asarray(P["half"][sel])
            with PROF("surfaces", dev):
                tt = fw.build_terms(bt, bi, box_a, band, self.wl_full, self.a_full, xy_px, c.frame_shape, half_,
                                    max_res, s.warp_range_a, lo_res_a=max(10.0, 2 * max_res), dev=dev)
            if s.warp:
                fields = fw.fit_fields(tt, per_half=s.warp_per_half, seed=s.seed + int(m), max_grid=s.warp_max_grid,
                                       knots=s.warp_knots, sigma_a=s.warp_sigma_a, folds=s.warp_folds,
                                       min_gain=s.warp_min_gain)
                d_f = fw.displacements(tt, fields)
            else:
                d_f = np.zeros((len(sel), tt.n, 2), np.float32)
            sigmas = [s.warp_track_scale * x for x in (s.sigma_c0_a, s.sigma_c1_a, s.sigma_c2_a)]
            if bayes:
                from . import bayesmotion as bm
                # each half set of the micrograph alone: its own GP over its own particles, its own L-BFGS - nothing
                # of one half set (data, positions) enters the other's trajectories
                d_tr = np.zeros_like(d_f)
                with PROF("bayes_solve", dev):
                    for h in np.unique(half_):
                        k = np.flatnonzero(half_ == h)
                        grp = bm.Groups([(tt, k, P["centre"][sel][k])], dev)
                        d_tr[k] = bm.solve(grp, c.hyper, c.dpf, s.sigma_c0_a, d0=d_f[k])
                        del grp
                c_all = torch.as_tensor(bm.project_quadratic(d_tr), dtype=torch.float32)
                traj = (d_tr, d_f if s.warp else None, half_)
            elif s.joint_rounds:
                c_all = _joint_rounds(s, tt, fields, sel, P, self.batches, mic, kept, self.ref_derivative, bi, box_a,
                                      band, self.wl_full, self.a_full, max_res, sigmas, s.warp_range_a, dev, c.log)
                d_f = fw.displacements(tt, fields)
            else:
                c_all = fw.fit_tracks(tt, d_f, sigmas)
            del tt
            if s.warp:
                field_rms = np.sqrt((d_f ** 2).sum(-1).mean(1)).astype(np.float32)
                warp = (fields, xy_px, d_f)
            if not bayes:
                d_tr = np.einsum("nk,bkx->bnx", self.basis.cpu().numpy(), c_all.numpy())
            if s.defocus_frames != "off":
                with PROF("defocus_frames", dev):
                    dz_all, dome = self.defocus_frames(mic, sel, kept, d_f + d_tr, xy_px, half_, s.seed + int(m))
            at = 0
            for j, X, _ in self.batches(mic, sel, kept, need_ref=False):
                with torch.no_grad():
                    k = slice(at, at + len(j))
                    polished(j, X, torch.as_tensor(d_f[k] + d_tr[k], device=dev, dtype=torch.float32),
                             c_all[k].to(dev), None if dz_all is None else dz_all[k])
                at += len(j)
                X = None
            bt = ()
        basis = self.basis
        for j, X, ref in bt:
            cf = self.fit_tracks(X, ref)
            with torch.no_grad():
                polished(j, X, torch.einsum("nk,bkx->bnx", basis, cf), cf)
            X = ref = cf = None
        if len(sel):
            if written != len(sel):
                raise RuntimeError(f"polished {written} of {len(sel)} selected particles")
            imgs, new_c = imgs.numpy(), np.concatenate(new_c)
            trk, mvd = np.concatenate(trk).astype(np.float32), np.concatenate(mvd).astype(np.float32)
            coef = np.concatenate(coef).astype(np.float32)
        else:
            imgs, new_c = np.zeros((0, box, box), np.float32), np.zeros((0, 2))
            trk, mvd = np.zeros(0, np.float32), np.zeros(0, np.float32)
            coef = np.zeros((0, 6), np.float32)
        cols = dict(score=np.zeros(len(sel), np.float32), track_rms_a=trk, track_mean_a=mvd,
                    half=P["half"][sel].astype(np.uint8),
                    **{f"track_c{k}{ax}": coef[:, 2 * k + i] for k in range(3) for i, ax in enumerate("xy")})
        if field_rms is not None:
            cols["field_rms_a"] = field_rms
            # the poses these centres go with, shifts from the extraction's centres (= the refinement's: the centres are
            # the refined ones): a Reconstruct with poses = this job starts from shift 0 (jobs._posed_particles)
            rot, tilt, psi = (np.asarray(v)[sel].astype(np.float32) for v in P["pose"])
            if s.joint_rounds:
                from .abinitio import matrix_to_euler
                rot, tilt, psi = (v.cpu().numpy().astype(np.float32) for v in matrix_to_euler(P["A"][sel]))
            sh = (new_c - P["xy_ex"][sel]).astype(np.float32)
            cols.update(rot=rot, tilt=tilt, psi=psi, shift_x_a=sh[:, 0], shift_y_a=sh[:, 1])
        if P["per_particle_ctf"] or s.joint_rounds:  # refined defocus (CtfRefine) goes on with the polished particles
            c_ = P["ctf"][sel].numpy()
            cols.update(defocus_u=c_[:, 0], defocus_v=c_[:, 1], defocus_angle=c_[:, 2])
        if P.get("ctf_extra"):                       # phase shift, CTF B-factor and scale go on with them too
            from .ctflocal import CTF_COLUMN
            c_ = P["ctf"][sel].numpy()
            cols.update({k: c_[:, CTF_COLUMN[k]] for k in P["ctf_extra"]})
        if s.defocus_frames != "off":               # the per-frame defocus: change over the movie, rms about the mean
            z_ = dz_all if dz_all is not None else np.zeros((len(sel), 2))
            cols.update(defocus_change_a=(z_[:, -1] - z_[:, 0]).astype(np.float32),
                        defocus_frames_rms_a=np.sqrt((z_ ** 2).mean(1)).astype(np.float32))
        return dict(sel=sel, imgs=imgs, new_c=new_c, cols=cols, warp=warp, traj=traj, dome=dome)

    def defocus_frames(self, mic, sel, kept, d: np.ndarray, xy_px, half_, seed: int):
        """The movie's per-frame defocus (framedefocus.py): curves of its particles moved along d (N, n, 2) A against
        their half maps, the surfaces (and particle terms) per half set. Returns dz (N, n) A and the micrograph's
        record (framedefocus.micrograph_numbers)."""
        from . import framedefocus as fd
        c, s = self.c, self.c.s
        cv = fd.build_curves(self.batches(mic, sel, kept, ctf=False), d, self.ctf_rows, self.ctf_fn, self.wl_full,
                             self.a_full, self.band, c.bw, c.box_a, c.max_res, xy_px, c.frame_shape, half_,
                             s.defocus_frames_range_a, c.P["optics"].wavelength, lo_res_a=max(6.0, 1.6 * c.max_res),
                             dev=self.dev)
        res, dz = fd.fit_domes(cv, per_half=True, seed=seed, mode=s.defocus_frames,       # (always per half set)
                               degree=s.defocus_frames_degree, knots=s.defocus_frames_knots,
                               sigma_a=s.defocus_frames_sigma_a, sigma_particle_a=s.defocus_frames_sigma_particle_a,
                               folds=s.warp_folds, min_gain=s.defocus_frames_min_gain)
        rec = fd.micrograph_numbers(res, dz, xy_px, c.frame_shape, cv.n)
        del cv
        return dz, rec


def same_frame_count(project: Project, mc: Job, movies) -> tuple[np.ndarray, dict]:
    """The movies whose micrographs (MotionCtf's Stats: meta "frames") have the most common number of frames, and
    {movie: frames} of the others. Polish fits one weight per frame for all movies, and a movie with another count
    failed the whole job in its second pass ("size of tensor a (30) must match ... (40)": EMPIAR-10288, 2 of 821 movies
    with 30 frames, admitted by MotionCtf's cut-short check because they came first). Micrographs without the count
    (older jobs) are kept."""
    movies = np.asarray(movies)
    if not len(movies):
        return movies, {}
    nf = {}
    for m, meta in zip(*project.micrographs(mc, movies=movies)[["movie_id", "meta"]].to_numpy().T):
        try:
            f = json.loads(meta or "{}").get("frames")
        except (TypeError, ValueError):
            f = None
        if f:
            nf[int(m)] = int(f)
    if len(set(nf.values())) < 2:
        return movies, {}
    vals, cnt = np.unique(list(nf.values()), return_counts=True)
    common = int(vals[np.argmax(cnt)])
    odd = {m: f for m, f in nf.items() if f != common}
    return movies[~np.isin(movies, list(odd))], odd


@logged
@gpu.repeatable(strict=True)
def run_polish(project: Project, job, log=print) -> dict:
    """Both passes run per movie on the job's devices (its gpus setting: gpu.job_devices; auto = one GPU), one worker
    thread each (multigpu.map_devices); the sums of the first pass are added and the particles of the second written by
    this thread, so one GPU and several give the same particles. Around the GPU's work on a movie: the next movies decoded
    by _decoders() processes, on one GPU the next one uploaded (_Upload) and the last one written (_Writer) meanwhile.
    CELERIS_PROFILE_POLISH=1 logs the time of each stage (PROF)."""
    from types import SimpleNamespace
    from . import multigpu
    from .pipeline import _decode_pool, _release
    job = project.job(job)
    p = job.params
    s = PolishSettings(**{k: v for k, v in p.items() if k in PolishSettings.__dataclass_fields__})
    if s.motion not in ("tracks", "bayesian"):
        raise ValueError(f"Polish motion {s.motion!r}: tracks or bayesian")
    bayes = s.motion == "bayesian"
    if bayes and s.joint_rounds:
        raise ValueError("Polish joint_rounds fits the quadratic tracks: it does not go with motion bayesian")
    _check_defocus_frames(s)
    from .ctfrefit import motion_source
    # the job that corrected the motion: a CTF refit's movies are read with its source's settings as they are now
    rj, mc = project.job(p["refine"]), motion_source(project, project.job(p["micrographs"]))
    devs = gpu.job_devices(s.gpus)
    dev = torch.device(devs[0])
    multi = len(devs) > 1
    t_start = time.perf_counter()
    P = _particles(project, job, log)
    if s.defocus_frames != "off" and (P["optics"].no_ctf or P["optics"].phase_flip or P["optics"].refocus):
        raise ValueError("Polish defocus_frames needs the particles' full CTF (not none, phase flipping or refocused "
                         "images)")
    if p.get("centres") != CENTRES:
        project.update_params(job, centres=CENTRES)
    movies = np.unique(P["movie"])
    movies, odd = same_frame_count(project, mc, movies)
    if odd:
        n_odd = int(np.isin(P["movie"], list(odd)).sum())
        shown = ", ".join(f"{project.movie(int(m))['stem']}: {f}" for m, f in list(odd.items())[:5])
        log(f"[polish] {len(odd)} micrograph(s) left out, their movies have another number of frames than the "
            f"{len(movies)} others ({shown}): "
            f"{n_odd:,} particles not polished (one weight per frame is fitted for all)")
    mic_apix = mc.params["apix"] * mc.params["bin"]
    out_apix, box = p["out_apix"], int(p.get("work_box") or p["box"])
    box_keep = int(p["box"])                    # (refocus: the compact box written; box = the window worked in)
    if box_keep != box and (P["optics_fit"] is not None or P["optics"].even_u4):
        raise ValueError("Polish refocus_box_a: not yet with optics a CtfRefine applies on the fly (use CtfRefine "
                         "optics_images stacks, or polish without refocusing)")
    bi = pk.source_box(box, mic_apix, out_apix)                                     # box at the frame pixel size
    out_apix = bi * mic_apix / box              # exact (extractions by older versions stored the requested one)
    box_a = bi * mic_apix
    from .jobinputs import resolution
    rs = project.summary_of(rj)
    max_res = s.max_res_a or max(2.5 * mic_apix, float(rs.get("resolution_a") or resolution(rs, s.cls) or 4.0))
    # the spectra's working grid: the cuts' spectra cropped right after the cut to what the band (max_res: the half
    # maps' box) and the polished particles' box need - no coefficient past both is ever read
    bw = min(bi, max(box, band_box(bi, mic_apix, max_res)))
    bw += bw % 2
    NS = n_shells(bi, bw)
    sgn = -1.0 if p.get("dark", True) else 1.0
    sample = [movies[i] for i in sorted({0, len(movies) // 2, len(movies) - 1})] if len(movies) else []
    n_dec = _decoders(devs, [project.movie(int(m))["path"] for m in sample], pp.eer_args(mc.params))
    log(f"[polish] {len(P['uid']):,} particles on {len(movies)} micrographs; frames cut at {bi} px "
        f"({mic_apix:.3f} A/px){f', spectra cropped to {bw} px' if bw != bi else ''}, tracks and weights up to "
        f"{max_res:.2f} A; particles written at {box_keep} px, {out_apix:.4g} A/px"
        + (f"; on {multigpu.describe(devs)}" if multi else "") + f" ({n_dec} movie-reading processes)")
    res_in = resolution(rs, s.cls) if s.cls else resolution(rs)
    _coarse_note = coarse_note(res_in)
    if _coarse_note:
        log(f"[polish] warning: {_coarse_note}")
    if p.get("box_px") and 2 * out_apix * 1.2 > max_res:
        _nyq_warn = (f"the polished particles' pixel size ({out_apix:.3g} A/px, Nyquist {2 * out_apix:.2f} A) cuts "
                     f"the resolution the refinement reached and the tracks used ({max_res:.2f} A): a refinement of "
                     f"them cannot go past ~{2 * out_apix * 1.2:.2f} A (box_px; 0: the extraction's pixel size)")
        log(f"[polish] warning: {_nyq_warn}")
    else:
        _nyq_warn = None
    # memory: each GPU's padding and batch from its own free memory (plan_memory), refused here when nothing fits
    dims = _frame_dims(project, mc, movies)
    upload_ok = not multi and dev.type == "cuda" and UPLOAD_AHEAD
    plans = {}
    reserve = per_extra = 0
    if dims is not None and (s.warp or s.joint_rounds):     # a micrograph's correlation surfaces (framewarp)
        n_most = int(np.bincount(np.unique(np.asarray(P["movie"]), return_inverse=True)[1]).max()) \
            if len(P["movie"]) else 0
        reserve = surface_bytes(n_most, dims["frames"], s.warp_range_a, max_res, joint=bool(s.joint_rounds))
        if s.joint_rounds:                                   # (ref_derivative: 3 derivative references per particle)
            per_extra = 3 * 8 * bw * (bw // 2 + 1)
    if dims is not None and s.defocus_frames != "off":       # per-frame defocus: the correction (2 particles x n frames,
        from .framedefocus import curve_bytes            # ~12 arrays), the curves' CTF work and the curves of the largest
        n_most_ = int(np.bincount(np.unique(np.asarray(P["movie"]), return_inverse=True)[1]).max()) \
            if len(P["movie"]) else 0                    # micrograph (framedefocus.curve_bytes)
        reserve += 12 * 2 * 8 * dims["frames"] * bw * (bw // 2 + 1) + curve_bytes(
            n_most_, dims["frames"], bw, box_a, max_res, s.defocus_frames_range_a, P["optics"].wavelength)
    # (_bayes_search sizes its own blocks from what is free when it runs: half of gpu_free)
    hb = band_box(bw, box_a / bw, max_res)
    pads = POLISH_PADS
    geom = [int(bw), int(hb)]                   # (box, box_px and max_res_a as the half maps and the spectra see them)
    kept = p.get("polish_pad") if p.get("polish_pad") in POLISH_PADS and p.get("polish_pad_geometry") == geom else None
    if kept is not None:                        # a run again at the same boxes: its first run's padding, if it fits
        pads = (kept,) + tuple(x for x in POLISH_PADS if x < kept)
    planned = [d for d in devs if _device_free(d) is not None and dims is not None]
    for d in devs:
        if d not in planned:
            plans[str(d)] = MemoryPlan(2, s.batch, 0, 0, {}, upload=-1)          # (no limit known: as before)
            if _device_free(d) is not None:
                log(f"[polish] the frame count / size of {mc.name}'s micrographs is not recorded: padding 2 and batch "
                    f"{s.batch} without a memory plan")

    if planned:
        for d, pl in zip(planned, plan_devices([_device_free(d) for d in planned], hb, bw, dims["frames"], dims["px"],
                                               dims["raw_px"], s.batch, dims["bytes"], upload=upload_ok, pads=pads,
                                               reserve=reserve, per_extra=per_extra)):
            gpu.reset_peak_memory_stats(d)
            plans[str(d)] = pl
            log(f"[polish] GPU memory on {d}: {pl.describe()}")
        pad = plans[str(planned[0])].pad
        if p.get("polish_pad") != pad or p.get("polish_pad_geometry") != geom:
            project.update_params(job, polish_pad=pad, polish_pad_geometry=geom)
    small = sorted({pl.pad for pl in plans.values() if pl.pad != 2})
    _pad_note = None
    if small:
        x = small[0]
        why = "to fit the GPU's memory"
        if kept is not None and x == kept:      # (kept: would a larger one fit now?)
            fits = plan_devices([_device_free(d) for d in planned], hb, bw, dims["frames"], dims["px"],
                                dims["raw_px"], s.batch, dims["bytes"], reserve=reserve, per_extra=per_extra)[0].pad
            why = "kept from this job's first run" + (f" (padding {fits:g} would fit now)" if fits > x else "")
        txt = (f"the half maps (box {hb}) are padded {x:g}x, not 2x, {why} (gridding-corrected; projection error "
               f"{PAD_ERROR[x]:.1f} % vs {PAD_ERROR[2]:.1f} % at Polish's pad 2 in Volume's box-48 test)")
        from .notes import NOTE                 # (a note when it is no less accurate than pad 2: 1.75)
        _pad_note = (NOTE + txt) if PAD_ERROR[x] <= PAD_ERROR[2] else txt
        log(f"[polish] {'note' if PAD_ERROR[x] <= PAD_ERROR[2] else 'warning'}: {txt}")
    if P["optics_fit"] is not None:
        log(f"[polish] the particles are corrected for optics ({' then '.join(P['optics_jobs'])}): frames modelled "
            f"with them, sums corrected")
    c = SimpleNamespace(project=project, job=job, rj=rj, s=s, P=P, bi=bi, bw=bw, plans=plans, box=box, box_a=box_a,
                        mic_apix=mic_apix,
                        out_apix=out_apix, max_res=max_res, sgn=sgn, particle_a=p["particle_a"], frame_shape=None,
                        box_keep=box_keep, hyper=None, dpf=1.0,
                        log=log)
    # EER movies: the same fractions as MotionCtf (preprocess.eer_args, with EER support; none before it)
    eer = pp.eer_args(mc.params)
    path_of = lambda k: project.movie(int(k))["path"]           # noqa: E731
    lk = threading.Lock()
    made, free = [], []
    n_raw: dict = {}                            # frames of each movie as read (the dose per frame: dose_total / these)

    def worker(d):
        """A worker thread's _Worker: the one its device had in the first pass, else a new one (built on that thread)."""
        with lk:
            for i, w_ in enumerate(free):
                if str(w_.dev) == str(d):
                    return free.pop(i)
            slot = len(made)
            made.append(None)
        made[slot] = _Worker(d, c, slot)
        return made[slot]

    def host_movie(m: int) -> np.ndarray:
        return pp.read_movie(path_of(m), **eer)

    def frames(reader, m, d):
        with PROF("decode_wait"):
            if isinstance(reader, _Upload):
                blk, fr, on_dev = reader.get(m)
            else:
                (blk, fr), on_dev = reader.get(m), None
                if torch.is_tensor(fr):
                    window = upload_window(m, fr)
                    if window is None:
                        fr = host_movie(m)
                    else:
                        on_dev = fr[slice(*window)]
        n_raw[int(m)] = int(fr.shape[0]) if fr.ndim == 3 else 1
        try:
            with PROF("movie_frames", d):
                return _movie_frames(project, mc, m, fr, job=job, log=log, on_device=on_dev)
        finally:
            fr = on_dev = None
            if isinstance(reader, _Upload):
                reader.release(blk)
            else:
                _release(blk)

    def upload_window(m, fr):
        """The frames _movie_frames will use of movie m (the frame window), or None: no stored motion (the motion
        corrected again from the host copy), so nothing to upload."""
        if fr.ndim != 3:
            return None
        st = _stored_motion(mc, project.movie(int(m)))
        a, b = pp.frame_window(mc.params, len(fr))
        return (a, b) if st is not None and len(st["shifts"]) == b - a else None

    def feed(ids, retain_tiff_bytes=0):
        """The movies of a pass: decoded ahead (_MovieReader) and, on one GPU, uploaded ahead (_Upload)."""
        manifest = os.environ.get("CELERIS_VERIFIED_TIFF")
        if manifest and not multi and mc.params.get("gain") != ge.ESTIMATE:
            if gpu.sm80_or_newer(dev) and (not mc.params.get("gain") or mc.params.get("gain_orientation")):
                from .nvcomp_tiff import Reader
                try:
                    r = Reader(path_of, ids, manifest, dev, host_movie, log)
                except OSError as exc:
                    log(f"[polish] cannot open TIFF verification list ({exc}), using host decoder")
                else:
                    log(f"[polish] nvCOMP enabled for verified TIFFs ({len(ids)} movies)")
                    return r, r
        options = dict(eer, retain_tiff_bytes=retain_tiff_bytes) if retain_tiff_bytes else eer
        r = _MovieReader(pool, path_of, ids, n_dec, options)
        try:
            up = plans[str(dev)].upload
            return r, (_Upload(r, ids, dev, window=upload_window, log=log, limit=up if up > 0 else None)
                       if upload_ok and up != 0 else r)
        except BaseException:
            r.close()
            raise

    def close(movie_reader, reader, writer=None, failing: BaseException | None = None):
        """A pass's writer, uploader and reader closed, whatever fails. failing: the error already on its way out - the
        writer's own error is then logged, not raised over it (it would name the wrong cause)."""
        try:
            if writer is not None:
                writer.close(raise_error=failing is None, failing=failing)
        finally:
            try:
                if reader is not movie_reader:
                    reader.close()
            finally:
                movie_reader.close()

    pool = _decode_pool(n_dec)
    try:
        # ---- pass 1: per-frame signal a_i(k) and noise sigma2_i(k), on a random subset of movies
        rng = np.random.default_rng(s.seed)
        stat_ids = np.sort(rng.choice(movies, min(len(movies), s.stats_movies), replace=False))
        t0 = time.time()
        from .engine import _host_available
        budget = min(_host_available() / 3 if s.cache_gb < 0 else s.cache_gb * 1e9, 1e15)
        n_part = {int(m): int((P["movie"] == m).sum()) for m in stat_ids}
        plan: dict = {}

        def keep_cuts(m: int, n_fr: int) -> bool:
            """Whether movie m's frame cuts stay in host RAM for the second pass: the first movies in stat_ids' order
            that fit the budget, whichever worker takes which (cuts are float16: a cached movie's sums differ in the
            last digits from a cut again)."""
            with lk:
                if n_fr not in plan:
                    left, keep = budget, set()
                    for k in stat_ids:
                        size = n_part[int(k)] * n_fr * bw * (bw // 2 + 1) * 4         # float16 complex spectra
                        if size <= left:
                            keep.add(int(k))
                            left -= size
                    plan[n_fr] = keep
                return m in plan[n_fr]

        def first(w_, m):
            mic = frames(reader, m, w_.dev)
            if (mic.real is None and mic.frames_ft is None) or mic.shape[0] < 2:
                raise ValueError(f"Polish needs movies: {project.movie(int(m))['stem']} is a single frame (a micrograph "
                                 f"aligned and summed elsewhere, e.g. CryoPPP / EMPIAR micrograph sets), so there are no "
                                 f"frames to track particles in")
            n_fr = mic.shape[0]
            shape = tuple(mic.shape[1:])
            return n_fr, shape, w_.first(mic, np.flatnonzero(P["movie"] == m), keep_cuts(m, n_fr))

        sums, cache = {}, {}

        def first_done(m, r):
            n_fr, shape, (num_m, pw_m, den_m, kept) = r
            sums[m] = (n_fr, num_m, pw_m, den_m)
            c.frame_shape = c.frame_shape or shape
            if kept is not None:
                cache[m] = kept

        # With cached cuts the second pass can skip movies. Only retain pages for a guaranteed reread.
        allowance = _tiff_page_allowance(len(stat_ids), _host_available()) if budget == 0 else 0
        movie_reader, reader = feed(stat_ids, allowance)
        try:
            multigpu.map_devices(devs, [int(m) for m in stat_ids], first, first_done, init=worker)
        except BaseException as e:
            close(movie_reader, reader, failing=e)
            raise
        close(movie_reader, reader)
        free[:] = [w_ for w_ in made if w_ is not None]
        frame_counts = sorted({v[0] for v in sums.values()})
        if len(frame_counts) > 1:
            raise ValueError(f"the movies have different numbers of frames ({', '.join(map(str, frame_counts))}): "
                             f"polishing fits one weight per frame for all of them")
        n_fr = frame_counts[0]
        # the movies' sums added in their order (the same numbers on any number of devices)
        num = sum(sums[int(m)][1] for m in stat_ids).to(gpu.wide(dev)).to(dev)      # (float64 sums; float32 on MPS)
        pw = sum(sums[int(m)][2] for m in stat_ids).to(gpu.wide(dev)).to(dev)
        den = sum(sums[int(m)][3] for m in stat_ids).to(gpu.wide(dev)).to(dev)
        fy, fx = freqs(bw, dev)
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        shell = torch.round(kr).long().clamp(max=NS - 1)
        herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
        cnt = torch.zeros(NS, device=dev).index_add_(0, shell.reshape(-1), herm.reshape(-1))
        a_raw = (num / den.clamp_min(1e-30)).float()                                     # (n, NS)
        nparts = float(np.isin(P["movie"], stat_ids).sum())
        sig2 = (pw / (nparts * cnt.to(pw.dtype).clamp_min(1))).float()                       # noise power per coefficient
        # parametric fit a_i(k) = c(k) s_i exp(-B_i k^2 / 4) on shells from 1/30 A to max_res: c(k), common to all frames,
        # is the data's amplitude relative to the FSC-weighted reference (rising toward max_res, 6x from 8 to 3 A on
        # beta-gal); fitted without it every frame's B bent to follow it (the best frames at B = -45 A^2). The relative
        # weights came out nearly the same (beta-gal, EMPIAR-10204: SNR of the weighted sum within 0.4 % at 3-8 A), but c(k) is
        # also the likelihood weights' (wl) high-frequency amplitude. Shells weighted by their information, den / sigma2.
        k_a = torch.arange(NS, device=dev, dtype=torch.float32) / box_a                  # 1/A
        fit_sh = frame_fit_shells(k_a, max_res)
        if int(fit_sh.sum()) == 0:
            raise ValueError(f"Polish: no Fourier shell of the {box_a:.0f} A box lies within the refinement's "
                             f"{max_res:.1f} A; frame weights cannot be fitted (a larger box or a finer refinement "
                             f"is needed)")
        if int(fit_sh.sum()) < 2:
            log(f"[polish] one shell within {max_res:.1f} A: frame scales only, no relative B-factors")
        s_fr, B_fr, c_k = _frame_bfactors(a_raw[:, fit_sh], (den[fit_sh] / sig2[:, fit_sh].to(den.dtype).mean(0)).float(),
                                          k_a[fit_sh])
        c_all = torch.ones(NS, device=dev)
        ks = torch.nonzero(fit_sh).squeeze(1)
        c_all[ks] = c_k
        c_all[:int(ks[0])], c_all[int(ks[-1]) + 1:] = c_k[0], c_k[-1]
        s_fr, B_fr, c_all, a_mod, w = frame_weights(s_fr, B_fr, c_all, k_a, sig2, log)    # (n, NS) model, sum weights
        B_rel = B_fr - B_fr.min()
        s_max = float(s_fr.max()) if float(s_fr.max()) > 0 else 1.0
        t_weights = time.time() - t0
        log(f"[polish] frame weights from {len(stat_ids)} micrographs ({nparts:,.0f} particles, {since(t0):.0f}s): "
            f"relative B {', '.join(f'{float(b):.0f}' for b in B_rel[::max(1, n_fr // 8)])} ... A^2, "
            f"scale {float(s_fr[0] / s_max):.2f} (first) {float(s_fr[n_fr // 2] / s_max):.2f} (middle) "
            f"{float(s_fr[-1] / s_max):.2f} (last) of the best frame")

        # ---- bayesian motion: hyperparameters cross-validated on a subset of the first pass's movies, frame weights
        # measured again along the trajectories (on the master device, before the second pass)
        binfo = None
        if bayes:
            from . import bayesmotion as bm
            n_all = max(n_raw.values()) if n_raw else n_fr
            dpf = float(mc.params.get("dose_total") or 0.0) / max(n_all, n_fr, 1)
            if not dpf > 0:
                dpf = 1.0
                log(f"[polish] {mc.name} has no total dose: the bayesian priors are per frame (1 e/A^2 per frame "
                    f"assumed)")
            hyper = bm.Hyper(s.bayes_sigma_vel, s.bayes_sigma_div, s.bayes_sigma_acc)
            binfo = dict(dose_per_frame=round(dpf, 4), start=hyper.as_dict(), fitted=False)
            if s.bayes_fit:
                t_b = time.time()
                w0 = worker(dev)

                def each_movie(ids, fn):
                    """fn(m, mic, kept) for movies ids on the master device: the first pass's kept cuts, or decoded
                    again."""
                    for m in ids:
                        if m in cache:
                            fn(m, None, cache[m])
                    rest_ = [m for m in ids if m not in cache]
                    if not rest_:
                        return
                    mr, rd = feed(rest_)
                    try:
                        for m in rest_:
                            mic = frames(rd, m, dev)
                            fn(m, mic, None)
                            mic = None
                    except BaseException as e:
                        close(mr, rd, failing=e)
                        raise
                    close(mr, rd)
                try:
                    out_b = _bayes_search(c, w0, each_movie, stat_ids, cache, n_fr, a_mod, sig2, a_raw, den, k_a,
                                          fit_sh, dpf, hyper, dev, log)
                finally:
                    free.append(w0)
                hyper = out_b["hyper"]
                binfo.update(out_b["info"], fitted=True, seconds=round(time.time() - t_b, 1))
                if out_b.get("weights") is not None:
                    s_fr, B_fr, c_all = out_b["weights"]
                    s_fr, B_fr, c_all, a_mod, w = frame_weights(s_fr, B_fr, c_all, k_a, sig2, log)
                    B_rel = B_fr - B_fr.min()
            binfo["hyper"] = hyper.as_dict()
            c.hyper, c.dpf = hyper, dpf
            log(f"[polish] bayesian motion: sigma_vel {hyper.sigma_vel:.3g} A/(e/A^2), sigma_div {hyper.sigma_div:.4g} "
                f"A, sigma_acc {hyper.sigma_acc:.3g} A/(e/A^2) ({'as given' if not binfo['fitted'] else 'fitted' if binfo.get('chosen') == 'search' else 'the start kept'}; "
                f"{dpf:.3g} e/A^2 per frame)")
            os.makedirs(os.path.join(job.data_path, "tracks"), exist_ok=True)

        # ---- pass 2: tracks and polished sums (the movies cut in the first pass first: no second decoding)
        bayes_rows: list = []
        dome_rows: list = []
        warp_rows = dict(grids={}, gains=[], rms=[], alpha=[])
        warp_examples = []
        if s.warp:
            os.makedirs(os.path.join(job.data_path, "warp"), exist_ok=True)
        model = (a_mod.cpu(), sig2.cpu(), w.cpu())
        t0 = time.time()
        todo = [int(m) for m in movies if not project.done(job, int(m))]
        rest = [m for m in todo if m not in cache]
        order = [m for m in todo if m in cache] + rest
        cnt_done = dict(n=0)
        per_dev: dict = {}

        def second(w_, m):
            kept = cache.pop(m, None)
            mic = frames(reader, m, w_.dev) if kept is None else None
            return w_.slot, w_.second(m, mic, kept)

        def second_done(m, r):
            slot, out = r
            sel = out["sel"]
            if out["warp"] is not None:
                fields, xy_px, d_f = out["warp"]
                _record_fields(job, project.movie(int(m)), fields, c.frame_shape, warp_rows, warp_examples, xy_px, d_f,
                               P, sel)
            if out.get("dome") is not None:
                mv_ = project.movie(int(m))
                dome_rows.append(dict(stem=(mv_["subdir"] or "").replace("/", "_") + mv_["stem"], halves=out["dome"]))
            if out.get("traj") is not None:
                d_tr, d_fd, half_ = out["traj"]
                _record_tracks(job, project.movie(int(m)), P["uid"][sel], d_tr, d_fd, bayes_rows, P["centre"][sel],
                               half_)
            with PROF("write"):
                project.add_particles(job, int(m), out["new_c"], out["imgs"], out_apix, dtype=s.dtype, uid=P["uid"][sel],
                                      pick_xy_a=P["pick"][sel], columns=out["cols"])
            cnt_done["n"] += 1
            per_dev[slot] = per_dev.get(slot, 0) + 1
            done = cnt_done["n"]
            if done % 10 == 0 or done == len(todo):
                log(f"[polish] {done}/{len(todo)} micrographs, {(time.time() - t0) / done:.1f} s each")

        movie_reader, reader = feed(rest)                             # decoding starts now
        writer = _Writer(second_done) if not multi else None          # (several GPUs: written by this thread anyway)
        try:
            multigpu.map_devices(devs, order, second, second_done if writer is None else writer.put,
                                 init=lambda d: worker(d).weights(*model))
        except BaseException as e:
            close(movie_reader, reader, writer, failing=e)
            raise
        close(movie_reader, reader, writer)
        t_tracks = time.time() - t0
    finally:
        pool.shutdown(cancel_futures=True)
    PROF.report(log, len(movies), multi)
    peaks = {str(d): gpu.max_memory_allocated(d) for d in devs if gpu.is_gpu(d)}
    for d, pk_ in peaks.items():
        pl = plans[d]
        log(f"[polish] GPU memory on {d}: peak {pk_ / 2**30:.2f} GiB allocated"
            + (f" (planned {pl.planned / 2**30:.2f} of {pl.free / 2**30:.2f} GiB free)" if pl.free else ""))
    made.clear()                                        # (the workers' maps off the GPUs)
    free.clear()
    project.consolidate(job)
    tt = project.table(job, "particles").read(["track_rms_a", "track_mean_a"])
    tr, mv_ = tt["track_rms_a"], tt["track_mean_a"]
    np.savez(job.out("frame_weights.npz"), B=B_fr.cpu().numpy(), scale=s_fr.cpu().numpy(),
             a_raw=a_raw.cpu().numpy(), a_model=a_mod.cpu().numpy(), sigma2=sig2.cpu().numpy(),
             weights=w.cpu().numpy(), apix=mic_apix, box=bi)
    # SNR of the weighted sum relative to the plain sum, per shell: (sum a^2 / s2) / ((sum a)^2 / sum s2)
    am, sg = a_mod.to(gpu.wide(a_mod)), sig2.to(gpu.wide(sig2)).clamp_min(1e-30)
    gain = ((am ** 2 / sg).sum(0) / ((am.sum(0) ** 2) / sg.sum(0)).clamp_min(1e-30)).float().cpu().numpy()
    per_mic = {}
    for mid, v in zip(np.asarray(tt["movie"]), np.asarray(tr)):
        per_mic.setdefault(int(mid), []).append(float(v))
    mic_rms = np.array([np.median(per_mic[k]) for k in sorted(per_mic)]) if per_mic else np.zeros(0)
    title_ = f"{job.name} · {len(P['uid']):,} particles · {len(movies)} micrographs · {n_fr} frames"
    _figure(job.out("polish.png"), B_rel.cpu().numpy(), (s_fr / s_fr.max()).cpu().numpy(), w.cpu().numpy(), box_a,
            tr, title_, a_raw=a_raw.cpu().numpy(), a_mod=a_mod.cpu().numpy(), gain=gain, moved=mv_,
            mic_rms=mic_rms, max_res=max_res)
    tracks_figure(project, job, n_fr, title_)
    k_gain = {f"{r_:g}": round(float(gain[int(round(box_a / r_))]), 3) for r_ in (20, 8, 5, 4, 3)
              if int(round(box_a / r_)) < len(gain) and r_ >= max_res}
    summ = dict(particles=int(np.isin(P["movie"], movies).sum()), micrographs=int(len(movies)), box=box_keep,
                apix=out_apix,
                **(dict(left_out_frames={project.movie(int(m))["stem"]: int(f) for m, f in odd.items()},
                        left_out_particles=n_odd) if odd else {}),
                box_a=round(box_keep * out_apix, 1), max_res_a=round(max_res, 2),
                **(dict(refocus_window_px=box) if box_keep != box else {}),
                frame_B_rel=[round(float(b), 1) for b in B_rel], frame_scale=[round(float(x), 3) for x in s_fr / s_fr.max()],
                track_rms_a_median=round(float(np.median(tr)), 3) if len(tr) else None,
                centre_moved_a_median=round(float(np.median(mv_)), 3) if len(mv_) else None,
                snr_gain_by_res_a=k_gain,
                micrograph_track_rms_a=dict(median=round(float(np.median(mic_rms)), 3),
                                            p95=round(float(np.percentile(mic_rms, 95)), 3)) if len(mic_rms) else None,
                polish_pad=min(pl.pad for pl in plans.values()), polish_batch=min(pl.batch for pl in plans.values()),
                **(dict(working_box=bw) if bw != bi else {}), cut_box=bi,
                **(dict(memory_plan={d: dict(pad=pl.pad, batch=pl.batch, planned_gib=round(pl.planned / 2**30, 2),
                                             free_gib=round(pl.free / 2**30, 2),
                                             peak_gib=round(peaks.get(d, 0) / 2**30, 2) if d in peaks else None)
                                     for d, pl in plans.items() if pl.free}) if any(pl.free for pl in plans.values())
                   else {}),
                seconds=round(time.perf_counter() - t_start, 1), dtype=s.dtype,
                seconds_weights=round(t_weights, 1), seconds_tracks=round(t_tracks, 1), movie_readers=n_dec,
                **(dict(gpus=len(devs), movies_per_gpu=[per_dev.get(k, 0) for k in range(len(devs))]) if multi else {}))
    from .pipeline import fast_mode_warning
    fast = fast_mode_warning(mc.params.get("mode"), what=f"the frames of {mc.name} (this Polish rebuilt them the same way)")
    if fast:
        summ["warnings"] = list(summ.get("warnings") or []) + [fast]
        log(f"[polish] warning: {fast}")
    for w_txt in (_coarse_note, _pad_note, _nyq_warn):   # (a coarse refinement, a smaller padding, a pixel size
                                                        # cutting the resolution)
        if w_txt:
            summ["warnings"] = list(summ.get("warnings") or []) + [w_txt]
    summ["motion"] = s.motion
    if bayes:
        summ["bayes"] = _bayes_summary(binfo, bayes_rows, n_fr, c.dpf)
        _bayes_figure(job.out("bayes.png"), summ["bayes"], title_)
    if s.defocus_frames != "off":
        from . import framedefocus as fd
        halves = [r["halves"] for r in dome_rows]
        summ["defocus_frames"] = dict(mode=s.defocus_frames, **fd.summary(halves))
        with open(os.path.join(job.data_path, "defocus_frames.json"), "w", encoding="utf-8") as f:
            json.dump(dome_rows, f)
        fd.figure(job.out("defocus_frames.png"), halves, title_)
        df_ = summ["defocus_frames"]
        cc = df_.get("centre_change_a") or {}
        log(f"[polish] per-frame defocus: a surface on {df_['with_surface']} of {df_['half_micrographs']} half sets of "
            f"micrographs ({df_['models']}), change at the centre over the movie median {cc.get('median')} A "
            f"(|.| {cc.get('abs_median')} A, 5-95 % {cc.get('p05')} .. {cc.get('p95')} A), left-out gain "
            f"{df_['heldout_gain_total']} nats" + (f", particle terms on {df_['particle_terms']}"
                                                  if s.defocus_frames == "particle" else ""))
    if s.warp:
        summ["warp"] = _warp_summary(job, warp_rows)
        from . import framewarp as fw
        fw.field_figure(job.out("warp.png"), warp_examples, dict(grids=sorted(warp_rows["grids"].items()),
                                                                 gains=warp_rows["gains"], rms=warp_rows["rms"]), title_)
    project.set_status(job, "finished", summ)
    return summ


BAYES_GAP = 2           # shells left out between the search's fit band and its score band (windowed images leak)


def _search_movies(s, P, cache, stat_ids, budget):
    """The hyperparameter search's movies: the first pass's movies (random order), kept ones first, whole movies until
    bayes_particles particles or the GPU budget for their surfaces (budget = (bytes, bytes per particle))."""
    order = [int(m) for m in stat_ids if int(m) in cache] + [int(m) for m in stat_ids if int(m) not in cache]
    out, n = [], 0
    for m in order:
        k = int(np.count_nonzero(P["movie"] == m))
        if not k:
            continue
        if out and (n + k > s.bayes_particles or (n + k) * budget[1] > budget[0]):
            break
        out.append(m)
        n += k
    return out, n


def _bayes_search(c, w0, each_movie, stat_ids, cache, n_fr, a_mod, sig2, a_raw, den, k_a, fit_sh, dpf, hyper, dev,
                  log) -> dict:
    """The bayesian motion's hyperparameters on a subset of the first pass's movies (bayesmotion.search: trajectories
    fitted on the low shells against each particle's own half map, scored on the high shells against the other half
    map), the same split's score of Polish's quadratic tracks, a left-out-frame check (fitted on the even frames, scored
    on the odd ones, full band, own half map) and, with bayes_refit_weights, the frame weights measured again with the
    frames moved along the trajectories, on the score band's shells (which the trajectories did not see). w0: the
    master device's _Worker; each_movie(ids, fn): fn(m, mic, kept) per movie. Returns dict(hyper, info, weights)."""
    from . import bayesmotion as bm
    from . import framewarp as fw
    from .engine import gpu_free
    s, P, bi, box_a, max_res = c.s, c.P, c.bw, c.box_a, c.max_res
    shell, herm, band = w0.shell, w0.herm, w0.band
    NS = len(k_a)
    a_mod, sig2, a_raw, den, k_a, fit_sh = (x.to(dev) for x in (a_mod, sig2, a_raw, den, k_a, fit_sh))
    wl_k = a_mod / sig2.clamp_min(1e-30)
    a_full, wl_full = a_mod[:, shell], wl_k[:, shell] * herm[None]
    # the split: the fit band holds bayes_fit_fraction of the trajectories' information about a shift (sum over frames
    # of a^2 / s2 times the references' power times k^2: a shift's Fisher information), the score band starts
    # BAYES_GAP shells above it. (Without the k^2 the beta-gal cut fell at 21 A: trajectories that noisy lost against
    # no motion at every setting.)
    hi = min(NS - 1, int(box_a / max_res))
    kk = torch.arange(NS, device=dev, dtype=torch.float32) ** 2
    info = (den.float() * kk * (a_mod * wl_k).sum(0))[1:hi + 1]
    cum = torch.cumsum(info, 0) / info.sum().clamp_min(1e-30)
    k_cut = 1 + int(torch.searchsorted(cum, torch.tensor([float(s.bayes_fit_fraction)], device=dev))[0])
    k_cut = int(np.clip(k_cut, max(2, int(box_a / 20)), max(2, hi - BAYES_GAP - 3)))
    k_ev = k_cut + BAYES_GAP
    res_fit, res_ev = box_a / k_cut, box_a / k_ev
    band_fit, band_ev = band & (shell <= k_cut), band & (shell >= k_ev)

    def side(res):
        return 2 * int(math.ceil(s.warp_range_a / max(0.2, res / 8))) + 1
    per_particle = n_fr * 4 * 4 * (side(res_fit) ** 2 + side(max(10.0, 2 * res_fit)) ** 2 + side(max_res) ** 2 * 2
                                   + side(max(10.0, 2 * max_res)) ** 2)
    budget = 0.5 * (gpu_free(dev) if gpu.is_gpu(dev) else 8e9)
    smov, n_p = _search_movies(s, P, cache, stat_ids, (budget, per_particle))
    lo_fit, lo_full = max(10.0, 2 * res_fit), max(10.0, 2 * max_res)

    def halves(sel):
        half = np.asarray(P["half"][sel])
        return [np.flatnonzero(half == h) for h in np.unique(half)]

    items = dict(fit=[], ev=[], full=[])
    per_movie = {}

    def terms(m, mic, kept):
        """The three sets of surfaces of movie m: fit band (own half map), score band (the other half map), full band
        (own half map: the left-out-frame check)."""
        sel = np.flatnonzero(P["movie"] == m)
        xy_px, half = P["centre"][sel] / c.mic_apix, np.asarray(P["half"][sel])
        with PROF("bayes_surfaces", dev):
            tf = fw.build_terms(w0.batches(mic, sel, kept), bi, box_a, band_fit, wl_full, a_full, xy_px, c.frame_shape,
                                half, res_fit, s.warp_range_a, lo_res_a=lo_fit, dev=dev)
            te = fw.build_terms(w0.batches(mic, sel, kept, other=True), bi, box_a, band_ev, wl_full, a_full, xy_px,
                                c.frame_shape, half, max_res, s.warp_range_a, dev=dev)
            tu = fw.build_terms(w0.batches(mic, sel, kept), bi, box_a, band, wl_full, a_full, xy_px, c.frame_shape,
                                half, max_res, s.warp_range_a, lo_res_a=lo_full, dev=dev)
        per_movie[m] = (sel, tf, tu)
        for k in halves(sel):
            xy_a = P["centre"][sel][k]
            items["fit"].append((tf, k, xy_a))
            items["ev"].append((te, k, xy_a))
            items["full"].append((tu, k, xy_a))
    each_movie(smov, terms)
    Gf, Ge, Gu = (bm.Groups(items[k], dev) for k in ("fit", "ev", "full"))
    items = None
    log(f"[polish] bayesian search on {len(smov)} movies ({n_p:,} particles): trajectories fitted to {res_fit:.2f} A "
        f"(own half map), scored {res_ev:.2f} - {max_res:.2f} A against the other half map")
    sig = [s.sigma_c0_a, s.sigma_c1_a, s.sigma_c2_a]
    Bq = fw.basis(n_fr, "cpu").numpy()

    def tracks(which, frames=None):
        """Polish's quadratic tracks of the search's particles (fitted on the fit band or the full one), group order."""
        out = []
        for m in smov:
            sel, tf, tu = per_movie[m]
            cq = fw.fit_tracks(tf if which == "fit" else tu, np.zeros((len(sel), n_fr, 2)), sig, frames=frames)
            d = np.einsum("nk,bkx->bnx", Bq, cq.numpy())
            out += [d[k] for k in halves(sel)]
        return np.concatenate(out)
    with PROF("bayes_search", dev):
        best, rows = bm.search(Gf, Ge, dpf, s.sigma_c0_a, start=hyper, log=log)
        cv = dict(start=rows[0]["score"], best=max(r["score"] for r in rows),
                  tracks=round(float(bm.gain(Ge, tracks("fit"), centre=True).sum()), 2))
        even, odd = np.arange(0, n_fr, 2), np.arange(1, n_fr, 2)
        lo_f = dict(tracks=round(float(bm.gain(Gu, tracks("full", torch.as_tensor(even, device=dev)),
                                               frames=odd).sum()), 2))
        for name, h in (("bayes", best), ("bayes_start", hyper)):
            lo_f[name] = round(float(bm.gain(Gu, bm.solve(Gu, h, dpf, s.sigma_c0_a, frames=even), frames=odd).sum()), 2)
    log(f"[polish] bayesian search: {len(rows)} settings; cross-validated gain {cv['best']:.0f} nats (start "
        f"{cv['start']:.0f}, Polish's tracks {cv['tracks']:.0f}); left-out frames {lo_f['bayes']:.0f} nats (start "
        f"{lo_f['bayes_start']:.0f}, tracks {lo_f['tracks']:.0f})")
    # the search's choice is kept only when the second, independent check agrees: its trajectories predict left-out
    # frames at least as well as the start's. (Beta-gal tutorial, 24 movies: the band split chose sigma_vel 0.06,
    # sigma_acc 23 - far stiffer than RELION's 0.5 / 2 - which lost on the left-out frames, -3442 vs -2706 nats, and
    # on the model: map-model mean FSC 4 - 2.95 A 0.7191 vs 0.7229 after Refine3D.)
    chosen = "search"
    if lo_f["bayes"] < lo_f["bayes_start"]:
        chosen, best = "start", hyper
        log("[polish] bayesian search: its choice predicts left-out frames worse than the start's; the start's "
            "hyperparameters are used")
    info = dict(search=rows, movies=len(smov), particles=int(n_p), fit_res_a=round(res_fit, 2), chosen=chosen,
                score_res_a=[round(res_ev, 2), round(max_res, 2)], cv_gain=cv, heldout_frames=lo_f,
                decoded_again=int(sum(1 for m in smov if m not in cache)) * (2 if s.bayes_refit_weights else 1))
    weights = None
    if s.bayes_refit_weights:
        d_cv = Gf.split(bm.solve(Gf, best, dpf, s.sigma_c0_a))
        Gf = Ge = Gu = None
        d_of, gi = {}, 0
        for m in smov:
            sel = per_movie[m][0]
            d_m = np.zeros((len(sel), n_fr, 2), np.float32)
            for k in halves(sel):
                d_m[k] = d_cv[gi]
                gi += 1
            d_of[m] = d_m
        per_movie.clear()
        ky_1, kx_1 = w0.fy / box_a, w0.fx / box_a
        acc = gpu.wide(dev)
        num2 = torch.zeros((n_fr, NS), device=dev, dtype=acc)
        den2 = torch.zeros(NS, device=dev, dtype=acc)
        sh = shell.reshape(-1)

        def along(m, mic, kept):
            """Movie m's per-frame signal sums with its frames moved back along the search's trajectories."""
            sel = np.flatnonzero(P["movie"] == m)
            d_m = torch.as_tensor(d_of[m], device=dev)
            at = 0
            for j, X, ref in w0.batches(mic, sel, kept):
                d = d_m[at:at + len(j)]
                at += len(j)
                Xs = X * torch.exp((2j * math.pi) * (d[..., 0, None] * kx_1))[..., None, :]
                Xs *= torch.exp((2j * math.pi) * (d[..., 1, None] * ky_1))[..., None]
                num2.index_add_(1, sh, ((Xs * ref.conj()[:, None]).real * herm).sum(0).reshape(n_fr, -1).to(acc))
                den2.index_add_(0, sh, ((ref.abs() ** 2) * herm).sum(0).reshape(-1).to(acc))
        with PROF("bayes_weights", dev):
            each_movie(smov, along)
        a_al = (num2 / den2.clamp_min(1e-30)).float()
        ev_sh = fit_sh & (torch.arange(NS, device=dev) >= k_ev)
        if int(ev_sh.sum()) >= 3:
            s2, B2, c_ev = _frame_bfactors(a_al[:, ev_sh], (den2[ev_sh] / sig2[:, ev_sh].to(acc).mean(0)).float(),
                                           k_a[ev_sh])
            e = s2[:, None] * torch.exp(-B2[:, None] * k_a[None] ** 2 / 4)
            c_new = (a_raw.float() * e).sum(0) / (e * e).sum(0).clamp_min(1e-30)    # shells below: the first pass's
            c_new[ev_sh] = c_ev
            ks = torch.nonzero(fit_sh).squeeze(1)
            c_new[:int(ks[0])], c_new[int(ks[-1]) + 1:] = c_new[int(ks[0])], c_new[int(ks[-1])]
            weights = (s2, B2, c_new.clamp_min(0))
            info["frame_B_rel_aligned"] = [round(float(b), 1) for b in B2 - B2.min()]
            info["frame_scale_aligned"] = [round(float(x), 3) for x in s2 / s2.max()]
            log(f"[polish] frame weights again along the trajectories (shells {res_ev:.2f} - {max_res:.2f} A): "
                f"relative B {', '.join(f'{float(b):.0f}' for b in (B2 - B2.min())[::max(1, n_fr // 8)])} ... A^2")
    return dict(hyper=best, info=info, weights=weights)


def _record_tracks(job: Job, mv: dict, uid, d, field, rows: list, xy_a, half):
    """A micrograph's bayesian trajectories: data/NNN/tracks/<stem>.npz (uid, d (N, n, 2) A beyond MotionCtf's motion -
    and the warp field's, `field`, when on); the first micrographs' kept for the figure and the summary."""
    save = dict(uid=np.asarray(uid, np.int64), d=np.asarray(d, np.float32), half=np.asarray(half, np.uint8),
                xy_a=np.asarray(xy_a, np.float32))
    if field is not None:
        save["field"] = np.asarray(field, np.float32)
    np.savez(_tracks_file(job, mv), **save)
    if len(rows) < 40:
        rows.append(dict(xy=np.asarray(xy_a, np.float64), d=np.asarray(d, np.float32), half=np.asarray(half)))


def _tracks_file(job: Job, mv: dict) -> str:
    return os.path.join(job.data_path, "tracks", (mv["subdir"] or "").replace("/", "_") + mv["stem"] + ".npz")


def _bayes_summary(binfo: dict, rows: list, n_fr: int, dpf: float) -> dict:
    """Numbers of a bayesian Polish: per-frame displacement about each particle's mean position (median over particles,
    by accumulated dose), the velocity correlation between particles of a half set by distance."""
    from . import bayesmotion as bm
    if not rows:
        return binfo
    d = np.concatenate([r_["d"] for r_ in rows])
    r = np.sqrt(((d - d.mean(1, keepdims=True)) ** 2).sum(-1))                   # (N, n)
    med = np.median(r, 0)
    dose = (np.arange(n_fr) + 0.5) * dpf
    step = max(1, n_fr // 12)
    binfo["displacement_by_dose"] = dict(dose=[round(float(x), 2) for x in dose[::step]],
                                         median_a=[round(float(x), 3) for x in med[::step]])
    xy = np.concatenate([q["xy"] for q in rows])
    grp = np.concatenate([np.full(len(q["d"]), 2 * i) + q["half"] for i, q in enumerate(rows)])
    cen, corr, cnt = bm.velocity_correlation(xy, d, grp)
    binfo["velocity_correlation"] = dict(distance_a=[round(float(x)) for x in cen], r=[round(float(x), 3) for x in corr],
                                         pairs=[int(x) for x in cnt])
    return binfo


def _bayes_figure(path, binfo: dict, title_: str):
    from .plotstyle import themed
    themed(_draw_bayes)(path, binfo, title_)


def _draw_bayes(path, binfo, title_):
    """Top: the hyperparameter search, the score of every setting tried against each hyperparameter (the kept one
    ringed). Bottom: displacement about the mean position by dose; the fitted velocities' correlation by distance with the
    GP's kernel; the cross-validated and left-out-frame scores of the models compared (the search's choice is kept only
    when it also predicts left-out frames at least as well as the start)."""
    from .plotstyle import T, grid_y, note, plt, title, top
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.4))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.86), bottom=0.08, wspace=0.3, hspace=0.42)
    h = binfo.get("hyper", {})
    srch = binfo.get("search") or []
    units = dict(sigma_vel="Å per e/Å²", sigma_div="Å", sigma_acc="Å per e/Å²")
    for a, name in zip(ax[0], ("sigma_vel", "sigma_div", "sigma_acc")):
        if srch:
            x = np.array([r_[name] for r_ in srch], np.float64)
            y = np.array([r_["score"] for r_ in srch], np.float64)
            a.plot(x, y, "o", ms=4, color=T.series[0], mew=0)
            kept = [r_["score"] for r_ in srch if all(abs(r_[q] - h.get(q, np.nan)) <= 1e-3 * abs(r_[q]) + 1e-9
                                                      for q in ("sigma_vel", "sigma_div", "sigma_acc"))]
            a.plot([h.get(name)], [kept[0] if kept else y.max()], "o", ms=11, mfc="none", mec=T.series[1], mew=1.6)
            a.set_xscale("log")
        a.set(title=f"{name} = {h.get(name, float('nan')):.3g}", xlabel=units[name], ylabel="cross-validated gain (nats)")
        grid_y(a)
    a = ax[1, 0]
    dd = binfo.get("displacement_by_dose")
    if dd:
        a.plot(dd["dose"], dd["median_a"], "o-", ms=3, color=T.series[0])
    a.set(title="Displacement about the mean position", xlabel="accumulated dose (e/Å²)", ylabel="median (Å)")
    grid_y(a)
    a = ax[1, 1]
    vc = binfo.get("velocity_correlation")
    if vc:
        x = np.asarray(vc["distance_a"], np.float64)
        ok = np.asarray(vc["pairs"]) > 0
        a.plot(x[ok], np.asarray(vc["r"])[ok], "o-", ms=3, color=T.series[0], label="fitted velocities")
        if h.get("sigma_div"):
            xx = np.linspace(0, max(float(x.max()), 1.0), 100)
            a.plot(xx, np.exp(-xx / h["sigma_div"]), "--", color=T.ink3, lw=1, label="GP kernel")
        a.legend(loc="upper right")
    a.set(title="Velocity correlation between particles", xlabel="distance (Å)", ylabel="correlation")
    grid_y(a)
    a = ax[1, 2]
    names, vals, cols = [], [], []
    for k, lab in (("tracks", "tracks"), ("start", "GP, start"), ("best", "GP, fitted")):
        v = (binfo.get("cv_gain") or {}).get(k)
        if v is not None:
            names.append(f"CV: {lab}")
            vals.append(v)
            cols.append(T.series[0])
    for k, lab in (("tracks", "tracks"), ("bayes_start", "GP, start"), ("bayes", "GP, fitted")):
        v = (binfo.get("heldout_frames") or {}).get(k)
        if v is not None:
            names.append(f"odd frames: {lab}")
            vals.append(v)
            cols.append(T.series[2])
    if vals:
        a.barh(np.arange(len(vals)), vals, color=cols)
        a.set_yticks(np.arange(len(vals)), names)
        note(a, "gain over no motion", "lower right")
    a.set(title="Held-out scores (search movies)", xlabel="nats")
    title(fig, "Bayesian polishing", title_)
    fig.savefig(path)
    plt.close(fig)


def _joint_rounds(s, tt, fields, sel, P, batches, mic, kept, ref_derivative, bi, box_a, band, wl_full, a_full, max_res, sigmas,
                  range_a, dev, log):
    """The joint fit of one micrograph (prototype), per half set from the fields selected on it: pose (P["A"]), defocus
    (P["ctf"], P["ctf_detector"]), field (fields[h]["V"]) and tracks together, relinearised each round. Returns the tracks
    c (N, 3, 2) (all rounds' displacement in the last terms' frame: the frames are never cut again)."""
    from . import framewarp as fw
    c_all = torch.zeros((len(sel), 3, 2))
    for rnd in range(s.joint_rounds):
        if rnd:
            tt = fw.build_terms(batches(mic, sel, kept), bi, box_a, band, wl_full, a_full, tt.xy, tt.shape, tt.half, max_res,
                                range_a, lo_res_a=max(10.0, 2 * max_res), dev=dev)
        c_start = fw.fit_tracks(tt, fw.displacements(tt, fields), sigmas)
        jt = fw.build_joint(tt, batches(mic, sel, kept), bi, box_a, band, wl_full, a_full, max_res, ref_derivative, dev)
        for h, f in fields.items():
            k = np.arange(tt.N) if h == -1 else np.flatnonzero(tt.half == h)
            if not len(k):
                continue
            V, c, q = fw.fit_joint(jt, f.get("V"), f["n"], f["T"], k, sigmas, s.joint_sigma_rot_deg,
                                   s.joint_sigma_df_a / 100.0, s.warp_sigma_a, c0=c_start[k])
            if V is not None:
                f["V"] = V
            c_all[k] = c
            rv = torch.deg2rad(q[:, :3])
            P["A"][sel[k]] = gpu.back(fw.rotvec_matrix(gpu.exact(rv)), P["A"]) @ P["A"][sel[k]]
            dz = (q[:, 3] * 100.0).to(P["ctf"].dtype)
            P["ctf"][sel[k], 0] += dz
            P["ctf"][sel[k], 1] += dz
            if "ctf_detector" in P:
                P["ctf_detector"][sel[k], 0] += dz
                P["ctf_detector"][sel[k], 1] += dz
        del jt
    return c_all


def _record_fields(job: Job, mv: dict, fields: dict, shape: tuple, rows: dict, examples: list, xy, d_f, P, sel):
    """A micrograph's fields: data/NNN/warp/<stem>.npz (control values per half set: n, T, V, the left-out gains),
    the summary's counts, the figure's first micrograph."""
    save = dict(shape=np.asarray(shape))
    half = np.asarray(P["half"][sel])
    for h, f in fields.items():
        tag = "all" if h == -1 else f"h{h}"
        save[f"{tag}_n"], save[f"{tag}_T"] = f["n"], f["T"]
        save[f"{tag}_alpha"] = f["alpha"]
        save[f"{tag}_gains"] = json.dumps({f"{a}x{a}x{b}": v for (a, b), v in f["gains"].items()})
        if f["V"] is not None:
            save[f"{tag}_V"] = f["V"].astype(np.float32)
        key = f"{f['n']}x{f['n']}x{f['T']}" if f["n"] else "none"
        rows["grids"][key] = rows["grids"].get(key, 0) + 1
        rows["gains"].append(float(f.get("heldout_gain", 0.0)))
        rows["alpha"].append(float(f["alpha"]))
        k = np.arange(len(half)) if h == -1 else np.flatnonzero(half == h)
        rows["rms"].append(float(np.sqrt((d_f[k] ** 2).sum(-1).mean())) if len(k) else 0.0)
        if len(examples) < 2 and f["V"] is not None and f["n"] > 1 and len(k):
            d = d_f[k][:, -1] - d_f[k][:, 0]
            d = d - d.mean(0)
            mag = float(np.clip(0.06 * max(shape) / max(float(np.abs(d).max()), 1e-3), 1, 2000))
            examples.append(dict(xy=np.asarray(xy)[k], d=d, shape=shape, mag=mag, series=len(examples),
                                 label=f"{mv['stem'][-24:]} {tag} {f['n']}x{f['n']}x{f['T']}: end - start, x{mag:.0f}"))
    np.savez(os.path.join(job.data_path, "warp", (mv["subdir"] or "").replace("/", "_") + mv["stem"] + ".npz"), **save)


def _warp_summary(job: Job, rows: dict) -> dict:
    """The warp's numbers in the job's summary. (After a restart: only the micrographs of the last run.)"""
    g = np.asarray(rows["gains"], np.float64)
    r = np.asarray(rows["rms"], np.float64)
    return dict(grids=dict(sorted(rows["grids"].items())),
                heldout_gain_median=round(float(np.median(g)), 2) if len(g) else None,
                heldout_gain_total=round(float(g.sum()), 1) if len(g) else None,
                field_rms_a_median=round(float(np.median(r)), 3) if len(r) else None,
                alpha_median=round(float(np.median(rows["alpha"])), 3) if len(rows["alpha"]) else None,
                per_half=bool(job.params.get("warp_per_half", True)))


def _figure(path, B_rel, scale, w, box_a, track_rms, title_, **extra):
    from .plotstyle import themed_report
    themed_report(_draw, path, B_rel, scale, w, box_a, track_rms, title_, **extra)


def _draw(path, B_rel, scale, w, box_a, track_rms, title_, a_raw=None, a_mod=None, gain=None, moved=None,
          mic_rms=None, max_res=None):
    """Top: per-frame B-factor and scale, the frame weights over frame x resolution, and the SNR gain of the weighted
    sum over the plain sum per resolution. Bottom: the measured per-frame signal at a few resolutions with the fitted
    model, the particle tracks (rms about their mean position), how far particle centres moved, and the median track
    per micrograph (a micrograph far above the others: drift the patch model missed, or a bad movie)."""
    from .plotstyle import T, grid_y, note, plt, title, top
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.6))
    fig.subplots_adjust(left=0.05, right=0.98, top=top(fig, 0.8), bottom=0.08, wspace=0.34, hspace=0.5)
    n = len(B_rel)
    fr = np.arange(1, n + 1)
    a = ax[0, 0]
    a.plot(fr, B_rel, "o-", ms=3, color=T.series[0])
    a.set(title="Relative B-factor per frame", xlabel="frame", ylabel="Å²")
    a = ax[0, 1]
    a.plot(fr, scale, "o-", ms=3, color=T.series[0])
    a.set(title="Scale per frame", xlabel="frame", ylabel="relative")
    a = ax[0, 2]
    nk = w.shape[1]
    k_hi = min(nk - 1, int(box_a / max_res) if max_res else nk - 1)
    W = w[:, 1:k_hi + 1] / np.maximum(w[:, 1:k_hi + 1].max(0, keepdims=True), 1e-30)
    im = a.imshow(W.T, origin="lower", aspect="auto", cmap=T.density, extent=(0.5, n + 0.5, 1, k_hi),
                  vmin=0, vmax=1)
    ticks = [r for r in (30, 15, 8, 5, 4, 3, 2.5) if 1 <= box_a / r <= k_hi]
    a.set_yticks([box_a / r for r in ticks], [f"{r:g}" for r in ticks])
    a.set(title="Frame weights (each resolution scaled to 1)", xlabel="frame", ylabel="resolution (Å)")
    fig.colorbar(im, ax=a, fraction=0.05, pad=0.02)
    a = ax[0, 3]
    if gain is not None:
        k = np.arange(1, k_hi + 1)
        a.plot(k, gain[1:k_hi + 1], color=T.series[0])
        a.axhline(1, color=T.ink3, lw=1, ls="--")
        a.set_xticks([box_a / r for r in ticks], [f"{r:g}" for r in ticks])
        i5 = int(round(box_a / 5))
        if i5 <= k_hi:
            note(a, f"x{gain[i5]:.2f} at 5 Å", "upper left")
    a.set(title="SNR gain of the weighting", xlabel="resolution (Å)", ylabel="weighted / plain sum")
    a = ax[1, 0]
    if a_raw is not None:
        for q, res in enumerate((20, 8, 5, 3)):
            i = int(round(box_a / res))
            if i <= k_hi:
                a.plot(fr, a_raw[:, i], "o", ms=3, color=T.series[q], label=f"{res} Å")
                a.plot(fr, a_mod[:, i], "-", lw=1.2, color=T.series[q])
        a.legend(loc="upper right")
    a.set(title="Signal per frame: measured (dots), model", xlabel="frame", ylabel="correlation with the map")
    a = ax[1, 1]
    a.hist(track_rms, bins=60, color=T.series[0])
    if len(track_rms):
        note(a, f"median {np.median(track_rms):.2f} Å", "upper right")
    a.set(title="Particle tracks", xlabel="rms about the mean position (Å)", ylabel="particles")
    a = ax[1, 2]
    if moved is not None and len(moved):
        a.hist(moved, bins=60, color=T.series[0])
        note(a, f"median {np.median(moved):.2f} Å", "upper right")
    a.set(title="Centre moved by the track", xlabel="Å", ylabel="particles")
    a = ax[1, 3]
    if mic_rms is not None and len(mic_rms):
        x = np.arange(len(mic_rms))
        a.plot(x, mic_rms, "o", ms=3 if len(x) < 500 else 1.5, color=T.series[0], mew=0)
        med = float(np.median(mic_rms))
        a.axhline(med, color=T.ink2, lw=1, ls="--")
        note(a, f"median {med:.2f} Å, 95 % {np.percentile(mic_rms, 95):.2f} Å", "upper right")
    a.set(title="Median track per micrograph", xlabel="micrograph", ylabel="rms (Å)")
    for a in ax.ravel():
        if a is not ax[0, 2]:
            grid_y(a)
    title(fig, "Polishing", title_)
    fig.savefig(path)
    plt.close(fig)


def tracks_figure(project: Project, job, n_frames: int, title_: str = "", n_mic: int = 2):
    """tracks.png of a Polish job from what it stores: the first n_mic micrographs (MotionCtf sums, low-passed), the
    particles' polished positions and their track coefficients (track_cKX, K = 0..2, X = x / y on _basis)."""
    from .pipeline import _load_mic
    from .plots_preprocess import display_blur
    job = project.job(job)
    mc = project.job(job.params["micrographs"])
    t = project.table(job, "particles").read()
    if "track_c0x" not in t or not len(t["movie"]):
        return None
    refined = job.params.get("centres") == CENTRES          # (older jobs: the refined centre + the track's mean)
    basis = _basis(n_frames, "cpu").numpy()                                         # (n, 3)
    examples = []
    for m in list(dict.fromkeys(np.asarray(t["movie"]).tolist()))[:n_mic]:
        sel = np.flatnonzero(t["movie"] == m)
        C = np.stack([np.stack([t[f"track_c{k}{ax}"][sel] for ax in "xy"], -1) for k in range(3)], 1)   # (p, 3, 2)
        tr = np.einsum("nk,pkx->pnx", basis, C)                                    # (p, n, 2) A
        f = _tracks_file(job, project.movie(int(m)))
        if os.path.isfile(f) and "uid" in t:            # a bayesian Polish: the per-frame trajectories themselves
            z = np.load(f)
            o = np.argsort(z["uid"])
            pos = np.searchsorted(z["uid"][o], np.asarray(t["uid"])[sel]).clip(0, len(o) - 1)
            if np.array_equal(z["uid"][o[pos]], np.asarray(t["uid"])[sel]) and z["d"].shape[1] == n_frames:
                tr = z["d"][o[pos]]
        try:
            img, apix, _ = _load_mic(project, mc, int(m))
        except FileNotFoundError:                    # freed to save space (micfree.py): Polish reads the movies,
            continue                                 # only this figure the micrograph
        f_ = max(1, int(round(4.0 / apix)))                                         # ~4 A/px for the figure
        im = torch.nn.functional.avg_pool2d(img.float()[None, None], f_)[0, 0].cpu().numpy()
        xy = np.stack([t["x_a"][sel], t["y_a"][sel]], 1) if "x_a" in t else None
        if xy is None:
            continue
        examples.append(dict(stem=project.movie(int(m))["stem"], image=display_blur(im, apix * f_, 20.0),
                             apix=apix * f_, centre=xy if refined else xy - tr.mean(1), tracks=tr))
    if not examples:
        return None
    from .plotstyle import themed_report
    themed_report(_draw_tracks, job.out("tracks.png"), examples, title_ or job.name)
    return job.out("tracks.png")


def _draw_tracks(path, examples, title_, mag: float = 0.0):
    """Particle tracks on the first micrographs (low-passed): every particle's path over the frames, magnified mag
    times (0: so that the median path is ~35 pixels of the figure), the start marked."""
    from matplotlib.collections import LineCollection
    from .plotstyle import GRAY, T, image_axes, plt, title, top
    if not mag:
        L = np.concatenate([np.abs(np.diff(e["tracks"], axis=1)).sum((1, 2)) for e in examples])     # path length (A)
        mag = float(np.clip(np.round(35 * examples[0]["apix"] / max(float(np.median(L)), 1e-3), -1), 10, 1000))
    k = len(examples)
    fig, ax = plt.subplots(1, k, figsize=(8.2 * k, 8.4), squeeze=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=top(fig, 0.85), bottom=0.04, wspace=0.05)
    for a, e in zip(ax[0], examples):
        img, ap = e["image"], e["apix"]
        lo, hi = np.percentile(img, [0.5, 99.5])
        a.imshow(img, cmap=GRAY, vmin=lo, vmax=hi)
        c = e["centre"] / ap                                              # (n, 2) px
        tr = e["tracks"]                                                  # (n, frames, 2) A
        pts = c[:, None] + (tr - tr[:, :1]) * mag / ap
        a.add_collection(LineCollection(pts, colors=T.series[1], linewidths=1.4, alpha=0.95))
        a.plot(pts[:, 0, 0], pts[:, 0, 1], "o", ms=2.4, color=T.series[2], mew=0)
        a.set_xlim(0, img.shape[1])
        a.set_ylim(img.shape[0], 0)
        image_axes(a)
        rms = np.sqrt(((tr - tr.mean(1, keepdims=True)) ** 2).sum(-1).mean(1))
        a.set_title(f"{e['stem']} · {len(c)} particles · median track {np.median(rms):.2f} Å", fontsize=10)
    title(fig, f"Particle tracks (x{mag:g}, start dotted)", title_)
    fig.savefig(path)
    plt.close(fig)
