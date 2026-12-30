# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D and Select jobs: settings, the run, live 2D rounds, class selection. Moved from jobs.py;
celeris.jobs re-exports every name.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import lastiter, pathmap
from .engine import ALIGN_MODES, release_cache
from .maputil import read_mrc
from .jobspec import params_of, settings_of
from .project import Job, Project, class_table, has_classes, logged
from .jobs_sources import (
    _session, _write_results, class2d_diameter, fallback_mask_warning, particle_source, unique_source
)


# ------------------------------------------------------------------------------------------------ Class2D
@dataclass
class Class2DSettings:
    n_classes: int = 50             # number of classes (K)
    min_per_class: int = 250        # a small set gets fewer classes: K = min(n_classes, particles // this, at least 2);
                                    # 0: always n_classes. Apoferritin, CryoCloud's tutorial set (EMPIAR-10146, 2,658
                                    # picks, crowded): K 50 and K 20 sorted the particles by their neighbours (ring
                                    # classes), ab initio O came out wrong (7.35 / 6.92 A after refinement); K 10 gave a
                                    # right map, 3.08 A. Sets above n_classes x 250 (12,500 at K 50) are unchanged
    max_res_a: float = 0.0          # finest resolution used (0: Nyquist of the particles, but not finer than 6 A; a value
                                    # given may be finer: engine limits it to 1.1 x Nyquist only)
    diameter_a: float = 0.0         # mask (0: 1.25 x the extraction's particle size; particles imported without a size:
                                    # 75 % of the box, and the job warns - set it, or particle_a on the import)
    seeds: int = 1                  # > 1: independent repeats, per-particle P(good) after selection
    n_iter: int = 0                 # iterations (0: 25); set more (40) when classes still change at the end or views and
                                    # in-plane angles should be sorted more consistently
    keep_duplicates: bool = False       # expert override: keep particles picked twice (centres closer than half the
                                        # picking diameter on one micrograph; counted and logged) - pairs in different
                                        # half sets inflate the FSC, and the half-set record says so
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting
    stream: bool = False            # classify while the Extract job still runs: rounds on the particles so far (from
                                    # 5,000 or 100 per class; again at +50 % or after 10 min), each starting from the
                                    # last round's classes; the final round on all particles when extraction ends
    one_way: bool = False           # write the classes turned one way: each rotated in plane to match the largest
                                    # class, whose long axis is put horizontal (filaments along x, one direction);
                                    # the particles' psi changes by the same angle, so exports and 3D jobs agree
    invert: str = "auto"            # contrast: auto - a project's stack as written (Extract stores white protein:
                                    # dark particles are inverted as they are cut out; nothing guessed); particles from
                                    # outside a project: decided from their unaligned average; no - as stored; yes -
                                    # invert them (a stack extracted with the wrong dark setting; engine Params.polarity)
    particle_scale: bool = False    # fit each particle's contrast (amplitude) for every class and pose: stain
                                    # thickness or ice varies it (engine Params.particle_scale). Off by default: on a negative-stain
                                    # test set scored against its curated selection, one E-step's recall rose but full
                                    # runs separated worse

    # ---- filament segments (helical 2D; docs/guide-helical.md "2D classification")
    helical: str = "auto"           # in-plane angles near each segment's traced direction (either polarity), the class
                                    # images with the filament along x: auto (on for filament segments - particles with
                                    # psi priors), on, off
    helical_psi_sigma_deg: float = 5.0  # ... Gaussian prior on the in-plane angle about the traced direction (deg;
                                    # within 3 sigma)
    helical_tube_a: float = 0.0     # ... the class images masked to a band this wide (A) along the filament and centred
                                    # only across it (0: no band; -1: 1.3 x the filament width of the Pick behind the
                                    # segments)
    membrane_psi_sigma_deg: float = 0.0 # membrane picks (Pick membrane; particles with membrane_normal_deg): Gaussian
                                    # prior (deg; within 3 sigma) on the in-plane angle that turns each particle's
                                    # membrane normal straight up, so every class comes out upright, outside up (and
                                    # inside / outside are never averaged together); 0: free. 10 for side views along a
                                    # traced membrane
    filament_groups: int = 0        # ... > 1: filaments sorted into this many groups by the share of their segments in
                                    # each class (polymorphs, Pothula et al. 2019): column filament_group, a Select per
                                    # group from the page. 0: not sorted

    # ---- tomography particles (a TomoExtract / TomoRefine3D / TomoReconstructParticle job, or a Select of them;
    # tomo_class2d.py, docs/guide-sta.md "2D classification of subtomograms")
    tilt_images: int = 1            # tilt images per particle: 1 = its tilt nearest 0 deg (the least dose), with its
                                    # own CTF; n = the sum of its n tilts nearest 0 deg (within 10 deg of the nearest).
                                    # Not used on single-particle images
    preserve_rare: bool = False     # validate small classes before replacing them; retain coarse class
                                    # contributions during refinement. Slower; for minority views / particle types.
    align_cap: bool = True          # final full passes align no finer than the online batches did (engine
                                    # Params.align_cap). Off: sharper averages on binned data, ~40 % slower, classes
                                    # no better

    # ---- alignment search (engine Params of the same names; docs/guide-spa.md "Alignment search"). Each default is
    # the engine's own value, and a value left at its default is not passed (class2d_search): a job made without these
    # settings runs exactly as before them
    align: str = "both"             # what is aligned (engine Params.align): both - in-plane angle and shift; rotation - shifts
                                    # off (every particle stays at its pick, no shift grid: cheaper); shift - the in-plane
                                    # angle fixed at 0 (one angle instead of every one: cheaper); shift_membrane - the
                                    # angle fixed so each particle's membrane normal points up (particles with membrane_normal_deg;
                                    # refused without it), to the nearest angle of the search
    max_shift_a: float = 16.0       # how far a particle may move per iteration (A): shifts are searched around its
                                    # offset of the last iteration, +-max_shift_a at most (engine Params.max_shift_a)
    max_trans_half: int = 4         # ... in at most this many steps each way (4: a 9 x 9 grid; the time grows with
                                    # (2 x this + 1)^2)
    trans_div: float = 4.0          # ... of the alignment resolution / this each (the shift step)
    max_offset_a: float = -1.0      # total distance a particle may move from its pick (A; -1: a quarter of the mask
                                    # diameter)
    trans_far_a: float = 0.0        # also search a sparse ring of shifts (every 2nd step) out to this distance (A)
                                    # around each particle's offset, so every class can reach its own best shift for
                                    # the particle, not only the class that set the offset (engine Params.trans_far_a;
                                    # 0: off; -1: 0.12 x the mask diameter). For look-alike classes whose centres
                                    # sit apart on the same particle
    precenter_a: float = 0.0        # centre particles first: on its first visit each particle is centred within this
                                    # distance (A) on the rotational average of all classes, before the local search
                                    # (0: off; -1: 0.15 x the mask diameter). For picks well off their particles' centres
    psi_step_min: float = 2.0       # finest in-plane angle step (deg). Every in-plane angle is searched each iteration,
                                    # in steps of psi_factor x the alignment resolution / mask diameter (in radians),
                                    # kept between psi_step_min and psi_step_max
    psi_step_max: float = 15.0      # coarsest in-plane angle step (deg)
    psi_factor: float = 1.0         # in-plane step relative to the resolution / diameter rule (below 1: finer)
    march_margin: float = 0.0       # align past each class's resolution estimate by this many Fourier shells (engine
                                    # Params.march_margin; 0: stop at the estimate). Few particles per class keep the
                                    # estimate - and so the alignment - coarse. A cryoSPARC-classified test set (4,090
                                    # particles, K 50, seeds 0 / 1): a rare view's best class held 10.1 / 10.2 % of it
                                    # with 0 (alignment 22.7 A), 15.1 / 11.2 % with 10 (11.7 A), 13.8 % with 20, at
                                    # 2.3-4.8 x the GPU time (10 shells). Too many can fit noise on low-SNR data
    hard_pose: str = "auto"         # on: each particle counts at its best pose per class only; off: weighted over
                                    # every pose; auto: on from 20,000 particles (engine Params.hard_pose None)
    # ---- starting classes (class2d_seeds.py; docs/guide-spa.md "Starting classes"). Empty: every class starts from
    # random particles, exactly as before
    init_refs: str = ""             # start the first classes from these images instead of averages of random
                                    # particles: another job's class averages ("119": all, "119:10", "119:10,9") or an
                                    # .mrc / .mrcs file ("refs.mrcs:2,5", images counted from 1), several separated by
                                    # spaces; resampled to the particles' pixel size and box, low-passed, power-matched
                                    # and masked as the random starts. The other classes start as usual
    init_hold_iter: int = 0         # ... hold them for the first this many iterations: each stays its image, scaled
                                    # per shell to what its particles support, never replaced; 0: they evolve from the
                                    # first iteration. A cryoSPARC-classified test set (4,090 particles, a rare view
                                    # and a look-alike, K 10 / 50): neither 0 nor 5 separated them better than no
                                    # starting classes (class2d_seeds.py); held noise images emptied within 5 iterations
    poses_from: int = 0             # the job whose 3D poses these particles keep (filled when the job is made: the
                                    # refinement or 3D classification chosen as the particles; 0: none, or the
                                    # particles job names them itself). A selection of these classes is reconstructed
                                    # or refined at those poses (jobinputs.poses_lineage); kept by a rerun or a copy
                                    # while the particles stay that job's


def fewer_classes_warning(s, n: int, k: int) -> str:
    """The summary warning of a Class2D that made k classes instead of the n_classes asked (class2d_k: a small set)."""
    m = int(getattr(s, "min_per_class", 0) or 0)
    return (f"{k} classes instead of the {int(s.n_classes)} asked: {n:,} particles with {m:,} per class (Particles "
            f"per class (small sets)) allow {k}. Lower that setting for more classes")


def class2d_k(s, n: int) -> int:
    """The number of classes a Class2D job uses for n particles (n_classes, fewer for a small set: min_per_class)."""
    k = int(s.n_classes)
    m = int(getattr(s, "min_per_class", 0) or 0)
    return max(2, min(k, n // m)) if m > 0 and n // m < k else k


POLARITY = {"auto": 0, "no": 1, "yes": -1}

# Class2D's alignment-search settings: engine Params of the same names, defaults equal to the engine's
SEARCH_KEYS = ("max_shift_a", "max_trans_half", "trans_div", "max_offset_a", "precenter_a", "psi_step_min",
               "psi_step_max", "psi_factor", "march_margin", "hard_pose", "trans_far_a", "align")
HARD_POSE = {"auto": None, "on": True, "off": False}     # Class2D hard_pose -> engine Params.hard_pose


def class2d_search(s) -> dict:
    """The engine Params of a Class2D's alignment-search settings (SEARCH_KEYS) that differ from their defaults; a
    setting at its default is left out, so the engine keeps its own value - and wherever a front end applies a speed
    preset (engine.SPEED_PRESETS: psi_factor, trans_div), the preset's. A value given explicitly replaces the preset's.
    Values no search can run with are refused, naming the setting."""
    d = {f.name: f.default for f in dataclasses.fields(Class2DSettings) if f.name in SEARCH_KEYS}
    v = {k: getattr(s, k, d[k]) for k in SEARCH_KEYS if k not in ("hard_pose", "align")}
    v = {k: (int(x) if isinstance(d[k], int) else float(x)) for k, x in v.items()}
    for k in ("max_shift_a", "trans_div", "psi_step_min", "psi_factor"):
        if not v[k] > 0:
            raise ValueError(f"{k}: {v[k]:g} - it must be above 0")
    if v["max_trans_half"] < 0:
        raise ValueError(f"max_trans_half: {v['max_trans_half']} - it cannot be negative (0: no shift search)")
    if v["psi_step_max"] < v["psi_step_min"]:
        raise ValueError(f"psi_step_max {v['psi_step_max']:g} is below psi_step_min {v['psi_step_min']:g}")
    for k in ("max_offset_a", "precenter_a"):
        if v[k] < 0 and v[k] != -1:
            raise ValueError(f"{k}: {v[k]:g} - -1 (automatic), 0 or a distance in A")
    if v["trans_far_a"] < 0 and v["trans_far_a"] != -1:
        raise ValueError(f"trans_far_a: {v['trans_far_a']:g} - -1 (0.12 x the mask diameter), 0 (off) or a "
                         "distance in A")
    if v["march_margin"] < 0:
        raise ValueError(f"march_margin: {v['march_margin']:g} - it cannot be negative (0: align to the classes' "
                         "resolution estimate)")
    out = {k: x for k, x in v.items() if x != d[k]}
    al = str(getattr(s, "align", "both") or "both").strip().lower()
    if al not in ALIGN_MODES:
        raise ValueError(f"align {al!r}: {', '.join(ALIGN_MODES)}")
    if al != "both":
        out["align"] = al
    hp = str(getattr(s, "hard_pose", "auto") or "auto").strip().lower()
    if hp not in HARD_POSE:
        raise ValueError(f"hard_pose {hp!r}: auto, on or off")
    if hp != "auto":
        out["hard_pose"] = HARD_POSE[hp]
    return out


def class2d_params(s, src=None) -> dict:
    """The engine Params of a Class2D job's contrast and scale settings and its alignment search (class2d_search: only
    the search settings changed from their defaults), for its sessions and for jobs reloading them; with the particles
    (src), also the filament segments' in-plane priors and tube mask (class2d_helical)."""
    inv = str(getattr(s, "invert", "auto") or "auto").lower()
    if inv not in POLARITY:
        raise ValueError(f"invert {inv!r}: auto, no or yes")
    out = dict(polarity=POLARITY[inv], particle_scale=bool(getattr(s, "particle_scale", False)),
               preserve_rare=bool(getattr(s, "preserve_rare", False)),
               align_cap=bool(getattr(s, "align_cap", True)), **class2d_search(s))
    if src is not None and class2d_helical(s, src):
        if out.get("align") in ("shift", "shift_membrane"):
            raise ValueError(f"align {out['align']}: these particles are filament segments, whose in-plane angles must "
                             "stay free - use align both or rotation")
        out.update(psi_prior_sigma_deg=float(s.helical_psi_sigma_deg), tube_mask_a=float(s.helical_tube_a))
    elif src is not None and float(getattr(s, "membrane_psi_sigma_deg", 0) or 0) > 0:
        if "celMembraneNormalDeg" not in src.parts:
            raise ValueError("membrane_psi_sigma_deg: these particles have no membrane normals (pick them with Pick "
                             "membrane, then Extract)")
        out.update(membrane_psi_sigma_deg=float(s.membrane_psi_sigma_deg))
    if src is not None and out.get("align") == "shift_membrane" and "celMembraneNormalDeg" not in src.parts:
        raise ValueError("align shift_membrane: these particles have no membrane normals (pick them with Pick "
                         "membrane, then Extract), or use align shift")
    return out


CLASS2D_ITERATIONS = 25    # Class2D n_iter 0 = the engine's Params.n_iter. 40 iterations bought psi / view
# consistency on the class2d-separation sets (held out, seeds 0-1: j4 best-class F1 .419 -> .449,
# psi .616 -> .672; v3 psi .859 -> .867, faithful .789 -> .816; v1 psi .814 -> .828, faithful .697 -> .725; preset
# "More iterations (40)"), but its slower march pins the alignment to a class estimate that drops early: with
# march_margin 0 the alignment limit is the estimate, and classes aligned no finer cannot show more. EMPIAR-10031
# (the 8-entry panel's helical entry, its own 9,285 segments, RTX 4500 Ada, seeds 0-2): 40 iterations held 21.6-23.3 A from iteration 4 to 40, 0 / 0 / 0 of 37 classes
# at <= 20 A, 25 iterations 32 / 30 / 26 (estimate 16.8 A); the classes
# rebuilt from the images under one split by micrograph: mean FRC 15-25 A 0.081 vs 0.336, FRC 0.143 <= 20 A for 4 vs
# 30 classes. EMPIAR-10345 (panel smoke, 35,460 particles): alignment at the estimate from iteration 3 to 40 (24.2 ->
# 18.4 A), 43 of 50 classes at <= 20 A against the record's 25, and its initial model 18.45 A against 10.47 A. The
# filament half split is not the cause (either iteration count with the other's split keeps its own result).


def class2d_iterations(ses, s) -> None:
    """A Class2D's iterations: n_iter, or CLASS2D_ITERATIONS when it is 0 (job, stream and Live rounds alike); the last
    n_full_iter of them (auto: 6 up to 50,000 particles, 3 up to 500,000) are full passes."""
    n = int(getattr(s, "n_iter", 0) or 0)
    ses.clf._auto_iter = False
    ses.clf.p.n_iter = n if n > 0 else CLASS2D_ITERATIONS


def class2d_helical(s, src) -> bool:
    """Is this Class2D helical (in-plane priors from the segments' traced directions)? Settings helical auto / on / off."""
    h = str(getattr(s, "helical", "auto") or "auto").lower()
    if h not in ("auto", "on", "off"):
        raise ValueError(f"helical {h!r}: auto, on or off")
    has = "rlnAnglePsiPrior" in src.parts
    if h == "on" and not has:
        raise ValueError("helical on: these particles have no traced directions (psi priors); they are not filament "
                         "segments of a filament Pick job or imported helical segments")
    if h != "off" and has and not getattr(s, "helical_psi_sigma_deg", 0) > 0:
        raise ValueError("helical_psi_sigma_deg must be > 0 (or helical off)")
    return h != "off" and has


def filament_class_table(src, idx, labels, K: int, groups: int = 0, seed: int = 0) -> dict:
    """Filaments seen through their segments' 2D classes: per filament the share of its segments in each class (the
    class distribution of Pothula, Smyrnova & Schroeder 2019), how many classes a filament's segments use, and with
    groups > 1 the filaments sorted into that many groups by k-means on the distributions (k-means++ starts, 10
    restarts, the lowest within-group sum kept). Returns dict(filament (per segment, 0-based), dist (F, K), group (F,)
    or None, summary)."""
    parts = src.parts.iloc[np.asarray(idx)]
    key = np.stack([parts["celMovie"].to_numpy(np.int64), parts["rlnHelicalTubeID"].to_numpy(np.int64)], 1)
    _, fil = np.unique(key, axis=0, return_inverse=True)
    fil = fil.reshape(-1)
    F = int(fil.max()) + 1
    lab = np.asarray(labels, np.int64)
    ok = lab >= 0
    dist = np.zeros((F, K))
    np.add.at(dist, (fil[ok], lab[ok]), 1.0)
    nseg = dist.sum(1)
    dist = dist / np.maximum(nseg, 1)[:, None]
    major = dist.max(1)
    summ = dict(filaments=F, segments_per_filament=round(float(np.median(nseg)), 1),
                major_class_share=round(float(np.median(major[nseg >= 3])) if (nseg >= 3).any() else float("nan"), 3),
                classes_per_filament=round(float(np.median((dist > 0).sum(1))), 1))
    group = None
    if groups and groups > 1 and F >= groups:
        rng = np.random.default_rng(seed)
        w = nseg / nseg.sum()
        best = None
        for _ in range(10):
            c = [dist[rng.choice(F, p=w)]]
            for _ in range(groups - 1):
                d2 = np.min([((dist - c_) ** 2).sum(1) for c_ in c], 0) * w
                c.append(dist[rng.choice(F, p=d2 / d2.sum()) if d2.sum() > 0 else rng.integers(F)])
            c = np.asarray(c)
            for _ in range(100):
                g = np.argmin(((dist[:, None] - c[None]) ** 2).sum(-1), 1)
                c2 = np.asarray([np.average(dist[g == k], 0, weights=nseg[g == k]) if (g == k).any() else c[k]
                                 for k in range(groups)])
                if np.allclose(c2, c):
                    break
                c = c2
            cost = float((((dist - c[g]) ** 2).sum(1) * nseg).sum())
            if best is None or cost < best[0]:
                best = (cost, g, c)
        _, g, c = best
        order = np.argsort(-np.bincount(g, weights=nseg, minlength=groups))       # group 1 = the most segments
        group = np.argsort(order)[g]
        c = c[order]
        summ["groups"] = [dict(group=k + 1, filaments=int((group == k).sum()), segments=int(nseg[group == k].sum()),
                               classes=[int(i) + 1 for i in np.argsort(-c[k])[:5] if c[k][i] >= 0.05])
                          for k in range(groups)]
    return dict(filament=fil, dist=dist, group=group, summary=summ)


def class2d_init_refs(s, project: Project | None = None) -> list[dict]:
    """The starting classes a Class2D's init_refs names (class2d_seeds.load), [] without; refuses what cannot run."""
    spec = str(getattr(s, "init_refs", "") or "").strip()
    if int(getattr(s, "init_hold_iter", 0) or 0) < 0:
        raise ValueError("init_hold_iter cannot be negative")
    if not spec:
        return []
    if getattr(s, "stream", False):
        raise ValueError("init_refs: not with stream (each round starts from the last round's classes)")
    from .class2d_seeds import load
    refs = load(spec, project)
    if len(refs) > int(s.n_classes):
        raise ValueError(f"init_refs: {len(refs)} starting classes for {s.n_classes} classes")
    return refs


def class2d_combinations(s) -> None:
    """Class2D settings that a chosen other setting switches off in the run (each was ignored there, unsaid): refused.
    helical auto decides from the particles, so only an explicit on / off is judged here."""
    hel = str(getattr(s, "helical", "auto") or "auto").lower()
    from .jobspec import refuse
    if int(getattr(s, "filament_groups", 0) or 0) > 1 and hel == "off":
        refuse("filament_groups: the filaments are grouped only in a helical classification - set helical on or "
               "auto, or filament_groups 1")
    if float(getattr(s, "membrane_psi_sigma_deg", 0) or 0) > 0 and hel == "on":
        refuse("membrane_psi_sigma_deg: a helical classification uses the segments' own in-plane prior - set "
               "membrane_psi_sigma_deg 0, or helical auto or off")
    al = str(getattr(s, "align", "both") or "both").strip().lower()
    if al in ("shift", "shift_membrane"):
        if float(getattr(s, "membrane_psi_sigma_deg", 0) or 0) > 0:
            refuse(f"membrane_psi_sigma_deg: align {al} already fixes the in-plane angle - set membrane_psi_sigma_deg 0")
        if hel == "on":
            refuse(f"align {al}: a helical classification needs its in-plane angles free - set align both or "
                   "rotation, or helical off")
    if int(getattr(s, "init_hold_iter", 0) or 0) > 0 and not str(getattr(s, "init_refs", "") or "").strip():
        refuse("init_hold_iter holds the starting classes: give init_refs")


TUBE_FACTOR = 1.3           # helical_tube_a -1: this x the filament width of the picks behind the segments


def filament_width_of(project: Project, ref) -> float:
    """The filament width (A) of the Pick behind a particle job (Extract / Select / Class2D ...), 0 when there is none:
    the walk up the particle inputs (picks, particles, source, class2d) to the first job with filament_width_a."""
    try:
        j = project.job(ref)
    except (KeyError, ValueError, TypeError):
        return 0.0
    for _ in range(8):
        w = float((j.params or {}).get("filament_width_a") or 0)
        if w > 0:
            return w
        nxt = next(((j.params or {}).get(k) for k in ("picks", "particles", "source", "class2d")
                    if (j.params or {}).get(k) not in (None, "", 0)), None)
        if nxt is None:
            return 0.0
        try:
            j = project.job(nxt if not isinstance(nxt, str) else nxt.split(":")[0])
        except (KeyError, ValueError, TypeError):
            return 0.0
    return 0.0


def tube_from_picks(project: Project, particles, s):
    """The settings with helical_tube_a -1 turned into TUBE_FACTOR x the filament width of the Pick behind the
    particles (refused when they have none); any other value: s as it is."""
    if float(s.helical_tube_a or 0) < 0:             # -1: from the filament width the segments were picked with
        w = filament_width_of(project, particles)
        if w <= 0:
            raise ValueError("helical_tube_a -1 takes the filament width of the Pick behind these particles, but they "
                             "have none: give helical_tube_a in A (0: no band)")
        s = dataclasses.replace(s, helical_tube_a=round(TUBE_FACTOR * w, 1))
    return s


def class2d_job(project: Project, particles, s: Class2DSettings, label: str = "") -> Job:
    s = tube_from_picks(project, particles, s)
    class2d_search(s)                                # (an impossible search refused when the job is made)
    class2d_init_refs(s, project)                    # (starting classes that cannot be read refused too)
    class2d_combinations(s)
    p = project.job(particles)
    ins = [p]
    if s.poses_from:                                 # the job whose 3D poses the particles keep: an input, so the
        try:                                         # flow shows it and it is not deleted from under this job
            ins.append(project.job(int(s.poses_from)))
        except (KeyError, ValueError):
            s = dataclasses.replace(s, poses_from=0)
    return project.new_job("Class2D", dict(params_of(s), particles=p.id), ins, label or f"K{s.n_classes}_on{p.id:03d}")


@logged
def run_class2d(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, Class2DSettings)
    if float(s.helical_tube_a or 0) < 0:             # -1 given after the job was made (Change settings on a queued job
        s = tube_from_picks(project, job.params.get("particles"), s)     # writes it as it is): the width as at make -
        project.update_params(job, helical_tube_a=s.helical_tube_a)     # the engine reads a negative band as no band
        log(f"[2d] band {s.helical_tube_a:g} A wide: {TUBE_FACTOR:g} x the filament width of the picks (helical_tube_a -1)")
    t0 = time.time()
    live = os.path.join(job.path, "live.json")
    done = threading.Event()
    cur: dict = {}                                   # the session classifying now, and the streaming round

    def snapshot():                                  # the classes as they form, for the dashboard (gallery.live_classes)
        from .gallery import live_classes
        last = None
        while not done.wait(2.0):
            ses = cur.get("ses")
            c = ses.clf if ses is not None else None
            keep_last(c)
            if c is None or not c.history or getattr(c, "pop_live", None) is None or (id(c), len(c.history)) == last:
                continue
            try:
                d = live_classes(c, job, t0)
                if s.stream:
                    d.update(round=cur.get("round"), particles=cur.get("n"), streaming=not cur.get("final"))
                with open(live + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(d, fh)
                pathmap.replace(live + ".tmp", live)
                last = (id(c), len(c.history))
            except Exception:                        # noqa: BLE001 - a missed snapshot is retried next time
                pass
    kept = dict(t=0.0, key=None, said=False)
    klock = threading.Lock()                         # (the snapshot thread's write and the last one at an error)

    def keep_last(c, force: bool = False):
        """The last completed iteration on disk (lastiter.py): data/NNN/last_iteration, at most every EVERY_S (force:
        now). Everything written comes from the classifier itself (its iteration_state and the uids _track gave it),
        never from cur, which the next round may have changed meanwhile."""
        with klock:
            _keep_last(c, force)

    def _keep_last(c, force):
        st = getattr(c, "iteration_state", None) if c is not None else None
        if st is None or st is kept["key"] or (not force and time.time() - kept["t"] < lastiter.EVERY_S):
            return                                   # (kept["key"]: the state itself, held - an id could be reused)
        try:
            t1 = time.perf_counter()
            if lastiter.write_2d(project, job, c, state=st) is None:
                return
            kept.update(t=time.time(), key=st)
            if not kept["said"]:
                kept["said"] = True
                log(f"[2d] iteration {st['it']} kept in {project.rel(lastiter.record_dir(job))} "
                    f"({time.perf_counter() - t1:.2f} s): a run that stops keeps its last classes there")
        except Exception as e:                       # noqa: BLE001 - a record never stops the classification
            if not kept["said"]:
                kept["said"] = True
                log(f"[2d] the last iteration could not be kept on disk ({e!r}); the classification goes on")
    # the snapshot thread is stopped and joined before live.json goes, and at exit (bgthreads): a snapshot is torch
    # work - one cut by the interpreter's exit aborted the process - and one ending after the removal wrote live.json
    # back for a finished (or failed) job
    from . import bgthreads
    snap = bgthreads.start(snapshot, name="class2d-live", stop=done.set)

    cur["keep"] = lambda c: keep_last(c, force=True)     # (a round's end: _stream_class2d, _live_class2d)

    def end_snapshots(failed: bool = False):
        bgthreads.stop_join(snap, done.set, timeout=60)
        ses = cur.get("ses")                         # its very last iteration kept: before the results are written (a
        keep_last(ses.clf if ses is not None else None, force=True)   # kill while they are), and at an error
        if os.path.exists(live):
            os.remove(live)
    # an error anywhere before the job is finished - also while its results are written - keeps its last iteration;
    # finished (Project.set_status), its record is removed
    if s.stream and job.params.get("live"):         # continuous (Live session): round after round until it is ended
        try:
            summ = _live_class2d(project, job, s, cur, t0, log)
            end_snapshots()
            project.set_status(project.job(job.id), "finished", summ)
        except BaseException:
            end_snapshots(failed=True)
            raise
        release_cache()
        return summ
    fewer = None
    try:
        if s.stream:
            ses, src, max_res = _stream_class2d(project, job, s, cur, log)
        else:
            src = particle_source(project, job.params["particles"], tilt_images=s.tilt_images)
            class2d_unique(project, job, job.params["particles"], src, log)
            if getattr(src, "tilt_images", None):
                log(f"[2d] tomography particles of {src.extract_job.name}: {src.N:,}, each "
                    + ("its tilt image nearest 0 deg" if src.tilt_images == 1 else
                       f"the sum of its {src.tilt_images} tilt images nearest 0 deg (mean {np.mean(src.n_images):.2f})")
                    + f" (|tilt| median {np.median(src.tilt_deg):.1f} deg), "
                    + ("CTF^2 as premultiplied" if src.premultiplied else "its CTF"))
            max_res = s.max_res_a or max(6.0, 2 * src.apix)
            ses, info = _session(project, job, src, class2d_diameter(src, s.diameter_a), max_res, s.gpus, log,
                                 **class2d_params(s, src))
            _track(cur, ses, src, job)
            class2d_iterations(ses, s)
            k = class2d_k(s, src.N)
            if k != s.n_classes:
                log(f"[2d] {src.N:,} particles: {k} classes instead of {s.n_classes} (min_per_class {s.min_per_class})")
                fewer = fewer_classes_warning(s, src.N, k)
            init = class2d_seed_files(project, job, s, src, ses.clf.p.diameter_a, k, log)
            ses.classify("2d", K=k, seeds=s.seeds, **init)
        end_snapshots()
        summ = _class2d_results(project, job, s, ses, src, max_res, t0, log)
        if fewer:                                   # (the log's notice, on the page too)
            summ.update(classes_asked=int(s.n_classes))
            summ["warnings"] = list(summ.get("warnings") or []) + [fewer]
        if s.stream:
            summ["rounds"] = cur.get("rounds", [])
        project.set_status(job, "finished", summ)
    except BaseException:
        end_snapshots(failed=True)
        raise
    ses.clf = None
    release_cache()
    return summ


def _track(cur: dict, ses, src, job=None, rnd=None) -> None:
    """The session classifying now, for the job's snapshot thread (live.json, the last-iteration record: its engine
    keeps each completed iteration's per-particle state; the uids of its rows - src's - and the round go on the
    classifier itself, so a record never pairs one round's rows with the next round's particles)."""
    clf = ses.clf
    parts = getattr(src, "parts", None)              # (a source without a particle table: no record can name uids)
    clf.row_uids = parts["celUid"].to_numpy(np.int64) if parts is not None and "celUid" in parts else None
    clf.row_copies = parts["celCopy"].to_numpy(np.int16) if parts is not None and "celCopy" in parts else None
    clf.live_round = int(rnd) if rnd else None
    clf.keep_iteration_state = True
    if job is not None:
        lastiter.open_run(job)
    cur["ses"] = ses


def class2d_seed_files(project: Project, job: Job, s, src, diameter_a: float, k: int, log=print) -> dict:
    """A Class2D's starting classes (init_refs) written on the particles' sampling to init_refs.mrcs, as the engine
    Params that start (and hold) them; {} without init_refs. The summary records them (init_refs)."""
    refs = class2d_init_refs(s, project)
    if not refs:
        return {}
    if len(refs) > k:
        raise ValueError(f"init_refs: {len(refs)} starting classes for {k} classes ({src.N:,} particles: "
                         f"min_per_class {s.min_per_class})")
    from . import class2d_seeds as seeds
    hold = int(s.init_hold_iter or 0)
    imgs = seeds.prepare(refs, src.box, src.apix, diameter_a, log)
    path = job.out("init_refs.mrcs")
    project.write_mrc(path, imgs, src.apix)
    log(seeds.describe(refs, k, src.box, src.apix, hold))
    with open(job.out("init_refs.json"), "w", encoding="utf-8") as fh:
        json.dump(seeds.summary(refs, hold), fh, indent=1)
    return dict(init_classes=path, init_match=True, init_hold_iter=hold)


def _class2d_results(project: Project, job: Job, s: Class2DSettings, ses, src, max_res, t0, log=print,
                     spectra: bool = True) -> dict:
    """A Class2D run's results written (particle table, classes, gallery) and its summary (returned, not written);
    spectra: also the filament classes' layer-line spectra (a live run: its last round only)."""
    r = ses.results["2d"]
    if s.one_way:
        turn_classes(r)
        ses._gallery(r)
        log(f"[2d] classes turned one way (largest class's long axis horizontal; psi changed to match)")
    helical = class2d_helical(s, src)
    if helical and not job.params.get("helical_2d_used"):
        project.update_params(job, helical_2d_used=True)      # auto resolved: the References tab reads it
    fcols, fsumm = {}, None
    if "rlnHelicalTubeID" in src.parts and (helical or s.filament_groups > 1):
        ft = filament_class_table(src, r.idx, r.labels, len(r.pops), s.filament_groups if helical else 0)
        fsumm = ft["summary"]
        if ft["group"] is not None:
            fcols["filament_group"] = (ft["group"][ft["filament"]] + 1).astype(np.int16)
            np.save(job.out("filament_classes.npy"), ft["dist"].astype(np.float32))
        log(f"[2d] {fsumm['filaments']:,} filaments: median {fsumm['segments_per_filament']:g} segments, their "
            f"largest class holds {fsumm['major_class_share'] * 100:.0f} % of them, "
            f"{fsumm['classes_per_filament']:g} classes per filament"
            + ("; groups by class distribution: " + ", ".join(f"{g_['group']}: {g_['filaments']} filaments "
                                                              f"(classes {g_['classes']})" for g_ in fsumm["groups"])
               if "groups" in fsumm else ""))
    _write_results(project, job, src, r.idx, dict(cls=r.labels.astype(np.int16), psi=r.psi.astype(np.float32),
                                                  shift_x_a=r.offsets[:, 0].astype(np.float32),
                                                  shift_y_a=r.offsets[:, 1].astype(np.float32),
                                                  maxprob=r.maxprob.astype(np.float32),
                                                  # the engine's half sets (by filament for segments): exports write
                                                  # them as the split (not "half": 3D jobs would take them as a
                                                  # refinement's gold-standard halves)
                                                  half_2d=ses.clf._half(r.idx).astype(np.int8), **fcols))
    _class2d_outputs(project, job, ses, r)
    hel = _helical_spectra(project, job, ses.clf, r, src, log) if spectra else {}
    if helical:
        hel = dict(hel, helical_2d=dict(psi_sigma_deg=float(s.helical_psi_sigma_deg), tube_a=float(s.helical_tube_a),
                                        **({"filaments": fsumm} if fsumm else {})))
    null = class_noise_null(ses.clf, r, log)          # (1-2 s: three passes over at most 20,000 particles)
    summ = dict(particles=int(len(r.idx)), classes=int(len(r.pops)), mask_a=round(ses.clf.p.diameter_a, 1),
                inverted=bool(getattr(ses.clf, "flip", False)),       # the contrast as classified (3D jobs inherit it)
                max_res_a=round(float(getattr(ses.clf.p, "max_res_a", max_res) or max_res), 2),   # as used: the
                seconds=round(time.time() - t0, 1),                       # engine keeps clear of Nyquist
                table=[dict(cls=k + 1, particles=int(r.pops[k]), conf=round(float(r.conf[k]), 3),
                            res_a=round(float(r.res_a[k]), 1) if np.isfinite(r.res_a[k]) else None,
                            **({} if null is None or null["per_class"][k] is None else
                               dict(signal_nats=null["per_class"][k])))
                       for k in np.argsort(-r.pops)])
    if null is not None:
        summ["noise_null"] = {k: v for k, v in null.items() if k != "per_class"}
        if null["all_near"]:
            summ.setdefault("warnings", []).append(NOISE_NULL_WARNING)
    fb = fallback_mask_warning(project, job.params["particles"], class2d_diameter(src, s.diameter_a))
    if fb:                                           # (an import without a particle size: its fallback mask)
        summ.setdefault("warnings", []).append(fb)
        log(f"[2d] warning: {fb}")
    survival = r.info.get("rare_diagnostics", []) if getattr(s, "preserve_rare", False) else []
    if survival:
        with open(job.out("rare_class_survival.json"), "w", encoding="utf-8") as fh:
            json.dump(survival, fh, indent=2, allow_nan=False)
        summ["rare_class_survival"] = dict(
            protected_classes=sorted({e["cls"] for e in survival if e["action"] == "protected"}),
            events=len(survival), file="rare_class_survival.json")
    summ.update(hel)
    if getattr(src, "tilt_images", None):            # tomography particles (tomo_class2d)
        from .tomo_class2d import summary_notes
        from .tomo_io import extraction_angle_warning
        summ.update(summary_notes(src))
        w_ = extraction_angle_warning(project, src.extract_job)    # (cut with strip-frame astigmatism angles)
        if w_:
            summ.setdefault("warnings", []).append(w_)
            log(f"[2d] warning: {w_}")
    note_blanked(ses.clf, summ)                      # blanked on load: say so (they sit in some class as empty images)
    summ.update(getattr(src, "dup_info", None) or {})  # class2d_unique's count
    seeds_rec = job.out("init_refs.json")
    if str(getattr(s, "init_refs", "") or "").strip() and os.path.exists(seeds_rec):
        with open(seeds_rec, encoding="utf-8") as fh:
            summ["init_refs"] = json.load(fh)        # which classes started from which images
    try:                                             # the gallery's "predicted quality" order (classquality.py):
        from . import classquality                   # seconds on the CPU, kept as class_quality.json
        t1 = time.time()
        classquality.keep(job, classquality.from_folder(job.path, summary=summ))
        log(f"[2d] class quality scores ({time.time() - t1:.1f} s)")
    except Exception as e:                           # noqa: BLE001 - a score never fails the classification
        log(f"[2d] class quality scores not computed ({e!r}); the gallery computes them when asked")
    try:                                             # the gallery's class facts (classevidence.py), kept as a file
        from . import classevidence
        classevidence.keep(job, classevidence.compute(project, job, summ))
    except Exception as e:                           # noqa: BLE001 - facts never fail the classification
        log(f"[2d] class facts not computed ({e!r})")
    return summ


def class2d_unique(project: Project, job, pj, src, log=print) -> dict:
    """A Class2D's particles without duplicates (unique_source: picked centres closer than half the picking diameter on
    one micrograph, the better pick score kept), before the engine's half sets; the count goes to the summary
    (src.dup_info). Tomography particles are left as they are here: the 3D jobs judge their duplicates in 3D
    (TomoSet.load), and a 2D image of a subtomogram has no micrograph position."""
    if getattr(src, "tilt_images", None):
        return {}
    try:
        info = unique_source(project, job, pj, src, log)
    except (ValueError, KeyError, IndexError) as e:      # a check: never fails the classification
        log(f"[dup] duplicates not checked ({type(e).__name__}: {e})")
        info = {}
    try:
        src.dup_info = info
    except AttributeError:
        pass
    return info


# A 2D class holds signal when its particles score clearly better against the classes of the other half set than
# copies of themselves with their Fourier phases randomised and the particle mask applied again
# (Classifier2D.noise_null: the same pass, the same power). Median gain per particle of the class, nats (RTX PRO 4000,
# 10 classes unless stated): relion_project images of pure noise (6,000, box 64, 3 A/px) 0.5 - 5.9, while those
# classes read 7.1 - 14.8 A; 6 views at SNR 0.05, 6,000 / 24,000 particles: 22 - 120 / 12 - 73; beta-gal 3,992
# particles, 50 classes: 21 - 311. 0.7 - 1.8 s against 8 - 25 s for the classification. The class resolution itself
# is no test: the copies' classes reach the real ones (signal 8.7 vs 8.7 - 10.1 A, noise 6.9 - 7.7 vs 7.1 - 7.7 A).
NOISE_NULL_NATS = 10.0
NOISE_NULL_MIN = 5            # classes with fewer particles in the null pass: not scored
NOISE_NULL_WARNING = ("no class holds signal: every class's particles score against the classes as copies of "
                      "themselves with random Fourier phases do (noise null), so the class images and their "
                      "resolutions are what aligning noise gives - check the particles (picks, extraction, contrast)")


def class_noise_null(clf, r, log=print) -> dict | None:
    """The noise null of a finished 2D classification (Classifier2D.noise_null) per class of the result r: median
    loglik(image) - loglik(phase-randomised copy) of the class's particles in the null pass (None for classes with
    fewer than NOISE_NULL_MIN of them), all_near = no scored class reaches NOISE_NULL_NATS. None when it cannot run."""
    try:
        nl = clf.noise_null()
    except Exception as e:                       # noqa: BLE001 - a check of the result, not the result
        log(f"[2d] noise null not measured: {type(e).__name__}: {e}")
        return None
    d = (nl["real_ll"] - nl["ll"]).numpy().astype(np.float64)
    where = {int(g): i for i, g in enumerate(np.asarray(r.idx))}
    lab = np.array([r.labels[where[int(g)]] if int(g) in where else -1 for g in nl["idx"].numpy()])
    per = []
    for k in range(len(r.pops)):
        v = d[lab == k]
        per.append(round(float(np.median(v)), 1) if len(v) >= NOISE_NULL_MIN else None)
    scored = [v for v in per if v is not None]
    near = [k + 1 for k, v in enumerate(per) if v is not None and v < NOISE_NULL_NATS]
    out = dict(per_class=per, threshold_nats=NOISE_NULL_NATS, median_nats=round(float(np.median(d)), 1),
               share_above=round(float((d > 0).mean()), 3), classes_near=near, n=nl["n"], seconds=nl["seconds"],
               all_near=bool(scored) and len(near) == len(scored))
    if "weights" in nl:                 # a class-stratified sample (Params.preserve_rare): the whole set's numbers
        from .class2d_support import signal_summary     # with the sampling weights, and each class's support
        weights = np.asarray(nl["weights"], dtype=np.float64)
        order = np.argsort(d)
        mid = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
        out.update(median_nats=round(float(d[order[min(mid, len(d) - 1)]]), 1),
                   share_above=round(float(np.average(d > 0, weights=weights)), 3), sampling=nl.get("sampling"),
                   support=[signal_summary(d[lab == k], min_count=NOISE_NULL_MIN) for k in range(len(r.pops))])
    log(f"[2d] noise null ({nl['n']:,} particles, {nl['seconds']:.1f} s): median gain over phase-randomised copies "
        f"{out['median_nats']:g} nats" + (f"; classes near it (< {NOISE_NULL_NATS:g}): {len(near)} of {len(scored)}"
                                          if near else "") + ("  - NO CLASS HOLDS SIGNAL" if out["all_near"] else ""))
    return out


def blanked_count(clf) -> int:
    """How many particles the loader set to zero (clf.nonfinite): read it before a job lets its Classifier2D go."""
    return int(sum(len(x) for x in getattr(clf, "nonfinite", []) or []))


def note_blanked(clf, summ: dict) -> int:
    """The particles the loader set to zero (NaN / inf values, beyond the store's range, or beyond engine.NORM_MAX after
    normalisation: clf.nonfinite) as summary key nonfinite_particles and a warning; returns their number. clf: the
    loaded Classifier2D, or blanked_count's number (a 3D job that freed it before its summary). Class2D, Modes3D and
    the 3D jobs (Refine3D, LocalRefine, HeteroRefine, Class3D, InitialModel, Reconstruct)."""
    bad = int(clf) if isinstance(clf, (int, np.integer)) else blanked_count(clf)
    if bad and summ.get("nonfinite_particles") != bad:
        summ["nonfinite_particles"] = bad
        summ.setdefault("warnings", []).append(
            f"{bad} particle images had NaN / inf values or a (nearly) constant background and were set to zero: the "
            f"micrographs they were cut from are broken or the boxes lie over blank areas (re-run motion correction "
            f"and extraction)")
    return bad


def _helical_spectra(project: Project, job: Job, clf, r, src, log=print) -> dict:
    """Filament segments (psi priors in the source): each class's sum of power spectra and the power spectrum of its
    average (helspectra.write_class2d), from the spectra still loaded. Summary entries; {} for other particles."""
    from .helspectra import is_filament_source, write_class2d
    if not is_filament_source(src):
        return {}
    try:
        return write_class2d(project, job, clf, r, log) or {}
    except Exception as e:                       # noqa: BLE001 - a picture of the result, not the result
        log(f"[helical] power spectra not written: {type(e).__name__}: {e}")
        return {}


def turn_classes(r) -> np.ndarray:
    """A 2D result's classes turned one way (orient2d.class_angles) in place: class k rotated by a_k, its particles'
    psi by -a_k (a particle is shift_t(rot_psi(class)): shifts unchanged). Returns the angles (deg)."""
    from .orient2d import class_angles, rotate
    turn = class_angles(r.images, r.pops)
    r.images = rotate(r.images, turn).astype(np.asarray(r.images).dtype)
    lab = np.asarray(r.labels).astype(np.int64)
    ok = lab >= 0
    psi = np.asarray(r.psi, np.float64).copy()
    psi[ok] = np.mod(psi[ok] - turn[lab[ok]], 360.0)
    r.psi = psi.astype(np.asarray(r.psi).dtype)
    return turn


def _class2d_outputs(project: Project, job: Job, ses, r):
    project.write_mrc(job.out("classes.mrcs"), r.images, ses.clf.box_a / r.images.shape[-1])
    shutil.copy(r.gallery_path, job.out("gallery.png"))
    light = os.path.splitext(r.gallery_path)[0] + ".light.png"
    if os.path.exists(light):
        shutil.copy(light, job.out("gallery.light.png"))


def _stream_class2d(project: Project, job: Job, s: Class2DSettings, cur: dict, log=print):
    """Streaming 2D (Class2D stream=True): rounds of classification while the particle job (an Extract job of a
    running movie chain) still grows. A round starts once there are max(5,000, 100 K) particles, then whenever there
    are 50 % more or 10 minutes have passed with new ones; each round starts from the classes of the last (no new
    random start); the final round runs on all particles after extraction ended. Between rounds the gallery and
    summary show the last round. Returns the final (session, source, max_res)."""
    pid = job.params["particles"]
    first = max(5000, 100 * s.n_classes)
    prev, n_prev, t_prev, rnd = None, 0, 0.0, 0
    cur["rounds"] = []
    waiting_logged = False
    while True:
        from .pipeline import producer_status
        st = producer_status(project.job(pid))
        if st in ("failed", "cancelled", "deleted"):
            raise RuntimeError(f"{project.job(pid).name} did not finish ({st})")
        final = st == "finished"
        try:
            src = particle_source(project, pid)
            n = int(src.N)
        except (KeyError, ValueError, IndexError):    # no particles extracted yet (an empty table)
            if final:
                raise
            src, n = None, 0
        due = final or (n >= first and (not n_prev or n >= 1.5 * n_prev or (n > n_prev and time.time() - t_prev > 600)))
        if not due:
            if not waiting_logged:
                log(f"[stream] waiting for particles: {n:,} so far, " + (f"the next round at {int(1.5 * n_prev):,} "
                                                                          f"or in 10 min" if n_prev else
                                                                          f"the first round starts at {first:,}"))
                waiting_logged = True
            from .cluster import check_time
            check_time()                             # (on a cluster node near its time limit: ends between rounds)
            time.sleep(15)
            continue
        waiting_logged = False
        rnd += 1
        class2d_unique(project, job, pid, src, log)
        max_res = s.max_res_a or max(6.0, 2 * src.apix)
        log(f"[stream] round {rnd}: {n:,} particles" + (" (extraction finished: final round)" if final
                                                         else " (extraction still running)"))
        if cur.get("ses") is not None:
            cur["ses"].clf = None
            release_cache()
        t_round = time.time()
        ses, info = _session(project, job, src, class2d_diameter(src, s.diameter_a), max_res, s.gpus, log,
                             **class2d_params(s, src))
        cur.update(round=rnd, n=n, final=final)
        _track(cur, ses, src, job, rnd)
        class2d_iterations(ses, s)
        ses.classify("2d", K=s.n_classes, seeds=s.seeds if final else 1, init_from=prev)
        if cur.get("keep"):                          # (the round's last iteration on disk before the next round)
            cur["keep"](ses.clf)
        prev = ses.clf.class_images()               # the next round starts here
        n_prev, t_prev = n, time.time()
        cur["rounds"].append(dict(round=rnd, particles=n, seconds=round(t_prev - t_round, 1), final=final))
        if final:
            return ses, src, max_res
        try:                                         # the last round's classes to look at while the next one waits
            _class2d_outputs(project, job, ses, ses.results["2d"])
            project.write_summary(job, dict(project.summary_of(job), streaming=True, rounds=cur["rounds"],
                                            particles=n, classes=s.n_classes))
        except Exception as e:                       # noqa: BLE001 - a figure never stops the stream
            log(f"[stream] round outputs: {e!r}")


LIVE_STACK_RETRIES = 20        # a live round whose particle stacks were written again while it read them (sources.
                                # StackChanged) starts again on the table as it is now, this many times in a row at most
LIVE_2D_POLL_S = 10.0       # a continuous Class2D looks at its extraction's count this often between rounds


def _extracted(project: Project, pid: int) -> int:
    """Particles an Extract job (or the job holding the images) has written so far: its catalog's chunk rows (cheap: a
    count every few seconds; the round itself reads the particles)."""
    with project._db() as c:
        return int(c.execute("SELECT COALESCE(SUM(n), 0) FROM chunks WHERE job_id=?", (int(pid),)).fetchone()[0])


def _live_round_source(project: Project, pid: int, rules: list, regions=None, invert: bool = False,
                       gate: int = 0, out: dict | None = None):
    """The particles of a continuous Class2D's round: the extraction's so far, those inside the Live particle filter's
    rules and regions (filtersel) only, and not those of micrographs the micrograph gate (gate: a Curate / Starred /
    Best micrographs job; the Live session's, param live_gate) leaves out now - picked and extracted before its limits
    changed. out: gets gated (particles left out by the gate) and gated_micrographs. Returns (source, extracted)."""
    src = particle_source(project, pid)
    n_all = int(src.N)
    keep = np.ones(n_all, bool)
    if gate and n_all:
        from . import curate as cu
        mv = src.parts["celMovie"].to_numpy(np.int64)
        try:
            bad = cu.rejected(project, project.job(int(gate)), np.unique(mv).tolist())
        except (KeyError, LookupError):
            bad = set()                          # (its gate job deleted: every particle)
        if bad:
            keep &= ~np.isin(mv, np.asarray(sorted(bad), np.int64))
            if out is not None:
                out.update(gated=int((~keep).sum()), gated_micrographs=len(bad & set(mv.tolist())))
    if rules or regions:
        from .filtersel import Values, mask
        df = Values(project, project.job(pid))
        ok = np.asarray(mask(df, rules, regions, invert), bool)
        u = src.parts["celUid"].to_numpy(np.int64)
        keep &= np.isin(u, np.asarray(df.uids, np.int64)[ok])
    if not keep.all():
        src.subset(np.flatnonzero(keep))
    return src, n_all


LIVE_2D_STORE_BITS = 8          # continuous 2D's particle spectra: the int8 packed disc (specstore; 9.4 kB per particle at
                                # box 108 against 23.8 kB for the fp16 square store - 26.2 GB pinned as 34.4 GB at 1.1M
                                # particles, simulated collection)
LIVE_2D_CAP = 0                 # continuous 2D: at most this many particles a round (Class2D param live_cap; the Live
                                # page's 2D option subset_cap; 0: all) - every particle not classified yet and a sample
                                # of the others; the rest keep the class of the round that last classified them. Off by
                                # default: the CB1 session replayed (rounds at 100k ... 800k extracted), cap
                                # 300k selected 612,341 vs 782,691 at 800k, and 400k of each selection refined the same
                                # way gave map-model 0.5636 / 0.5574 vs 0.5829 / 0.5778 (4.5 - 3.6 A, two subsamples;
                                # FSC 3.56 A both) - worse, not noise


def live2d_subset(uids: np.ndarray, known: np.ndarray, cap: int, seed: int = 0) -> np.ndarray:
    """Rows of a continuous 2D round (indices into uids, ascending): all of them up to cap; past it every particle
    not classified yet (known: the uids classified before; past cap alone, the newest - the last rows) and a random
    sample of the classified ones to fill cap."""
    n = len(uids)
    if cap <= 0 or n <= cap:
        return np.arange(n)
    new = ~np.isin(uids, known)
    inew = np.nonzero(new)[0]
    if len(inew) >= cap:
        return inew[-cap:]
    iold = np.nonzero(~new)[0]
    pick = np.random.default_rng(seed).choice(iold, cap - len(inew), replace=False)
    return np.sort(np.concatenate([inew, pick]))


LIVE_2D_CARRY = ("cls", "psi", "shift_x_a", "shift_y_a", "maxprob")


def _live2d_carry(project: Project, job: Job, src_all, rnd: int, log=print) -> dict | None:
    """After a capped round: the round's particle table merged into the labels kept from earlier rounds (data/NNN/
    live2d_labels.npz, by uid) and written back for every particle of src_all that has a label - the Select stage
    and the refinement take all of them; returns the per-class counts over that table ({cls (1-based): n})."""
    f = os.path.join(job.data_path, "live2d_labels.npz")
    tab = project.table(job, "particles").read(["uid", *LIVE_2D_CARRY])
    if os.path.exists(f):
        with np.load(f) as z:                         # (closed again: the file is replaced below)
            old = {k: z[k] for k in z.files}
        keep = ~np.isin(old["uid"], tab["uid"])
        lab = {k: np.concatenate([old[k][keep], np.asarray(tab[k])]) for k in ("uid", "movie", *LIVE_2D_CARRY)}
        lab["round"] = np.concatenate([old["round"][keep], np.full(len(tab["uid"]), rnd, np.int32)])
    else:
        lab = {k: np.asarray(tab[k]) for k in ("uid", "movie", *LIVE_2D_CARRY)}
        lab["round"] = np.full(len(tab["uid"]), rnd, np.int32)
    o = np.argsort(lab["uid"])
    lab = {k: v[o] for k, v in lab.items()}
    os.makedirs(job.data_path, exist_ok=True)
    tmp = f + ".tmp.npz"
    np.savez(tmp, **lab)
    pathmap.replace(tmp, f)
    have = np.isin(lab["uid"], src_all.parts["celUid"].to_numpy(np.int64))      # (particles the gate still passes)
    project.table(job, "particles").write({k: lab[k][have] for k in ("uid", *LIVE_2D_CARRY)}, lab["movie"][have])
    cls, n = np.unique(lab["cls"][have], return_counts=True)
    return {int(c) + 1: int(k) for c, k in zip(cls, n)}


def _known_uids(job: Job) -> np.ndarray:
    f = os.path.join(job.data_path, "live2d_labels.npz")
    if not os.path.exists(f):
        return np.zeros(0, np.int64)
    with np.load(f) as z:
        return z["uid"]


def _live_class2d(project: Project, job: Job, s: Class2DSettings, cur: dict, t0: float, log=print) -> dict:
    """Continuous 2D (Class2D stream=True with param `live`, made by the Live session): rounds of classification on
    the particles of its extraction (a live Extract job that keeps running), for as long as the session runs. The first
    round at live_min particles extracted, the next once live_step more have come or live_every_s has passed with any;
    each starts from the last round's classes; the gate's rules and regions (live_rules, live_regions, live_invert) pick
    each round's particles. After every
    round its classes, gallery, particle table and summary (round, rounds, table) are the job's results, so its page
    and the Select stage take the newest round while the job goes on; the GPU memory is freed between rounds. It ends
    when the session ends it (live_end, once its extraction has ended: a last round on what came since, all seeds) -
    or a stop. live_paused: no new round meanwhile. Returns the summary of its last round."""
    from .pipeline import input_done
    pid = int(job.params["particles"])
    prev, rnd, n_prev, t_prev = None, 0, 0, time.time()
    rounds: list = []
    summ: dict = {}
    noted = None
    s0 = project.summary_of(job)
    old = job.find("classes.mrcs")
    if s0.get("round") and old:                  # started again (stopped, crashed, ended): on from its last round
        try:
            prev = read_mrc(old)[0]
            rnd, rounds = int(s0["round"]), list(s0.get("rounds") or [])
            last = rounds[-1] if rounds else {}          # (the summary's live.extracted is the count now)
            n_prev, t_prev = int(last.get("extracted") or 0), float(last.get("t") or time.time())
            summ = dict(s0)
            log(f"[live 2D] goes on from round {rnd} ({n_prev:,} particles extracted then): its classes start the next")
        except (OSError, ValueError) as e:
            log(f"[live 2D] its last classes could not be read ({e}): a fresh start")
            prev, rnd, rounds, n_prev = None, 0, [], 0
    # (a round number is never used twice: a job stopped after keeping a round and before its summary said it goes on
    # after that round - its kept file is what a gallery may have shown and a choice is applied to)
    rnd = live_round_after(job, rnd)
    seeded = False                               # prev from another job (live_start_classes): checked against the box
    if prev is None and job.params.get("live_start_classes"):
        try:                                     # the Live session's re-extraction (livesession._extract_again): the 2D job
            sj = project.job(int(job.params["live_start_classes"]))     # of the extraction it replaced - its last
            path = sj.find("classes.mrcs")                              # round's classes start this job's first
            if path:
                prev = read_mrc(path)[0]
                prev = prev[None] if prev.ndim == 2 else prev
                seeded = True
                log(f"[live 2D] the first round starts from the {len(prev)} classes of {sj.name} (round "
                    f"{project.summary_of(sj).get('round') or '?'})")
        except (KeyError, ValueError, LookupError, OSError) as e:
            log(f"[live 2D] the classes to start from could not be read ({e}): a fresh start")
            prev = None
    while True:
        P = project.job(job.id).params
        up = project.job(pid)
        end = bool(P.get("live_end")) and input_done(up)     # (stopped or failed, it may be resumed: not its end)
        paused = bool(P.get("live_paused")) and not end
        first = int(P.get("live_min") or max(5000, 100 * s.n_classes))
        step = max(1, int(P.get("live_step") or 10000))
        every = float(P.get("live_every_s") or 300.0)
        rules = [r for r in (P.get("live_rules") or []) if r.get("min") is not None or r.get("max") is not None]
        regions, invert = P.get("live_regions") or [], bool(P.get("live_invert"))
        gate = int(P.get("live_gate") or 0)
        n = _extracted(project, pid)
        if rnd == 0:
            due = n >= first or (end and n > 0)
        else:
            due = n > n_prev and (end or n - n_prev >= step or time.time() - t_prev >= every)
        if paused or not due:
            if end:
                break                                # nothing new since the last round: done
            state = "paused" if paused else "waiting"
            nxt = first if rnd == 0 else n_prev + step
            if noted != (state, rnd):
                log(f"[live 2D] {state}: {n:,} particles extracted; " + (
                    f"the first round at {first:,}" if rnd == 0 else
                    f"round {rnd + 1} at {nxt:,} or in {max(0.0, t_prev + every - time.time()):.0f} s with any new"))
                noted = (state, rnd)
            sm = project.summary_of(job)
            old = sm.get("live") or {}
            lv = dict(old, state=state, extracted=n, next_at=nxt, next_t=t_prev + every, gate=gate)   # (gate: the
            # micrograph gate this process applies - the session restarts once a process that does not say so)
            if old.get("state") != state:
                lv["since"] = time.time()
            if old != lv:
                project.write_summary(job, dict(sm, live=lv))
            from .cluster import check_time
            check_time()                             # (on a cluster node near its time limit: ends between rounds)
            time.sleep(LIVE_2D_POLL_S)
            continue
        from .cluster import check_time
        check_time()                                 # (on a cluster node near its time limit: not another round)
        try:
            gated: dict = {}
            src, n_all = _live_round_source(project, pid, rules, regions, invert, gate, gated)
        except (KeyError, ValueError, IndexError) as e:     # nothing readable yet (a table being written)
            bad = cur["unreadable"] = cur.get("unreadable", 0) + 1
            if bad >= 30:
                raise
            if bad == 1:
                log(f"[live 2D] particles not readable yet ({type(e).__name__}: {e}); again every "
                    f"{LIVE_2D_POLL_S:.0f} s")
            time.sleep(LIVE_2D_POLL_S)
            continue
        cur["unreadable"] = 0
        class2d_unique(project, job, pid, src, log)
        cap = int(P.get("live_cap", LIVE_2D_CAP) or 0)
        src_all, n_sub = src, None
        if cap and src.N > cap and not end:          # (the last round, after the collection: all of them)
            rows = live2d_subset(src.parts["celUid"].to_numpy(np.int64), _known_uids(job), cap, seed=rnd + 1)
            import copy
            src, n_sub = copy.copy(src_all), len(rows)       # (subset is in place: a copy of the source object)
            src.subset(rows)
        if src.N < max(2 * s.n_classes, 10):
            log(f"[live 2D] only {src.N:,} of {n_all:,} particles pass the gate: no round yet")
            n_prev, t_prev = n, time.time()
            if end:
                break
            time.sleep(LIVE_2D_POLL_S)               # (before the first round `due` stays true: no busy loop)
            continue
        rnd += 1
        t_round = time.time()
        sm = project.summary_of(job)
        project.write_summary(job, dict(sm, live=dict(sm.get("live") or {}, state="classifying", round=rnd,
                                                      particles=int(src.N), extracted=n, since=t_round)))
        log(f"[live 2D] round {rnd}: {src.N:,} particles" + (f" ({n_all:,} extracted, the gate's rules)" if rules or regions else "")
            + (f" of {src_all.N:,} (subset_cap {cap:,}: every one not classified yet and a sample of the others; the "
               "rest keep their class)" if n_sub else "")
            + (f"; {gated['gated']:,} particles of {gated['gated_micrographs']:,} micrographs the micrograph gate now "
               "leaves out are not classified" if gated.get("gated") else "")
            + (" - the last round (the session ended it)" if end else ""))
        max_res = s.max_res_a or max(6.0, 2 * src.apix)
        try:
            ses, info = _session(project, job, src, class2d_diameter(src, s.diameter_a), max_res, s.gpus, log,
                                 store_bits=int(P.get("live_store_bits", LIVE_2D_STORE_BITS) or 0),
                                 **class2d_params(s, src))    # (filament segments: their in-plane priors, helical auto)
            cur.update(round=rnd, n=int(src.N), final=end)
            _track(cur, ses, src, job, rnd)
            class2d_iterations(ses, s)
            if seeded and prev is not None and (len(prev) > s.n_classes or prev.shape[-1] != ses.clf.bmax):
                log(f"[live 2D] the classes to start from ({len(prev)} of {prev.shape[-1]} px) do not fit this round "
                    f"({s.n_classes} of {ses.clf.bmax} px): a fresh start")
                prev = None
            seeded = False
            ses.classify("2d", K=s.n_classes, seeds=s.seeds if end else 1, init_from=prev)
            cur["changed"] = 0
        except Exception as e:                       # noqa: BLE001 - only a stack written again is handled here
            from .sources import stack_changed
            if not stack_changed(e) or cur.get("changed", 0) >= LIVE_STACK_RETRIES:
                raise
            cur["changed"] = cur.get("changed", 0) + 1
            log(f"[live 2D] round {rnd}: particle stacks were written again while it read them (micrographs made "
                f"again - a new gain estimate): the round again on the particles as they are now "
                f"({cur['changed']} of {LIVE_STACK_RETRIES})")
            cur["ses"] = None
            ses = None
            release_cache()
            rnd -= 1
            time.sleep(LIVE_2D_POLL_S)
            continue
        if cur.get("keep"):                          # (the round's last iteration on disk while its results are written)
            cur["keep"](ses.clf)
        prev = ses.clf.class_images()
        summ = _class2d_results(project, job, s, ses, src, max_res, t0, log, spectra=end)
        if cap:                                      # (also a round of all: the labels kept for the capped ones after)
            counts = _live2d_carry(project, job, src_all, rnd, log)
            if n_sub:                                # the table's counts over every particle with a class
                for row in summ.get("table") or []:
                    row["particles"] = counts.get(int(row["cls"]), 0)
                summ["particles"], summ["classified_this_round"] = int(sum(counts.values())), int(src.N)
        keep_live_round(project, job, rnd, table=summ.get("table"))   # (after the carry: every particle's labels)
        rounds.append(dict(round=rnd, particles=int(src.N), extracted=n, seconds=round(time.time() - t_round, 1),
                           t=round(time.time(), 1), final=end))
        n_prev, t_prev = n, time.time()
        summ.update(round=rnd, rounds=rounds[-100:], streaming=not end,
                    live=dict(state="waiting", round=rnd, round_t=t_prev, particles=int(src.N), extracted=n,
                              next_at=n + step, next_t=t_prev + every, since=t_prev, gate=gate),
                    **({"gate": dict(rules=rules, regions=regions, invert=invert, passed=int(src.N), of=n_all)}
                       if rules or regions else {}),
                    **({"micrograph_gate": dict(job=gate, left_out=int(gated.get("gated") or 0),
                                                micrographs=int(gated.get("gated_micrographs") or 0))} if gate else {}))
        project.write_summary(job, summ)
        log(f"[live 2D] round {rnd} done in {rounds[-1]['seconds']:.0f} s: {summ['classes']} classes of "
            f"{src.N:,} particles")
        cur["ses"] = None
        ses.clf = None
        release_cache()
        if end:
            break
    if not summ:
        raise RuntimeError("the session ended it before its first round (no particles)")
    summ = dict(project.summary_of(job))
    summ["live"] = dict(summ.get("live") or {}, state="ended", since=time.time())
    summ["streaming"] = False
    return summ


LIVE_ROUNDS_KEPT = 6      # a continuous Class2D keeps its last rounds' class of each particle (live_round_table), so a
                          # choice made on a round's gallery while the next one finished is not lost (complete_select)


def _live_round_file(job: Job, rnd: int) -> str:
    return os.path.join(job.data_path, "live_rounds", f"r{int(rnd):04d}.npz")


def keep_live_round(project: Project, job: Job, rnd: int, table=None) -> None:
    """A continuous Class2D's round rnd as one file, data/NNN/live_rounds/rNNNN.npz (temp + replace, the last
    LIVE_ROUNDS_KEPT rounds kept): each particle's class (uid, cls - after a capped round's merge: every particle), the
    round's class images and pixel size (classes.mrcs as this round wrote it), its class table (table: the summary's
    rows) and the round number. The gallery shows a running job's round from it and a choice is applied to its labels
    (live_round, select_classes round=): the job's own particle table, class images and summary are written one after
    the other and are a round apart for seconds - a gallery read in that window showed one round's images under the
    other's number, and a choice read the wrong labels."""
    import glob as _glob
    try:
        t = project.table(job, "particles").read(["uid", "cls"])
        cm = job.find("classes.mrcs")
        imgs, apix = read_mrc(cm) if cm else (np.zeros((0, 1, 1), np.float32), 0.0)
        f = _live_round_file(job, rnd)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f + f".tmp{os.getpid()}.npz"
        np.savez(tmp, uid=np.asarray(t["uid"], np.int64), cls=np.asarray(t["cls"], np.int16),
                 movie=np.asarray(t["movie"], np.uint32) if "movie" in t else np.zeros(0, np.uint32),
                 images=np.asarray(imgs, np.float32), apix=np.float64(apix), round=np.int64(rnd),
                 table=np.asarray(json.dumps(table or [])))
        pathmap.replace(tmp, f)
        old = sorted(_glob.glob(os.path.join(os.path.dirname(f), "r[0-9][0-9][0-9][0-9].npz")))
        for x in old[:-LIVE_ROUNDS_KEPT]:
            os.remove(x)
    except Exception as e:                          # noqa: BLE001 - a record for late choices never fails a round
        if not getattr(keep_live_round, "_said", False):   # (said once: without it every late choice is refused)
            keep_live_round._said = True
            print(f"[live 2D] round {rnd}'s classes not kept for late choices ({e!r}): a choice made on an older "
                  "round's gallery will be refused", flush=True)


def newest_live_round(job: Job) -> int:
    """The newest round keep_live_round wrote (0: none): written after the round's particle table (merged, when
    capped), class images and scores, and before the summary says the round."""
    import glob as _glob
    f = sorted(_glob.glob(os.path.join(job.data_path, "live_rounds", "r[0-9][0-9][0-9][0-9].npz")))
    return int(os.path.basename(f[-1])[1:5]) if f else 0


def live_round(job: Job, rnd: int) -> dict | None:
    """A continuous Class2D's kept round rnd (keep_live_round): dict(round, uid, cls 0-based, movie, images (K, b, b) -
    None for a round kept without them -, apix, table (summary rows), path), or None when it is not kept. One file, written
    whole: its labels and images are the same round's."""
    f = _live_round_file(job, rnd)
    try:
        with np.load(f) as z:
            out = dict(round=int(rnd), uid=np.asarray(z["uid"]), cls=np.asarray(z["cls"], np.int64), path=f,
                       movie=np.asarray(z["movie"]) if "movie" in z.files and len(z["movie"]) else None,
                       images=np.asarray(z["images"]) if "images" in z.files and len(z["images"]) else None,
                       apix=float(z["apix"]) if "apix" in z.files else 0.0,
                       table=json.loads(str(z["table"])) if "table" in z.files else [])
    except FileNotFoundError:
        return None
    return out


def live_round_after(job: Job, rnd: int) -> int:
    """The round a continuous Class2D started again goes on after: its summary's round rnd, or a newer one it kept
    before it stopped (keep_live_round comes before the summary) - never a kept round's number again."""
    return max(int(rnd), newest_live_round(job))


def live_classes(job: Job, rnd: int | None = None) -> dict | None:
    """The kept round (live_round) whose classes a running continuous Class2D shows: rnd, else the newest kept; None
    when there is none with its class images (a Class2D of one run: its own files are read)."""
    if job.type != "Class2D":
        return None
    n = int(rnd) if rnd else newest_live_round(job)
    r = live_round(job, n) if n else None
    return r if r is not None and r["images"] is not None else None


def live_round_table(job: Job, rnd: int):
    """(uid, cls 0-based) of a continuous Class2D's round rnd (keep_live_round), or None when it is not kept."""
    r = live_round(job, rnd)
    return None if r is None else (r["uid"], r["cls"])


def select_classes(project: Project, class2d, classes: list[int], label: str = "", note: str = "", job=None,
                   warnings=(), round: int | None = None, decision: dict | None = None) -> Job:
    """A Select job with the particles of these classes (1-based numbers, as in the gallery) of a Class2D job (or a
    HeteroRefine / Class3D: its table `particles` has the same uid / cls columns). job: a Select job waiting for this
    choice (scheduler.waiting_select), filled instead of making a new one. warnings: in its summary from the moment it
    finishes (a small automatic selection: its review state is there before any job made from it could start).
    round: a continuous Class2D's kept round (live_round) - its labels and class images, not the job's table and
    classes.mrcs, which the next round may be writing; refused when that round is not kept. The Select records it as
    source_round. decision: an automatic rule's numbers (the margins it decided on), kept in the summary as
    selection_margins."""
    if not classes:
        raise ValueError("choose at least one class")
    c = project.job(class2d)
    snap = rec = None
    sc = project.summary_of(c)
    if round is not None:
        snap = live_round(c, int(round))
        if snap is None:
            raise ValueError(f"{c.name} round {int(round)} is no longer kept (the last {LIVE_ROUNDS_KEPT} rounds are): "
                             "look at the gallery again and choose")
        t = dict(uid=snap["uid"], cls=snap["cls"])
        K = (len(snap["images"]) if snap["images"] is not None else len(snap["table"])) or int(t["cls"].max()) + 1
    else:
        rec = lastiter.class2d_record(c)
        if rec is not None:                          # a stopped Class2D: the classes of its last kept iteration
            t = lastiter.particles(rec)              # (lastiter.py), said in the Select's warnings
            K = int(rec.get("classes") or 0) or int(t["cls"].max()) + 1
            warnings = [*warnings, lastiter.partial_warning(c, rec)]
        else:
            t = project.table(c, "particles").read()
            K = len(sc.get("table") or class_table(sc)) or int(t["cls"].max()) + 1
    chosen = sorted({int(k) for k in classes})
    out = [k for k in chosen if not 1 <= k <= K]     # (checked before anything is made: class 99 of 50 raised after
    if out:                                          # the Select existed, class 0 - a 0-based number - selected nothing)
        raise ValueError(f"{c.name} has classes 1 to {K}: {', '.join(map(str, out))} "
                         f"{'is' if len(out) == 1 else 'are'} not among them (class numbers start at 1)")
    keep = np.isin(t["cls"], np.asarray(chosen, int) - 1)
    if not keep.any():
        raise ValueError(f"classes {chosen} of {c.name} hold no particles")
    # left out: the rows of the other classes; of a stopped job's last iteration only those it had classified (the
    # particles it had not reached yet are in neither Select)
    drop = ~keep if rec is None else ~keep & (np.asarray(t["cls"]) >= 0)
    copies = "copy" in t and bool((np.asarray(t["copy"]) > 0).any())     # classes of symmetry copies: a particle is
    if copies:                                  # kept when any copy is, and the copies kept are recorded (copies.npz)
        rejected_u = np.setdiff1d(t["uid"][drop], t["uid"][keep])         # (a particle with copies on both sides is kept)
    else:
        rejected_u = t["uid"][drop]
    job = project.select(c, t["uid"][keep], label=label or f"selected_{len(classes)}cls_of{c.id:03d}",
                         note=note or f"classes {chosen} of {c.name}", rejected=rejected_u, job=job,
                         summary={**(dict(warnings=list(warnings)) if warnings else {}),
                                  **(dict(selection_margins=decision) if decision else {})} or None,
                         before_finish=(lambda j: copies_file(project, j, t["uid"][keep], t["copy"][keep]))
                         if copies else None, **({"strict": True} if rec is not None else {}))
    rejected = [k for k in range(1, K + 1) if k not in chosen]
    rnd = int(round) if snap is not None else sc.get("round") if c.type == "Class2D" and c.params.get("live") else None
    partial = lastiter.partial_of(rec) if rec is not None else None
    project.update_params(job, classes=chosen, rejected_classes=rejected,     # (a continuous Class2D: the round chosen
                          **({"source_round": int(rnd)} if rnd else {}),      # from - the Live select stage's record)
                          **({"partial": partial} if partial else {}))        # (a stopped job's last iteration)
    from . import audit
    audit.record(project, "selection.made", job, source=c.name, classes=chosen, rejected_classes=rejected,
                 kept=int(keep.sum()), removed=int(drop.sum()), note=note, **({"partial": partial} if partial else {}))
    if snap is not None and snap["images"] is not None:
        cm, imgs, apix = snap["path"], snap["images"], snap["apix"]     # (the round chosen on, not the one being written)
    else:
        cm = rec["paths"]["classes"] if rec is not None else c.find("classes.mrcs")
        imgs, apix = read_mrc(cm) if cm else (None, 0)

    def outputs(j, ks, others):
        if cm:
            for name, q in (("selected_classes.mrcs", ks), ("rejected_classes.mrcs", others)):
                if q:
                    project.write_mrc(j.out(name), imgs[np.asarray(q) - 1], apix)
            selection_figures(project, j, kept=snap if snap is not None and snap["images"] is not None else None)
    outputs(job, chosen, rejected)
    # a 2D selection has two outputs: what is left out is a Select job of its own, for any job's particles input (never
    # the form's default: rejected_select; not per round of a Live session)
    # (of symmetry copies: the particles with no copy kept - one with copies on both sides is the kept Select's - and
    # their copies, as copies.npz; it held every particle of a left-out copy, overlapping the kept Select)
    if c.type == "Class2D" and len(rejected_u) and not str(job.label or "").startswith("live"):
        out_rows = drop & np.isin(t["uid"], rejected_u) if copies else drop
        rj = project.select(c, rejected_u, label=f"rejected_{len(rejected)}cls_of{c.id:03d}",
                            note=f"classes {rejected} of {c.name}: left out by {job.name}", rejected=t["uid"][keep],
                            summary=dict(rejected_of=job.id,
                                         **({"warnings": [lastiter.partial_warning(c, rec)]} if rec else {})),
                            before_finish=(lambda j: copies_file(project, j, t["uid"][out_rows], t["copy"][out_rows]))
                            if copies else None)
        project.update_params(rj, classes=rejected, rejected_classes=chosen, rejected_of=job.id,
                              **({"source_round": int(rnd)} if rnd else {}), **({"partial": partial} if partial else {}))
        project.update_params(job, rejected_job=rj.id)
        outputs(rj, rejected, chosen)
        _confirm_select(project, rj, dict(classes=rejected, rejected_classes=chosen, rejected_of=job.id))
    _confirm_select(project, job, dict(classes=chosen, rejected_classes=rejected))
    if c.type == "Class2D" and rec is None and not str(job.label or "").startswith("live"):   # its particle size,
        # measured unmasked (not on a stopped Class2D's last iteration: the measurement reads its particle table)
        try:                                                                      # (classavg.select_size, own process)
            from .classavg import start_select_size
            start_select_size(project, job)
        except Exception as e:                       # never fatal: the selection stands without its size
            print(f"[select] {job.name}: particle size not started: {e}", flush=True)
    return job


def write_selected_copies(project: Project, job, uid, copy):
    """The symmetry copies a Select keeps (a class choice on a classification of symmetry-expanded copies): its own
    particles table holds each kept particle once (what any job reads as particles), copies.npz the (uid, copy) pairs -
    the jobs that take its particles with the classification's expanded poses use only these copies
    (selected_copies). Without it every copy of a kept particle would come back, also the copies the chosen classes
    do not hold."""
    j = project.job(job)
    s_ = project.summary_of(j)
    project.write_summary(j, dict(s_, **copies_file(project, j, uid, copy)))


def copies_file(project: Project, job, uid, copy) -> dict:
    """write_selected_copies' copies.npz (temp + replace: a reader never sees half a file) and params; returns its
    summary keys - Project.select's before_finish, so the file is there before the Select is finished."""
    j = project.job(job)
    uid, copy = np.asarray(uid, np.int64), np.asarray(copy, np.int16)
    path = j.out("copies.npz")
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as f:
            np.savez(f, uid=uid, copy=copy)
        pathmap.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    project.update_params(j, copies=int(len(uid)))
    return dict(copies=int(len(uid)), copies_per_particle=round(len(uid) / max(len(np.unique(uid)), 1), 3))


def selected_copies(project: Project, job):
    """(uid, copy) arrays of the symmetry copies a job's particles are: a Select's chosen copies (copies.npz), or the
    rows of a job whose particle table holds symmetry copies (a LocalRefine / Class3D of SymExpand copies, ...); None
    for whole particles. A job taking these particles with poses from another job of the same copies (each round's
    LocalRefine from the SymExpand's poses) uses only these copies."""
    j = project.job(job)
    if j.type == "Select":
        f = j.find("copies.npz")
        if not f:
            return None
        with np.load(f) as z:
            return np.asarray(z["uid"], np.int64), np.asarray(z["copy"], np.int64)
    if j.type in ("CtfRefine", "Polish"):           # one row per particle: the copies are its refinement's
        r_ = j.params.get("refine")
        kc = selected_copies(project, r_) if r_ not in (None, "", 0) else None
        from .ctfrefine import class_output
        if kc is not None and (j.type == "Polish" and j.params.get("cls") or class_output(j)):
            # one class (a Polish of a class, a CtfRefine made with class_output): the copies of its particles only
            own = np.asarray(project.table(j, "particles").read(["uid"])["uid"], np.int64)
            k_ = np.isin(kc[0], own)
            kc = (kc[0][k_], kc[1][k_])
        return kc
    if j.type in ("SymExpand", "Extract", "ImportParticles", "Subtract", "SubParticles"):
        return None                                 # (every copy, or copies that are images of their own)
    try:
        t = project.table(j, "particles").read()
    except Exception:
        return None
    if "copy" not in t:                             # (a copy column is written for symmetry-expanded rows only; all
        return None                                 # copy 0 is a choice too: the first copy of each particle kept)
    return np.asarray(t["uid"], np.int64), np.asarray(t["copy"], np.int64)


def _confirm_select(project: Project, job, params: dict):
    """The catalog row of a Select this call made, read again: finished, with its classes. On a cluster a
    Select's row kept the state new_job gave it - "running", no classes - though its job.json and tables were complete
    and the call went on to make its rejected-classes Select (cause not found: no error reached the log); it then
    showed "running" for as long as the dashboard ran. Such a row is written again, with its figures."""
    j = project.job(job.id)
    if j.status == "finished" and all(j.params.get(k) == v for k, v in params.items()):
        return
    import sys
    print(f"[select] {j.name}: the catalog had status {j.status!r} and {sorted(set(params) - set(j.params))} missing "
          "after the selection was written: written again", file=sys.stderr, flush=True)
    project.update_params(j, **params)
    project.set_status(j, "finished")
    if not j.find("kept.png"):
        selection_figures(project, j)


# min_share: a rule to check on the heterogeneity testbed before it is a default anywhere but a Live node
@dataclass
class SelectSettings:
    mode: str = "wait"              # when the classes are ready: "wait" for you to choose them in the gallery, or
                                    # "auto": 2D classes that stand out by resolution and contrast (autoselect.py;
                                    # cryo-EM data only, not negative stain); 3D classes by the rule below
    auto_rule: str = "split"        # auto, 2D classes: "split" keeps the classes above a split of their resolution and
                                    # contrast scores; "evidence" keeps those whose score - Class2D's signal, resolution
                                    # and contrast for a class, overlapping neighbour picks and straight edges against -
                                    # reaches a fixed floor, the terms listed per class (autoselect.EVIDENCE_FLOOR)
    res_margin_a: float = 1.0       # auto, 3D classes: keep the classes at most this many Å worse than the best class
                                    # (corrected masked FSC 0.143) ...
    min_share: float = 0.05         # ... that hold at least this share of the particles


def select_job(project: Project, source, s: SelectSettings, label: str = "") -> Job:
    """A Select job made ahead of its classification (a queued Class2D, ...): when that has finished it waits for the
    user's choice, or chooses by itself (mode "auto")."""
    src = project.job(source)
    if s.mode not in ("wait", "auto"):
        raise ValueError(f"mode {s.mode!r}: wait or auto")
    if src.type == "MapScore":                  # particles above its threshold: chosen on its page, or the default
        return project.new_job("Select", dict(params_of(s), source=src.id, note="choose the particles to keep"), [src],
                               label or (f"auto_of{src.id:03d}" if s.mode == "auto" else f"of{src.id:03d}"))
    if src.type != "Class2D" and not has_classes(src):
        raise ValueError(f"{src.name} has no classes to choose from")
    if s.mode == "auto" and src.type != "Class2D" and not class_table(project.summary_of(src)) and \
            src.status == "finished":
        raise ValueError(f"automatic selection of 3D classes reads each class's resolution: {src.name} has none")
    if s.auto_rule not in ("split", "evidence"):
        raise ValueError(f"auto_rule {s.auto_rule!r}: split or evidence")
    if not s.res_margin_a > 0 or not 0 <= s.min_share < 1:
        raise ValueError("res_margin_a must be more than 0 Å and min_share from 0 to below 1")
    return project.new_job("Select", dict(params_of(s), source=src.id, note="choose the classes to keep"), [src],
                           label or (f"auto_of{src.id:03d}" if s.mode == "auto" else f"of{src.id:03d}"))


@logged
def run_select(project: Project, job, log=print) -> dict:
    """Its classification has finished: choose the classes (mode auto) or wait for the user's choice."""
    j = project.job(job)
    if not j.params.get("source"):
        raise ValueError(f"{j.name} has no classification to choose from")
    src = project.job(j.params["source"])
    if src.type == "MapScore":
        from .mapscore import keep
        if j.params.get("mode") == "auto":
            sel = keep(project, src, job_select=j, note_extra="the default threshold, chosen automatically")
            project.update_params(sel, auto=True)
            log(f"[select] {project.summary_of(sel).get('particles', 0):,} particles of {src.name} above its default "
                "threshold")
            return project.summary_of(sel)
        summ = dict(waiting=f"choose the particles to keep on {src.name}'s page")
        project.set_status(j, "waiting", summ)
        log(f"[select] {src.name} has finished: waiting for your choice of threshold and classes on its page")
        return summ
    from .pipeline import is_stain
    if j.params.get("mode") == "auto" and is_stain(project, src):     # stain.py: the automatic choice does not work
        summ = dict(waiting=f"negative stain: choose the classes of {src.name} yourself (the automatic choice is not "
                            "used on stain - on a negative-stain data set it was no better than keeping particles at random)")
        project.set_status(j, "waiting", summ)
        log(f"[select] {src.name} has finished: negative stain, so no automatic choice - waiting for yours")
        return summ
    if j.params.get("mode") == "auto" and src.type != "Class2D":
        from .autoselect import auto_classes_3d
        try:
            a = auto_classes_3d(project, src, float(j.params.get("res_margin_a", 1.0)),
                                float(j.params.get("min_share", 0.05)))
        except ValueError as e:                  # (no class with a resolution: the choice is yours)
            summ = dict(waiting=f"{e}")
            project.set_status(j, "waiting", summ)
            log(f"[select] {e}: waiting for your choice of classes")
            return summ
        log(f"[select] {len(a['classes'])} of the 3D classes of {src.name} chosen by the rule ({a['rule']}): "
            f"{a['particles']:,} of {a['of']:,} particles")
        sel = select_classes(project, src, a["classes"], note=f"chosen by the rule ({a['rule']})", job=j)
        project.update_params(sel, auto=True)
        return project.summary_of(sel)
    if j.params.get("mode") == "auto":
        from .autoselect import auto_classes
        a = auto_classes(project, src, rule=str(j.params.get("auto_rule") or "split"))
        log(f"[select] {len(a['classes'])} classes of {src.name} chosen automatically ({a['rule']}): "
            f"{a['particles']:,} of {a['of']:,} particles")
        for k, t in sorted((a.get("terms") or {}).items(), key=lambda kv: int(kv[0])):   # auto_rule evidence: the terms
            log(f"[select] class {k} {'kept' if int(k) in a['classes'] else 'left out'}: evidence terms " +
                ", ".join(f"{n_} {v:+.1f}" for n_, v in t.items()))
        from .autoselect import small_selection_warning       # (few particles kept: likely the picks)
        small = small_selection_warning(project, src, a["particles"], a["of"], rule="automatic rule")
        ws = ([small] if small else []) + list(a.get("warnings") or [])    # (every class at the noise null)
        for w in ws:
            log(f"[select] warning: {w}")
        sel = select_classes(project, src, a["classes"], note=f"chosen automatically ({a['rule']})", job=j,
                             warnings=ws, decision=a.get("decision"))   # (in the summary it finishes with: review.py)
        project.update_params(sel, auto=True)
        return project.summary_of(sel)
    summ = dict(waiting=f"choose the classes of {src.name} to keep")
    project.set_status(j, "waiting", summ)
    log(f"[select] {src.name} has finished: waiting for your choice of classes")
    return summ


def selection_figures(project: Project, job, kept: dict | None = None) -> list[str]:
    """kept.png and rejected.png of a Select job of 2D classes: each set of class images on its own, largest first.
    kept: the continuous Class2D's round the selection was made on, already read (live_round) - drawn as read,
    whatever happened to its file since."""
    job = project.job(job)
    c = project.job(job.params["source"])
    if "classes" not in job.params:
        return []
    snap = kept if kept is not None and kept["images"] is not None else \
        live_classes(c, job.params.get("source_round")) if job.params.get("source_round") else None
    rec = lastiter.class2d_record(c) if snap is None else None
    if snap is not None:                          # (a continuous Class2D: the round chosen on, not the one being written)
        imgs = snap["images"]
        pops = np.bincount(snap["cls"][snap["cls"] >= 0], minlength=len(imgs))
    else:
        if rec is not None:                       # a stopped Class2D's last kept iteration (select_classes)
            cm, cls = rec["paths"]["classes"], lastiter.particles(rec)["cls"]
        else:
            cm, cls = c.find("classes.mrcs"), None
        if not cm:
            return []
        imgs = read_mrc(cm)[0]
        if cls is None:
            cls = project.table(c, "particles").read(["cls"])["cls"]
        cls = np.asarray(cls).astype(np.int64)
        pops = np.bincount(cls[cls >= 0], minlength=len(imgs))
    out = []
    left_out = job.params.get("rejected_of")      # this job's own classes are the ones its selection left out
    heads = (f"Classes rejected by {project.job(left_out).name}", f"Classes selected by {project.job(left_out).name}") \
        if left_out else ("Selected classes", "Rejected classes")
    for name, head, ks in (("kept.png", heads[0], job.params["classes"]),
                           ("rejected.png", heads[1], job.params.get("rejected_classes", []))):
        ks = [k for k in ks if k <= len(imgs)]
        if ks:
            n = int(pops[np.asarray(ks) - 1].sum())
            _selection_figure(job.out(name), imgs, pops, ks, head,
                              f"{len(ks)} classes, {n:,} particles ({100 * n / max(1, pops.sum()):.0f}%) of {c.name}")
            out.append(job.out(name))
    return out[::-1] if left_out else out


def _selection_figure(path, imgs, pops, classes, head, sub, ncol=10):
    from .plotstyle import themed
    themed(_draw_selection)(path, imgs, pops, classes, head, sub, ncol)


def _draw_selection(path, imgs, pops, classes, head, sub, ncol):
    """These classes' images by population, each titled with its number and particle count."""
    from .plotstyle import GRAY, T, norm_img, plt, title
    order = sorted((k - 1 for k in classes), key=lambda k: -pops[k])
    ncol = min(ncol, len(order))
    nrow = (len(order) + ncol - 1) // ncol
    H = nrow * 1.45 + 0.8
    fig, axs = plt.subplots(nrow, ncol, figsize=(max(ncol, 4) * 1.3, H), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.8 / H, bottom=0.01, wspace=0.08, hspace=0.3)
    for a in axs.ravel():
        a.axis("off")
    for a, k in zip(axs.ravel(), order):
        a.imshow(norm_img(imgs[k], 1, 99), cmap=GRAY)
        a.set_title(f"{k + 1} · {pops[k]:,}", fontsize=7.5, fontweight="normal", color=T.ink, loc="center")
    title(fig, head, sub)
    fig.savefig(path)
    plt.close(fig)
