# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HeteroRefine job: settings, helical classes, the focus checks, decoy maps, run_hetero_refine. Moved from jobs.py;
celeris.jobs re-exports every name.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import gpu
from . import validation as vl
from .engine import release_cache
from .maputil import kgrid3
from .refinecore import RefineCore, engine_args, several_models_unsupported
from .jobspec import params_of, settings_of
from .project import CLASS_JOBS, Job, Project, has_classes, logged
from .jobs_sources import (
    _write_results, class_outputs, class_summary, filament_halves, iteration_columns, particle_source,
    posterior_hist, session_3d, unique_source
)
from .jobs_report import _scale_to_data, refinement_report, search_scale, search_scale_note
from .jobs_initial import _sharpen_job_maps, solvent_mask_summary, write_class_fsc
from .jobs_refine3d import (
    _helical_summary, _posed_particles, _reference_map, helical_poses, helix_jobs, load_mask, map_to_box, mask_jobs,
    search_limits_warnings, solvent_mask_arg
)


# ------------------------------------------------------------------------------------------- HeteroRefine
@dataclass
class HeteroRefineSettings(RefineCore):
    # the core settings the engine runs with one model only (refinecore.several_models_unsupported: density-modified
    # references, local regularisation, several poses per particle, the soft final iteration, noise per micrograph)
    # act in the per-class refinement after the classification (class_refine_iters); without it they are refused
    # when the job is made (hetero_refine_job). The Ewald correction: its sign test and per-class maps are not written.
    UNSUPPORTED: ClassVar[dict] = {"ewald": "not with several classes"}
    VERSION: ClassVar[int] = 7      # 2: search_new (older jobs: off, as they ran - migrate)
                                    # 6: start (older jobs: "references", as they ran)
                                    # 3: min_step_deg "auto" (older jobs without it: 0.5, as they ran)
                                    # 4: particle_weights (older jobs: off, as they ran)
                                    # 5: particle_weights_from_a 8 -> 4 A (older jobs: 8, as they were made)
                                    # 7: within-half ref_denmod (refdenmod: the estimator that combined each half against the other is gone; jobs made
                                    # before run the within-half one and say so in their summary, ref_denmod_note)
    class_refine_iters: int = 0     # after the classification: each class (not a decoy, at least CLASS_REFINE_MIN
                                    # particles) refined alone for this many iterations from its own poses and half
                                    # maps, at its own resolution (in the classification every class aligns at the worst
                                    # class's) and with every one-model core setting. 0: off. Not with soft classes or
                                    # helical classes
    particle_scale: bool = False    # off here: with decoy classes the scale let them take the real class's particles
                                    # (HCN1 39k, references map + 2 decoys, one run: real class 31.6k -> 9.2k)
    subpixel: bool = False          # off here: no gain measured per class (HCN1 with 2 decoys: 31.5k, 6.4 A either way -
                                    # the classes align at the worst class's resolution, ~20 A there)
    references: tuple = ()          # maps, one per class: job numbers ("12") or "job:class" ("25:2" = InitialModel
                                    # model 2, "30:3" = HeteroRefine class 3); a reference can be given several times;
                                    # "decoy": a junk class (a decoy reference) - the first map with
                                    # its phases randomised beyond decoy_res_a (its size and power, no structure), so
                                    # particles that fit no structure gather there; use with global_search. Which
                                    # class ends up clean is decided by the data, not by the reference it started
                                    # from: judge the classes by their maps and resolution. On a data set of
                                    # 153k unselected particles, references (ab initio map, decoy, decoy) gathered most of
                                    # the particles that fit the map (MapScore) in one class; three copies of the map
                                    # instead spread them over all three classes.
                                    # "lattice" (helical classification): a cylinder carrying that class's helical
                                    # lattice (its helical_rise_a / helical_twist_deg; no map needed)
    sym: str = "C1"                 # point-group symmetry, the user's choice
    n_iter: int = 12                # iterations
    res_start_a: float = 20.0       # first alignment / comparison resolution
    global_search: bool = True      # first iteration: every class searches all orientations (references in their own
                                    # frames, e.g. separate ab initio runs); off: all start from the poses' orientation.
                                    # Without poses (2D-selected particles) required: every particle searches all
                                    # orientations and shifts (up to a tenth of the particle diameter from the
                                    # extraction centre) against every reference, and starts in the class it fits best
    global_res_a: float = 15.0      # resolution of that search (A)
    search_new: bool = False        # particles of the particles job without any pose in the poses job join (zero pose
                                    # and shift; the global search gives them their poses: needs global_search), as
                                    # Refine3D's. Set True when made on an InitialModel that drew max_particles of its
                                    # input at random, unless given (jobinputs.make_drawn / apply); limited as
                                    # Refine3D's (jobinputs.model_input_scope)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Version 1 jobs had no search_new: their particles without a pose were left out. Before version 3
        min_step_deg was a number (0.5 by default)."""
        params = dict(params)
        if from_version < 2:
            params.setdefault("search_new", False)
        if from_version < 3:
            params.setdefault("min_step_deg", 0.5)
        if from_version < 4:
            params.setdefault("particle_weights", False)
        if from_version < 5 and params.get("particle_weights"):   # (only a job with weights on uses it)
            params.setdefault("particle_weights_from_a", 8.0)
        if from_version < 6:
            params.setdefault("start", "references")
            params.setdefault("class_prior", False)
            params.setdefault("class_diff", False)
            params.setdefault("final_classes", False)
        return params
    limit_tilt_deg: float = 0.0     # view directions searched, as Refine3D's (0: the whole sphere;
                                    # X > 0 side views, tilt X - 180 - X, X < 0 top and bottom views), in each class's
                                    # frame, a pose inside when any symmetry copy is; starting poses outside move to the
                                    # nearest edge
    drop_frac: float = 0.0          # share of worst-fitting particles left out of each reconstruction
    soft: bool = False              # soft: every particle in every class, weighted by its probability;
                                    # hard: in its best class only (each particle's probabilities are written either way)
    mask: str = "auto"              # solvent mask during refinement, per class: "auto" (dynamic: from each class's map
                                    # every iteration below 15 A), "static" (once from each reference), "none" (the
                                    # particle sphere only; each class's reported resolution then from a solvent
                                    # mask made from its final map), or a MaskCreate job / .mrc path (one mask for
                                    # every class)
    mask_tighten: str = "off"       # with mask "auto": how each class's dynamic mask follows its resolution (as Refine3D's;
                                    # masking.tighten_settings: off / edges / peak / peak_edges)
    focus_mask: str = ""            # focused classification: a MaskCreate job / .mrc path of the region whose states are
                                    # classified. Outside it every class's reference is the classes' mean (weighted by
                                    # their particles), so the classes compete for a particle only inside it while each
                                    # particle is still aligned on the whole map (mask stays the alignment mask). Use with
                                    # global_search off and references from a focused Class3D ("job:class"); prior_deg /
                                    # prior_a keep the poses near the consensus, relax_sym (the user's symmetry) lets a
                                    # class take another copy of the pose. Empty: the whole map
    rescue_iters: tuple = ()        # with focus_mask: iterations (1-based) that search the worst-fitting rescue_frac of
                                    # the particles again over all orientations and a wide shift range against their
                                    # class's reference (Refine3D's rescue); a pose that fits clearly better after
                                    # polishing replaces the old one in every class (the classes share the map outside
                                    # the mask). Empty: off
    rescue_frac: float = 1.0        # ... share of the worst-fitting particles each rescue searches
    seed: int = 0                   # random seed (noise added to repeated references)
    start: str = "auto"             # where the classes start: "references" (the maps given, low-passed to res_start_a);
                                    # "classes" (a 3D classification at the poses - Class3D's start and E-step at
                                    # start_res_a - gives each class its map and particles; the references only set K;
                                    # no global search, the refinement from start_res_a; needs poses); "auto": "classes"
                                    # when every reference is the same map and the poses come from a job, "references"
                                    # without poses (K copies of one map differ
                                    # by noise only: the first E-step split the heterogeneity benchmark's mixtures by
                                    # noise, ARI 0.000 - 0.006), else "references"
    class_prior: bool = True        # with start classes: each particle's class by its fit plus the log of the classes'
                                    # shares (their populations as the prior, as Class3D's E-step); off (and with the
                                    # references as given): by the fit alone, which lets a small class gather particles
                                    # that fit no class well
    final_classes: bool = True      # with start classes: at the end the start classification's classes, maps, halves
                                    # and FSCs with the input poses (HETERO_FINAL_CHOICE: the refined poses' Class3D
                                    # partition chosen by held-out fit: research only).
                                    # Not with helical classes, a focus mask, soft, drop_frac, a view limit or a set mask;
                                    # without poses there are no start classes, so it does not apply
    class_diff: bool = False        # each class's reference = the classes' mean + its difference from the mean filtered by
                                    # that difference's own half-set FSC (Class3D's diff_filter); off: the classes' half
                                    # maps (not FSC-weighted with several classes)
    start_res_a: float = 8.0        # ... the start classification's E-step resolution (A), also the refinement's first
                                    # alignment resolution
    decoy_res_a: float = 30.0       # "decoy" references keep the first reference only to this resolution (A)
    check_halves: bool = True       # say whether the class differences are in the data: each gold-standard half set is
                                    # classified by its own references only, so the class maps' differences from their
                                    # mean, correlated between the halves beyond the start resolution, are ~0 for a split
                                    # of one population by noise and well above it for a real one (no extra run). With
                                    # final_classes: Class3D's check - each half set classified again on its own at
                                    # start_res_a (two more classifications)

    # ---- helical classification (filament segments; docs/guide-helical.md): every class its own screw symmetry
    helix: int = 0                  # a HelicalSymmetry (or older HelicalIndex / Scan / Search) job whose chosen
                                    # helical symmetry fills the helical rise, twist and point group below for every class (the `helix` input; 0: none)
    helical_rise_a: tuple = ()      # rise per subunit (A), one per class (one value: every class); empty / 0: not
                                    # helical. The maps' z axis is the helical axis (references from helical refinements,
                                    # Helical symmetry search or helical Class3D are). The user's choice: never applied unless the user states it
    helical_twist_deg: tuple = ()   # ... twist per subunit (deg; > 0 right-handed), one per class
    helical_sym: tuple = ()         # ... point group about the axis per class (Cn, Dn; empty: C1)
    helical_outer_a: tuple = ()     # ... filament diameter (A) per class for its cylinder masks (0 / empty: the Pick
                                    # job's filament width)
    helical_z_percentage: float = 0.3   # ... central part of the box the symmetry is imposed from
    helical_search: bool = False    # ... refine each class's rise and twist every iteration (each half on its own), within
                                    # its start -3 / +3 % and -3 / +3 deg (helical.BOUND_RISE_FRAC / BOUND_TWIST_DEG)
    helical_tilt_range_deg: float = 15.0    # ... tilt within 90 +- this
    helical_psi_range_deg: float = 10.0     # ... the filament's direction within this of its traced direction
    helical_shift_a: float = 5.0    # ... shift across the axis within this of the start (A)
    helical_classes: str = "filament"   # ... the unit that gets a class: "filament" (all its segments together: their
                                    # evidence summed, so a filament is one polymorph), "window" (a stretch of
                                    # helical_class_window_a along the filament: it may change class along its length)
                                    # or "segment" (each on its own). Synthetic two-twist mixture at noise 4: segment
                                    # 0.956 of segments right, filament 1.000 (and the maps 0.67 / 0.76 -> 0.74 / 0.86
                                    # FSC to the truth)
    helical_class_window_a: float = 0.0    # ... window length (A) for helical_classes "window"
    helical_lock_iters: int = 8     # ... with "lattice" references: the first iterations both halves of each class
                                    # align to their mean at 12 A (as Refine3D's helical_lock_iters; a lattice of round
                                    # blobs has no polarity, and without the join each half chose its own: synthetic
                                    # two-twist set, both classes right but each class's halves 27 A apart); 0: never


CLASS_REFINE_MIN = 2000     # HeteroRefine class_refine_iters: classes with fewer particles (or a half set under a quarter
#                             of it) keep the classification's map


def check_hetero_refine(s) -> None:
    """HeteroRefine's settings-only refusals that need no references (hetero_refine_job; an edit in place)."""
    from .jobs_refine3d import regulariser_refusal
    regulariser_refusal(s)
    if not float(getattr(s, "start_res_a", 8.0) or 0) > 0:
        raise ValueError("start_res_a: the start classification's resolution (A), above 0")
    if (float(s.prior_deg or 0) > 0 or float(s.prior_a or 0) > 0) and s.global_search:
        raise ValueError("prior_deg / prior_a keep each pose near its starting pose: set global_search off")
    if str(s.focus_mask or "").strip() and any(float(x or 0) > 0 for x in (s.helical_rise_a or ())):
        raise ValueError("focus_mask: not with helical classes")
    if any(float(x or 0) > 0 for x in (s.helical_rise_a or ())):
        from .jobs_refine3d import helical_mask_refusal
        helical_mask_refusal(s.mask)
    if tuple(s.rescue_iters or ()) and not str(s.focus_mask or "").strip():
        raise ValueError("rescue_iters: with focus_mask only (outside the focus mask the classes share one map, so a "
                         "pose found against one class holds for all)")


def hetero_refine_job(project: Project, particles, poses, s: HeteroRefineSettings, label: str = "") -> Job:
    """Multi-model refinement (heterogeneous refinement, Punjani et al. 2017; RELION's 3D classification with alignment): particles are split among K
    reference maps, each class refined with its own poses, half maps and FSC. particles: an Extract / Polish / Select
    job; poses: the job whose orientations and shifts start it (InitialModel, Refine3D, HeteroRefine), or none - every
    particle's orientation, shift and class then come from the global search against the references (global_search
    on), as in a heterogeneous refinement of 2D-selected particles."""
    if len(s.references) < 2:
        raise ValueError("multi-model refinement needs at least two reference maps")
    alone = {k: getattr(s, k) for k in several_models_unsupported()
             if getattr(s, k) != HeteroRefineSettings.__dataclass_fields__[k].default}
    if alone and int(s.class_refine_iters) <= 0:
        raise ValueError(f"{', '.join(sorted(alone))}: the engine runs these with one model only - they act in the "
                         "per-class refinement after the classification: set class_refine_iters above 0")
    if int(s.class_refine_iters) > 0 and (s.soft or any(float(x or 0) > 0 for x in (s.helical_rise_a or ()))):
        raise ValueError("class_refine_iters: not with soft classes or helical classes")
    check_hetero_refine(s)
    from .viewlimit import check_settings
    from .masking import tighten_mode
    check_settings(s)
    tighten_mode(getattr(s, "mask_tighten", "off"))
    hel = hetero_helical(s)
    if hel and any(str(r) == "lattice" for r in s.references) and s.helical_lock_iters >= s.n_iter:
        raise ValueError(f"helical_lock_iters ({s.helical_lock_iters}) must be below n_iter ({s.n_iter}): the half sets "
                         f"would end joined")
    if s.search_new and (not s.global_search or hel):
        raise ValueError("search_new: particles without a pose get theirs from the first iteration's global search - "
                         "turn global_search on (not with helical classes)")
    if poses in (None, "", 0, "none") and not hel and not s.global_search:
        raise ValueError("multi-model refinement without poses: every particle's orientation is found by the global "
                         "search against the references - turn global_search on (or give poses)")
    p = project.job(particles)
    q = None if poses in (None, "", 0, "none") else project.job(poses)
    # its global search at max(global_res_a, 0.75 res_start_a): without poses, or global_search on unless the classes
    # start from a 3D classification at the poses (no search; with search_new the new particles make the start
    # "references" when they are loaded)
    if (q is None or s.global_search) and (hel or s.search_new or hetero_start(s, q, hel, None) != "classes"):
        from .refinecore import particles_box_a, search_res_refusal
        box_a = particles_box_a(project, particles)
        why = (search_res_refusal(box_a, s.global_res_a, "global_res_a")
               or search_res_refusal(box_a, 0.75 * s.res_start_a, "res_start_a", 0.75))
        if why:
            raise ValueError(why)
    special = ("decoy", "lattice")
    if any(str(r) == "lattice" for r in s.references) and not hel:
        raise ValueError("\"lattice\" references need the classes' helical rise and twist")
    refs = [project.job(str(r).split(":")[0]) for r in s.references if str(r) not in special]
    if not refs and any(str(r) == "decoy" for r in s.references):
        raise ValueError("multi-model refinement needs at least one map among the references (decoys are made from it)")
    hetero_start(s, q, hel, None)       # (start and res_start_a: refused when the job is made, not after loading)
    head = [p] + ([q] if q is not None else [])
    ins = head + [r for i, r in enumerate(refs) if r.id not in [x.id for x in head + refs[:i]]]
    ins += [m for m in mask_jobs(project, s.mask) + mask_jobs(project, s.focus_mask) + helix_jobs(project, s.helix)
            if m.id not in [x.id for x in ins]]
    return project.new_job("HeteroRefine", dict(params_of(s), references=[str(r) for r in s.references], particles=p.id,
                                                poses=q.id if q is not None else None), ins,
                           label or f"K{len(s.references)}{'_hel' if hel else ''}_on{p.id:03d}")


HETERO_START_POWER = None      # (research) HeteroRefine start maps: None - scaled to one amplitude at res_start_a - 2 x
                               # res_start_a; "shells" - then each map's amplitude matched to the first's shell by
                               # shell to the finer of global_res_a / res_start_a (no map wins the first assignment by
                               # having less power in the search band)
HETERO_NOPOSE_GLOBAL_AT = tuple(int(x) for x in os.environ.get("CELERIS_HETERO_NOPOSE_GLOBAL_AT", "").split(",")
                                if x.strip())
                               # (research) HeteroRefine without poses: iterations (1-based, from 2) at which every class
                               # searches all orientations again (abinitio.refine_particles global_at with several
                               # models); empty: the first search only (the default: iterations 2 and 3 changed the
                               # ARI by +0.010 / +0.001 on two synthetic 40k mixtures and 0.38 -> 0.34 on EMPIAR-10076,
                               # docs/wiki/class3d.md)
HETERO_FINAL_CHOICE = None     # (research) HeteroRefine final_classes: None / "input" - the start classification with the
                               # input poses (default); "score" - the partition with the better held-out fit at the
                               # input poses (the refined poses' Class3D partition or the start's, both scored alike);
                               # "refined" - the refined poses' partition


def hetero_start(s, poses_job, hspec, loaded) -> str:
    """HeteroRefine's start: "classes" (a 3D classification at the poses) or "references" (the start setting; auto:
    classes when every reference is the same map, the poses come from a job, not helical, no focus mask and no
    particle without a pose)."""
    st = str(getattr(s, "start", "references") or "references")
    if st not in ("auto", "classes", "references"):
        raise ValueError(f"start {st!r}: auto, classes or references")
    refs = [str(r) for r in s.references]
    can = (poses_job is not None and not hspec and not str(s.focus_mask or "").strip()
           and not any(r in ("decoy", "lattice") for r in refs)
           and not (loaded is not None and bool(np.asarray(loaded.new).any())))
    if st == "classes" and not can:
        raise ValueError("start classes: needs poses from a job, no helical classes, no focus mask and no decoy / lattice "
                         "references")
    out = ("classes" if can and len(set(refs)) == 1 else "references") if st == "auto" else st
    if out == "classes" and float(getattr(s, "res_start_a", 20.0)) != 20.0:
        # (a set value is never dropped: with start classes the refinement begins at start_res_a)
        raise ValueError(f"res_start_a {float(s.res_start_a):g}: not used when the classes start from a 3D "
                         f"classification at the poses (start {st}); set start_res_a instead, or start references")
    return out


def final_classes_blockers(s) -> list:
    """Settings the final classification cannot honour (it reconstructs every particle, at the input or refined poses,
    with its own masks): with any of them final_classes is not applied and the refinement's classes are kept."""
    out = []
    if float(getattr(s, "drop_frac", 0.0) or 0.0) > 0:
        out.append("drop_frac")
    if any(float(getattr(s, k_, 0.0) or 0.0) for k_ in ("limit_tilt_deg", "limit_tilt_min_deg", "limit_tilt_max_deg")):
        out.append("limit_tilt")
    if str(getattr(s, "mask", "auto") or "auto").strip() not in ("auto", ""):
        out.append(f"mask {s.mask}")
    return out


_BLOCKER_WORDS = {"drop_frac": "Discard worst-fitting fraction above 0",
                  "limit_tilt": "a view limit (Limit the views searched)"}


def final_classes_warning(blockers: list) -> str:
    """The summary warning of a HeteroRefine whose "Keep the start classes at the end" was not applied
    (final_classes_blockers' names, in the form's words)."""
    words = [_BLOCKER_WORDS.get(b, f"a set mask ({b[5:]})" if b.startswith("mask ") else b) for b in blockers]
    return (f"Keep the start classes at the end was on but not applied: the final classification cannot honour "
            f"{' or '.join(words)}. The classes, maps and half maps are the refinement's own; leave those settings "
            f"at their defaults to keep the start classes")


def hetero_helical(s) -> list | None:
    """Per class (rise, twist, point group, outer diameter) of a helical HeteroRefine (one value given: every class),
    or None (not helical). Never filled in from the data: the user's choice."""
    K = len(s.references)

    def per(v, name, kind, default=None):
        v = [x for x in (v if isinstance(v, (tuple, list)) else (v,)) if str(x).strip() != ""]
        if not v:
            return [default] * K
        if len(v) == 1:
            v = list(v) * K
        if len(v) != K:
            raise ValueError(f"{name}: one value, or one per class ({K}), not {len(v)}")
        return [kind(x) for x in v]
    rise = per(s.helical_rise_a, "helical_rise_a", float, 0.0)
    if not any(r > 0 for r in rise):
        if any(str(x).strip() for x in tuple(s.helical_twist_deg) + tuple(s.helical_sym)):
            raise ValueError("helical settings are set but the helical rise is 0: give helical_rise_a per class")
        return None
    if not all(r > 0 for r in rise):
        raise ValueError("helical classification: every class needs a rise > 0 (helical_rise_a)")
    twist = per(s.helical_twist_deg, "helical_twist_deg", float, None)
    if any(w is None for w in twist):
        raise ValueError("helical classification: give helical_twist_deg (one value, or one per class)")
    sym = per(s.helical_sym, "helical_sym", lambda x: str(x).upper(), "C1")
    outer = per(s.helical_outer_a, "helical_outer_a", float, 0.0)
    from .helical import parse_point_group
    for g in sym:
        parse_point_group(g)
    if s.helical_classes not in ("filament", "window", "segment"):
        raise ValueError(f"helical_classes {s.helical_classes!r}: filament, window or segment")
    if s.helical_classes == "window" and not s.helical_class_window_a > 0:
        raise ValueError("helical_classes window needs helical_class_window_a > 0 (A)")
    if s.sym.upper() != "C1":
        raise ValueError("helical classification: the point group about the axis is helical_sym (sym stays C1)")
    return [dict(rise_a=r, twist_deg=w, sym=g, outer_a=o) for r, w, g, o in zip(rise, twist, sym, outer)]


def segment_overlap(src, img, box_a: float) -> float:
    """Segments per box length along a filament (box / the median step between neighbouring segments of one filament):
    how many segments share each piece of filament. 1 for particles without a track."""
    parts = src.parts
    if "rlnHelicalTrackLengthAngst" not in parts or "rlnHelicalTubeID" not in parts:
        return 1.0
    img = np.asarray(img, np.int64)
    tr = parts["rlnHelicalTrackLengthAngst"].to_numpy(np.float64)[img]
    key = parts["celMovie"].to_numpy(np.int64)[img] * 100000 + parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]
    o = np.lexsort((tr, key))
    d = np.diff(tr[o])
    same = (np.diff(key[o]) == 0) & (d > 0)
    if not same.any():
        return 1.0
    return float(max(1.0, box_a / float(np.median(d[same]))))


START_SEARCH_RES_A = 30.0     # first resolution of a searched helical start (jobs_refine3d.START_SEARCH)


def _hetero_helical_setup(project: Project, pj: Job, src, img, clf, s, hspec: list, poses, log=print,
                          poses_helical: bool | None = None, poses_from: str = ""):
    """A helical HeteroRefine's HelicalRefine per class (its rise / twist / point group / diameter; the segments' psi
    priors, filaments and track shared), the summary's helical record, and the starting orientations: the poses' (a
    helical refinement: in the helical frame; poses of a job without a helical record, poses_helical False: tilt and
    psi kept, rot random and searched within the priors - jobs_refine3d.START_SEARCH) or, without poses, every
    segment at its psi prior, tilt 90, a random rot (searched within the priors in the first iterations)."""
    from . import helical as hx
    from .abinitio import euler_to_matrix
    parts, img = src.parts, np.asarray(img, np.int64)
    if "rlnAnglePsiPrior" not in parts:
        raise ValueError("helical classification needs filament segments (psi priors: a filament Pick job, or imported "
                         "helical segments)")
    pp = parts["rlnAnglePsiPrior"].to_numpy(np.float64)[img]
    fil = None
    if "rlnHelicalTubeID" in parts:
        key = np.stack([parts["celMovie"].to_numpy(np.int64)[img], parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]], 1)
        fil = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
    tr = parts["rlnHelicalTrackLengthAngst"].to_numpy(np.float64)[img] if "rlnHelicalTrackLengthAngst" in parts else None
    if s.helical_classes == "window":
        problem = hx.window_track_problem(tr, float(s.helical_class_window_a))
        if problem:
            raise ValueError(problem)
    pick = project.ancestor(pj, ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "TemplateMatch", "FilamentPick",
                                 "FilamentNet"))
    width = float(pick.params.get("filament_width_a") or 0) if pick is not None else 0.0
    width = width or float(clf.p.diameter_a)
    ov = segment_overlap(src, img, clf.box_a)
    lattice = [str(r) == "lattice" for r in s.references]
    hels = [hx.HelicalRefine(h["rise_a"], h["twist_deg"], h["sym"], s.helical_z_percentage, 0.5 * (h["outer_a"] or width),
                             0.0, s.helical_tilt_range_deg, s.helical_psi_range_deg, s.helical_shift_a, s.helical_search,
                             psi_prior=pp, filament=fil, track=tr, class_unit=s.helical_classes,
                             class_window_a=float(s.helical_class_window_a), class_overlap=ov,
                             lock_iters=int(s.helical_lock_iters) if any(lattice) else 0)
            for h in hspec]
    info = dict(classes=[dict(given=dict(rise_a=h["rise_a"], twist_deg=h["twist_deg"]), sym=h["sym"],
                              outer_diameter_a=round(2 * hl.outer_a, 1)) for h, hl in zip(hspec, hels)],
                unit=s.helical_classes, window_a=float(s.helical_class_window_a) or None, overlap=round(ov, 2),
                z_percentage=s.helical_z_percentage, search=bool(s.helical_search),
                filaments=None if fil is None else int(fil.max()) + 1)
    if fil is None and s.helical_classes != "segment":
        log("[hetero] the segments carry no filament ids: classes per segment")
        for h in hels:
            h.class_unit = "segment"
        info["unit"] = "segment"
    n = len(img)
    if poses is not None:
        A0 = euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                             torch.as_tensor(poses["psi"])).float()
        if poses_helical is False:  # (jobs_refine3d.START_SEARCH: rot searched within the priors, tilt / psi kept)
            g = torch.Generator().manual_seed(int(s.seed) + 5)
            A0 = A0 @ hx._rz(torch.rand(n, generator=g) * 360.0)
            for h in hels:
                h.scan_start = True
            info["start_poses"] = "searched"
            info["start_search"] = dict(iterations=[1, 2], poses_from=poses_from,
                                        reason=f"the poses of {poses_from} carry no helical record: their rot and shift "
                                        f"along the axis are not in register with the stated screws",
                                        kept="tilt, psi and the shift across the axis")
            log(f"[hetero] the poses of {poses_from} carry no helical record (not a helical refinement's): tilt, psi "
                f"and the shift across the axis are kept, rot and the shift along the axis are searched within the "
                f"priors in iterations 1, 2")
    else:
        g = torch.Generator().manual_seed(int(s.seed) + 5)
        A0 = euler_to_matrix(torch.rand(n, generator=g) * 360.0, torch.full((n,), 90.0), torch.as_tensor(pp).float())
    log(f"[hetero] helical classification: {len(hels)} classes, per {info['unit']}"
        + (f" ({info['filaments']} filaments, {ov:.1f} segments per box length)" if fil is not None else "")
        + ("" if poses is not None else "; no poses: every segment searched within the priors"))
    return hels, info, A0


def focus_split_warnings(repro, split_ok) -> list:
    """The job warnings of a focused HeteroRefine's split verdict (summary split_reproduced), plain first words because
    the mode can split even one state: not reproduced -> the split may be noise;
    not measured -> said so (the focused Class3D its references came from quoted as that job's own verdict on its own
    partition, never as this result's)."""
    from .class3d import REPRO_MIN
    if repro is None:
        return []
    if split_ok:
        return []
    if split_ok is False:
        rs_ = ", ".join(f"class {d_['cls']} {d_['r']:.2f}" for d_ in repro["pairs"])
        return [f"the split into classes may be noise: inside the focus mask the two half sets do not reproduce the "
                f"class differences (diagnostic half-set check, not a validation; each half's classes less that "
                f"half's own consensus, correlated over "
                f"{repro['band_a'][0]:g} - {repro['band_a'][1]:g} A: r = {rs_}; a real difference reads well above "
                f"{REPRO_MIN:g}, a split of one state by noise ~0). This mode splits even data with one state; do not "
                f"read these classes as states without other evidence - try fewer classes, or compare with a focused "
                f"Class3D's half-set check"]
    sc = repro.get("start_check")
    q_ = (f" (the focused Class3D its references came from, {sc['job']}, reproduced {sc['reproduced']} of "
          f"{sc['classes']} classes in its own half-set check: a verdict on its own partition, not on this result)"
          if sc else "")
    return [f"whether the split into classes is reproduced was not measured here (diagnostic half-set check: "
            f"{repro.get('note', 'no classes')}): it may be noise{q_} - do not read these classes as states without "
            f"other evidence"]


def _start_check_quote(project: Project, references) -> dict | None:
    """The half-set check a focused Class3D recorded about its own partition, when every reference is one of its
    classes ("job:class"): dict(job, reproduced, classes), quoted as that job's verdict only (never this result's:
    the refinement may not keep its partition, nor work on its particles)."""
    refs = [str(r) for r in references]
    jobs_ = {r.partition(":")[0] for r in refs}
    if len(refs) < 2 or any(":" not in r for r in refs) or len(jobs_) != 1:
        return None
    try:
        rj = project.job(next(iter(jobs_)))
        rp = (project.summary_of(rj.id) or {}).get("reproducibility") if rj.type == "Class3D" else None
    except Exception:  # noqa: BLE001 - an unreadable reference job: nothing to quote
        return None
    if not isinstance(rp, dict) or not rp.get("pairs"):
        return None
    return dict(job=rj.name, reproduced=int(rp.get("reproduced", 0)), classes=len(rp["pairs"]))


def focus_difference_r(halves: list, shares, focus: torch.Tensor, box_a: float, k_lo: float, k_hi: float,
                       margin_px: float = 2.0, exclude=()) -> dict:
    """Focused HeteroRefine's half-set check. Per class, each half's map minus the share-weighted mean of that half's
    classes (the classes in exclude - decoys - left out of the mean and of the pairs: a decoy's contrast with the real
    classes is common to every real class and would read as their reproduced difference) is cut to the shells
    k_lo .. k_hi FIRST (k_lo: beyond every shell compared with the references both halves shared,
    focus_shared_shell), then multiplied by the focus mask grown by margin_px with a soft edge, and correlated with the
    other half's (denominator sqrt(p1) sqrt(p2)). Masking first (class_difference_r) spreads a difference held below
    k_lo - one both halves inherit from the shared starts - into the band. Returns dict(pairs, reproduced, band_a) as class_difference_r."""
    from .class3d import REPRO_MIN
    ex_ = set(int(k) for k in exclude)
    live = [k for k, h in enumerate(halves) if h is not None and k not in ex_]
    out = dict(pairs=[], reproduced=0, band_a=[round(box_a / k_lo, 2), round(box_a / k_hi, 2)])
    if len(live) < 2:
        return out
    dev = focus.device
    b = focus.shape[0]
    kk = kgrid3(b, dev)
    band = ((kk >= k_lo) & (kk <= k_hi)).float()
    m_ = (focus.float() > 0.5).float()[None, None]
    r_ = int(math.ceil(margin_px))
    if r_ > 0:
        m_ = torch.nn.functional.max_pool3d(m_, 2 * r_ + 1, stride=1, padding=r_)
    m_ = m_[0, 0]
    g_ = torch.exp(-0.5 * (kk * (1.0 / b)) ** 2 * (2 * math.pi * max(margin_px, 1.0) / 2) ** 2)   # soft edge
    w_mask = torch.fft.irfftn(torch.fft.rfftn(m_) * g_, s=m_.shape).clamp(0, 1)
    w = np.asarray([float(shares[k]) for k in live])
    w = w / max(w.sum(), 1e-12)
    D = [[], []]
    for h in (0, 1):
        ms = [halves[k][h].to(dev).float() for k in live]
        mean = sum(wi * m for wi, m in zip(w, ms))
        D[h] = [torch.fft.irfftn(torch.fft.rfftn(m - mean) * band, s=m.shape) * w_mask for m in ms]
    for i, k in enumerate(live):
        a, c = D[0][i], D[1][i]
        nrm = ((a * a).sum().sqrt() * (c * c).sum().sqrt()).clamp_min(1e-30)
        out["pairs"].append(dict(cls=k + 1, r=round(float((a * c).sum() / nrm), 3), share=round(float(shares[k]), 4)))
    out["reproduced"] = sum(d["r"] >= REPRO_MIN for d in out["pairs"])
    return out


SYMMETRY_REGISTERED_NOTE = "not measured, symmetry registered between halves"
NO_OWN_ITERATION_NOTE = "not measured, no iteration after the shared start (each half not yet its own)"
def focus_check_skip(n_iterations: int, relax_kmax: float) -> dict | None:
    """Focused HeteroRefine's half-set check record when there is nothing to measure, else None: no alignment iteration
    after the shared start (n_iter 0: the half maps are the starting references, not each half's own - r 1.0 by
    construction), or a half-to-half symmetry registration (relax_sym: half 2's copy picked by the halves' agreement
    over every shell to the classes' resolution, no shell left that the halves did not share). No verdict either way."""
    if n_iterations < 1:
        return dict(pairs=[], reproduced=0, band_a=[], no_band=True, note=NO_OWN_ITERATION_NOTE)
    if relax_kmax:
        return dict(pairs=[], reproduced=0, band_a=[], no_band=True, symmetry_registered=True,
                    note=SYMMETRY_REGISTERED_NOTE)
    return None


FOCUS_CHECK_MARGIN_SHELLS = 2.0   # focused check: its band starts this many shells beyond the last shell compared with
                                  # the references both halves shared (focus_shared_shell) - interpolation's reach
FOCUS_CHECK_FINEST_PX = 2.1       # ... and ends at the classes' median resolution, never finer than 2.1 px
FOCUS_CHECK_MIN_SHELLS = 3        # fewer shells than this: no band (not measured)


def focus_shared_shell(box_a: float, b: int, res_start_a: float, align_factor: float = 1.0,
                       global_res_a: float | None = None, registration_shell: float = 0.0) -> float:
    """The last shell at which the two half sets' results could share anything but the data: the first iteration's
    alignment against the shared starts at res_start_a (refine_particles: validation.align_shell, or 1.15 x
    align_factor x box / res + 3 with another alignment factor); a global search against the starts at global_res_a
    (abinitio.global_search scores shells up to box / res_a, whatever the alignment factor); and the shells the
    half-to-half symmetry registration compared (registration_shell: refine_particles.last_relax_kmax - it picks the
    copy under which the halves agree best, an agreement the check would then count). Later local searches and the
    rescues (refine_particles runs them from the second iteration on) compare with each half's own maps."""
    from .validation import align_shell
    k = align_shell(box_a, res_start_a, b) if align_factor == 1.0 else \
        min(b / 2 - 1, 1.15 * align_factor * box_a / res_start_a + 3)
    if global_res_a:
        k = max(k, box_a / float(global_res_a))
    return float(max(k, float(registration_shell or 0.0)))


def focus_check_band(box_a: float, b: int, k_shared: float, class_res) -> tuple:
    """(k_lo, k_hi) in shells of focused HeteroRefine's half-set check - from FOCUS_CHECK_MARGIN_SHELLS beyond
    k_shared (focus_shared_shell) to the classes' median resolution, never finer than FOCUS_CHECK_FINEST_PX - or None
    when fewer than FOCUS_CHECK_MIN_SHELLS."""
    k_lo = k_shared + FOCUS_CHECK_MARGIN_SHELLS
    res = [float(r) for r in class_res if r == r]
    k_hi = min(b / FOCUS_CHECK_FINEST_PX, box_a / float(np.median(res)) if res else b / FOCUS_CHECK_FINEST_PX)
    return (k_lo, k_hi) if k_hi - k_lo >= FOCUS_CHECK_MIN_SHELLS else None


def focus_split_verdict(repro, particles, min_k: int, decoys=()) -> bool | None:
    """Focused HeteroRefine's summary split_reproduced: None (not measured) without a check, without pairs (no band,
    or fewer than two classes kept), or when any class but a decoy ended with fewer than min_k particles (a collapsed
    split is not the split asked for; its note added to repro); else whether at least min(2, pairs) classes reproduced.
    particles: per class (1-based class k at index k - 1)."""
    if repro is None or not repro.get("pairs") or repro.get("symmetry_registered"):
        return None
    low = [k + 1 for k, n_ in enumerate(particles) if k + 1 not in set(decoys) and n_ < min_k]
    if low:
        repro["note"] = (f"not measured: class{'es' if len(low) > 1 else ''} {', '.join(map(str, low))} ended with "
                         f"fewer than {min_k} particles (the split collapsed)")
        return None
    return bool(repro["reproduced"] >= min(2, len(repro["pairs"])))


FOCUS_CHECK_COARSE_A = 20.0   # HeteroRefine focused mode: the coarse end of the half-set check's diagnostic band (the
                              # verdict uses only the band beyond res_start_a, which the halves did not share)


def repro_band_hi(lo_a: float, apix: float, class_res, decoys=()) -> float:
    """The fine end (A) of HeteroRefine's half-set check band, which starts at lo_a (the resolution the halves shared):
    to the classes' median resolution (decoy classes left out when others are there), at most 0.6 lo_a, never past
    2.5 px; lo_a itself (not measured) when the classes hold nothing finer than ~0.85 lo_a. A band
    of 0.6 lo_a whatever the classes' resolution fails: classes at 20-28 A with the default 20 A start were
    compared over 20-12 A, where they hold only noise (r ~ 0: 'not reproduced', 'try fewer classes', for a real
    particle / junk object / noise mixture its decoys separated cleanly)."""
    res = [float(r) for k, r in enumerate(class_res) if r == r and k + 1 not in set(decoys)]
    if not res:
        res = [float(r) for r in class_res if r == r]
    med = float(np.median(res)) if res else 0.6 * lo_a
    if med > 0.85 * lo_a:           # the classes' own resolution: no band left beyond what the halves shared
        return lo_a
    hi = max(2.5 * apix, min(0.6 * lo_a, med))
    return lo_a if hi > 0.85 * lo_a else hi      # (Nyquist: no band either)


def class_difference_r(halves: list, shares, mask: torch.Tensor, box_a: float, lo_a: float, hi_a: float,
                       exclude=()) -> dict:
    """Do the class differences come back from both gold-standard half sets? halves: per class (half 1, half 2) maps
    (or None: a retired class), each half's classes made from that half's particles against that half's references
    only (HeteroRefine; refine_particles keeps them apart). Each class's map minus the share-weighted mean of its half's
    classes, correlated with the other half's in the mask over the band lo_a .. hi_a (A; lo_a: the start's resolution
    or the finest one the halves shared - below it the starting references hold the differences, not the data).
    exclude: classes (0-based) left out of the mean and of the pairs - decoys, as focus_difference_r: a decoy's contrast
    with the real classes is common to every real class and read as their reproduced difference.
    Returns dict(pairs: per class r and share, reproduced: classes with r >= class3d.REPRO_MIN, band_a)."""
    from .class3d import REPRO_MIN
    ex_ = set(int(k) for k in exclude)
    live = [k for k, h in enumerate(halves) if h is not None and k not in ex_]
    out = dict(pairs=[], reproduced=0, band_a=[round(lo_a, 2), round(hi_a, 2)])
    if len(live) < 2:
        return out
    dev = mask.device
    b = mask.shape[0]
    kk = kgrid3(b, dev)
    band = ((kk >= box_a / lo_a) & (kk <= box_a / hi_a)).float()
    band[..., 0] *= 0.5 ** 0.5           # (applied to both factors: the kx = 0 column counts once, the others twice)
    w = np.asarray([float(shares[k]) for k in live])
    w = w / max(w.sum(), 1e-12)
    D = [[], []]
    for h in (0, 1):
        ms = [halves[k][h].to(dev).float() * mask for k in live]
        mean = sum(wi * m for wi, m in zip(w, ms))
        D[h] = [torch.fft.rfftn(m - mean) * band for m in ms]
    for i, k in enumerate(live):
        a, c = D[0][i], D[1][i]
        nrm = ((a.abs() ** 2).sum().sqrt() * (c.abs() ** 2).sum().sqrt()).clamp_min(1e-30)
        out["pairs"].append(dict(cls=k + 1, r=round(float((a.conj() * c).real.sum() / nrm), 3),
                                 share=round(float(shares[k]), 4)))
    out["reproduced"] = sum(d["r"] >= REPRO_MIN for d in out["pairs"])
    return out


def start_classes_args() -> dict:
    """The start classification's settings (start "classes": Class3D's variability start and E-step with
    Class3DSettings' defaults), also those of final_classes_check, so the check classifies each half set as the classes
    were made."""
    from .class3d import Class3DSettings
    c3d = Class3DSettings()
    return dict(var_res_a=c3d.var_res_a or None, reg_t=c3d.reg_t, loo_folds=int(c3d.loo_folds),
                diff_filter=bool(c3d.diff_filter), split_merge=int(c3d.split_merge) if int(c3d.loo_folds) else 0)


def final_classes_check(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, K: int, res_a: float, half, z,
                        shares, *, sym: str = "C1", seed: int = 0, final_box: int | None = None, log=print,
                        **kw) -> dict:
    """HeteroRefine's half-set check of its final classes (final_classes: the start classification's, both half sets
    assigned to classes against one pooled reference per class to res_a = start_res_a). It is Class3D's check
    (class3d.half_reproducibility): each half set classified on its own at the classes' poses A, t (n, 3, 3 / n, 2),
    with the start classification's settings, and each half's class maps minus their mean correlated with the other
    half's over every shell to res_a, the band the classes were assigned over, in the FSC-weighted maps. The final
    classes' own half maps cannot test them: below res_a both halves' classes came from the same pooled references, and
    beyond it (class_difference_r) the classes hold only what the assignment never compared - real 50 / 20 / 5 / 10 %
    states read r <= 0.007 over 8 - 5 A where this check reads 0.36 - 0.49, and no band is left at all when the classes
    are not finer than ~0.85 res_a. Only pairs matched to the same final class (z, 0-based per particle) in both
    halves get that class's share and are reported. kw (n_iter, ...) is passed on to the classifications."""
    from .class3d import half_reproducibility
    out = half_reproducibility(clf, idx, A, t, K, float(res_a), torch.as_tensor(np.asarray(half)).long(), seed=seed,
                               sym=sym, final_box=final_box, labels=np.asarray(z), log=log,
                               **dict(start_classes_args(), **kw))
    for d_ in out["pairs"]:
        d_["share"] = round(float(shares[d_["cls"] - 1]), 4)
    out["res_a"] = round(float(res_a), 2)
    if out["reproduced"] is not None:
        out["test"] = "each half set classified on its own"
    return out


def reference_class(rj, k) -> int:
    """The class (1-based) of a reference job a HeteroRefine reference 'job' / 'job:class' starts from: the class given,
    class 1 of a job with classes when none is (not its largest class); for an InitialModel made before the class
    layout the model given; 0 otherwise (the job's one map). The start (_reference) and the mask's placement
    (hetero_mask_like) both read it, so a given mask goes with the map the class starts from."""
    k = str(k or "").strip()
    if has_classes(rj):
        return int(k or 1)
    return int(k) if k and rj.type == "InitialModel" else 0


def _reference(project: Project, ref: str):
    """(map, apix, description) of a reference given as 'job' or 'job:class' (the class: reference_class)."""
    jid, _, k = str(ref).partition(":")
    rj = project.job(jid)
    if has_classes(rj):
        k = reference_class(rj, k)
        return (*_reference_map(rj, k)[:2], f"{rj.name} class {k}")
    if k and rj.type == "InitialModel":             # (several models, made before the class layout)
        if not rj.find(f"map_nomask_{int(k)}.mrc"):
            raise ValueError(f"{rj.name} has no model {k}")
        return (*_reference_map(rj, int(k))[:2], f"{rj.name} model {k}")
    v, a, _ = _reference_map(rj)
    return v, a, rj.name


def decoy_map(vol: torch.Tensor, box_a: float, res_a: float, diameter_a: float, seed: int = 0) -> torch.Tensor:
    """A junk reference: vol's Fourier phases randomised beyond res_a (its low-resolution envelope and power spectrum
    kept, no structure), inside a soft sphere of the particle diameter."""
    from .abinitio import sphere_mask
    b = vol.shape[0]
    F = torch.fft.rfftn(vol.float())
    kk = kgrid3(b, vol.device)
    g = torch.Generator().manual_seed(seed)
    ph = torch.exp(2j * np.pi * torch.rand(F.shape, generator=g)).to(vol.device)
    out = torch.fft.irfftn(torch.where(kk > box_a / res_a, F.abs() * ph, F), s=vol.shape)
    out = out * sphere_mask(b, 0.5 * diameter_a * b / box_a, 3.0, vol.device).to(out.dtype)
    # the randomised power spread over the box and the sphere cut most of it: each shell's amplitude back to vol's.
    # Without this run_hetero_refine's amplitude match (40-20 A) scaled the decoy up and its low-resolution core
    # ended 1.7 x the map's (on a D2 set: 2.9 x the power), so the strongest particles fitted the decoy best
    G = torch.fft.rfftn(out)
    sh = torch.round(kk).long().reshape(-1)
    n = int(sh.max()) + 1
    gain = torch.bincount(sh, weights=F.abs().reshape(-1).to(gpu.wide(F)), minlength=n) / \
        torch.bincount(sh, weights=G.abs().reshape(-1).to(gpu.wide(G)), minlength=n).clamp_min(1e-30)
    return torch.fft.irfftn(G * gain.float()[sh].reshape(G.shape), s=vol.shape)


def _amplitude(vol: torch.Tensor, box_a: float, lo_a: float, hi_a: float) -> float:
    """Mean Fourier amplitude of a map between two resolutions (the scale of maps of one object agrees there)."""
    b = vol.shape[0]
    kk = kgrid3(b, vol.device)
    band = (kk >= box_a / lo_a) & (kk <= box_a / hi_a)
    return float(torch.fft.rfftn(vol).abs()[band].mean())


def match_amplitudes(vols: list, f: int, box_a: float, res_a: float, log=print) -> list:
    """The start maps other than vols[f] scaled to its mean Fourier amplitude between 2 x res_a and res_a (_amplitude:
    maps of one object agree there; other references may be in other frames, so poses cannot scale them). A band
    holding no voxel (a box under twice res_a: 16 A at 20 A) or a map with no finite positive amplitude there gave NaN
    or zero references: such maps are kept as they are, said in the log."""
    a0 = _amplitude(vols[f], box_a, 2 * res_a, res_a)
    if not (math.isfinite(a0) and a0 > 0):
        log(f"[hetero] start maps' amplitudes not matched: class {f + 1}'s map has no power between {2 * res_a:g} and "
            f"{res_a:g} A in the {box_a:.0f} A box (no Fourier shell there, or an empty map) - their scales kept")
        return vols
    for i in range(len(vols)):
        if i != f:
            a_i = _amplitude(vols[i], box_a, 2 * res_a, res_a)
            if math.isfinite(a_i) and a_i > 0:
                vols[i] = vols[i] * (a0 / a_i)
            else:
                log(f"[hetero] class {i + 1}'s start map has no power between {2 * res_a:g} and {res_a:g} A: its "
                    f"amplitude not matched to class {f + 1}'s, its scale kept")
    return vols


NO_POSE_SHIFT_FRAC = 0.1        # without poses: the global search's shifts reach this share of the particle diameter
#                                 from the extraction centre (Refine3D's global_shift_a default from a map alone)
NO_POSE_SCALE_SUBSET = 2000     # ... particles whose own global search sets the first reference's scale


def no_pose_shifts(res_a: float, diameter_a: float) -> torch.Tensor:
    """The offsets (A, (S, 2)) a HeteroRefine without poses searches with every orientation: a square grid of step
    res_a / 2 inside a circle of NO_POSE_SHIFT_FRAC x the particle diameter (Refine3D's start from a map alone,
    jobs_refine3d._search_from_map, steps res / 4 with one map; with K maps the search costs K times as much, and the
    finer grid was not better on both sets: two synthetic 40k mixtures at 15 A, step 7.5 vs 3.75 A, adjusted Rand index
    0.578 vs 0.603 and 0.273 vs 0.261, 2.2-2.3x faster; the local refinement that follows refines the shifts)."""
    r = NO_POSE_SHIFT_FRAC * float(diameter_a)
    st = float(os.environ.get("CELERIS_HETERO_NOPOSE_SHIFT_STEP_A") or 0) or float(res_a) / 2   # (research override)
    k = int(r // st)
    g1 = torch.arange(-k, k + 1, dtype=torch.float32) * st
    sh = torch.stack(torch.meshgrid(g1, g1, indexing="xy"), -1).reshape(-1, 2)
    return sh[sh.norm(dim=1) <= r + 1e-3]


def _band_reference(V, b: int, res_a: float, box_a: float, dev):
    """(box, Volume) of a reference on the smallest box that holds the band to res_a (a search reads the band only;
    in the units of the particle spectra, class3d.rebox)."""
    from . import abinitio as ab
    bs = min(b, int(math.ceil(2 * box_a / res_a / 2)) * 2 + 8)
    W = ab.Volume(bs, dev)
    W.set_real(ab._to_box(V.real() if not torch.is_tensor(V) else V.to(dev), bs, dev) * (bs / b) ** 2)
    ab.lowpass(W, res_a, box_a)
    return bs, W


def scale_without_poses(clf, idx, t, vol: torch.Tensor, b: int, res_a: float, shifts, vlim=None, log=print) -> float:
    """The least-squares scale of a reference to particles that have no poses: on a random subset
    (NO_POSE_SCALE_SUBSET), first at random orientations (an underestimate: a search then mostly correlates), then
    twice at the orientations and shifts the subset finds against the map so scaled (jobs_refine3d._search_from_map's
    scale). Each fit reads every particle of the subset and the shells the search reads (from shell 1 to res_a, as
    abinitio.global_search's band; jobs_report.search_scale). At 8 A in a synthetic 64 A box, capping the fit at
    10 A dropped shell 7 and gave a scale of 0.25 instead of 1.65. _scale_to_data's own band starts at shell 2, which a
    search at res_a >= half the box does not reach - there it found no frequency and returned 0, every reference was
    zeroed and every class score tied. A fit that still gives no positive finite scale keeps the last one, or 1 for
    the first, and says so: never a zero reference. Its absolute value: the contrast is the extraction's
    (jobs.decide_contrast)."""
    from . import abinitio as ab
    dev, box_a, n = clf.dev, clf.box_a, len(idx)
    gen = torch.Generator().manual_seed(0)
    sub = torch.randperm(n, generator=gen)[:min(n, NO_POSE_SCALE_SUBSET)]
    q = torch.randn(len(sub), 4, generator=gen)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)                                    # uniformly random rotations
    A_s = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                       2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                       2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    t_s = t[sub]
    failed = []

    def fit(A_, t_, last):
        return search_scale(clf, idx[sub], A_, t_, vol, b, res_a, last, failed, n=len(sub))
    scale = fit(A_s, t_s, 1.0)
    step = ab.global_step(res_a, clf.p.diameter_a)
    half = torch.arange(len(sub)) % 2                           # (one reference for both)
    for _ in range(2):
        bs, W = _band_reference(vol * scale, b, res_a, box_a, dev)
        A_s, _, _, t_s = ab.global_search(clf, idx[sub], A_s, t[sub], [W, W], half, res_a, step, box=bs,
                                          log=lambda *a_: None, shifts=shifts,
                                          tilt_limit=0.0 if vlim is None else vlim.to(dev))
        A_s, t_s, W = A_s.cpu(), t_s.cpu(), None
        scale = fit(A_s, t_s, scale)
    note = search_scale_note(failed, 3, box_a, res_a, scale)
    if note:
        log("[hetero] no poses: " + note)
    log(f"[hetero] no poses: the first reference scaled to the particles at the poses {len(sub):,} of them found in "
        f"a global search at {res_a:.0f} A")
    return scale


NO_POSE_MEMBER_MIN = 20          # scales_by_members: a reference with fewer of the subset's particles keeps its scale


def scales_by_members(clf, idx, t, vols: list, follow: list, b: int, res_a: float, shifts, vlim=None, log=print,
                      searched: list | None = None) -> list:
    """Without poses: each reference's scale (vols changed in place; returns the factors) fitted on the particles of a
    random subset (NO_POSE_SCALE_SUBSET) that score best against it, at the orientations and shifts its own global
    search at res_a gives them - two rounds (search every reference, assign each particle to its best, scale each
    reference on its members: search_scale on the search's shells). The global search scores at unit scale, so a
    reference too faint or too strong wins too few or too many particles; the first reference's scale alone
    (scale_without_poses) and the others matched to its amplitudes between 2 and 1 x res_start_a let the power the
    objects have in the search band decide. follow[i] = j: reference i takes reference j's factors instead of a fit
    of its own - a copy of j (searched[i] False: K copies of one map tie on every particle, so the first won them all
    and the copies, then differing by scale only, split the particles by contrast) or a decoy made from j (searched,
    as it catches particles, but scaled with its parent: its power relative to the map decides what it catches);
    None: fitted on its own members. References with fewer than NO_POSE_MEMBER_MIN members keep their scale.
    Measured (tests/test_class3d_hetero_jobs.py's simulated sets, 300 particles, 2 classes ~60 / 40, n_iter 5,
    global_res_a 16 A, data seeds 5 - 10, mean over the 6 seeds; class accuracy / |class-2 share - truth|): an object
    and the object with a domain (144 A box) at res_start_a 8 / 10 / 12: 0.994 / 0.003, 0.992 / 0.006, 0.987 / 0.009,
    against 0.610 / 0.390 (class 2 emptied in every seed), 0.968 / 0.029, 0.983 / 0.009 with the amplitudes matched
    only; two compact objects of equal power (96 A box): 0.931 / 0.013, 0.936 / 0.015, 0.929 / 0.018 against 0.929 /
    0.012, 0.907 / 0.054, 0.886 / 0.081. The other references matched to the first in the search band instead: 0.992 /
    0.003, 0.991 / 0.003, 0.987 / 0.008 and 0.929 / 0.010, 0.923 / 0.019, 0.922 / 0.029 (mean over all 0.957 / 0.012
    against 0.962 / 0.011 here)."""
    from . import abinitio as ab
    dev, box_a, n, K = clf.dev, clf.box_a, len(idx), len(vols)
    sub = torch.randperm(n, generator=torch.Generator().manual_seed(1))[:min(n, NO_POSE_SCALE_SUBSET)]
    step = ab.global_step(res_a, clf.p.diameter_a)
    half = torch.arange(len(sub)) % 2                           # (one reference for both)
    eye = torch.eye(3).expand(len(sub), 3, 3).contiguous()
    searched = [True] * K if searched is None else list(searched)
    total = [1.0] * K
    for rnd in range(2):
        found = {}
        for i in range(K):
            if not searched[i]:
                continue
            bs, W = _band_reference(vols[i], b, res_a, box_a, dev)
            A_i, ll_i, _, t_i = ab.global_search(clf, idx[sub], eye, t[sub], [W, W], half, res_a, step, box=bs,
                                                 log=lambda *a_: None, shifts=shifts,
                                                 tilt_limit=0.0 if vlim is None else vlim.to(dev))
            found[i] = (A_i.cpu(), ll_i.cpu(), t_i.cpu())
            W = None
        keys = sorted(found)
        z = torch.as_tensor(keys)[torch.stack([found[i][1] for i in keys], 1).argmax(1)]
        sc_rnd = [1.0] * K
        for i in keys:
            m = z == i
            if follow[i] is not None or int(m.sum()) < NO_POSE_MEMBER_MIN:
                continue
            sc_rnd[i] = search_scale(clf, idx[sub][m], found[i][0][m], found[i][2][m], vols[i], b, res_a,
                                     1.0, [], n=int(m.sum()))
        for i in range(K):
            if follow[i] is not None:
                sc_rnd[i] = sc_rnd[follow[i]]
            vols[i] = vols[i] * sc_rnd[i]
            total[i] *= sc_rnd[i]
        log(f"[hetero] no poses: references scaled on the particles each wins in a global search of {len(sub):,} "
            f"(round {rnd + 1}: members {torch.bincount(z, minlength=K).tolist()}, factors "
            f"{', '.join(f'{x:.3g}' for x in total)})")
    return total


def follow_of(project: Project, references, f: int) -> tuple[list, list]:
    """Share the fit between references to the same job and class and skip repeated copies in the scale search.
    A bare job and job:1 had different fits in a 40-particle simulation using the same class map. A decoy follows
    the map it is made from (f) and is searched."""
    from .jobinputs import map_class

    follow, searched, first = [], [], {}
    for i, r in enumerate(references):
        r = str(r)
        if r == "decoy":
            follow.append(f)
            searched.append(True)
            continue
        jid, _, k = r.partition(":")
        rj = project.job(jid)
        key = (rj.id, reference_class(rj, k) or map_class(rj))
        follow.append(first.get(key))
        searched.append(key not in first)
        first.setdefault(key, i)
    return follow, searched


def _image_source(project: Project, pj) -> Job | None:
    """The job whose particle images pj's particles are, along its particles input only (jobinputs.images_of, as
    particle_source reads them) and on through a Select to the job it selected from - not the nearest image job on any
    input branch (a poses or reference branch can hold a nearer Extract). If that cannot be resolved, the nearest
    particle job in the lineage."""
    from .jobinputs import _reg, images_of
    from .project import PARTICLE_JOBS
    try:
        reg = _reg()
        im, seen = images_of(project, pj, reg), set()
        while im is not None and im.type == "Select" and im.id not in seen:
            seen.add(im.id)
            nxt = (im.params or {}).get("source")
            if nxt in (None, "", 0) or isinstance(nxt, (list, tuple)):
                break
            im = images_of(project, project.job(nxt), reg)
        return im
    except (ValueError, KeyError):
        return pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)


def focus_frame_refusal(project: Project, s, qj, pj=None) -> str | None:
    """Why a focused HeteroRefine cannot run on these particles, or None. Decided by the images themselves: a
    re-centring Subtract's images (or a selection of them) re-centred on a region off the box centre hold the region
    in a smaller box, in its own frame - Class3D / Refine3D move the maps, the masks and the shifts there, HeteroRefine
    does not, and with any poses (the Subtract's, or the consensus refinement's) its references and masks would be cut
    about the wrong centre. A region at the box centre (an identity frame) runs, and so do the full-box particles at a
    re-centring Subtract's poses (_posed_particles moves the shifts to their centres: the consensus frame). Without
    poses (not helical) it runs: every reference and mask is placed in the images' region (images_region)."""
    if not str(getattr(s, "focus_mask", "") or "").strip() or pj is None:
        return None
    if qj is None and not hetero_helical(s):
        return None
    img_ = _image_source(project, pj)
    if img_ is None or img_.type != "Subtract":
        return None
    sm_ = project.summary_of(img_) or {}
    c_ = sm_.get("mask_centre_a")
    if not sm_.get("recentred") or c_ is None or not any(abs(float(x)) > 1e-6 for x in c_):
        return None
    return (f"focus_mask on {img_.name}'s images: they are re-centred on a region away from the box centre, a frame "
            f"focused multi-model refinement does not handle (with any poses) - classify those images with Class3D "
            f"(focus mask, subtract), or run this job on the particles {img_.name} was made from")


def region_frame_refusal(project: Project, qj, pj) -> str | None:
    """Why a HeteroRefine cannot run on these particles at these poses, or None: the images are a re-centring
    Subtract's (the region at their box centre, in a smaller box) and the poses describe the consensus map about its
    own centre (the Subtract's poses, a LocalRefine's of those images, the consensus refinement's: subtract.images_frame).
    Refine3D, Class3D, Reconstruct and LocalRefine move the maps and the shifts to the region; HeteroRefine does not: its
    references were cut about the consensus centre and every class held the box's middle (simulated two-domain
    particle, region 42 A off the centre in an 84 A box: class maps against the region 0.23 and 0.10, one class
    reported at Nyquist). Poses in the region's frame (a Refine3D of those images) run."""
    if qj is None or pj is None:
        return None
    from .subtract import images_frame
    rf = images_frame(project, pj, qj, 1.0, 64)
    if rf is None or not any(abs(float(x)) > 1e-6 for x in (project.summary_of(rf.subtract_job) or {}).get("mask_centre_a") or ()):
        return None
    return (f"{rf.subtract_job.name}'s images are re-centred on a region away from the box centre and {qj.name}'s poses "
            f"describe the whole particle about its own centre: multi-model refinement does not move its references and "
            f"poses to the region (its classes would hold the box's middle, not the region) - refine those images with "
            f"Refine3D first and give this job that refinement as poses and reference, or classify them with Class3D")


def hetero_mask_like(s, qj, project: Project | None = None):
    """The map a HeteroRefine's given masks are placed against (load_mask like): the poses job, else (no poses) the
    first reference that is a map job (not decoy / lattice) - the grid its starts follow - as "job:class" with the
    class its start reads (reference_class: a bare "job" with classes starts from class 1, which jobs.like_path would
    otherwise read as the largest class; project given), so the mask goes with that class's map. With like None a mask
    with an origin went centre on centre."""
    if qj is not None:
        return qj
    for r in getattr(s, "references", ()) or ():
        if like := _reference_like(project, r):
            return like
    return None


def _reference_like(project, ref):
    ref = str(ref).strip()
    jid, _, k = ref.partition(":")
    if ref in ("decoy", "lattice") or not jid.strip():
        return None
    if project is None:
        return ref
    try:
        cls = reference_class(project.job(jid.strip()), k)
    except (KeyError, ValueError):
        return ref
    return f"{jid.strip()}:{cls}" if cls else jid.strip()


def images_region(project: Project, pj, apix: float, b: int):
    """subtract.RecentredFrame of pj's images when they are a re-centring Subtract's with its region off the box
    centre (the job itself or a selection of it), else None. Region frames do not chain (nested_region_refusal)."""
    if pj is None:
        return None
    from .subtract import RecentredFrame, _recentring, nested_region_refusal
    img = _image_source(project, pj)
    if not _recentring(project, img):
        return None
    c = (project.summary_of(img) or {}).get("mask_centre_a") or ()
    if not any(abs(float(x)) > 1e-6 for x in c):
        return None
    why = nested_region_refusal(project, img)
    if why:
        raise ValueError(why)
    rf = RecentredFrame(c, apix, b)
    rf.subtract_job = img
    rf.consensus_job = subtracted_map_job(project, img)
    return rf


def subtracted_map_job(project: Project, sub):
    """The job whose map a Subtract subtracted with - the whole particle's map its region is measured on (its summary
    `map`; else jobs.whole_map_job of its poses, as run_subtract finds it): with LocalRefine poses that is the
    refinement behind them, not the LocalRefine's region map. None when neither is found."""
    from .jobs_refine3d import whole_map_job
    name = (project.summary_of(sub) or {}).get("map")
    if name:
        try:
            return project.job(name)
        except (KeyError, ValueError):
            pass
    try:
        return whole_map_job(project, (sub.params or {}).get("poses"))
    except (KeyError, ValueError, TypeError):
        return None


def region_record(project: Project, job, summ: dict, rf, log=print) -> None:
    """A run in a re-centred region's frame (rf: images_region; no poses on a re-centring Subtract's images): the
    frame's record in the summary (`frame`) and every map of the job stamped with the header origin that puts it on the
    consensus map, as Class3D does - so a class map used later (a start, a mask's map) is placed in its region, not cut
    about the consensus centre."""
    if rf is None:
        return
    from .frames import stamp
    fr_ = rf.record(project)
    summ["frame"] = fr_
    log(f"[hetero] maps in the region's frame: header origin set on {stamp(job, fr_)} files")


BLANK_START = 1e-6      # a placed start whose RMS is under this share of its map's as read holds nothing of it


def blank_start(vol, v_in, name: str, b: int, apix: float, log=print) -> None:
    """Refuse a reference start that is unusable beyond doubt after it is placed on the working grid (before any
    mask): non-finite values, or one value everywhere (all zero: a map cut about a centre its density is not near).
    An RMS under BLANK_START x the RMS of the map as read is only reported: a compact or weak feature may be all the
    crop holds."""
    v = torch.as_tensor(vol)
    if not bool(torch.isfinite(v).all()):
        raise ValueError(f"HeteroRefine: reference {name} has non-finite values on the working grid ({b}^3 box at "
                         f"{apix:.3g} A/px)")
    if v.numel() == 0 or float(v.max()) == float(v.min()):
        raise ValueError(f"HeteroRefine: reference {name} holds none of its density on the working grid ({b}^3 box at "
                         f"{apix:.3g} A/px): the map and the particles' box are not centred on the same region - give "
                         f"references made on these particles")
    rms = float(v.double().square().mean().sqrt())
    rms_in = float(torch.as_tensor(v_in).double().square().mean().sqrt())
    if rms_in > 0 and rms < BLANK_START * rms_in:
        log(f"[hetero] warning: reference {name} keeps {rms / rms_in:.2g} of its map's RMS on the working grid "
            f"({b}^3 box at {apix:.3g} A/px): check that the map and the particles' box hold the same region")


def mask_overlap_refusal(starts, mask, names) -> None:
    """Refuse a fixed mask (solvent or focus, as the engine uses it) whose weights are exactly zero over every
    non-zero voxel of a start: that class would start from nothing. Soft weights are not thresholded."""
    if mask is None or isinstance(mask, str):
        return
    ms = mask if isinstance(mask, (list, tuple)) else [mask] * len(starts)
    for st, m, nm in zip(starts, ms, names):
        if st is None or m is None or isinstance(m, str):
            continue
        st = torch.as_tensor(st)
        w = torch.as_tensor(m, device=st.device).float()
        if float(w.expand_as(st)[st != 0].double().sum()) == 0.0:
            raise ValueError(f"HeteroRefine: the mask covers none of reference {nm}'s start (its weights are zero "
                             f"wherever the start has density): give a mask made on these references")


def hetero_mask_frame(project: Project, qj, like):
    """The frame a HeteroRefine's given masks (solvent and focus) are put in (jobs.load_mask frame): that of the poses'
    maps, else (no poses) that of the map the first class starts from (like: hetero_mask_like) - the starts are the
    reference maps as stored, so a reference in a region's frame keeps its masks there (with frame None, the consensus
    frame, a focus mask stamped as a region-frame class map was moved off it by the region's centre)."""
    from .frames import frame_of
    if qj is not None:
        return frame_of(project, qj)
    return frame_of(project, like) if like is not None else None


@logged
def run_hetero_refine(project: Project, job, log=print) -> dict:
    """Each class starts from its reference low-passed to res_start_a. With global_search, every particle first
    searches all orientations against every class (at global_res_a) and goes to the class it fits best; then local
    refinement (abinitio.refine_particles with K models): each iteration refines the pose in every class and moves
    the particle to the class it fits best, all classes compared at the same resolution (the worst one), so a
    class with more particles does not win particles just for being less noisy. A class left with < 1% of the
    particles is merged into the others."""
    from . import abinitio as ab
    from .class3d import REPRO_MIN
    from . import refinecore as rc_
    rc_.run_shared_reset()                  # (the references-vs-halves rows of this job's calls only)
    ab.refine_particles.min_pad = None      # (this job's padding record: refinecore.engine_out; load() does it too)
    job = project.job(job)
    s = settings_of(job, HeteroRefineSettings)
    hspec = hetero_helical(s)
    pj = project.job(job.params["particles"])
    qj = project.job(job.params["poses"]) if job.params.get("poses") not in (None, "", 0, "none") else None
    refuse_ = focus_frame_refusal(project, s, qj, pj) or region_frame_refusal(project, qj, pj)
    if refuse_:
        raise ValueError(refuse_)
    L = None
    no_poses = qj is None and not hspec     # (2D-selected particles: poses and classes from the global search)
    if no_poses and not s.global_search:    # (a job made before the refusal in hetero_refine_job, or edited)
        raise ValueError("multi-model refinement without poses needs global_search on")
    if qj is None:                  # helical: segments start at their traced directions, searched within the priors;
        # without poses (not helical): every particle searches all orientations and shifts against every reference.
        # Duplicate picks out before the split, as every route (Refine3D from a map alone too)
        src = particle_source(project, pj)
        dinfo = unique_source(project, job, pj, src, log)     # (across filaments only: crossings, doubled traces)
        _posed_particles.duplicates = dinfo
        img = np.arange(src.N)
        poses, t_start = {}, np.zeros((src.N, 2), np.float32)
        n_dup, dist = int(dinfo["duplicates_removed"]), float(dinfo["duplicate_distance_a"])
        half, _ = filament_halves(src, img, None, log)
        vh = None
    else:
        # symmetry-expanded poses (a SymExpand job, or a refinement of one): one row per copy, each image loaded once
        from .refinecore import load
        L = load(project, job, s, pj, qj, expand=qj.type not in CLASS_JOBS, with_img=True, log=log,
                 search_new=bool(s.search_new) and bool(s.global_search) and not hspec)
        src, poses, t_start, half, n_dup, dist, img, vh = (L.src, L.poses, L.t_start, L.half, L.n_dup, L.dist, L.img,
                                                           L.history)
    max_res = s.max_res_a or 2.0 * src.apix
    t0 = time.perf_counter()
    if L is not None:               # (loaded by the common stage)
        ses, clf, info = L.ses, L.clf, L.info
    else:
        ses, clf, info = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log)
    dev, box_a, n = clf.dev, clf.box_a, len(img)
    K = len(s.references)
    b = ab.working_box(clf, n_acc=2 * K, n_ft=2 * K, log=log)
    apix = box_a / b
    hels, hel_info = None, None
    if hspec:
        hels, hel_info, A0 = _hetero_helical_setup(project, pj, src, img, clf, s, hspec, poses if qj is not None else None,
                                                  log, poses_helical=helical_poses(project, qj),
                                                  poses_from="" if qj is None else qj.name)
    elif no_poses:                  # (place holders: the global search below gives every particle its pose)
        A0 = torch.eye(3).repeat(len(img), 1, 1)
    else:
        A0 = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                                torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t_start).float()
    if hel_info is not None and hel_info.get("start_poses") == "searched":
        from .helical import drop_axial
        t = drop_axial(A0, t)                   # (the shift along the axis searched too: START_SEARCH)
    t_start_t = t.clone()                       # (final_classes: the input poses' shifts)
    idx = torch.as_tensor(img)
    if half is None:                                  # per image: the copies of a particle in the same half
        half = (torch.randperm(clf.N, generator=torch.Generator().manual_seed(1)) % 2).numpy()[img]
    half_t = torch.as_tensor(half).long()
    start_ = hetero_start(s, qj, hspec, L)
    if no_poses:
        log(f"[hetero] no poses: {n:,} particles search all orientations and shifts against the {K} references; the "
            f"classes start from the references (start classes and final_classes need input poses)")
    if start_ == "classes" and s.global_search:
        log("[hetero] the classes start from a 3D classification at the poses: no global search (global_search applies "
            "to start references)")
    r3 = None
    if start_ == "classes":
        # the classes start from a 3D classification at the poses (Class3D's variability start and E-step): K copies of
        # one map differ by noise only, and the first E-step against them splits the particles by that noise
        from .class3d import classify
        log(f"[hetero] start: {K} classes from a 3D classification at the poses of {qj.name} (to {s.start_res_a:g} A)")
        r3 = classify(clf, idx, A0, t, K, float(s.start_res_a), half=half_t, sym=s.sym, final_box=b, seed=s.seed,
                      **start_classes_args(), log=log)
        log(f"[hetero] start classes: {torch.bincount(r3.z, minlength=K).tolist()} particles")
    # references: same box and pixel size; the first map scaled to the particles at their poses, the others to its
    # Fourier amplitudes at low resolution (they may be in other frames, so poses cannot scale them); decoys are
    # made from the first map, wherever they are in the list
    vols, names = [None] * K, [None] * K
    maps = [i for i, r in enumerate(s.references) if str(r) not in ("decoy", "lattice")]
    for i, r in enumerate(s.references):
        if str(r) == "lattice":
            from .helical import lattice_map
            h_ = hels[i]
            vols[i] = lattice_map(b, apix, h_.outer_a, h_.rise_a, h_.twist_deg, h_.sym, dev=dev)
            names[i] = f"lattice ({h_.rise_a:g} A / {h_.twist_deg:g} deg {h_.sym})"
            maps.append(i)
    if not maps:
        raise ValueError("references need at least one map (decoys are made from it)")
    like_ = hetero_mask_like(s, qj, project)
    fr_ = hetero_mask_frame(project, qj, like_)
    shared_grid = None
    mask_mode = str(s.mask or "auto").strip().lower()
    fixed_mask = mask_mode not in ("auto", "dynamic", "none", "sphere", "off", "", "static")
    img_rf = images_region(project, pj, apix, b) if no_poses else None
    ref_frames = {}
    if img_rf is not None:
        # The images hold a re-centring Subtract's region at their box centre: with no poses to carry a frame, every
        # reference and mask goes to that region (each from its own frame), as Refine3D / Class3D place them on such
        # images. Cut about the consensus centre (or a reference's own), the starts missed the region the particles hold.
        from .frames import frame_of
        ref_frames = {i: frame_of(project, s.references[i]) for i in maps}
        shared_grid = img_rf
        fr_ = None
        c_ = img_rf.c_xyz.tolist()
        log(f"[hetero] no poses on {img_rf.subtract_job.name}'s re-centred images: references and masks placed about "
            f"its region ({c_[0]:.1f}, {c_[1]:.1f}, {c_[2]:.1f}) A from the consensus centre")
    elif no_poses and len(maps) > 1 and (str(s.focus_mask or "").strip() or fixed_mask):
        from .frames import centre, frame_of
        from .subtract import RecentredFrame

        ref_frames = {i: frame_of(project, s.references[i]) for i in maps}
        if any(np.max(np.abs(centre(frame) - centre(fr_))) > 1e-3 * apix for frame in ref_frames.values()):
            # Focus compares classes on one grid. A region +8 A from the consensus puts the same feature four
            # voxels apart at 2 A/px until its reference is placed in the consensus frame too.
            shared_grid = RecentredFrame((0, 0, 0), apix, b)
            unframed = next((_reference_like(project, s.references[i]) for i in maps if not ref_frames[i]), None)
            like_ = unframed or (fr_ or {}).get("of") or like_
            fr_ = None
            log("[hetero] references and masks placed in the consensus frame")
    for i in maps:
        if vols[i] is None:
            v, a, nm = _reference(project, s.references[i])
            if shared_grid is not None and (ref_frames[i] or shared_grid is img_rf):
                vols[i] = shared_grid.map(v, a, frame=ref_frames[i])
            else:
                vols[i] = map_to_box(v, a, b, apix)
            names[i] = nm
            if hels is None:          # (helical: the engine's own cylinder and screw; not judged here)
                blank_start(vols[i], v, nm, b, apix, log=log)
            if hels is not None:      # a map that does not have its class's screw about z: not in the helical frame
                from .helical import align_axis, symmetry_cc
                h_ = hels[i]
                cc_ = symmetry_cc(vols[i].to(dev), apix, h_.rise_a, h_.twist_deg, h_.sym, h_.z_percentage,
                                  outer_a=h_.outer_a or None)
                log(f"[hetero] class {i + 1}: {nm} against its screw ({h_.rise_a:g} A / {h_.twist_deg:g} deg {h_.sym} "
                    f"about z): symmetry correlation {cc_:.2f}")
                hel_info["classes"][i]["reference_symmetry_cc"] = round(float(cc_), 3)
                if qj is None:        # no poses to keep in the map's frame: its axis put on z as Refine3D's start
                    # (EMD-0259 read 0.89 as deposited, 0.95 aligned; its screw imposed on a tilted axis blurs it
                    # every iteration). The hand stays the map's: the twist's sign is the user's
                    al_ = align_axis(vols[i].to(dev), apix, h_.rise_a, h_.twist_deg, h_.sym, h_.outer_a or None,
                                     h_.z_percentage, max(s.res_start_a, 10.0), log=None, both_hands=False)
                    if al_["cc"] > cc_ + 0.005:
                        vols[i] = al_["map"].to(vols[i].device)
                        log(f"[hetero] class {i + 1}: axis put on z (tilt {al_['tilt_deg'][0]:g} / "
                            f"{al_['tilt_deg'][1]:g} deg, offset {al_['offset_px'][0]:g} / {al_['offset_px'][1]:g} px): "
                            f"symmetry correlation {al_['cc']:.2f}")
                        hel_info["classes"][i]["reference_axis"] = dict(cc=al_["cc"], tilt_deg=al_["tilt_deg"],
                                                                       offset_px=al_["offset_px"])
    maps.sort()
    f = maps[0]
    for i, r in enumerate(s.references):
        if str(r) == "decoy":
            vols[i] = decoy_map(vols[f], box_a, s.decoy_res_a, clf.p.diameter_a, seed=s.seed + 11 * i)
            names[i] = f"decoy ({s.decoy_res_a:g} A)"
    from .viewlimit import from_settings as view_limit_of
    vlim = view_limit_of(s, hels[0].sym if hels is not None else s.sym)    # the views searched (None: all)
    # the global search's resolution, below; on a box only the run knows (a workflow or a Live round made before it)
    # no coarser than the box (refinecore.runtime_search_res)
    glob_res, search_warn = float(s.global_res_a), []
    g_res = max(glob_res, s.res_start_a * 0.75)
    if no_poses or (s.global_search and r3 is None) or hels is not None or vlim is not None:
        from .refinecore import runtime_search_res
        glob_res = runtime_search_res(glob_res, box_a, "global_res_a", log, search_warn)
        g_res = runtime_search_res(max(glob_res, s.res_start_a * 0.75), box_a, "the global search at 0.75 x "
                                   "res_start_a", log if not search_warn else (lambda *a_: None),
                                   None if search_warn else search_warn)       # (one warning for one search)
    if no_poses:                    # no pose to scale the first map by: from a subset's own global search
        follow, searched_refs = follow_of(project, s.references, f)
        scale = scale_without_poses(clf, idx, t, vols[f], b, g_res, no_pose_shifts(g_res, clf.p.diameter_a), vlim, log)
        # In a 40 A box at res_start_a 48, the 36 A search fits shell 1 and amplitude matching has no shell.
        # Copies and decoys inherit the provisional fit even when amplitude matching cannot scale them.
        for i in range(K):
            if i == f or follow[i] == f:
                vols[i] = vols[i] * scale
    else:
        posed_ = idx if L is None or not L.new.any() else idx[torch.as_tensor(~L.new)]     # (search_new: rows without
        A0p, tp = (A0, t) if posed_ is idx else (A0[torch.as_tensor(~L.new)], t[torch.as_tensor(~L.new)])   # a pose
        # yet do not). As Refine3D's posed start (refinecore.scale_start): from shell 2 to max(res_start_a, 10) A, from
        # shell 1 only when that band holds nothing (a start coarser than half the box: a fit from shell 2 alone reads
        # 0 and zeroes every reference), the sign kept; no finite nonzero fit: the map as it is
        from .refinecore import scale_start
        vols[f] = scale_start(clf, posed_, A0p, tp, vols[f], b, float(s.res_start_a), log=log)[0]
    if L is not None and L.new.any():
        log(f"[hetero] {int(L.new.sum()):,} particles without a pose in {qj.name}: the global search gives them theirs")
    vols = match_amplitudes(vols, f, box_a, float(s.res_start_a), log)
    if no_poses and K > 1:          # each reference's scale from the particles it wins (see scales_by_members)
        scales_by_members(clf, idx, t, vols, follow, b, g_res, no_pose_shifts(g_res, clf.p.diameter_a), vlim, log,
                          searched=searched_refs)
    if HETERO_START_POWER == "shells" and K > 1:
        kmax = box_a / min(float(s.global_res_a), float(s.res_start_a))
        F0 = torch.fft.rfftn(vols[f].float())
        kk = kgrid3(vols[f].shape[0], F0.device).round().long()
        nb_ = int(kk.max()) + 1
        a_f = torch.zeros(nb_, device=F0.device).index_add_(0, kk.flatten(), F0.abs().flatten()) / torch.bincount(
            kk.flatten(), minlength=nb_).clamp_min(1)
        for i in range(K):
            if i != f and str(s.references[i]) != "decoy":
                Fi = torch.fft.rfftn(vols[i].float().to(F0.device))
                a_i = torch.zeros(nb_, device=F0.device).index_add_(0, kk.flatten(), Fi.abs().flatten()) / torch.bincount(
                    kk.flatten(), minlength=nb_).clamp_min(1)
                fac = torch.where((torch.arange(nb_, device=F0.device) >= 1) & (torch.arange(nb_, device=F0.device) <= kmax),
                                  a_f / a_i.clamp_min(1e-20), torch.ones_like(a_f))
                vols[i] = torch.fft.irfftn(Fi * fac[kk], s=vols[i].shape).to(vols[i].device, vols[i].dtype)
        log(f"[hetero] (research) start maps' amplitude matched to class {f + 1}'s shell by shell to {box_a / kmax:.1f} A")
    res_start = float(s.res_start_a)
    if r3 is not None:              # the start classification's maps (in the particles' units; an empty class: the reference)
        for i in range(K):
            if r3.maps[i] is not None:
                vols[i] = r3.maps[i].to(vols[i].device)
                names[i] = f"start class {i + 1} ({int((r3.z == i).sum())} particles)"
        res_start = float(s.start_res_a)
    elif hel_info is not None and hel_info.get("start_poses") == "searched" and res_start < START_SEARCH_RES_A \
            and res_start == HeteroRefineSettings.res_start_a:          # (a res_start_a of the user's own is kept)
        # (as Refine3D's searched start, jobs_refine3d.START_SEARCH: from a finer first resolution the search put the
        # segments in register with the start map's grooves and settled at 15.8 - 17.9 A on TMV; from 30 A 3.45 A)
        log(f"[hetero] start poses searched: the first iteration at {START_SEARCH_RES_A:g} A (res_start_a "
            f"{res_start:g} A is not used before the search has put the segments in register)")
        res_start = START_SEARCH_RES_A
        hel_info["start_search"]["res_start_a"] = START_SEARCH_RES_A
    inits = []
    g = torch.Generator().manual_seed(s.seed + 3)
    for i, v in enumerate(vols):
        V = ab.Volume(b, dev, pad=ab.auto_pad(b, K, dev), grid_correct=True)
        vv = v.to(dev)
        if r3 is None and ((no_poses and not searched_refs[i])
                           or any(str(s.references[j]) == str(s.references[i]) for j in range(i))):
            # a repeated reference: a little independent noise beyond res_start so the copies can separate
            vv = vv + 0.05 * vv.std() * torch.randn(vv.shape, generator=g).to(dev)
        V.set_real(vv)
        ab.lowpass(V, res_start, box_a)
        inits.append(V)
    A = A0[:, None].expand(n, K, 3, 3).contiguous()
    z0 = None if r3 is None else r3.z.clone()
    g_at = ()
    if hels is not None:        # helical: the search within the priors, per class, inside the refinement
        g_at = (1, 2) if (s.global_search or qj is None or hel_info.get("start_poses") == "searched") else ()
        if any(str(r) == "lattice" for r in s.references):
            g_at = tuple(range(1, max(2, s.helical_lock_iters + 2) + 1))
    elif s.global_search and r3 is None:
        step = ab.global_step(g_res, clf.p.diameter_a)
        lls = []
        Ag, Tg = [], []
        sh_ = no_pose_shifts(g_res, clf.p.diameter_a) if no_poses else None
        tg0 = time.perf_counter()
        for i, V in enumerate(inits):
            if sh_ is None:
                Ai, ll, _ = ab.global_search(clf, idx, A0, t, [V, V], half_t, g_res, step, box=b, log=log,
                                             tilt_limit=0.0 if vlim is None else vlim.to(dev))
            else:                   # no poses: shifts searched too, on the band's box (as Refine3D's start from a map)
                bs_, Vs_ = _band_reference(V, b, g_res, box_a, dev)
                Ai, ll, _, ti = ab.global_search(clf, idx, A0, t, [Vs_, Vs_], half_t, g_res, step, box=bs_, log=log,
                                                 shifts=sh_, tilt_limit=0.0 if vlim is None else vlim.to(dev))
                Tg.append(ti.cpu())
                Vs_ = None
            Ag.append(Ai.cpu())
            lls.append(ll.cpu())
        A = torch.stack(Ag, 1)
        if Tg:                      # (each class its own shift: refine_particles takes (n, K, 2))
            t = torch.stack(Tg, 1).float()
        z0 = torch.stack(lls, 1).argmax(1)
        if no_poses and HETERO_NOPOSE_GLOBAL_AT:   # (research: further whole-sphere searches in every class)
            g_at = tuple(int(x) for x in HETERO_NOPOSE_GLOBAL_AT)
            log(f"[hetero] (research) no poses: global searches in every class also at iterations "
                f"{', '.join(map(str, g_at))}")
        log(f"[hetero] global search at {g_res:.0f} A ({step:.1f} deg"
            + (f", {len(sh_)} shifts up to {float(sh_.norm(dim=1).max()):.0f} A" if sh_ is not None else "")
            + f"; {time.perf_counter() - tg0:.1f} s): per class {torch.bincount(z0, minlength=K).tolist()}")
    searched_ = bool(g_at) or bool(s.global_search and r3 is None and hels is None)   # (a global search ran)
    A_init = A.clone()
    sm = solvent_mask_arg(project, s.mask, b, box_a / b, [V.real() for V in inits], res_start,
                          clf.p.diameter_a, log=log, frame=fr_, like=like_, rf=img_rf,
                          rf_like=like_ if img_rf is not None else None)
    fm = None
    if str(s.focus_mask or "").strip():         # the classification region (the alignment keeps the whole map)
        # in the frame of the poses' maps (a mask made on a re-centred region map is moved back), as Class3D's
        fm = torch.as_tensor(img_rf.mask(project, str(s.focus_mask).strip(), like=like_) if img_rf is not None else
                             load_mask(project, str(s.focus_mask).strip(), b, box_a / b, frame=fr_,
                                       like=like_)).float().clamp(0, 1)
        log(f"[hetero] focus mask {s.focus_mask}: classes compared inside it ({float(fm.mean()) * 100:.1f}% of the "
            f"box); outside it every class's reference is the classes' mean")
    # the starts as real maps (what refine_particles takes from a Volume: its real()), the start Volumes' padded
    # spectra freed before the refinement (K x 64 b^3 bytes: 2.0 GB for 3 classes at box 248)
    starts = [V.real() for V in inits]
    if hels is None:                # (helical: the engine replaces the mask with its cylinder)
        mask_overlap_refusal(starts, sm if fixed_mask else None, names)    # (a given mask; static ones are the starts')
        mask_overlap_refusal(starts, fm, names)
    inits = V = vv = None
    cls_args = engine_args(s, several=True, log=log, limit_tilt=vlim or 0.0)
    if cls_args.get("particle_scale") and any(str(r_) == "decoy" for r_ in s.references):
        # with decoy classes the contrast scale lets a decoy fit any particle (HCN1, map + 2 decoys: the real class
        # 31.6k -> 9.2k): the classification runs without it, the per-class refinement (class_refine_iters) with it
        cls_args["particle_scale"] = False
        log("[hetero] particle_scale: off in the classification (decoy classes), on in the per-class refinement")
    maps, A, t, z, fscs, res, hv = ab.refine_particles(clf, idx, A, t, starts, z=z0, **cls_args,
                                                       res_start=res_start, box=b, half=half_t, soft=s.soft,
                                                       solvent_mask=sm, helical=hels, focus=fm,
                                                       rescue_frac=float(s.rescue_frac) if fm is not None and
                                                       tuple(s.rescue_iters or ()) else 0.0,
                                                       rescue_at=tuple(int(x) for x in (s.rescue_iters or ())),
                                                       global_at=g_at, global_res=glob_res,
                                                       class_prior=bool(s.class_prior) and r3 is not None,
                                                       class_diff=bool(s.class_diff) and fm is None, log=log)
    relax_kmax_ = float(getattr(ab.refine_particles, "last_relax_kmax", 0.0) or 0.0)   # (before any other call)
    from . import refinecore as rc
    run_shared_ = rc.run_shared(box_a, last=True) if vl.REF_SHARE_APPLIED else []   # (any class's: every class's record)
    eo = rc.engine_out()        # (the common results stage; the per-class refinements below add to its fallbacks)
    sl_info = eo.search_limits                          # the views searched, the poses the limit moved (None: off)
    mem_fb = eo.memory_fallback
    dyn_masks = eo.masks
    nomasks = list(eo.nomask) if eo.nomask else [None] * K      # the classes' maps before the solvent mask
    rep = eo.res_reported                               # the reported rule's resolutions (res: the alignment control's)
    seconds = time.perf_counter() - t0
    fit, used = eo.score, eo.used
    post = ab.refine_particles.last_post.numpy()
    iters_main = getattr(ab.refine_particles, "last_iters", None)  # (save_iterations: the classes' run's record - a
    # class refined alone below runs with iter_stats off, which resets last_iters: the job wrote no iteration record)
    if not s.soft and ab.refine_particles.last_ll is not None:   # hard: the posteriors the last pass's fits imply
        ll_ = ab.refine_particles.last_ll.nan_to_num(-1e30, neginf=-1e30)
        lpi_ = getattr(ab.refine_particles, "last_lpi", None)        # (with class_prior: the classes chose with it)
        post = torch.softmax(ll_ + (lpi_[None] if lpi_ is not None and lpi_.shape[0] == ll_.shape[1] else 0), 1).numpy()
    hist_all, guard_all = ab.refine_particles.last_history, getattr(ab.refine_particles, "last_fsc_guard", None)
    final_info = None
    from_c3d, c3d_env = [False] * K, None     # final_classes: the class's map and halves are class3d.classify's
    fc_block = final_classes_blockers(s) if (s.final_classes and r3 is not None) else []
    if fc_block:
        log(f"[hetero] final classes not applied ({', '.join(fc_block)} set: the final classification cannot honour "
            f"it); the refinement's classes are kept")
    if s.final_classes and r3 is not None and K > 1 and not hspec and fm is None and not s.soft and not fc_block:
        # the classes once more at the refined poses, by Class3D's E-step (no self-term, filtered class differences)
        from .class3d import classify, Class3DSettings
        c3d = Class3DSettings()
        z_before = z.cpu().clone()
        # the refinement's maps and solved half Volumes are replaced below by a classification's (every class: its
        # maps or, empty / one particle, none): freed now, not held through the classifications (2 x K padded spectra:
        # 4 GB for 3 classes at box 248)
        maps = hv = fscs = None
        release_cache()
        kw_ = dict(z0=z_before, half=half_t, sym=s.sym, final_box=b, seed=s.seed, reg_t=c3d.reg_t,
                   loo_folds=int(c3d.loo_folds) or 8, diff_filter=True, split_merge=int(c3d.split_merge), log=log)
        choice_ = HETERO_FINAL_CHOICE or "input"
        if choice_ == "input":      # the start classification and the input poses (no further classification)
            rz, poses_used = r3, "input"
            A, t = A0.to(A.device), t_start_t.to(t.device)
        else:
            rz = classify(clf, idx, A.cpu(), t.cpu(), K, float(s.start_res_a), **kw_)
            poses_used = "refined"
        if choice_ == "score":
            # against the start classification at the input poses. Both partitions are scored the same way at the
            # input poses: one E-step against references made from each partition without each particle's fold, the
            # partition's own class shares as the prior and the noise spectrum from its own references (the Gaussian
            # likelihood with its normalisation). The refined poses were fitted to the particles' own noise, so a
            # likelihood at those poses would favour them whatever the classes. The better-fitting partition is kept
            # (at exact poses a refinement can only add pose noise; with pose error it removes some).
            kw_s = dict(kw_, n_iter=1, split_merge=0, pi_from_z0=True,             # (their maps: small, unused)
                        final_box=min(2 * math.ceil(clf.box_a / float(s.start_res_a) + 6), b))
            cv_ = []
            for z_ in (r3.z, rz.z):
                rs = classify(clf, idx, A0.cpu(), t_start_t.cpu(), K, float(s.start_res_a),
                              **dict(kw_s, z0=z_.cpu().clone(), live=False))
                cv_.append(float(rs.history[-1].get("cv_loglik", -float("inf"))))
                rs = None
            cv0, cv1 = cv_
            log(f"[hetero] final classes: held-out log-likelihood of the refined poses' partition at the input poses "
                f"{cv1 - cv0:+.0f} against the start's")
            if cv0 > cv1:
                rz, poses_used = r3, "input"
                A, t = A0.to(A.device), t_start_t.to(t.device)

        class _Half:
            def __init__(self, x):
                self.x = x.to(dev)

            def real(self):
                return self.x
        z = rz.z.to(z.device)
        res, rep = list(res), list(rep)
        maps, hv, fscs = [None] * K, [None] * K, [None] * K
        dyn_masks, nomasks = [None] * K, [None] * K
        zero_ = torch.zeros((b, b, b), device=dev)
        c3d_env = rz.envelope
        for k in range(K):
            if rz.maps[k] is None:  # (empty or one particle: no map, half maps, FSC or resolution of its own)
                maps[k], hv[k], fscs[k] = zero_, (_Half(zero_), _Half(zero_)), torch.zeros(b // 2 + 1, device=dev)
                res[k] = rep[k] = float("nan")
                continue
            from_c3d[k] = True
            maps[k] = rz.maps[k].to(dev)
            hv[k] = (_Half(rz.halves[k][0]), _Half(rz.halves[k][1]))
            fscs[k] = rz.fsc[k].to(dev)
            res[k] = rep[k] = float(rz.res[k])
        post, fit, used = rz.post.numpy(), rz.fit.numpy().astype(np.float32), np.ones(n, bool)
        final_info = dict(changed=int((z.cpu() != z_before).sum()), iterations=rz.iterations, poses=poses_used,
                          no_map=[k + 1 for k in range(K) if rz.maps[k] is None])
        fc_poses = (A.detach().cpu().clone(), t.detach().cpu().clone())    # (the half-set check classifies at these)
        r3 = rz = None
        log(f"[hetero] final classes ({'refined' if poses_used == 'refined' else 'input'} poses): "
            f"{final_info['changed']} particles changed class, per class {torch.bincount(z.cpu(), minlength=K).tolist()}")
    class_refined = []
    rdm_hist, rdm_note = [], None           # ref_denmod in the per-class refinements: its record (per class) and note
    if int(s.class_refine_iters) > 0:
        # each class alone, through the same core as Refine3D (refinecore.engine_args, now with the one-model
        # arguments): from its members' poses and its own half maps, each half set staying in its half
        maps, hv, fscs, res = list(maps), list(hv), list(fscs), list(res)
        rep, dyn_masks = list(rep), list(dyn_masks)
        fit, used = fit.copy(), used.copy()
        zc = z.cpu()
        for k in range(K):
            m = torch.nonzero(zc == k)[:, 0]
            if str(s.references[k]) == "decoy" or len(m) < CLASS_REFINE_MIN:
                continue
            tk0 = time.perf_counter()
            hk = half_t[m]
            if min(int((hk == 0).sum()), int((hk == 1).sum())) < CLASS_REFINE_MIN // 4:
                continue
            ca = engine_args(s, src=src, img=np.asarray(img)[m.numpy()], log=log, limit_tilt=vlim or 0.0)
            ca.update(n_iter=int(s.class_refine_iters), iter_stats=False)
            if ca.get("ref_prior") is not None and rdm_note is None:
                from .refdenmod import old_job_note
                rdm_note = old_job_note(job) or ""
                if rdm_note:
                    log(f"[hetero] {rdm_note}")
            before = rep[k]
            log(f"[hetero] class {k + 1}: {len(m)} particles refined alone, {s.class_refine_iters} iterations")
            mk, Ak, tk, _, fk, rk, vk = ab.refine_particles(
                clf, idx[m], A[m], t[m], [(hv[k][0].real(), hv[k][1].real())], **ca,
                res_start=float(res[k]) if res[k] == res[k] else s.res_start_a, box=b, half=hk,
                solvent_mask=sm[k] if isinstance(sm, (list, tuple)) else sm, log=log)
            A[m], t[m] = Ak.to(A.device), tk.to(t.device)
            if ca.get("ref_prior") is not None:             # its density-modified references, labelled by class
                rdm_hist += [dict(r_, cls=k + 1) for r_ in ca["ref_prior"].history]
            maps[k], hv[k], fscs[k], res[k] = mk[0], vk[0], fk[0], rk[0]
            from_c3d[k] = False
            rep[k] = ab.refine_particles.last_res_reported[0]
            if vl.REF_SHARE_APPLIED:
                run_shared_ += [(a_, f"class {k + 1} refined alone: {w_}") for a_, w_ in rc.run_shared(box_a, last=True)]
            dyn_masks[k] = ab.refine_particles.last_masks[0]
            nomasks[k] = (ab.refine_particles.last_maps_nomask or [None])[0]
            fit[m.numpy()] = ab.refine_particles.last_score.cpu().numpy().astype(np.float32)
            used[m.numpy()] = (ab.refine_particles.last_weights > 0).numpy()
            mem_fb += list(ab.refine_particles.last_memory_fallback or ())
            pk_ = ab.refine_particles.last_pad or {}            # (the smallest padding of any run: the record's cap)
            if pk_.get("pad") is not None and (eo.pad is None or pk_["pad"] < eo.pad.get("pad", 2)):
                eo.pad = dict(pk_)
            class_refined.append(dict(cls=k + 1, particles=int(len(m)), iterations=int(s.class_refine_iters),
                                      resolution_before_a=round(float(before), 2) if before == before else None,
                                      resolution_a=round(float(rep[k]), 2) if rep[k] == rep[k] else None,
                                      seconds=round(time.perf_counter() - tk0, 1),
                                      # (min_step_deg auto acts here, one model: the classification's record says
                                      # "not measured: several models")
                                      **({"step_min": ab.refine_particles.last_step_min}
                                         if ab.refine_particles.last_step_min else {})))
        seconds = time.perf_counter() - t0
    # orientation change during the local refinement: from the pose each particle started with in its final class
    A_start = A_init[torch.arange(n), z.cpu()]
    z = z.cpu().numpy()
    rot, tilt, psi = ab.matrix_to_euler(A.cpu())
    _write_results(project, job, src, img, dict(
        rot=rot.numpy().astype(np.float32), tilt=tilt.numpy().astype(np.float32), psi=psi.numpy().astype(np.float32),
        shift_x_a=t[:, 0].cpu().numpy().astype(np.float32), shift_y_a=t[:, 1].cpu().numpy().astype(np.float32),
        cls=z.astype(np.int16), fit=fit, half=np.asarray(half).astype(np.uint8), used=used,
        **{f"prob_{k + 1}": post[:, k].astype(np.float32) for k in range(K)},
        **(iteration_columns(job, box_a, iters_main) if s.save_iterations else {}),
        **({"copy": poses["copy"].astype(np.int16)} if "copy" in poses and "celCopy" not in src.parts else {})))
    table, fsc, masks, res_cls, halves_k, corr_k = [], {}, [], [], [], []
    mask_recs = {}                  # per class: the report mask's check (a class without a dynamic mask: report_mask)
    for k in range(K):
        nk = int((z == k).sum())
        # (final_classes: a class of one particle has no map of its own - the classification makes none below two)
        has_k = nk >= 2 if (final_info is not None and k + 1 in final_info["no_map"]) else nk > 0
        h1, h2 = hv[k][0].real().nan_to_num(0), hv[k][1].real().nan_to_num(0)
        rec_k = {}
        if from_c3d[k] and has_k and dyn_masks[k] is None:
            # final_classes: classify's map is weighted by its sphere FSC; the class map is weighted instead by the
            # corrected FSC in the report mask (made at that resolution) - the curve written and reported below, as
            # Class3D's classes and Refine3D's final map (class3d.report_class_mask)
            from .class3d import report_band, report_class_mask, weighted_class_map
            cm_ = report_class_mask(maps[k], h1, h2, res[k], apix, ab.mask_diameter(clf), c3d_env, record=rec_k,
                                    log=log)
            rec_k["kind"] = "report: " + str(rec_k.get("kind"))
            f_ = ab.corrected_masked_fsc(h1, h2, cm_)
            maps[k] = weighted_class_map(h1, h2, f_, c3d_env, report_band(ab.resolution_from_fsc(f_, box_a), box_a, b))
            smask = rc.model_files(job, clf, maps[k], h1, h2, apix, res[k], mask=cm_, pre=f"class{k + 1:02d}_",
                                   log=log)
        else:
            smask = rc.model_files(job, clf, maps[k], h1, h2, apix, res[k], mask=dyn_masks[k],
                                   pre=f"class{k + 1:02d}_", empty=not has_k, nomask=nomasks[k], record=rec_k,
                                   log=log)   # (the common file stage)
        if rec_k:
            mask_recs[f"class{k + 1}"] = rec_k
        f_c, r_c = write_class_fsc(job, k + 1, h1, h2, smask, box_a, f"{job.name} class {k + 1}",
                                   sphere_masked=fscs[k]) if has_k else (torch.zeros(b // 2 + 1, device=dev), float("nan"))
        fsc[f"class{k + 1}"] = fscs[k]
        fsc[f"class{k + 1}_corrected"] = f_c
        res_cls.append(r_c)
        halves_k.append((h1.cpu(), h2.cpu()) if has_k else None)       # classNN_fsc.json: refinement_report
        corr_k.append(ab.keep_fsc_info(f_c.cpu(), f_c) if has_k else None)  # (with its bridge decision: the report)
        masks.append(smask.cpu().numpy())
        table.append(dict(cls=k + 1, reference=names[k], decoy=str(s.references[k]) == "decoy", particles=nk,
                          share=round(nk / n, 4),
                          weight=round(float(post[:, k].sum()), 1),
                          confident=int(((z == k) & (post.max(1) > 0.9)).sum()),
                          max_posterior_hist=posterior_hist(post, z, k),
                          # mask none: the corrected solvent-mask number (report_mask), as with a mask
                          resolution_a=(round(rep[k], 2) if rep[k] == rep[k] else None) if dyn_masks[k] is not None
                          else (round(r_c, 2) if r_c == r_c else None),
                          resolution_solvent_mask_a=round(r_c, 2) if r_c == r_c else None))
    for rec_ in class_refined:      # the per-class refinement's record says what the class table says: without a
        rec_["resolution_a"] = table[rec_["cls"] - 1]["resolution_a"]   # dynamic mask at its end r_c, not the sphere's
    if hels is not None:            # per class its symmetry (each half's, refined or given), crossover, filaments
        from .helical import filament_classes
        fc = filament_classes(z, hels[0].filament, K) if hels[0].filament is not None else None
        for k, (row, h_) in enumerate(zip(table, hels)):
            hs_ = _helical_summary(h_)
            hs_.pop("history", None)
            row.update(rise_a=hs_["rise_a"], twist_deg=hs_["twist_deg"], helical_sym=h_.sym,
                       crossover_a=round(180.0 * hs_["rise_a"] / abs(hs_["twist_deg"]), 1) if hs_["twist_deg"] else None,
                       **({"filaments": int(fc["per_class"][k])} if fc is not None else {}))
            hel_info["classes"][k].update(hs_, history=h_.history)
        if fc is not None:
            hel_info["filament_classes"] = {k_: v_ for k_, v_ in fc.items() if k_ != "per_class"}
        log("[hetero] helical classes: " + ", ".join(
            f"class {r_['cls']} {r_['rise_a']:.3f} A / {r_['twist_deg']:.3f} deg" + (
                f", {r_['filaments']} filaments" if "filaments" in r_ else "") for r_ in table)
            + (f"; {fc['mixed']} of {fc['n_filaments']} filaments have segments in more than one class" if fc else ""))
    # The class files are written and halves_k holds the report's copies on the host. Free the solved half
    # volumes (including the last per-class refinement's) before the independent classifications.
    starts = hv = h1 = h2 = vk = None
    repro = None
    if s.check_halves and K > 1:
        # (beyond the start: the halves' classes began from the same references, low-passed to res_start_a; with
        # joined helical iterations, beyond what those aligned to)
        lo_ = float(res_start)          # (start classes: their maps, low-passed to start_res_a)
        if final_info is not None:      # final_classes: a classification with shared references to start_res_a
            lo_ = min(lo_, float(s.start_res_a))
        for h_ in (hels or ()):
            if h_.lock_record.get("finest_align_a"):
                lo_ = min(lo_, float(h_.lock_record["finest_align_a"]))
        decoys = {i + 1 for i, r_ in enumerate(s.references) if str(r_) == "decoy"}
        hi_ = repro_band_hi(lo_, apix, [r_ if row["particles"] else float("nan") for r_, row in zip(res_cls, table)],
                            decoys)
        if hels is not None:
            from .helical import helical_masks
            m_ = helical_masks(b, apix, max(h_.outer_a for h_ in hels), 0.0, s.helical_z_percentage, dev)[1]
        elif fm is not None:     # focused: the classes differ only inside the focus mask - compared there
            m_ = fm.to(dev)
        elif final_info is not None:
            m_ = None            # the independent classifications make their own sphere
        else:
            m_ = ab.sphere_mask(b, ab.mask_diameter(clf) / 2 / apix, 3.0, dev)
        min_k = max(20, int(0.005 * n))
        hk_ = [h_ if (h_ is not None and table[k]["particles"] >= min_k) else None for k, h_ in enumerate(halves_k)]
        shares_ = [row["share"] for row in table]
        if fm is not None:
            # focused: band first, then the focus mask (with a margin), the band beyond every shell compared with the
            # references both halves shared (focus_shared_shell), decoys out of the mean (focus_difference_r)
            dk_ = [k - 1 for k in decoys]
            k_sh = focus_shared_shell(box_a, b, lo_, float(cls_args.get("align_factor", 1.0) or 1.0),
                                      # (the global pre-pass against the starts scores at this resolution; the
                                      # refinement's own global searches run for one model or helical classes only)
                                      g_res if s.global_search else None, relax_kmax_)
            kb_ = focus_check_band(box_a, b, k_sh, [r_ if (row["particles"] >= min_k and row["cls"] not in decoys)
                                                    else float("nan") for r_, row in zip(res_cls, table)])
            skip_ = focus_check_skip(len(hist_all or []), relax_kmax_)
            if skip_ is not None:
                repro = skip_
            elif kb_ is None:
                repro = dict(pairs=[], reproduced=0,
                             band_a=[round(box_a / (k_sh + FOCUS_CHECK_MARGIN_SHELLS), 2),
                                     round(FOCUS_CHECK_FINEST_PX * apix, 2)], no_band=True,
                             note=f"no band beyond {box_a / (k_sh + FOCUS_CHECK_MARGIN_SHELLS):.1f} A (every shell "
                                  f"compared with the references both halves shared"
                                  + (", and the shells the half-to-half symmetry registration compared"
                                     if relax_kmax_ else "") + ") up to the classes' resolution")
            else:
                repro = focus_difference_r(hk_, shares_, m_, box_a, *kb_, exclude=dk_)
                lo_, hi_ = box_a / kb_[0], box_a / kb_[1]
                if not repro["pairs"]:
                    repro["note"] = f"fewer than two classes with {min_k} particles or more"
            repro["role"] = "diagnostic"      # (experimental mode: a diagnostic of the split, not its validation)
            if repro.get("no_band") and "start_check" not in repro:
                q_ = _start_check_quote(project, s.references)
                if q_ is not None:
                    repro["start_check"] = q_
        elif final_info is not None:
            # final_classes: the start classification's classes, both half sets assigned against pooled references -
            # tested as Class3D tests its classes, each half set classified on its own (final_classes_check)
            t_fc = time.perf_counter()
            release_cache()
            oom_note = "class reproducibility was not measured because the half-set check ran out of GPU memory"
            repro = gpu.retry_on_oom(
                lambda: final_classes_check(clf, idx, *fc_poses, K, float(s.start_res_a), half_t, z, shares_,
                                            sym=s.sym, seed=s.seed, final_box=b, log=log),
                lambda: dict(pairs=[], reproduced=None, note=oom_note, res_a=round(float(s.start_res_a), 2)),
                on_oom=lambda e: log(f"[hetero] {oom_note}"), catch=gpu.is_oom)
            repro["seconds"] = round(time.perf_counter() - t_fc, 1)
            lo_, hi_ = box_a, float(s.start_res_a)
        else:
            repro = class_difference_r(hk_, shares_, m_, box_a, lo_, hi_, exclude=[k - 1 for k in decoys]) \
                if hi_ < lo_ else \
                dict(pairs=[], reproduced=0, band_a=[round(lo_, 2), round(hi_, 2)],
                     note=f"not measured: no band beyond {lo_:.1f} A, the resolution the halves shared")
        repro["pairs"] = [d_ for d_ in repro["pairs"] if d_["cls"] not in decoys]
        if repro["reproduced"] is not None:
            repro["reproduced"] = sum(d_["r"] >= REPRO_MIN for d_ in repro["pairs"])
        if fm is not None:
            repro["mask"] = "focus"
            if box_a / k_sh < FOCUS_CHECK_COARSE_A and not repro.get("symmetry_registered"):
                # (diagnosis only, not the verdict: there both halves' classes started from, and were first compared
                # with, the same references, so a split by noise inherits their pattern in both halves)
                co_ = focus_difference_r(hk_, shares_, m_, box_a, box_a / FOCUS_CHECK_COARSE_A, k_sh, exclude=dk_)
                repro["coarse_band"] = dict(band_a=co_["band_a"], r=[d_["r"] for d_ in co_["pairs"]
                                                                       if d_["cls"] not in decoys])
        for d_ in repro["pairs"]:
            table[d_["cls"] - 1]["reproducibility_r"] = d_["r"]
        if "note" in repro and final_info is None:   # final_classes_check logs its own notes
            log(f"[hetero] class differences between the half sets {repro['note']}")
        if repro["pairs"]:
            log("[hetero] class differences between the half sets ("
                + ("each classified on its own" if final_info is not None
                   else "each classified by its own references") + ") over "
                f"{lo_:.1f} - {hi_:.1f} A: " + ", ".join(f"class {d_['cls']} r {d_['r']:.2f}" for d_ in repro["pairs"])
                + f" - {repro['reproduced']} of {len(repro['pairs'])} reproduced (r >= {REPRO_MIN:g})")
        del m_
    tag = f"{job.name} · {n:,} particles · {K} classes · " + (
        "helical" if hels is not None else s.sym)
    labels = [f"class {k + 1}" for k in range(K)]
    report = refinement_report(job, tag, s.sym, box_a, apix, A_start, A, t, fit, used,
                               hist_all, fsc=fsc,
                               resolution_a=float(np.nanmin(res_cls)) if np.isfinite(res_cls).any() else float("nan"),
                               maps=[m.cpu().numpy() for m in maps], masks=masks, cls=z, class_labels=labels,
                               nomask=nomasks,     # (None: the class's map_nomask.mrc - model_files wrote it)
                               searched=searched_, class_res=res_cls,
                               halves=halves_k, corrected=corr_k, diameter_a=ab.mask_diameter(clf),
                               device=dev, log=log, limit_tilt=sl_info, helical=hels is not None,
                               moved_sym=str(s.relax_sym or "").strip() or None)
    report["warnings"] = search_warn + search_limits_warnings(sl_info, g_at, hint=False) + report.get("warnings", [])
    del halves_k
    if hels is not None:            # filament segments are side views by nature, and a search moves them by design
        report["warnings"] = [w for w in report.get("warnings", []) if not w.startswith("narrow range of views")
                              and "moved more than 10 degrees" not in w]
    if fm is not None:
        # (no stand-in verdict: without a band of its own the split is not measured; a collapsed one neither)
        split_ok = focus_split_verdict(repro, [row["particles"] for row in table], max(20, int(0.005 * n)),
                                       {i + 1 for i, r_ in enumerate(s.references) if str(r_) == "decoy"})
        if repro is not None and split_ok is None and repro.get("note"):
            log(f"[hetero] split not measured: {repro['note']}")
        # Focused mode: the split's verdict first among the job's warnings (the job page's Checks).
        report["warnings"] = focus_split_warnings(repro, split_ok) + report.get("warnings", [])
    elif repro is not None and final_info is not None and repro.get("note"):
        report.setdefault("warnings", []).append(repro["note"])
    elif repro is not None and final_info is not None and not repro["pairs"] \
            and sum(row["particles"] >= max(20, int(0.005 * n)) for row in table) >= 2:
        report.setdefault("warnings", []).append(
            f"the classes are not reproduced by the half sets on their own: each half set classified alone keeps "
            f"{repro.get('classes_half1', 0)} / {repro.get('classes_half2', 0)} classes, so no class difference comes "
            f"back from both; the split is not in the data at {float(s.start_res_a):g} A: try fewer classes")
    elif repro is not None and repro["pairs"] and repro["reproduced"] < min(2, len(repro["pairs"])) \
            and final_info is not None:
        rs_ = ", ".join(f"class {d_['cls']} {d_['r']:.2f}" for d_ in repro["pairs"])
        report.setdefault("warnings", []).append(
            f"the classes are not reproduced by the half sets on their own: each half set classified alone gives class "
            f"maps whose differences correlate r = {rs_} with the other's (a real difference between particles: r well "
            f"above {REPRO_MIN:g}; a split of one population by noise: ~0); try fewer classes")
    elif repro is not None and repro["pairs"] and repro["reproduced"] < min(2, len(repro["pairs"])):
        rs_ = ", ".join(f"class {d_['cls']} {d_['r']:.2f}" for d_ in repro["pairs"])
        report.setdefault("warnings", []).append(
            f"the class differences are not reproduced by the half sets: each half set's class maps (made from its own "
            f"particles against its own references) differ from their mean in ways that correlate r = {rs_} with the "
            f"other half's beyond {repro['band_a'][0]:g} A (a real difference: r well above {REPRO_MIN:g}; a split of "
            f"one population by noise: ~0). Classes of similar maps are then noise: try fewer classes")
    cv = {c["cls"]: c for c in report.pop("class_views", [])}
    cf = {c["cls"]: c for c in report.pop("class_fsc", [])}
    for row in table:
        row["scf"] = cv.get(row["cls"], {}).get("scf")
        row.update({k_: v_ for k_, v_ in cf.get(row["cls"], {}).items() if k_ != "cls"})
    sharp = _sharpen_job_maps(project, job, s, classes=tuple(r_["cls"] for r_ in table if r_["particles"] >= 100),
                              log=log)
    for row in table:                                 # each class's sharpened resolution / B-factor in its row
        sr = sharp.get(str(row["cls"]), {})
        if "resolution_a" in sr:
            row.update(sharpened_resolution_a=sr["resolution_a"], b_factor=sr["b_factor"])
    hist = class_outputs(job, [dict(it=h["it"], pops=h["pops"], res=h.get("res")) for h in report.get("history", [])
                               if "pops" in h], table, tag)
    summ = dict(particles=int(n), start=start_, **({"start_poses": "global search (no poses)"} if no_poses else {}),
                **({"final_classes": final_info} if final_info else {}),
                **({"final_classes_not_applied": fc_block} if fc_block else {}),
                duplicates_removed=n_dup, duplicate_distance_a=round(dist, 1),
                sym=s.sym, apix=round(apix, 4), box=b, seconds=round(seconds, 1), **report,
                **({"reproducibility": repro} if repro is not None else {}),
                **({"split_reproduced": split_ok} if fm is not None else {}),
                **({"helical": hel_info} if hel_info is not None else {}),
                **({"sharpened": sharp} if sharp else {}), **class_summary(project, job, table, hist),
                **({"search_limits": dict(sl_info)} if sl_info else {}))
    eo.soft_final, eo.fsc_guard = None, guard_all       # (the classification's own; per-class runs: class_refinement)
    solvent_mask_summary(summ, mask_recs)
    rc.close_summary(summ, eo, apix)
    if fc_block:                # (the log's notice, on the page too: the classes are the refinement's, not the start's)
        summ["warnings"] = list(summ.get("warnings") or []) + [final_classes_warning(fc_block)]
    from .jobs_class2d import note_blanked
    note_blanked(clf, summ)                         # images the loader set to zero, a working box below the loaded one
    rc.reduced_box_summary(summ, rc.reduced_box_note(clf))
    first_ref = next((r for r in s.references if str(r) not in ("decoy", "lattice")), None)
    # one record per class, each from its own crossing (a class's fine crossing must not qualify another's: U05); the
    # job's record is the least favourable class's. The class table holds them, so class_summary's copy is updated too
    if class_refined:
        summ["class_refinement"] = class_refined
    if rdm_hist:
        summ["ref_denmod"] = rdm_hist
    if rdm_note:
        summ["ref_denmod_note"] = rdm_note
    from .jobspec import retired_note
    if retired_note(job):                       # (a removed setting value: what ran instead)
        summ["retired_note"] = retired_note(job)
    shared_ = [(vl.align_limit_a(box_a, res_start, b), "every class's halves started from one map")] + (
        [(g_res, "global search of both halves against one map")]
        if searched_ and hels is None else []) + run_shared_
    sel_ = None
    if final_info is not None:      # the final classes: both halves assigned against one pooled reference per class
        shared_.append((float(s.start_res_a), "both halves assigned to classes against one pooled reference"))
        sel_ = (f"FSC is selection-dependent: both half sets were assigned to classes against one pooled reference "
                f"per class, to {float(s.start_res_a):g} A (final_classes), so a class's final half maps are not "
                f"independent of that choice; {vl.CLASS_ADVICE}.")
    vl.attach_classes(project, job, summ, table, log=log, box_a=box_a, qj=qj, pj=pj, src=src,
                      img=img, half=half, history=vh, fresh=searched_ or qj is None,
                      start=vl.start_info(project, str(first_ref).split(":")[0] if first_ref else None, src),
                      shared=shared_, **({"selection": sel_} if sel_ else {}),
                      extra=vl.helical_reasons() if hel_info is not None else ())   # helical classes: at most unknown
    region_record(project, job, summ, img_rf, log)
    project.set_status(job, "finished", summ)
    log("[hetero] " + ", ".join(f"class {r['cls']}: {r['particles']} ({r['resolution_solvent_mask_a']} A)" for r in table))
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    return summ
