# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HeteroRefine job: settings, helical classes, the half-set checks, decoy maps, run_hetero_refine. Moved from jobs.py;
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
from . import maputil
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
    _helical_summary, _posed_particles, _reference_map, helical_poses, helix_jobs, map_to_box, mask_jobs,
    search_limits_warnings, solvent_mask_arg
)


# ------------------------------------------------------------------------------------------- HeteroRefine
@dataclass
class HeteroRefineSettings(RefineCore):
    # the core settings the engine runs with one model only (refinecore.several_models_unsupported: density-modified
    # references, local regularisation, several poses per particle, the soft final iteration, noise per micrograph)
    # act in the per-class refinement after the classification (class_refine_iters); without it they are refused
    # when the job is made (hetero_refine_job). The Ewald correction: its sign test and per-class maps are not written.
    # Evidence behind the help below: particle_scale off - with decoy classes the scale let them take the real class's
    # particles (HCN1 39k, references map + 2 decoys, one run: real class 31.6k -> 9.2k); subpixel off - no gain
    # measured per class (HCN1 with 2 decoys: 31.5k, 6.4 A either way; the classes align at the worst class's
    # resolution, ~20 A there); decoys - on 153k unselected particles, references (ab initio map, decoy, decoy)
    # gathered most of the particles that fit the map (MapScore) in one class, three copies of the map (a start now
    # refused) spread them over all three classes.
    UNSUPPORTED: ClassVar[dict] = {"ewald": "not with several classes",
                                   # (no mode starts from the input poses: records/benchmarks/hetero-folds.md)
                                   "prior_deg": "every particle searches every map anew: the input poses are not used",
                                   "prior_a": "every particle searches every map anew: the input poses are not used"}
    VERSION: ClassVar[int] = 7      # 2: search_new (older jobs: off, as they ran - migrate)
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
    particle_scale: bool = False    # off here: with decoy classes the scale lets them take the real class's particles
    subpixel: bool = False          # off here: no gain was measured per class (the classes align at the worst class's
                                    # resolution)
    references: tuple = ()          # different maps, one per class: job numbers ("12") or "job:class" ("25:2" =
                                    # InitialModel model 2, "30:3" = HeteroRefine class 3); a map given twice is
                                    # refused (for K maps of one data set make an InitialModel with K classes);
                                    # "decoy": a junk class (a decoy reference) - the first map with
                                    # its phases randomised beyond decoy_res_a (its size and power, no structure), so
                                    # particles that fit no structure gather there. Which
                                    # class ends up clean is decided by the data, not by the reference it started
                                    # from: judge the classes by their maps and resolution.
                                    # "lattice" (helical classification): a cylinder carrying that class's helical
                                    # lattice (its helical_rise_a / helical_twist_deg; no map needed)
    sym: str = "C1"                 # point-group symmetry, the user's choice
    n_iter: int = 12                # iterations
    res_start_a: float = 20.0       # first alignment / comparison resolution
    global_search: bool = True      # first iteration: every particle searches all orientations and shifts (up to a
                                    # tenth of the particle diameter from the extraction centre) against every
                                    # reference, and starts in the class it fits best; the input poses are used only
                                    # by helical classes (searched within the helical priors from them). Off only for
                                    # helical classes, which then start from the poses' orientation
    global_res_a: float = 15.0      # resolution of that search (A)
    search_new: bool = False        # made on an InitialModel that drew max_particles of its input at random: every
                                    # particle of that input, not only the drawn ones (every particle searches all
                                    # orientations anyway). Set True then, unless given (jobinputs.make_drawn / apply);
                                    # limited as Refine3D's (jobinputs.model_input_scope). Not with helical classes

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
            params.setdefault("class_diff", False)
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
    seed: int = 0                   # random seed (the decoys' random phases, the small noise added to starting maps
                                    # and the helical starting rotations)
    class_diff: bool = False        # each class's reference = the classes' mean + its difference from the mean filtered by
                                    # that difference's own half-set FSC (Class3D's diff_filter); off: the classes' half
                                    # maps (not FSC-weighted with several classes)
    decoy_res_a: float = 30.0       # "decoy" references keep the first reference only to this resolution (A)
    check_halves: bool = True       # say whether the class differences are in the data: each gold-standard half set is
                                    # classified by its own references only, so the class maps' differences from their
                                    # mean, correlated between the halves beyond the start resolution, are ~0 for a split
                                    # of one population by noise and well above it for a real one (no extra run)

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


def check_hetero_refine(s, project=None) -> None:
    """HeteroRefine's settings refusals (hetero_refine_job, check_job, an edit in place, and the run itself); with the
    project, references naming one job differently ("12", "012", its folder name) count as one map."""
    from .jobs_refine3d import regulariser_refusal
    regulariser_refusal(s)
    from .helical import z_percentage_refusal
    rise = s.helical_rise_a if isinstance(s.helical_rise_a, (list, tuple)) else (s.helical_rise_a,)
    if any(float(x or 0) > 0 for x in rise):    # (one rise per class; the setting is not judged without a helix)
        z_percentage_refusal(s.helical_z_percentage)
    if any(float(x or 0) > 0 for x in (s.helical_rise_a or ())):
        from .jobs_refine3d import helical_mask_refusal
        helical_mask_refusal(s.mask)
    helical = any(float(x or 0) > 0 for x in (s.helical_rise_a or ()))
    if not helical and not s.global_search:
        raise ValueError("global_search off: every particle searches all orientations and shifts against every map "
                         "(the input poses are not used); only helical classes start from their poses")
    if any(str(r).strip() == "lattice" for r in s.references or ()) and not helical:
        raise ValueError("\"lattice\" references need the classes' helical rise and twist")
    if s.references and all(str(r).strip() in ("decoy", "lattice") for r in s.references) and \
            any(str(r).strip() == "decoy" for r in s.references):
        raise ValueError("multi-model refinement needs at least one map among the references (decoys are made from it)")
    for k in ("prior_deg", "prior_a"):
        if float(getattr(s, k) or 0) != float(HeteroRefineSettings.__dataclass_fields__[k].default or 0):
            raise ValueError(f"{k}: every particle searches every map anew - the input poses are not used")
    if not helical and repeated_maps(s.references, project):
        raise ValueError(f"the references repeat a map ({', '.join(repeated_maps(s.references, project))}): multi-model "
                         f"refinement sorts the particles among different maps, one per class - make an InitialModel "
                         f"with {len(s.references)} classes first and give its classes as the references")


def scope_rows(project, src, scope, qtype: str = "") -> np.ndarray:
    """The rows of src (sorted) that scope names: uids (an array), or a poses job's particles table (uid, and copy
    where both it and src hold symmetry copies: one copy chosen keeps that copy only; a TemplateMatch table's uids as
    its extraction has them, jobs_sources.template_match_uids)."""
    uid = src.parts["celUid"].to_numpy(np.int64)
    if not hasattr(scope, "keys"):
        return np.flatnonzero(np.isin(uid, np.asarray(scope, np.int64)))
    su = np.asarray(scope["uid"], np.int64)
    if qtype == "TemplateMatch" and "x_a" in scope:
        from .jobs_sources import template_match_uids
        su = np.asarray(template_match_uids(project, scope, uid), np.int64)
    if "copy" in scope and "celCopy" in src.parts:
        import pandas as pd
        have = pd.MultiIndex.from_arrays([uid, src.parts["celCopy"].to_numpy(np.int64)])
        return np.flatnonzero(have.isin(pd.MultiIndex.from_arrays([su, np.asarray(scope["copy"], np.int64)])))
    return np.flatnonzero(np.isin(uid, su))


def repeated_maps(references, project=None) -> list:
    """The map references given more than once ("12" and "12:1" are one map; "decoy" / "lattice" are not maps); with
    the project, each job named by its id ("012", a folder name: the same job)."""
    seen, out = set(), []
    for r in references or ():
        r = str(r).strip()
        if r in ("decoy", "lattice"):
            continue
        j_, _, c_ = r.partition(":")
        if project is not None:
            try:
                j_ = str(project.job(j_.strip()).id)
            except Exception:       # (a reference naming no job: refused elsewhere)
                pass
        c_ = c_.strip() or "1"
        key = f"{j_.strip()}:{int(c_) if c_.isdigit() else c_}"
        if key in seen and r not in out:
            out.append(r)
        seen.add(key)
    return out


def hetero_refine_job(project: Project, particles, poses, s: HeteroRefineSettings, label: str = "") -> Job:
    """Multi-model refinement (heterogeneous refinement, Punjani et al. 2017; RELION's 3D classification with alignment): particles are split among K
    different reference maps, each class refined with its own poses, half maps and FSC. particles: an Extract / Polish /
    Select job (or a job whose particles they are); every particle's orientation, shift and class come from its global
    search against every reference. poses: used by helical classes only (segments start at their traced directions);
    otherwise accepted and not used - the run says so (the K maps' frames are their own, and a consensus pose of one
    structure misplaces another: records/benchmarks/hetero-folds.md)."""
    if len(s.references) < 2:
        raise ValueError("multi-model refinement needs at least two reference maps")
    alone = {k: getattr(s, k) for k in several_models_unsupported()
             if getattr(s, k) != HeteroRefineSettings.__dataclass_fields__[k].default}
    if alone and int(s.class_refine_iters) <= 0:
        raise ValueError(f"{', '.join(sorted(alone))}: the engine runs these with one model only - they act in the "
                         "per-class refinement after the classification: set class_refine_iters above 0")
    if int(s.class_refine_iters) > 0 and (s.soft or any(float(x or 0) > 0 for x in (s.helical_rise_a or ()))):
        raise ValueError("class_refine_iters: not with soft classes or helical classes")
    check_hetero_refine(s, project)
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
    p = project.job(particles)
    q = None if poses in (None, "", 0, "none") else project.job(poses)     # (not helical: kept as given, not used)
    # its global search at max(global_res_a, 0.75 res_start_a): skipped only for helical classes that start from
    # helical poses with no search (no lattice references, global_search off)
    from .jobs_refine3d import helical_poses
    if not (hel and q is not None and not s.global_search and not any(str(r) == "lattice" for r in s.references)
            and helical_poses(project, q)):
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
    head = [p] + ([q] if q is not None else [])
    ins = head + [r for i, r in enumerate(refs) if r.id not in [x.id for x in head + refs[:i]]]
    ins += [m for m in mask_jobs(project, s.mask) + helix_jobs(project, s.helix)
            if m.id not in [x.id for x in ins]]
    return project.new_job("HeteroRefine", dict(params_of(s), references=[str(r) for r in s.references], particles=p.id,
                                                poses=q.id if q is not None else None), ins,
                           label or f"K{len(s.references)}{'_hel' if hel else ''}_on{p.id:03d}")


HETERO_START_POWER = None      # (research) HeteroRefine start maps: None - scaled to one amplitude at res_start_a - 2 x
                               # res_start_a; "shells" - then each map's amplitude matched to the first's shell by
                               # shell to the finer of global_res_a / res_start_a (no map wins the first assignment by
                               # having less power in the search band)
HETERO_CLASS_POWER = "auto"    # refine_particles class_power: "auto" - "match" with helical classes (every class's
                               # references at one power per shell in each half), "own" otherwise; "match" / "own".
                               # Tau PHF / SF (case t1, 71,325 segments, the two lists as start classes, poses of a
                               # consensus refinement): own 74.0 % of segments in their list's class (the minority
                               # class's map, washed out, takes ever more segments: 16.5k -> 30.1k), match 83.7 %
                               # (22.5k; truth 15.6k)
HETERO_CLASS_LABELS0 = None    # (research) {uid: class (0-based)}: the start classes (refine_particles class_labels0 - the
                               # first pass's references are those classes' half maps at the given poses; needs poses)
HETERO_NOPOSE_GLOBAL_AT = tuple(int(x) for x in os.environ.get("CELERIS_HETERO_NOPOSE_GLOBAL_AT", "").split(",")
                                if x.strip())
                               # (research) HeteroRefine without poses: iterations (1-based, from 2) at which every class
                               # searches all orientations again (abinitio.refine_particles global_at with several
                               # models); empty: the first search only (the default: iterations 2 and 3 changed the
                               # ARI by +0.010 / +0.001 on two synthetic 40k mixtures and 0.38 -> 0.34 on EMPIAR-10076)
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
    # (one key per (micrograph, filament): movie * 100000 + tube joined filaments of an import numbered past 100000)
    key = np.unique(np.stack([parts["celMovie"].to_numpy(np.int64)[img],
                              parts["rlnHelicalTubeID"].to_numpy(np.int64)[img]], 1), axis=0, return_inverse=True)[1]
    key = np.asarray(key).reshape(-1)
    o = np.lexsort((tr, key))
    d = np.diff(tr[o])
    same = (np.diff(key[o]) == 0) & (d > 0)
    if not same.any():
        return 1.0
    return float(max(1.0, box_a / float(np.median(d[same]))))


START_SEARCH_RES_A = 30.0     # first resolution of a searched helical start (jobs_refine3d.START_SEARCH)


def _class_power(hels) -> str:
    """refine_particles' class_power for this run (HETERO_CLASS_POWER; auto: match with helical classes)."""
    if HETERO_CLASS_POWER in ("own", "match"):
        return HETERO_CLASS_POWER
    return "match" if hels is not None else "own"


def _research_labels0(src, img) -> dict:
    """(research) HETERO_CLASS_LABELS0 as refine_particles' class_labels0 in the run's row order ({} when unset)."""
    if not HETERO_CLASS_LABELS0:
        return {}
    uid = src.parts["celUid"].to_numpy(np.int64)[np.asarray(img)]
    lab = np.array([int(HETERO_CLASS_LABELS0.get(int(u), 0)) for u in uid])
    return {"class_labels0": torch.as_tensor(lab).long()}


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
    pick = project.ancestor(pj, ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "TemplateMatch", "FilamentPick",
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
    exclude: classes (0-based) left out of the mean and of the pairs - decoys: a decoy's contrast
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
    # two live classes: their differences from the mean are one map up to sign and scale - one measurement, said once
    out["one_difference"] = len(live) == 2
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


GLOBAL_CAND16 = 16              # the global search per reference: the 16 best orientations of a float16 scan scored
                                # again in float32 at every offset (abinitio.global_search cand16; 0: the float32 scan).
                                # EMPIAR-10076 subset, 80,509 particles x 69 offsets at 15 A (RTX 4500 Ada), per reference:
                                # 307 -> 72 s, 0 orientations and 0 offsets other than the float32 scan's; the job's search
                                # of 3 references 903 -> 209 s
NO_POSE_SHIFT_FRAC = 0.1        # without poses: the global search's shifts reach this share of the particle diameter
#                                 from the extraction centre (Refine3D's global_shift_a default from a map alone)
NO_POSE_SCALE_SUBSET = 2000     # ... particles whose own global search sets the first reference's scale


def no_pose_shifts(res_a: float, diameter_a: float) -> torch.Tensor:
    """The offsets (A, (S, 2)) a HeteroRefine without poses searches with every orientation: a square grid of step
    res_a / 2 inside a circle of NO_POSE_SHIFT_FRAC x the particle diameter (Refine3D's start from a map alone,
    jobs_refine3d._search_from_map, steps res / 4 with one map; with K maps the search costs K times as much, and the
    finer grid was not better on both sets: two synthetic 40k mixtures at 15 A, step 7.5 vs 3.75 A, adjusted Rand index
    0.578 vs 0.603 and 0.273 vs 0.261, 2.2-2.3x faster; the local refinement that follows refines the shifts). A
    range under one step (a particle under 75 A at the 15 A default) is searched at its own length, one step each way,
    as jobs_refine3d.map_search_shifts: it was the single shift (0, 0) before, so no shift was searched at all."""
    r = NO_POSE_SHIFT_FRAC * float(diameter_a)
    st = float(os.environ.get("CELERIS_HETERO_NOPOSE_SHIFT_STEP_A") or 0) or float(res_a) / 2   # (research override)
    k = int(r // st)
    if k == 0 and r > 0:
        k, st = 1, r
    g1 = torch.arange(-k, k + 1, dtype=torch.float32) * st
    sh = torch.stack(torch.meshgrid(g1, g1, indexing="xy"), -1).reshape(-1, 2)
    return sh[sh.norm(dim=1) <= r + 1e-3]


def upstream_shifts_outside(project: Project, pj, qj, src, reach_a: float) -> dict | None:
    """How many of the particles (src: pj's rows) are centred in the poses job qj farther from their extraction
    centre than the global search reaches (reach_a). A particle's offset is its aligned centre in qj minus its centre
    in pj, matched by uid (and copy where both hold copies), as Refine3D's starting shift (jobs_refine3d.
    _posed_particles). The poses are not used by the search, which looks only within reach_a of the extraction
    centre; the input's offsets are not bounded by it: Class2D's reach a quarter of the diameter (Params
    max_offset_a), 2.5 x NO_POSE_SHIFT_FRAC, a refinement's accumulated shift has no cap. None: no shifts to read."""
    from .jobrules import PICK_POSE_JOBS
    from .jobs_refine3d import pose_particles
    from .jobs_sources import _centres, match_rows, polish_track_offsets, template_match_uids
    poses = project.table(qj, "particles").read()
    at_picks = qj.type in PICK_POSE_JOBS and "x_a" in poses     # (its own table: the centres its poses are at)
    if "shift_x_a" not in poses or "shift_y_a" not in poses or not len(poses.get("uid", ())):
        return None
    uid = src.parts["celUid"].to_numpy(np.int64)
    cp = src.parts["celCopy"].to_numpy(np.int64) if "celCopy" in src.parts else None
    if at_picks:
        poses["uid"] = template_match_uids(project, poses, uid)
    pc = poses.get("copy")
    if cp is not None and pc is None and (cp > 0).any():
        return None                 # (copies against one pose per particle: Refine3D refuses it, no centre to compare)
    row = match_rows(poses["uid"], pc, uid, cp)
    ok = row >= 0
    if not ok.any():
        return None
    row, cq = row[ok], None if cp is None else cp[ok]
    pu = np.asarray(poses["uid"], np.int64)[row]
    c_new = _centres(project, pj, uid[ok], cq)
    if at_picks:
        c_al, on = np.stack([poses["x_a"][row], poses["y_a"][row]], 1).astype(np.float64), qj
    else:
        on = pose_particles(project, qj)
        c_al = _centres(project, on, pu, None if pc is None else np.asarray(pc, np.int64)[row])
    off = polish_track_offsets(project, pj, uid[ok], cq, on)
    if off is not None:
        c_new = c_new - off
    d = np.linalg.norm(c_al + np.stack([poses["shift_x_a"][row], poses["shift_y_a"][row]], 1) - c_new, axis=1)
    d = d[np.isfinite(d)]           # (a pose without a finite shift has no centre to compare)
    if not len(d):
        return None
    out = int((d > reach_a + 1e-3).sum())
    return dict(poses=qj.name, particles=len(d), outside=out, share=round(out / len(d), 4),
                reach_a=round(float(reach_a), 1), median_a=round(float(np.median(d)), 1),
                max_a=round(float(d.max()), 1))


def retired_warnings(retired) -> list[str]:
    """One warning per class the classification removed while it still held particles (abinitio.class_floor; a
    class removed with none says nothing): what it held, when and why, and what the user can do."""
    last = {}
    for r_ in retired or ():                    # (an iteration redone after running out of memory: the last record)
        last[r_["cls"]] = r_
    return [f"class {c} was removed after iteration {r_['iteration']} while it held {r_['particles']:,} particles "
            f"({r_['why']}): they went to the other classes; check its starting map or give fewer references"
            for c, r_ in sorted(last.items()) if r_["particles"] > 0]


def copies_warning(src, img, name: str) -> str | None:
    """The warning of a search without poses on symmetry-expanded particles (rows with celCopy > 0: an expanded
    Subtract's region images; a SymExpand job as particles is one row per particle, particle_source): each copy is a
    particle of its own there - the poses that relate the copies are not used - so the class counts are of copies;
    copies that share one image (the same image name for a uid) are the same search repeated. None: no copies."""
    parts = src.parts
    rows = np.asarray(img)
    if "celCopy" not in parts or not (np.nan_to_num(parts["celCopy"].to_numpy(np.float64))[rows] > 0).any():
        return None
    same = "rlnImageName" in parts and bool(parts[["celUid", "rlnImageName"]].iloc[rows].duplicated().any())
    return (f"the particles of {name} are symmetry copies: every copy searches all orientations against every "
            f"reference as a particle of its own, without the poses that relate the copies, so the class counts are "
            f"of copies" + ("; copies that share an image repeat the same search, and the particles before the "
                            "symmetry expansion are searched once each" if same else ""))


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
                                          tilt_limit=0.0 if vlim is None else vlim.to(dev), cand16=GLOBAL_CAND16)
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
                                                 tilt_limit=0.0 if vlim is None else vlim.to(dev),
                                                 cand16=GLOBAL_CAND16)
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
    """Refuse a fixed solvent mask (as the engine uses it) whose weights are exactly zero over every
    non-zero voxel of a start: that class would start from nothing. Soft weights are not thresholded."""
    if mask is None or isinstance(mask, str):
        return
    ms = mask if isinstance(mask, (list, tuple)) else [mask] * len(starts)
    for st, m, nm in zip(starts, ms, names):
        if st is None or m is None or isinstance(m, str):
            continue
        st = torch.as_tensor(st)
        w = torch.as_tensor(m, device=st.device).float()
        if float(w.expand_as(st)[st != 0].to(gpu.wide(st.device)).sum()) == 0.0:    # (float32 on MPS: no float64)
            raise ValueError(f"HeteroRefine: the mask covers none of reference {nm}'s start (its weights are zero "
                             f"wherever the start has density): give a mask made on these references")


def hetero_mask_frame(project: Project, qj, like):
    """The frame a HeteroRefine's given solvent mask is put in (jobs.load_mask frame): that of the poses'
    maps, else (no poses) that of the map the first class starts from (like: hetero_mask_like) - the starts are the
    reference maps as stored, so a reference in a region's frame keeps its masks there (with frame None, the consensus
    frame, a mask stamped as a region-frame class map was moved off it by the region's centre)."""
    from .frames import frame_of
    if qj is not None:
        return frame_of(project, qj)
    return frame_of(project, like) if like is not None else None


@logged
@maputil.shared_band_job
def run_hetero_refine(project: Project, job, log=print) -> dict:
    """HeteroRefine starts from K different maps (never one map K times: hetero_refine_job refuses it).
    Each class starts from its reference low-passed to res_start_a. With global_search, every particle first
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
    check_hetero_refine(s, project)     # (a job restarted in place, or made before these refusals, too)
    qj = project.job(job.params["poses"]) if job.params.get("poses") not in (None, "", 0, "none") else None
    scope_ = None                       # (the uids of the poses job's particles: which particles, not their poses)
    qpose_ = None                       # (that poses job: how far its centres lie from the searched range, below)
    if qj is not None and not hspec:    # (poses: helical classes only - every other particle searches every map)
        if s.search_new and s.global_search:     # (an InitialModel's whole input: the uids it was given; None: all)
            from .jobinputs_core import model_input_scope
            scope_ = model_input_scope(project, pj, qj)
        else:
            scope_ = project.table(qj, "particles").read()   # (rows by uid, and by copy where the poses have copies)
        log(f"[hetero] the poses of {qj.name} are not used: every particle of {pj.name}"
            f"{'' if scope_ is None else ' that ' + qj.name + ' holds'} searches all orientations and shifts against "
            f"every reference")
        qname_, qj_type_, qpose_, qj = qj.name, qj.type, qj, None
    refuse_ = region_frame_refusal(project, qj, pj)
    if refuse_:
        raise ValueError(refuse_)
    L = None
    no_poses = qj is None and not hspec     # (poses and classes from the global search against every map)
    if qj is None:                  # helical: segments start at their traced directions, searched within the priors;
        # without poses (not helical): every particle searches all orientations and shifts against every reference.
        # Duplicate picks out before the split, as every route (Refine3D from a map alone too)
        src = particle_source(project, pj)
        if scope_ is not None:
            keep_ = scope_rows(project, src, scope_, qj_type_)
            log(f"[hetero] {len(keep_):,} of the {src.N:,} particles of {pj.name} are those of {qname_}")
            if not len(keep_):
                raise ValueError(f"none of the particles of {pj.name} is among those of {qname_}")
            src.subset(keep_)                       # (in place)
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
    idx = torch.as_tensor(img)
    if half is None:                                  # per image: the copies of a particle in the same half
        half = (torch.randperm(clf.N, generator=torch.Generator().manual_seed(1)) % 2).numpy()[img]
        if no_poses and "celCopy" in src.parts:       # (symmetry copies as rows of their own: one half per particle)
            _, first_, inv_ = np.unique(src.parts["celUid"].to_numpy(np.int64)[img], return_index=True,
                                        return_inverse=True)
            half = np.asarray(half)[first_][inv_.reshape(-1)]
    half_t = torch.as_tensor(half).long()
    if no_poses:
        log(f"[hetero] no poses: {n:,} particles search all orientations and shifts against the {K} references")
    copy_warn = [w_ for w_ in [copies_warning(src, img, pj.name)] if w_ and no_poses]   # (said, no algorithm change)
    for w_ in copy_warn:
        log(f"[hetero] {w_}")
    ups_ = None                     # (the given poses' centres the search does not reach: said and recorded)
    if no_poses and qpose_ is not None and s.global_search:
        try:
            ups_ = upstream_shifts_outside(project, pj, qpose_, src, NO_POSE_SHIFT_FRAC * float(clf.p.diameter_a))
        except Exception as e:      # (a check: never fails the job)
            log(f"[hetero] the centres of {qpose_.name} were not compared with the searched range: {e}")
        if ups_ is not None and ups_["outside"]:
            log(f"[hetero] {ups_['outside']:,} of the {ups_['particles']:,} particles ({100 * ups_['share']:.1f} %) "
                f"are centred in {qpose_.name} more than {ups_['reach_a']:g} A from their extraction centre, farther "
                f"than the search reaches: an Extract with recenter set to {qpose_.name} cuts them at those centres")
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
    elif no_poses and len(maps) > 1 and fixed_mask:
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
    start_warn = []                 # (references that look like one structure: a warning only, startmaps)
    if hels is None and len(maps) >= 2:
        from .startmaps import similar_pairs, similar_warning
        try:
            start_warn = [similar_warning(i, j) for i, j, _ in similar_pairs(
                {i + 1: vols[i].float().cpu().numpy() for i in maps}, apix, log)]
        except Exception as e:      # (a check: never fails the job)
            log(f"[start maps] the references were not compared: {e}")
    from .viewlimit import from_settings as view_limit_of
    vlim = view_limit_of(s, hels[0].sym if hels is not None else s.sym)    # the views searched (None: all)
    # the global search's resolution, below; on a box only the run knows (a workflow or a Live round made before it)
    # no coarser than the box (refinecore.runtime_search_res)
    glob_res, search_warn = float(s.global_res_a), []
    g_res = max(glob_res, s.res_start_a * 0.75)
    if no_poses or s.global_search or hels is not None or vlim is not None:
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
    if hel_info is not None and hel_info.get("start_poses") == "searched" and res_start < START_SEARCH_RES_A \
            and res_start == HeteroRefineSettings.res_start_a:          # (a res_start_a of the user's own is kept)
        # (as Refine3D's searched start, jobs_refine3d.START_SEARCH: from a finer first resolution the search put the
        # segments in register with the start map's grooves and settled at 15.8 - 17.9 A on TMV; from 30 A 3.45 A)
        log(f"[hetero] start poses searched: the first iteration at {START_SEARCH_RES_A:g} A (res_start_a "
            f"{res_start:g} A is not used before the search has put the segments in register)")
        res_start = START_SEARCH_RES_A
        hel_info["start_search"]["res_start_a"] = START_SEARCH_RES_A
    # (every class's halves from one map: the band its record declares, abinitio.leak_dip)
    band = rc_.set_shared_band(dict(limit_a=float(vl.align_limit_a(box_a, res_start, b)), start_a=float(res_start),
                                    source="start"), box_a)
    inits = []
    g = torch.Generator().manual_seed(s.seed + 3)
    for i, v in enumerate(vols):
        V = ab.Volume(b, dev, pad=ab.auto_pad(b, K, dev), grid_correct=True)
        vv = v.to(dev)
        if ((no_poses and not searched_refs[i])
                or any(str(s.references[j]) == str(s.references[i]) for j in range(i))):
            # a repeated reference: a little independent noise beyond res_start so the copies can separate
            vv = vv + 0.05 * vv.std() * torch.randn(vv.shape, generator=g).to(dev)
        V.set_real(vv)
        ab.lowpass(V, res_start, box_a)
        inits.append(V)
    A = A0[:, None].expand(n, K, 3, 3).contiguous()
    z0 = None
    g_at = ()
    if hels is not None:        # helical: the search within the priors, per class, inside the refinement
        g_at = (1, 2) if (s.global_search or qj is None or hel_info.get("start_poses") == "searched") else ()
        if any(str(r) == "lattice" for r in s.references):
            g_at = tuple(range(1, max(2, s.helical_lock_iters + 2) + 1))
    elif s.global_search:
        step = ab.global_step(g_res, clf.p.diameter_a)
        lls = []
        Ag, Tg = [], []
        sh_ = no_pose_shifts(g_res, clf.p.diameter_a) if no_poses else None
        tg0 = time.perf_counter()
        for i, V in enumerate(inits):
            if sh_ is None:
                Ai, ll, _ = ab.global_search(clf, idx, A0, t, [V, V], half_t, g_res, step, box=b, log=log,
                                             tilt_limit=0.0 if vlim is None else vlim.to(dev), cand16=GLOBAL_CAND16)
            else:                   # no poses: shifts searched too, on the band's box (as Refine3D's start from a map)
                bs_, Vs_ = _band_reference(V, b, g_res, box_a, dev)
                Ai, ll, _, ti = ab.global_search(clf, idx, A0, t, [Vs_, Vs_], half_t, g_res, step, box=bs_, log=log,
                                                 shifts=sh_, tilt_limit=0.0 if vlim is None else vlim.to(dev),
                                                 cand16=GLOBAL_CAND16)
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
    searched_ = bool(g_at) or bool(s.global_search and hels is None)   # (a global search ran)
    A_init = A.clone()
    sm = solvent_mask_arg(project, s.mask, b, box_a / b, [V.real() for V in inits], res_start,
                          clf.p.diameter_a, log=log, frame=fr_, like=like_, rf=img_rf,
                          rf_like=like_ if img_rf is not None else None)
    # the starts as real maps (what refine_particles takes from a Volume: its real()), the start Volumes' padded
    # spectra freed before the refinement (K x 64 b^3 bytes: 2.0 GB for 3 classes at box 248)
    starts = [V.real() for V in inits]
    if hels is None:                # (helical: the engine replaces the mask with its cylinder)
        mask_overlap_refusal(starts, sm if fixed_mask else None, names)    # (a given mask; static ones are the starts')
    inits = V = vv = None
    cls_args = engine_args(s, several=True, log=log, limit_tilt=vlim or 0.0)
    if cls_args.get("particle_scale") and any(str(r_) == "decoy" for r_ in s.references):
        # with decoy classes the contrast scale lets a decoy fit any particle (HCN1, map + 2 decoys: the real class
        # 31.6k -> 9.2k): the classification runs without it, the per-class refinement (class_refine_iters) with it
        cls_args["particle_scale"] = False
        log("[hetero] particle_scale: off in the classification (decoy classes), on in the per-class refinement")
    from . import refinecore as rc
    maps, A, t, z, fscs, res, hv = ab.refine_particles(clf, idx, A, t, starts, z=z0, **cls_args,
                                                       res_start=res_start, box=b, half=half_t, soft=s.soft,
                                                       solvent_mask=sm, helical=hels,
                                                       global_at=g_at, global_res=glob_res,
                                                       class_diff=bool(s.class_diff), log=log,
                                                       class_power=_class_power(hels),
                                                       **_research_labels0(src, img))
    cpow_ = dict(getattr(ab.refine_particles, "last_class_power", None) or {})    # (the per-class runs below reset it)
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
    retired_ = list(getattr(ab.refine_particles, "last_retired", None) or ())   # (class_floor: the classes removed)
    iters_main = getattr(ab.refine_particles, "last_iters", None)  # (save_iterations: the classes' run's record - a
    # class refined alone below runs with iter_stats off, which resets last_iters: the job wrote no iteration record)
    if not s.soft and ab.refine_particles.last_ll is not None:   # hard: the posteriors the last pass's fits imply
        ll_ = ab.refine_particles.last_ll.nan_to_num(-1e30, neginf=-1e30)
        # a class the engine merged into the others after the last pass's fits (fewer than max(50, 1 %) particles)
        # holds no particle but still has those fits: no posterior (its particles' rows had their largest one there)
        ll_[:, torch.bincount(z.cpu().long(), minlength=K) == 0] = -1e30
        post = torch.softmax(ll_, 1).numpy()
    hist_all, guard_all = ab.refine_particles.last_history, getattr(ab.refine_particles, "last_fsc_guard", None)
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
    band_rows, band_warn = {}, []   # (per class: start_band_note's record; their warnings for the job)
    mask_recs = {}                  # per class: the report mask's check (a class without a dynamic mask: report_mask)
    for k in range(K):
        nk = int((z == k).sum())
        has_k = nk > 0
        h1, h2 = hv[k][0].real().nan_to_num(0), hv[k][1].real().nan_to_num(0)
        rec_k = {}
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
        if has_k:                   # (every class from one map: the band its record declares; the reporting rule)
            rc.start_band_note(band_rows.setdefault(k + 1, {}), r_c, band,     # (the class table's crossing)
                               what=f"Class {k + 1}", warnings=band_warn, log=log)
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
        hel_info["class_power"] = cpow_         # mode, and how many reference builds were matched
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
        lo_ = float(res_start)
        for h_ in (hels or ()):
            if h_.lock_record.get("finest_align_a"):
                lo_ = min(lo_, float(h_.lock_record["finest_align_a"]))
        decoys = {i + 1 for i, r_ in enumerate(s.references) if str(r_) == "decoy"}
        hi_ = repro_band_hi(lo_, apix, [r_ if row["particles"] else float("nan") for r_, row in zip(res_cls, table)],
                            decoys)
        if hels is not None:
            from .helical import helical_masks
            m_ = helical_masks(b, apix, max(h_.outer_a for h_ in hels), 0.0, s.helical_z_percentage, dev)[1]
        else:
            m_ = ab.sphere_mask(b, ab.mask_diameter(clf) / 2 / apix, 3.0, dev)
        min_k = ab.CLASS_MIN                 # (a class with two half maps: abinitio.class_floor)
        hk_ = [h_ if (h_ is not None and table[k]["particles"] >= min_k) else None for k, h_ in enumerate(halves_k)]
        shares_ = [row["share"] for row in table]
        repro = class_difference_r(hk_, shares_, m_, box_a, lo_, hi_, exclude=[k - 1 for k in decoys]) \
            if hi_ < lo_ else \
            dict(pairs=[], reproduced=0, band_a=[round(lo_, 2), round(hi_, 2)],
                 note=f"not measured: no band beyond {lo_:.1f} A, the resolution the halves shared")
        repro["pairs"] = [d_ for d_ in repro["pairs"] if d_["cls"] not in decoys]
        if repro["reproduced"] is not None:
            repro["reproduced"] = sum(d_["r"] >= REPRO_MIN for d_ in repro["pairs"])
        for d_ in repro["pairs"]:
            table[d_["cls"] - 1]["reproducibility_r"] = d_["r"]
        if "note" in repro:
            log(f"[hetero] class differences between the half sets {repro['note']}")
        if repro["pairs"]:
            log("[hetero] class differences between the half sets (each classified by its own references) over "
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
                               class_post=post if getattr(post, "shape", (0, 0))[1:] == (len(labels),) else None,
                               nomask=nomasks,     # (None: the class's map_nomask.mrc - model_files wrote it)
                               searched=searched_, class_res=res_cls,
                               halves=halves_k, corrected=corr_k, diameter_a=ab.mask_diameter(clf),
                               device=dev, log=log, limit_tilt=sl_info, helical=hels is not None,
                               moved_sym=str(s.relax_sym or "").strip() or None)
    report["warnings"] = (start_warn + copy_warn + search_warn + search_limits_warnings(sl_info, g_at, hint=False)
                          + retired_warnings(retired_) + report.get("warnings", []))
    del halves_k
    if hels is not None:            # filament segments are side views by nature, and a search moves them by design
        report["warnings"] = [w for w in report.get("warnings", []) if not w.startswith("narrow range of views")
                              and "moved more than 10 degrees" not in w]
    if repro is not None and repro["pairs"] and repro["reproduced"] < min(2, len(repro["pairs"])):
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
    # the classes per iteration
    hist = class_outputs(job, [dict(it=h["it"], pops=h["pops"], res=h.get("res"),
                                    **({"res_limit_a": h["res_limit_a"]} if h.get("res_limit_a") else {}))
                               for h in report.get("history", []) if "pops" in h],
                         table, tag)
    summ = dict(particles=int(n), **({"start_poses": "global search (no poses)"} if no_poses else {}),
                duplicates_removed=n_dup, duplicate_distance_a=round(dist, 1),
                sym=s.sym, apix=round(apix, 4), box=b, seconds=round(seconds, 1), **report,
                **({"reproducibility": repro} if repro is not None else {}),
                **({"helical": hel_info} if hel_info is not None else {}),
                **({"sharpened": sharp} if sharp else {}), **class_summary(project, job, table, hist),
                **({"search_limits": dict(sl_info)} if sl_info else {}),
                **({"upstream_shifts": ups_} if ups_ is not None else {}))
    eo.soft_final, eo.fsc_guard = None, guard_all       # (the classification's own; per-class runs: class_refinement)
    summ[rc.BAND_KEY] = band
    for row in table:
        row.update(band_rows.get(row["cls"], {}))
    if band_warn:
        summ.setdefault("warnings", []).extend(band_warn)
    solvent_mask_summary(summ, mask_recs)
    rc.close_summary(summ, eo, apix)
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
    vl.attach_classes(project, job, summ, table, log=log, box_a=box_a, qj=qj, pj=pj, src=src,
                      img=img, half=half, history=vh, fresh=searched_ or qj is None,
                      start=vl.start_info(project, str(first_ref).split(":")[0] if first_ref else None, src),
                      shared=shared_,
                      extra=vl.helical_reasons() if hel_info is not None else ())   # helical classes: at most unknown
    region_record(project, job, summ, img_rf, log)
    project.set_status(job, "finished", summ)
    log("[hetero] " + ", ".join(f"class {r['cls']}: {r['particles']} ({r['resolution_solvent_mask_a']} A)" for r in table))
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    return summ
