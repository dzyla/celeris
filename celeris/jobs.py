# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle-level jobs of a project (docs/project-design.md): 2D classification, class selection, ab initio,
3D refinement. Movie-level jobs (motion, picking, extraction) are in pipeline.py.

    c = class2d_job(project, extract, Class2DSettings(n_classes=50)); run_class2d(project, c)
    s = select_classes(project, c, [1, 4, 7])                   # the user's (or agent's) choice
    c2 = class2d_job(project, s, ...)                           # 2D again on the selection, and so on
    m = initial_model_job(project, c2, classes=[...], sym="C1"); run_initial_model(project, m)
    e = extract_job(project, picks, ExtractSettings(..., recenter=m.id))     # re-centred on the 3D shifts
    r = refine3d_job(project, e, poses=m, reference=m, Refine3DSettings(sym="D7")); run_refine3d(project, r)

Per-particle results are sharded tables (tables.py) keyed by uid, with shifts in A in the model convention of the
engine (the particle's centre is at +shift from the box centre: re-centring moves the extraction centre by
+shift; RELION origin = -shift): Class2D `particles` = uid, cls (0-based), psi, shift_x_a, shift_y_a, maxprob;
InitialModel / Refine3D `particles` = uid, rot, tilt, psi (RELION Euler, image = A @ volume), shift_x_a,
shift_y_a, used, half (the gold-standard half set its half maps were made from; a refinement of these poses keeps it
and starts each half from its own half map, half_maps_start).
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import gpu
from . import validation as vl
from .engine import release_cache
from .jobrules import MOVIE_JOBS, TOMO_POSE_TABLE_JOBS
from .maputil import kgrid3, read_mrc
from .refinecore import RefineCore, engine_args, several_models_unsupported
from .jobspec import Input, JobSpec, _n, params_of, settings_as_stored, settings_of, warn_mark
from .project import CLASS_JOBS, PARTICLE_JOBS, SET_JOBS, Job, Project, class_table, has_classes, logged, particle_uids
from .jobs_sources import (  # noqa: F401
    particle_source, match_rows, template_match_uids, _centres, polish_track_offsets, duplicates_warning,
    START_AGREE_MIN, start_check_warning, class_check, duplicate_distance, pick_duplicate_distance,
    _imported_segment_step, filament_step, drop_duplicates, unique_points, duplicates_kept, filament_groups,
    remove_duplicates, near_duplicates, pick_depths, apart_in_depth, PICK_ANCESTORS, unique_source, _pick_scores,
    spill_dirs_for,
    _session, size_from_box,
    fallback_mask_warning, FILAMENT_MASK_BOX, class2d_diameter, STORE_BITS_3D, HOST_RESERVE_3D, session_3d,
    _stack_of, decide_contrast, _ids, _migrate_session, iteration_columns, class_outputs, posterior_hist,
    class_summary, _write_results, refinement_poses, filament_halves, particle_places
)
from .jobs_class2d import (  # noqa: F401
    Class2DSettings, class2d_k, POLARITY, SEARCH_KEYS, HARD_POSE, class2d_search, class2d_params,
    class2d_iterations, class2d_helical, filament_class_table, class2d_init_refs, class2d_combinations, class2d_job,
    run_class2d, class2d_seed_files, _class2d_results, class2d_unique, NOISE_NULL_NATS, NOISE_NULL_MIN,
    NOISE_NULL_WARNING, class_noise_null, note_blanked, _helical_spectra, turn_classes, _class2d_outputs,
    _stream_class2d, LIVE_STACK_RETRIES, LIVE_2D_POLL_S, _extracted, _live_round_source, LIVE_2D_STORE_BITS,
    LIVE_2D_CAP, live2d_subset, LIVE_2D_CARRY, _live2d_carry, _known_uids, _live_class2d, LIVE_ROUNDS_KEPT,
    _live_round_file, keep_live_round, newest_live_round, live_round_table, select_classes, write_selected_copies,
    selected_copies, _confirm_select, SelectSettings, select_job, run_select, selection_figures, _selection_figure,
    _draw_selection
)
from .jobs_report import (  # noqa: F401
    _scale_to_data, _SET_KEYS, sphere_fsc, sphere_resolution, NEGATIVE_FIT_WARNING, fit_sign_warning,
    contrast_warnings, _unmasked_views, fsc_set_curves, refinement_report
)
from .jobs_initial import (  # noqa: F401
    InitialModelSettings, _has_2d_classes, _start_of, _as_classified, TooFewClasses, start_classes,
    check_start_classes, initial_model_job, run_initial_model, filament_half_of, INPUT_UIDS, INPUT_RECORD, input_uids_of,
    band_high_models, _initial_model_from_particles, _finish_initial_model, _initial_model_sign,
    _initial_model_class_files, initial_model_halves, write_model_maps, report_mask, solvent_mask_summary,
    write_class_fsc, _job_halves, initial_model_resolutions, _initial_model_class_fsc, _initial_model_class_figures,
    _sharpen_job_maps
)
from .jobs_refine3d import (  # noqa: F401
    Refine3DSettings, annealmarg_policy, _commit_holds, anneal_policy_of_runs, pin_anneal_policy, _noise_groups,
    MEMBRANE_APPLY, MEMBRANE_AT_A, MEMBRANE_KEY, MEMBRANE_THRESHOLD, membrane_args, mask_band_record, local_reg_opts,
    local_reg_summary, memory_fallback_summary, NU_RETIRED, nu_renamed, _ref_denmod_prior, refocus_refusal,
    regulariser_refusal, relax_frame, relax_copies, LOCATE_CLEAR, RELAX_SHARED_MIN, relaxed_pass, symmetry_axes_of,
    rotation_to_z_, turned_symmetric, helical_relaxed_pass, relax_refusal, check_refine3d, INSERTION,
    insertion_value, refine3d_job, _abinitio_start, cube_map, map_to_box, reference_size_check, pose_particles,
    REFINEMENT_JOBS, refinement_input, _posed_particles, uid_half, halves_by_place, known_halves_of,
    filament_new_halves, filament_round_halves, group_halves, tube_keys, particle_tubes, _with_unposed, load_mask,
    mask_to_box, mask_file, mask_shift, mask_weight, centred_origin, MAP_START_SETTLE, MAP_START_ANNEAL,
    MAP_START_LATE_RESCUE,
    relax_defers_soft, late_rescue_of, MAP_START_DECIDED, MAP_START_N_ITER, MAP_START_TEMPS, map_start_anneal,
    parse_climb_settle, CLIMB_SETTLE, MASK_MODES, MASK_WORDS, given_mask, helix_jobs, mask_jobs, solvent_mask_arg,
    map_job, label_job,
    whole_map_job,
    _reference_map, half_map_files, start_half_files, regularised_halves, refinement_halves, HALF_START_JOBS,
    half_maps_start, MAP_SEARCH_CHUNK, _search_from_map, _map_start_candidates, _symmetry_centre, _symmetry_gate,
    _symmetry_fallback, run_refine3d, LIVE_3D_POLL_S, LIVE_STORE_MEM_GB, LIVE_SHORT, LIVE_SHORT_WAIT_S,
    _short_selection, _round_files, _copy, _keep_round, _put_back, _live_refine3d, _directional_now, CONTINUE_STEP,
    continued_step, LARGE_SET_MIN, LARGE_ACTIVE_SET, large_on, large_requested, large_args, large_set_summary,
    ACTIVE_SET_MIN, active_arg, anneal_arg, _refine3d_round, search_limits_warnings, ewald_summary, Z_STEPS_MIN,
    z_steps_warning, _helical_start, HELICAL_CYLINDER_SEEDS, SEED_CLOSE, SEED_AGREE_FSC, HELICAL_TRIAL_SEGMENTS,
    FIT_CLOSE, HELICAL_CFAR_WARN, helical_candidates_of, choose_candidate, trial_rows, _helical_trials,
    _seed_report, search_warnings, wrong_screw_warning, _helical_summary, _IMPORTED
)
from .jobs_hetero import (  # noqa: F401
    HeteroRefineSettings, CLASS_REFINE_MIN, check_hetero_refine, hetero_refine_job, HETERO_START_POWER,
    repeated_maps, hetero_helical, segment_overlap, _hetero_helical_setup, repro_band_hi, class_difference_r,
    _reference, decoy_map, _amplitude, _image_source, region_frame_refusal, run_hetero_refine
)


# ---------------------------------------------------------------------------------------------- registry
_PARTICLES = ("Extract", "Polish", "CtfRefine", "Subtract", "Select", "SymExpand", "ParticleSets",
              "SubParticles")  # (SymExpand: its particles once)
from .tomo_class2d import TOMO_PARTICLE_JOBS  # noqa: E402 - tilt-stack particles (Class2D's input: tomo_class2d)
_POSES = ("InitialModel", "Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "Subtract", "SymExpand",
          "SubParticles")
_POSES_CLS = _POSES + ("ModeMaps",)    # also clusters / bins along the modes of a Modes3D job (classes=)
SUBTRACT_POSES = REFINEMENT_JOBS + ("SymExpand",)      # subtract.POSE_JOBS: poses with their map and half maps
_TM = ("TemplateMatch",)                # 3D poses of template-matching picks (its map.mrc: the template)
_TOMO_POSES = TOMO_POSE_TABLE_JOBS   # tilt stacks at poses
_FIXED_POSE_EXCLUDE = ("TemplateMatch",)   # Modes3D: why in jobinputs.REFUSED


def _res_key(s: dict) -> str:
    """'3.12 Å D2': the corrected masked FSC 0.143 (resolution_solvent_mask_a: the job page's and the FSC card's
    number; InitialModel's / Refine3D's resolution_a is the last iteration's band-limited FSC)."""
    r = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    nt = " (not a test)" if s.get("resolution_not_a_test") else ""      # validation.resolution_note
    return (f"{_n(r, 2)} Å{nt} {s.get('sym', '')}" + warn_mark(s)) if r else ""


def _hetero_key(s: dict) -> str:
    c = class_table(s)
    if not c:
        return ""
    best = min((x.get("resolution_solvent_mask_a") or x.get("resolution_a") or float("inf")) for x in c)
    return f"K{len(c)} · best {_n(best, 2)} Å" + warn_mark(s) if best < float("inf") else f"K{len(c)}"


def _class3d_key(s: dict) -> str:
    c = class_table(s)
    if not c:
        return ""
    n = sum(x.get("particles", 0) for x in c) or 1
    big = max(c, key=lambda x: x.get("particles", 0))
    res = [x.get("resolution_solvent_mask_a") for x in c if x.get("resolution_solvent_mask_a")]
    return (f"K{len(c)} · largest {big.get('particles', 0) / n * 100:.0f}%"
            + (f" · best {_n(min(res), 2)} Å" if res else "") + warn_mark(s))


def registry() -> dict[str, JobSpec]:
    """Every particle job type (see jobspec.py): rerun, the dashboard's New job form, MCP new_job / job_types, the
    job list's key numbers and the reports all read this table."""
    from .class3d import Class3DSettings, class3d_job, run_class3d
    from .ctfrefine import CtfRefineSettings, ctf_refine_job, run_ctf_refine
    from .curate import CurateSettings, curate_job, run_curate
    from .masking import MaskCreateSettings, mask_job, run_mask
    from .importparticles import ImportParticlesSettings, import_job, run_import
    from .polish import PolishSettings, polish_job, run_polish
    from .refinechain import RefineChainSettings, refine_chain_job, run_refine_chain
    from .sharpen import SharpenSettings, run_sharpen, sharpen_job
    from .mapscore import MapScoreSettings, mapscore_job, run_mapscore
    from .subtract import (LocalRefineSettings, SubtractSettings, local_refine_job, run_local_refine, run_subtract,
                           subtract_job)
    from . import denoise, denmod, empiar, exportjob, exportpicks, gainattr, helsearch, helindexjob, helsymjob, importmics, importpicks, starred, importmap, helscanjob, modelfit, modelmorph, modelrefine, statepath, modelval, molmap, multibody, particlecurve, bestmics, micsubset, particlesets, mergepicks, rebalance, reconstruct, sieve, volproj, voltools, classavg, simulate, symhint
    from . import amyloid2d, interfacejob, ligandreport, ligandrestraints, placemol, seqmodel, structor, unexplained
    from .deeppick import DeepPickSettings, deeppick_job, run_deeppick
    from .reviewpicks import ReviewPicksSettings, key as reviewpicks_key, reviewpicks_job, run_reviewpicks
    from .tm2d import TemplateMatchSettings, run_templatematch, templatematch_job
    from . import filamentnet as fnet, filamentpick as fpick
    from .symexpand import POSE_JOBS, SymExpandSettings, run_symexpand, symexpand_job
    from . import modes as md
    specs = [
        voltools.spec(), modelval.spec(), modelfit.spec(), seqmodel.spec(), structor.spec(), modelrefine.spec(), molmap.spec(), interfacejob.spec(), ligandreport.spec(), ligandrestraints.spec(), unexplained.spec(), modelmorph.spec(), statepath.spec(), multibody.spec(), denmod.spec(),
        importmap.spec(), importmics.spec(), importpicks.spec(), exportpicks.spec(), helsymjob.spec(), helsearch.spec(), helindexjob.spec(), helscanjob.spec(), volproj.spec(), simulate.spec(), symhint.spec(), empiar.spec(),
        reconstruct.spec(), denoise.spec(), particlecurve.spec(), gainattr.spec(), bestmics.spec(), sieve.spec(), exportjob.spec(), starred.spec(), micsubset.spec(), particlesets.spec(), mergepicks.spec(), rebalance.spec(), classavg.spec(), amyloid2d.spec(), placemol.spec(),
        JobSpec("DeepPick", "learned picking: the general model in the package, or a network trained on particles you trust; candidates and thresholds as a Pick job's",
                DeepPickSettings,
                (Input("micrographs", ("MotionCtf",) + SET_JOBS, doc="the motion-corrected, CTF-fitted micrographs, all, or those a micrograph set keeps (Curate, Starred, Best micrographs, Micrograph subset)"),
                 Input("positives", ("Select", "Extract", "Class2D", "Refine3D", "Polish", "CtfRefine", "Pick", "ManualPick",
                                     "ReviewPicks", "MergePicks", "DeepPick", "TemplateMatch", "ImportPicks",
                                     # any refinement or classification: its particles' positions by uid
                                     # (deeppick.positive_positions), as a Refine3D's
                                     "HeteroRefine", "Class3D", "LocalRefine", "Reconstruct", "Sieve", "InitialModel",
                                     "SymExpand", "ModeMaps"), optional=True,
                       doc="particles you trust; their micrographs fine-tune the picker (none: the general model)")),
                deeppick_job, run_deeppick,
                key=lambda s: f"{_n(s.get('picks'))} picks · {_n(s.get('picks_per_micrograph'))} / mic" if s.get("picks") else ""),
        JobSpec("FilamentPick", "filaments picked by hand (start, end and points between clicked on the micrographs, "
                "boxes placed along them), optionally starting from traced filaments kept, deleted or redrawn",
                fpick.FilamentPickSettings,
                (Input("micrographs", ("MotionCtf",) + SET_JOBS, optional=True,
                       doc="the motion-corrected, CTF-fitted micrographs, all, or those a micrograph set keeps "
                           "(default: the traces job's)"),
                 Input("traces", fpick.TRACE_TYPES, optional=True, doc="traced filaments to start from")),
                fpick.filamentpick_job, fpick.run_filamentpick, key=fpick.key, holds=("picks",)),
        JobSpec("FilamentNet", "learned filament picking: a network trained on filaments you trust (positive-unlabelled) "
                "traced along its probability map through crossings; candidates and thresholds as a Pick job's",
                fnet.FilamentNetSettings,
                (Input("micrographs", ("MotionCtf",) + SET_JOBS, doc="the motion-corrected, CTF-fitted micrographs, all, or those a micrograph set keeps (Curate, Starred, Best micrographs, Micrograph subset)"),
                 Input("positives", ("FilamentPick", "Pick", "FilamentNet", "ReviewPicks", "Select", "Extract", "Class2D",
                                     "Refine3D", "Polish", "CtfRefine"), optional=True,
                       doc="filaments you trust; their micrographs train the network (none: the network of the job "
                           "network names)")),
                fnet.filamentnet_job, fnet.run_filamentnet, key=fnet.key, holds=("picks",)),
        JobSpec("ReviewPicks", "the picks of a picking job gone through by hand: removed, restored, added, whole "
                "micrographs rejected, score thresholds per micrograph or for all", ReviewPicksSettings,
                (Input("picks", ("Pick", "DeepPick", "ManualPick", "ReviewPicks", "MergePicks", "FilamentNet", "FilamentPick",
                                 "ImportPicks"),          # (not TemplateMatch: jobinputs REFUSED says why)
                       doc="the picks to review"),),
                reviewpicks_job, run_reviewpicks, key=reviewpicks_key, figures=("review.png",)),
        JobSpec("TemplateMatch", "high-resolution 2D template matching (Rickgauer et al. 2017; Lucas et al. 2021): a 3D map's projections over "
                "all orientations and a few defocus planes; picks with a z-score threshold for ~1 false positive "
                "per micrograph, each with its 3D pose and defocus", TemplateMatchSettings,
                (Input("micrographs", ("MotionCtf",) + SET_JOBS, doc="the motion-corrected, CTF-fitted micrographs, all, or those a micrograph set keeps (Curate, Starred, Best micrographs, Micrograph subset)"),
                 Input("template", (), optional=True, kind="map", doc="the job whose map is the template (or template_file)")),
                templatematch_job, run_templatematch,
                key=lambda s: (f"{_n(s.get('picks'))} picks · "
                               + (f"decoy FDR {100 * (s.get('fdr_target') or 0):g} % (snr ≥ {_n(s.get('fdr_snr_cut'), 2)})"
                                  if s.get("threshold_by") == "fdr" else f"z ≥ {_n(s.get('threshold'), 2)}")
                               + (f" · bait {_n((s.get('baited') or {}).get('recovery'), 2)}" if s.get("baited") else "")
                               + "".join(f" · {_n(v)} picks at the same position {w} dropped" for v, w in (
                                   (s.get("ghost_same_pose_dropped", s.get("ghost_picks_dropped") if s.get("ghost_deg") else 0), "and pose"),
                                   (s.get("ghost_same_position_dropped", 0 if s.get("ghost_deg") else
                                          s.get("ghost_picks_dropped")), "(any pose)")) if v)
                               if s.get("picks") is not None else ""),
                figures=("tm.png", "baited.png")),
        JobSpec("Curate", "micrographs kept for picking: limits on CTF fit, defocus, astigmatism and motion",
                CurateSettings, (Input("micrographs", ("MotionCtf",), doc="the motion-corrected, CTF-fitted micrographs"),),
                curate_job, run_curate,
                key=lambda s: (f"follows {s.get('follows')}'s micrograph panel" if s.get("mode") == "panel" else
                               f"{_n(s.get('accepted'))} of {_n(s.get('micrographs'))} mics pass"
                               + (" · live" if (s.get("live") or {}).get("state") == "judging" else "")) + warn_mark(s),
                figures=("curate.png",)),
        JobSpec("Select", "the classes kept from a classification: chosen in the gallery when it has finished, or "
                "automatically (2D classes)", SelectSettings,
                (Input("source", ("Class2D", "HeteroRefine", "Class3D", "InitialModel", "ModeMaps",
                                  "StatePathway", "MapScore"),
                       doc="the classification whose classes are chosen (a MapScore job: the particles above its "
                           "threshold, chosen on its page or the default one)"),),
                select_job, run_select,
                key=lambda s: (f"{_n(s.get('particles'))} left out" if s.get("particles") is not None
                               and s.get("rejected_of")                         # a selection's rejected output
                               else f"{_n(s.get('particles'))} kept" if s.get("particles") is not None
                               else "classes to choose")),     # (the left-out count is on its page: a short key
                                                               # leaves room for "Selected" / "Rejected" in the list)
        JobSpec("Class2D", "2D classification of the particles of an extraction or selection", Class2DSettings,
                (Input("particles", _PARTICLES + TOMO_PARTICLE_JOBS, kind="particles",
                       exclude=("SymExpand",),          # (jobinputs.REFUSED says why)
                       doc="particles to classify (tomography: a TomoExtract or a 3D tomography job - each "
                           "particle's tilt image nearest 0 deg)"),), class2d_job, run_class2d,
                key=lambda s: f"{_n(s.get('particles'))} ptcls · K{s.get('classes', '')}",
                figures=("gallery.png",)),
        JobSpec("InitialModel", "ab initio 3D from 2D classes and their particles, or from particles alone (a random "
                                "start, no 2D run)", InitialModelSettings,
                (Input("class2d", ("Class2D",) + _PARTICLES + _IMPORTED, classes=True, any_particles=True,
                       doc="the 2D classification (classes chosen in settings) or a selection of its classes; or any "
                           "particles (an extraction, a selection, an import, a refinement or classification - "
                           "\"job:class\" for one class -, ...): the map then grows from a random start, the poses "
                           "of an alignment job are not used"),),
                initial_model_job, run_initial_model, key=lambda s: _class3d_key(s) if class_table(s) else _res_key(s),
                figures=("map_views.png", "class_history.png", "fsc.png", "views.png", "views_classes.png",
                         "reprojections.png")),
        JobSpec("Refine3D", "local 3D refinement with gold-standard halves", Refine3DSettings,
                (Input("particles", _PARTICLES, kind="particles",
                       doc="particles with their poses (an alignment job: its particles and poses), e.g. re-centred, "
                           "full box"),
                 Input("poses", _POSES_CLS + _IMPORTED + _TM, optional=True, kind="poses",
                       doc="starting orientations, matched by particle uid (default: the particles job's; none: from "
                           "the reference map alone)"),
                 Input("reference", _POSES_CLS + _TM, optional=True, kind="map", doc="starting map (default: the poses job's)"),
                 Input("helix", (), optional=True, kind="helix", setting=True,
                       doc="a helical symmetry chosen on a Helical symmetry page (or an older HelicalIndex, HelicalSearch or "
                           "HelicalScan page), or the one a helical "
                           "Refine3D refined (helical_search): fills the helical rise, "
                           "twist and point group")),
                refine3d_job, run_refine3d, key=_res_key,
                figures=("map_views.png", "fsc.png", "postprocess.png", "localres.png", "views.png", "progress.png",
                         "particles.png")),
        JobSpec("HeteroRefine", "multi-model refinement: K maps, particles sorted among them (hard or soft)",
                HeteroRefineSettings,
                (Input("particles", _PARTICLES, kind="particles", exclude=("SymExpand",),
                       doc="particles with their poses"),
                 Input("poses", tuple(x for x in _POSES_CLS if x != "SymExpand") + _IMPORTED, kind="poses",
                       exclude=("SymExpand",), optional=True,
                       doc="helical classes only: the segments' starting orientations, matched by particle uid "
                           "(default: the particles job's; none: every segment searched within its filament's "
                           "priors). Otherwise not used: every particle's orientation, shift and class come from "
                           "the global search against every reference"),
                 Input("references", (), kind="map", many=True, setting=True, special=("decoy", "lattice"),
                       min_count=2, allow_repeats=True,
                       doc="K different maps, one per class (\"job:class\" for a class map, e.g. an InitialModel "
                           "with K classes; one map given twice is refused unless the classes are helical; "
                           "\"decoy\": a junk class; \"lattice\": a helical class's lattice on a cylinder)"),
                 Input("helix", (), optional=True, kind="helix", setting=True,
                       doc="a helical symmetry chosen on a Helical symmetry page (or an older HelicalIndex, HelicalSearch or "
                           "HelicalScan page), or the one a helical "
                           "Refine3D refined (helical_search): fills the helical rise, "
                           "twist and point group (one for every class)")),
                hetero_refine_job, run_hetero_refine, key=_hetero_key,
                figures=("map_views.png", "class_history.png", "views_classes.png", "fsc.png", "progress.png")),
        JobSpec("Class3D", "3D classification without alignment: K maps at the consensus poses (optionally focused "
                "on a mask, symmetry-expanded)", Class3DSettings,
                (Input("particles", _PARTICLES, kind="particles", doc="particles with their poses"),
                 Input("poses", _POSES + _IMPORTED, kind="poses",
                       doc="the consensus orientations and shifts, matched by particle uid (kept fixed; default: the "
                           "particles job's)"),
                 Input("reference", _POSES, optional=True, kind="map",
                       doc="consensus map for init=consensus and signal subtraction (default: the poses job's)"),
                 Input("helix", (), optional=True, kind="helix", setting=True,
                       doc="a helical symmetry chosen on a Helical symmetry page (or an older HelicalIndex, HelicalSearch or "
                           "HelicalScan page), or the one a helical "
                           "Refine3D refined (helical_search): fills the helical rise, "
                           "twist and point group")),
                class3d_job, run_class3d, key=_class3d_key,
                figures=("map_views.png", "class_history.png", "progress.png", "fsc.png", "views_classes.png")),
        JobSpec("Polish", "per-particle motion tracks and per-frame dose weights from a refinement", PolishSettings,
                (Input("refine", ("Refine3D",), kind="particles", require=("poses", "map"), exclude=("ModeMaps",),
                       doc="the refinement (its particles, poses and map; a class of a HeteroRefine / Class3D)"),),
                polish_job, run_polish,
                key=lambda s: f"{_n(s.get('particles'))} ptcls · {s.get('box', '')} px", figures=("polish.png", "warp.png", "tracks.png", "defocus_frames.png")),
        JobSpec("RefineChain", "CTF refinement, polishing and refinement round after round, until the mean FSC over a "
                "fixed band stops rising; every stage an ordinary job", RefineChainSettings,
                (Input("refine", ("Refine3D",), kind="particles", require=("poses", "map"), exact=True,
                       doc="the 3D refinement to start from (its poses, half maps, mask and model settings, helical "
                           "too); other refinement types are refused: their settings have no Refine3D form"),),
                refine_chain_job, run_refine_chain,
                key=lambda s: (f"{len(s.get('rounds', [])) - 1} rounds · best {s.get('best_round')} · "
                               f"{s.get('start_mean_fsc')} → {s.get('mean_fsc')}") if s.get("rounds") else "",
                figures=("chain.png",), holds=()),
        JobSpec("CtfRefine", "per-particle defocus against the particle's own half map (gold standard)",
                CtfRefineSettings, (Input("refine", ("Refine3D",), kind="particles", require=("poses", "map"),
                                          also=("CtfRefine", "Polish", "Select"), exclude=("ModeMaps",),
                                          doc="the refinement (its particles, poses, half maps; a class of a "
                                              "HeteroRefine / Class3D), or a CtfRefine / Polish / Select of such "
                                              "particles: its images at the refinement behind it"),),
                ctf_refine_job, run_ctf_refine,
                # (the particles it passes on; a whole refinement's - or a class's, made before class_output - also
                # those it did not fit)
                key=lambda s: f"{_n(s.get('particles', s.get('refined')))} ptcls"
                + (f" ({_n(s.get('refined'))} fitted)" if s.get("particles") not in (None, s.get("refined")) else "")
                + f" · |Δdf| {_n(s.get('delta_abs_median_a'))} Å",
                figures=("aberrations.png", "ctfrefine.png", "ewald_fsc.png", "defocus_landscapes.png")),
        JobSpec("ImportParticles", "particles from RELION (.star) or cryoSPARC (.cs / .csg) into the project: their "
                "micrographs, CTF and images become Import / MotionCtf / Extract jobs, used like an extraction made here",
                ImportParticlesSettings, (), import_job, run_import,
                key=lambda s: f"{_n(s.get('particles'))} particles → {s.get('particles_job', '')}" if s.get("particles") else ""),
        JobSpec("MaskCreate", "a mask from a map: automatic, or with a chosen threshold, regions and segments",
                MaskCreateSettings,
                (Input("map", (), kind="map",
                       doc="the job whose map is masked (its half maps, where it has them, set the automatic "
                           "threshold)"),
                 Input("variability", ("Modes3D",), optional=True,
                       doc="a core or variable mask from the variance of this Modes3D job's reproducible modes "
                           "instead of the local resolution")),
                mask_job, run_mask,
                key=lambda s: (f"{_n((s.get('volume_a3') or 0) / 1e6, 2)} M Å³" + warn_mark(s)) if s.get("volume_a3") else "",
                figures=("mask.png",)),
        JobSpec("Subtract", "particle subtraction: the map outside a mask (or inside it) removed from each particle "
                "at its pose, optional symmetry expansion, re-centring on the region kept and a smaller box; or the "
                "original particles of a subtraction given back (revert)", SubtractSettings,
                (Input("particles", _PARTICLES, kind="particles", doc="the particles to subtract, with their poses "
                                                                       "(revert: subtracted particles)"),
                 Input("poses", SUBTRACT_POSES + ("Subtract",), kind="poses",
                       exact=True, doc="the refinement whose poses, half sets and map are used (a SymExpand job: per "
                                       "copy; default: the particles job's); revert: the poses carried back to the "
                                       "original particles (a Subtract job's, or a refinement's of its particles)"),
                 Input("mask", ("MaskCreate",), kind="mask", optional=True,
                       doc="made on that refinement's map (a MaskCreate job or any job holding a mask): the region to "
                           "keep (mask_marks keep) or the density to remove (mask_marks remove); none with revert")),
                subtract_job, run_subtract,
                key=lambda s: (f"{_n(s.get('particles'))} originals · {s.get('box', '')} px" if s.get("reverted")
                               else f"{_n(s.get('images'))} imgs · {s.get('box', '')} px"
                               + (" · inside removed" if s.get("mask_marks") == "remove" else ""))
                              + (f" · {s.get('sym_expand')}x" if (s.get("copies") or 1) > 1 else "") + warn_mark(s),
                figures=("subtract.png",)),
        JobSpec("LocalRefine", "focused local refinement: a masked region refined with limited searches around the "
                "input poses, rotations about the mask centre", LocalRefineSettings,
                (Input("particles", _PARTICLES, kind="particles", doc="particles with their poses (e.g. a Subtract "
                                                                       "job's)"),
                 Input("poses", _POSES + _IMPORTED, kind="poses",
                       doc="starting poses (default: the particles job's; a SymExpand job: every copy, each image "
                           "loaded once; a Subtract job's for its expanded copies)"),
                 Input("mask", ("MaskCreate",), kind="mask", doc="the focus mask"),
                 Input("reference", _POSES, optional=True, kind="map", doc="starting map (default: the poses job's)")),
                local_refine_job, run_local_refine,
                key=lambda s: (f"{_n(s.get('resolution_a'), 2)} Å focused (consensus "
                               f"{_n(s.get('consensus_region_resolution_a'), 2)})" + warn_mark(s))
                if s.get("resolution_a") else "",
                figures=("focus_fsc.png", "map_views.png", "fsc.png", "views.png", "progress.png", "particles.png")),
        JobSpec("SymExpand", "symmetry expansion: every particle once per operator of a point group, at its "
                "symmetry-related pose (no images written)", SymExpandSettings,
                (Input("poses", POSE_JOBS, kind="poses", exact=True, doc="the refinement whose poses are expanded"),
                 Input("particles", _PARTICLES, optional=True, kind="particles",
                       doc="the particles (default: the refinement's)")),
                symexpand_job, run_symexpand,
                key=lambda s: f"{_n(s.get('particles'))} ptcls x {s.get('copies', '')} ({s.get('sym', '')})"
                if s.get("rows") else "",
                figures=("symexpand.png",)),
        JobSpec("Sharpen", "post-processing: corrected masked FSC, B-factor, local resolution", SharpenSettings,
                (Input("refine", (), kind="map", require=("halves",), exclude=("Sharpen", "DensityModify"),
                       doc="the job whose half maps are sharpened: a refinement (a HeteroRefine / Class3D / ModeMaps: "
                           "set cls), an imported map with half maps, ... (not a DensityModify job: its modified "
                           "halves are not independent)"),),
                sharpen_job, run_sharpen,
                key=lambda s: (f"{_n(s.get('resolution_a'), 2)} Å · B {_n(s.get('b_factor'))}" + warn_mark(s))
                if s.get("resolution_a") else "",
                figures=("postprocess.png", "localres.png", "fsc_directional.png")),
        JobSpec("MapScore", "particles vs a 3D map: each particle's score against phase-randomised controls (z, "
                "P(real)), a threshold and 2D classes to drop on its page, and a Select job of the kept (or removed) "
                "particles", MapScoreSettings,
                (Input("particles", _PARTICLES + ("Class2D",), kind="particles",
                       doc="particles; descending from a Class2D job (a Select of it, a re-extraction): per-class shares"),
                 Input("map", _POSES, kind="map", doc="the map the particles are scored against (\"job:class\": a "
                                                      "class map)")),
                mapscore_job, run_mapscore,
                key=lambda s: ((f"{_n(s.get('kept'))} of {_n(s.get('particles'))} pass" if s.get("kept") is not None
                                else f"{_n(s.get('fit', 0) * 100, 1)} % fit")
                               + (f" · {len(s.get('proposed_classes') or [])} classes" if s.get("classes") else ""))
                if s.get("particles") else "",
                figures=("mapscore.png",)),
        JobSpec("Modes3D", "modes of variation at fixed poses: the main ways the density changes between particles, "
                "each particle's coordinate along them, a volume series per mode", md.Modes3DSettings,
                (Input("particles", ("Extract", "Polish", "CtfRefine", "Select") + _TOMO_POSES, kind="particles",
                       exclude=_FIXED_POSE_EXCLUDE,
                       doc="particles with their poses (a refinement, a LocalRefine of a region, a SymExpand job: "
                           "every symmetry copy, each image loaded once; subtomogram particles: a TomoRefine3D / "
                           "TomoReconstructParticle / TomoClass3D job or a Select of one - their tilt stacks)"),
                 Input("poses", _POSES_CLS + _IMPORTED + ("Reconstruct",) + _TOMO_POSES, kind="poses",
                       exclude=_FIXED_POSE_EXCLUDE,
                       doc="the poses (shifts, halves; default: the particles job's): a consensus refinement, imported "
                           "poses, or a LocalRefine - its region's frame, its subtraction and its focus mask"),
                 Input("mask", ("MaskCreate",), optional=True, kind="mask",
                       doc="region the modes may use (default: the poses job's mask - a LocalRefine's focus mask, a "
                           "refinement's solvent mask)")),
                md.modes3d_job, md.run_modes3d, key=md.key,
                figures=("what_moves.png", "projections.png", "frames.png", "variance.png", "latent.png")),
        JobSpec("ModeMaps", "maps along the modes of a Modes3D job: a series per mode, reconstructions in bins along a "
                "mode, or of clusters of the particles' coordinates (classes for Select / Refine3D)",
                md.ModeMapsSettings,
                (Input("modes3d", ("Modes3D",), doc="the Modes3D job"),),
                md.mode_maps_job, md.run_mode_maps, key=md.maps_key,
                figures=("map_views.png", "latent.png", "fsc.png", "what_moves.png", "projections.png", "frames.png")),
    ]
    from .tomojobs import tomo_registry
    specs += list(tomo_registry().values())
    from .subparticles import spec as subparticles_spec
    specs.append(subparticles_spec(_PARTICLES))
    from .jobinputs import fill
    from .moviejobs import movie_registry
    return {sp.type: sp for sp in fill(specs, list(movie_registry().values()))}


def new_job(project: Project, job_type: str, inputs: dict, settings: dict | None = None, label: str = "") -> Job:
    """Make a job of any registered type from input job references and settings values (checked and converted
    against the settings dataclass; unknown names are an error). Returns the job; spec.run(project, job) runs it.
    Inputs as docs/job-inputs.md: a particles input takes any job with particles or poses (an alignment job gives its
    particle images and its poses: jobinputs.apply), "job:class" references a class, many inputs take lists.
    One catalog connection for the whole (Project.batch): its checks read the lineage call by call - 22-37 connections
    a job before, each a lock and a journal check on a network file system."""
    with project.batch():
        return _make_job(project, job_type, inputs, settings, label)


def _make_job(project: Project, job_type: str, inputs: dict, settings: dict | None, label: str) -> Job:
    from .jobinputs import make_join, undo_join, validate_connections
    from .moviejobs import movie_registry
    reg = registry()
    mreg = movie_registry()
    spec = reg.get(job_type) or mreg.get(job_type)
    if spec is None:
        raise ValueError(f"unknown job type {job_type!r} (known: {sorted(mreg) + sorted(reg)})")
    extra = set(inputs) - {i.name for i in spec.inputs}
    if extra:
        raise ValueError(f"{job_type}: unknown inputs {sorted(extra)}")
    from .webtasks import say                    # (the dashboard's form shows the step; its log the slow ones)
    say("checking the inputs")
    inputs, settings = validate_connections(project, spec, inputs, settings or {})
    # several particle jobs for one particles input: joined first (a ParticleSets job run now, jobinputs.make_join)
    say("joining the particle inputs")
    inputs, settings, made = make_join(project, spec, inputs, settings, {**mreg, **reg})
    try:
        # an InitialModel that drew max_particles at random as the particles: its whole input (a Select made for it
        # when that is no fixed set), at its poses (jobinputs.make_drawn; apply then sets search_new)
        from .jobinputs import make_drawn
        inputs, made_d = make_drawn(project, spec, inputs, settings, {**mreg, **reg})
        made = list(made) + made_d
    except BaseException:
        undo_join(project, made)
        raise
    try:
        return _new_job(project, spec, job_type, inputs, settings, label, reg, mreg)
    except BaseException:
        undo_join(project, made)                 # (the join made for a job that could not be made)
        raise


def check_job(project: Project, job_type: str, inputs: dict | None = None, settings: dict | None = None) -> dict:
    """new_job's checks without making the job (api Project.check, the MCP check_job): dict(ok, error, inputs - as
    they resolve, e.g. the poses a particles input brings -, settings - the values the job would be made with -,
    join - the particle jobs a particles input given several would be joined from, not joined here). The same code
    as new_job up to spec.make, so what passes here is made and what is refused here is refused there, in the same
    words. Nothing is written."""
    from .jobinputs import validate_connections
    from .moviejobs import movie_registry
    import dataclasses as _dc
    reg = registry()
    mreg = movie_registry()
    spec = reg.get(job_type) or mreg.get(job_type)
    out = dict(ok=False, error="", type=job_type, inputs={}, settings={}, join={})
    try:
        if spec is None:
            raise ValueError(f"unknown job type {job_type!r} (known: {sorted(mreg) + sorted(reg)})")
        inputs = dict(inputs or {})
        extra = set(inputs) - {i.name for i in spec.inputs}
        if extra:
            raise ValueError(f"{job_type}: unknown inputs {sorted(extra)} (inputs: {[i.name for i in spec.inputs]})")
        with project.batch():
            inputs, settings = validate_connections(project, spec, inputs, settings or {})
            from .jobinputs import join_list, joinable, plan_join
            joined, plans = set(), {}
            for i in spec.inputs:                # several particle jobs for one input: new_job joins them first
                L = None if i.name not in inputs or i.many or i.setting else join_list(inputs[i.name])
                if L is None:
                    continue
                if len(L) <= 1:
                    inputs[i.name] = L[0] if L else None
                    continue
                if not joinable(spec, i):
                    raise ValueError(f"{spec.type}: {i.name} takes one job, not several ({', '.join(L)})")
                plan = plan_join(project, spec, i, L, settings, {**mreg, **reg})    # (raises with what to do instead)
                out["join"][i.name] = {k: plan.get(k) for k in ("kind", "refs", "box", "apix", "particles", "overlap",
                                                                "text")}
                # (the rest is checked on the first, as the job new_job makes: on the join, a whole particle job - a
                # class of it is the join's, not the job's; or the Class2D of joined 2D selections with their classes)
                if plan.get("kind") == "classes":       # (other classes in the settings: refused as make_join does)
                    from .jobinputs_join import join_classes
                    settings = dict(settings or {}, classes=join_classes(spec, i, plan, settings))
                    inputs[i.name] = plan["class2d"].id
                else:
                    from .jobinputs import parse_ref
                    inputs[i.name] = parse_ref(plan["refs"][0])[0]
                    plans[i.name] = plan
                joined.add(i.name)
            from .jobinputs import make_drawn          # (as new_job: an InitialModel's whole input; not made here)
            drawn = {}
            inputs, _ = make_drawn(project, spec, inputs, settings or {}, {**mreg, **reg}, plan=drawn)
            given_poses = {i.name for i in spec.inputs if i.kind == "poses"      # ("none" is an answer too)
                           and inputs.get(i.name) not in (None, "", 0, "0")}
            args, s, inputs = _checked_job(project, spec, job_type, inputs, settings, reg, mreg, joined=joined)
            from .scheduler import make_settings_refusal   # make's own refusals that read only the settings (a
            make_settings_refusal(project, job_type, s)    # negative Sharpen resolution_a): refused here as there
            for i in spec.inputs:                # the poses of a join are the joined set's (one job for every input,
                if i.kind != "poses" or not plans or i.name in given_poses:        # else none), not its first input's
                    continue
                plan = next(iter(plans.values()))
                q_ = plan.get("poses")
                if q_ is not None and inputs.get(i.name) in (None, "", 0, "0", "none"):
                    q_ = None                    # (the check left them out - a start map in another frame, an
                #                                  export - and so does the job made on the join)
                if q_ is not None and q_.type not in i.types:
                    q_ = None
                if q_ is None and not i.optional:
                    raise ValueError(f"{job_type} needs 3D poses, and the particle sets joined have no common ones "
                                     f"({plan.get('poses_why') or 'none of them has 3D poses'}): give the poses input")
                inputs[i.name] = q_.id if q_ is not None else None
        out.update(ok=True, inputs={k: v for k, v in inputs.items() if v not in (None, "", 0, "0", "none")},
                   settings=_dc.asdict(s) if _dc.is_dataclass(s) else dict(s))
        if drawn:                                # new_job makes a Select of them and turns search_new on
            out["drawn"] = drawn
            out["settings"]["search_new"] = True
    except Exception as e:                       # noqa: BLE001 - the refusal, in new_job's words
        out["error"] = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)   # (a KeyError's str is quoted)
    return out


def _new_job(project: Project, spec, job_type: str, inputs: dict, settings: dict, label: str, reg: dict,
             mreg: dict) -> Job:
    from .webtasks import say
    args, s, _ = _checked_job(project, spec, job_type, inputs, settings, reg, mreg)
    say(f"making the {job_type} job")
    from .project import _local
    into = getattr(_local, "make_into", None)       # (project.make_into: the job make() creates is that job, made
    if into is None:                                # again under its own number - scheduler.edit_job)
        return _mark_assumed_optics(project, job_type, settings, _mark_named_poses(
            project, spec, spec.make(project, *args, s, label), inputs))
    was, into["armed"] = into["armed"], True
    try:
        return _mark_assumed_optics(project, job_type, settings, _mark_named_poses(
            project, spec, spec.make(project, *args, s, label), inputs))
    finally:
        into["armed"] = was


def _mark_assumed_optics(project: Project, job_type: str, settings: dict, job):
    """A MotionCtf made with neither kv nor cs_mm given (the API, MCP or a script; the form sends both) records
    optics_assumed: its run log and summary say that 300 kV / 2.7 mm were used (pipeline.optics_note). A warning,
    never a refusal."""
    try:
        given = set(settings or {})
        if job_type == "MotionCtf" and isinstance(job, Job) and not ({"kv", "cs_mm"} & given) \
                and not (job.params or {}).get("refit_from") and not (job.params or {}).get("imported"):
            return project.set_params(job, optics_assumed=True)
    except Exception:                           # noqa: BLE001 - unmarked: no warning, never refused here
        pass
    return job


_POSES_CARRIED = threading.local()     # set by poses_carried(): the poses given are an earlier job's, found for it


class poses_carried:
    """Inside: a job made with the poses input an earlier job found for itself (an edit of its other inputs, a copy in
    the job graph) records poses_carried instead of poses_named - checked at its run like poses found upstream, also
    when they are no longer upstream of its particles (jobinputs_apply.upstream_poses_refusal)."""

    def __init__(self, on: bool = True):
        self.on = bool(on)

    def __enter__(self):
        self.was, _POSES_CARRIED.on = getattr(_POSES_CARRIED, "on", False), self.on
        return self

    def __exit__(self, *exc):
        _POSES_CARRIED.on = self.was
        return False


def _mark_named_poses(project: Project, spec, job, given: dict):
    """A job whose poses input the user named records poses_named: poses found upstream of its particles that were
    filled in by default (a selection of 2D classes of refined particles) are checked again when it runs
    (jobinputs_apply.upstream_poses_refusal), the jobs before it having run by then; named ones are taken as named.
    Poses carried from an earlier job that found them (poses_carried) record POSES_CARRIED instead."""
    from .jobinputs_apply import POSES_CARRIED, POSES_NAMED
    try:
        pin = next((i for i in spec.inputs if i.kind == "poses"), None)
        if isinstance(job, Job) and pin is not None and given.get(pin.name) not in (None, "", 0, "0", "none") \
                and (job.params or {}).get(pin.name) not in (None, "", 0):
            return project.set_params(job, **{POSES_CARRIED if getattr(_POSES_CARRIED, "on", False)
                                              else POSES_NAMED: True})
    except Exception:                           # noqa: BLE001 - unmarked: checked at the run, never refused here
        pass
    return job


def _checked_job(project: Project, spec, job_type: str, inputs: dict, settings: dict, reg: dict, mreg: dict,
                 joined=()) -> tuple:
    """Every check of a new job, nothing made: (the arguments of spec.make, the settings object, the inputs as
    resolved). new_job makes the job from it; check_job stops here."""
    from .jobinputs import apply, check_made
    from .jobspec import coerce, make_inputs
    from .stain import defaults as stain_defaults     # negative stain: the stain defaults under the settings given
    from .sample import membrane_defaults           # a membrane sample's Refine3D: Membrane or flexible, under the given
    from .webtasks import say
    say("reading the sample and stain defaults")
    settings = {**membrane_defaults(project, job_type)["settings"], **stain_defaults(project, job_type, inputs, settings)["settings"],
                **(settings or {})}
    from .uimeta import default_by                  # a setting's default by another's value (uimeta.DEFAULT_BY)
    settings.update(default_by(job_type, settings))
    given = dict(inputs)
    say("resolving the inputs")
    inputs, settings = apply(project, spec, inputs, settings or {}, {**mreg, **reg})
    args = []
    for i in make_inputs(spec):
        ref = inputs.get(i.name)
        if ref in (None, "", 0, "0", "none"):
            if not i.optional:
                from .uimeta import missing_input
                raise ValueError(missing_input(job_type, i.name, i.doc))
            args.append(None)
            continue
        if i.many:
            args.append(list(ref))
            continue
        j = project.job(ref)
        if j.type not in i.types:
            raise ValueError(f"{job_type}: input {i.name!r} must be a {'/'.join(i.types)} job, not {j.name}")
        args.append(j.id)
    for i in spec.inputs:                        # a required input kept in the settings (e.g. HeteroRefine's maps)
        if i.setting and not i.optional and not settings.get(i.name):
            from .uimeta import missing_input
            raise ValueError(missing_input(job_type, i.name, i.doc))
    vals = coerce(spec.settings, settings or {})
    if job_type == "TemplateMatch" and "threshold_by" not in (settings or {}):    # a z threshold given (MCP / api
        try:                                                                       # `threshold=`) keeps by z, as it
            if float(vals.get("threshold") or 0) != 0:                            # did before threshold_by (tmfdr)
                vals["threshold_by"] = "z"
        except (TypeError, ValueError):
            pass
    import dataclasses as _dc
    need = [f.name for f in _dc.fields(spec.settings) if f.default is _dc.MISSING
            and f.default_factory is _dc.MISSING and f.name not in vals]
    if need:                                    # a setting without a default (MotionCtf's pixel size): said, not a crash
        raise ValueError(f"{job_type}: set {', '.join(need)} (no default: "
                         f"{'it is' if len(need) == 1 else 'they are'} read from your data collection)")
    s = spec.settings(**vals)
    if job_type == "Class3D":                       # (make's settings refusals here too: check_job says what make says)
        from .class3d import check_class3d, relax_input_refusal
        check_class3d(s)
        # (an input check_job stands in for by the first job of a join: new_job checks the join itself, whose rows
        # are its inputs' rows by uid, first input first - no member's own evidence is the join's)
        if why := relax_input_refusal(project, None if "particles" in joined else inputs.get("particles") or None,
                                      None if "poses" in joined else inputs.get("poses") or None, s):
            raise ValueError(why)
    if job_type == "MotionCtf" and args and args[0] is not None:     # (make's refusals here too: the total dose a
        from .pipeline_jobs import motion_refusal                       # movie needs - check said ok to dose 0)
        motion_refusal(project, project.job(args[0]), s)
    if job_type == "MicrographSubset":              # (make's refusals here too: check_job says what make says)
        from .micsubset import resolve
        resolve(project, args[0] if args else None, s)
    if job_type == "HeteroRefine":                  # (K different maps, the global search: as make refuses)
        check_hetero_refine(s, project)
    from .jobspec import when_refusal                # a value where it does nothing (uimeta.WHEN): refused
    if why := when_refusal(job_type, s):
        raise ValueError(f"{job_type}: {why}")
    # what the job is made with, checked (jobinputs.check_made): a class setting naming nothing in the input chosen
    # is dropped (its settings show what runs), what would fail or run on something else is refused
    say("checking the settings against the inputs")
    s, _ = check_made(project, spec, inputs, s, given, {**mreg, **reg})
    from .clearing import refuse_cleared_inputs      # inputs whose files were cleared (Disk space): run them again first
    say("checking the inputs' files")
    refuse_cleared_inputs(project, job_type, inputs, [a for a in args if isinstance(a, int)])
    refuse_refocused(project, job_type, [a for a in args if isinstance(a, int)])
    return args, s, inputs


# Jobs that do not take particles whose Extract job refocused them (its setting refocus, EXPERIMENTAL): they model or
# rewrite the particle images themselves (plain CTF: CtfRefine, Subtract, LocalRefine's subtraction, SubParticles,
# ExportParticles), or were not measured on such images. Polish takes them: it cuts the particles from the movies
# again (and writes them refocused in the same window and box unless told otherwise: PolishSettings.refocus_box_a).
REFOCUS_REFUSED = ("CtfRefine", "Subtract", "LocalRefine", "MultiBody", "MapScore", "SubParticles", "Modes3D",
                   "ModeMaps", "StatePathway", "ExportParticles", "RefineChain", "AttributeGains",
                   "ClassAverages", "BestMicrographs", "Sieve", "ParticleCurve")


def refuse_refocused(project: Project, job_type: str, input_ids, always: bool = False) -> None:
    """Refuse particles a refocusing Extract (or Polish refocus_box_a) cut for job types in REFOCUS_REFUSED; always:
    for any job_type (export.export names the files' writer)."""
    if job_type not in REFOCUS_REFUSED and not always:
        return
    for i in input_ids:
        try:
            st = _stack_of(project, project.job(i))
        except Exception:                                    # noqa: BLE001
            st = None
        if st is not None and st.params.get("refocus"):
            how = "refocus_box_a" if st.type == "Polish" else "refocus"
            raise ValueError(
                f"{job_type} does not take particles refocused by {st.name} (setting {how}): their images are already "
                f"multiplied by the CTF used when they were cut, and {job_type} models or rewrites the images with a "
                f"plain CTF of its own. The order that works: extract with refocus 0, run Refine3D / CtfRefine / "
                f"Polish on those particles, then extract again with refocus 2 or 3 from that job's particles (the "
                f"refocused extraction takes their refined CTF)")


# ------------------------------------------------------------------------------------------------- rerun
def rerun(project: Project, ref, log=print):
    """Run a job again: a particle job (any type in registry()) becomes a new job with the same
    parameters and inputs (the old one stays, for comparison); a movie job (MotionCtf, Pick, Extract) carries on with
    the movies it does not have yet (e.g. new ones of a live Import). Returns (job, run) where run() does the work
    (call it on a worker thread)."""
    from . import pipeline as pl
    from .scheduler import retired_refusal
    old = project.job(ref)
    if why := retired_refusal(project, old):        # (a job type or setting this version does not have)
        raise ValueError(why)
    if old.type in MOVIE_JOBS:
        project.set_status(old, "running")
        return old, lambda: pl.run(project, [old], log=log)
    spec = registry().get(old.type)
    if spec is None:
        from .project import type_available, unavailable_refusal
        raise ValueError(f"{old.type} jobs are not run again (make a new one)" if type_available(old.type)
                         else unavailable_refusal(old))
    from .jobspec import input_refs
    j = spec.make(project, *input_refs(spec, old.params), settings_as_stored(old, spec.settings),
                  old.label)                                   # the user's label stays
    from .maputil import job_bridge_rule, job_fsc_leakage, job_fsc_relion   # the FSC bridge rule it ran
    from .jobspec import retired_carry
    from .jobinputs_apply import POSES_CARRIED, POSES_NAMED
    for k_ in (POSES_NAMED, POSES_CARRIED):
        if old.params.get(k_) and j.params.get("poses") == old.params.get("poses"):
            project.set_params(j, **{k_: True})               # (the same inputs: named / carried as before)
    project.update_params(j, fsc_bridge_rule=job_bridge_rule(old.params),     # with (not a setting: settings_of drops
                          fsc_leakage=job_fsc_leakage(old.params),            # it; none = 1), its leakage correction
                          fsc_relion=job_fsc_relion(old.params),   # and the RELION curve (0); a removed setting value's
                          **retired_carry(old.params))             # note (jobspec.RETIRED_VALUES)
    j = project.job(j.id)
    return j, lambda: spec.run(project, j, log=log)
