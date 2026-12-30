# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tomography job types (tilt series -> tomograms) for the registry, the New job form and the queue:

    TomoImport       .mdoc files (+ tilt movies), stacks or a RELION 5 star; AreTomo / IMOD /    tomo_io.py
                     Warp alignments                                                            tomo_external.py
    TomoMotionCtf    tilt movies -> tilt images (+ even / odd), per-tilt CTF                     tomo_preprocess.py
    TomoAlign        tilt-series alignment (gold fiducials or patches), RELION 5 geometry       tomo_align.py
    TomoReconstruct  weighted back-projection, even / odd half tomograms                       tomo_reconstruct.py
    TomoPick         3D picks: template matching, blobs, spheres (surface particles), RELION in tomo_pick.py
    TomoHandPick     3D picks by hand: points, spheres, ellipsoids, filaments, surfaces; candidates tomohandpick.py
    TomoExtract      2D tilt stacks per particle (RELION 5 --stack2d), per-tilt CTF / dose      tomo_extract.py
    TomoReconstructParticle   half maps at the particles' poses (all tilts, CTF^2-weighted)     tomo_refine.py
    TomoRefine3D     gold-standard local refinement of the poses, tilts scored jointly          tomo_refine.py
    TomoCtfRefine    per-tilt defocus offset and scale from a refinement -> new tilt series      tomo_ctfrefine.py
    TomoPolish       per-tilt shift corrections from a refinement -> new tilt series             tomo_ctfrefine.py
    TomoClass3D      3D classes of refined particles at their fixed poses (EM over K maps)       tomo_class3d.py
    MembraneSegment  membranes in tomograms: Hessian sheets, plate voting, hysteresis, meshes   membranes.py
    TomoDewedge      missing wedge filled + denoised by a network trained on the half tomograms dewedge.py
    TomoImportDynamo a Dynamo table + tomogram list -> picks with Dynamo's poses (no images)     dynamo_import.py
    TomoCropSubvolumes  3D subtomograms at picked positions + each particle's missing wedge      subvol_job.py
    SubtomoRefine    3D subtomogram alignment and averaging in rounds (Castano-Diez 2012), gold std sta3d_job.py
    TomoExportDynamo picks and poses -> a Dynamo table, tomogram list, data folder, average          dynamo_export.py
    TomoExportWarp   picks and poses of tilt series -> a Warp / WarpTools project for M           warp_export.py
    DownloadCZPortal CryoET Data Portal runs: tomograms, tilt series, annotations as picks / labels  czportal.py

Each job writes tilt_series.json + tilts/ (tomo_io.TiltSeriesSet) with the columns it adds; the later ones also a
RELION 5 tilt_series.star in <job>/relion/.

    j1 = jobs.new_job(project, "TomoImport", {}, dict(mdoc="mdoc/", frames="frames/", apix=0.675, dose_per_tilt=3))
    j2 = jobs.new_job(project, "TomoMotionCtf", dict(tilts=j1.id), dict(bin=2)); tomo_registry()["TomoMotionCtf"].run(project, j2)
"""
from __future__ import annotations

from .jobspec import Input, JobSpec

TOMO_JOB_TYPES = ("TomoImport", "TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoPick", "TomoHandPick", "TomoExtract",
                  "TomoReconstructParticle", "TomoRefine3D", "TomoCtfRefine", "TomoPolish", "TomoClass3D",
                  "MembraneSegment", "TomoDewedge", "TomoImportDynamo", "TomoCropSubvolumes", "SubtomoRefine", "TomoExportDynamo",
                  "TomoExportWarp",
                  "DownloadCZPortal")
HEAVY = dict(TomoMotionCtf=(".mrc",), TomoReconstruct=(".mrc",), TomoExtract=(".mrcs",), TomoDewedge=(".mrc",),
             TomoCropSubvolumes=(".npy",))     # heavy files of their data folders (Storage card; purge: REBUILDABLE
                                               # only - none of these; a .npy counts inside Subvolumes/: _heavy_file)


def ensure_types():
    """project.JOB_TYPES with the tomography types (a no-op once project.py lists them itself)."""
    from . import project
    missing = tuple(t for t in TOMO_JOB_TYPES if t not in project.JOB_TYPES)
    if missing:
        project.JOB_TYPES = project.JOB_TYPES + missing
    for k, v in HEAVY.items():
        project.HEAVY.setdefault(k, v)


def _n(v, d=0):
    try:
        return f"{float(v):,.{d}f}"
    except (TypeError, ValueError):
        return ""


def tomo_registry() -> dict[str, JobSpec]:
    from . import tomo_align as ta
    from . import tomo_extract as te
    from . import tomo_io as ti
    from . import tomo_pick as tk
    from . import tomohandpick as thp
    from . import tomo_preprocess as tp
    from . import tomo_reconstruct as tr
    from . import tomo_ctfrefine as tc
    from . import tomo_refine as tf
    from . import tomo_class3d as tcl
    from . import membranes as mem
    from . import dewedge as dw
    from . import dynamo_import as dyn
    from . import dynamo_export as dxp
    from . import subvol_job as svj
    from . import sta3d_job as s3j
    from . import warp_export as wxp
    from . import czportal as czp
    ensure_types()
    parts = ("TomoExtract", "TomoRefine3D", "TomoReconstructParticle", "TomoClass3D")
    specs = [
        JobSpec("TomoImport", "register tilt series: SerialEM .mdoc files and their tilt movies, tilt stacks, or a "
                "RELION 5 tilt_series.star (its micrographs, CTF and alignment come along); alignments made by "
                "AreTomo, IMOD or Warp", ti.TomoImportSettings,
                (Input("tilts", ("TomoImport", "TomoMotionCtf"), optional=True,
                       doc="tilt series imported before, to give the alignments of another program (alignments)"),),
                lambda project, tilts, s, label="": ti.tomo_import_job(project, tilts, s, label), ti.run_tomo_import,
                key=lambda s: f"{_n(s.get('tilt_series'))} tilt series · {_n(s.get('tilts'))} tilts"),
        JobSpec("TomoMotionCtf", "tilt movies -> motion-corrected tilt images with even / odd sums, CTF of every tilt",
                tp.TomoMotionCtfSettings,
                (Input("tilts", ("TomoImport", "TomoMotionCtf"),
                       doc="the tilt series (an earlier TomoMotionCtf: CTF only - its tilt images refitted, with the "
                           "set's tilt axis or tilt_axis_deg, no frame alignment)"),),
                tp.tomo_motion_job, tp.run_tomo_motion,
                key=lambda s: f"{_n(s.get('tilts'))} tilts · {_n(s.get('defocus_median_a'))} Å df",
                figures=("ctf_*.png",)),
        JobSpec("TomoAlign", "tilt-series alignment: several engines (gold fiducials, tracked patches, 3D features, a "
                "bundle adjustment with magnification and deformation) scored by a feature hold-out, the best kept",
                ta.TomoAlignSettings,
                (Input("tilts", ("TomoMotionCtf", "TomoImport", "TomoPolish", "TomoCtfRefine"),
                       doc="the tilt images (a TomoPolish job: its particle-refined alignment is one of the engines)"),
                 Input("picks", tk.PICK_JOB_TYPES, optional=True,
                       doc="particles picked in a tomogram of these tilts (any earlier alignment): the referee scores "
                           "every engine at them, and they move the features and sharpness engines")),
                ta.tomo_align_job, ta.run_tomo_align,
                key=ta.job_key,
                figures=("align_*.png",)),
        JobSpec("TomoReconstruct", "tomograms by weighted back-projection (+ even / odd halves), optionally CTF "
                "phase-flipped or deconvolved", tr.TomoReconstructSettings,
                (Input("tilts", kind="tilts",
                       doc="the aligned tilt series: any job holding one - TomoAlign, an aligned TomoImport or "
                           "TomoMotionCtf, or a TomoCtfRefine / TomoPolish correction (its per-tilt shifts, image "
                           "warp, tilt rotations, defocus and re-summed tilt images: the tilt series an extraction "
                           "from it uses)"),),
                tr.tomo_reconstruct_job, tr.run_tomo_reconstruct,
                key=lambda s: f"{_n(s.get('tomograms'))} tomograms · {_n(s.get('apix'), 1)} Å/vox",
                figures=("tomo_*.png",)),
        JobSpec("TomoPick", "3D picks in tomograms: template matching (missing wedge and CTF in the template), blobs, "
                "spheres with particles on their surfaces, or RELION 5 picks / sphere annotations", tk.TomoPickSettings,
                (Input("tomograms", ("TomoReconstruct", "Denoise", "TomoDewedge", "TomoAlign", "TomoImport",
                                     "TomoMotionCtf"),
                       doc="the tomograms (TomoReconstruct, or a Denoise / TomoDewedge job of one: its denoised / "
                           "wedge-filled copies; an aligned tilt-series job for RELION picks)"),),
                tk.tomo_pick_job, tk.run_tomo_pick,
                key=lambda s: f"{_n(s.get('picks'))} picks" + (f" · {_n(s.get('spheres'))} spheres"
                                                                if s.get("spheres") else ""),
                figures=("picks_*.png",), holds=("picks",)),      # (3D picks, as TomoHandPick: pickjobs.PICK_JOB_TYPES)
        JobSpec("TomoHandPick", "3D picks by hand: points (with a direction), spheres, ellipsoids, filaments and "
                "surfaces clicked on the tomograms, sampled into particles with pose priors; and / or the candidates "
                "of a picking job accepted, rejected, added or thresholded", thp.TomoHandPickSettings,
                (Input("tomograms", ("TomoReconstruct", "Denoise", "TomoDewedge"),
                       doc="the tomograms to pick on (TomoReconstruct, or a Denoise / TomoDewedge job of one: shown "
                           "as it denoised / filled them)"),
                 Input("candidates", tk.PICK_JOB_TYPES, optional=True,
                       doc="automatic picks in these tomograms to go through (a TomoPick or another TomoHandPick)")),
                thp.make, thp._finish, key=thp.key, holds=("picks",)),
        JobSpec("TomoExtract", "particles as 2D tilt stacks (RELION 5 stack2d): each tilt cut at the projected "
                "position, CTF (defocus at the particle's depth) and dose weight per tilt", te.TomoExtractSettings,
                (Input("picks", tk.PICK_JOB_TYPES + ("TomoRefine3D", "TomoReconstructParticle", "SubtomoRefine",
                                 "TomoImportDynamo", "Select"),
                       doc="the 3D picks (or refined particles: cut again at their refined positions and poses - a "
                           "subtomogram averaging's too; a Dynamo import whose tomograms are linked to a tilt-series "
                           "set; or a Select of 2D classes of tilt-stack particles: those particles' picks)"),
                 Input("tilts", ("TomoAlign", "TomoReconstruct", "TomoMotionCtf", "TomoImport", "TomoCtfRefine",
                                 "TomoPolish"), optional=True, no_default=True,  # (an override: not the newest
                       doc="tilt series to cut from (default: the picks' own)")),    # job, maybe of other series)
                te.tomo_extract_job, te.run_tomo_extract,
                key=lambda s: f"{_n(s.get('particles'))} particles · {_n(s.get('frames_mean'), 1)} tilts · "
                              f"{_n(s.get('apix'), 2)} Å",
                figures=("stacks.png",), holds=("stacks",)),     # (tilt-stack particles: what the tomography 3D
        # jobs, Class2D and ExportParticles take by their type lists - not single-particle "images")
        JobSpec("TomoReconstructParticle", "a map from tilt-stack particles at their poses: every tilt image "
                "inserted with its CTF^2 x dose weight, gold-standard half maps and their FSC",
                tf.TomoReconstructParticleSettings,
                (Input("stacks", parts + ("Select",), classes=True,
                       doc="the particles (an extraction, or a refinement's poses; or a Select of 2D classes of "
                           "tilt-stack particles: those particles, with their poses where the job behind it has them)"),),
                tf.tomo_reconstruct_particle_job, tf.run_tomo_reconstruct_particle,
                key=lambda s: f"{_n(s.get('resolution_solvent_mask_a'), 2)} Å {s.get('symmetry') or s.get('sym', '')}",
                figures=("fsc.png", "map_views.png", "helical_hypotheses.png"), holds=("map", "halves")),
        JobSpec("TomoRefine3D", "subtomogram averaging: gold-standard local refinement of the particles' poses (3D "
                "orientation and origin), all tilt images of a particle scored together", tf.TomoRefine3DSettings,
                (Input("stacks", parts + ("Select",), classes=True,
                       doc="the particles (an extraction, or a refinement's poses; or a Select of 2D classes of "
                           "tilt-stack particles: those particles, with their poses where the job behind it has them)"),
                 Input("reference", tf.POSE_JOBS, optional=True, kind="map",
                       doc="the starting map (default: the half maps at the particles' poses)")),
                tf.tomo_refine3d_job, tf.run_tomo_refine3d,
                key=lambda s: f"{_n(s.get('resolution_solvent_mask_a'), 2)} Å {s.get('symmetry') or s.get('sym', '')}",
                figures=("fsc.png", "progress.png", "map_views.png"), holds=("map", "halves")),
        JobSpec("TomoCtfRefine", "per-tilt defocus offset and amplitude scale from a subtomogram refinement (all "
                "particles of a tilt against their half map); a new tilt series to extract again with",
                tc.TomoCtfRefineSettings,
                (Input("stacks", ("TomoRefine3D", "TomoReconstructParticle"), doc="the refinement (poses, half maps)"),
                 Input("tilts", ("TomoCtfRefine", "TomoPolish"), optional=True, no_default=True,
                       doc="tilt series to correct (default: the particles' extraction's)")),
                tc.tomo_ctfrefine_job, tc.run_tomo_ctfrefine,
                key=lambda s: f"{_n(s.get('tilts_fitted'))} tilts · |Δdf| {_n(s.get('delta_abs_median_a'))} Å",
                figures=("ctf_refine.png",), holds=("tilts",)),
        JobSpec("TomoPolish", "per-tilt shift corrections from a subtomogram refinement (all particles of a tilt "
                "against their half map); a new tilt series to extract again with", tc.TomoPolishSettings,
                (Input("stacks", ("TomoRefine3D", "TomoReconstructParticle"), doc="the refinement (poses, half maps)"),
                 Input("tilts", ("TomoCtfRefine", "TomoPolish"), optional=True, no_default=True,
                       doc="tilt series to correct (default: the particles' extraction's)")),
                tc.tomo_polish_job, tc.run_tomo_polish,
                key=lambda s: f"{_n(s.get('tilts_fitted'))} tilts · shift {_n(s.get('shift_median_a'), 2)} Å",
                figures=("polish.png",), holds=("tilts",)),
        JobSpec("TomoClass3D", "3D classification of refined subtomograms at their fixed poses: K maps by expectation "
                "maximisation, each particle's class; a later refinement takes some classes",
                tcl.TomoClass3DSettings,
                (Input("stacks", ("TomoRefine3D", "TomoReconstructParticle"),
                       doc="the refinement whose particles and poses are classified"),),
                tcl.tomo_class3d_job, tcl.run_tomo_class3d,
                key=lambda s: " / ".join(f"{_n(r.get('particles'))}" for r in (s.get("class_table") or [])),
                figures=("classes.png",), holds=("map", "halves")),
        JobSpec("MembraneSegment", "membranes in tomograms without a trained network: a multi-scale Hessian sheet "
                "measure, plate voting along each sheet to bridge gaps, a hysteresis threshold (automatic from a "
                "phase-randomised copy, changed on the page without recomputing), surfaces kept by area: labels, "
                "meshes and a table per tomogram", mem.MembraneSegmentSettings,
                (Input("tomograms", mem.INPUT_TYPES, doc="the tomograms (a Reconstruct tomograms job, or a Denoise job "
                                                         "of one: its denoised tomograms)"),),
                mem.membrane_job, mem.run_membrane_segment,
                key=lambda s: f"{_n(s.get('membranes'))} membranes · {_n(s.get('area_nm2'))} nm²",
                figures=("membranes_*.png",), holds=()),
        dw.spec(),
        dyn.spec(),
        svj.spec(),
        s3j.spec(),
        dxp.spec(),
        wxp.spec(),
        czp.spec(),
    ]
    return {sp.type: sp for sp in specs}


def new_job(project, job_type: str, inputs: dict, settings: dict | None = None, label: str = ""):
    """jobs.new_job for the tomography types: inputs by the job types each lists (an input of kind tilts: any job
    holding a tilt series - jobinputs.type_holds over this registry, so TomoReconstruct takes TomoCtfRefine /
    TomoPolish), settings coerced. Every other input through jobinputs.input_refusal, the chooser's and
    jobs.new_job's rule (a 3D job on stacks that are not CTF-premultiplied, ...)."""
    from .jobinputs import KIND_HOLDS, KIND_WORDS, input_refusal, type_holds
    from .jobspec import coerce
    reg = tomo_registry()
    spec = reg.get(job_type)
    if spec is None:
        raise ValueError(f"unknown tomography job type {job_type!r} (known: {sorted(reg)})")
    args = []
    for i in spec.inputs:
        ref = inputs.get(i.name)
        if ref in (None, "", 0):
            if not i.optional:
                from .uimeta import missing_input
                raise ValueError(missing_input(job_type, i.name, i.doc))
            args.append(None)
            continue
        j = project.job(ref)
        if i.kind == "tilts":
            if not set(type_holds(j.type, reg)) & set(KIND_HOLDS["tilts"]):
                raise ValueError(f"{job_type}: input {i.name!r} takes {KIND_WORDS['tilts']}, not {j.name}")
        elif j.type not in i.types:
            raise ValueError(f"{job_type}: input {i.name!r} must be a {'/'.join(i.types)} job, not {j.name}")
        elif why := input_refusal(project, spec, i, j):
            raise ValueError(why)
        args.append(j.id)
    extra = set(inputs) - {i.name for i in spec.inputs}
    if extra:
        raise ValueError(f"{job_type}: unknown inputs {sorted(extra)}")
    s = spec.settings(**coerce(spec.settings, settings or {}))
    from .jobspec import when_refusal                # a value where it does nothing (uimeta.WHEN): refused
    if why := when_refusal(job_type, s):
        raise ValueError(f"{job_type}: {why}")
    return spec.make(project, *args, s, label)
