# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reconstruct: a 3D map from particle images at poses another job found - no alignment, no refinement.

The poses come from any job holding 3D poses (Refine3D, HeteroRefine / Class3D / ModeMaps - all particles or one
class -, LocalRefine, InitialModel, SymExpand, ImportParticles with 3D poses, TemplateMatch's picks), matched to the
particle images by uid as every 3D job does (jobs._posed_particles: shifts relative to these images' box centres,
duplicates left out). Each image is inserted once into its gold-standard half (the poses' own half sets when they carry
them, else a random split; symmetry by resampling the accumulators, abinitio.Volume as refine_particles' back-projection),
the halves solved with refine_particles' regulariser (or a Wiener filter from their FSC), and the job writes what a
refinement writes: map.mrc (FSC-weighted, solvent-masked) / map_nomask.mrc / half maps / mask.mrc, the FSC set
(fscset: corrected, tight, loose, spherical, unmasked; directional FSC), views, map views, the sharpened map; its
particle table repeats the poses with their half sets, so a Refine3D / CtfRefine / Polish can continue from it.

Uses: what do these poses give without any refinement (template-matching poses: are they right?), a map of one class
at the consensus poses, the map of a subset or at an imported alignment, the same poses at another symmetry / box /
resolution limit. With compare (any job with a map) the FSC of this map against that one (same frame: the poses'),
compare_fsc.png. TemplateMatch poses carry each pick's best defocus plane: pose_defocus uses it instead of the
images' CTF (the micrograph's fit).

    j = reconstruct_job(project, particles=ex, poses=tm, compare=None, s=ReconstructSettings(sym="D2"))
    run_reconstruct(project, j)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from .jobspec import params_of, settings_of
from .maputil import shared_band_job
from .project import CLASS_JOBS, Job, Project, logged


@dataclass
class ReconstructSettings:
    VERSION: ClassVar[int] = 3      # 2: nu retired for local_reg (jobs.nu_renamed); 3: particle_weights
                                    # (older jobs: off, as they ran)
    sym: str = "C1"                 # point-group symmetry imposed on the map (the user's choice; the poses' own job's
                                    # symmetry is not taken over)
    classes: tuple = ()             # poses from a job with classes (HeteroRefine, Class3D, ModeMaps): only the particles
                                    # of these 1-based classes ("job:class" sets it); empty: all of them
    align_classes: str = ""         # a point group (e.g. C4): poses from a job with classes - each class's poses turned by
                                    # the group's operator that brings its class map onto the largest class's (A S^T),
                                    # before every class is reconstructed together: one partner per particle at one of
                                    # n symmetric sites, classified over all sites, made one map; the operators are chosen
                                    # to ALIGN_CLASSES_RES_A, each half set from its own class half maps
    max_res_a: float = 0.0          # resolution limit (A): images loaded to Nyquist there, the maps to one Fourier pixel
                                    # below it (0: the particles' Nyquist)
    box_px: int = 0                 # working box of the maps (px; Fourier-cropped images, so Nyquist 2 x box_a / box_px):
                                    # another way to give max_res_a; 0: from max_res_a
    halves: str = "auto"            # gold-standard half sets: "auto" (the poses' own where they carry them - a particle
                                    # stays in the half it was aligned in -, else a random split) | "random"
    seed: int = 0                   # random half split
    min_fit: float = 0.0            # only particles whose pose score (the poses job's fit; TemplateMatch: the z-score) is
                                    # at least this; 0: all
    pose_defocus: bool = True       # the poses job holds per-particle defocus (TemplateMatch: each pick's best defocus
                                    # plane): use it instead of the images' CTF
    particle_scale: bool = True     # the poses job holds a per-particle contrast scale (Refine3D particle_scale): each
                                    # image inserted with it, as the refinement did (without it a Reconstruct at a
                                    # particle_scale refinement's poses does not remake its map: TMV, EMD-55006 FSC
                                    # 0.5 2.42 vs 2.34 A)
    particle_weights: bool = False  # weight each particle by a relative B-factor fitted against the map of the other
                                    # quarter of its own half set and shrunk toward the population (pweights.py): the
                                    # envelope exp(-B |k|^2 / 4) on its CTF, so a particle whose high-resolution
                                    # signal fades early adds little there (Wiener insertion); summary
                                    # particle_weights, table column weight_b. Not with soft_final. At Refine3D poses,
                                    # one shared mask, map-model FSC in the model's mask: beta-gal 4,452 (6CVM,
                                    # 3.5-2.8 A) 0.5378 -> 0.5421 (shuffled weights 0.5352), 20 -> 25 s; apoferritin
                                    # EMPIAR-10216 15,514 (7A4M, 2.4-1.9 A) 0.6933 -> 0.6980 (shuffled 0.6813; with
                                    # sphere-masked quarter maps 0.6973), 39 -> 64 s. Off: gains of 0.004-0.005
    mask: str = "auto"              # solvent mask for the FSC and map.mrc: "auto" (made from the map, noise from the
                                    # half maps, as Refine3D's), "none" (the soft particle sphere), a MaskCreate job or
                                    # .mrc path
    wiener: float = 0.0             # > 0: half maps regularised by their FSC (Wiener / MAP, Scheres 2012a's tau2
                                    # with this fudge; then the map is not FSC-weighted again); 0: Refine3D's fixed
                                    # regulariser and the map weighted by sqrt(2 FSC / (1 + FSC)) - the same maps a
                                    # Refine3D makes at its final poses
    regulariser: str = "fixed"      # how the half maps are solved: "fixed" (2 % of each shell's mean weight), the only
                                    # one: "sampling" (a Wiener term measured from both halves' voxels) was removed -
                                    # refused at make; an older job with it runs "fixed" (jobspec.RETIRED_VALUES)
    soft_final: int = 0             # 1: after the reconstruction at the poses, one iteration with soft insertion: each
                                    # half set searched locally (soft_step_deg) against its own half map and each
                                    # particle put in at the local poses holding 0.99 of its posterior, weighted
                                    # (refine_particles soft_mass, n_iter 1); the maps,
                                    # FSC and mask come from it; the poses written stay the input's. 0: off. Not with
                                    # the Ewald correction, per-particle defocus, reweight or wiener
    soft_step_deg: float = 0.5      # ... the local grid's angular step (deg; the refinement's last step, 0.5 by default)
    pad: int = 0                    # padding of the 3D spectra: 0 automatic (2 if it fits the GPU, else 1), 1 or 2
    refocus_a: float = 0.0          # EXPERIMENTAL compact box (A; 0 off): as Refine3D's refocus_a (engine
                                    # Params.refocus_a). HCN1 at fixed poses, FSC to the other half of the 333 A
                                    # reconstruction at 4.5-4 A: 333 A box 0.212, 208 A refocused 0.223, 208 A cut 0.124
    ewald: str = "off"              # Ewald sphere curvature correction (backproject(ewald=), ewald.py): off, +1 / -1 the
                                    # side bands' sign (the wrong one makes the map worse than none), both = reconstruct
                                    # flat, +1 and -1 and keep the best by the corrected masked FSC in the top band
                                    # (ewald_fsc.png, summary "ewald"; ~4 x the back-projection time), auto = the sign a
                                    # CtfRefine behind the particles measured (its ewald_check), else off. Flat / +1 /
                                    # -1: beta-gal at refined poses (5,143, D2) 2.882 / 2.904 / 2.867 A, vs 6CVM mean
                                    # FSC 3.5-2.8 A 0.639 / 0.619 / 0.647; TMV (180 A wide, 300 kV) at refined helical
                                    # poses, C1 (no screw imposed) 3.337 / 3.327 / 3.435 A
    diameter_a: float = 0.0         # particle diameter for the sphere / mask (0: from the extraction)
    sharpen: bool = True            # sharpen the half maps with the job's own mask (sharpened.mrc, postprocess.png)
    local_res: bool = False         # ... and the local resolution
    mtf: str = ""                   # ... detector MTF (RELION .star, "auto", "ideal"); empty: none
    mtf_apix: float = 0.0           # ... the pixel size the MTF refers to (0: the map's)
    compare_class: int = 0          # the comparison job has classes: compare with this class's map (1-based; 0: the
                                    # largest class)
    keep_duplicates: bool = False       # expert override: keep particles picked twice (centres closer than half the
                                        # picking diameter on one micrograph; counted and logged) - pairs in different
                                        # half sets inflate the FSC, and the half-set record says so
    gpus: str = "auto"              # GPUs: "auto" or a list like "0,2" (images shared among them)
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off
    local_reg: bool = False         # local regularisation of the half maps (Refine3D local_reg, localreg.py): each half weighted band by band and region by region by its local SNR from
                                    # its own map. Writes half1_lr.mrc / half2_lr.mrc (start maps of a continued
                                    # refinement) and local_reg_res.mrc; the FSC, the
                                    # resolution and map.mrc stay those of the unfiltered halves
    local_reg_window: float = 1.0   # ... the local power window's sigma in wavelengths of each band
    local_reg_power: float = 1.0    # ... gain (2 s / (1 + 2 s)) ** power
    local_reg_kappa: float = 3.0    # ... standard errors of the local power left out of the SNR
    local_reg_noise: str = "fsc"    # ... the noise per band: "fsc" (inside the mask, from the FSC) or "solvent"
    reweight: bool = False          # EXPERIMENTAL: weight each particle by (median view density / its view's) **
                                    # reweight_gamma (no particle left out). Measured worse than off: at true poses on 80 %
                                    # one view cc to the truth 0.958 -> 0.951 (0.5) / 0.947 (1), cFAR 0.59 -> 0.51 / 0.53; RebalanceViews
                                    # is the measured way (docs/preferred-orientation.md)
    reweight_gamma: float = 0.5     # ... the exponent (0: unweighted, 0.5: square root, 1: full equalisation)
    omit_composite: bool = False    # poses of a TemplateMatch job: also an omit composite map (tmomit.py) - the atomic
                                    # model cut into segments, the picks' poses refined on the micrographs against the
                                    # template without each segment, each segment's region cut from its own map and
                                    # stitched (composite_omit.mrc + halves); per segment the density left in the
                                    # omitted region (Omega, Lucas & Grigorieff 2023) against a full-template arm, and a
                                    # phase-randomised control of the composite FSC (Zhang, Grant & Grigorieff 2026)
    omit_model: str = ""            # ... the atomic model in the template map's frame: a fitted model job (FitModel,
                                    # RefineModel), a PDB id or a .pdb / .cif file; empty: the template job's own model
                                    # (a ModelMap template)
    omit_chains: str = ""           # ... only these chains (e.g. "A"); empty: all
    omit_residues: str = ""         # ... only these residues, e.g. "A:100-300, B:1-50"; empty: all of the chains
    omit_segment: int = 10          # ... residues per omitted segment (the paper: ~10)
    omit_overlap: int = 0           # ... residues shared by consecutive segments (0: none; overlaps averaged)
    omit_radius_a: float = 3.0      # ... the omitted region: within this distance of the segment's atoms (A), + 2 A edge
    omit_jitter_deg: float = 0.0    # ... each start moved by this rotation (deg) and up to 1 px before the local
                                    # refinement (0: the search's angle_step), the same moves in every arm
    omit_max_segments: int = 40     # ... at most this many segments (the first in the model; 0: all): each costs one
                                    # refinement of every pick + one reconstruction
    omit_control_a: float = 0.0     # ... phases randomised past this resolution for the control (A; 0: where the
                                    # template-match map's unmasked FSC falls below 0.8)

    @classmethod
    def renamed(cls, values: dict) -> dict:
        from .jobs import nu_renamed
        return nu_renamed(values)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        params = cls.renamed(params) if from_version < 2 else dict(params)
        if from_version < 3:
            params.setdefault("particle_weights", False)
        return params


def default_poses(project: Project, p: Job):
    """The poses that go with a particle job when none were given (jobinputs.poses_of, the one rule): an alignment
    job's own, or the nearest job with 3D poses its particles came from - through 2D classifications, selections and
    extractions of the same particles (the TemplateMatch job an Extract job cut its picks from: template matches
    carry 3D poses)."""
    from .jobinputs import poses_of
    try:
        return poses_of(project, p)
    except KeyError:                                 # (a job on the way was deleted)
        return None


def no_poses_refusal(project: Project, p: Job, what: str) -> str:
    """The refusal of a job that needs 3D poses for particles that have none anywhere upstream."""
    from .jobinputs import no_poses_text
    try:
        why = no_poses_text(project, p)
    except KeyError:
        why = ""
    return (f"{what} needs 3D poses: {why or p.name + ' has none'}. Give the poses input (a refinement, a 3D "
            f"classification, ab initio, a template-matching job, imported 3D poses ...): its poses are matched to "
            f"these particles one by one")


TM_BAND_EDGE = 0.98          # x the search's res_a: a resolution coarser than this is inside the template's band


def template_bias_warning(resolution_a: float | None, search_res_a: float | None) -> str | None:
    """A map made at TemplateMatch poses: half maps share the template's bias within the search's band, so an FSC
    crossing coarser than (about) the search resolution says nothing about the particles. Measured
    (records/benchmarks/tm2d-audit.md): beta-gal picks found on phase-randomised micrographs, searched at 3.5 A, reconstruct to a
    masked half-map FSC 0.143 at 3.70 A from noise alone, with FSC ~0 past 3.5 A. None when the crossing lies past
    the band (that part of the curve is the images' own)."""
    if not search_res_a or resolution_a is None or not np.isfinite(resolution_a) or resolution_a <= 0:
        return None
    if resolution_a < TM_BAND_EDGE * float(search_res_a):
        return None
    # (picks on pure noise reach a masked FSC 0.143 at ~1.06 x the search resolution)
    return (f"resolution {resolution_a:.2f} A is within the template-matching search band ({float(search_res_a):.2f} A): "
            f"the half maps share the template's bias there, so this FSC does not measure the particles - judge the "
            f"map by an omitted region (TemplateMatch omit_sphere), by FSC past the search band, or after a refinement")


def check_reconstruct(s) -> None:
    """Reconstruct's settings-only refusals (reconstruct_job; an edit in place: scheduler._settings_checks)."""
    if str(s.halves).lower() not in ("auto", "random"):
        raise ValueError(f"halves {s.halves!r}: auto or random")
    from .jobspec import refuse
    if align_classes_refusal(s.align_classes):
        refuse(align_classes_refusal(s.align_classes))
    from .jobs import refocus_refusal, regulariser_refusal
    refocus_refusal(s)                                # (session_3d refused it at run)
    regulariser_refusal(s)
    from .jobspec import refuse
    if int(s.soft_final or 0) > 0:                    # settings-only cases (per-particle defocus of the poses: at run)
        from .ewald import mode as ewald_mode
        clash = [w for w, on in (("ewald", ewald_mode(s.ewald) in ("+1", "-1", "both")),
                                 ("particle_weights", bool(s.particle_weights)), ("reweight", bool(s.reweight)),
                                 ("wiener", float(s.wiener or 0) > 0)) if on]
        if clash:
            refuse(f"soft_final cannot run with {', '.join(clash)}: turn one of them off")
            # (the run switched soft_final off with them, unsaid)


def reconstruct_job(project: Project, particles, poses, compare, s: ReconstructSettings, label: str = "") -> Job:
    """particles: the particle images (an Extract / Select / Polish / CtfRefine job ...); poses: the job whose 3D
    poses are used (default: the particles job's, or the nearest job with 3D poses they came from - default_poses);
    compare: an optional job with a map to compute the FSC against."""
    from .jobinputs import holds, need
    from .jobs import mask_jobs
    p = project.job(particles)
    q = project.job(poses) if poses not in (None, "", 0) else default_poses(project, p)
    if q is None:
        raise ValueError(no_poses_refusal(project, p, "Reconstruct"))
    if "poses" not in holds(project, q) and not (q.type == "ImportParticles" and q.status != "finished"):
        raise ValueError(f"{q.name} holds no 3D poses")
    if q.type == "ImportParticles" and q.status == "finished" and "rot" not in project.table(q, "particles").columns:
        raise ValueError(f"{q.name} has no 3D poses (its input had none)")
    c = need(project, compare, ("map",), "Reconstruct (compare)") if compare not in (None, "", 0) else None
    check_reconstruct(s)
    if str(s.align_classes or "").strip():
        from .project import has_classes
        if not has_classes(q):
            raise ValueError(f"align_classes needs poses from a job with classes (a Class3D, HeteroRefine ...): "
                             f"{q.name} has none")
    if s.omit_composite and q.type != "TemplateMatch":
        raise ValueError(f"omit_composite needs the poses of a TemplateMatch job ({q.name} is a {q.type}): the "
                         f"omit templates are refined against on its micrographs")
    sym = str(s.sym or "C1").strip().upper()
    if s.omit_composite and not _job_pending(project, s.omit_model):    # model, segments, fit, symmetry: refused now,
        from .tmomit import prepare                  # not after the reconstruction (checked again when it runs)
        prepare(project, s, q, sym)
    ins = [p, q] + ([c] if c is not None else []) + mask_jobs(project, s.mask)
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    tag = f"{sym}_from{q.id:03d}" + (f"_cls{'-'.join(str(k) for k in s.classes)}" if s.classes else "")
    return project.new_job("Reconstruct", dict(params_of(s), sym=sym, particles=p.id, poses=q.id, poses_type=q.type,
                                               compare=None if c is None else c.id), ins, label or tag)


def _job_pending(project: Project, spec) -> bool:
    """omit_model names a job that has not finished yet (queued ahead: its model is checked when this job runs)."""
    t = str(spec or "").strip()
    if not t or not (t.isdigit() or (len(t) > 3 and t[:3].isdigit() and t[3] == "_")):
        return False
    try:
        return project.job(int(t[:3]) if not t.isdigit() else int(t)).status != "finished"
    except (KeyError, ValueError):
        return False


# ---------------------------------------------------------------------------------------------- back-projection
def backproject(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, half: torch.Tensor, sym: str = "C1",
                b: int | None = None, pad: int = 2, grid_correct: bool = False, weight: torch.Tensor | None = None,
                ctf_p: torch.Tensor | None = None, into: list | None = None, ewald: float = 0.0):
    """The two gold-standard half Volumes of images idx at poses A (n, 3, 3) and shifts t (n, 2) (A, model shift):
    every image x CTF inserted once (with CTF^2) into the Volume of its half (half (n,) 0 / 1), to b / 2 - 1 of box b -
    refine_particles' back-projection with one model and hard poses, shared among the GPUs of clf
    (abinitio.on_devices: per-GPU accumulators added on the master); symmetry by one resampling of the accumulators
    (pad 2, abinitio.SYM_RESAMPLE) or insertion at every operator (pad 1). weight: per-image weight (0: left out; -1
    takes out images inserted before, sieve.py); ctf_p: CTF parameters per row (n, 6) instead of clf.ctf_p[idx]. into:
    the Volumes to add these images to, one per value of half (two; sieve.py: four quarters) (running
    sums, particlecurve.py; never solved in place: solve() completes the x = 0 plane); give sym "C1" with it unless pad
    1 (resample the summed accumulators once, on a copy). ewald (+1 / -1, 0: off): Ewald sphere curvature correction
    by RELION's / Russo & Henderson's single side bands - each image inserted twice, x (ctf +- i ctf_q) / 2 on the two
    caps of the sphere +-ewald lambda k^2 / 2 off the plane (ctf_q: the CTF with its phase turned by 90 deg), each with
    weight ewald.sideband_weight (ctf^2 / 2 where the particle's two side-band images overlap, so the two add up to the
    flat insertion at low frequencies; |a|^2 where they are apart; the overlap from clf.p.diameter_a); the sign is the
    side band's hand (the wrong one doubles the error instead of removing it: compare both). Returns [h0, h1] with
    accumulators (solve them)."""
    from . import abinitio as ab
    from .engine import TWO_PI, ctf_2d, freqs, has_bfactor
    dev, box_a = clf.dev, clf.box_a
    b = b or clf.bmax
    n = len(idx)
    ops = ab.symmetry_ops(sym).to(dev)
    sym_after = len(ops) > 1 and pad >= 2 and ab.SYM_RESAMPLE
    kmax = b / 2 - 1
    bp_n = ab.backprojection_batch(b, dev)
    half = torch.as_tensor(half).long().cpu()
    weight = torch.ones(n) if weight is None else torch.as_tensor(weight).float().cpu()
    cp = clf.ctf_p if ctf_p is None else torch.as_tensor(ctf_p).float()
    bfac = has_bfactor(cp)
    ph = TWO_PI / box_a
    from .ewald import sideband_weight
    diam_e = float(getattr(getattr(clf, "p", None), "diameter_a", 0.0) or 0.0)     # the side bands' overlap (ewald.py)
    vols = into
    if vols is None:
        vols = [ab.Volume(b, dev, pad=pad, grid_correct=grid_correct, spectrum=False) for _ in (0, 1)]
        for v in vols:
            v.clear()

    def bp(lo, hi, d):
        vd = vols if torch.device(d) == torch.device(dev) else \
            [ab.Volume(b, d, pad=pad, grid_correct=grid_correct, spectrum=False) for _ in vols]
        fy, fx = freqs(b, d)
        ops_d = None if sym_after else ops.to(d)
        zeta = None
        if ewald:                               # cycles / box: lambda |k|^2 / 2 with k = f / box_a, times box_a
            zeta = float(ewald) * clf.optics.wavelength * (fy[:, None] ** 2 + fx[None, :] ** 2) / (2.0 * box_a)
        # (fewer images a step when the GPU is nearly full - CtfRefine's Ewald check beside its half maps: ~12 image
        # spectra of temporaries per image, half the free memory, the cached blocks counted as free and not released:
        # Sieve's many calls keep their old path; the steps' sums are the same)
        n_d = min(bp_n, int(max(16, 0.5 * ab._free(d, release=False) // (12 * b * (b // 2 + 1) * 8))))
        for i in range(lo, hi, n_d):
            i2 = min(i + n_d, hi)
            x = clf._fetch(idx[i:i2], d, b)
            rows = cp[idx[i:i2]] if ctf_p is None else cp[i:i2]
            ctf = ctf_2d(rows.to(d), clf.optics, fy, fx, box_a, bfactor=bfac)
            tt = t[i:i2].to(d).float()
            xs = x * torch.exp(1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            hh, ww = half[i:i2], weight[i:i2]
            AA = A[i:i2].to(d).float()
            for h in range(len(vd)):
                sel = torch.nonzero((hh == h) & (ww != 0)).squeeze(1)     # (host tensors: no GPU sync; a negative
                                                                          # weight takes images out: sieve.py)
                if not len(sel):
                    continue
                sd = sel.to(d)
                w3 = ww[sel].to(d)[:, None, None]
                if zeta is None:
                    vd[h].insert((xs * ctf)[sd] * w3, (ctf * ctf)[sd] * w3, AA[sd], kmax=kmax, ops=ops_d)
                else:
                    rq = rows[sel.to(rows.device)].to(d).clone()
                    rq[:, 3] += 90.0
                    cq = ctf_2d(rq, clf.optics, fy, fx, box_a, bfactor=bfac)
                    c_ = ctf[sd]
                    w2 = sideband_weight(rq, clf.optics, fy, fx, box_a, diam_e, c_, cq) * w3
                    vd[h].insert(xs[sd] * (0.5 * (c_ + 1j * cq)) * w3, w2, AA[sd], kmax=kmax, ops=ops_d, kz=zeta)
                    vd[h].insert(xs[sd] * (0.5 * (c_ - 1j * cq)) * w3, w2, AA[sd], kmax=kmax, ops=ops_d, kz=-zeta)
                    del rq, cq, c_, w2
            del x, ctf, xs
        return vd

    for vd in ab.on_devices(clf, n, bp):
        if vd is not vols:
            for h in range(len(vols)):
                vols[h].add_acc(vd[h])
    if sym_after:
        for v in vols:
            v.symmetrize(ops)
    return vols


def solve_halves(vols, fsc: torch.Tensor | None = None, wiener: float = 0.0, regulariser: str = "fixed", log=None,
                 *, compact=False):
    """Solve both half Volumes as refine_particles does: num / (den + 2 % of the shell's mean den), or with fsc and
    wiener > 0 the Wiener / MAP regulariser from that FSC (abinitio._regularise_solve). regulariser: "fixed", the only
    one (the sampling-aware Wiener term measured from both halves was removed). The accumulators stay (a second solve
    with the FSC of the first)."""
    from . import abinitio as ab
    if str(regulariser or "fixed").lower() != "fixed":
        raise ValueError(f"regulariser {regulariser!r}: only 'fixed'")
    for v in vols:
        ab._regularise_solve(v, 0.02, fsc=fsc if wiener > 0 else None, tau2_fudge=wiener or 1.0, compact=compact)


# ---------------------------------------------------------------------------------------------- the job
def _soft_pass(clf, idx, A, t, half, sym, b, pad, vols, make_mask, box_a, s, log):
    """Reconstruct soft_final: one refine_particles iteration with soft insertion from the hard reconstruction's own
    half maps (each half set against its own: gold standard), at the poses' local grid. Returns ([v1, v2], info).
    vols (the hard reconstruction's two Volumes) is emptied: the caller's list holds them no longer."""
    from . import abinitio as ab
    from .engine import release_cache
    t0 = time.perf_counter()
    h1, h2 = vols[0].real(), vols[1].real()
    m_, _ = make_mask(h1, h2)
    r0 = float(ab.resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, m_), box_a))
    step = float(s.soft_step_deg or 0.5)
    vols.clear()            # the caller's list: its spectra and accumulators go before refine_particles allocates
    release_cache()         # its own (vols = None freed only this name; ~224 b^3 bytes at pad 2 stayed held)
    log(f"[reconstruct] soft_final: one iteration with soft insertion (share {ab.SOFT_FINAL_MASS:g} of each particle's "
        f"local posterior), step {step:g} deg, aligned to {r0:.2f} A, each half against its own half map")
    _, _, _, _, _, _, vv = ab.refine_particles(
        clf, idx, A.clone(), t.clone(), [(h1, h2)], sym=sym, n_iter=1, res_start=r0, step_start=step, step_min=step,
        box=b, half=torch.as_tensor(half), solvent_mask=m_, pad=pad, particle_scale=bool(s.particle_scale),
        subpixel=True, regulariser=s.regulariser, soft_mass=ab.SOFT_FINAL_MASS, log=log)
    info = dict(iterations=1, step_deg=step, mass=ab.SOFT_FINAL_MASS, aligned_to_a=round(r0, 2),
                hard_resolution_a=round(r0, 2), seconds=round(time.perf_counter() - t0, 1))
    return [vv[0][0], vv[0][1]], info


PW_MASK_FROM = ("Refine3D", "HeteroRefine", "Reconstruct")   # poses jobs whose mask.mrc is in the consensus frame


def _footprint(s) -> dict:
    """The GPU memory Reconstruct plans its working box with (jobs.session_3d): one model at pad 1, local_reg as set,
    and with particle_weights the quarter maps' peak (pweights.PEAK_B3, a phase before the reconstruction)."""
    fp = dict(local_reg=bool(s.local_reg))
    if s.particle_weights:
        from .pweights import PEAK_B3
        fp["min_b3"] = PEAK_B3
    return fp


ALIGN_CLASSES_RES_A = 10.0     # align_classes chooses each class's operator on maps cut to this resolution (Fourier
                                # crop to 5 A/px), each half set from its own class half maps: the choice reads nothing
                                # past 10 A and nothing of the other half, so the half-map FSC stays gold standard


def align_classes_refusal(g: str) -> str | None:
    """align_classes' value: a point group with more than one operator (Cn / Dn, n >= 2; T, O, I, I1 - I4)."""
    g = str(g or "").strip().upper()
    if not g:
        return None
    if not re.fullmatch(r"C([2-9]|[1-9]\d+)|D([1-9]\d*)|T|O|I[1-4]?", g):
        return (f"align_classes {g!r}: a point group with more than one operator (C2, C4, D2, T, O, I ...), or empty "
                f"for none")
    return None


def class_operators(maps: list, ops: torch.Tensor, ref: int, mask: torch.Tensor | None = None) -> list:
    """Per class map: (index of the operator S of ops that turns it best onto maps[ref] - Volume.rotate(S): the map
    whose projection at B is the old one's at B S -, its correlation, every operator's correlation). mask: where they
    are compared (None: everywhere), each map centred on its mean inside the mask. The reference class keeps the
    identity (operator 0)."""
    from .abinitio import Volume
    r = maps[ref]
    m = (torch.ones_like(r) if mask is None else mask.to(r.device)).double()
    w = m.sum().clamp_min(1e-9)

    def centred(x):
        x = x.double()
        return (x - (x * m).sum() / w) * m             # (in double: sums of 10^6 - 10^7 voxels)

    rr = centred(r)
    out = []
    for i, v in enumerate(maps):
        cs = []
        for S in ops:
            V = Volume(v.shape[0], v.device)
            V.set_real(v)
            V.rotate(S.float().to(v.device))
            x = centred(V.real())
            cs.append(float((x * rr).sum() / (x.norm() * rr.norm()).clamp_min(1e-12)))
        k = 0 if i == ref else int(np.argmax(cs))
        out.append((k, cs[k], cs))
    return out


def _align_classes(project, qj, s, poses, half, per_half: bool, log):
    """align_classes: per row, the index of the group's operator that brings its class's map onto the largest
    class's (ALIGN_CLASSES_RES_A; each half set from its own class half maps when the halves are the poses job's) ->
    (operator index per row, the operators, the record). Refused: no classes, one class, symmetry copies."""
    from . import abinitio as ab
    from .jobs import _reference_map, given_mask, half_map_files, load_mask, map_to_box
    from .project import has_classes
    from .voltools import _read
    g = str(s.align_classes).strip().upper()
    if not has_classes(qj) or "cls" not in poses:
        raise ValueError(f"align_classes {g}: the poses ({qj.name}) have no classes")
    if "copy" in poses:
        raise ValueError(f"align_classes {g}: the poses ({qj.name}) are symmetry copies - classify the particles, "
                         f"not their copies, then turn the classes")
    cls = np.asarray(poses["cls"], np.int64)
    present = sorted(int(c) for c in np.unique(cls) if c >= 0)
    if len(present) < 2:
        raise ValueError(f"align_classes {g}: {len(present)} class with particles - nothing to turn")
    ref = max(present, key=lambda c: int((cls == c).sum()))
    _, ap0, p0 = _reference_map(qj, ref + 1)
    n0 = _read(p0)[0].shape[0]
    ap_s = max(ap0, ALIGN_CLASSES_RES_A / 2)
    n_s = max(16, 2 * int(round(n0 * ap0 / ap_s / 2)))

    def load(path):
        v, ap = _read(path)
        return map_to_box(torch.as_tensor(np.asarray(v, np.float32)), ap, n_s, ap_s).float()

    mk = given_mask((qj.params or {}).get("mask"))      # (a Class3D's or HeteroRefine's mask job; a mode word: none)
    mask = torch.as_tensor(load_mask(project, mk, n_s, ap_s, like=p0)).float() if mk else None
    ops = ab.symmetry_ops(g).double()
    halves = [half_map_files(qj, c + 1) for c in present] if per_half else []
    per_half = per_half and all(None not in h for h in halves)
    sets = ([[load(h[k]) for h in halves] for k in (0, 1)] if per_half
            else [[load(_reference_map(qj, c + 1)[2]) for c in present]])
    found = [class_operators(maps, ops, present.index(ref), mask) for maps in sets]
    op = np.zeros(len(cls), np.int64)
    rows = []
    for i, c in enumerate(present):
        ks = [f[i][0] for f in found]
        for h, k in enumerate(ks):
            op[(cls == c) & ((half == h) if per_half else True)] = k
        ccs = [f[i][2] for f in found]
        cc = float(np.mean([x[k] for x, k in zip(ccs, ks)]))
        cc0 = float(np.mean([x[0] for x in ccs]))
        rows.append(dict(cls=c + 1, operator=[k + 1 for k in ks] if per_half else ks[0] + 1, cc=round(cc, 4),
                         cc_identity=round(cc0, 4), particles=int((cls == c).sum())))
        say = " / ".join(str(k + 1) for k in ks)
        log(f"[reconstruct] class {c + 1}: turned onto class {ref + 1} by {g} operator {say}"
            + (" (half sets 1 / 2)" if per_half else "") + f" (correlation {cc:.3f}; as it was {cc0:.3f}), "
            f"{int((cls == c).sum()):,} particles")
        if len(set(ks)) > 1:
            log(f"[reconstruct] WARNING: class {c + 1}: the half sets chose different operators - its map does not "
                f"tell its site apart at {ALIGN_CLASSES_RES_A:g} A; each half keeps its own choice")
    rec = dict(group=g, reference_class=ref + 1, classes=rows, masked=bool(mk), res_a=ALIGN_CLASSES_RES_A,
               per_half=per_half, halves_agree=all(len(set(r["operator"])) == 1 if per_half else True for r in rows))
    return op, ops, rec


@logged
@shared_band_job
def run_reconstruct(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .jobs_refine3d import _fixed_mask, _inherit_weak_frame
    from .engine import release_cache
    from .jobs import (_posed_particles, _reference_map, _sharpen_job_maps, _write_results, given_mask, load_mask,
                       map_job, map_to_box,
                       refinement_report, report_mask, session_3d, solvent_mask_arg, sphere_fsc, write_model_maps)
    from .maputil import resolution_from_fsc
    job = project.job(job)
    s = settings_of(job, ReconstructSettings)
    t_start = time.perf_counter()
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    src, poses, t0, half, n_dup, dist, img = _posed_particles(project, job, pj, qj, tuple(s.classes), log,
                                                              expand=qj.type not in CLASS_JOBS, with_img=True)
    vh = _posed_particles.half_history
    n_all = len(img)
    fit = np.asarray(poses["fit"] if "fit" in poses else poses["maxprob"] if "maxprob" in poses
                     else np.ones(len(img)), np.float32)
    keep = np.ones(len(img), bool)
    if str(s.align_classes or "").strip() and "cls" in poses and (np.asarray(poses["cls"]) < 0).any():
        keep &= np.asarray(poses["cls"]) >= 0
        log(f"[reconstruct] align_classes: {int((~keep).sum()):,} particles without a class left out")
    if s.min_fit:
        keep &= fit >= s.min_fit
        log(f"[reconstruct] {int(keep.sum()):,} of {len(keep):,} particles with a pose score >= {s.min_fit:g}")
        if keep.sum() < 20:
            raise ValueError(f"only {int(keep.sum())} particles with fit >= {s.min_fit:g}")
    if not keep.all():
        poses = {k: np.asarray(v)[keep] for k, v in poses.items()}
        t0, fit, img = t0[keep], fit[keep], img[keep]
        half = None if half is None else np.asarray(half)[keep]
        kept_img = np.unique(img)
        src.subset(kept_img)
        img = np.searchsorted(kept_img, img)
    n = len(img)
    omit_prep = None
    if s.omit_composite:                             # the model, its segments and fit, the work: before any GPU work
        from .tmomit import prepare
        omit_prep = prepare(project, s, qj, str(s.sym or "C1").upper(), n, log=log)
    half_from = "poses"
    if half is None or str(s.halves).lower() == "random":
        if "rlnHelicalTubeID" in src.parts:         # filament segments: whole groups (a filament, touching and
            from .filament import half_sets, split_groups       # collinear pieces) at random, never one cut in two
            key, _ = split_groups(src.parts, img, float(src.box) * float(src.apix))
            half, half_from = half_sets(key, int(s.seed) + 1), "random"
        else:
            g = torch.Generator().manual_seed(int(s.seed) + 1)
            per_img = (torch.randperm(src.N, generator=g) % 2).numpy()          # a particle's copies in one half
            half, half_from = per_img[img], "random"
        log(f"[reconstruct] half sets: a random split (seed {s.seed})"
            + ("" if str(s.halves).lower() == "random" else f"; {qj.name} has none"))
    else:
        log(f"[reconstruct] half sets of {qj.name} ({int((half == 0).sum()):,} / {int((half == 1).sum()):,})")
    half = np.asarray(half, np.int64)
    from .jobs_sources import empty_half_refusal
    why_ = empty_half_refusal(half)              # (after the selection by fit and class: what is reconstructed)
    if why_:
        raise ValueError(why_)
    op_rows, op_set, aligned = None, None, None
    if str(s.align_classes or "").strip():           # (before the particles are loaded: refusals first)
        op_rows, op_set, aligned = _align_classes(project, qj, s, poses, half, half_from == "poses" and not getattr(
            src, "filament_resplit", False), log)       # (halves made again: not those of qj's class half maps)
    max_res = s.max_res_a or 2.0 * src.apix
    if s.box_px:                              # (the loader's box is 2 ceil(box_a / max_res) + 4: half a shell under
        bp = max(8, int(s.box_px) - int(s.box_px) % 2)       # box_px - 4 gives box_px itself - box_px 546 gave 550)
        max_res = max(2.0 * src.apix, 2.0 * src.apix * src.box / (bp - 5))
    ses, clf, info = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log,
                                footprint=_footprint(s))   # (its own peak, as its pad below)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    from . import refinecore as rc
    # (the half maps are made at the poses and half sets of the refinement behind qj: they share its band - for
    # abinitio.leak_dip, the reporting rule, and a refinement continued from these half maps, which carries it)
    band = rc.set_shared_band(rc.poses_band(project, qj), box_a)
    capped = getattr(clf, "box_capped", None)
    from . import gpu
    gpu.reset_peak_memory_stats(dev)              # (the peak from here: the volumes against refine_peak's estimate)
    apix = box_a / b
    diam = clf.p.diameter_a
    idx = torch.as_tensor(img)
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float()
    if op_rows is not None:                         # align_classes: A S^T per row, S its class's operator
        A = torch.bmm(A.double(), op_set[torch.as_tensor(op_rows)].transpose(1, 2)).float()
    t = torch.as_tensor(t0).float()
    from .subtract import frame_note, images_frame
    rf = images_frame(project, pj, qj, apix, b)     # a re-centring Subtract's images: the region's frame
    if rf is not None:
        t = rf.shifts(A, t)
        log(f"[reconstruct] {frame_note(rf, qj)}")
    ctf_rows, dfz = None, None
    if s.pose_defocus and "defocus_u" in poses and "defocus_v" in poses:
        ctf_rows = clf.ctf_p[idx].clone().float()
        du, dv = np.asarray(poses["defocus_u"], np.float32), np.asarray(poses["defocus_v"], np.float32)
        ok = np.isfinite(du) & np.isfinite(dv) & (du > 0) & (dv > 0)
        d_old = ctf_rows[:, :2].mean(1).numpy()
        ctf_rows[torch.as_tensor(ok), 0] = torch.as_tensor(du[ok])
        ctf_rows[torch.as_tensor(ok), 1] = torch.as_tensor(dv[ok])
        if "defocus_angle" in poses:
            an = np.asarray(poses["defocus_angle"], np.float32)
            ctf_rows[torch.as_tensor(ok), 2] = torch.as_tensor(an[ok])
        dfz = (0.5 * (du + dv) - d_old)[ok]
        log(f"[reconstruct] per-particle defocus of {qj.name} for {int(ok.sum()):,} of {n:,} particles (vs the images' "
            f"CTF: median {np.median(dfz):+.0f} A, |difference| median {np.median(np.abs(dfz)):.0f} A)")
    scale_used = None                               # the per-particle scales the map is made with (its table's scale)
    if s.particle_scale and "scale" in poses:      # the refinement's per-particle contrast scale (Refine3D
        ps_ = np.asarray(poses["scale"], np.float32)  # particle_scale): x ctf sc, ctf^2 sc^2 as it inserted them
        if np.isfinite(ps_).all() and len(ps_) == n and np.abs(ps_ - 1).max() > 1e-6:
            ctf_rows = clf.ctf_p[idx].clone().float() if ctf_rows is None else ctf_rows
            ctf_rows[:, 5] *= torch.as_tensor(ps_)
            scale_used = ps_
            q_ = np.percentile(ps_, [5, 50, 95])
            log(f"[reconstruct] per-particle scale of {qj.name}: 5 / 50 / 95 % {q_[0]:.2f} / {q_[1]:.2f} / {q_[2]:.2f}")
    sym = str(s.sym or "C1").upper()
    w_recon = None
    if s.reweight and float(s.reweight_gamma) > 0.0:
        from .rebalance import orientation_weights
        if op_rows is not None:                     # (the turned poses' views)
            rot_, tilt_, _ = ab.matrix_to_euler(A)
            rot_, tilt_ = np.asarray(rot_.cpu(), np.float64), np.asarray(tilt_.cpu(), np.float64)
        else:
            rot_, tilt_ = poses["rot"], poses["tilt"]
        rw = orientation_weights(rot_, tilt_, sym=sym, gamma=float(s.reweight_gamma))
        w_recon = torch.as_tensor(rw).float()
        n_eff = float((rw.sum() ** 2) / (rw ** 2).sum())
        log(f"[reconstruct] continuous orientation reweighting (gamma {float(s.reweight_gamma):g}): "
            f"effective particles {n_eff:,.0f} of {n:,} ({n_eff / max(n, 1) * 100:.1f}%)")
    defocus_cols = ctf_rows is not None             # (the table's defocus columns: as before, never for the weights)
    pw_fit, pw_why = None, ""
    if s.particle_weights and "rlnHelicalTubeID" in src.parts:
        # segments of one filament overlap: image-wise quarters would score a segment against its own neighbours
        pw_why = "not for filament segments"
        log(f"[reconstruct] particle_weights: {pw_why} - off")
    elif s.particle_weights:                        # a relative B per particle from its own half (pweights.py)
        from . import pweights
        rows_pw = clf.ctf_p[idx].clone().float() if ctf_rows is None else ctf_rows.clone()
        res_q = project.summary_of(qj).get("resolution_a") if qj.status == "finished" else None
        # the quarter maps' mask: the job's own mask when one is given, else the poses job's when its maps are in the
        # consensus frame (a LocalRefine's or a re-centring Subtract's may not be), else the particle sphere (a looser
        # mask lets more noise into the references: beta-gal at Refine3D poses, sphere vs the refinement's mask:
        # population sd of B 11 vs 26 A^2 - the weights were shrunk to ~1)
        pw_mask, pw_mask_of = None, "the particle sphere"
        cands = [s.mask] if given_mask(s.mask) else []
        if qj.type in PW_MASK_FROM:
            cands.append(qj.name)
        for ref_ in cands:
            try:
                pw_mask = _fixed_mask(project, ref_, b, apix, qj) if rf is None \
                    else rf.mask(project, ref_)
                pw_mask_of = str(ref_)
                break
            except Exception as e:                  # noqa: BLE001 - the next candidate, said in the log
                log(f"[reconstruct] particle_weights: no mask from {ref_} ({type(e).__name__}: {e})")
        log(f"[reconstruct] particle_weights: quarter maps masked by {pw_mask_of}")
        pw_fit = pweights.fit(clf, idx, A, t, torch.as_tensor(half), sym, ctf_rows=rows_pw,
                              res_a=float(res_q) if res_q else None, mask=pw_mask, diameter_a=diam,
                              weight=w_recon, seed=int(s.seed), log=log)
        if pw_fit is not None:
            ctf_rows = rows_pw
            ctf_rows[:, 4] += torch.as_tensor(pweights.per_image(img, pw_fit["b"]))
            pw_fit["mask"] = pw_mask_of
        else:
            pw_why = "no fit: a quarter of a half set too small, or no room on the GPU"
    pad = int(s.pad) if s.pad else ab.refine_pad(b, 1, dev)     # (the older estimate: Refine3D's own is lower)
    gc = pad == 1
    log(f"[reconstruct] {n:,} images of {pj.name} at the poses of {qj.name}, {sym}, box {b} at {apix:.4f} A/px "
        f"(Nyquist {2 * apix:.2f} A), pad {pad}")
    tb = time.perf_counter()
    sph = ab.sphere_mask(b, diam / 2 / apix, 3.0, dev)
    pdiam = diam                                    # the 2D particle mask's diameter (Ewald expectation)

    mask_moves = []

    def make_mask(h1, h2, record=None):
        nonlocal sph, diam
        # the 3D sphere holds the map's density (ab.envelope_diameter), not only the 2D particle mask's diameter
        env_ = ab.envelope_diameter((h1 + h2) * 0.5, apix, pdiam)
        if env_ > diam + 2 * apix:
            diam = env_
            sph = ab.sphere_mask(b, diam / 2 / apix, 3.0, dev)
            log(f"[reconstruct] the density reaches {diam:.0f} A across: the 3D sphere is {diam:.0f} A, the particle "
                f"mask {pdiam:.0f} A")
        """The solvent mask of these half maps: s.mask as Refine3D's ("auto": from the map, noise from its halves;
        checked by report_mask, its record into `record` - the final map's goes into the summary); and the soft-sphere
        FSC's resolution."""
        rec_ = {} if record is None else record
        res_sph_ = resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
        avg_ = (h1 + h2) * 0.5 * sph
        mask_moves.clear()
        sm = solvent_mask_arg(project, s.mask, b, apix, [avg_], res_sph_, diam, log=log, like=qj, moves=mask_moves,
                              rf=rf)                 # (a MaskCreate job / .mrc: about the region's centre too)
        if isinstance(sm, str):                      # "auto": from this map, noise from its half maps (Refine3D's)
            try:
                return report_mask(avg_, apix, res_sph_, h1, h2, diam, record=rec_,
                                   log=log if record is not None else (lambda *a: None)).float(), res_sph_
            except Exception as e:                   # noqa: BLE001 - too noisy for a mask: the sphere
                log(f"[reconstruct] no solvent mask ({e}): the particle sphere")
                rec_.clear()
                rec_.update(kind="sphere", reason=f"no automatic mask ({e})")
                return sph, res_sph_
        return (sph if sm is None else torch.as_tensor(sm).to(dev).float()), res_sph_

    from . import ewald as ew
    e_mode, e_sign = ew.resolve(project, s.ewald, [pj, qj], log=log)
    clf_optics_wavelength = float(clf.optics.wavelength)
    e_report = None
    mem_fb = []                 # out of GPU memory at pad 2: the reconstruction made again at pad 1 (refine_particles')
    while True:
        oom_ = None
        try:
            if e_mode == "both":                     # flat, +1 and -1 in one mask; the best one is made again below
                e_curves, e_mask = ew.try_signs(clf, idx, A, t, torch.as_tensor(half), sym, b, pad, gc,
                                                lambda h1_, h2_: make_mask(h1_, h2_)[0], ctf_p=ctf_rows,
                                                weight=w_recon, regulariser=s.regulariser, log=log)
                e_report = ew.compare(e_curves, box_a, **ew.noise_of(e_mask, sym))
                e_mask = None
                e_report["expectation"] = ew.expectation(e_report["arms"]["flat"]["resolution_a"],
                                                         clf.optics.wavelength, pdiam)
                e_sign = float(e_report["sign"])
                log(f"[reconstruct] {e_report['text']}; {e_report['expectation']['text']}")
                ew.figure(job.out("ewald_fsc.png"), e_curves, box_a, apix,
                          f"{job.name} · {n:,} particles · {sym} · poses of {qj.name}", e_report)
            vols = backproject(clf, idx, A, t, torch.as_tensor(half), sym, b, pad=pad, grid_correct=gc, ctf_p=ctf_rows,
                               weight=w_recon, ewald=e_sign)
            if e_sign:
                log(f"[3d] Ewald sphere correction: side bands at {'+' if e_sign > 0 else '-'}lambda k^2 / 2")
            solve_halves(vols, regulariser=s.regulariser, log=log)
            break
        except Exception as e_:                     # noqa: BLE001 - only out of memory at pad 2 is caught
            if not ab._is_oom(e_) or pad < 2:
                raise
            oom_ = ab._oom_record(e_, 0, 1, dev)
        vols = e_mask = None                        # (out of the except: the failed attempt's memory released, its
        ab.drop_shells()                            # shells grid at pad 2 too)
        gpu.release_after_oom()
        mem_fb.append(dict(oom_, iteration="reconstruction", pad_before=pad, step="pad 1"))
        log(f"[reconstruct] out of GPU memory at pad {pad} ({oom_['allowed']}): "
            f"{ab._oom_step_text('pad 1')}; reconstructed again")
        pad, gc = 1, True
    soft_info = None
    if int(getattr(s, "soft_final", 0) or 0) > 0:
        why = ("the Ewald correction" if (e_sign or e_mode == "both") else "per-particle defocus" if dfz is not None
               else "particle weights" if pw_fit is not None
               else "orientation reweighting" if w_recon is not None else "wiener" if s.wiener else "")
        if why:                                      # (said in the summary too)
            log(f"[reconstruct] soft_final: not with {why}: off")
            soft_info = dict(applied=False, why=f"not with {why}")
        else:
            vols, soft_info = _soft_pass(clf, idx, A, t, half, sym, b, pad, vols, make_mask, box_a, s, log)
            ls_ = getattr(ab.refine_particles, "last_scale", None) if s.particle_scale else None
            if ls_ is not None and len(ls_) == n:    # (the soft pass fits its own scales: those made the map)
                scale_used = np.asarray(ls_, np.float32)
    n_images = int(clf.N)
    from .jobs_class2d import blanked_count, note_blanked
    n_blank = blanked_count(clf)                     # (read before the spectra go: the summary's warning)
    omit = None
    if not s.omit_composite:                         # the particle spectra are not needed any more (GPU memory for
        ses.clf = clf = None                         # the maps, masks and FSC); the omit arms back-project them after
        release_cache()                              # this map's outputs are written
    if not s.wiener:                                 # (Wiener: solved again from the accumulators below)
        for v in vols:
            v.free_acc()
    log(f"[reconstruct] back-projected in {time.perf_counter() - tb:.1f} s")
    h1, h2 = vols[0].real(), vols[1].real()
    bad_ = [k + 1 for k, h in enumerate((h1, h2)) if not bool(torch.isfinite(h).all())]
    if bad_:                                         # a NaN / inf image or CTF row poisons the whole half: fail
        raise RuntimeError(                          # here, not "finished" at a resolution read from NaN curves
            f"half map {' and '.join(map(str, bad_))} has NaN / inf values: a particle image or its CTF / pose "
            f"is not finite")                        # (EMPIAR-10180 before the loader's float16 guard: 543.68 A)
    mask_rec = {}
    mask, res_sph = make_mask(h1, h2, mask_rec)
    fsc_c = ab.corrected_masked_fsc(h1, h2, mask)
    if s.wiener > 0:                                 # again, regularised by that FSC
        solve_halves(vols, fsc_c, s.wiener)
        h1, h2 = vols[0].real(), vols[1].real()
        fsc_c = ab.corrected_masked_fsc(h1, h2, mask)
    res = resolution_from_fsc(fsc_c, box_a)
    reg_summ = {}
    lr_maps = None
    if s.local_reg:
        lr_maps, lr_summ = lr_halves(h1, h2, mask, fsc_c, box_a, diam, gc, vols[0], s, log=log)
        reg_summ.update(lr_summ)
    fsc_unm = ab.fsc(vols[0], vols[1])
    for v in vols:
        v.free_acc()
    fsc_msk = ab.fsc_maps(h1 * mask, h2 * mask)
    # the halves' mean, FSC-weighted, without its own padded spectrum (abinitio.merged_real: the same numbers)
    map_ = (ab.merged_real(vols[0], vols[1], None if s.wiener else
                           torch.sqrt((2 * fsc_c / (1 + fsc_c)).clamp(0, 1).nan_to_num(0))) * sph).nan_to_num(0)
    write_model_maps(job, map_, mask, h1, h2, apix)
    if lr_maps is not None:
        from .maputil import write_mrc
        write_mrc(job.out("half1_lr.mrc"), lr_maps[0], apix)
        write_mrc(job.out("half2_lr.mrc"), lr_maps[1], apix)
        ab._save_mrc(job.out("local_reg_res.mrc"), lr_maps[2].float(), apix)
        lr_maps = None
    curves = dict(corrected=fsc_c, unmasked=fsc_unm, masked=fsc_msk, sphere_masked=sphere_fsc(h1, h2, diam, apix))
    from .jobs import sphere_resolution
    res_sph = sphere_resolution(curves["sphere_masked"], box_a)     # (not make_mask's uncorrected control)
    log(f"[reconstruct] resolution (FSC 0.143, solvent mask, corrected) {res:.2f} A; soft sphere {res_sph:.2f} A, "
        f"unmasked {resolution_from_fsc(fsc_unm, box_a):.2f} A")
    cmp = None
    if job.params.get("compare") not in (None, "", 0):
        cmp = compare_map(project, project.job(job.params["compare"]), 0.5 * (h1 + h2), mask, apix, b, box_a,
                          job, fsc_c, cls=int(s.compare_class or 0), log=log, rf=rf)
        curves["reference"] = torch.as_tensor(cmp.pop("_curve"))
    used = np.ones(n, bool)
    rot, tilt, psi = ab.matrix_to_euler(A)
    cols = dict(rot=rot.numpy().astype(np.float32), tilt=tilt.numpy().astype(np.float32),
                psi=psi.numpy().astype(np.float32), shift_x_a=t[:, 0].numpy().astype(np.float32),
                shift_y_a=t[:, 1].numpy().astype(np.float32), fit=fit.astype(np.float32), half=half.astype(np.uint8),
                used=used)
    if "cls" in poses and s.classes:
        cols["cls"] = np.asarray(poses["cls"]).astype(np.int16)
    if "copy" in poses and "celCopy" not in src.parts:
        cols["copy"] = np.asarray(poses["copy"]).astype(np.int16)
    if defocus_cols:
        cols.update(defocus_u=ctf_rows[:, 0].numpy(), defocus_v=ctf_rows[:, 1].numpy(),
                    defocus_angle=ctf_rows[:, 2].numpy())
    if pw_fit is not None:
        cols["weight_b"] = np.asarray(pw_fit["b"], np.float32)
    if scale_used is not None:                      # (a Reconstruct at this job's poses applies them again; they were
        cols["scale"] = scale_used                  # left out and that map was made at scale 1)
    _write_results(project, job, src, img, cols)
    tag = f"{job.name} · {n:,} particles · {sym} · poses of {qj.name}"
    report = refinement_report(job, tag, sym, box_a, apix, None, A, t, fit, used, [], fit_carried=True, fsc=curves, resolution_a=res,
                               maps=[map_.cpu().numpy() * mask.cpu().numpy()], masks=[mask.cpu().numpy()],
                               nomask=[map_], halves=[(h1, h2)], corrected=fsc_c, diameter_a=diam, device=dev, log=log)
    if cmp is not None:
        from . import plots3d
        cv = [(f"vs {cmp['map_of']}", curves["reference"].cpu().numpy()), ("half maps (corrected)", fsc_c.cpu().numpy())]
        plots3d.fsc_figure(job.out("compare_fsc.png"), cv, box_a, apix, tag, heading="FSC against the comparison map")
        report["figures"] = sorted(set(report.get("figures", [])) | {"compare_fsc.png"})
    vols = None
    omit_in = (h1.cpu(), h2.cpu(), mask.cpu(), fsc_unm.cpu()) if s.omit_composite else None
    h1 = h2 = map_ = None
    release_cache()
    sharp = _sharpen_job_maps(project, job, s, log=log)
    sf = project.summary_of(map_job(project, qj)) if qj.status == "finished" else {}
    summ = dict(particles=int(n), particles_with_poses=int(n_all), images=n_images, duplicates_removed=n_dup,
                **({"align_classes": aligned} if aligned else {}),
                duplicate_distance_a=round(dist, 1), sym=sym, poses=qj.name, poses_type=qj.type, particles_job=pj.name,
                classes=list(s.classes), halves=half_from, min_fit=s.min_fit,
                resolution_a=round(float(res), 2), resolution_solvent_mask_a=round(float(res), 2),
                resolution_sphere_a=round(float(res_sph), 2),
                resolution_unmasked_a=round(float(resolution_from_fsc(fsc_unm, box_a)), 2),
                poses_resolution_a=sf.get("resolution_solvent_mask_a") or sf.get("resolution_a"),
                reweight=bool(s.reweight), reweight_gamma=float(s.reweight_gamma) if s.reweight else 0.0,
                apix=round(apix, 4), box=b, pad=pad, wiener=s.wiener,
                pose_defocus=None if dfz is None else dict(particles=int(len(dfz)),
                                                           median_a=round(float(np.median(dfz)), 1),
                                                           abs_median_a=round(float(np.median(np.abs(dfz))), 1)),
                seconds=round(time.perf_counter() - t_start, 1), **report,
                fsc_solvent=[round(float(x), 4) for x in fsc_c.cpu()], map=project.rel(job.find("map.mrc")),
                **({"compare": cmp} if cmp is not None else {}), **({"sharpened": sharp} if sharp else {}), **reg_summ)
    if band:
        summ[rc.BAND_KEY] = band
    rc.start_band_note(summ, res, band, log=log)
    from .jobs import memory_fallback_summary
    from .refinecore import box_capped_summary
    memory_fallback_summary(summ, mem_fb)
    from .frames import frame_of, stamp
    fr_ = rf.record(project) if rf is not None else frame_of(project, qj)
    if fr_:                 # a region's frame (its own, or the poses job's maps'): recorded, and every map written with
        summ["frame"] = fr_  # the header origin that puts it on the consensus map (as Refine3D's)
        log(f"[reconstruct] maps in the region's frame (centre {fr_['centre_a']} A from the consensus box centre): "
            f"header origin set on {stamp(job, fr_)} files, so they open on the consensus map")
    box_capped_summary(summ, capped, box_a)
    summ["gpu_peak_gb"] = round(gpu.max_memory_allocated(dev) / 1e9, 2)
    summ["gpu_peak_estimate_gb"] = round(max(ab.refine_peak(b, 1, pad, local_reg=bool(s.local_reg)),
                                             ab.REFINE_FIXED + _footprint(s).get("min_b3", 0.0) * b ** 3) / 1e9, 2)
    if soft_info:
        summ["soft_final"] = soft_info
        if soft_info.get("applied") is False:
            from .notes import NOTE
            summ["warnings"] = list(summ.get("warnings") or []) + [
                f"{NOTE}soft_final was not applied ({soft_info['why']}): the map is the hard reconstruction"]
    if s.particle_weights:
        from .pweights import summary as pw_summary
        summ["particle_weights"] = (dict(pw_summary(pw_fit), mask=pw_fit.get("mask")) if pw_fit is not None
                                    else dict(applied=False, why=pw_why))
    if omit_in is not None:                          # this map's outputs are written: an omit failure keeps them
        from .tmomit import run_omit
        try:
            omit = run_omit(project, job, s, qj, clf, idx, A, t, half, sym, b, pad, gc, ctf_rows, poses,
                            omit_in[:2], omit_in[2], omit_in[3], log=log, prep=omit_prep, weight=w_recon,
                            ewald=e_sign)
        except Exception as e_:                      # noqa: BLE001 - the main map stands; the summary says so
            import traceback
            log(f"[omit] failed: {e_}\n{traceback.format_exc()}")
            omit = dict(failed=str(e_)[:500])
            summ["warnings"] = list(summ.get("warnings") or []) + [
                f"The omit composite failed ({str(e_)[:200]}); the map at the template-match poses is complete."]
        ses.clf = clf = None
        omit_in = None
        release_cache()
        summ["seconds"] = round(time.perf_counter() - t_start, 1)
    from .jobspec import retired_note
    if retired_note(job):                       # (a removed setting value: what ran instead)
        summ["retired_note"] = retired_note(job)
        log(f"[reconstruct] {summ['retired_note']}")
    if omit is not None:
        summ["omit"] = omit
        if not omit.get("failed"):
            summ["figures"] = sorted(set(summ.get("figures") or []) | {"omit_composite.png"})
    summ["ewald"] = dict(e_report or {}, mode=e_mode, setting=str(s.ewald), applied=ew.label(e_sign))
    if e_report is not None:
        summ["figures"] = sorted(set(summ.get("figures") or []) | {"ewald_fsc.png"})
        if ew.warning(e_report):
            summ["warnings"] = list(summ.get("warnings") or []) + [ew.warning(e_report)]
    elif e_sign or e_mode != "off":
        e_x = ew.expectation(float(res), clf_optics_wavelength, pdiam)
        summ["ewald"]["expectation"] = e_x
    if s.reweight and float(s.reweight_gamma) > 0.0:
        from .rebalance import EXPERIMENTAL_WARNINGS
        summ["warnings"] = [EXPERIMENTAL_WARNINGS["reweight"]] + list(summ.get("warnings") or [])
    if qj.type == "TemplateMatch":                  # poses found against a template: its band is not evidence
        band = float(qj.params.get("res_a") or 3.5)
        summ["template_band_a"] = band
        w_tm = template_bias_warning(float(res), band)
        if w_tm:
            summ["warnings"] = list(summ.get("warnings") or []) + [w_tm]
    from .jobs import solvent_mask_summary
    solvent_mask_summary(summ, mask_rec)
    note_blanked(n_blank, summ)
    from . import validation as vl
    # an existing split replaced by the user's "random" (when the poses had none, the history already says so)
    vl.attach(project, job, summ, log=log, resolution_a=float(res), box_a=box_a, qj=qj, pj=pj, src=src, img=img, half=half,
              history=vh, fixed=True,
              split="random_requested" if half_from == "random" and vh["rule"] in ("kept", "filament_redone") else None,
              start=vl.start_info(project, kind="no reference"))
    if mask_moves:                               # (a given mask moved as the poses' weak-frame refinement moved it)
        summ["mask_transforms"] = mask_moves
    from .jobs_refine3d import _weak_source
    from .symalign import applied_sym
    wj = _weak_source(project, qj)[0]     # (the poses' refinement's weak symmetry check, carried as a warning: qj
    if wj is not None and applied_sym(project, wj) == sym:   # itself, or the refinement behind a Polish / Reconstruct)
        _inherit_weak_frame(project, wj, summ)
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


def lr_halves(h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor, fsc_c: torch.Tensor, box_a: float,
              diameter_a: float, grid_corrected: bool, vol, s, log=print):
    """Local regularisation of the two solved half maps (localreg.local_regularise, Refine3D local_reg's path: each
    half from its own statistics, the noise from its solvent outside `mask`). Returns ((half 1, half 2, local
    resolution map in A (mean of the halves, float16, cpu)), summary {"local_reg": ...})."""
    from . import localreg as lreg
    from .maputil import resolution_from_fsc
    b = h1.shape[0]
    apix = box_a / b
    res = max(resolution_from_fsc(fsc_c, box_a, rule="first_below"), 2.2 * apix)
    t0 = time.perf_counter()
    var = None
    if grid_corrected:
        k = vol._kernel()
        var = 1.0 / (k[:, None, None] * k[None, :, None] * k[None, None, :]) ** 2
    infos, outs = [{}, {}], []
    for h, hm in enumerate((h1, h2)):
        outs.append(lreg.local_regularise(hm, apix, res, mask=mask, fsc=fsc_c, diameter_a=diameter_a, var_map=var,
                                          window=s.local_reg_window, power=s.local_reg_power,
                                          kappa=s.local_reg_kappa, noise=s.local_reg_noise, info=infos[h]) * mask)
    st = lreg.stats(infos, mask, res)
    rmap = (0.5 * (infos[0]["res_map_a"] + infos[1]["res_map_a"])).half().cpu()
    log(f"[reconstruct] local regularisation (each half from its own statistics): local resolution in the mask "
        f"{st['p05_a']:.1f} / {st['median_a']:.1f} / {st['p95_a']:.1f} A (5 / 50 / 95 %), halves agree r = "
        f"{st['halves_r']:.2f} ({time.perf_counter() - t0:.1f} s); half1_lr.mrc / half2_lr.mrc")
    keep = ("p05_a", "median_a", "p95_a", "at_global_pct", "coarse_pct", "halves_r", "res_a")
    return (outs[0], outs[1], rmap), dict(local_reg=dict({k: st[k] for k in keep}, window=s.local_reg_window,
                                                         power=s.local_reg_power, kappa=s.local_reg_kappa,
                                                         noise=s.local_reg_noise))


def compare_map(project: Project, cj: Job, rec: torch.Tensor, mask: torch.Tensor, apix: float, b: int, box_a: float,
                job: Job, fsc_half: torch.Tensor, cls: int = 0, log=print, rf=None) -> dict:
    """FSC of the reconstruction (half-map average, unfiltered) against another job's map (its map before masking,
    resampled exactly to this grid), both in this job's mask: the resolution where it falls below 0.5 / 0.143, and the
    correlation in the mask. The frames must agree (the poses' frame: a map made from them, or aligned to it)."""
    from . import abinitio as ab
    from .jobs import _reference_map, map_to_box
    from .maputil import fsc_crossing
    ref, rapix, path = _reference_map(cj, cls)
    from .frames import frame_of
    # rf (a re-centring Subtract's images, subtract.images_frame): a comparison map in the consensus frame is moved to
    # the region's centre as the reconstruction is; one already in a region's frame is taken as it is
    r = (map_to_box(ref, rapix, b, apix) if rf is None or frame_of(project, cj) is not None
         else rf.map(ref, rapix)).to(rec.device).float()
    f = ab.fsc_maps(rec * mask, r * mask)
    a_, c_ = rec[mask > 0.5], r[mask > 0.5]
    a_, c_ = a_ - a_.mean(), c_ - c_.mean()
    cc = float((a_ * c_).sum() / (torch.sqrt((a_ * a_).sum()) * torch.sqrt((c_ * c_).sum())).clamp_min(1e-20))
    fc = f.cpu().numpy()

    def at(th):
        k = fsc_crossing(fc, th)
        return round(float(box_a / k), 2) if k > 0 else None
    out = dict(map_of=cj.name, path=project.rel(path), fsc05_a=at(0.5), fsc0143_a=at(0.143), corr_in_mask=round(cc, 4),
               fsc_mean_to_half_res=round(float(np.nanmean(fc[2:max(3, int(fsc_crossing(fsc_half.cpu().numpy(),
                                                                                         0.143)))])), 4),
               _curve=fc)
    log(f"[reconstruct] against {cj.name}'s map: FSC 0.5 at {out['fsc05_a']} A, 0.143 at {out['fsc0143_a']} A, "
        f"correlation in the mask {cc:.3f}")
    return out


def key(s: dict) -> str:
    r = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    if not r:
        return ""
    c = (s.get("compare") or {}).get("fsc05_a")
    return f"{r:.2f} Å {s.get('sym', '')}" + (f" · vs map {c:.1f} Å" if c else "")


def spec():
    """The Reconstruct entry of jobs.registry()."""
    from .jobs import _IMPORTED, _PARTICLES, _POSES_CLS, _TM
    from .jobspec import Input, JobSpec
    return JobSpec("Reconstruct", "a 3D map from particles at given poses, no refinement: gold-standard halves, the "
                   "FSC set, an optional comparison map", ReconstructSettings,
                   (Input("particles", _PARTICLES, kind="particles",
                          doc="the particle images (an alignment job: its particles and poses; one class of it)"),
                    Input("poses", _POSES_CLS + _IMPORTED + _TM + ("Polish",), optional=True, kind="poses",
                          doc="the 3D poses, matched by particle uid (default: the particles job's, or the "
                              "TemplateMatch job an Extract job's picks came from; a Polish with warp: the poses "
                              "in its own table - joint_rounds' refined ones - at its own centres)"),
                    Input("compare", (), optional=True, kind="map",
                          doc="a map to compute the FSC against (the same frame as the poses)")),
                   reconstruct_job, run_reconstruct, key=key,
                   figures=("map_views.png", "fsc.png", "omit_composite.png", "compare_fsc.png", "ewald_fsc.png",
                            "postprocess.png", "views.png", "particles.png"))
