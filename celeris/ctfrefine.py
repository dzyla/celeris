# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle defocus refinement (as RELION's CtfRefine; Zivanov et al. 2018) on a Refine3D job.

Every particle is compared with the projection of its own half map (gold standard: the half it was aligned against,
as in polishing) at its refined pose; only its defocus changes. The CTF phase is chi = pi lambda df s^2 - ... , so a
defocus offset D adds pi lambda D s^2: the score of every candidate offset comes from one precomputed phase. Score:
noise-weighted normalised correlation of the particle with the CTF(D)-modulated projection over a band (default
20 A to the refinement's resolution), offsets -range..range on a coarse grid, then a fine grid around the best, then
a parabola through the best three. The astigmatism (U - V, angle) stays the micrograph's.

A CtfRefine job is a particle job (like an extraction or a polishing) whose particles table carries per-particle
defocus_u / defocus_v / defocus_angle; it points at the stacks of the particles it refined (no copy) - unless its
fitted beam tilt / magnification are applied as corrected stacks (optics_images "stacks"); on the fly (the default)
the jobs reading its particles correct the images as they load them. Every job that
reads particles (Refine3D, HeteroRefine, Polish, Class2D, exports) takes the per-particle values from it
(Project.particles). Per micrograph, a plane is fitted to the offsets (ice tilt / thickness gradient); plane=True
uses the plane instead of the per-particle values (less noise for small particles).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import torch

from . import gpu, scratch
from .project import PARTICLE_JOBS, Job, Project, logged, put_json


@dataclass
class CtfRefineSettings:
    range_a: float = 1500.0         # defocus offsets searched: -range..+range (A)
    step_a: float = 25.0            # coarse grid step (A); then a fine grid of step/10 around the best, then a parabola
    res_lo_a: float = 20.0          # band used: from this resolution ...
    res_hi_a: float = 0.0           # ... to this one (0: the refinement's resolution_a - its headline,
                                    # the corrected FSC 0.143 in its mask)
    plane: bool = False             # use the per-micrograph plane fit of the offsets instead of the per-particle values
    shrink: bool = True             # per-particle offsets pulled toward their micrograph's plane by how well each is
                                    # measured (the sharpness of its score peak; empirical Bayes): raw per-particle
                                    # offsets scattered 174 A about the planes on INX-6 and cost 0.04 A (3.61 -> 3.65)
    fit_tilt: bool = True           # fit the beam tilt (axial coma) per exposure group and correct it in the particle
                                    # images. Beta-gal (RELION tutorial; beam
                                    # tilt 0.08-0.10 mrad, anisotropic magnification 0.36 %, axis as RELION's), tilt and
                                    # trefoil together: mean masked FSC 4-2.95 A
                                    # +0.004..0.006 in 4 of 4 Refine3D pairs (run to run 0.0002), e.g. 0.3974 -> 0.4037
                                    # (FSC 0.5 at 3.58 -> 3.55 A)
    fit_trefoil: bool = True        # fit trefoil (3-fold astigmatism) per exposure group and correct it (with
                                    # odd_zernike 5 also the 5th-order terms of m = 3, 5)
    fit_mag: bool = True            # fit the anisotropic magnification and correct it in the images (resampled; the
                                    # defocus goes to the corrected frame)
    optics_apply: str = "heldout"   # when the fitted optics (beam tilt, trefoil, magnification; even aberrations
                                    # with fit_even) are applied: heldout = when they are real - fitted on one half
                                    # set's particles, they raise the fit of the other half set's (each scored against its
                                    # own half map, which the fit never saw; that map holds the scored particle
                                    # uncorrected, a bias against applying optics) by more than optics_min_z standard
                                    # errors, and the other way round
                                    # (optics.heldout_gain; error over micrographs); threshold = when the fit on all
                                    # particles rises by optics_min_gain_pct (an in-sample rule; jobs made before this
                                    # setting use it). Below either, the fit is reported only. Measured
                                    # (CtfRefine, then Reconstruct at the same poses, map-model FSC vs an
                                    # independent model in its band; in-sample gain / held-out z): TMV 0.069 % / z 5.9
                                    # (threshold: not applied) 6SAE 3-2.3 A 0.609 -> 0.612, 2.3-2.0 A 0.289 -> 0.306,
                                    # EMD-55006 0.625 -> 0.632, helical Refine3D 0.316 -> 0.328; a second round on
                                    # beta-gal 24 movies 0.051 % / z 6.5 0.5904 -> 0.5911, CB1 0.045 % / z 8.9 0.407 ->
                                    # 0.411, HCN1 0.099 % / z 9.8 0.587 -> 0.589 (all three under 0.1 %); first rounds
                                    # beta-gal 0.36 % / z 14 0.572 -> 0.576 (Refine3D 2.97 -> 2.90 A), HCN1 0.50 % / z 20
                                    # 0.591 -> 0.600, CB1 0.11 % / z 14 0.370 -> 0.380; TMV's second round 0.026 % /
                                    # z 2.97 (not applied) was neutral applied (6SAE 0.648 -> 0.647, 2.3-2.0 A 0.346
                                    # -> 0.351). Simulated particles without aberrations: z -5.2 .. +0.2 in 27 fits,
                                    # though the in-sample fit rose 0.002-0.03 %. Under either rule, optics fitted in
                                    # a band that ends far coarser than where they act are reported only
                                    # (coarse_band: coarser than 9 A for beam tilt and trefoil)
    optics_min_z: float = 3.0       # heldout: the least held-out gain, in standard errors (one-sided p ~0.001)
    optics_heldout_test: str = "t"  # heldout: how that z is read. t = Student's t on (micrographs - 1) degrees of
                                    # freedom (CR2 cluster error): applied when its one-sided p is at most the normal p
                                    # of optics_min_z (0.00135 at 3), at any number of micrographs; normal = the z
                                    # against the normal (jobs made before settings version 3): with 10 micrographs
                                    # sharing their difference z 3 is p 0.0075 there, 5.5 x the nominal rate
                                    # (optics.clustered_t)
    optics_min_gain_pct: float = 0.1    # threshold: the images are corrected only when the optics raise the particles'
                                    # fit by this much (%; beta-gal 0.4 %); not used by heldout
    fit_spherical: bool = False     # fit the spherical aberration error (the u^4 term). The even aberrations change the CTF, not the image: applied in the
                                    # CTF of every job downstream with optics_images on_the_fly, reported only with
                                    # stacks. Off by default
    fit_astig4: bool = False        # fit 4th-order astigmatism (Zernike Z(4, +-2); the
                                    # anisotropic magnification is fit_mag): as fit_spherical
    fit_tetrafoil: bool = False     # fit tetrafoil (4-fold astigmatism): as fit_spherical
    odd_zernike: int = 3            # highest radial order of the odd aberrations: 3 = beam
                                    # tilt (coma) and trefoil; 5 adds the 5th-order terms (u^5 cos / sin of 1, 3, 5
                                    # theta: in tilt for m = 1, in trefoil for m = 3, 5), exported as a 12-value
                                    # rlnOddZernike
    even_zernike: int = 4           # highest radial order of the even aberrations: 4 =
                                    # spherical, 4th-order astigmatism, tetrafoil; 6 adds the u^6 terms (m = 0 in
                                    # spherical, 2 in astig4, 4 and 6 in tetrafoil); higher orders are reported only (refused with
                                    # even families applied on the fly)
    reset_tilt: bool = False        # drop the beam tilt that earlier CtfRefine jobs (or an import's RELION optics) applied
                                    # to these particles before fitting, here and for every job downstream: with fit_tilt the fit
                                    # starts from none, without it none
                                    # is applied. Images in a corrected job's own stacks (optics_images stacks, a Polish
                                    # of corrected particles) get the inverse correction first
                                    # (polish.pending_optics); one data set's tilt from another's fit, a wrong start
    reset_trefoil: bool = False     # as reset_tilt for trefoil
    reset_spherical: bool = False   # as reset_tilt for the spherical aberration error: the nominal Cs (cs_mm) again
    reset_astig4: bool = False      # as reset_tilt for 4th-order astigmatism
    reset_tetrafoil: bool = False   # as reset_tilt for tetrafoil
    reset_mag: bool = False         # as reset_tilt for the magnification: the
                                    # images not resampled for earlier fits
    optics_images: str = "on_the_fly"   # how the fitted optics reach the jobs downstream: on_the_fly = no copy, this
                                    # job's table points at its input's stacks and every job reading the particles
                                    # corrects the images as it loads them (engine loader; export.job_source,
                                    # polish.pending_optics) and puts the even aberrations into the CTF; stacks = the
                                    # images corrected into this job's own stacks (a copy of every particle)
    exposure_groups: int = 0        # beam-tilt groups: 0 = from the movies' beam / image shifts (EPU .xml, SerialEM .mdoc;
                                    # one group without them), N = N groups by k-means of those shifts
    groups_from: str = "auto"       # where the exposure groups come from (beamtilt.particle_groups): auto = the
                                    # particles' own optics groups (an imported RELION / cryoSPARC set with several:
                                    # rlnOpticsGroup, rlnBeamTiltClass, or ImportParticles' beam_tilt_groups), else
                                    # the groups of their movies' Import job (beam_tilt_groups: EPU names, beam shifts,
                                    # a RELION star), else the beam shifts as exposure_groups says (also when
                                    # exposure_groups > 0); before the beam shifts, EPU file names when the Import
                                    # job has no groups (made before them); particles / import / epu_name / beam_shift:
                                    # only that; one: one group.
                                    # A job made before this setting existed takes the beam shifts
    given_tilt: str = "start"       # beam tilt given with the groups (a RELION star's rlnBeamTiltX / Y, rlnOddZernike):
                                    # start = the per-group fit starts from it; apply = applied as given (the odd
                                    # terms not fitted; corrected when they raise the fit by optics_min_gain_pct);
                                    # ignore = not used
    optics_particles: int = 20000   # particles used for the optics fits (random)
    batch: int = 256                # particles per GPU batch (fewer if memory is short)
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting
    cls: int = 0                    # the refinement has classes (HeteroRefine, Class3D, InitialModel with several
                                    # models): the class (1-based) whose particles and half maps are used
    ewald_check: bool = True        # after the fits: reconstruct the particles at their poses with the refined defocus
                                    # three times - flat, Ewald sphere side bands +1 and -1 (ewald.py) - and measure each
                                    # in one mask (corrected FSC in the top band): which sign of the curvature fits
                                    # these maps (it follows the map's hand), and whether it gains anything. Summary
                                    # "ewald" (use_sign: the sign when it gains over flat, the other sign is worse than
                                    # flat and the two signs are >= 3 FSC errors apart - ewald.compare's hand_z -, else
                                    # 0), ewald_fsc.png; Refine3D / Reconstruct with ewald "auto" use use_sign. Images as
                                    # this job's search saw them (its own optics fit not applied). Cost: beta-gal 5,143
                                    # particles 4 s of a 24 s job, TMV 11,557 segments 5 s of 41 s
    ewald: str = "off"              # the fits' model of the image: off = the flat (projection) CTF; +1 / -1 = on the
                                    # curved Ewald sphere, each frequency's two side bands from the half maps
                                    # +-lambda k^2 / 2 off the central plane (ewald.py; the sign as Reconstruct /
                                    # Refine3D's ewald), so the defocus, astigmatism and optics fits score against the
                                    # Ewald-correct CTF; auto = the sign the refinement behind the poses used, else a
                                    # CtfRefine's Ewald check behind these particles, else this job's own ewald_check
                                    # made before the fits (at the starting defocus; no measured sign: flat)
                                    # Measured (map-model FSC mean in the band, same poses): beta-gal
                                    # 4.6k (6CVM 3.5-2.8 A) reconstructed at -1 from a flat fit 0.5819, from a -1 fit
                                    # 0.5828; at +1 0.5565 / 0.5562 (flat everywhere 0.5756): the reconstruction's sign
                                    # is the gain, fitting on the sphere +0.001; hence off by default (the automatic
                                    # Ewald check gave z 1.0 on this set).
    astigmatism: str = "off"        # refine the astigmatism after the per-particle defocus (ctflocal.py): off;
                                    # micrograph = one change of the astigmatism vector per micrograph (with a mean
                                    # defocus change, which trades with it), applied when it passes the held-out test
                                    # (fitted on one half set's particles of each micrograph, scored on the other's,
                                    # both ways: z over micrographs >= optics_min_z); particle = then each particle's
                                    # about its micrograph's, shrunk by the particles' measured spread beyond their
                                    # noise, applied when it passes a held-out test of its own (pixel halves). Written
                                    # into the defocus columns (U, V, angle)
    phase_shift: str = "off"        # refine the phase shift (phase plate): off / micrograph /
                                    # particle as astigmatism, into the column phase_shift (deg; rlnPhaseShift)
                                    # Without a phase plate keep it off: beta-gal (no plate) passed at z 9.4 with
                                    # -2.0 deg (absorbs an amplitude-contrast / defocus mismatch; map +0.0002), HCN1
                                    # was refused (z -6.2)
    bfactor: str = "micrograph"     # B-factor and scale per micrograph (rlnCtfBfactor /
                                    # rlnCtfScalefactor): off / micrograph. The B (relative to the median micrograph)
                                    # and the scale (relative to the median) each applied when it passes its held-out
                                    # test (half sets); columns ctf_bfactor (A^2) and ctf_scale, which the CTF of every
                                    # job downstream reads (engine.ctf_2d) and the exports write. With it on the fits
                                    # read the box-edge window (image_window auto)
                                    # Measured (map-model FSC mean in the band; arms from one CtfRefine
                                    # base, then Reconstruct at fixed poses / Refine3D): HCN1 39k (5U6O 4.5-3.6 A) B z
                                    # 18.4, scale z 10.7, fixed poses 0.6020 -> 0.6072, refined 0.5825 -> 0.5863;
                                    # beta-gal 4.6k (6CVM 3.5-2.8 A) z 11.8, map 0.5725 -> 0.5754 fixed, 0.5821 ->
                                    # 0.5833 refined over the box window alone, against the particle window's
                                    # 0.5756 / 0.5854 (-0.0002 / -0.0021). The default against the particle window without
                                    # B (records/benchmarks/ctfrefine-vs-others.md, fixed
                                    # poses): synthetic synC (B planted by the box's lost delocalised signal) truth FSC
                                    # 4-3 A 0.518 -> 0.593; b1 (24-movie beta-gal, development) map-model 4-3 A 0.6331
                                    # -> 0.6343; held-out H5 3.7-3.2 A 0.5200 -> 0.5296 (B z 4.5 applied, scale z 1.4
                                    # not); never negative. astigmatism on the HCN1 / beta-gal runs: beta-gal micrograph
                                    # z 3.5 (+0.0015 refined), particle refused (z -11); HCN1 refused (z -13.9)
    image_window: str = "auto"      # the images the fits read: particle = in the particle mask,
                                    # box = in the box-edge window the 3D jobs reconstruct from (engine image_mask_a -1),
                                    # auto = box when a local term (astigmatism / phase_shift / bfactor) is on, else
                                    # particle (and particle for a re-centring Subtract's images: image_window()). The particle mask cuts the CTF-delocalised signal in proportion to the
                                    # defocus: simulated particles without any B-factor (48 A particle, 75 A mask, 9,000 -
                                    # 16,000 A defocus, 3 A) gave per-micrograph B-factors of -90 .. +80 A^2 that passed
                                    # their held-out test (z 13.6) in the particle mask


    VERSION: ClassVar[int] = 3          # 2: fit_beam_tilt -> fit_tilt + fit_trefoil, fit_even -> fit_spherical +
                                        # fit_astig4 + fit_tetrafoil (one switch each); 3: optics_heldout_test (t),
                                        # older jobs keep the normal reading of optics_min_z

    @classmethod
    def renamed(cls, values: dict) -> dict:
        """Version 1's names in version 2's: each old switch sets the switches it stood for (unless given)."""
        v = dict(values)
        for old, new in (("fit_beam_tilt", ("fit_tilt", "fit_trefoil")),
                         ("fit_even", ("fit_spherical", "fit_astig4", "fit_tetrafoil"))):
            if old in v:
                x = v.pop(old)
                for k in new:
                    v.setdefault(k, x)
        return v

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        params = cls.renamed(params) if from_version < 2 else dict(params)
        if from_version < 3:
            params.setdefault("optics_heldout_test", "normal")
        return params

    def odd_families(self) -> list:
        return [f for f in ("tilt", "trefoil") if getattr(self, f"fit_{f}")]

    def even_families(self) -> list:
        return [f for f in ("spherical", "astig4", "tetrafoil") if getattr(self, f"fit_{f}")]


def check_ctf_refine(s: CtfRefineSettings) -> None:
    """CtfRefine's settings-only refusals (ctf_refine_job; RefineChain checks its CtfRefine stage with it before any
    job): the fit band (an empty one was refused after loading), the Zernike orders."""
    from .jobspec import refuse
    if s.res_lo_a <= 0 or (s.res_hi_a > 0 and s.res_lo_a <= s.res_hi_a):   # (an empty band: refused after loading)
        refuse(f"res_lo_a {s.res_lo_a:g} A: the fit band runs from it to res_hi_a - give a coarser "
               f"resolution than res_hi_a{f' ({s.res_hi_a:g} A)' if s.res_hi_a > 0 else ''}")
    if s.odd_zernike < 3 or s.odd_zernike % 2 != 1:
        raise ValueError(f"odd_zernike {s.odd_zernike}: an odd order, 3 or more (RELION's --odd_aberr_max_n)")
    if s.even_zernike < 4 or s.even_zernike % 2 != 0:
        raise ValueError(f"even_zernike {s.even_zernike}: an even order, 4 or more (RELION's --even_aberr_max_n)")
    if s.even_zernike > 6 and (s.fit_spherical or s.fit_astig4 or s.fit_tetrafoil) and s.optics_images == "on_the_fly":
        # (the CTF every later job reads, engine.quartic_phase, has u^4 and u^6 only; a fit that is only reported -
        # no even family fitted, or optics_images stacks - may go higher)
        raise ValueError(f"even_zernike {s.even_zernike} with even aberrations applied (fit_spherical / fit_astig4 / "
                         f"fit_tetrafoil, optics_images on_the_fly): at most 6 - the CTF downstream has even terms up "
                         f"to order 6 (a higher order is reported only with optics_images stacks)")


class EmptyBand(ValueError):
    """CtfRefine's fit band holds no frequency; `hi` = its fine end (A)."""

    def __init__(self, msg: str, hi: float):
        super().__init__(msg)
        self.hi = float(hi)


SUGGEST_BAND = 2.0      # a suggested CtfRefine of a map coarser than its res_lo_a fits from this x the map's resolution


def band_refusal(res_lo_a: float, res_hi_a: float, map_res=None) -> str:
    """Why the fit band from res_lo_a to res_hi_a (A; 0: the map's resolution map_res) holds no frequency ("" when it
    does, or when the map's resolution is not known yet)."""
    hi = float(res_hi_a or map_res or 0.0)
    if hi <= 0 or float(res_lo_a) > hi:
        return ""
    of = f"res_hi_a {res_hi_a:g} A" if res_hi_a else f"the map's resolution, {hi:g} A (res_hi_a 0)"
    return (f"CtfRefine: the fit band is empty - res_lo_a {res_lo_a:g} A is not coarser than {of}: give res_lo_a "
            f"coarser than it (e.g. {2 * hi:g} A)")


def _ctf_inputs(project: Project, refine, s: CtfRefineSettings):
    """ctf_refine_job's checks (ValueError: the refusal): (refinement, the particle job given or None, its particles
    job, the particle job behind them, the settings - cls from the particles' refinement -, the fit band's fine end in
    A or None while the refinement has not finished)."""
    check_ctf_refine(s)
    from .jobinputs import refinement_behind, resolution
    from .jobs import REFINEMENT_JOBS, refinement_input
    rj, given = project.job(refine), None
    if rj.type not in REFINEMENT_JOBS:
        behind = refinement_behind(project, rj)
        if behind is None:
            raise ValueError(f"{rj.name}: no refinement behind these particles to give poses and half maps; refine "
                             f"them in 3D first")
        given, (rj, k) = rj, behind
        s = replace(s, cls=s.cls or k)
    pj = refinement_input(project, rj, s.cls, "CTF refinement")
    pj = given or pj
    # a Select job (e.g. classes kept from a 2D run): the extraction it descends from, only its particles
    ex = pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)
    if ex is None:
        raise ValueError(f"{rj.name}: its particles ({pj.name}) do not descend from a particle job")
    hi = s.res_hi_a or None
    if rj.status == "finished":         # (a queued refinement: run_ctf_refine checks the band when it runs)
        rs = project.summary_of(rj)
        hi = s.res_hi_a or rs.get("resolution_a") or resolution(rs, s.cls) or None
        why = band_refusal(s.res_lo_a, s.res_hi_a, hi)
        if why:
            raise EmptyBand(why, hi)
    return rj, given, pj, ex, s, (float(hi) if hi else None)


def _refused(project: Project, refine, s: CtfRefineSettings) -> tuple:
    """(the refusal as a ValueError or None, the fit band's fine end in A or None)."""
    from .jobs import refuse_refocused
    try:
        rj = project.job(refine)
        refuse_refocused(project, "CtfRefine", [rj.id])
        return None, _ctf_inputs(project, rj.id, s)[5]
    except EmptyBand as e:
        return e, e.hi
    except ValueError as e:
        return e, None


def ctf_refine_refusal(project: Project, refine, s: CtfRefineSettings) -> str:
    """Why a CtfRefine of `refine` with these settings would be refused when made ("" when it would be made):
    ctf_refine_job's own checks and new_job's refocused-particles check (jobs.refuse_refocused)."""
    e = _refused(project, refine, s)[0]
    return "" if e is None else str(e)


def suggested_settings(project: Project, refine, s: CtfRefineSettings) -> CtfRefineSettings | None:
    """The settings of a suggested CtfRefine of `refine` ("job:class" too; jobinputs.suggest_next): s, with res_lo_a
    SUGGEST_BAND x the map's resolution where the band from res_lo_a to the map's resolution would be empty or
    narrower than a factor 1.5 (a map near or coarser than res_lo_a); None when the job would be refused when made
    (ctf_refine_refusal)."""
    from .jobinputs import parse_ref
    jr, k = parse_ref(refine)
    t = replace(s, cls=int(k)) if k else s
    e, hi = _refused(project, jr, t)
    if (e is None or isinstance(e, EmptyBand)) and hi and not s.res_hi_a and s.res_lo_a < 1.5 * hi:
        s, t = (replace(x, res_lo_a=float(math.ceil(SUGGEST_BAND * hi))) for x in (s, t))
        e, _ = _refused(project, jr, t)
    return None if e is not None else s


def ctf_refine_job(project: Project, refine, s: CtfRefineSettings, label: str = "") -> Job:
    """refine: the refinement whose particles, poses and half maps are used (Refine3D, LocalRefine, a class of a
    HeteroRefine / Class3D / multi-model InitialModel: s.cls), or a particle job (CtfRefine, Polish, a Select of such
    particles): its images, at the poses and half maps of the refinement behind it (jobinputs.refinement_behind)."""
    rj, given, pj, ex, s, _ = _ctf_inputs(project, refine, s)
    e = ex.params
    keep = {k: e[k] for k in ("picks", "micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark") if k in e}
    if pj.type in ("Select", "ParticleSets"):
        keep["select"] = pj.id
    if given is not None:
        keep["input_job"] = given.id
    if s.cls:                           # one class: only its fitted particles go on (class_output; jobs made before it
        keep["class_output"] = True     # passed every particle of the input on, the others with their old defocus)
    from .jobspec import params_of
    return project.new_job("CtfRefine", dict(params_of(s), refine=rj.id, particles=ex.id, **keep),
                           [rj] + ([pj] if pj.id != rj.id else []),
                           label or f"defocus{'_plane' if s.plane else ''}_on{(given or rj).id:03d}"
                           + (f"c{s.cls}" if s.cls else ""))


def _finite(delta, cc0, cc1, curv, gap, at_edge):
    """Particles whose search gave a non-finite offset, score or curvature (an image holding NaN / inf - a damaged
    movie): offset 0, scores 0, marked like an offset at the search edge (not trusted: the micrograph's plane). A NaN
    offset made the per-micrograph plane fit's SVD fail (LinAlgError) and with it the job.
    Returns (delta, cc0, cc1, curv, gap, at_edge, bad)."""
    bad = ~(np.isfinite(delta) & np.isfinite(cc0) & np.isfinite(cc1) & np.isfinite(curv))
    if gap is not None:
        bad |= ~np.isfinite(gap)
    if not bad.any():
        return delta, cc0, cc1, curv, gap, at_edge, bad
    z = lambda a: np.where(bad, 0.0, a).astype(np.asarray(a).dtype)
    return z(delta), z(cc0), z(cc1), z(curv), None if gap is None else z(gap), at_edge | bad, bad


def _plane_fit(xy: np.ndarray, d: np.ndarray, n_iter: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Robust plane d ~ a + b x + c y (iteratively reweighted, Huber-like): (coefficients, prediction)."""
    X = np.c_[np.ones(len(d)), xy]
    w = np.ones(len(d))
    coef = np.zeros(3)
    for _ in range(n_iter):
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(X * sw[:, None], d * sw, rcond=None)[0]
        r = d - X @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        w = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-9))
    return coef, X @ coef


def _micrograph_planes(ctr: np.ndarray, mov: np.ndarray, delta: np.ndarray, at_edge: np.ndarray):
    """Per micrograph the robust plane of the offsets over the particle positions (A): (plane per particle, per-micrograph
    rows, particles without a position). Offsets at the search edge are left out of the fit, and so are particles with
    no position (NaN: their micrograph's row is gone - Project.forget of a movie made again while an extraction still
    held them; lstsq failed on them, LinAlgError, and with it the job): they take the plane's offset."""
    fin = np.isfinite(ctr).all(1)
    plane = np.zeros_like(delta)
    per = []
    from .jobs_sources import rows_by
    good = ~at_edge & fin
    for m, on in zip(*rows_by(mov)):                # (on: the micrograph's rows, one sort for all of them)
        sel = on[good[on]]
        if len(sel) >= 8:
            c0 = ctr[sel].mean(0)
            coef, pred = _plane_fit((ctr[sel] - c0) / 1e4, delta[sel])
            pm = coef[0] + ((ctr[on] - c0) / 1e4) @ coef[1:]
            plane[on] = np.where(np.isfinite(pm), pm, coef[0])
            r = delta[sel] - pred
            per.append(dict(movie=int(m), n=int(len(sel)), median_a=float(np.median(delta[sel])),
                            tilt_a_per_um=[float(coef[1]), float(coef[2])],
                            scatter_a=float(1.4826 * np.median(np.abs(r - np.median(r))))))
        else:                                       # (the trusted, positioned offsets only - those the fit takes;
            plane[on] = np.median(delta[sel]) if len(sel) else 0.0      # none: no change)
    return plane, per, int((~fin).sum())


LOCAL_SETTINGS = ("astigmatism", "phase_shift", "bfactor")


def copy_poses(project: Project, rj, cls: int = 0) -> dict:
    """A refinement's poses one per row (only class cls, 1-based, of a job with classes: each row's own class) - for
    images that are symmetry copies, each its own image (an expanded Subtract, SubParticles), matched by (uid, copy).
    jobs.refinement_poses gives one row per particle (its best copy) for copies of one image (a SymExpand)."""
    from .jobs import has_classes
    poses = {k: np.asarray(v) for k, v in project.table(rj, "particles").read().items()}
    if has_classes(rj):
        if not cls:
            raise ValueError(f"{rj.name} has classes: choose one (cls)")
        if "cls" not in poses:
            raise ValueError(f"{rj.name} has no class per particle")
        sel = poses["cls"].astype(np.int64) == int(cls) - 1
        poses = {k: v[sel] for k, v in poses.items()}
    return poses


def class_output(job) -> bool:
    """Whether a CtfRefine job passes on only the particles it fitted (made on one class, with param
    class_output). Jobs without the param hold every particle of their input in their table, the ones outside the class
    with their old defocus, and are read so."""
    p = getattr(job, "params", None) or {}
    return bool(p.get("class_output")) and bool(p.get("cls"))


def _class_rows(project: Project, tab: dict, src, rj, cls: int) -> tuple[dict, dict]:
    """The rows of a one-class CtfRefine's table: the input's rows (tab) of the particles fitted (src: one image per
    particle, the copy fitted when the images are copies), and the summary's class_output record."""
    u = np.asarray(tab["uid"], np.int64)
    fu = src.parts["celUid"].to_numpy(np.int64)
    if "copy" in tab and "celCopy" in src.parts:
        import pandas as pd
        k = pd.MultiIndex.from_arrays([u, np.asarray(tab["copy"], np.int64)]).isin(
            pd.MultiIndex.from_arrays([fu, src.parts["celCopy"].to_numpy(np.int64)]))
    else:
        k = np.isin(u, fu)
    n_in, n_part = len(u), len(np.unique(u))
    t_ = project.table(rj, "particles")
    q = t_.read(["uid"] + (["copy"] if "copy" in t_.columns else []))
    posed = np.unique(np.asarray(q["uid"], np.int64))
    expanded = "copy" in q and bool((np.asarray(q["copy"]) > 0).any())
    no_pose = int((~np.isin(np.unique(u), posed)).sum())
    out = {c: np.asarray(v)[k] for c, v in tab.items()}
    n_out = int(k.sum())
    other = max(0, n_part - no_pose - len(np.unique(u[k])))
    per_copy = "copy" in tab and "celCopy" in src.parts      # images that are symmetry copies: each its own fit
    n_fit = len(np.unique(u[k]))
    what = (f"{n_out:,} images ({n_fit:,} particles)" if per_copy else f"{n_out:,} particles")
    text = (f"class {cls} of {rj.name}: only its {what} fitted here go on (of {n_part:,} in the input); "
            f"{other:,} are in other classes" + (f", {no_pose:,} have no pose in {rj.name} (duplicates it left out, or "
                                                 "particles it did not refine): not fitted, not passed on"
                                                 if no_pose else "")
            + (f". The images are symmetry copies: each copy in class {cls} is fitted at its own pose and goes on"
               if per_copy else
               f". {rj.name} holds symmetry copies: a particle is in class {cls} when its best-fitting copy is, and "
               "goes on once" if expanded else ""))
    rec = dict(cls=int(cls), refinement=rj.name, particles=n_fit if per_copy else n_out, input_particles=n_part,
               input_rows=n_in, other_classes=other, without_pose=no_pose, expanded=expanded, text=text)
    if per_copy:
        rec["images"] = n_out
    return out, rec


def local_asked(s) -> bool:
    return any(str(getattr(s, k) or "off").lower() not in ("off", "none") for k in LOCAL_SETTINGS)


def image_window(s, recentred: bool = False) -> bool:
    """Whether the job reads its images in the box-edge window (image_window box, or auto with a local term on)
    instead of the particle mask. recentred: the images are a re-centring Subtract's (box cut to the region), which
    auto reads in the particle mask - in the box-edge window every per-particle defocus search of a simulated
    two-domain case (28 px box at 3 A/px, defocus 0.9 - 2.4 um) ended at the search edge, 26 % in the particle mask
    (tests/test_subtract.py test_ctf_refine_of_recentred_images_projects_the_region)."""
    v = str(getattr(s, "image_window", "auto") or "auto").lower()
    if v not in ("auto", "box", "particle"):
        raise ValueError(f"image_window {v!r}: auto, box or particle")
    return v == "box" or (v == "auto" and local_asked(s) and not recentred)


def _pixel_halves(fx, fy, box_a: float, window_a: float):
    """The two pixel halves of the band for the per-particle held-out test (ctflocal.particle_heldout), as a (2, F)
    float tensor: rings of the band alternately in half a and b, a guard ring between them in neither. The window the
    images were read in (diameter window_a) correlates the noise of Fourier pixels about box_a / window_a apart, so a
    random split of pixels shares noise between its halves: per-particle astigmatism fitted on one half then "gained"
    on the other with nothing planted (simulated, box-edge window: z 7.3). The guard is twice that distance."""
    r = torch.sqrt(fx.float() ** 2 + fy.float() ** 2)
    g = max(2, int(math.ceil(2.0 * box_a / max(window_a, 1e-6))))
    blk = 2 * g
    p = torch.remainder(r, 2 * (blk + g))
    a = p < blk
    b_ = (p >= blk + g) & (p < 2 * blk + g)
    return torch.stack([a, b_]).float()


def _rows_with(P0, use, lp) -> torch.Tensor:
    """The CTF parameter rows (n, 6) after the per-particle offsets use and the local terms lp (ctflocal.per_particle)."""
    from .ctflocal import astig_columns
    p = P0.detach().cpu().double().numpy().copy()
    u = np.asarray(use, np.float64)
    p[:, 0], p[:, 1], p[:, 2] = astig_columns(p[:, 0] + u, p[:, 1] + u, p[:, 2], lp["astig_c"], lp["astig_s"],
                                              lp["defocus"])
    p[:, 3] += np.degrees(lp["phase"])
    p[:, 4] += lp["bfactor"]
    p[:, 5] *= lp["scale"]
    return torch.as_tensor(p, dtype=torch.float32)


def _local_columns(project: Project, ex, tab: dict, hit, umov, loc: dict, lp: dict, P0: np.ndarray, du, dv, an):
    """The table's defocus (U, V, angle) and phase_shift / ctf_bfactor / ctf_scale columns with the local terms: a
    refined particle (rows hit, in the order of lp) its own terms, a particle without a pose on a fitted micrograph
    the micrograph's (no mean defocus change: its defocus was not searched). Starting values: the CTF the particles
    were read with (P0) where refined, else the table's column, else the extraction's, else the default."""
    from .ctflocal import astig_columns, per_micrograph
    from .export import _column_from
    tu = np.asarray(tab["uid"], np.int64)
    from .jobs_sources import lookup
    km = lookup(np.asarray(umov, np.int64), np.arange(len(umov), dtype=np.int64), np.asarray(tab["movie"], np.int64), -1)
    pm = per_micrograph(loc, len(umov))
    v = {}
    for k, dflt in (("defocus", 0.0), ("astig_c", 0.0), ("astig_s", 0.0), ("phase", 0.0), ("bfactor", 0.0), ("scale", 1.0)):
        a = np.where(km >= 0, np.asarray(pm[k], np.float64)[np.maximum(km, 0)], dflt)
        if k == "defocus":
            a[:] = 0.0
        a[hit] = lp[k]
        v[k] = a
    du, dv, an = astig_columns(du, dv, an, v["astig_c"], v["astig_s"], v["defocus"])
    out = {}
    rep = loc["report"]
    names = set(rep["applied_terms"])
    try:
        ex0 = project.ancestor(ex, "Extract") or ex
    except Exception:                       # noqa: BLE001
        ex0 = ex
    for col, k, j, dflt, on in (("phase_shift", "phase", 3, 0.0, "phase" in names),
                                ("ctf_bfactor", "bfactor", 4, 0.0, "bfactor" in names),
                                ("ctf_scale", "scale", 5, 1.0, loc["scale_mic"] is not None)):
        if not on:
            continue
        base = np.asarray(tab[col], np.float64) if col in tab else _column_from(project, ex0, tu, col)
        base = np.full(len(tu), dflt) if base is None else np.where(np.isfinite(base), base, dflt)
        base[hit] = P0[:, j]
        out[col] = (base + np.degrees(v[k]) if k == "phase" else base * v[k] if k == "scale"
                    else base + v[k]).astype(np.float32)
    return du, dv, an, out


def _local_numbers(rep: dict) -> dict:
    """The local terms' headline numbers for the summary's top level (the job page's Numbers panel)."""
    out = dict(ctf_local_applied=", ".join(rep.get("applied_terms") or []) or "none")
    for f, r in (rep.get("families") or {}).items():
        out[f"{f}_heldout_z"] = r["z"]
    if "scale" in rep:
        out["scale_heldout_z"] = rep["scale"]["z"]
    vals = rep.get("values") or {}
    for k, name in (("astig_change_a", "astig_change_median_a"), ("phase_deg", "phase_shift_change_median_deg"),
                    ("bfactor_a2", "bfactor_p05_p95_a2"), ("scale", "scale_p05_p95")):
        if k in vals:
            out[name] = vals[k]["median"] if name.endswith("median_a") or name.endswith("deg") \
                else [vals[k]["p05"], vals[k]["p95"]]
    return out


def optics_numbers(o: dict) -> dict:
    """An optics fit's headline numbers for the summary's top level, where the job page's Numbers panel shows them
    (it skips nested entries: a fitted, uncorrected beam tilt / anisotropy / Cs error was nowhere on the page)."""
    bt = [float(np.hypot(*g)) for g in o.get("beam_tilt_mrad") or []]
    cs = (o.get("aberrations") or {}).get("spherical", {}).get("cs_error_mm", o.get("cs_delta_mm"))   # (measured if not applied)
    h = o.get("heldout") or {}
    return dict(optics_corrected=bool(o.get("corrected")), optics_fit_gain_pct=o.get("applied_gain_pct"),
                **({"optics_heldout_gain_pct": h["gain_pct"], "optics_heldout_z": h["z"]} if h else {}),
                **({"beam_tilt_mrad": round(max(bt), 3), "beam_tilt_groups": len(bt)} if bt else {}),   # (the largest tilt)
                **({"mag_anisotropy_pct": round(float(o["anisotropy_pct"]), 3)} if "anisotropy_pct" in o else {}),
                **({"cs_error_mm": round(float(cs), 3)} if cs is not None else {}))


@logged
@gpu.repeatable(strict=True)
def run_ctf_refine(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .engine import TWO_PI, freqs, release_cache
    from .jobinputs import resolution
    from .jobs import _session, particle_source, refinement_poses, settings_of
    from .polish import _half_maps
    job = project.job(job)
    s = settings_of(job, CtfRefineSettings)
    if "groups_from" not in job.params:              # made before the setting: the movies' beam shifts, as it was
        s = replace(s, groups_from="beam_shift", given_tilt="ignore")
    if "optics_apply" not in job.params:             # made before the setting: optics_min_gain_pct decides, as it did
        s = replace(s, optics_apply="threshold")
    check_ctf_refine(s)                              # (a job queued before a refusal, or with settings changed since)
    rj, ex = project.job(job.params["refine"]), project.job(job.params["particles"])
    from .polish import imported_in_chain
    if s.given_tilt != "ignore" and imported_in_chain(project, ex) is not None:
        # the images carry the import's RELION optics already (relion_optics apply): its beam tilt again would count twice
        log("[ctf] the imported RELION optics are applied to these images already: given_tilt ignored (the fit starts "
            "from them)")
        s = replace(s, given_tilt="ignore")
    rs = project.summary_of(rj)
    res_hi = s.res_hi_a or float(rs.get("resolution_a") or resolution(rs, s.cls) or 4.0)
    if why := band_refusal(s.res_lo_a, s.res_hi_a, res_hi):     # (made before the check, or on a queued refinement)
        raise ValueError(why)
    from .optics import reset_terms
    reset = reset_terms(job.params)          # (the families this job drops from the chain above: read without them)
    if reset:
        log(f"[ctf] reset to default before fitting: {', '.join(sorted(reset))} (earlier corrections of these dropped "
            f"here and downstream)")
    src = particle_source(project, job.params.get("select") or ex, reset=reset)
    if src.optics.no_ctf:                            # MotionCtf / ImportParticles ctf none: nothing to refine
        raise ValueError(f"{ex.name}: the particles have no CTF (CTF mode none) - CTF refinement needs one")
    uid = src.parts["celUid"].to_numpy(np.int64)
    # images that are symmetry copies, each its own image (rows (uid, copy): an expanded Subtract, SubParticles): each
    # copy at its own pose. One pose per particle (its best copy) fitted every copy's image at that copy's pose - copy k
    # shows subunit k, the projection subunit j - and the result went to one copy's row (tests/test_ctfrefine_copies.py)
    cp_img = src.parts["celCopy"].to_numpy(np.int64) if "celCopy" in src.parts else None
    poses = copy_poses(project, rj, s.cls) if cp_img is not None else refinement_poses(project, rj, s.cls, log=log)
    if not len(poses["uid"]):                        # (an empty class: the join below indexed an empty array)
        raise ValueError(f"{rj.name}{f' class {s.cls}' if s.cls else ''} holds no particles: choose a class with "
                         f"particles")
    if "half" not in poses:
        raise ValueError(f"{rj.name} has no half sets (made by an older version: run the refinement again)")
    if cp_img is not None:
        from .jobs_sources import match_rows
        r_ = match_rows(poses["uid"], poses.get("copy"), uid, cp_img)
        has = r_ >= 0
        log(f"[ctf] {ex.name}'s images are symmetry copies ({len(uid):,} images of {len(np.unique(uid)):,} particles): "
            f"each copy fitted at its own pose in {rj.name}" + ("" if "copy" in poses else
                                                                 " (one pose per particle there: every copy at it)"))
    else:
        o = np.argsort(poses["uid"])
        pos = np.searchsorted(poses["uid"][o], uid).clip(0, len(o) - 1)
        has = poses["uid"][o[pos]] == uid
    if not has.any():                                # (a selection of particles outside the class: nothing to fit)
        sel = project.job(job.params.get("select") or ex)
        raise ValueError(f"none of the particles of {sel.name} have a pose in {rj.name}"
                         f"{f' class {s.cls}' if s.cls else ''}: choose the refinement (or class) of these particles")
    class_out = class_output(job)                    # (copies as images: each copy of the class fitted and passed on)
    src.subset(np.flatnonzero(has))
    row = r_[has] if cp_img is not None else o[pos[has]]
    src.path = f"{project.root}#{ex.id:03d}#{job.id:03d}"
    t0 = time.perf_counter()
    from .jobs import _image_source
    from .subtract import _recentring
    from .jobrules import CTF_CHAIN_JOBS
    img, seen = _image_source(project, project.job(job.params.get("select") or ex)), set()
    while img is not None and img.type in CTF_CHAIN_JOBS and img.id not in seen:     # (a CtfRefine of a CtfRefine ...:
        seen.add(img.id)                                                          # the images it was given)
        nxt = (img.params or {}).get("particles")
        img = _image_source(project, project.job(nxt)) if nxt not in (None, "", 0) else None
    tight = _recentring(project, img)
    window = image_window(s, recentred=tight)
    if window:
        log("[ctf] images read in the box-edge window (image_window), as the 3D jobs read them: the particle mask would "
            "cut the CTF-delocalised high-resolution signal the local terms measure")
    elif tight and local_asked(s) and str(s.image_window).lower() == "auto":
        log("[ctf] images read in the particle mask (image_window auto): they are re-centred images in a box cut to "
            "the region, where the box-edge window misleads the defocus search")
    ses, _ = _session(project, job, src, 0.0, max(res_hi * 0.95, 2 * src.apix), s.gpus, log,
                      **({"image_mask_a": -1.0} if window else {}))
    clf = ses.clf
    clf._wait_loaded(clf.N)
    from .jobs import decide_contrast            # as the refinement saw them (a Class2D's invert yes followed)
    decide_contrast(project, job, clf, log)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    n = clf.N
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"][row]), torch.as_tensor(poses["tilt"][row]),
                           torch.as_tensor(poses["psi"][row])).float().to(dev)
    t = torch.as_tensor(np.stack([poses["shift_x_a"][row], poses["shift_y_a"][row]], 1)).float().to(dev)
    half = torch.as_tensor(poses["half"][row].astype(np.int64), device=dev)
    from .polish import PAD_ERROR, _device_free, band_box, half_maps_pad
    hm_box = band_box(b, box_a / b, res_hi)
    release_cache()                                         # (cached blocks are free for the half maps too)
    hm_pad = half_maps_pad(hm_box, _device_free(dev))       # 2 unless it does not fit (the fits size from what is left)
    hm_note = None
    if hm_pad != 2:
        txt = (f"the half maps (box {hm_box}) are padded {hm_pad:g}x, not 2x, to fit the GPU's memory "
               f"(gridding-corrected; projection error {PAD_ERROR[hm_pad]:.1f} % vs {PAD_ERROR[2]:.1f} % at pad 2 "
               f"in Volume's box-48 test)")
        from .notes import NOTE                     # (a note when no less accurate than pad 2: 1.75)
        hm_note = (NOTE + txt) if PAD_ERROR[hm_pad] <= PAD_ERROR[2] else txt
        log(f"[ctf] {'note' if PAD_ERROR[hm_pad] <= PAD_ERROR[2] else 'warning'}: {txt}")
    # a re-centring Subtract's images at poses in the consensus frame (the Subtract's, a LocalRefine's of them): the
    # region's frame, as Refine3D - else the half maps were cut about the consensus centre to the images' smaller box,
    # the region c off it clipped (simulated two-domain particle, 28 px box: a beam tilt of 0.84 mrad and a Cs error of
    # 4.2 mm "fitted" with a 6 % gain where the same images in the region's frame gave 0.01 %)
    from .subtract import frame_note, images_frame
    apix_hm = box_a / hm_box
    rf = images_frame(project, job.params.get("select") or ex, rj, apix_hm, hm_box)
    if rf is not None:
        t = rf.shifts(A.cpu(), t.cpu()).to(dev)
        log(f"[ctf] {frame_note(rf, rj)}")
    vols = _half_maps(project, rj, b, box_a / b, res_hi, dev, s.cls,           # masked, FSC-weighted, band box
                      **({"pad": hm_pad} if hm_pad != 2 else {}),
                      **({"frame": rf} if rf is not None else {}))
    e_sign, e_why, e_pre = _ewald_sign(project, s, rj, ex, rs, log)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / s.res_lo_a) & (kr <= box_a / res_hi)
    if not bool(band.any()):                         # (between two shells of this box: nothing to fit)
        raise ValueError(f"CtfRefine: the fit band {s.res_lo_a:g} - {res_hi:.2f} A holds no frequency of the "
                         f"{b} px box ({box_a:.0f} A): give res_lo_a coarser (e.g. {2 * res_hi:.0f} A)")
    fyb, fxb = fy[:, None].expand(b, b // 2 + 1)[band], fx[None, :].expand(b, b // 2 + 1)[band]
    s2 = (fyb ** 2 + fxb ** 2) / box_a ** 2                                    # (F,) 1/A^2
    ang = torch.atan2(fyb, fxb)
    shell = torch.round(kr[band]).long()
    from .engine import half_weights        # rfft half plane: each column twice, kx = 0 and an even box's Nyquist once
    herm = 2.0 * half_weights(b, dev)[fxb.round().long()]
    o_ = clf.optics
    lam, cs = o_.wavelength, o_.cs_mm * 1e7
    k3 = math.atan(o_.q0 / math.sqrt(1 - o_.q0 ** 2))
    ph = TWO_PI / box_a
    P0 = clf.ctf_p.to(dev).float()                                              # (n, 6) du, dv, angle, phase, B, scale
    mov = src.parts["celMovie"].to_numpy(np.int64)
    e_rep = None
    if e_pre:                               # ewald auto, no sign known: this job's Ewald check first, at the start defocus
        release_cache()
        try:
            e_rep = _ewald_check(project, job, rj, rs, s, clf, A, t, half, P0, np.zeros(n, np.float32), log)
            e_rep["at"] = "start"
            e_sign = float(e_rep.get("use_sign") or 0.0)
            e_why = (f"{ew_label(e_sign)} from this job's Ewald check" if e_sign else
                     "this job's Ewald check found no measured sign: flat")
        except Exception as e:              # noqa: BLE001 - a report: the fits go on flat
            log(f"[ctf] Ewald sphere check not made: {e}")
            e_why = "the Ewald check failed: flat"
    zeta = None                             # (b, bh) cycles / box: the two caps +-zeta off the plane (optics.Particles)
    if e_sign:
        zeta = e_sign * clf.optics.wavelength * (fy[:, None] ** 2 + fx[None, :] ** 2) / (2.0 * box_a)
    log(f"[ctf] fits on the {'Ewald sphere (' + ew_label(e_sign) + ')' if e_sign else 'flat (projection) CTF'}: {e_why}")
    ofit, groups, odd_ph, M_t, o_gain, corrected, report = None, np.zeros(n, np.int64), None, None, 0.0, False, None
    ginfo = band_guard = None
    odd_f, even_f = s.odd_families(), s.even_families()
    if odd_f or s.fit_mag or even_f or s.given_tilt == "apply":
        from .beamtilt import particle_groups
        from .optics import ODD_FAMILIES, masked
        ginfo = particle_groups(project, ex, uid[has], mov, s.groups_from, s.exposure_groups, log)
        ofit, groups, o_gain, report, given, held = _fit_optics(project, s, clf, mov, A, t, half, P0, vols, band,
                                                                box_a, log, ginfo, ewald=e_sign)
        apply_given = bool(given and s.given_tilt == "apply")
        tilt_on = bool(odd_f) or apply_given
        if not apply_given:                 # (the odd families not fitted: none applied)
            ofit = masked(ofit, [f for f in ODD_FAMILIES if f not in odd_f])
        if not s.fit_mag:
            ofit.mag = np.eye(2).tolist()
        even_on = bool(even_f) and s.optics_images == "on_the_fly"
        applies = tilt_on or s.fit_mag or even_on
        corrected, why = applies and _apply_rule(s, o_gain, held), ""
        if applies:
            why = _rule_text(s, o_gain, held, corrected)
            # (only fitted families: a beam tilt applied as given is not extrapolated from this band)
            from .optics import even_order, odd_order
            band_guard = coarse_band(res_hi, s, [] if apply_given else odd_f, even_f if even_on else [], s.fit_mag,
                                     odd_n=odd_order(len(ofit.odd[0])) if len(ofit.odd) else 0,
                                     even_n=even_order(len(ofit.even)))
            if band_guard is not None:
                band_guard["passed_rule"] = bool(corrected)
                corrected = False
                why = f"{why}; {coarse_band_text(band_guard)}"
                log(f"[ctf] {coarse_band_text(band_guard)}")
            log(f"[ctf] {why}: " + ("the images are corrected" if corrected else "reported, images not corrected"))
    on_fly = bool(corrected and s.optics_images == "on_the_fly")
    if corrected:                       # the defocus search under the optics the images will be corrected for
        u_b, th_b = torch.sqrt(s2) / ofit.s_max, ang
        odd_ph = torch.exp(1j * torch.stack([ofit.odd_phase(u_b, th_b, q) for q in range(len(ofit.odd))]))  # (G, F)
        M_t = torch.tensor(ofit.mag, device=dev, dtype=torch.float32)
    # the even phase in the CTF of the search: the one the jobs downstream apply (this job's fit on the fly, else
    # the one the particles' CTF already carries)
    if on_fly:
        even_ph = ofit.even_phase(torch.sqrt(s2) / ofit.s_max, ang, physical=True)
    else:
        even_ph = None
    # the k^4 terms of the particles' CTF (their Optics: the even phase they carry, and a resampled frame - engine
    # quartic_phase); on the fly this job's own even phase replaces the one they carry
    from .engine import quartic_phase
    import dataclasses
    q_opt = dataclasses.replace(clf.optics, even_u4=()) if on_fly else clf.optics
    quart = quartic_phase(q_opt, fxb / box_a, fyb / box_a)                      # (F,)
    groups_t = torch.as_tensor(groups, device=dev)

    from .optics import ProjectionBand
    projector = ProjectionBand(vols, band, zeta)

    def project_batch(i, j):
        """Rows i..j: the data x (nb, F) on the band and the half maps' projections Pm (nb, F), or (2, nb, F) = (S, D)
        on the Ewald sphere, shifted, at M k and with the odd phase of fitted optics."""
        idx = torch.arange(i, j)
        x = projector.select(clf._fetch(idx, dev, b))
        A_, hh = A[i:j], half[i:j]
        Pm = torch.empty(((2,) if zeta is not None else ()) + tuple(x.shape), dtype=x.dtype, device=x.device)
        projector.fill(Pm, vols, A_, hh, M_t)
        tt = t[i:j]
        Pm = Pm * torch.exp(-1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
        if odd_ph is not None:
            Pm = Pm * odd_ph[groups_t[i:j]]
        return x, Pm

    def ctf_terms(i, j):
        """Rows i..j: the CTF phase chi0 and envelope (nb, F) at the starting CTF parameters P0."""
        p = P0[i:j]
        du, dv, da = p[:, 0, None], p[:, 1, None], torch.deg2rad(p[:, 2, None])
        df = 0.5 * (du + dv) + 0.5 * (du - dv) * torch.cos(2 * (ang - da))
        chi0 = math.pi * lam * df * s2 + quart + k3 + torch.deg2rad(p[:, 3, None])
        if even_ph is not None:
            chi0 = chi0 + even_ph
        return chi0, p[:, 5, None] * torch.exp(-p[:, 4, None] * s2 / 4)

    def batch_terms(i, j):
        """Per particle of rows i..j: Q = Re(conj x . P e_t), R = |P|^2, X2 = |x|^2, chi0, envelope (all (nb, F)).
        With fitted optics the projection is sampled at M k and carries the odd phase. On the Ewald sphere (zeta) the
        projection Pm is (2, nb, F) = (S, D) of the two caps, the model env (sin chi S - i cos chi D): Q (2, nb, F) =
        (Re conj x S, Im conj x D), R (3, nb, F) = (|S|^2, |D|^2, Im conj S D)."""
        x, Pm = project_batch(i, j)
        chi0, env = ctf_terms(i, j)
        if zeta is not None:
            xc = x.conj()
            Q = torch.stack([(xc * Pm[0]).real, (xc * Pm[1]).imag])
            R = torch.stack([Pm[0].abs() ** 2, Pm[1].abs() ** 2, (Pm[0].conj() * Pm[1]).imag])
            return Q, R, x.abs() ** 2, chi0, env, x, Pm
        return (x.conj() * Pm).real, Pm.abs() ** 2, x.abs() ** 2, chi0, env, x, Pm

    def model_of(Pm, chi, env):
        """The model (nb, F) of batch_terms' projection at CTF phase chi."""
        if Pm.dim() == 3:
            return env * (Pm[0] * torch.sin(chi) - 1j * Pm[1] * torch.cos(chi))
        return env * torch.sin(chi) * Pm

    # noise per shell: residual power at the starting defocus (a subset)
    # Every batch below is sized from the GPU memory left beside the spectra and half maps (optics.batch_rows; s.batch
    # is the upper bound) and halved on an out-of-memory error (optics.batched: the same rows again; sums and
    # per-particle values, so the batch changes nothing beyond float rounding)
    from . import optics as op
    F = int(band.sum())
    on_sphere = zeta is not None
    nsh = int(shell.max()) + 1
    # CUDA atomics combine many pixels in varying order. Small noise-weight
    # changes can move particles between curvature bins in _shrink. Widen
    # just the shell sums, then keep the original FP32 normalization.
    ordered = torch.are_deterministic_algorithms_enabled()
    accum = torch.float64 if gpu.nvidia_arch(dev) is not None else torch.float32
    rp, rc = (torch.zeros(nsh, device=dev, dtype=accum) for _ in range(2))
    counts = herm.to(accum)

    def noise_terms(i, j):
        _, _, _, chi0, env, x, Pm = batch_terms(i, j)
        m_ = model_of(Pm, chi0, env)
        a = (((x.conj() * m_).real * herm).sum(1, keepdim=True)                                   # scale (whole plane)
             / ((m_.abs() ** 2) * herm).sum(1, keepdim=True).clamp_min(1e-20))
        return ((x - a * m_).abs() ** 2 * herm).sum(0), len(x)

    def add_noise(r):
        rp.index_add_(0, shell, r[0].to(accum))
        rc.index_add_(0, shell, counts * r[1])
    op.batched(min(n, 2000), op.batch_rows(dev, op.row_bytes(b, F, on_sphere), s.batch), noise_terms, add_noise, log,
               " (noise spectrum)", tag="[ctf]")
    w = (herm / (rp.float() / rc.float().clamp_min(1)).clamp_min(1e-20)[shell])                 # (F,)

    coarse = torch.arange(-s.range_a, s.range_a + 0.5 * s.step_a, s.step_a, device=dev)
    fine_step = s.step_a / 10
    fine_off = torch.arange(-1.0 * s.step_a, 1.0 * s.step_a + 0.5 * fine_step, fine_step, device=dev)
    delta = torch.zeros(n, device=dev)
    cc0 = torch.zeros(n, device=dev)
    cc1 = torch.zeros(n, device=dev)
    curv = torch.zeros(n, device=dev)            # sharpness of each score peak: -d2 score / d(offset)^2 (per A^2)
    at_edge = torch.zeros(n, dtype=torch.bool, device=dev)
    nd = 8                                                                       # offsets evaluated at once
    # (per particle: scores()' (nb, nd, F) float temporaries besides batch_terms')
    bt = op.batch_rows(dev, nd * F * 4 * 4 * (2 if on_sphere else 1) + op.row_bytes(b, F, on_sphere), s.batch,
                       share=0.5)

    def scores(Q, R, X2, chi0, env, D, wv=None):
        """Normalised weighted correlation (nb, len(D)) for defocus offsets D (nb, nd) or (nd,); wv: pixel weights."""
        wv = w if wv is None else wv
        out = []
        D = D if D.dim() == 2 else D[None].expand(len(X2), -1)
        norm = (wv * X2).sum(1, keepdim=True).sqrt()
        if Q.dim() == 2:
            from . import splat
            q, r = wv * Q, wv * R
            if (not ordered and gpu.nvidia_arch(Q.device) is not None and Q.numel() * nd < 2**31
                    and all(t.dtype == torch.float32 and t.is_contiguous() and not t.requires_grad
                            for t in (q, r, chi0, env, s2))
                    and D.dtype == torch.float32 and not D.requires_grad and splat.enabled(Q)):
                with gpu.optional_kernel("defocus correlation"):
                    num, den = splat.defocus_terms(chi0, env, s2, math.pi * lam * D, q, r, nd)
                    return num / (den.sqrt() * norm).clamp_min(1e-20)
        for k in range(0, D.shape[1], nd):
            ch = chi0[:, None] + math.pi * lam * D[:, k:k + nd, None] * s2
            c = env[:, None] * torch.sin(ch)                                    # (nb, nd, F)
            if Q.dim() == 3:                 # the Ewald sphere: env (sin chi S - i cos chi D)
                cq = env[:, None] * torch.cos(ch)
                num = (wv * Q[0])[:, None].mul(c).sum(-1) + (wv * Q[1])[:, None].mul(cq).sum(-1)
                den = ((wv * R[0])[:, None].mul(c * c).sum(-1) + (wv * R[1])[:, None].mul(cq * cq).sum(-1)
                       + 2 * (wv * R[2])[:, None].mul(c * cq).sum(-1))
                del cq
            else:
                num = q[:, None].mul(c).sum(-1)
                den = r[:, None].mul(c * c).sum(-1)
            out.append(num / (den.sqrt() * norm).clamp_min(1e-20))
        return torch.cat(out, 1)

    def search(Q, R, X2, chi0, env, wv=None, keep=None):
        """Best offset per particle (coarse grid, fine grid, parabola), whether it is at the search edge, and the
        sharpness of the score peak. keep: a host tensor (nb, len(coarse)) that receives the coarse landscape."""
        sc = scores(Q, R, X2, chi0, env, coarse, wv)
        if keep is not None:
            keep.copy_(sc.half().cpu())
        best = coarse[sc.argmax(1)]
        edge = (best <= coarse[0] + 1e-3) | (best >= coarse[-1] - 1e-3)
        Df = best[:, None] + fine_off[None]
        sf = scores(Q, R, X2, chi0, env, Df, wv)
        k = sf.argmax(1).clamp(1, len(fine_off) - 2)
        ar = torch.arange(len(X2), device=dev)
        y0, y1, y2 = sf[ar, k - 1], sf[ar, k], sf[ar, k + 1]
        den = y0 - 2 * y1 + y2
        frac = torch.where(den < 0, 0.5 * (y0 - y2) / den, torch.zeros_like(den)).clamp(-1, 1)
        return Df[ar, k] + frac * fine_step, edge, (-den).clamp_min(0) / fine_step ** 2

    # two halves of the band's pixels: the offsets they give apart measure each particle's noise (shrink) and say
    # whether per-particle offsets are signal (ctflandscape.judge split_r). Ring blocks with a guard between them
    # (_pixel_halves), not a random split: the window the images are read in correlates the noise of neighbouring
    # Fourier pixels, so random halves shared noise - simulated particles without any per-particle defocus spread
    # (tests/test_ctf_local._simulate, noise 10 x the signal sd) read split_r 0.69, "measured", the calibrated noise
    # 15 A against the offsets' true 36 A error, and the written defocus 30 A rms off where the micrograph's was exact
    split = s.shrink and not s.plane
    if split:
        mpx = _pixel_halves(fxb, fyb, box_a, box_a if window else 2 * clf.radius_a)
        wa, wb = w * mpx[0], w * mpx[1]
        da, db = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        ia, ib, i0 = (torch.zeros(n, device=dev) for _ in range(3))   # defocus information of each half / the band

        def info(R, env, wv):          # Fisher information of a defocus offset, up to a constant: sum w |P|^2 env^2 s^4
            return (wv * (R if R.dim() == 2 else R[0] + R[1]) * env ** 2 * s2 ** 2).sum(-1)
    land = torch.empty((n, len(coarse)), dtype=torch.float16)   # each particle's coarse landscape (ctflandscape.py)

    def search_rows(i, j):          # (every value written to rows i..j: a block run again after an out-of-memory error
        Q, R, X2, chi0, env, _, _ = batch_terms(i, j)                       # overwrites them)
        delta[i:j], at_edge[i:j], curv[i:j] = search(Q, R, X2, chi0, env, keep=land[i:j])
        if split:
            da[i:j], ea, _ = search(Q, R, X2, chi0, env, wa)
            db[i:j], eb, _ = search(Q, R, X2, chi0, env, wb)
            ia[i:j], ib[i:j], i0[i:j] = info(R, env, wa), info(R, env, wb), info(R, env, w)
            at_edge[i:j] |= ea | eb
        cc0[i:j] = scores(Q, R, X2, chi0, env, torch.zeros(1, device=dev))[:, 0]
        cc1[i:j] = scores(Q, R, X2, chi0, env, delta[i:j, None])[:, 0]
    op.batched(n, bt, search_rows, log=log, what=" (defocus search)", tag="[ctf]")
    seconds = time.perf_counter() - t0
    delta, cc0, cc1, at_edge, curv = (v.cpu().numpy() for v in (delta, cc0, cc1, at_edge, curv))
    gap = None
    if split:          # var(gap) = noise x (I / Ia + I / Ib); _shrink takes var(gap) = 4 x noise (two equal halves):
        gap = (da - db).cpu().numpy()          # scale by the halves' share of the information (the guarded halves hold
        with np.errstate(divide="ignore", invalid="ignore"):     # ~1/3 of it each). (The halves' own peak curvatures
            f_ = (i0 / ia + i0 / ib).cpu().numpy()               # were biased sharp at low SNR: noise 1.7 x too high.)
        ok_ = np.isfinite(f_) & (f_ > 0)
        gap = gap * np.sqrt(4.0 / (float(np.median(f_[ok_])) if ok_.any() else 4.0))
    delta, cc0, cc1, curv, gap, at_edge, bad = _finite(delta, cc0, cc1, curv, gap, at_edge)
    if bad.any():
        log(f"[ctf] {int(bad.sum()):,} particles without a finite defocus score (images with NaN / inf values: "
            f"a damaged micrograph?): their offset is not trusted (the micrograph's plane)")

    # per micrograph: robust plane of the offsets over the particle positions
    ctr = np.stack([src.parts["rlnCoordinateX"].to_numpy(float), src.parts["rlnCoordinateY"].to_numpy(float)], 1)
    ctr = ctr * float(project.micrographs(job.params["micrographs"])["apix"].iloc[0])
    mov = src.parts["celMovie"].to_numpy(np.int64)
    plane, per, lost = _micrograph_planes(ctr, mov, delta, at_edge)
    if lost:
        log(f"[ctf] {lost:,} particles without a position on their micrograph: left out of the planes")
    shrunk, sh_arr = None, {}
    if s.shrink and not s.plane:
        shrunk, sh_info = _shrink(delta, plane, curv, at_edge, gap, arrays=sh_arr)
        log(f"[ctf] offsets about the micrograph planes: real spread {sh_info['tau_a']:.0f} A, measurement noise "
            f"{sh_info['noise_median_a']:.0f} A (median particle): each offset keeps {sh_info['weight_median'] * 100:.0f}% "
            f"(median) of its distance from the plane")
    use = plane if s.plane else (shrunk if shrunk is not None else delta)
    use = np.where(at_edge, plane, use)                                        # an offset at the search edge is not trusted
    # astigmatism / phase shift / B-factor and scale per micrograph (or particle), at the refined defocus (ctflocal.py)
    loc, lp, umov, mic_i = None, None, None, None
    if local_asked(s):
        from . import ctflocal as cl
        umov, mic_i = np.unique(mov, return_inverse=True)
        use_t = torch.as_tensor(np.asarray(use, np.float32), device=dev)
        mpx = _pixel_halves(fxb, fyb, box_a, box_a if window else 2 * clf.radius_a)
        free_ = ab._free(dev)
        kept = n * F * 8 * (2 if on_sphere else 1)
        # (the projections kept between passes when they fit; dropped at an out-of-memory error)
        lst = dict(cache={} if kept < 0.3 * free_ else None)
        lst["rows"] = op.batch_rows(dev, op.row_bytes(b, F, on_sphere, "local"), s.batch,
                                    reserve=kept if lst["cache"] is not None else 0)

        def data(i, j):
            cache = lst["cache"]
            if cache is not None and (i, j) in cache:
                return clf._fetch(torch.arange(i, j), dev, b)[:, band], cache[(i, j)]
            x, Pm = project_batch(i, j)
            if cache is not None:
                cache[(i, j)] = Pm
            return x, Pm

        def drop_cache():
            lst["cache"] = None

        def make_pass(names, pix):
            basis = cl.Basis(names, s2, ang, lam)
            wv = w if pix is None else w * mpx[0 if pix == "a" else 1]

            def run(theta):
                out = []

                def work(i, j):
                    x, Pm = data(i, j)
                    chi0, env = ctf_terms(i, j)
                    return cl.particle_terms(x, Pm, chi0 + math.pi * lam * use_t[i:j, None] * s2, env, wv, basis,
                                             theta[i:j])
                lst["rows"] = op.batched(n, lst["rows"], work, out.append, log, " (local CTF terms)",
                                         on_oom=drop_cache, tag="[ctf]")
                return tuple(torch.cat([o[k] for o in out]) for k in range(5))
            return run
        t1 = time.perf_counter()
        loc = cl.refine(make_pass, mic_i, poses["half"][row], {k: getattr(s, k) for k in LOCAL_SETTINGS},
                        s.optics_min_z, log=log)
        lst["cache"] = None
        loc["report"]["seconds"] = round(time.perf_counter() - t1, 1)
        lp = cl.per_particle(loc, mic_i)
        log(f"[ctf] local CTF terms: {', '.join(loc['report']['applied_terms']) or 'none'} applied"
            + (", scale per micrograph" if loc["scale_mic"] is not None else "") + f" ({loc['report']['seconds']:.0f} s)")
    if s.ewald_check and e_rep is None:                       # the curvature's sign at these poses with the refined defocus (ewald.py)
        vols = None
        release_cache()
        try:
            e_rows, e_off = (P0, use) if lp is None else (_rows_with(P0, use, lp), np.zeros(n, np.float32))
            e_rep = _ewald_check(project, job, rj, rs, s, clf, A, t, half, e_rows, e_off, log)
        except Exception as e:              # noqa: BLE001 - a report, never the job's result
            log(f"[ctf] Ewald sphere check not made: {e}")

    # the particles table: every particle of the refined particle job, per-particle CTF (refined where it had a pose)
    tab = project.table(ex, "particles").read()
    if job.params.get("select"):                 # only the selected particles go on (not the rejected ones)
        k_ = np.isin(np.asarray(tab["uid"], np.int64), project.selected_uids(job.params["select"]))
        tab = {c: np.asarray(v)[k_] for c, v in tab.items()}
    c_out = None
    if class_out:                                # one class: only the particles fitted here go on
        tab, c_out = _class_rows(project, tab, src, rj, s.cls)
    by_copy = cp_img is not None and "copy" in tab   # rows (uid, copy): each row its own starting defocus and fit
    allp = project.particles(ex, ["uid"] + (["copy"] if by_copy else []))
    tu = np.asarray(tab["uid"], np.int64)
    if by_copy:                                  # (a SubParticles row's defocus holds its own height)
        from .jobs_sources import match_rows
        tc = np.asarray(tab["copy"], np.int64)
        k_all = match_rows(allp["uid"].to_numpy(), allp["copy"].to_numpy(), tu, tc)
        if (k_all < 0).any():
            raise RuntimeError(f"{ex.name}: {int((k_all < 0).sum())} rows of its table have no particle row")
        du, dv, an = (allp[c].to_numpy(np.float64)[k_all] for c in ("defocus_u", "defocus_v", "defocus_angle"))
        hit = match_rows(tu, tc, uid[has], cp_img[has])
        if (hit < 0).any():
            raise RuntimeError(f"{ex.name}: {int((hit < 0).sum())} fitted images have no row in its table")
    else:
        ou = np.argsort(allp["uid"].to_numpy())
        du_all = allp["defocus_u"].to_numpy(np.float64)[ou]
        dv_all = allp["defocus_v"].to_numpy(np.float64)[ou]
        an_all = allp["defocus_angle"].to_numpy(np.float64)[ou]
        k_all = np.searchsorted(allp["uid"].to_numpy()[ou], tu)
        du, dv, an = du_all[k_all], dv_all[k_all], an_all[k_all]
        ok_ = np.argsort(tu)
        hit = ok_[np.searchsorted(tu[ok_], uid[has])]
    d_all = np.full(len(tu), np.nan, np.float32)
    gain = np.full(len(tu), np.nan, np.float32)
    d_all[hit] = use
    gain[hit] = cc1 - cc0
    du = du + np.nan_to_num(d_all)
    dv = dv + np.nan_to_num(d_all)
    cols = {k: v for k, v in tab.items() if k != "movie"}
    # In a mixed extraction a plain micrograph lacks the optional phase column.
    # A shard represents this as NaN. Preserve the engine's zero even without a local fit.
    if "phase_shift" in cols:
        ph = cols["phase_shift"]
        cols["phase_shift"] = np.where(np.isfinite(ph), ph, 0.)
    if loc is not None and loc["report"]["applied"]:      # the local terms into the defocus and CTF columns
        du, dv, an, lc = _local_columns(project, ex, tab, hit, umov, loc, lp, P0.cpu().numpy(), du, dv, an)
        cols.update(lc)
        d_all[hit] += lp["defocus"].astype(np.float32)
    cols.update(defocus_u=du.astype(np.float32), defocus_v=dv.astype(np.float32), defocus_angle=an.astype(np.float32),
                ctf_delta_a=d_all, ctf_cc_gain=gain)
    pend = _pending(project, ex, reset)     # optics the input's images get as they are read (an earlier on-the-fly job)
    if corrected:                           # each row's group: its own (a refined particle), else its movie's
        from .jobs_sources import lookup
        og = lookup(np.unique(mov), np.asarray(_movie_groups(groups, mov), np.int64),
                    np.asarray(tab["movie"], np.int64), 0).astype(np.int16)
        og[hit] = np.asarray(groups, np.int16)
        cols["optics_group"] = og
    # (on the fly the defocus stays in the frame of the input's stacks: D + delta, delta measured in the frame of the
    # pending optics - an isotropic offset, the same to 2 x the anisotropy, ~1 A)
    if corrected and not on_fly:            # images corrected for the odd phase / magnification: the job's own stacks
        from .optics import transform_defocus
        # the defocus is in the frame of the stacks the input points at; the new stacks are those corrected for the
        # pending optics and then this job's (one correction, optics.compose)
        tot = _with_pending(project, pend, ofit, np.asarray(tab["uid"], np.int64), cols["optics_group"])
        du, dv, an = transform_defocus(du, dv, an, tot[0].mag)
        cols.update(defocus_u=du.astype(np.float32), defocus_v=dv.astype(np.float32), defocus_angle=an.astype(np.float32))
        cols["slice"] = _write_corrected(project, job, ex, tab, tot[0], tot[1], log)
        project.table(job, "particles").write(cols, tab["movie"])
    else:
        project.table(job, "particles").write(cols, tab["movie"])
        with project._db() as c:                                                # the same stacks as the refined job
            c.execute("INSERT OR REPLACE INTO chunks SELECT ?, movie_id, table_path, stack_path, n, box, apix, ? FROM "
                      "chunks WHERE job_id=?", (job.id, time.time(), ex.id))
    project.consolidate(job)

    scat = np.array([p["scatter_a"] for p in per]) if per else np.zeros(1)
    summ = dict(particles=int(len(tu)), refined=int(len(use)), seconds=round(seconds, 1), band_a=[s.res_lo_a, round(res_hi, 2)],
                mode="plane" if s.plane else "particle, shrunk to the plane" if shrunk is not None else "particle",
                **({"shrink": sh_info} if shrunk is not None else {}),
                delta_median_a=round(float(np.median(use)), 1), delta_abs_median_a=round(float(np.median(np.abs(use))), 1),
                delta_p05_p95_a=[round(float(np.percentile(use, 5)), 1), round(float(np.percentile(use, 95)), 1)],
                at_search_edge=round(float(at_edge.mean()), 4),
                per_particle_scatter_about_plane_a=round(float(np.median(scat)), 1),
                micrograph_median_delta_a=[round(p["median_a"], 1) for p in per],
                # (each particle at its own raw search optimum against no change, on the images searched: near 1 by
                # construction, not a test of the offsets applied after shrinking / the plane)
                cc_gain_mean=round(float(np.mean(cc1 - cc0)), 5), cc_improved_share=round(float(np.mean(cc1 > cc0)), 4),
                half_maps_pad=hm_pad)
    if hm_note:
        summ["warnings"] = list(summ.get("warnings") or []) + [hm_note]
    if c_out is not None:
        summ["class_output"] = c_out
        from .notes import NOTE
        summ["warnings"] = list(summ.get("warnings") or []) + [NOTE + c_out["text"]]
        log(f"[ctf] {c_out['text']}")
    if ofit is not None:
        summ["optics"] = dict(ofit.to_json(), corrected=bool(corrected), exposure_groups=int(len(ofit.odd)),
                              applied_gain_pct=round(o_gain * 100, 4), apply_rule=s.optics_apply, apply_why=why,
                              **({"heldout": held} if held is not None else {}),
                              images="on_the_fly" if on_fly else "stacks" if corrected else "none",
                              even_applied=bool(on_fly and np.abs(np.asarray(ofit.even[3:])).max() > 0),
                              fitted=odd_f + even_f + (["mag"] if s.fit_mag else []), reset=sorted(reset),
                              odd_zernike=int(s.odd_zernike), even_zernike=int(s.even_zernike))
        if band_guard is not None:
            summ["optics"]["band_guard"] = band_guard
            summ["warnings"] = list(summ.get("warnings") or []) + [coarse_band_text(band_guard)]
        if ginfo is not None:
            summ["optics"].update(group_names=[str(x) for x in ginfo["names"]], groups_from=ginfo["source"],
                                  given_tilt=(("applied" if corrected else "not applied") if s.given_tilt == "apply"
                                              else "start") if given else "none")
        rep, maps = report
        ev_on = bool(summ["optics"]["even_applied"])
        rep["applied"] = dict(tilt=bool(corrected and ("tilt" in odd_f or apply_given)),
                              trefoil=bool(corrected and ("trefoil" in odd_f or apply_given)),
                              even=bool(even_f and ev_on), **{f: bool(f in even_f and ev_on) for f in
                                                               ("spherical", "astig4", "tetrafoil")},
                              mag=bool(corrected and s.fit_mag))
        summ["optics"]["aberrations"] = rep
        _aberrations_figure(job.out("aberrations.png"), maps, rep, f"{job.name} · {rep['n_particles']:,} particles · "
                            f"band to {rep['res_a']:.2f} Å")
        put_json(job.out("optics.json"), summ["optics"], indent=1)
        summ.update(optics_numbers(summ["optics"]))
    if e_rep is not None:
        summ["ewald"] = e_rep
        w_ = (e_rep.get("solvent_mask") or {}).get("warning")
        if w_:                              # (the Ewald check's mask: jobs.report_mask)
            summ["warnings"] = list(summ.get("warnings") or []) + [f"Ewald check: {w_}"]
    summ["ewald_fit"] = dict(setting=str(s.ewald), sign=float(e_sign), model=ew_label(e_sign), why=e_why)
    if loc is not None:
        summ["ctf_local"] = loc["report"]
        summ.update(_local_numbers(loc["report"]))
        try:
            put_json(job.out("ctf_local.json"), dict(loc["report"], per_micrograph=[
                dict(movie=int(m), **{k: round(float(v[i]), 4) for k, v in loc["per_mic"].items()})
                for i, m in enumerate(umov) if loc["has"][i]]), indent=1)
            cl.figure(job.out("ctf_local.png"), loc, f"{job.name} · {len(use):,} particles in {len(umov):,} micrographs")
        except Exception as e:              # noqa: BLE001 - a report, never the job's result
            log(f"[ctf] local CTF terms' figure not written: {e}")
    _figure(job.out("ctfrefine.png"), use, delta, plane, mov, per, cc1 - cc0,
            f"{job.name} · {len(use):,} particles of {rj.name} · band {s.res_lo_a:g}-{res_hi:.2f} Å"
            + (f" · Ewald sphere {ew_label(e_sign)}" if e_sign else ""))
    try:                                    # the per-particle landscapes, their figure and what they say (ctflandscape.py)
        summ["landscape"] = _landscapes(job, uid[has], mov, ctr, coarse.cpu().numpy(), land.numpy(), delta, plane, use,
                                        curv, at_edge, cc0, cc1, sh_arr, sh_info if shrunk is not None else {},
                                        None if gap is None else (da.cpu().numpy(), db.cpu().numpy()),
                                        f"{job.name} · {len(use):,} particles of {rj.name}")
        summ["defocus_verdict"] = summ["landscape"].get("verdict", "")
        log(f"[ctf] defocus landscapes: {summ['defocus_verdict']}")
    except Exception as e:                  # noqa: BLE001 - a report, never the job's result
        log(f"[ctf] defocus landscapes not written: {e}")
    land = None
    project.set_status(job, "finished", summ)
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    log(f"[ctf] {job.name}: {len(use):,} particles, offset median {summ['delta_median_a']:+.0f} A, |offset| median "
        f"{summ['delta_abs_median_a']:.0f} A, scatter about the micrograph planes {summ['per_particle_scatter_about_plane_a']:.0f} A, "
        f"{summ['cc_improved_share'] * 100:.0f}% fit better at their own searched defocus ({seconds:.0f} s)")
    return summ


def _ewald_check(project: Project, job, rj, rs: dict, s: CtfRefineSettings, clf, A, t, half, P0, offsets, log) -> dict:
    """The Ewald sphere check (ewald_check): the particles reconstructed at their poses and halves with the refined
    defocus (P0 + offsets), flat, +1 and -1 (ewald.try_signs: one solvent mask, from the flat arm), compared by the
    corrected FSC in the top band (ewald.compare). use_sign = the best sign when its gain is beyond the noise and the
    other sign is worse than flat (the antisymmetric signature of a real curvature), else 0. Writes ewald_fsc.png."""
    from . import abinitio as ab
    from . import ewald as ew
    from .jobs import report_mask
    from .maputil import resolution_from_fsc
    t0 = time.perf_counter()
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    apix = box_a / b
    n = clf.N
    rows = P0.detach().float().cpu().clone()
    off = torch.as_tensor(np.asarray(offsets, np.float32))
    rows[:, 0] += off
    rows[:, 1] += off
    sym = str(rs.get("sym") or rj.params.get("sym") or "C1").upper()
    pad = ab.auto_pad(b, 1.0, dev)
    diam = float(clf.p.diameter_a)
    sph = ab.sphere_mask(b, diam / 2 / apix, 3.0, dev)

    mask_rec = {}                           # (the one mask of the three arms: its check, summary ewald.solvent_mask)

    def make_mask(h1, h2):
        res_sph = resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
        mask_rec.clear()
        try:
            return report_mask((h1 + h2) * 0.5 * sph, apix, res_sph, h1, h2, diam, record=mask_rec, log=log).float()
        except Exception as e:              # noqa: BLE001 - too noisy for a mask: the sphere
            log(f"[ctf] Ewald check: no solvent mask ({e}): the particle sphere")
            mask_rec.update(kind="sphere", reason=f"no automatic mask ({e})")
            return sph
    log(f"[ctf] Ewald sphere check: {n:,} particles reconstructed flat, +1 and -1 at {rj.name}'s poses, {sym}, box {b} "
        f"at {apix:.3f} A/px, pad {pad}")
    curves, e_mask = ew.try_signs(clf, torch.arange(n), A.detach().cpu(), t.detach().cpu(), half.detach().cpu(), sym, b, pad,
                             pad == 1, make_mask, ctf_p=rows, log=log)
    r = ew.compare(curves, box_a, **ew.noise_of(e_mask, sym))
    r["expectation"] = ew.expectation(r["arms"]["flat"]["resolution_a"], clf.optics.wavelength, diam)
    r["use_sign"] = int(r["sign"]) if r["sign"] and not r["within_noise"] else 0
    r["seconds"] = round(time.perf_counter() - t0, 1)
    r["poses"] = rj.name
    if mask_rec:
        r["solvent_mask"] = dict(mask_rec)
    ew.figure(job.out("ewald_fsc.png"), curves, box_a, apix, f"{job.name} · {n:,} particles at {rj.name}'s poses", r)
    log(f"[ctf] {r['text']}; {r['expectation']['text']}; "
        + (f"Refine3D / Reconstruct with ewald auto use {ew.label(r['use_sign'])}" if r["use_sign"]
           else "ewald auto stays off") + f" ({r['seconds']:.0f} s)")
    return r


def _apply_rule(s: CtfRefineSettings, gain: float, held: dict | None) -> bool:
    """Whether the fitted optics are applied (s.optics_apply): heldout = the held-out gain is at least optics_min_z
    standard errors (and positive; never with z None: too few micrographs for the clustered error, optics.MIN_CLUSTERS);
    threshold = the in-sample gain is at least optics_min_gain_pct."""
    if s.optics_apply == "threshold":
        return gain * 100 >= s.optics_min_gain_pct
    if s.optics_apply != "heldout":
        raise ValueError(f"optics_apply {s.optics_apply!r}: heldout or threshold")
    if held is None or held.get("z") is None or held["gain_pct"] <= 0:
        return False
    if s.optics_heldout_test == "normal":
        return held["z"] >= s.optics_min_z
    if s.optics_heldout_test != "t":
        raise ValueError(f"optics_heldout_test {s.optics_heldout_test!r}: t or normal")
    from .optics import normal_p
    return held.get("p") is not None and held["p"] <= normal_p(s.optics_min_z)


# The coarse-band guard: optics fitted in a band that ends far coarser than where they act are reported, not applied.
# A term of radial order n fitted up to the band's fine end res_hi is applied at every finer resolution, where its
# phase (and the error of its fit) grows as (res_hi / d)^n. The odd and even aberrations act at high resolution: a beam
# tilt of 0.1-1 mrad (300 kV, Cs 2.7 mm) is a coma phase of 0.24-2.4 rad at 3 A and 27 x less at 9 A, so a fit that
# ends at 9 A or coarser has measured something else (a start of 12.9 A, band 20-12.9 A, passed its held-out test at
# z 15.8 with a large odd phase and took the map-model FSC at 3.7-3.2 A from 0.072 to 0.000; RELION's CtfRefine on the
# same start did the same: records/benchmarks/ctfrefine-vs-others.md, case H5). Refused when (res_hi / OPTICS_ACT_A)^n
# exceeds OPTICS_MAX_GROWTH for any family that would be applied: band ends of 9 A for coma / trefoil (order 3), 5.8 A
# with odd_zernike 5, 6.8 / 5.2 A for the even families (order 4 / 6), 15.6 A for the magnification (order 2: its CTF
# error is the defocus term's 2 x anisotropy).
OPTICS_ACT_A = 3.0
OPTICS_MAX_GROWTH = 27.0


def coarse_band(res_hi: float, s: CtfRefineSettings, odd: list, even: list, mag: bool, odd_n: int = 0,
                even_n: int = 0) -> dict | None:
    """The coarse-band guard (OPTICS_ACT_A, OPTICS_MAX_GROWTH): None when the band's fine end res_hi (A) is fine enough
    for every family that would be applied (odd / even: the fitted families applied, mag: the magnification), else a
    record: res_hi_a, act_a, max_growth, growth per family, the families refused and the band end each would need
    (rounded down to 0.1 A: a band ending there passes). odd_n / even_n: the radial orders of the fitted coefficient
    vectors when higher than the settings' (an even phase carried from an earlier job's 6th-order fit is refitted at
    its length: optics.pad_coef does not truncate)."""
    no, ne = max(int(s.odd_zernike), int(odd_n or 0)), max(int(s.even_zernike), int(even_n or 0))
    orders = {**{f: no for f in odd}, **{f: ne for f in even}, **({"mag": 2} if mag else {})}
    growth = {f: (float(res_hi) / OPTICS_ACT_A) ** n for f, n in orders.items()}
    refused = [f for f, g in growth.items() if g > OPTICS_MAX_GROWTH]
    if not refused:
        return None
    need = {f: math.floor(10 * OPTICS_ACT_A * OPTICS_MAX_GROWTH ** (1 / orders[f]) + 1e-6) / 10 for f in refused}
    return dict(res_hi_a=round(float(res_hi), 2), act_a=OPTICS_ACT_A, max_growth=OPTICS_MAX_GROWTH,
                growth={f: round(g, 1) for f, g in growth.items()}, refused=refused, band_end_needed_a=need)


def coarse_band_text(g: dict) -> str:
    """The guard's log line / summary warning: what was done and what the user can do."""
    need = min(g["band_end_needed_a"].values())
    return (f"the fit band ends at {g['res_hi_a']:g} A, too coarse for the optics fitted "
            f"({', '.join(g['refused'])}), which act at finer resolutions: they are reported and the images are not "
            f"corrected; refine the map to {need:g} A or finer before fitting them")


def _rule_text(s: CtfRefineSettings, gain: float, held: dict | None, corrected: bool) -> str:
    if s.optics_apply == "threshold":
        return (f"the optics raise the fit by {gain * 100:.3f}% ({'>=' if corrected else '<'} "
                f"{s.optics_min_gain_pct:g}%, optics_apply threshold)")
    if held is None:
        return f"the optics raise the fit by {gain * 100:.3f}%; too few particles in a half set to test them held out"
    if held.get("z") is None:
        return (f"the optics raise the fit by {gain * 100:.3f}%, held out {held['gain_pct']:+.4f}%; "
                f"{held.get('refused') or 'no held-out z'}: not applied (optics_apply heldout)")
    if s.optics_heldout_test == "t" and held.get("p") is not None:
        from .optics import normal_p
        return (f"the optics raise the fit by {gain * 100:.3f}%, held out {held['gain_pct']:+.4f}% at t "
                f"{held['t']:+.2f} on {held['df']} df, one-sided p {held['p']:.2g} ({'<=' if corrected else '>'} "
                f"{normal_p(s.optics_min_z):.2g}, the p of z {s.optics_min_z:g}; optics_apply heldout)")
    return (f"the optics raise the fit by {gain * 100:.3f}%, held out {held['gain_pct']:+.4f}% at z {held['z']:+.2f} "
            f"({'>=' if corrected else '<'} {s.optics_min_z:g}, optics_apply heldout)")


def _movie_groups(groups, mov):
    """The exposure group of each movie (np.unique order) from the particles' groups."""
    return [groups[i] for i in np.unique(mov, return_index=True)[1]]        # (each movie's first particle)


def _given_odd(ginfo: dict, optics, s_max: float):
    """The odd coefficients (per group, at s_max) of the beam tilt / odd Zernike values given with the groups (a RELION
    star's optics table), or None when no group has any."""
    from .optics import odd_from_relion
    odd = [odd_from_relion(o, optics, s_max) for o in ginfo["optics"]]
    return odd if any(o is not None for o in odd) else None


def ew_label(sg: float) -> str:
    from .ewald import label
    return label(sg)


def _ewald_sign(project: Project, s: CtfRefineSettings, rj, ex, rs: dict, log) -> tuple[float, str, bool]:
    """The `ewald` setting -> (sign of the fits' Ewald model, why, whether this job's own check must decide first):
    +1 / -1 as set; auto = the sign the refinement behind the poses reconstructed with (its summary "ewald" applied),
    else a CtfRefine behind the particles (ewald.from_lineage: its check's use_sign), else this job's check (when
    ewald_check is on; else flat)."""
    from . import ewald as ew
    m = ew.mode(s.ewald)
    if m in ("+1", "-1"):
        return ew.sign(m), f"{m} as set", False
    if m == "off":
        return 0.0, "ewald off", False
    if m == "both":
        raise ValueError("ewald: off, +1, -1 or auto for a CTF refinement (both is Refine3D's / Reconstruct's)")
    a = str((rs.get("ewald") or {}).get("applied") or "flat")
    if a in ("+1", "-1"):
        return ew.sign(a), f"{a}: the sign {rj.name} reconstructed with", False
    sg, why = ew.from_lineage(project, ex, log)
    if sg:
        return sg, why, False
    if s.ewald_check:
        return 0.0, "", True
    return 0.0, why + " (ewald_check off)", False


def _fit_optics(project, s: CtfRefineSettings, clf, mov, A, t, half, P0, vols, band, box_a, log, ginfo=None,
                ewald: float = 0.0):
    """The staged optics fit (optics.refine_optics) on up to s.optics_particles particles: odd aberrations per
    exposure group (ginfo: beamtilt.particle_groups; None: the movies' beam shifts), even ones, the magnification, the
    odd ones again. A beam tilt given with the groups starts the odd fit (given_tilt start) or is applied as it is
    (apply: no odd stage). Returns (fit, exposure group per particle, the relative score gain of what would be
    corrected: the odd phase and magnification of the settings, no even phase, (the report of every aberration, also
    those not fitted: measured but not applied; its phase maps), whether a given beam tilt was used, the held-out
    test of what would be applied: optics.heldout_gain, None if not run)."""
    import dataclasses
    from . import optics as op
    if ginfo is None:
        from .beamtilt import particle_groups
        ginfo = particle_groups(project, None, np.zeros(len(mov), np.int64), mov, "beam_shift", s.exposure_groups, log)
    groups = np.asarray(ginfo["group"], np.int64)
    if len(np.unique(groups)) > 1:
        log(f"[ctf] {len(np.unique(groups))} exposure groups from {ginfo['source']} "
            f"({', '.join(f'{nm}: {int(c)}' for nm, c in zip(ginfo['names'], np.bincount(groups, minlength=len(ginfo['names']))))} particles)")
    n = len(mov)
    sel = torch.as_tensor(np.sort(np.random.default_rng(0).choice(n, min(n, s.optics_particles), replace=False)))
    d = op.Particles(lambda r: clf._fetch(sel[r.cpu()], clf.dev, clf.bmax), A[sel.to(A.device)], t[sel.to(t.device)],
                     half[sel.to(half.device)], P0[sel.to(P0.device)], torch.as_tensor(groups[sel.numpy()]), vols, band,
                     box_a, dataclasses.replace(clf.optics, even_u4=()), batch=s.batch,    # (the fit holds the even phase)
                     ewald=ewald)
    d.log = log
    d.G = max(d.G, len(ginfo["names"]))              # (every group, also one the random subset missed)
    k_s, k_m = d.rows("score"), d.rows("mag")
    if k_m < s.batch:
        log(f"[optics] {k_s} particles a batch ({k_m} in the magnification stage) from the free GPU memory "
            f"(batch {s.batch} at most)")
    on_fly = s.optics_images == "on_the_fly"
    odd0 = None
    odd_f, even_f = s.odd_families(), s.even_families()
    if s.given_tilt in ("start", "apply") and (s.fit_tilt or s.given_tilt == "apply") and not s.reset_tilt:
        odd0 = _given_odd(ginfo, d.optics, d.s_max)
        if odd0 is not None:
            log(f"[ctf] beam tilt given with the groups ({ginfo['source']}): "
                + ("the fit's start" if s.given_tilt == "start" and s.fit_tilt else "applied as given"))
    apply_given = odd0 is not None and s.given_tilt == "apply"
    fit_odd = bool(odd_f) and not apply_given
    stages = (["odd"] if fit_odd else []) + (["even"] if even_f else []) + (["mag"] if s.fit_mag else [])
    if fit_odd and len(stages) > 1:
        stages.append("odd")
    # the even phase the particles' CTF already carries (an earlier on-the-fly CtfRefine) is the start, held unless the
    # even stage refits it (from zero: the whole even phase)
    # On the fly the even fit has no u^2 (defocus, astigmatism) terms: the defocus search after it refines each
    # particle's defocus with the even phase in its CTF. Beta-gal (CtfRefine on a Refine3D -> Refine3D): fitted with
    # them, their u^4 terms traded with the mean defocus (Cs error +0.05 mm) and the map got worse whether the u^2
    # terms were dropped or folded into every particle's defocus (2.976 A, mean FSC 4-2.95 A 0.4533, map-model 0.7442);
    # without them (Cs error -0.11 mm) 2.905 A / 0.4632 / 0.7500 against 2.917 A / 0.4561 / 0.7461 with no even phase
    fit_kw = dict(even_nuisance=not on_fly, even0=_even0(clf.optics, d.s_max), odd0=odd0, odd_n=s.odd_zernike,
                  even_n=s.even_zernike, free_odd=odd_f, free_even=even_f)
    fit = op.refine_optics(d, stages, log, **fit_kw)
    not_odd = [] if apply_given else [f for f in op.ODD_FAMILIES if f not in odd_f]

    def as_applied(f):                  # what will be applied: the odd phase, magnification and (on the fly) even phase
        a = op.OpticsFit(**{**f.to_json(), "even": ([0.0] * 3 + list(f.even[3:])) if on_fly else [0.0] * len(f.even)})
        a = op.masked(a, not_odd)
        if not s.fit_mag:
            a.mag = np.eye(2).tolist()
        return a
    applied = as_applied(fit)
    s0 = fit.score.get("start") or d.score(None)
    gain = d.score(applied) / max(s0, 1e-30) - 1
    held = None
    if odd_f or s.fit_mag or (even_f and on_fly) or apply_given:
        held = op.heldout_gain(d, stages, as_applied, cluster=mov[sel.numpy()], log=log, **fit_kw)
    measured = op.measure_all(d, fit, nuisance=not on_fly, free_odd=odd_f, free_even=even_f)
    if fit.to_json()["even"] != measured.to_json()["even"]:
        log(f"[optics] measured, not applied: Cs error {measured.cs_delta_mm:+.3f} mm, 4th-order astigmatism "
            f"{np.hypot(*measured.even[4:6]):.2f} rad, tetrafoil {np.hypot(*measured.even[6:8]):.2f} rad at "
            f"{1 / measured.s_max:.2f} A (fit_spherical / fit_astig4 / fit_tetrafoil apply them)")
    rep = op.aberration_report(d, measured, {}, fitted=fit)
    for g_, r_ in enumerate(rep["groups"]):           # the groups' names, and the beam tilt they came with
        r_["name"] = str(ginfo["names"][g_]) if g_ < len(ginfo["names"]) else str(g_ + 1)
        o_ = ginfo["optics"][g_] if g_ < len(ginfo["optics"]) else {}
        if o_.get("rlnBeamTiltX") is not None or o_.get("rlnBeamTiltY") is not None:
            # in this report's sign (the coma phase's): RELION's rlnBeamTiltX / Y have the other sign
            # (export.relion_odd_values)
            r_["given_tilt_mrad"] = [round(-float(o_.get("rlnBeamTiltX") or 0), 3),
                                     round(-float(o_.get("rlnBeamTiltY") or 0), 3)]
    return fit, groups, gain, (rep, op.phase_maps(d, measured)), odd0 is not None, held


def _even0(optics, s_max: float) -> list:
    """The even coefficients (optics.EVEN, and on for a 6th order) at s_max of the even phase a source's Optics
    carries (engine.ctf_2d's even_u4 at its own even_s_max: a u^n term scales as s_max^n)."""
    from .optics import u4_scale
    if not optics.even_u4:
        return [0.0] * 8
    return [0.0, 0.0, 0.0] + u4_scale(optics.even_u4, optics.even_s_max, s_max)


def _pending(project: Project, ex, reset=()) -> list:
    from .polish import pending_optics
    return pending_optics(project, ex, reset)


def _with_pending(project: Project, pend: list, fit, uid: np.ndarray, group: np.ndarray):
    """(the one correction = the pending optics, then fit; each row's group index into its odd terms)."""
    from .optics import compose
    from .polish import _groups_of
    if not pend:
        return fit, np.asarray(group, np.int64)
    return compose([f for _, f in pend] + [fit], [_groups_of(project, cj, uid) for cj, _ in pend] +
                   [np.asarray(group, np.int64)])


def _image_rows(allp, tab) -> np.ndarray:
    """The row of allp (a particle job's images) of each row of tab: the same particle, and the same symmetry copy where
    both hold copies (an expanded Subtract: one image per (uid, copy))."""
    au, tu = np.asarray(allp["uid"], np.int64), np.asarray(tab["uid"], np.int64)
    if "copy" in allp and "copy" in tab:
        import pandas as pd
        k = pd.MultiIndex.from_arrays([au, np.asarray(allp["copy"], np.int64)]).get_indexer(
            pd.MultiIndex.from_arrays([tu, np.asarray(tab["copy"], np.int64)]))
    else:
        o = np.argsort(au, kind="stable")
        k = o[np.searchsorted(au[o], tu).clip(0, len(o) - 1)]
        k = np.where(au[k] == tu, k, -1)
    if (k < 0).any():
        raise ValueError(f"{int((k < 0).sum()):,} particles have no image in the particle job")
    return k


def _write_corrected(project: Project, job, ex, tab, fit, group: np.ndarray, log, batch: int = 128) -> np.ndarray:
    """Every particle of the table, its image read from the refined particle job's stacks, corrected for the odd
    phase and the magnification (optics.correct_images; group: each row's index into fit.odd), into this job's
    stacks (one per movie, in table order). Returns the particles' slices in the new stacks."""
    from . import gpu
    from .optics import correct_images
    from .particlestore import job_format, read_rows, stack_path, write_stack
    dev = torch.device(gpu.default())
    copies = "copy" in tab and "copy" in project.table(ex, "particles").columns
    allp = project.particles(ex, ["uid", "slice"] + (["copy"] if copies else []))
    tu, tm = np.asarray(tab["uid"], np.int64), np.asarray(tab["movie"], np.int64)
    k = _image_rows(allp, tab)
    stack, sl = allp["stack"].to_numpy()[k], allp["slice"].to_numpy()[k].astype(np.int64)
    sign = allp["sign"].to_numpy(np.float32)[k] if "sign" in allp else np.ones(len(k), np.float32)   # (white written)
    apix = float(allp["apix"].iloc[0])
    box = int(allp["box"].iloc[0])
    box_a = box * apix
    dtype = ex.params.get("dtype", "float32")
    out = np.zeros(len(tu), np.uint32)
    t0 = time.perf_counter()
    # images a batch from the GPU memory left (the job's spectra are still there): correct_images holds ~10 real
    # images' worth per image at once (spectra, phase, moments); halved on an out-of-memory error (optics.batched)
    from .optics import batch_rows, batched
    rows_b = batch_rows(dev, 10 * box * box * 4, batch)
    from .jobs_sources import rows_by
    for m, rows in zip(*rows_by(tm)):
        imgs = read_rows(stack, sl, sign, rows, box, lambda st: scratch.local_path(project.abs(st)))

        def work(i, j):
            x = torch.as_tensor(imgs[i:j], device=dev)
            return i, j, correct_images(x, fit, box_a, torch.as_tensor(group[rows[i:j]])).cpu().numpy()

        def put(r):
            imgs[r[0]:r[1]] = r[2]
        rows_b = batched(len(rows), rows_b, work, put, log, " (corrected images)", tag="[ctf]")
        mv = project.movie(int(m))
        path = stack_path(job, mv)                  # (.mrcs, or .npy in the job's particle_format)
        write_stack(path, imgs, apix, job_format(job), dtype)
        with project._db() as c:
            c.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                      (job.id, int(m), "particles", project.rel(path), len(rows), box, apix, time.time()))
        out[rows] = np.arange(len(rows), dtype=np.uint32)
    log(f"[ctf] images corrected for the fitted optics: {len(tu):,} particles, {len(np.unique(tm))} stacks "
        f"({time.perf_counter() - t0:.0f} s)")
    return out


def _landscapes(job, uid, mov, ctr, grid, land, delta, plane, use, curv, at_edge, cc0, cc1, sh_arr, sh_info, halves,
                title_) -> dict:
    """Save the landscapes (ctflandscape.save), draw their figure, return ctflandscape.judge's numbers."""
    from . import ctflandscape as cl
    d = dict(uid=np.asarray(uid, np.int64), movie=np.asarray(mov, np.int32), x_a=ctr[:, 0].astype(np.float32),
             y_a=ctr[:, 1].astype(np.float32), offsets=np.asarray(grid, np.float32), scores=np.asarray(land, np.float16),
             delta=np.asarray(delta, np.float32), plane=np.asarray(plane, np.float32), use=np.asarray(use, np.float32),
             curv=np.asarray(curv, np.float32), at_edge=np.asarray(at_edge, bool), cc0=np.asarray(cc0, np.float32),
             cc1=np.asarray(cc1, np.float32))
    if sh_arr:
        d.update(noise_a=np.sqrt(sh_arr["noise"]).astype(np.float32), weight=sh_arr["weight"].astype(np.float32),
                 tau_a=np.float32(sh_info.get("tau_a", np.nan)))
    if halves is not None:
        d.update(da=halves[0].astype(np.float32), db=halves[1].astype(np.float32))
    cl.save(job, **d)
    j = cl.judge(d)
    cl.figure(job.out(cl.FIGURE), d, j, title_)
    return j


def _shrink(delta, plane, curv, at_edge, gap=None, n_bins: int = 10, arrays: dict | None = None):
    """Empirical Bayes: residual r = offset - plane = real variation (variance tau^2) + measurement noise. The noise
    variance of a particle is c / curvature (its score peak's sharpness), c calibrated by `gap`, the difference of
    the offsets from two halves of the band's pixels (ring blocks with a guard between them, _pixel_halves; the caller
    scales gap by the halves' share of the information so that var(gap) = 4 x the noise variance, as for two equal
    halves); tau^2 = what the residuals' robust variance holds beyond that noise, in bins of
    the curvature. Each offset is then plane + tau^2 / (tau^2 + noise) r: the plane when the variation is noise, the
    particle's own value when it is measured sharply. (The curvature alone, uncalibrated, put beta-gal's noise above
    its whole scatter - 42 vs 29 A - and every offset on the plane: 3.01 A vs 2.87 A with the particles' own.)"""
    ok = ~at_edge & (curv > 0)
    r = delta - plane
    x = 1.0 / np.maximum(curv, 1e-12)
    mad2 = lambda v: (1.4826 * np.median(np.abs(v - np.median(v)))) ** 2
    xs, vr, vn = [], [], []
    if ok.sum() >= 50 * n_bins:
        edges = np.quantile(x[ok], np.linspace(0, 1, n_bins + 1))
        for a, b in zip(edges[:-1], edges[1:]):
            sel = ok & (x >= a) & (x <= b)
            if sel.sum() >= 20:
                xs.append(float(np.median(x[sel])))
                vr.append(mad2(r[sel]))
                vn.append(mad2(gap[sel]) / 4 if gap is not None else np.nan)
    if len(xs) < 3:                                     # too few particles to tell: the plane
        noise, tau2 = np.full(len(r), np.inf), 0.0
    else:
        xs, vr, vn = np.array(xs), np.array(vr), np.array(vn)
        if gap is not None:                             # noise = c x, c from the split halves (least squares, origin)
            c = float(np.dot(xs, vn) / np.dot(xs, xs))
        else:                                           # uncalibrated: the residual variance's slope in x
            c = max(0.0, float(np.polyfit(xs, vr, 1)[0]))
        tau2 = float(max(0.0, np.median(vr - c * xs)))
        noise = c * x
    wgt = np.where(ok, tau2 / np.maximum(tau2 + noise, 1e-12), 0.0)
    out = plane + wgt * r
    if arrays is not None:                              # per particle: noise variance (A^2; inf: not measured) and weight
        arrays.update(noise=np.where(ok, noise, np.inf), weight=wgt)
    return out, dict(tau_a=round(float(np.sqrt(tau2)), 1),
                     noise_median_a=round(float(np.sqrt(np.median(noise[ok]))) if ok.any() and np.isfinite(noise).all() else 0.0, 1),
                     weight_median=round(float(np.median(wgt[ok])) if ok.any() else 0.0, 3),
                     calibrated=gap is not None)


def _aberrations_figure(path, maps, rep, title_):
    from .plotstyle import themed_report
    themed_report(_draw_aberrations, path, maps, rep, title_)


def _draw_aberrations(path, maps, rep, title_):
    """The measured phases over the detector's frequency plane beside the fit (as RELION plots them); with
    several exposure groups their beam tilts."""
    from .plotstyle import T, grid_y, plt, title
    groups = rep["groups"]
    many = len(groups) > 1
    fig, ax = plt.subplots(2, 3 if many else 2, figsize=(14 if many else 10.5, 7))
    fig.subplots_adjust(left=0.08, right=0.9 if not many else 0.97, top=0.86, bottom=0.08, wspace=0.28, hspace=0.3)
    s = maps["s_max"]
    odd_name = f"Odd phase (group {maps['group'] + 1})" if many else "Odd phase"
    for row, (a_, b_, name) in enumerate((("odd", "odd_fit", odd_name), ("even", "even_fit", "Even phase"))):
        fit_ = maps[b_]
        v = float(np.clip(1.5 * np.nanpercentile(np.abs(fit_), 99), 0.3, np.pi))
        for col, (im, lab) in enumerate(((maps[a_], "measured"), (fit_, "fit"))):
            q = ax[row, col]
            h = q.imshow(im, origin="lower", cmap=T.diverging_cmap, vmin=-v, vmax=v, extent=(-s, s, -s, s))
            q.set(xlabel="sx (1/Å)", ylabel="sy (1/Å)", title=f"{name}, {lab}")
        fig.colorbar(h, ax=ax[row, :2].tolist(), shrink=0.85, label="phase (rad)")
    if many and all(g["tilt_x_mrad"] is not None for g in groups):      # (None: Cs = 0, no beam tilt in mrad)
        q = ax[0, 2]
        q.scatter([g["tilt_x_mrad"] for g in groups], [g["tilt_y_mrad"] for g in groups],
                  s=[12 + 60 * g["particles"] / max(x["particles"] for x in groups) for g in groups], color=T.series[0])
        q.axhline(0, color=T.ink3, lw=1, ls="--")
        q.axvline(0, color=T.ink3, lw=1, ls="--")
        q.set(xlabel="beam tilt x (mrad)", ylabel="beam tilt y (mrad)", title="Beam tilt per exposure group")
        grid_y(q)
        ax[1, 2].axis("off")
    elif many:
        ax[0, 2].axis("off")
        ax[1, 2].axis("off")
    title(fig, "Aberrations", title_)
    fig.savefig(path)
    plt.close(fig)


def _figure(path, use, delta, plane, mov, per, gain, title_):
    from .plotstyle import themed_report
    themed_report(_draw, path, use, delta, plane, mov, per, gain, title_)


def _draw(path, use, delta, plane, mov, per, gain, title_):
    from .plotstyle import T, grid_y, note, plt, title
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.78, bottom=0.14, wspace=0.3)
    a = ax[0]
    lim = float(np.percentile(np.abs(delta), 99)) * 1.1 + 10
    a.hist(np.clip(delta, -lim, lim), bins=80, color=T.series[0])
    a.axvline(0, color=T.ink3, lw=1, ls="--")
    a.set(xlabel="defocus offset from the micrograph's (Å)", ylabel="particles", title="Per-particle offsets")
    note(a, f"median {np.median(delta):+.0f} Å\n|offset| median {np.median(np.abs(delta)):.0f} Å", "upper right")
    grid_y(a)
    a = ax[1]
    from .jobs_sources import rows_by
    ms, on = rows_by(mov)
    for i, m in enumerate(ms):
        d = delta[on[i]]
        lo, med, hi = np.percentile(d, [25, 50, 75])
        a.plot([i, i], [lo, hi], color=T.series[0], lw=3, alpha=0.6)
        a.plot([i], [med], "o", color=T.series[0], ms=5)
    a.axhline(0, color=T.ink3, lw=1, ls="--")
    a.set(xlabel="micrograph", ylabel="offset (Å)", title="Per micrograph (median, 25-75 %)")
    grid_y(a)
    a = ax[2]
    a.plot(plane, delta, "o", ms=1.5, color=T.series[0], alpha=0.4)
    v = np.percentile(np.r_[plane, delta], [1, 99])
    a.plot(v, v, color=T.ink3, lw=1, ls="--")
    a.set(xlim=v, ylim=v, xlabel="micrograph plane fit (Å)", ylabel="per-particle offset (Å)",
          title="Per-particle vs plane (ice tilt)")
    if per:
        note(a, f"scatter about plane {np.median([p['scatter_a'] for p in per]):.0f} Å (median)\n"
                f"{(gain > 0).mean() * 100:.0f}% fit better at their own searched defocus", "upper left")
    title(fig, "Per-particle defocus refinement", title_)
    fig.savefig(path)
    plt.close(fig)
