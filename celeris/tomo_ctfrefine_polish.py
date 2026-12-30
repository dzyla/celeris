# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-tilt corrections from a subtomogram refinement (celeris.tomo_ctfrefine), TomoPolish: a shift per tilt, or an
image warp per tilt (tomo_warp) and per-particle motion (tomo_motion), each half set on its own particles. Moved from
celeris/tomo_ctfrefine.py (pure move); celeris.tomo_ctfrefine re-exports every name.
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
from .clock import since
from .engine import ctf_2d, freqs, release_cache
from .jobspec import settings_of
from .project import logged
from .tomo_ctfrefine_core import (ctf_band, _make, _noise, _save, _setup, fit_limit, half_indicator, NO_SCRATCH, parabola,
    per_tilt, start_shifts, tilt_particles)


# ------------------------------------------------------------------------------------------------ shifts
@dataclass
class TomoPolishSettings:
    UNSUPPORTED: ClassVar[dict] = {"scratch": NO_SCRATCH}   # (it never took effect)
    VERSION: ClassVar[int] = 4          # 2: warp_grid, warp_halves, warp_reference (older jobs: square grids up to
                                        # max_grid, one field per tilt from both half sets, own half maps); 3: motion
                                        # on by default (jobs made before: off); 4: confirm_shifts keeps what a random
                                        # split of each tilt's particles confirms (before: the half sets)
    scratch: str = "auto"               # not used: the job reads the tilt-series images, not particle stacks, so
                                        # nothing is copied to the scratch disk (values other than auto are refused)
    max_shift_a: float = 20.0           # largest per-tilt shift correction looked for (Å)
    confirm_shifts: bool = False        # apply only the tilts whose shift / warp a random split of their particles
                                        # confirms (fitted on one half, the other gains against no shift, both ways;
                                        # random_split_rule); the others keep their input shift and warp. Off: every
                                        # fitted tilt's correction is applied. The half-set test is run and recorded
                                        # either way (polish_confirmed). Off by default: at fixed poses applying every
                                        # fitted tilt was best - EMPIAR-13735 second round mean FSC 9-7 Å 0.334 all,
                                        # 0.328 random-split-confirmed (144 of 308), 0.326 half-set-confirmed (45);
                                        # refined 0.384 / 0.341 / 0.338; EMPIAR-10164 refined 4.5-3.5 Å 0.169 / 0.167
                                        # / 0.151 (76 / 3 of 85 confirmed)
    max_res_a: float = 0.0              # finest resolution used (Å; 0: the refinement's)
    min_res_a: float = 40.0             # coarsest resolution used (Å)
    bin: float = 0.0                    # binning of the tilt images for the fit (0: the extraction's)
    box: int = 0                        # box (binned pixels) the particles are cut in (0: the extraction's)
    min_particles: int = 20             # tilts seen by fewer particles keep their values
    max_grid: int = 1                   # image warp: up to an n x n control grid per tilt (2, 3: a smooth shift field
                                        # over the tilt image, a finer grid kept only where held-out particles gain);
                                        # 1: one shift per tilt
    warp_sigma_a: float = 10.0          # image warp: prior on the control values' spread about the tilt's shift (Å)
    warp_grid: str = ""                 # image warp up to a finer, non-square grid: the largest as "NX x NY" nodes
                                        # along the tilt image's x / y (at most 8 x 8; M's per-tilt GridMovement is
                                        # 6 x 4 on 4 k x 6 k images) or "auto" (6 nodes along the image's longer side,
                                        # the other in proportion); the ladder 1, 2 x 2, ... up to it (tomo_warp.
                                        # grid_ladder) is fitted rung by rung and each tilt keeps the grid its held-out
                                        # particles gain most on. "": square grids up to max_grid, stopping at the first
                                        # that does not gain (as before)
    warp_halves: bool = False           # image warp per half set: each half set's field (and volume warp) fitted from
                                        # its own particles alone, so the half maps share no alignment parameter (gold
                                        # standard; off: one field per tilt from both half sets together, each particle
                                        # against its own half map). The fields go to the job's per-image positions
                                        # (ishifts/), which a TomoExtract with tilts = this job applies only with
                                        # local_shifts on and picks = this job's stacks, or a later refinement of
                                        # particles extracted at them (carried shifts; else it warns and cuts at the
                                        # input alignment); the tilt series' shifts and warp stay its input's, so
                                        # a tomogram from it has no new field. The noise spectrum per shell is the
                                        # tilt's (both half sets: a shared 1D scale, not refined per half).
                                        # Not with tilt_rotation or joint_defocus (one value per tilt)
    warp_reference: str = "own"         # image warp: the map each particle's image is compared with - "own": its
                                        # own half map (it holds the particle's own noise: a small pull towards the
                                        # positions it was cut at); "other": the other half map, registered onto it
                                        # by a translation (no self term, but NOT gold standard: each half's
                                        # positions then depend on the other half's map, so the next refinement's
                                        # half maps are not independent and its FSC is optimistic; summary
                                        # image_field.halves_independent false). Refused with motion / volume_warp.
                                        # With it every tilt goes through the warp fit, so max_grid 1 fits each
                                        # tilt's shift by fit_field (peak, then L-BFGS) instead of the plain
                                        # cross-correlation peak
    holdout: float = 0.2                # image warp: share of each half set's particles held out to choose the grid
    tilt_rotation: bool = False         # per tilt a small rotation of its matrix (A_t <- R(w) A_t: tilt angle, x tilt,
                                        # tilt axis) fitted with the field, kept where the held-out particles gain;
                                        # it moves particles by their depth, which no image warp can (written to the
                                        # tilt series' x_tilt / y_tilt / z_rot). Off: mixed on map-model FSC.
                                        # EMPIAR-11983 70S (12,703, bin 1, after CtfRefine, then RefineX; 7K00):
                                        # 4.577 -> 4.554 Å, mean map-model 8-6 / 6-5 / 5-4.5 Å 0.3999 / 0.2639 /
                                        # 0.1717 -> 0.4018 / 0.2671 / 0.1748 (kept on 562 of 780 tilts at bin 2,
                                        # rms 0.14 / 0.17 / 0.06 deg about x / y / z); HIV CA (RELION tutorial,
                                        # its 8,682 particles and mask): 3.279 -> 3.273 Å, half-map FSC 4.5-3.5
                                        # 0.571 -> 0.579, but map-model 4.5-3.5 0.5348 -> 0.5322, 6-4 0.6966 -> 0.6936
    rotation_sigma_deg: float = 0.5    # tilt rotation: prior sd of each rotation component (deg)
    local_shifts: bool = True           # particles cut at the refinement's per-image shifts too (its local motion)
    motion: bool = True                 # per-particle motion (tomo_motion): each particle's 3D trajectory over the
                                        # dose-ordered tilts, velocities under a Gaussian prior correlated between
                                        # neighbours (Zivanov et al. 2019, 2022), fitted after the tilts' shifts / warp;
                                        # TomoExtract (tilts = this job, picks = the refinement) cuts at the new positions;
                                        # nothing moves when held-out tilts do not gain (z < 3). On by default since
                                        # settings version 3: it gained on both test sets and lost on neither - HIV CA
                                        # (EMPIAR-10164, 8,997 particles, round 5, relion_postprocess in RELION's mask)
                                        # 3.327 -> 3.302 Å, mean FSC 4.5-3.5 Å 0.580 -> 0.592 (map-model 0.5410 ->
                                        # 0.5378); 20,795 particles at fixed poses +0.006 in 4.5-3.5 Å, refined 3.385 ->
                                        # 3.373 Å; EMPIAR-13735 ribosomes (11,716) 7.28 -> 6.82 Å, mean FSC 12-9 Å 0.533
                                        # -> 0.582, against EMD-5592 9.65 -> 9.32 Å. Cost ~140 s per job on HIV CA
    motion_sigma_vel: float = 0.0       # motion: prior sd of a particle's velocity (Å per e/Å^2 of dose); 0: chosen by
                                        # held-out tilts (every second tilt in dose order left out of the fit)
    motion_sigma_div_a: float = 0.0     # motion: distance (Å) over which neighbours' velocities correlate (kernel
                                        # exp(-d / s)); 0: chosen by held-out tilts. Both this and motion_sigma_vel
                                        # given: used as given, whatever the held-out tilts say (their gain reported)
    motion_sigma_acc: float = 0.0       # motion: prior sd of a velocity's change from one tilt to the next (Å per
                                        # e/Å^2); 0: chosen by held-out tilts (none, 2 or 0.5 x the velocity's)
    motion_range_a: float = 6.0         # motion and volume warp: largest displacement of a particle in a tilt from its
                                        # start (Å; the correlation surfaces' range)
    volume_warp: str = ""               # a deformation of each tilt series' sample over the exposure that all its
                                        # particles share (M's volume warp, tomo_volwarp): a smooth 3D field on an
                                        # nx x ny x nz grid over the particles x nt nodes over the dose, without the
                                        # parts a tilt's shift or angles hold (the rotation of the whole sample is
                                        # removed also with tilt_rotation off), one per series and half set (a block),
                                        # after the tilts' shifts / warp. "auto": grids up to 5x5x3x6 tried on 80 % of
                                        # each block's particles; each block keeps the grid its other 20 % gain most on
                                        # among those gaining by >= 3 standard errors, else none; blocks of < 50
                                        # particles none; a grid such as "4x4x3x5": the ladder up to it; "" off.
                                        # Positions per image in ishifts/ (TomoExtract with tilts = this job cuts
                                        # there; none written when no block keeps a field and motion is off); with
                                        # motion, the particles' tracks are fitted on top of the field
    volume_warp_sigma_a: float = 5.0    # volume warp: prior sd of the field's control values (Å)
    frame_motion: bool = False          # motion within each tilt (tomo_frames; Warp/M's tilt-movie alignment): every
                                        # tilt movie read and aligned again as its TomoMotionCtf job did, its frames
                                        # fitted against the half maps - one shift per frame, or with a field over the
                                        # image and frames (frame_grid x frame_grid x 3) - the model held-out
                                        # particles gain on kept, and the tilt image summed again into this job (its
                                        # tilt series names them: TomoExtract with tilts = this job cuts from them);
                                        # the per-tilt shifts / warp are then fitted on the new images
    frame_grid: int = 3                 # frame motion: spatial control grid of the field (1: per-frame shifts only)
    frame_sigma_a: float = 2.0          # frame motion: prior sd of the field's control values (Å)
    frame_range_a: float = 5.0          # frame motion: largest frame displacement looked for (Å)
    motion_job: int = 0                 # frame motion: the TomoMotionCtf job that made the tilt images from their
                                        # movies; 0: found up the inputs, else the project's TomoMotionCtf job with
                                        # the same tilt-image files (tilt images imported from a RELION star of it)
    joint_defocus: bool = False         # per tilt a defocus change fitted together with the shift / warp (and tilt
                                        # rotation) on the same particles (Warp/M's joint fit; TomoCtfRefine fits it
                                        # alone), kept where held-out particles gain; written to the tilt series' CTF
    defocus_sigma_a: float = 200.0      # joint defocus: prior sd of the change (Å)
    gpus: str = "auto"                  # "auto": one free GPU; "any:n" / "all" / "0,2": the tilt series shared among
                                        # them for the per-tilt shifts (each GPU its own half-map references; the
                                        # same shifts); the image warp / motion (max_grid >= 2, motion) on one GPU

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        for key, old in (("warp_grid", ""), ("warp_halves", False), ("warp_reference", "own")):   # as they ran
            p.setdefault(key, old)
        if from_version < 3:                    # made when motion was off by default (or did not exist): as it ran
            p.setdefault("motion", False)
        return p


WARP_REFERENCES = ("own", "other")


def warp_ladder_of(s) -> bool:
    """Whether a TomoPolish fits the warp_grid ladder (or square grids up to max_grid)."""
    return bool(str(getattr(s, "warp_grid", "") or "").strip())


def random_split_rule(job, s) -> bool:
    """Whether a TomoPolish with confirm_shifts keeps the tilts a random split of their particles confirms (settings
    version 4 on) rather than the half sets (jobs made before: as they ran). The half sets lie in different parts of
    each tilt image, so they fail a correction that varies over it: at fixed poses, EMPIAR-13735 first round mean FSC
    9-7 Å 0.265 all applied, 0.226 half-set-confirmed only, 0.264 random-split-confirmed only; EMPIAR-10164 mean
    6-4.5 Å 0.394 / 0.388 / 0.395. Not for warp_halves (each half set's own field: its held-out test)."""
    return bool(s.confirm_shifts) and not bool(getattr(s, "warp_halves", False)) and \
        int(job.params.get("settings_version", 1)) >= 4


def _confirm_summary(job, fitted, confirmed, why_not, half_gain, only, log=print, halves: bool = False,
                     applied=None, mixed_gain=None, warp: bool = False, random_split: bool = False) -> dict:
    """TomoPolish's summary keys for the half-set confirmation of the tilts' shifts (tomo_warp.confirm_shift):
    tilts_shifted (applied: the confirmed ones with confirm_shifts, else every fitted one; `applied` given: those -
    warp_halves counts a tilt where either half set keeps its field), shift_not_confirmed,
    shift_not_confirmed_why {no_gain, halves}, half_gain_median (the smaller of a tilt's two gains, nats); warnings:
    the tilts that kept their input shift (confirm_shifts), and a round whose shifts most tilts do not confirm
    (> CONFIRM_WEAK_SHARE of them, median half gain <= 0: the per-tilt test cannot show these corrections, which is
    not evidence that they are noise - on EMPIAR-13735 a second round with 262 of 308 tilts unconfirmed and a median
    gain of -17 nats still raised the map's FSC, against the half maps and against an independent map, over the same
    round with only the confirmed tilts applied; the warning says to compare the maps). mixed_gain (T,):
    the unconfirmed tilts' gain on a random split of the same particles (tomo_warp.mixed_split; NaN: confirmed, or
    not run) - summary mixed_split_confirmed (unconfirmed tilts whose shift that split confirms) and
    mixed_gain_median. The half sets are split by position or object, so they lie in different parts of the image:
    where most unconfirmed tilts pass on the random split, the half sets disagree because the displacement varies
    over the image, and the warning says that instead; it suggests a warp grid only to a job without one."""
    no = fitted & ~confirmed
    why = {k: int((no & (why_not == k)).sum()) for k in ("no_gain", "halves")}
    hg = half_gain[fitted & np.isfinite(half_gain)]
    med = float(np.median(hg)) if hg.size else float("nan")
    out = dict(tilts_shifted=int((applied if applied is not None else confirmed if only else fitted).sum()), shift_not_confirmed=int(no.sum()),
               shift_not_confirmed_why=why, half_gain_median=round(med, 3) if hg.size else None,
               confirm_shifts=bool(only))
    warns = []
    if only and no.any() and halves:
        warns.append(f"{int(no.sum())} of {int(fitted.sum())} tilts: a half set's field did not gain on its own "
                     f"held-out particles and was left out for that half set ({why['no_gain']} tilts"
                     + (f"; {why['halves']} with a half set of too few particles" if why["halves"] else "") + ")")
    elif only and random_split and applied is not None and (fitted & ~applied).any():
        n_kept = int((fitted & ~applied).sum())
        warns.append(f"{n_kept} of {int(fitted.sum())} tilts kept their input shift (and warp): fitted on a random "
                     f"half of the tilt's particles, the other half did not gain against no shift")
    elif only and no.any() and not random_split:
        warns.append(f"{int(no.sum())} of {int(fitted.sum())} tilts kept their input shift (and warp): fitted on one "
                     f"half set, the other half set did not gain against no shift ({why['no_gain']} tilts"
                     + (f"; {why['halves']} seen by one half set alone" if why["halves"] else "") + ")")
    varies = False
    if mixed_gain is not None and no.any():
        mg = np.asarray(mixed_gain, np.float64)[no]
        mg = mg[np.isfinite(mg)]
        if mg.size:
            out["mixed_split_confirmed"] = int((mg > 0).sum())
            out["mixed_gain_median"] = round(float(np.median(mg)), 3)
            varies = (mg > 0).sum() > CONFIRM_WEAK_SHARE * no.sum()
    if not halves and fitted.any() and no.sum() > CONFIRM_WEAK_SHARE * fitted.sum() and not med > 0 and varies:
        warns.append(f"this Polish round's shifts are not confirmed by the half sets in {int(no.sum())} of "
                     f"{int(fitted.sum())} tilts (median half-set gain {med:.2f} nats), but a random split of the "
                     f"same particles confirms {out['mixed_split_confirmed']} of them (median gain "
                     f"{out['mixed_gain_median']:.2f} nats): the half sets lie in different parts of the tilt image "
                     f"and want different shifts there - the displacement varies over the image"
                     + ("" if warp else " (a warp grid, max_grid >= 2, can follow it)")
                     + "; confirm_shifts would leave these shifts out")
    elif not halves and fitted.any() and no.sum() > CONFIRM_WEAK_SHARE * fitted.sum() and not med > 0:
        warns.append(f"this Polish round's shifts are not confirmed by the half sets in {int(no.sum())} of "
                     f"{int(fitted.sum())} tilts (median half-set gain {med:.2f} nats): a correction this small is "
                     f"beyond what one tilt's particles can confirm, which does not make it noise (applied together, "
                     f"such corrections can still improve the map); compare the map from this job with the map "
                     f"before it to see whether the round helped")
    for w in warns:
        log(f"[{job.name}] warning: {w}")
    if warns:
        out["warnings"] = warns
    return out


CONFIRM_WEAK_SHARE = 0.5        # share of fitted tilts not confirmed above which (median half gain <= 0) a round warns


def tomo_polish_job(project, stacks, tilts, s: TomoPolishSettings, label: str = ""):
    from .tomo_warp import MAX_GRID
    from .jobspec import refuse
    if int(s.max_grid) > MAX_GRID:                  # (TomoPolish fits at most MAX_GRID x MAX_GRID; the columns hold
                                                    # up to tomo_warp.MAX_NODES per axis, an import's finer grids)
        refuse(f"max_grid {s.max_grid}: at most {MAX_GRID} (a {MAX_GRID} x {MAX_GRID} control grid per tilt)")
    from .tomo_volwarp import parse_grid
    try:
        parse_grid(s.volume_warp)
    except ValueError as e:
        refuse(str(e))
    check_warp_settings(s, refuse)
    return _make(project, "TomoPolish", stacks, tilts, s, label)


def check_warp_settings(s, refuse) -> None:
    """warp_grid parses ("" / "auto" / "NX x NY" within tomo_warp.MAX_NODES), warp_reference is own / other and other
    is not asked with motion / volume_warp (fitted against the other half's map: halves no longer independent), and
    warp_halves is not asked with a per-tilt value fitted from both half sets (tilt_rotation, joint_defocus)."""
    from .tomo_warp import parse_dims
    g = str(getattr(s, "warp_grid", "") or "").strip()
    if g and g.lower() != "auto":
        try:
            parse_dims(g)
        except ValueError as e:
            refuse(f"warp_grid: {e}")
    if getattr(s, "warp_reference", "own") not in WARP_REFERENCES:
        refuse(f"warp_reference {s.warp_reference!r}: one of {', '.join(WARP_REFERENCES)}")
    from .tomo_warp import _volume_warp_on
    if getattr(s, "warp_reference", "own") == "other" and (s.motion or _volume_warp_on(s.volume_warp)):
        refuse("warp_reference other compares each particle with the other half map: per-particle motion and the "
               "volume warp would then be fitted against the other half set's data, and the next refinement's half "
               "maps would not be independent - run motion / volume_warp with warp_reference own, or turn motion "
               "(on by default) and volume_warp off")
    if getattr(s, "warp_halves", False) and (s.tilt_rotation or s.joint_defocus):
        refuse("warp_halves fits a field per half set; tilt_rotation and joint_defocus change the tilt itself (one "
               "value for both half sets): run them in a TomoPolish of their own")


@logged
def run_tomo_polish(project, job, log=print) -> dict:
    from .tomo_extract import dose_weight
    job = project.job(job)
    s = settings_of(job, TomoPolishSettings)
    t0 = time.time()
    S, rj, refs, band, box, bin_, box_a, hi, base, dev, fsc = _setup(project, job, s, log=log)
    fy, fx = freqs(box, dev)
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shb = torch.round(kk[band]).long()
    ns = int(shb.max()) + 1
    bh = box // 2 + 1
    T = len(base.tilts["ts"])
    apix_b = box_a / box
    r_ = np.arange(box) - box // 2
    win = np.sqrt(r_[:, None] ** 2 + r_[None, :] ** 2) <= max(1.0, s.max_shift_a / apix_b)
    shift = np.zeros((T, 2))
    fitted = np.zeros(T, bool)
    fsumm, images = None, None
    if s.frame_motion:                                           # the tilt images summed again first (tomo_frames)
        from .tomo_frames import polish_frames
        fsumm = polish_frames(project, job, s, S, refs, band, box, bin_, box_a, hi, base, dev, fsc, log=log)
        images = base                                            # (its files: the new images where they changed)
    from .tomo_volwarp import parse_grid
    if s.max_grid >= 2 or s.motion or s.tilt_rotation or s.joint_defocus or parse_grid(s.volume_warp) is not None \
            or warp_ladder_of(s) or s.warp_halves or s.warp_reference != "own":
        return _polish_warp(project, job, s, S, refs, band, box, bin_, box_a, hi, base, dev, fsc, t0, log,
                            images=images, frames=fsumm)
    from . import tomo_warp as tw
    from .abinitio import half_plane_weight

    def make(d, bd):                                             # one GPU's frequency grids on its band
        fy_, fx_ = freqs(box, d)
        kk_ = torch.sqrt(fy_[:, None] ** 2 + fx_[None, :] ** 2)
        return dict(dev=d, band=bd, fy=fy_, fx=fx_, shb=torch.round(kk_[bd]).long(), kb=(kk_ / box_a)[bd],
                    bix=torch.nonzero(bd.reshape(-1)).squeeze(1), hw=half_plane_weight(fx_, bd),
                    kx=(fx_[None, :].expand(box, bh)[bd] / box_a), ky=(fy_[:, None].expand(box, bh)[bd] / box_a))

    def fit(c, r, x, mm, p, dose, info):                         # one tilt: the shift of its particles' peak
        d = c["dev"]
        isig = _noise(x, c["shb"], ns)
        op = S.optics_of(info["ts"])
        w = ctf_band(p, op, c["fy"], c["fx"], box_a, c["band"]) * \
            dose_weight(c["kb"], torch.tensor([dose], device=d), op.voltage_kv)[0]
        G = torch.zeros(box * bh, dtype=torch.complex64, device=d)
        G[c["bix"]] = ((w * mm).conj() * x * isig).sum(0)           # conj(model) x: peaks at the particles' offset
        cc = torch.fft.irfft2(G.reshape(box, bh), s=(box, box))
        cc = torch.roll(cc, (box // 2, box // 2), (-2, -1)).cpu().numpy()
        cm = np.where(win, cc, -np.inf)
        iy, ix = np.unravel_index(int(np.argmax(cm)), cm.shape)
        sh_ = [(ix - box // 2 + parabola(cc[iy, :], ix)) * apix_b, (iy - box // 2 + parabola(cc[:, ix], iy)) * apix_b]
        # confirmed by the half sets: fitted on each half alone, the other half gains against no shift (tomo_warp)
        wm = w * mm
        tt = tw.TiltTerms(x.conj() * wm * isig * c["hw"], (wm.abs() ** 2 * isig * c["hw"]).sum(1), c["kx"], c["ky"],
                          info["xy"], info["shape"])
        ok, hg, why = tw.confirm_shift(tt, half_indicator(np.asarray(S.half[info["seen"]])), 1, 10.0, s.max_shift_a)
        ok_m, mg = ok, []
        if not ok or rand_split:                                 # (the control on a split not tied to position)
            ok_m, mg, _ = tw.confirm_shift(tt, tw.mixed_split(len(info["xy"])), 1, 10.0, s.max_shift_a)
        return dict(shift=sh_, confirmed=ok, why=why, half_gains=hg, mixed_gains=mg,
                    applied=bool(ok_m if rand_split else ok))
    rand_split = random_split_rule(job, s)
    confirmed = np.zeros(T, bool)
    applied_c = np.zeros(T, bool)
    why_not = np.full(T, "", dtype=object)
    half_gain = np.full(T, np.nan)
    mixed_gain = np.full(T, np.nan)
    for r, v in per_tilt(project, job, s, S, rj, refs, band, box, bin_, box_a, dev, make, fit, log,
                         local_shifts=s.local_shifts, ctf_set=base, images=images).items():
        fitted[r] = True
        confirmed[r], why_not[r] = v["confirmed"], v["why"]
        half_gain[r] = min(v["half_gains"]) if v["half_gains"] else np.nan
        mixed_gain[r] = min(v["mixed_gains"]) if v.get("mixed_gains") else np.nan
        applied_c[r] = v["applied"]
        if v["applied"] or not s.confirm_shifts:                # else the tilt keeps its input shift
            shift[r] = v["shift"]
    base.set_column("x_shift_a", np.asarray(base.tilts["x_shift_a"], np.float64) + shift[:, 0])
    base.set_column("y_shift_a", np.asarray(base.tilts["y_shift_a"], np.float64) + shift[:, 1])
    base.set_column("polish_dx_a", shift[:, 0])
    base.set_column("polish_dy_a", shift[:, 1])
    base.set_column("polish_confirmed", confirmed.astype(np.int8), np.int8)
    base.set_column("polish_half_gain", half_gain)
    if rand_split:                                               # (confirm_shifts: the tilts it kept)
        base.set_column("polish_applied", applied_c.astype(np.int8), np.int8)
    relion_warns = _save(project, job, base, log=log)
    applied = applied_c if s.confirm_shifts else fitted
    mag = np.hypot(shift[:, 0], shift[:, 1])
    ts = np.asarray(base.tilts["ts"])

    per = []
    for k in np.unique(ts):
        sel = (ts == k) & applied
        per.append(dict(name=base.series[int(k)]["name"], tilts=int(((ts == k) & fitted).sum()), tilts_shifted=int(sel.sum()),
                        shift_median_a=round(float(np.median(mag[sel])), 2) if sel.any() else 0.0,
                        shift_max_a=round(float(mag[sel].max()), 2) if sel.any() else 0.0))
    try:
        from .plots_tomo_refine import tilt_fit_figure
        panels = [("x shift (Å)", shift[:, 0]), ("y shift (Å)", shift[:, 1])]
        if fsumm:
            panels.append(("frame motion rms (Å)", np.asarray(base.tilts["frame_rms_a"], np.float64)))
        tilt_fit_figure(job.out("polish.png"), base, fitted, panels, title=f"{job.name} · per-tilt shifts")
    except Exception as e:                                           # a figure never fails a job
        log(f"[{job.name}] figure: {e!r}")
    summ = dict(tilts_fitted=int(fitted.sum()), tilts=int(T), fit_res_a=round(hi, 2),
                shift_median_a=round(float(np.median(mag[applied])), 2) if applied.any() else 0.0,
                shift_p90_a=round(float(np.percentile(mag[applied], 90)), 2) if applied.any() else 0.0,
                series=per, seconds=round(time.time() - t0, 1), **({"frames": fsumm} if fsumm else {}),
                **_confirm_summary(job, fitted, confirmed, why_not, half_gain, s.confirm_shifts, log,
                                   applied=applied, mixed_gain=mixed_gain, random_split=rand_split))
    log(f"[{job.name}] {int(fitted.sum())} of {T} tilts, shifted {int(applied.sum())}, confirmed "
        f"{int(confirmed.sum())}: shift median "
        f"{summ['shift_median_a']:.2f} Å, 90 % {summ['shift_p90_a']:.2f} Å ({since(t0):.1f} s)")
    from .tomo_io import note_angles
    note_angles(summ, getattr(base, "angles_turned", None))
    for w in relion_warns:                                       # (logged by _save)
        summ.setdefault("warnings", []).append(w)
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


def _frames(src, series) -> tuple[np.ndarray, dict]:
    """Dose order of the tilts: frame index per tilt row of src (-1: not used) and {series: doses of its frames}."""
    frame_of = np.full(len(src.tilts["ts"]), -1, np.int64)
    doses = {}
    for ts in np.unique(series):
        rows = src.geometry(int(ts))[0]
        pre = np.asarray(src.tilts["pre_exposure"], np.float64)[rows]
        o = np.argsort(pre, kind="stable")
        frame_of[rows[o]] = np.arange(len(rows))
        doses[int(ts)] = pre[o]
    return frame_of, doses


def _image_field_summary(project, job, S, field, base_d, fitted, halves, other_ref, agree, cross_gain, log=print):
    """TomoPolish's summary key image_field - the field this job holds, so that it can be compared with another
    program's: rms (Å) about each tilt's mean of this job's field at the particles (`fitted_rms_a`), of the input
    tilt series' warp there (`base_rms_a`: an earlier TomoPolish's, an import's grids) and of their sum (`total_rms_a`:
    what the particles are cut with relative to the alignment's global geometry); where it is held (`held`: the tilt
    series' warp columns, or per image in ishifts/ with warp_halves); the reference (`reference`); with warp_halves the
    halves' agreement (`halves_r`: correlation of the two half sets' fields at every particle about each tilt's mean)
    and each half's field scored on the other half set's particles (`cross_gain_median`, nats; `cross_gain_positive`:
    share of tilts where both gain), each half's per-tilt mean shift (`half_shift_median_a`, median |mean| over tilts)
    and the rms difference of the two halves' per-tilt means (`half_mean_difference_rms_a`: a frame difference between
    the half maps shows here); with warp_halves the rms are about each (tilt, half set)'s mean, so a difference of
    the halves' means is not counted as field. `halves_independent`: whether the half sets' positions were fitted
    from their own data against their own half map only (warp_halves with warp_reference own) - false for a field
    shared by both half sets and for warp_reference other (each half's positions then depend on the other half's
    map: a refinement after it has no gold-standard FSC). The per-image values go to data/jNNN_image_field.npz (uid,
    tilt_uid, field, base, both (m, 2) Å; half)."""
    rows = np.asarray(S.tilt_row)
    used = np.isin(rows, np.flatnonzero(fitted))
    ih = np.asarray(S.half)[np.asarray(S.pid)] if halves else np.zeros(len(rows), np.int64)

    def about(d):
        o = d.copy()
        for r in np.unique(rows[used]):
            for h in np.unique(ih):
                k = (rows == r) & (ih == h)
                if k.any():
                    o[k] -= d[k].mean(0)
        return o[used]

    def rms(d):
        return round(float(np.sqrt((d ** 2).sum(1).mean())), 3) if len(d) else 0.0
    fc, bc = about(field), about(base_d)
    out = dict(held="per image (ishifts)" if halves else "tilt series (warp columns)",
               reference="other half map" if other_ref else "own half map", images=int(used.sum()),
               fitted_rms_a=rms(fc), base_rms_a=rms(bc), total_rms_a=rms(fc + bc),
               halves_independent=bool(halves and not other_ref))
    if halves:
        mh, dif = [[], []], []                                   # each half's per-tilt mean, their difference
        for r in np.unique(rows[used]):
            m2 = [field[(rows == r) & (ih == h)].mean(0) if ((rows == r) & (ih == h)).any() else None for h in (0, 1)]
            for h in (0, 1):
                if m2[h] is not None:
                    mh[h].append(m2[h])
            if m2[0] is not None and m2[1] is not None:
                dif.append(m2[0] - m2[1])
        dif = np.asarray(dif, np.float64).reshape(-1, 2)
        out["half_shift_median_a"] = [round(float(np.median(np.hypot(*np.asarray(m, np.float64).T))), 3)
                                      if len(m) else 0.0 for m in mh]
        out["half_mean_difference_rms_a"] = round(float(np.sqrt((dif ** 2).sum(1).mean())), 3) if len(dif) else 0.0
        out["halves_r"] = round(float(agree[0] / max(np.sqrt(agree[1]) * np.sqrt(agree[2]), 1e-30)), 3)
        cg = np.asarray(cross_gain, np.float64).reshape(-1, 2) if len(cross_gain) else np.zeros((0, 2))
        ok = np.isfinite(cg).all(1)
        out["cross_gain_median"] = round(float(np.median(cg[ok])), 2) if ok.any() else None
        out["cross_gain_positive"] = round(float(((cg[ok] > 0).all(1)).mean()), 3) if ok.any() else None
    try:
        np.savez_compressed(job.out("image_field.npz"), uid=S.img_uid.astype(np.int64),
                            tilt_uid=S.img_tilt_uid.astype(np.int64), field=field.astype(np.float32),
                            base=base_d.astype(np.float32), half=ih.astype(np.int8))
    except Exception as e:                                       # (a record: never fails the job)
        log(f"[{job.name}] image field file: {e!r}")
    log(f"[{job.name}] image field about each tilt's mean: this job's {out['fitted_rms_a']:.2f} Å rms, the input's "
        f"warp {out['base_rms_a']:.2f}, total {out['total_rms_a']:.2f} Å ({out['held']}; {out['reference']}"
        + ("" if out["halves_independent"] else "; half sets not independent") + ")"
        + (f"; half sets' fields agree r {out['halves_r']:.2f}, each on the other's particles median gain "
           f"{out['cross_gain_median']} nats" if halves else ""))
    return out


MIN_HALF_PARTICLES = 10    # warp_halves: a half set with fewer particles in a tilt keeps no field there


def _fit_halves(tt, holdout: np.ndarray, half: np.ndarray, max_grid: int, ladder, s) -> tuple:
    """TomoPolish warp_halves, one tilt: each half set's field fitted from its own particles alone (tomo_warp.fit_field
    on their rows of tt: its grid chosen by its own held-out particles; the per-shell noise weights in tt are the
    tilt's, from both half sets - a shared 1D spectrum, not a parameter of either field), then each scored on the OTHER half set's
    particles against no displacement (the log-likelihood gain with the fitting half's amplitude: the halves'
    confirmation, as confirm_shift). Returns (res: n / V half set 1's field, n2 / V2 half set 2's, gains (each
    rung's held-out gain, both halves listed), confirmed, why, half_gains; the displacements (n, 2) Å of each particle
    in its own half's field; the cross gains [half 1's field on half 2, half 2's on half 1] (nats); the sums
    (sum d1.d2, sum |d1|^2, sum |d2|^2) of the two fields evaluated at every particle about their means - the halves'
    agreement). confirmed / why: each half's field gains on its own held-out particles (why "halves" when a half set
    has fewer than MIN_HALF_PARTICLES particles in the tilt, or too few for a held-out set - fit_field's min_heldout -
    so that it is not tested, else "no_gain"); with confirm_shifts a half whose field does not keeps none - decided
    by that half's own particles only (the cross gains are a report, never a gate); kept: [half 1, half 2] whether
    each half's field is written. The held-out particles that chose the grid (the ladder's argmax) also confirm it,
    so the gate is selection-biased: on pure noise it passes more often than the plain path's half-set test (which
    scores on the other half set) - a weaker test than that one, not a gold-standard confirmation."""
    from . import tomo_warp as tw
    n_all = len(tt.xy)
    d = np.zeros((n_all, 2))
    fits, gains, cg, own_ok, small = [], {}, [], [], False
    zero = np.zeros((1, 2))
    for h in (0, 1):
        k = np.flatnonzero(half == h)
        if len(k) < MIN_HALF_PARTICLES:
            fits.append((1, zero.copy(), 0.0))
            own_ok.append(False)
            small = True
            continue
        kt = torch.as_tensor(k, device=tt.G.device)
        sub = tw_terms(tt, kt, k)
        r_ = tw_fit(sub, holdout[k], max_grid, s, ladder)
        fits.append((r_["n"], r_["V"], r_["a"]))
        if not r_["gains"]:                                      # (too few for a held-out set: not tested)
            small = True
        own_ok.append(bool(r_["gains"].get(r_["n"], 0.0) > 0))   # its own held-out particles gain with it
        for n, gn in r_["gains"].items():
            gains.setdefault(n, []).append(gn)
    ev = [tw.evaluate((n, V), tt.xy, tt.shape) for n, V, _ in fits]
    for h in (0, 1):
        other = half != h
        n, V, a = fits[h]
        if a > 0 and other.sum() >= MIN_HALF_PARTICLES:
            cg.append(float(tw.heldout_ll(tt, n, V, a, other) - tw.heldout_ll(tt, 1, zero, a, other)))
        else:
            cg.append(float("nan"))
    ok = all(own_ok)
    if s.confirm_shifts:                                         # each half by its own held-out particles alone
        for h in (0, 1):
            if not own_ok[h]:
                fits[h] = (1, zero.copy(), fits[h][2])
                ev[h] = np.zeros((n_all, 2))
    for h in (0, 1):
        k = half == h
        d[k] = ev[h][k]
    c = [e - e.mean(0) for e in ev]
    ag = np.array([(c[0] * c[1]).sum(), (c[0] ** 2).sum(), (c[1] ** 2).sum()])
    res = dict(n=fits[0][0], V=fits[0][1], n2=fits[1][0], V2=fits[1][1], gains=gains, confirmed=bool(ok),
               why="" if ok else ("halves" if small else "no_gain"),
               kept=[bool(own_ok[h] or not s.confirm_shifts) for h in (0, 1)], half_gains=[round(g, 3) for g in cg], w=np.zeros(3), dz=0.0)
    return res, d, cg, ag


def tw_terms(tt, kt: torch.Tensor, k: np.ndarray):
    """The TiltTerms of the particles k (indices; kt on the terms' device) of tt."""
    from . import tomo_warp as tw
    return tw.TiltTerms(tt.G[kt], tt.P[kt], tt.kx, tt.ky, tt.xy[k], tt.shape)


def tw_fit(tt, holdout: np.ndarray, max_grid: int, s, ladder) -> dict:
    from . import tomo_warp as tw
    return tw.fit_field(tt, holdout, max_grid, s.warp_sigma_a, s.max_shift_a, ladder=ladder)


def _polish_warp(project, job, s, S, refs, band, box, bin_, box_a, hi, base, dev, fsc, t0, log=print, images=None,
                 frames=None) -> dict:
    """TomoPolish with an image warp per tilt (max_grid >= 2; tomo_warp.fit_field) and / or per-particle motion
    (motion; tomo_motion): per tilt the field first; with motion every image's correlation surface about its position
    in that field, then the particles' trajectories (prior strengths chosen by held-out tilts) with the fields fixed.
    The field's mean goes into the tilt's alignment shift, the rest into the warp columns (composed with the base
    tilt series' warp, which the particles were cut with); the motion into the job's
    ishifts/ (per image: the shift it was cut at + [A_t D]_xy, Å; mx_a, my_a, mz_a the 3D displacement D), which
    TomoExtract (picks = the refinement, tilts = this job or a later correction of it) cuts at."""
    from . import tomo_motion as tm
    from . import tomo_volwarp as tv
    from . import tomo_warp as tw
    from .abinitio import half_plane_weight
    from .engine import gpu_free
    from .tomo_extract import dose_weight
    from .tomo_refine import refined_positions
    vw = tv.parse_grid(s.volume_warp) is not None
    surfaces = s.motion or vw                                    # every image's correlation surface (tomo_motion)
    fy, fx = freqs(box, dev)
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shb = torch.round(kk[band]).long()
    ns = int(shb.max()) + 1
    kb = (kk / box_a)[band]
    bh = box // 2 + 1
    hw = half_plane_weight(fx, band)
    lim = max(hi, fit_limit(fsc, box_a)) if not s.max_res_a else hi
    sub = kb <= 1.0 / lim
    kxb = (fx[None, :].expand(box, bh)[band] / box_a)[sub]
    kyb = (fy[:, None].expand(box, bh)[band] / box_a)[sub]
    s2_all = kxb ** 2 + kyb ** 2                                  # (joint defocus: the power in bins of s^2)
    s2_bin = torch.clamp((s2_all / s2_all.max().clamp_min(1e-12) * tw.NB_DF).long(), 0, tw.NB_DF - 1)
    s2b = torch.zeros(tw.NB_DF, device=dev).index_add_(0, s2_bin, s2_all) / \
        torch.zeros(tw.NB_DF, device=dev).index_add_(0, s2_bin, torch.ones_like(s2_all)).clamp_min(1)
    max_grid = max(1, int(s.max_grid))
    ladder_spec = str(getattr(s, "warp_grid", "") or "").strip()
    halves_mode = bool(getattr(s, "warp_halves", False))
    other_ref = getattr(s, "warp_reference", "own") == "other"
    grids_txt = f"grids 1-{max_grid}" if not ladder_spec else f"the grid ladder up to {ladder_spec}"
    log(f"[{job.name}] image warp per tilt: {grids_txt} (held out {s.holdout:.0%} of each half set), "
        f"fit to {lim:.1f} Å" + (f"; then a volume warp (grids up to {tv.grid_name(tv.parse_grid(s.volume_warp))})"
                                 if vw else "") + ("; then per-particle motion" if s.motion else ""))
    log(f"[{job.name}] " + ("one field per half set, each from its own particles alone (gold standard)"
                            if halves_mode else "one field per tilt from both half sets")
        + "; each particle against " + ("the other half map" if other_ref else "its own half map"))
    off_a = None
    if other_ref:                       # the other half registered onto each particle's own (as dose_bfactor)
        from . import tomo_refine as tf_
        h1_, h2_, m_ = tf_.half_maps_at(project, project.job(job.params["stacks"]), S, box, dev, apix=box_a / box)
        off_a = tf_.half_offset_a(h1_, h2_, m_, box_a / box)
        del h1_, h2_, m_
        log(f"[{job.name}] half map 2 against half map 1: ({', '.join(f'{v:.2f}' for v in off_a)}) Å")
    T = len(base.tilts["ts"])
    src = S.tp.ts_set
    hol = tw.holdout_split(S.half.numpy(), s.holdout)
    shifts0 = start_shifts(project, job, S, s.local_shifts)
    pid = S.pid.numpy()
    shift = np.zeros((T, 2))
    grid = np.zeros(T, np.int32)
    grid_m = np.zeros(T, np.int32)                               # (nodes along y: a non-square grid)
    grid2 = np.zeros((T, 2), np.int32)                           # (warp_halves: half set 2's grid)
    spread = np.zeros(T)
    gains = {n: [] for n in (range(1, max_grid + 1) if not ladder_spec else ())}
    img_field = np.zeros((S.m, 2))                               # this job's field at each image (Å, with its mean)
    img_base = np.zeros((S.m, 2))                                # the base tilt series' warp there (Å)
    agree = np.zeros(3)                                          # warp_halves: sums for the halves' field correlation
    cross_gain = []                                              # warp_halves: each half's field on the other's
    ladders = {}
    fitted = np.zeros(T, bool)
    confirmed = np.zeros(T, bool)
    applied_c = np.zeros(T, bool)
    rand_split = random_split_rule(job, s)
    why_not = np.full(T, "", dtype=object)
    half_gain = np.full(T, np.nan)
    mixed_gain = np.full(T, np.nan)
    kept_h = np.zeros((T, 2), bool)                              # warp_halves: each half set's field written
    per_tilt, fields = {}, {}
    omega = np.zeros((T, 3))
    rot_gains = []
    dz_col = np.zeros(T)
    dz_gains = []
    chunks = []
    if surfaces:
        step = float(np.clip(lim / 8, 0.2, 1.0))
        free = gpu_free(dev) if gpu.is_gpu(dev) else 8e9
        while True:                                          # every image's surface on the device
            g = tm.offset_grid(s.motion_range_a, step, dev)
            need = S.m * len(g) ** 2 * 4
            sdt = torch.float32 if need < 0.35 * free else torch.float16
            if need / (1 if sdt == torch.float32 else 2) < 0.35 * free or len(g) <= 9:
                break
            step *= 1.25
        frame_of, doses = _frames(src, S.ts)
        log(f"[{job.name}] {'motion' if s.motion else 'volume warp'}: surfaces +-{float(g[-1]):.1f} Å in steps of "
            f"{float(g[1] - g[0]):.2f} Å "
            f"({len(g)}^2, {'float32' if sdt == torch.float32 else 'float16'})")
    for r, x, mm, p, dose, _, info in tilt_particles(project, job, S, refs, box, bin_, band, dev, s.min_particles,
                                                    log, local_shifts=s.local_shifts, ctf_set=base, shifts=shifts0,
                                                    images=images, other_half=other_ref, other_offset_a=off_a):
        isig = _noise(x, shb, ns) * hw
        op = S.optics_of(info["ts"])
        dw = dose_weight(kb, torch.tensor([dose], device=dev), op.voltage_kv)[0]
        w = ctf_band(p, op, fy, fx, box_a, band) * dw
        if other_ref:
            mm = info.pop("mo")
        wm = w * mm
        G = (x.conj() * wm * isig)[:, sub]
        Pp = (wm.abs() ** 2 * isig)[:, sub].sum(1)
        dfz = None
        if s.joint_defocus:                                       # the CTF a quarter period on (tomo_warp joint)
            p2 = p.clone()
            p2[:, 3] += 90.0
            qm = ctf_band(p2, op, fy, fx, box_a, band) * dw * mm
            wq = (wm.abs() ** 2 * isig)[:, sub], ((wm * qm.conj()).real * isig)[:, sub], (qm.abs() ** 2 * isig)[:, sub]
            dfz = dict(Gq=(x.conj() * qm * isig)[:, sub], lam=op.wavelength, s2b=s2b, Pw=None, Pwq=None, Pq=None)
            for key, v in zip(("Pw", "Pwq", "Pq"), wq):
                dfz[key] = torch.zeros((len(v), tw.NB_DF), device=dev).index_add_(1, s2_bin, v)
            del qm, wq, p2
        del x, mm, w, wm
        tt = tw.TiltTerms(G, Pp, kxb, kyb, info["xy"], info["shape"], Y=info["Y"] if s.tilt_rotation else None,
                          defocus=dfz)
        ladder = None
        if ladder_spec:
            key = tuple(info["shape"])
            ladder = ladders.setdefault(key, tw.grid_ladder(ladder_spec, info["shape"]))
        h_seen = np.asarray(S.half[info["seen"]])
        if halves_mode:
            res, d_np, cg, ag = _fit_halves(tt, hol[info["seen"]], h_seen, max_grid, ladder, s)
            cross_gain.extend(cg)
            agree += ag
            grid2[r] = tw.grid_dims(res["n2"])
            kept_h[r] = res["kept"]
        else:
            res = tw.fit_field(tt, hol[info["seen"]], max_grid, s.warp_sigma_a, s.max_shift_a, rotate=s.tilt_rotation,
                               sigma_w=math.radians(s.rotation_sigma_deg), sigma_dz=s.defocus_sigma_a,
                               half2=half_indicator(h_seen), confirm=True, only_confirmed=s.confirm_shifts,
                               ladder=ladder, random_split=rand_split)
            d_np = tw.displacements(tt, res["n"], res["V"], w=res.get("w"))
        confirmed[r], why_not[r] = res["confirmed"], res["why"]
        applied_c[r] = res.get("applied", res["confirmed"])
        half_gain[r] = min(res["half_gains"]) if res["half_gains"] else np.nan
        mixed_gain[r] = min(res["mixed_gains"]) if res.get("mixed_gains") else np.nan
        dz_col[r] = res.get("dz", 0.0)
        if res.get("dz_gain") is not None:
            dz_gains.append(res["dz_gain"])
        per_tilt[r] = dict(n=res["n"], V=res["V"], shape=info["shape"], xy=info["xy"], d=d_np)
        if s.tilt_rotation:
            omega[r] = res["w"]
            if res.get("rot_gain") is not None:
                rot_gains.append(res["rot_gain"])
        for n, gn in res["gains"].items():
            gains.setdefault(n, []).extend(gn if isinstance(gn, list) else [gn])
        fitted[r] = True
        im_k = np.flatnonzero(S.tilt_row == r)
        im_k = im_k[np.argsort(pid[im_k], kind="stable")]
        if not np.array_equal(pid[im_k], info["seen"]):
            raise RuntimeError(f"tilt row {r}: images and particles out of step")
        img_field[im_k] = d_np
        img_base[im_k] = tw.evaluate(tw.read_warp(base, [r])[0], info["xy"], info["shape"])
        if surfaces:
            d_new = torch.as_tensor(d_np, dtype=torch.float32, device=dev)
            Sx, c0 = tm.band_surfaces(G, kxb, kyb, d_new, g)
            Wf = np.zeros((len(im_k), 9), np.float32)   # (the residual field of tomo_motion.fit(fields=True), unused
            if not halves_mode and isinstance(res["n"], int) and res["n"] <= 3:   # here: a square grid <= 3 only)
                Wf[:, :res["n"] ** 2] = tw.field_weights(info["xy"], info["shape"], res["n"])
            a_t = float(np.clip(float(c0.sum()) / max(float(Pp.sum()), 1e-30), 0.05, 5.0))
            chunks.append((im_k, Sx.to(sdt), np.full(len(im_k), a_t, np.float32), Wf, np.full(len(im_k), r)))
            del Sx, c0
        del G, Pp, tt
        if int(fitted.sum()) % 10 == 0:
            log(f"[{job.name}] {int(fitted.sum())} tilts fitted ({since(t0):.0f} s)")
    V_res, msumm, vsumm = None, None, None
    if surfaces and chunks:
        t1 = time.time()
        im = np.concatenate([c[0] for c in chunks])
        grid_n = np.zeros(T, np.int64)
        for r, v in per_tilt.items():
            grid_n[r] = max(tw.grid_dims(v["n"]))
        md = tm.MotionData(torch.cat([c[1] for c in chunks]), g, pid[im], frame_of[S.tilt_row[im]],
                           np.concatenate([c[4] for c in chunks]), np.concatenate([c[2] for c in chunks]),
                           S.At[torch.as_tensor(im)][:, :2].numpy(), np.concatenate([c[3] for c in chunks]),
                           refined_positions(S), S.half.numpy(), S.ts, doses, grid_n, dev,
                           all_pf=(pid, np.maximum(frame_of[S.tilt_row], 0)))
        del chunks
        if os.environ.get("CELERIS_MOTION_TERMS"):               # the terms kept for other prior strengths (a file)
            md.save(os.environ["CELERIS_MOTION_TERMS"])
        D_vw = np.zeros((S.n, md.F, 3))
        vgrids = None
        if vw:                                                   # the field shared by each series' particles first
            D_vw, vout, vsumm = tv.polish_volume_warp(md, s.volume_warp, s.volume_warp_sigma_a, s.holdout, log=log)
            if vout is not None:
                vgrids = vout["grids"]
                md.base = tm.image_displacements(md, vout["D"])  # the particles' tracks (motion) on top of it
                names = {int(k): str(src.series[int(k)]["name"]) for k in np.unique(S.ts)}
                try:
                    tv.save_fields(job.out("volume_warp.npz"), md, vout, names)
                    tv.volume_warp_figure(job.out("volume_warp.png"), md, vout, names,
                                          title=f"{job.name} · volume warp")
                except Exception as e:                           # a figure never fails a job
                    log(f"[{job.name}] volume warp figure / file: {e!r}")
                vsumm.update(tv.displacement_summary(md, D_vw, S.dose.numpy().astype(np.float64)[im]))
                log(f"[{job.name}] volume warp: grids " + ", ".join(f"{k} x {v}" for k, v in vsumm["grids"].items())
                    + f" ({vsumm['particles_with_field']:,} of {S.n:,} particles; held-out particles gain "
                    f"{vsumm['heldout_gain']:+.1f} nats, z {vsumm['heldout_z']:.1f}); image displacements about each "
                    f"tilt's mean {vsumm['image_about_tilt_mean_rms_a']:.2f} Å rms ("
                    + ", ".join(f"pre-exposure {b['pre_from']:g}-{b['pre_to']:g}: {b['rms_a']:.2f}"
                                for b in vsumm["image_by_dose"]) + ")")
                del vout
        D = np.zeros((S.n, md.F, 3))
        if s.motion and vgrids is not None:
            # motion's held-out frames scored on top of a field fitted without them (the field from every frame
            # would already hold what they show: a bias against keeping motion); its fit stays on top of the full one
            base_all = md.base
            md.base = tv.heldout_frames_field(md, dict(grids=vgrids), tm.heldout_frames(md), s.volume_warp_sigma_a)
        ch = tm.choose(md, s.motion_sigma_vel, s.motion_sigma_div_a, s.motion_sigma_acc, log=log) if s.motion else \
            dict(s_vel=0.0)
        if s.motion and vgrids is not None:
            md.base = base_all
        if ch["s_vel"] > 0:
            # the tilts' fields stay as fitted from all particles above: a residual field fitted together with both
            # half sets' trajectories let one half's images move the other half's particles (gold standard)
            out = tm.fit(md, ch["s_vel"], ch["s_div"], ch["s_acc"], fields=False)
            D = out["D"].cpu().numpy().astype(np.float64)
            log(f"[{job.name}] motion: s_vel {ch['s_vel']:g} Å per e/Å², s_div {ch['s_div']:g} Å, s_acc "
                f"{ch['s_acc']:g} (held-out tilts gain {ch['gain']:+.1f} nats, z {ch['z']:.1f})")
        elif s.motion:
            log(f"[{job.name}] motion: no prior strength gains on held-out tilts - no motion (positions as before)")
        f_all = np.maximum(frame_of[S.tilt_row], 0)
        B_all = S.At[:, :2].double().numpy()
        Dm = D
        D = D + D_vw                                             # (the field's and the particles' own)
        D_img = D[pid, f_all]
        d2 = np.einsum("nij,nj->ni", B_all, D_img)
        total = d2 + (0.0 if shifts0 is None else shifts0) + (img_field if halves_mode else 0.0)
        import shutil
        p_ = os.path.join(job.path, "ishifts")
        if os.path.isdir(p_):
            shutil.rmtree(p_)
        if not s.motion and vgrids is None and not halves_mode:
            # no field kept and no motion asked for: as volume_warp off - no per-image positions, so an extraction
            # with local_shifts takes the refinement's own (tomo_warp.motion_job finds no ishifts here)
            log(f"[{job.name}] volume warp: no field - no per-image positions written (as with volume_warp off)")
        else:
            project.table(job, "ishifts").write(
                dict(uid=S.img_uid.astype(np.int64), tilt_uid=S.img_tilt_uid.astype(np.int64),
                     dx_a=total[:, 0].astype(np.float32), dy_a=total[:, 1].astype(np.float32),
                     mx_a=D_img[:, 0].astype(np.float32), my_a=D_img[:, 1].astype(np.float32),
                     mz_a=D_img[:, 2].astype(np.float32), frame=f_all.astype(np.int16),
                     **({k: D_vw[pid, f_all][:, j].astype(np.float32) for j, k in enumerate(("vx_a", "vy_a", "vz_a"))}
                        if vw else {}),
                     **(dict(fx_a=img_field[:, 0].astype(np.float32), fy_a=img_field[:, 1].astype(np.float32))
                        if halves_mode else {})),
                S.ts[pid].astype(np.int32))
        if s.motion:
            msumm = dict(sigma_vel=ch["s_vel"], sigma_div_a=ch["s_div"], sigma_acc=ch["s_acc"],
                         heldout_gain=ch["gain"], heldout_z=ch["z"],
                         **({"rejected": ch["rejected"]} if "rejected" in ch else {}),
                         heldout=[dict(sigma_vel=v, sigma_div_a=dv, sigma_acc=a, gain=gn, z=z)
                                  for v, dv, a, gn, z in ch["table"]],
                         **tm.displacement_stats(Dm, S.dose.numpy().astype(np.float64), pid, f_all, S.tilt_row,
                                                 B_all),
                         seconds=round(time.time() - t1, 1))
            motion_rms = np.zeros(T)
            dm2 = np.einsum("nij,nj->ni", B_all, Dm[pid, f_all])
            for r in np.unique(S.tilt_row):
                k = S.tilt_row == r
                motion_rms[r] = float(np.sqrt(((dm2[k] - dm2[k].mean(0)) ** 2).sum(1).mean()))
            base.set_column("motion_rms_a", motion_rms)
            log(f"[{job.name}] motion: per particle about each tilt's mean {msumm['about_tilt_mean_rms_a']:.2f} Å rms ("
                + ", ".join(f"pre-exposure {b['pre_from']:g}-{b['pre_to']:g}: {b['rms_a']:.2f}"
                            for b in msumm["by_dose"])
                + f"), 3D about each particle's mean {msumm['trajectory_rms_a']:.2f} Å ({msumm['seconds']:.0f} s)")
        if vw:
            vw_rms = np.zeros(T)
            dv2 = np.einsum("nij,nj->ni", B_all, D_vw[pid, f_all])
            for r in np.unique(S.tilt_row):
                k = S.tilt_row == r
                vw_rms[r] = float(np.sqrt(((dv2[k] - dv2[k].mean(0)) ** 2).sum(1).mean()))
            base.set_column("volwarp_rms_a", vw_rms)
        del md
    elif halves_mode:                                            # the half sets' fields: per-image positions only
        import shutil
        p_ = os.path.join(job.path, "ishifts")
        if os.path.isdir(p_):
            shutil.rmtree(p_)
        frame_of, _ = _frames(src, S.ts)
        total = img_field + (0.0 if shifts0 is None else shifts0)
        zf = np.zeros(S.m, np.float32)
        project.table(job, "ishifts").write(
            dict(uid=S.img_uid.astype(np.int64), tilt_uid=S.img_tilt_uid.astype(np.int64),
                 dx_a=total[:, 0].astype(np.float32), dy_a=total[:, 1].astype(np.float32),
                 mx_a=zf, my_a=zf, mz_a=zf, frame=np.maximum(frame_of[S.tilt_row], 0).astype(np.int16),
                 fx_a=img_field[:, 0].astype(np.float32), fy_a=img_field[:, 1].astype(np.float32)),
            S.ts[pid].astype(np.int32))
    approx = []
    for r, v in per_tilt.items():
        n, V = v["n"], np.asarray(v["V"], np.float64)
        grid[r], grid_m[r] = tw.grid_dims(n)
        if halves_mode:                                          # (the tilt series keeps its input's shift and warp)
            dh = v["d"]
            spread[r] = float(np.sqrt(((dh - dh.mean(0)) ** 2).sum(1).mean()))
            continue
        if V_res is not None:
            V = V + V_res[r, :tw.grid_size(n)]
        d_new = tw.evaluate((n, V), v["xy"], v["shape"])
        c_new, f_new = tw.split_mean((n, V))
        old = tw.read_warp(base, [r])[0]                           # (the base's warp: the particles were cut there)
        if old is not None and f_new is not None and not tw.compose_dims(old[0], f_new[0])[1]:
            approx.append(r)                                       # (e.g. on a 6 x 4 Warp import: least squares in x)
        c_tot, f_tot = tw.split_mean(tw.compose(old, f_new, v["shape"]))
        shift[r] = c_new + c_tot
        fields[r] = f_tot
        spread[r] = float(np.sqrt(((d_new - d_new.mean(0)) ** 2).sum(1).mean()))
    base.set_column("x_shift_a", np.asarray(base.tilts["x_shift_a"], np.float64) + shift[:, 0])
    base.set_column("y_shift_a", np.asarray(base.tilts["y_shift_a"], np.float64) + shift[:, 1])
    base.set_column("polish_dx_a", shift[:, 0])
    base.set_column("polish_dy_a", shift[:, 1])
    if s.tilt_rotation:                                          # A_t <- R(w) A_t: the tilts' angles
        from .tomo_io import tilt_matrices
        cols = [np.asarray(base.tilts[k], np.float64).copy() for k in ("x_tilt", "y_tilt", "z_rot")]
        A0 = tilt_matrices(np.nan_to_num(cols[0]), cols[1], cols[2])
        for r in np.flatnonzero(np.abs(omega).sum(1) > 0):
            cols[0][r], cols[1][r], cols[2][r] = tw.zyx_angles(tw.rotation_matrix(omega[r]) @ A0[r])
        for k, c in zip(("x_tilt", "y_tilt", "z_rot"), cols):
            base.set_column(k, c)
        for j, k in enumerate(("polish_wx_deg", "polish_wy_deg", "polish_wz_deg")):
            base.set_column(k, np.degrees(omega[:, j]))
    if s.joint_defocus:                                          # the tilts' CTF: the joint fit's change
        for k in ("defocus_u", "defocus_v"):
            base.set_column(k, np.asarray(base.tilts[k], np.float64) + dz_col)
        base.set_column("polish_ddf_a", dz_col)
    if approx:
        log(f"[{job.name}] warp: {len(approx)} tilts' fields put on their base's warp by least squares (no grid within "
            f"{tw.MAX_NODES} nodes per axis holds both exactly; tomo_warp.compose_dims)")
    base.set_column("polish_grid", grid, np.int32)
    if np.any(fitted & (grid_m != grid)) or "polish_grid_m" in base.tilts:
        base.set_column("polish_grid_m", grid_m, np.int32)
    if halves_mode:                                              # (polish_grid / _m: half set 1's grid)
        base.set_column("polish_grid_h2", grid2[:, 0], np.int32)
        base.set_column("polish_grid_h2_m", grid2[:, 1], np.int32)
    base.set_column("polish_warp_a", spread)
    base.set_column("polish_confirmed", confirmed.astype(np.int8), np.int8)
    base.set_column("polish_half_gain", half_gain)
    if rand_split:                                               # (confirm_shifts: the tilts it kept)
        base.set_column("polish_applied", applied_c.astype(np.int8), np.int8)
    tw.write_warp(base, fields)
    relion_warns = _save(project, job, base, log=log)
    applied = (kept_h.any(1) & fitted if halves_mode else applied_c) if s.confirm_shifts else fitted
    mag = np.hypot(shift[:, 0], shift[:, 1])
    ts = np.asarray(base.tilts["ts"])
    hshift = np.zeros((T, 2, 2))                                 # warp_halves: each half set's mean field per tilt
    if halves_mode:
        ih_ = np.asarray(S.half)[pid]
        for r in np.flatnonzero(fitted):
            for h in (0, 1):
                k = (S.tilt_row == r) & (ih_ == h)
                if k.any():
                    hshift[r, h] = img_field[k].mean(0)
        mag = np.hypot(hshift[..., 0], hshift[..., 1]).max(1)    # (the larger of the two halves' mean shifts)

    def grid_counts(sel) -> dict:
        """Tilts per chosen grid: {n: count} for n = 1 .. max_grid (square grids, as before warp_grid), else by grid
        label ("6x4"; with warp_halves both half sets' grids counted)."""
        if not ladder_spec and not halves_mode:
            return {int(n): int((grid[sel] == n).sum()) for n in range(1, max_grid + 1)}
        labs = [tw.grid_label((int(a), int(b))) for a, b in zip(grid[sel], grid_m[sel])]
        if halves_mode:
            labs += [tw.grid_label((int(a), int(b))) for a, b in grid2[sel]]
        return {k: labs.count(k) for k in sorted(set(labs), key=lambda k: tw.grid_size(tw.parse_dims(k)))}
    per = []
    for k in np.unique(ts):
        sel = (ts == k) & fitted
        per.append(dict(name=base.series[int(k)]["name"], tilts=int(sel.sum()),
                        shift_median_a=round(float(np.median(mag[sel])), 2) if sel.any() else 0.0,
                        shift_max_a=round(float(mag[sel].max()), 2) if sel.any() else 0.0,
                        warp_rms_median_a=round(float(np.median(spread[sel])), 2) if sel.any() else 0.0,
                        grids=grid_counts(sel)))
    try:
        from .plots_tomo_refine import tilt_fit_figure
        if halves_mode:                                          # (the fields are per half set, in ishifts/)
            panels = [("half 1 mean x shift (Å)", hshift[:, 0, 0]), ("half 1 mean y shift (Å)", hshift[:, 0, 1]),
                      ("half 2 mean x shift (Å)", hshift[:, 1, 0]), ("half 2 mean y shift (Å)", hshift[:, 1, 1]),
                      ("warp rms, both halves (Å)", spread), ("half 1 control nodes", grid * grid_m),
                      ("half 2 control nodes", grid2[:, 0] * grid2[:, 1])]
        else:
            panels = [("x shift (Å)", shift[:, 0]), ("y shift (Å)", shift[:, 1]), ("warp rms (Å)", spread),
                      ("control grid" if not ladder_spec else "control nodes", grid if not ladder_spec
                       else grid * grid_m)]
        if msumm is not None:
            panels.append(("particle motion rms (Å)", np.asarray(base.tilts["motion_rms_a"], np.float64)))
        if vsumm is not None and "volwarp_rms_a" in base.tilts:
            panels.append(("volume warp rms (Å)", np.asarray(base.tilts["volwarp_rms_a"], np.float64)))
        if frames:
            panels.append(("frame motion rms (Å)", np.asarray(base.tilts["frame_rms_a"], np.float64)))
        if s.joint_defocus:
            panels.append(("joint defocus change (Å)", dz_col))
        if s.tilt_rotation:
            panels += [("rotation about x (°)", np.degrees(omega[:, 0])), ("rotation about y (°)", np.degrees(omega[:, 1])),
                       ("rotation about z (°)", np.degrees(omega[:, 2]))]
        tilt_fit_figure(job.out("polish.png"), base, fitted, panels,
                        title=f"{job.name} · per-tilt shifts and image warp" + (" · particle motion" if msumm else ""))
    except Exception as e:                                           # a figure never fails a job
        log(f"[{job.name}] figure: {e!r}")
    summ = dict(tilts_fitted=int(fitted.sum()), tilts=int(T), fit_res_a=round(lim, 2),
                shift_median_a=round(float(np.median(mag[applied])), 2) if applied.any() else 0.0,
                shift_p90_a=round(float(np.percentile(mag[applied], 90)), 2) if applied.any() else 0.0,
                warp_rms_median_a=round(float(np.median(spread[fitted])), 2) if fitted.any() else 0.0,
                grids=grid_counts(fitted),
                heldout_gain_median={(n if isinstance(n, int) else tw.grid_label(n)): round(float(np.median(v)), 2)
                                     for n, v in gains.items() if v},
                series=per, seconds=round(time.time() - t0, 1),
                **_confirm_summary(job, fitted, confirmed, why_not, half_gain, s.confirm_shifts, log,
                                   halves=halves_mode, applied=applied, mixed_gain=mixed_gain,
                                   warp=max_grid >= 2 or bool(ladder_spec), random_split=rand_split))
    if halves_mode:
        summ["tilts_shifted_halves"] = [int((kept_h[:, h] & fitted).sum()) for h in (0, 1)]
    if halves_mode:
        summ["shifts"] = ("per half set: shift_median_a / shift_p90_a are of the larger of the two half sets' mean "
                          "fields per tilt; polish_grid / _m = half set 1's grid, polish_grid_h2 / _h2_m half set 2's; "
                          "confirmed = both half sets' fields gain on their own held-out particles; tilts_shifted = "
                          "tilts where either half set keeps its field, tilts_shifted_halves = per half set")
    summ["image_field"] = _image_field_summary(project, job, S, img_field, img_base, fitted, halves_mode, other_ref,
                                               agree, cross_gain, log)
    if other_ref:                                                # (machine-readable: image_field.halves_independent)
        w = ("warp_reference other: each particle's positions were fitted against the other half set's map, so the "
             "half maps of a refinement or reconstruction from these positions are not independent and its FSC is "
             "not a gold-standard measure (judge it against a model or an independent map)")
        log(f"[{job.name}] warning: {w}")
        summ.setdefault("warnings", []).append(w)
    if msumm is not None:
        summ["motion"] = msumm
    if vsumm is not None:
        summ["volume_warp"] = vsumm
    if frames:
        summ["frames"] = frames
    if s.joint_defocus:
        ch = dz_col != 0
        summ["joint_defocus"] = dict(tilts_changed=int(ch.sum()), tilts_tested=len(dz_gains),
                                     change_median_a=round(float(np.median(np.abs(dz_col[ch]))), 1) if ch.any() else 0.0,
                                     change_p90_a=round(float(np.percentile(np.abs(dz_col[ch]), 90)), 1) if ch.any()
                                     else 0.0, heldout_gain_nats=round(float(np.sum([g for g in dz_gains if g > 0])), 1))
        log(f"[{job.name}] joint defocus: changed on {summ['joint_defocus']['tilts_changed']} of {len(dz_gains)} tilts, "
            f"median |change| {summ['joint_defocus']['change_median_a']:.0f} Å")
    if s.tilt_rotation:
        kept = np.abs(omega).sum(1) > 0
        summ["tilt_rotation"] = dict(
            tilts_kept=int(kept.sum()), tilts_tested=len(rot_gains),
            heldout_gain_median=round(float(np.median(rot_gains)), 2) if rot_gains else None,
            heldout_gain_sum=round(float(np.sum(rot_gains)), 1) if rot_gains else None,
            rms_deg=[round(float(np.sqrt((np.degrees(omega[kept, j]) ** 2).mean())), 3) if kept.any() else 0.0
                     for j in range(3)])
        log(f"[{job.name}] tilt rotation kept on {int(kept.sum())} of {len(rot_gains)} tilts (held-out gain median "
            f"{summ['tilt_rotation']['heldout_gain_median']} nats), rms about x / y / z {summ['tilt_rotation']['rms_deg']} °")
    log(f"[{job.name}] {int(fitted.sum())} of {T} tilts, shifted {int(applied.sum())}, confirmed "
        f"{int(confirmed.sum())}: shift median {summ['shift_median_a']:.2f} Å, warp rms median "
        f"{summ['warp_rms_median_a']:.2f} Å, grids {summ['grids']}, held-out gain median (nats, vs no shift) "
        f"{summ['heldout_gain_median']} ({since(t0):.1f} s)")
    from .tomo_io import note_angles
    note_angles(summ, getattr(base, "angles_turned", None))
    for w in relion_warns:                                       # (logged by _save)
        summ.setdefault("warnings", []).append(w)
    project.set_status(job, "finished", summ)
    release_cache()
    return summ
