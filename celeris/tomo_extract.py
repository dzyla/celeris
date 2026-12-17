# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram particles as 2D tilt stacks (RELION 5 `--stack2d`, `_rlnTomoSubTomosAre2DStacks = 1`): every picked
3D position is cut out of every tilt image it is seen in, CTF- and dose-weighted per tilt at its own depth, and kept as
a stack of 2D images with the per-tilt bookkeeping the 3D jobs need (projected position, defocus, dose, tilt pose).

Per particle p (X, Å in the alignment frame: tomo_io's geometry) and enabled tilt t (A_t, shift s_t):

    position   x = [A_t X]_xy + s_t                               Å from the image centre (pixel n/2)
    depth      d = [A_t X]_z                                       Å along the beam
    defocus    U, V = U_t + hand d, V_t + hand d                  (Burt et al. 2024)
    visible    the crop window (bin x crop / 2 tilt-image pixels from x) inside the image, pre-exposure <= max_dose;
               a particle seen in fewer than min_frames tilts is dropped
    image      a square of bin x box tilt-image pixels around round(x) (edge pixels repeated past the border),
               Fourier-cropped to box, the sub-pixel rest of x moved to the box centre by a phase ramp, multiplied by
               -CTF x dose weight (Grant & Grigorieff, at the tilt's pre-exposure; -1: white particles, RELION's
               default), back to real space, the mean outside the crop circle subtracted, a soft circle of diameter
               crop applied, and the central crop x crop pixels kept.

The stacks are meant to agree with RELION 5's --stack2d output for the same inputs, grey scale included (checked on
the RELION 5 tutorial's Extract outputs: scripts/tomo_extract_eval.py; tests/data/cleanroom).

Job layout (jobs/NNN_TomoExtract_*/):
    particles/   ShardedTable keyed by series `ts`: uid, number (1-based index of the pick in its series: the RELION
                 name TS_01/<n>, as relion_tomo_subtomo names unnamed particles; dropped picks leave gaps),
                 x_a, y_a, z_a (Å, alignment frame), sub_rot, sub_tilt, sub_psi (surface / template pose, RELION
                 rlnTomoSubtomogram*), rot, tilt, psi (particle pose relative to it), tilt_prior, psi_prior, subset
                 (1 / 2), sphere (object id, -1), score, n_frames, first (first slice in its stack file)
    ptilts/      ShardedTable keyed by `ts`, one row per (particle, visible tilt) in stack order: uid, tilt_uid, row
                 (index among the series' enabled tilts = RELION frame), frame (slice in the particle's stack), x_px,
                 y_px (tilt-image pixels, full size), depth_a, defocus_u, defocus_v, defocus_angle, pre_exposure,
                 ctf_scale, ctf_bfactor, shift_dx_a, shift_dy_a (Å: image warp + per-image shift applied), ishift_dx_a,
                 ishift_dy_a (the per-image part: a refinement's local shifts or a TomoPolish motion's positions; a
                 refinement of these stacks counts its own shifts from there, and TomoExtract adds them up again)
    tilt_series.json + tilts/   the tilt series used (tomo_io.TiltSeriesSet)
    relion/      particles.star, optimisation_set.star, tomograms.star (+ tomograms/<ts>.star)
    data/NNN/Subtomograms/<ts>/<n>_stack2d.mrcs   (layout "relion")   or   data/NNN/Stacks/<ts>.mrcs ("series")

Picks from Dynamo (a TomoImportDynamo job, or a SubtomoRefine of its subtomograms) are cut when the import linked their
tomograms to a tilt-series set (its `series`): `linked_picks` re-keys them by series, positions and poses unchanged
(they are already in the series' alignment frame, Ms = I, Mp = M); unlinked ones are refused (`link_refusal`, also the
input chooser's check). tests/test_dynamo_bridge.py pins the frame on simulated tilt series.

CTF modes (setting `ctf`; the stacks stay premultiplied, x = w^2 P + w n, and every reader takes the same w from
`ctf_optics`): fitted (default; w = CTF x dose weight, as RELION), flip (w = sign(CTF) x scale x dose weight: phase
flipping without amplitude weighting - engine Optics.phase_flip), none (w = dose weight alone, no CTF at all - engine
Optics.no_ctf). flip and none drop the per-tilt CTF B-factor (ctf_bfactor). They test whether a resolution limit is
the CTF's: a map from flip / none stacks is not CTF-corrected (none: each image's CTF stays in the map). `hand` auto
takes each tilt series' defocus-gradient hand (its `hand` field, RELION's -1 by default), +1 / -1 override it for this
extraction (defocus = U_t + hand x depth): the wrong hand puts the far side of a thick sample at the wrong defocus.
Jobs made before these settings read as fitted / auto. TomoCtfRefine, TomoPolish and the tomography 2D classification
refuse flip / none stacks (their fits model the raw tilt images against CTF-corrected half maps; the 2D CTF table is
the fitted CTF). A hand override is written into the tilt series a TomoCtfRefine / TomoPolish of these particles
makes (its `hand` field), so an extraction from that series with hand auto keeps it. A re-extraction of a refinement's
picks takes its own ctf / hand settings, not its ancestor extraction's: it warns when they differ from a non-default
ancestor's.

Phase-4 entry point: TomoParticles.load(project, job) (arrays + per-tilt geometry + images).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import pathmap
from . import gpu, scratch
from .engine import Optics, ctf_2d, freqs, ft_resize, gpu_free
from .jobspec import params_of, settings_of
from .preprocess import crop_half
from .clock import since
from .project import logged
from .tomo_live import series_live_cleared

DOSE_A, DOSE_B, DOSE_C = 0.245, -1.665, 2.81            # Grant & Grigorieff critical exposure (e/Å^2) vs k (1/Å)
EDGE_FALLOFF = 5                                         # px, the soft circle's edge width


# ------------------------------------------------------------------------------------------------ geometry
def project_px(A: np.ndarray, shifts_a: np.ndarray, X: np.ndarray, apix: float, shape: tuple[int, int]):
    """Positions (T, P, 2) in tilt-image pixels (x = column, y = row; image centre at n // 2) and depths (T, P) Å of
    points X (P, 3) Å in tilts A (T, 3, 3), shifts (T, 2) Å; shape = (ny, nx) of the tilt images."""
    q = np.einsum("tij,pj->tpi", np.asarray(A, np.float64), np.asarray(X, np.float64))
    xy = (q[..., :2] + np.asarray(shifts_a, np.float64)[:, None, :]) / apix
    xy[..., 0] += shape[1] // 2
    xy[..., 1] += shape[0] // 2
    return xy, q[..., 2]


def visible(xy_px: np.ndarray, shape: tuple[int, int], radius_px: float, pre_exposure: np.ndarray,
            max_dose: float = 0.0) -> np.ndarray:
    """(T, P) bool: whether each particle's crop window (radius_px around xy_px) lies inside each tilt image and the
    tilt's pre-exposure is at most max_dose (0: any)."""
    pos = np.asarray(xy_px, np.float64)
    ny, nx = int(shape[0]), int(shape[1])
    r = float(radius_px)
    px, py = pos[..., 0], pos[..., 1]
    inside = (px > r) & (px < nx - r) & (py > r) & (py < ny - r)          # strict: on the margin is outside
    if max_dose > 0:
        low = np.asarray(pre_exposure, np.float64).reshape(-1) <= max_dose
        inside = inside & low.reshape((-1,) + (1,) * (inside.ndim - 1))
    return inside


def dose_weight(k: torch.Tensor, dose: torch.Tensor, kv: float = 300.0) -> torch.Tensor:
    """Grant & Grigorieff dose weights exp(-dose / (2 Ne(k))) for frequencies k (1/Å) and doses (n,) -> (n, *k); Ne
    x preprocess.exposure_voltage_factor(kv) (beta^2 ratio to 300 kV: 0.802 at 200, 0.571 at 120; as preprocess and
    tomo_reconstruct; RELION's tomography weights have no voltage term, so 300 kV data stay RELION-exact). dose = the
    tilt's pre-exposure, RELION's convention everywhere (extraction, refinement, CTF fits, tomograms)."""
    from .preprocess import exposure_voltage_factor
    ne = DOSE_A * k.clamp_min(1e-12) ** DOSE_B + DOSE_C
    f = exposure_voltage_factor(kv)
    if f != 1.0:
        ne = f * ne
    w = torch.exp(-0.5 * dose.reshape(-1, *([1] * k.dim())) / ne)
    return torch.where(k == 0, torch.ones_like(w), w)


def soft_circle(n: int, radius: float, falloff: float, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights (n, n), outside (n, n) bool) of a soft-edged disc of this radius and edge width centred at n // 2."""
    ax = torch.arange(n, device=dev, dtype=torch.float32) - float(n // 2)
    dist = torch.sqrt(ax[:, None] ** 2 + ax[None, :] ** 2)
    radius, falloff = float(radius), float(falloff)
    edge = 0.5 - 0.5 * torch.cos(math.pi * (radius - dist) / falloff)
    wts = torch.where(dist < radius - falloff, torch.ones_like(dist),
                      torch.where(dist < radius, edge, torch.zeros_like(dist)))
    return wts, dist > radius


# ------------------------------------------------------------------------------------------------ one tilt
@dataclass
class ExtractGeometry:
    bin: float = 6.0
    box: int = 192
    crop: int = 96
    invert: bool = True
    premultiply: bool = True
    circle_crop: bool = True
    ctf: str = "fitted"                                  # the CTF in the premultiplied weight (ctf_optics)

    @property
    def big(self) -> int:                                # the square cut from the tilt image (tilt-image pixels)
        return int(self.bin * self.box + 0.5)

    @property
    def out_box(self) -> int:
        return self.crop if 0 < self.crop <= self.box else self.box


CTF_MODES = ("fitted", "flip", "none")
HANDS = ("auto", "+1", "-1")


def ctf_optics(optics: Optics, mode: str = "fitted") -> Optics:
    """The optics whose engine.ctf_2d is the w of a TomoExtract CTF mode (fitted: the CTF; flip: sign(CTF) x scale;
    none: 1). The extraction and every reader of its stacks (TomoSet.weights, TomoPolish, tomo_modes) build w through
    this, so they agree."""
    import dataclasses
    mode = mode or "fitted"
    if mode not in CTF_MODES:
        raise ValueError(f"ctf: one of {', '.join(CTF_MODES)}, not {mode!r}")
    if mode == "fitted":
        return optics
    return dataclasses.replace(optics, phase_flip=mode == "flip", no_ctf=mode == "none")


def hand_of(ser: dict, override=None) -> float:
    """The defocus-gradient hand of a tilt series (defocus = U + hand x depth): the series' own (RELION: -1) unless
    override is +1 / -1 (TomoExtract `hand`; "auto" / None: the series')."""
    o = str(override if override is not None else "auto").strip()
    if o in ("auto", ""):
        return float(ser.get("hand", -1))
    if o in ("+1", "1", "1.0", "+1.0"):
        return 1.0
    if o in ("-1", "-1.0"):
        return -1.0
    raise ValueError(f"hand: auto, +1 or -1, not {override!r}")


def crop_warning(diameter_a, crop: int, apix: float, picks_name: str = "the picks") -> str:
    """'' unless the crop's field of view (crop x the stacks' pixel size) is smaller than the particle's diameter (the
    picking job's diameter_a): the circle crop then cuts the particle, and every later job aligns and reconstructs a
    part of it (a 660 Å capsid in 419 Å bin-1 crops of the "Bin 1 for high resolution" preset: 35 Å, the deposited
    map's FSC 0.5 never reached)."""
    try:
        d, fov = float(diameter_a or 0), float(crop) * float(apix or 0)
    except (TypeError, ValueError):
        return ""
    if d <= 0 or fov <= 0 or fov >= d:
        return ""
    need = int(np.ceil(1.2 * d / float(apix) / 32.0) * 32)
    return (f"the crop ({crop} px x {apix:.3g} Å = {fov:.0f} Å) is smaller than the particle ({d:.0f} Å, "
            f"{picks_name}'s diameter): the particle is cut at the crop's edge - extract with crop >= {need} px "
            f"(box about twice that) at this pixel size, or bin more")


def ancestor_ctf_warning(project, origin, s, tilts_set=None) -> str:
    """A re-extraction of a refinement's picks (TomoRefine3D / TomoReconstructParticle / TomoClass3D) or of a Select /
    Class2D of tilt-stack particles (origin: that job - the job's `select` when it has one, since tomo_extract_job puts
    the picking job behind it in `picks`) takes its own ctf / hand settings: '' unless the extraction behind them had a
    non-default ctf or hand that this one does not repeat, else a warning saying both. tilts_set: the `tilts` input's
    series - a hand override it carries already (written by a TomoCtfRefine / TomoPolish of those particles) is kept by
    hand auto, so no warning for it. An ancestor that cannot be read skips the warning (never fails the extraction)."""
    from .tomo_refine import POSE_JOBS, extraction_of
    try:
        origin = project.job(origin)
        if origin.type not in POSE_JOBS + ("Select", "Class2D"):
            return ""
        old = extraction_of(project, origin).params
    except Exception:                                    # noqa: BLE001 - a warning only
        return ""
    oc, oh = str(old.get("ctf") or "fitted"), str(old.get("hand") or "auto")
    nc, nh = str(getattr(s, "ctf", "fitted") or "fitted"), str(getattr(s, "hand", "auto") or "auto")
    carried = False
    if oh != "auto" and nh == "auto" and tilts_set is not None:
        try:
            carried = all(hand_of(ser, "auto") == hand_of(ser, oh) for ser in tilts_set.series)
        except Exception:                                # noqa: BLE001
            carried = False
    diff = [f"{k} {o} there, {n} here" for k, o, n, d in (("ctf", oc, nc, "fitted"), ("hand", oh, nh, "auto"))
            if o != d and o != n and not (k == "hand" and carried)]
    if not diff:
        return ""
    return (f"the picks' particles were extracted with a non-default setting ({'; '.join(diff)}): this extraction uses "
            "its own settings (a hand written into the tilts input by a TomoCtfRefine / TomoPolish is kept by hand auto)")


def tp_ctf_mode(tp) -> str:
    """The CTF mode of a TomoParticles (jobs made before the setting: fitted)."""
    return getattr(tp, "ctf_mode", "fitted") or "fitted"


def _tilt_grid(g: ExtractGeometry, dev: torch.device | str) -> tuple:
    """Frequency axes, source offsets and optional background pixels shared by all tilts."""
    fy, fx = freqs(g.box, dev)
    disc = rim = None
    if g.circle_crop:
        disc, rim = soft_circle(g.box, g.out_box / 2.0, EDGE_FALLOFF, dev)
        rim = rim.flatten().nonzero().flatten()
    return fy, fx, torch.arange(g.big, device=dev), disc, rim


def extract_tilt(img: torch.Tensor, xy_px: np.ndarray, apix: float, g: ExtractGeometry, ctf: np.ndarray | None = None,
                 optics: Optics | None = None, dose: float = 0.0, chunk: int = 0, *, _grid=None,
                 _storage_dtype=torch.float32) -> torch.Tensor:
    """Particle images (P, crop, crop) on img's device cut from one tilt image (ny, nx) at positions xy_px
    (P, 2) (tilt-image pixels, x = column). ctf (P, 4): defocus U, V (Å), angle (deg), scale per particle (None or
    premultiply off: no CTF; a fifth column: a B-factor, Å^2); dose: the tilt's pre-exposure (e/Å^2) for the dose
    weight; chunk: particles per batch (0: from the free memory).
    Only the final crop is converted to the requested storage dtype. All calculations use the same FP32 buffers."""
    dev = img.device
    C, B, S = g.out_box, int(g.box), g.big
    if S < 1:
        raise ValueError(f"bin {g.bin:g} x box {B} rounds to an empty square")
    pos = np.asarray(xy_px, np.float64).reshape(-1, 2)
    P = len(pos)
    if P == 0:
        return torch.zeros((0, C, C), dtype=_storage_dtype, device=dev)
    plane = img.float()
    ny, nx = plane.shape
    # the tilt-image pixel nearest each position (halves away from zero) sits at index S // 2 of the square
    near = np.sign(pos) * np.floor(np.abs(pos) + 0.5)
    # where the exact position lands in the binned box (pixel j of the binned box = S-box coordinate j S / B), and
    # the translation (binned pixels) that brings it to the centre pixel B // 2
    lands = (S // 2 + (pos - near)) * (B / S)
    move = (B // 2) - lands                                                   # (P, 2): x, y
    sgn = -1.0 if g.invert else 1.0
    fy, fx, ar, disc, rim = _grid or _tilt_grid(g, dev)
    pix_b = float(apix) * float(g.bin)                                        # Å per binned pixel
    box_a = B * pix_b
    if g.premultiply and ctf is not None and optics is not None:
        tab = np.asarray(ctf, np.float64).reshape(P, -1)
        bfac = tab[:, 4] if tab.shape[1] > 4 else np.zeros(P)
        par = np.zeros((P, 6), np.float64)
        par[:, 0], par[:, 1], par[:, 2], par[:, 5] = tab[:, 0], tab[:, 1], tab[:, 2], tab[:, 3]
        par[:, 4] = np.nan_to_num(bfac)
        par_t = torch.as_tensor(par, dtype=torch.float32, device=dev)
        has_bf = bool(np.any(par[:, 4] != 0))
        opt_w = ctf_optics(optics, g.ctf)                                     # the mode's CTF factor
        kmag = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / box_a
        dw = dose_weight(kmag, torch.tensor([float(dose)], device=dev), optics.voltage_kv)[0]
        common = sgn * dw                                                     # sign x dose weight (B, B//2+1)
    else:
        par_t = common = None                                                 # the sign alone
    out = torch.empty((P, C, C), dtype=_storage_dtype, device=dev)
    if chunk <= 0:
        per = S * S * 4 * 8 + B * B * 4 * 8                                  # bytes per particle, with room
        chunk = max(1, int(gpu_free(dev) // (2 * per))) if gpu.is_gpu(dev) else 64
    lo = B // 2 - C // 2
    for a in range(0, P, chunk):
        b = min(P, a + chunk)
        n0 = torch.as_tensor(near[a:b] - S // 2, dtype=torch.long, device=dev)            # first column / row
        cols = (n0[:, 0:1] + ar[None, :]).clamp_(0, nx - 1)                    # edge pixels repeated past the border
        rows = (n0[:, 1:2] + ar[None, :]).clamp_(0, ny - 1)
        sq = gpu.gather_patches(plane, rows[:, :, None], cols[:, None, :])
        spec = torch.fft.rfft2(sq, norm="forward")
        del sq
        if S > B:
            spec = crop_half(spec, B, B)
        elif S < B:                                                           # bin < 1: zero-padded spectrum
            spec = ft_resize(spec, B)
        d = torch.as_tensor(move[a:b], dtype=torch.float32, device=dev)
        ph = -2.0 * math.pi * (fx[None, None, :] * d[:, 0, None, None] + fy[None, :, None] * d[:, 1, None, None]) / B
        spec = spec * torch.polar(torch.ones_like(ph), ph)
        del ph
        if par_t is not None:
            spec = spec * (ctf_2d(par_t[a:b], opt_w, fy, fx, box_a, bfactor=has_bf) * common)
        else:
            spec = spec * sgn
        x = torch.fft.irfft2(spec, s=(B, B), norm="forward").div_(float(g.bin))
        del spec
        if g.circle_crop:
            if len(rim):
                x.sub_(x.flatten(1).index_select(1, rim).mean(1)[:, None, None])
            x.mul_(disc)
        out[a:b] = x[:, lo:lo + C, lo:lo + C]
        del x
    return out


# ------------------------------------------------------------------------------------------------ one series
def ctf_scale(ts_set, rows: np.ndarray) -> np.ndarray:
    """rlnCtfScalefactor of tilts: the imported / refined column, else 1 (RELION's Tomogram without the column; of the
    tutorial's five series only TS_01's star has it, = cos(tilt): taking cos(tilt) for the others scaled their
    images by up to 0.91 against RELION's)."""
    sc = ts_set.column("ctf_scale")[rows] if "ctf_scale" in ts_set.tilts else np.full(len(rows), np.nan)
    return np.where(np.isfinite(sc), sc, 1.0)


@dataclass
class SeriesPlan:
    """Which particles of a series are kept and what each sees: rows (the series' enabled tilts, RELION frame order),
    vis (T, P) of the kept particles, positions (T, P, 2) px, depths (T, P) Å, per-tilt CTF (T, P, 4)."""
    rows: np.ndarray
    keep: np.ndarray
    vis: np.ndarray
    xy: np.ndarray
    depth: np.ndarray
    ctf: np.ndarray
    pre: np.ndarray
    shape: tuple
    apix: float
    shift: np.ndarray | None = None                     # (T, P, 2) Å: warp + per-image shifts applied


def plan_series(ts_set, ts: int, X: np.ndarray, apix: float, shape: tuple, g: ExtractGeometry, max_dose: float,
                min_frames: int, image_shifts: np.ndarray | None = None, hand=None) -> SeriesPlan:
    """Projected positions, depths, visibility and per-particle CTF of the points X (P, 3) Å in a series. Each
    position is moved by the tilt series' image warp (tomo_warp: TomoPolish fields) and by image_shifts (T, P, 2) Å
    (a refinement's per-image shifts) when given; plan.shift holds the sum (T, P, 2) Å. hand: TomoExtract's
    override (auto / +1 / -1; None: the series' own)."""
    from .tomo_warp import warp_shifts
    ser = ts_set.series[ts]
    rows, A, sh = ts_set.geometry(ts)
    xy, depth = project_px(A, sh, X, apix, shape)
    d = warp_shifts(ts_set, rows, xy, shape)
    if image_shifts is not None:
        d = d + np.asarray(image_shifts, np.float64)
    xy = xy + d / apix
    pre = np.asarray(ts_set.tilts["pre_exposure"], np.float64)[rows]
    vis = visible(xy, shape, g.bin * g.out_box / 2.0, pre, max_dose)
    keep = vis.sum(0) >= max(1, min_frames)
    hand = hand_of(ser, hand)
    if ser.get("ctf"):
        from .tomo_io import ctf_origin_offset
        from .tomo_reconstruct import no_ctf_why, tilts_without_ctf
        bad = tilts_without_ctf(ts_set, rows) & vis[:, keep].any(1)     # (the tilts a kept particle is cut from)
        if bad.any() and g.ctf != "none" and g.premultiply:   # (premultiplied: NaN images. ctf none or premultiply
            #                                 off: the images do not use the CTF and are cut as before - the NaN
            #                                 defocus stays in its columns; TomoCtfRefine refuses such stacks)
            raise ValueError(f"{ser.get('name')}: {int(bad.sum())} tilts used have no CTF values (tilt angles "
                             f"{', '.join(f'{a:g}' for a in np.asarray(ts_set.tilts['tilt_deg'])[rows][bad][:6])})"
                             f"{no_ctf_why(ts_set, rows, bad)}: "
                             f"leave them out (TomoAlign exclude) or give their defocus")
        d0 = ctf_origin_offset(ser, A, sh, hand)[:, None]      # (a strip fit's defocus: the image centre's)
        du = ts_set.column("defocus_u")[rows][:, None] + d0 + hand * depth
        dv = ts_set.column("defocus_v")[rows][:, None] + d0 + hand * depth
        ang = np.broadcast_to(ts_set.column("defocus_angle")[rows][:, None], du.shape)
    else:
        du = dv = ang = np.full(depth.shape, np.nan)
    sc = np.broadcast_to(ctf_scale(ts_set, rows)[:, None], du.shape)
    bf = np.broadcast_to(np.nan_to_num(ts_set.column("ctf_bfactor", default=0.0)[rows])[:, None], du.shape)
    ctf = np.stack([du, dv, ang, sc, bf], -1)
    return SeriesPlan(rows, keep, vis[:, keep], xy[:, keep], depth[:, keep], ctf[:, keep], pre, shape, apix, d[:, keep])


def extract_series(images: dict, plan: SeriesPlan, optics: Optics, g: ExtractGeometry, dev, chunk: int = 0,
                   sink=None, log=None, *, store_half: bool = False, destination: np.ndarray | None = None) -> None:
    """All kept particles of a series: images {row index in plan.rows: tensor (ny, nx) on dev} (the tilts some
    particle sees); sink(first, stacks) gets consecutive particles' stacks (list of (n_visible, crop, crop) float32
    arrays, frames in row order). With a series destination, scatter directly into its memory-mapped frames
    instead of copying a second time via the sink. For a fixed mode-12 series file, store_half packs each crop into
    the file dtype before transfer. Per-particle files keep FP32 until Project.write_mrc checks their range."""
    P = plan.vis.shape[1]
    oc = g.out_box
    if chunk <= 0:
        per = plan.vis.shape[0] * oc * oc * 4 * 2
        chunk = max(1, min(P, int(2e9 // max(per, 1))))
    t0 = time.time()
    grid = _tilt_grid(g, dev) if P else None
    for a in range(0, P, chunk):
        b = min(P, a + chunk)
        # Write each tilt straight into its final slot in particle order.
        # The sink receives disjoint views and never needs a dense tilt stack.
        visible = plan.vis[:, a:b]
        ends = np.count_nonzero(visible, axis=0).cumsum()
        next_frame = np.r_[0, ends[:-1]]
        buf = (torch.from_numpy(destination[:ends[-1]]) if destination is not None else
               torch.empty((ends[-1], oc, oc), device="cpu", dtype=torch.float16 if store_half else torch.float32))
        for t, seen in enumerate(visible):
            k = np.flatnonzero(seen)
            if not len(k):
                continue
            ims = extract_tilt(images[t], plan.xy[t, a + k], plan.apix, g,
                               plan.ctf[t, a + k] if g.premultiply else None, optics, float(plan.pre[t]), _grid=grid,
                               _storage_dtype=torch.float16 if store_half else torch.float32)
            # Indices are unique within a tilt. CPU workers can copy rows concurrently.
            buf.index_copy_(0, torch.from_numpy(next_frame[k]), ims.cpu())
            next_frame[k] += 1
            del ims
        if destination is None:
            sink(a, np.split(buf.numpy(), ends[:-1]))
        else:
            destination = destination[ends[-1]:]
        del buf
        if log is not None and P > chunk:
            from .multigpu import unit_progress
            if not unit_progress(log, b / P, f"{P} particles", "[tomo extract]"):
                log(f"[tomo extract] {b} of {P} particles ({since(t0):.0f} s)")


# ------------------------------------------------------------------------------------------------ TomoExtract job
@dataclass
class TomoExtractSettings:
    VERSION: ClassVar[int] = 3          # 2: ctf (fitted / flip / none) and hand (auto / +1 / -1); older jobs fitted / auto
                                        # 3: include_dropped (older jobs: off, the used particles only)
    bin: float = 6.0                    # binning of the tilt images: output pixel = bin x tilt-image pixel
    box: int = 192                      # box (binned pixels) cut and CTF-multiplied: large enough for the CTF's
                                        # delocalisation at the tilts' defocus
    crop: int = 96                      # output box (binned pixels) after the CTF; 0: the box
    max_dose: float = 50.0              # tilts with more pre-exposure (e/Å^2) are left out; 0: all
    min_frames: int = 1                 # particles seen in fewer tilts are dropped
    premultiply_ctf: bool = True        # multiply each tilt image by its CTF x dose weight (RELION 5 stacks are)
    ctf: str = "fitted"                 # the CTF in that weight w: fitted (the tilts' fitted CTF, RELION's), flip
                                        # (sign(CTF) only: phase flipping), none (no CTF, the dose weight alone) - a test
                                        # of whether a resolution limit is the CTF's; the 3D jobs read the same w, so a
                                        # map from flip / none stacks is not CTF-corrected; TomoCtfRefine refuses them
    hand: str = "auto"                  # defocus gradient with depth (defocus = U + hand x depth): auto = each tilt
                                        # series' own (RELION's -1 unless the series says otherwise), +1 / -1 override
    invert: bool = True                 # white particles (off: dark, as recorded)
    circle_crop: bool = True            # soft circle of the crop diameter, background mean outside it subtracted
    local_shifts: bool = True           # picks from a refinement with local motion (its per-image shifts, plus those
                                        # its own stacks were cut at), or a TomoPolish with per-particle motion of
                                        # those picks as `tilts` (its positions): each tilt image cut at its own
                                        # shifted position (a tilt series' image warp from TomoPolish is always applied)
    image_shifts: str = ""              # per-image shifts from elsewhere, added to every cut position: an .npz with
                                        # uid, tilt_uid (int64), dx_a, dy_a (Å) per (particle, tilt) - e.g. another
                                        # program's local deformation model evaluated at these picks; images without
                                        # an entry get none; empty: none. Recorded in ptilts ishift_dx_a / _dy_a and
                                        # carried by refinements of this job: not to be given again when cutting
                                        # from such a refinement (added twice)
    include_dropped: bool = True        # picks from a refinement that left its worst fits out of the map (drop_frac):
                                        # those particles too, at their last poses (the refinement searched them every
                                        # iteration). On by default: drop_frac is a choice per refinement on the fits
                                        # at its poses and resolution, so the next refinement of the re-cut chooses
                                        # again from all - off, the drops compound (a re-cut refined with drop_frac 0.2
                                        # again kept 15,417 of ~19k). Duplicates stay out either way; off: the used
                                        # particles only (jobs made before this setting)
    layout: str = "relion"              # relion: one <n>_stack2d.mrcs per particle (RELION 5 reads the job as is);
                                        # series: one stack per tilt series (far fewer files; Celeris only)
    dtype: str = "float16"              # stacks on disk: float16 or float32
    gpus: str = "auto"                  # "auto": one free GPU; "any:n" / "all" / "0,2": the tilt series shared among
                                        # them, one at a time on each (multigpu.map_devices; the same stacks)
    erase_gold: str = "off"             # off: the recorded tilts; auto: the gold beads erased as in the tomograms the
                                        # picks were made on (a TomoReconstruct with erase_gold leaves its marks with
                                        # the tilt series; the same filled pixels). Off by default: erasing took signal
                                        # from the particles under the disks - HIV CA (RELION tutorial, 3 series, bin 2,
                                        # 11,753 particles at RELION's poses, 39 % of the images meet a disk) mean FSC
                                        # 8 - 5.5 Å in RELION's mask 0.467 -> 0.451 (disks at 0.6 x the radius: 0.459)


    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        if from_version < 2:                     # made before the CTF modes: the fitted CTF, each series' hand
            p.setdefault("ctf", "fitted")
            p.setdefault("hand", "auto")
        if "include_dropped" not in p:           # made before include_dropped: the refinement's used particles only
            p["include_dropped"] = False         # (keyed on the key, not from_version: holds for every version)
        return p


LINK_MESSAGE = "link the tomograms to a tilt-series set (setting series) to refine from the tilt images"


def dynamo_root(project, pj):
    """The TomoImportDynamo job behind picks (the import itself, or a SubtomoRefine of its subtomograms), else None."""
    if pj.type not in ("TomoImportDynamo", "SubtomoRefine"):
        return None
    from .subvol_job import picks_root
    root = picks_root(project, pj)
    return root if root.type == "TomoImportDynamo" else None


def link_refusal(project, pj) -> str | None:
    """Why Dynamo picks cannot be cut from tilt images (the input chooser's and make's check: jobinputs.STATE_CHECKS),
    or None: the import behind them has no tilt-series set (`series`), or, finished, linked none of its tomograms to
    one. Partly linked imports pass (the unlinked tomograms' picks are left out when the job runs, with a warning).
    A multireference SubtomoRefine (nref > 1) is refused too: its picks belong to several classes and TomoRefine3D
    refines one model (the picks input takes no class: "job:class" is not read here)."""
    if pj.type == "SubtomoRefine" and int(pj.params.get("nref") or 1) > 1:
        return (f"{pj.name} is a multireference alignment (nref {int(pj.params['nref'])}): its picks belong to "
                f"{int(pj.params['nref'])} classes and TomoRefine3D refines one model for them all; cut the picks of "
                "a single-reference SubtomoRefine (nref 1) instead")
    root = dynamo_root(project, pj)
    if root is None:
        return None
    via = "" if root.id == pj.id else f" (picks of {root.name})"
    if not int(root.params.get("series") or 0):
        return f"{pj.name}{via}: the tomograms were imported without a tilt-series set: {LINK_MESSAGE}"
    if root.find("tomograms.json"):
        from .dynamo_import import tomograms_of
        info = tomograms_of(project, root)
        if not any(v.get("series") is not None for v in info.values()):
            names = sorted(str(v.get("name")) for v in info.values())
            return (f"{pj.name}{via}: none of the tomograms ({', '.join(names[:6])}{' ...' if len(names) > 6 else ''}) "
                    f"is named after a series of {project.job(int(root.params['series'])).name}: {LINK_MESSAGE}")
    return None


def linked_picks(project, pj, picks: dict | None = None):
    """Picks whose positions came from a Dynamo import (TomoImportDynamo, or a SubtomoRefine of its subtomograms) as
    tilt-series picks: (the tilt-series set the import was linked to - its `series` job -, {series index: columns},
    names of the tomograms linked to no series: left out), or None for other picks.

    Frame. These picks are keyed by Dynamo tomogram index. A linked tomogram's positions were put into its series'
    alignment frame when imported (dynamo_import.py: a TomoReconstruct job's tomogram of the same alignment in that
    job's own frame, X = (v - n // 2) a + (0, 0, z0) for its voxel v; another file corner to corner on the series'
    tomogram, X = (u - n // 2) a_s + (0, 0, z0) = tomoview.tomo_info's origin_a + u a_s for voxel u, after a content
    check), and a SubtomoRefine moves them in that frame. The
    poses are Ms = I, Mp = M with x = X + M r (Dynamo's reference -> particle rotation): the composite Ms Mp that
    TomoRefine3D projects (point r of the map at [A_t (X + Ms Mp r)]_xy + s_t in tilt t). So the columns go on unchanged,
    re-keyed by series index. The link is checked again as it is now, else ValueError: a TomoReconstruct job's own
    tomogram (frame "own") must still be that job's, same shape and z offset, of the series' alignment; another linked
    file the series' tomogram (same name, shape or field of view, z offset as at import). No tomogram linked:
    ValueError ending in LINK_MESSAGE."""
    root = dynamo_root(project, pj)
    if root is None:
        return None
    from . import dynamo_import as dim
    from .tomo_io import TiltSeriesSet
    from .tomo_pick import load_picks
    info = dim.tomograms_of(project, root)
    if picks is None:
        picks = load_picks(project, pj)
    sj = int(root.params.get("series") or 0)
    linked, free = {}, []
    for k in sorted(picks):
        t = info.get(int(k)) or {}
        if sj and t.get("series") is not None:
            linked.setdefault(int(t["series"]), []).append((int(k), t, picks[k]))
        else:
            free.append(str(t.get("name") or k))
    if not linked:
        via = "" if root.id == pj.id else f" (imported by {root.name})"
        raise ValueError(f"{pj.name}: the picks' tomograms{via} belong to no tilt series of this project "
                         f"({', '.join(free[:6])}{' ...' if len(free) > 6 else ''}): {LINK_MESSAGE}")
    ts_set = TiltSeriesSet.load(project, sj)
    sname = project.job(sj).name
    out = {}
    for s_i, parts in sorted(linked.items()):
        ser = ts_set.series[s_i]
        ti = ser.get("tomogram") or {}
        for k, t, _ in parts:
            if t.get("name") != ser["name"] or not ti:
                raise ValueError(f"tomogram {k} of {root.name} was linked to series {t.get('name')} of {sname}, "
                                 f"which now has {'no tomogram' if not ti else 'the name ' + ser['name']}: import "
                                 "the table again")
            if t.get("frame") == "own":         # a TomoReconstruct job's tomogram, in that job's frame
                own = dim.project_tomogram(project, t["path"])
                if own is None or int(own[0].id) != int(t.get("frame_job") or -1) or \
                        tuple(int(x) for x in own[2]["shape"]) != tuple(t["shape_zyx"]) or \
                        abs(float(own[2].get("z_offset_a") or 0.0) - float(t.get("z_offset_a") or 0.0)) > 1e-3:
                    raise ValueError(f"tomogram {k} of {root.name} ({t['path']}) is no longer the tomogram of job "
                                     f"{t.get('frame_job')} it was when imported: import the table again")
                if not dim.same_alignment(project, own[0], own[1], sj, s_i):
                    raise ValueError(f"tomogram {k} of {root.name} was reconstructed by {own[0].name} from another "
                                     f"alignment than series {ser['name']} of {sname} has now: import the table again")
                continue
            dim._check_link(t["path"], k, tuple(t["shape_zyx"]), float(t["apix"]),
                            tuple(int(x) for x in ti["shape"]), float(ti["apix"]), ser["name"], sname)
            z_now, z_then = float(ti.get("z_offset_a") or 0.0), float(t.get("z_offset_a") or 0.0)
            if abs(z_now - z_then) > 1e-3:
                raise ValueError(f"series {ser['name']}'s tomogram in {sname} has z offset {z_now:g} Å, {z_then:g} Å "
                                 f"when {root.name} imported the table: import the table again")
        cols = [c for _, _, c in parts]
        out[s_i] = {c: np.concatenate([np.asarray(x[c]) for x in cols]) for c in cols[0]}
    return ts_set, out, free


def tomo_extract_job(project, picks, tilts, s: TomoExtractSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    pj = project.job(picks)
    inputs = [pj] + ([project.job(tilts)] if tilts else [])
    if s.layout not in ("relion", "series"):
        raise ValueError("layout: relion or series")
    if s.crop > s.box:
        raise ValueError("crop must be at most the box")
    if s.erase_gold not in ("auto", "off"):
        raise ValueError("erase_gold: auto or off")
    if (s.ctf or "fitted") not in CTF_MODES:
        raise ValueError(f"ctf: {', '.join(CTF_MODES)}")
    if str(s.hand) not in HANDS:
        raise ValueError(f"hand: {', '.join(HANDS)}, not {s.hand!r}")
    if (s.ctf or "fitted") != "fitted" and not s.premultiply_ctf:
        raise ValueError(f"ctf {s.ctf} sets the CTF in the premultiplied weight: premultiply_ctf must be on")
    select = None
    if pj.type in ("Select", "Class2D"):        # 2D classes of tilt-stack particles kept: their picks (tomo_class2d)
        from .tomo_class2d import tomo_behind
        r = tomo_behind(project, pj)
        if r is None:
            raise ValueError(f"{pj.name} holds no tomography particles (a Select of a Class2D on tilt-stack particles)")
        select, pj = pj, r[0]
        if pj.type == "TomoExtract":            # an extraction's picks are its picking job's
            pj = project.job(pj.params["picks"])
    why = link_refusal(project, pj)             # Dynamo picks: on a Celeris tilt series, else refused now
    if why:
        raise ValueError(why)
    params = dict(params_of(s), picks=pj.id, tilts=project.job(tilts).id if tilts else None,
                  select=select.id if select is not None else None)
    return project.new_job("TomoExtract", params, inputs, label or f"bin{s.bin:g}_b{s.box}c{s.crop or s.box}")


def _subsets(cols: dict, regroup_spheres: bool = False) -> np.ndarray:
    """Gold-standard halves: the picks' own (RELION rlnRandomSubset, a refinement's halves; spheres: by object,
    `tomo_pick.sphere_halves`), else the two x-halves of the series (neighbouring particles share background: never
    split them randomly). regroup_spheres: the halves of a spheres pick made again by object (picks made before
    sphere_halves split by sphere id alone: two shells fitted to one vesicle could land in different halves, the same
    membrane images in both half maps)."""
    from .tomo_pick import sphere_halves
    sph = np.asarray(cols["sphere"])
    has_spheres = len(sph) and (sph >= 0).all()
    if regroup_spheres and has_spheres:
        return sphere_halves(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]], sph)
    sub = np.asarray(cols["subset"], np.int8)
    if len(sub) and (sub > 0).all():
        return sub
    if has_spheres:
        return sphere_halves(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]], sph)
    from .tomo_pick import x_halves
    return x_halves(cols["x_a"], cols.get("uid"))


def stack_name(layout: str, series: str, number: int, gen: int = 0) -> str:
    """A particle's stack file relative to the job's data folder. gen: the generation of the series' cut (particles
    column `gen`): 0 the first, as always; a series cut again (a Live session's picks changed) is written as a new
    generation beside the one a running job may still read - never over it."""
    tag = f".g{int(gen):03d}" if gen else ""
    return os.path.join("Subtomograms", series + tag, f"{number}_stack2d.mrcs") if layout == "relion" else \
        os.path.join("Stacks", f"{series}{tag}.mrcs")


def _stack_listing(data_path: str, layout: str, names=()) -> dict[str, list[int]]:
    """{series name: the generations of its stacks on disk (stack_name), sorted} - the stacks folder listed once.
    names: the series asked about; an entry that is one of them exactly is its generation 0, not a generation of a
    shorter name (pos.g123 is the series pos.g123, not pos cut again - TomoImport refuses such names now,
    older projects may hold them)."""
    import re
    d = os.path.join(data_path, "Subtomograms" if layout == "relion" else "Stacks")
    ext = "" if layout == "relion" else ".mrcs"
    pat = re.compile(r"(.+?)(?:\.g(\d{3}))?" + re.escape(ext))
    known = {str(n) for n in names}
    try:
        entries = os.listdir(d)
    except OSError:
        return {}
    out: dict[str, list[int]] = {}
    for e in entries:
        if ext and not e.endswith(ext):
            continue
        base = e[: len(e) - len(ext)]
        if base in known:
            out.setdefault(base, []).append(0)
            continue
        m = pat.fullmatch(e)
        if m:
            out.setdefault(m.group(1), []).append(int(m.group(2) or 0))
    return {k: sorted(v) for k, v in out.items()}


def _generations(data_path: str, layout: str, series: str, listing: dict | None = None) -> list[int]:
    """The generations of a series' stacks on disk (stack_name); listing: _stack_listing's, made once by a caller
    asking for many series (with their names)."""
    return list((_stack_listing(data_path, layout, (series,)) if listing is None else listing).get(series, []))


def _next_gen(data_path: str, layout: str, series: str, listing: dict | None = None) -> int:
    """The generation a cut of this series writes: 0 when none is on disk, else one past the newest."""
    g = _generations(data_path, layout, series, listing)
    return g[-1] + 1 if g else 0


def _lock_fd(job, what: str):
    """An open descriptor of the job's data/NNN/.<what>.lock (created group-writable), None where it cannot be."""
    try:
        os.makedirs(job.data_path, exist_ok=True)
        fd = os.open(os.path.join(job.data_path, f".{what}.lock"), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        return None
    try:
        os.fchmod(fd, 0o666)
    except (OSError, AttributeError):                # (Windows has no fchmod, and no umask that matters)
        pass
    return fd


@contextmanager
def job_lock(job, what: str, exclusive: bool, blocking: bool = True):
    """flock on the extraction's data/NNN/.<what>.lock: yields True (held), False (busy: blocking False) or None (no
    flock here - a file system without it: the caller goes on unlocked). "tables": the particles and ptilts
    tables and the tilt series written together (exclusive) / read together (shared: TomoParticles.load); "stacks":
    the stack files a loaded TomoSet reads (shared, for as long as it reads them) / old generations removed
    (exclusive, never waited for: drop_old_generations)."""
    from . import flocks as fcntl
    fd = _lock_fd(job, what)
    if fd is None:
        yield None
        return
    try:
        try:
            got = fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB)) or None
        except BlockingIOError:
            got = False
        except OSError:
            got = None
        yield got
    finally:
        os.close(fd)


def hold_stacks(job):
    """A shared flock on the extraction's stacks lock, held until the descriptor is closed (None: no flock here) - a
    loaded TomoSet keeps it while it reads the stack files (memory-mapped: as long as it lives)."""
    from . import flocks as fcntl
    fd = _lock_fd(job, "stacks")
    if fd is None:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
    except OSError:
        os.close(fd)
        return None
    return fd


def current_generations(project, job) -> dict:
    """{series name: the generation of its stacks the particles table names now}."""
    from .tomo_io import TiltSeriesSet
    try:
        with job_lock(job, "tables", exclusive=False):
            names = [x["name"] for x in TiltSeriesSet.load(project, job).series]
            tab = project.table(job, "particles")
            if "gen" not in tab.columns:
                return {}
            t = tab.read(columns=["gen"])
    except Exception:                            # noqa: BLE001 - nothing known: nothing removed
        return {}
    out = {}
    for m, g in zip(np.asarray(t["movie"]), np.asarray(t["gen"])):
        if 0 <= int(m) < len(names):
            out[names[int(m)]] = int(g)
    return out


def _table_generations(project, job) -> dict | None:
    """{series name: generation} the particles table names; {} with no table yet; None when unknown (a table made
    before generations, an unreadable one): nothing may be removed then."""
    from .tomo_io import TiltSeriesSet
    if not os.path.isdir(os.path.join(job.path, "particles")):
        return {}
    try:
        with job_lock(job, "tables", exclusive=False):
            tab = project.table(job, "particles")
            if "gen" not in tab.columns:
                return None
            names = [x["name"] for x in TiltSeriesSet.load(project, job).series]
            t = tab.read(columns=["gen"])
    except Exception:                            # noqa: BLE001
        return None
    out = {}
    for m, g in zip(np.asarray(t["movie"]), np.asarray(t["gen"])):
        if 0 <= int(m) < len(names):
            out[names[int(m)]] = int(g)
    return out


def drop_partial_generations(project, job, names, log=print) -> int:
    """At the start of an extraction pass: stacks no table names removed. Left by a pass killed between its stacks and
    its tables, or the last cut of a series a later pass left out of the tables (no particles there now).
    - A generation newer than the table's: nothing reads it (readers read what the tables name), always removed.
    - Any generation of a series the table does not hold: a job that loaded the tables before may still read it, so
      only with no other reader running (drop_old_generations' checks).
    Under the stacks lock (exclusive, never waited for: a reader meanwhile - the next pass tries again); nothing when
    the table's generations are not known. Returns the number of files / folders removed."""
    job = project.job(job)
    cur = _table_generations(project, job)
    if cur is None:
        return 0
    layout = job.params.get("layout", "relion")
    n = 0
    with job_lock(job, "stacks", exclusive=True, blocking=False) as held:
        if held is False:
            return 0
        listing = _stack_listing(job.data_path, layout, names)
        unread = None                            # (asked once, only when a series has left the table)
        for name in names:
            gen = cur.get(name)
            gens = listing.get(name, [])
            if gen is None and gens:
                if unread is None:
                    unread = not _readers_running(project, job) and not (
                        held is None and any(j.type == "TomoRefine3D" for j in _readers_all(project, job)))
                if not unread:
                    continue
            for g in gens:
                if gen is not None and g <= gen:
                    continue
                n += _remove_generation(job, layout, name, g)
    if n:
        log(f"[{job.name}] {n} stacks of an unfinished earlier pass removed")
    return n


def _remove_generation(job, layout: str, name: str, g: int) -> int:
    if layout == "series":                       # its RELION 5 per-particle stacks (write_relion_stacks) go with it
        shutil.rmtree(os.path.join(job.data_path, os.path.dirname(stack_name("relion", name, 1, g))), ignore_errors=True)
    p = os.path.join(job.data_path, os.path.dirname(stack_name(layout, name, 1, g)) if layout == "relion"
                     else stack_name(layout, name, 0, g))
    if layout == "relion":
        if not os.path.isdir(p):
            return 0
        shutil.rmtree(p, ignore_errors=True)
        return 1
    try:
        os.remove(p)
    except OSError:
        return 0
    return 1


def _readers_running(project, job) -> list:
    """Other running jobs that read this extraction's stacks: it is their input, or their input's stacks (a
    refinement from an earlier pose job of these particles)."""
    df = project.jobs()
    running = [project.job(int(i)) for i in df["id"][df["status"] == "running"] if int(i) != job.id]

    def reads(j):
        for i in j.inputs or []:
            if int(i) == job.id:
                return True
            try:
                src = project.job(int(i))
            except Exception:                        # noqa: BLE001 - an input gone
                continue
            if str(src.params.get("stacks") or "") == str(job.id):
                return True
        return False
    # (a Live refinement runs for the whole session: it holds the stacks lock only while a round reads them)
    return [j for j in running if reads(j) and not (j.type == "TomoRefine3D" and j.params.get("live"))]


def drop_old_generations(project, job, current: dict | None = None, log=print, own: int | None = None) -> int:
    """Stacks of earlier generations of each series removed - only when nothing reads them: no running job reads this
    extraction outside the stacks lock (a batch job on it), and no loaded set holds the lock (a Live refinement's
    round: it reads the generation it loaded until it ends). Called after each extraction pass, after each Live round
    and when either job ends. current {series name: its generation now} (None: from the particles table); only
    generations older than it go (a newer one is being written: the extraction holds the lock meanwhile). own: the
    calling job (a refinement cleaning up at its end is not a reader of what it read). Returns the number of files /
    folders removed."""
    job = project.job(job)
    if [r for r in _readers_running(project, job) if r.id != own]:
        return 0
    with job_lock(job, "stacks", exclusive=True, blocking=False) as held:
        if held is False:
            return 0
        if held is None and any(j.type == "TomoRefine3D" and j.id != own for j in _readers_all(project, job)):
            return 0                             # (no flock here: never under a running refinement)
        return _drop(project, job, current_generations(project, job) if current is None else current, log)


def _readers_all(project, job) -> list:
    df = project.jobs()
    out = []
    for i in df["id"][df["status"] == "running"]:
        j = project.job(int(i))
        if j.id != job.id and job.id in [int(x) for x in j.inputs or []]:
            out.append(j)
    return out


def _series_names(project, job) -> set:
    """The names of the extraction's tilt series (set() when unreadable): told to _stack_listing."""
    from .tomo_io import TiltSeriesSet
    try:
        return {x["name"] for x in TiltSeriesSet.load(project, job).series}
    except Exception:                            # noqa: BLE001
        return set()


def _drop(project, job, current: dict, log=print) -> int:
    layout = job.params.get("layout", "relion")
    listing = _stack_listing(job.data_path, layout, set(current) | _series_names(project, job))
    n = 0
    for name, gen in current.items():
        for g in listing.get(name, []):
            if g >= gen:                         # (only older ones: a newer one is the cut being written now - the
                continue                         # tables name it once the pass ends)
            n += _remove_generation(job, layout, name, g)
    if n:
        log(f"[{job.name}] {n} stacks of earlier cuts removed")
    return n


def _extract_one(project, job, s, g, src, pick_set, by_name, regroup, pts: int, cols: dict, dev, log=print,
                 listing: dict | None = None, shifts: str = "") -> dict:
    """One tilt series' particles cut on dev and written: its rows of the particles / ptilts tables (P, T), the
    visible-frame strings, its summary row; {warning} for a series not in the tilt series extracted from."""
    import mrcfile
    from .tomo_align import mic_apix
    mj = None
    name = pick_set.series[pts]["name"]
    if name not in by_name:
        return dict(warning=f"{name}: not in the tilt series extracted from")
    ts = by_name[name]
    ser = src.series[ts]
    if not ser.get("aligned"):
        raise ValueError(f"{name} is not aligned")
    if g.premultiply and not ser.get("ctf"):
        raise ValueError(f"{name}: no CTF for the tilts (TomoMotionCtf, or a RELION CtfFind star; or set "
                         "premultiply_ctf off)")
    t0 = time.time()
    X = np.c_[cols["x_a"], cols["y_a"], cols["z_a"]].astype(np.float64)
    rows_all = src.geometry(ts)[0]
    apix = mic_apix(project, src, ts)
    with mrcfile.open(src.file(project, ts, "micrograph", rows_all[0]), header_only=True, permissive=True) as m:
        shape = (int(m.header.ny), int(m.header.nx))
    ish = None
    if s.local_shifts:
        from .tomo_warp import image_shifts, motion_job
        # a TomoPolish with per-particle motion of these picks in the tilts' lineage: its positions (totals);
        # else the refinement's own shifts plus those its extraction was cut at
        mj = motion_job(project, job.params.get("tilts"), job.params["picks"])
        ish = image_shifts(project, mj if mj is not None else job.params["picks"], cols["uid"],
                           np.asarray(src.tilts["tilt_uid"])[rows_all])
    if getattr(s, "image_shifts", ""):
        ext = file_shifts(s.image_shifts, cols["uid"], np.asarray(src.tilts["tilt_uid"])[rows_all],
                          expect=(shifts or "")[5:] or None)
        ish = ext if ish is None else ish + ext
    plan = plan_series(src, ts, X, apix, shape, g, s.max_dose, s.min_frames, image_shifts=ish,
                       hand=getattr(s, "hand", "auto"))
    kept = np.flatnonzero(plan.keep)
    ish_k = np.zeros(plan.xy.shape) if ish is None else np.asarray(ish, np.float64)[:, kept]
    n = len(kept)
    sub = _subsets(cols, regroup)[kept]
    need = np.flatnonzero(plan.vis.any(1))
    # the tilts some particle sees, on the GPU at once: as stored (float16 files lose nothing), float32 files
    # as float32 unless they would take more than a third of the free memory
    small = gpu.is_gpu(dev) and len(need) * shape[0] * shape[1] * 4 > gpu_free(dev) / 3
    images = {}
    from . import goldmask
    gold_ser = None                                  # the gold record: this tilt series', else the picks' (tomograms)
    if getattr(s, "erase_gold", "off") != "off":
        gold_ser = next((x for x in (ser, pick_set.series[pts]) if (x.get("gold") or {}).get("erase")), None)
    n_gold = 0
    tuid = np.asarray(src.tilts["tilt_uid"], np.int64)
    for t in need:
        with mrcfile.open(src.file(project, ts, "micrograph", plan.rows[t]), permissive=True) as m:
            dt = np.float16 if m.data.dtype == np.float16 or small else np.float32
            images[int(t)] = torch.as_tensor(np.array(m.data, dt), device=dev)
        mk = None if gold_ser is None else goldmask.tilt_marks(project, src, ts, plan.rows[t], gold_ser)
        if mk is not None:                           # (the pixels TomoReconstruct filled: the same seed)
            images[int(t)] = goldmask.erase(images[int(t)], mk[0], mk[1], apix,
                                            seed=goldmask.noise_seed(int(tuid[plan.rows[t]]), "micrograph"), device=dev)
            n_gold += len(mk[1])
    optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
    nf = plan.vis.sum(0).astype(np.int32)
    first = np.concatenate([[0], np.cumsum(nf)[:-1]])[:n].astype(np.int64) if s.layout == "series" else np.zeros(n, np.int64)
    gen = _next_gen(job.data_path, s.layout, name, listing)  # (a new file for a series cut again: a running round reads the old)
    # the disk these stacks take, checked before any is written (a full disk stops every job and program on it)
    with scratch.promise(job.data_path, stack_bytes(nf, g.out_box, s.dtype, s.layout),
                         f"the particle stacks of {name} in {job.name}",
                         "free space on that disk, or extract with a larger bin, a smaller crop or a lower max_dose"):
        series_stack = None
        if s.layout == "series" and n:
            p = os.path.join(job.data_path, stack_name("series", name, 0, gen))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            series_stack = mrcfile.new_mmap(p, (int(nf.sum()), g.out_box, g.out_box),
                                            mrc_mode=12 if s.dtype == "float16" else 2, overwrite=True)
            series_stack.voxel_size = apix * g.bin

        def sink(a, stacks):
            for i, st in enumerate(stacks):
                p = os.path.join(job.data_path, stack_name("relion", name, int(kept[a + i]) + 1, gen))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                project.write_mrc(p, st, apix * g.bin, s.dtype)
        try:
            extract_series(images, plan, optics, g, dev, sink=sink, log=log,
                           store_half=series_stack is not None and s.dtype == "float16",
                           destination=series_stack.data if series_stack is not None else None)
        finally:
            if series_stack is not None:
                series_stack.close()
    del images
    if gpu.is_gpu(dev):
        gpu.empty_cache()
    P, T = {}, {}
    for k, v in (("uid", cols["uid"][kept]), ("number", (kept + 1).astype(np.int32)),
                 ("x_a", X[kept, 0]), ("y_a", X[kept, 1]), ("z_a", X[kept, 2]), ("subset", sub),
                 ("n_frames", nf), ("first", first), ("gen", np.full(n, gen, np.int16))):
        P[k] = np.asarray(v)
    for k in ("sub_rot", "sub_tilt", "sub_psi", "rot", "tilt", "psi", "tilt_prior", "psi_prior", "sphere", "score"):
        P[k] = np.asarray(cols[k])[kept]
    P_t = np.full(n, ts, np.int32)
    pp, tt = np.nonzero(plan.vis.T)                          # (particle, tilt) pairs in stack order
    frame = np.concatenate([np.arange(c) for c in nf]) if n else np.zeros(0, int)
    tu = np.asarray(src.tilts["tilt_uid"])[plan.rows]
    for k, v in (("uid", cols["uid"][kept][pp]), ("tilt_uid", tu[tt]), ("row", tt.astype(np.int16)),
                 ("frame", frame.astype(np.int16)), ("x_px", plan.xy[tt, pp, 0]), ("y_px", plan.xy[tt, pp, 1]),
                 ("depth_a", plan.depth[tt, pp]), ("defocus_u", plan.ctf[tt, pp, 0]),
                 ("defocus_v", plan.ctf[tt, pp, 1]), ("defocus_angle", plan.ctf[tt, pp, 2]),
                 ("pre_exposure", plan.pre[tt]), ("ctf_scale", plan.ctf[tt, pp, 3]),
                 ("ctf_bfactor", plan.ctf[tt, pp, 4]),
                 ("shift_dx_a", plan.shift[tt, pp, 0]), ("shift_dy_a", plan.shift[tt, pp, 1]),
                 ("ishift_dx_a", ish_k[tt, pp, 0]), ("ishift_dy_a", ish_k[tt, pp, 1])):
        T[k] = np.asarray(v)
    T_t = np.full(len(pp), ts, np.int32)
    vis = ["[" + ",".join("1" if v else "0" for v in plan.vis[:, i]) + "]" for i in range(n)]
    per = dict(name=name, picks=int(len(X)), particles=n, removed=int(len(X) - n),
               frames_mean=round(float(nf.mean()), 1) if n else 0, seconds=round(time.time() - t0, 1))
    moved = np.hypot(plan.shift[..., 0], plan.shift[..., 1])[plan.vis] if n else np.zeros(0)
    per["shift_median_a"] = round(float(np.median(moved)), 2) if len(moved) else 0.0
    if gold_ser is not None:
        per["gold_disks"] = int(n_gold)
    log(f"[{job.name}] {name}: {n} particles ({len(X) - n} too close to the edge in every tilt), "
        f"{nf.mean() if n else 0:.1f} tilts each"
        + (f", cut at corrected positions (|shift| median {per['shift_median_a']:.2f} Å)" if moved.any() else "")
        + (f", {n_gold} gold disks erased" if gold_ser is not None else "")
        + f" ({time.time() - t0:.1f} s)")
    return dict(ts=ts, P=P, T=T, P_t=P_t, T_t=T_t, vis=vis, per=per, apix=apix, ish=ish is not None,
                motion=ish is not None and mj is not None)


def stack_bytes(nf, crop: int, dtype: str, layout: str) -> int:
    """Disk a series' particle stacks take: every particle's frames (nf, per particle) of crop x crop pixels at dtype,
    with an MRC header per file (one per particle for layout relion, one for the series)."""
    nf = np.asarray(nf, np.int64)
    per = 2 if str(dtype) == "float16" else 4
    files = len(nf) if layout != "series" else int(len(nf) > 0)
    return int(nf.sum()) * int(crop) * int(crop) * per + 1024 * files


def room_warning(src, pick_set, by_name, items, g, s, job) -> str:
    """'' unless the stacks of these picks ((series index, columns) of pick_set) could need more disk than is free
    beyond the reserve (scratch.room): every pick in every tilt within max_dose - an upper bound (picks near the
    edge lose tilts), so a warning; each series is refused exactly before it is written (stack_bytes)."""
    n_img = n_part = 0
    for pts, cols in items:
        ts = by_name.get(pick_set.series[pts]["name"])
        if ts is None:
            continue
        try:
            rows = src.geometry(ts)[0]
        except (KeyError, IndexError, ValueError):
            continue
        pre = np.asarray(src.column("pre_exposure"), np.float64)[rows]
        n_t = int((pre <= s.max_dose).sum()) if s.max_dose > 0 else len(rows)
        n = len(np.asarray(cols["uid"]))
        n_img += n * n_t
        n_part += n
    need = n_img * g.out_box * g.out_box * (2 if str(s.dtype) == "float16" else 4) + \
        1024 * (n_part if s.layout != "series" else len(items))
    free = scratch.room(job.data_path)
    if need <= free:
        return ""
    return (f"the stacks of {n_part:,} picks may need up to {need / 1e9:.1f} GB and {max(free, 0.0) / 1e9:.1f} GB is "
            "free on the disk beyond its reserve: a tilt series that does not fit stops the job before it is written "
            "- free space, or extract with a larger bin, a smaller crop or a lower max_dose")


_FILE_SHIFTS: dict = {}


def _shifts_bytes(path: str) -> tuple[bytes, str]:
    """An image_shifts file's bytes and its identity (the SHA-1 of those bytes): what the cuts were made from and the
    key of the series cut from it (shifts_source) are one and the same, whatever the file's size or time stamp."""
    import hashlib
    from .moviejobs import _wsl
    p = _wsl(path)
    if not os.path.isfile(p):
        raise ValueError(f"image_shifts: no file {path}")
    with open(p, "rb") as fh:
        data = fh.read()
    return data, hashlib.sha1(data).hexdigest()


def file_shifts(path: str, uids, tilt_uids, expect: str | None = None) -> np.ndarray:
    """TomoExtract image_shifts: the shifts (Å) of particles uids (P,) in tilts tilt_uids (T,) from an .npz of uid,
    tilt_uid, dx_a, dy_a -> (T, P, 2), zero where the file has no entry. Parsed once per content (_shifts_bytes);
    expect: the identity the extraction's keys hold (a file changed since is refused)."""
    import io
    data, key = _shifts_bytes(path)
    if expect is not None and key != expect:
        raise ValueError(f"image_shifts {path}: the file changed during the extraction - run it again")
    tab = _FILE_SHIFTS.get(key)
    if tab is None:
        with np.load(io.BytesIO(data)) as z:
            miss = [c for c in ("uid", "tilt_uid", "dx_a", "dy_a") if c not in z.files]
            if miss:
                raise ValueError(f"image_shifts {path}: no {', '.join(miss)} (an .npz of uid, tilt_uid, dx_a, dy_a)")
            u = np.asarray(z["uid"], np.int64)
            t = np.asarray(z["tilt_uid"], np.int64)
            d = np.c_[np.asarray(z["dx_a"], np.float64), np.asarray(z["dy_a"], np.float64)]
        if not np.isfinite(d).all():
            raise ValueError(f"image_shifts {path}: shifts that are not finite")
        o = np.lexsort((t, u))
        tab = _FILE_SHIFTS[key] = (u[o], t[o], d[o])
    u, t, d = tab
    uids = np.asarray(uids, np.int64)
    tilt_uids = np.asarray(tilt_uids, np.int64)
    out = np.zeros((len(tilt_uids), len(uids), 2))
    if not len(u) or not len(uids) or not len(tilt_uids):
        return out
    U, TT = np.meshgrid(uids, tilt_uids)                       # (T, P)
    # pairs sorted by (uid, tilt_uid): one search on a combined key (uid rank, tilt_uid)
    lo = np.searchsorted(u, U.ravel(), side="left")
    hi = np.searchsorted(u, U.ravel(), side="right")
    flat = out.reshape(-1, 2)
    for j in np.flatnonzero(hi > lo):
        k = lo[j] + np.searchsorted(t[lo[j]:hi[j]], TT.ravel()[j])
        if k < hi[j] and t[k] == TT.ravel()[j]:
            flat[j] = d[k]
    return out


APIX_TOL = 1e-3     # relative difference of tilt-image pixel sizes taken as one (float32 MRC headers: ~1e-7)


def common_apix(project, ts_set, series, where: str) -> float:
    """The one pixel size (Å) of the tilt images of tilt series `series` (indices into ts_set), or ValueError when
    they differ by more than APIX_TOL: a particle set holds one box in pixels, and TomoSet / the 3D jobs take one
    pixel size for all its images (series cut at another pixel size would be read at the wrong scale)."""
    from .tomo_align import mic_apix
    a = {int(t): mic_apix(project, ts_set, int(t)) for t in series}
    if not a:
        return 0.0
    lo, hi = min(a.values()), max(a.values())
    if hi - lo > APIX_TOL * lo:
        by = {}
        for t, v in a.items():
            by.setdefault(round(v, 4), []).append(ts_set.series[t]["name"])
        listing = "; ".join(f"{v:g} Å: {', '.join(n[:3])}{' ...' if len(n) > 3 else ''} ({len(n)})"
                            for v, n in sorted(by.items()))
        raise ValueError(f"{where}: the tilt series have different pixel sizes ({listing}). One particle set needs one "
                         f"pixel size: extract the series of each pixel size in a TomoExtract of their own (picks of "
                         f"those series only), or bring the tilt series to one pixel size first")
    return a[min(a)]


def dropped_picks(project, pick_job, picks: dict, include: bool, log=print) -> tuple:
    """A refinement's particles left out of its map by drop_frac (its poses/ column low_fit; a TomoRefine3D made
    before that column: the not-used ones that are not duplicates by its own rule, jobs.drop_duplicates at its
    duplicate distance). Returns (picks | None, included, left out): include, the picks with them added back (picks
    of the job's other particles as `picks` has them); else (None, 0, their count). (None, 0, 0) for picks of any
    other job, or none dropped."""
    from .tomo_pick import load_picks
    from .tomo_refine import POSE_JOBS
    if pick_job.type not in POSE_JOBS or not os.path.isdir(os.path.join(pick_job.path, "poses")):
        return None, 0, 0
    q = project.table(pick_job, "poses").read()
    uid = np.asarray(q["uid"], np.int64)
    if "low_fit" in q:
        low = np.asarray(q["low_fit"], bool)
    else:
        summ = project.summary_of(pick_job) or {}
        if not int(summ.get("low_fit_removed") or 0):
            return None, 0, 0
        low = ~np.asarray(q["used"], bool)
        dist = float(summ.get("duplicate_distance_a") or 0.0)
        if dist > 0 and not summ.get("duplicates_kept"):
            from .jobs import drop_duplicates
            allp = load_picks(project, pick_job, keep_only=False)
            u_ = np.concatenate([np.asarray(c["uid"], np.int64) for c in allp.values()]) if allp else np.zeros(0, int)
            X_ = np.concatenate([np.c_[c["x_a"], c["y_a"], c["z_a"]] for c in allp.values()]) if allp else np.zeros((0, 3))
            t_ = np.concatenate([np.full(len(c["uid"]), t) for t, c in allp.items()]) if allp else np.zeros(0, int)
            f_ = np.concatenate([np.asarray(c["score"], np.float64) for c in allp.values()]) if allp else np.zeros(0)
            dup_ok = dict(zip(u_.tolist(), drop_duplicates(X_, t_, f_, dist).tolist()))
            low &= np.array([dup_ok.get(int(u), True) for u in uid], bool)
    n_low = int(low.sum())
    if not n_low:
        return None, 0, 0
    if not include:
        log(f"[tomo extract] {n_low:,} particles {pick_job.name} left out of its map by drop_frac not cut again "
            "(include_dropped off)")
        return None, 0, n_low
    back = set(uid[low].tolist())
    allp = load_picks(project, pick_job, keep_only=False)
    out = {}
    for t, c in allp.items():
        u_ = np.asarray(c["uid"], np.int64)
        k = np.asarray(c["keep"], bool) | np.isin(u_, list(back))
        if k.any():
            out[t] = {col: np.asarray(v)[k] for col, v in c.items()}
    log(f"[tomo extract] {n_low:,} particles {pick_job.name} left out of its map by drop_frac cut again at their last "
        f"poses (include_dropped): {sum(len(c['uid']) for c in out.values()):,} particles")
    return out, n_low, 0


@logged
@series_live_cleared
def run_tomo_extract(project, job, log=print) -> dict:
    """The particles' tilt stacks, one tilt series at a time on each of the job's GPUs (its gpus setting:
    gpu.job_devices, multigpu.map_devices); the tables, in series order as on one GPU, on this thread.
    tomo_stream.run: one pass, or passes as a Live session's picks come; the series an earlier run of this job cut
    from the same picks and tilt series are kept (_extract_key)."""
    from .tomo_stream import run
    out = run(project, job, lambda: _extract_pass(project, project.job(job), log), log, input_key="picks")
    try:                                         # (the end: earlier cuts no running round still reads)
        drop_old_generations(project, job, log=log)
    except Exception as e:                       # noqa: BLE001 - never fails the job
        log(f"[{project.job(job).name}] earlier cuts not removed: {e!r}")
    return out


def shifts_source(project, job, s) -> str:
    """What moves the cuts besides the picks and the tilt series: the image_shifts file's content identity
    (_shifts_bytes; "" without a file), a file that can be replaced between runs of the job. Each cut series records
    it (extract_shifts); _kept_series compares it, and file_shifts refuses a file whose identity changed since.
    (local_shifts reads finished jobs fixed by the job's inputs: nothing here.)"""
    if not getattr(s, "image_shifts", ""):
        return ""
    return "file:" + _shifts_bytes(s.image_shifts)[1]


def _shifts_now(project, job, s):
    """The image_shifts identity now, read once and only when asked (shifts_source): None while the file is missing
    (cuts made from it are kept as they are; cutting again refuses)."""
    memo = []

    def now():
        if not memo:
            try:
                memo.append(shifts_source(project, job, s))
            except ValueError:
                memo.append(None)
        return memo[0]
    return now


def _extract_key(pick_set, pts: int, cols: dict, src, by_name) -> str:
    """What a series' particles are cut from: its picks job's record and picks, its tilt series' record and rows
    (the image_shifts file: extract_shifts, beside it)."""
    import hashlib
    from .tomo_stream import _jsonable, series_hash
    h = hashlib.sha1()
    h.update(json.dumps(pick_set.series[pts], sort_keys=True, default=_jsonable).encode())
    for c in sorted(cols):
        v = np.asarray(cols[c])
        h.update(c.encode())
        h.update(np.ascontiguousarray(v.astype(np.float64) if v.dtype.kind in "fiub" else v).tobytes())
    i = by_name.get(pick_set.series[pts]["name"])
    if i is not None and src is not pick_set:
        h.update(series_hash(src, i).encode())
    return h.hexdigest()


def _extract_pass(project, job, log=print) -> dict:
    """One extraction pass (_extract_pass_body); the stacks lock it holds while it writes new generations given back
    however the pass ends."""
    from contextlib import ExitStack
    held = ExitStack()
    try:
        return _extract_pass_body(project, job, log, held)
    finally:
        held.close()


def _extract_pass_body(project, job, log, held) -> dict:
    from .tomo_io import TiltSeriesSet
    from .tomo_pick import load_picks
    s = settings_of(job, TomoExtractSettings)
    g = ExtractGeometry(s.bin, s.box, s.crop, s.invert, s.premultiply_ctf, s.circle_crop, getattr(s, "ctf", "fitted"))
    pick_job = project.job(job.params["picks"])
    picks = load_picks(project, pick_job)
    warnings = []
    dyn = linked_picks(project, pick_job, picks)    # Dynamo picks: re-keyed by the linked series (same frame)
    if dyn is not None:
        pick_set, picks, free = dyn
        if free:
            warnings.append(f"{len(free)} tomograms of {pick_job.name} belong to no tilt series "
                            f"({', '.join(free[:6])}{' ...' if len(free) > 6 else ''}): their picks left out "
                            f"({LINK_MESSAGE})")
            log(f"[{job.name}] warning: {warnings[-1]}")
    else:
        pick_set = TiltSeriesSet.load(project, job.params["picks"])
    low_fit = dropped_picks(project, pick_job, picks, bool(getattr(s, "include_dropped", False)), log=log)
    if low_fit[0] is not None:
        picks = low_fit[0]
    src = TiltSeriesSet.load(project, job.params["tilts"]) if job.params.get("tilts") else pick_set
    from .tomo_io import image_frame_angles, note_angles   # (strip angles of a TomoMotionCtf before CTF_ANGLE_MODEL 2)
    angles = image_frame_angles(project, src, reader=job, log=lambda m: log(f"[{job.name}] {m}"))
    w_anc = ancestor_ctf_warning(project, job.params.get("select") or job.params["picks"], s,
                                 src if job.params.get("tilts") else None)
    if w_anc:
        warnings.append(w_anc)
        log(f"[{job.name}] warning: {w_anc}")
    from .tomo_warp import unapplied_fields
    try:                                        # (a check that only warns never fails the extraction)
        w_f = unapplied_fields(project, job.params.get("tilts"), job.params.get("picks"), bool(s.local_shifts))
    except Exception as e:
        w_f = None
        log(f"[{job.name}] the check of the tilt series' per-image positions was skipped: {e!r}")
    if w_f:
        warnings.append(w_f)
        log(f"[{job.name}] warning: {w_f}")
    by_name = {ser["name"]: i for i, ser in enumerate(src.series)}
    drop_partial_generations(project, job, sorted(set(by_name) | {x["name"] for x in pick_set.series}), log)
    if job.params.get("select"):                # a Select of 2D classes: only its particles (by uid)
        from .tomo_class2d import selected_uids
        keep_u = selected_uids(project, job.params["select"])
        if keep_u is not None:
            picks = {t: {c: np.asarray(v)[np.isin(np.asarray(cols["uid"], np.int64), keep_u)] for c, v in cols.items()}
                     for t, cols in picks.items()}
            log(f"[{job.name}] {sum(len(c['uid']) for c in picks.values()):,} picks of {pick_job.name} in "
                f"{project.job(job.params['select']).name}")
    # (a TomoHandPick's halves are its own: objects sampled from one model stay together, set when it was confirmed)
    # a TomoPick made since its halves are kept per uid (tomo_pick.HALVES_KEY) keeps them; older ones: by object again
    from .tomo_pick import HALVES_KEY
    regroup = pick_job.type == "TomoPick" and pick_job.params.get("mode") in ("spheres", "annotations") and \
        not project.summary_of(pick_job).get(HALVES_KEY)
    t_all = time.time()
    P_cols = {k: [] for k in ("uid", "number", "x_a", "y_a", "z_a", "sub_rot", "sub_tilt", "sub_psi", "rot", "tilt",
                              "psi", "tilt_prior", "psi_prior", "subset", "sphere", "score", "n_frames", "first",
                              "gen")}
    T_cols = {k: [] for k in ("uid", "tilt_uid", "row", "frame", "x_px", "y_px", "depth_a", "defocus_u", "defocus_v",
                              "defocus_angle", "pre_exposure", "ctf_scale")}
    T_cols.update(ctf_bfactor=[], shift_dx_a=[], shift_dy_a=[], ishift_dx_a=[], ishift_dy_a=[])
    P_ts, T_ts, per, vis_strings = [], [], [], {}
    n_ish = n_motion = 0
    from . import progress
    from .multigpu import UnitLog, describe, map_devices
    devs = gpu.job_devices(getattr(s, "gpus", "auto"))
    steps = progress.Steps(len(picks), "tilt series", log=log, tag=f"[{job.name}]", what="tilt series",
                           workers=len(devs))
    ulog = UnitLog(log)                                              # each worker's lines name its tilt series
    items = sorted(picks.items())
    if len(devs) > 1:
        log(f"[{job.name}] {len(items)} tilt series on {describe(devs)}, one at a time on each")
    res = {}
    from .tomo_live import LiveSeries                # each series' particles as it finishes, for the job page (tomoview)
    live = LiveSeries(job, [pick_set.series[t]["name"] for t, _ in items], "particles", log)
    keys = {pts: _extract_key(pick_set, pts, c, src, by_name) for pts, c in items}
    shifts_now = _shifts_now(project, job, s)
    kept = _kept_series(project, job, src, pick_set, by_name, keys, log,
                        shifts_now=shifts_now if getattr(s, "image_shifts", "") else None)
    for pts, r in kept.items():
        res[pts] = r
        live.done(r["per"]["name"], r["P"], r["per"])
    if kept and all(pts in kept for pts, _ in items) and \
            len(TiltSeriesSet.load(project, job).series) == len(src.series):
        if s.layout == "series" or relion_refusal(job):    # (as a pass that cuts: no RELION star of its own)
            with job_lock(job, "export", exclusive=True):  # (never under an export of the job)
                shutil.rmtree(os.path.join(job.path, "relion"), ignore_errors=True)
        return {k: v for k, v in project.summary_of(job).items() if k != "live"}
    w_room = room_warning(src, pick_set, by_name, [(t, c) for t, c in items if t not in kept], g, s, job)
    if w_room:                                      # (each series is checked again, exactly, before it is written)
        warnings.append(w_room)
        log(f"[{job.name}] warning: {w_room}")

    def took(pts, r):
        res[pts] = r
        if "per" in r:                               # (what a later run keeps: _kept_series)
            ser_ = src.series[r["ts"]]
            ser_["extract_key"] = keys[pts]
            ser_["extract_shifts"] = shifts
            ser_["extract_stats"] = dict(r["per"], _apix=float(r["apix"]), _ish=bool(r["ish"]),
                                         _motion=bool(r["motion"]))
            vd = os.path.join(job.data_path, "visible")
            os.makedirs(vd, exist_ok=True)
            with open(os.path.join(vd, f"{ser_['name']}.json"), "w", encoding="utf-8") as f:
                json.dump(r["vis"], f)
        steps(len(res))
        if "per" in r:
            live.done(r["per"]["name"], r["P"], r["per"])
        else:
            live.skip([pick_set.series[pts]["name"]])
    common_apix(project, src, [by_name[pick_set.series[t]["name"]] for t, _ in items
                               if pick_set.series[t]["name"] in by_name], job.name)
    # (one listing for every series' next generation)
    listing = _stack_listing(job.data_path, s.layout, set(by_name) | {x["name"] for x in pick_set.series})
    shifts = shifts_source(project, job, s) if any(t not in kept for t, _ in items) else ""   # (cutting: the file
    #                                                                     must be there; its identity as cut, recorded)
    fd = hold_stacks(job)                    # (shared, while new generations are written and until the tables name
    if fd is not None:                       # them: no clean-up - a refinement round's - removes them meanwhile)
        held.callback(os.close, fd)
    map_devices(devs, [t for t, _ in items if t not in kept],
                lambda dev, pts: _extract_one(project, job, s, g, src, pick_set, by_name, regroup, pts, picks[pts],
                                              dev, ulog, listing=listing, shifts=shifts), done=took,
                label=lambda pts: pick_set.series[pts]["name"], log=ulog, steps=steps)
    apix = None
    for pts, _ in items:                                             # (in series order, whichever GPU finished first)
        r = res[pts]
        if "warning" in r:
            warnings.append(r["warning"])
            continue
        for k, v in r["P"].items():
            P_cols[k].append(v)
        for k, v in r["T"].items():
            T_cols[k].append(v)
        P_ts.append(r["P_t"])
        T_ts.append(r["T_t"])
        vis_strings[r["ts"]] = r["vis"]
        per.append(r["per"])
        apix = r["apix"]
        n_ish += r["ish"]
        n_motion += r["motion"]
    halves, lopsided = half_counts([(res[pts]["per"]["name"], res[pts]["P"]["subset"]) for pts, _ in items
                                    if "P" in res[pts]])
    if lopsided:
        warnings.append(lopsided)
        log(f"[{job.name}] warning: {lopsided}")
    w_crop = crop_warning(pick_job.params.get("diameter_a"), g.out_box, float(apix or 0) * g.bin, pick_job.name)
    if w_crop:
        warnings.append(w_crop)
        log(f"[{job.name}] warning: {w_crop}")
    dt = dict(uid=np.int64, number=np.int32, subset=np.int8, sphere=np.int32, n_frames=np.int32, first=np.int64,
              tilt_uid=np.int64, row=np.int16, frame=np.int16, gen=np.int16)
    for k, r in kept.items():                                       # (their record as the earlier run left it)
        src.series[r["ts"]].update(extract_key=keys[k], extract_stats=r["stats"])
    with job_lock(job, "tables", exclusive=True):   # (a reader sees both tables and the series of one pass:
        # TomoParticles.load reads them under the shared lock - one after the other it found a ptilts uid the
        # particles table did not hold yet: KeyError)
        for name, C, T in (("particles", P_cols, P_ts), ("ptilts", T_cols, T_ts)):
            data = {k: np.concatenate(v).astype(dt.get(k, np.float32)) if v else np.zeros(0, dt.get(k, np.float32))
                    for k, v in C.items()}
            movie = np.concatenate(T) if T else np.zeros(0, np.int32)
            p = os.path.join(job.path, name)
            if kept and os.path.isdir(p) and (name != "particles" or "gen" in project.table(job, name).columns):
                # rows of the new series appended (each replaces its own): a job
                tab = project.table(job, name)          # reading this one as it runs never finds the table emptied
                have = {int(m) for m in np.unique(tab.read(columns=["uid"])["movie"])}
                want = set(int(m) for m in np.unique(movie))
                if have - want:
                    tab.drop(sorted(have - want))
                new = {int(res[pts]["ts"]) for pts, _ in items if pts not in kept and "P" in res[pts]}
                for m in sorted(new):
                    k = movie == m
                    tab.append(m, {c: v[k] for c, v in data.items()})
                continue
            if os.path.isdir(p):
                shutil.rmtree(p)
            project.table(job, name).write(data, movie)
        src.save(job)
    live.remove()
    gens = {}
    for pts, _ in items:
        r = res[pts]
        if "P" in r and len(r["P"].get("gen", ())):
            gens[r["per"]["name"]] = int(np.asarray(r["P"]["gen"])[0])
    held.close()                             # (the tables name the new generations: the hold goes before the drop)
    drop_old_generations(project, job, gens, log)
    refused = relion_refusal(job)
    with job_lock(job, "export", exclusive=True):   # (relion/ changes only outside an export of the job)
        if s.layout == "series" or refused:  # no RELION star naming stacks that do not exist yet (export writes both),
            shutil.rmtree(os.path.join(job.path, "relion"), ignore_errors=True)   # nor one RELION would misread
        else:
            relion_notes = []
            write_relion_particles(project, job, src, s, g, vis_strings, notes=relion_notes)
            for x in relion_notes:
                log(f"[{job.name}] warning: {x}")
                warnings.append(x)
    try:
        from .plots_tomo_sta import stacks_figure
        tp = TomoParticles.load(project, job)
        if tp.n:
            stacks_figure(job.out("stacks.png"), tp, title=f"{job.name} · tilt stacks")
    except Exception as e:                                           # a figure never fails a job
        log(f"[{job.name}] figure: {e!r}")
    summ = dict(particles=int(sum(p["particles"] for p in per)), removed=int(sum(p["removed"] for p in per)),
                tilt_series=len(per), apix=round(float(apix * g.bin), 4) if per else None, box=g.box, crop=g.out_box,
                frames_mean=round(float(np.mean([p["frames_mean"] for p in per])), 1) if per else 0,
                layout=s.layout, series=per[:50], seconds=round(time.time() - t_all, 1), warnings=warnings,
                image_shifts=bool(n_ish), particle_motion=bool(n_motion), warped="warp_n" in src.tilts and bool(np.any(src.tilts["warp_n"])))
    summ["halves"] = halves
    if low_fit[1] or low_fit[2]:                 # (a refinement's drop_frac particles: cut again or left out)
        summ["low_fit_included" if getattr(s, "include_dropped", False) else "low_fit_left_out"] = \
            int(low_fit[1] or low_fit[2])
    w_pix = pixel_note(project, pick_job, summ.get("apix"), g.out_box, g.box)
    if w_pix:                                       # (a note, not a warning)
        summ["pixel_check"] = w_pix
        log(f"[{job.name}] note: {w_pix['note']}")
    if s.layout == "series" and summ["particles"]:
        summ["relion_export"] = series_export_note(project, job)
    summ["ctf"], summ["hand"] = getattr(s, "ctf", "fitted"), getattr(s, "hand", "auto")
    note_angles(summ, angles)
    if summ["ctf"] != "fitted":
        warnings.append(f"ctf {summ['ctf']}: the tilt images are weighted by "
                        + ("sign(CTF) only" if summ["ctf"] == "flip" else "the dose weight alone, without their CTF")
                        + " - maps from these stacks are not CTF-corrected (a test of the CTF), and RELION reads the "
                          "stacks as premultiplied by the fitted CTF")
    if refused:                                  # (no RELION 5 files: the export refuses with the same sentence)
        summ["relion_export"] = refused
    if any("gold_disks" in p for p in per):
        summ["gold_disks"] = int(sum(p.get("gold_disks", 0) for p in per))
    return summ


PIXEL_GAIN = 3.0         # the resolution gain over the picks' map that stacks are expected to allow: their Nyquist at
                         # most the picks' map's resolution / this (a bin-6 map at 16 Å -> bin-2 stacks reached 5.4 Å)
PIXEL_NOTE_FACTOR = 1.5  # a coarser pixel is noted only when that allowance is at least this x the stacks' pixel
PIXEL_OWN_NYQUIST = 1.1  # a picks' map within this x its own stacks' Nyquist is limited by its pixel: no note


def pixel_note(project, pick_job, apix, crop: int, box: int) -> dict | None:
    """A note (never a warning: the settings are the user's) when the picks come from a map job whose resolution is so
    coarse against these stacks' pixel that even a refinement PIXEL_GAIN x finer than that map would not reach their
    Nyquist: {note, resolution_a, nyquist_a, apix, suggested_apix, factor, ratio}. Suggested pixel = resolution / (2 x
    PIXEL_GAIN); noted only when it is >= PIXEL_NOTE_FACTOR x the stacks' pixel. None when the picks' map is at (within
    PIXEL_OWN_NYQUIST x) its own stacks' Nyquist - its resolution was limited by its pixel, not by the data, so it says
    nothing about the pixel these stacks need (the de novo bin-6 map at 16.2 Å before bin-2 stacks) - and for picks
    without a resolution."""
    try:
        summ = project.summary_of(pick_job) or {}
        res = float(summ.get("resolution_a") or 0)
        own = float(summ.get("apix") or 0)
        apix = float(apix or 0)
    except (TypeError, ValueError):
        return None
    if not (res > 0 and apix > 0 and math.isfinite(res)):
        return None
    if own > 0 and res <= PIXEL_OWN_NYQUIST * 2 * own:
        return None
    sug = res / (2 * PIXEL_GAIN)
    f = sug / apix
    if f < PIXEL_NOTE_FACTOR:
        return None
    crop_s, box_s = max(2, int(round(crop / f / 2)) * 2), max(2, int(round(box / f / 2)) * 2)
    n = (f"the picks' map ({pick_job.name}) is at {res:.1f} Å and these stacks' Nyquist is {2 * apix:.2f} Å ({apix:.3f} "
         f"Å/px): a refinement {PIXEL_GAIN:g} x finer than that map ({res / PIXEL_GAIN:.1f} Å) needs about "
         f"{sug:.1f} Å/px (bin x {f:.1f}: box {box_s}, crop {crop_s} for the same field of view), ~{f * f:.1f} x less "
         "disk and extraction time; finer stacks are worth it only if a refinement can get further than that")
    return dict(note=n, resolution_a=round(res, 2), nyquist_a=round(2 * apix, 3), apix=round(apix, 4),
                suggested_apix=round(sug, 2), factor=round(f, 2), ratio=round(res / (2 * apix), 2))


# half sets this unequal (smaller / larger) are flagged: the smaller half's map is the noisier one, so the FSC between
# them understates what the particles hold, and one tomogram's particles may sit in one half alone
HALF_WARN_RATIO = 0.5


def half_counts(series: list) -> tuple[list, str | None]:
    """([half 1, half 2] particles over (name, subset column) per series, a warning or None): the warning when the two
    halves are more unequal than HALF_WARN_RATIO, naming the series whose own split is most unequal."""
    h = [0, 0]
    worst = []
    for name, sub in series:
        sub = np.asarray(sub)
        a, b = int((sub == 1).sum()), int((sub == 2).sum())
        h[0] += a
        h[1] += b
        if a + b:
            worst.append((min(a, b) / max(a, b), name, a, b))
    if not sum(h) or min(h) >= HALF_WARN_RATIO * max(h):
        return h, None
    worst = sorted(worst)[:3]
    return h, (f"half sets {h[0]:,} / {h[1]:,} particles - unequal (" + ", ".join(
        f"{n}: {a:,} / {b:,}" for _, n, a, b in worst) + "); the halves are per object on spheres (touching spheres "
        "count as one object): a fixed pick threshold, or picking again, gives them back their balance")


def _kept_series(project, job, src, pick_set, by_name, keys: dict, log=print, shifts_now=None) -> dict:
    """The series this job cut before from the same picks and tilt series (its own tilt_series.json: extract_key):
    {picks series: the result _extract_one gave, read back from the job's tables}; none when it has no earlier run.
    shifts_now: with an image_shifts file, its identity now (_shifts_now; None while it is missing: kept as cut) - a
    series cut from another identity, or with none recorded (a run before the record), is cut again."""
    from .tomo_io import TiltSeriesSet
    if not os.path.exists(os.path.join(job.path, "tilt_series.json")) or \
            not os.path.isdir(os.path.join(job.path, "particles")):
        return {}
    try:
        prev = TiltSeriesSet.load(project, job)
        P = project.table(job, "particles").read()
        T = project.table(job, "ptilts").read()
    except Exception as e:                                           # noqa: BLE001 - every series again
        log(f"[{job.name}] its earlier particles not readable ({e!r}): every series cut again")
        return {}
    prev_by = {ser["name"]: k for k, ser in enumerate(prev.series)}
    out = {}
    for pts, key in keys.items():
        name = pick_set.series[pts]["name"]
        k, i = prev_by.get(name), by_name.get(name)
        if k is None or i is None or k != i or prev.series[k].get("extract_key") != key:
            continue
        if shifts_now is not None and shifts_now() is not None and \
                prev.series[k].get("extract_shifts") != shifts_now():
            continue
        st = prev.series[k].get("extract_stats")
        vf = os.path.join(job.data_path, "visible", f"{name}.json")
        if not st or not os.path.exists(vf):
            continue
        with open(vf, encoding="utf-8") as f:
            vis = json.load(f)
        pm, tm = np.asarray(P["movie"]) == k, np.asarray(T["movie"]) == k
        Pc = {c: np.asarray(v)[pm] for c, v in P.items() if c != "movie"}
        Pc.setdefault("gen", np.zeros(int(pm.sum()), np.int16))     # (a table written before generations)
        Tc = {c: np.asarray(v)[tm] for c, v in T.items() if c != "movie"}
        if len(vis) != int(pm.sum()):
            continue
        per = {c: v for c, v in st.items() if not c.startswith("_")}
        out[pts] = dict(ts=k, P=Pc, T=Tc, P_t=np.full(int(pm.sum()), k, np.int32),
                        T_t=np.full(int(tm.sum()), k, np.int32), vis=vis, per=per, apix=st.get("_apix"),
                        ish=bool(st.get("_ish")), motion=bool(st.get("_motion")), stats=st)
    if out:
        log(f"[{job.name}] {len(out)} tilt series cut before kept; {len(keys) - len(out)} to do")
    return out


def write_relion_particles(project, job, src, s: TomoExtractSettings, g: ExtractGeometry, vis_strings: dict,
                           fresh: bool = True, tp=None, notes: list | None = None) -> str:
    """relion/particles.star (data_general _rlnTomoSubTomosAre2DStacks 1, data_optics, data_particles),
    tomograms.star (+ tomograms/<ts>.star: the enabled tilts in the row order of rlnTomoVisibleFrames) and
    optimisation_set.star: RELION 5 refines from the job as it refines from its own Extract job. notes: gets the
    warning of particles left out (relion_placed) for the job's log and summary."""
    import pandas as pd
    from .star import write_star
    from .tomo_align import mic_apix
    from .tomo_io import write_relion_tilt_series
    from .tomo_pick import (filament_objects, pairs, relion_frame_comments, relion_particle_rows, relion_placed,
                            relion_tomograms)
    folder = os.path.join(job.path, "relion")
    os.makedirs(folder, exist_ok=True)
    if tp is None:
        z = project.table(job, "particles").read()
        ts = np.asarray(z.pop("movie"), np.int32)
    else:                                        # (an export: the one snapshot its stacks were cut for)
        z = {k: np.asarray(v) for k, v in tp.particles.items() if k != "ts"}
        ts = np.asarray(tp.particles["ts"], np.int32)
    tables = {int(t): {k: np.asarray(v)[ts == t] for k, v in z.items()} for t in np.unique(ts)}
    tomos = relion_tomograms(src, project)
    tables, left, warn, tomos = relion_placed(src, tables, tomos)       # (every particle's tomogram is in tomograms.star)
    if warn and notes is not None:                               # (the job's log and summary warnings: the caller)
        notes.append(warn)
    df = relion_particle_rows(src, tables, filament_objects(project, job.params.get("picks")) if
                              job.params.get("picks") else False)
    # one optics group per distinct (voltage, Cs, amplitude contrast) of the series, in series order (was the first
    # series' optics for every particle); the pixel size is one for all (common_apix)
    groups, og = {}, {}
    for t in (sorted(tables) or [0]):
        ser = src.series[t]
        og[t] = groups.setdefault((float(ser["kv"]), float(ser["cs_mm"]), float(ser["amp_contrast"])), len(groups) + 1)
    if len(df):
        df["rlnRandomSubset"] = np.concatenate([tables[t]["subset"] for t in sorted(tables)]).astype(int)
        df["rlnOpticsGroup"] = np.concatenate([np.full(len(tables[t]["number"]), og[t]) for t in sorted(tables)])
        names, vis, img = [], [], []
        for t in sorted(tables):
            nm = src.series[t]["name"]
            gl = tables[t].get("gen")
            for i, n in enumerate(tables[t]["number"]):
                names.append(f"{nm}/{int(n)}")
                vis.append(vis_strings[t][i])
                # always a per-particle stack: RELION 5 reads a 2D-stack particle's whole file (one image per
                # visible frame), and "index@stack" reads one image only - so a
                # series job's particles cannot be named inside its series stacks. A series job names the per-particle
                # files write_relion_stacks() cuts from its series stacks (RELION's own layout, at export time)
                img.append(os.path.join(job.data_path, stack_name("relion", nm, int(n),
                                                                  int(gl[i]) if gl is not None else 0)))
        df["rlnTomoParticleName"], df["rlnTomoVisibleFrames"], df["rlnImageName"] = names, vis, img
        df["rlnOriginXAngst"] = df["rlnOriginYAngst"] = df["rlnOriginZAngst"] = 0.0
    px = mic_apix(project, src, min(tables) if tables else 0)
    optics = pd.DataFrame([dict(rlnVoltage=kv, rlnSphericalAberration=cs, rlnAmplitudeContrast=ac,
                                rlnTomoTiltSeriesPixelSize=px, rlnOpticsGroup=i, rlnOpticsGroupName=f"optics{i}",
                                rlnCtfDataAreCtfPremultiplied=int(g.premultiply), rlnImageDimensionality=2,
                                rlnTomoSubtomogramBinning=float(g.bin), rlnImagePixelSize=px * g.bin,
                                rlnImageSize=g.out_box) for (kv, cs, ac), i in groups.items()])
    p = os.path.join(folder, "particles.star")
    write_star(p, {"general": pairs(dict(rlnTomoSubTomosAre2DStacks=1)), "optics": optics, "particles": df},
               comments=relion_frame_comments(src, tables) + left)
    hs = str(getattr(s, "hand", "auto") or "auto")
    if hs != "auto":                             # the job's hand override: RELION's rlnTomoHand of every tomogram
        import copy
        src = copy.copy(src)
        src.series = [dict(x, hand=float(hs)) for x in src.series]
    import secrets                               # (a temp name of its own: never over a tilt_series.star of the folder,
    t = write_relion_tilt_series(project, src, folder, tomograms=tomos,                            # nor another
                                 name=f".tomograms.{os.getpid()}.{secrets.token_hex(4)}.tmp.star",   # export's);
                                 angles="as_read",       # the CTF the stacks were cut with (strip-frame rows marked)
                                 warns=notes)
    pathmap.replace(t, os.path.join(folder, "tomograms.star"))
    opt = dict(rlnTomoParticlesFile=os.path.abspath(p),
               rlnTomoTomogramsFile=os.path.join(os.path.abspath(folder), "tomograms.star"))
    # images cut at per-particle shifts (local shifts, motion, imported trajectories): a trajectory set, so that
    # RELION's own programs (reconstruct_particle, subtomo, CtfRefine, Polish) put each particle where we cut it
    from .tomo_trajectory import write_extraction
    from .tomo_warp import motion_job
    shift_job = motion_job(project, job.params.get("tilts"), job.params.get("picks")) or job.params.get("picks")
    mot = os.path.join(folder, "motion.star")
    if fresh and os.path.exists(mot):            # (the job's own run; an export removes nothing of the job's)
        os.remove(mot)
    if write_extraction(project, job, folder, src, shift_job, series={int(t) for t in tables}):  # (particles.star's)
        opt["rlnTomoTrajectoriesFile"] = os.path.abspath(mot)
    write_star(os.path.join(folder, "optimisation_set.star"), {"optimisation_set": pairs(opt)})
    return p


EXPORT_HOW = "an Export particles job"   # where a series job's RELION 5 files are made (also API export, MCP export_job)


NoRoom = scratch.NoRoom                 # not enough disk space for a write (one plain sentence with the size needed)


def _relion_stack_paths(job, tp) -> list:
    """The per-particle <n>_stack2d.mrcs (RELION's own layout, data/NNN/Subtomograms/<ts>/) of every particle of tp."""
    out = []
    for i in range(tp.n):
        name = tp.ts_set.series[int(tp.particles["ts"][i])]["name"]
        gen = int(tp.particles["gen"][i]) if "gen" in tp.particles else 0
        out.append(os.path.join(job.data_path, stack_name("relion", name, int(tp.particles["number"][i]), gen)))
    return out


def relion_stacks_bytes(job, tp) -> int:
    """Disk the per-particle stacks of a series job take (MRC header + frames at the job's dtype)."""
    per = 2 if str(job.params.get("dtype") or "float16") == "float16" else 4
    return int(sum(1024 + int(f) * tp.crop * tp.crop * per for f in np.asarray(tp.particles["n_frames"])))


def series_export_note(project, job, size: bool = True) -> str:
    """The summary line of a series job (TomoExtract, or a refinement of its stacks): how its RELION 5 files are
    made and how much disk the per-particle stacks take (size False: without reading the particles - a page)."""
    try:
        tp = TomoParticles.load(project, job) if size else None
        size = f" (about {relion_stacks_bytes(job, tp) / 1e9:.1f} GB)" if size else ""
    except Exception:                            # noqa: BLE001 - the size is a courtesy
        size = ""
    # (RELION 5 reads one stack file per particle; the series layout writes one per tilt series)
    return f"For RELION 5, export these particles with {EXPORT_HOW}: it also writes the per-particle stacks{size}."


def visible_frames(tp) -> dict:
    """{series index: [rlnTomoVisibleFrames string of each of its particles, in tp's order]} from the committed tables:
    a 1 for each enabled tilt (the series' geometry rows, the tilt star's row order) the particle has an image in
    (its ptilts rows)."""
    n_rows, out = {}, {}
    for i in range(tp.n):
        t = int(tp.particles["ts"][i])
        if t not in n_rows:
            n_rows[t] = len(tp.ts_set.geometry(t)[0])
        v = np.zeros(n_rows[t], bool)
        v[np.asarray(tp.tilts["row"], np.int64)[tp.frames(i)]] = True
        out.setdefault(t, []).append("[" + ",".join("1" if x else "0" for x in v) + "]")
    return out


def relion_refusal(job) -> str:
    """Why a TomoExtract job's stacks cannot be given to RELION 5 as they are ("" when they can): RELION reads 2D
    stacks premultiplied by the fitted CTF (rlnCtfDataAreCtfPremultiplied), so stacks weighted by sign(CTF) or by the
    dose weight alone (ctf flip / none) would be read wrongly."""
    p = job.params
    mode = str(p.get("ctf") or "fitted")
    if bool(p.get("premultiply_ctf", True)) and mode != "fitted":
        how = "sign(CTF) only" if mode == "flip" else "the dose weight alone, without their CTF"
        return (f"RELION 5 cannot read the stacks of {job.name} as they are: they are weighted by {how} (ctf {mode}), "
                "and RELION reads tilt stacks as premultiplied by the fitted CTF; extract with ctf fitted for RELION.")
    return ""


def write_relion_stacks(project, job, log=print, tp=None) -> dict:
    """The per-particle <n>_stack2d.mrcs of a series-layout TomoExtract job, cut out of its tilt series' stacks
    (RELION's own layout, data/NNN/Subtomograms/<ts>/), for its RELION 5 export (export_relion): RELION reads a 2D-stack
    particle's whole file and "index@stack" selects one image, so a series stack cannot
    be named per particle. tp: the particles to write (export_relion's snapshot, loaded with the stacks held); None:
    loaded here, held while it writes. Each file in its series stack's own precision (float16 from a float16 stack -
    its values fit -, else float32), budgeted at that size; only what is missing or older than its series stack,
    after the disk check (scratch.room: free space less the reserve): NoRoom, one sentence with the size needed. A
    relion-layout job needs nothing (written 0). {written, particles, bytes, budget (the bytes checked), path}."""
    import mrcfile
    job = project.job(job) if not hasattr(job, "data_path") else job
    root = os.path.join(job.data_path, "Subtomograms")
    if job.params.get("layout", "relion") != "series":
        return dict(written=0, particles=0, bytes=0, path=root)
    own = tp is None
    if own:
        tp = TomoParticles.load(project, job, hold=True)
    try:
        todo, need, modes = [], 0, {}
        for i, out in enumerate(_relion_stack_paths(job, tp)):
            src = tp.stack_path(i)
            try:
                if os.path.getmtime(out) >= os.path.getmtime(src):
                    continue                      # written after its series stack: as it is
            except OSError:
                pass
            if src not in modes:                  # the series stack's precision: what the copies are written in
                with mrcfile.open(scratch.local_path(src), permissive=True, header_only=True) as m:
                    modes[src] = "float16" if int(m.header.mode) == 12 else "float32"
            todo.append((i, out, modes[src]))
            need += 1024 + int(tp.particles["n_frames"][i]) * tp.crop * tp.crop * (2 if modes[src] == "float16" else 4)
        if not todo:
            return dict(written=0, particles=tp.n, bytes=0, path=root)
        free = scratch.room(job.data_path)
        if need > free:
            raise NoRoom(f"Not enough disk space for the RELION 5 stacks of {job.name}: they need {need / 1e9:.2f} GB "
                         f"and {max(free, 0) / 1e9:.2f} GB is free beyond the disk's reserve.")
        from .maputil import write_mrc
        apix, done = tp.apix, 0
        for i, out, dt in todo:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # the frames as stored, in their own precision (no float32 round trip that a float16 check could refuse:
            # a constant slice would then be written at twice the size budgeted)
            write_mrc(out, tp.images(i, dtype=None), apix, dt)
            done += os.path.getsize(out)
        log(f"[{job.name}] RELION 5 export: {len(todo)} per-particle stacks written ({done / 1e9:.2f} GB) under {root}")
        return dict(written=len(todo), particles=tp.n, bytes=int(done), budget=int(need), path=root)
    finally:
        if own:
            tp.release_stacks()


def export_relion(project, job, log=print, then=None, notes: list | None = None) -> str:
    """RELION 5 files of a TomoExtract job (relion/particles.star, tomograms.star, optimisation_set.star, motion.star).
    A relion-layout job's own (written by the job; again here when missing). One export of a job at a time (its
    exclusive "export" lock, which a run of the job takes too before it changes relion/). One snapshot is read (under
    the shared tables lock, only while it is read) with its stacks held (no generation it names is removed
    meanwhile); for that snapshot the per-particle stacks are budgeted and cut (write_relion_stacks; NoRoom before
    anything is written), then the stars: visible frames from the committed ptilts, motion.star. Refused (ValueError,
    one sentence) when RELION 5 would read the stacks wrongly (relion_refusal). then(tp): a pose job's export, run with
    the export lock and the stacks still held, on the same snapshot (its result returned). notes: plain sentences on
    what RELION 5 will not reproduce (export_notes) are appended - for a relion-layout job's own files too. Returns
    particles.star's path."""
    job = project.job(job) if not hasattr(job, "data_path") else job
    p = os.path.join(job.path, "relion", "particles.star")
    why = relion_refusal(job)
    if why:
        raise ValueError(why)
    series = job.params.get("layout", "relion") == "series"
    if not series and os.path.exists(p) and then is None:     # (the job's own: written by its run)
        tp = TomoParticles.load(project, job)
        _add_notes(job, export_notes(tp) + relion_left_out(project, tp), notes, log)
        return p
    s = settings_of(job, TomoExtractSettings)
    g = ExtractGeometry(s.bin, s.box, s.crop, s.invert, s.premultiply_ctf, s.circle_crop, getattr(s, "ctf", "fitted"))
    with job_lock(job, "export", exclusive=True):
        # the one snapshot (read under the shared tables lock inside load; its stacks held - no generation it names
        # is removed - and the export lock held: a Live pass may commit meanwhile, never under it): budgeted, cut and
        # named
        tp = TomoParticles.load(project, job, hold=True)
        try:
            if series:
                write_relion_stacks(project, job, log, tp=tp)
            left = []
            out = write_relion_particles(project, job, tp.ts_set, s, g, visible_frames(tp), fresh=False, tp=tp,
                                         notes=left)
            _add_notes(job, export_notes(tp) + left, notes, log)
            return then(tp) if then is not None else out
        finally:
            tp.release_stacks()


def _add_notes(job, found: list, notes: list | None, log):
    for x in found:
        log(f"[{job.name}] {x}")
        if notes is not None and x not in notes:
            notes.append(x)


def relion_left_out(project, tp) -> list:
    """The warning of the particles a RELION export of tp leaves out (their tomogram size is not known: relion_placed),
    as a list of at most one sentence: an export that hands on the job's own particles.star says it too."""
    from .tomo_pick import relion_placed, relion_tomograms
    ts = np.asarray(tp.particles["ts"], np.int32) if tp.n else np.zeros(0, np.int32)
    tables = {int(t): {"x_a": np.asarray(tp.particles["x_a"])[ts == t]} for t in np.unique(ts)}
    warn = relion_placed(tp.ts_set, tables, relion_tomograms(tp.ts_set, project))[2]
    return [warn] if warn else []


def export_notes(tp) -> list:
    """Plain sentences on weights in the stacks that RELION 5 will not reproduce: its tomography refinement leaves the
    per-tilt B-factor out of the CTF it builds (rlnCtfBfactor is not applied) and its dose
    weighting has no voltage term, while these stacks were premultiplied with both (dose_weight: Ne x the voltage
    factor; ctf_2d's exp(-B s^2 / 4))."""
    from .preprocess import exposure_voltage_factor
    out = []
    if not tp.premultiplied or not tp.n:
        return out
    b = np.asarray(tp.tilts.get("ctf_bfactor", np.zeros(0)), np.float64)
    if b.size and np.any(np.abs(b) > 1e-6):
        out.append("These stacks were weighted with a B-factor per tilt (tilt CTF refinement); RELION 5's refinement "
                   "builds its CTF without it (rlnCtfBfactor is written but not used there), so its weights differ "
                   "slightly from the ones in the images.")
    kvs = sorted({float(x["kv"]) for x in tp.ts_set.series})
    if any(exposure_voltage_factor(kv) != 1.0 for kv in kvs):
        out.append(f"These stacks were dose-weighted for {', '.join(f'{k:g}' for k in kvs)} kV (the critical exposure "
                   "scaled to the voltage); RELION 5's tomography dose weighting has no voltage term, so its weights "
                   "differ from the ones in the images (exact at 300 kV).")
    return out


# ------------------------------------------------------------------------------------------------ reading (phase 4)
class TomoParticles:
    """The particles of a TomoExtract job for the 3D jobs:

        tp = TomoParticles.load(project, job)
        tp.n, tp.particles["x_a"] (columns of particles/, + "ts"), tp.tilts (columns of ptilts/, + "ts")
        rows = tp.frames(i)              # indices into tp.tilts of particle i's visible tilts, in stack order
        imgs = tp.images(i)              # (n_frames, crop, crop) float32, as written (CTF-premultiplied, white)
        A, s = tp.geometry(i)            # tilt matrices (n, 3, 3) and shifts (n, 2) Å of those tilts
        tp.apix, tp.box, tp.crop, tp.bin, tp.premultiplied, tp.inverted, tp.ctf_mode (fitted / flip / none)

    An image's pixel (crop // 2, crop // 2) is the particle's projected position (x_px, y_px of its tilt row) exactly;
    its CTF is ctf_2d(defocus_u, defocus_v, defocus_angle, scale = ctf_scale) x dose_weight(pre_exposure) on the box
    grid (box x apix Å) - premultiplied once, so a reconstruction divides by the sum of CTF^2 x dose weight^2. With
    ctf_mode flip / none the CTF is ctf_2d with ctf_optics(optics, ctf_mode): sign(CTF) x scale / 1."""

    @classmethod
    def load(cls, project, job, hold: bool = False):
        """hold: keep a shared flock on the job's stacks lock (hold_stacks) until release_stacks() or until this
        object is gone - the stack generations it names are not removed meanwhile (drop_old_generations)."""
        import weakref
        from .tomo_io import TiltSeriesSet
        job = project.job(job)
        fd = hold_stacks(job) if hold else None
        try:                                             # (a failed read gives the hold back: no leaked lock)
            with job_lock(job, "tables", exclusive=False):   # (both tables and the series of one extraction pass)
                ts_set = TiltSeriesSet.load(project, job)    # (first: a job writing its tables as it runs - a Live
                p = project.table(job, "particles").read()   # session's extraction - writes them before the tilt
                p["ts"] = np.asarray(p.pop("movie"), np.int32)   # series; rows of series it does not name yet are left
                t = project.table(job, "ptilts").read()          # out)
                t["ts"] = np.asarray(t.pop("movie"), np.int32)
        except BaseException:
            if fd is not None:
                os.close(fd)
            raise
        n_ts = len(ts_set.series)
        if len(p["ts"]) and int(p["ts"].max()) >= n_ts:
            p = {c: np.asarray(v)[p["ts"] < n_ts] for c, v in p.items()}
        if len(t["ts"]) and int(t["ts"].max()) >= n_ts:
            t = {c: np.asarray(v)[t["ts"] < n_ts] for c, v in t.items()}
        tp = cls.__new__(cls)
        tp.project, tp.job, tp.ts_set = project, job, ts_set
        tp._hold = weakref.finalize(tp, os.close, fd) if fd is not None else None
        tp._local = {}                                 # stack -> where it is read from (scratch)
        tp.particles, tp.tilts = p, t
        s = job.params
        tp.bin, tp.box = float(s["bin"]), int(s["box"])
        tp.crop = int(s["crop"]) if 0 < int(s["crop"]) <= tp.box else tp.box
        tp.premultiplied, tp.inverted, tp.layout = bool(s["premultiply_ctf"]), bool(s["invert"]), s["layout"]
        tp.ctf_mode = str(s.get("ctf") or "fitted")       # (jobs made before the CTF modes: fitted)
        tp.hand = str(s.get("hand") or "auto")
        tp.n = len(p["uid"])
        # rows of each particle's tilts: ptilts are written particle by particle in stack order
        pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(p["ts"], p["uid"]))}
        pidx = np.array([pos[(int(a), int(b))] for a, b in zip(t["ts"], t["uid"])], np.int64) if len(t["uid"]) else \
            np.zeros(0, np.int64)
        if len(pos) < tp.n:
            # picks of one series sharing a uid (made before tomo_pick.particle_uids kept uids unique: two picks within
            # its 0.1 Å rounding): their tilt rows, written particle by particle in stack order, are dealt out in that
            # order, n_frames each - keyed by uid alone one got both particles' rows and the other none
            key = np.c_[np.asarray(p["ts"], np.int64), np.asarray(p["uid"], np.int64)]
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            nf = np.asarray(p["n_frames"], np.int64)
            for g in np.flatnonzero(cnt > 1):
                parts = np.flatnonzero(inv.ravel() == g)
                rows = np.flatnonzero((np.asarray(t["ts"]) == key[parts[0], 0]) & (np.asarray(t["uid"]) == key[parts[0], 1]))
                if len(rows) == nf[parts].sum():
                    pidx[rows] = np.repeat(parts, nf[parts])
            print(f"[{job.name}] warning: {int((cnt > 1).sum())} uids are shared by two picks of one tilt series "
                  "(within 0.1 Å): their particles share one pose in pose tables keyed by uid")
        order = np.lexsort((t["frame"], pidx))
        tp._rows = order
        tp._start = np.searchsorted(pidx[order], np.arange(tp.n + 1))
        tp.tilts["particle"] = pidx
        return tp

    def release_stacks(self):
        """Its hold on the stack files given back (load(hold=True)): the images are read."""
        h = getattr(self, "_hold", None)
        if h is not None:
            h()
            self._hold = None

    @property
    def apix(self) -> float:
        """The images' pixel size (Å): one for every tilt series (common_apix; a set extracted from series of
        different pixel sizes before that check is refused here, not read at the first series' scale)."""
        if not self.n:
            return 0.0
        if getattr(self, "_apix", None) is None:
            self._apix = common_apix(self.project, self.ts_set, np.unique(self.particles["ts"]), self.job.name)
        return self._apix * self.bin

    def frames(self, i: int) -> np.ndarray:
        return self._rows[self._start[i]:self._start[i + 1]]

    def stack_path(self, i: int) -> str:
        name = self.ts_set.series[int(self.particles["ts"][i])]["name"]
        gen = int(self.particles["gen"][i]) if "gen" in self.particles else 0
        return os.path.join(self.job.data_path, stack_name(self.layout, name, int(self.particles["number"][i]), gen))

    def images(self, i: int, dtype=np.float32) -> np.ndarray:
        """Particle i's frames (n_frames, crop, crop) as dtype; None: as stored (float16 / float32)."""
        import mrcfile
        n = int(self.particles["n_frames"][i])
        path = self.stack_path(i)
        local = self._local.get(path)                # (one look-up per stack: images() runs per particle)
        if local is None:
            local = self._local[path] = scratch.local_path(path)
        with mrcfile.mmap(local, permissive=True, mode="r") as m:
            d = m.data if m.data.ndim == 3 else m.data[None]
            a = int(self.particles["first"][i]) if self.layout == "series" else 0
            return np.array(d[a:a + n]) if dtype is None else np.asarray(d[a:a + n], dtype)

    def geometry(self, i: int):
        """Tilt matrices (n, 3, 3) and shifts (n, 2) Å of particle i's visible tilts (stack order)."""
        ts = int(self.particles["ts"][i])
        rows, A, sh = self.ts_set.geometry(ts)
        r = self.tilts["row"][self.frames(i)].astype(int)
        return A[r], sh[r]
