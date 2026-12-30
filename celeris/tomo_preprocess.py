# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoMotionCtf: tilt movies -> tilt images, per-tilt CTF (preprocess.py's motion_correct / estimate_ctf /
patch_defocus as they are).

Per tilt: frames read, mirrored in y if asked (RELION reads TIFF movies y-flipped), gain applied, motion corrected
(whole frame by default: a tilt movie has ~3 e/Å^2 in a few frames, too little for patches) and dose weighted from
the tilt's pre-exposure; the dose-weighted sum and the even / odd frame sums are written (data/NNN/Tilts/<series>/,
float16), the latter for half tomograms. A tilt without its movie keeps the micrograph it was imported with (a
RELION MotionCorr / CtfFind star): only its CTF is fitted (or kept, ctf="keep").

CTF of a tilted image: defocus changes by x tan(theta) across it (9,000 Å over a 5 µm image at 60 deg), which
smears the Thon rings of a whole-image spectrum. The fit uses a strip along the tilt axis (the micrograph resampled
with the axis vertical) whose defocus spread is at most `strip_spread_a`, so the defocus is that of the axis
(the image centre). The defocus plane of each tilt (patch_defocus, 3 x 3 regions) measures the defocus gradient
perpendicular to the axis; its regression on tan(theta) is a check of the geometry (`slope_vs_tan`: about +-1;
RELION's defocus = central defocus + hand x depth makes it positive for hand -1: `hand_from_ctf`). On the RELION 5
tutorial's TS_01 (hand -1): +0.884 +- 0.064 at bin 2 (records/benchmarks/untraced-rel-044.md) - the right sign,
the size diluted by the 3 x 3 regions' noisy fits.

The tilt axis is decided for the whole set (tomo_axis, `_AxisSet`): each finished series' evidence (axis line from its
tilts kept at 24 A, direction from its defocus planes) is added; once the set's turn / mirror of the .mdoc's axis is
adopted, later series are fitted along it from the start; at the end (`_settle_axes`) series fitted along another
line get their CTF fitted again from the written tilt images, a 180 deg change only turns the axis. With an earlier
TomoMotionCtf job as input the job is CTF only: its tilt images are read as they are, no frame alignment.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import torch

from . import pathmap
from . import gpu
from . import preprocess as pp
from .engine import Optics
from .jobspec import params_of, settings_of
from .project import Job, Project, logged
from .tomo_io import CTF_ANGLE_MODEL, CTF_AT_IMAGE, CTF_AT_MODEL, TiltSeriesSet, strip_fitted


@dataclass
class TomoMotionCtfSettings:
    bin: float = 1.0                    # Fourier binning of the frames (2: super-resolution -> physical pixels)
    gain: str = ""                      # gain reference (.mrc / .tif); empty: the movies are gain-corrected
    flip_y: str = "auto"                # mirror the frames in y after reading: auto = TIFF movies yes (as RELION reads
                                        # them: SerialEM's TIFF rows run top-down, its MRC frame and the .mdoc's axis
                                        # bottom-up), MRC / EER as stored; yes / no. A mirrored frame gives a mirrored
                                        # tomogram that no defocus gradient can detect (EMPIAR-11983 with no: picks of
                                        # its ribosomes matched the mirrored template, 8 vs 465 on TS_044)
    patches: int = 0                    # local motion grid (0: whole-frame only - tilt movies have little dose)
    use_movies: bool = True             # motion-correct the movies where there are; False: the imported
                                        # micrographs (a RELION star) are used as they are
    ctf: str = "fit"                    # fit: per-tilt CTF on a strip along the tilt axis; keep: the imported CTF
                                        # (RELION CtfFind) where there is one, fitted elsewhere; none: no CTF
    res_lo_a: float = 50.0              # CTF fit range (Å): lowest resolution
    res_hi_a: float = 6.0               # CTF fit range (Å): highest resolution (tilt images have little dose)
    df_min_a: float = 5000.0            # defocus search range (Å)
    df_max_a: float = 60000.0           # ... highest defocus searched (Å) without a nominal defocus
    df_search_a: float = 15000.0        # with a nominal defocus (mdoc TargetDefocus): searched only within +- this
                                        # of it, above df_max_a too (0: the whole range); a tilt whose fit there is
                                        # untrusted is fitted again over the whole range (fit_tilt)
    df_consistency_a: float = 5000.0    # tilts whose defocus is further than this from the series' median (tilts
                                        # within 30 deg), or whose fit measured none, are fitted again within +- this
                                        # of the median: a tilt image has little dose, and a wrong ring alias can fit
                                        # as well; one still without a defocus gets the median when most tilts
                                        # have one (0: no second pass)
    strip_spread_a: float = 1200.0      # defocus spread allowed across the CTF strip (Å): its width is
                                        # strip_spread / tan(tilt), at least one 512-pixel tile
    ctf_method: str = "strip"           # strip: each tilt on its own, on a strip along the tilt axis; series: the
                                        # whole tilt series in one fit (tomo_ctf.fit_series): every tile of every
                                        # tilt at the defocus the tilt geometry gives it, the astigmatism, the
                                        # specimen's tilt offset and thickness shared by the series
    measure_gradient: bool = True       # defocus plane per tilt (3 x 3 regions): the geometry check slope_vs_tan
    sample_tilt: bool = False           # also each tilt's sample tilt from its defocus plane and an upper bound on the
                                        # sample's thickness from where its Thon rings fade (ctfthick.py, CTFFIND5's
                                        # model): lamellae; the summary's bound is normal to the sample (the path
                                        # times cos(the measured tilt))
    axis_search: bool = True            # check the nominal tilt axis against the one the tilt images show, for the
                                        # set (tomo_axis): series by series the axis line (tomo_align.find_tilt_axis) and
                                        # the hand (defocus gradient) are measured; once two more series agree than
                                        # disagree on a turn or mirror of the mdoc's axis, every later series is fitted
                                        # along it from the start, and at the end the series fitted under another one
                                        # get it (their CTF fitted again from the written tilt images, no frame
                                        # alignment); a series that clearly disagrees keeps its own (a warning)
    tilt_axis_deg: float | None = None  # the nominal tilt axis of every series (deg) instead of the input's; with
                                        # axis_search still checked against the images
    dtype: str = "float16"              # tilt images on disk
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one
    VERSION: ClassVar[int] = 2          # 2: flip_y auto / yes / no (jobs before it: a switch, off by default - TIFF
                                        # movies were read in file row order, the y mirror of the .mdoc's frame)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        if from_version < 2:
            p["flip_y"] = "yes" if p.get("flip_y") in (True, "yes", "true", "True", 1) else "no"
        return p


TIFF_EXT = (".tif", ".tiff")


def frames_flipped(flip_y, movies) -> bool:
    """Whether a job reads its frames y-flipped: flip_y yes / no (or a switch's True / False), auto: when its movies
    are TIFF files (RELION's convention: SerialEM writes TIFF rows top-down; its MRC files, the .mdoc's tilt axis and
    RELION's micrographs are bottom-up). EER files are read as stored, as RELION does."""
    w = str(flip_y).strip().lower()
    if w in ("yes", "true", "1", "on", "y"):
        return True
    if w in ("no", "false", "0", "off", "n", ""):
        return False
    return any(str(m).lower().endswith(TIFF_EXT) for m in movies if m)


def check_tilt_sampling(name: str, apix_of: dict) -> float | None:
    """The one pixel size (A) of a series' enabled tilt images from {tilt: A/px} (None: no tilts). Tilts motion-corrected
    here at the job's bin beside tilts kept as imported (their movie missing) or read from a stack can differ; the
    series records one pixel size and shape, so such a series is refused, naming the sizes."""
    v = np.array([float(a) for a in apix_of.values() if a], np.float64)
    if not len(v):
        return None
    if np.ptp(v) > 1e-4 * v.max():
        sizes = ", ".join(f"{a:g}" for a in np.unique(np.round(v, 4)))
        raise ValueError(f"{name}: its tilt images have different pixel sizes ({sizes} A/px: some motion-corrected "
                         "from movies at this job's bin, others kept as imported or read from a stack) - make every "
                         "tilt the same way (all movies present, or use_movies off)")
    return float(v[0])


def tomo_motion_job(project: Project, tilts, s: TomoMotionCtfSettings, label: str = "") -> Job:
    from .tomojobs import ensure_types
    ensure_types()
    j = project.job(tilts)
    if s.ctf not in ("fit", "keep", "none"):
        raise ValueError("ctf: fit, keep or none")
    if s.ctf == "fit":                               # (a range from 0 or reversed: refused here, not in every fit;
        pp.check_ctf_search((s.df_min_a, s.df_max_a), s.res_lo_a, s.res_hi_a,      # ctf keep: by ctf_pixel_check
                            names=("df_min_a", "df_max_a", "res_lo_a"))           # when a tilt has to be fitted)
    try:
        src = TiltSeriesSet.load(project, j)
    except Exception:                                # noqa: BLE001 - an input without a set yet (Live): the run checks
        src = None
    if src is not None:
        # refused only when both the listed movies and those found from here refuse (a movie missing here is read as
        # its imported image, at its own pixel; a cluster node may find movies this machine does not): the run's
        # check, on the movies it reads, decides the rest
        refusal = ctf_pixel_check(src, s, j.type == "TomoMotionCtf")[0]
        if refusal and s.use_movies and j.type != "TomoMotionCtf":
            refusal = ctf_pixel_check(src, s, False, lambda i: [bool(m) and os.path.isfile(m)
                                                                for m in src.tilt_files(project, i, "movie")])[0]
        if refusal:
            raise ValueError(refusal)
    if j.type == "TomoMotionCtf":                   # CTF only, on that job's tilt images
        return project.new_job("TomoMotionCtf", dict(params_of(s), tilts=j.id, gain_orient_model=pp.GAIN_ORIENT_MODEL,
                                                           gain_defect_model=pp.GAIN_DEFECT_MODEL,
                                                           ctf_angle_model=CTF_ANGLE_MODEL, ctf_at_model=CTF_AT_MODEL), [j],
                               label or f"ctf_of{j.id:03d}")
    return project.new_job("TomoMotionCtf", dict(params_of(s), tilts=j.id, gain_orient_model=pp.GAIN_ORIENT_MODEL,
                                                           gain_defect_model=pp.GAIN_DEFECT_MODEL,
                                                           ctf_angle_model=CTF_ANGLE_MODEL, ctf_at_model=CTF_AT_MODEL), [j],
                           label or ("movies" if s.use_movies else "mics") + (f"_bin{s.bin:g}" if s.bin != 1 else ""))


STRIP_MIN_PX = 512                       # strip: its least width (pixels)


def strip(mic: torch.Tensor, apix: float, axis_deg: float, width_a: float, tile: int = STRIP_MIN_PX) -> torch.Tensor:
    """The micrograph resampled into a strip along the tilt axis (axis vertical): (L, w) pixels, w = width_a / apix
    (at least `tile`), L the axis chord inside the image less a margin."""
    ny, nx = mic.shape
    a = math.radians(axis_deg)
    ea = (-math.sin(a), math.cos(a))                 # tilt axis in the image (x, y)
    ep = (math.cos(a), math.sin(a))                  # perpendicular
    w = int(max(tile, min(width_a / apix, min(nx, ny))))
    half = min(0.5 * nx / max(abs(ea[0]), 1e-6), 0.5 * ny / max(abs(ea[1]), 1e-6))
    half -= 0.5 * w * (abs(ep[0]) * abs(ea[1]) + abs(ep[1]) * abs(ea[0])) + 2
    L = int(max(tile, 2 * half))
    if min(nx, ny) < tile:                           # an image smaller than the tile: the strip is the image's own
        w = min(w, min(nx, ny))                      # extent, never padded up to the tile by reflections (a 128-pixel
        half = min(0.5 * nx / max(abs(ea[0]), 1e-6), 0.5 * ny / max(abs(ea[1]), 1e-6))   # image at 60 deg was fitted
        half -= 0.5 * w * (abs(ep[0]) * abs(ea[1]) + abs(ep[1]) * abs(ea[0])) + 2        # on 512 pixels of repeats)
        L = int(max(2, min(tile, 2 * half)))
    r = torch.arange(L, device=mic.device, dtype=torch.float32) - L // 2
    c = torch.arange(w, device=mic.device, dtype=torch.float32) - w // 2
    R, C = torch.meshgrid(r, c, indexing="ij")
    x = C * ep[0] + R * ea[0] + nx // 2
    y = C * ep[1] + R * ea[1] + ny // 2
    g = torch.stack([2 * x / (nx - 1) - 1, 2 * y / (ny - 1) - 1], -1)
    return torch.nn.functional.grid_sample(mic[None, None].float(), g[None], align_corners=True,
                                           padding_mode="reflection")[0, 0]


CTF_TILE_MIN = 64        # the smallest power-spectrum tile a tilt's CTF is fitted on: below it the search band holds too
                         # few Fourier pixels for the background / envelope model (8 x 8 px at 1 Å: 3 pixels in 50 - 6 Å)


def ctf_tile(shape, tile: int = 512, tilt_deg=None, minimum: int = CTF_TILE_MIN) -> int:
    """The power-spectrum tile of a tilt image's CTF fit: `tile`, or the largest even size the image holds (a
    4092-pixel detector binned 8 is 511 pixels: the 512 tile raised in every whole-image fit and failed the job).
    An image with a side under `minimum` is refused (ValueError naming its size and tilt angle): CTF_TILE_MIN for the
    series fit (tomo_ctf), preprocess.CTF_TILE_MIN for the strip / whole-image fit (tilt_ctf: preprocess.estimate_ctf,
    which refuses a smaller tile - its measured minimum)."""
    side = min(int(shape[0]), int(shape[1]))
    t = min(int(tile), (side // 2) * 2)
    if t < int(minimum):
        which = "" if tilt_deg is None else f" (tilt {float(tilt_deg):+g} deg)"
        raise ValueError(f"tilt image of {int(shape[1])} x {int(shape[0])} pixels{which}: too small for a CTF fit "
                         f"(a side of at least {int(minimum)} pixels): set ctf none, or bin the tilt images less")
    return t


def fit_image(mic: torch.Tensor, apix: float, tilt_deg: float, axis_deg: float, s) -> tuple[torch.Tensor, bool]:
    """(the image a tilt's CTF is fitted on, whether it is the strip along the tilt axis): tilt_ctf's choice."""
    on_strip = strip_fitted(tilt_deg, min(mic.shape) * apix, s.strip_spread_a)
    whole = ctf_tile(mic.shape, tilt_deg=tilt_deg, minimum=pp.CTF_TILE_MIN)
    img = strip(mic, apix, axis_deg, s.strip_spread_a / abs(math.tan(math.radians(tilt_deg)))) if on_strip else mic
    if on_strip and (min(img.shape) // 2) * 2 < max(pp.CTF_TILE_MIN, whole // 2):
        on_strip, img = False, mic                   # (a small image: its strip holds under half the whole image's
        #                                              tile - the whole image is fitted, its angle the image's)
    return img, on_strip


def tilt_ctf(mic: torch.Tensor, apix: float, optics: Optics, tilt_deg: float, axis_deg: float,
             s: TomoMotionCtfSettings, df_range=None) -> pp.CTFFit:
    """Defocus at the tilt axis of a tilted image (estimate_ctf on a strip along the axis). The astigmatism angle is
    the image's (from its x axis, as every reader of defocus_angle takes it): a strip's columns run along Rz(axis) x,
    a proper rotation, so its angle + axis_deg. Before CTF_ANGLE_MODEL 2 the strip's angle was stored as it was: on
    the tube set the strip-fitted tilts' angles sat ~85 deg from the reference's per-series ones (2.7 deg median once
    the axis is added), the whole-image ones at 1 deg (tomo_io.CTF_ANGLE_MODEL; older jobs' angles are turned when
    read: tomo_io.image_frame_angles). Which tilts go on a strip: tomo_io.strip_fitted."""
    img, on_strip = fit_image(mic, apix, tilt_deg, axis_deg, s)
    fit = pp.estimate_ctf(img, apix, optics, res_lo=s.res_lo_a, res_hi=s.res_hi_a,
                          df_range=df_range or (s.df_min_a, s.df_max_a), tile=ctf_tile(img.shape, tilt_deg=tilt_deg, minimum=pp.CTF_TILE_MIN))
    if on_strip:
        fit = replace(fit, angle=float((fit.angle + axis_deg) % 180.0))
    return fit


# a tilt whose fit measured no defocus (fit_tilt, _series_ctf): these columns are NaN, ctf_failed > 0 - FAILED_FIT:
# its image does not show the CTF zero its fitted defocus puts inside the band (or the fit gave none); FAILED_PIXEL:
# the fitted defocus puts no CTF zero inside the band, or the band is empty (the pixel too coarse for it)
FAILED_NAN = ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res_a", "ctf_score", "slope_perp", "slope_perp_se",
              "slope_x", "slope_y")
FAILED_FIT, FAILED_PIXEL = 1.0, 2.0


def failed_kind(why: str) -> float:
    """ctf_failed of a no_defocus reason (FAILED_FIT / FAILED_PIXEL)."""
    return FAILED_FIT if why.startswith(("the tilt image's spectrum", "the fit gave no defocus")) else FAILED_PIXEL


def fit_band(s, apix: float, tilt_deg: float = 0.0, series: bool = False) -> tuple[float, float]:
    """(low-resolution end, high-resolution end) in A of the band a tilt's CTF fit reads: the strip fit's
    (preprocess.estimate_ctf: res_hi_a, or Nyquist) or the series fit's (tomo_ctf.fit_series: 2.1 pixels at least,
    res_hi_a / sqrt(cos tilt) at a tilt)."""
    if not series:
        return float(s.res_lo_a), max(float(s.res_hi_a), 2 * float(apix))
    rh = max(float(s.res_hi_a), 2.1 * float(apix))
    t = float(tilt_deg) if math.isfinite(float(tilt_deg)) else 0.0      # (a tilt angle missing: as untilted)
    return float(s.res_lo_a), max(rh / math.sqrt(max(math.cos(math.radians(t)), 0.25)), 2.1 * float(apix))


def _pixel_limits(s, apix: float, tilt_deg: float, series: bool) -> bool:
    """Whether the pixel sets the high-resolution end of the band a tilt's fit reads (fit_band): the series fit's 2.1
    pixels (widened with the tilt) above res_hi_a. Then a finer binning moves it, extending res_hi_a does not."""
    return fit_band(s, apix, tilt_deg, series)[1] > fit_band(s, 1e-9, tilt_deg, series)[1] * 1.001


def band_reason(why: str, s, apix: float, tilt_deg: float, series: bool) -> str:
    """preprocess.ctf_unmeasurable's reason, said of the pixel when the pixel sets the band's end (_pixel_limits): an
    empty band or no zero before its cutoff then come from the series fit's 2.1-pixel limit, which no setting of the
    band extends (at 34.4 A/px: 72 A and more; the reason named the band and advised changing it)."""
    if not why or not series or not _pixel_limits(s, apix, tilt_deg, series):
        return why
    lo, end = fit_band(s, apix, tilt_deg, series)
    at = f"at {float(apix):.2f} A/px the series fit reads only to {end:.1f} A (2.1 pixels" + \
         (f", widened at {abs(float(tilt_deg)):g} deg tilt)" if abs(float(tilt_deg)) > 1e-6 else ")")
    if "band is empty" in why:
        return f"the pixel is too coarse for the fit band: {at}, not finer than its low-resolution end {lo:g} A"
    head = "the fit band's high-resolution cutoff leaves no CTF zero to measure defocus:"
    if why.startswith(head):
        return f"the pixel is too coarse to measure defocus, {at}:" + why[len(head):]
    return why


def _reason_kind(why: str) -> str:
    """A reason without its numbers and band_reason's tilt clause: the series fit's band end differs per tilt, so the
    reasons of one cause differ in their numbers only."""
    return re.sub(r"[0-9.]+", "#", re.sub(r", widened at [^)]*\)", ")", why))


def local_spread(s, tilt_deg: float, extent_a: float | None = None, side_a: float | None = None,
                 series: bool = False, apix: float | None = None) -> float:
    """How far (A) the highest defocus inside the image a tilt's CTF is fitted on lies above its centre's: half the
    defocus range across it - tan(tilt) x its extent across the tilt axis (extent_a), or on a strip (side_a: the
    image's shorter side, tomo_io.strip_fitted) half tan(tilt) x the strip's width: strip_spread_a / tan(tilt), at
    least STRIP_MIN_PX pixels of apix (at 17.2 A/px and 60 deg: 7600 A, not 600). Sizes not known (before the run):
    the strip's limit with a 1.5 : 1 image, for the series fit an 8192-pixel image - the favourable bound, so that
    nothing measurable is refused."""
    if not math.isfinite(float(tilt_deg)):
        return 0.0
    t = abs(math.tan(math.radians(float(tilt_deg))))
    if t < 1e-6:
        return 0.0
    if series:
        return 0.5 * t * float(extent_a) if extent_a else float("nan")
    least = 0.5 * t * STRIP_MIN_PX * float(apix) if apix else 0.0         # (strip: w = max(tile, width / apix))
    if extent_a and side_a:
        if strip_fitted(tilt_deg, side_a, s.strip_spread_a):
            return min(max(0.5 * float(s.strip_spread_a), least), 0.5 * t * float(side_a))
        return 0.5 * t * float(extent_a)
    return max(0.75 * float(s.strip_spread_a), least)


def _across(shape, apix: float, axis_deg: float) -> float:
    """An image's extent (A) across the tilt axis."""
    a = math.radians(float(axis_deg))
    return (int(shape[1]) * abs(math.cos(a)) + int(shape[0]) * abs(math.sin(a))) * float(apix)


SEEN_MIN = 0.4                           # zero_seen: the least correlation at which a fit's only CTF zero in the band
                                         # counts as seen. Synthetic tilt images at 17.2 A/px (512 px, band 50 - 34.4 A,
                                         # 4 noise seeds each): 6.2 / 7 / 8 um, fits with their zero in the band 0.55 -
                                         # 0.84; pure noise and 3.4 um (no zero in the band; fits of 5.1 - 7.7 um)
                                         # -0.29 - 0.19. Not measured on real tilt images with one zero in the band


SEEN_ZEROS = 3                           # zero_seen of a fit with more zeros in the band reads its first SEEN_ZEROS
                                         # zeros only (seen_band): the right wide-retry fits below read 0.33 - 0.75 over
                                         # the whole band, 0.36 - 0.75 over the first 3 zeros (the wrong ones' highest
                                         # below 0.5: 0.33 either way)
SEEN_SHELLS = 16                         # seen_band shorter than this many spectrum shells (a fine pixel, a high
                                         # defocus): the whole band instead (zero_seen needs >= 8; a choice)
SEEN_MIN_WIDE = 0.3                      # zero_seen: the least correlation at which a fit kept from fit_tilt's wide
                                         # retry counts as seen. 5 real tilt series (205 tilts, Fourier-binned to
                                         # 1.35 / 5.4 / 8.1 / 10.8 A/px, default settings; reference: a particle-based
                                         # per-tilt defocus refinement, CTFFIND's for the 1 tilt without one):
                                         # 84 fits kept from the wide retry; the 11 within 1500 A of the reference
                                         # (5.4 / 8.1 A/px, mostly tilts >= 45 deg) read 0.36 - 0.75, the 73 others
                                         # (1.4 - 4.2x the reference: the true defocus outside the nominal window, at
                                         # 8.1 / 10.8 A/px often with no zero in the band) -0.60 - 0.33, and 0.62 (1.6x
                                         # at 1.35 A/px). At 0.3: 69 of the 73 marked, none of the 11. Not asked of the
                                         # window's fit kept after an untrusted retry, nor of every fit with more than
                                         # one zero: right fits at 1.35 A/px (1.5 um, tilts >= 36 deg) read 0.01 - 0.26


def seen_band(defocus: float, optics: Optics, lo: float, end: float, n: int = SEEN_ZEROS) -> tuple[float, float]:
    """(lo, e) A: the part of the band (lo, end) that holds the first n CTF zeros past lo at this defocus and half a
    period more; the whole band when it holds no more. Thon rings fade towards high resolution (envelope, astigmatism,
    a tilted image's defocus range) while |CTF| does not: over a band of many zeros the correlation zero_seen reads
    falls for a right fit too. (The phase is taken to rise across the band, as it does in tilt-image fit bands; where
    it never reaches the n-th zero, the whole band.)"""
    k, chi = _band_phase(defocus, optics, lo, end)
    i = np.nonzero(chi >= (math.floor(chi[0] / math.pi) + n + 0.5) * math.pi)[0]
    return (float(lo), float(end)) if not len(i) else (float(lo), float(1.0 / k[i[0]]))


def zero_in_band(defocus: float, optics: Optics, lo: float, end: float) -> float:
    """The resolution (A) of the first CTF zero inside the band (lo, end) A at this defocus (the first zero overall
    lies below the band at a high defocus); NaN when the band holds none."""
    k, chi = _band_phase(defocus, optics, lo, end)
    i = np.nonzero(chi >= (math.floor(chi[0] / math.pi) + 1) * math.pi)[0]
    return float(1.0 / k[i[0]]) if len(i) else float("nan")


def _band_phase(defocus: float, optics: Optics, lo: float, end: float):
    """(|k| 1/A, the CTF phase there) on a fine grid over the band (lo, end) A, as zero_seen computes the phase."""
    k = np.linspace(1.0 / lo, 1.0 / end, 4096)
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    w = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    return k, math.pi * lam * defocus * k ** 2 - 0.5 * math.pi * cs * lam ** 3 * k ** 4 + w


def zero_seen(img: torch.Tensor, apix: float, optics: Optics, defocus: float, band: tuple) -> float:
    """Whether an image's spectrum shows the CTF zero a defocus puts inside the band (res_lo, end) A: the correlation
    of its rotationally averaged amplitude spectrum there with |CTF| at that defocus, each less its own parabola in
    |k| (the smooth background and envelope). For a fit with one zero in the band, where the fit-resolution estimate
    (ring windows of two periods) cannot answer."""
    tile = ctf_tile(img.shape)
    ps = pp.power_spectrum(img, apix, tile).sqrt()
    from .engine import freqs
    fy, fx = freqs(tile, img.device)
    box = tile * float(apix)
    k = torch.sqrt((fy[:, None] / box) ** 2 + (fx[None, :] / box) ** 2)
    m = (k >= 1 / band[0]) & (k <= 1 / band[1])
    idx = torch.round(k[m] * box).long()
    if idx.numel() < 8:
        return 0.0
    n = int(idx.max()) + 1
    wd = gpu.wide(img)                       # (MPS has no float64: float32 there)
    cnt = torch.bincount(idx, minlength=n).to(wd)
    val = torch.bincount(idx, weights=ps[m].to(wd), minlength=n)
    ok = (cnt > 0).cpu().numpy()
    kk = np.arange(n)[ok] / box
    if len(kk) < 8:
        return 0.0
    prof = (val / cnt.clamp(min=1)).cpu().numpy()[ok]
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    w = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    c = np.abs(np.sin(math.pi * lam * defocus * kk ** 2 - 0.5 * math.pi * cs * lam ** 3 * kk ** 4 + w))
    x = (kk - kk.mean()) / max(np.ptp(kk), 1e-12)
    a, b = (y - np.polyval(np.polyfit(x, y, 2), x) for y in (prof, c))
    den = math.sqrt(float((a * a).sum())) * math.sqrt(float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def no_defocus(apix: float, optics: Optics, s, df_range, fit: dict, tilt_deg: float = 0.0, image=None,
               axis_deg: float = 0.0, series: bool = False, shape=None, on_strip: bool | None = None,
               wide: bool = False) -> str:
    """Why a tilt's fitted defocus is no measurement, "" when it is one. fit: defocus_u / defocus_v / fit_res_a.
    - No CTF zero inside the band the fit read (fit_band), at the highest defocus inside the fitted image
      (astigmatism's larger defocus + local_spread: a tilted image holds higher defoci than its centre's) -
      preprocess.ctf_unmeasurable, whose reason says whether the pixel, the band's cutoff or its low end limits.
    - One zero inside the band and no Thon ring window confirming the fit (fit resolution at the band's low end: the
      estimate needs two ring periods) - then the image itself is asked (zero_seen on `image`, the image the fit read
      or a function giving it): a zero it shows is a measurement (7 um at 17.2 A/px: one zero at 37.5 A), one it does
      not show is not. shape: the tilt image's (ny, nx), for the defocus range across it; on_strip: whether `image`
      is the strip fit_image cut (axis vertical: its width is the strip's) or the whole image - else as tilt_ctf would
      choose (local_spread).
    - wide: the fit of fit_tilt's wide retry (its nominal window's fit untrusted) - the image is asked whatever the
      number of zeros in the band and the fit resolution (SEEN_MIN_WIDE): a retry over the whole range kept fits
      several times the true defocus when that lay outside the window and had no zero in the band."""
    rng = df_range or (s.df_min_a, s.df_max_a)
    lo, end = fit_band(s, apix, tilt_deg, series)
    u, v = float(fit["defocus_u"]), float(fit["defocus_v"])
    if not (np.isfinite(u) and np.isfinite(v)):
        return "the fit gave no defocus"
    shape = shape if shape is not None else getattr(image, "shape", None)
    t_ = abs(math.tan(math.radians(float(tilt_deg)))) if math.isfinite(float(tilt_deg)) else 0.0
    if on_strip is not None and not series and shape is not None and torch.is_tensor(image):
        spread = 0.5 * t_ * (int(image.shape[-1]) * float(apix) if on_strip else _across(shape, apix, axis_deg))
    else:
        spread = local_spread(s, tilt_deg, _across(shape, apix, axis_deg) if shape is not None else None,
                              min(shape) * float(apix) if shape is not None else None, series, apix)
    if not np.isfinite(spread):
        spread = 0.5 * abs(math.tan(math.radians(float(tilt_deg)))) * 8192 * float(apix)
    # (every defocus from the smaller astigmatic one to the larger + spread: a zero of either axis is one)
    why = band_reason(pp.ctf_unmeasurable(apix, optics, (lo, s.res_hi_a), rng, min(u, v), abs(u - v) + spread, end=end),
                      s, apix, tilt_deg, series)
    if why:
        return why
    d = 0.5 * (u + v)
    fr = fit.get("fit_res_a")
    zeros = pp.ctf_zeros(d, optics, lo, end)
    one = zeros <= 1 and (fr is None or not np.isfinite(fr) or fr >= 0.99 * lo)
    if wide or one:
        img = image() if callable(image) else image
        if img is None:
            return ""
        band = seen_band(d, optics, lo, end)
        if (1 / band[1] - 1 / lo) * ctf_tile(img.shape) * float(apix) < SEEN_SHELLS:
            band = (lo, end)                     # (too few spectrum shells in the first zeros: the whole band)
        r = zero_seen(img, apix, optics, d, band)
        if r < (SEEN_MIN if one else SEEN_MIN_WIDE):
            if zeros <= 1:
                zero = zero_in_band(d, optics, lo, end)
                zero = zero if np.isfinite(zero) else pp.ctf_first_zero_a(d, optics)
                return (f"the tilt image's spectrum does not show the one CTF zero that the fitted defocus "
                        f"{d / 1e4:.2f} um puts inside the fit band ({lo:g} - {end:.1f} A at {float(apix):.2f} A/px; "
                        f"zero at {zero:.1f} A)")
            return (f"the tilt image's spectrum does not show the CTF zeros that the fitted defocus {d / 1e4:.2f} um "
                    f"puts inside the fit band ({lo:g} - {end:.1f} A at {float(apix):.2f} A/px)")
    return ""


def no_defocus_fix(why: str) -> str:
    """What to do about a no_defocus reason."""
    if why.startswith("the tilt image's spectrum"):
        return "a finer binning puts more CTF zeros inside the band"
    return pp.ctf_unmeasurable_fix(why)


COARSE_WARN_A = 25000.0                  # ctf_pixel_check without a nominal defocus: a pixel that measures no defocus
                                         # below this is a warning (tilt series are mostly taken at 2 - 6 um), a
                                         # lower limit only a log line (a choice, not measured: 8.6 A/px measures
                                         # from 1.5 um and would otherwise warn in every such job)


def _angles(a, n: int = 6) -> str:
    a = [float(x) for x in a]
    return ", ".join(f"{x:+g}" for x in a[:n]) + (", ..." if len(a) > n else "")


def ctf_pixel_check(src, s: "TomoMotionCtfSettings", ctf_only: bool, has_movie=None) -> tuple[str, list, list]:
    """Before any tilt is fitted: whether the CTF fits this job will run can measure defocus
    (preprocess.ctf_unmeasurable), tilt by tilt - each at the pixel the run uses for it (a movie read here: the
    movies' x bin; an imported tilt image, or a CTF-only job's: its own, mic_apix), over the search and in the band
    of the fit that the run keeps for it, and at the highest defocus its image can hold (local_spread): the strip fit
    (fit_band; its nominal window and the range that falls back on, _df_range / _wide_range), or with ctf_method
    series as _series_ctf - with at least 3 tilts whose series band is not empty, a tilt whose series band is empty
    fails and the others' series fit (series band, the window of the series' median nominal defocus, no fallback)
    replaces the strip fits; with fewer every tilt keeps its strip fit. ctf fit: every enabled tilt; ctf keep: the
    tilts without an imported defocus.
    (refusal, warnings, notes): the refusal when not one tilt can be measured (and none keeps an imported CTF); a
    warning per series and kind of reason for tilts that cannot, and for tilts whose nominal defocus has no zero inside
    the band; without a nominal defocus one line per pixel for the whole set (the lowest measurable defocus, which with
    the series fit differs per tilt): a warning when it is above COARSE_WARN_A, else a note (the log). Reasons and
    advice name the pixel where it sets the band's end (band_reason).
    has_movie(i) -> per row of series i whether its movie is read here; default: the series' listed movies."""
    if s.ctf not in ("fit", "keep"):
        return "", [], []
    method = _series_method(s)
    n_fit = n_bad = kept = 0
    first_why, warns, notes, limits, n_on = "", [], [], {}, {}
    checked = False
    memo = {}                                   # (many series share their tilt schemes: one computation per geometry)

    def once(f, *a):
        k = (f.__name__,) + tuple(round(x, 4) if isinstance(x, float) else x for x in a)
        if k not in memo:
            memo[k] = f(*a)
        return memo[k]
    for i, ser in enumerate(src.series):
        rows = np.asarray(src.rows(i))
        col = lambda name, default: (np.asarray(src.tilts[name], np.float64)[rows] if name in src.tilts
                                     else np.full(len(rows), default))
        tilt, nom, en = col("tilt_deg", 0.0), col("defocus_nominal_um", np.nan), col("enabled", 1.0) > 0
        have = np.isfinite(col("defocus_u", np.nan)) & bool(ser.get("ctf"))
        movie = list(has_movie(i)) if has_movie is not None else [bool(m) for m in ser.get("files", {}).get("movie") or []]
        movie += [False] * (len(rows) - len(movie))
        own = float(ser.get("mic_apix") or ser["apix"])
        optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
        todo = [j for j in range(len(rows)) if en[j] and not (s.ctf == "keep" and have[j])]
        kept += int(en.sum()) - len(todo)
        if not checked and not (s.ctf == "keep" and have.all()):   # (a search to check only where a tilt is fitted -
            #                                          disabled ones too: the run fits them)
            pp.check_ctf_search((s.df_min_a, s.df_max_a), s.res_lo_a, s.res_hi_a,
                                names=("df_min_a", "df_max_a", "res_lo_a"))
            checked = True
        px = {j: own if ctf_only or not (s.use_movies and movie[j]) else float(ser["apix"]) * float(s.bin) for j in todo}
        bands = {j: fit_band(s, px[j], tilt[j], True) for j in todo} if method else {}
        in_series = [j for j, (lo_, end_) in bands.items() if lo_ > end_]     # (tilts with a band; an empty one fails)
        by_series = method and len(in_series) >= 3
        rng_s = _df_range(s, float(np.nanmedian(nom[in_series])) if np.isfinite(nom[in_series]).any() else float("nan"))
        low, whys = [], {}
        for j in todo:
            apix = px[j]
            series = by_series
            if series:                               # (the series fit's window: no fallback range)
                bot, top = rng_s
            else:                                    # (the nominal window, then the range it falls back on)
                rng = _df_range(s, float(nom[j]))
                bot, top = s.df_min_a, (_wide_range(s, rng) or rng)[1]
            lo, end = fit_band(s, apix, tilt[j], series)
            spread = local_spread(s, tilt[j], series=series, apix=apix)
            if not np.isfinite(spread):              # (the series fit, image size not known yet)
                spread = 0.5 * abs(math.tan(math.radians(tilt[j]))) * 8192 * apix if np.isfinite(tilt[j]) else 0.0
            n_fit += 1
            key = (optics.voltage_kv, optics.cs_mm, optics.q0)
            unm = lambda d_, sp_, k_=key: pp.ctf_unmeasurable(apix, optics, (lo, s.res_hi_a), (bot, top), d_, sp_,
                                                              end=end)
            why = band_reason(once(lambda *_: unm(None, spread), "u", key, apix, lo, end, bot, top, spread), s, apix,
                              tilt[j], series)
            if why:
                n_bad += 1
                whys.setdefault(_reason_kind(why), []).append((tilt[j], why))   # one line per kind
                first_why = first_why or why
                continue
            known = np.isfinite(nom[j]) and nom[j] != 0
            if known:
                w_ = once(lambda *_: unm(abs(nom[j]) * 1e4, spread), "n", key, apix, lo, end, bot, top, spread,
                          float(abs(nom[j])))
                if w_:
                    low.append((tilt[j], abs(nom[j]), apix, band_reason(w_, s, apix, tilt[j], series)))
                continue
            first = once(lambda *_: pp.ctf_measurable_from_a(apix, optics, (lo, s.res_hi_a), (bot, top), end=end), "f",
                         key, apix, lo, end, bot, top)
            if first is not None and first > bot * 1.001:
                limits.setdefault(round(apix, 3), []).append(
                    (first, lo, end, end <= 2.2 * apix or _pixel_limits(s, apix, tilt[j], series), ser["name"]))
            n_on[round(apix, 3)] = n_on.get(round(apix, 3), 0) + 1
        for kind in whys.values():               # reasons that differ only in their numbers (the series fit's band
            t0, why = kind[0]                    # end is per tilt) are one kind: its first tilt's reason
            at = f" (at {t0:+g}°)" if len({w for _, w in kind}) > 1 else ""
            warns.append(f"{ser['name']}: {len(kind)} of {int(en.sum())} tilts (tilt angles "
                         f"{_angles([x[0] for x in kind])}) cannot be fitted and get no CTF values{at}: {why} - "
                         f"{pp.ctf_unmeasurable_fix(why)}")
        if low:
            apix = low[0][2]
            warns.append(f"{ser['name']}: {len(low)} of {int(en.sum())} tilts (tilt angles {_angles([x[0] for x in low])}"
                         f") have a nominal defocus ({min(x[1] for x in low):.2f} - {max(x[1] for x in low):.2f} µm) "
                         f"with no CTF zero inside the fit band at {apix:.2f} Å/px: a tilt fitted there gets no CTF "
                         f"values - {pp.ctf_unmeasurable_fix(low[0][3])}")
    for apix, lim in limits.items():             # one line per pixel for the whole set (the series fit's band end,
        for out, part in ((warns, [x for x in lim if x[0] > COARSE_WARN_A]),           # and so the limit, is per tilt)
                          (notes, [x for x in lim if x[0] <= COARSE_WARN_A])):
            if not part:
                continue
            f0, f1 = min(x[0] for x in part), max(x[0] for x in part)
            e0, e1 = min(x[2] for x in part), max(x[2] for x in part)
            sers = sorted({x[4] for x in part})
            below = f"{f1 / 1e4:.2f} µm" if f1 - f0 < 50 else f"{f0 / 1e4:.2f} - {f1 / 1e4:.2f} µm (by tilt)"
            band = f"{part[0][1]:g} - {e0:.1f} Å" if e1 - e0 < 0.05 else f"{part[0][1]:g} - {e0:.1f} to {e1:.1f} Å"
            who = sers[0] if len(sers) == 1 else f"{len(sers)} series"
            some = "" if len(part) == n_on[apix] else f" ({len(part)} tilt{'s' if len(part) > 1 else ''})"
            out.append(f"{who}: tilt images of {apix:.2f} Å/px{some}: a defocus below {below} has no CTF zero inside "
                       f"the fit band ({band}) and is not measured: such tilts get no CTF values - "
                       f"{'fit the CTF at a finer binning' if any(x[3] for x in part) else 'extend the fit band'}")
    if n_fit and n_bad == n_fit and not kept:
        return (f"no tilt's CTF can be fitted: {first_why} - {pp.ctf_unmeasurable_fix(first_why)}, or set ctf none (no "
                "CTF correction downstream)"), [], []
    return "", warns, notes


def fit_tilt(img: torch.Tensor, apix: float, optics: Optics, tilt: float, axis: float, s: TomoMotionCtfSettings,
             df_range=None, log=None, retry_wide: bool = True) -> dict:
    """CTF of one tilt (tilt_ctf) and, above 10 deg, the defocus slope perpendicular to the tilt axis
    (patch_defocus: plane through 3 x 3 regions). A fit in a nominal window (_df_range) that cannot be trusted
    (pipeline.ctf_fit_failed: no Thon ring agrees, no ring window holds against decoy defoci, or the defocus sits at
    the window's bound - the true one outside it)
    is fitted again over the whole range (_wide_range) and that fit kept when it can be trusted (not with
    retry_wide off: the series-consistency refit near the series' median)."""
    lo, end = fit_band(s, apix, tilt)
    if not lo > end:                                 # (an empty band: nothing to fit - a tilt left out, or a set of
        why = pp.ctf_unmeasurable(apix, optics, (lo, s.res_hi_a), df_range or (s.df_min_a, s.df_max_a))   # pixels)
        if log:
            log(f"tilt {tilt:+.1f}°: no defocus measured: {why} - {pp.ctf_unmeasurable_fix(why)}")
        return dict({k: float("nan") for k in FAILED_NAN}, ctf_failed=FAILED_PIXEL)
    fit = tilt_ctf(img, apix, optics, tilt, axis, s, df_range)
    wide = _wide_range(s, df_range) if retry_wide else None
    from_wide = False
    if wide is not None:
        from .pipeline import ctf_fit_failed
        why = ctf_fit_failed(fit, s.res_lo_a, df_range)
        if why:
            f2 = tilt_ctf(img, apix, optics, tilt, axis, s, wide)
            ok = not ctf_fit_failed(f2, s.res_lo_a, wide)
            if log:
                log(f"tilt {tilt:+.1f}°: fit in {df_range[0]:.0f}-{df_range[1]:.0f} Å untrusted ({why}); over "
                    f"{wide[0]:.0f}-{wide[1]:.0f} Å: {0.5 * (f2.defocus_u + f2.defocus_v):.0f} Å, fit "
                    f"{f2.fit_res_a:.1f} Å" + (" - kept" if ok else " - not trusted either: the window's fit kept"))
            if ok:                                   # (no_defocus asks the image whether it shows its zeros)
                fit, df_range, from_wide = f2, wide, True
    # a defocus with no CTF zero inside the fit band (tilt images binned too far) is not a measurement: no CTF values
    # (NaN) and ctf_failed > 0 - a reconstruction that corrects the CTF refuses the tilt instead of using the number
    fimg, on = fit_image(img, apix, tilt, axis, s)   # (the image the fit read: its width sets the defocus range)
    why = no_defocus(apix, optics, s, df_range, dict(defocus_u=fit.defocus_u, defocus_v=fit.defocus_v,
                                                     fit_res_a=fit.fit_res_a), tilt, fimg, axis, shape=img.shape,
                     on_strip=on, wide=from_wide)
    if why:
        if log:
            log(f"tilt {tilt:+.1f}°: no defocus measured: {why} - {no_defocus_fix(why)}")
        return dict({k: float("nan") for k in FAILED_NAN}, ctf_failed=failed_kind(why))
    out = dict(defocus_u=fit.defocus_u, defocus_v=fit.defocus_v, defocus_angle=fit.angle, ctf_fit_res_a=fit.fit_res_a,
               ctf_score=fit.score, ctf_failed=0.0)
    if getattr(s, "sample_tilt", False):
        try:
            from . import ctfthick
            m = ctfthick.measure(img, apix, optics, fit, res_lo=20.0, res_hi=max(4.0, 2.1 * apix))
            nan = float("nan")
            out.update(thickness_max_a=m["thickness_normal_a"] if m["measured"] else nan,
                       sample_tilt_deg=m["tilt_deg"] if m["tilt_deg"] is not None else nan,
                       sample_axis_deg=m["axis_deg"] if m["axis_deg"] is not None else nan)
            if ctfthick.research():                  # (CELERIS_THICKNESS_FIT: the fit itself, a research reading)
                out.update(thickness_fit_a=m["thickness_normal_a"] if m["measured"] else nan,
                           thickness_node_seen=1.0 if m["node_seen"] else 0.0)
        except Exception as e:                       # a sample-tilt measurement never fails a job
            if log:
                log(f"sample tilt skipped at {tilt:+.1f}° ({e!r})")
    if s.measure_gradient and abs(tilt) >= 10:
        try:
            pz = pp.patch_defocus(img, apix, optics, fit, grid=3, res_lo=s.res_lo_a, res_hi=max(s.res_hi_a, 8.0),
                                  span_a=6000.0, step_a=50.0)
            a = math.radians(axis)
            _, bx, by = pz["plane"]
            se = pz["plane_se"]
            out.update(slope_perp=bx * math.cos(a) + by * math.sin(a),
                       slope_perp_se=math.hypot(se[1] * math.cos(a), se[2] * math.sin(a)), slope_x=bx, slope_y=by)
        except Exception as e:                       # a geometry check never fails a job
            if log:
                log(f"defocus plane skipped at {tilt:+.1f}° ({e!r})")
    return out


def _df_range(s: TomoMotionCtfSettings, nominal_um: float):
    """The defocus window of a tilt with a nominal defocus c (mdoc TargetDefocus): c +- df_search_a, at least
    df_min_a. It is not cut at df_max_a (the bound of a search without a nominal): cut there, a TargetDefocus of 7 um
    gave the window 5.5 - 6 um, which holds neither the nominal nor, on EMPIAR-13735 TIL series, the true ~9 um."""
    if s.df_search_a > 0 and np.isfinite(nominal_um) and nominal_um != 0:
        c = abs(nominal_um) * 1e4
        lo, hi = max(s.df_min_a, c - s.df_search_a), c + s.df_search_a
        if hi > lo:
            return lo, hi
    return s.df_min_a, s.df_max_a


def _wide_range(s: TomoMotionCtfSettings, df_range):
    """The whole range a tilt's fit falls back on when its nominal window's fit is untrusted (fit_tilt): df_min_a to
    the larger of df_max_a and twice the window's top; None when df_range is that range already (or none)."""
    if df_range is None:
        return None
    wide = (float(s.df_min_a), float(max(s.df_max_a, 2.0 * float(df_range[1]))))
    if float(df_range[0]) <= wide[0] and float(df_range[1]) >= wide[1]:
        return None
    if float(df_range[0]) <= float(s.df_min_a) and float(df_range[1]) >= float(s.df_max_a):
        return None                                  # (the plain range: no nominal window)
    return wide


def tilt_motion_correct(fr: np.ndarray, gain, apix: float, dose_per_frame: float, **kw):
    """One tilt movie through preprocess.motion_correct (gain, defects, alignment, dose-weighted sums), as it is.
    Sparse counting movies (the RELION 5 tutorial's tilt movies: 8 frames, 3 e/A^2, gain-scaled counts, 93 % zeros,
    median sum 0) once got 64 added to every frame first: the hot-pixel rule then (median + 10 sqrt(median) + 10)
    replaced 11 % of their pixels and anti-correlated the even / odd sums. frame_defects has a rule of its own for
    sparse counts now (mean + 20 sd), and the offset, added before the gain, put 64 x gain(y, x) into every frame: a
    fixed pattern the alignment locked onto at zero shift (tests/test_tomo_motion.py, 10 % gain spread: sum vs gain
    r 0.89 and the drift not found, 0.2 A / frame for 2.9)."""
    return pp.motion_correct(fr, gain, apix, dose_per_frame, **kw)


def _mic_shape(path: str):
    """(ny, nx) of a tilt image file, None when it cannot be read."""
    import mrcfile
    try:
        with mrcfile.open(path, header_only=True, permissive=True) as m:
            return int(m.header.ny), int(m.header.nx)
    except Exception:                                # noqa: BLE001 - the size only widens a check
        return None


def _read_mic(path: str, dev) -> torch.Tensor:
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return torch.as_tensor(np.asarray(m.data, np.float32), device=dev)


AXIS_OFF_DEG = 5.0                       # a nominal tilt axis further from the one the images show is replaced
AXIS_KEEP_DEG = 50.0                     # tilts up to this kept at 24 Å for the axis check (it compares 15 - 48 deg)


class _AxisSet:
    """The set-wide tilt-axis decision of one job (tomo_axis): every series' evidence as it finishes, the decision so
    far, the axis each series' CTF strips were fitted along, and what the end changed."""

    def __init__(self, s, hand_possible: bool):
        self.s, self.hand_possible = s, hand_possible
        self.evs, self.state, self.dec, self.decided_after, self.order = {}, {}, None, None, []

    def working(self, i: int, nominal: float) -> float:
        """The axis a series' CTF strips are first fitted along: the set's once it is adopted, else the nominal."""
        from .tomo_axis import psi_of
        if self.s.axis_search and self.dec and self.dec["adopted"]:
            return psi_of(tuple(self.dec["turn"]), nominal)
        return nominal

    def add(self, i: int, name: str, ev: dict, log):
        from .tomo_axis import decide, describe_turn, psi_of
        self.evs[i] = ev
        self.order.append(i)
        if self.dec and self.dec["adopted"]:
            self.dec = dict(decide([self.evs[k] for k in self.order], self.hand_possible), adopted=True)
            return
        self.dec = decide([self.evs[k] for k in self.order], self.hand_possible)
        if self.dec["adopted"]:
            self.decided_after = f"{len(self.order)} series ({name})"
            t = tuple(self.dec["turn"])
            log(f"tilt axis adopted for the set after {self.decided_after}: {describe_turn(t)} - "
                f"{psi_of(t, ev['nominal']):.2f} deg for the mdoc's {ev['nominal']:.2f} (line: {self.dec['lines_for']} "
                f"series for, {self.dec['lines_against']} against; hand: {self.dec['hands_for']} for, "
                f"{self.dec['hands_against']} against); later series are fitted along it and only checked")


def _nominal_axes(project, src, s, inp) -> list:
    """Each series' nominal tilt axis: the setting's when given, else the import's (for a CTF-only job on an earlier
    TomoMotionCtf: the TomoImport behind it, as that job may have turned some series), else the series' own."""
    if s.tilt_axis_deg is not None:
        return [float(s.tilt_axis_deg)] * len(src.series)
    by_name = {}
    j = inp
    try:
        while j.type == "TomoMotionCtf":
            j = project.job(j.params["tilts"])
        by_name = {x["name"]: float(x["axis_deg"]) for x in TiltSeriesSet.load(project, j).series if "axis_deg" in x}
    except Exception:                                # an input chain that cannot be followed: the series' own values
        pass
    out = []
    for i, ser in enumerate(src.series):
        v = ser.get("nominal_axis_deg") if inp.type == "TomoMotionCtf" else None
        v = by_name.get(ser["name"], v) if inp.type == "TomoMotionCtf" else v
        if v is None:
            v = ser.get("axis_deg")
        if v is None:
            v = float(np.nanmedian(src.tilts["axis_deg"][src.rows(i)]))
        out.append(float(v))
    return out


def _refit_strips(project, src, todo, mics, cols, psi, mic_apix, optics, s, dev, log):
    """The CTF of these tilts fitted again along psi from their written tilt images (no frame alignment): the strip
    along the tilt axis and the defocus plane; the series' defocus given earlier to a tilt is taken back."""
    for j, r, tilt, _ in todo:
        img = _read_mic(project.abs(mics[j]), dev)
        for k, v in fit_tilt(img, mic_apix, optics, tilt, psi, s,
                             _df_range(s, float(src.tilts["defocus_nominal_um"][r])), log).items():
            cols[k][r] = v
        cols["ctf_from_series"][r] = 0.0
        del img
    return [(j, r, t, psi) for j, r, t, _ in todo]


def _set_axis(src, ser, rows, cols, psi):
    ser["axis_deg"] = round(float(psi), 3)
    src.tilts["axis_deg"][rows] = psi
    a = math.radians(psi)                            # slope_perp is along Rz(axis) x
    for r in rows:
        if np.isfinite(cols["slope_x"][r]):
            cols["slope_perp"][r] = cols["slope_x"][r] * math.cos(a) + cols["slope_y"][r] * math.sin(a)


def _series_axis(project, job, src, i, ser, rows, out, cols, todo_ctf, small, mic_apix, optics, s, dev, warnings,
                 log, axset, nominal, fit_psi):
    """A finished series' tilt axis: its evidence (tomo_axis.measure on the tilt images kept at 24 Å and its defocus
    planes) joins the set's; the axis it gets (tomo_axis.series_axis: the set's once adopted, else its own); its CTF
    strips fitted again only when that axis' line is not the one they were fitted along. Returns todo_ctf with the
    axis it now has."""
    from . import tomo_axis as tx
    say = lambda m: log(f"[{job.name}] {ser['name']}: {m}")
    tilts = src.tilts["tilt_deg"][rows].astype(np.float64)
    ok = np.array([bool(out["micrograph"][j]) and bool(src.tilts["enabled"][r]) for j, r in enumerate(rows)])
    try:
        ev = tx.measure([small.get(j) if ok[j] else None for j in range(len(rows))], tilts, nominal,
                        np.c_[cols["slope_x"][rows], cols["slope_y"][rows]], float(ser.get("hand", -1)), dev,
                        lambda m: say(m))
    except Exception as e:                           # a check never fails the job
        say(f"tilt-axis check skipped ({e!r})")
        _set_axis(src, ser, rows, cols, fit_psi)     # (the axis its CTF strips were fitted along)
        return todo_ctf
    ser["axis_evidence"] = ev
    axset.add(i, ser["name"], ev, lambda m: log(f"[{job.name}] {m}"))
    psi, how, own = tx.series_axis(ev, axset.dec)
    if own:
        say(f"keeps its own tilt axis {psi:.2f} deg: {own}")
    z = tx.hand_z(ev, psi)
    say(f"tilt axis {psi:.2f} deg ({how}; " + (f"line vote {ev['vote']:.1f} weight {ev['weight']:.2f}, "
        if ev.get("vote") is not None else "no clear line, ") + (f"defocus gradient z {z:+.1f})" if z is not None
                                                                else "no defocus gradient)"))
    if tx.line_diff(psi, fit_psi) > 0.05 and s.ctf != "none" and todo_ctf:
        todo_ctf = _refit_strips(project, src, todo_ctf, out["micrograph"], cols, psi, mic_apix, optics, s, dev, log)
        say(f"CTF fitted again along {psi:.2f} deg")
        fit_psi = psi
    _set_axis(src, ser, rows, cols, psi)
    axset.state[i] = dict(todo=[(j, r, t) for j, r, t, _ in todo_ctf], mics=list(out["micrograph"]), mic_apix=mic_apix,
                          optics=optics, fit_psi=fit_psi, own=own)
    return [(j, r, t, psi) for j, r, t, _ in todo_ctf]


def _without_images(ser: dict) -> dict:
    """A series not motion-corrected yet as the job page shows it (tomo_live): no tilt images of this job."""
    return dict(ser, files={k: v for k, v in ser.get("files", {}).items() if k not in ("micrograph", "even", "odd")})


def _settle_axes(project, job, src, cols, s, dev, warnings, log, axset, changed=None) -> dict | None:
    """At the end: the set's axis decided again from every series' evidence; a series fitted under another one gets
    it - its CTF strips fitted again from its tilt images when the line differs, only its axis (and slope_perp) turned
    by 180 deg when just the hand does; one that clearly disagrees keeps its own (a warning). changed(): called after
    each series changed (the job page's live file). Returns the record."""
    from . import tomo_axis as tx
    if not axset.evs:
        return None
    dec = tx.decide([axset.evs[k] for k in axset.order], axset.hand_possible, final=True)
    refit, flipped, own_names = [], [], []
    for i in axset.order:
        ser, st, ev = src.series[i], axset.state.get(i), axset.evs[i]
        if st is None:
            continue
        psi, how, own = tx.series_axis(ev, dec)
        rows = src.rows(i)
        if own:
            own_names.append(ser["name"])
            warnings.append(f"{ser['name']}: keeps its own tilt axis {psi:.1f} deg against the set's: {own}")
            log(f"[{job.name}] {warnings[-1]}")
        old = float(ser["axis_deg"])
        if abs(tx.wrap(psi - old)) < 0.05:
            continue
        if tx.line_diff(psi, st["fit_psi"]) > 0.05 and s.ctf != "none" and st["todo"]:
            todo = _refit_strips(project, src, [(j, r, t, None) for j, r, t in st["todo"]], st["mics"], cols, psi,
                                 st["mic_apix"], st["optics"], s, dev, log)
            if _series_method(s):                    # (fitted along the new axis: the series record still holds the old)
                _series_ctf(project, job, src, ser, todo, st["mics"], cols, s, st["mic_apix"], st["optics"], dev, log,
                            axis=psi)
            else:
                _consistency(project, job, src, ser, todo, st["mics"], cols, s, st["mic_apix"], st["optics"], dev,
                             log)
            st["fit_psi"] = psi
            refit.append(ser["name"])
            log(f"[{job.name}] {ser['name']}: tilt axis {old:.2f} -> {psi:.2f} deg ({how}); CTF fitted again along it "
                "from the written tilt images")
        elif _series_method(s) and st["todo"]:      # the same line turned 180 deg: the series fit's defocus gradient
            _series_ctf(project, job, src, ser, [(j, r, t, None) for j, r, t in st["todo"]], st["mics"], cols, s,
                        st["mic_apix"], st["optics"], dev, log, axis=psi)              # runs the other way: fitted again
            flipped.append(ser["name"])
            log(f"[{job.name}] {ser['name']}: tilt axis {old:.2f} -> {psi:.2f} deg ({how}; the same line: the series CTF "
                "fitted again, its defocus gradient reversed)")
        else:
            flipped.append(ser["name"])
            log(f"[{job.name}] {ser['name']}: tilt axis {old:.2f} -> {psi:.2f} deg ({how}; the same line: no CTF refit)")
        _set_axis(src, ser, rows, cols, psi)
        if changed is not None:
            changed()
    t = tuple(dec["turn"])
    nominals = [axset.evs[k]["nominal"] for k in axset.order]
    rec = dict(dec, turn_text=tx.describe_turn(t), nominal_deg=sorted({round(x, 2) for x in nominals}),
               adopted_deg=sorted({round(tx.psi_of(t, x), 2) for x in nominals}), series=len(axset.order),
               adopted_after=axset.decided_after, refit=refit, flipped=flipped, own=own_names)
    rec["note"] = tx.note(dec, len(axset.order), nominals, refit, flipped, own_names, axset.decided_after)
    log(f"[{job.name}] {rec['note']}")
    return rec


def _series_method(s) -> bool:
    return s.ctf == "fit" and str(getattr(s, "ctf_method", "strip")).strip().lower() == "series"


def _series_ctf(project, job, src, ser, todo_ctf, mics, cols, s, mic_apix, optics, dev, log, axis=None):
    """The CTF of a series' enabled tilts in one fit (tomo_ctf.fit_series) along its tilt axis (`axis`, default the
    series record's): replaces the per-tilt strip fits' defocus, astigmatism and fit resolution (their defocus planes
    stay: the axis' hand vote reads them). Disabled tilts keep their strip fits and take no part in the shared terms."""
    from . import tomo_ctf
    if "enabled" in src.tilts:
        en = np.asarray(src.tilts["enabled"], bool)
        todo_ctf = [x for x in todo_ctf if en[x[1]]]
    def fail(r, tilt, why):                          # (as fit_tilt: no measurement, no CTF values)
        cols["ctf_failed"][r] = failed_kind(why)
        for k in FAILED_NAN:
            if k in cols:
                cols[k][r] = np.nan
        log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: no defocus measured: {why} - {no_defocus_fix(why)}")
    bands = [fit_band(s, mic_apix, x[2], True) for x in todo_ctf]
    fits = [x for x, (lo, end) in zip(todo_ctf, bands) if lo > end]
    if len(fits) < 3:                                # (no series fit: every tilt keeps its strip fit)
        return
    for x, (lo, end) in zip(todo_ctf, bands):        # a tilt whose band the series fit leaves empty (its high end
        if not lo > end:                             # grows with the tilt) takes no part and has no CTF values
            fail(x[1], x[2], band_reason(pp.ctf_unmeasurable(mic_apix, optics, (lo, s.res_hi_a),
                                                             (s.df_min_a, s.df_max_a), end=end), s, mic_apix, x[2], True))
    todo_ctf = fits
    rows = [r for _, r, _, _ in todo_ctf]
    tilts = np.array([t for _, _, t, _ in todo_ctf], np.float64)
    psi = float(ser["axis_deg"] if axis is None else axis)
    nominal = src.tilts["defocus_nominal_um"][rows].astype(np.float64)
    rng = _df_range(s, float(np.nanmedian(nominal)) if np.isfinite(nominal).any() else float("nan"))
    loaders = [(lambda p=project.abs(mics[j]): _read_mic(p, dev)) for j, _, _, _ in todo_ctf]
    res = tomo_ctf.fit_series(loaders, mic_apix, optics, tilts, psi,
                              hand=int(ser.get("hand", -1)),
                              fit_hand=False,
                              df_range=rng, res_lo=s.res_lo_a, res_hi=s.res_hi_a,
                              log=lambda m: log(f"[{job.name}] {ser['name']}: {m}"))
    for r, f in zip(rows, res["tilts"]):
        cols["defocus_u"][r], cols["defocus_v"][r] = f["defocus_u"], f["defocus_v"]
        cols["defocus_angle"][r], cols["ctf_fit_res_a"][r] = f["defocus_angle"], f["fit_res_a"]
        cols["ctf_score"][r] = f["score"]
        cols["ctf_from_series"][r] = 0.0
        k = rows.index(r)
        shape = _mic_shape(project.abs(mics[todo_ctf[k][0]]))
        why = no_defocus(mic_apix, optics, s, rng, f, tilts[k], loaders[k], psi, series=True, shape=shape)
        cols["ctf_failed"][r] = 0.0
        if why:
            fail(r, tilts[k], why)
    ser["ctf_series"] = {k: round(float(v), 3) for k, v in res.items() if k != "tilts"}


def _consistency(project, job, src, ser, todo_ctf, mics, cols, s, mic_apix, optics, dev, log):
    """Second pass of a series' CTF: tilts far from the series' defocus fitted again near it (a ring alias fits a
    noisy tilt too); still far off and fitted only to low resolution (late, high tilts: little signal left): the
    series' defocus is the better guess (flagged ctf_from_series, for a later per-tilt refinement). The series'
    defocus: the median of the enabled tilts within 30 deg that have one (at least 3; else no such pass).
    Enabled tilts whose fit measured no defocus (fit_tilt: NaN, ctf_failed) are fitted again near the median of the
    tilts that have one - those within 30 deg, else all (at least 3); one still without a defocus gets the median
    (ctf_from_series 1, ctf_failed 0, no fit resolution or score) when at least half of the enabled tilts have a
    defocus by then and the median has a CTF zero inside the tilt's fit band. Neither when the fits of at least half
    of the enabled tilts put their defocus where the pixel measures none (FAILED_PIXEL). A refit that measures
    nothing never replaces a defocus that was measured."""
    if not todo_ctf or s.df_consistency_a <= 0:
        return
    en = np.asarray(src.tilts["enabled"], bool)
    df = 0.5 * (cols["defocus_u"] + cols["defocus_v"])
    low = [r for _, r, t, _ in todo_ctf if abs(t) <= 30 and np.isfinite(df[r]) and en[r]]
    # (few tilts within 30 deg with a defocus: the measured ones at any tilt - a real series at 8.1 A/px: the
    # low tilts' fits landed at 1.3 - 1.9 um and were refused, 12 of 41 tilts at 2.35 - 2.52 um vs CTFFIND's 2.52
    # at full resolution, 2 of them within 30 deg)
    ref = low if len(low) >= 3 else [r for _, r, _, _ in todo_ctf if np.isfinite(df[r]) and en[r]]
    if len(ref) < 3:
        return
    far = len(low) >= 3                                  # (the far-off pass: by the low tilts only, as before)
    med = float(np.median(df[ref]))
    rng = (max(1000.0, med - s.df_consistency_a), med + s.df_consistency_a)
    # the failed tilts are fitted again and given the median only when most fits put their defocus where this pixel
    # can measure one: else the series' defocus is likely too low for the pixel and its measured tilts ring aliases
    # (the same series at 10.8 A/px: 27 of 41 fits at 1.6 - 2.3 um, below the 2.3 um this pixel measures from, 6
    # measured at 4.8 - 7.0 um; fitted again near their median, every tilt was "measured" at 4.8 - 7.0 um)
    on = [r for _, r, _, _ in todo_ctf if en[r]]
    pixel = sum(1 for r in on if cols["ctf_failed"][r] == FAILED_PIXEL)
    recover = 2 * pixel < len(on)
    if not recover:
        log(f"[{job.name}] {ser['name']}: most tilts' fits put their defocus where this pixel measures none, so the "
            "tilts without a defocus are not given the series' defocus")
    for j, r, tilt, axis in todo_ctf:
        failed = cols["ctf_failed"][r] > 0
        if (failed and en[r] and recover) or (far and abs(df[r] - med) > s.df_consistency_a):
            img = _read_mic(project.abs(mics[j]), dev)
            old = df[r]
            f = fit_tilt(img, mic_apix, optics, tilt, axis, s, rng, log, retry_wide=False)
            del img
            if f["ctf_failed"] > 0:                  # (no measurement near the median: a measured fit stays)
                if not failed:
                    log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: no defocus measured near the series median "
                        f"{med:.0f} Å: its own fit {old:.0f} Å kept")
                continue
            for k, v in f.items():
                cols[k][r] = v
            log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: defocus {old:.0f} -> "
                f"{0.5 * (cols['defocus_u'][r] + cols['defocus_v'][r]):.0f} Å (series median {med:.0f})")
    df = 0.5 * (cols["defocus_u"] + cols["defocus_v"])
    if far:
        fr_lim = max(15.0, 1.5 * float(np.median(cols["ctf_fit_res_a"][low])))
        for j, r, tilt, axis in todo_ctf:
            if cols["ctf_fit_res_a"][r] > fr_lim and abs(df[r] - med) > 1500:
                log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: CTF fit only to "
                    f"{cols['ctf_fit_res_a'][r]:.1f} Å at {df[r]:.0f} Å: the series' defocus {med:.0f} Å used")
                cols["defocus_u"][r] = cols["defocus_v"][r] = med
                cols["defocus_angle"][r] = 0.0
                cols["ctf_from_series"][r] = 1.0
    bad = [x for x in todo_ctf if en[x[1]] and cols["ctf_failed"][x[1]] > 0]
    if not (recover and bad):
        return
    if 2 * (len(on) - len(bad)) < len(on):           # (most tilts without a defocus even near the median)
        log(f"[{job.name}] {ser['name']}: most tilts measured no defocus, so the series' defocus is not given to the "
            "others")
        return
    for j, r, tilt, axis in bad:
        if pp.ctf_zeros(med, optics, *fit_band(s, mic_apix, tilt)) >= 1:
            log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: no defocus measured: the series' defocus {med:.0f} Å used")
            cols["defocus_u"][r] = cols["defocus_v"][r] = med
            cols["defocus_angle"][r] = 0.0
            cols["ctf_from_series"][r] = 1.0
            cols["ctf_failed"][r] = 0.0


READ_AHEAD = 2                           # tilt movies read ahead on a thread while one is processed


class _Writer:
    """Tilt images written on a thread while the next tilt is processed (on a network file system the three
    float16 files of a super-resolution tilt took 0.85 s of its 2.2 s: RELION 5 tutorial movies, BeeGFS).
    done() waits for every write the calling thread queued and raises the first error. Each thread that writes (one
    worker per GPU: _run_motion) has a write thread of its own."""

    def __init__(self, project):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        self.project, self.pools, self.futs = project, {}, {}
        self._lock = threading.Lock()
        self.side = ThreadPoolExecutor(1)             # the page's live file: never in the way of the tilt images

    def _mine(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        k = threading.get_ident()
        with self._lock:
            if k not in self.pools:
                self.pools[k], self.futs[k] = ThreadPoolExecutor(1), []
            return self.pools[k], self.futs[k]

    def put(self, path, arr, apix, dtype):
        pool, futs = self._mine()
        futs.append(pool.submit(self._write, path, arr, apix, dtype))

    def _write(self, path, arr, apix, dtype):
        """One tilt image written after the disk check (scratch.promise: the job's other writes held too), so a full
        disk stops the job with the size needed rather than every job and program on that disk."""
        from . import scratch
        need = int(np.asarray(arr).size) * (2 if dtype == "float16" else 4) + 1024
        with scratch.promise(path, need, f"the tilt images in {os.path.dirname(path)}",
                             "free space on that disk, or bin the movies more (bin)"):
            return self.project.write_mrc(path, arr, apix, dtype)

    def call(self, fn):
        """fn once the writes queued so far (by every thread) are on disk, on a thread of its own (the job page's live
        file, tomo_live: a tilt it names is there; done() never waits for it - 25 writes took 13.7 s of a 203 s job on
        a busy NFS mount when they shared the image thread)."""
        with self._lock:
            before = [f for v in self.futs.values() for f in v]

        def after():
            for f in before:
                try:
                    f.result()
                except Exception:                    # noqa: BLE001 - done() reports it
                    return
            fn()
        self.side.submit(after)

    def done(self):
        _, futs = self._mine()
        with self._lock:
            todo, futs[:] = list(futs), []
        for f in todo:
            f.result()

    def close(self):
        try:
            with self._lock:
                todo = [f for v in self.futs.values() for f in v]
                for v in self.futs.values():
                    v.clear()
            for f in todo:
                f.result()
        finally:
            for pool in self.pools.values():
                pool.shutdown(wait=True)
            self.side.shutdown(wait=False, cancel_futures=True)


def _reader(paths: list, flip_y: bool):
    """Movies read ahead (READ_AHEAD at a time, in order) on a thread: get(j) returns movie j's frames (or the
    exception reading it raised)."""
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    futs = {}

    def read(p):
        fr = pp.read_movie(p)
        if fr.ndim not in (2, 3) or not fr.size or fr.dtype == object:   # mrcfile reads a damaged file as None
            raise ValueError("no image data")
        if fr.ndim == 2:
            fr = fr[None]
        return np.ascontiguousarray(fr[:, ::-1]) if flip_y else fr

    def get(j):
        for k in range(j, min(len(paths), j + 1 + READ_AHEAD)):
            if k not in futs and paths[k]:
                futs[k] = pool.submit(read, paths[k])
        return futs.pop(j).result()
    return get, pool


@logged
def run_tomo_motion(project: Project, job, log=print) -> dict:
    """The tilt series motion-corrected and CTF-fitted (tomo_stream.run: one pass, or passes as a Live session's
    input grows; the series an earlier run of this job did are kept, tomo_stream.Carry). Live, each tilt is also done
    as its movie arrives (arriving_tilts, while the job waits): when the series' .mdoc is complete and the import
    hands it over, the pass reads those tilts back (_cached_tilt) and only joins the series."""
    from .tomo_stream import run
    return run(project, job, lambda: _motion_pass(project, project.job(job), log), log,
               between=lambda: arriving_tilts(project, project.job(job), log), between_paused=False)


# ------------------------------------------------------------------------------------------- tilts as they arrive
TILT_CACHE = "TiltCache"                 # data/NNN/TiltCache/<series>/<movie stem>.json (+ _sum.mrc: the CTF's image)
ARRIVED_S = 5.0                          # a movie unchanged this long is complete (the series' own check is the import's)


def _tilt_key(movie: str, s, ser: dict, dose: float, pre: float, flip: bool, gain_name) -> str | None:
    """What a tilt image is made from: the movie file (path, size, mtime) and every value motion correction reads."""
    import hashlib
    try:
        st = os.stat(movie)
    except OSError:
        return None
    v = [os.path.realpath(movie), st.st_size, st.st_mtime_ns, s.bin, s.patches, s.gain, bool(flip), str(gain_name),
         s.dtype, float(ser["apix"]), float(ser["kv"]), round(float(dose), 5), round(float(pre), 5)]
    return hashlib.sha1(json.dumps(v, default=str).encode()).hexdigest()


def _cache_path(job, series: str, movie: str) -> str:
    stem = os.path.splitext(os.path.basename(movie))[0].replace(".", "_")
    return os.path.join(job.data_path, TILT_CACHE, series, stem + ".json")


def _cached_tilt(project, job, s, ser, src, r, movie, flip) -> dict | None:
    """A tilt done as it arrived (arriving_tilts), if it was made from this movie with these settings: its record
    (out: tilt image paths, drift_a, mic_apix, sum: the unweighted sum the CTF is fitted on, ctf: the fit and the axis
    it was fitted along)."""
    path = _cache_path(job, ser["name"], movie)
    try:
        with open(path) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    key = _tilt_key(movie, s, ser, float(src.tilts["dose"][r]), float(src.tilts["pre_exposure"][r]), flip,
                    job.params.get("gain_orientation"))
    if key is None or rec.get("key") != key or not all(
            os.path.isfile(project.abs(p)) for p in list(rec["out"].values()) + [rec["sum"]] if p):
        return None
    return rec


def _cached_fit(hit: dict | None, axis: float, rng) -> dict | None:
    """The CTF values of a tilt done as it arrived (its TiltCache record), when fitted along this axis over this
    defocus range with the angle model of this code (CTF_ANGLE_MODEL); None: fitted again. A record written before
    the model (its angle in the strip's frame) is fitted again from its image, never mixed into a series of
    image-frame angles."""
    c = (hit or {}).get("ctf") or {}
    if not c or int(c.get("angle_model") or 1) != CTF_ANGLE_MODEL or abs(c["psi"] - axis) >= 1e-3 or \
            not np.allclose(c["range"], rng) or "ctf_failed" not in c["values"]:     # (not judged: fitted again)
        return None
    return {k: (np.nan if v is None else v) for k, v in c["values"].items()}


_ARRIVING_SAID: set = set()               # (job id, series) whose pixel check arriving_tilts has logged


def arriving_tilts(project, job, log=print, now: float | None = None) -> int:
    """A live TomoMotionCtf's work while it waits: the tilts of series its TomoImport has not taken yet (their .mdoc
    still growing: tomo_stream.complete_series) motion-corrected and CTF-fitted as their movies arrive (unchanged for
    ARRIVED_S), each kept as the pass would write it (data/NNN/Tilts) with a record (data/NNN/TiltCache): the pass
    then reads them back instead of correcting them again. Only for an input TomoImport that reads an .mdoc folder,
    with movies. Returns the tilts done."""
    from .moviejobs import _wsl
    from .tomo_io import TomoImportSettings, _apply_exclude, _concat, _mdoc_paths, parse_mdoc, series_from_mdoc, \
        tilt_series_name
    s = settings_of(job, TomoMotionCtfSettings)
    if not job.params.get("live") or not s.use_movies:
        return 0
    try:
        inp = project.job(int(job.params["tilts"]))
    except (KeyError, TypeError, ValueError):
        return 0
    if inp.type != "TomoImport":
        return 0
    si = settings_of(inp, TomoImportSettings)
    if not si.mdoc:
        return 0
    try:
        known = {x["name"] for x in TiltSeriesSet.load(project, inp).series}
    except Exception:                                # noqa: BLE001 - no series imported yet
        known = set()
    try:
        paths = _mdoc_paths(si.mdoc)
    except ValueError:
        return 0
    now = time.time() if now is None else now
    dev = gpu.default()
    writer, done = None, 0
    from contextlib import ExitStack
    from .tomo_stream import SlotAbandoned, work_slot
    slot = ExitStack()                           # (a work slot once a tilt is there to do: tomo_stream.work_slot)
    try:
        from .tomo_io import repeated_mdocs
        from .tomo_stream import MISSING_FACTOR
        again = {} if si.names else repeated_mdocs(paths, known)     # (the import's rule: complete_series)
        for p in paths:
            name = tilt_series_name(p)
            if name in known or (si.names and name not in {str(n) for n in si.names}) or p in again:
                continue
            try:
                n_sec = len(parse_mdoc(p)["sections"])
                if n_sec < 1 or (n_sec < 3 and now - os.stat(p).st_mtime >= MISSING_FACTOR * 60.0):
                    continue                         # (nothing yet; or a preview / aborted series: never imported)
                ser, cols = series_from_mdoc(p, _wsl(si.frames) if si.frames else "", si.dose_per_tilt,
                                             si.tilt_axis_deg, si.apix, si.kv, si.cs_mm, si.amp_contrast, si.hand)
            except (OSError, ValueError):
                continue
            one = _concat([(ser, cols)])
            _apply_exclude(one, si.exclude)
            ser = one.series[0]
            if (job.id, ser["name"]) not in _ARRIVING_SAID:      # said once, never refused here: the series' pass
                _ARRIVING_SAID.add((job.id, ser["name"]))        # (or the job's making) refuses
                try:
                    refusal, w, _ = ctf_pixel_check(one, s, False)
                    for m in ([f"{ser['name']}: {refusal}"] if refusal else w):
                        log(f"[{job.name}] {m}")
                except ValueError as e:
                    log(f"[{job.name}] {ser['name']}: {e}")
            movies = ser["files"]["movie"]
            flip = job.params.get("frames_flipped")
            if flip is None:
                flip = frames_flipped(s.flip_y, [m for m in movies if m and os.path.isfile(m)])
            sf = replace(s, flip_y=bool(flip))
            nominal = float(s.tilt_axis_deg) if s.tilt_axis_deg is not None else float(
                ser.get("axis_deg", np.nanmedian(one.tilts["axis_deg"])))
            optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
            for j, r in enumerate(one.rows(0)):
                m = movies[j] if j < len(movies) else ""
                if not (m and os.path.isfile(m)) or not bool(one.tilts["enabled"][r]):
                    continue
                try:
                    if now - os.stat(m).st_mtime < ARRIVED_S:
                        continue                     # (still being written)
                except OSError:
                    continue
                if _cached_tilt(project, job, sf, ser, one, r, m, flip) is not None or \
                        _unreadable(job, ser["name"], m) == os.stat(m).st_mtime_ns:
                    continue
                if writer is None:
                    try:
                        slot.enter_context(work_slot(project, job, log))
                    except SlotAbandoned:        # (paused while it waited for a GPU slot)
                        return done
                    writer = _Writer(project)
                try:
                    if _arrived_tilt(project, job, sf, ser, one, r, m, flip, nominal, optics, writer, dev, log):
                        done += 1
                except Exception as e:                  # noqa: BLE001 - the pass does this tilt (and says why)
                    _unreadable(job, ser["name"], m, mark=True)
                    log(f"[{job.name}] {ser['name']} {os.path.basename(m)}: not done as it arrived ({str(e)[:120]}); "
                        "the series' pass does it")
    finally:
        if writer is not None:
            writer.close()
        slot.close()
    if done:
        from .engine import release_cache
        release_cache()
    return done


def _unreadable(job, series: str, movie: str, mark: bool = False):
    """A movie arriving_tilts could not do (a damaged movie: the pass leaves its tilt out, saying why): its mtime_ns as
    marked (mark: noted now), so it is not read again every few seconds while unchanged."""
    path = _cache_path(job, series, movie)[:-5] + ".unreadable"
    if mark:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                fh.write(str(os.stat(movie).st_mtime_ns))
        except OSError:
            pass
        return None
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def _arrived_tilt(project, job, s, ser, one, r, movie, flip, axis, optics, writer, dev, log) -> bool:
    """One arrived tilt (arriving_tilts): its frames as _motion_series corrects them, the tilt images and the unweighted
    sum written, the CTF fitted along the nominal axis, the record last (after the files)."""
    t0 = time.time()
    fr = pp.read_movie(movie)
    if fr.ndim not in (2, 3) or not fr.size or fr.dtype == object:
        raise ValueError("no image data")
    if fr.ndim == 2:
        fr = fr[None]
    if flip:
        fr = np.ascontiguousarray(fr[:, ::-1])
    gain = _job_gain(project, job, s, fr, log) if s.gain else None
    frames = max(1, len(fr))
    tilt = float(one.tilts["tilt_deg"][r])
    mic = tilt_motion_correct(fr, gain, ser["apix"], float(one.tilts["dose"][r]) / frames, bin=s.bin,
                              pre_dose=float(one.tilts["pre_exposure"][r]), patches=s.patches, kv=ser["kv"], device=dev,
                              gain_model=pp.gain_defect_model(job.params))
    del fr
    stem = os.path.splitext(os.path.basename(movie))[0].replace(".", "_")
    base = os.path.join(job.data_path, "Tilts", ser["name"], stem)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    out = {}
    for kind, img, suf in (("micrograph", mic.sum_dw, ""), ("even", mic.halves[0] if mic.halves else None, "_EVN"),
                           ("odd", mic.halves[1] if mic.halves else None, "_ODD")):
        if img is not None:
            writer.put(base + suf + ".mrc", img.cpu().numpy(), mic.apix, s.dtype)
            out[kind] = project.rel(base + suf + ".mrc")
    cpath = _cache_path(job, ser["name"], movie)
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    sum_path = cpath[:-5] + "_sum.mrc"
    writer.put(sum_path, mic.sum.cpu().numpy(), mic.apix, "float16")
    sh = mic.shifts
    rec = dict(key=_tilt_key(movie, s, ser, float(one.tilts["dose"][r]), float(one.tilts["pre_exposure"][r]), flip,
                             project.job(job.id).params.get("gain_orientation")),
               out=out, sum=project.rel(sum_path), mic_apix=float(mic.apix),
               drift_a=float(np.linalg.norm(np.diff(sh, axis=0), axis=1).sum()) if len(sh) > 1 else 0.0)
    if s.ctf == "fit":
        rng = _df_range(s, float(one.tilts["defocus_nominal_um"][r]))
        f = fit_tilt(mic.sum, mic.apix, optics, tilt, axis, s, rng, log)
        rec["ctf"] = dict(psi=float(axis), range=[float(x) for x in rng], angle_model=CTF_ANGLE_MODEL,
                          values={k: (None if not np.isfinite(v) else float(v)) for k, v in f.items()})
    del mic
    writer.done()                                    # (the files first: a record names only what is on disk)
    tmp = cpath + f".tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(rec, fh)
    pathmap.replace(tmp, cpath)
    log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: done as it arrived ({time.time() - t0:.1f} s)")
    return True


def _motion_pass(project: Project, job, log=print) -> dict:
    from .tomo_stream import Carry
    s = settings_of(job, TomoMotionCtfSettings)
    src = TiltSeriesSet.load(project, job.params["tilts"])
    carry = Carry(project, job, src, log, settings=s)
    if carry.unchanged:
        return {k: v for k, v in project.summary_of(job).items() if k != "live"}
    carry.apply(src)
    movies = [m for i in range(len(src.series)) for m in src.tilt_files(project, i, "movie")]   # (as read here)
    inp = project.job(job.params["tilts"])
    # the movies this job reads (as _motion_series: none for a CTF-only job or with use_movies off, none missing on
    # disk): auto decides on these - imported tilt images and an .mdoc's stack are taken as they are, flipped or not
    read = [m for m in movies if m and os.path.isfile(m)] if s.use_movies and inp.type != "TomoMotionCtf" else []
    asked = s.flip_y
    flip = frames_flipped(asked, read)
    s = replace(s, flip_y=flip)                    # (the readers take the decision)
    kind = "TIFF" if any(str(m).lower().endswith(TIFF_EXT) for m in read) else "MRC / EER" if read else "none"
    convention = (f"frames read y-flipped (flip_y {asked}; movies {kind}: "
                  "RELION's convention, the .mdoc's frame)" if flip else
                  f"frames read as stored (flip_y {asked}; movies {kind})")
    if not read:
        convention += "; no movies motion-corrected here: the tilt images as imported"
    if inp.type == "TomoMotionCtf":                # CTF only: the input's tilt images as they are
        flip = bool(inp.params.get("frames_flipped", frames_flipped(inp.params.get("flip_y", False), movies)))
        convention = f"the tilt images of {inp.name} as they are ({'y-flipped' if flip else 'as stored'} frames)"
    log(f"[{job.name}] {convention}")
    project.update_params(job, frames_flipped=flip, movies_read=bool(read))
    readable = set(read)
    refusal, coarse, notes = ctf_pixel_check(src, s, inp.type == "TomoMotionCtf",
                                             lambda i: [m in readable for m in src.tilt_files(project, i, "movie")])
    if refusal:                                    # (before any movie is read: every fit would be a number set by noise)
        raise ValueError(refusal)
    for w in coarse + notes:
        log(f"[{job.name}] {w}")
    dev = gpu.default()
    t_start = time.time()
    n = len(src.tilts["ts"])
    cols = {k: np.full(n, np.nan, np.float32) for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res_a",
                                                        "ctf_score", "drift_a", "slope_perp", "slope_perp_se",
                                                        "slope_x", "slope_y", "thickness_max_a", "sample_tilt_deg",
                                                        "sample_axis_deg", "thickness_fit_a", "thickness_node_seen")}
    cols["ctf_from_series"] = np.zeros(n, np.float32)
    cols["ctf_failed"] = np.zeros(n, np.float32)   # > 0: the fit measured no defocus (fit_tilt): no CTF values
    cols["drift_a"] = src.column("drift_a").astype(np.float32).copy()      # kept where no movie is aligned here
    if carry.done:
        cols["drift_a"] = cols["drift_a"].astype(np.float32)
        carry.copy_into(src, cols)
        _kept_model(job, src, carry.done)
    gain = None
    warnings = list(coarse[:5])
    writer = _Writer(project)
    try:
        return _run_motion(project, job, s, src, dev, t_start, n, cols, gain, warnings, writer, log,
                           devs=gpu.job_devices(getattr(s, "gpus", "auto")), convention=convention,
                           movies_read=bool(read), carry=carry)
    finally:
        writer.close()


def _kept_model(job, src, done) -> None:
    """The series an earlier run of this job made and this one keeps (Carry) are kept as they are: when that run was
    made before CTF_ANGLE_MODEL 2 (its series without a record, the job without the parameter), they are recorded
    ctf_angle_model 1 - strip fits' angles in the strip's frame, turned when read (tomo_io.image_frame_angles) - beside
    the series fitted now (2). Never converted here: jobs made from the earlier output still equal it, so their angles
    are followed to this job as carried (tomo_io.strip_frame_turns)."""
    if int(job.params.get("ctf_angle_model", 1)) >= CTF_ANGLE_MODEL:
        return
    for i in done:
        src.series[i].setdefault("ctf_angle_model", 1)


def _at_record(ser: dict, s, job) -> None:
    """Where a series' defocus is measured (tomo_io.CTF_AT_MODEL): fitted here by a job made with that model - the
    image centre's (`ctf_at`); keep - the input's record stays; none, or a job made before - no record (read as it
    was)."""
    if s.ctf == "fit" and int(job.params.get("ctf_at_model") or 1) >= CTF_AT_MODEL:
        ser["ctf_at"] = CTF_AT_IMAGE
    elif s.ctf != "keep":
        ser.pop("ctf_at", None)


def _angle_record(ser: dict, s) -> None:
    """A series this job writes: ctf fit - its angles fitted here, in the image's frame (CTF_ANGLE_MODEL); keep / none -
    the input's angles kept, so its record stays, or none (followed to the job that wrote them) when that was older."""
    if s.ctf == "fit":
        ser["ctf_angle_model"] = CTF_ANGLE_MODEL
    elif int(ser.get("ctf_angle_model") or 0) < CTF_ANGLE_MODEL:
        ser.pop("ctf_angle_model", None)


_RECORDED_GAINS: dict = {}       # (gain file, its version, orientation, frame shape) -> the oriented gain (kept) or None
_RECORDED_GAINS_LOCK = threading.Lock()


def _recorded_gain(path, name, shape):
    """The gain file in a recorded orientation at this frame shape (preprocess.oriented_gain; None: "unmatched", or it
    does not fit), made once per version of the file (its absolute path, device, inode, size, mtime and change time: a
    file replaced by another with the same mtime - cp -p - is another version), orientation and shape and handed out
    kept (preprocess.keep_gain: the same array every time, on each device and judged once); a file that cannot be
    stat'ed is read every time. Tilts arriving one by one ask for it per tilt: a defects-only orientation's defect map
    and line profiles were made again each time."""
    if name == pp.GAIN_UNMATCHED:
        return None
    try:
        fa = os.path.abspath(pathmap.located(path))
        st = os.stat(fa)
    except (OSError, TypeError, ValueError):
        g = pp.oriented_gain(pp.read_gain(path), name, tuple(shape))
        return None if g is None else pp.keep_gain(g)
    key = (fa, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, name, tuple(shape))
    with _RECORDED_GAINS_LOCK:
        if key not in _RECORDED_GAINS:
            if len(_RECORDED_GAINS) >= 4:
                _RECORDED_GAINS.clear()
            g = pp.oriented_gain(pp.read_gain(path), name, tuple(shape))
            _RECORDED_GAINS[key] = None if g is None else pp.keep_gain(g)
        return _RECORDED_GAINS[key]


def _job_gain(project, job, s, fr, log):
    """The job's gain at these frames: its recorded orientation (a resumed run, the next tilt; "unmatched": None; made
    once per file and orientation, _recorded_gain), else the one orient_gain finds with the job's rule
    (preprocess.gain_orient_model), recorded."""
    name = job.params.get("gain_orientation")
    if name:
        g = _recorded_gain(s.gain, name, fr.shape[-2:])
        if g is not None or name == pp.GAIN_UNMATCHED:
            return g
    gain, name = pp.orient_gain(pp.read_gain(s.gain), fr, log=log, return_name=True,
                                model=pp.gain_orient_model(job.params))
    project.update_params(job, gain_orientation=name)
    return gain


def _first_gain(project, job, s, src, log):
    """The gain oriented on the first movie that reads, in series order (as one GPU orients it on its first movie)."""
    for i in range(len(src.series)):
        for m in src.tilt_files(project, i, "movie"):
            if not (m and os.path.isfile(m)):
                continue
            try:
                fr = pp.read_movie(m)
            except Exception:                          # noqa: BLE001 - as the series' own read: the next movie
                continue
            if fr.ndim not in (2, 3) or not fr.size or fr.dtype == object:
                continue
            fr = fr[None] if fr.ndim == 2 else fr
            fr = np.ascontiguousarray(fr[:, ::-1]) if s.flip_y else fr
            return _job_gain(project, job, s, fr, log)
    return None


def _motion_series(project, job, s, src, i, nominal, fit_psi, ctf_only, cols, shared, lock, steps, live, writer, dev,
                   log) -> dict:
    """Series i on dev: every tilt's frames aligned (or its micrograph read), written, its CTF fitted along fit_psi;
    its rows of cols filled. What _join_series needs: out (the tilt images), small (tilts at 24 Å for the axis check),
    todo_ctf, mic_apix, optics, files, warnings."""
    ser = src.series[i]
    rows = src.rows(i)
    _angle_record(ser, s)                      # (its angles' frame, also on the live page)
    _at_record(ser, s, job)
    warnings = []
    small = {}                                 # the tilts at 24 Å for the axis check (no tilt image read again)
    files = ser.setdefault("files", {})
    imp = {k: list(files.get(k, [""] * len(rows))) for k in ("micrograph", "even", "odd")}
    out = {k: [""] * len(rows) for k in ("micrograph", "even", "odd")}
    optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
    mic_apix = None
    seen_apix = {}                             # (every enabled tilt's: check_tilt_sampling)
    todo_ctf = []
    movies = [m if (s.use_movies and not ctf_only and m and os.path.isfile(m)) else ""
              for m in src.tilt_files(project, i, "movie") or [""] * len(rows)]    # (Project.abs: path_map on a node)
    movies += [""] * (len(rows) - len(movies))   # (a series listing fewer movies than tilts: the rest as imported)
    stack = src.series_file(project, i, "stack")
    get_movie, pool = _reader(movies, s.flip_y)
    live.start(i, out)
    try:
        for j, r in enumerate(rows):
            with lock:
                steps(shared["n_seen"])
                shared["n_seen"] += 1
            live.tilt(i, j)
            tilt, axis = float(src.tilts["tilt_deg"][r]), fit_psi
            movie = movies[j]
            t0 = time.time()
            fr = None
            hit = _cached_tilt(project, job, s, ser, src, r, movie, s.flip_y) if movie else None
            if hit is not None:                      # done as it arrived (arriving_tilts): read back
                movie = ""
            if movie:
                try:
                    fr = get_movie(j)
                except Exception as e:               # a damaged movie (LZW_CORRUPT in an EMPIAR-10988 TIFF) loses its
                    src.tilts["enabled"][r] = False  # tilt, not the job
                    warnings.append(f"{ser['name']} tilt {int(src.tilts['z_value'][r])} ({tilt:+.1f}°): the movie "
                                    f"{os.path.basename(movie)} could not be read ({str(e)[:120]}) - left out")
                    log(f"[{job.name}] {warnings[-1]}")
                    continue
            if fr is not None:
                if s.gain and shared["gain"] is None and not shared["gain_tried"]:
                    with lock:
                        if shared["gain"] is None and not shared["gain_tried"]:     # (None after: no orientation
                            shared["gain"] = pp.keep_gain(_job_gain(project, job, s, fr, log))   # (read-only: on
                            shared["gain_tried"] = True                               # matched - not applied)
                frames = max(1, len(fr))
                mic = tilt_motion_correct(fr, shared["gain"], ser["apix"], float(src.tilts["dose"][r]) / frames,
                                          bin=s.bin, pre_dose=float(src.tilts["pre_exposure"][r]), patches=s.patches,
                                          kv=ser["kv"], device=dev, gain_model=pp.gain_defect_model(job.params))
                del fr
                mic_apix = mic.apix
                stem = os.path.splitext(os.path.basename(movie))[0].replace(".", "_")
                base = os.path.join(job.data_path, "Tilts", ser["name"], stem)
                os.makedirs(os.path.dirname(base), exist_ok=True)
                for kind, img, suf in (("micrograph", mic.sum_dw, ""), ("even", mic.halves[0] if mic.halves else None, "_EVN"),
                                       ("odd", mic.halves[1] if mic.halves else None, "_ODD")):
                    if img is None:
                        continue
                    p = base + suf + ".mrc"
                    writer.put(p, img.cpu().numpy(), mic.apix, s.dtype)
                    out[kind][j] = project.rel(p)
                sh = mic.shifts
                cols["drift_a"][r] = float(np.linalg.norm(np.diff(sh, axis=0), axis=1).sum()) if len(sh) > 1 else 0.0
                img_ctf = mic.sum
            elif hit is not None:
                for k, v in hit["out"].items():
                    out[k][j] = v
                mic_apix = float(hit["mic_apix"])
                cols["drift_a"][r] = float(hit["drift_a"])
                img_ctf = _read_mic(project.abs(hit["sum"]), dev)
            elif imp["micrograph"][j] and os.path.isfile(project.abs(imp["micrograph"][j])):
                for k in out:
                    out[k][j] = imp[k][j]
                img_ctf = _read_mic(project.abs(imp["micrograph"][j]), dev)
                import mrcfile
                with mrcfile.open(project.abs(imp["micrograph"][j]), header_only=True, permissive=True) as m:
                    mic_apix = float(m.voxel_size.x) or ser.get("mic_apix") or ser["apix"] * s.bin
            elif stack and os.path.isfile(stack):                       # mdoc with its image stack, no frames saved
                import mrcfile
                with mrcfile.mmap(stack, permissive=True) as m:
                    a = np.array(m.data[int(src.tilts["z_value"][r])], np.float32)
                mic_apix = ser["apix"]
                p = os.path.join(job.data_path, "Tilts", ser["name"], f"{ser['name']}_z{int(src.tilts['z_value'][r]):03d}.mrc")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                writer.put(p, a, mic_apix, s.dtype)
                out["micrograph"][j] = project.rel(p)
                img_ctf = torch.as_tensor(a, device=dev)
                del a
            else:
                src.tilts["enabled"][r] = False
                warnings.append(f"{ser['name']} tilt {int(src.tilts['z_value'][r])} ({tilt:+.1f}°): no movie and no "
                                "micrograph - left out")
                continue
            if bool(src.tilts["enabled"][r]):           # (a tilt left out is not in the series' views)
                seen_apix[j] = mic_apix
            if s.axis_search and abs(tilt) <= AXIS_KEEP_DEG:
                from .tomo_align import axis_image
                small[j] = axis_image(img_ctf, mic_apix, dev)
            keep = s.ctf == "keep" and ser.get("ctf") and np.isfinite(src.column("defocus_u")[r])
            if s.ctf == "none":
                pass
            elif keep:
                for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res_a"):
                    cols[k][r] = src.column(k)[r]
            else:
                rng = _df_range(s, float(src.tilts["defocus_nominal_um"][r]))
                f = _cached_fit(hit, axis, rng)                  # (fitted as it arrived)
                if f is None:
                    f = fit_tilt(img_ctf, mic_apix, optics, tilt, axis, s, rng, log)
                for k, v in f.items():
                    cols[k][r] = v
                todo_ctf.append((j, r, tilt, axis))
            del img_ctf
            df = 0.5 * (cols["defocus_u"][r] + cols["defocus_v"][r])
            log(f"[{job.name}] {ser['name']} {tilt:+5.1f}°: " + (f"defocus {df:.0f} Å, fit {cols['ctf_fit_res_a'][r]:.1f} Å, "
                                                                 if np.isfinite(df) else "") + f"{time.time() - t0:.1f} s")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    live.tilt(i, len(rows), force=True)          # (every tilt made: the page shows them during the checks below)
    writer.done()                                # the axis check and the second pass read the tilt images
    mic_apix = check_tilt_sampling(ser["name"], seen_apix) or mic_apix
    return dict(out=out, small=small, todo_ctf=todo_ctf, mic_apix=mic_apix, optics=optics, files=files,
                nominal=nominal, fit_psi=fit_psi, warnings=warnings)


def _join_series(project, job, s, src, i, r, cols, axset, warnings, live, dev, log):
    """A motion-corrected series joined, in series order: its warnings, its tilt-axis evidence and axis
    (_series_axis on this thread's device), the second CTF pass, its record; the live page."""
    ser = src.series[i]
    rows = src.rows(i)
    out, todo_ctf, mic_apix, optics, nominal = r["out"], r["todo_ctf"], r["mic_apix"], r["optics"], r["nominal"]
    ser["nominal_axis_deg"] = round(nominal, 3)
    warnings += r["warnings"]
    small = {j: t.to(dev) if torch.is_tensor(t) else t for j, t in r.pop("small").items()}
    if s.axis_search:
        todo_ctf = _series_axis(project, job, src, i, ser, rows, out, cols, todo_ctf, small, mic_apix, optics, s, dev,
                                warnings, log, axset, nominal, r["fit_psi"])
    else:
        _set_axis(src, ser, rows, cols, nominal)
    del small
    if _series_method(s) and todo_ctf:
        _series_ctf(project, job, src, ser, todo_ctf, out["micrograph"], cols, s, mic_apix, optics, dev, log)
    else:
        _consistency(project, job, src, ser, todo_ctf, out["micrograph"], cols, s, mic_apix, optics, dev, log)
    ser["files"] = dict(r["files"], **{k: v for k, v in out.items() if any(v)})
    ser["mic_apix"] = float(mic_apix or ser.get("mic_apix") or ser["apix"] * s.bin)
    ser["ctf"] = s.ctf != "none"
    _angle_record(ser, s)
    _at_record(ser, s, job)
    views = [p for j, p in enumerate(out["micrograph"]) if p and bool(src.tilts["enabled"][rows[j]])]
    first = (views or [p for p in out["micrograph"] if p] or [None])[0]   # (the enabled tilts' shape, as their
    if first:                                                             # pixel size: check_tilt_sampling)
        import mrcfile
        shapes = []
        for p in views or [first]:
            with mrcfile.open(project.abs(p), header_only=True, permissive=True) as m:
                shapes.append((int(m.header.ny), int(m.header.nx)))
        ser["shape"] = list(shapes[0])
        if len(set(shapes)) > 1:
            warnings.append(f"{ser['name']}: its tilt images have different sizes "
                            f"({', '.join(f'{x} x {y}' for y, x in sorted(set(shapes)))} px); the series records "
                            f"the first, {shapes[0][1]} x {shapes[0][0]} px")
    live.finish(i)


def _run_motion(project, job, s, src, dev, t_start, n, cols, gain, warnings, writer, log, devs=None,
                convention="", movies_read=True, carry=None) -> dict:
    """The series one at a time on each of devs (one worker thread per GPU: multigpu.map_devices) - frames, motion,
    tilt images, the first CTF fit (_motion_series) - and, in series order on this thread, what joins them: the
    set's tilt-axis evidence and decision (_series_axis), the second CTF pass, the series' record and the live page.
    A series is fitted along the set's axis when the decision was adopted before it started (one GPU: before it in
    series order; several: possibly later, as the earlier series still run - its strips are then fitted again from
    its written tilt images, as the end does for the series before the decision); otherwise every value is the one
    GPU's."""
    import threading
    from . import progress
    from .multigpu import UnitLog, describe, map_devices
    devs = list(devs or [dev])
    steps = progress.Steps(n, "tilt images", log=log, tag=f"[{job.name}]", last=True, what="tilt image")
    from .tomo_live import LiveTilts               # the series so far for the job page (tomoview), as they come
    live = LiveTilts(job, src, cols, unfinished=_without_images, submit=writer.call,
                     log=lambda m: log(f"[{job.name}] {m}"))
    inp = project.job(job.params["tilts"])
    ctf_only = inp.type == "TomoMotionCtf"         # an earlier TomoMotionCtf: its tilt images, the CTF fitted again
    if ctf_only:
        log(f"[{job.name}] CTF only: the tilt images of {inp.name} are read as they are (no frame alignment)")
    nominals = _nominal_axes(project, src, s, inp)
    axset = _AxisSet(s, hand_possible=s.ctf == "fit" and s.measure_gradient)
    todo = list(carry.todo) if carry is not None else list(range(len(src.series)))
    for i in sorted(set(range(len(src.series))) - set(todo)):     # kept from an earlier run: their axis evidence
        ev = src.series[i].get("axis_evidence")                    # counts in the set's decision, they stay as they
        if s.axis_search and isinstance(ev, dict) and ev:          # are (no state: _settle_axes leaves them)
            axset.add(i, src.series[i]["name"], ev, lambda m: log(f"[{job.name}] {m}"))
        live.finish(i)
    shared = dict(gain=gain, n_seen=0, gain_tried=gain is not None)   # (n_seen: the job page's run strip)
    lock = threading.Lock()
    if len(devs) > 1:
        log(f"[{job.name}] {len(src.series)} tilt series on {describe(devs)}, one at a time on each")
        if s.gain and not ctf_only and s.use_movies:
            shared["gain"] = pp.keep_gain(_first_gain(project, job, s, src, log))     # (the first movie's, as on one
                                                       # GPU; read-only: kept on each device with its defect mask once)
            shared["gain_tried"] = True

    ulog = UnitLog(log)                            # each worker's lines name its tilt series

    def work(wdev, i):
        return _motion_series(project, job, s, src, i, nominals[i], axset.working(i, nominals[i]), ctf_only, cols,
                              shared, lock, steps, live, writer, wdev, ulog)

    ready, nxt = {}, [0]

    def took(i, r):                                # in series order, whichever GPU finished first
        ready[i] = r
        while nxt[0] < len(todo) and todo[nxt[0]] in ready:
            k = todo[nxt[0]]
            _join_series(project, job, s, src, k, ready.pop(k), cols, axset, warnings, live, dev, log)
            nxt[0] += 1
    map_devices(devs, todo, work, done=took, label=lambda i: src.series[i]["name"], log=ulog)
    axis_rec = _settle_axes(project, job, src, cols, s, dev, warnings, log, axset,
                            changed=lambda: live.write(force=True)) if s.axis_search else None
    for k, v in cols.items():
        src.tilts[k] = v
    for i in todo:                                 # tilts whose fit measured no defocus (fit_tilt): said per series
        rows = src.rows(i)
        en = np.asarray(src.tilts["enabled"], bool)[rows]
        bad = (cols["ctf_failed"][rows] > 0) & en
        if bad.any():
            ang = ", ".join(f"{a:+g}" for a in np.asarray(src.tilts["tilt_deg"])[rows][bad][:6])
            warnings.append(f"{src.series[i]['name']}: {int(bad.sum())} of {int(en.sum())} tilts have no CTF values "
                            f"(tilt angles {ang}{', ...' if bad.sum() > 6 else ''}): their CTF fit measured no defocus "
                            "(the reason of each is in the log); a reconstruction or extraction that corrects the "
                            "CTF refuses these tilts")
            log(f"[{job.name}] {warnings[-1]}")
    if carry is not None:
        carry.stamp(src)
    src.save(job)
    live.remove()
    log(f"[{job.name}] live tilt series for the page: {live.rev} writes, {live.encode_s:.2f} s here + "
        f"{live.write_s:.2f} s on its own thread")
    w = frame_warning(axis_rec, s.flip_y, movies_read)
    if w:
        warnings.insert(0, w)
        log(f"[{job.name}] {warnings[0]}")
    summ = motion_summary(src, time.time() - t_start, warnings)
    summ["frames"] = convention
    if axis_rec:
        summ["axis"] = axis_rec
    if ctf_only:
        summ["ctf_only_of"] = inp.name
    try:
        from .plots_tomo import ctf_figure
        for i, ser in enumerate(src.series[:20]):
            if i in todo:                            # (kept series: their figure is there)
                ctf_figure(job.out(f"ctf_{ser['name']}.png"), src, i, title=f"{job.name} · {ser['name']}")
    except Exception as e:                           # a figure never fails a job
        log(f"[{job.name}] figure: {e!r}")
    return summ


def frame_warning(axis_rec: dict | None, flip_y, movies_read: bool = True) -> str | None:
    """The warning a set's axis decision calls for: mirrored tilt images (mirror_warning) or the mdoc's axis turned by
    180 deg (hand_turn_warning) - only when series' images voted for that turn's axis line (line_known). Without a
    line vote no turn or mirror of the mdoc's axis explains the images and tomo_axis.decide's turn is only the
    candidate whose direction the defocus gradient happens to favour: EMPIAR-13735's EER movies (mdoc -154.08 deg,
    axis in the images -95 deg, 21 deg from the nearest candidate line) got "mirrored: psi = 90 - mdoc" that way,
    while their tomograms have the hand of the deposited ones. None: nothing to warn about."""
    if not axis_rec or not axis_rec.get("turn") or not axis_rec.get("line_known"):
        return None
    if int(axis_rec["turn"][0]) < 0:
        return mirror_warning(axis_rec, flip_y, movies_read)
    if int(axis_rec["turn"][1]) % 360 == 180:
        return hand_turn_warning(axis_rec)
    return None


def mirror_warning(axis_rec: dict, flipped: bool, movies_read: bool = True) -> str:
    """The set's axis is a mirror of the .mdoc's (psi = -mdoc + c): the tilt images are the mirror image of SerialEM's
    frame, so tomograms made from them are mirrored (the wrong hand). The defocus gradient cannot tell: a mirrored
    image with the mirrored axis is the projection of the mirrored specimen with the same defocus plane. movies_read:
    the job motion-corrected movies (flip_y applies to them); else its tilt images were imported or an earlier
    job's (a CTF-only job), which flip_y here does not change."""
    fix = (f"Run again with flip_y {'no' if flipped else 'yes'}" if movies_read else
           "These tilt images were not made from movies here (imported, or an earlier TomoMotionCtf's), so flip_y "
           "of this job does not change them: motion-correct the movies with the other flip_y")
    return (f"the tilt images are mirrored against the .mdoc's frame (axis {axis_rec.get('turn_text', '')}): "
            "tomograms from them will be MIRRORED (the wrong hand; the defocus gradient cannot detect a mirror). "
            f"{fix}, or check the hand with a chiral template (TomoPick with the template and its mirror) and flip "
            "the final map")


def hand_turn_warning(axis_rec: dict) -> str:
    """The set's axis is the .mdoc's turned by 180 deg (the same line, the other hand), decided by the defocus
    gradient. That hand is right when the tilt images are the camera's own view; tilt images stored mirrored (some
    camera, export or conversion settings) make it the mirror, while the .mdoc's axis then gave the right hand. The
    defocus gradient cannot tell the two apart, a chiral reference can."""
    return (f"the tilt axis is the .mdoc's turned by 180 deg ({axis_rec.get('turn_text', '')}), from the defocus gradient: "
            "the tomograms take the hand the defocus gradient gives. If the tilt images were stored mirrored, that hand "
            "is the mirror and the .mdoc's axis was right: check the hand with a chiral template (TomoPick with the "
            "template and its mirror, or a refinement from a reference and from its mirror)")


def gradient_check(ts_set: TiltSeriesSet) -> dict:
    """Regression of the measured defocus slope perpendicular to the tilt axis on tan(tilt): slope_vs_tan (about +1
    or -1 when the geometry and the defocus agree; its sign follows the hand) and its standard error."""
    t = np.radians(ts_set.tilts["tilt_deg"].astype(np.float64))
    y = ts_set.column("slope_perp").astype(np.float64)
    se = ts_set.column("slope_perp_se").astype(np.float64)
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0) & np.asarray(ts_set.tilts["enabled"], bool)
    if ok.sum() < 4:
        return {}
    x, w = np.tan(t[ok]), 1 / se[ok] ** 2
    k = float((w * x * y[ok]).sum() / (w * x * x).sum())
    r = y[ok] - k * x
    s2 = float((w * r * r).sum() / max(1, ok.sum() - 1))
    se_k = math.sqrt(s2 / (w * x * x).sum())
    # RELION: defocus = central defocus + hand x depth (camera z), so a slope along +tan(tilt) means hand -1
    hand = (-1 if k > 0 else 1) if abs(k) > 3 * se_k else None
    return dict(slope_vs_tan=round(k, 3), slope_vs_tan_se=round(se_k, 3), hand_from_ctf=hand, tilts_used=int(ok.sum()))


def motion_summary(ts_set: TiltSeriesSet, seconds: float, warnings: list) -> dict:
    t = ts_set.tilts
    en = np.asarray(t["enabled"], bool)
    df = 0.5 * (ts_set.column("defocus_u") + ts_set.column("defocus_v"))
    has = en & np.isfinite(df)
    n_series = int((ts_set.column("ctf_from_series", default=0.0)[en] > 0).sum())
    out = dict(tilt_series=len(ts_set), tilts=int(en.sum()),
               defocus_median_a=round(float(np.median(df[has])), 0) if has.any() else None,
               ctf_fit_median_a=(round(float(np.nanmedian(ts_set.column("ctf_fit_res_a")[has])), 2)
                                 if np.isfinite(ts_set.column("ctf_fit_res_a")[has]).any() else None),
               drift_median_a=(round(float(np.nanmedian(ts_set.column("drift_a")[en])), 1)
                               if np.isfinite(ts_set.column("drift_a")[en]).any() else None),
               ctf_from_series=n_series, ctf_failed_tilts=int((ts_set.column("ctf_failed", default=0.0)[en] > 0).sum()),
               seconds=round(seconds, 1),
               warnings=warnings[:20] + ([f"{n_series} tilts fitted only to low resolution far from the series' "
                                          "defocus, or with no defocus measured, were given the series' median "
                                          "defocus"] if n_series else []))
    out.update(gradient_check(ts_set))
    tl = ts_set.column("sample_tilt_deg", default=np.nan)
    if (en & np.isfinite(tl)).any():                 # (sample_tilt on: the sample's tilt per tilt image)
        out["sample_tilt_median_deg"] = round(float(np.median(tl[en & np.isfinite(tl)])), 1)
    th = ts_set.column("thickness_max_a", default=np.nan)
    ok = en & np.isfinite(th)
    if ok.any():                                     # the tightest bound of the series: the sample is at most this thick
        out.update(thickness_max_nm=round(float(np.min(th[ok])) / 10, 1), thickness_max_tilts=int(ok.sum()))
    return out
