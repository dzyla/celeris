# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sharpen job (RELION PostProcess): the half maps of a Refine3D job -> a sharpened map to look at side chains, with
the diagnostics needed to trust it.

    FSC          unmasked, masked, masked with randomised phases beyond the shell where the unmasked FSC drops
                 below 0.8, and the corrected masked FSC (FSC_m - FSC_rand) / (1 - FSC_rand): the resolution
                 (0.143) is read from the corrected curve, so a mask that creates correlation by itself does not
                 count.
    B-factor     Guinier fit, ln(shell amplitude) vs 1/d^2. Empirical (default): masked RMS amplitude, 10 A to measured
                 resolution. relion: unmasked mean amplitude, FSC weighted, 10 A to Nyquist or first zero weight.
                 fit_to_a overrides the upper limit independently of the output low-pass. Negative B sharpens.
                 Detector MTF correction precedes the fit and filtering; its sampling and regularization are recorded.
    filter       map / MTF x exp(-B s^2 / 4) x sqrt(2 FSC / (1 + FSC)) (Rosenthal & Henderson 2003, corrected FSC),
                 low-passed at the resolution with a cosine edge of edge_shells shells.
    outputs      sharpened.mrc (whole box), sharpened_masked.mrc, postprocess.png (FSC curves, Guinier plot,
                 central slices with the mask outline), summary: resolutions (corrected / masked / unmasked, 0.143
                 and 0.5), B-factor and fit quality, mask coverage and warnings (mask too tight, mask cutting
                 density, poor Guinier fit, single-shell FSC dips).
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor
from contextlib import AbstractContextManager
from pathlib import Path
import json
import os
import time
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch

from . import pathmap
from . import gpu
from .clock import since
from .maputil import conditioned, dip_entry, dip_note, kgrid3, mrc_origin, read_mrc, resolution_from_fsc, write_mrc
from .plotstyle import GRAY, STATUS, T, grid_y, image_axes, plt, themed, title, top, warnings_text
from .jobspec import params_of, settings_of
from .project import Job, Project, has_classes, logged


def curved_guinier_note(b_lower: float, b_upper: float, b_auto: float) -> str:
    """The warning of a curved Guinier plot: the B of the two halves of the fit range and what the automatic B does.
    An automatic B outside the two is advised to go between them; one that already lies between them (the usual
    case: the fit over the whole range) cannot be improved that way - no single B fits both halves - so the advice is
    which way a b_factor of one's own trades them, or the locally filtered map."""
    hi_over = b_auto < b_upper              # steeper than the finest shells need: those are over-sharpened
    head = (f"curved Guinier plot: B {b_lower:.0f} Å² over the lower half of the fit range, {b_upper:.0f} Å² over the "
            f"upper half. The automatic B {b_auto:.0f} Å² ")
    if min(b_lower, b_upper) <= b_auto <= max(b_lower, b_upper):
        return (head + f"lies between the two: no single B fits both halves (it sharpens one too much and the other "
                       f"too little). A b_factor nearer {b_upper:.0f} Å² follows the finest resolutions, one nearer "
                       f"{b_lower:.0f} Å² the middle ones; or use the locally filtered map (localres_filtered.mrc)")
    return (head + f"sharpens the {'finest' if hi_over else 'middle'} resolutions too much and the "
                   f"{'middle' if hi_over else 'finest'} too little: sharpen again with b_factor between the two, "
                   f"or use the locally filtered map (localres_filtered.mrc)")


@dataclass
class SharpenSettings:
    VERSION: ClassVar[int] = 4      # 4: mask "auto" takes the refinement's own mask when it wrote one ("halves" = the
                                    # old "auto"); 3: explicit fit limit; 2: empty mask no longer means the refinement's
    b_factor: float = 0.0           # applied B-factor (A^2, negative sharpens); zero estimates it when auto_b is true
    auto_b: bool = True            # estimate B when b_factor is zero; false permits an explicit manual B of zero
    fit_from_a: float = 10.0        # Guinier fit from this resolution to the map's resolution
    fit_to_a: float = 0.0           # upper fit resolution; 0: measured FSC resolution (empirical) or Nyquist (relion)
    fit_method: str = "empirical"   # empirical: masked RMS amplitude; relion: unmasked mean amplitude, FSC weighted
    resolution_a: float = 0.0       # low-pass (A); 0: the corrected masked FSC at 0.143
    mask: str = "auto"              # "auto": the mask file of the job holding the half maps (a refinement's mask.mrc /
                                    # classNN_mask.mrc = the mask its resolution is reported in and its own sharpening
                                    # uses, so a Sharpen job gives the same B; an imported map's mask), else made from
                                    # the half maps (a warning for a job that should have one or whose mask is on
                                    # another grid - a helical refinement then refuses; a note for an import). Before version 4 "auto" made its own mask: beta-gal
                                    # tutorial Refine3D B -53.5 in the job, -52.4 in a Sharpen job, all from the mask
                                    # (CB1 0.3, T20S 2.2 A^2). "halves": always made from the half maps
                                    # (masks.auto_mask); "refine": the input job's mask (an error without one); else a
                                    # MaskCreate job (number) or a mask .mrc (path, absolute or relative to the project)
    edge_shells: int = 2            # cosine edge of the low-pass (Fourier shells)
    fsc_weight: bool = True         # weight each shell by sqrt(2 FSC / (1 + FSC)) (Rosenthal & Henderson 2003)
    mtf: str = ""                   # detector MTF (RELION .star: rlnResolutionInversePixel, rlnMtfValue; RELION ships
                                    # them in relion/data/, e.g. mtf_k2_300kV.star): the map is divided by it before the
                                    # B-factor fit and sharpening. Empty: no correction (the B-factor then also has to
                                    # make up for the detector, which over-weights the middle resolutions). "auto": the
                                    # detector from the movies' frame size, RELION's curve from a RELION install on this
                                    # machine, none if there is none (mtf.py: RELION's curves are GPL, not bundled);
                                    # "ideal": an ideal counting detector's pixel MTF (an upper bound)
    mtf_apix: float = 0.0           # pixel size (A) the MTF refers to: the detector's (counting) pixel, before any
                                    # binning; 0: the half maps' pixel size ("auto" / "ideal": the movies' physical pixel)
    fit_weighted: bool = False      # also weight the empirical masked-RMS fit by FSC; fit_method relion already weights
                                    # unmasked mean amplitudes when fsc_weight is true
    cls: int = 0                    # a HeteroRefine / Class3D / ModeMaps job: the class (1-based) to sharpen
    local_res: bool = True          # local resolution (localres.py): localres.mrc + localres_filtered.mrc + figure
    local_window_a: float = 0.0     # its window (0: ~7x the resolution)
    local_memory_mb: float = 512.0  # local-resolution working-memory budget, also limited by available device memory
    local: str = "off"              # local sharpening (localsharpen.py), written as sharpened_local.mrc beside the global
                                    # map: "model_free" brings each region's amplitude falloff to a generic atomic
                                    # profile, "model" to the falloff of the model's map (local_model), both cut at the
                                    # region's local resolution; "off": none
    local_model: str = ""           # local "model": the atomic model in the half maps' frame - a job holding one (number:
                                    # a fit or refinement of a model) or a .pdb / .cif file. The map then leans towards the
                                    # model, so it cannot validate it
    anisotropic: bool = False       # EXPERIMENTAL: the filter cone by cone from the directional FSC instead of one
                                    # global curve. Neutral to worse against the truth (NMSE 0.0110 -> 0.0119 at B -100)
    pocs: bool = False              # EXPERIMENTAL: fill a missing cone of the half maps by POCS (mask support,
                                    # positivity, symmetry). The halves share those constraints, so their FSC is not a
                                    # validated resolution: on a synthetic 30 deg cone it read 7.7 A instead of 10.7 A
                                    # while the map against the truth got worse (FSC 0.5 10.48 -> 10.66 A). Refuses when
                                    # the directional FSC shows no single missing cone
    pocs_iters: int = 50            # ... POCS iterations
    pocs_cone_angle: float = 35.0   # ... the cone's half-angle (deg) about the axis found from the directional FSC;
                                    # 0: estimated from it too (90 % of its worse cones)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        if from_version < 2 and not params.get("mask"):   # version 1 used the refinement's mask by default
            params = dict(params, mask="refine")
        if from_version < 3 and params.get("resolution_a") and "fit_to_a" not in params:
            params = dict(params, fit_to_a=params["resolution_a"])
        if from_version < 4 and params.get("mask", None) in ("auto", ""):    # its "auto" made the mask from the halves
            params = dict(params, mask="halves")
        return params

    @classmethod
    def migrate_job(cls, job, params: dict, from_version: int) -> dict:
        """migrate, and an old "auto" on a helical refinement's half maps keeps meaning its own mask: today's "auto"
        (its mask file; none: made from the half maps, with a warning - as it was then, not an error)."""
        old = params.get("mask")
        params = cls.migrate(params, from_version)
        if from_version < 4 and old in ("auto", "") and params.get("mask") == "halves" and _source_helical(job, params):
            params = dict(params, mask="auto")
        return params


def _rise_set(params: dict) -> bool:
    """Whether a refinement's settings hold a helical rise: one value, or one per class (HeteroRefine's helical classes)."""
    v = (params or {}).get("helical_rise_a")
    vals = v if isinstance(v, (list, tuple)) else [v]
    return any(float(x or 0) > 0 for x in vals)


def _source_helical(job, params: dict) -> bool:
    """Whether the job a Sharpen job's half maps came from (params refine) is a helical refinement, read from its
    job.json (no catalog: settings_of has only the job record)."""
    import glob
    try:
        rid = int(params.get("refine"))
        for d in glob.glob(os.path.join(glob.escape(job.root), "jobs", f"{rid:03d}_*", "job.json")):
            with open(d, encoding="utf-8") as f:
                rec = json.load(f)
            if int(rec.get("id", -1)) == rid:
                return _rise_set(rec.get("params") or {})
    except (TypeError, ValueError, OSError, AttributeError):
        pass
    return False


def _num(v, k: int = 2) -> str:
    """A number for a log line, "not measured" for None."""
    return "not measured" if v is None else f"{v:.{k}f}"


def check_sharpen(s: SharpenSettings) -> None:
    """The settings-only checks the run makes after the masks (postprocess): refused at make (sharpen_job) and on a
    change of a queued job's settings (scheduler._settings_checks), not when the job runs."""
    from .jobspec import refuse
    if s.fit_from_a <= 0 or (s.fit_to_a > 0 and s.fit_to_a > s.fit_from_a):
        refuse(f"fit_to_a {s.fit_to_a:g} A / fit_from_a {s.fit_from_a:g} A: the Guinier fit runs from "
               "fit_from_a to the finer fit_to_a (0: the map's resolution)")
    if min(s.resolution_a, s.fit_to_a, s.mtf_apix) < 0:
        refuse("resolution_a, fit_to_a and mtf_apix cannot be negative")
    if s.fit_method not in ("empirical", "relion") or s.edge_shells < 1:
        refuse(f"fit_method {s.fit_method!r} / edge_shells {s.edge_shells}: fit_method is empirical or relion, "
               "edge_shells at least 1")
    from .localsharpen import MODES
    if s.local not in MODES:
        refuse(f"local {s.local!r}: one of {', '.join(MODES)}")
    if s.local == "model" and not str(s.local_model).strip():
        refuse("local model: give the atomic model (local_model: a job number or a .pdb / .cif file)")


def sharpen_job(project: Project, refine, s: SharpenSettings, label: str = "") -> Job:
    """Sharpen the half maps of any job that holds two (a refinement, class s.cls of a HeteroRefine / Class3D job, an
    ImportMap with half maps, ...)."""
    check_sharpen(s)
    from .jobinputs import need
    r = need(project, refine, ("map", "halves"), who="Sharpen")
    if r.type in ("Sharpen", "DensityModify"):
        raise ValueError(f"{r.name}: sharpen the half maps it came from (a DensityModify job's modified halves are not "
                         f"independent)")
    from .jobinputs_core import modified_halves_refusal
    why = modified_halves_refusal(project, r)       # (the same halves handed on by a VolumeTools job)
    if why:
        raise ValueError(f"Sharpen: {why}")
    if has_classes(r) and not s.cls:
        raise ValueError(f"{r.name}: choose the class to sharpen (cls)")
    from .jobs import mask_jobs
    parents = [r] + mask_jobs(project, s.mask)
    if s.local == "model" and str(s.local_model).strip().isdigit():   # the model's job: a parent, run first
        mj = project.job(int(str(s.local_model).strip()))
        from .modelval import model_file
        if mj.status == "finished" and not model_file(mj):
            raise ValueError(f"local_model {mj.name}: it holds no atomic model")
        parents.append(mj)
    return project.new_job("Sharpen", dict(params_of(s), refine=r.id), parents,
                           label or (f"on{r.id:03d}" + (f"c{s.cls}" if s.cls else "")))


def _dips(c: np.ndarray, box_a: float, upto: int) -> list[float]:
    """Resolutions (A) of single shells whose FSC is far below both neighbours (an artifact, not signal)."""
    out = []
    for i in range(2, min(upto, len(c) - 1)):
        if min(c[i - 1], c[i + 1]) - c[i] > 0.15:
            out.append(round(box_a / i, 2))
    return out


CONTENT_FALL = 0.03    # content_end: a fall of the shell power to this share within 4 shells ends the content


def content_end(h: torch.Tensor, kk: torch.Tensor) -> int:
    """Last Fourier shell with content: a band-limited reconstruction (refine_particles' halves before their last
    reconstruction went to b / 2 - 1, a Wiener-regularised or helical one) is (near) zero after its limit - a fall of
    the power to CONTENT_FALL within 4 shells, which no real half map shows (signal with B 100 A^2 falls 1.4-fold over 4
    shells at 3.5 A, box 288 at 1.32 A; past the resolution the noise, which does not fall, dominates). It was 1 %:
    a Refine3D of our D2 set, empty past 3.5 A like its LocalRefine, fell 81-fold (its band edge piles up power in
    the last inserted shell) and read as content to Nyquist.
    The fall must also hold: every later shell stays below CONTENT_FALL of the power before it (an empty band stays
    empty, its leakage only decays). Noise that dips and comes back is data: halves reconstructed to b / 2 - 1 from images
    of nearly one defocus (a tomography set) are noisiest at the CTF zeros, and past the first zero their noise fell
    33-fold within 4 shells and rose 10-fold 4 shells later (TomoRefine3D, box 162 at 2.97 A: content read as ending at
    22.9 A, shell 21, while the corrected FSC crossed 0.143 at shell 53)."""
    n = h.shape[0]
    nsh = n // 2 + 1
    # the corners past Nyquist are no shell (a reconstruction to b / 2 - 1 leaves them empty: lumped into the last
    # shell they made it read as a fall there)
    sh = torch.round(kk).long().clamp(max=nsh).reshape(-1)
    pw = torch.zeros(nsh + 1, device=h.device).index_add_(0, sh, (torch.fft.rfftn(h).abs() ** 2).reshape(-1).float())
    p = (pw / torch.bincount(sh, minlength=nsh + 1).float().clamp_min(1))[:nsh].cpu().numpy()
    for i in range(8, nsh - 4):
        lim = CONTENT_FALL * p[i]
        if p[i + 4] < lim and p[i + 4:].max() < lim:   # fallen, and never back up: the last shell above it before
            return i + max(j for j in range(4) if p[i + j] >= lim)
    return nsh - 1


def halves_content_end(h1: torch.Tensor, h2: torch.Tensor, kk: torch.Tensor) -> int:
    """Last shell two half maps hold data in: content_end of their difference, the noise. A measured shell always has
    noise in it, an empty one (band-limited reconstruction) none; the halves' own power also falls at a sharp signal edge
    over flat noise (synthetic halves with signal to 8 A: 30-fold), which is data, and their noise does not fall there."""
    return content_end(h1 - h2, kk)


def read_mtf(path: str) -> tuple[np.ndarray, np.ndarray]:
    """A RELION MTF .star: (frequency in 1 / detector pixel, 0 .. 0.5; MTF value)."""
    from .star import read_star
    for table in read_star(path).values():
        if {"rlnResolutionInversePixel", "rlnMtfValue"}.issubset(table.columns):
            f, v = (table[k].to_numpy(dtype=float) for k in ("rlnResolutionInversePixel", "rlnMtfValue"))
            if len(f) < 2 or not np.isfinite(f).all() or not np.isfinite(v).all() or np.any(f < 0) \
                    or np.any(np.diff(f) <= 0) or np.any(v <= 0):
                raise ValueError(f"{path}: MTF frequencies must be finite, nonnegative and strictly increasing; values finite and positive")
            return f, v
    raise ValueError(f"{path}: not a RELION MTF file (rlnResolutionInversePixel, rlnMtfValue)")


def relion_fit_fsc(fsc: np.ndarray) -> np.ndarray:
    """The FSC (per shell, clipped to [0, 1]) that weighs the amplitudes of the "relion" Guinier fit.

    NaN reads as 0 and values are clipped to [0, 1]; the first shell after the origin shell whose value is below 1e-4
    ends the curve: it and every shell after it weigh 0, also where the FSC rises again later."""
    w = np.clip(np.nan_to_num(np.asarray(fsc, dtype=np.float64), nan=0.0), 0.0, 1.0)
    low = np.flatnonzero(w[1:] < 1e-4)
    if low.size:
        w[1 + low[0]:] = 0.0
    return w


def mtf_curve(path: str, mtf_apix: float, s_inv_a: np.ndarray) -> np.ndarray:
    """The MTF at spatial frequencies s (1/A) for a detector pixel of mtf_apix (A); beyond the file's last frequency its
    last value; clamped at 0.05 (dividing by less amplifies noise only). path "ideal": an ideal counting detector's
    pixel MTF (mtf.ideal_counting)."""
    if not np.isfinite(mtf_apix) or mtf_apix <= 0:
        raise ValueError("MTF pixel size must be positive and finite")
    if path == "ideal":
        from .mtf import ideal_counting
        return np.clip(ideal_counting(np.minimum(np.asarray(s_inv_a) * mtf_apix, 0.5)), 0.05, None)
    f, v = read_mtf(path)
    return np.clip(np.interp(np.asarray(s_inv_a) * mtf_apix, f, v), 0.05, None)


def anisotropic_filter(dfsc: dict, box: int, apix: float, b_factor: float = 0.0, edge_shells: int = 2,
                       dev=None, resolution_a: float = 0.0, fsc_weight: bool = True) -> torch.Tensor:
    """Construct the 3D reciprocal filter volume H(k) on rfftn grid from 3DFSC and directional resolutions."""
    dev = dev or gpu.default()
    u = dfsc["directions"]
    curves = dfsc.get("fsc_used", dfsc["fsc"])      # (the curves the per-cone resolutions were read from: noisy shells
    #                                                 bridged by their measured neighbours - directional_numbers)
    nsh = dfsc["shells"]
    # resolution per cone at 0.143 threshold
    res_per_cone = dfsc["res_a"][0.143] if 0.143 in dfsc["res_a"] else dfsc["res_a"][min(dfsc["res_a"])]
    box_a = box * apix

    n = box
    kz = torch.fft.fftfreq(n, device=dev) * n
    ky = torch.fft.fftfreq(n, device=dev) * n
    kx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)

    kr = torch.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2)
    unit_k = torch.stack([kx[None, None, :].expand(n, n, -1),
                          ky[None, :, None].expand(n, -1, n // 2 + 1),
                          kz[:, None, None].expand(-1, n, n // 2 + 1)], -1) / torch.clamp_min(kr[..., None], 1e-9)

    flat_v = unit_k.reshape(-1, 3)
    u_t = torch.as_tensor(u, device=dev, dtype=torch.float32)

    near = torch.empty(len(flat_v), dtype=torch.long, device=dev)
    for i in range(0, len(flat_v), 65536):
        near[i:i + 65536] = torch.argmax(torch.abs(flat_v[i:i + 65536] @ u_t.T), dim=1)
    near = near.reshape(n, n, n // 2 + 1)

    res_cone_t = torch.as_tensor(res_per_cone, device=dev, dtype=torch.float32)
    res_vox = res_cone_t[near]
    k_cutoff = box_a / torch.clamp_min(res_vox, 1e-3)
    if resolution_a:
        k_cutoff = k_cutoff.clamp_max(box_a / resolution_a)

    curves_t = torch.as_tensor(curves, device=dev, dtype=torch.float32)
    s_idx = kr.clamp(0, nsh - 1)
    i0 = s_idx.floor().long()
    i1 = (i0 + 1).clamp(max=nsh - 1)
    f = s_idx - i0
    fsc_3d = (1 - f) * curves_t[near, i0] + f * curves_t[near, i1]
    fsc_3d = torch.clamp(fsc_3d, 0.0, 1.0)

    s2v = (kr / box_a) ** 2
    fsc_w = torch.sqrt(2 * fsc_3d / (1.0 + fsc_3d)) if fsc_weight else torch.ones_like(fsc_3d)

    w = max(1, edge_shells)
    edge = torch.clamp((kr - k_cutoff) / w + 0.5, 0.0, 1.0)
    lp = 0.5 * (1.0 + torch.cos(np.pi * edge))
    from .mapfilter import sharpening_gain
    return sharpening_gain(s2v, b_factor, fsc_w * lp)


def _fsc_policy() -> tuple:
    from . import abinitio as ab
    from .maputil import bridge_rule, fsc_leakage_version
    return bridge_rule(), fsc_leakage_version(), ab.fsc_weight_mode(), ab.FILL_DIPS


@dataclass(frozen=True)
class RefinementFSC:
    """A single non-helical report's inputs and curves, for immediate sharpening."""
    maps: tuple
    parts: tuple
    versions: tuple
    policy: tuple

    @classmethod
    def measure(cls, h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor) -> RefinementFSC:
        from .abinitio import corrected_masked_fsc
        maps = h1, h2, mask
        versions = tuple(None if x.is_inference() else x._version for x in maps)
        return cls(maps, corrected_masked_fsc(*maps, parts=True), versions, _fsc_policy())

    def for_sharpening(self, h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor) -> tuple | None:
        # A header mismatch in _written_map can switch individual inputs
        # back to files. The mask is also clamped before sharpening.
        if self.policy != _fsc_policy() or None in self.versions:
            return None
        for src, version, current in zip(self.maps, self.versions, (h1, h2, mask)):
            if (src._version != version or src.dtype != torch.float32 or not torch.is_tensor(current)
                    or src.device != current.device or not torch.equal(src, current)):
                return None
        return self.parts


def postprocess(h1: np.ndarray | torch.Tensor, h2: np.ndarray | torch.Tensor, mask: np.ndarray | torch.Tensor,
                apix: float, s: SharpenSettings, dev=None, mtf_path: str = "", *, statistics_only: bool = False,
                helical: bool = False, _report: RefinementFSC | None = None) -> dict:
    """The sharpening of two half maps (n^3, same box) with a soft mask; returns maps, curves and numbers. mtf_path:
    the detector MTF file (resolved s.mtf), the map divided by it before the fit and the sharpening.
    statistics_only: return input FSC, resolution, amplitudes and the B-factor fit without generating filtered maps
    or output-map diagnostics. Large MPS maps run on the CPU to bound the work in a Metal command buffer.
    helical: the mask is a helical FSC mask (z = the helical axis) - the density outside it is counted against its
    cross-section (its maximum over z), since its taper beyond the central z_percentage is by design.
    The returned mask may share storage with a host input and should be treated as read-only.
    This is the shared input analysis used by density modification, including its refinement-reference hook."""
    from .abinitio import corrected_masked_fsc
    from .mapfilter import finite_map, sharpening_gain
    dev = dev or gpu.default()
    if h1.ndim == 3 and gpu.large_mps_volume(dev, h1.shape[0]):
        dev = "cpu"
    t1, t2, m = (finite_map(torch.as_tensor(x, device=dev, dtype=torch.float32)) for x in (h1, h2, mask))
    if t1.ndim != 3 or len(set(t1.shape)) != 1 or t1.shape != t2.shape or t1.shape != m.shape or t1.shape[0] < 8:
        raise ValueError("half maps and mask must have the same cubic shape (at least 8 voxels per side)")
    vals = (apix, s.b_factor, s.resolution_a, s.fit_from_a, s.fit_to_a, s.mtf_apix, s.edge_shells)
    if not np.isfinite(vals).all() or apix <= 0 or s.fit_from_a <= 0 or s.edge_shells < 1 \
            or min(s.resolution_a, s.fit_to_a, s.mtf_apix) < 0:
        raise ValueError("invalid sharpening pixel size, B-factor, fit range, cutoff or edge width")
    if any(0 < v < 2 * apix * (1 - 1e-6) for v in (s.resolution_a, s.fit_to_a)):
        raise ValueError("low-pass and fit resolutions cannot be finer than Nyquist")
    if s.fit_to_a > s.fit_from_a or s.fit_method not in ("empirical", "relion"):
        raise ValueError("fit_to_a must be <= fit_from_a; fit_method must be empirical or relion")
    if bool(((m < 0) | (m > 1)).any()) or not bool((m > 0).any()):
        raise ValueError("mask must be nonempty and in [0, 1]")
    n = t1.shape[0]
    box_a = n * apix
    kk = kgrid3(n, dev)
    nsh = n // 2 + 1
    k_end = halves_content_end(t1, t2, kk)   # a band-limited reconstruction holds nothing past its band: no FSC there
    parts = _report.for_sharpening(t1, t2, m) if _report is not None and not helical else None
    f_c, f_m, f_r, f_un, k_r = parts if parts is not None else corrected_masked_fsc(t1, t2, m, parts=True)
    from .abinitio import fsc_info_of
    dip_info = fsc_info_of(f_c)                 # its bridge decision (maputil.bridge_dip): flagged / bridged dip
    f_un, f_m, f_r, f_c = (x[:nsh].cpu().numpy().copy() for x in (f_un, f_m, f_r, f_c))
    for c in (f_un, f_m, f_r, f_c):     # shells the half maps hold nothing in: no FSC (mask leakage only)
        c[k_end + 1:] = np.nan
    res = resolution_from_fsc(f_c, box_a, 0.143)
    fsc_out = dict(unmasked=f_un, masked=f_m, randomised=f_r, corrected=f_c)
    if (dip_info or {}).get("computed_curve"):  # rule 2 used the unmasked FSC: the masked corrected curve beside it
        cm_ = np.array([np.nan if x is None else x for x in dip_info["computed_curve"]], float)[:nsh]
        cm_[k_end + 1:] = np.nan
        fsc_out["corrected_masked"] = cm_
    # for the FSC 0.5 and the weights: no shells the mask correction cannot measure - unless the curve is already the
    # unmasked fallback (FSC bridge rule 2): its shells are measured, the failed mask's FSC_random says nothing of them
    f_cw = f_c.copy() if (dip_info or {}).get("source") == "unmasked" else conditioned(f_c, f_r, k_r)
    content_a = box_a / max(k_end, 1)
    applied = max(s.resolution_a or res, content_a)
    k_res = box_a / applied

    full = (t1 + t2).mul_(0.5)
    del t1, t2
    s_sh = np.arange(nsh) / box_a                                     # 1/A per shell
    mtf_sh = mtf_curve(mtf_path, s.mtf_apix or apix, s_sh) if mtf_path else np.ones(nsh)
    relion_fit = s.fit_method == "relion"
    Ffull = torch.fft.rfftn(full) if relion_fit or not statistics_only else None
    F = Ffull if relion_fit else torch.fft.rfftn(full * m)
    shape = full.shape
    del full
    # The shell grid is only needed after phase randomisation. Reuse
    # the same valid offsets for both Guinier curves.
    sh = torch.round(kk).long()
    valid = torch.nonzero(sh.reshape(-1) < nsh).flatten()
    shc = sh.reshape(-1)[valid]
    cnt = torch.bincount(shc, minlength=nsh).float()

    def amplitude(ft):
        a = ft.abs().reshape(-1)[valid]
        sums = torch.zeros(nsh, device=dev).index_add_(0, shc, a if relion_fit else a.square())
        avg = sums / cnt.clamp_min(1)
        return (avg if relion_fit else avg.sqrt()).cpu().numpy()

    amp = amplitude(F)
    del F
    amp_fit = amp / mtf_sh                                            # MTF-corrected
    if s.fit_weighted or (relion_fit and s.fsc_weight):
        fc_ = np.clip(np.nan_to_num(f_c, nan=0.0), 0, 1)
        if relion_fit:
            fc_ = relion_fit_fsc(fc_)
        amp_fit = amp_fit * np.sqrt(2 * fc_ / (1 + fc_))
    s2 = s_sh ** 2
    fit_to = max(s.fit_to_a or (2 * apix if relion_fit else res), content_a)
    sel = (s_sh >= 1 / s.fit_from_a) & (s_sh <= 1 / fit_to + 1e-12) & (amp_fit > 0) & np.isfinite(amp_fit)
    fit = dict(from_a=s.fit_from_a, to_a=float(fit_to), shells=int(sel.sum()), r2=float("nan"),
               mtf=bool(mtf_path), weighted=bool(s.fit_weighted or (relion_fit and s.fsc_weight)),
               method=s.fit_method, amplitude="mean" if relion_fit else "rms", masked=not relion_fit,
               mtf_floor=0.05 if mtf_path else None, mtf_extrapolation="constant" if mtf_path else None)
    if fit["shells"] >= 3:
        x, y = s2[sel], np.log(amp_fit[sel])
        slope, icpt = np.polyfit(x, y, 1)
        pred = slope * x + icpt
        fit.update(r2=float(1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)), slope=float(slope),
                   intercept=float(icpt))
        b_auto = 4 * slope                                            # ln A = c - B s^2 / 4: applied B = -B = 4 slope
        half = len(x) // 2                                            # the two halves of the range: a curved plot
        if half >= 3 and len(x) - half >= 3:                          # (membrane proteins, flexible parts) has two B
            fit.update(b_lower=float(4 * np.polyfit(x[:half], y[:half], 1)[0]),
                       b_upper=float(4 * np.polyfit(x[half:], y[half:], 1)[0]))
    else:
        b_auto = 0.0
    automatic = s.auto_b and not s.b_factor
    b = b_auto if automatic else s.b_factor
    if statistics_only:
        return dict(apix=apix, box_a=box_a, resolution_a=float(res), fsc_resolution_a=float(res),
                    fsc=fsc_out,
                    randomised_from_a=box_a / max(k_r, 1),
                    fsc_dip=dip_entry(dip_info, box_a, resolution_from_fsc(f_un, box_a, 0.143)),
                    amp=amp, amp_fit=amp_fit, mtf=mtf_sh, s2=s2, fit=fit, fit_to_a=float(fit_to),
                    b_factor=float(b), b_auto=float(b_auto), b_factor_mode="auto" if automatic else "manual",
                    content_to_a=round(content_a, 2))
    # Combine shell-only factors before expanding to the Fourier grid.
    inv_mtf = torch.as_tensor(1.0 / mtf_sh, device=dev, dtype=torch.float32)
    sh.clamp_(max=nsh - 1)
    dfsc = None
    aniso = bool(getattr(s, "anisotropic", False))
    if aniso:
        from .diagnostics import directional_fsc_3d
        dfsc = directional_fsc_3d(h1, h2, apix, mask=mask, n_cones=300, device=dev)
        from .diagnostics import anisotropy_candidate, isotropic_null
        if anisotropy_candidate(dfsc):
            dfsc["noise_null"] = isotropic_null(dfsc, mask, device=dev)
        # too few cones measured: no per-direction resolution to filter by - the isotropic filter instead (warned)
        aniso = dfsc.get("status") != "not measured"
    if aniso:
        filt = anisotropic_filter(dfsc, n, apix, b_factor=b, edge_shells=s.edge_shells, dev=dev,
                                  resolution_a=applied if s.resolution_a else content_a, fsc_weight=s.fsc_weight) * inv_mtf[sh]
    else:
        weight = inv_mtf
        if s.fsc_weight:
            fw = np.clip(np.nan_to_num(f_cw, nan=0.0), 0, 1)
            z = np.nonzero(f_cw[k_r:] <= 0)[0]              # past the first zero of the FSC it is noise around 0: its
            if len(z):                                      # positive values weight nothing (only matters for a low-pass
                fw[k_r + z[0]:] = 0                         # resolution_a finer than the FSC's; the default cuts there)
            fc = torch.as_tensor(fw, device=dev, dtype=torch.float32)
            weight = weight * torch.sqrt(2 * fc / (1 + fc))
        w = max(1, s.edge_shells)
        edge = torch.clamp((kk - k_res) / w + 0.5, 0, 1)
        weight = (weight * 0.5)[sh] * (1 + torch.cos(np.pi * edge))
        del edge
        filt = sharpening_gain((kk / box_a) ** 2, b, weight)
        del weight
    del sh
    sharp = finite_map(torch.fft.irfftn(Ffull * filt, s=shape))
    del filt
    amp_s = amplitude(torch.fft.rfftn(sharp if relion_fit else sharp * m))
    valid = shc = None

    # mask checks: the share of the (15 A low-passed) map's density outside the mask, and the mask's own correlation
    lp = torch.fft.irfftn(Ffull * (kk / box_a < 1 / 15.0), s=shape)
    dens = lp > 0.15 * lp.max()
    m_out = m.amax(dim=0, keepdim=True).expand_as(m) if helical else m      # (masking.density_outside's along_z)
    outside = float(torch.count_nonzero(dens & (m_out < 0.05)) / torch.count_nonzero(dens).clamp_min(1))     # beyond the soft edge
    i_res = min(int(round(box_a / res)), nsh - 1)
    fsc_dip = dip_entry(dip_info, box_a, resolution_from_fsc(f_un, box_a, 0.143))
    warnings = [dip_note(fsc_dip)] if fsc_dip else []
    if s.resolution_a and applied > s.resolution_a + 1e-6:
        warnings.append(f"requested low-pass {s.resolution_a:g} Å limited to the half maps' content at {content_a:.2f} Å")
    if f_r[i_res] > 0.2 and not fsc_dip:
        warnings.append(f"the mask alone correlates the randomised half maps (FSC {f_r[i_res]:.2f} at {res:.2f} Å): "
                        f"its edge is too tight or too sharp. The correction subtracts it, reliably only where that "
                        f"FSC is below 0.66; a softer mask is safer")
    if outside > 0.02:
        warnings.append(f"{outside * 100:.1f} % of the low-passed density lies outside the mask: it cuts the particle. "
                        f"Make the mask larger (MaskCreate: extend, a lower threshold)")
    if "b_lower" in fit and automatic and abs(fit["b_upper"] - fit["b_lower"]) > max(50.0, 0.3 * abs(b_auto)):
        warnings.append(curved_guinier_note(fit["b_lower"], fit["b_upper"], b_auto))
    if automatic and (fit["shells"] < 5 or not fit["r2"] > 0.8):
        warnings.append(f"Guinier fit on {fit['shells']} shells, r² {fit['r2']:.2f}: the B-factor is uncertain; "
                        f"set b_factor yourself")
    dips = _dips(f_un, box_a, i_res)
    if dips:
        warnings.append(f"single-shell drops of the unmasked FSC at {dips} A: a reconstruction artifact, not signal")
    if getattr(s, "anisotropic", False) and not aniso:
        warnings.append(f"anisotropic: the directional FSC is not measured ({dfsc.get('measured_share', 0) * 100:.0f} % "
                        f"of its cones measurable), so the isotropic filter was applied")
    # As on CPU, reuse a supplied float32 host mask. The job passes its
    # own clipped array, and no stage changes mask values after validation.
    mask_out = mask if isinstance(mask, np.ndarray) and mask.dtype == np.float32 else gpu.host_volume(m).numpy()
    return dict(sharp=gpu.host_volume(sharp).numpy(), mask=mask_out, apix=apix, box_a=box_a,
                fsc_resolution_a=float(res),
                applied_lowpass_a=float(applied) if not aniso or s.resolution_a else None,
                filter_mode="directional" if aniso else "isotropic", fit_to_a=float(fit_to),
                b_factor_mode="auto" if automatic else "manual",
                directional=dfsc,
                fsc=fsc_out, randomised_from_a=box_a / max(k_r, 1),
                amp=amp, amp_fit=amp_fit, mtf=mtf_sh, amp_sharp=amp_s, s2=s2, fit=fit, b_factor=float(b), b_auto=float(b_auto), resolution_a=float(res),
                resolution_masked_a=resolution_from_fsc(f_m, box_a, 0.143), resolution_unmasked_a=resolution_from_fsc(f_un, box_a, 0.143),
                resolution_05_a=resolution_from_fsc(f_cw, box_a, 0.5), mask_fraction=float(m.mean()), density_outside_mask=outside,
                fsc_dips_a=dips, warnings=warnings, content_to_a=round(box_a / max(k_end, 1), 2), fsc_dip=fsc_dip)


@logged
def run_sharpen(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, SharpenSettings)
    rj = project.job(job.params["refine"])
    summ = sharpen_maps(project, rj, s, job, log=log)
    from .sample import volume_note                    # a hint: the mask against the sample's expected volume
    if summ.get("mask_fraction") and summ.get("box") and summ.get("apix"):
        sv = volume_note(project, summ["mask_fraction"] * (summ["box"] * summ["apix"]) ** 3)
        if sv:
            summ["sample_volume"] = sv
            log(f"[sharpen] {sv['note']}")
    from .validation import SHARPEN_STEP, inherited, not_assessed
    if summ.get("pocs"):            # its FSC is of the POCS-filled halves, which share constraints: no validated number
        from .rebalance import POCS_WARNING
        not_assessed(summ, POCS_WARNING, source=rj, project=project)
    else:                           # the record of the refinement whose half maps these are (if any)
        inherited(summ, project, rj, SHARPEN_STEP, cls=s.cls, job=job, log=log,
                  why=f"Sharpening does not assess half-set independence: its FSC is that of {rj.name}'s half maps, "
                      f"whose own record (if any) is on that job's page.")
    project.set_status(job, "finished", summ)
    return summ


class _InJob:
    """Where a refinement job's own sharpening writes: its folders, with names that do not clash with its refinement
    outputs (mask.mrc, fsc.json) and a class prefix for several maps."""

    RENAME = {"mask.mrc": "sharpen_mask.mrc", "fsc.json": "sharpen_fsc.json"}

    def __init__(self, job: Job, prefix: str = ""):
        self.job, self.prefix, self.root, self.name = job, prefix, job.root, job.name

    def out(self, name: str) -> str:
        return self.job.out(self.prefix + self.RENAME.get(name, name))


from .localres import NYQUIST_BOUND as LOCALRES_NYQUIST   # a map within this x its Nyquist: local values near
# Nyquist are bounds. Skipping local resolution for such maps would leave the best refinements of
# a binned box (Refine3D at 3.56 A, Nyquist 3.46 A) without one; only a map whose FSC never falls below 0.143 is
# skipped (localres_measurable)


def localres_measurable(fsc_corrected, thr: float = 0.143) -> bool:
    """Whether local resolution can say anything about a map: its corrected FSC falls below thr at some shell before
    Nyquist (or before the half maps' content ends: NaN shells). A curve that never does - a map at Nyquist, e.g. a
    Class3D of binned particles - would read Nyquist in every voxel."""
    c = np.asarray(fsc_corrected, dtype=np.float64)
    for i in range(1, len(c)):
        if np.isnan(c[i]):
            return False
        if c[i] < thr:
            return True
    return False


def sharpen_in_job(project: Project, job: Job, cls: int = 0, mtf: str = "", mtf_apix: float = 0.0,
                   local_res: bool = True, anisotropic: bool = False, log=print, *, live_maps=None) -> dict:
    """Sharpening and local resolution of a refinement job's own half maps with its own (solvent) mask, written into
    the job (sharpened.mrc, postprocess.png, localres.mrc, ...; a class of a HeteroRefine / Class3D job with its
    classNN_ prefix): what a Sharpen job would give with mask="refine", without a separate job. Returns the summary
    (resolution, B-factor, local resolution)."""
    s = SharpenSettings(mask="refine", cls=cls, mtf=mtf, mtf_apix=mtf_apix, local_res=local_res, anisotropic=anisotropic)
    from .maputil import bridge_rule_scope, job_bridge_rule, job_fsc_leakage, job_fsc_relion
    # the job's own FSC bridge rule and leakage correction (also on a refresh, outside its run)
    with bridge_rule_scope(job_bridge_rule(job.params), leak=job_fsc_leakage(job.params),
                           relion=job_fsc_relion(job.params)):
        return sharpen_maps(project, job, s, _InJob(job, f"class{cls:02d}_" if cls else ""), log=log,
                            live_maps=live_maps)


def _keep_copy(src: str, dst: str) -> str:
    """dst as a hard link to src (a copy where links fail: another file system; and of a symlink's target - a linked
    ImportMap: a hard link would be one to the symlink itself, relative paths broken), replacing what was there;
    returns dst. Safe as a link: map files are written atomically (a new file replaces the old), never in place."""
    import shutil
    tmp = f"{dst}.tmp{os.getpid()}"
    try:
        try:
            if os.path.islink(src):
                raise OSError("a symlink: copy its target")
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        pathmap.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dst


def resolved_mask(rj: Job, mask: str, refine_mask) -> str:
    """The mask setting in effect: "refine" (the mask file of the job holding the half maps), "halves" (made from the
    half maps) or the mask given. "auto" (or "") means refine_mask - rj's mask.mrc / classNN_mask.mrc: a refinement's
    is the mask its resolution is reported in and the one its own sharpening (sharpen_in_job) uses, so a Sharpen job of
    it gives the same B; an ImportMap's is the mask imported with the half maps - else "halves"."""
    if mask in ("auto", ""):
        return "refine" if refine_mask else "halves"
    return mask


_ALIGNMENT_MASK_NOTE = ("{job}'s mask.mrc is its last iteration's (alignment) mask, not the mask of its headline "
                        "resolution (fsc_mask.mrc, made from the whole map): this resolution is that mask's")


def _alignment_mask(rj: Job, mask_path) -> bool:
    """True when rj's mask.mrc is a TomoRefine3D's last iteration's mask and its headline is in fsc_mask.mrc
    (tomo_refine.write_outputs with mask auto): a sharpening in mask.mrc then reads the iteration mask's resolution."""
    return bool(mask_path) and os.path.basename(str(mask_path)).endswith("mask.mrc") and \
        not os.path.basename(str(mask_path)).endswith("fsc_mask.mrc") and rj.find("fsc_mask.mrc") is not None


def _is_helical(rj: Job) -> bool:
    return _rise_set(rj.params or {})


def _rule_keys(f_c, box_a: float) -> dict:
    """Summary keys naming the reported FSC rule (maputil.FSC_RULE) and the interpolated crossing of the corrected FSC."""
    from .maputil import resolution_info
    try:
        k = resolution_info(f_c, box_a)
        k.pop("resolution_shell_a", None)      # = resolution_a (unless the job was given its resolution)
        return k
    except Exception:                          # noqa: BLE001 - a summary extra, never a failure
        return {}


def _display_limits(vol: np.ndarray) -> np.ndarray:
    """Exact linear percentiles with bounded workspace for large maps.

    A sample only suggests cutoffs. Count both full tails before using
    them. If either rank is missing, ties fill the buffer or the data
    contain nonfinite values, leave the calculation to NumPy.
    """
    pct = [1., 99.9]
    if vol.dtype != np.float32 or not vol.flags.c_contiguous or vol.size < 1 << 20:
        return np.percentile(vol, pct)
    x = vol.reshape(-1)
    sample = x[::max(1, x.size // 200000)]
    lo, hi = np.percentile(sample, [1.5, 99.7]).astype(x.dtype)
    # Low values grow from the left, high values from the right.
    tails = np.empty(x.size // 32, x.dtype)
    left, right = 0, len(tails)
    for start in range(0, x.size, 1 << 20):
        a = x[start:start + (1 << 20)]
        if not np.isfinite(a).all():
            break
        low, high = a[a <= lo], a[a >= hi]
        if left + low.size > right - high.size:
            break
        tails[left:left + low.size] = low
        tails[right - high.size:right] = high
        left += low.size
        right -= high.size
    else:
        ranks = (x.size - 1) * (np.asarray(pct) / 100.)
        i, j = ranks.astype(np.int64)
        j -= x.size - tails.size
        if i + 1 < left and j >= right:
            tails[:left].partition([i, i + 1])
            tails[right:].partition([j - right, j + 1 - right])
            return np.array([np.quantile(tails[k:k + 2], r - int(r))
                             for k, r in zip((i, j), ranks)])
    return np.percentile(vol, pct)


def _written_map(path: str | Path, tensor: np.ndarray | torch.Tensor | None) -> tuple[np.ndarray | torch.Tensor, float]:
    """Use freshly written FP32 voxels, retaining the pixel size rounded by the MRC header."""
    if torch.is_tensor(tensor):
        import mrcfile
        with mrcfile.open(path, permissive=True, header_only=True) as f:
            h = f.header
            if int(h.mode) == 2 and tuple(tensor.shape) == (int(h.nz), int(h.ny), int(h.nx)):
                return tensor.detach().float().contiguous(), float(f.voxel_size.x)
    return read_mrc(path)


def _plot_pool(half: torch.Tensor | np.ndarray) -> AbstractContextManager:
    """Overlap host plotting with writes and local resolution on large CUDA maps."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    if torch.is_tensor(half) and gpu.uses_cuda(half.device) and half.numel() >= 128 ** 3:
        return ThreadPoolExecutor(1, thread_name_prefix="sharpen-plot")
    return nullcontext()


def _masked_volume(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Parallel first touch and SIMD multiplication for large host maps."""
    if (volume.nbytes >= 64 << 20 and volume.dtype == mask.dtype == np.float32
            and volume.shape == mask.shape and torch.get_num_threads() > 1
            and all(a.flags.c_contiguous and a.flags.writeable for a in (volume, mask))):
        return torch.mul(torch.from_numpy(volume), torch.from_numpy(mask)).numpy()
    return volume * mask


def sharpen_maps(project: Project, rj: Job, s: SharpenSettings, out, log=print, *, live_maps=None) -> dict:
    """The sharpening of rj's half maps (class s.cls of a class job) with s; files through out.out(name) (a Sharpen
    job, or _InJob for the refinement job itself). Returns the summary."""
    from .jobinputs import map_paths
    t0 = time.perf_counter()
    pre = f"class{s.cls:02d}_" if has_classes(rj) else ""
    mp = map_paths(rj, s.cls, project)               # (any job with half maps; a class's classNN_ files)
    if not (mp["half1"] and mp["half2"]):
        raise ValueError(f"{rj.name} has no half maps" + (f" for class {s.cls}" if pre else ""))
    # Only the immediate single-map refinement owns these three tensors.
    # Standalone jobs, refreshes and alternate mask paths read files as usual.
    if not (live_maps is not None and isinstance(out, _InJob) and not s.cls and s.mask == "refine"
            and s.local == "off" and not s.pocs and not s.anisotropic):
        live_maps = None
    report = live_maps if isinstance(live_maps, RefinementFSC) else None
    if report is not None:
        live_maps = report.maps
    first, second, solvent = live_maps if live_maps is not None else (None, None, None)
    h1, apix = _written_map(mp["half1"], first)
    h2, a2 = _written_map(mp["half2"], second)
    # every map written here is on the half maps' grid: their origin kept (an imported map's frame, which its model
    # is in; 0 for our own refinements)
    org = mrc_origin(mp["half1"], apix)
    if h2.shape != h1.shape or abs(a2 - apix) > 1e-4 * apix:
        raise ValueError(f"{rj.name}: the half maps differ in box or pixel size ({h1.shape} at {apix:.4f}, "
                         f"{h2.shape} at {a2:.4f} A/px)")
    mask_info, mask_warn, mask_note = {}, None, None
    mask_arg = resolved_mask(rj, s.mask, mp["mask"])
    if s.mask in ("auto", "") and mask_arg == "refine":
        mask, mapix = read_mrc(mp["mask"])
        if mask.shape != h1.shape or abs(mapix - apix) > 1e-3 * apix:      # (not on the half maps' grid)
            why = (f"{rj.name}'s mask ({os.path.basename(mp['mask'])}) is {mask.shape[0]} px at {mapix:.4f} A/px, "
                   f"the half maps {h1.shape[0]} px at {apix:.4f} A/px")
            if _is_helical(rj):
                # A mask made from the half maps spans the whole box length, where the screw copies' interpolation
                # errors correlate between the halves and read as signal (MAVS, EMPIAR-10031: 2.1 A at Nyquist in an
                # automatic mask, 3.25 A in the refinement's own).
                raise ValueError(f"{why}. A helical refinement is sharpened in its own FSC mask: give a mask on the "
                                 f"half maps' grid that does not span the whole box length along the helical axis "
                                 f"(MaskCreate within \"cylinder x y r z0 z1\" over the central part). A mask over "
                                 f"the whole length, such as one made from the half maps (mask halves), can count "
                                 f"the helical copies' interpolation errors as signal and overstate the resolution.")
            mask_warn = (f"mask auto: {why}, so the mask was made from the half maps instead - the resolution and "
                         f"B-factor can differ from {rj.name}'s own")
            mask_arg = "halves"
        elif _is_helical(rj):         # (why not an automatic mask: the ValueError above)
            log("[sharpen] Helical refinement: the FSC is computed in the refinement's own mask.")
        elif not _alignment_mask(rj, mp["mask"]):      # (an alignment mask: noted below)
            log(f"[sharpen] {rj.name}'s own mask ({os.path.basename(mp['mask'])}: the one its resolution is "
                f"reported in)")
    elif s.mask in ("auto", ""):
        from .jobinputs import MASK_WRITERS
        why = (f"mask auto: {rj.name} has no mask file of its own, so the mask was made from its half maps"
               + ("; for a helical refinement a mask over the whole box length along the helical axis can count "
                  "the helical copies' interpolation errors as signal and overstate the resolution - give a mask "
                  "over the central part only (MaskCreate within \"cylinder x y r z0 z1\")"
                  if _is_helical(rj) else ""))
        if rj.type in MASK_WRITERS:              # a job that should have written the mask it reported in: a warning
            mask_warn = why
        else:                                    # an import / VolumeTools map without a mask: the usual case, a note
            mask_note = why
            log(f"[sharpen] {why}")
    if mask_arg == "halves":
        from .masks import auto_mask
        mask, mask_info = auto_mask(h1, h2, apix)
        mpath = out.out("mask.mrc")
        write_mrc(mpath, mask, apix, origin_a=org)
        mapix = apix
        log(f"[sharpen] automatic mask: threshold {mask_info['threshold_sigma']} sd of the noise "
            f"({mask_info['threshold_frac_max']:.3f} of the maximum), {mask_info['pieces_kept']} of "
            f"{mask_info['pieces']} pieces kept, +{mask_info['dilate_a']} A, soft edge {mask_info['soft_a']} A, "
            f"{mask_info['volume_fraction'] * 100:.1f}% of the box")
    else:
        if mask_arg == "refine":
            mpath = mp["mask"]
            if mpath is None:
                raise ValueError(f"{rj.name} has no mask.mrc: use mask halves (made from the half maps), a "
                                 f"MaskCreate job or an .mrc")
            mask, mapix = _written_map(mpath, solvent)
            if _alignment_mask(rj, mpath):
                mask_note = _ALIGNMENT_MASK_NOTE.format(job=rj.name)
                log(f"[sharpen] {mask_note}")
            if not isinstance(out, _InJob) and mask.shape == h1.shape and abs(mapix - apix) <= 1e-3 * apix:
                mpath = _keep_copy(mpath, out.out("mask.mrc"))   # a Sharpen job keeps the mask it used (its viewer's
                # shell, its mask for later jobs, its summary's path after the input job is gone)
        else:                                        # a MaskCreate job or an .mrc path, resampled to the half maps
            from .jobs import load_mask
            from .frames import frame_of        # (half maps in a region's frame: the mask moved into it)
            mask, mapix = load_mask(project, s.mask, h1.shape[0], apix, frame=frame_of(project, rj),
                                    like=mp["half1"]), apix
            if not isinstance(out, _InJob):     # a Sharpen job keeps the mask it used, as above (its summary's path:
                mpath = out.out("mask.mrc")     # s.mask itself may be a job number, not a path)
                write_mrc(mpath, mask, apix, origin_a=org)
            elif str(s.mask).endswith(".mrc"):
                mpath = project.abs(s.mask)
            else:
                mj_ = project.job(s.mask)
                mpath = mj_.find("mask.mrc") or mj_.find("sharpen_mask.mrc")
    if mask.shape != h1.shape or abs(mapix - apix) > 1e-3 * apix:
        raise ValueError(f"mask {mpath}: {mask.shape} at {mapix:.4f} A/px, half maps {h1.shape} at {apix:.4f} A/px")
    mtf_path, mtf_note, mtf_warn = "", "", None
    if s.mtf in ("auto", "ideal"):                   # mtf.py: the detector from the movies, RELION's curve if installed
        from .mtf import auto_mtf
        mtf_path, det_apix, mtf_note = auto_mtf(project, rj)
        if s.mtf == "ideal":
            mtf_path = "ideal" if det_apix or s.mtf_apix else ""
            mtf_note = "ideal counting detector (pixel aperture)" if mtf_path else mtf_note
            if not mtf_path:            # (the map's binned pixel would over-correct: none applied, said so)
                mtf_warn = (f"mtf ideal: no MTF correction applied - the detector's pixel size is not known "
                            f"({mtf_note}); give mtf_apix (the movies' physical pixel size)")
        if mtf_path and not s.mtf_apix:
            from dataclasses import replace
            s = replace(s, mtf_apix=det_apix)
        log(f"[sharpen] MTF {s.mtf}: {mtf_note}")
    elif s.mtf:
        mtf_path = project.abs(s.mtf)
        if not os.path.exists(mtf_path):
            raise ValueError(f"MTF file {s.mtf} not found (RELION ships them in relion/data/, e.g. mtf_k2_300kV.star)")
        mtf_note = f"{os.path.basename(mtf_path)} at {s.mtf_apix or apix:.3f} A/px"
        log(f"[sharpen] detector MTF {mtf_note}")
    pocs_info = None
    if getattr(s, "pocs", False):
        from .rebalance import pocs_inpaint_halves
        from .symalign import applied_sym
        sym = applied_sym(project, rj)
        h1, h2, pocs_info = pocs_inpaint_halves(h1, h2, np.clip(mask, 0, 1), apix, sym=sym,
                                                iters=getattr(s, "pocs_iters", 50),
                                                cone_angle_deg=getattr(s, "pocs_cone_angle", 35.0))
        write_mrc(out.out("half1_pocs.mrc"), h1, apix, origin_a=org)
        write_mrc(out.out("half2_pocs.mrc"), h2, apix, origin_a=org)
        log(f"[sharpen] POCS missing-cone restoration ({pocs_info['iters']} iters, sym {sym}): worst resolution "
            f"{pocs_info['before']['max_res_a']:.2f} -> {pocs_info['after']['max_res_a']:.2f} A, sphericity "
            f"{_num(pocs_info['before']['sphericity']['0.143'], 3)} -> {_num(pocs_info['after']['sphericity']['0.143'], 3)}, "
            f"cFAR {_num(pocs_info['before']['cfar'])} -> {_num(pocs_info['after']['cfar'])}")
    mask = mask.clamp(0, 1) if torch.is_tensor(mask) else np.clip(mask, 0, 1)
    if not all(torch.is_tensor(x) for x in (h1, h2, mask)):
        report = None
    dev = gpu.default()
    if gpu.large_mps_volume(dev, h1.shape[0]):
        dev = "cpu"

    def process(d: torch.device | str) -> dict:
        return postprocess(h1, h2, mask, apix, s, dev=d, mtf_path=mtf_path, _report=report,
                           helical=_is_helical(rj) and mask_arg == "refine")
    try:
        r = process(dev)
    except RuntimeError as e:
        if not gpu.is_mps_watchdog(e, dev):
            raise
        r = None
    if r is None:
        log("[sharpen] macOS stopped the GPU, retrying sharpening on the CPU")
        dev = "cpu"
        r = process(dev)
    src_name = rj.name + (f" class {s.cls}" if pre else "")
    tag = src_name if out.name == rj.name else f"{out.name} (from {src_name})"
    # The same worker computes contrast and draws both figures in order.
    # Only the plotting code reads display_limits. The main thread can
    # write the maps and measure resolution while contrast is computed.
    def draw_postprocess(path: str | Path) -> None:
        r["display_limits"] = _display_limits(r["sharp"])
        figure(path, r, tag)

    with _plot_pool(h1) as pool:
        if pool:
            plot = pool.submit(draw_postprocess, out.out("postprocess.png"))
        write_mrc(out.out("sharpened.mrc"), r["sharp"], apix, origin_a=org)
        write_mrc(out.out("sharpened_masked.mrc"), _masked_volume(r["sharp"], r["mask"]), apix, origin_a=org)
        if not pool:
            draw_postprocess(out.out("postprocess.png"))
        dfsc_summ, lres = _sharpen_diagnostics(out, h1, h2, mask, r, apix, s, tag, src_name, org, pocs_info, log, pool)
        if pool:
            plot.result()
    if lres is not None:
        r["warnings"] += lres.pop("warnings", [])
    local_info = None
    if s.local == "off" and not isinstance(out, _InJob):   # (a rerun without it: no earlier run's files left)
        from .localsharpen import remove_outputs
        remove_outputs(out)
    if s.local != "off":
        from .localsharpen import sharpen_in_job
        local_info = sharpen_in_job(project, s, out, h1, h2, r, apix, lres, mp["half1"], log=log)
        r["warnings"] += local_info.pop("warnings", [])
    from .rebalance import EXPERIMENTAL_WARNINGS, POCS_WARNING
    if mask_warn:
        r["warnings"].insert(0, mask_warn)
    if mtf_warn:
        r["warnings"].insert(0, mtf_warn)
    if getattr(s, "anisotropic", False):
        r["warnings"].insert(0, EXPERIMENTAL_WARNINGS["anisotropic"])
    if pocs_info:
        r["warnings"].insert(0, POCS_WARNING)
    for w in r["warnings"]:
        log(f"[sharpen] warning: {w}")
    summ = dict(resolution_a=round(r["resolution_a"], 2), resolution_masked_uncorrected_a=round(r["resolution_masked_a"], 2),
                summary_version=2, fsc_resolution_a=round(r["fsc_resolution_a"], 3),
                applied_lowpass_a=round(r["applied_lowpass_a"], 3) if r["applied_lowpass_a"] is not None else None,
                filter_mode=r["filter_mode"], fit_to_a=round(r["fit_to_a"], 3),
                b_factor_mode=r["b_factor_mode"],
                resolution_unmasked_a=round(r["resolution_unmasked_a"], 2), resolution_fsc05_a=round(r["resolution_05_a"], 2),
                b_factor=round(r["b_factor"], 1), b_factor_auto=round(r["b_auto"], 1),
                **_rule_keys(r["fsc"]["corrected"], r["box_a"]),
                guinier_fit=dict(from_a=r["fit"]["from_a"], to_a=r["fit"]["to_a"], shells=r["fit"]["shells"],
                                 mtf=r["fit"]["mtf"], **{k: r["fit"][k] for k in
                                     ("method", "masked", "amplitude", "weighted", "mtf_floor", "mtf_extrapolation")},
                                 **{k: round(r["fit"][k], 1) for k in ("b_lower", "b_upper")
                                                         if k in r["fit"]},
                                 r2=round(r["fit"]["r2"], 3) if r["fit"]["r2"] == r["fit"]["r2"] else None),
                mtf=mtf_note or None,
                randomised_phases_from_a=round(r["randomised_from_a"], 2), mask=project.rel(mpath), mask_auto=mask_info or None,
                mask_source="halves" if mask_arg == "halves" else "input" if mask_arg == "refine" else "given",
                **({"mask_note": mask_note} if mask_note else {}), content_to_a=r["content_to_a"],
                mask_fraction=round(r["mask_fraction"], 4), density_outside_mask=round(r["density_outside_mask"], 4),
                fsc_dips_a=r["fsc_dips_a"], warnings=r["warnings"], apix=round(apix, 4), box=int(h1.shape[0]),
                **({"fsc_dip": r["fsc_dip"]} if r.get("fsc_dip") else {}),
                fsc_corrected=[round(float(x), 4) for x in r["fsc"]["corrected"]], map=project.rel(out.out("sharpened.mrc")),
                **({"directional_fsc": dfsc_summ} if dfsc_summ else {}),
                **({"pocs": {k: v for k, v in pocs_info.items() if k != "dfsc"}} if pocs_info else {}),
                **({"local_resolution": lres} if lres else {}),
                **({"local_sharpen": local_info} if local_info else {}), seconds=round(time.perf_counter() - t0, 1))
    log(f"[sharpen] {src_name}: {summ['resolution_a']} A (corrected masked FSC 0.143), B {summ['b_factor']} A^2")
    return summ


def _sharpen_diagnostics(
    out: Job | _InJob, h1: torch.Tensor | np.ndarray, h2: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray, r: Any, apix: float, s: SharpenSettings, tag: str, src_name: str, org: tuple,
    pocs_info: dict | None, log: Callable, pool: Executor | None = None,
) -> tuple:
    """Save the curves and measure local resolution without changing the postprocess plot inputs."""
    dfsc_summ = None
    if pocs_info:
        from .diagnostics import write_directional
        dfsc_summ = write_directional(out.out, pocs_info["dfsc"], title_=tag, log=log)
    elif getattr(s, "anisotropic", False):
        from .diagnostics import write_directional
        dfsc_summ = write_directional(out.out, r["directional"], title_=tag, log=log)
    from .diagnostics import write_fsc
    write_fsc(out.out("fsc.json")[:-5], r["fsc"], r["box_a"], resolution_a=round(r["resolution_a"], 3),
              main="corrected", title=tag)
    with open(out.out("guinier.json"), "w", encoding="utf-8") as f:
        json.dump(dict(s2_inv_a2=r["s2"].round(6).tolist(), ln_amplitude=np.log(np.maximum(r["amp"], 1e-30)).round(4).tolist(),
                       ln_amplitude_sharpened=np.log(np.maximum(r["amp_sharp"], 1e-30)).round(4).tolist(),
                       **(dict(ln_amplitude_fit=np.log(np.maximum(r["amp_fit"], 1e-30)).round(4).tolist())
                          if (r["fit"].get("mtf") or r["fit"].get("weighted")) and r.get("amp_fit") is not None else {}),
                       resolution_a=round(float(r["resolution_a"]), 3),
                       fit={k: v for k, v in r["fit"].items()}, b_factor=r["b_factor"], b_auto=r["b_auto"]), f)
    lres = None
    nyq = 2.0 * apix
    if s.local_res and not localres_measurable(r["fsc"]["corrected"]):   # it would read Nyquist everywhere
        log(f"[sharpen] {src_name}: the corrected FSC stays above 0.143 up to Nyquist ({nyq:.2f} A): local resolution "
            f"skipped, every voxel would read Nyquist (re-extract at a finer pixel to measure it)")
    elif s.local_res:
        # Keep the host copy for plotting and use the already clipped
        # device mask for the window measurements.
        lres = local_resolution(out, h1, h2, r, apix, s, tag, log, origin_a=org, plot_pool=pool,
                                device_mask=mask if torch.is_tensor(mask) and gpu.uses_cuda(mask.device) else None)
    return dfsc_summ, lres


def local_resolution(job, h1, h2, r: dict, apix: float, s, title_: str, log=print, threshold: float = 0.143,
                     stride_px: int = 0, filtered: bool = True, tag: str = "sharpen", dev=None, origin_a=None,
                     *, device_mask=None, plot_pool=None) -> dict:
    """Local resolution of the half maps inside the mask (localres.py): localres.mrc (A per voxel), localres_filtered.mrc
    (the B-sharpened map low-passed at every voxel to its local resolution; filtered=False: not made), localres.png,
    localres.json. r: postprocess's result (mask, resolution, corrected FSC, B-factor, MTF); s: anything with
    local_window_a / local_memory_mb (SharpenSettings, the LocalResolution job's settings); threshold, stride_px:
    localres.localres's thr / stride. A map within LOCALRES_NYQUIST x its Nyquist is measured too: the values near
    Nyquist are bounds (stats at_bound), said in a warning. origin_a: the half maps' origin (x, y, z A), kept in the
    maps written."""
    from . import plots3d
    from .localres import localres
    dev = dev or gpu.default()
    t0 = time.time()
    m = r["mask"]
    window = int(round(s.local_window_a / apix)) if s.local_window_a else 0
    out = localres(h1, h2, m if device_mask is None else device_mask, apix, r["resolution_a"],
                   window_px=window, stride=int(stride_px or 0), thr=threshold, filtered=False,
                   dev=dev, memory_mb=s.local_memory_mb)
    if not out["stats"]["assessed"]:
        with open(job.out("localres.json"), "w", encoding="utf-8") as f:
            json.dump(out["stats"], f)
        for name in ("localres.mrc", "localres_filtered.mrc", "localres.png", "localres.light.png", "localres.plot.json"):
            path = job.out(name)
            if os.path.isfile(path):
                os.remove(path)      # do not leave a previous run's estimates visible on an unassessed rerun
        return dict(assessed=False, method="not assessed", **{k: out["stats"][k] for k in
                    ("window_a", "warnings")}, seconds=round(time.time() - t0, 1))
    lr = out["map"]
    # each voxel: low-passed to its local resolution, sharpened by the B-factor and weighted by the FSC curve moved to
    # that resolution - the B-factor alone lifted the noise inside every voxel's limit into fragments
    # never finer than the global resolution: the local estimates finer than it (INX-6 core 3.0 A vs 3.65 A) are noisy, and
    # sharpening to them made the core fragmented too; the map gets less detail where the region is worse, not more
    lr_np = gpu.host_volume(lr).numpy()
    st = out["stats"]
    path = job.out("localres.png")

    def draw_local() -> None:
        plots3d.localres_figure(path, r["sharp"], lr_np, m, r["resolution_a"], st, title_, r.get("display_limits"))

    # The figure uses the measured resolutions, independent of filtering.
    # Join before publishing the summary so renderer errors reach the job.
    drawing = plot_pool.submit(draw_local) if plot_pool is not None else None
    write_mrc(job.out("localres.mrc"), lr_np, apix, origin_a=origin_a)
    if filtered:
        full = 0.5 * (torch.as_tensor(h1, device=dev) + torch.as_tensor(h2, device=dev))
        if r.get("mtf") is not None and np.any(r["mtf"] != 1):          # the same MTF correction as the sharpened map
            kk = kgrid3(full.shape[0], dev)
            inv = torch.as_tensor(1.0 / r["mtf"], device=dev, dtype=torch.float32)
            full = torch.fft.irfftn(torch.fft.rfftn(full) * inv[torch.round(kk).long().clamp(max=len(inv) - 1)], s=full.shape)
        from .localres import local_filter
        filt = local_filter(full, lr, apix, b_factor=r["b_factor"], fsc=r["fsc"]["corrected"],
                            res_global=r["resolution_a"], smooth_a=r["resolution_a"], floor_a=r["resolution_a"])
        write_mrc(job.out("localres_filtered.mrc"), gpu.host_volume(filt).numpy(), apix, origin_a=origin_a)
        del filt
    elif os.path.isfile(job.out("localres_filtered.mrc")):
        os.remove(job.out("localres_filtered.mrc"))      # not a previous run's filtered map beside this run's estimates
    with open(job.out("localres.json"), "w", encoding="utf-8") as f:
        json.dump(st, f)
    if drawing is None:
        draw_local()
    else:
        drawing.result()
    warnings = list(st.get("warnings", []))
    nyq = 2 * apix
    if r["resolution_a"] <= LOCALRES_NYQUIST * nyq:
        warnings.append(f"the map ({r['resolution_a']:.2f} Å) is within {LOCALRES_NYQUIST:g} × its Nyquist "
                        f"({nyq:.2f} Å): local values finer than {LOCALRES_NYQUIST * nyq:.2f} Å "
                        f"({st['at_bound'] * 100:.0f}% of the mask) are bounds - those voxels are at or near Nyquist, "
                        f"not measured. Re-extract at a smaller pixel size to measure them")
    elif st["at_nyquist"] > 0.05:
        if r["resolution_a"] > 1.3 * nyq:
            warnings.append(f"local resolution reaches Nyquist ({nyq:.2f} A) in {st['at_nyquist'] * 100:.0f}% of the mask "
                            f"although the map is at {r['resolution_a']:.2f} A: the half maps may share noise "
                            "(duplicate particles, or halves that are not independent)")
        else:
            warnings.append(f"the map ({r['resolution_a']:.2f} A) is close to Nyquist ({nyq:.2f} A): in "
                            f"{st['at_nyquist'] * 100:.0f}% of the mask the local resolution is only known to be "
                            f"<= {nyq:.2f} A (refine at a smaller pixel size to measure it)")
    log(f"[{tag}] local resolution: median {st['median_a']} A (5-95%: {st['p05_a']}-{st['p95_a']} A), window "
        f"{st['window_a']} A, FSC {threshold:g}, {st['at_bound'] * 100:.1f}% of the mask within "
        f"{LOCALRES_NYQUIST:g} x Nyquist ({st['nyquist_bound_a']} A), {since(t0):.1f}s")
    keep = {k: st[k] for k in ("median_a", "p05_a", "p25_a", "p75_a", "p95_a", "window_a", "at_nyquist", "at_bound",
                               "nyquist_a", "nyquist_bound_a", "threshold", "stride_px", "points")}
    keep.update(assessed=st["assessed"], method=st["method"], phase_corrected=st["phase_corrected"],
                filtering_method="conservative shifted-global-FSC approximation", batch_size=st["batch_size"],
                median_shell_bracket_a=st["median_shell_bracket_a"])
    keep.update(map=pathmap.rel(job.out("localres.mrc"), job.root),
                filtered=pathmap.rel(job.out("localres_filtered.mrc"), job.root) if filtered else None,
                seconds=round(time.time() - t0, 1), warnings=warnings)
    return keep


def guinier_labels(fit: dict) -> dict:
    """The curve names of web/charts.json's Guinier plot with what this fit used (the live card says the same)."""
    from .plotstyle import chart
    lab = {c["key"]: c["label"] for c in chart("guinier")["curves"]}
    lab["ln_amplitude"] += " (masked)" if fit.get("masked", True) else " (unmasked)"
    used = [x for x, on in (("MTF-corrected", fit.get("mtf")), ("FSC-weighted", fit.get("weighted"))) if on]
    if used:
        lab["ln_amplitude_fit"] = " + ".join(used) + " (fitted)"
    return lab


def guinier_axes(ax, s2, ln: dict, fit: dict, resolution_a: float, b_auto: float):
    """ln |F| against 1/d² as web/charts.json describes it (the page's live card draws the same): each curve relative to
    its first shell, up to x_to_resolution x the resolution, the fitted range shaded, the fit line; ticks in Å."""
    from .plotstyle import DASHES, chart, chart_colour
    spec, lab = chart("guinier"), guinier_labels(fit)
    s2 = np.asarray(s2, float)
    # up to x_to_resolution x the resolution, and at least to the fit's end (a fit past the resolution is not cut off)
    end = max((spec["x_to_resolution"] / resolution_a) ** 2, 1 / fit["to_a"] ** 2 if fit.get("to_a") else 0)
    sel = (s2 > 0) & (s2 <= end * 1.0001)
    # the fit line sits on the curve it was fitted to: the MTF-corrected / FSC-weighted one when the fit used it
    ref_key = "ln_amplitude_fit" if fit.get("mtf") or fit.get("weighted") else "ln_amplitude"
    ref0 = None
    for c in spec["curves"]:
        if c["key"] not in ln:
            continue
        y = np.asarray(ln[c["key"]], float)[sel]
        if c["key"] == ref_key:
            ref0 = y[0]
        ax.plot(s2[sel], y - y[0], color=chart_colour(c["colour"]), lw=c["width"], ls=DASHES[c["dash"]], label=lab[c["key"]])
    if "slope" in fit and ref0 is not None:
        x = np.array([1 / fit["from_a"] ** 2, 1 / fit["to_a"] ** 2])
        g = spec["range"]
        ax.axvspan(*x, color=chart_colour(g["colour"]), alpha=g["opacity"], lw=0, zorder=0)
        ft = spec["fit"]
        ax.plot(x, fit["slope"] * x + fit["intercept"] - ref0, ls=DASHES[ft["dash"]], color=chart_colour(ft["colour"]),
                lw=ft["width"], label=f"{ft['label']} {fit['from_a']:.0f}-{fit['to_a']:.1f} Å: B {b_auto:.0f} Å², r² {fit['r2']:.2f}")
    xmax = max(s2[sel].max() if sel.any() else 1.0, 1 / fit["to_a"] ** 2 if "slope" in fit and fit.get("to_a") else 0)
    t = [v for v in spec["xticks_a"] if 1 / v ** 2 <= xmax * 1.001]
    ax.set_xticks([1 / v ** 2 for v in t], [f"{v:g}" for v in t])
    ax.set_xlim(0, xmax)
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(spec["ylabel"])
    ax.legend(loc="lower left")
    grid_y(ax)


@themed
def figure(path: str, r: dict, title_: str):
    """FSC curves (corrected, masked, unmasked, phase-randomised), Guinier plot with the fit, central slices of the
    sharpened map with the mask outline."""
    from .plots3d import _fsc_axes
    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], left=0.06, right=0.98, top=top(fig, 0.8),
                          bottom=0.04 + 0.025 * len(r["warnings"]), hspace=0.32, wspace=0.28)
    ax = fig.add_subplot(gs[0, :2])
    curves = [("corrected masked", r["fsc"]["corrected"]), ("masked, uncorrected", r["fsc"]["masked"]),
              ("unmasked", r["fsc"]["unmasked"]),
              (f"phases randomised beyond {r['randomised_from_a']:.1f} Å", r["fsc"]["randomised"])]
    styles = [(T.series[0], "-"), (T.series[1], "-"), (T.series[2], "-"), (T.ink3, ":")]
    _fsc_axes(ax, curves, r["box_a"], (len(r["fsc"]["corrected"]) - 1) / r["box_a"], styles)
    for d in r["fsc_dips_a"]:
        ax.axvline(1 / d, color=STATUS["warning"], lw=0.8)
    ax.set_title("Fourier shell correlation")
    ax = fig.add_subplot(gs[0, 2])
    guinier_axes(ax, r["s2"], dict(ln_amplitude=np.log(np.maximum(r["amp"], 1e-30)),
                                   ln_amplitude_sharpened=np.log(np.maximum(r["amp_sharp"], 1e-30)),
                                   **(dict(ln_amplitude_fit=np.log(np.maximum(r["amp_fit"], 1e-30)))
                                      if r["fit"].get("mtf") or r["fit"].get("weighted") else {})),
                 r["fit"], r["resolution_a"], r["b_auto"])
    ax.set_title(f"Guinier plot · applied B {r['b_factor']:.0f} Å²")
    v, m = r["sharp"], r["mask"]
    c = v.shape[0] // 2
    lo_, hi = r["display_limits"] if "display_limits" in r else np.percentile(v, [1, 99.9])
    for i, (sl, ms, name) in enumerate([(v[c], m[c], "z"), (v[:, c], m[:, c], "y"), (v[:, :, c], m[:, :, c], "x")]):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(sl, cmap=GRAY, vmin=lo_, vmax=hi, origin="lower")
        ax.contour(ms, levels=[0.5], colors=T.series[2], linewidths=0.8)
        ax.set_title(f"sharpened · central {name} section · mask outline", fontsize=9, fontweight="normal")
        image_axes(ax)
    cutoff_label = (f"low-pass {r['applied_lowpass_a']:.2f} Å" if r["applied_lowpass_a"] is not None
                    else "directional cutoff")
    title(fig, f"Sharpened map · FSC {r['resolution_a']:.2f} Å · {cutoff_label} · B {r['b_factor']:.0f} Å²",
          f"{title_} · corrected masked FSC 0.143 {r['resolution_a']:.2f} Å · masked {r['resolution_masked_a']:.2f} Å · "
          f"unmasked {r['resolution_unmasked_a']:.2f} Å · FSC 0.5 {r['resolution_05_a']:.2f} Å · mask "
          f"{r['mask_fraction'] * 100:.1f}% of the box")
    warnings_text(fig, r["warnings"])
    fig.savefig(path)
    plt.close(fig)
