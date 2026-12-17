# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The half-map FSC curves every 3D refinement reports (corrected, tight, loose, spherical, unmasked) and its directional FSC (3DFSC, cFAR).

Every curve is the FSC of the two unfiltered half maps, both multiplied by one mask:

    unmasked    no mask (solvent noise included: the most pessimistic). A helical map (helical=True) runs through the
                box's z faces, and the box is not periodic along z: the DFT sees a step there, the same in both halves,
                at all kz (EMPIAR-10031 MAVS: 5-shell mean 0.74 at Nyquist). Its "unmasked" curve tapers the two z
                faces over FACE_TAPER_A (0.06 there; nothing else masked).
    spherical   a soft sphere about the box centre: 1 to 1.2 x the particle radius (abinitio.FSC_SPHERE_SCALE x
                diameter_a / 2), a cosine edge to that / 0.85 (cryoSPARC's soft sphere has its inner radius at 85 % of
                the outer one; its outer radius is half the box, ours follows the particle), the outer radius at most
                half the box; corrected by phase randomisation (as `corrected`). In older jobs it was 1 to the particle
                radius and uncorrected: an edge there crosses the density of a particle that fills its stated size
                and correlated the halves by itself (8 A data read 5.65 A).
    loose       the tight mask's half-height region (mask > 0.5) grown: 1 within LOOSE_EXTEND_A, then a cosine edge
                to 0 over LOOSE_SOFT_A (`loose_mask`). cryoSPARC's loose mask (its forum, A. Punjani 2017: the map
                thresholded at 50 % of its maximum; 1 within 25 A of that region, a cosine fall-off to 0 at 40 A) and
                its tight mask (6 A / 12 A) are both grown from the same thresholded region. Ours is grown from the
                tight mask the job used, whose half-height surface lies ~6 A out of its threshold surface
                (masking.auto_mask: 3 A of ones, a 6 A cosine edge), so 19 A + 15 A from there is cryoSPARC's 25 A /
                40 A from the threshold surface. For a MaskCreate mask (any extend / edge) the loose mask is the same
                19 A / 15 A shell around that mask's half-height surface.
    tight       the job's solvent mask (dynamic auto mask, static, or the user's).
    corrected   tight, corrected for the correlation the mask makes by itself (phase randomisation,
                abinitio.corrected_masked_fsc, RELION / cryoSPARC's "corrected"): the job's resolution.
    randomised  the phase-randomised tight-mask FSC behind that correction (a helper curve, RELION's label).

Expected order of the 0.143 resolutions: corrected ~ tight (tight clearly finer than corrected: the mask is too
sharp), then loose, spherical and unmasked coarser (more solvent noise in the mask).

One more curve beside the set, a secondary number that is never the job's resolution:

    regularised the two half maps each locally regularised from its own statistics (`regularised_halves`:
                localreg.local_regularise, the Refine3D / Reconstruct `local_reg` regulariser at its defaults), then
                the corrected FSC in the tight mask (the headline's mask and correction). Summary keys
                resolution_regularised_a / resolution_regularised_interp_a / resolution_regularised_note, curve
                "regularised" in fsc.json, fsc_set["regularised"] = {seconds, device}. Why: programs that report the
                FSC of adaptively regularised half maps (cryoSPARC non-uniform refinement: "Using AWF", local cross
                validation per half) report this kind of number, and a raw FSC is not comparable with it. The other
                half enters a half's regularisation only through one global per-shell curve (the raw corrected FSC:
                each band's noise level, the coarsest band's weight); the local gains, which decide what each half
                keeps where, come from that half's map alone, so one half's noise cannot reach the other's output
                (tests/test_regularised_fsc.py: per shell FSC(r1, r2) ~ FSC(r1, s) FSC(r2, s) against a phantom's
                truth; gains from the halves' average break it). A C2 data set that is not public (box 300, 1.126 A/px): at
                cryoSPARC's poses raw 2.99 A (mean FSC 4-3 A 0.548), regularised 2.84 A (0.659), cryoSPARC NU's own
                regularised halves 2.913 A (0.616); a Celeris refinement 2.864 -> 2.816 A in its own tight mask.
                Cost on an RTX A5000: 1.3 s at box 300 (1.9 GB), 5.1 s at box 428 (5.8 GB; 0.4 % of that
                refinement); 54 s at box 300 on 12 CPU cores. CELERIS_REGULARISED_FSC=0 turns it off
                (report_halves(regularised=False) per call).

Every curve stops (NaN) after the last shell the half maps hold data in (`sharpen.halves_content_end`): past it a masked FSC is
only what the mask spreads there from lower shells, correlated between the halves - a refinement whose half maps
stopped at 1.3 x its resolution (refine_particles before its last reconstruction went to b / 2 - 1) showed tight / loose
curves climbing to 0.08 / 0.24 at Nyquist (a LocalRefine of our D2 set: half maps empty past 3.5 A, a focus mask
whose edge crosses the D2 particle's density) while its corrected curve stopped there. All curves end together.
A corrected (or loose) curve that comes back up past its crossing gets a warning (`set_warnings`), and every resolution
of the set is read from the curve cut at its first crossing (`rise_guard`: the RELION rule reads the same shell; the
guard keeps any rule or interpolation off the risen shells), recorded as `fsc_guard`.

Beside the set, the mask-edge check (mask_edge_check, report_halves; jobs.write_class_fsc for TomoClass3D and the
ModeMaps of a tilt-stack Modes3D job):
the corrected FSC in the tight mask's core (from max(8 A, the resolution) past the mask's inner edge) and in its edge
shell (the mask minus the core), against the null of the half maps' own noise (null_rms), curves "core" /
"edge_shell", summary keys resolution_mask_core_a / resolution_mask_edge_a (+ _interp_a) and mask_edge (the record), and
a warning when the edge shell holds a resolution the core does not reach: the imprint of a tight mask that both half
sets aligned their noise to, which the phase-randomisation correction does not remove (constants MASK_EDGE_*).

`report_halves` writes one set (<prefix>fsc.json / .star / .xml) and the directional FSC (<prefix>fsc_directional.json
/ .mrc / .png: diagnostics.write_directional_fsc) and returns the numbers for a summary; jobs.refinement_report calls
it for every model / class of Refine3D, HeteroRefine and LocalRefine, Class3D / ModeMaps / InitialModel / MultiBody
per class / body.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu

LOOSE_EXTEND_A = 19.0       # loose mask: ones this far (A) out of the tight mask's half-height surface ...
LOOSE_SOFT_A = 15.0         # ... then a cosine edge to 0 over this distance (A): see the module docstring
SPHERE_INNER = 0.85         # soft sphere: inner (value 1) radius / outer (value 0) radius (the value cryoSPARC documents)
CURVES = ("corrected", "tight", "loose", "spherical", "unmasked")      # the reported set, in the legend's order
CFAR_WARN = 0.5             # cryoSPARC's cFAR warning level (below: preferred orientation)
RISE_WIDTH = 5              # a curve "rises again" when its RISE_WIDTH-shell running mean, RISE_SKIP shells or more past
RISE_SKIP = 3               # its first crossing below 0.143, comes back above RISE_CORRECTED (corrected) / RISE_LOOSE
RISE_CORRECTED = 0.143      # (loose): noise alone stays within ~0.02 there (5-shell mean, a 2 % mask, box 288);
RISE_LOOSE = 0.2            # that LocalRefine's loose curve reached 0.24 from shells without data
FACE_TAPER_A = 10.0         # helical maps' unmasked curve: the z faces tapered over this (A; 5 / 15 / 30 A gave the same)
REGULARISED_ENV = "CELERIS_REGULARISED_FSC"     # "0" / "off" / "no": report_halves writes no regularised-halves FSC
REGULARISED_BYTES = 80      # regularised_fsc's GPU peak per voxel of the box (regularised_device; measured 70
                            # at box 300, 74 at 428 on an RTX A5000, above what the job already held)
REGULARISED_LABEL = "regularised halves"
REGULARISED_NOTE = ("secondary number, not the resolution: FSC 0.143 of the two half maps after each was locally "
                    "regularised from its own statistics, in the same mask and with the same correction as the "
                    "resolution - comparable with programs that report the FSC of regularised half maps (cryoSPARC "
                    "non-uniform refinement)")


def _distance_grid(mask: torch.Tensor) -> torch.Tensor | None:
    """Exact integer distances squared, or None for the SciPy fallback."""
    from . import splat
    n = len(mask)
    if (not gpu.sm80_or_newer(mask.device) or not 32 <= n <= 384 or mask.shape != (n, n, n)
            or not splat.enabled(mask) or bool(mask.all())):
        return None
    try:
        return splat.squared_distance(mask)
    except Exception as exc:
        gpu.kernel_fallback("mask squared distances", exc)
        return None


def _cosine_edge(d: np.ndarray, start: float, width: float, sign: float) -> np.ndarray:
    x = np.clip((d - start) / max(width, 1e-6), 0, 1)
    return (0.5 * (1 + sign * np.cos(np.pi * x))).astype(np.float32)


def _edge_from_grid(d2: torch.Tensor, vox: float, start: float, width: float, sign: float) -> torch.Tensor:
    # Integer distances have few distinct values. Keep the SciPy path's
    # double-precision NumPy sqrt/cos, transferring only a 1D lookup table.
    distances = np.sqrt(np.arange(3 * (len(d2) - 1)**2 + 1, dtype=np.float64)) * vox
    table = _cosine_edge(distances, start, width, sign)
    return torch.as_tensor(table, device=d2.device)[d2]


def loose_mask(tight: torch.Tensor, apix: float, extend_a: float = LOOSE_EXTEND_A,
               soft_a: float = LOOSE_SOFT_A) -> torch.Tensor:
    """The loose mask of a tight mask (n^3, values 0..1): its region > 0.5, 1 within extend_a (A) of it, a cosine
    edge to 0 over the next soft_a (A). Built on a grid of ~2 A voxels (the shell is tens of A wide) along the exact
    Euclidean distance, interpolated back to the mask's grid."""
    from scipy import ndimage
    n = tight.shape[0]
    t = torch.as_tensor(tight).float()
    nb = min(n, max(32, int(math.ceil(n * apix / 2.0 / 2)) * 2))
    vox = n * apix / nb
    small = F.interpolate(t[None, None], size=(nb, nb, nb), mode="trilinear", align_corners=False)[0, 0] \
        if nb != n else t
    core = small > 0.5
    if not bool(core.any()):
        return t.clone()
    d2 = _distance_grid(~core)
    if d2 is None:
        d = ndimage.distance_transform_edt(~core.cpu().numpy()) * vox
        m = torch.as_tensor(_cosine_edge(d, extend_a, soft_a, 1), device=t.device)
    else:
        m = _edge_from_grid(d2, vox, extend_a, soft_a, 1)
        del d2
    if nb != n:
        m = F.interpolate(m[None, None], size=(n, n, n), mode="trilinear", align_corners=False)[0, 0]
    return torch.maximum(m.clamp(0, 1), t.clamp(0, 1))     # never tighter than the tight mask


def spherical_mask(n: int, apix: float, diameter_a: float, device=None) -> torch.Tensor:
    """Soft sphere about voxel n // 2: 1 to FSC_SPHERE_SCALE x diameter_a / 2 (abinitio's, 1.2: an edge at the particle
    radius cut the density of a particle that fills its stated size), a cosine edge to that / SPHERE_INNER;
    the outer radius at most half the box (then the inner one SPHERE_INNER of it)."""
    from .abinitio import FSC_SPHERE_SCALE, sphere_mask
    r_out = min(FSC_SPHERE_SCALE * 0.5 * diameter_a / SPHERE_INNER / apix, n / 2 - 1)
    r_in = SPHERE_INNER * r_out
    return sphere_mask(n, r_in, r_out - r_in, device or "cpu")


def _res(f, box_a: float, thr: float = 0.143) -> float | None:
    """0.143 resolution as maputil.resolution_from_fsc (its FSC_RULE: RELION's last shell at or above thr, by default);
    shells without content (NaN) count as 0."""
    from .maputil import resolution_from_fsc
    return round(resolution_from_fsc(np.nan_to_num(np.asarray(f, float), nan=0.0), box_a, thr), 3)


def mask_diameter(tight, apix: float) -> float:
    """A particle diameter (A) from a mask: twice the largest distance of its > 0.5 voxels from the box centre."""
    from .diagnostics import particle_radius
    m = np.asarray(tight.cpu() if torch.is_tensor(tight) else tight, np.float32)
    return 2 * particle_radius(m, apix, m.shape[0] * apix)


def content_shell(h1, h2) -> int:
    """The last shell both half maps hold data in (sharpen.halves_content_end: where their noise ends)."""
    from .maputil import kgrid3
    from .sharpen import halves_content_end
    kk = kgrid3(int(h1.shape[0]), h1.device)
    return halves_content_end(h1, h2, kk)


def face_taper(n: int, apix: float, dev=None, taper_a: float = FACE_TAPER_A) -> torch.Tensor:
    """(n, 1, 1): 1 except a cosine fall to 0 over the last taper_a (A) at each z face (axis 0) - a helical map's
    "unmasked" window (module docstring)."""
    z = torch.arange(n, device=dev, dtype=torch.float32)
    d = torch.minimum(z + 0.5, n - 0.5 - z) * apix                 # distance (A) from the nearer face
    x = (d / max(taper_a, 1e-6)).clamp(0, 1)
    return (0.5 * (1 - torch.cos(math.pi * x)))[:, None, None]


def rise_guard(f, thr: float = 0.143, lim: float = RISE_CORRECTED, box_a: float | None = None) -> tuple:
    """(clean curve, record or None). A curve whose RISE_WIDTH-shell mean comes back above lim past its first crossing
    below thr (rise_after_crossing) holds correlation there that is not signal (a mask edge, or content both half
    maps were given): the clean curve is the same with every shell after the first crossing set to 0 (numpy or torch,
    as given; NaN stays NaN), so resolutions, interpolated crossings and FSC weights come only from the shells before
    it. record: peak, at (shell; at_a / cut_a with box_a), cut (first shell set to 0), reason. A curve that does not
    rise comes back unchanged (the same object) with None."""
    arr = np.asarray(f.detach().float().cpu() if torch.is_tensor(f) else f, np.float64)
    peak, at = rise_after_crossing(arr, thr)
    if peak is None or not peak > lim:
        return f, None
    ok = np.isfinite(arr)
    k0 = int(np.flatnonzero(ok[1:] & (arr[1:] < thr))[0]) + 1
    rec = dict(peak=round(float(peak), 3), at=int(at), cut=k0 + 1, limit=lim,
               reason=f"the curve rises again past its {thr:g} crossing ({RISE_WIDTH}-shell mean {peak:.2f}): the shells "
                      f"after the crossing are left out of the resolution and the FSC weights")
    if box_a:
        rec.update(at_a=round(box_a / max(at, 1), 2), cut_a=round(box_a / max(k0 + 1, 1), 2))
    if torch.is_tensor(f):
        out = f.clone()
        tail = out[k0 + 1:]
        out[k0 + 1:] = torch.where(torch.isfinite(tail), torch.zeros_like(tail), tail)
    else:
        out = np.array(f, dtype=np.float64, copy=True)
        tail = out[k0 + 1:]
        tail[np.isfinite(tail)] = 0.0
    return out, rec


def fsc_set(h1, h2, tight, apix: float, diameter_a: float | None = None, corrected=None, device=None,
            k_end: int | None = None, helical: bool = False, bridge_note: bool = False,
            bridged: list | None = None, corrected_info: dict | None = None) -> dict:
    """The curves of the module docstring (numpy, per shell of the n^3 box) for two half maps and the tight mask.
    corrected: a corrected curve the job measured its own way (LocalRefine: from its own randomisation shell) - kept
    instead of computing one (then no 'randomised'). k_end: the last shell the half maps hold data in (default: found,
    content_shell); every curve is NaN after it. helical: the unmasked curve with the z faces tapered (face_taper).
    bridge_note (with corrected): bridged - the shells the calculation that made the given curve bridged (from its
    own parts, maputil.bridged_shells; [] none) - come back as "_bridged"; without them a correction is made here in
    this mask and the shells it bridged come back as "_bridged_diagnostic": a separate check, which says nothing of
    whether the given curve was bridged. The bridge decision of the reported curve (maputil.bridge_dip's info: rule,
    k_r, span, status) comes back as "_bridge": the one the given curve carries (corrected_info, else its fsc_info
    attribute: abinitio.corrected_masked_fsc's own, no correction made here), else that of the correction made here;
    a separate check's (a given curve without its decision) as "_bridge_diagnostic" - both with bridge_note only.
    For set_warnings' note (report_halves pops them all)."""
    from .abinitio import corrected_masked_fsc, fsc_maps, require_finite_halves
    dev = torch.device(device) if device is not None else (h1.device if torch.is_tensor(h1) else torch.device("cpu"))
    a = torch.as_tensor(np.asarray(h1) if not torch.is_tensor(h1) else h1).float().to(dev)
    b = torch.as_tensor(np.asarray(h2) if not torch.is_tensor(h2) else h2).float().to(dev)
    # a NaN / inf voxel is a failed reconstruction: refused, never zeroed (nan_to_num gave a finite, near-perfect curve)
    require_finite_halves([(a, b)], "FSC set")
    m = torch.as_tensor(np.asarray(tight) if not torch.is_tensor(tight) else tight).float().to(dev).clamp(0, 1)
    n = a.shape[0]
    k_end = content_shell(a, b) if k_end is None else int(k_end)
    out = {}
    bridged_diag = None
    bridged = None if corrected is None or not bridge_note or bridged is None else list(bridged)
    from .abinitio import fsc_info_of
    binfo, binfo_diag = {}, {}
    given_info = corrected_info if corrected_info is not None else (fsc_info_of(corrected) if corrected is not None
                                                                     else None)
    if corrected is None:
        fw_ = face_taper(n, apix, dev) if helical else None     # (rule 2's unmasked fallback as the unmasked curve)
        f_c, f_m, f_r, f_un, _ = corrected_masked_fsc(a, b, m, parts=True, info=binfo, fallback_window=fw_)
        out.update(corrected=f_c, tight=f_m, randomised=f_r, unmasked=f_un)
        del fw_
    elif given_info is not None:
        binfo = dict(given_info)            # the curve's own decision (no correction made here)
    elif bridge_note and bridged is None:
        # the job's own corrected curve without its calculation's bridge record: whether this mask's correction needs
        # a bridge is read from one made here - a separate check (only for the note; its curves are not written)
        from .maputil import bridged_shells
        f_c, f_m, f_r, _, _ = corrected_masked_fsc(a, b, m, parts=True, info=binfo_diag)
        bridged_diag = bridged_shells(f_c, f_m, f_r)
        del f_c, f_m, f_r
    if corrected is not None:
        out.update(corrected=torch.as_tensor(np.asarray(corrected.cpu() if torch.is_tensor(corrected) else corrected,
                                                        np.float32)), tight=fsc_maps(a * m, b * m))
        if not helical:
            out["unmasked"] = fsc_maps(a, b)
    lk = relion_curve(a, b, m, binfo if corrected is None else given_info)
    if lk is not None:
        out["corrected_relion"] = lk
    if helical:
        ft = face_taper(n, apix, dev)
        out["unmasked"] = fsc_maps(a * ft, b * ft)
        del ft
    lm = loose_mask(m, apix)
    out["loose"] = fsc_maps(a * lm, b * lm)
    del lm
    d = diameter_a or mask_diameter(m, apix)
    sm = spherical_mask(n, apix, d, dev)
    # corrected by phase randomisation, as the tight curve is (an edge across density correlates the halves); its own bridge decision beside it
    out["spherical"] = corrected_masked_fsc(a, b, sm)
    sph_info = fsc_info_of(out["spherical"])
    del sm, a, b, m
    out = {k: (v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)).astype(np.float64) for k, v in out.items()}
    for v in out.values():                  # no data past k_end: the mask's leakage only, in every curve alike
        v[k_end + 1:] = np.nan
    if bridged is not None:
        out["_bridged"] = [k for k in bridged if k <= k_end]
    if bridged_diag:
        out["_bridged_diagnostic"] = [k for k in bridged_diag if k <= k_end]
    if bridge_note and (sph_info or {}).get("status"):
        out["_bridge_spherical"] = sph_info
    if bridge_note and binfo.get("status"):
        out["_bridge"] = binfo
    if bridge_note and binfo_diag.get("status"):
        out["_bridge_diagnostic"] = binfo_diag
    return out


RELION_LABEL = "Phase randomisation only (Chen et al. 2013)"
RELION_DEF = ("tight, phase-randomisation corrected from the 0.8 shell only, as relion_postprocess (without "
              "abinitio.LEAK_TH's second correction): secondary, for comparison with RELION - the resolution is the "
              "leakage-corrected curve")
RELION_APART_A = 0.3        # the two curves' interpolated crossings this far apart: the FSC card's note (a tight mask)


def relion_curve(a, b, m, headline_info: dict | None):
    """RELION's correction alone beside a leakage-corrected headline (the job's maputil.fsc_relion, 0: none):
    corrected_masked_fsc(a, b, m, relion=True): relion_postprocess's correction, its curve and number on the same half
    maps and mask (older jobs stored the headline's first correction here, from shell k_r + 1: 0.42 apart at that
    shell on one of our data sets' focus mask, the same resolution - numbers in abinitio.corrected_masked_fsc). None when
    none is asked for (jobs made by older versions, calls outside a job), when the headline is already RELION's
    correction alone (headline_info leak_version 0; unknown: the version in force), or when the headline or this curve
    is the unmasked fallback (rule 2: the mask too tight for the mask correction)."""
    from .abinitio import corrected_masked_fsc, fsc_info_of
    from .maputil import fsc_leakage_version, fsc_relion
    info = headline_info or {}
    if not fsc_relion() or not info.get("leak_version", fsc_leakage_version()) or info.get("source") == "unmasked":
        return None
    f = corrected_masked_fsc(a, b, m, leakage=0, note=False, relion=True)
    if (fsc_info_of(f) or {}).get("source") == "unmasked":
        return None
    return f


def regularised_on() -> bool:
    """The regularised-halves FSC is computed unless CELERIS_REGULARISED_FSC is 0 / off / no / false."""
    return os.environ.get(REGULARISED_ENV, "1").strip().lower() not in ("0", "off", "no", "false")


def regularised_halves(h1, h2, tight, apix: float, fsc, fsc_info: dict | None = None, **opts) -> list:
    """The two half maps, each locally regularised alone (localreg.local_regularise with the Refine3D / Reconstruct
    local_reg defaults: noise level per band from the masked half and the global FSC, gains from the half's own local
    power, the low band at the global weight). tight: the solvent mask (n^3, 0..1); fsc: the raw corrected FSC per shell
    (NaN = no data: 0). Nothing of one half's map enters the other's regularisation - only the one global curve fsc,
    the same for both. fsc_info: fsc's bridge decision when fsc no longer carries it (an array): a fallback curve
    (FSC bridge rule 2) sets no noise level (localreg). opts: local_regularise's keyword arguments (tests)."""
    from . import localreg as lreg
    from .maputil import resolution_from_fsc
    n = int(h1.shape[0])
    from .abinitio import keep_fsc_info
    f = keep_fsc_info(torch.as_tensor(np.nan_to_num(np.asarray(fsc.detach().float().cpu() if torch.is_tensor(fsc)
                                                               else fsc, np.float32), nan=0.0)), fsc)
    if fsc_info is not None:
        f.fsc_info = fsc_info
    res = max(resolution_from_fsc(f, n * apix, rule="first_below"), 2.2 * apix)
    m = torch.as_tensor(tight).float()
    return [lreg.local_regularise(torch.as_tensor(h).float(), apix, res, mask=m.to(torch.as_tensor(h).device), fsc=f,
                                  **opts) for h in (h1, h2)]


def _diagnostic_device(n: int, dev: torch.device | str | None, bytes_per_voxel: int) -> str:
    """Account for reusable allocator blocks without releasing them between checks."""
    if dev is None:
        return "cpu"
    try:
        d = torch.device(dev)
        if gpu.is_gpu(d):
            from .engine import gpu_free
            cached = max(0, gpu.memory_reserved(d) - gpu.memory_allocated(d))
            if gpu_free(d) + cached > bytes_per_voxel * n ** 3:
                return str(dev)
    except Exception:
        pass  # An unavailable memory estimate must not prevent CPU diagnostics.
    return "cpu"


def _with_cpu_retry(
    run: Callable, device: torch.device | str, log: Callable, prefix: str, check: str = '',
) -> tuple[Any, torch.device | str]:
    """Retry once after releasing the failed call's traceback and device allocations."""
    try:
        result = run(device)
        if result is not None:
            return result, device
    except gpu.OutOfMemoryError:
        if str(device) == "cpu":
            raise
    reason = f" for the {check}" if check else ""
    log(f"{prefix}: no room on {device}{reason}, on the CPU")
    gpu.release_after_oom()
    return run("cpu"), "cpu"


def regularised_device(n: int, dev) -> str:
    """Where regularised_fsc runs: dev when it is a GPU with room for REGULARISED_BYTES n^3 (counting this process's
    cached, unallocated memory, as directional_device), else the CPU."""
    return _diagnostic_device(n, dev, REGULARISED_BYTES)


def _diagnostic_inputs(
    h1: np.ndarray | torch.Tensor, h2: np.ndarray | torch.Tensor, tight: np.ndarray | torch.Tensor,
    dev: torch.device | str, finite_halves: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FSC reports already validated the halves in fsc_set. Standalone
    checks still sanitize them, and the mask always needs its own check."""
    def on(x: np.ndarray | torch.Tensor, validated: bool = False) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).float().to(dev)
        return t if validated else t.nan_to_num(0)

    return on(h1, finite_halves), on(h2, finite_halves), on(tight).clamp_(0, 1)


def regularised_fsc(h1, h2, tight, apix: float, fsc, device=None, k_end: int | None = None,
                    fsc_info: dict | None = None, *, _finite_halves=False, **opts):
    """FSC curve (numpy, per shell) of the two half maps each regularised alone (regularised_halves), corrected in the
    tight mask as the raw curve is (abinitio.corrected_masked_fsc); NaN past k_end (the last shell with data)."""
    from .abinitio import corrected_masked_fsc
    dev = torch.device(device) if device is not None else (h1.device if torch.is_tensor(h1) else torch.device("cpu"))

    a, b, m = _diagnostic_inputs(h1, h2, tight, dev, _finite_halves)
    r1, r2 = regularised_halves(a, b, m, apix, fsc, fsc_info=fsc_info, **opts)
    del a, b
    f = corrected_masked_fsc(r1, r2, m)
    del r1, r2, m
    out = (f.cpu().numpy() if torch.is_tensor(f) else np.asarray(f)).astype(np.float64)
    if k_end is not None:
        out[int(k_end) + 1:] = np.nan
    return out


def rise_after_crossing(f, thr: float = 0.143) -> tuple:
    """(peak, shell) of a curve's RISE_WIDTH-shell running mean from RISE_SKIP shells past its first crossing below thr
    (shells without a value left out); (None, None) when it never crosses or too little follows."""
    f = np.asarray(f, np.float64)
    ok = np.isfinite(f)
    below = np.flatnonzero(ok[1:] & (f[1:] < thr))
    if not len(below):
        return None, None
    k0 = int(below[0]) + 1 + RISE_SKIP
    best, at = None, None
    for k in range(k0, len(f) - RISE_WIDTH + 1):
        w = f[k:k + RISE_WIDTH]
        if np.isfinite(w).all():
            v = float(w.mean())
            if best is None or v > best:
                best, at = v, k + RISE_WIDTH // 2
    return best, at


EDGE_GAP = 2            # band_edge_curve: shell k measured from the halves' shells >= k - EDGE_GAP + 1 only
EDGE_WINDOW = 10        # ... over the shells this far either side of the reported crossing
EDGE_WARN_SHELLS = 2    # helical page: a warning when its crossing is this many shells coarser than the reported one
# band_edge_curve's crossing_robust_shell: a dip of at most DIP_MAX_SHELLS shells below the threshold, followed by a
# shell at or above it, is passed over when the shells' sampling error is small (each <= DIP_SE_MAX: the shells about
# the dip are then measured signal, 0.143 at 4 standard errors from 0) and the dip's mean lies within DIP_Z standard
# errors of the threshold. The strict crossing (crossing_shell) ends at the first shell below: on a curve lying along
# 0.143 one shell 0.008 under it (standard error 0.015) put the crossing 4 shells coarser than the reported one, and
# two of six refinements with the same half-set history read "unknown". Measured (scripts/band_edge_noise_eval.py):
# the numbers at validation.EDGE_AGREE_SHELLS.
DIP_MAX_SHELLS = 2
DIP_Z = 2.0
DIP_SE_MAX = 0.036


def shell_error(f: float, n_shell: float, frac: float) -> float:
    """Standard error of a masked shell's FSC f: (1 - f^2) / sqrt(n), n = the shell's Fourier voxels (both halves of
    the sphere) x frac, the share of them that are independent under the mask ((sum m^2)^2 / (N sum m^4)). An upper
    estimate: a shell is one voxel thick, thinner than the mask's correlation length in Fourier space, so it holds
    more independent values than its share of the volume - over 100 seeds (box 128, FSC 0.2, shells 26 - 43) the
    spread was 0.71 of this with a soft sphere of radius 40 px and 0.54 with one of 56 px
    (scripts/band_edge_noise_eval.py)."""
    return float((1.0 - min(f * f, 1.0)) / np.sqrt(max(n_shell * frac, 1.0)))


def robust_crossing(ks: list, vals: dict, se: dict, thr: float = 0.143) -> tuple:
    """(crossing shell, bridged shells) of a per-shell curve vals over the sorted finite shells ks: the last shell of
    the run at or above thr that starts at ks[0], with dips passed over by the rule above (DIP_*); (None, []) when the
    first shell is below or nothing falls below for good inside ks."""
    if not ks or vals[ks[0]] < thr:
        return None, []
    bridged, i, last = [], 0, None
    while i < len(ks):
        if vals[ks[i]] >= thr:
            last = ks[i]
            i += 1
            continue
        j = i
        while j < len(ks) and vals[ks[j]] < thr:
            j += 1
        run = ks[i:j]
        s_run = [se.get(k, np.inf) for k in run]
        ok = (j < len(ks) and len(run) <= DIP_MAX_SHELLS and max(s_run) <= DIP_SE_MAX
              and thr - float(np.mean([vals[k] for k in run])) <= DIP_Z * float(np.sqrt(np.sum(np.square(s_run)))) / len(run))
        if not ok:
            return last, bridged
        bridged += run
        i = j
    return None, bridged


def band_edge_curve(h1, h2, tight, apix: float, k_cross: int, window: int = EDGE_WINDOW, gap: int = EDGE_GAP,
                    thr: float = 0.143, device=None) -> dict:
    """A diagnostic beside the corrected curve: at each shell k near the reported crossing k_cross, the FSC of the two
    halves with every shell below k - gap + 1 removed BEFORE the mask (plain FSC, no phase randomisation). The tight
    mask spreads each shell's correlation over its neighbours; the phase-randomisation correction removes the spread of
    the shells below its randomisation start only, so past a steep drop the corrected curve keeps the spread of the
    shells just inside it - over 3-5 shells with a helical mask and screw-averaged halves (TMV phases randomised past
    4 A: reported 3.78-3.92 A; records/benchmarks/helical-null.md), and past a band both halves shared (a start,
    a lock: validation.py). Here a shell sees the spread of the gap - 1 shells below it at most.
    Returns {shells, fsc (list; None where not finite), se, crossing_shell, crossing_a, crossing_robust_shell,
    crossing_robust_a, bridged, censored, bound_shell, bound_a, reported_shell, gap}. se: each shell's standard error
    (shell_error). crossing_robust_shell: the crossing with noise dips passed over (robust_crossing; what the half-set
    record compares with the reported crossing), bridged: those shells. crossing_shell: the last shell at or above thr
    before the first one below it, measured on
    both sides (never a window's edge). The shells start window shells below k_cross and are
    extended down while the first one is already below thr, up while none is; when no crossing is bracketed:
    crossing_shell None and censored "left" (below thr from shell 2 on: the crossing is coarser than bound_shell),
    "right" (above thr to Nyquist: finer than bound_shell) or "empty" (no finite value). device: where to compute
    (default h1's)."""
    from .abinitio import _fsc_plan, _fsc_shells, _fsc_spectra, _rounded_shells
    dev = torch.device(device) if device is not None else h1.device
    n = int(h1.shape[0])
    mk = tight.float().to(dev)
    stats_dev = gpu.exact_device(dev)
    if dev.type == "xpu" and not getattr(torch.xpu.get_device_properties(dev), "has_fp64", False):
        stats_dev = torch.device("cpu")
    # Keep the float64 moments on the compute device when supported. At box 800 a 16-plane slab needs
    # 78 MiB in float64, while holding the full double mask and its power at once would take 7.63 GiB.
    m2, m4 = torch.zeros(2, dtype=torch.float64, device=stats_dev)
    for slab in mk.detach().split(16):
        sq = slab.to(stats_dev).double().square_()
        m2 += sq.sum()
        m4 += sq.square_().sum()
        del sq
    m2 = float(m2)
    frac = m2 * m2 / max(mk.numel() * float(m4), 1e-30)       # independent share under the mask

    # Keep the CPU's single-shell gather. The fused GPU plan reuses one
    # dense shell grid for filtering and correlation across the window.
    if dev.type == "cpu":
        full = _rounded_shells(n, dev, torch.int32)
    elif h1.device == h2.device == mk.device:
        sh, offsets, full = _fsc_plan(h1, h2)
    else:
        sh, offsets, full = _fsc_shells(n, dev)
    counts = torch.bincount(full.flatten()).cpu().numpy() * 2.0
    spectra = [torch.fft.rfftn(h.float().to(dev)) for h in (h1, h2)]
    top = n // 2 - 1
    vals = {}

    def measure(k: int) -> None:
        keep = full >= k - gap + 1

        def masked(ft: torch.Tensor) -> torch.Tensor:
            half = torch.fft.irfftn(torch.where(keep, ft, 0), s=h1.shape)
            return torch.fft.rfftn(half.mul_(mk))

        if dev.type == "cpu":
            at = torch.nonzero(full.flatten() == k).flatten()
            selected = torch.full_like(at, k), at
        else:
            selected = sh, offsets
        vals[k] = float(_fsc_spectra(masked(spectra[0]), masked(spectra[1]), *selected)[k])

    lo, hi = max(2, int(k_cross) - int(window)), min(top, int(k_cross) + int(window))
    lo = min(lo, hi)
    step = max(1, int(window))
    kc = censored = bound = None
    while True:
        ks = list(range(lo, hi + 1))
        for k in ks:
            if k not in vals:
                measure(k)
        fin = [k for k in ks if np.isfinite(vals[k])]
        if not fin:
            censored = "empty"
            break
        # Extend down first so a later peak never hides a coarser crossing.
        below = next((i for i, k in enumerate(fin) if vals[k] < thr), len(fin))
        if below == 0:
            if lo <= 2:
                censored, bound = "left", fin[0]
                break
            lo = max(2, lo - step)
        elif below == len(fin):
            if hi >= top:
                censored, bound = "right", fin[-1]
                break
            hi = min(top, hi + step)
        else:
            kc = fin[below - 1]
            break
    box_a = n * float(apix)
    se = {k: shell_error(vals[k], counts[k], frac) for k in fin}
    kr, bridged = robust_crossing(fin, vals, se, thr) if kc is not None else (None, [])
    if kr is None or not bridged:           # nothing passed over (or no end inside the shells measured): the strict one
        kr, bridged = kc, []
    return dict(shells=ks, fsc=[round(vals[k], 4) if np.isfinite(vals[k]) else None for k in ks], gap=int(gap),
                se=[round(se[k], 4) if k in se else None for k in ks],
                crossing_robust_shell=kr, crossing_robust_a=None if not kr else round(box_a / kr, 3), bridged=bridged,
                reported_shell=int(k_cross), crossing_shell=kc, crossing_a=None if not kc else round(box_a / kc, 3),
                censored=censored, bound_shell=bound, bound_a=None if not bound else round(box_a / bound, 3))


def resolutions(curves: dict, box_a: float, resolution_a: float | None = None) -> dict:
    """Summary keys resolution_<curve>_a, each from its curve cut at its first crossing when it rises again
    (rise_guard); corrected: resolution_a when given, the job's own number - unless the corrected curve rises again
    and the given number is finer than its clean curve's."""
    key = dict(unmasked="resolution_unmasked_a", spherical="resolution_spherical_a", loose="resolution_loose_a",
               tight="resolution_tight_a", corrected="resolution_corrected_a")
    out = {key[k]: _res(rise_guard(curves[k])[0], box_a) for k in CURVES if k in curves}
    if "corrected_relion" in curves:       # the labelled second curve (relion_curve), never the resolution
        from .maputil import resolution_interpolated
        lc = rise_guard(curves["corrected_relion"])[0]
        out["resolution_relion_a"] = _res(lc, box_a)
        out["resolution_relion_interp_a"] = round(float(resolution_interpolated(np.asarray(lc, float), box_a)), 3)
        if "corrected" in curves:           # finer by more than RELION_APART_A: a tight mask (the card says so)
            hc = rise_guard(curves["corrected"])[0]
            hi = float(resolution_interpolated(np.asarray(hc, float), box_a))
            out["resolution_relion_apart"] = bool(hi - out["resolution_relion_interp_a"] > RELION_APART_A)
    if resolution_a is not None and resolution_a == resolution_a:
        clean = out.get("resolution_corrected_a")
        risen = "corrected" in curves and rise_guard(curves["corrected"])[1] is not None
        if not (risen and clean and float(resolution_a) < clean):
            out["resolution_corrected_a"] = round(float(resolution_a), 3)
    return out


def guards(curves: dict, box_a: float) -> dict:
    """{curve: rise_guard's record} of the curves that rise again past their first crossing (corrected and tight at
    RISE_CORRECTED, the uncorrected others at RISE_LOOSE)."""
    out = {}
    for k in CURVES:
        if k in curves:
            _, g = rise_guard(curves[k], lim=RISE_CORRECTED if k in ("corrected", "tight") else RISE_LOOSE, box_a=box_a)
            if g:
                out[k] = g
    return out


def set_warnings(res: dict, curves: dict | None = None, box_a: float | None = None, bridged: list | None = None,
                 bridged_diagnostic: list | None = None, bridge: dict | None = None,
                 bridge_diagnostic: dict | None = None, mask_edge: dict | None = None) -> list:
    """Reading of the set: a tight-mask FSC well above the corrected one means the mask itself correlates
    the halves (too sharp, or cutting density). With the curves: a corrected curve that comes back up past its 0.143
    crossing (the phase randomisation did not remove what the mask correlates: its resolution is not reliable), and a
    loose curve that does (its edge crosses density; that curve is not corrected), and a corrected curve whose dip
    right past the randomisation start was bridged (maputil.bridge_dip; bridged: those shells, else found from the
    corrected / tight / randomised curves); bridged_diagnostic: shells a separate correction made here in this mask
    bridged - a check beside the reported curve (a job's own), which it says nothing about. bridge /
    bridge_diagnostic: maputil.bridge_dip's info of those corrections (rule, candidate, status): a candidate dip the
    rule did not bridge (rule 2: not confirmed by the high-passed halves) is noted with the unmasked resolution.
    mask_edge: mask_edge_check's record - its warning (mask_edge_warning) when the edge shell's crossing is the finer."""
    from .maputil import TIGHT_MASK, bridge_rule, dip_entry, dip_in_curves, dip_note
    w = []
    t, c = res.get("resolution_tight_a"), res.get("resolution_corrected_a")
    if t and c and t < 0.9 * c:
        w.append(f"the tight-mask FSC ({t:.2f} A) is much finer than the corrected one ({c:.2f} A): the mask correlates "
                 "the half maps by itself (too sharp an edge, or it cuts density) - a softer or larger mask is safer")
    if curves and box_a:
        for k, lim, say in (("corrected", RISE_CORRECTED,
                             "the half maps correlate there beyond what phase randomisation removes (a mask edge across "
                             "density or a sharp one, or content both half maps were given): the resolution is read from "
                             "the curve before the rise (fsc_guard) - compare the spherical and unmasked curves, or use a "
                             "softer mask that follows the density"),
                            ("loose", RISE_LOOSE,
                             "the loose mask's edge crosses density (a mask around part of a particle); that curve is "
                             "not corrected - read the corrected one")):
            if k not in curves:
                continue
            peak, at = rise_after_crossing(curves[k])
            if peak is not None and peak > lim:
                w.append(f"the {k} FSC rises again past its 0.143 crossing ({RISE_WIDTH}-shell mean {peak:.2f} at "
                         f"{box_a / max(at, 1):.2f} A): {say}")
        unm = res.get("resolution_corrected_a") if (bridge or {}).get("source") == "unmasked" and \
            res.get("resolution_corrected_a") else res.get("resolution_unmasked_a")     # (the fallback's own value)
        note = None
        if bridge:                                            # the reported curve's own decision
            note = dip_note(dip_entry(bridge, box_a, unm))
        elif bridged:                                         # rule 1 shells handed over without the decision
            note = dip_note(dict(status="bridged", dip_a=[round(box_a / max(bridged[0], 1), 2),
                                                           round(box_a / max(bridged[-1], 1), 2)]))
        elif all(k in curves for k in ("corrected", "tight", "randomised")):   # from the curves as written
            from .maputil import bridged_shells
            sh = bridged_shells(curves["corrected"], curves["tight"], curves["randomised"])
            if sh:
                note = dip_note(dict(status="bridged", dip_a=[round(box_a / max(sh[0], 1), 2),
                                                              round(box_a / max(sh[-1], 1), 2)]))
            elif bridge_rule() != 1:
                d = dip_in_curves(curves["corrected"], curves["tight"], curves["randomised"])
                if d:
                    note = dip_note(dip_entry(dict(rule=2, status=TIGHT_MASK, span=list(d)), box_a, unm))
        elif bridge_diagnostic:
            note = dip_note(dip_entry(bridge_diagnostic, box_a, unm, separate=True))
        elif bridged_diagnostic:
            note = dip_note(dict(status="bridged", separate_check=True,
                                 dip_a=[round(box_a / max(bridged_diagnostic[0], 1), 2),
                                        round(box_a / max(bridged_diagnostic[-1], 1), 2)]))
        if note:
            w.append(note)
    me = mask_edge_warning(mask_edge)
    if me:
        w.append(me)
    return w


# directional_fsc_3d's GPU peak per voxel of the box (corrected, mask given): measured 75 B at 128^3, 52 B at 256^3
# (RTX 5080). An estimate of 288 (3 x 8 x 12) sends every box >= 360 on a 16 GB card to the CPU.
DIRECTIONAL_BYTES = 96


def directional_device(n: int, dev) -> str:
    """Where to run the directional FSC: the GPU when it has room for DIRECTIONAL_BYTES n^3, else the CPU (~10 s for
    256^3; on a loaded workstation much more: TMV 360^3 at load 110 on 32 cores took 9 min). The room counts this
    process's own cached, unallocated memory too (the allocator reuses it; a refinement ends holding several GB of
    cache). report_halves runs it again on the CPU if the GPU still runs out."""
    return _diagnostic_device(n, dev, DIRECTIONAL_BYTES)


RESOLUTION_FROM_UNMASKED = "unmasked FSC (the mask is too tight for the mask correction: fsc_dip)"


def _report_device(compute, dev, prefix, log, what, tag="fsc"):
    """Retry an FSC calculation on the CPU after the failed frame and its tensors have gone. A Metal
    watchdog stop needs no cache release (which would synchronise the same device again)."""
    try:
        return compute(dev), dev
    except RuntimeError as e:
        watchdog = gpu.is_mps_watchdog(e, dev)
        if dev is None or str(dev) == "cpu" or not (watchdog or gpu.device_oom(e)):
            raise
    if watchdog:
        log(f"[{tag}] {prefix or 'map'}: macOS stopped the GPU, retrying {what} on the CPU")
    else:
        detail = "" if tag == "3dfsc" else f" for {what}"
        log(f"[{tag}] {prefix or 'map'}: no room on {dev}{detail}, on the CPU")
        gpu.release_after_oom()
    return compute("cpu"), "cpu"


def report_halves(out, prefix: str, h1, h2, tight, apix: float, title: str = "", diameter_a: float | None = None,
                  corrected=None, resolution_a: float | None = None, directional: bool = True, device=None,
                  extra_curves: dict | None = None, k_end: int | None = None, helical: bool = False,
                  regularised: bool | None = None, band_edge: bool = True, log=print,
                  bridged: list | None = None, corrected_info: dict | None = None,
                  mask_edge: bool | None = None) -> dict:
    """One model's FSC set -> <prefix>fsc.json / .star / .xml (main curve: corrected) and its directional FSC ->
    <prefix>fsc_directional.json / .mrc / .png. out: a job's out() or a folder. Returns {resolution_*_a, fsc_set
    (the same numbers, mask definitions), directional_fsc (sphericity, cFAR, range; no per-cone lists), warnings}.
    extra_curves: further curves for the .json (e.g. InitialModel's per-class sphere curves). k_end, helical, bridged
    (with corrected: the shells its own calculation bridged), corrected_info (with corrected: its bridge decision,
    when the curve no longer carries it - a copy): fsc_set's. The decision comes back as fsc_dip (maputil.dip_entry)
    and its note in warnings.
    A curve that rises again past its crossing: its resolution from the shells before (rise_guard), fsc_guard in the
    result. regularised (default: regularised_on()): also the secondary regularised-halves FSC (module docstring) -
    curve "regularised", resolution_regularised_a / resolution_regularised_interp_a, resolution_regularised_note.
    band_edge: also band_edge_curve about the corrected crossing (result key band_edge; validation.py requires it
    before a crossing past a shared band is verified), on the device the FSC set ran on, on the CPU after an
    out-of-memory error or a Metal watchdog stop. mask_edge (default: mask_edge_on()): also the mask-edge check
    (mask_edge_check: the corrected FSC in the tight mask's core and in its edge shell) - curves "core" / "edge_shell",
    resolution_mask_core_a
    / _interp_a and resolution_mask_edge_a / _interp_a, mask_edge (its record; measured False with the reason when the
    mask has no core to measure), a warning when the edge shell's crossing is the finer one by MASK_EDGE_RATIO and
    MASK_EDGE_SHELLS."""
    from . import diagnostics as dg
    path = out if callable(out) else (lambda nm: os.path.join(out, nm))
    n = int(h1.shape[0])
    box_a = n * apix
    dev = device if device is not None else (h1.device if torch.is_tensor(h1) else None)
    diameter_a = diameter_a or mask_diameter(tight, apix)
    if gpu.large_mps_volume(dev, n):
        dev = "cpu"

    def curves_on(dv):
        a, b, m, c, info = h1, h2, tight, corrected, corrected_info
        if dv != dev:                     # CPU retry: detach the inputs, keep the original curve's metadata
            from .abinitio import fsc_info_of
            if info is None:
                info = fsc_info_of(c)
            a, b, m, c = (x.detach().float().cpu() if torch.is_tensor(x) else x for x in (a, b, m, c))
        return fsc_set(a, b, m, apix, diameter_a, corrected=c, device=dv, k_end=k_end, helical=helical,
                       bridge_note=True, bridged=bridged, corrected_info=info)

    curves, dev = _report_device(curves_on, dev, prefix, log, "the FSC set")
    bridged = curves.pop("_bridged", None)
    bridged_diag = curves.pop("_bridged_diagnostic", None)
    binfo = curves.pop("_bridge", None)
    binfo_diag = curves.pop("_bridge_diagnostic", None)
    binfo_sph = curves.pop("_bridge_spherical", None)
    res = resolutions(curves, box_a, resolution_a)
    guard = guards(curves, box_a)
    k_last = int(np.flatnonzero(np.isfinite(curves["unmasked"]))[-1]) if np.isfinite(curves["unmasked"]).any() else 0
    reg = None
    if regularised_on() if regularised is None else regularised:
        reg = _regularised_entry(h1, h2, tight, apix, curves["corrected"], dev, k_last, prefix, log, fsc_info=binfo)
        if reg is not None:
            curves["regularised"] = reg.pop("curve")
            res.update(reg.pop("res"))
    edge = None
    if mask_edge_on() if mask_edge is None else mask_edge:
        edge = _mask_edge_entry(h1, h2, tight, apix, res.get("resolution_corrected_a"), dev, k_last, prefix, log)
        if edge is not None:
            curves.update(edge["curves"])
            edge = edge["record"]
            if edge.get("measured"):
                res.update({f"resolution_mask_{k}_a": edge[f"resolution_{k}_a"] for k in ("core", "edge")},
                           **{f"resolution_mask_{k}_interp_a": edge[f"resolution_{k}_interp_a"] for k in ("core", "edge")})
    order = [k for k in CURVES + ("corrected_relion", "regularised", "core", "edge_shell", "randomised") if k in curves]
    allc = {k: curves[k] for k in order}
    if (binfo or {}).get("computed_curve"):    # rule 2 used the unmasked FSC: the masked corrected curve beside it
        cm_ = np.array([np.nan if x is None else x for x in binfo["computed_curve"]], float)[:len(curves["corrected"])]
        cm_[~np.isfinite(curves["corrected"][:len(cm_)])] = np.nan
        allc["corrected_masked"] = cm_
    allc.update(extra_curves or {})
    defs = dict(spherical=f"soft sphere {diameter_a:.0f} A, inner/outer radius "
                          f"{SPHERE_INNER:g}", loose=f"tight mask (> 0.5) + {LOOSE_EXTEND_A:g} A, "
                                                   f"{LOOSE_SOFT_A:g} A cosine edge",
                tight="the job's solvent mask", corrected="tight, phase-randomisation corrected")
    if helical:
        defs["unmasked"] = f"no mask; the box's z faces tapered over {FACE_TAPER_A:g} A (a helix runs through them)"
    if "corrected_masked" in allc:
        defs["corrected"] = "the unmasked FSC: the mask is too tight for the mask correction (fsc_dip)"
        defs["corrected_masked"] = "tight, phase-randomisation corrected (secondary: the correction does not measure " \
                                   "the dip right past its randomisation shell)"
    if "corrected_relion" in allc:
        defs["corrected_relion"] = RELION_DEF
    if "iteration_mask" in allc:
        defs["iteration_mask"] = ("the last iteration's solvent mask (TomoRefine3D's alignment mask, mask.mrc), "
                                  "phase-randomisation corrected: secondary, not the resolution")
    if "helical_mask" in allc:
        defs["helical_mask"] = ("the helical refinement's FSC mask (a cylinder tapered beyond its central z part) "
                                "behind these poses, phase-randomisation corrected: for comparison with that "
                                "refinement, secondary, not the resolution")
    if reg is not None:
        defs["regularised"] = ("each half map locally regularised from its own statistics (localreg), then tight, "
                               "phase-randomisation corrected: secondary, not the resolution")
    if "core" in allc:
        defs["core"] = (f"the tight mask's core: from {edge['depth_a']:.1f} A inside its half-height surface "
                        f"({MASK_EDGE_SOFT_A:g} A cosine edge), phase-randomisation corrected: the mask-edge check, "
                        "not the resolution")
        defs["edge_shell"] = ("the tight mask minus its core (the mask's edge shell), phase-randomisation corrected: "
                              "the mask-edge check, not the resolution")
    dg.write_fsc(path(prefix + "fsc.json")[:-5], allc, box_a, resolution_a=res.get("resolution_corrected_a"),
                 main="corrected", title=title, extra=dict(resolutions=res, masks=defs))
    rep = dict(res, fsc_set=dict(res, masks=defs, data_to_a=round(box_a / max(k_last, 1), 3),
                                 **(dict(fsc_guard=guard) if guard else {}),
                                 **(dict(regularised=reg) if reg is not None else {}),
                                 **(dict(mask_edge=edge) if edge is not None else {})))
    if edge is not None:
        rep["mask_edge"] = edge
    if reg is not None:
        rep["resolution_regularised_note"] = REGULARISED_NOTE
    if guard:
        rep["fsc_guard"] = guard
    warnings = set_warnings(res, curves, box_a, bridged=bridged, bridged_diagnostic=bridged_diag, bridge=binfo,
                            bridge_diagnostic=binfo_diag, mask_edge=edge)
    from .maputil import dip_entry
    used_ = (binfo or {}).get("source") == "unmasked"       # (the reported curve is the fallback: its own value)
    fb = dip_entry(binfo or binfo_diag, box_a, res.get("resolution_corrected_a") if used_ else
                   res.get("resolution_unmasked_a"), separate=binfo is None)
    if fb:
        rep["fsc_dip"] = fb
        rep["fsc_set"]["fsc_dip"] = fb
    if used_:          # beside resolution_a / resolution_solvent_mask_a, which keep their names (old readers)
        rep["resolution_from"] = RESOLUTION_FROM_UNMASKED
    fs_ = dip_entry(binfo_sph, box_a, res.get("resolution_unmasked_a"))
    if fs_:
        from .maputil import dip_note
        rep["fsc_dip_spherical"] = fs_
        rep["fsc_set"]["fsc_dip_spherical"] = fs_
        warnings.append(dip_note(fs_, label="the spherical-mask curve"))
    # Keep the GPU busy while the report worker renders map views.
    # Directional plotting needs the same matplotlib lock as those views.
    be = _band_edge_entry(h1, h2, tight, apix, box_a, res.get("resolution_corrected_a"), dev, prefix, log) \
        if band_edge else None
    if directional:
        try:
            # directional_fsc_3d accepts tensors and arrays and moves them
            # to the selected device, including on a CPU retry.
            dv = directional_device(n, dev)
            def directional_on(d):
                return dg.write_directional_fsc(path, h1, h2, apix, tight, title_=title,
                                                name=prefix + "fsc_directional", device=d,
                                                axis=(0.0, 0.0, 1.0) if helical else None, log=log)
            d, _ = _report_device(directional_on, dv, prefix, log, "the directional FSC", "3dfsc")
            rep["directional_fsc"] = d
            warnings += d.get("warnings", [])
        except Exception as e:                       # a diagnostic: never fails the job
            log(f"[3dfsc] {prefix or 'map'}: skipped ({e!r})")
    if be is not None:
        rep["band_edge"] = be
        kc = be["reported_shell"]
        if helical and be["crossing_shell"] is not None and kc - be["crossing_shell"] >= EDGE_WARN_SHELLS:
            warnings.append(f"band-edge check: with each shell's FSC taken without the mask's spread from the "
                            f"shells below it the curve crosses 0.143 at {be['crossing_a']:.2f} A, "
                            f"{kc - be['crossing_shell']} shells coarser than the reported "
                            f"{res['resolution_corrected_a']:.2f} A: correlation from below a steep drop runs past "
                            f"it in the masked curve (helical masks and screw-averaged halves) - read the resolution "
                            f"as the band-edge one, or compare with a deposited map or model")
    rep["warnings"] = warnings
    log(f"[fsc] {prefix or 'map'}: " + ", ".join(f"{k} {res[f'resolution_{k}_a']:.2f}" for k in CURVES
                                                 if f"resolution_{k}_a" in res) + " A at FSC 0.143"
        + (f"; {RELION_LABEL} {res['resolution_relion_a']:.2f} A (for comparison)" if res.get("resolution_relion_a")
           else "")
        + (f"; {REGULARISED_LABEL} {res['resolution_regularised_a']:.2f} A (secondary, each half regularised from its own statistics; "
           f"{reg['seconds']:.1f} s)" if reg is not None and res.get("resolution_regularised_a") else ""))
    return rep


def _band_edge_entry(h1, h2, tight, apix: float, box_a: float, res_a, dev, prefix: str = "", log=print):
    """report_halves' band_edge_curve about the corrected crossing res_a, on dev (the device the FSC set ran on), again
    on the CPU after an out-of-memory error there; None without a crossing or when it fails (a
    diagnostic: never fails the job)."""
    if not res_a:
        return None
    kc = int(round(box_a / float(res_a)))

    def tt(x, d):
        return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).float().to(d)

    def measure(d: torch.device | str) -> dict:
        return band_edge_curve(tt(h1, d), tt(h2, d), tt(tight, d), apix, kc, device=d)

    try:
        be, dv = _with_cpu_retry(measure, dev, log, f"[fsc] {prefix or 'map'}", "band_on")
    except Exception as e:
        log(f"[fsc] {prefix or 'map'}: band-edge check skipped ({e!r})")
        return None
    be["device"] = str(dv)
    log(f"[fsc] {prefix or 'map'}: band-edge check (each shell without the mask's spread from the shells below it) "
        + (f"crosses 0.143 at {be['crossing_a']} A (shell {be['crossing_shell']}; reported shell {kc})"
           + (f"; with the dip at shell{'s' if len(be['bridged']) > 1 else ''} {', '.join(str(k) for k in be['bridged'])} "
              f"within its sampling error passed over, at shell {be['crossing_robust_shell']}" if be.get("bridged") else "")
           if be["crossing_shell"] is not None else f"brackets no crossing ({be['censored']}, shell {be['bound_shell']}; "
                                                    f"reported shell {kc})"))
    return be


def _regularised_entry(h1, h2, tight, apix: float, corrected, dev, k_last: int, prefix: str = "", log=print,
                       fsc_info: dict | None = None):
    """report_halves' regularised-halves FSC: {curve, res {resolution_regularised_a, _interp_a}, seconds, device},
    on dev when it has room (regularised_device; on the CPU after an out-of-memory error), None when it fails (a
    diagnostic: never fails the job)."""
    import time
    from .maputil import resolution_interpolated
    n = int(h1.shape[0])
    box_a = n * apix
    t0 = time.perf_counter()
    dv = regularised_device(n, dev)

    def measure(d: torch.device | str) -> np.ndarray:
        return regularised_fsc(h1, h2, tight, apix, corrected, device=d, k_end=k_last,
                               fsc_info=fsc_info, _finite_halves=True)

    try:
        cur, dv = _with_cpu_retry(measure, dv, log, f"[fsc] {prefix or 'map'}", "regularised_on_device")
    except Exception as e:
        log(f"[fsc] {prefix or 'map'}: regularised-halves FSC skipped ({e!r})")
        return None
    clean = rise_guard(cur)[0]
    res = dict(resolution_regularised_a=_res(clean, box_a),
               resolution_regularised_interp_a=round(float(resolution_interpolated(clean, box_a)), 3))
    return dict(curve=cur, res=res, seconds=round(time.perf_counter() - t0, 2), device=str(dv))


# The mask-edge check (mask_edge_check): the corrected FSC in the core of the job's tight mask and in its edge shell.
# Both half sets align their particles' noise to the edge of the same masked reference, so both half maps can carry
# the same imprint of that edge; the phase-randomisation correction removes the correlation the mask makes by its own
# convolution, not an imprint the two half maps share. A tomography sub-particle set (TomoRefine3D, box 80 at 2.149 A,
# a tight mask of 6 % of the box; the calibration table is in docs/wiki/fsc.md): the refinement read 7.16 A, a control
# from a reference turned by 90 deg 7.47 A and a decoy at sites without particles 6.88 A; their cores 14.33 / 12.28 /
# 13.22 A, their edge shells 5.93 / 5.93 / 5.54 A, band z 12.5 / 11.2 / 15.0 against the data's own null (null_rms;
# 3.4 / 4.3 / 8.7 while the null's mean - unequal noise in the halves - was left in its rms); the same particles at
# lattice poses, no refinement: 11.46 A, core 9.05 / edge 11.46 A, not measured (the core's null 0.43 at 9 A, 3.5 x
# from the correction's gain 7 shells past k_r). Maps without an imprint -
# refinements of beta-galactosidase, HCN1 and our C3 membrane protein (automatic and focus masks) and coarser maps
# (tomography refinements, C6 at bin 2, initial models C3 / D2): no warning; small cores against their noise not
# measured; one focus mask on a detergent belt held off by condition 4 alone (core at the reported resolution: an imprint the reported number does not show
# is not flagged).
MASK_EDGE_MIN_A = 8.0       # the core: the tight mask's half-height region eroded by its own inner edge (0.5 -> 0.99,
MASK_EDGE_RES = 1.0         # measured) plus max(MASK_EDGE_MIN_A, MASK_EDGE_RES x the resolution); at 4 - 6 A (0.6 - 0.9
#                             x 7 A) past the edge the imprint reached into the core on that set, from 8 A on it did not
MASK_EDGE_SOFT_A = 5.0      # the core's cosine edge, centred on that depth
MASK_EDGE_MIN_SHARE = 0.02  # not measured: core weight below this share of the mask's ...
MASK_EDGE_MAX_NOISE = 0.15  # ... or the core's null FSC rms (null_rms: the data's own) above this at the finer crossing: one
#                             shell there cannot tell 0.143 from 0
MASK_EDGE_RATIO = 1.25      # warn: the edge shell's crossing finer than the core's by this factor (A / A; bad cases
#                             >= 2.07, refinements of ordered particles <= 0.95), and the core's crossing coarser than
#                             the reported one by it too (bad >= 1.64, the belt focus masks 1.09 / 0.87) ...
MASK_EDGE_SHELLS = 3        # ... and by at least this many Fourier shells ...
MASK_EDGE_Z = 3.0           # ... and the edge shell's FSC over the shells between the two crossings above the core's
MASK_EDGE_CORR = 2.0        # by this many standard errors (the difference per shell weighted by the inverse of both
#                             masks' null variance - null_rms: the data's own, the correction's gain included - the
#                             shells counted as MASK_EDGE_CORR to one independent sample: a mask couples neighbours)
MASK_EDGE_LEAKAGE = False   # the core / edge curves without abinitio.LEAK_TH's second correction: its "keep the lower
#                             value" past the unmasked FSC's 0.143 crossing held both curves at that crossing in the
#                             thinner masks (4 of 10 real refinements: core = edge = the unmasked number)
MASK_EDGE_ENV = "CELERIS_MASK_EDGE_CHECK"       # "0" / "off" / "no": report_halves skips the check
MASK_EDGE_NULL_HW = 3       # the null's rms per shell: its square smoothed over +-this many shells (one realisation)
MASK_EDGE_WHITE_PAIRS = 4  # white-noise pairs per mask for the floor and the shell coupling (white_null)
MASK_EDGE_GAIN_NOTE = 2.0   # a "not measured" reason names the correction's gain 1 / (1 - f_r) at least this large
MASK_EDGE_BYTES = 72        # mask_edge_device: the check on a GPU when it has room for this x n^3 bytes (the half maps,
#                             mask, core and shell, 20 n^3; corrected_masked_fscs' spectra and randomised maps, 48 n^3)


def mask_edge_on() -> bool:
    """The mask-edge check runs unless CELERIS_MASK_EDGE_CHECK is 0 / off / no / false."""
    return os.environ.get(MASK_EDGE_ENV, "1").strip().lower() not in ("0", "off", "no", "false")


def mask_edge_depth(res_a: float | None) -> float:
    """How far (A) past the tight mask's inner edge the core begins: max(MASK_EDGE_MIN_A, MASK_EDGE_RES x res_a)."""
    try:
        r = float(res_a)
    except (TypeError, ValueError):
        r = 0.0
    return max(MASK_EDGE_MIN_A, MASK_EDGE_RES * r if math.isfinite(r) and r > 0 else 0.0)


def core_shell_masks(tight, apix: float, depth_a: float, soft_a: float = MASK_EDGE_SOFT_A) -> tuple:
    """(core, shell, info) of a tight mask (n^3, 0..1). d = the distance (A) inside the mask's half-height surface
    (exact Euclidean distance on a grid of ~2 A voxels, as loose_mask, interpolated back); edge_in = how far inside it
    the mask reaches 0.99: twice the median of d over its 0.5 - 0.99 voxels (a cosine edge's inner half holds d evenly
    from 0 to edge_in; a median, as dips of the mask deep inside it - mask_tighten, a graded membrane - put a tail of
    such voxels far inside: the 95th percentile read 11.4 A on a membrane protein's auto mask whose edge is 5 A; 0 for
    a binary mask). core = a cosine
    step from 0 to 1 over soft_a centred at d = edge_in + depth_a, never above the mask; shell = mask - core (>= 0), so
    core + shell = mask. info: edge_in_a, depth_a (from the half-height surface), deepest_a (the deepest point of the
    mask), core_share (core weight / mask weight), core_box_share (core > 0.5, share of the box)."""
    from scipy import ndimage
    t = torch.as_tensor(tight).float().clamp(0, 1)
    n = t.shape[0]
    nb = min(n, max(32, int(math.ceil(n * apix / 2.0 / 2)) * 2))
    vox = n * apix / nb
    small = F.interpolate(t[None, None], size=(nb, nb, nb), mode="trilinear", align_corners=False)[0, 0] \
        if nb != n else t
    inside = small > 0.5
    info = dict(edge_in_a=0.0, depth_a=None, deepest_a=0.0, core_share=0.0, core_box_share=0.0)
    if not bool(inside.any()):
        z = torch.zeros_like(t)
        return z, t.clone(), info
    d2 = _distance_grid(inside)
    ramp = inside & (small < 0.99)
    if d2 is None:
        d = ndimage.distance_transform_edt(inside.cpu().numpy()) * vox
        samples = d[ramp.cpu().numpy()]
        deepest = float(d.max())
    else:
        samples = np.sqrt(d2[ramp].cpu().numpy().astype(np.float64)) * vox
        deepest = math.sqrt(int(d2.max())) * vox
    edge_in = 2.0 * float(np.median(samples)) if samples.size else 0.0
    at = edge_in + float(depth_a)
    start = at - soft_a / 2
    if d2 is None:
        c = torch.as_tensor(_cosine_edge(d, start, soft_a, -1), device=t.device)
    else:
        c = _edge_from_grid(d2, vox, start, soft_a, -1)
        del d2
    if nb != n:
        c = F.interpolate(c[None, None], size=(n, n, n), mode="trilinear", align_corners=False)[0, 0]
    core = torch.minimum(c.clamp_(0, 1), t)
    del c
    shell = (t - core).clamp_min_(0)
    tw = float(t.sum())
    info.update(edge_in_a=round(edge_in, 2), depth_a=round(at, 2), deepest_a=round(deepest, 2),
                core_share=round(float(core.sum()) / max(tw, 1e-9), 4),
                core_box_share=round(float((core > 0.5).float().mean()), 5))
    return core, shell, info


def mask_edge_device(n: int, dev) -> str:
    """Where mask_edge_check runs, decided before anything is put on a device: dev when it is a GPU with room for
    MASK_EDGE_BYTES n^3 (counting this process's cached, unallocated memory, as regularised_device), else the CPU."""
    return _diagnostic_device(n, dev, MASK_EDGE_BYTES)


def _local_spread(g: np.ndarray, halfwidth: int) -> np.ndarray:
    """The spread of a curve over +-halfwidth shells about its own mean there (sample variance, n - 1), divided by
    1 - rho^2 (rho = that local mean): a sample correlation about rho spreads by (1 - rho^2) / sqrt(n), the halves'
    own FSC (rho = 0) by 1 / sqrt(n)."""
    k = np.ones(2 * halfwidth + 1)
    cnt = np.convolve(np.ones_like(g), k, mode="same")
    s1, s2 = np.convolve(g, k, mode="same"), np.convolve(g ** 2, k, mode="same")
    rms = np.sqrt(np.clip((s2 - s1 ** 2 / cnt) / np.maximum(cnt - 1, 1), 0, None))
    return rms / (1 - np.clip(s1 / cnt, -0.9, 0.9) ** 2)


def _smooth(x: np.ndarray, halfwidth: int) -> np.ndarray:
    k = np.ones(2 * halfwidth + 1)
    return np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x), k, mode="same")


def null_rms(null: dict, white=None, halfwidth: int = MASK_EDGE_NULL_HW, gain: bool = True,
             coupling=None) -> np.ndarray:
    """The rms per shell of an FSC in a mask without common signal, as the corrected curve reads it: from
    corrected_masked_fscs' null (the FSC of the halves' difference against their sum in the mask: the data's own noise,
    symmetrised as the half maps are - a point group or helical screw holds each Fourier coefficient several times, so
    its spread is up to ~sqrt(|G|) above that of white noise), its spread over +-halfwidth shells about its own mean
    there (_local_spread). About its mean: with unequal noise power in the two halves (P1 != P2) the difference and the
    sum correlate, so the null has a mean (P1 - P2) / sqrt((P1 + P2)(P1 + P2 + 4 S)) that varies slowly with the shell -
    left in an rms about 0 it read 9 x the observed spread at noise 1.0 / 1.5; rescaling one half to
    equal noise power instead would rescale its signal too, which the difference then no longer cancels. coupling
    (white_null: per shell >= 1) puts back what the local mean takes away: a mask couples neighbouring shells (over
    ~ box / mask diameter shells), so part of the noise moves with the local mean - a small core in a C4 map read 0.49
    x the observed spread without it; point-group and helical operators keep |k|, so the coupling is
    the mask's alone and white noise in the same mask measures it. Never below `white` (white_null's rms: independent
    white noise in the same mask, a lower bound that steadies the single realisation); with gain, past k_r divided by
    1 - f_r: the correction (f - f_r) / (1 - f_r) scales the noise too."""
    g = np.nan_to_num(null["fsc"].detach().cpu().double().numpy())
    rms = _local_spread(g, halfwidth)
    if coupling is not None:
        rms = rms * np.asarray(coupling, np.float64)[:len(rms)]
    if white is not None:
        rms = np.maximum(rms, np.asarray(white, np.float64)[:len(rms)])
    if gain:
        rms = rms / null_gain(null)
    return rms


def null_gain(null: dict) -> np.ndarray:
    """1 - f_r past k_r (1 below it): what the correction (f - f_r) / (1 - f_r) divides a mask's noise by."""
    f_r = np.nan_to_num(null["f_r"].detach().cpu().double().numpy())
    out = np.ones(len(f_r))
    hi = np.arange(len(f_r)) > int(null["k_r"])
    out[hi] = np.clip(1 - f_r[hi], 1e-3, None)
    return out


def white_null(masks: list, n: int, dev, seed: int = 0, pairs: int = MASK_EDGE_WHITE_PAIRS,
               halfwidth: int = MASK_EDGE_NULL_HW) -> list:
    """Per mask, from the FSC of `pairs` pairs of independent white-noise maps both multiplied by the mask
    (corrected_masked_fsc's cached phase-noise volumes): rms = their rms about 0 per shell over +-halfwidth shells (the
    null of an FSC in that mask for maps without symmetry, a lower bound for symmetrised ones), and coupling = that rms
    over their _local_spread (the estimator null_rms applies to the data), both squared and averaged over +-2 halfwidth
    shells (it changes slowly with |k|; over +-halfwidth it varied 1.35 - 2.12 between neighbouring shells), never
    below 1: the share of the noise a local mean over +-halfwidth shells takes away, which depends on the mask alone."""
    from .abinitio import _fsc_plan, _fsc_spectra, _noise_on, _fsc_noise
    shells = None
    noise = _fsc_noise((n, n, n), seed, 2 * pairs, dev)
    out = []
    for mk in masks:
        sq, sp = 0.0, 0.0
        for p in range(pairs):
            a, b = (_noise_on(noise[2 * p + j], dev) * mk for j in (0, 1))
            if shells is None:
                shells = _fsc_plan(a, b)[:2]
            f = _fsc_spectra(torch.fft.rfftn(a), torch.fft.rfftn(b), *shells).cpu().double().numpy()
            sq = sq + f ** 2
            sp = sp + _local_spread(f, halfwidth) ** 2
            del a, b
        about0 = np.sqrt(_smooth(sq / pairs, halfwidth))
        wide = 2 * halfwidth          # (the coupling changes slowly with |k|: its ratio over a wider window, steadier)
        ratio = np.sqrt(_smooth(sq / pairs, wide) / np.maximum(_smooth(sp / pairs, wide), 1e-18))
        out.append(dict(rms=about0, coupling=np.maximum(ratio, 1.0)))
    return out


def masked_noise_rms(masks: list, n: int, dev, seed: int = 0, pairs: int = 2, halfwidth: int = 2) -> list:
    """Per mask, the rms per shell of the FSC of two independent white-noise maps both multiplied by the mask, over
    `pairs` pairs and +-halfwidth neighbouring shells (white_null's rms)."""
    return [w["rms"] for w in white_null(masks, n, dev, seed, pairs, halfwidth)]


def mask_edge_check(h1, h2, tight, apix: float, res_a: float | None = None, k_end: int | None = None, device=None,
                    depth_a: float | None = None, *, _finite_halves=False) -> dict:
    """The corrected FSC (abinitio.corrected_masked_fscs: corrected_masked_fsc's draws and leakage correction, bridge
    rule 1, never the unmasked fallback of rule 2) in the core of the tight mask and in its edge shell
    (core_shell_masks; depth max(MASK_EDGE_MIN_A, MASK_EDGE_RES x res_a) unless depth_a), and their reading.
    Returns {curves: {core, edge_shell} (numpy, NaN past k_end), record}. record: measured (bool), reason (when not),
    resolution_core_a / _interp_a, resolution_edge_a / _interp_a, ratio (core / edge), shells_apart, core_noise_rms (at
    the finer crossing), band_a / band_difference / band_z (the edge shell's FSC minus the core's over the shells
    between the two crossings, weighted by the inverse of their null variance - null_rms - and that in standard
    errors), warn (bool), the masks' info (depth_a, edge_in_a, deepest_a, core_share, core_box_share), bridge (each
    curve's bridge decision), device, seconds.
    warn: the core crosses 0.143 at least MASK_EDGE_RATIO coarser and MASK_EDGE_SHELLS shells before the edge shell,
    the band difference stands MASK_EDGE_Z standard errors, and the core's crossing is MASK_EDGE_RATIO coarser than
    res_a (the reported resolution) too - a focus mask whose edge crosses better-ordered density next to the region
    (LocalRefine) reads a finer edge shell, but the core's number is then the reported one, and it does not warn."""
    import time
    from .abinitio import corrected_masked_fscs
    from .maputil import fsc_crossing, resolution_interpolated
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else (h1.device if torch.is_tensor(h1) else torch.device("cpu"))

    a, b, m = _diagnostic_inputs(h1, h2, tight, dev, _finite_halves)
    n = int(a.shape[0])
    box_a = n * apix
    k_end = content_shell(a, b) if k_end is None else int(k_end)
    depth = mask_edge_depth(res_a) if depth_a is None else float(depth_a)
    core, shell, info = core_shell_masks(m, apix, depth)
    del m
    rec = dict(info, core_from_a=round(depth, 2), soft_a=MASK_EDGE_SOFT_A, measured=False, warn=False)
    curves = {}
    if info["core_share"] < MASK_EDGE_MIN_SHARE or info["core_box_share"] <= 0:
        rec["reason"] = (f"the mask is too thin for a core: its deepest point is {info['deepest_a']:.1f} A inside its "
                         f"half-height surface, the core would begin {info['depth_a'] or depth:.1f} A inside it "
                         f"(core weight {info['core_share']:.1%} of the mask's, at least {MASK_EDGE_MIN_SHARE:.0%} "
                         f"needed)")
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        del a, b, core, shell
        return dict(curves=curves, record=rec)
    infos, nulls = [], []
    fc, fs = corrected_masked_fscs(a, b, [core, shell], infos=infos, leakage=MASK_EDGE_LEAKAGE, nulls=nulls)
    del a, b
    nd = nulls[0]["fsc"].device                         # (corrected_masked_fscs may have moved to the CPU itself)
    white = white_null([core.to(nd), shell.to(nd)], n, nd)
    noise_c, noise_s = (null_rms(x, w["rms"], coupling=w["coupling"]) for x, w in zip(nulls, white))
    floor_c, floor_s = (null_rms(x, None, coupling=w["coupling"], gain=False) < w["rms"][:len(x["fsc"])]
                        for x, w in zip(nulls, white))     # (shells where the white-noise floor sets the null)
    div_c = null_gain(nulls[0])
    k_r = int(nulls[0]["k_r"])
    del nulls, white
    for key, f in (("core", fc), ("edge_shell", fs)):
        v = f.detach().float().cpu().numpy().astype(np.float64)
        v[k_end + 1:] = np.nan
        curves[key] = v
    rc, rs = _res(curves["core"], box_a), _res(curves["edge_shell"], box_a)
    kc, ks = box_a / rc, box_a / rs
    k_fine = int(round(max(kc, ks)))
    nz = float(noise_c[min(k_fine, len(noise_c) - 1)])
    rec["core_noise_floor"] = bool(floor_c[min(k_fine, len(floor_c) - 1)])   # (set by the white-noise floor)
    rec.update(resolution_core_a=rc, resolution_core_interp_a=round(float(resolution_interpolated(curves["core"], box_a)), 3),
               resolution_edge_a=rs, resolution_edge_interp_a=round(float(resolution_interpolated(curves["edge_shell"],
                                                                                                  box_a)), 3),
               ratio=round(rc / rs, 3), shells_apart=int(round(ks - kc)), core_noise_rms=round(nz, 4),
               bridge=[{k: v for k, v in i.items() if k in ("rule", "k_r", "span", "status", "leak_k", "leak_shells")}
                       for i in infos], device=str(dev))
    band = np.arange(int(round(kc)) + 1, int(round(ks)) + 1)          # core below 0.143, edge shell at or above it
    band = band[(band < len(noise_c)) & np.isfinite(curves["core"][band]) & np.isfinite(curves["edge_shell"][band])]
    if len(band):
        var = np.maximum(noise_c[band] ** 2 + noise_s[band] ** 2, 1e-12)   # (inverse-variance weights: shells just
        w = 1.0 / var                                                         # past k_r, f_r near 1, count little)
        diff = float(np.sum(w * (curves["edge_shell"][band] - curves["core"][band])) / np.sum(w))
        err = float(np.sqrt(MASK_EDGE_CORR / np.sum(w)))
        rec.update(band_a=[round(box_a / band[0], 2), round(box_a / band[-1], 2)], band_difference=round(diff, 4),
                   band_z=round(diff / max(err, 1e-9), 2),
                   band_floor=round(float(np.mean(floor_c[band] | floor_s[band])), 2))   # (share of the band's
        #                                                   shells whose null the white-noise floor set, either mask)
    gain = 1.0 / float(div_c[min(k_fine, len(div_c) - 1)])
    rec["core_noise_gain"] = round(gain, 2)
    if nz > MASK_EDGE_MAX_NOISE:
        noise = (f"the half maps' own noise reads an FSC rms of {nz:.2f} in the core at "
                 f"{box_a / max(k_fine, 1):.2f} A (at most {MASK_EDGE_MAX_NOISE:g})")
        if gain >= MASK_EDGE_GAIN_NOTE and nz / gain <= MASK_EDGE_MAX_NOISE:     # the correction's gain is the cause
            past = k_fine - k_r
            rec["reason"] = (f"the crossing sits too close to the mask correction's randomisation shell to measure: it "
                             f"lies {past} shell{'s' if past != 1 else ''} past the shell where phase randomisation "
                             f"starts ({box_a / max(k_r, 1):.1f} A), where the correction (f - f_r) / (1 - f_r) "
                             f"multiplies the noise by {gain:.1f}, so {noise}")
        else:
            rec["reason"] = f"the core is too small to measure an FSC there: {noise}"
            if gain >= MASK_EDGE_GAIN_NOTE:
                rec["reason"] += (f"; the crossing also lies {k_fine - k_r} shell{'s' if k_fine - k_r != 1 else ''} "
                                  f"past the shell where phase randomisation starts, where the correction multiplies "
                                  f"the noise by {gain:.1f}")
    else:
        rec["measured"] = True
        rep_a = float(res_a) if res_a is not None and res_a == res_a and float(res_a) > 0 else rs
        rec["resolution_reported_a"] = round(rep_a, 3)
        rec["warn"] = bool(rc >= MASK_EDGE_RATIO * rs and ks - kc >= MASK_EDGE_SHELLS
                           and rec.get("band_z", 0) >= MASK_EDGE_Z and rc >= MASK_EDGE_RATIO * rep_a)
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    del core, shell
    return dict(curves=curves, record=rec)


def mask_edge_warning(rec: dict | None) -> str | None:
    """The warning of a mask-edge record that warns, else None."""
    if not rec or not rec.get("warn"):
        return None
    return (f"mask-edge check: the corrected FSC in the edge shell of the mask crosses 0.143 at "
            f"{rec['resolution_edge_a']:.2f} A, in its core (from {rec['depth_a']:.0f} A inside the mask's half-height "
            f"surface) at {rec['resolution_core_a']:.2f} A ({rec['shells_apart']} shells coarser): the resolution comes "
            "from the mask's edge, where both half maps can carry the same imprint of the mask (each half set's noise "
            "aligned to the edge of a masked reference), which the phase-randomisation correction does not remove - "
            "read the core's number, and compare with a refinement in a looser mask or one at sites without particles")


def _mask_edge_entry(h1, h2, tight, apix: float, res_a, dev, k_last: int, prefix: str = "", log=print):
    """report_halves' mask-edge check (mask_edge_check) on dev when it has room for it (mask_edge_device, decided
    before anything is allocated; again on the CPU after an out-of-memory error), None when it fails (a diagnostic: never fails
    the job)."""
    dv = mask_edge_device(int(h1.shape[0]), dev)

    def measure(d: torch.device | str) -> dict:
        return mask_edge_check(h1, h2, tight, apix, res_a=res_a, k_end=k_last, device=d, _finite_halves=True)

    try:
        out, _ = _with_cpu_retry(measure, dv, log, f"[fsc] {prefix or 'map'}", "edge_on")
    except Exception as e:
        log(f"[fsc] {prefix or 'map'}: mask-edge check skipped ({e!r})")
        return None
    r = out["record"]
    if r.get("measured"):
        log(f"[fsc] {prefix or 'map'}: mask-edge check: core (from {r['depth_a']:.1f} A inside the mask's half-height "
            f"surface, {r['core_share']:.0%} of its weight) {r['resolution_core_a']:.2f} A, edge shell "
            f"{r['resolution_edge_a']:.2f} A" + (" - WARNING: the resolution comes from the mask's edge" if r["warn"]
                                                 else "") + f" ({r['seconds']:.1f} s)")
    else:
        log(f"[fsc] {prefix or 'map'}: mask-edge check not measured: {r.get('reason')}")
    return out


CV_NOISE_Z = 3.0        # directional_cross_validated: a cone holds a value only while its input FSC stands this many
#                         cone_noise sd (and 0.02) clear, up to the first shell where it does not


def directional_cross_validated(out, u1, u2, a1, a2, mask, apix: float, title: str = "", device=None,
                                log=print) -> dict:
    """DensityModify's directional FSC: the modified halves U1, U2 share what the prior makes of the common signal
    (their own FSC is optimistic), so per cone and shell the cross-validated FSC(U1, A2) FSC(U2, A1) / FSC(A1, A2)
    against the untouched input halves A1, A2 (denmod.py's global formula, cone by cone).

    The ratio is a measurement only while the cone's input FSC f12 stands clear of its noise: a cone is measured up to
    the first shell where f12 <= max(0.02, CV_NOISE_Z x diagnostics.cone_noise) (inner shells of < 20 voxels a cone
    always count). Past that shell the cone holds no value (`cone_limit` -> diagnostics.directional_numbers marks the
    shells unmeasured; fsc_per_cone null there; the figure draws each cone over its measured shells only), and a cone
    whose cross-validated curve has not crossed 0.143 by then has no crossing of its own (censored, not measured).
    Where DensityModify helps, its crossing lies past the input's, so most cones are often censored: with fewer than
    diagnostics.MEASURED_MIN of them crossing inside their range the set is "not measured" (no cFAR, sphericity or
    anisotropy) and the input halves' own directional FSC (corrected, as a refinement's) carries the anisotropy. The
    global curve keeps denmod's per-shell rule (the input FSC where it is < 0.02), so it matches the headline.
    -> fsc_directional.* (cross-validated, with cones_measured_to_a = the median limit, the note and the input's
    numbers in the json). Returns {directional_fsc, directional_fsc_input, warnings}."""
    from . import diagnostics as dg
    n = int(np.asarray(a1).shape[0])
    dv = directional_device(n, device)
    # (uncorrected: the ratio d1 d2 / d12 cancels the mask's own correlation to first order)
    d12 = dg.directional_fsc_3d(a1, a2, apix, mask, device=dv, correct=False)
    d1 = dg.directional_fsc_3d(u1, a2, apix, mask, device=dv, correct=False)
    d2 = dg.directional_fsc_3d(u2, a1, apix, mask, device=dv, correct=False)
    # the input halves' own directional FSC, corrected for the mask as a refinement's (their anisotropy)
    dinp = dg.directional_fsc_3d(a1, a2, apix, mask, device=dv)

    f12 = np.asarray(d12["fsc"], np.float64)
    gcv = np.asarray(d1["fsc_global"], np.float64) * np.asarray(d2["fsc_global"], np.float64)
    g12 = np.asarray(d12["fsc_global"], np.float64)
    gcv = np.where(g12 > 0.02, np.clip(gcv / np.maximum(g12, 1e-3), -1, 1), g12)    # denmod.cross_validated's rule
    ratio = np.clip(np.asarray(d1["fsc"], np.float64) * np.asarray(d2["fsc"], np.float64) / np.maximum(f12, 1e-3), -1, 1)
    sd = dg.cone_noise(d12)
    ok = f12 > np.maximum(0.02, CV_NOISE_Z * sd if sd is not None else 0.0)
    cnt = d12.get("counts")
    if cnt is not None:
        ok |= np.asarray(cnt) < 20
    ok[:, 0] = True
    limit = np.logical_and.accumulate(ok, axis=-1).sum(-1) - 1                     # last measured shell per cone
    nsh = f12.shape[1]
    curves = np.where(np.arange(nsh)[None] <= limit[:, None], ratio, 0.0).astype(np.float32)
    curves[:, 0] = 1.0
    gcv[0] = 1.0
    d = dict(directions=d12["directions"], fsc=curves, fsc_global=gcv, shells=d12["shells"], box_a=d12["box_a"],
             apix=apix, half_angle_deg=d12["half_angle_deg"], counts=cnt, mask_share=d12.get("mask_share"),
             cone_limit=limit)                                     # (uncorrected: no f_r in the noise model)
    dg.directional_numbers(d)
    measured_to_a = round(float(d12["box_a"] / max(float(np.median(limit)), 1.0)), 3)
    crossed = np.asarray(d["cone_crossed"], bool)
    t0 = min(d["res_a"])
    g_res = float(d["global_res_a"][t0])
    inp = {k: v for k, v in dg.directional_summary(dinp).items()
           if k not in ("directions", "res_a_per_cone", "cone_measured")}
    inp["corrected"] = bool(dinp.get("corrected"))   # (True here; older summaries: uncorrected numbers)
    if d["status"] == "not measured":
        d["unmeasured_why"] = (
            f"{dg.NOTE}cross-validated directional FSC not measured: a cone's cross-validated value holds only while its "
            f"input halves' FSC stands clear of noise, which ends at {measured_to_a:.2f} A (median over the cones), and "
            f"{int(crossed.sum())} of {len(crossed)} cones cross 0.143 before that (global {g_res:.2f} A). The input "
            "halves' directional FSC carries the anisotropy" + (
                f" (sphericity {inp['sphericity'][str(t0)]:.3f}, cFAR {inp['cfar']:.2f})" if inp.get("cfar") is not None
                else " (not measured either)"))
        d["unmeasured_label"] = f"not measured:\ncones measured\nonly to {measured_to_a:.2f} Å"
    note = (d.get("unmeasured_why", "")[len(dg.NOTE):] if d["status"] == "not measured" else
            f"each cone is measured while its input halves' FSC stands clear of noise, to {measured_to_a:.2f} A "
            f"(median over the cones); {int(crossed.sum())} of {len(crossed)} cones cross 0.143 inside that range "
            "and set the numbers, the others have no crossing of their own")
    extra = dict(cross_validated=True, cones_measured_to_a=measured_to_a, note=note,
                 cone_limit_a=np.round(d12["box_a"] / np.maximum(limit, 1), 3).tolist(),
                 input={k: inp.get(k) for k in ("status", "sphericity", "cfar", "anisotropy", "min_res_a",
                                               "median_res_a", "max_res_a", "global_res_a", "corrected",
                                               "nyquist_cones", "cones_measured")})
    after = dg.write_directional(out, d, title + f" · cross-validated, cones measured to {measured_to_a:.2f} Å",
                                 log=log, extra=extra)
    log(f"[3dfsc] cross-validated cones measured to {measured_to_a} A (median); {int(crossed.sum())} of "
        f"{len(crossed)} cross 0.143 inside it: {d['status']}")
    return dict(directional_fsc=after, directional_fsc_input=inp, warnings=list(after.get("warnings", [])))


def mask_edge_digest(me: dict | None) -> dict:
    """A class / body row's entries of a mask-edge record (class_numbers; jobs.write_class_fsc for the tomography
    classes): resolution_mask_core_a / _edge_a when measured, and mask_edge = measured / warn / reason / ratio /
    shells_apart / the two resolutions (validation.mask_edge_notes and the page read them per row)."""
    if not me:
        return {}
    out = {f"resolution_mask_{k}_a": me[f"resolution_{k}_a"] for k in ("core", "edge")
           if me.get("measured") and me.get(f"resolution_{k}_a") is not None}
    out["mask_edge"] = {k: me.get(k) for k in ("measured", "warn", "reason", "ratio", "shells_apart",
                                               "resolution_core_a", "resolution_edge_a", "band_z", "band_floor")
                        if k in me}
    return out


def class_numbers(rep: dict) -> dict:
    """The per-class entries of a class table row from report_halves' result."""
    out = {k: rep[k] for k in ("resolution_unmasked_a", "resolution_spherical_a", "resolution_loose_a",
                               "resolution_tight_a", "resolution_regularised_a", "resolution_mask_core_a",
                               "resolution_mask_edge_a") if k in rep}
    out.update({k: v for k, v in mask_edge_digest(rep.get("mask_edge")).items() if k == "mask_edge"})
    d = rep.get("directional_fsc") or {}
    if d:
        t0 = min(d.get("sphericity", {"0.143": None}), key=float)
        out.update(sphericity=d["sphericity"].get(t0), cfar=d.get("cfar"),
                   directional_res_a=[d.get("min_res_a"), d.get("max_res_a")])
    be = rep.get("band_edge")
    if be:                                  # (validation.attach_classes reads it per class)
        out["band_edge"] = {k: be.get(k) for k in ("reported_shell", "crossing_shell", "crossing_a", "censored",
                                                   "bound_shell", "crossing_robust_shell", "bridged") if k in be}
    return out
