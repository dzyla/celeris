# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Does a 3D map explain the 2D class averages it was made from? A check on a finished InitialModel / Refine3D that
turns a wrong map into a warning.

A gold-standard FSC measures how well the two half maps agree, not whether the map is right: on the EMPIAR panel
four ab initio maps were wrong (map-model FSC 0.5 23 - 77 A) while their refinements read 3.0 -
13 A with a clean half-set split. The 2D class averages are independent evidence the 3D job did not fit: each class is
a view of the particle, so a right map has a projection that looks like every centred class, and a wrong map - a
blob, a shell of the wrong shape - leaves classes unexplained.

The measure: every class average against the map's projections over the sphere (classviews.match: in-plane angle and
shift searched, normalised correlation of low-passed, masked images), and the same for the map's spherical average
(rotationally averaged about its centre: the same size and radial profile, no 3D information). gain = cc(map) -
cc(spherical average): what the map's 3D structure explains beyond its size and radial profile. On low-passed images
both are close to 1 for any compact map, so the warning is judged on cc_nonradial: classes and projections less
their rotational averages (classviews.match nonradial), the part of a class a ball cannot match. Summary
`class_check` per job; a warning when the classes the job used, weighted by particles, fall below `CC_MIN`, or when
`POOR_SHARE` of their particles are in classes below `CC_POOR`; a Refine3D map (refined=True; helical and region
refinements have no class check) already at `POOR_SHARE_REFINED`, or when one kept class holding the refinement's own
particles matches no projection (plain cc below `CC_CLASS_MIN`).

When the comparison is not measurable it abstains: no wrong-map warning, but a note (diagnostics.NOTE, shown at
lower severity: "the class check could not judge this map ..."; class_check `measurable` false, `not_measurable` the
text). The angular part of a class is the particle's angular structure plus what is not the particle's (neighbours
in the box, noise, an offset centre). If the map is right, the particle's part carries the share of the class's power
that the matched projection's angular part carries of its own (ang_proj), so the best a right map can reach is about
cc_expected = sqrt(ang_proj / ang_class) (capped at 1; ang_class: the class's angular share; featureless classes,
ang_class below classviews.ANGULAR_FLOOR^2, are left out of the mean). When the classes, weighted by particles, could
not reach CC_MIN even against a right map, a low reading says nothing about the map. This is the near-spherical case:
the right O-symmetric maps of EMPIAR-10216 / 13508 (shells of ~130 A) have projections whose angular part is ~2 % of
their power, while their Live classes, crowded with neighbours, carry 30 - 40 %. It is not specific to right maps: a
wrong map with little angular structure lowers its own bar too, hence the note. A map whose projections stand less
than their floor above it (ball_like; ang_floor: the share in the projections of the map's own spherical average,
what the grid and the projector leave in images of a radial map: 0.8 - 1.3 % on 32-voxel synthetic maps, 0.05 - 0.43
% on the 84 maps of a wrong-map study, whose projections all stand >= 1.56 % above it) is still judged, as a ball:
then the classes' shapes are what the map lacks.

    from celeris import mapcheck
    out = mapcheck.explain_classes(vol, apix, class_images, class_apix, particles, kept)    # arrays
    out = mapcheck.explain_kept(vol, apix, class_images, class_apix, particles, kept)       # the kept classes only
    out = mapcheck.for_job(project, job, vol, apix, log=print)                               # a job's lineage (kept only)
"""
from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import torch

LOWPASS_A = 18.0          # class and projection images are compared low-passed to this (A) or the classes' grid
CC_MIN = 0.6              # warning: the used classes' particle-weighted angular cc (cc_nonradial) below this. EMPIAR
                          # panel, 87 scored maps (scripts/mapcheck_eval.py: the panel's maps and initialmodel_diag's
                          # variants on 7 entries, each against the default route's Class2D and its Select): maps with
                          # map-model FSC 0.5 < 10 A read 0.62 - 0.94 (44), wrong ones (> 20 A) 0.47 - 0.81 (36); below
                          # 0.6: 14 of 36 wrong maps and none of the right ones (0.62: 19 and 1, 0.65: 26 and 2). On
                          # one data set the right map reads higher than a wrong one on 10216 / 10028, not on 10345 /
                          # 10444. A view-coverage test (Fourier space sampled by the classes' matched views)
                          # separated nothing: dropped
CC_POOR = 0.4             # ... or POOR_SHARE of their particles in classes whose angular cc is below CC_POOR
POOR_SHARE = 0.3
POOR_SHARE_REFINED = 0.10 # a refinement's map (verdict refined=True): this share already, or one kept class with
CC_CLASS_MIN = 0.4        # particles whose plain cc is below CC_CLASS_MIN. Measurable checks of refinements with a
                          # map-model score (Live / panel sessions, supported and hand routes; correct = map-model
                          # FSC 0.5 <= 2 x reported and <= 8 A, wrong > 12 A; record retired: no rerun script):
                          # 0 of 13 correct (6 entries) flagged, largest correct poor share 0.055, lowest correct
                          # class cc 0.656; 8 of 9 wrong maps reporting <= 5 A flagged, all eight on one entry (Live
                          # sessions of a 52 kDa particle whose 2D kept junk: 2.8 - 3.0 A reported, 12.1 - 23 A against
                          # the model); the ninth (another entry) reads clean; 20 of 40 wrong maps at any resolution.
                          # At 0.3 none of the eight was flagged. Thirteen correct refinements bound the false-alarm
                          # rate loosely (up to ~21 % at 95 %). No population floor: a class holding a few of the
                          # refinement's particles (junk classes of a Refine3D on unselected particles) can raise it;
                          # the record keeps each refinement's lowest class cc but not that class's population, so a
                          # floor that keeps the counts above needs the checks run again on those refinements
MAX_BOX = 128             # the map is compared on the classes' grid, Fourier-cropped to at most this box
OUTSIDE_NOTE = 0.3        # the warning names the crowded classes and says the check cannot decide when this share of the
                          # kept classes' angular structure
                          # lies outside the particle's radius (particle_radius_px: neighbouring particles in the boxes).
                          # It does not separate right from wrong maps, so it never changes the verdict. Live sessions
                          # (outside share / angular cc / map-model FSC 0.5): right maps 10216 (an
                          # apoferritin) 0.45 / 0.43 / 2.06 A and 13508 0.31 / 0.56 / 1.68 A both warn; wrong maps
                          # 10671 0.11 / 0.81 / 30 A and 10345 0.19 / 0.90 / 16 A do not (their ab initio maps reproduce
                          # the 2D classes they were made from). Panel classes (config diameter as radius): wrong maps
                          # 10345 / 10444 0.50 / 0.42, right 10025 / 10028 / 10097 / 10216 0.19 / 0.02 / 0.04 / 0.20


def spherical_average(v: torch.Tensor) -> torch.Tensor:
    """The map averaged over rotations about its centre (voxel n // 2): a function of the radius only."""
    profile, bins = _radial_profile(v)
    return profile[bins].reshape(v.shape)


def _radial_profile(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean density in each rounded shell and the shell index of each voxel."""
    b = v.shape[0]
    c = torch.arange(b, device=v.device, dtype=torch.float32) - b // 2
    r = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    ri = r.round().long().reshape(-1)
    del r
    s = torch.zeros(int(ri.max()) + 1, device=v.device).index_add_(0, ri, v.reshape(-1).float())
    n = torch.zeros_like(s).index_add_(0, ri, torch.ones_like(v.reshape(-1), dtype=torch.float32))
    return s / n.clamp_min(1), ri


def _mapped_map(path: str | Path) -> tuple | None:
    """Borrow a finished job's native FP32 map. Private pages keep the file immutable."""
    import mrcfile
    from . import pathmap
    from .maputil import mrc_axes

    try:
        name = pathmap.native(path)
        with mrcfile.mmap(name, permissive=True) as f:
            v = f.data
            if (isinstance(v, np.memmap) and v.dtype == np.float32 and v.ndim == 3
                    and mrc_axes(f.header) == (1, 2, 3) and v.flags.c_contiguous):
                # PyTorch needs a writable buffer. Only pages written by the
                # caller would be copied. The Fourier crop just reads them.
                return np.memmap(name, mode="c", dtype=v.dtype, offset=v.offset, shape=v.shape), float(f.voxel_size.x)
    except (OSError, ValueError, OverflowError):
        pass
    return None


def _crop_grid(vol: np.ndarray, b: int, dev: torch.device | str) -> torch.Tensor:
    """Centre-preserving Fourier crop. Only the b by b low band survives each XY transform."""
    from .voltools import _resize_axis
    n = len(vol)
    planes = torch.empty((n, b, b), dtype=torch.complex64, device=dev)
    depth = max(1, min(32, (8 << 20) // (n * n)))
    for i in range(0, n, depth):
        slab = torch.as_tensor(vol[i:i + depth], device=dev)
        xy = torch.fft.fft2(torch.fft.ifftshift(slab, dim=(-2, -1)))
        planes[i:i + depth] = _resize_axis(_resize_axis(xy, b, 1), b, 2)
        del xy, slab
    z = torch.fft.fft(torch.fft.ifftshift(planes, dim=0), dim=0)
    del planes
    spectrum = _resize_axis(z, b, 0)
    return torch.fft.fftshift(torch.fft.ifftn(spectrum).real) * (b / n) ** 3


def _report_grid(vol: np.ndarray, apix: float, b: int, capix: float, dev: torch.device | str) -> tuple | None:
    """Use cuFFT for the final diagnostic only, never for initial-model selection."""
    from . import gpu
    from .engine import gpu_free
    n = len(vol)
    # Match voltools.resample's first, unpadded candidate. Other pixel
    # ratios can require padding with the edge density or re-windowing.
    if (isinstance(vol, np.ndarray) and vol.shape == (n,) * 3 and vol.dtype == np.float32
            and vol.flags.c_contiguous and vol.flags.writeable and 2 <= b <= MAX_BOX and n >= 2 * b
            and abs(n * apix / b / capix - 1) < 1e-4 and round(n * (apix / capix)) == b
            and not torch.are_deterministic_algorithms_enabled()):
        arch = gpu.nvidia_arch(dev)
        if arch and arch[1] >= (8, 0) and gpu_free(dev) > (512 << 20) + 32 * n * b * b:
            try:
                return _crop_grid(vol, b, dev), float(capix)
            except gpu.OutOfMemoryError:
                pass
            gpu.release_after_oom()
    return _grid(vol, apix, b, capix, dev)


def _grid(vol, apix: float, b: int, capix: float, dev) -> tuple[torch.Tensor, float]:
    """The map on the classes' grid (b px at capix), Fourier-cropped to at most MAX_BOX (classes alike: (vol, apix))."""
    from .jobs import map_to_box
    v = map_to_box(np.asarray(vol, np.float32), float(apix), b, float(capix)).to(dev)
    return v, float(capix)


def explain_classes(vol, apix: float, classes, capix: float, particles=None, kept=None, lowpass_a: float = LOWPASS_A,
                    dev=None, step_deg: float = 5.0, psi_step_deg: float = 6.0, sym: str = "C1",
                    *, _report=False) -> dict:
    """Every class average (K, bc, bc at capix) against the projections of the map (b^3 at apix) and of its spherical
    average. particles: per class (weights); kept: per class bool (the classes the job used; None: all). Returns
    cc, cc_sphere, gain, cc_nonradial (per class), and over the kept classes weighted by particles: gain, cc, cc_sphere,
    cc_nonradial, poor_share_nonradial (share of particles in classes with cc_nonradial < CC_POOR)."""
    from . import classviews, gpu
    from .engine import ft_resize
    dev = torch.device(dev or gpu.default())
    C = torch.as_tensor(np.asarray(classes, np.float32))
    K, bc = C.shape[0], C.shape[-1]
    cap = float(capix)
    if bc > MAX_BOX:                                   # (the comparison is at lowpass_a: a coarser grid loses nothing)
        nb = MAX_BOX
        C = torch.fft.irfft2(ft_resize(torch.fft.rfft2(C), nb), s=(nb, nb))
        cap, bc = cap * bc / nb, nb
    lp = max(float(lowpass_a), 2.5 * cap)
    v, _ = (_report_grid if _report else _grid)(vol, apix, bc, cap, dev)
    C = C.to(dev)
    m1 = classviews.match(v, cap, C, cap, step_deg=step_deg, psi_step_deg=psi_step_deg,
                          lowpass_a=lp, dev=dev, _report=_report)
    profile, bins = _radial_profile(v)
    sv = profile[bins].reshape(v.shape)
    del bins
    m0 = classviews.match(sv, cap, C, cap, step_deg=90.0, psi_step_deg=360.0, lowpass_a=lp, dev=dev)
    floor = float(np.median(classviews.angular_shares(sv, cap, lowpass_a=lp, dev=dev)))
    del sv
    m2 = classviews.match(v, cap, C, cap, step_deg=step_deg, psi_step_deg=psi_step_deg,
                          lowpass_a=lp, dev=dev, nonradial=True, _report=_report)
    cc, cc0, ccn = m1["cc"], m0["cc"], m2["cc"]
    exp_ = expected_cc(m2["ang_proj"], m2["ang_class"])
    r_px = _profile_radius(profile, bc)
    out_sh = outside_share(C, r_px, cap, lp)
    out = dict(cc=np.round(cc, 4).tolist(), cc_sphere=np.round(cc0, 4).tolist(), gain=np.round(cc - cc0, 4).tolist(),
               cc_nonradial=np.round(ccn, 4).tolist(), cc_expected=np.round(exp_, 4).tolist(),
               ang_class=np.round(m2["ang_class"], 5).tolist(), ang_proj=np.round(m2["ang_proj"], 5).tolist(),
               ang_proj_median=round(float(m2["ang_proj_median"]), 5), ang_floor=round(floor, 5), lowpass_a=round(lp, 1), apix=round(cap, 3),
               outside=np.round(out_sh, 4).tolist(), radius_a=round(r_px * cap, 1),
               rot=np.round(np.asarray(m1["rot"], np.float64), 1).tolist(),
               tilt=np.round(np.asarray(m1["tilt"], np.float64), 1).tolist(), sym=str(sym or "C1"))
    return summarise(out, particles, kept)


def expected_cc(ang_proj, ang_class) -> np.ndarray:
    """Per class, the angular cc a right map could be expected to reach: sqrt(ang_proj / ang_class), capped at 1 - the
    class's angular part is the particle's (which, the map being right, carries the share ang_proj of the class's
    power, as it does of the matched projection's) plus what no map explains (neighbours, noise, an offset centre). A
    class without angular structure (below classviews.ANGULAR_FLOOR) has nothing to compare: 0. On the wrong-map
    study's right maps the observed cc is close to it or above it (the search over views, angles and shifts adds a
    little: per class median +0.08, correlation 0.83 over the 38 right maps' classes): a clean apoferritin class of the
    Live EMPIAR-10216 run 0.84 against 0.83 expected, its crowded ones 0.13 - 0.39 against 0.19 - 0.35."""
    from .classviews import ANGULAR_FLOOR
    p = np.asarray(ang_proj, np.float64)
    c = np.asarray(ang_class, np.float64)
    e = np.sqrt(np.clip(p / np.maximum(c, 1e-12), 0.0, 1.0))
    return np.where(c >= ANGULAR_FLOOR ** 2, e, 0.0)


def particle_radius_px(v: torch.Tensor, frac: float = 0.02) -> float:
    """The particle's radius (px, about voxel n // 2): the last radius where the map's radial mean stands above the
    box corners' level by `frac` of its peak height. (A mass radius of the positive density reads the noise of an
    unmasked map: 151 A for EMPIAR-10216's apoferritin, 65 A by this rule.)"""
    profile, _ = _radial_profile(v)
    return _profile_radius(profile, v.shape[0], frac)


def _profile_radius(m: torch.Tensor, b: int, frac: float = 0.02) -> float:
    bg = float(m[int(0.45 * b):].median())
    h = m[: b // 2] - bg
    top = float(h.max())
    if not top > 0:
        return 0.45 * b
    above = torch.nonzero(h > frac * top).reshape(-1)
    return float(above.max()) + 1.0


def outside_share(C: torch.Tensor, r_px: float, apix: float, lowpass_a: float, margin: float = 1.1) -> np.ndarray:
    """Per class image (K, b, b): the share of its angular structure (the image less its rotational average,
    low-passed to lowpass_a, inside the comparison circle 0.45 b) that lies beyond margin x r_px - other particles
    in the box, which no projection of the map explains, right or wrong."""
    from . import classviews
    K, b = C.shape[0], C.shape[-1]
    y = classviews._without_radial(classviews._prepare(C.float(), b, apix, lowpass_a, 0.45))
    c = torch.arange(b, device=C.device, dtype=torch.float32) - b // 2
    r = torch.sqrt(c[:, None] ** 2 + c[None] ** 2)
    p = y * y
    tot = p.sum((-1, -2)).clamp_min(1e-12)
    return (p * (r > margin * r_px)).sum((-1, -2)).div(tot).cpu().numpy().astype(np.float64)


def explain_kept(vol, apix: float, classes, capix: float, particles=None, kept=None, **kw) -> dict:
    """explain_classes on the kept classes only (kept: per class bool; None: all): the verdict and every kept_* number
    come from them, and each class is matched on its own, so they equal the full check's. The record keeps the full
    check's layout: per-class lists of length K (None for a class not matched), `kept` and `particles` as the full
    check writes them; `classes` = the matched classes' 1-based numbers. Half the time of the full check with 10 of
    20 classes kept."""
    C = np.asarray(classes)
    K = len(C)
    k = np.ones(K, bool) if kept is None else np.asarray(kept, bool)
    w = None if particles is None else np.asarray(particles)[k]
    out = explain_classes(vol, apix, C[k], capix, w, None, **kw)
    at = np.nonzero(k)[0]
    for key in ("cc", "cc_sphere", "gain", "cc_nonradial", "rot", "tilt", "outside", "cc_expected", "ang_class",
                "ang_proj"):
        if key not in out:
            continue
        full = [None] * K
        for i, v in zip(at, out[key]):
            full[int(i)] = v
        out[key] = full
    out["kept"] = k.tolist()
    out["particles"] = (np.ones(K) if particles is None else np.asarray(particles, np.float64)).astype(int).tolist()
    out["classes"] = [int(i) + 1 for i in at]
    if out.get("crowded_classes"):                   # (numbered among the matched classes: the class's own number)
        out["crowded_classes"] = [int(at[i - 1]) + 1 for i in out["crowded_classes"]]
    if out.get("kept_cc_min_class"):
        out["kept_cc_min_class"] = int(at[out["kept_cc_min_class"] - 1]) + 1
    return out


def summarise(out: dict, particles=None, kept=None) -> dict:
    """explain_classes' per-class numbers summed over the kept classes, weighted by particles (a copy of out)."""
    cc, cc0, ccn = (np.asarray(out[k], np.float64) for k in ("cc", "cc_sphere", "cc_nonradial"))
    K = len(cc)
    w = np.ones(K) if particles is None else np.asarray(particles, np.float64)
    k = np.ones(K, bool) if kept is None else np.asarray(kept, bool)
    ww = np.where(k, np.maximum(w, 0), 0.0)
    tot = ww.sum() or 1.0
    extra = {}
    if out.get("outside") is not None:
        o = np.asarray([np.nan if x is None else x for x in out["outside"]], np.float64)
        ok = np.isfinite(o)
        extra["kept_outside"] = round(float((ww[ok] * o[ok]).sum() / (ww[ok].sum() or 1.0)), 4)
        extra["crowded_classes"] = [int(i) + 1 for i in np.nonzero(k & ok & (np.nan_to_num(o) > OUTSIDE_NOTE))[0]]
    if out.get("cc_expected") is not None:
        from .classviews import ANGULAR_FLOOR
        e = np.asarray([np.nan if x is None else x for x in out["cc_expected"]], np.float64)
        ok = np.isfinite(e)
        if out.get("ang_class") is not None:         # a featureless class (expected 0: nothing angular to compare)
            ac = np.asarray([np.nan if x is None else x for x in out["ang_class"]], np.float64)
            ok &= np.nan_to_num(ac) >= ANGULAR_FLOOR ** 2       # says nothing about the map: left out of the mean
        ke = float((ww[ok] * e[ok]).sum() / (ww[ok].sum() or 1.0))
        extra.update(kept_cc_expected=round(ke, 4), measurable=bool(ball_like(out) or ke >= CC_MIN))
    pop = k & (np.asarray(w, np.float64) > 0) & np.isfinite(cc)
    extra.update(kept_cc_min=None, kept_cc_min_class=None)
    if pop.any():                                     # the least explained kept class with particles (plain cc)
        i = int(np.nonzero(pop)[0][np.argmin(cc[pop])])
        extra.update(kept_cc_min=round(float(cc[i]), 4), kept_cc_min_class=i + 1)
    return dict(out, **extra, kept=k.tolist(), particles=np.asarray(w).astype(int).tolist(),
                kept_gain=round(float((ww * (cc - cc0)).sum() / tot), 4), kept_cc=round(float((ww * cc).sum() / tot), 4),
                kept_cc_sphere=round(float((ww * cc0).sum() / tot), 4),
                kept_cc_nonradial=round(float((ww * ccn).sum() / tot), 4),
                poor_share_nonradial=round(float(ww[ccn < CC_POOR].sum() / tot), 4))


def ball_like(out: dict) -> bool:
    """The map's projections show no angular structure beyond the grid's own: their median angular share stands less
    than the floor (ang_floor, the share in the projections of the map's own spherical average) above that floor, i.e.
    what would be the particle's angular structure is no larger than what the grid and the projector leave in a radial
    map (and at least classviews.ANGULAR_FLOOR^2, 0.25 %, above it). Such a map has nothing of a particle's shape to
    compare, so it is judged: the classes' shapes are what it lacks. Relative to the floor because the floor varies
    with grid, box and low-pass (0.05 - 0.43 % on the wrong-map study's maps, 0.8 - 1.3 % on 32-voxel synthetic maps);
    on the study every map stood >= 1.56 % above its floor, >= 14 floors."""
    from .classviews import ANGULAR_FLOOR
    if out.get("ang_proj_median") is None:
        return False
    f = float(out.get("ang_floor") or 0.0)
    return float(out["ang_proj_median"]) - f < max(f, ANGULAR_FLOOR ** 2)


def verdict(out: dict, refined: bool = False) -> str | None:
    """The warning for explain_classes' result (None: the map explains its classes). Judged on the classes' angular
    structure (cc_nonradial: images less their rotational averages, which a ball of the right size matches as well as
    the right map does - the plain cc of a featureless ball was within 0.02 of the right map's on synthetic blobs).
    refined: a refinement's map, judged also by POOR_SHARE_REFINED and one kept class below CC_CLASS_MIN."""
    if out is None or out.get("measurable") is False:
        return None
    c, p = out.get("kept_cc_nonradial"), out.get("poor_share_nonradial")
    why = []
    if c is not None and c < CC_MIN:
        why.append(f"its projections reproduce little of the 2D classes' shapes (particle-weighted cc {c:.2f} after "
                   f"taking out what a ball of the particle's size matches; below {CC_MIN})")
    if p is not None and p >= (POOR_SHARE_REFINED if refined else POOR_SHARE):
        why.append(f"{100 * p:.0f} % of the particles are in classes that no projection matches (cc < {CC_POOR})")
    m, mc = out.get("kept_cc_min"), out.get("kept_cc_min_class")
    if refined and m is not None and m < CC_CLASS_MIN:
        why.append(f"class {mc} matches no projection of the map (cc {m:.2f}, below {CC_CLASS_MIN})")
    if not why:
        return None
    o = out.get("kept_outside")
    crowd = ""
    if o is not None and o >= OUTSIDE_NOTE:
        cl = out.get("crowded_classes") or []
        crowd = (f" Here {100 * o:.0f} % of the classes' angular structure lies outside the particle's radius "
                 "(neighbouring particles in the boxes, which no projection of any map explains" +
                 (f"; most in classes {', '.join(str(c) for c in cl[:12])}{' ...' if len(cl) > 12 else ''}" if cl else "")
                 + "): that lowers this score for right and wrong maps alike, so here the check cannot decide.")
    return ("the map may be wrong: " + "; ".join(why) + ". A clean half-set split does not show this. This check "
            "compares the shapes of the 2D classes with the map's projections: a wrong map reads low, but so can a "
            "right one of a near-spherical particle or from crowded classes, and a wrong map made from these same "
            "classes can read high." + crowd + " Check the map against a known structure, choose the 2D classes "
            "again (centred views of the whole particle, as many different views as there are), or start "
            "InitialModel from the particles")

def not_measurable(out: dict) -> str | None:
    """Why the check abstained (None: it did not): the classes carry far more angular structure than the map's
    projections, so even a right map would read below CC_MIN."""
    if not out or out.get("measurable") is not False:
        return None
    f = float(out.get("ang_floor") or 0.0)
    return (f"the class check could not judge this map (a right map would be expected to reach cc "
            f"{out['kept_cc_expected']:.2f}, below {CC_MIN}; measured {out['kept_cc_nonradial']:.2f}): the map's "
            f"projections carry little angular structure (median {100 * float(out.get('ang_proj_median') or 0):.1f} % "
            f"of their power after taking out what a ball of the particle's size matches, {100 * f:.2f} % of it the "
            f"grid's own) against the classes' {100 * float(_weighted(out, 'ang_class')):.0f} %. A near-spherical "
            "particle in classes holding neighbours or noise reads like this; so would a map that is missing the "
            "particle's shape. Check the map against a known structure or a refinement from an independent start")


def _weighted(out: dict, key: str) -> float:
    v = np.asarray([np.nan if x is None else x for x in out.get(key) or []], np.float64)
    w = np.asarray(out.get("particles") or np.ones(len(v)), np.float64)
    k = np.asarray(out.get("kept") or np.ones(len(v), bool), bool)
    ok = np.isfinite(v) & k if len(k) == len(v) else np.isfinite(v)
    return float((w[ok] * v[ok]).sum() / (w[ok].sum() or 1.0)) if ok.any() else float("nan")


def classes_of(project, job):
    """(Class2D job, kept 1-based classes or None for all) a map job was made from: the nearest Class2D in its lineage,
    the classes of the Select (or InitialModel) between them; None when there is no 2D classification behind it."""
    c2 = project.ancestor(job, "Class2D")
    if c2 is None:
        return None, None
    kept = None
    for n in project.lineage(job):
        j = project.job(n)
        if j.id == c2.id:
            break
        if j.type == "Select" and int(j.params.get("source") or 0) == c2.id and j.params.get("classes"):
            kept = [int(x) for x in j.params["classes"]]
            break
        if j.type == "InitialModel" and int(j.params.get("class2d") or 0) == c2.id and j.params.get("classes"):
            kept = [int(x) for x in j.params["classes"]]
            break
    return c2, kept


def _own_uids(project, job):
    """The uids of a refinement's own particle table (None: it has none)."""
    try:
        return np.unique(np.asarray(project.table(job, "particles").read(["uid"])["uid"], np.int64))
    except Exception:                            # noqa: BLE001 - no table of its own: the Class2D's populations
        return None


def for_job(project, job, vol, apix: float, log=print, dev=None, sym: str | None = None,
            refined: bool = False) -> dict | None:
    """explain_classes for a map job against the classes of the Class2D behind it (None: none, or not measured), with
    the warning in "warning" (verdict; refined: a refinement's map)."""
    from .maputil import read_mrc
    try:
        c2, kept = classes_of(project, job)
        if c2 is None or c2.find("classes.mrcs") is None:
            return None
        imgs, capix = read_mrc(c2.find("classes.mrcs"))
        K = len(imgs)
        t2 = project.table(c2, "particles").read(["uid", "cls"] if refined else ["cls"])
        cls = np.asarray(t2["cls"])
        mine = False
        if refined:                                  # a refinement: the classes of its own particles only (it may
            own = _own_uids(project, job)            # refine a 3D class or a later selection of the 2D's particles)
            if own is not None:
                sub = cls[np.isin(np.asarray(t2["uid"], np.int64), own)]
                cls, mine = (sub, True) if len(sub) else (cls, False)   # (none shared: the Class2D's populations)
        pops = np.bincount(cls, minlength=K)[:K]
        km = np.zeros(K, bool)
        if kept and not mine:
            km[np.clip(np.asarray(kept, int) - 1, 0, K - 1)] = True
        else:                                        # (its own particles: the classes holding them, in the Class2D's
            km[:] = True                             # current labels - a Live round's Select names an older round's)
        km &= pops > 0
        if km.sum() < 1:
            return None
        sym = str(project.summary_of(job).get("sym") or job.params.get("sym") or "C1") if sym is None else sym
        out = explain_kept(vol, apix, imgs, capix, pops, km, dev=dev, sym=sym, _report=True)
        out["class2d"] = c2.id
        out["warning"] = verdict(out, refined=refined)
        nm = not_measurable(out)
        if nm:
            out["not_measurable"] = nm
        log(f"[check] {c2.name}'s {int(km.sum())} classes against the map's projections: particle-weighted cc "
            f"{out['kept_cc']:.3f} (a ball of its size {out['kept_cc_sphere']:.3f}), angular cc "
            f"{out['kept_cc_nonradial']:.3f} (a right map expected {out.get('kept_cc_expected', float('nan')):.3f}), "
            f"{100 * out['poor_share_nonradial']:.0f} % in classes below {CC_POOR}" + (f"; {nm}" if nm else ""))
        return out
    except Exception as e:                       # noqa: BLE001 - a diagnostic never fails the job
        log(f"[check] the classes were not compared with the map ({type(e).__name__}: {e})")
        return None
