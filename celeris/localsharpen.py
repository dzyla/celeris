# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local amplitude scaling of a map (Sharpen `local`): each region's radial amplitude falloff brought to a reference
falloff and cut at the region's own resolution, after LocScale (Jakobi et al. 2017; model-free mode: Bharadwaj et
al. 2026). docs/wiki/sharpen.md "Local sharpening".

A global B-factor sharpens a well-ordered core and a flexible region by the same exp(-b s^2 / 4); the core's falloff
is gentler than the average and the flexible region's steeper, so one is over-sharpened and the other blurred. Here,
in bands of the average of the halves (raised-cosine partition of unity in log |k|, quarter-octave centres from
`lo_a` up, localreg.band_filter):

  - local power: P_j(x) = (G_j * y_j^2)(x), y_j the band of the average, G_j a normalised Gaussian window of sigma
    `window` x the band's wavelength (windows grow with the band's resolution, as the region's local resolution sets
    which bands it uses);
  - local noise: N_j(x) = (G_j * d_j^2)(x), d_j the band of half the difference of the halves (the noise of the
    average); signal S_j = max(P_j - N_j, 0);
  - the region's falloff: a weighted least-squares line of ln sqrt(S_j / R_j^2) against s_j^2 over the bands up to
    the region's local resolution (weights S_j / P_j) - its slope is the local B relative to the reference R. Model-
    free, R is a generic atomic-statistics profile: the radial amplitude of randomly placed atoms of average protein
    composition (Wilson 1949; electron scattering factors of Peng et al. 1996), with `ref_b` added. Model-based, the
    reference is the model map's local band amplitude (one fit of ln sqrt(S_j / Pm_j), so map and model share weights
    and bands), as LocScale scales a window to the model map's window;
  - b(x): the fits smoothed, minus their median inside the mask, limited to +-4 r^2 ln(SPAN_GAIN) and added to the
    global B (the Guinier fit's, brought to the reference; model-based: to the median) - only the fits' differences
    are used (fits that end at 5-6 A read steeper than one to r: the protein's 10-5 A profile is not the reference's);
  - the gain of band j at x: exp(-b(x) (s_j^2 - s_0^2) / 4) sqrt(S_j / P_j) L_j(x), sqrt(S_j / P_j) the local figure of
    merit (the Rosenthal and Henderson 2003 weight at the local SNR: = sqrt(2 FSC / (1 + FSC)) of halves with that
    SNR), L_j a cosine edge from the region's local resolution to one band beyond it; the band below lo_a is kept.
  - output: sum_j gain_j(x) y_j(x).

The local resolution (localres.py) is smoothed in log by a Gaussian of the global resolution and never finer than the
global resolution (as localres.local_filter). The scale of the output is that of the input at lo_a: a CC, FSC or
Q-score does not depend on it.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import gpu

LO_A = 10.0             # bands coarser than this are kept as they are (the global Guinier fit's start, fit_from_a)
RATIO = 2 ** 0.25       # band centre ratio (a quarter octave)
WINDOW = 1.5            # sigma of the local power window, in wavelengths of the band (~ 340 samples per window)
B_MIN = -400.0          # the local B (A^2, relative to the reference) is kept in [B_MIN, B_MAX] (a guard only)
B_MAX = 0.0
B_SMOOTH = 2.0          # the local B field is smoothed by a Gaussian of this x the global resolution (sd)
SPAN_GAIN = 1.5         # ... and its differences kept within +-4 r^2 ln(SPAN_GAIN) A^2 (r the global resolution): a
                        # band at r is raised or lowered at most SPAN_GAIN x (less the 10 A anchor) against the global
                        # B, so two regions differ by at most SPAN_GAIN^2 (14.6 A^2 at 3 A, 7.6 at 2.2 A)
REF_B = 0.0             # B (A^2) added to the generic reference profile's atoms
# average protein composition (non-hydrogen atoms per residue, Wilson-type average over the PDB: C 5, N 1.35, O 1.5,
# S 0.04); hydrogens are not in the reference (their density merges with the heavy atoms' at these resolutions)
COMPOSITION = {"C": 5.0, "N": 1.35, "O": 1.5, "S": 0.04}
MODES = ("off", "model_free", "model")


def reference_power(s: np.ndarray, ref_b: float = REF_B) -> np.ndarray:
    """The generic reference falloff: mean squared electron scattering amplitude per atom of average protein
    composition at spatial frequency s (1/A), each atom blurred by ref_b (A^2) - the Wilson regime of randomly placed
    atoms (Wilson 1949), five-Gaussian scattering factors (Peng et al. 1996) as modelval.model_map uses."""
    from .modelval import SCATTERING
    s2 = np.asarray(s, np.float64) ** 2
    tot = np.zeros_like(s2)
    w = sum(COMPOSITION.values())
    for el, n in COMPOSITION.items():
        a, b = (np.asarray(x, np.float64) for x in SCATTERING[el])
        f = (a[:, None] * np.exp(-(b[:, None] + ref_b) * s2[None] / 4)).sum(0)
        tot += n / w * f * f
    return tot


def _gauss(kk: torch.Tensor, n: int, sigma_px: float) -> torch.Tensor:
    return torch.exp(-2 * (math.pi * sigma_px * kk / n) ** 2)


def local_field(lres: torch.Tensor, apix: float, res_a: float, kk: torch.Tensor) -> torch.Tensor:
    """The local resolution (A per voxel) as the scaling uses it: its log smoothed by a Gaussian of sd res_a, then no
    value finer than res_a (localres.local_filter's smooth_a / floor_a)."""
    lr = torch.log(lres.clamp_min(1e-3))
    n = lres.shape[0]
    g = torch.exp(-2 * math.pi ** 2 * (kk / (n * apix) * res_a) ** 2)
    lr = torch.fft.irfftn(torch.fft.rfftn(lr) * g, s=lres.shape)
    return torch.exp(lr.clamp_min(math.log(res_a)))


def local_sharpen(h1, h2, lres, apix: float, res_a: float, *, mode: str = "model_free", model_map=None,
                  mtf: np.ndarray | None = None, lo_a: float = LO_A, window: float = WINDOW, ratio: float = RATIO,
                  ref_b: float = REF_B, b_min: float = B_MIN, b_max: float = B_MAX, b_smooth: float = B_SMOOTH,
                  b_span: float = 0.0, b_span_gain: float = SPAN_GAIN, b_shrink: float = 1.0,
                  b_global: float | None = None,
                  b_range: tuple | None = None,
                  fom: str = "local", reference: str = "atoms", fsc=None, mask=None, dev=None,
                  info: dict | None = None) -> torch.Tensor:
    """The locally scaled map of half maps h1, h2 (n^3 at apix), lres their local resolution (A per voxel; localres.py),
    res_a the global resolution (its floor). mode "model_free" (the generic reference) or "model" (model_map: the
    model's map on the halves' grid, its local falloff the reference). mtf: the detector MTF per Fourier shell of the
    box (divided out first, as the global sharpening). fom "local" (the windowed figure of merit) or "none" (the edge
    alone). b_global: the global B (A^2, applied; the Sharpen job's, fitted over b_range = (from, to) A) the local B
    field is centred on (model-free; None: the median local fit inside mask). Returns the map (device tensor); info
    gets the local B distribution and the bands."""
    from . import gpu
    from .localreg import _kk, band_centres, band_filter
    from .mapfilter import finite_map
    if mode not in ("model_free", "model"):
        raise ValueError("local sharpening mode must be model_free or model")
    if mode == "model" and model_map is None:
        raise ValueError("model-based local sharpening needs the model's map")
    if fom not in ("local", "global", "none"):
        raise ValueError("local sharpening fom must be local, global or none")
    if fom == "global" and fsc is None:
        raise ValueError("fom global needs the global corrected FSC")
    if reference not in ("atoms", "flat"):
        raise ValueError("local sharpening reference must be atoms or flat")
    dev = dev or gpu.default()
    t1, t2, lr = (finite_map(torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=torch.float32,
                                             device=dev)) for x in (h1, h2, lres))
    n = t1.shape[0]
    if t1.ndim != 3 or len(set(t1.shape)) != 1 or t2.shape != t1.shape or lr.shape != t1.shape:
        raise ValueError("half maps and local resolution map must have the same cubic shape")
    if not (apix > 0 and res_a > 0 and window > 0 and lo_a > res_a and ratio > 1 and b_min <= b_max):
        raise ValueError("invalid local sharpening pixel size, resolution, window, band ratio or B range")
    inside = None                                          # the voxels the median and the statistics are taken over
    if mask is not None:
        mk = torch.as_tensor(np.asarray(mask) if not torch.is_tensor(mask) else mask, dtype=torch.float32, device=dev)
        if mk.shape != t1.shape:
            raise ValueError("the mask must be on the half maps' grid")
        inside = mk.reshape(-1) > 0.5
        if not bool(inside.any()):                         # a soft mask that never reaches 0.5: where it is nonzero
            inside = mk.reshape(-1) > 0
        if not bool(inside.any()):
            inside = None
        del mk
    gen = gpu.generator(0)       # the subsample of a large mask: the same every run (and on every GPU model)

    def sample(v):
        v = v.reshape(-1) if inside is None else v.reshape(-1)[inside]
        return v[gpu.sample(len(v), 1_000_000, gen, dev)] if len(v) > 1_000_000 else v
    box_a = n * apix
    kk = _kk(n, dev)                                       # cycles per box
    F = torch.fft.rfftn(0.5 * (t1 + t2))
    D = torch.fft.rfftn(0.5 * (t1 - t2))
    if mtf is not None and np.any(np.asarray(mtf) != 1):
        inv = torch.as_tensor(1.0 / np.asarray(mtf, np.float64), device=dev, dtype=torch.float32)
        w = inv[torch.round(kk).long().clamp(max=len(inv) - 1)]
        F, D = F * w, D * w
    del t1, t2
    Fm = None
    if mode == "model":
        mm = torch.as_tensor(np.asarray(model_map) if not torch.is_tensor(model_map) else model_map,
                             dtype=torch.float32, device=dev)
        if mm.shape != (n, n, n):
            raise ValueError("the model map must be on the half maps' grid")
        Fm = torch.fft.rfftn(mm)
        del mm
    loc = local_field(lr, apix, res_a, kk)
    del lr
    k_loc = box_a / loc                                    # cycles per box per voxel
    k_top = min(n / 2, box_a / res_a * ratio)
    ks = band_centres(n, apix, k_top, lo_a, ratio)
    s2 = [(k / box_a) ** 2 for k in ks]
    R2 = reference_power(np.asarray(ks) / box_a, ref_b) if mode == "model_free" and reference == "atoms" \
        else np.ones(len(ks))
    if fom == "global":
        from .localres import interp_uniform
        f_glob = torch.as_tensor(np.nan_to_num(np.asarray(fsc, np.float64), nan=0.0), device=dev, dtype=torch.float32)
    tiny = 1e-30
    # a band's power is its mean squared amplitude times the number of Fourier terms it spans (~ k^3 for bands a fixed
    # ratio apart): divided out, so the fit sees the amplitude falloff (the full spectrum's terms: the rfft half counts
    # twice except its kx = 0 and Nyquist planes)
    hw = torch.full((n // 2 + 1,), 2.0, device=dev)
    hw[0] = 1.0
    if n % 2 == 0:
        hw[-1] = 1.0
    nb = [float((band_filter(kk, ks, j) ** 2 * hw).sum()) for j in range(len(ks))]

    def bands(j):
        phi = band_filter(kk, ks, j)
        y = torch.fft.irfftn(F * phi, s=(n, n, n))
        sig = window * n / ks[j]
        g = _gauss(kk, n, sig)
        P = torch.fft.irfftn(torch.fft.rfftn(y * y) * g, s=(n, n, n)).clamp_min(0)
        d = torch.fft.irfftn(D * phi, s=(n, n, n))
        N = torch.fft.irfftn(torch.fft.rfftn(d * d) * g, s=(n, n, n)).clamp_min(0)
        del d
        Pm = None
        if Fm is not None:
            ym = torch.fft.irfftn(Fm * phi, s=(n, n, n))
            Pm = torch.fft.irfftn(torch.fft.rfftn(ym * ym) * g, s=(n, n, n)).clamp_min(0)
            del ym
        return y, P, N, Pm

    def edge(j):
        # 1 up to the voxel's local resolution, a cosine to 0 one band beyond it (log |k|)
        u = (torch.log(torch.as_tensor(ks[j], device=dev)) - torch.log(k_loc)) / math.log(ratio)
        return 0.5 * (1 + torch.cos(math.pi * u.clamp(0, 1)))

    # pass 1: the local falloff (weighted least squares in s^2 over the bands within each voxel's resolution)
    acc = [torch.zeros((n, n, n), device=dev) for _ in range(5)]          # sw, swx, swxx, swy, swxy
    use = [j for j in range(1, len(ks)) if nb[j] > 0]      # (a band with no Fourier terms: a tiny box)
    for j in use:
        y, P, N, Pm = bands(j)
        del y
        S = (P - N).clamp_min(0)
        w = (S / P.clamp_min(tiny)) * (edge(j) >= 1.0 - 1e-6) * (S > 0)
        x = s2[j]
        # model-free: ln of the signal amplitude against the reference; model: against the model map's own amplitude
        # in the same band - one fit of the difference, so the map and the model share weights and bands
        ref = R2[j] * nb[j] if Pm is None else Pm
        if Pm is not None:
            w = w * (Pm > 0)
        yv = 0.5 * torch.log(S.clamp_min(tiny) / (ref if Pm is None else ref.clamp_min(tiny)))
        yv = torch.where(w > 0, yv, torch.zeros_like(yv))
        for a, v in zip(acc, (w, w * x, w * x * x, w * yv, w * x * yv)):
            a += v
        del P, N, S, w, yv, Pm, ref

    def slope(a):
        sw, swx, swxx, swy, swxy = a
        det = sw * swxx - swx * swx
        ok = det > 1e-12 * (sw * swxx).clamp_min(tiny)
        return torch.where(ok, (sw * swxy - swx * swy) / det.clamp_min(tiny), torch.zeros_like(det)), ok, sw

    Fm = None                                               # (pass 2 needs no model bands)
    sl, ok, sw = slope(acc)
    # applied B of the region relative to the reference (model: relative to the model map's falloff), within the guard
    b_loc = (4 * sl).clamp(b_min, b_max)
    # voxels with fewer than two usable bands: the mean of the fitted ones (weighted by their fit weight)
    wfit = torch.where(ok, sw, torch.zeros_like(sw))
    b_mean = float((b_loc * wfit).sum() / wfit.sum().clamp_min(tiny)) if bool(ok.any()) else 0.0
    b_loc = torch.where(ok, b_loc, torch.full_like(b_loc, b_mean))
    # smoothed, weighted by the fit's weight (a voxel's estimate counts by its bands' signal)
    gs = torch.exp(-2 * math.pi ** 2 * (kk / box_a * b_smooth * res_a) ** 2)
    wf = wfit + 1e-3 * float(wfit.mean())
    num = torch.fft.irfftn(torch.fft.rfftn(b_loc * wf) * gs, s=(n, n, n))
    den = torch.fft.irfftn(torch.fft.rfftn(wf) * gs, s=(n, n, n)).clamp_min(tiny)
    b_loc = num / den
    # the local fits keep only their differences: each voxel's B relative to the median fit inside the mask (fits over
    # 10 A to 5-6 A read the falloff steeper than one to the global resolution - the protein's own profile there is not
    # the reference's - and a mask with much micelle or flexible density moves their mean), limited to b_span, about
    # a centre: the global B (b_global, the Sharpen job's Guinier fit over b_range) brought to the reference, else that
    # median. Without a centre one GPCR complex (EMD-53561) read -382 against the global -133 and lost map-model FSC.
    b_ref = float(torch.quantile(sample(b_loc), 0.5))
    centre = b_ref
    if b_global is not None:
        if mode == "model_free" and reference == "atoms":
            lo, hi = b_range or (lo_a, res_a)
            if not (lo > 0 and hi > 0 and lo > hi * 1.01):  # (a fit range of one resolution: the default range)
                lo, hi = lo_a, res_a
            sh = np.linspace(1.0 / lo, 1.0 / hi, 32)
            # the reference's own Guinier slope over the global fit's range: the global B relative to the reference
            centre = float(b_global) - 4 * float(np.polyfit(sh ** 2, 0.5 * np.log(reference_power(sh, ref_b)), 1)[0])
        elif mode == "model_free":
            centre = float(b_global)
    d = b_loc - b_ref
    if b_shrink != 1.0:
        d = b_shrink * d
    if b_span <= 0 and b_span_gain > 1:     # (a b_span given wins) the span from the gain ratio it allows at r
        b_span = 4 * res_a ** 2 * math.log(b_span_gain)
    if b_span > 0:
        d = d.clamp(-b_span, b_span)
    b_loc = (centre + d).clamp(b_min, b_max)
    del acc, sl, ok, sw, wfit, wf, num, den
    # pass 2: the output
    out = torch.fft.irfftn(F * band_filter(kk, ks, 0), s=(n, n, n))
    for j in use:
        y, P, N, _ = bands(j)
        # (the exponent kept finite: exp of more than ~88 is inf in float32, and inf x a zero edge is NaN)
        g = torch.exp((-b_loc * (s2[j] - s2[0]) / 4).clamp(max=80.0)) * edge(j)
        if fom == "local":
            g = g * torch.sqrt((P - N).clamp_min(0) / P.clamp_min(tiny))
        elif fom == "global":
            # the global FSC moved to cross 0.143 at each voxel's resolution (localres.local_filter's weight)
            f = interp_uniform(ks[j] * loc / res_a, f_glob, 1.0).clamp(0, 1)      # (in shells of the box)
            g = g * torch.sqrt(2 * f / (1 + f))
        out += g * y
        del y, P, N, g
    if info is not None:
        q = torch.quantile(sample(b_loc), torch.tensor([0.05, 0.5, 0.95], device=dev))
        info.update(b_fit_median=round(b_ref, 1), b_centre=round(centre, 1), mode=mode, bands=len(ks), lo_a=lo_a, window=window, ref_b=ref_b if mode == "model_free" else None,
                    b_local_p05=round(float(q[0]), 1), b_local_median=round(float(q[1]), 1),
                    b_local_p95=round(float(q[2]), 1), b_local=b_loc)
    return finite_map(out)


MODEL_BIAS_NOTE = ("model-based local sharpening scales each region to the model's map, so the map leans towards the "
                   "model where its density is weak: use it to look at, never to validate that model (map-model "
                   "scores of this map are not independent)")


def model_reference(project, spec: str, n: int, apix: float, origin_a, dev=None):
    """The model's map on the half maps' grid (modelval.model_map with the model's own B-factors) and its path: spec a
    job number (a job holding an atomic model) or a .pdb / .cif file in the half maps' frame."""
    from . import modelval
    spec = str(spec).strip()
    if spec.isdigit():
        job = project.job(int(spec))
        path = modelval.model_file(job)
        if not path:
            raise ValueError(f"{job.name} holds no atomic model for local model sharpening")
    else:
        import os
        path = project.abs(spec)
        if not os.path.isfile(path):
            raise ValueError(f"local_model {spec}: no such file")
    m = modelval.one_conformer(modelval.read_model(path))
    vox = (np.asarray(m.xyz, np.float64) - np.asarray(origin_a, np.float64)[None]) / apix
    inside = float(((vox >= 0) & (vox < n)).all(1).mean()) if len(vox) else 0.0
    if inside < 0.5:
        raise ValueError(f"local_model: {inside * 100:.0f} % of its atoms lie in the half maps' box - the model is not "
                         f"in their frame (fit it into this map first)")
    return modelval.model_map(m, n, apix, origin_a, dev=dev), path, inside


LOCAL_OUTPUTS = ("sharpened_local.mrc", "local_b.mrc")


def remove_outputs(out):
    """A rerun's local sharpening files gone before it writes (or skips) its own: none of an earlier run is left."""
    import os
    for name in LOCAL_OUTPUTS:
        p = out.out(name)
        if os.path.isfile(p):
            os.remove(p)


def sharpen_in_job(project, s, out, h1, h2, r: dict, apix: float, lres_info, half1_path: str, log=print) -> dict:
    """The Sharpen job's local sharpening (s.local): sharpened_local.mrc and local_b.mrc through out.out. r: postprocess's
    result (mask, resolution, corrected FSC, MTF); lres_info: the job's local resolution summary (its localres.mrc is
    read back), None when it was not computed - then the local resolution is measured here without its files. A map
    the method cannot treat (no band between fit_from_a and its resolution, no measurable local resolution) is skipped
    with one log line, never a failed job; outputs of an earlier run are removed first."""
    import time
    from . import gpu
    from .localres import localres
    from .maputil import mrc_origin, read_mrc, write_mrc
    from .sharpen import localres_measurable
    t0 = time.perf_counter()
    dev = gpu.default()
    remove_outputs(out)

    def skipped(w):
        log(f"[sharpen] {w}")
        return dict(mode=s.local, applied=False, warnings=[w])

    res = r["resolution_a"]
    lo_a = s.fit_from_a or LO_A
    if not res * RATIO < lo_a:
        return skipped(f"local sharpening skipped: at {res:.2f} Å there is no band between the B-factor fit's start "
                       f"({lo_a:g} Å) and the map's resolution to sharpen locally")
    if not localres_measurable(r["fsc"]["corrected"]):
        return skipped("local sharpening skipped: the corrected FSC stays above 0.143 up to Nyquist, so no region's "
                       "local resolution can be measured")
    if lres_info is not None and not lres_info.get("assessed"):
        return skipped("local sharpening skipped: the local resolution was not measured (its note says why)")
    if lres_info and lres_info.get("map"):
        lres, _ = read_mrc(out.out("localres.mrc"))
    else:
        lr = localres(h1, h2, r["mask"], apix, r["resolution_a"], window_px=int(round(s.local_window_a / apix))
                      if s.local_window_a else 0, filtered=False, dev=dev, memory_mb=s.local_memory_mb)
        if not lr["stats"]["assessed"]:
            return skipped("local sharpening skipped: the local resolution could not be measured ("
                           + "; ".join(lr["stats"].get("warnings") or []) + ")")
        lres = lr["map"]
    n = h1.shape[0]
    mm, model_path, warnings = None, None, []
    if s.local == "model":
        mm, model_path, inside = model_reference(project, s.local_model, n, apix, mrc_origin(half1_path, apix), dev=dev)
        if inside < 0.99:
            warnings.append(f"local_model: {(1 - inside) * 100:.1f} % of its atoms lie outside the half maps' box")
        warnings.append(MODEL_BIAS_NOTE)
    info: dict = {}
    # the global B as the centre unless its Guinier fit failed (an automatic B from fewer than 3 shells reads 0): then
    # the median of the local fits
    fitted = r.get("b_factor_mode") == "manual" or (r.get("fit") or {}).get("shells", 0) >= 3
    v = local_sharpen(h1, h2, lres, apix, res, mode=s.local, model_map=mm, mtf=r.get("mtf"), mask=r["mask"],
                      lo_a=lo_a, b_global=r["b_factor"] if fitted else None, b_range=(lo_a, r["fit_to_a"]),
                      dev=dev, info=info)
    org = mrc_origin(half1_path, apix)                   # (the half maps' frame: an imported map's origin kept)
    write_mrc(out.out("sharpened_local.mrc"), v.cpu().numpy(), apix, origin_a=org)
    write_mrc(out.out("local_b.mrc"), info.pop("b_local").cpu().numpy(), apix, origin_a=org)
    del v, mm
    info.pop("mode", None)
    summ = dict(mode=s.local, applied=True, map=project.rel(out.out("sharpened_local.mrc")),
                b_map=project.rel(out.out("local_b.mrc")), **info,
                **({"model": project.rel(model_path)} if model_path else {}),
                seconds=round(time.perf_counter() - t0, 1), warnings=warnings)
    log(f"[sharpen] local sharpening ({s.local.replace('_', '-')}): local B median {info['b_local_median']} A^2 "
        f"(5-95 %: {info['b_local_p05']} to {info['b_local_p95']}) inside the mask, {summ['seconds']} s")
    return summ
