# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ewald sphere curvature: the `ewald` setting, the resolution where the curvature matters, and the choice of its sign.

The image records the specimen's 3D transform on the Ewald sphere, not on the central plane: a 2D frequency k
(|k| = 1 / d) sits lambda |k|^2 / 2 off the plane along the beam. Under the weak-phase approximation the image spectrum
holds two single side bands, x(k) = a(k) P(k, +zeta) + conj(a(k)) P(k, -zeta), zeta = lambda |k|^2 / 2, a = (ctf - i
ctf_q) / 2 with ctf_q the CTF with its phase turned by 90 degrees (their sum, zeta -> 0, is the flat x = ctf P). The
correction inserts each image twice, x conj(a) on one cap and x a on the other, each with `sideband_weight`
(reconstruct.backproject, abinitio.refine_particles: Volume.insert(kz=)) - Russo & Henderson 2018, Ultramicroscopy 187,
26-33; RELION-3's relion_reconstruct --ewald (Zivanov et al. 2018). Which cap gets which side band depends on the
direction of the curvature (towards the source) in the map's frame, i.e. on the hand of the map: the sign that is right
for a map is wrong for its mirror image, and the wrong sign is worse than no correction. Hence the setting tries both:

    ewald  "off" | "+1" | "-1"   one way (or none)
           "both"                reconstruct flat, +1 and -1 at the same poses, keep the best by the corrected masked
                                 half-map FSC in the top band (1.25 x to 1 x the flat map's resolution)
           "auto"                the sign a CtfRefine behind the particles found (its ewald_check), when it found a
                                 consistent sign beyond the noise; else off

A sign is a measured one when it is consistent - it gains over flat and the other sign loses - and the gap between the
two signs is MIN_Z errors (`hand_z`): the hand test, which a flat-sized gain alone would not pass (beta-gal 5,143,
2.87 A: -1 gains 0.010 over flat at z 1.0, +1 loses 0.021; gap z 3.1, and against 6CVM the -1 map is better too).

Where the curvature matters (particle diameter D, wavelength lambda): the sphere leaves the plane by lambda / (2 d^2) at
resolution d, and the two side bands of one image are lambda / d^2 apart. DeRosier (2000) puts the limit of the flat
(projection) approximation at the thickness D = 2p d^2 / lambda, with p ~ 0.7 for an average phase error of 66 deg
(D ~ 1.4 d^2 / lambda, d = sqrt(lambda D / 1.4)); the stricter depth of field for a 90 deg phase shift is
D = d^2 / (2 lambda), d_D = sqrt(2 lambda D) (Downing & Glaeser 2018), the limit `expectation` uses. The side bands are
a full Fourier voxel (1 / D) apart at d_s = sqrt(lambda D), Russo & Henderson's "particles larger than about 450 A
beyond 3 A at 300 kV". A map coarser than d_D gains nothing measurable (`expectation`).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
import math

import numpy as np

if TYPE_CHECKING:
    from .abinitio import Volume
    import torch

MODES = ("off", "+1", "-1", "both", "auto")
BAND_LO = 1.25              # the band the arms are compared in: shells from 1.25 x to 1 x the flat map's resolution
MIN_SHELLS = 6              # ... at least this many shells
MIN_Z = 3.0                 # a sign counts when the gap between the two signs is this many standard errors: the band
                            # mean's error from
                            # the FSC's own, (1 - FSC^2) / sqrt(n) per shell with n the independent Fourier voxels of the
                            # shell (2 pi k^2 x the mask's share of the box / the symmetry's order), for the difference
                            # of two arms as if independent (sqrt 2; the arms share their images, so this is cautious)


WEIGHT = "overlap"          # the side bands' weights: "overlap" (Russo & Henderson's eq. 6 as a blend: A ctf^2 / 2 +
                            # (1 - A) |a|^2 per side band, A the overlap of the particle's two delocalised side-band
                            # images) or "ctf2" (ctf^2 / 2 each: the full-overlap limit everywhere, the first version)


def sideband_weight(rows, optics, fy, fx, box_a: float, diameter_a: float, c, cq):
    """The weight (n, b, bh) each of an image's two side bands is inserted with. Where the particle's two side-band
    images overlap (low frequency, little defocus) they add up to the flat insertion (ctf^2 / 2 each: x ctf with
    ctf^2); where they are apart each is its own measurement of its cap, a x P with |a|^2 = (ctf^2 + ctf_q^2) / 4 (the
    matched weight: with ctf^2 / 2 an image near a CTF zero put its ctf_q side band in with almost no weight and the
    noise grew). A = the area shared by two discs of the particle's diameter D whose centres are the side bands'
    delocalisations apart, s = 2 |lambda df k - Cs lambda^3 k^3| (Russo & Henderson 2018, eq. 6; RELION's
    applyWeightEwaldSphereCurvature). rows: (n, 6) CTF rows (du, dv, angle ...); c, cq: ctf_2d of the rows and of the
    rows with the phase turned by 90 deg."""
    import torch
    if WEIGHT == "ctf2" or not diameter_a or diameter_a <= 0:
        return 0.5 * c * c
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    sy, sx = (fy / box_a)[:, None], (fx / box_a)[None, :]
    k = torch.sqrt(sx * sx + sy * sy)
    ang = torch.atan2(sy.expand_as(k), sx.expand_as(k))
    du, dv, da = (rows[:, i, None, None] for i in range(3))
    df = 0.5 * (du + dv) + 0.5 * (du - dv) * torch.cos(2 * (ang - torch.deg2rad(da)))
    u = (2.0 * (lam * df * k - cs * lam ** 3 * k ** 3).abs() / float(diameter_a)).clamp(max=1.0)
    A = (2.0 / math.pi) * (torch.acos(u) - u * torch.sqrt((1.0 - u * u).clamp_min(0.0)))
    return A * (0.5 * c * c) + (1.0 - A) * (0.25 * (c * c + cq * cq))


def mode(v) -> str:
    """The `ewald` setting as one of MODES (0 / 1 / -1 of jobs made before "both" existed, "+", "positive", ...)."""
    if v is None:
        return "off"
    if isinstance(v, bool):
        return "+1" if v else "off"
    if isinstance(v, (int, float)):
        return "off" if v == 0 else "+1" if v > 0 else "-1"
    t = str(v).strip().lower()
    if t in ("", "0", "off", "none", "no", "false", "flat"):
        return "off"
    if t in ("1", "+1", "+", "1.0", "positive", "pos", "plus"):
        return "+1"
    if t in ("-1", "-", "-1.0", "negative", "neg", "minus", "reverse"):
        return "-1"
    if t in ("both", "best", "choose"):
        return "both"
    if t == "auto":
        return "auto"
    raise ValueError(f"ewald {v!r}: off, +1, -1, both or auto")


def sign(v) -> float:
    """+1.0 / -1.0 for a fixed sign, 0.0 otherwise (off, both, auto)."""
    m = mode(v)
    return 1.0 if m == "+1" else -1.0 if m == "-1" else 0.0


def label(s: float) -> str:
    return "flat" if not s else "+1" if s > 0 else "-1"


def limits(wavelength_a: float, diameter_a: float) -> dict:
    """The resolutions where the curvature matters for a particle of this diameter: the 90 deg depth of field
    sqrt(2 lambda D) (Downing & Glaeser 2018; DeRosier's own criterion, sqrt(lambda D / 1.4), is finer) and the
    side-band separation of one Fourier voxel sqrt(lambda D) (A)."""
    lam, d = float(wavelength_a), float(diameter_a)
    # `derosier_a` holds the 90 deg depth-of-field value sqrt(2 lambda D), not DeRosier's criterion: the key keeps its
    # name for historical reasons (stored summaries and the API read it)
    return dict(derosier_a=round(math.sqrt(2 * lam * d), 2), separation_a=round(math.sqrt(lam * d), 2))


def expectation(res_a: float, wavelength_a: float, diameter_a: float) -> dict:
    """What a correction can give at this resolution: "expected" (finer than the 90 deg depth of field
    sqrt(2 lambda D)), "small" (within 1.3 x it), "none" (coarser)."""
    lim = limits(wavelength_a, diameter_a)
    r = float(res_a) / max(lim["derosier_a"], 1e-6)
    kind = "expected" if r <= 1.0 else "small" if r <= 1.3 else "none"
    text = {"expected": "finer than the depth-of-field limit: a gain is expected",
            "small": "near the depth-of-field limit: at most a small gain",
            "none": "coarser than the depth-of-field limit: no gain expected"}[kind]
    return dict(lim, diameter_a=round(float(diameter_a), 1), wavelength_a=round(float(wavelength_a), 5),
                resolution_a=round(float(res_a), 2), ratio=round(r, 2), expected=kind,
                text=f"{res_a:.2f} A vs sqrt(2 lambda D) = {lim['derosier_a']:.2f} A (D {diameter_a:.0f} A): {text}")


def band(box_a: float, res_a: float, n: int) -> tuple[int, int]:
    """Shells (first, last inclusive) from BAND_LO x res_a to res_a of a box_a box, inside a curve of n shells; at
    least MIN_SHELLS of them (small boxes: the band reaches lower)."""
    k1 = min(n - 1, int(math.floor(box_a / res_a)))
    k0 = max(1, min(k1 - MIN_SHELLS + 1, int(math.ceil(box_a / (BAND_LO * res_a)))))
    return k0, k1


def compare(curves: dict, box_a: float, res_a: float | None = None, mask_fraction: float = 1.0,
            sym_order: int = 1) -> dict:
    """The arms' corrected masked FSC curves {0.0: flat, 1.0: +1, -1.0: -1} (numpy / tensors, one value per shell of a
    box_a box) -> each arm's resolution (RELION rule and interpolated) and band mean, the best arm, its gain over flat,
    whether the other sign is worse than flat (consistent: the signature of a real curvature), the z of the gain, the
    gap between the two signs and its z (hand_z, against MIN_Z) and whether it is within the noise (not consistent, or
    hand_z < MIN_Z). res_a: the band's resolution (default: the flat curve's); mask_fraction (the
    mask's mean) and sym_order (the point group's operators) count the independent voxels of a shell."""
    from .maputil import fsc_crossing, resolution_from_fsc
    cv = {float(k): np.nan_to_num(np.asarray(v.cpu() if hasattr(v, "cpu") else v, np.float64)) for k, v in curves.items()}
    n = min(len(v) for v in cv.values())
    flat = cv.get(0.0)
    res_a = float(res_a or resolution_from_fsc(flat if flat is not None else next(iter(cv.values())), box_a))
    k0, k1 = band(box_a, res_a, n)
    arms = {}
    for s, f in cv.items():
        xi = fsc_crossing(f, 0.143)
        arms[label(s)] = dict(sign=int(s), resolution_a=round(float(resolution_from_fsc(f, box_a)), 3),
                              resolution_interp_a=round(float(box_a / max(xi, 1e-6)), 3),
                              band_mean=round(float(f[k0:k1 + 1].mean()), 5))
    best = max(cv, key=lambda s: (arms[label(s)]["band_mean"], -abs(s)))       # a tie keeps flat
    out = dict(arms=arms, band_a=[round(box_a / k0, 2), round(box_a / k1, 2)], band_shells=[k0, k1], sign=int(best),
               best=label(best))
    if 0.0 in cv and best != 0.0:
        d = cv[best][k0:k1 + 1] - cv[0.0][k0:k1 + 1]
        k = np.arange(k0, k1 + 1, dtype=np.float64)
        n_vox = np.maximum(2 * np.pi * k * k * max(float(mask_fraction), 1e-3) / max(int(sym_order), 1), 1.0)
        se_k = (1 - np.clip(cv[0.0][k0:k1 + 1], -1, 1) ** 2) / np.sqrt(n_vox)
        se = float(np.sqrt(2 * (se_k ** 2).sum()) / len(d))
        gain = float(d.mean())
        other = -best
        consistent = other in cv and arms[label(other)]["band_mean"] < arms["flat"]["band_mean"]
        z = gain / se if se > 0 else float("inf")
        sep = float((cv[best][k0:k1 + 1] - cv[other][k0:k1 + 1]).mean()) if other in cv else 0.0
        hand_z = sep / se if se > 0 else float("inf")
        out.update(gain=round(gain, 5), z=round(z, 2), gain_se=round(se, 5), consistent=bool(consistent),
                   hand_gap=round(sep, 5), hand_z=round(hand_z, 2),
                   resolution_gain_a=round(arms["flat"]["resolution_interp_a"] - arms[label(best)]["resolution_interp_a"], 3),
                   within_noise=bool(not consistent or hand_z < MIN_Z))
    else:
        out.update(gain=0.0, z=0.0, consistent=False, resolution_gain_a=0.0, within_noise=True)
    out["text"] = verdict(out)
    return out


def verdict(r: dict) -> str:
    a = r["arms"]
    parts = " / ".join(f"{k} {v['resolution_interp_a']:.3f} A ({v['band_mean']:.4f})" for k, v in a.items())
    head = f"Ewald sphere: {parts} (interpolated FSC 0.143, mean FSC {r['band_a'][0]:.2f}-{r['band_a'][1]:.2f} A)"
    if r["best"] == "flat":
        return head + ": no sign improves on the flat reconstruction"
    tail = (f"{r['best']} best, +{r['gain']:.4f} in the band over flat (z {r['z']:.1f}), {r['resolution_gain_a']:+.3f} A; "
            + (f"the other sign is worse than flat, {r.get('hand_gap', 0):.4f} below the best (z {r.get('hand_z', 0):.1f})"
               if r["consistent"] else "the other sign is not worse than flat"))
    if r["within_noise"]:
        tail += " - within the FSC noise: not a measured gain"
    return head + ": " + tail


def warning(r: dict) -> str | None:
    """The job summary's warning for a `both` choice within the noise (None: none)."""
    if r.get("best") != "flat" and r.get("within_noise"):
        return (f"ewald both: {r['best']} kept, but its gain over flat (+{r['gain']:.4f} mean FSC, "
                f"{r['resolution_gain_a']:+.3f} A) is within the FSC noise"
                + ("" if r.get("consistent") else " and the other sign is not worse") + ": not a measured improvement")
    return None


def from_lineage(project, job_ref, log=print) -> tuple[float, str]:
    """`ewald` "auto": the sign the nearest CtfRefine in the lineage of job_ref (the particles job, then the poses job:
    one or a list) chose (its
    summary "ewald": a consistent gain beyond the noise), else 0. Returns (sign, why)."""
    cj, err = None, None
    for ref in (job_ref if isinstance(job_ref, (list, tuple)) else [job_ref]):
        try:
            # (any CtfRefine of the lineage, also off the particles' own chain: the sign is the data's hand)
            cj = next((project.job(n) for n in project.lineage(ref) if project.job(n).type == "CtfRefine"), None)
        except Exception as e:              # noqa: BLE001 - no lineage: no sign (said)
            cj, err = None, e
        if cj is not None:
            break
    if cj is None:
        if err is not None:
            return 0.0, (f"the lineage of these particles could not be read ({type(err).__name__}: {err}): off - "
                         "set ewald yourself")
        return 0.0, "no CtfRefine with an Ewald check behind these particles: off"
    e = (project.summary_of(cj) or {}).get("ewald") or {}
    if not e:
        return 0.0, f"{cj.name} made no Ewald check: off"
    s = float(e.get("use_sign") or 0)
    if not s:
        return 0.0, f"{cj.name}'s Ewald check found no measured gain ({e.get('best', 'flat')}): off"
    return s, f"{label(s)} from {cj.name}'s Ewald check (+{e.get('gain', 0):.4f} mean FSC, z {e.get('z', 0):.1f})"


def resolve(project, s_value, job_ref, log=print) -> tuple[str, float]:
    """A job's `ewald` setting -> (mode, sign for a fixed reconstruction): "auto" looks up the CtfRefine check (then
    mode "+1" / "-1" / "off"); "both" -> ("both", 0.0)."""
    m = mode(s_value)
    if m == "auto":
        sg, why = from_lineage(project, job_ref, log)
        log(f"[3d] ewald auto: {why}")
        return label(sg) if sg else "off", sg
    if m == "both":
        return "both", 0.0
    return m, sign(m)


def noise_of(mask, sym: str) -> dict:
    """compare()'s mask_fraction and sym_order for a mask (tensor) and a point group."""
    from . import abinitio as ab
    return dict(mask_fraction=float(mask.float().mean()), sym_order=int(len(ab.symmetry_ops(sym or "C1"))))


def measure_arm(h1, h2, mask) -> dict:
    """One arm's half maps in the arms' one mask: dict(curve = abinitio.corrected_masked_fsc (cpu), unmasked = the
    unmasked FSC (cpu), source = "masked", or "unmasked" when the corrected curve is FSC bridge rule 2's fallback for
    a mask too tight for the mask correction)."""
    from . import abinitio as ab
    f = ab.corrected_masked_fsc(h1, h2, mask)
    src = "unmasked" if (ab.fsc_info_of(f) or {}).get("source") == "unmasked" else "masked"
    return dict(curve=f.float().cpu(), unmasked=ab.fsc_maps(h1, h2).float().cpu(), source=src)


def one_support(arms: dict, log=print) -> dict:
    """{sign: curve} for compare() from {sign: measure_arm's dict}: every arm's corrected masked curve, or - when the
    rule-2 fallback set in for some arms and not for others - every arm's unmasked FSC. The fallback turns on a
    corrected value near 0.143 in the shells right past the randomisation shell (low resolution, where the curvature
    changes nothing), so arms of the same particles can fall on either side of it; a masked arm against an unmasked
    one differs by the mask, not by the sign, and compare() read that as a gain of the sign (refinechain._pin_source
    is the same rule for its rounds)."""
    if len({a["source"] for a in arms.values()}) > 1:
        log("[ewald] the mask is too tight for the mask correction in some arms and not in others (the corrected FSC "
            "fell back to the unmasked one there): every arm compared by its unmasked FSC")
        return {s: a["unmasked"] for s, a in arms.items()}
    return {s: a["curve"] for s, a in arms.items()}


def _arm_maps(vols: Sequence[Volume], regulariser: str) -> Sequence[torch.Tensor]:
    """Consume the two accumulators of one Ewald trial and return its real maps."""
    from .reconstruct import solve_halves

    if regulariser != "fixed":
        # Sampling weights depend on both halves.
        solve_halves(vols, regulariser=regulariser)
        for v in vols:
            v.free_acc()
        return vols[0].real(), vols[1].real()

    maps = []
    for v in vols:
        # Fixed weights are independent. The next half needs neither this
        # accumulator nor its Hermitian spectrum once we have the real map.
        solve_halves((v,), compact=True)
        v.free_acc()
        maps.append(v.real())
        v.ft = None
    return maps


def try_signs(clf, idx, A, t, half, sym: str, b: int, pad: int, grid_correct: bool, make_mask, ctf_p=None,
              weight=None, regulariser: str = "fixed", signs=(0.0, 1.0, -1.0), log=print) -> tuple[dict, object]:
    """Reconstruct the images idx at poses (A, t) in their halves once per sign (reconstruct.backproject: flat, +1, -1),
    each solved as Reconstruct solves them, and measure the corrected FSC of each in ONE mask - make_mask(h1, h2) of the
    first arm (flat), so the arms differ only in the insertion. Returns ({sign: corrected FSC (cpu)}, the mask)."""
    import time

    from .engine import release_cache
    from .reconstruct import backproject
    curves, mask = {}, None
    for s in signs:
        t0 = time.perf_counter()
        vols = backproject(clf, idx, A, t, half, sym, b, pad=pad, grid_correct=grid_correct, ctf_p=ctf_p, weight=weight,
                           ewald=float(s))
        h1, h2 = _arm_maps(vols, regulariser)
        del vols
        if mask is None:
            mask = make_mask(h1, h2)
        curves[float(s)] = measure_arm(h1, h2, mask)
        h1 = h2 = None
        release_cache()
        log(f"[ewald] {label(s)}: reconstructed and measured in {time.perf_counter() - t0:.1f} s")
    return one_support(curves, log), mask


def figure(path: str, curves: dict, box_a: float, apix: float, title_: str, r: dict):
    """The arms' corrected FSC curves (flat / +1 / -1) in one figure (plots3d.fsc_figure)."""
    from . import plots3d
    order = [0.0, 1.0, -1.0]
    cv = [(f"{label(s)}" + (" (kept)" if label(s) == r["best"] else ""),
           np.asarray(curves[s].cpu() if hasattr(curves[s], "cpu") else curves[s], float)) for s in order if s in curves]
    plots3d.fsc_figure(path, cv, box_a, apix, title_, heading="Ewald sphere correction: both signs",
                       warnings=[w for w in [warning(r)] if w])
