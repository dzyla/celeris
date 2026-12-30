# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-tilt corrections from a subtomogram refinement (celeris.tomo_ctfrefine), the shared pieces: the particles
of a tilt cut again from its image, their references (own half maps, re-cut or from the stacks), the offset and shift
scans, the half-set checks and the noise model, and making the jobs. Moved from celeris/tomo_ctfrefine.py (pure move);
celeris.tomo_ctfrefine re-exports every name.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import pathmap
from . import gpu
from .engine import ctf_2d, freqs
from .jobspec import params_of


def _base_tilts(project, job, S):
    """The tilt series to correct: the `tilts` input's (an earlier correction), else the extraction's."""
    from .tomo_io import TiltSeriesSet, image_frame_angles
    base = TiltSeriesSet.load(project, job.params["tilts"]) if job.params.get("tilts") else \
        TiltSeriesSet.load(project, S.extract_job)
    # strip-fitted angles of a TomoMotionCtf before tomo_io.CTF_ANGLE_MODEL 2 in the image frame for the fits (and the
    # astigmatism refit writes the image's); its summary says so (angles_turned)
    base.angles_turned = image_frame_angles(project, base, reader=job,
                                            log=lambda m: print(f"[{job.name}] {m}", flush=True))
    if [s["name"] for s in base.series] != [s["name"] for s in S.tp.ts_set.series] or \
            len(base.tilts["ts"]) != len(S.tp.ts_set.tilts["ts"]):
        raise ValueError("the tilts input must hold the same tilt series as the particles' extraction")
    # the extraction's hand override (TomoExtract hand +1 / -1) goes into the series this job writes: the fits are
    # made with it (tilt_particles), and a later extraction from this series with hand auto must keep it
    from .tomo_extract import hand_of
    over = getattr(S.tp, "hand", "auto") or "auto"
    if over != "auto":
        for ser in base.series:
            h = hand_of(ser, over)
            if float(ser.get("hand", -1)) != h:
                ser["hand"] = h
                print(f"[{job.name}] {ser['name']}: hand {h:+g} (the extraction's override) written into the corrected "
                      "series", flush=True)
    return base


def _save(project, job, base, log=print) -> list:
    """The corrected set saved, and its relion/ files; returns the RELION export's warnings (logged here) for the
    job's summary."""
    from .tomo_io import write_relion_tilt_series
    warns = []
    base.save(job)
    base.source = job.id            # (the frame of its angles judged as this job holds them: its own refits too)
    try:
        from .tomo_pick import relion_tomograms
        folder = os.path.join(job.path, "relion")
        os.makedirs(folder, exist_ok=True)
        t = write_relion_tilt_series(project, base, folder, tomograms=relion_tomograms(base, project), warns=warns)
        for w in warns:
            log(f"[{job.name}] warning: {w}")
        pathmap.replace(t, os.path.join(folder, "tomograms.star"))
        if "warp_n" in base.tilts and np.any(np.asarray(base.tilts["warp_n"]) > 0):
            # the warp is not in RELION's deformation model (other knots): only its mean is in each tilt's shift; the
            # particles cut from this job carry the rest in their own relion/motion.star (tomo_extract)
            log(f"[{job.name}] relion/tomograms.star: each tilt's alignment with its warp's mean shift; the warp itself "
                f"({int((np.asarray(base.tilts['warp_n']) > 0).sum())} tilts) is not in it - the particles a "
                "TomoExtract cuts from this job carry it, per particle, in their relion/motion.star")
    except Exception as e:                                       # noqa: BLE001 - RELION files are a convenience
        log(f"[{job.name}] relion/tomograms.star not written: {e!r}")
    return warns


def parabola(y: np.ndarray, j: int) -> float:
    """Offset (-0.5 .. 0.5) of the peak of the parabola through y[j - 1], y[j], y[j + 1] (0 at an edge)."""
    if j <= 0 or j >= len(y) - 1:
        return 0.0
    c = y[j - 1] - 2 * y[j] + y[j + 1]
    return float(np.clip(0.5 * (y[j - 1] - y[j + 1]) / c, -0.5, 0.5)) if c < 0 else 0.0


def start_shifts(project, job, S, local_shifts: bool = True) -> np.ndarray | None:
    """Per-image shifts (S.m, 2) Å the per-tilt fits cut the particles at (None: none): a TomoPolish with motion of
    the same refinement in the `tilts` input's lineage - its positions -, else the shifts the extraction cut the
    stacks at plus the refinement's own (local motion)."""
    from .tomo_warp import motion_job, pair_shifts
    if not local_shifts:
        return None
    mj = motion_job(project, job.params.get("tilts"), job.params.get("stacks"))
    if mj is not None:
        return pair_shifts(project, mj, S.img_uid, S.img_tilt_uid)
    return (S.eshift + S.ishift).numpy().astype(np.float64)


HELD_OUT_Z = 3.0                    # a half set's best offset is confirmed when the other half's correlation there is
                                    # >= this many standard deviations of its noise (z = C / sqrt(V / 2), V twice C's
                                    # noise variance: offset_check) and above both range ends


def first_zero_a(defocus_a: float, wavelength_a: float) -> float:
    """Resolution (Å) of the CTF's first zero at this defocus: 1 / k with k^2 = 1 / (lambda dF) (phase term only; the
    amplitude contrast moves it ~1 % finer, Cs nothing at these frequencies)."""
    return math.sqrt(max(wavelength_a * defocus_a, 0.0))


def band_passes_zero(hi_a: float, defocus_a: float, wavelength_a: float) -> bool:
    """Whether a fit band whose fine end is hi_a (Å) reaches past the first CTF zero of a tilt at defocus_a: only then
    does the defocus change the CTF's shape in the band (inside the first lobe it is nearly a scale, which the fit's
    free amplitude takes) - k_hi^2 >= 1 / (lambda dF)."""
    return defocus_a > 0 and hi_a <= first_zero_a(defocus_a, wavelength_a)


def half_indicator(half: np.ndarray) -> np.ndarray | None:
    """float32 1 for the particles of half set 2, 0 for half set 1 - TomoSet.half is 0 / 1 (an extraction's
    rlnRandomSubset 1 / 2 and a pose job's half are both read into it as 0 / 1); None when one half set has no
    particle here (no held-out check possible)."""
    h = np.asarray(half)
    if h.size and not np.isin(h, (0, 1)).all():
        raise ValueError(f"half sets must be 0 / 1 (TomoSet.half), got {sorted(set(np.unique(h).tolist()))}")
    h1 = (h == 1).astype(np.float32)
    return h1 if 0 < h1.sum() < len(h1) else None


CTF_GRIDS = 10              # float32 grids per particle that ctf_2d holds at its peak (df, the astigmatism's cosine,
                            # chi and their temporaries, the sine, the result): the full half-plane grid, not the band
OFFSET_BAND_ARRAYS = 12     # float32 band arrays per particle that offset_sums' terms hold at once (complex products,
                            # their real parts, the half-set products, the var column)


def _plan_free(dev) -> float:
    """Bytes the per-tilt fits may plan for on dev: engine.gpu_free on a GPU (CELERIS_VRAM_GB included), 8 GB on the
    CPU (as the polishing warp's batches)."""
    from .engine import gpu_free
    return float(gpu_free(dev)) if gpu.is_gpu(dev) else 8e9


def chunk_rows(n: int, per_row: float, dev) -> int:
    """Particles per chunk so that chunk x per_row bytes stays within half of what the device may still plan for
    (the tilt's resident spectra and projections are already allocated); at least 1, at most n."""
    return max(1, min(int(n), int(0.5 * _plan_free(dev) // max(1.0, float(per_row)))))


def ctf_band(p: torch.Tensor, optics, fy: torch.Tensor, fx: torch.Tensor, box_a: float, band: torch.Tensor):
    """ctf_2d(p, ...)[:, band] built in chunks of particles sized from the device's free memory: ctf_2d makes CTF_GRIDS
    full half-plane grids per particle before the band is cut (a bin-1, box-384 tilt with a few thousand particles
    asked for 1.9 GB more than a 24 GB card had). The CTF is computed per particle, element by element, so the chunks
    give the same values to the bit."""
    n, nb = len(p), int(band.sum())
    step = chunk_rows(n, 4.0 * (CTF_GRIDS * len(fy) * len(fx) + nb), p.device)
    if step >= n:
        return ctf_2d(p, optics, fy, fx, box_a, bfactor=None)[:, band]
    parts = [ctf_2d(p[i:i + step], optics, fy, fx, box_a, bfactor=None)[:, band] for i in range(0, n, step)]
    return torch.cat(parts, 0)


def offset_sums(x: torch.Tensor, mm: torch.Tensor, isig: torch.Tensor, h1: torch.Tensor, p: torch.Tensor, optics,
                fy: torch.Tensor, fx: torch.Tensor, box_a: float, band: torch.Tensor, dw: torch.Tensor,
                deltas: np.ndarray, shb: torch.Tensor | None = None, ns: int = 0, mo: torch.Tensor | None = None,
                cw: torch.Tensor | None = None, var: bool = False) -> np.ndarray:
    """One tilt's sums over the defocus offsets (D, 4): C(d) = sum Re(conj x w_d m) / s2 and P(d) = sum |w_d m|^2 / s2
    of all its particles, then of those with h1 = 1 (half set 2). x, mm (n, F) spectra and projections on the band,
    isig 1 / s2 per band frequency, p (n, 6) CTF parameters (U, V, angle, 0, B, scale), dw the dose weight. shb (F,)
    the band's shells: per shell instead, (D, 4, ns) - for envelope_profile.
    mo (n, F): the other half map's projections: P(d) = sum w_d^2 Re(m conj mo) / s2, the signal's power without the
    reference's own noise (|m|^2 holds it, and its share grows with frequency, so P(d) favoured offsets whose CTF
    zeros fall where the reference is noisiest); cw (F,): a weight on C's terms, the references' own filter (their
    FSC weight), so that C and P weigh each frequency alike (signal_power "halves"). var: two more columns (D, 6),
    V(d) = sum |w_d mm cw|^2 / s2 of all and of h1 = 1 - twice the noise variance of C(d) (offset_check's z): with mo
    it holds the reference's noise as P(d) does not (V = P without mo).
    The particles are taken in chunks sized from the device's free memory (chunk_rows); with one chunk (the tilt
    fits) the sums are the unchunked ones to the bit, with several they differ by float32 rounding of the partial
    sums (added in float64)."""
    xm = x.conj() * mm * isig
    if cw is not None:
        xm = xm * cw
    m2 = (mm * mo.conj()).real * isig if mo is not None else mm.abs() ** 2 * isig
    v2 = (mm.abs() * (cw if cw is not None else 1.0)) ** 2 * isig if var else None
    nc = 6 if var else 4
    wd = gpu.wide(x)                    # (float64; float32 on MPS, which has none)
    acc = torch.zeros((len(deltas), nc) + ((ns,) if shb is not None else ()), dtype=wd, device=x.device)
    n, nb = len(p), int(band.sum())
    step = chunk_rows(n, 4.0 * (CTF_GRIDS * len(fy) * len(fx) + OFFSET_BAND_ARRAYS * nb), x.device)
    for j, dlt in enumerate(deltas):
        q = p.clone()
        q[:, 0] += float(dlt)
        q[:, 1] += float(dlt)
        for i0 in range(0, n, step):
            sl = slice(i0, i0 + step)
            w = ctf_2d(q[sl], optics, fy, fx, box_a, bfactor=None)[:, band] * dw
            xm_, m2_, h1_ = xm[sl], m2[sl], h1[sl]
            if shb is not None:
                a_ = (xm_ * w).real
                b_ = m2_ * w * w
                vs = (a_.sum(0), b_.sum(0), (a_ * h1_[:, None]).sum(0), (b_ * h1_[:, None]).sum(0))
                if var:
                    c_ = v2[sl] * w * w
                    vs = vs + (c_.sum(0), (c_ * h1_[:, None]).sum(0))
                for i, v in enumerate(vs):
                    acc[j, i] += torch.zeros(ns, dtype=wd, device=x.device).index_add_(0, shb, v.to(wd))
                continue
            a_ = (xm_ * w).real.sum(1)
            b_ = (m2_ * w * w).sum(1)
            vs = [a_.sum(), b_.sum(), (a_ * h1_).sum(), (b_ * h1_).sum()]
            if var:
                c_ = (v2[sl] * w * w).sum(1)
                vs += [c_.sum(), (c_ * h1_).sum()]
            acc[j] += torch.stack(vs).to(wd)
    return acc.cpu().double().numpy()


ENVELOPE_B = np.arange(-600.0, 3000.0 + 1e-6, 25.0)   # Å^2: the envelopes the defocus scan profiles over


def envelope_profile(acc: np.ndarray, k_shell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The defocus scan's sums with the tilt's signal envelope profiled out: acc (D, 4, ns) per-shell sums of
    offset_sums, k_shell (ns,) 1/Å. For every offset d the envelope exp(-B k^2 / 4) (B on ENVELOPE_B, beyond the dose
    model and the tilt's own B) that maximises the profile likelihood C_B^2 / 2 P_B of all particles, and the sums
    (D, 4; D, 6 with offset_sums' var columns) at it (the half set's with the same B). Without it a tilt whose signal falls faster with frequency than the
    model's pulls the defocus: simulated tilts damped by an extra B of 720 Å^2 came out up to +707 Å from the true
    defocus, and the map at those defocus values was worse than with none fitted (FSC to the truth 8-13 shells 0.290
    vs 0.301; 0.359 at the true CTF). Also returns the chosen B per offset."""
    e = np.exp(-ENVELOPE_B[:, None] * (k_shell ** 2)[None] / 4)           # (NB, ns)
    C = acc[:, 0] @ e.T                                                    # (D, NB)
    P = acc[:, 1] @ (e * e).T
    prof = np.where((C > 0) & (P > 0), C * C / (2 * np.maximum(P, 1e-30)), 0.0)   # (P: may be <= 0 with halves)
    jb = np.argmax(prof, axis=1)
    eb = e[jb]                                                             # (D, ns)
    cols = [(acc[:, 0] * eb).sum(1), (acc[:, 1] * eb * eb).sum(1), (acc[:, 2] * eb).sum(1), (acc[:, 3] * eb * eb).sum(1)]
    if acc.shape[1] >= 6:                                                  # (offset_sums var: C's noise variance)
        cols += [(acc[:, 4] * eb * eb).sum(1), (acc[:, 5] * eb * eb).sum(1)]
    return np.stack(cols, axis=1), ENVELOPE_B[jb]


def held_out_z(cr: np.ndarray, vr: np.ndarray, j: int) -> float:
    """z = C / sqrt(V / 2) of a half set's sums at grid point j: V / 2 the variance of C under noise (offset_sums var;
    P where the reference's power is |m|^2); 0 when V <= 0."""
    return float(cr[j] / math.sqrt(vr[j] / 2)) if vr[j] > 0 else 0.0


def offset_check(cr_a: np.ndarray, pw_a: np.ndarray, cr_b: np.ndarray, pw_b: np.ndarray, deltas: np.ndarray,
                 z_min: float = HELD_OUT_Z, vr_a: np.ndarray | None = None,
                 vr_b: np.ndarray | None = None) -> tuple[bool, str]:
    """Whether one tilt's defocus offset is determined, from its two half sets' sums C(d), P(d) over the offset grid
    (profile likelihood C^2 / 2P for C > 0): each half's best offset must be inside the range and, in the OTHER half,
    score above that half's score at both range ends with a correlation z = C / sqrt(V / 2) >= z_min there (pure noise:
    z ~ N(0, 1)), and the two halves' offsets must agree within max(4 grid steps, a quarter of defocus_range_a: the
    +- half-width, 500 Å for +-2000 Å). Returns (ok, reason): "" / "edge" / "held_out" / "halves". vr_a, vr_b: each
    half's V(d) (offset_sums var: twice C's noise variance); None: P(d) - right only for a reference power |m|^2. With
    signal_power halves P = sum w^2 Re(m conj mo) holds no reference noise while C's noise does (C weighted by the
    references' filter): z = C / sqrt(P / 2) had a standard deviation sqrt(2 / (1 + FSC)) on noise, 1.22 at a
    references' FSC of 0.2 (tests/test_tomo_ctf_identifiable.py), so z >= 3 was z >= 2.3 there."""
    D = len(deltas)
    def prof(cr, pw):                                          # (pw may be <= 0 with signal_power halves)
        return np.where((cr > 0) & (pw > 0), cr ** 2 / (2 * np.maximum(pw, 1e-30)), 0.0)
    sa, sb = prof(cr_a, pw_a), prof(cr_b, pw_b)
    ja, jb = int(np.argmax(sa)), int(np.argmax(sb))
    if ja in (0, D - 1) or jb in (0, D - 1):
        return False, "edge"
    vr_a = pw_a if vr_a is None else vr_a
    vr_b = pw_b if vr_b is None else vr_b
    for j, cr, vr, sc in ((ja, cr_b, vr_b, sb), (jb, cr_a, vr_a, sa)):
        z = held_out_z(cr, vr, j)
        if not (z >= z_min and sc[j] > max(sc[0], sc[-1])):
            return False, "held_out"
    step = float(np.min(np.diff(deltas))) if D > 1 else 0.0
    half_width = 0.5 * float(deltas[-1] - deltas[0])           # defocus_range_a
    if abs(deltas[ja] - deltas[jb]) > max(4 * step, 0.25 * half_width):
        return False, "halves"
    return True, ""


NUISANCE_Z = 4.0                    # a tilt's own shift is taken out of the defocus scan when its correlation peak
                                    # stands this many robust standard deviations above the map outside the window
                                    # (the largest of ~100 window pixels of noise alone: ~2.5)


def shift_window(box: int, apix_b: float, range_a: float) -> np.ndarray:
    """(box, box) bool: the pixels of a centred correlation map within range_a (Å) of no shift (at least one pixel)."""
    r_ = np.arange(box) - box // 2
    return np.sqrt(r_[:, None] ** 2 + r_[None, :] ** 2) <= max(1.0, range_a / apix_b)


def tilt_shift(x: torch.Tensor, wm: torch.Tensor, isig: torch.Tensor, bix: torch.Tensor, box: int, win: np.ndarray,
               apix_b: float) -> tuple[np.ndarray, float]:
    """The shift (x, y) Å of one tilt's particles against their model: the peak, inside the window, of the summed
    correlation of the spectra x (n, F) with the model wm (n, F: CTF x dose weight x projection) on the band (bix its
    indices in the flattened half spectrum), as TomoPolish finds a tilt's shift. Also the peak's height above the
    map's median in robust standard deviations of the map outside the window (0 when there is no map outside it)."""
    bh = box // 2 + 1
    G = torch.zeros(box * bh, dtype=torch.complex64, device=x.device)
    G[bix] = (wm.conj() * x * isig).sum(0)                      # conj(model) x: peaks at the particles' offset
    cc = torch.fft.irfft2(G.reshape(box, bh), s=(box, box))
    cc = torch.roll(cc, (box // 2, box // 2), (-2, -1)).cpu().numpy()
    cm = np.where(win, cc, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(cm)), cm.shape)
    out = cc[~win]
    z = 0.0
    if out.size:
        med = float(np.median(out))
        sd = 1.4826 * float(np.median(np.abs(out - med)))
        z = float((cc[iy, ix] - med) / sd) if sd > 0 else 0.0
    t = np.array([(ix - box // 2 + parabola(cc[iy, :], ix)) * apix_b,
                  (iy - box // 2 + parabola(cc[:, ix], iy)) * apix_b])
    return t, z


def shift_spectra(x: torch.Tensor, t_a, kx: torch.Tensor, ky: torch.Tensor) -> torch.Tensor:
    """Spectra x (n, F) of images that sit t_a = (x, y) Å off their model, moved back onto it (kx, ky: the band's
    frequencies, 1/Å): tilt_shift of the result is zero."""
    ph = (2 * math.pi) * (kx * float(t_a[0]) + ky * float(t_a[1]))
    return x * torch.complex(torch.cos(ph), torch.sin(ph))


def scan_with_shift(scan, x: torch.Tensor, model, isig: torch.Tensor, bix: torch.Tensor, box: int, win: np.ndarray,
                    apix_b: float, kx: torch.Tensor, ky: torch.Tensor, deltas: np.ndarray) -> tuple:
    """A tilt's defocus scan with the tilt's own image shift as a nuisance parameter. A tilt whose alignment shift is
    off by t has its particles' spectra turned by exp(-2 pi i k t) against the model: the correlation C(d) then
    carries cos(2 pi k t), negative at high frequency, and the scan prefers the defocus whose CTF changes sign
    there - both half sets alike, so the held-out check confirms it. The shift is the peak of the tilt's summed
    correlation (tilt_shift) at the input defocus, taken out of the spectra when the peak is significant
    (NUISANCE_Z); the scan is then made, and when its best offset is not zero the shift is found once more with the
    CTF at that offset and the scan repeated. scan(x) -> (acc, plain) the sums of offset_sums; model(d) -> (n, F) the
    model (CTF at offset d x dose weight x projections). Returns (x moved, acc, plain, shift (x, y) Å, z)."""
    def prof(a):
        cr, pw = a[:, 0], a[:, 1]
        return np.where((cr > 0) & (pw > 0), cr ** 2 / (2 * np.maximum(pw, 1e-30)), 0.0)
    D = len(deltas)
    k0 = int(np.argmin(np.abs(deltas)))
    total = np.zeros(2)
    t, z = tilt_shift(x, model(0.0), isig, bix, box, win, apix_b)
    if z >= NUISANCE_Z:
        x = shift_spectra(x, t, kx, ky)
        total += t
    acc, plain = scan(x)
    j = int(np.argmax(prof(acc)))
    if j != k0 and 0 < j < D - 1:                                # the peak again, with the CTF the scan prefers
        t2, z2 = tilt_shift(x, model(float(deltas[j])), isig, bix, box, win, apix_b)
        if z2 >= NUISANCE_Z and float(np.hypot(*t2)) > 0.05 * apix_b:
            x = shift_spectra(x, t2, kx, ky)
            total += t2
            z = max(z, z2)
            acc, plain = scan(x)
    return x, acc, plain, total, z


def shifted_copy(base, shift: np.ndarray):
    """The tilt series `base` with shift (T, 2) Å added to its tilts' alignment shifts, in memory only (its tilt
    table copied; base itself and what a job saves stay as they are)."""
    import copy
    geo = copy.copy(base)
    geo.tilts = dict(base.tilts)
    geo.tilts["x_shift_a"] = np.asarray(base.tilts["x_shift_a"], np.float64) + shift[:, 0]
    geo.tilts["y_shift_a"] = np.asarray(base.tilts["y_shift_a"], np.float64) + shift[:, 1]
    return geo


def polished_already(project, job) -> bool:
    """Whether the job's `tilts` input is a TomoPolish of the same refinement (its tilt shifts were fitted against
    these half maps: nothing to look for again)."""
    try:
        t = project.job(job.params.get("tilts"))
        return t.type == "TomoPolish" and str(t.params.get("stacks")) == str(job.params.get("stacks"))
    except Exception:                                            # noqa: BLE001 - no tilts input
        return False


def tilt_shifts(project, job, s, S, rj, refs, band, box: int, bin_: float, box_a: float, base, dev, range_a: float,
                log=print) -> tuple[np.ndarray, np.ndarray]:
    """Every tilt's own shift (T, 2) Å against the refinement's half maps (TomoPolish's per-tilt fit: the peak of the
    summed correlation of the tilt's particles with their projections, within range_a), 0 where the peak is not
    significant (NUISANCE_Z) or the tilt has too few particles; and which tilts were looked at (T,) bool. Nothing
    is written: TomoCtfRefine cuts its particles and makes its references at these shifts, so that a tilt series
    not yet polished does not give it references blurred by the tilts' shift errors."""
    from .tomo_extract import dose_weight
    T = len(base.tilts["ts"])
    win = shift_window(box, box_a / box, range_a)
    fy0, fx0 = freqs(box, dev)
    ns = int(torch.round(torch.sqrt(fy0[:, None] ** 2 + fx0[None, :] ** 2)[band]).max()) + 1

    def make(d, bd):
        fy_, fx_ = freqs(box, d)
        kk_ = torch.sqrt(fy_[:, None] ** 2 + fx_[None, :] ** 2)
        return dict(dev=d, band=bd, fy=fy_, fx=fx_, shb=torch.round(kk_[bd]).long(), kb=(kk_ / box_a)[bd],
                    bix=torch.nonzero(bd.reshape(-1)).squeeze(1))

    def fit(c, r, x, mm, p, dose, info):
        isig = _noise(x, c["shb"], ns)
        op = S.optics_of(info["ts"])
        w = ctf_band(p, op, c["fy"], c["fx"], box_a, c["band"]) * \
            dose_weight(c["kb"], torch.tensor([dose], device=c["dev"]), op.voltage_kv)[0]
        t, z = tilt_shift(x, w * mm, isig, c["bix"], box, win, box_a / box)
        return t if z >= NUISANCE_Z else np.zeros(2)
    shift, seen = np.zeros((T, 2)), np.zeros(T, bool)
    for r, t in per_tilt(project, job, s, S, rj, refs, band, box, bin_, box_a, dev, make, fit, log,
                         local_shifts=s.local_shifts, ctf_set=base).items():
        shift[r], seen[r] = t, True
    return shift, seen


def tilt_particles(project, job, S, refs, box: int, bin_: float, band: torch.Tensor, dev, min_particles: int,
                   log=print, local_shifts: bool = True, ctf_set=None, shifts: np.ndarray | None = None, series=None,
                   images=None, cut=None, other_half: bool = False, other_offset_a=None):
    """Per tilt seen by at least min_particles particles: yields (row, x, m, p, dose, apix_b, info) - row in the
    extraction's tilt series, x the particles' spectra on the band (n, F) (cut afresh from the tilt image at the
    refined positions, box x bin tilt-image pixels Fourier-cropped to box, white, no CTF), m the projections of their
    own half maps at their poses on the band, p their CTF parameters (n, 6: U, V at their depth, angle, 0, 0, scale),
    info dict(seen: the particles (indices into S), xy: where they were cut (n, 2) tilt-image px, shape: the tilt
    image's (ny, nx), ts: the tilt series - its optics: S.optics_of(ts)). The refined positions are projected with ctf_set's geometry and image warp (tomo_warp; else
    the extraction's) and, local_shifts,
    by per-image shifts (local motion: `shifts` (S.m, 2) Å, default start_shifts), as TomoExtract cuts them. ctf_set:
    the tilt series whose
    CTF (defocus, astigmatism, scale, B-factor) the fits start from (the job's base: an earlier TomoCtfRefine given as
    `tilts`, whose values the job then corrects), else the extraction's. series: only that tilt series' tilts.
    images: the tilt series whose tilt images are read (TomoPolish frame_motion: its own, summed again), else the
    extraction's. cut(ts, row, xy, apix, geometry, band): instead of reading and cutting the tilt image, x = what it
    returns (TomoPolish frame_motion: the frames' spectra, one group at a time); None skips the tilt. refs None: no
    projections (mm left empty; recut_references). info["C"]: the images' composite rotations. other_half: also
    info["mo"], the projections of the OTHER half map at their poses (a reference without the particle's own noise:
    dose_bfactor); other_offset_a: the translation of half map 2 against half map 1 (Å, tomo_refine.half_offset_a),
    taken out of those projections (each other half registered onto the particle's own)."""
    import mrcfile
    from .tomo_align import mic_apix
    from .tomo_extract import ExtractGeometry, ctf_scale, extract_tilt, hand_of, project_px
    from .tomo_refine import refined_positions
    from .tomo_warp import warp_shifts
    src = S.tp.ts_set
    # positions in the base tilt series (its shifts and warp: an earlier TomoPolish given as `tilts` has moved the
    # particles there, and this job's corrections are added to it), the images and pixel sizes the extraction's
    geo = src if ctf_set is None else ctf_set
    ish = shifts if shifts is not None else start_shifts(project, job, S, local_shifts)
    g = ExtractGeometry(bin_, box, box, invert=True, premultiply=False, circle_crop=False)
    X_all = refined_positions(S)
    pid = S.pid.numpy()
    if other_half and other_offset_a is not None and np.any(other_offset_a):
        from .engine import TWO_PI, freqs
        fy_, fx_ = freqs(box, dev)
        fxb_ = fx_[None, :].expand(box, box // 2 + 1)[band]
        fyb_ = fy_[:, None].expand(box, box // 2 + 1)[band]
        d_o = torch.as_tensor(np.asarray(other_offset_a, np.float32), device=dev)
    else:
        d_o = None
    for ts in (np.unique(S.ts) if series is None else [series]):
        ts = int(ts)
        ser = src.series[ts]
        rows, A, sh = geo.geometry(ts)
        k_ser = np.flatnonzero(S.ts == ts)
        apix = mic_apix(project, src, ts)
        img_set = src if images is None else images
        with mrcfile.open(img_set.file(project, ts, "micrograph", rows[0]), header_only=True, permissive=True) as m:
            shape = (int(m.header.ny), int(m.header.nx))
        xy, depth = project_px(A, sh, X_all[k_ser], apix, shape)
        xy = xy + warp_shifts(geo, rows, xy, shape) / apix
        hand = hand_of(ser, getattr(S.tp, "hand", "auto"))     # (the extraction's hand override, as it cut them)
        cs = src if ctf_set is None else ctf_set
        from .tomo_io import ctf_origin_offset
        d0 = ctf_origin_offset(cs.series[ts], A, sh, hand)     # (a strip fit's defocus: the image centre's)
        du, dv = cs.column("defocus_u")[rows] + d0, cs.column("defocus_v")[rows] + d0
        ang = cs.column("defocus_angle")[rows]
        scl = ctf_scale(cs, rows)
        bf = np.nan_to_num(cs.column("ctf_bfactor", default=0.0)[rows])
        pre = np.asarray(src.tilts["pre_exposure"], np.float64)[rows]
        img_sel = np.isin(pid, k_ser)
        for t, r in enumerate(rows):
            seen = np.unique(pid[img_sel & (S.tilt_row == r)])           # particles with an image of this tilt
            if len(seen) < min_particles:
                continue
            loc = np.searchsorted(k_ser, seen)
            xy_t = xy[t, loc]
            if ish is not None:                                          # the images' own shifts (Å)
                im_k = np.flatnonzero(img_sel & (S.tilt_row == r))
                d = np.zeros((len(seen), 2))
                d[np.searchsorted(seen, pid[im_k])] = ish[im_k]
                xy_t = xy_t + d / apix
            if cut is not None:
                x = cut(ts, int(r), xy_t, apix, g, band)
                if x is None:
                    continue
            else:
                with mrcfile.open(img_set.file(project, ts, "micrograph", r), permissive=True) as m:
                    im = torch.as_tensor(np.array(m.data, np.float32), device=dev)
                # cut and transformed in chunks sized from the free memory: the whole tilt's boxes and their
                # spectra at bin 1, box 384 are several GB before the band is kept
                ob = int(g.out_box)
                step = chunk_rows(len(xy_t), 4.0 * 3 * ob * ob + 8.0 * int(band.sum()), dev)
                x = torch.cat([torch.fft.rfft2(extract_tilt(im, xy_t[i:i + step], apix, g), norm="forward")[:, band]
                               for i in range(0, max(len(xy_t), 1), step)], 0)
                del im
            C = torch.as_tensor(A[t], dtype=torch.float32, device=dev) @ (S.Ms[seen] @ S.Mp[seen]).to(dev)
            mm = torch.empty_like(x) if torch.is_tensor(x) else \
                torch.empty((len(seen), int(band.sum())), dtype=torch.complex64, device=dev)
            half = S.half[seen].numpy()
            mo = torch.empty_like(mm) if other_half else None
            for h in ((0, 1) if refs is not None else ()):
                k = np.flatnonzero(half == h)
                if len(k):
                    mm[torch.as_tensor(k, device=dev)] = refs[h].project(C[torch.as_tensor(k, device=dev)], band)
                    if other_half:
                        kk = torch.as_tensor(k, device=dev)
                        po = refs[1 - h].project(C[kk], band)
                        if d_o is not None:     # half 2 = half 1 moved by d: onto half 1 by -d, half 1 onto 2 by +d
                            po = register_other(po, C[kk], -d_o if h == 0 else d_o, fxb_, fyb_,
                                                TWO_PI / (box * apix * bin_))
                        mo[kk] = po
            n = len(seen)
            p = np.zeros((n, 6), np.float32)
            p[:, 0] = du[t] + hand * depth[t, loc]
            p[:, 1] = dv[t] + hand * depth[t, loc]
            p[:, 2], p[:, 4], p[:, 5] = ang[t], bf[t], scl[t]
            yield int(r), x, mm, torch.as_tensor(p, device=dev), float(pre[t]), apix * bin_, \
                dict(seen=seen, xy=xy_t, shape=shape, ts=ts, Y=X_all[k_ser][loc] @ A[t].T, C=C,
                     **({"mo": mo} if other_half else {}))


def _series_name(S, ts: int) -> str:
    """Tilt series ts's name (a worker's log lines carry it), else its number."""
    try:
        return str(S.tp.ts_set.series[int(ts)]["name"])
    except Exception:                                           # noqa: BLE001 - only a label
        return f"series {int(ts)}"


HALF_OFFSET_WARN_PX = 0.5   # a shift between the half maps above this (px at the fit's box) is reported as a warning


def register_other(P: torch.Tensor, C: torch.Tensor, d: torch.Tensor, fxb: torch.Tensor, fyb: torch.Tensor,
                   ph: float) -> torch.Tensor:
    """Projections P (n, F) of a map at orientations C (n, 3, 3) as those of the map moved by d (3,) Å in its own frame:
    the image moves by (C d)_xy (frequencies fxb, fyb of F in cycles / box, ph = 2 pi / box Å)."""
    s_ = C.to(P.device) @ d.to(P.device, torch.float32)
    return P * torch.exp(-1j * ph * (fxb[None] * s_[:, 0, None] + fyb[None] * s_[:, 1, None]))


RECUT_CHUNK_BYTES = 1 << 28   # recut_references: dense spectra of at most this many bytes inserted at once


def recut_references(project, job, s, S, rj, band, box: int, bin_: float, box_a: float, dev, ctf_set=None,
                     log=print, pad: int = 2) -> tuple:
    """Half maps for the per-tilt fits reconstructed from the particles cut again from the tilt images at the fit's box
    (tilt_particles' cuts, the same images the fits compare), each image times its CTF x dose weight at the ctf_set's
    values and its depth, inserted at its pose into its half set's map (the refinement's symmetry), solved. The refinement's own half maps come from its stacks, which
    TomoExtract crops after premultiplying by the CTF: a crop smaller than the CTF's delocalisation leaves their
    transfer oscillating with frequency (simulated, 15000 Å defocus, crop 112 of 192 Å: half-map / truth amplitude
    3.6, 5.7, 3.8, 1.4, 6.2, 1.9 over 22 - 11 Å), and the defocus fit, which compares uncropped cuts with them,
    traded the defocus against it (all tilts -100 Å off, true 0). Returns the two real half maps and the refinement's
    mask at the fit's box (tomo_refine.half_maps_at's form). pad: the reconstructions' padding (1 when 2x-padded
    accumulators do not fit: gridding-corrected). Runs on dev alone (the job's other GPUs wait for it)."""
    from . import abinitio as ab
    from . import tomo_refine as tf
    from .tomo_extract import dose_weight
    summ = project.summary_of(rj) or {}
    sym = str(summ.get("sym") or rj.params.get("sym") or "C1")
    ops = ab.symmetry_ops(sym).to(dev)
    after = len(ops) > 1
    fy, fx = freqs(box, dev)
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    kb = (kk / box_a)[band]
    kmax = min(box / 2 - 1, float(kk[band].max()) + 2)
    bh = box // 2 + 1
    vols = [ab.Volume(box, dev, pad=pad, grid_correct=True, spectrum=False) for _ in (0, 1)]
    for v in vols:
        v._acc()
    n_img = 0
    for r, x, _, p, dose, _a, info in tilt_particles(project, job, S, None, box, bin_, band, dev, s.min_particles, log,
                                                    ctf_set=ctf_set, local_shifts=s.local_shifts):
        op = S.optics_of(info["ts"])
        w = ctf_band(p, op, fy, fx, box_a, band) * dose_weight(kb, torch.tensor([dose], device=dev),
                                                                           op.voltage_kv)[0]
        half = S.half[info["seen"]].numpy()
        step = max(1, int(RECUT_CHUNK_BYTES // (box * bh * 12)))     # (complex64 X + float32 W per image)
        for h in (0, 1):
            idx = np.flatnonzero(half == h)
            for i0 in range(0, len(idx), step):
                k = torch.as_tensor(idx[i0:i0 + step], device=dev)
                X = torch.zeros((len(k), box, bh), dtype=torch.complex64, device=dev)
                W = torch.zeros((len(k), box, bh), dtype=torch.float32, device=dev)
                X[:, band] = x[k] * w[k]
                W[:, band] = w[k] * w[k]
                vols[h].insert(X, W, info["C"][k], kmax=kmax, ops=None if after else ops)
                del X, W
        n_img += len(x)
        del x
    for v in vols:
        if after:
            v.symmetrize(ops)
        ab._regularise_solve(v, 0.02)
        v.free_acc()
    _, _, mask = tf.half_maps_at(project, rj, S, box, dev, apix=box_a / box)
    h1, h2 = vols[0].real(), vols[1].real()
    del vols
    log(f"[{job.name}] references: half maps of {n_img:,} images cut again at box {box} ({box_a:.0f} Å; the stacks "
        f"{S.box_a:.0f} Å), {sym}")
    return h1, h2, mask


REFERENCE_MASKS = ("sphere", "solvent")


def reference_mask(s) -> str:
    v = getattr(s, "reference_mask", "solvent")
    if v not in REFERENCE_MASKS:
        raise ValueError(f"reference_mask must be one of {', '.join(REFERENCE_MASKS)}, not {v!r}")
    return v


def sphere_radius_a(rj, S, box: int, box_a: float) -> float:
    """reference_mask "sphere": 1.2 x the particle's radius (the refinement's diameter_a, else 0.8 x the stacks'
    box), at most the fit's box less 3 pixels."""
    diam = float(rj.params.get("diameter_a") or 0.0) or 0.8 * S.box_a
    return min(0.6 * diam, (box / 2 - 3) * box_a / box)


def reference_sphere(rj, S, box: int, box_a: float, dev) -> torch.Tensor:
    from . import abinitio as ab
    return ab.sphere_mask(box, sphere_radius_a(rj, S, box, box_a) * box / box_a, 3.0, dev)


SIGNAL_POWERS = ("halves", "reference")


def signal_power(s) -> str:
    v = getattr(s, "signal_power", "reference")
    if v not in SIGNAL_POWERS:
        raise ValueError(f"signal_power must be one of {', '.join(SIGNAL_POWERS)}, not {v!r}")
    return v


def use_recut(s, S, box_a: float) -> bool:
    """fit_reference "auto": cut again when the stacks (S.box_a: their cropped box, Å) are smaller than the fit's
    box."""
    mode = getattr(s, "fit_reference", "refinement")
    if mode not in REFERENCES:
        raise ValueError(f"fit_reference must be one of {', '.join(REFERENCES)}, not {mode!r}")
    if mode != "auto":
        return mode == "recut"
    return S.box_a < box_a * (1 - 1e-3)


REFERENCES = ("auto", "recut", "refinement")


def per_tilt(project, job, s, S, rj, refs, band, box: int, bin_: float, box_a: float, dev, make, fit, log=print,
             refs_for=None, **kw) -> dict:
    """fit(ctx, r, x, mm, p, dose, info) for every tilt tilt_particles yields: {row: result}. The tilt series are
    shared among the job's GPUs (its gpus setting: gpu.job_devices, multigpu.map_devices; each GPU its own copy of
    the half-map references, the same arithmetic), ctx = make(device, band on it) per GPU; one GPU: in order on dev.
    Each tilt's fit is its own (the job combines them after), so the results are the one GPU's."""
    from .multigpu import describe, map_devices
    devs = gpu.job_devices(getattr(s, "gpus", "auto"))
    out = {}
    if len(devs) == 1:
        ctx = make(dev, band)
        for r, x, mm, p, dose, _, info in tilt_particles(project, job, S, refs, box, bin_, band, dev, s.min_particles,
                                                        log, **kw):
            out[r] = fit(ctx, r, x, mm, p, dose, info)
            del x, mm
        return out
    from . import progress
    from . import tomo_refine as tf
    from .multigpu import UnitLog
    series = [int(t) for t in np.unique(S.ts)]
    log(f"[{job.name}] {len(series)} tilt series on {describe(devs)}, one at a time on each")
    steps = progress.Steps(len(series), "tilt series fitted", log=log, tag=f"[{job.name}]", what="tilt series",
                           workers=len(devs))
    ulog = UnitLog(log)                                          # each worker's lines name its tilt series
    pad = getattr(refs[0], "pad", 2)
    if kw.get("shifts") is None:                                 # the images' own shifts, read once for all series
        kw["shifts"] = start_shifts(project, job, S, kw.get("local_shifts", True))

    import threading
    lock, given, home = threading.Lock(), [False], gpu.here(dev)

    def init(d):                                                 # the job's references to one worker on their GPU
        with lock:
            mine = not given[0] and gpu.here(d) == home
            given[0] = given[0] or mine
        if mine:
            return d, refs, band, make(d, band)
        rd = refs_for(d)[0] if refs_for is not None else \
            tf.own_half_references(project, rj, S, box, d, apix=box_a / box, pad=pad)[0]
        bd = band.to(d)
        return d, rd, bd, make(d, bd)

    def work(st, ts):
        d, rd, bd, ctx = st
        res = {}
        for r, x, mm, p, dose, _, info in tilt_particles(project, job, S, rd, box, bin_, bd, d, s.min_particles, ulog,
                                                        series=ts, **kw):
            res[r] = fit(ctx, r, x, mm, p, dose, info)
            del x, mm
        return res

    def took(ts, res):
        out.update(res)
        steps(steps.i + 1)
    map_devices(devs, series, work, done=took, init=init, label=lambda ts: _series_name(S, ts), log=ulog,
                steps=steps)
    return out


def _setup(project, job, s, log=print, own_references=None):
    """own_references(S, box_a) -> bool: whether the refinement's own half-map references are needed (TomoCtfRefine
    version 3 makes its own: then refs and fsc are None); default yes (TomoPolish)."""
    from . import tomo_refine as tf
    dev = gpu.default()
    rj = project.job(job.params["stacks"])
    S = tf.TomoSet.load(project, rj, dev, log=log, images=False)
    tf.scales_ignored(S, f"{job.type} (per-tilt fits over all particles)", log)
    if S.ctf_mode != "fitted":     # (the fits model the raw tilt images by the fitted CTF x the half maps, which a
        raise ValueError(          # flip / none extraction left uncorrected: the CTF would count twice)
            f"{job.name}: {rj.name}'s particles were extracted with ctf {S.ctf_mode} (TomoExtract): {job.type} fits "
            "the CTF / motion against CTF-corrected half maps - extract with ctf fitted and refine those first")
    bin_ = float(s.bin or S.tp.bin)
    box = int(s.box or S.tp.box)
    apix_b = S.tp.apix / S.tp.bin * bin_
    summ = project.summary_of(rj) or {}
    hi = s.max_res_a or tf.working_resolution(summ) or 2.2 * apix_b     # (the last iteration's mask's: as before)
    hi = max(hi, 2.05 * apix_b)
    nk = int(tf.band_of(box, box * apix_b, s.min_res_a, hi, "cpu").sum())
    if not nk:                                                  # (an empty band failed later in a max() of nothing)
        raise ValueError(f"{job.name}: nothing to fit between min_res_a {s.min_res_a:g} Å and {rj.name}'s "
                         f"resolution {hi:.1f} Å: set min_res_a coarser than {hi:.0f} Å (e.g. {2 * hi:.0f} Å), or "
                         "refine to a finer resolution first")
    # 2x-padded references that do not fit: unpadded ones, made after the except block has ended (gpu.retry_on_oom:
    # inside it the failed attempt's half maps, mask and partial Volume were still held, and the unpadded retry ran
    # out of memory too - box 512 on a 24 GB card)
    box_a = box * apix_b
    refs = fsc = None
    if own_references is None or own_references(S, box_a):
        refs, fsc = gpu.retry_on_oom(
            lambda: tf.own_half_references(project, rj, S, box, dev, apix=apix_b),
            lambda: tf.own_half_references(project, rj, S, box, dev, apix=apix_b, pad=1),
            on_oom=lambda e_: log(f"[{job.name}] no GPU memory for 2x-padded references at box {box}: unpadded "
                                  "(gridding-corrected)"))
    band = tf.band_of(box, box_a, s.min_res_a, hi, dev)
    base = _base_tilts(project, job, S)
    log(f"[{job.name}] {S.n:,} particles of {rj.name}; particles cut again from the tilt images at bin {bin_:g}, box "
        f"{box} ({box_a:.0f} Å); fit {s.min_res_a:.0f}-{hi:.1f} Å")
    return S, rj, refs, band, box, bin_, box_a, hi, base, dev, fsc


def fit_limit(fsc, box_a: float) -> float:
    """Finest resolution (Å) a per-tilt model fit uses: min(1 / d(FSC 0.2), 1 / (1.15 d(FSC 0.143))) of the half
    maps - beyond it the references are mostly noise and a shared field would fit it."""
    from .maputil import resolution_from_fsc
    return max(resolution_from_fsc(fsc, box_a, 0.2, rule="first_below"),        # (a fit band: unchanged)
               1.15 * resolution_from_fsc(fsc, box_a, 0.143, rule="first_below"))


def _noise(x: torch.Tensor, shb: torch.Tensor, ns: int) -> torch.Tensor:
    """1 / s2 per band frequency: the particles' mean |x|^2 per shell."""
    p = torch.zeros(ns, device=x.device).index_add_(0, shb, (x.abs() ** 2).sum(0))
    c = torch.zeros(ns, device=x.device).index_add_(0, shb, torch.full_like(shb, len(x), dtype=torch.float32))
    s2 = p / c.clamp_min(1)
    return 1.0 / s2[shb].clamp_min(1e-30)


# the scratch copy is of particle stacks (scratch.local_path); these jobs read the tilt images themselves: the setting
# did nothing here - off the forms, any value but the default refused (jobspec.coerce)
NO_SCRATCH = "it reads the tilt-series images, not particle stacks: nothing is copied to the scratch disk"


def _make(project, jtype, stacks, tilts, s, label):
    from .tomojobs import ensure_types
    from .tomo_refine import extraction_of
    ensure_types()
    rj = project.job(stacks)
    ej = extraction_of(project, rj)
    tj = project.job(tilts) if tilts not in (None, "", 0) else None
    return project.new_job(jtype, dict(params_of(s), stacks=rj.id, extract=ej.id, tilts=None if tj is None else tj.id),
                           [rj] + ([tj] if tj is not None else []), label or f"on{rj.id:03d}")
