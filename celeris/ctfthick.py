# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sample tilt and an upper bound on its thickness from the CTF (Elferich et al. 2024, CTFFIND5): lamellae, tilt series.

Tilt. A tilted specimen's defocus changes across the image: preprocess.patch_defocus fits a plane to the defocus of
grid x grid regions; the tilt angle is arctan of its slope and the tilt axis is perpendicular to its gradient
(EMPIAR-11854 lamella tilt images: within 2.8 deg of CTFFIND5's tilt angle on average, 3.5 deg median of its axis;
scripts/ctf_thickness_eval.py).

Thickness. A specimen of thickness t spreads its scatterers over defocus values d .. d + t; the power spectrum is the
average of the CTF^2 over that range (McMullan et al. 2015):

    CTF_t^2(k) = 1/2 [1 - sinc(xi) cos(2 chi(k))],    xi = pi lambda t |k|^2,  sinc(x) = sin(x) / x

with chi the phase of the thin-sample CTF (amplitude contrast included; cos 2 chi = 1 - 2 CTF^2). The Thon rings fade
towards the first node xi = pi (|k|^2 = 1 / (lambda t)). t is fitted, with a defocus offset, to the tilt-corrected
spectrum (each tile's spectrum read at k sqrt(d_mean / d_tile), CTFFIND5's correction; the Cs term is not rescaled) by
the CTF fit's model (preprocess._fit_score: sqrt spectrum = smooth background + non-negative envelope linear in |k|
x CTF_t^2): a grid over thickness and defocus, then finer grids. With so stiff an envelope the fading of the rings
places the node, as in CTFFIND5's search. Rings also fade for other reasons (a low exposure, motion), and then before
the node, so the node lies at or beyond where it was placed and the sample is at most that thick: what is reported
is that upper bound (thickness_max). On 28 tilt images of 4 EMPIAR-11854 lamellae it was 1.4 - 2.6 x the tomograms'
thickness and above it on all 28.

Research switch (CELERIS_THICKNESS_FIT=1, off by default): the summary also gives the fitted thickness as a reading,
with whether rings were seen past the node (node_seen; there the thick model's rings are the thin model's turned
over, tested with a free envelope). It awaits a data set with known thickness and rings past the node.

The thickness is the beam's path through the specimen at that image; the specimen's own thickness normal to its
surface is t cos(tilt) for a slab tilted by the angle measured (thickness_normal)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import preprocess as pp
from .engine import Optics, freqs

T_RANGE_A = (300.0, 8000.0)     # thickness searched (A)
DF_SPAN_A = 2000.0              # defocus offset searched about the CTF fit's (A)
MIN_GAIN = 0.005                # the thick model's explained variance above the thin model's for a measured thickness
NODE_SEEN = 0.01                # beyond the first node, the thick model's explained variance above the thin model's
                                # (envelope free) for rings seen past the node: else the thickness rests on where the
                                # rings fade, which other envelopes (exposure, motion) also set


def thick_ctf2(c2: torch.Tensor, k2: torch.Tensor, t_a: torch.Tensor, wavelength: float) -> torch.Tensor:
    """CTF_t^2 (m, P) from the thin CTF^2 c2 (m, P), |k|^2 (P,) (1/A^2) and thicknesses t_a (m,) (A)."""
    x = wavelength * t_a[:, None] * k2[None, :]                   # xi / pi
    return 0.5 * (1 - torch.sinc(x) * (1 - 2 * c2))


def first_node_a(t_a: float, wavelength: float) -> float:
    """Resolution (A) of the first node of a specimen t_a thick: |k| = 1 / sqrt(lambda t)."""
    return math.sqrt(wavelength * t_a) if t_a > 0 else float("inf")


def tilt_corrected_spectrum(mic: torch.Tensor, apix: float, plane, mean_df: float, tile: int = 512) -> torch.Tensor:
    """The tile power spectrum (as preprocess.power_spectrum: mean |FT|^2 of half-overlapping tapered tiles, half
    plane (tile, tile // 2 + 1)) with each tile resampled to the defocus mean_df: the corrected spectrum at k is the
    tile's at k sqrt(mean_df / d) (where its rings have the phase of mean_df's at k), d = mean_df + a + bx x + by y the
    plane's defocus at the tile's centre (x, y A from the micrograph's centre)."""
    a0, bx, by = (float(v) for v in plane)
    st = tile // 2
    ny, nx = mic.shape
    tiles = mic.unfold(0, tile, st).unfold(1, tile, st)
    nr, nc = tiles.shape[:2]
    dev = mic.device
    r = torch.arange(tile, device=dev, dtype=torch.float32)
    edge = torch.clamp(torch.minimum(r, tile - 1 - r) / (tile * 0.05), max=1.0)
    win = torch.sin(0.5 * math.pi * edge) ** 2
    h = tile // 2 + 1
    fy = torch.arange(tile, device=dev, dtype=torch.float32) - tile // 2       # rows fftshifted: -t/2 .. t/2 - 1
    fx = torch.arange(h, device=dev, dtype=torch.float32)
    out = torch.zeros(tile, h, device=dev)
    idx = torch.arange(nr * nc, device=dev)
    for i in range(0, len(idx), 32):
        j = idx[i:i + 32]
        t = tiles[j // nc, j % nc].float()
        t = (t - t.mean((1, 2), keepdim=True)) * win[None, :, None] * win[None, None, :]
        P = torch.fft.fftshift(torch.fft.rfft2(t).abs().pow(2), dim=1)        # (b, tile, h), rows centred
        cy = ((j // nc).float() * st + tile / 2 - ny / 2) * apix
        cx = ((j % nc).float() * st + tile / 2 - nx / 2) * apix
        d = mean_df + a0 + bx * cx + by * cy
        s = torch.sqrt((mean_df / d).clamp(0.25, 4.0))                        # sample at k * sqrt(mean_df / d)
        gx = fx[None, None, :] * s[:, None, None]
        gy = fy[None, :, None] * s[:, None, None]
        grid = torch.stack([(gx / (h - 1)) * 2 - 1 + 0 * gy,
                            (gy + tile // 2) / (tile - 1) * 2 - 1 + 0 * gx], -1)
        Q = F.grid_sample(P[:, None], grid, align_corners=True, padding_mode="border")[:, 0]
        out += Q.sum(0)
    out = torch.fft.ifftshift(out / max(1, len(idx)), dim=0)
    return out


def fit_thickness(ps: torch.Tensor, apix: float, optics: Optics, du: float, dv: float, angle: float,
                  res_lo: float = 20.0, res_hi: float = 4.0, t_range=T_RANGE_A, df_span: float = DF_SPAN_A,
                  deg: int = 4, spot_z: float = 6.0, env_deg: int = 1, ph: float | None = None) -> dict:
    """Thickness (A) and a defocus offset fitted to a tile power spectrum ps (|FT|^2, half plane) whose CTF fit is
    du, dv (A), angle (deg): thickness_a, defocus offset, score (explained variance) of the thick model, the thin
    model's best score, gain, first node (A), measured (the node inside the band and gain >= MIN_GAIN)."""
    dev = ps.device
    tile = ps.shape[0]
    box_a = tile * apix
    fy, fx = freqs(tile, dev)
    k = torch.sqrt((fy[:, None] / box_a) ** 2 + (fx[None, :] / box_a) ** 2)
    rhi = max(float(res_hi), 2.1 * apix)
    s = ps.sqrt()
    band = (k >= 1 / res_lo) & (k <= 1 / rhi) & ~pp.spot_mask(s, k, spot_z)
    y = s[band]
    y = (y - y.mean()) / y.std()
    k2 = (k[band] ** 2).float()
    B = pp._basis((k[band] - 1 / res_lo) / (1 / rhi - 1 / res_lo), deg)
    at = pp._where(band)
    lam = optics.wavelength

    def score(t, off, chunk=24):
        out = []
        for i in range(0, len(t), chunk):
            o = off[i:i + chunk]
            c2 = pp._ctf2(du + o, dv + o, torch.full_like(o, angle), optics, fy, fx, box_a, at, ph=ph)
            out.append(pp._fit_score(y, thick_ctf2(c2, k2, t[i:i + chunk], lam), B, env_deg + 1))
        return torch.cat(out)

    def grid(ts, offs):
        T, O = torch.meshgrid(ts, offs, indexing="ij")
        sc = score(T.flatten(), O.flatten())
        j = int(sc.argmax())
        return float(sc[j]), float(T.flatten()[j]), float(O.flatten()[j])

    offs = torch.arange(-df_span, df_span + 1, 100.0, device=dev)
    thin = grid(torch.zeros(1, device=dev), offs)
    best = grid(torch.arange(t_range[0], t_range[1] + 1, 100.0, device=dev), offs)
    for st_t, st_o in ((20.0, 20.0), (5.0, 5.0)):               # finer grids about the best
        ts = best[1] + st_t * torch.arange(-5, 6, device=dev, dtype=torch.float32)
        os_ = best[2] + st_o * torch.arange(-5, 6, device=dev, dtype=torch.float32)
        cand = grid(ts.clamp_min(1.0), os_)
        if cand[0] > best[0]:
            best = cand
    sc, t, off = best
    node = first_node_a(t, lam)
    gain = sc - thin[0]
    # rings beyond the first node: there the thick model's rings are the thin model's turned over; with the envelope
    # free (deg 2) only rings that are there tell the two apart
    beyond = band & (k > 1.02 / node)
    seen = 0.0
    if int(beyond.sum()) >= 500:
        yb = s[beyond]
        yb = (yb - yb.mean()) / yb.std()
        kb = k[beyond]
        Bb = pp._basis((kb - kb.min()) / (kb.max() - kb.min()).clamp_min(1e-9), 2)
        o = torch.tensor([off], device=dev)
        c2 = pp._ctf2(du + o, dv + o, torch.full_like(o, angle), optics, fy, fx, box_a, pp._where(beyond), ph=ph)
        thick = pp._fit_score(yb, thick_ctf2(c2, (kb ** 2).float(), torch.tensor([t], device=dev), lam), Bb, 3)
        flat = pp._fit_score(yb, c2, Bb, 3)
        seen = float(thick[0] - flat[0])
    measured = bool(node > rhi and gain >= MIN_GAIN and t_range[0] < t < t_range[1])
    return dict(thickness_a=t, defocus_offset_a=off, score=sc, thin_score=thin[0], gain=gain, first_node_a=node,
                beyond_node_gain=seen, node_seen=bool(measured and seen >= NODE_SEEN),
                measured=measured, band_a=(float(res_lo), rhi))


def tilt_from_plane(plane) -> dict:
    """Tilt angle (deg) of the defocus plane (a, bx, by) and the direction of its gradient (deg from x: where the
    underfocus grows); the tilt axis is perpendicular to it (0 - 180 deg)."""
    _, bx, by = (float(v) for v in plane)
    g = math.degrees(math.atan2(by, bx)) % 360.0
    return dict(tilt_deg=math.degrees(math.atan(math.hypot(bx, by))), gradient_deg=g, axis_deg=(g + 90.0) % 180.0)


def measure(mic: torch.Tensor, apix: float, optics: Optics, fit, res_lo: float = 20.0, res_hi: float = 4.0,
            grid: int = 4, tile: int = 512, tilt: bool = True, t_range=T_RANGE_A, env_deg: int = 1,
            plane_from: dict | None = None) -> dict:
    """Thickness and tilt of one micrograph from its CTF fit (a preprocess.CTFFit): the defocus plane
    (patch_defocus over grid x grid regions, or plane_from: one measured already), the tilt-corrected spectrum when
    the plane is significant, the thickness fit on it. Returns fit_thickness's values with tilt_deg, axis_deg,
    gradient_deg, plane, tilt_significant, thickness_normal_a (the thickness times cos(tilt))."""
    mean_df = 0.5 * (fit.defocus_u + fit.defocus_v)
    out = dict(tilt_deg=None, axis_deg=None, gradient_deg=None, plane=None, tilt_significant=False)
    pz = plane_from
    if tilt and (pz is None or len(pz.get("offsets_a", ())) < 4):
        pz = pp.patch_defocus(mic, apix, optics, fit, grid=grid, tile=tile, res_lo=30.0, res_hi=max(res_hi, 6.0),
                              span_a=6000.0, step_a=50.0)
    plane = None
    if tilt and pz is not None and pz.get("plausible") and len(pz["offsets_a"]) >= 4:
        plane = pz["plane"]
        out.update(tilt_from_plane(plane), plane=[float(v) for v in plane], tilt_significant=bool(pz["significant"]))
    if plane is not None and out["tilt_significant"]:
        ps = tilt_corrected_spectrum(mic, apix, plane, mean_df, tile)
    else:
        ps = pp.power_spectrum(mic, apix, tile)
    r = fit_thickness(ps, apix, optics, fit.defocus_u, fit.defocus_v, fit.angle, res_lo, res_hi, t_range,
                      env_deg=env_deg, ph=getattr(fit, "phase_shift", None))
    out.update(r)
    out["thickness_normal_a"] = r["thickness_a"] * math.cos(math.radians(out["tilt_deg"] or 0.0))
    return out


def research() -> bool:
    """The research switch: CELERIS_THICKNESS_FIT=1 also reports the fitted thickness itself (module docstring)."""
    import os
    return os.environ.get("CELERIS_THICKNESS_FIT", "").strip().lower() in ("1", "on", "true", "yes")


def kind(m: dict) -> str | None:
    """What a thickness is: "measured" (Thon rings seen past the first node), "upper bound" (the rings fade where the
    node was placed: dose, motion or the sample's own envelope may have faded them first, so the node - and the
    thickness - may lie further out: the sample is at most this thick) or None (no fit)."""
    if not m.get("measured"):
        return None
    return "measured" if m.get("node_seen") else "upper bound"


def summary(m: dict) -> dict:
    """measure()'s values as a micrograph's / tilt's entry (rounded; nm): the sample's tilt (angle, axis, the direction
    of growing underfocus, whether the plane is significant) and the upper bound on its thickness (thickness_max_nm:
    the beam's path; thickness_normal_max_nm: times cos(tilt)); None where the rings gave no bound. With the research
    switch also the fitted thickness as a reading (research: thickness_nm, kind, node_seen, gain)."""
    f = lambda v, n: None if v is None else round(float(v), n)          # noqa: E731
    ok = bool(m.get("measured"))
    out = dict(tilt_deg=f(m["tilt_deg"], 2), axis_deg=f(m["axis_deg"], 1), gradient_deg=f(m["gradient_deg"], 1),
               tilt_significant=bool(m["tilt_significant"]),
               thickness_max_nm=f(m["thickness_a"] / 10, 1) if ok else None,
               thickness_normal_max_nm=f(m["thickness_normal_a"] / 10, 1) if ok else None,
               thickness="upper bound" if ok else None, first_node_a=f(m["first_node_a"], 2) if ok else None,
               band_a=[f(x, 2) for x in m["band_a"]])
    if research():
        out["research"] = dict(thickness_nm=f(m["thickness_a"] / 10, 1), kind=kind(m),
                               node_seen=bool(m.get("node_seen")), gain=f(m["gain"], 4),
                               beyond_node_gain=f(m.get("beyond_node_gain"), 4))
    return out
