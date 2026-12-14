# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Wiki figures of the tomography pages: tomo-preprocess, tomoalign, tomoreconstruct, tomopick,
tomohandpick, tomoextract, tomorefine, tomoctfrefine, tomoclass3d, membranesegment, tomodewedge, placemolecules,
tomoimportdynamo, tomocropsubvolumes, subtomorefine, tomoexportdynamo.

Everything is simulated at a fixed seed and computed with the program's own functions on the CPU: tilt geometry
(celeris.tomo_io.tilt_matrices), projection and weighted back-projection (celeris.tomo_reconstruct.project_volume,
reconstruct, sirt_like_filter, defocus_slope), the CTF (celeris.engine.ctf_2d), the Fourier sampling of a
subtomogram (celeris.subvolumes.wedge_mask) and template matching (celeris.tomo_pick.template_mode)."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

import common
from common import figure, new, rng, save
from celeris import plotstyle
from celeris.plotstyle import T

TILTS = np.arange(-60.0, 60.0 + 1e-6, 3.0)        # a dose-symmetric-style range: -60 .. 60 degrees in 3 degree steps


def geometry(tilts=TILTS):
    """RELION tilt matrices (T, 3, 3) of a single-axis tilt about y (YTilt = tilt, no x tilt, ZRot 0)."""
    from celeris.tomo_io import tilt_matrices
    t = np.asarray(tilts, float)
    return tilt_matrices(np.zeros_like(t), t, np.zeros_like(t))


# ------------------------------------------------------------------------------------------- a 2D phantom in x-z
NX, NY, NZ, VOX = 128, 4, 64, 10.0                # 1280 x 640 Å (x, z) slab at 10 Å per voxel, constant along y


def phantom_xz() -> np.ndarray:
    """(NZ, NY, NX): constant along y (the tilt axis), so each x-z slice is a 2D tomography problem. A vesicle (a ring
    of membrane, radius 250 Å, 40 Å thick), two dense particles of 100 Å diameter and a thin layer parallel to the
    specimen plane."""
    z = (np.arange(NZ) - NZ // 2)[:, None] * VOX
    x = (np.arange(NX) - NX // 2)[None, :] * VOX
    img = np.zeros((NZ, NX))
    r = np.hypot(x + 250.0, z)
    img += np.exp(-0.5 * ((r - 230.0) / 17.0) ** 2)                         # vesicle membrane
    for cx, cz in ((280.0, 90.0), (430.0, -120.0)):                         # two particles
        img += 1.0 / (1 + np.exp((np.hypot(x - cx, z - cz) - 50.0) / 6.0))
    img += 0.8 * np.exp(-0.5 * ((z + 220.0) / 12.0) ** 2) * (np.abs(x - 330.0) < 220)   # a sheet in the x-y plane
    return np.repeat(img[:, None, :], NY, 1).astype(np.float32)


def tilt_series(vol: np.ndarray, tilts=TILTS) -> tuple[np.ndarray, np.ndarray]:
    """Projections (T, NY, NX) of vol through tilts about y, and the tilt matrices."""
    from celeris.tomo_reconstruct import project_volume
    A = geometry(tilts)
    return project_volume(vol, VOX, A, np.zeros((len(A), 2)), (NY, NX), device="cpu"), A


def wbp(images, A, weighting="ramp", iterations=10, thickness_a=NZ * VOX) -> np.ndarray:
    """celeris.tomo_reconstruct.reconstruct of the tilt images; returns the central x-z slice (NZ, NX)."""
    from celeris.tomo_reconstruct import TiltFilter, reconstruct
    f = TiltFilter(thickness_a=thickness_a, weighting=weighting, sirt_iterations=iterations)
    v = reconstruct([im for im in images], VOX, A, np.zeros((len(A), 2)), (NZ, NY, NX), VOX, filt=f, device="cpu")
    return v[:, NY // 2]


def xz_image(ax, img, title, lim=None, lo=None):
    lim = lim if lim is not None else float(np.percentile(img, 99.7))
    lo = lo if lo is not None else -0.35 * lim
    ax.imshow(img, cmap=plotstyle.GRAY, vmin=lo, vmax=lim, origin="lower", interpolation="none",
              extent=[-NX * VOX / 2 / 10, NX * VOX / 2 / 10, -NZ * VOX / 2 / 10, NZ * VOX / 2 / 10])
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_yticks([-30, 0, 30])
    ax.tick_params(labelsize=8)
    return lim


@figure("tomo-missing-wedge", pages=("tomoreconstruct", "tomoalign", "tomodewedge"), ext="png")
@plotstyle.themed
def tomo_missing_wedge(path):
    """Tilt geometry, the central sections a -60 .. 60 degree series samples, and what the empty wedge does."""
    vol = phantom_xz()
    ims, A = tilt_series(vol)
    rec = wbp(ims, A)
    fig = plotstyle.plt.figure(figsize=(7.2, 4.6))
    a_geo = fig.add_axes([0.07, 0.56, 0.36, 0.38])
    a_ft = fig.add_axes([0.08, 0.105, 0.34, 0.36])
    a_tr = fig.add_axes([0.53, 0.56, 0.45, 0.36])
    a_rc = fig.add_axes([0.53, 0.09, 0.45, 0.36])

    # (a) the specimen slab and the beam at five of the tilts, seen along the tilt axis (y)
    a_geo.add_patch(plotstyle.plt.Rectangle((-3, -0.5), 6, 1.0, color=T.well, ec=T.ink3, lw=0.8))
    a_geo.text(0, 0, "specimen (ice slab)", ha="center", va="center", fontsize=8, color=T.ink2)
    for t in (-60, -30, 0, 30, 60):
        d = np.array([math.sin(math.radians(t)), -math.cos(math.radians(t))])          # beam, travelling down
        p0, p1 = -2.7 * d, -0.55 * d
        col = T.series[0] if t == 0 else T.ink3
        a_geo.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1))
        a_geo.text(*(p0 * 1.1), f"{t:+d}°" if t else "0°", fontsize=8, color=T.ink2, ha="center", va="center")
    a_geo.set_xlim(-3.4, 3.4)
    a_geo.set_ylim(-0.75, 3.15)
    a_geo.set_aspect("equal")
    a_geo.axis("off")
    a_geo.set_title("Beam directions at five tilts", loc="left", fontsize=9)
    a_geo.text(-3.3, -0.72, "seen along the tilt axis", fontsize=8, color=T.ink2, va="top")

    # (b) central sections in Fourier space (kx, kz): one line per tilt, perpendicular to its beam
    kmax = 1.0
    wedge = plotstyle.plt.Polygon([(0, 0), (kmax * math.tan(math.radians(30)), kmax),
                                   (-kmax * math.tan(math.radians(30)), kmax)], color=T.well, lw=0)
    a_ft.add_patch(wedge)
    a_ft.add_patch(plotstyle.plt.Polygon([(0, 0), (kmax * math.tan(math.radians(30)), -kmax),
                                          (-kmax * math.tan(math.radians(30)), -kmax)], color=T.well, lw=0))
    for t in TILTS:
        u = np.array([math.cos(math.radians(t)), math.sin(math.radians(t))])
        a_ft.plot([-u[0], u[0]], [-u[1], u[1]], color=T.series[0] if t == 0 else T.ink3, lw=1.1 if t == 0 else 0.5)
    a_ft.text(0, 0.62, "missing\nwedge", ha="center", va="center", fontsize=8, color=T.ink)
    a_ft.text(0, -0.62, "missing\nwedge", ha="center", va="center", fontsize=8, color=T.ink)
    a_ft.set_xlim(-1.05, 1.05)
    a_ft.set_ylim(-1.05, 1.05)
    a_ft.set_aspect("equal")
    a_ft.set_xticks([-1, 0, 1], ["−Nyquist", "0", "Nyquist"])
    a_ft.set_yticks([-1, 0, 1], ["−Nyq.", "0", "Nyq."])
    a_ft.tick_params(labelsize=8)
    a_ft.set_xlabel("$k_x$", fontsize=9)
    a_ft.set_ylabel("$k_z$", fontsize=9)
    a_ft.set_title("Central sections sampled", loc="left", fontsize=9)

    xz_image(a_tr, vol[:, NY // 2], "Object (x-z slice)")
    xz_image(a_rc, rec, "Weighted back-projection, −60° to +60°")
    box = dict(boxstyle="round,pad=0.25", fc=T.surface, ec="none", alpha=0.9)
    for xy, xt, txt in (((-25, 24), (-62, 27), "1"), ((33, -22), (12, -27), "2"), ((43, -6), (60, 2), "3")):
        a_rc.annotate(txt, xy=xy, xytext=xt, fontsize=8, color=T.ink, bbox=box, ha="center", va="center",
                      arrowprops=dict(arrowstyle="-", color=T.series[1], lw=1.0))
    for ax in (a_tr, a_rc):
        ax.set_ylabel("z (nm)", fontsize=8)
    a_rc.set_xlabel("x (nm)", fontsize=8)
    save(fig, path)


@figure("tomo-wbp-filters", pages=("tomoreconstruct",))
@plotstyle.themed
def tomo_wbp_filters(path):
    """The weight filter_tilt applies to the untilted image across the tilt axis (ky = 0): ramp or SIRT-like window
    (filter_tilt's floor at 1 / thickness), times the cosine roll-off from 0.8 x Nyquist to Nyquist; simple
    back-projection is the roll-off alone."""
    from celeris.tomo_reconstruct import sirt_alpha, sirt_like_filter, tilt_range
    th = 3000.0                                            # TomoReconstruct's default thickness_a
    apix = 10.0
    nyq = 0.5 / apix
    k = np.logspace(math.log10(1 / 20000), math.log10(0.999 * nyq), 700)
    lo = 0.8 * nyq                                         # filter_tilt's roll-off (lowpass_a 0: to Nyquist)
    roll = np.where(k <= lo, 1.0, 0.5 * (1 + np.cos(math.pi * np.clip((k - lo) / (nyq - lo), 0, 1))))
    ramp = np.maximum(k, 1 / th) * th * roll
    _, rng_rad = tilt_range(geometry())
    al = sirt_alpha(th, 1.0, rng_rad)
    fig, ax = new(3.5)
    ax.plot(k, roll, color=T.ink3, lw=1.0, ls="--", label="none: simple back-projection")
    ax.plot(k, ramp, color=T.series[0], lw=1.8, label="ramp: weighted back-projection")
    for it, col in ((10, T.series[1]), (3, T.series[2])):
        h = sirt_like_filter(torch.as_tensor(np.maximum(k, 1 / th)), al, it).numpy() * th * roll   # (the floor)
        ax.plot(k, h, color=col, lw=1.4, label=f"sirt_like, {it} iterations")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(1 / th, color=T.ink3, lw=0.8, ls=":")
    ax.text(1 / th * 1.12, 0.2, "1 / thickness: the ramp's floor", fontsize=8, color=T.ink2, va="center")
    marks = (5000, 1000, 300, 100, 50, 20)
    ax.set_xticks([1 / m for m in marks], [f"{m:g}" for m in marks])
    ax.set_xlim(k[0], nyq)
    ax.set_ylim(0.1, 400)
    ax.set_xlabel("resolution (Å) perpendicular to the tilt axis, $1/|k_\\perp|$")
    ax.set_ylabel("weight (1 at the ramp's floor)")
    common.legend(ax, loc="upper left", fontsize=8)
    ax.set_title(f"untilted image; thickness 3000 Å; 41 tilts, −60° to +60°; $\\alpha$ = 1 / {1 / al:,.0f} Å; 10 Å voxels",
                 loc="right",
                 fontsize=8, color=T.ink2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.15)
    save(fig, path)


@figure("tomo-wbp-slices", pages=("tomoreconstruct",), ext="png")
@plotstyle.themed
def tomo_wbp_slices(path):
    """The same noisy tilt series back-projected with the three weightings."""
    vol = phantom_xz()
    ims, A = tilt_series(vol)
    g = rng(5)
    sd = 1.2 * float(ims.std())
    noisy = ims + sd * g.standard_normal(ims.shape).astype(np.float32)
    recs = [(wbp(noisy, A, w, it), t) for w, it, t in
            (("none", 1, "none: simple back-projection"), ("ramp", 1, "ramp (default)"),
             ("sirt_like", 10, "sirt_like, 10 iterations"))]
    fig, axes = new(1.75, ncols=3, gridspec_kw=dict(wspace=0.08))
    for ax, (r, t) in zip(axes, recs):
        r = (r - np.median(r)) / (np.percentile(r, 99.5) - np.median(r))
        xz_image(ax, r, t, 1.0, -0.6)
        ax.set_xlabel("x (nm)", fontsize=8)
    axes[0].set_ylabel("z (nm)", fontsize=8)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.25)
    save(fig, path)


# ------------------------------------------------------------------------------------------- the CTF of a tilt
@figure("tomo-ctf-tilt", pages=("tomoctfrefine", "tomo-preprocess"))
@plotstyle.themed
def tomo_ctf_tilt(path):
    """Defocus across a tilted image (celeris.tomo_reconstruct.defocus_slope) and the CTF at its two edges."""
    from celeris.engine import Optics, ctf_2d
    from celeris.tomo_reconstruct import defocus_slope
    df0 = 30000.0                                          # 3 µm at the tilt axis
    half = 3000.0                                          # Å: a 6000 Å wide field of view
    x = np.linspace(-half, half, 200)
    tilts = (0.0, 30.0, 60.0)
    slope = defocus_slope(geometry(tilts), hand=-1.0)[:, 0]          # Å of defocus per Å along x
    fig, (a, b) = new(3.1, ncols=2, gridspec_kw=dict(wspace=0.3, width_ratios=(1, 1.35)))
    for t, s, col in zip(tilts, slope, T.series):
        a.plot(x / 1e4, (df0 + s * x) / 1e4, color=col, lw=1.6, label=f"tilt {t:g}°")
    a.set_xlabel("position across the tilt axis (µm)")
    a.set_ylabel("defocus (µm)")
    a.set_title("Defocus across the image", loc="left", fontsize=9)
    common.legend(a, loc="upper left", fontsize=8)
    a.set_ylim(2.3, 3.75)
    s_hi = 1 / 8.0
    s = np.linspace(0, s_hi, 1200)
    opt = Optics(300.0, 2.7, 0.1)

    def c(df):
        p = torch.tensor([[df, df, 0.0, 0.0, 0.0, 1.0]])
        return ctf_2d(p, opt, torch.zeros(1), torch.as_tensor(s, dtype=torch.float32), 1.0)[0, 0].numpy()
    lo, hi = df0 + slope[2] * -half, df0 + slope[2] * half
    b.axhline(0, color=T.axis, lw=0.8)
    b.plot(s, c(df0), color=T.ink3, lw=1.0, label=f"tilt axis, {df0 / 1e4:.1f} µm")
    b.plot(s, c(lo), color=T.series[2], lw=1.3, label=f"one edge, {lo / 1e4:.2f} µm")
    b.plot(s, c(hi), color=T.series[2], lw=1.3, ls="--", label=f"other edge, {hi / 1e4:.2f} µm")
    d_pi = math.sqrt(opt.wavelength * (hi - lo))                    # Å: pi lambda (hi - lo) s^2 = pi, opposite signs
    b.axvline(1 / d_pi, color=T.ink3, lw=0.8, ls=":")
    b.text(1 / d_pi - 0.002, -1.27, f"edges in opposite phase: {d_pi:.0f} Å", fontsize=8, color=T.ink2,
           va="center", ha="right")
    marks = (40, 20, 15, 12, 10, 8)
    b.set_xticks([1 / m for m in marks], [f"{m:g}" for m in marks])
    b.set_xlim(0, s_hi)
    b.set_ylim(-1.45, 1.95)
    b.set_yticks([-1, 0, 1])
    b.set_xlabel("resolution (Å)")
    b.set_ylabel("CTF")
    b.set_title("The CTF at 60° tilt", loc="left", fontsize=9)
    common.legend(b, loc="upper right", fontsize=8, ncol=1)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.16)
    save(fig, path)


# ------------------------------------------------------------------------------------------- subtomogram averaging
STA_BOX, STA_APIX, STA_N = 40, 1.5, 300


@functools.lru_cache(maxsize=1)
def sta_data():
    """STA_N subtomograms of a public model at random orientations, each measured over -60 .. 60 degrees about y in its
    own tomogram frame, with white noise; returned in the reference frame: (truth, wedge masks (N, rfftn), the spectra
    (N, rfftn) W_i (F + N_i))."""
    from celeris.subvolumes import Wedge, wedge_mask
    from scipy.spatial.transform import Rotation
    truth = common.model_map(STA_BOX, STA_APIX, b_factor=60.0).astype(np.float32)
    truth /= truth.std()
    F = torch.fft.rfftn(torch.as_tensor(truth))
    w = Wedge(1, -60.0, 60.0, -90.0, 90.0)
    M = Rotation.random(STA_N, random_state=3).as_matrix()
    g = rng(4)
    W, D = [], []
    for i in range(STA_N):
        m = wedge_mask(w, STA_BOX, torch.as_tensor(M[i])).float()
        n = torch.fft.rfftn(torch.as_tensor(3.0 * g.standard_normal((STA_BOX,) * 3).astype(np.float32)))
        W.append(m)
        D.append(m * (F + n))
    return truth, torch.stack(W), torch.stack(D), M


def kxz(mask_rfft: torch.Tensor) -> np.ndarray:
    """The ky = 0 section (kz, kx) of an rfftn array, both halves (Hermitian), kz and kx from -n/2 to n/2 - 1."""
    sec = mask_rfft[:, 0, :].numpy()                                       # (kz, kx >= 0)
    n = sec.shape[0]
    kz = np.arange(n)
    kx = np.arange(-n // 2, n // 2)
    full = np.where(kx[None, :] >= 0, sec[kz[:, None], np.abs(kx)[None, :]],      # kx < 0: the Hermitian mirror
                    sec[(-kz[:, None]) % n, np.abs(kx)[None, :]])
    return np.fft.fftshift(full, 0)


@figure("tomo-sta-wedge", pages=("tomorefine", "subtomorefine"), ext="png")
@plotstyle.themed
def tomo_sta_wedge(path):
    """What each subtomogram measured, what the set measured, and the wedge-weighted average (celeris.sta3d's rule)."""
    from celeris.sta3d import EPS_FRAC
    truth, W, D, M = sta_data()
    num, den = D.sum(0), W.sum(0)
    k = common.shells3(STA_BOX)
    inside = torch.as_tensor(k <= STA_BOX // 2)
    eps = EPS_FRAC * float(den[inside].mean())
    avg = torch.fft.irfftn(num / (den + eps), s=(STA_BOX,) * 3).numpy()
    # shown: two particles whose tilt axis (the tomogram's y, M^T e_y in the reference frame) is close to the
    # reference's y, so that the k_y = 0 section cuts their wedge across; their beams (M^T e_z) far apart in that plane
    near = [i for i in range(len(M)) if abs(M[i][1, 1]) > 0.9]
    beam = {i: math.degrees(math.atan2(M[i][2, 0], M[i][2, 2])) % 180 for i in near}
    i1 = max(near, key=lambda i: abs(M[i][1, 1]))
    i2 = max(near, key=lambda i: min(abs(beam[i] - beam[i1]), 180 - abs(beam[i] - beam[i1])))
    one = torch.fft.irfftn(D[i1], s=(STA_BOX,) * 3).numpy()
    fig, axes = new(4.7, nrows=2, ncols=3, gridspec_kw=dict(wspace=0.12, hspace=0.36))
    names = ("Particle A: measured", "Particle B: measured", f"All {STA_N}: times measured")
    for ax, m, t in zip(axes[0], (W[i1], W[i2], den), names):
        img = kxz(m)
        cnt = m is den
        im = ax.imshow(img, cmap=plotstyle.GRAY, origin="lower", interpolation="none",
                       vmin=0, vmax=float(img.max()), extent=[-0.5, 0.5, -0.5, 0.5])
        ax.set_title(t, loc="left", fontsize=9)
        ax.set_xticks([-0.5, 0, 0.5], ["−Nyq.", "0", "Nyq."])
        ax.set_yticks([-0.5, 0, 0.5], ["−Nyq.", "0", "Nyq."])
        ax.tick_params(labelsize=8)
        ax.set_xlabel("$k_x$", fontsize=8, labelpad=1)
        if cnt:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("$k_z$", fontsize=8)
    for ax in axes[0, 1:]:
        ax.set_yticklabels([])
    c = STA_BOX // 2

    def sl(v):                                                      # an x-z slab, 7.5 Å thick
        return v[:, c - 2:c + 3, :].sum(1)
    lim = float(np.percentile(sl(truth), 99.8))
    for ax, v, t in zip(axes[1], (truth, one, avg), ("Model (truth)", "Particle A alone",
                                                      f"Average of {STA_N}")):
        img = sl(v)
        hi = lim if v is not one else float(np.percentile(img, 99.8))
        ax.imshow(img, cmap=plotstyle.GRAY, origin="lower", interpolation="none", vmin=-0.35 * hi, vmax=hi,
                  extent=[-c * STA_APIX, c * STA_APIX, -c * STA_APIX, c * STA_APIX])
        ax.set_title(t, loc="left", fontsize=9)
        ax.set_xlabel("x (Å)", fontsize=8, labelpad=1)
        ax.tick_params(labelsize=8)
    axes[1, 0].set_ylabel("z (Å)", fontsize=8)
    for ax in axes[1, 1:]:
        ax.set_yticklabels([])
    fig.subplots_adjust(left=0.08, right=0.95, top=0.94, bottom=0.08)
    save(fig, path)


# ------------------------------------------------------------------------------------------- template matching
TM_SHAPE, TM_APIX, TM_BOX, TM_N = (40, 112, 112), 10.0, 24, 18


def tm_template() -> np.ndarray:
    """An asymmetric 200 Å object of three lobes (a stand-in for a ribosome-sized complex), TM_BOX^3 at TM_APIX."""
    r = (np.arange(TM_BOX) - TM_BOX // 2) * TM_APIX
    Z, Y, X = np.meshgrid(r, r, r, indexing="ij")
    out = np.zeros_like(X)
    for (x, y, z), s, wgt in (((0, 0, 0), 45.0, 1.0), ((55, 20, 0), 32.0, 0.8), ((-20, 50, 30), 25.0, 0.7)):
        out += wgt * np.exp(-((X - x) ** 2 + (Y - y) ** 2 + (Z - z) ** 2) / (2 * s * s))
    return out.astype(np.float32)


@functools.lru_cache(maxsize=1)
def tm_run():
    """A slab tomogram with TM_N copies of the template at random poses and places, wedge (-60 .. 60 degrees) and noise;
    template_mode's exhaustive search on it. Returns (tomogram, truth (n, 3) z y x voxels, picks, scores, score map,
    threshold)."""
    from scipy.spatial.transform import Rotation
    from celeris.tomo_pick import TiltTransfer, Tomogram, auto_threshold, rotate, template_mode
    g = rng(21)
    ref = tm_template()
    nz, ny, nx = TM_SHAPE
    vol = np.zeros(TM_SHAPE, np.float32)
    truth = []
    while len(truth) < TM_N:
        p = np.array([g.integers(nz // 2 - 3, nz // 2 + 4), g.integers(14, ny - 14), g.integers(14, nx - 14)])
        if all(np.linalg.norm(p - q) > 18 for q in truth):
            truth.append(p)
    M = torch.as_tensor(Rotation.random(TM_N, random_state=8).as_matrix(), dtype=torch.float32)
    copies = rotate(torch.as_tensor(ref), M).numpy()
    h = TM_BOX // 2
    for p, cpy in zip(truth, copies):
        z, y, x = p
        zs = slice(max(z - h, 0), min(z + h, nz))
        vol[zs, y - h:y + h, x - h:x + h] += cpy[zs.start - (z - h):zs.stop - (z - h)]
    A = geometry()
    normals = A[:, 2, :]
    tr = TiltTransfer(normals, step_deg=3.0)
    # the tomogram's own wedge: every Fourier component of the slab weighted by the transfer of the series
    from celeris.tomo_pick import freq3
    kz, ky, kx = freq3(TM_SHAPE, TM_APIX, "cpu")
    k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    sig = torch.clamp(k * math.sin(math.radians(3.0) / 2), min=1.0 / (nx * TM_APIX))
    cover = torch.zeros_like(k)
    for n in normals:
        cover = torch.maximum(cover, torch.exp(-0.5 * ((kx * n[0] + ky * n[1] + kz * n[2]).abs() / sig) ** 2))
    tomo = torch.fft.irfftn(torch.fft.rfftn(torch.as_tensor(vol)) * cover, s=TM_SHAPE)
    tomo = tomo + 5.0 * float(tomo.std()) * torch.as_tensor(g.standard_normal(TM_SHAPE).astype(np.float32))
    T_ = Tomogram(tomo.float(), (TM_APIX,) * 3)
    idx, sc, _, smap = template_mode(T_, tr, ref, 200.0, 15.0, "C1", (0.0, 25.0), 100.0, 500, search="exhaustive")
    th = auto_threshold(sc, 4.0)
    return tomo.numpy(), np.array(truth), idx, sc, smap.numpy(), th


@figure("tomo-tm-scores", pages=("tomopick",), ext="png")
@plotstyle.themed
def tomo_tm_scores(path):
    """A simulated slab, its template-matching score map (celeris.tomo_pick.template_mode) and the threshold."""
    from scipy.spatial import cKDTree
    tomo, truth, idx, sc, smap, th = tm_run()
    zc = TM_SHAPE[0] // 2
    true_hit = cKDTree(truth).query(idx)[0] <= 5.0 if len(idx) else np.zeros(0, bool)
    fig = plotstyle.plt.figure(figsize=(7.2, 2.95))
    a_t = fig.add_axes([0.01, 0.12, 0.29, 0.76])
    a_s = fig.add_axes([0.32, 0.12, 0.29, 0.76])
    a_h = fig.add_axes([0.70, 0.17, 0.28, 0.71])
    sl = tomo[zc - 2:zc + 3].mean(0)
    v = float(np.percentile(np.abs(sl), 99.5))
    a_t.imshow(sl, cmap=plotstyle.GRAY, vmin=-v, vmax=v, origin="lower", interpolation="none")
    a_t.set_title("Tomogram, central 50 Å", loc="left", fontsize=9)
    mp = smap[zc - 3:zc + 4].max(0)
    a_s.imshow(mp, cmap=T.density, vmin=0, vmax=float(np.percentile(mp, 99.9)), origin="lower", interpolation="none")
    a_s.set_title("Best score per voxel", loc="left", fontsize=9)
    keep = sc >= th
    for ax in (a_t, a_s):
        plotstyle.image_axes(ax)
        near = np.abs(truth[:, 0] - zc) <= 4
        ax.plot(truth[near, 2], truth[near, 1], "+", color=T.series[0], ms=7, mew=1.2)
    pk = keep & (np.abs(idx[:, 0] - zc) <= 4)
    a_s.plot(idx[pk, 2], idx[pk, 1], "o", mfc="none", mec=T.series[1], ms=10, mew=1.1)
    bins = np.linspace(float(sc.min()), float(sc.max()) * 1.02, 30)
    a_h.hist(sc[~true_hit], bins=bins, color=T.ink3, label="candidates elsewhere")
    a_h.hist(sc[true_hit], bins=bins, color=T.series[0], label="at a true particle")
    a_h.set_yscale("log")
    a_h.axvline(th, color=T.series[1], lw=1.4)
    a_h.text(th, 0.02, " threshold", color=T.ink2, fontsize=8, va="bottom", transform=a_h.get_xaxis_transform())
    a_h.set_xlabel("score (normalised correlation)")
    a_h.set_ylabel("number of local maxima")
    a_h.set_title("Candidates", loc="left", fontsize=9)
    common.legend(a_h, loc="upper left", fontsize=8, bbox_to_anchor=(0.0, 1.0))
    a_t.text(0.0, -0.04, "+ true particle   ○ pick above the threshold", transform=a_t.transAxes, fontsize=8,
             color=T.ink2, va="top")
    save(fig, path)
