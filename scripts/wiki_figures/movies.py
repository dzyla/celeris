# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Wiki figures of the movie, CTF and picking pages: overview, fourier, ctf, motionctf, curate,
denoise, bestmicrographs, pick, importpicks, deeppick, templatematch, extract.

The CTF figures call the code the page describes (celeris.engine.ctf_2d, celeris.preprocess.estimate_ctf) on the CPU,
so the curves are the program's own."""
from __future__ import annotations

import math

import numpy as np
import torch

import common
from common import figure, new, rng, save
from celeris import plotstyle
from celeris.plotstyle import T

KV, CS, Q0 = 300.0, 2.7, 0.1                  # 300 kV, Cs 2.7 mm, amplitude contrast 0.1: MotionCtf's defaults


def optics():
    from celeris.engine import Optics
    return Optics(KV, CS, Q0)


def ctf_1d(s: np.ndarray, defocus_a: float) -> np.ndarray:
    """The CTF along one radial line (no astigmatism, no envelope), s in 1/Å: engine.ctf_2d with box_a = 1."""
    from celeris.engine import ctf_2d
    p = torch.tensor([[defocus_a, defocus_a, 0.0, 0.0, 0.0, 1.0]])
    return ctf_2d(p, optics(), torch.zeros(1), torch.as_tensor(s, dtype=torch.float32), 1.0)[0, 0].numpy()


def zeros_of(s: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Frequencies where c changes sign (linear interpolation)."""
    i = np.flatnonzero(np.sign(c[:-1]) * np.sign(c[1:]) < 0)
    return s[i] - c[i] * (s[i + 1] - s[i]) / (c[i + 1] - c[i])


def res_ticks(ax, s_max: float, marks=(20, 10, 6, 5, 4, 3.5, 3)):
    ax.set_xticks([1 / r for r in marks if 1 / r <= s_max + 1e-9], [f"{r:g}" for r in marks if 1 / r <= s_max + 1e-9])
    ax.set_xlim(0, s_max)
    ax.set_xlabel("resolution d (Å); spatial frequency s = 1/d")


@figure("ctf-curve", pages=("ctf",))
@plotstyle.themed
def ctf_curve(path):
    """CTF(s) at two defoci, its zeros marked."""
    s = np.linspace(0, 1 / 3, 1400)
    fig, axes = new(4.3, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.32))
    for ax, df, col in zip(axes, (10000.0, 25000.0), (T.series[0], T.series[1])):
        c = ctf_1d(s, df)
        z = zeros_of(s, c)
        ax.axhline(0, color=T.axis, lw=0.8)
        ax.plot(s, c, color=col, lw=1.3)
        ax.plot(z, np.zeros_like(z), "|", color=T.ink, ms=7, mew=1.1)
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel("CTF")
        ax.set_title(f"defocus {df / 1e4:.1f} µm", loc="left")
        ax.annotate(f"first zero: {1 / z[0]:.1f} Å", xy=(z[0], 0), xytext=(z[0] + 0.012, -0.8), fontsize=8.5,
                    color=T.ink2, arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
        ax.text(1.0, 1.04, f"{int(np.sum(z <= 1 / 4))} zeros out to 4 Å, {len(z)} out to 3 Å", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5, color=T.ink2)
    axes[0].annotate(f"CTF(0) = {Q0:g}: amplitude contrast", xy=(0.002, Q0), xytext=(0.03, 0.62), fontsize=8.5,
                     color=T.ink2, arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
    res_ticks(axes[1], 1 / 3)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.12)
    save(fig, path)


def simulated_micrograph(n=2048, apix=1.0, du=16000.0, dv=14500.0, ang=35.0, b=60.0, noise=1.0, seed=7):
    """A micrograph of a thin amorphous object (white-noise potential) imaged with an astigmatic CTF and an envelope,
    plus detector noise; returns (image tensor, true parameters)."""
    from celeris.engine import ctf_2d
    g = rng(seed)
    fy = (torch.fft.fftfreq(n) * n).float()
    fx = torch.arange(n // 2 + 1, dtype=torch.float32)
    c = ctf_2d(torch.tensor([[du, dv, ang, 0.0, 0.0, 1.0]]), optics(), fy, fx, n * apix)[0]
    s2 = (fy[:, None] / (n * apix)) ** 2 + (fx[None, :] / (n * apix)) ** 2
    obj = torch.fft.rfft2(torch.from_numpy(g.standard_normal((n, n))).float())
    img = torch.fft.irfft2(obj * c * torch.exp(-b * s2 / 4), s=(n, n))
    img = img + noise * torch.from_numpy(g.standard_normal((n, n))).float()
    return img, dict(du=du, dv=dv, ang=ang, apix=apix)


@figure("ctf-thon-rings", pages=("ctf",), ext="png")
@plotstyle.themed
def ctf_thon_rings(path):
    """estimate_ctf on a simulated micrograph: the spectrum beside the fitted model, and the equal-phase profile."""
    from celeris.preprocess import estimate_ctf
    img, true = simulated_micrograph()
    fit = estimate_ctf(img, true["apix"], optics())
    pr = fit.profile
    d2, m2 = np.fft.fftshift(pr["data2d"], 0), np.fft.fftshift(pr["model2d"], 0)
    ns = d2.shape[0]
    full = np.concatenate([d2[::-1, :0:-1], m2[:, :-1]], 1)          # left: data (Hermitian mirror), right: model
    full = np.concatenate([np.full((ns, 1), np.nan), full], 1)[:, :ns]
    half = 0.5 / pr["apix"]
    lim = min(half, 1.08 / fit.fit_res_a)                            # show out to just past the fit resolution
    keep = np.abs(np.linspace(-half, half, ns)) <= lim
    full = full[np.ix_(keep, keep)]
    v = np.nanpercentile(np.abs(d2), 98)
    fig = plotstyle.plt.figure(figsize=(7.2, 3.45))
    a_ps = fig.add_axes([0.02, 0.15, 0.34, 0.75])
    a_1d = fig.add_axes([0.47, 0.17, 0.51, 0.7])
    cmap = plotstyle.GRAY.copy() if hasattr(plotstyle.GRAY, "copy") else plotstyle.GRAY
    cmap.set_bad(T.surface)
    a_ps.imshow(full, cmap=cmap, vmin=-v, vmax=v, extent=[-lim, lim, -lim, lim], interpolation="none")
    th = np.linspace(0, 2 * math.pi, 200)
    for r in (1 / 30, 1 / fit.fit_res_a):
        a_ps.plot(r * np.cos(th), r * np.sin(th), color=T.series[1] if r > 1 / 30 else T.ink3, lw=0.9, ls="--")
    a_ps.axvline(0, color=T.surface, lw=1.2)
    a_ps.set_xlim(-lim, lim)
    a_ps.set_ylim(-lim, lim)
    plotstyle.image_axes(a_ps)
    a_ps.set_title("data  |  fitted model", loc="center", fontsize=9.5)
    a_ps.text(0, -lim * 1.07, f"centre: below 30 Å, not fitted\ncircle: fit resolution {fit.fit_res_a:.1f} Å", ha="center", va="top",
              fontsize=8, color=T.ink2)
    k1, dd, mm = pr["k1d"], pr["data1d"], pr["model1d"]
    a_1d.plot(k1, dd, color=T.series[0], lw=1.1, label="spectrum − background")
    a_1d.plot(k1, mm, color=T.series[1], lw=1.5, label="envelope × CTF²")
    a_1d.set_xlim(k1[0], k1[-1])
    marks = [r for r in (20, 10, 8, 6, 5, 4) if k1[0] <= 1 / r <= k1[-1]]
    a_1d.set_xticks([1 / r for r in marks], [f"{r:g}" for r in marks])
    a_1d.set_xlabel("resolution (Å), averaged along equal CTF phase")
    a_1d.set_ylabel("amplitude (normalised)")
    common.legend(a_1d, loc="upper right", fontsize=8)
    a_1d.set_title("The fit along the rings", loc="left")
    a_1d.text(0.98, 0.72, f"true:   U {true['du']:,.0f} Å   V {true['dv']:,.0f} Å   {true['ang']:.0f}°\n"
                          f"fitted: U {fit.defocus_u:,.0f} Å   V {fit.defocus_v:,.0f} Å   {fit.angle:.0f}°",
              transform=a_1d.transAxes, fontsize=8, color=T.ink2, family="DejaVu Sans Mono", ha="right",
              va="top")
    save(fig, path)


@figure("ctf-correction", pages=("ctf",))
@plotstyle.themed
def ctf_correction(path):
    """Phase flipping of one image; Wiener averaging of 200 images at one defocus or spread over a range."""
    s = np.linspace(0, 1 / 3, 1000)
    c = ctf_1d(s, 15000.0)
    fig, (a, b) = new(3.0, ncols=2, gridspec_kw=dict(wspace=0.28))
    a.axhline(0, color=T.axis, lw=0.8)
    a.plot(s, c, color=T.ink3, lw=0.9, label="CTF")
    a.plot(s, np.abs(c), color=T.series[0], lw=1.3, label="after phase flip: |CTF|")
    a.set_ylim(-1.1, 1.75)
    a.set_yticks([-1, -0.5, 0, 0.5, 1])
    a.set_ylabel("transfer")
    a.set_title("One image at 1.5 µm defocus", loc="left")
    common.legend(a, loc="upper right", fontsize=8, ncol=2)
    ratio, n = 20.0, 200                                              # sigma^2 / tau^2 per image; images averaged
    one = n * c ** 2
    dfs = np.linspace(8000.0, 25000.0, n)
    spread = sum(ctf_1d(s, d) ** 2 for d in dfs)
    b.plot(s, one / (one + ratio), color=T.series[1], lw=1.1, label="200 images at 1.5 µm")
    b.plot(s, spread / (spread + ratio), color=T.series[0], lw=1.5, label="200 images, 0.8 to 2.5 µm")
    b.set_ylim(0, 1.4)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1])
    b.set_ylabel("signal kept (Wiener)")
    b.set_title(r"200 images, $\sigma^2/\tau^2$ = 20 each", loc="left")
    common.legend(b, loc="upper right", fontsize=8)
    for ax in (a, b):
        res_ticks(ax, 1 / 3, marks=(10, 6, 4, 3))
        ax.set_xlabel("resolution (Å)")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.17)
    save(fig, path)


# ------------------------------------------------------------------------------------------------- picking
PICK_D = 160.0                    # Å: the simulated particle's diameter
PICK_DF = 15000.0                 # Å: its micrograph's defocus


def _particle_projection(g, n_px: int, apix: float, diameter: float) -> np.ndarray:
    """One random view of a compact, protein-like particle: six Gaussian domains (sigma 18 Å) packed inside a sphere
    of the diameter, projected along z (n_px x n_px, centred)."""
    r = diameter / 2
    c = []
    while len(c) < 6:
        p = g.uniform(-r + 22, r - 22, 3)
        if np.linalg.norm(p) < r - 22 and all(np.linalg.norm(p - q) > 30 for q in c):
            c.append(p)
    c = np.asarray(c)
    q, _ = np.linalg.qr(g.standard_normal((3, 3)))            # a random rotation
    c = c @ q.T
    ax = (np.arange(n_px) - n_px // 2) * apix
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    return sum(np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 18.0 ** 2)) for x, y, _ in c)


def pick_micrograph(n=2048, apix=2.0, n_particles=150, snr=0.01, seed=3):
    """A simulated cryo-EM micrograph for the picking figures: n_particles different random particles of 160 Å
    (each _particle_projection draws new domain positions and a new direction), at least
    1.15 diameters apart, imaged at 300 kV with 1.5 µm defocus (dark protein), plus white detector noise; snr = the
    particles' mean pixel variance over the noise variance (at this pixel size). Returns (image, true positions in Å
    (x, y), the CTF as a namespace)."""
    from types import SimpleNamespace
    from celeris.engine import ctf_2d
    g = rng(seed)
    pos = []
    lo, hi = 0.6 * PICK_D, n * apix - 0.6 * PICK_D
    while len(pos) < n_particles:
        p = g.uniform(lo, hi, 2)
        if all(np.hypot(*(p - q)) > 1.15 * PICK_D for q in pos):
            pos.append(p)
    pos = np.asarray(pos)
    obj = np.zeros((n, n))
    m = int(PICK_D / apix) + 8
    for x, y in pos:
        ix, iy = int(round(x / apix)), int(round(y / apix))
        pr = _particle_projection(g, m, apix, PICK_D)
        obj[iy - m // 2:iy - m // 2 + m, ix - m // 2:ix - m // 2 + m] += pr
    fy = (torch.fft.fftfreq(n) * n).float()
    fx = torch.arange(n // 2 + 1, dtype=torch.float32)
    c = ctf_2d(torch.tensor([[PICK_DF, PICK_DF, 0.0, 0.0, 0.0, 1.0]]), optics(), fy, fx, n * apix)[0]
    img = -torch.fft.irfft2(torch.fft.rfft2(torch.from_numpy(obj).float()) * c, s=(n, n)).numpy()
    sig = img.var() * n * n / (n_particles * (PICK_D / apix) ** 2 * math.pi / 4)     # variance where particles are
    img = img + g.standard_normal((n, n)) * math.sqrt(sig / snr)
    ctf = SimpleNamespace(defocus_u=PICK_DF, defocus_v=PICK_DF, angle=0.0)
    return torch.from_numpy(img).float(), pos, ctf


def match(found: np.ndarray, truth: np.ndarray, dist: float) -> np.ndarray:
    """Which of `found` (best first) match a true position within dist, one to one, greedily."""
    from scipy.spatial import cKDTree
    hit = np.zeros(len(found), bool)
    used = np.zeros(len(truth), bool)
    tree = cKDTree(truth)
    for i, p in enumerate(found):
        for j in sorted(tree.query_ball_point(p, dist), key=lambda j: np.hypot(*(truth[j] - p))):
            if not used[j]:
                used[j], hit[i] = True, True
                break
    return hit


_PICKS = {}


def auto_picks():
    """The automatic blob picker (Pick's defaults) on the simulated micrograph, cached for the two figures."""
    if not _PICKS:
        from celeris import picking as pk
        img, truth, ctf = pick_micrograph()
        c = pk.blob_auto_candidates(img, 2.0, PICK_D, ctf, optics(), True, 0.5, keep_maps=True,
                                    noise_floor=pk.BLOB_NOISE_FLOOR, min_score=pk.BLOB_MIN_SCORE)
        filt = (c.local_std <= 2.0) & (np.abs(c.local_mean) <= 3.0) & c.noise_ok
        _PICKS.update(img=img.numpy(), truth=truth, c=c, filt=filt, hit=match(c.xy_a, truth, PICK_D / 2))
    return _PICKS


def _circles(ax, xy, r, color, lw=1.0, ls="-"):
    from matplotlib.patches import Circle
    for x, y in xy:
        ax.add_patch(Circle((x, y), r, fill=False, ec=color, lw=lw, ls=ls))


@figure("pick-blob", pages=("pick",), ext="png")
@plotstyle.themed
def pick_blob(path):
    """The automatic blob picker on a simulated micrograph: raw, prepared, score map with the picks."""
    P = auto_picks()
    c, truth = P["c"], P["truth"]
    k = (c.score >= c.default_threshold) & P["filt"]
    wa = float(c.work["apix"])
    lim = 2048.0                                                       # Å: the quarter of the field shown
    fig, axes = new(2.75, ncols=3, gridspec_kw=dict(wspace=0.04))
    raw = P["img"][: int(lim / 2.0), : int(lim / 2.0)]
    F = np.fft.rfft2(raw)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(raw.shape[0]), np.fft.rfftfreq(raw.shape[1]), indexing="ij")) / 2.0
    raw = np.fft.irfft2(F * np.exp(-(f * 30.0) ** 2), s=raw.shape)      # a low-pass (~30 Å) for the screen
    n = int(lim / wa)
    panels = [(raw, "Micrograph"), (c.work["image"][:n, :n], f"Prepared ({wa:.0f} Å/px)"),
              (c.work["score"][:n, :n], "Score z and picks")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(plotstyle.norm_img(im, 0.5, 99.5), cmap=plotstyle.GRAY, extent=[0, lim, lim, 0], interpolation="none")
        ax.set_xlim(0, lim)
        ax.set_ylim(lim, 0)
        plotstyle.image_axes(ax)
        ax.set_title(title, loc="left", fontsize=9.5)
    a = axes[2]
    inside = lambda xy: (xy[:, 0] < lim) & (xy[:, 1] < lim)
    hit = P["hit"]
    found = c.xy_a[k & hit & inside(c.xy_a)]
    false = c.xy_a[k & ~hit & inside(c.xy_a)]
    got = match(truth, c.xy_a[k], PICK_D / 2)
    missed = truth[~got & inside(truth)]
    _circles(a, found, PICK_D / 2, T.series[0], 1.4)
    _circles(a, false, PICK_D / 2, T.series[1], 1.4)
    _circles(a, missed, PICK_D / 2, T.series[0], 1.6, (0, (2.5, 2)))
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="", mfc="none", mec=col, ms=8, label=lab)
          for col, lab in ((T.series[0], "pick on a particle"), (T.series[1], "pick on background"))]
    if len(missed):
        hd.append(Line2D([], [], color=T.series[0], lw=1.6, ls=(0, (2.5, 2)), label="particle missed (dashed)"))
    fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    axes[0].plot([lim * 0.06, lim * 0.06 + 500], [lim * 0.93] * 2, color=T.surface, lw=4, solid_capstyle="butt")
    axes[0].plot([lim * 0.06, lim * 0.06 + 500], [lim * 0.93] * 2, color=T.ink, lw=2, solid_capstyle="butt")
    axes[0].text(lim * 0.06 + 250, lim * 0.89, "500 Å", ha="center", va="bottom", fontsize=8.5, color=T.ink,
                 bbox=dict(fc=T.surface, ec="none", pad=1.0, alpha=0.8))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.12)
    save(fig, path)


@figure("pick-threshold", pages=("pick",))
@plotstyle.themed
def pick_threshold(path):
    """How the automatic threshold is chosen: peaks of the micrograph and of its phase-randomised copies (per copy:
    picking.BLOB_NULL_COPIES pooled) above each score, the two rules and the floor; precision and recall against the
    simulated truth."""
    from celeris import picking as pk
    P = auto_picks()
    c, hit, filt = P["c"], P["hit"], P["filt"]
    s = np.linspace(0.0, 5.0, 501)
    real = np.array([(c.score >= t).sum() for t in s])
    null = np.array([(c.null_score >= t).sum() for t in s]) / c.null_copies
    t_fdr = pk.fdr_threshold(c.score, c.null_score, pk.BLOB_FDR, c.null_copies)[0]
    t_ex = pk.excess_threshold(c.score, c.null_score, copies=c.null_copies)
    ex = real - null
    o = np.sort(c.score)[::-1]                                         # E as excess_threshold counts it (at the peaks;
    r = np.arange(1, len(o) + 1)                                       # per copy: may be a fraction)
    e = r - (len(c.null_score) - np.searchsorted(np.sort(c.null_score), o)) / c.null_copies
    E = float(e[e >= pk.BLOB_EXCESS_Z * np.sqrt(2 * r - e)].max())
    fig, (a, b) = new(3.3, ncols=2, gridspec_kw=dict(wspace=0.3))
    a.plot(s, real, color=T.series[0], lw=1.6, label="micrograph, $R(s)$")
    a.plot(s, null, color=T.series[1], lw=1.6, label="copies, $N(s)$")
    pos = ex >= 1                                    # (counts per copy: fractions below one fall off the log axis)
    a.plot(s[pos], ex[pos], color=T.series[2], lw=1.3, label="excess, $R - N$")
    a.plot(s, pk.BLOB_FDR * real, color=T.ink3, lw=0.9, ls="--", label=f"{pk.BLOB_FDR:g} $R(s)$")
    a.set_yscale("log")
    a.set_ylim(0.8, 6000)
    a.set_xlim(0, 5)
    a.set_xlabel("score $s$ (z)")
    a.set_ylabel("peaks with score ≥ $s$")
    common.legend(a, loc="lower left", fontsize=8, handlelength=1.4)    # (clear of the excess curve)
    marks = [(t_fdr, f"ratio rule {t_fdr:.2f}", 3000, "left"), (t_ex, f"{pk.BLOB_KEEP:g}E peaks {t_ex:.2f}", 3000, "right"),
             (pk.BLOB_MIN_SCORE, f"floor {pk.BLOB_MIN_SCORE:g}", 1200, "left")]
    for t, lab, y, ha in marks:
        a.axvline(t, color=T.ink3, lw=0.8, ls=":")
        a.text(t + (0.06 if ha == "left" else -0.06), y, lab, fontsize=8, color=T.ink2, va="center", ha=ha)
    a.set_title(f"Choosing the threshold (E = {E:g})", loc="left")
    ts = np.linspace(0.5, 4.5, 161)
    prec, rec = [], []
    for t in ts:
        k = (c.score >= t) & filt
        prec.append(hit[k].mean() if k.any() else np.nan)
        rec.append(hit[k].sum() / len(P["truth"]))
    b.plot(ts, rec, color=T.series[0], lw=1.6, label="recall")
    b.plot(ts, prec, color=T.series[1], lw=1.6, label="precision")
    th = c.default_threshold
    k = (c.score >= th) & filt
    b.axvline(th, color=T.ink3, lw=0.8, ls=":")
    b.text(th + 0.06, 0.08, f"automatic threshold {th:.2f}:\n{k.sum()} picks, precision {hit[k].mean():.2f},"
           f"\nrecall {hit[k].sum() / len(P['truth']):.2f}", fontsize=8, color=T.ink2, va="bottom")
    b.set_xlim(0.5, 4.5)
    b.set_ylim(0, 1.05)
    b.set_xlabel("threshold (z)")
    b.set_ylabel("fraction")
    common.legend(b, loc="upper right", bbox_to_anchor=(1, 0.92), fontsize=8)    # (clear of both curves)
    b.set_title("Against the simulated truth", loc="left")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.15)
    save(fig, path)


@figure("deeppick-score", pages=("deeppick",), ext="png")
@plotstyle.themed
def deeppick_score(path):
    """The shipped general model on the simulated micrograph of the pick figures: its input, its probability map
    with the picks at the general threshold, and the candidates' probabilities against the simulated truth."""
    from celeris import picknet as pn
    img, truth, ctf = pick_micrograph()
    net = pn.load()
    base, wa = pn.prepare(img, 2.0, PICK_D, ctf, optics(), True)
    p = pn.score_map_multi(net, img, 2.0, PICK_D, ctf, optics(), True, base, npxs=pn.GENERAL_SCALES)
    c = pn.candidates(p, base, wa, PICK_D, pn.GENERAL_MIN_DIST)
    filt = (c.local_std <= 2.0) & (np.abs(c.local_mean) <= 3.0)
    hit = match(c.xy_a, truth, PICK_D / 2)
    th = pn.GENERAL_THRESHOLD
    k = (c.score >= th) & filt
    lim = 2048.0
    n = int(round(lim / float(wa)))
    fig = plotstyle.plt.figure(figsize=(7.2, 2.75))
    a1 = fig.add_axes([0.01, 0.13, 0.3, 0.77])
    a2 = fig.add_axes([0.33, 0.13, 0.3, 0.77])
    a3 = fig.add_axes([0.72, 0.2, 0.27, 0.7])
    a1.imshow(plotstyle.norm_img(base.numpy()[:n, :n], 0.5, 99.5), cmap=plotstyle.GRAY, extent=[0, lim, lim, 0],
              interpolation="none")
    pmax = 0.6                                   # the general model's probabilities stay below ~0.5 (GE-binomial)
    a2.imshow(p.numpy()[:n, :n], cmap=plotstyle.GRAY, vmin=0, vmax=pmax, extent=[0, lim, lim, 0], interpolation="none")
    for ax, t in ((a1, f"Input ({float(wa):.1f} Å/px)"), (a2, "Probability and picks")):
        ax.set_xlim(0, lim)
        ax.set_ylim(lim, 0)
        plotstyle.image_axes(ax)
        ax.set_title(t, loc="left", fontsize=9.5)
    inside = (c.xy_a[:, 0] < lim) & (c.xy_a[:, 1] < lim)
    _circles(a2, c.xy_a[k & hit & inside], PICK_D / 2, T.series[0], 1.4)
    _circles(a2, c.xy_a[k & ~hit & inside], PICK_D / 2, T.series[1], 1.4)
    got = match(truth, c.xy_a[k], PICK_D / 2)
    miss = truth[~got & (truth[:, 0] < lim) & (truth[:, 1] < lim)]
    _circles(a2, miss, PICK_D / 2, T.series[0], 1.6, (0, (2.5, 2)))
    bins = np.linspace(0, pmax, 25)
    a3.hist([c.score[filt & hit], c.score[filt & ~hit]], bins, color=[T.series[0], T.series[1]], stacked=True,
            label=["on a particle", "background"])
    a3.axvline(th, color=T.ink2, lw=1.0, ls=":", label=f"threshold {th:g}")
    a3.set_xlim(0, pmax)
    a3.set_xlabel("probability at the peak")
    a3.set_ylabel("candidates")
    a3.set_title("Candidates", loc="left", fontsize=9.5)
    a3.set_ylim(0, 75)                           # (the background's lowest bins run off the top)
    common.legend(a3, loc="upper right", fontsize=8)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], marker="o", ls="", mfc="none", mec=col, ms=8, label=lab)
          for col, lab in ((T.series[0], "pick on a particle"), (T.series[1], "on background"))]
    if len(miss):
        hd.append(Line2D([], [], color=T.series[0], lw=1.6, ls=(0, (2.5, 2)), label="missed (dashed)"))
    fig.legend(handles=hd, loc="lower left", ncol=3, fontsize=8.5, frameon=False, columnspacing=1.2,
               bbox_to_anchor=(0.0, -0.01))
    save(fig, path)


# ------------------------------------------------------------------------------------------- template matching
TM_APIX, TM_BOX, TM_N, TM_STEP = 1.75, 48, 384, 12.0


def tm_search():
    """2D template matching (celeris.tm2d's exhaustive search) on a simulated micrograph: 12 copies of adenylate
    kinase (the Cα atoms of PDB 1AKE chain A as a density map, B 30 Å²) at orientations of the search grid, 300 kV,
    1.0 µm defocus, per-pixel signal-to-noise ratio 0.08 at 1.75 Å per pixel; and the same search on a phase-randomised
    copy of the micrograph. Returns a dict of the z-maps, positions and trial count."""
    from celeris import tm2d
    from celeris.abinitio import Volume
    from celeris.engine import ctf_2d
    vmap = common.model_map(TM_BOX, TM_APIX, b_factor=30.0, name="adk_1ake_a_ca.pdb").astype(np.float32)
    vol = Volume(TM_BOX, "cpu", pad=2, grid_correct=True)
    vol.set_real(torch.from_numpy(vmap))
    g = rng(5)
    A = tm2d.orientations(TM_STEP, TM_STEP)
    A_true = A[g.choice(len(A), 12, replace=False)]
    fy, fx = tm2d.freqs(TM_BOX, "cpu")
    c = ctf_2d(torch.tensor([[10000.0, 10000.0, 0, 0, 0, 1.0]]), optics(), fy, fx, TM_BOX * TM_APIX)[0]
    imgs = torch.fft.irfft2(tm2d.project(vol, A_true) * c, s=(TM_BOX, TM_BOX), norm="forward").numpy()
    n = TM_N
    mic = np.zeros((n, n))
    pos = []
    while len(pos) < 12:
        p = g.uniform(TM_BOX, n - TM_BOX, 2)
        if all(np.hypot(*(p - q)) > TM_BOX for q in pos):
            pos.append(p)
    for im, (x, y) in zip(imgs, pos):
        ix, iy = int(x) - TM_BOX // 2, int(y) - TM_BOX // 2
        mic[iy:iy + TM_BOX, ix:ix + TM_BOX] += im
    sig = mic[mic != 0].var()
    mic = -mic + g.standard_normal((n, n)) * math.sqrt(sig / 0.08)
    F = np.fft.rfft2(mic)
    null = np.fft.irfft2(np.abs(F) * np.exp(1j * np.angle(np.fft.rfft2(g.standard_normal((n, n))))), s=(n, n))
    out = dict(pos=np.asarray(pos), n_trials=len(A), mic=mic)
    for key, m in (("z", mic), ("z_null", null)):
        wh = tm2d.whiten(torch.from_numpy(m).float(), TM_APIX, TM_APIX, dark=True)
        tm = tm2d.Templates(vol, TM_APIX, 3.5, optics(), wh)
        r = tm2d.search_full(wh, tm, A, tm2d.ctf_rows(10000.0, 10000.0, 0.0, np.array([0.0])))
        out[key] = np.asarray(r["z"], np.float64)
    return out


@figure("templatematch-z", pages=("templatematch",), ext="png")
@plotstyle.themed
def templatematch_z(path):
    """The z-map of a template search on a simulated micrograph, and the number of pixels above each z on the
    micrograph and on its phase-randomised copy against the independent-Gaussian prediction behind the threshold."""
    from scipy.special import ndtr
    from celeris import tm2d
    if "tm" not in _PICKS:
        _PICKS["tm"] = tm_search()
    r = _PICKS["tm"]
    z, zn, nt = r["z"], r["z_null"], r["n_trials"]
    e = TM_BOX // 2                                                  # the search's own border: no full template
    zi, zni = z[e:-e, e:-e], zn[e:-e, e:-e]
    npix = zi.size
    th = tm2d.threshold_for(npix, nt)
    fig = plotstyle.plt.figure(figsize=(7.2, 3.1))
    a = fig.add_axes([0.01, 0.06, 0.36, 0.84])
    b = fig.add_axes([0.5, 0.16, 0.48, 0.74])
    lim = TM_N * TM_APIX
    from scipy.ndimage import maximum_filter
    a.imshow(maximum_filter(z, 5), cmap=plotstyle.GRAY, vmin=3.0, vmax=8.0, extent=[0, lim, lim, 0],
             interpolation="none")
    _circles(a, r["pos"] * TM_APIX, 30.0, T.series[0], 1.3)
    plotstyle.image_axes(a)
    a.set_title("z of the best orientation", loc="left", fontsize=9.5)
    a.plot([30, 230], [lim - 30] * 2, color=T.ink, lw=2.5, solid_capstyle="butt")
    a.text(130, lim - 45, "200 Å", ha="center", va="bottom", fontsize=8.5, color=T.ink,
           bbox=dict(fc=T.surface, ec="none", pad=1.0, alpha=0.8))
    t = np.linspace(2.0, 10.0, 321)
    above = np.array([(zi >= x).sum() for x in t], float)
    above_n = np.array([(zni >= x).sum() for x in t], float)
    pred = npix * (1 - ndtr(t) ** nt)                    # best of nt independent N(0, 1) per pixel
    b.plot(t, np.where(above > 0, above, np.nan), color=T.series[0], lw=1.6, label="micrograph")
    b.plot(t, np.where(above_n > 0, above_n, np.nan), color=T.series[1], lw=1.6, label="random-phase copy")
    b.plot(t, pred, color=T.ink3, lw=1.0, ls="--", label=f"independent trials, $N_T$ = {nt:,}")
    b.axvline(th, color=T.ink2, lw=0.9, ls=":")
    b.text(th + 0.08, 2e3, f"$z^*$ = {th:.2f}\n(1 expected\nfalse pixel)", fontsize=8, color=T.ink2, va="top")
    pz = [float(z[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max()) for x, y in r["pos"]]
    b.plot(pz, np.full(len(pz), 0.6), "|", color=T.series[0], ms=9, mew=1.4)
    b.text(min(pz) - 0.1, 0.6, "particles", fontsize=8, color=T.series[0], ha="right", va="center")
    b.set_yscale("log")
    b.set_ylim(0.4, 3e5)
    b.set_xlim(2, 10)
    b.set_xlabel("z")
    b.set_ylabel("pixels with z ≥ value")
    common.legend(b, loc="upper right", fontsize=8)
    b.set_title("How many pixels reach each z", loc="left", fontsize=9.5)
    save(fig, path)


# -------------------------------------------------------------------------------------------------- extraction
@figure("extract-box", pages=("extract",), ext="png")
@plotstyle.themed
def extract_box(path):
    """A particle's image spread by the CTF beyond the particle, in the automatic box with the background ring; the
    same image phase-flipped; and the automatic box against the particle size (celeris.picking.box_for)."""
    from celeris import picking as pk
    from celeris.engine import ctf_2d
    apix, L, df = 1.0, 60.0, 20000.0
    box_a = pk.box_for(L, df, 5.0, optics().wavelength)
    n = pk.suggest_box(box_a, apix)
    v = common.model_map(64, apix, b_factor=20.0, name="adk_1ake_a_ca.pdb")
    proj = np.zeros((n, n))
    proj[n // 2 - 32:n // 2 + 32, n // 2 - 32:n // 2 + 32] = v.sum(0)
    fy = (torch.fft.fftfreq(n) * n).float()
    fx = torch.arange(n // 2 + 1, dtype=torch.float32)
    c = ctf_2d(torch.tensor([[df, df, 0.0, 0.0, 0.0, 1.0]]), optics(), fy, fx, n * apix)[0]
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij")) / apix
    lp = torch.from_numpy(np.exp(-(f * 4.0) ** 2)).float()                 # the image to about 4 Å
    P = torch.fft.rfft2(torch.from_numpy(proj).float())
    img = torch.fft.irfft2(P * c * lp, s=(n, n)).numpy()
    flip = torch.fft.irfft2(P * c.abs() * lp, s=(n, n)).numpy()            # sign(CTF) x CTF = |CTF|
    fig = plotstyle.plt.figure(figsize=(7.2, 2.9))
    axes = [fig.add_axes([0.012, 0.1, 0.29, 0.78]), fig.add_axes([0.32, 0.1, 0.29, 0.78])]
    b = fig.add_axes([0.71, 0.2, 0.27, 0.68])
    from matplotlib.patches import Circle
    ext = [-n * apix / 2, n * apix / 2, n * apix / 2, -n * apix / 2]
    for ax, im, t in ((axes[0], img, "Recorded (2 µm defocus)"), (axes[1], flip, "Phase-flipped")):
        lim = np.percentile(np.abs(im), 99.7)
        ax.imshow(im, cmap=plotstyle.GRAY, vmin=-lim, vmax=lim, extent=ext, interpolation="none")
        ax.add_patch(Circle((0, 0), L / 2, fill=False, ec=T.series[0], lw=1.3))
        from celeris.particleimage import RING_DIAMETER, RING_MAX
        ring = min(RING_DIAMETER * L, RING_MAX * n * apix / 2)        # (a round particle: pick diameter = L)
        ax.add_patch(Circle((0, 0), ring, fill=False, ec=T.series[1], lw=1.3, ls=(0, (3, 2))))
        plotstyle.image_axes(ax)
        ax.set_title(t, loc="left", fontsize=9.5)
    axes[0].text(-n * apix / 2 + 6, n * apix / 2 - 8, f"box {n * apix:.0f} Å", fontsize=8.5, color=T.ink, va="bottom",
                 bbox=dict(fc=T.surface, ec="none", pad=1.0, alpha=0.8))
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color=T.series[0], lw=1.3, label=f"particle, {L:.0f} Å"),
          Line2D([], [], color=T.series[1], lw=1.3, ls=(0, (3, 2)), label="background ring starts")]
    fig.legend(handles=hd, loc="lower left", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.02, -0.02))
    part = np.linspace(50, 400, 200)
    for d, col in ((10000.0, T.series[0]), (20000.0, T.series[1]), (30000.0, T.series[2])):
        b.plot(part, [pk.box_for(x, d, 5.0, optics().wavelength) for x in part], color=col, lw=1.5,
               label=f"{d / 1e4:.0f} µm")
    b.plot(part, 1.5 * part, color=T.ink3, lw=0.9, ls="--", label="1.5 × particle")
    b.set_xlim(50, 400)
    b.set_ylim(0, 700)
    b.set_xlabel("particle size L (Å)")
    b.set_ylabel("automatic box (Å)")
    b.set_title("Box for signal to 5 Å", loc="left", fontsize=9.5)
    common.legend(b, loc="lower right", fontsize=8)
    save(fig, path)


# ------------------------------------------------------------------------------------------------ import picks
@figure("importpicks-check", pages=("importpicks",), ext="png")
@plotstyle.themed
def importpicks_check(path):
    """ImportPicks' orientation check on the simulated micrograph of the pick figures: the contrast map with the true
    picks and the same picks mirrored top to bottom, and z of every mirror image of the mapping."""
    from celeris import importpicks as ip
    img, truth, _ = pick_micrograph()
    img = img.numpy()
    apix, n = 2.0, img.shape[0]
    D, valid, b = ip.contrast_map(img, apix, PICK_D)
    px, py = truth[:, 0] / apix, truth[:, 1] / apix                     # our pixels, centres at integers
    names, zs = [], []
    for name, tr, fx, fy in ip.candidates(True):
        x, y = (py, px) if tr else (px, py)
        x, y = ip.transform(x, y, n, n, fx, fy)
        v = -1.0 * ip._at(D, valid, b, x, y)                             # dark particles score positive
        v = v[np.isfinite(v)]
        names.append(name)
        zs.append(float(v.mean() * math.sqrt(len(v))))
        n_scored = len(v)
    fig = plotstyle.plt.figure(figsize=(7.2, 3.0))
    a = fig.add_axes([0.01, 0.12, 0.36, 0.78])
    c = fig.add_axes([0.6, 0.17, 0.38, 0.73])
    lim = n * apix
    a.imshow(-D, cmap=plotstyle.GRAY, vmin=-3, vmax=4, extent=[0, lim, lim, 0], interpolation="none")
    _circles(a, truth, PICK_D / 2, T.series[0], 1.2)
    mir = np.c_[truth[:, 0], (n - 1) * apix - truth[:, 1]]
    _circles(a, mir, PICK_D / 2, T.series[1], 1.2, (0, (2.5, 2)))
    a.set_xlim(0, lim / 2)
    a.set_ylim(lim / 2, 0)
    plotstyle.image_axes(a)
    a.set_title("Contrast map and picks (a quarter)", loc="left", fontsize=9.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=T.series[0], lw=1.3, label="as written"),
                        Line2D([], [], color=T.series[1], lw=1.3, ls=(0, (2.5, 2)), label="mirrored in y")],
               loc="lower left", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.0, -0.02))
    y = np.arange(len(names))[::-1]
    cols = [T.series[0] if k == 0 else (T.series[1] if nm == "flip y" else T.ink3) for k, nm in enumerate(names)]
    c.barh(y, zs, color=cols, height=0.65)
    c.set_yticks(y, names, fontsize=8.5)
    c.axvline(ip.Z_OK, color=T.ink2, lw=0.9, ls=":")
    c.text(ip.Z_OK + 0.8, y[3], f"z = {ip.Z_OK:g}", fontsize=8, color=T.ink2, va="center")
    c.axvline(0, color=T.axis, lw=0.8)
    c.set_xlabel("z of the picks on the contrast map")
    c.set_title(f"Every mirror image ({n_scored} picks scored)", loc="left", fontsize=9.5)
    save(fig, path)


# ------------------------------------------------------------------------------------------ overview, averaging
@figure("rosenthal-henderson", pages=("overview", "bestmicrographs"))
@plotstyle.themed
def rosenthal_henderson(path):
    """The Rosenthal-Henderson line for three B-factors through one point, as 1/d^2 against ln N and as N against d."""
    n0, d0 = 20000.0, 3.5
    N = np.logspace(2, 7, 300)
    fig, (a, b) = new(3.0, ncols=2, gridspec_kw=dict(wspace=0.3))
    for B, col in ((40.0, T.series[0]), (80.0, T.series[1]), (160.0, T.series[2])):
        inv = 1 / d0 ** 2 + (2 / B) * np.log(N / n0)
        ok = inv > 0
        a.plot(N[ok], inv[ok], color=col, lw=1.6, label=f"B = {B:g} Å²")
        d = np.linspace(2.2, 8.0, 300)
        b.plot(d, n0 * np.exp(B / 2 * (1 / d ** 2 - 1 / d0 ** 2)), color=col, lw=1.6, label=f"B = {B:g} Å²")
    a.set_xscale("log")
    a.set_xlim(1e2, 1e7)
    marks = (8, 5, 4, 3.5, 3, 2.5, 2.2)
    a.set_ylim(1 / 8 ** 2, 1 / 2.2 ** 2)
    a.set_yticks([1 / r ** 2 for r in marks], [f"{r:g}" for r in marks])
    a.set_xlabel("particles N")
    a.set_ylabel("resolution d (Å), axis in 1/d²")
    a.plot([n0], [1 / d0 ** 2], "o", color=T.ink, ms=4)
    common.legend(a, loc="upper left", fontsize=8)
    a.set_title("1/d² grows with ln N", loc="left")
    b.set_yscale("log")
    b.set_xlim(8.0, 2.2)
    b.set_ylim(1e2, 1e8)
    b.set_xlabel("resolution d (Å)")
    b.set_ylabel("particles needed")
    b.plot([d0], [n0], "o", color=T.ink, ms=4)
    common.legend(b, loc="upper left", fontsize=8)
    b.set_title("The cost of resolution", loc="left")
    for ax in (a, b):
        plotstyle.grid_y(ax)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.17)
    save(fig, path)


@figure("averaging", pages=("overview",), ext="png")
@plotstyle.themed
def averaging(path):
    """Averages of 1, 10, 100 and 1,000 noisy copies of one projection: the SNR grows as N."""
    v = common.model_map(64, 1.0, b_factor=30.0, name="adk_1ake_a_ca.pdb")
    p = v.sum(0)
    g = rng(11)
    noise_sd = p.std() * math.sqrt(1 / 0.05)                     # one image: SNR 0.05 per pixel
    counts = (1, 10, 100, 1000)
    fig, axes = new(1.75, ncols=5, gridspec_kw=dict(wspace=0.05))
    lim = np.percentile(p, 99.5)
    for ax, n in zip(axes, counts):
        avg = p + g.standard_normal((n, 64, 64)).mean(0) * noise_sd
        ax.imshow(avg, cmap=plotstyle.GRAY, vmin=-0.6 * lim, vmax=1.2 * lim, interpolation="none")
        plotstyle.image_axes(ax)
        ax.set_title(f"N = {n:,}  (SNR {0.05 * n:g})", loc="center", fontsize=8.5)
    axes[4].imshow(p, cmap=plotstyle.GRAY, vmin=-0.6 * lim, vmax=1.2 * lim, interpolation="none")
    plotstyle.image_axes(axes[4])
    axes[4].set_title("noise-free", loc="center", fontsize=8.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.02)
    save(fig, path)


# ---------------------------------------------------------------------------------------------------- fourier
@figure("fourier-spectrum", pages=("fourier",), ext="png")
@plotstyle.themed
def fourier_spectrum(path):
    """An image, its centred amplitude spectrum with resolution rings, and the half plane rfft2 stores."""
    b, apix = 128, 1.5
    v = common.model_map(b, apix, b_factor=40.0, name="adk_1ake_a_ca.pdb")
    img = v.sum(0) + rng(2).standard_normal((b, b)) * v.sum(0).std() * 0.15
    F = np.fft.fftshift(np.fft.fft2(img, norm="forward"))
    amp = np.log10(np.abs(F) + 1e-9)
    L = b * apix
    fig = plotstyle.plt.figure(figsize=(7.2, 2.75))
    a = fig.add_axes([0.01, 0.1, 0.29, 0.77])
    c = fig.add_axes([0.355, 0.1, 0.29, 0.77])
    d = fig.add_axes([0.71, 0.16, 0.27, 0.71])
    a.imshow(img, cmap=plotstyle.GRAY, extent=[0, L, L, 0], interpolation="none")
    plotstyle.image_axes(a)
    a.set_title(f"Image, {b} px at {apix:g} Å", loc="left", fontsize=9.5)
    bar = T.ink if T.name == "dark" else T.surface                  # light on the black image in both themes
    a.plot([12, 62], [L - 10] * 2, color=bar, lw=2.5, solid_capstyle="butt")
    a.text(37, L - 16, "50 Å", ha="center", va="bottom", fontsize=8.5, color=bar)
    lo, hi = np.percentile(amp, [5, 99.8])
    k = b // 2
    c.imshow(amp, cmap=plotstyle.GRAY, vmin=lo, vmax=hi, extent=[-k - 0.5, k - 0.5, k - 0.5, -k - 0.5],
             interpolation="none")
    th = np.linspace(0, 2 * math.pi, 200)
    for res in (20.0, 6.0, 2 * apix):
        r = L / res
        c.plot(r * np.cos(th), r * np.sin(th), color=T.series[1], lw=1.1, ls=(0, (3, 2)))
        lab = f"{res:g} Å" + (" = Nyquist" if res == 2 * apix else "")
        c.text(0, r - 1, lab, color=T.ink, fontsize=8, ha="center", va="bottom",
               bbox=dict(fc=T.surface, ec="none", pad=0.6, alpha=0.85))
    c.set_xlim(-k, k)
    c.set_ylim(k, -k)
    plotstyle.image_axes(c)
    c.set_title("Amplitude spectrum (log)", loc="left", fontsize=9.5)
    # the rfft2 layout: rows in FFT order, columns kx = 0 .. b/2; the kx = 0 and b/2 columns count half
    from matplotlib.patches import Rectangle
    n = 8
    rows = [0, 1, 2, 3, -4, -3, -2, -1]
    for i in range(n):
        for j in range(n // 2 + 1):
            half = j in (0, n // 2)
            d.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fc=T.series[1] if half else T.series[0],
                                  alpha=0.55 if half else 0.4, ec="none"))
    d.set_xlim(-0.6, n // 2 + 0.6)
    d.set_ylim(n - 0.5, -0.6)
    d.set_yticks(range(n), [str(r) for r in rows])
    d.set_xticks(range(n // 2 + 1), [str(j) for j in range(n // 2 + 1)])
    d.set_xlabel("$k_x$ (cycles per box)")
    d.set_ylabel("$k_y$, in stored order")
    d.set_title(f"What rfft2 stores, b = {n}", loc="left", fontsize=9.5)
    for sp in d.spines.values():
        sp.set_visible(False)
    d.tick_params(length=0)
    save(fig, path)


@figure("fourier-binning", pages=("fourier",))
@plotstyle.themed
def fourier_binning(path):
    """Binning by 2 of white noise: Fourier cropping (celeris.engine.ft_resize) against 2 x 2 real-space averaging
    (celeris.preprocess._bin_real): the transfer of each kept frequency and the power folded in from above Nyquist."""
    from celeris.engine import ft_resize
    from celeris.preprocess import _bin_real
    b, nb, n_img = 256, 128, 64
    g = torch.Generator().manual_seed(4)
    x = torch.randn(n_img, b, b, generator=g)
    X = torch.fft.rfft2(x, norm="forward")
    Xc = ft_resize(X, nb)                                           # the original's frequencies the new grid holds
    Y1 = torch.fft.rfft2(torch.fft.irfft2(Xc, s=(nb, nb), norm="forward"), norm="forward")
    Y2 = torch.fft.rfft2(torch.stack([_bin_real(xi, nb, nb, 2) for xi in x]), norm="forward")
    ky = torch.fft.fftfreq(nb) * nb
    kx = torch.arange(nb // 2 + 1).float()
    kr = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).round().long()
    shells = nb // 2
    out = {}
    for name, Y in (("crop", Y1), ("real", Y2)):
        cross = (Y * Xc.conj()).mean(0)                              # complex: 2 x 2 averaging also shifts the
        px = (Xc.abs() ** 2).mean(0)                                 # image by half a fine pixel (a phase ramp),
        H = cross / px                                               # which is transfer, not aliasing
        resid = ((Y - H * Xc).abs() ** 2).mean(0) / px
        h = np.array([float(H.abs()[kr == s].mean()) for s in range(1, shells + 1)])
        r = np.array([float(resid[kr == s].mean()) for s in range(1, shells + 1)])
        out[name] = h, r
    f = np.arange(1, shells + 1) / shells                            # fraction of the new Nyquist
    fig, (a, c) = new(2.9, ncols=2, gridspec_kw=dict(wspace=0.3))
    a.plot(f, out["crop"][0], color=T.series[0], lw=1.6, label="Fourier cropping")
    a.plot(f, out["real"][0], color=T.series[1], lw=1.6, label="2 × 2 average")
    a.set_ylim(0, 1.12)
    a.set_ylabel("amplitude kept")
    a.set_title("Transfer of the kept frequencies", loc="left")
    common.legend(a, loc="lower left", fontsize=8)
    c.plot(f, out["crop"][1], color=T.series[0], lw=1.6, label="Fourier cropping")
    c.plot(f, out["real"][1], color=T.series[1], lw=1.6, label="2 × 2 average")
    c.set_ylim(0, 1.0)
    c.set_ylabel("aliased power / signal power")
    c.set_title("Power folded in from above Nyquist", loc="left")
    common.legend(c, loc="upper left", fontsize=8)
    for ax in (a, c):
        ax.set_xlim(0, 1)
        ax.set_xlabel("frequency / new Nyquist")
        plotstyle.grid_y(ax)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.17)
    save(fig, path)


@figure("fourier-filters", pages=("fourier",))
@plotstyle.themed
def fourier_filters(path):
    """Three low-pass filters with the same cutoff and what each does to a sharp edge in real space."""
    n, k0 = 512, 32.0                                                # cycles per box; cutoff
    k = np.fft.rfftfreq(n) * n
    hard = (k <= k0).astype(float)
    edge = np.clip((1.1 * k0 - k) / (0.2 * k0), 0, 1)
    cosine = np.where(k <= 0.9 * k0, 1.0, np.where(k >= 1.1 * k0, 0.0,
                      0.5 + 0.5 * np.cos(math.pi * (k - 0.9 * k0) / (0.2 * k0))))
    gauss = np.exp(-math.log(2) * (k / k0) ** 2)
    step = (np.arange(n) >= n // 2).astype(float) - 0.5
    S = np.fft.rfft(step)
    fig, (a, c) = new(2.9, ncols=2, gridspec_kw=dict(wspace=0.28))
    x = np.arange(n) - n // 2
    for f, col, lab, lw in ((hard, T.series[0], "hard", 2.6), (cosine, T.series[1], "cosine edge", 1.3),
                            (gauss, T.series[2], "Gaussian", 1.6)):
        a.plot(k / k0, f, color=col, lw=lw, label=lab)
        c.plot(x, np.fft.irfft(S * f, n=n) + 0.5, color=col, lw=lw, label=lab)
    del edge
    a.set_xlim(0, 2)
    a.set_ylim(-0.03, 1.1)
    a.set_xlabel("frequency / cutoff")
    a.set_ylabel("filter f(k)")
    a.set_title("Filters", loc="left")
    common.legend(a, loc="upper right", fontsize=8)
    c.set_xlim(-40, 40)
    c.set_ylim(-0.15, 1.15)
    c.set_xlabel("position (pixels from the edge)")
    c.set_ylabel("filtered step")
    c.set_title("A sharp edge after each filter", loc="left")
    for ax in (a, c):
        plotstyle.grid_y(ax)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.17)
    save(fig, path)


# ------------------------------------------------------------------------------------------------- motion, dose
@figure("motion-drift", pages=("motionctf",))
@plotstyle.themed
def motion_drift(path):
    """A simulated movie's whole-frame drift, and the local motion on a 5 x 5 patch grid fitted by the smooth model
    (celeris.preprocess.MotionModel)."""
    from celeris.preprocess import MotionModel
    n, g = 40, rng(8)
    t = np.arange(n) / (n - 1)
    speed = 2.0 * np.exp(-t * 6) + 0.25                         # Å per frame: fast at first, then steady
    ang = 0.6 + 0.8 * t
    step = np.c_[speed * np.cos(ang), speed * np.sin(ang)]
    drift = np.cumsum(step, 0)
    drift -= drift.mean(0)                                       # the frame-average convention
    gx, gy = np.meshgrid(np.linspace(-0.8, 0.8, 5), np.linspace(-0.8, 0.8, 5))
    xy = np.c_[gx.ravel(), gy.ravel()]
    # a doming of the ice: outward motion growing with the distance from the centre, fastest early
    grow = (1 - np.exp(-t * 5))[None, :, None]
    true = grow * (2.0 * xy[:, None, :] + 0.6 * np.c_[xy[:, 1] ** 2, -xy[:, 0] * xy[:, 1]][:, None, :])
    true -= true.mean(1, keepdims=True)
    meas = true + g.normal(0, 0.35, true.shape)
    tt = torch.tensor(t, dtype=torch.float32)
    mm = MotionModel(torch.tensor(xy, dtype=torch.float32), tt, torch.tensor(meas, dtype=torch.float32))
    fit = mm(torch.tensor(xy, dtype=torch.float32), tt).numpy()
    fig, (a, b) = new(3.4, ncols=2, gridspec_kw=dict(wspace=0.28, width_ratios=(1, 1.05)))
    a.plot(drift[:, 0], drift[:, 1], color=T.series[0], lw=1.4)
    a.scatter(drift[:, 0], drift[:, 1], c=t, cmap=T.density, s=14, zorder=3, edgecolors="none")
    a.plot(*drift[0], "o", color=T.series[1], ms=6, zorder=4)
    a.text(drift[0, 0] + 0.6, drift[0, 1] - 0.3, "frame 1", fontsize=8.5, color=T.ink2, va="top")
    a.text(drift[-1, 0] + 0.6, drift[-1, 1], f"frame {n}", fontsize=8.5, color=T.ink2, va="center")
    a.set_aspect("equal", adjustable="datalim")
    a.set_xlabel("x shift (Å)")
    a.set_ylabel("y shift (Å)")
    a.set_title(f"Whole-frame drift, {np.linalg.norm(np.diff(drift, axis=0), axis=1).sum():.0f} Å", loc="left")
    plotstyle.grid_y(a)
    mag = 0.1                                                     # Å of motion -> units of the -1..1 frame
    for p in range(len(xy)):
        b.plot(xy[p, 0] + mag * meas[p, ::4, 0], xy[p, 1] + mag * meas[p, ::4, 1], ".", color=T.ink3, ms=2.5)
        b.plot(xy[p, 0] + mag * fit[p, :, 0], xy[p, 1] + mag * fit[p, :, 1], color=T.series[0], lw=1.3)
        b.plot(xy[p, 0] + mag * fit[p, -1, 0], xy[p, 1] + mag * fit[p, -1, 1], "o", color=T.series[0], ms=2.5)
    b.plot([-0.95, -0.95 + mag * 2], [1.08, 1.08], color=T.ink, lw=2, solid_capstyle="butt")
    b.text(-0.95 + mag, 1.12, "2 Å", fontsize=8.5, color=T.ink, ha="center", va="bottom")
    b.set_xlim(-1.05, 1.05)
    b.set_ylim(-1.05, 1.25)
    b.set_aspect("equal")
    b.set_xticks([-1, 0, 1])
    b.set_yticks([-1, 0, 1])
    b.set_xlabel("position x (micrograph from -1 to 1)")
    b.set_ylabel("position y")
    b.set_title(f"Local motion (rms {mm.rms:.2f} Å)", loc="left")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.14)
    save(fig, path)


@figure("dose-weights", pages=("motionctf",))
@plotstyle.themed
def dose_weights_fig(path):
    """The critical exposure of Grant and Grigorieff (2015) and the dose weights of a 40-frame movie of 50 e/Å²
    (celeris.preprocess.dose_weights)."""
    from celeris.preprocess import dose_weights
    n, total = 40, 50.0
    s = np.linspace(1 / 40, 1 / 2.5, 300)
    ne = 0.245 * s ** -1.665 + 2.81
    fig, (a, b) = new(3.0, ncols=2, gridspec_kw=dict(wspace=0.3))
    a.plot(s, ne, color=T.series[0], lw=1.6)
    a.set_yscale("log")
    a.set_ylim(3, 300)
    res_ticks(a, 1 / 2.5, marks=(20, 10, 6, 4, 3, 2.5))
    a.set_ylabel("critical exposure $N_e$ (e⁻/Å²)")
    a.set_title("Signal halves every $2 N_e \\ln 2$", loc="left")
    plotstyle.grid_y(a)
    frames = np.arange(1, n + 1)
    for res, col in ((20.0, T.series[0]), (6.0, T.series[1]), (3.0, T.series[2])):
        w = dose_weights(n, total / n, torch.tensor([1 / res]))[:, 0].numpy()
        b.plot(frames, w, color=col, lw=1.6, label=f"{res:g} Å")
    b.axhline(1, color=T.ink3, lw=0.8, ls="--")
    b.set_xlim(1, n)
    b.set_ylim(0, 3.2)
    b.set_xlabel(f"frame ({total:g} e⁻/Å² in {n} frames)")
    b.set_ylabel("weight $w_i$")
    b.set_title("Dose weights, $\\sum_i w_i^2 = n$", loc="left")
    common.legend(b, loc="upper right", fontsize=8)
    plotstyle.grid_y(b)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.17)
    save(fig, path)


# ------------------------------------------------------------------------------------------------------ curate
@figure("curate-limits", pages=("curate",))
@plotstyle.themed
def curate_limits(path):
    """Curate's default limits and flags (celeris.curate.limits, judge, flagged) on the statistics of 400 simulated
    micrographs: kept, flagged and kept, and left out, per statistic."""
    import pandas as pd
    from celeris import curate as cu
    g = rng(21)
    n = 400
    fit = np.exp(g.normal(np.log(4.6), 0.22, n))
    bad = g.random(n) < 0.08                                          # thick ice, drift, carbon: poor fits
    fit[bad] = g.uniform(7.0, 16.0, bad.sum())
    df = pd.DataFrame(dict(ctf_fit_a=fit, defocus_a=g.uniform(6000, 32000, n),
                           astigmatism_a=np.abs(g.normal(0, 450, n))))
    i = g.choice(n, 10, replace=False)
    df.loc[i[:5], "defocus_a"] = g.uniform(41000, 49000, 5)          # far from focus
    df.loc[i[5:], "defocus_a"] = g.uniform(1800, 2900, 5)            # close to focus
    df.loc[g.choice(n, 12, replace=False), "astigmatism_a"] = g.uniform(2100, 4000, 12)
    lim = cu.limits(cu.CurateSettings(), df)
    keep, _ = cu.judge(df, lim)
    why = np.asarray(cu.flagged(df, lim))
    fig, axes = new(2.9, ncols=3, gridspec_kw=dict(wspace=0.32))
    spec = [("ctf_fit_a", "CTF fit resolution (Å)", np.linspace(2.5, 16.5, 29)),
            ("defocus_a", "defocus (µm)", np.linspace(0, 50000, 26)),
            ("astigmatism_a", "astigmatism (Å)", np.linspace(0, 4000, 21))]
    for ax, (col, lab, bins) in zip(axes, spec):
        v = df[col].to_numpy()
        fl = np.array([col in str(w) for w in why]) & keep
        groups = [v[keep & ~fl], v[fl], v[~keep]]
        for grp, colr, lb in zip(groups, (T.series[0], T.series[3], T.series[1]), ("kept", "flagged, kept", "left out")):
            ax.hist(grp, bins, histtype="step", color=colr, lw=1.6, label=lb)
        lo, hi = lim.get(col, (None, None))
        flo, fhi = cu.flag_limits(lim).get(col, (None, None))
        for x, ls in ((lo, "--"), (hi, "--"), (flo, ":"), (fhi, ":")):
            if x:
                ax.axvline(x, color=T.ink2, lw=1.0, ls=ls)
        ax.set_xlabel(lab)
        ax.set_yscale("log")
        ax.set_ylim(0.7, 300)
        plotstyle.grid_y(ax)
        if col == "defocus_a":
            ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000], ["0", "1", "2", "3", "4", "5"])
    axes[0].set_ylabel("micrographs")
    common.legend(axes[2], loc="upper right", fontsize=8)
    axes[0].set_title("Limit 10 Å, flag 8 Å", loc="left", fontsize=9.5)
    axes[1].set_title("Limit 4 µm, flag 0.3 µm", loc="left", fontsize=9.5)
    axes[2].set_title("Flag 2,000 Å, no limit", loc="left", fontsize=9.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.17)
    save(fig, path)


# ----------------------------------------------------------------------------------------------------- denoise
@figure("denoise-example", pages=("denoise",), ext="png")
@plotstyle.themed
def denoise_example(path):
    """The simulated micrograph of the pick figures at 3 Å per pixel: as it is, Gaussian low-passed, its own Wiener
    estimate (celeris.denoise.wiener_filter) and the shipped general network's output (celeris.denoise.apply_net)."""
    from celeris import denoise as dn
    img, _, _ = pick_micrograph()
    x, a = dn.fourier_bin(img, 2.0, dn.DEFAULT_APIX_2D)
    xn, _ = dn.normalise_full(x)
    net, _ = dn.load_network(dn.GENERAL_FILE, "cpu")
    out = dn.apply_net(net, xn, "cpu", noise=0.5).numpy()
    wien = dn.wiener_filter(xn, noise=0.5).numpy()
    n = xn.shape[0]
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij")) / a
    lp = np.fft.irfft2(np.fft.rfft2(xn.numpy()) * np.exp(-np.log(2) * (f * 20.0) ** 2), s=(n, n))
    m = int(1024 / a)                                                  # a 1,024 Å square
    lim = m * a
    fig, axes = new(2.05, ncols=4, gridspec_kw=dict(wspace=0.04))
    for ax, im, t in zip(axes, (xn.numpy(), lp, wien, out),
                         ("As recorded", "Gaussian low-pass, 20 Å", "Its own Wiener estimate", "General network")):
        c = im[:m, :m]
        ax.imshow(plotstyle.norm_img(c, 0.5, 99.5), cmap=plotstyle.GRAY, extent=[0, lim, lim, 0], interpolation="none")
        plotstyle.image_axes(ax)
        ax.set_title(t, loc="left", fontsize=8.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02)
    save(fig, path)
