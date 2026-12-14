# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Wiki figures of the 2D, 3D, refinement and FSC pages: projection, likelihood, fsc,
masks-sharpening, localreg, class2d, classaverages, initialmodel, refine3d, reconstruct, localrefine, ctfrefine, polish,
sharpen, densitymodify, maskcreate, mapscore, sieve, rebalanceviews, particlecurve, attributegains, subtract,
subparticles, volumetools, projections.

The FSC figures simulate two half maps of a public model (common.model_map: bovine pancreatic trypsin inhibitor from
tests/data) with independent noise whose signal-to-noise ratio falls with frequency, and measure them with the
program's own functions (celeris.abinitio.fsc_maps, corrected_masked_fsc, celeris.maputil.resolution_from_fsc)."""
from __future__ import annotations

import functools

import numpy as np
import torch

import common
from common import figure, new, save
from celeris import plotstyle
from celeris.plotstyle import T

BOX, APIX = 64, 1.0                  # a 64 Å box at 1 Å per voxel
B_SIGNAL = 60.0                      # Å^2: the fall-off of the signal a reconstruction holds (an image B-factor)
TARGET_A = 3.5                       # white noise set so that the half-map FSC crosses 0.143 near here


def fsc(a, b) -> np.ndarray:
    from celeris.abinitio import fsc_maps
    return fsc_maps(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)).numpy()


@functools.lru_cache(maxsize=4)
def halves(shared: float = 0.0, seed: int = 11):
    """(truth, half 1, half 2): the model map with a B-factor fall-off (the signal) plus white noise in each half, its
    power set so that the half-map SNR is 1/6 (FSC 0.143) near TARGET_A; `shared` of that noise power is the same in
    both halves (halves that were not refined apart), the rest independent."""
    truth = common.model_map(BOX, APIX, b_factor=20.0)
    s = np.arange(BOX // 2 + 2) / (BOX * APIX)
    truth = common.filter_shells(truth, np.exp(-B_SIGNAL * s ** 2 / 4))
    p = common.shell_power(truth)
    i = int(round(BOX * APIX / TARGET_A))
    noise_p = np.full(len(s), 6.0 * p[i - 1:i + 2].mean())
    g = common.rng(seed)
    common_n = common.shell_noise(BOX, noise_p * shared, g)
    h = [truth + common_n + common.shell_noise(BOX, noise_p * (1 - shared), g) for _ in range(2)]
    return truth, h[0], h[1]


def shell_s(n: int) -> np.ndarray:
    return np.arange(n) / (BOX * APIX)


def fsc_axes(ax, s_max=0.5):
    marks = [r for r in (20, 10, 6, 5, 4, 3, 2.5, 2) if 1 / r <= s_max + 1e-9]
    ax.set_xticks([1 / r for r in marks], [f"{r:g}" for r in marks])
    ax.set_xlim(0, s_max)
    ax.set_ylim(-0.1, 1.03)
    ax.set_xlabel("resolution (Å)")
    ax.set_ylabel("Fourier shell correlation")
    for y in (0.143, 0.5):
        ax.axhline(y, color=T.ink3, lw=0.8, ls=":")
        ax.text(s_max * 0.995, y + 0.015, f"{y:g}", ha="right", va="bottom", fontsize=8, color=T.ink3)
    ax.axhline(0, color=T.axis, lw=0.8)


def slice_img(ax, vol, title, lim=None):
    """A central slab (7 Å thick) of a map, summed along z."""
    im = vol[BOX // 2 - 3:BOX // 2 + 4].sum(0)
    lim = lim or np.percentile(np.abs(im), 99.5)
    ax.imshow(im, cmap=plotstyle.GRAY, vmin=-0.35 * lim, vmax=lim, interpolation="none")
    plotstyle.image_axes(ax)
    ax.set_title(title, loc="center", fontsize=9)
    return lim


def implied_fsc(c: np.ndarray) -> np.ndarray:
    """The half-map FSC F a map-vs-truth correlation C corresponds to: C = sqrt(2F / (1 + F)), so F = C^2 / (2 - C^2)."""
    c2 = np.clip(c, 0, 1) ** 2
    return c2 / (2 - c2)


@figure("fsc-halfmaps", pages=("fsc",))
@plotstyle.themed
def fsc_halfmaps(path):
    """Two half maps of a phantom, their FSC with the 0.143 / 0.5 crossings, and the check against the truth."""
    from celeris.maputil import fsc_crossing, resolution_from_fsc
    truth, h1, h2 = halves()
    f = fsc(h1, h2)
    c_true = fsc(0.5 * (h1 + h2), truth)
    s = shell_s(len(f))
    fig = plotstyle.plt.figure(figsize=(7.2, 3.7))
    gs = fig.add_gridspec(3, 2, width_ratios=(0.9, 3.0), left=0.02, right=0.98, top=0.92, bottom=0.13, wspace=0.12,
                          hspace=0.3)
    lim = slice_img(fig.add_subplot(gs[0, 0]), truth, "model (truth)")
    slice_img(fig.add_subplot(gs[1, 0]), h1, "half map 1", lim * 1.4)
    slice_img(fig.add_subplot(gs[2, 0]), h2, "half map 2", lim * 1.4)
    ax = fig.add_subplot(gs[:, 1])
    fsc_axes(ax)
    ax.plot(s, f, color=T.series[0], lw=1.8, label="FSC of the two half maps")
    ax.plot(s, np.sqrt(np.clip(2 * f / (1 + f), 0, 1)), color=T.series[1], lw=1.3, ls="--",
            label=r"predicted $C_{ref}=\sqrt{2F/(1+F)}$")
    ax.plot(s, c_true, color=T.series[2], lw=1.3, label="measured: average of the halves vs truth")
    d143, d05 = resolution_from_fsc(f, BOX * APIX, 0.143), resolution_from_fsc(f, BOX * APIX, 0.5)
    i143 = BOX * APIX / fsc_crossing(f, 0.143)
    ax.axvline(1 / i143, color=T.ink3, lw=0.8)
    ax.annotate(f"FSC = 0.143 at {i143:.2f} Å\n(shell rule: {d143:.2f} Å)", xy=(1 / i143, 0.143),
                xytext=(1 / i143 + 0.03, 0.33), fontsize=8.5, color=T.ink2,
                arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
    i05 = BOX * APIX / fsc_crossing(f, 0.5)
    ax.annotate(f"FSC = 0.5 at {i05:.2f} Å\n(shell rule: {d05:.2f} Å)", xy=(1 / i05, 0.5), xytext=(1 / i05 - 0.17, 0.1),
                fontsize=8.5,
                color=T.ink2, arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
    common.legend(ax, loc="upper right", fontsize=8)
    save(fig, path)


@figure("fsc-gold-standard", pages=("fsc",))
@plotstyle.themed
def fsc_gold_standard(path):
    """Independent halves against halves that share part of their noise: what the FSC claims and what the map holds."""
    from celeris.maputil import fsc_crossing
    fig, ax = new(3.9)
    fsc_axes(ax)

    def where(f):
        x = fsc_crossing(f)
        return "never below 0.143" if x >= len(f) - 1 else f"0.143 at {BOX * APIX / x:.1f} Å"
    for shared, col, name in ((0.0, T.series[0], "independent halves"), (0.4, T.series[1], "40 % shared noise")):
        truth, h1, h2 = halves(shared)
        f = fsc(h1, h2)
        imp = implied_fsc(fsc(0.5 * (h1 + h2), truth))
        s = shell_s(len(f))
        ax.plot(s, f, color=col, lw=1.8, label=f"{name}: FSC of the halves ({where(f)})")
        ax.plot(s, imp, color=col, lw=1.2, ls="--", label=f"{name}: what the map holds ({where(imp)})")
    common.legend(ax, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=8, ncol=1)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.74, bottom=0.13)
    save(fig, path)


def tight_mask(truth: np.ndarray, level: float = 0.18, edge_px: float = 2.0) -> np.ndarray:
    """A deliberately tight mask: the model map low-passed to 6 Å, thresholded at `level` of its maximum, with an
    raised-cosine edge edge_px voxels wide outside it (from a distance transform: 1 inside, 0.5 at edge_px / 2)."""
    from scipy import ndimage
    s = common.shells3(BOX) / (BOX * APIX)
    lp = np.fft.irfftn(np.fft.rfftn(truth) * np.exp(-(s * 6.0) ** 2 * 2), s=truth.shape)
    inside = lp > level * lp.max()
    d = ndimage.distance_transform_edt(~inside)
    if edge_px <= 0:
        return inside.astype(float)
    return np.where(d < edge_px, 0.5 * (1 + np.cos(np.pi * np.minimum(d / edge_px, 1.0))), 0.0)


@figure("fsc-mask-correction", pages=("fsc",))
@plotstyle.themed
def fsc_mask_correction(path):
    """corrected_masked_fsc on the phantom's half maps in a tight mask: unmasked, masked, randomised, corrected."""
    from celeris.abinitio import corrected_masked_fsc
    truth, h1, h2 = halves()
    m = tight_mask(truth)
    t = [torch.as_tensor(x, dtype=torch.float32) for x in (h1, h2, m)]
    f, f_m, f_r, f_un, k_r = corrected_masked_fsc(*t, parts=True)
    f, f_m, f_r, f_un = (np.asarray(x) for x in (f, f_m, f_r, f_un))
    s = shell_s(len(f))
    fig = plotstyle.plt.figure(figsize=(7.2, 3.3))
    a_im = fig.add_axes([0.01, 0.14, 0.26, 0.72])
    ax = fig.add_axes([0.37, 0.15, 0.61, 0.64])
    lim = slice_img(a_im, h1, "half map 1 and the mask")
    a_im.contour(m[BOX // 2], levels=[0.5], colors=[T.series[1]], linewidths=1.0)
    fsc_axes(ax)
    ax.plot(s, f_un, color=T.series[2], lw=1.3, label="unmasked")
    ax.plot(s, f_m, color=T.series[1], lw=1.3, label="masked (tight mask)")
    ax.plot(s[k_r:], f_r[k_r:], color=T.ink3, lw=1.1, ls="--", label="masked, phases randomised past $k_r$")
    ax.plot(s, f, color=T.series[0], lw=1.9, label="corrected")
    ax.axvline(s[k_r], color=T.ink3, lw=0.8)
    ax.text(s[k_r] - 0.006, 0.3, f"$k_r$ = {BOX * APIX / k_r:.1f} Å:\nthe unmasked FSC\nfalls below 0.8", fontsize=8,
            color=T.ink2, va="center", ha="right")
    common.legend(ax, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, fontsize=8)
    save(fig, path)


# ------------------------------------------------------------------------------------------------ projection
def _real_projection(vol: np.ndarray, A: np.ndarray) -> np.ndarray:
    """The projection p(x, y) = sum_z V(A^T (x, y, z)) by trilinear interpolation in real space (rows y, columns x):
    the definition of [[projection]], computed without Fourier transforms."""
    from scipy import ndimage
    b = vol.shape[0]
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    m = A.T @ np.stack([x, y, z]).reshape(3, -1)
    v = ndimage.map_coordinates(vol, [m[2] + b // 2, m[1] + b // 2, m[0] + b // 2], order=1)
    return v.reshape(b, b, b).sum(0)


@figure("projection-slice", pages=("projection",))
@plotstyle.themed
def projection_slice(path):
    """The central slice theorem checked on a map: a projection computed in real space against the inverse transform
    of the central slice that Volume.project reads from the map's 3D transform."""
    from celeris import abinitio as ab
    vol = common.model_map(BOX, APIX, b_factor=20.0)
    A = ab.euler_to_matrix(torch.tensor([40.0]), torch.tensor([70.0]), torch.tensor([0.0]))
    proj = _real_projection(vol, A[0].numpy().astype(float))
    V = ab.Volume(BOX, torch.device("cpu"), pad=2, grid_correct=True)
    V.set_real(torch.as_tensor(vol, dtype=torch.float32))
    P = V.project(A)[0]                                                     # rfft2 of the image, norm "forward"
    img = torch.fft.irfft2(P, s=(BOX, BOX), norm="forward").numpy()       # the particle at pixel BOX / 2
    r = float(np.corrcoef(img.ravel(), proj.ravel())[0, 1])

    def amp(im):
        a = np.abs(np.fft.fftshift(np.fft.fft2(im)))
        return np.log10(a / a.max() + 1e-4)
    fig, axs = new(2.3, ncols=4, gridspec_kw=dict(wspace=0.22))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.79, bottom=0.03)
    panels = ((proj, "projection: the map\nsummed along the beam", False),
              (amp(proj), "2D transform of the\nprojection (log amplitude)", True),
              (amp(img), "central slice of the\n3D transform", True),
              (img, "slice transformed back\n" + f"(correlation {r:.4f})", False))
    for ax, (im, title, spec) in zip(axs, panels):
        if spec:
            ax.imshow(im, cmap=T.density, vmin=-3.2, vmax=0, interpolation="none")
        else:
            lim = np.percentile(im, 99.7)
            ax.imshow(im, cmap=plotstyle.GRAY, vmin=0, vmax=lim, interpolation="none")
        plotstyle.image_axes(ax)
        ax.set_title(title, loc="center", fontsize=8.5)
    for i in (0, 2):
        axs[i].annotate("", xy=(1.2, 0.5), xytext=(1.02, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color=T.ink2, lw=1.0))
    axs[1].text(1.11, 0.5, "=", transform=axs[1].transAxes, ha="center", va="center", fontsize=14, color=T.ink2)
    save(fig, path)


# ------------------------------------------------------------------------------------- maximum likelihood 2D
@functools.lru_cache(maxsize=1)
def _ml2d(n: int = 1000, snr: float = 0.01, n_angles: int = 72, iters: int = 12, seed: int = 5):
    """A toy of maximum-likelihood 2D alignment: n noisy copies of one projection at random in-plane angles, and EM
    over the angle alone (no shifts, no CTF, white noise of known variance) from the unaligned average of a few
    images. Returns (truth, images, angles, averages per iteration, angle grid, final reference, sigma^2)."""
    from scipy import ndimage
    from celeris import abinitio as ab
    g = common.rng(seed)
    vol = common.model_map(BOX, APIX, b_factor=60.0)
    A = ab.euler_to_matrix(torch.tensor([20.0]), torch.tensor([80.0]), torch.tensor([0.0]))[0].numpy().astype(float)
    truth = _real_projection(vol, A)
    c = np.arange(BOX) - BOX // 2
    circ = (np.hypot(*np.meshgrid(c, c)) < 0.42 * BOX).astype(float)
    truth = (truth - truth[circ > 0].mean()) * circ
    truth /= truth[circ > 0].std()
    sig2 = 1.0 / snr                                          # pixel noise variance: signal variance 1 in the circle
    psi_true = g.uniform(0, 360, n)

    def rot(im, a):
        return ndimage.rotate(im, a, reshape=False, order=1)
    X = np.stack([rot(truth, a) + g.normal(0, np.sqrt(sig2), truth.shape) for a in psi_true]) * circ
    grid = np.arange(n_angles) * 360.0 / n_angles
    ref = X[g.choice(n, 12, replace=False)].mean(0)
    avgs = [ref]
    for _ in range(iters):
        R = np.stack([rot(ref, a) * circ for a in grid]).reshape(n_angles, -1)          # R_psi A
        ll = (2 * X.reshape(n, -1) @ R.T - (R ** 2).sum(1)[None]) / (2 * sig2)          # (2 CC - d) / (2 sigma^2)
        ll -= ll.max(1, keepdims=True)
        gam = np.exp(ll)
        gam /= gam.sum(1, keepdims=True)
        S = (gam.T @ X.reshape(n, -1)).reshape(n_angles, BOX, BOX)                      # sum_i gamma_i,psi X_i
        ref = sum(rot(S[j], -a) for j, a in enumerate(grid)) / n * circ                  # rotated back, averaged
        avgs.append(ref)
    return truth, X, psi_true, avgs, grid, ref, sig2, circ


@figure("ml2d-posterior", pages=("likelihood", "class2d"), ext="png")
@plotstyle.themed
def ml2d_posterior(path):
    """Noisy images, the EM average over the iterations, and the posterior over the in-plane angle at two noise levels."""
    from scipy import ndimage
    truth, X, psi_true, avgs, grid, ref, sig2, circ = _ml2d()
    g = common.rng(9)

    R = np.stack([ndimage.rotate(ref, a, reshape=False, order=1) * circ for a in grid]).reshape(len(grid), -1)

    def posterior(img, var=sig2):
        ll = (2 * img.reshape(-1) @ R.T - (R ** 2).sum(1)) / (2 * var)
        p = np.exp(ll - ll.max())
        return p / p.sum()
    # the run's frame: EM finds the class up to one overall in-plane turn, read from every image's best angle
    best = np.array([grid[int(np.argmax(posterior(x)))] for x in X])
    off = np.degrees(np.angle(np.exp(1j * np.radians(best - psi_true)).mean()))
    i0 = 0
    clean = ndimage.rotate(truth, psi_true[i0], reshape=False, order=1)
    noisier = (clean + g.normal(0, 2 * np.sqrt(sig2), clean.shape)) * circ        # 4x the noise power
    fig = plotstyle.plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 4, left=0.07, right=0.93, top=0.95, bottom=0.42, wspace=0.08, hspace=0.18)
    lim = np.percentile(np.abs(X[:3]), 99.5)
    for j in range(4):
        ax = fig.add_subplot(gs[0, j])
        if j == 0:
            ax.imshow(truth, cmap=plotstyle.GRAY, vmin=-0.3 * np.abs(truth).max(), vmax=np.abs(truth).max(),
                      interpolation="none")
            ax.set_title("noise-free view", fontsize=8.5)
        else:
            ax.imshow(X[j - 1], cmap=plotstyle.GRAY, vmin=-lim, vmax=lim, interpolation="none")
            ax.set_title(f"image {j} (at {psi_true[j - 1]:.0f}°)", fontsize=8.5)
        plotstyle.image_axes(ax)
    for j, it in enumerate((0, 1, 3, len(avgs) - 1)):
        ax = fig.add_subplot(gs[1, j])
        a = avgs[it]
        ax.imshow(a, cmap=plotstyle.GRAY, vmin=-0.3 * np.abs(a).max(), vmax=np.abs(a).max(), interpolation="none")
        plotstyle.image_axes(ax)
        ax.set_title("start (12 images)" if it == 0 else f"class, iteration {it}", fontsize=8.5)
    ax = fig.add_axes([0.09, 0.1, 0.88, 0.25])
    true_psi = psi_true[i0] % 360
    view = (grid - off) % 360                       # the class's angles in the frame of the noise-free view
    order = np.argsort(view)
    for img, var, col, name in ((X[i0], sig2, T.series[0], f"image 1 (signal-to-noise ratio {1 / sig2:g})"),
                                (noisier, 4 * sig2, T.series[1],
                                 f"the same view with 4x the noise power ({0.25 / sig2:g})")):
        ax.plot(view[order], posterior(img, var)[order], color=col, lw=1.5, drawstyle="steps-mid", label=name)
    ax.axvline(true_psi, color=T.ink3, lw=0.8, ls=":")
    ax.annotate("true angle of image 1", xy=(true_psi, 0.92), xytext=(true_psi - 22, 0.92),
                xycoords=ax.get_xaxis_transform(), textcoords=ax.get_xaxis_transform(), fontsize=8, color=T.ink2,
                va="center", ha="right", arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.set_xlabel("in-plane angle ψ (°), in the frame of the noise-free view")
    ax.set_ylabel("posterior probability")
    ax.set_ylim(0, 0.85)
    common.legend(ax, loc="center left")
    save(fig, path)


# --------------------------------------------------------------------------------------- ab initio and symmetry
def _c4_assembly(b: int = 64, apix: float = 1.5) -> np.ndarray:
    """Four copies of the model map turned by 90° about z (a C4 assembly), the monomer 14 Å off the axis."""
    mono = np.roll(common.model_map(b, apix, b_factor=60.0), int(round(14 / apix)), axis=2)
    return sum(np.rot90(mono, k, axes=(1, 2)) for k in range(4))


def _shell(b: int = 64, apix: float = 1.5, radius_a: float = 24.0, width_a: float = 6.0) -> np.ndarray:
    """A featureless spherical shell: what a C1 search can end in when every particle looks alike."""
    c = (np.arange(b) - b // 2) * apix
    r = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    return np.exp(-((r - radius_a) / width_a) ** 2)


@figure("abinitio-symmetry", pages=("initialmodel",))
@plotstyle.themed
def abinitio_symmetry(path):
    """The random start of the particle route, and the test that decides the symmetry fallback: a C1 map's correlation
    with itself turned about the group's axis, at the n-fold angle and at symalign.CONTROL_FRAC (5/12) of it (the
    control, as sym_frame computes it)."""
    from celeris import sgd3d, symalign
    b, apix = 64, 1.5
    start = sgd3d.random_blobs(b, 0.42 * b, seed=0, dev=torch.device("cpu")).numpy()
    g = common.rng(3)
    maps = {"C1 map that shows C4": _c4_assembly(b, apix), "C1 map without the group": _shell(b, apix)}
    maps = {k: v / v.std() + 0.05 * g.standard_normal((b, b, b)) for k, v in maps.items()}
    ang = np.arange(0, 181, 1.5)
    ctrl = symalign.CONTROL_FRAC * 90.0                    # the control of a 4-fold: 37.5 deg (sym_frame's)
    curves, marks = {}, {}
    z = torch.tensor([[0.0, 0.0, 1.0]])
    for name, v in maps.items():
        vt, mask = symalign._prep(torch.as_tensor(v, dtype=torch.float32), apix, 12.0, b)
        R = torch.cat([symalign._rotmat(z, float(np.radians(a))) for a in ang])
        curves[name] = symalign._scores(vt, mask, R).numpy()
        marks[name] = (float(symalign._scores(vt, mask, symalign._rotmat(z, np.pi / 2))[0]),
                       float(symalign._scores(vt, mask, symalign._rotmat(z, ctrl * np.pi / 180))[0]))
    fig = plotstyle.plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 5, width_ratios=(1, 1, 1, 0.22, 2.1), left=0.01, right=0.98, top=0.70, bottom=0.16,
                          wspace=0.12)
    titles = ("random start:\n40 blobs", "C1 map showing\nC4: an assembly", "C1 map without\nthe group: a shell")
    for j, (v, t) in enumerate(zip([start] + list(maps.values()), titles)):
        ax = fig.add_subplot(gs[0, j])
        im = v[b // 2 - 4:b // 2 + 5].sum(0)
        ax.imshow(im, cmap=plotstyle.GRAY, vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.8),
                  interpolation="none")
        plotstyle.image_axes(ax)
        ax.set_title(t, fontsize=8.5)
    ax = fig.add_subplot(gs[0, 4])
    short = {"C1 map that shows C4": "the C4 assembly", "C1 map without the group": "the shell"}
    for (name, c), col in zip(curves.items(), (T.series[0], T.series[1])):
        n_fold, c_val = marks[name]
        ax.plot(ang, c, color=col, lw=1.5, label=f"{short[name]}: {n_fold:.2f} at 90°, {c_val:.2f} at {ctrl:g}°")
        ax.plot([ctrl, 90], [c_val, n_fold], "o", color=col, ms=4)
    for a, t in ((ctrl, "control"), (90, "4-fold")):
        ax.axvline(a, color=T.ink3, lw=0.8, ls=":")
        ax.text(a + 2, 0.03, t, fontsize=8, color=T.ink2, va="bottom")
    ax.set_xlim(0, 180)
    ax.set_xticks(np.arange(0, 181, 45))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("turn about the axis (°)")
    ax.set_ylabel("correlation with itself")
    common.legend(ax, loc="lower left", bbox_to_anchor=(-0.05, 1.02), fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------------------------------- angular sampling
@figure("angular-sampling", pages=("refine3d",))
@plotstyle.themed
def angular_sampling(path):
    """The global grid of viewing directions (abinitio.sphere_directions) at two steps, and the local grid of
    out-of-plane tilts about one pose (abinitio.local_rotations) as the step halves."""
    from celeris import abinitio as ab
    fig, (a1, a2) = new(3.7, ncols=2, gridspec_kw=dict(width_ratios=(1.0, 1.0), wspace=0.3))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.2)
    th = np.linspace(0, 2 * np.pi, 200)
    a1.plot(np.cos(th), np.sin(th), color=T.axis, lw=0.8)
    for step, col, ms in ((15.0, T.series[0], 5.5), (7.5, T.series[1], 2.2)):
        rot, tilt = (x.double().numpy() for x in ab.sphere_directions(step))
        r_, t_ = np.radians(rot), np.radians(tilt)
        up = t_ <= np.pi / 2
        x, y = np.sin(t_) * np.cos(r_), np.sin(t_) * np.sin(r_)
        a1.plot(x[up], y[up], "o", color=col, ms=ms, mew=0,
                label=f"step {step:g}°: {len(rot):,} directions on the sphere")
    a1.set_aspect("equal")
    a1.set_xlim(-1.05, 1.05)
    a1.set_ylim(-1.05, 1.05)
    plotstyle.image_axes(a1)
    a1.set_title("global search: viewing directions\n(upper half of the sphere, seen from above)", fontsize=8.5)
    common.legend(a1, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8)
    for step, col, ms in ((4.0, T.series[0], 7), (2.0, T.series[1], 5), (1.0, T.series[2], 3.5)):
        Rl = ab.local_rotations(step, 1).double()             # Rx(a) Ry(b): read the two angles back
        ax_ = np.degrees(np.arctan2(Rl[:, 2, 1], Rl[:, 2, 2]).numpy())
        ay_ = np.degrees(np.arcsin(Rl[:, 0, 2].clamp(-1, 1)).numpy())
        a2.plot(ay_, ax_, "o", color=col, ms=ms, mew=0, label=f"step {step:g}°")
    a2.plot([0], [0], "+", color=T.ink, ms=10, mew=1.2)
    a2.set_aspect("equal")
    lim = 6.5
    a2.set_xlim(-lim, lim)
    a2.set_ylim(-lim, lim)
    a2.set_xlabel("tilt about the image's y axis (°)")
    a2.set_ylabel("tilt about the image's x axis (°)")
    a2.set_title("local search about the pose (+):\nthe step halves on convergence",
                 fontsize=8.5)
    common.legend(a2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8)
    save(fig, path)


# --------------------------------------------------------------------------------- B-factor and sharpening
def _soft_mask(truth: np.ndarray, edge_px: float = 6.0) -> np.ndarray:
    """A solvent mask of suitable softness for the simulated half maps: the model low-passed to 6 Å, thresholded at
    4 % of its peak, with a raised-cosine edge edge_px voxels wide."""
    return tight_mask(truth, level=0.04, edge_px=edge_px)


@figure("sharpen-guinier", pages=("masks-sharpening", "sharpen"))
@plotstyle.themed
def sharpen_guinier(path):
    """Sharpen's own postprocess on the simulated half maps: the Guinier plot with its fit, and the map unsharpened,
    at the fitted B and at twice it."""
    import dataclasses
    from celeris.sharpen import SharpenSettings, postprocess
    truth, h1, h2 = halves()
    m = _soft_mask(truth)
    s = SharpenSettings()
    cpu = torch.device("cpu")
    out = postprocess(h1, h2, m, APIX, s, dev=cpu)
    b = out["b_factor"]
    flat = postprocess(h1, h2, m, APIX, dataclasses.replace(s, auto_b=False, b_factor=0.0), dev=cpu)
    over = postprocess(h1, h2, m, APIX, dataclasses.replace(s, auto_b=False, b_factor=2 * b), dev=cpu)
    s2 = out["s2"]
    fit = out["fit"]
    fig = plotstyle.plt.figure(figsize=(7.2, 3.4))
    ax = fig.add_axes([0.085, 0.15, 0.47, 0.78])
    ok = s2 > 0
    ax.plot(s2[ok], np.log(out["amp"][ok]), color=T.series[0], lw=1.5, label="average of the halves, masked")
    ax.plot(s2[ok], np.log(out["amp_sharp"][ok]), color=T.series[1], lw=1.5, label=f"sharpened at B = {b:.0f} Å²")
    xs = np.array([1 / fit["from_a"] ** 2, 1 / fit["to_a"] ** 2])
    ax.plot(xs, fit["slope"] * xs + fit["intercept"], color=T.ink, lw=1.0, ls="--",
            label=f"fit, {fit['from_a']:g} to {fit['to_a']:.1f} Å: slope {fit['slope']:.1f} Å²")
    marks = [10, 6, 5, 4, 3.5, 3]
    ax.set_xticks([1 / r ** 2 for r in marks], [f"{r:g}" for r in marks])
    ax.set_xlim(0, 1 / 2.9 ** 2)
    ax.set_xlabel("resolution (Å), on a scale of $s^2$")
    ax.set_ylabel("ln amplitude")
    common.legend(ax, loc="lower left", fontsize=8)
    for j, (r, t) in enumerate(((flat, "B = 0"), (out, f"B = {b:.0f} Å² (fitted)"),
                                (over, f"B = {2 * b:.0f} Å² (too much)"))):
        a = fig.add_axes([0.62 + (j % 2) * 0.19, 0.53 - (j // 2) * 0.47, 0.17, 0.37])
        im = r["sharp"][BOX // 2 - 3:BOX // 2 + 4].sum(0)
        lim = np.percentile(np.abs(im), 99.7)
        a.imshow(im, cmap=plotstyle.GRAY, vmin=-0.35 * lim, vmax=lim, interpolation="none")
        plotstyle.image_axes(a)
        a.set_title(t, fontsize=8.5)
    save(fig, path)


@figure("mask-softness-fsc", pages=("masks-sharpening",))
@plotstyle.themed
def mask_softness_fsc(path):
    """One tight mask core with a sharp and with a soft edge: the masked FSC, the FSC the mask makes by itself from
    halves whose phases were randomised, and the corrected FSC (abinitio.corrected_masked_fsc)."""
    from celeris.abinitio import corrected_masked_fsc
    from celeris.maputil import fsc_crossing
    truth, h1, h2 = halves()
    fig = plotstyle.plt.figure(figsize=(7.2, 3.9))
    a_im = fig.add_axes([0.03, 0.12, 0.24, 0.55])
    ax = fig.add_axes([0.35, 0.12, 0.63, 0.58])
    fsc_axes(ax)
    slice_img(a_im, h1, "half map 1 and the masks")

    def at(f):
        x = fsc_crossing(f, 0.143)
        return "never below 0.143" if x >= len(f) - 1 else f"{BOX * APIX / x:.2f} Å"
    f_un = None
    for edge, col, name in ((0.0, T.series[1], "sharp edge"), (6.0, T.series[0], "6 Å cosine edge")):
        m = tight_mask(truth, level=0.18, edge_px=edge)
        t = [torch.as_tensor(x, dtype=torch.float32) for x in (h1, h2, m)]
        f, f_m, f_r, f_un, k_r = corrected_masked_fsc(*t, parts=True)
        f, f_m, f_r, f_un = (np.asarray(x) for x in (f, f_m, f_r, f_un))
        s_ = shell_s(len(f))
        ax.plot(s_, f_m, color=col, lw=1.1, ls="--", label=f"{name}: masked, {at(f_m)}")
        ax.plot(s_[k_r:], f_r[k_r:], color=col, lw=1.1, ls=":", label=f"{name}: the mask alone")
        ax.plot(s_, f, color=col, lw=1.8, label=f"{name}: corrected, {at(f)}")
        a_im.contour(m[BOX // 2], levels=[0.5], colors=[col], linewidths=1.0)
    ax.plot(shell_s(len(f_un)), f_un, color=T.ink3, lw=1.1, label=f"unmasked, {at(f_un)}")
    common.legend(ax, loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, fontsize=8)
    save(fig, path)


# ------------------------------------------------------------------------------------- local regularisation
@functools.lru_cache(maxsize=1)
def _core_and_belt():
    """A phantom of an ordered core in a disordered belt: the model map with the signal fall-off of halves(), and a
    ring of density around it (radius 22 Å, 10 Å thick) that holds only low-resolution signal (low-passed to 15 Å),
    like a detergent micelle. Two half maps with white noise as in halves(); returns (core, belt, h1, h2, mask)."""
    s = np.arange(BOX // 2 + 2) / (BOX * APIX)
    core = common.filter_shells(common.model_map(BOX, APIX, b_factor=20.0), np.exp(-B_SIGNAL * s ** 2 / 4))
    c = (np.arange(BOX) - BOX // 2) * APIX
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    belt = np.exp(-((np.hypot(x, y) - 22) / 5.0) ** 2) * np.exp(-(z / 9.0) ** 2)
    belt = common.filter_shells(belt, np.exp(-(s * 15.0) ** 2 * 2))
    belt *= 0.35 * core.max() / belt.max()
    p = common.shell_power(core)
    i = int(round(BOX * APIX / TARGET_A))
    noise_p = np.full(len(s), 6.0 * p[i - 1:i + 2].mean())
    g = common.rng(11)
    h1, h2 = (core + belt + common.shell_noise(BOX, noise_p, g) for _ in range(2))
    return core, belt, h1, h2, tight_mask(core + belt, level=0.03, edge_px=6.0)


@figure("localreg-micelle", pages=("localreg",))
@plotstyle.themed
def localreg_micelle(path):
    """The uniform reference (one FSC weight per shell) against the locally regularised one
    (localreg.local_regularise) on a core-and-belt phantom, with the local resolution map."""
    from celeris import localreg
    core, belt, h1, h2, m = _core_and_belt()
    t = functools.partial(torch.as_tensor, dtype=torch.float32)
    f = fsc(h1 * m, h2 * m)
    uni = common.filter_shells(h1, np.sqrt(np.clip(2 * f / (1 + f), 0, 1)))
    info = {}
    loc = localreg.local_regularise(t(h1), APIX, TARGET_A, mask=t(m), fsc=t(f), info=info).numpy()
    res = info["res_map_a"].numpy()
    fig = plotstyle.plt.figure(figsize=(7.2, 1.95))
    gs = fig.add_gridspec(1, 6, width_ratios=(1, 1, 1, 1, 1, 0.07), left=0.005, right=0.95, top=0.86, bottom=0.04,
                          wspace=0.06)
    lim = None
    titles = ("truth", "half map 1", "uniform reference", "local reference")
    for j, (v, ttl) in enumerate(zip((core + belt, h1, uni, loc), titles)):
        ax = fig.add_subplot(gs[0, j])
        lim = slice_img(ax, v * (m if j else 1), ttl, lim if j > 1 else None)
        ax.title.set_fontsize(8.5)
    ax = fig.add_subplot(gs[0, 4])
    sl = res[BOX // 2 - 3:BOX // 2 + 4].mean(0)
    im = ax.imshow(np.where(m[BOX // 2] > 0.5, sl, np.nan), cmap=T.density.reversed(), vmin=3.5, vmax=12,
                   interpolation="none")
    ax.set_facecolor(T.surface)
    plotstyle.image_axes(ax)
    ax.set_title("local resolution (Å)", fontsize=8.5)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 5]))
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save(fig, path)


# ------------------------------------------------------------------------------------------ CTF refinement
@figure("ctfrefine-defocus-error", pages=("ctfrefine",))
@plotstyle.themed
def ctfrefine_defocus_error(path):
    """The CTF at 1.00 µm and at 1.01 µm (a 100 Å defocus error), from engine.ctf_2d, and their phase difference."""
    from celeris.engine import Optics, ctf_2d
    s = np.linspace(1 / 10, 1 / 2.8, 1500)

    def ctf(df):
        p = torch.tensor([[df, df, 0.0, 0.0, 0.0, 1.0]])
        return ctf_2d(p, Optics(300.0, 2.7, 0.1), torch.zeros(1), torch.as_tensor(s, dtype=torch.float32),
                      1.0)[0, 0].numpy()
    lam = 12.2639 / np.sqrt(300e3 * (1 + 0.978466e-6 * 300e3))          # Å, relativistic, at 300 kV
    fig, (a1, a2) = new(4.0, nrows=2, sharex=True, gridspec_kw=dict(height_ratios=(1.3, 1), hspace=0.12))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.13)
    a1.plot(s, ctf(10000.0), color=T.series[0], lw=1.2, label="defocus 1.00 µm")
    a1.plot(s, ctf(10100.0), color=T.series[1], lw=1.2, ls="--", label="defocus 1.01 µm (100 Å error)")
    a1.axhline(0, color=T.axis, lw=0.8)
    a1.set_ylabel("CTF")
    a1.set_ylim(-1.1, 1.1)
    common.legend(a1, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    dphi = np.pi * lam * 100.0 * s ** 2
    a2.plot(s, dphi, color=T.ink, lw=1.4)
    for d in (6.0, 3.0):
        v = np.pi * lam * 100.0 / d ** 2
        a2.plot([1 / d], [v], "o", color=T.series[1], ms=4)
        a2.annotate(f"{v:.2f} rad at {d:g} Å", xy=(1 / d, v), xytext=(1 / d - 0.06, v + 0.12), fontsize=8.5,
                    color=T.ink2, arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
    a2.set_ylabel("phase error (rad)")
    a2.set_ylim(0, 0.95)
    marks = [10, 6, 5, 4, 3.5, 3]
    a2.set_xticks([1 / r for r in marks], [f"{r:g}" for r in marks])
    a2.set_xlim(s[0], s[-1])
    a2.set_xlabel("resolution (Å)")
    save(fig, path)
