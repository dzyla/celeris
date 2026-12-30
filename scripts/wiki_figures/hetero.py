# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Wiki figures of the heterogeneity, helical and symmetry pages: symmetry, symexpand, class3d,
multibody, modes3d, modelmorph, statepathway, helicalsearch, helicalindex, helicalscan,
amyloidinitialmodel, filaments, and the particle-subset pages subtract, subparticles, sieve, rebalanceviews,
particlecurve, attributegains.

Every figure is drawn from synthetic data at a fixed seed, or from a public model in tests/data, with the program's
own functions where the figure shows what the code computes. See common.py for the rules."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

import common
from common import figure, new, rng, save
from celeris import plotstyle
from celeris.plotstyle import T


# ================================================================================ symmetry, expansion, heterogeneity
def _soft_step(x, edge0, edge1):
    """1 below edge0, 0 above edge1, a raised-cosine edge between (edge1 < edge0 flips it)."""
    u = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return 0.5 + 0.5 * np.cos(np.pi * u)


def _rot_axes(ops: np.ndarray):
    """(unit axis, order) of every non-identity rotation of a group, one entry per axis line (largest order kept)."""
    out = []
    for S in ops:
        ang = math.degrees(math.acos(np.clip((np.trace(S) - 1) / 2, -1, 1)))
        if ang < 1:
            continue
        w, v = np.linalg.eig(S)
        ax = np.real(v[:, np.argmin(np.abs(w - 1))])
        ax /= np.linalg.norm(ax)
        n = int(round(360 / ang))
        for i, (a, m) in enumerate(out):
            if abs(abs(float(a @ ax)) - 1) < 1e-4:
                out[i] = (a, max(m, n))
                break
        else:
            out.append((ax, n))
    return out


@figure("symmetry-groups", pages=("symmetry",))
@plotstyle.themed
def symmetry_groups(path):
    """Three point groups from celeris.abinitio.symmetry_ops on the sphere of view directions: their rotation axes and
    the |G| copies of one view region (one asymmetric unit of view directions shaded)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import RegularPolygon, Ellipse
    from celeris.abinitio import symmetry_ops
    n = 300
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, -u)
    inside = X ** 2 + Y ** 2 <= 1
    Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, 1))
    el, az = math.radians(28), math.radians(-35)              # the viewer: 28° above the equator, turned 35°
    c, s_ = math.cos(-el), math.sin(-el)
    Rx = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])          # screen x, up, towards the viewer -> map x, z, -y
    R = Rz @ Rx @ B                                           # screen -> map frame
    P = np.stack([X, Y, Z], -1) @ R.T                         # the visible hemisphere's points in the map frame
    gen = R @ np.array([0.12, 0.05, 1.0])                     # a generic direction near the viewer's
    gen /= np.linalg.norm(gen)
    cmap = ListedColormap([T.well, T.ink3, T.series[0]])
    fig, axs = new(2.9, ncols=3, gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.12)
    for ax, sym, title in zip(axs, ("C4", "D4", "O"), ("C4: 4 copies", "D4: 8 copies", "O: 24 copies")):
        ops = symmetry_ops(sym).numpy().astype(float)
        # the copy of each direction p that lies nearest a generic direction: |G| regions, one per operator
        d = np.einsum("gij,hwj,i->hwg", ops, P, gen)
        k = d.argmax(-1)
        # the regions' borders in grey, the identity's region (one asymmetric unit) in blue
        edge = np.zeros_like(inside)
        dy, dx = k[:-1] != k[1:], k[:, :-1] != k[:, 1:]
        edge[:-1] |= dy
        edge[1:] |= dy
        edge[:, :-1] |= dx
        edge[:, 1:] |= dx
        img = np.where(k == 0, 2, np.where(edge, 1, 0)).astype(float)
        img = np.where(inside, img, np.nan)
        ax.imshow(img, cmap=cmap, vmin=0, vmax=2, extent=(-1, 1, -1, 1), interpolation="nearest")
        ax.add_patch(Ellipse((0, 0), 2, 2, fill=False, color=T.ink3, lw=0.8))
        for a, m in _rot_axes(ops):
            for s_ in (1, -1):
                q = R.T @ (s_ * a)                        # in screen coordinates (x, up, towards the viewer)
                if q[2] < -0.02:                          # behind the sphere
                    continue
                x0, y0 = q[0], q[1]
                if m == 2:
                    ax.add_patch(Ellipse((x0, y0), 0.09, 0.16, angle=math.degrees(math.atan2(y0, x0)),
                                         color=T.ink, lw=0))
                else:
                    ax.add_patch(RegularPolygon((x0, y0), m, radius=0.085, orientation=math.pi / m if m == 4 else 0,
                                                color=T.ink, lw=0))
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal")
        plotstyle.image_axes(ax)
        ax.set_title(title, fontsize=9)
    handles = [Line2D([], [], marker=mk, color=T.ink, ls="", markersize=ms, label=lb)
               for mk, ms, lb in (("o", 5, "2-fold axis"), ("^", 6, "3-fold"), ("s", 6, "4-fold"))]
    handles.append(Line2D([], [], marker="s", color=T.series[0], ls="", markersize=8, label="one asymmetric unit"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, path)


def _blob2d(n, centres, sigma, weights=None):
    """A 2D image (n x n, pixel units, centre n // 2) of Gaussian blobs at centres (x, y)."""
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    out = np.zeros((n, n))
    weights = np.ones(len(centres)) if weights is None else weights
    for (cx, cy), w in zip(centres, weights):
        out += w * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return out


@figure("symexpand-copies", pages=("symexpand",))
@plotstyle.themed
def symexpand_copies(path):
    """One top view of a C4 tetramer whose subunit 3 carries a ligand, and its four expanded poses
    (celeris.symexpand.expand_poses): each pose brings another subunit under the fixed mask on subunit position 1."""
    from scipy import ndimage
    from celeris.abinitio import rotz
    from celeris.symexpand import expand_poses
    n, r0 = 96, 22.0
    ang = np.radians([90, 180, 270, 0])                              # subunits 1..4 counter-clockwise from the top
    cen = [(r0 * math.cos(a), r0 * math.sin(a)) for a in ang]
    lig = [(1.55 * r0 * math.cos(ang[2]), 1.55 * r0 * math.sin(ang[2]))]   # a ligand on subunit 3
    vol2d = _blob2d(n, cen, 7.0) + _blob2d(n, lig, 3.5, [0.8])     # the particle in the map frame (a top view)
    psi = 25.0                                                       # its in-plane angle in the image
    A, copy, _ = expand_poses(rotz(torch.tensor([psi])).float(), "C4")
    mask = _blob2d(n, [cen[0]], 11.0) > 0.5                          # the focus mask on subunit position 1

    def rotate(img, R):
        """img(R^T r): the image of a map turned by R (2D part), sampled on the grid."""
        yy, xx = np.mgrid[0:n, 0:n] - n // 2
        x, y = R[0, 0] * xx + R[1, 0] * yy, R[0, 1] * xx + R[1, 1] * yy
        return ndimage.map_coordinates(img, [y + n // 2, x + n // 2], order=1, mode="constant")

    R0 = A[0].numpy()[:2, :2]
    image = rotate(vol2d, R0)                                        # the particle image at pose A
    fig, axs = new(2.35, ncols=5, gridspec_kw=dict(wspace=0.06))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.03)
    lim = image.max()
    axs[0].imshow(image, cmap=plotstyle.GRAY, vmin=0, vmax=lim, origin="lower")
    axs[0].set_title(f"image, in-plane {psi:.0f}°", fontsize=8.5)
    for k in range(4):
        Rk = A[k].numpy()[:2, :2]
        seen = rotate(image, Rk.T)                                   # the image put back into the map frame at copy k
        ax = axs[k + 1]
        ax.imshow(seen, cmap=plotstyle.GRAY, vmin=0, vmax=lim, origin="lower")
        ax.contour(mask.astype(float), levels=[0.5], colors=[T.series[1]], linewidths=1.2, origin="lower")
        ax.set_title(f"copy {copy[k]}: pose $A S_{copy[k]}$", fontsize=8.5)
        if k == 0:                                                   # number the subunits in the map frame
            for j, (cx, cy) in enumerate(cen):
                ax.text(n // 2 + cx - 12 * cy / r0, n // 2 + cy + 12 * cx / r0, str(j + 1), color=T.series[0],
                        fontsize=9, ha="center", va="center", fontweight="bold")
    for ax in axs:
        plotstyle.image_axes(ax)
    save(fig, path)


def _split_accuracy(coord, truth):
    """Share of particles right when coord is cut in two by 2-means (the better of the two label matchings)."""
    c = np.percentile(coord, [25, 75]).astype(float)
    for _ in range(50):
        lab = np.abs(coord[:, None] - c[None]).argmin(1)
        c = np.array([coord[lab == j].mean() if (lab == j).any() else c[j] for j in (0, 1)])
    acc = float((lab == truth).mean())
    return max(acc, 1 - acc)


@figure("class3d-masked", pages=("class3d",))
@plotstyle.themed
def class3d_masked(path):
    """Two states that differ in a small masked region, in particles that also vary elsewhere (an arm that moves): the
    main direction of variability over the whole image follows the arm; inside the mask it follows the state."""
    d = _class3d_masked_data()
    n, state, mask = d["n"], d["state"], d["mask"]
    fig = plotstyle.plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 4, width_ratios=(1.0, 1.0, 1.45, 1.45), left=0.01, right=0.975, top=0.88, bottom=0.18,
                          wspace=0.3)
    a_a, a_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    lim = d["example_b"].max() * 1.05
    for ax, im, tt in ((a_a, d["example_a"], "state A"), (a_b, d["example_b"], "state B")):
        ax.imshow(im, cmap=plotstyle.GRAY, vmin=0, vmax=lim, origin="lower")
        ax.contour(mask.astype(float), levels=[0.5], colors=[T.series[1]], linewidths=1.1, origin="lower")
        ax.annotate("", xy=(n // 2 - 3, n // 2 + 19), xytext=(n // 2 - 21, n // 2 + 19),
                    arrowprops=dict(arrowstyle="<->", color=T.series[0], lw=1.0))
        plotstyle.image_axes(ax)
        ax.set_title(tt, fontsize=9)
    a_a.text(n // 2 - 12, n // 2 + 26.5, "arm moves", color=T.series[0], fontsize=8, ha="center")
    a_b.text(n // 2 + 12, n // 2 - 27, "mask", color=T.series[1], fontsize=8, ha="center")
    for k, (key, tt) in enumerate((("whole", "whole image"), ("masked", "in the mask"))):
        ax = fig.add_subplot(gs[2 + k])
        coord = d[key] / d[key].std()
        bins = np.linspace(coord.min(), coord.max(), 40)
        for sel, col, lab in ((~state, T.series[0], "state A"), (state, T.series[2], "state B")):
            ax.hist(coord[sel], bins=bins, color=col, alpha=0.5, histtype="stepfilled", ec=col, lw=1.0, label=lab)
        ax.set_xlabel("first component (sd units)")
        ax.set_title(f"{tt}: {_split_accuracy(d[key], state) * 100:.0f} % right", fontsize=8.5)
        ax.set_yticks([])
        if k == 0:
            ax.set_ylabel("particles")
            common.legend(ax, loc="upper right", fontsize=8)
    save(fig, path)


@functools.lru_cache(maxsize=1)
def _class3d_masked_data() -> dict:
    """3,000 noisy 2D particles (64 px): a fixed core, an arm at a random position along x, and in half of them (state
    B) a small domain; the first principal component's coordinate over the whole image and inside a mask on the
    domain."""
    g = rng(7)
    n, N = 64, 3000
    core = [(0, 0), (-8, 6), (8, 6), (-6, -8), (6, -8)]
    base = _blob2d(n, core, 5.0, [1.0, 0.8, 0.8, 0.8, 0.8])
    dom_c = (12, -16)
    domain = _blob2d(n, [dom_c], 3.0, [0.7])                          # present in state B only
    state = g.random(N) < 0.5
    arm_x = g.uniform(-9, 9, N)                                       # the arm's position: any state, any place
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    arm = 1.1 * np.exp(-((xx[None] + 12 - arm_x[:, None, None]) ** 2 + (yy[None] - 19) ** 2) / (2 * 4.5 ** 2))
    imgs = (base[None] + arm + domain[None] * state[:, None, None]).astype(np.float32)
    noisy = imgs + g.normal(0, 1.6, imgs.shape).astype(np.float32)
    mask = _blob2d(n, [dom_c], 6.5) > 0.35                            # the focus mask around the domain

    def pc1(X):
        Xc = X - X.mean(0)
        _, v = np.linalg.eigh(Xc.T @ Xc)                              # the main direction of variability
        return Xc @ v[:, -1]
    return dict(n=n, state=state, mask=mask, whole=pc1(noisy.reshape(N, -1)), masked=pc1(noisy[:, mask]),
                example_a=imgs[~state][0], example_b=imgs[state][0])


# ---- Class3D on a small simulated set, with the program's projection, reconstruction and reference filter
_C3 = dict(b=32, apix=6.0, res_a=16.0, n=3000, noise=1.0, shares=(0.5, 0.3, 0.2), K=3, n_iter=20, reg_t=4.0)


def _c3_states() -> list:
    """Three maps (b^3): a core of twelve blobs with a small domain, without it, and with the domain in another place."""
    b, g = _C3["b"], rng(7)
    core = [tuple(g.uniform(-5, 5, 3)) + (g.uniform(1.4, 2.2), g.uniform(0.6, 1.2)) for _ in range(12)]
    domain = [(8.0, 2.0, 1.0, 1.6, 1.0), (9.0, -1.0, -1.0, 1.5, 0.9), (7.0, 4.0, -1.5, 1.4, 0.8)]
    moved = [(y, x, z, s, a) for x, y, z, s, a in domain]
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    return [sum(a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s)) for cx, cy, cz, s, a in bl)
            for bl in (core + domain, core, core + moved)]


def _c3_particles(maps, shares, n, seed):
    """Spectra (n, b, b // 2 + 1) of projections of maps at uniform random orientations with white noise (no CTF, no
    shifts), their orientations, states and alternating half sets."""
    from celeris import abinitio as ab
    b, g = _C3["b"], torch.Generator().manual_seed(seed)
    state = torch.multinomial(torch.tensor(shares), n, True, generator=g)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    A = ab.euler_to_matrix(rot, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)), psi)
    X = torch.empty((n, b, b // 2 + 1), dtype=torch.complex64)
    for k, m in enumerate(maps):
        V = ab.Volume(b, torch.device("cpu"))
        V.set_real(m)
        X[state == k] = V.project(A[state == k])
    sd = float(torch.fft.irfft2(X, s=(b, b), norm="forward").std())
    X = X + _C3["noise"] * sd * torch.fft.rfft2(torch.randn((n, b, b), generator=g), norm="forward")
    return X, A, state, torch.arange(n) % 2


def _c3_classify(X, A, half, K, seed):
    """The classification loop of celeris.class3d.classify at fixed poses, from random subsets, written out for a small
    set in memory: the E-step's log-likelihood over the band with the noise per shell and the half-plane weight, class
    priors, the temperature of a random start, hard assignments once it is 1; the M-step's two half maps per class
    (Volume.insert, _regularise_solve) and their average filtered by class3d._ssnr_filter as the reference. Returns the
    per-iteration record, the class maps in the sphere and the last references."""
    from types import SimpleNamespace
    from celeris import abinitio as ab, class3d as c3
    from celeris.engine import freqs
    b, dev, n = _C3["b"], torch.device("cpu"), len(X)
    g = torch.Generator().manual_seed(seed)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= b * _C3["apix"] / _C3["res_a"])
    shb = torch.round(kr[band]).long()
    nsh = int(shb.max()) + 1
    hwb = ab.half_plane_weight(fx, band)
    sph = ab.sphere_mask(b, b / 2 - 3, 3.0, dev)
    one = torch.ones((1, b, b // 2 + 1))

    def mstep(W):
        refs, halves = [], []
        for k in range(K):
            hv = []
            for h in (0, 1):
                v = ab.Volume(b, dev, spectrum=False)
                sel = torch.nonzero((half == h) & (W[:, k] > 1e-3)).squeeze(1)
                if len(sel):
                    w = W[sel, k][:, None, None]
                    v.insert(X[sel] * w, one.expand(len(sel), -1, -1) * w, A[sel], kmax=b / 2 - 1)
                ab._regularise_solve(v, 0.02)
                hv.append(v)
            fk = ab.fsc_maps(hv[0].real() * sph, hv[1].real() * sph)
            r = ab.Volume(b, dev, ft=0.5 * (hv[0].ft + hv[1].ft))
            r.filter_shells(c3._ssnr_filter(fk, _C3["reg_t"]))
            ab._real_space_constraints(r, sph, positive=False, center=False)
            refs.append(r)
            halves.append(hv)
        return refs, halves

    def estep(refs, sigma2, pi):
        ll, best, r2 = torch.zeros((n, K)), torch.full((n,), -math.inf), torch.zeros((n, int(band.sum())))
        isig = (1.0 / sigma2[shb] if sigma2 is not None else torch.ones(len(shb))) * hwb
        for k in range(K):
            d = (X[:, band] - refs[k].project(A, band)).abs() ** 2
            ll[:, k] = -(d * isig).sum(1)
            upd = ll[:, k] + torch.log(pi[k]) > best
            best[upd] = (ll[:, k] + torch.log(pi[k]))[upd]
            r2[upd] = d[upd]
        s2 = torch.zeros(nsh).index_add_(0, shb, r2.sum(0)) / torch.bincount(shb, minlength=nsh).clamp_min(1) / n
        return ll, s2.clamp_min(1e-20)
    W = torch.nn.functional.one_hot(torch.randint(0, K, (n,), generator=g), K).float()
    pi = torch.full((K,), 1.0 / K)
    refs, halves = mstep(W)
    _, sigma2 = estep(refs, None, pi)
    T0, z_prev, hist = None, None, []
    for it in range(1, _C3["n_iter"] + 1):
        ll, sigma2 = estep(refs, sigma2, pi)
        if T0 is None:
            top2 = ll.topk(2, dim=1).values
            T0 = max(1.0, float((top2[:, 0] - top2[:, 1]).median()) / 0.4)
        T = T0 ** (1 - min(1.0, (it - 1) / max(1.0, _C3["n_iter"] / 2)))
        post = torch.softmax(ll / T + torch.log(pi)[None], 1)
        z = (ll + torch.log(pi)[None]).argmax(1)
        W = post if T > 1 + 1e-6 else torch.nn.functional.one_hot(z, K).float()
        hist.append(dict(T=T, ll=ll, post=post, z=z, W=W, pi=pi))
        pi = W.mean(0) + 1e-4 / K
        pi = pi / pi.sum()
        moved = 1.0 if z_prev is None else float((z != z_prev).float().mean())
        z_prev = z
        if moved < 0.005 and T <= 1 + 1e-6 and it >= 3:
            break
        refs, halves = mstep(W)
    return SimpleNamespace(z=z, hist=hist, refs=refs, sph=sph, band=band,
                           maps=[0.5 * (h[0].real() + h[1].real()) * sph for h in halves])


def _c3_match(z, state, K):
    """perm[class] = the state it holds most of (one-to-one), and the share of particles in their state's class."""
    from scipy.optimize import linear_sum_assignment
    C = np.zeros((K, K))
    np.add.at(C, (np.asarray(z), np.asarray(state)), 1)
    r, c = linear_sum_assignment(-C)
    return c, float(C[r, c].sum() / len(z))


@functools.lru_cache(maxsize=1)
def _c3_run() -> dict:
    """One classification of the three-state set, its classes renumbered to their states, and one particle to follow:
    of the smallest state, in its state's class at the end with a margin near the median of those, and seen from a
    direction in which the three references differ most."""
    torch.manual_seed(0)
    K = _C3["K"]
    X, A, state, half = _c3_particles(_c3_states(), _C3["shares"], _C3["n"], 4)
    r = _c3_classify(X, A, half, K, 2)       # (start 0 of the seven starts 0 - 6 ended with two states mixed)
    perm, acc = _c3_match(r.z, state, K)
    inv = np.argsort(perm)                                # inv[state] = class
    ll_last = r.hist[-1]["ll"][:, inv]
    ok = torch.nonzero((state == 2) & (torch.as_tensor(perm)[r.z] == 2)).squeeze(1)
    margin = ll_last[ok, 2] - ll_last[ok][:, :2].max(1).values
    near = ok[torch.argsort(margin)[len(ok) // 4:3 * len(ok) // 4]]            # the middle half of the margins
    b = _C3["b"]
    views = torch.stack([r.refs[k].project(A[near], r.band) for k in inv])       # (K, m, P)
    apart = torch.stack([(views[p] - views[q]).abs().pow(2).sum(1) for p, q in ((0, 1), (0, 2), (1, 2))]).min(0).values
    i = int(near[apart.argmax()])
    lp = (r.band.float()[None] * torch.stack([X[i]] + [r.refs[k].project(A[i:i + 1])[0] for k in inv]))
    img = torch.fft.irfft2(lp, s=(b, b), norm="forward").numpy()
    it_acc = [_c3_match(h["z"], state, K)[1] for h in r.hist]
    print(f"  class3d-estep: {len(r.hist)} iterations, {acc * 100:.1f} % of the particles in the class of their state; "
          f"particle {i}: final log-likelihoods less the best {np.round((ll_last[i] - ll_last[i].max()).numpy(), 1)}")
    return dict(img=img, T=[h["T"] for h in r.hist], ll=np.stack([h["ll"][i, inv].numpy() for h in r.hist]),
                W=np.stack([h["W"][i, inv].numpy() for h in r.hist]), post=np.stack([h["post"][i, inv].numpy() for h in r.hist]),
                pops=np.stack([np.bincount(perm[h["z"].numpy()], minlength=K) / len(state) for h in r.hist]), acc=it_acc)


@figure("class3d-estep", pages=("class3d",), ext="png")
@plotstyle.themed
def class3d_estep(path):
    """One particle through the E-step of a 3D classification with three classes, iteration by iteration, and what
    that does to all particles."""
    d = _c3_run()
    K, its = _C3["K"], np.arange(1, len(d["T"]) + 1)
    cols = T.series[:3]
    fig = plotstyle.plt.figure(figsize=(7.2, 4.9))
    top = fig.add_gridspec(1, 4, left=0.015, right=0.985, top=0.925, bottom=0.6, wspace=0.06)
    lim = np.abs(d["img"][1:]).max()
    final = d["ll"][-1] - d["ll"][-1].max()
    for j in range(4):
        ax = fig.add_subplot(top[j])
        sd = 3.5 * d["img"][0].std()
        ax.imshow(d["img"][j], cmap=plotstyle.GRAY, vmin=-sd if j == 0 else -0.25 * lim, vmax=sd if j == 0 else lim)
        plotstyle.image_axes(ax)
        if j == 0:
            ax.set_title("a  one particle image", fontsize=9, loc="left")
        else:
            ax.set_title(f"class {j}, same view", fontsize=9, loc="left", color=cols[j - 1])
            ax.text(0.5, -0.04, f"$\\ell - \\ell_{{best}}$ = {final[j - 1]:.1f}".replace("-0.0", "0.0").replace("-", "−"),
                    transform=ax.transAxes, ha="center", va="top", fontsize=9)
    bot = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.445, bottom=0.105, wspace=0.42)
    print(f"  class3d-estep: temperature {d['T'][0]:.2f} at iteration 1, 1 from iteration "
          f"{int(np.sum(np.asarray(d['T']) > 1 + 1e-6)) + 1}; weights at iteration 1 {np.round(d['W'][0], 2)}")
    a1, a2, a3 = (fig.add_subplot(bot[j]) for j in range(3))
    for k in range(K):
        a1.plot(its, d["ll"][:, k] - d["ll"].max(1), color=cols[k], lw=1.5, marker="o", ms=3)
        a2.plot(its, d["W"][:, k], color=cols[k], lw=1.5, marker="o", ms=3, label=f"class {k + 1}")
        a3.plot(its, d["pops"][:, k], color=cols[k], lw=1.5)
        a3.axhline(_C3["shares"][k], color=cols[k], lw=0.8, ls=":")
    a3.plot(its, d["acc"], color=T.ink2, lw=1.2, ls="--", label="in the class\nof their state")
    a1.set_title("b  its score for each class", fontsize=9, loc="left")
    a1.set_ylabel("log-likelihood less the best")
    a2.set_title("c  its weight in each class map", fontsize=9, loc="left")
    a2.set_ylabel("weight")
    a2.set_ylim(-0.04, 1.04)
    a3.set_title("d  all particles", fontsize=9, loc="left")
    a3.set_ylabel("share of the particles")
    a3.set_ylim(0, 1.02)
    common.legend(a2, loc="center right", fontsize=8)
    common.legend(a3, loc="lower right", bbox_to_anchor=(1.02, 0.56), fontsize=8)
    for ax in (a1, a2, a3):
        ax.set_xlabel("iteration")
        ax.set_xlim(0.5, len(its) + 0.5)
        ax.set_xticks([t for t in its if t == 1 or t % 3 == 0])
    save(fig, path)


@functools.lru_cache(maxsize=1)
def _c3_halves() -> dict:
    """The half-set check on the three-state set and on a set of one state: each half classified on its own, the class
    maps less the half's mean (class3d.half_class_r: the correlation of every pair), matched by the Hungarian rule."""
    from scipy.optimize import linear_sum_assignment
    from celeris import class3d as c3
    from celeris.maputil import kgrid3
    K, b, out = _C3["K"], _C3["b"], {}
    box_a = b * _C3["apix"]
    lowpass = (kgrid3(b, torch.device("cpu")) <= box_a / _C3["res_a"]).float()
    for name, maps, shares, seed in (("states", _c3_states(), _C3["shares"], 4), ("one", _c3_states()[:1], (1.0,), 5)):
        torch.manual_seed(0)
        X, A, _, half = _c3_particles(maps, shares, _C3["n"], seed)
        runs = []
        for h in (0, 1):
            sel = torch.nonzero(half == h).squeeze(1)
            r = _c3_classify(X[sel], A[sel], torch.arange(len(sel)) % 2, K, 1000 + h)
            cnt = torch.bincount(r.z, minlength=K).float()
            runs.append((r, cnt / cnt.sum(), [k for k in range(K) if cnt[k] >= max(c3.REPRO_MIN_ROWS, 0.005 * len(sel))]))
        C, _ = c3.half_class_r(runs, box_a, _C3["res_a"], b, runs[0][0].sph)
        ii, jj = linear_sum_assignment(-C)
        order = np.argsort([-float(runs[0][1][runs[0][2][i]]) for i in ii])
        diffs = []
        for (r, w, live), sel in zip(runs, (ii, jj)):
            mean = sum(float(w[k]) * r.maps[k] for k in live) / sum(float(w[k]) for k in live)
            diffs.append([torch.fft.irfftn(torch.fft.rfftn(r.maps[live[c]] - mean) * lowpass, s=(b, b, b)).sum(0).numpy()
                          for c in sel[order]])
        out[name] = dict(diffs=diffs, r=[float(C[ii[o], jj[o]]) for o in order],
                         shares=[[float(runs[0][1][runs[0][2][ii[o]]]), float(runs[1][1][runs[1][2][jj[o]]])] for o in order])
        print(f"  class3d-halves ({name}): r {np.round(out[name]['r'], 3)}, shares {np.round(out[name]['shares'], 2).tolist()}")
    return out


@figure("class3d-halves", pages=("class3d",), ext="png")
@plotstyle.themed
def class3d_halves(path):
    """The half-set check: each half set classified on its own; the class differences come back for three states and
    not for one."""
    from celeris import class3d as c3
    d = _c3_halves()
    K = _C3["K"]
    fig = plotstyle.plt.figure(figsize=(7.2, 3.35))
    for g, (name, title) in enumerate((("states", "three states"), ("one", "one state, three classes asked for"))):
        gs = fig.add_gridspec(2, K, left=0.075 + 0.49 * g, right=0.5 + 0.49 * g, top=0.83, bottom=0.11, wspace=0.05,
                              hspace=0.07)
        lim = 1.3 * max(np.abs(v).max() for v in d[name]["diffs"][0] + d[name]["diffs"][1])   # (the ends of the colour map are dark)
        fig.text(0.075 + 0.49 * g, 0.955, f"{'ab'[g]}  {title}", fontsize=9, ha="left", va="center")
        for h in (0, 1):
            for k in range(K):
                ax = fig.add_subplot(gs[h, k])
                ax.imshow(d[name]["diffs"][h][k], cmap=T.diverging_cmap, vmin=-lim, vmax=lim)
                plotstyle.image_axes(ax)
                if k == 0:
                    ax.set_ylabel(f"half set {h + 1}", fontsize=8.5)
                if h == 0:
                    r = d[name]["r"][k]
                    ax.set_title(f"r = {r:.2f}".replace("-", "−"), fontsize=9,
                                 color=T.ink if r >= c3.REPRO_MIN else T.ink2)
                else:
                    ax.set_xlabel(f"{d[name]['shares'][k][0] * 100:.0f} / {d[name]['shares'][k][1] * 100:.0f} %", fontsize=8)
    save(fig, path)


@figure("multibody-overlap", pages=("multibody",))
@plotstyle.themed
def multibody_overlap(path):
    """Two bodies on a line with overlapping soft masks: what is subtracted for body A (overlap exclusive vs shared) and
    the composite's weights (multibody.run_multibody: mask^4 shares, consensus where the masks leave room)."""
    x = np.linspace(-45, 45, 241)
    g = lambda c, w, a: a * np.exp(-0.5 * ((x - c) / w) ** 2)   # noqa: E731
    v = g(-17, 7, 1.0) + g(17, 7, 0.9) + g(0, 3.5, 0.45)              # body A, body B and the joint between them
    ma = _soft_step(x, 2.0, 10.0) * _soft_step(-x, 32.0, 40.0)        # A's mask: 1 from -32 to 2 Å, soft edges 8 Å
    mb = ma[::-1]
    ms = ma + mb
    fig, axs = new(3.0, ncols=3, gridspec_kw=dict(wspace=0.36))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.16)
    a0, a1, a2 = axs
    for ax in axs:
        ax.axvspan(-10, 10, color=T.well, lw=0, zorder=0)
        ax.set_xlim(-45, 45)
        ax.set_xlabel("position (Å)")
        ax.set_xticks([-40, -20, 0, 20, 40])
    a0.plot(x, v, color=T.ink, lw=1.6, label="map")
    a0.plot(x, ma, color=T.series[0], lw=1.2, ls="--", label="mask A")
    a0.plot(x, mb, color=T.series[1], lw=1.2, ls="--", label="mask B")
    a0.set_title("a  map and body masks", fontsize=9, loc="left")
    a0.set_ylim(-0.05, 1.65)
    a0.set_ylabel("density / mask value")
    common.legend(a0, loc="upper left", ncol=1, fontsize=8, handlelength=1.6)
    a0.text(0, 1.07, "overlap", ha="center", va="bottom", fontsize=8, color=T.ink2)
    excl = v - v * mb * (1 - ma)                     # the image minus B's map outside A's mask
    shared = v - v * mb / np.maximum(1, ms)          # minus B's share (partition-of-unity weights)
    a1.plot(x, excl, color=T.series[0], lw=1.6, label="exclusive (default)")
    a1.plot(x, shared, color=T.series[2], lw=1.3, ls="--", label="shared")
    a1.plot(x, v, color=T.ink3, lw=0.9, ls=":", label="map")
    a1.set_title("b  what body A is scored on", fontsize=9, loc="left")
    a1.set_ylim(-0.05, 1.65)
    common.legend(a1, loc="upper left", fontsize=8, handlelength=1.6)
    p4 = np.stack([ma, mb]) ** 4
    w = p4 / np.maximum(p4.sum(0), 1e-12) * np.minimum(ms, 1)
    w0 = np.clip(1 - ms, 0, 1)
    a2.plot(x, w[0], color=T.series[0], lw=1.6, label="body A's map")
    a2.plot(x, w[1], color=T.series[1], lw=1.6, label="body B's map")
    a2.plot(x, w0, color=T.ink3, lw=1.2, ls="--", label="consensus")
    a2.set_title("c  composite map weights", fontsize=9, loc="left")
    a2.set_ylim(-0.05, 1.65)
    a2.set_ylabel("weight")
    common.legend(a2, loc="upper left", ncol=1, fontsize=8, handlelength=1.6)
    save(fig, path)


@figure("modes3d-pca-1d", pages=("modes3d",))
@plotstyle.themed
def modes3d_pca_1d(path):
    """PCA of 1D 'particles': a fixed domain and a domain that slides by up to +-6 Å, in noise. The first mode is a
    difference map (density out on one side, in on the other); a series along it cross-fades instead of moving."""
    g = rng(5)
    x = np.linspace(-40, 40, 161)                     # Å
    N = 2000
    u = g.uniform(-6, 6, N)                            # the moving domain's shift (Å)

    def particle(shift):
        return np.exp(-0.5 * ((x + 15) / 6) ** 2) + 0.8 * np.exp(-0.5 * ((x - 12 - shift) / 5) ** 2)
    clean = np.stack([particle(s) for s in u])
    noisy = clean + g.normal(0, 0.5, clean.shape)
    mu = noisy.mean(0)
    _, sv, vt = np.linalg.svd(noisy - mu, full_matrices=False)
    var = sv ** 2 / (N - 1)
    sd1 = math.sqrt(var[0] - 0.25)                     # the mode's own spread: its variance less the noise's (0.5^2)
    m1 = vt[0] * (1 if np.corrcoef((noisy - mu) @ vt[0], u)[0, 1] > 0 else -1)     # + along the mode = + shift
    r = float(np.corrcoef((noisy - mu) @ m1, u)[0, 1])
    fig, axs = new(2.8, ncols=3, gridspec_kw=dict(wspace=0.34))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.18)
    a0, a1, a2 = axs
    a0.plot(x, noisy[0], color=T.ink3, lw=0.6, label="one noisy image")
    for s_, c in ((-6, T.series[0]), (6, T.series[1])):
        a0.plot(x, particle(s_), color=c, lw=1.5, label=f"domain at {s_:+d} Å")
    a0.set_title("a  particles", fontsize=9, loc="left")
    a0.set_ylabel("density")
    common.legend(a0, loc="upper left", fontsize=8)
    a0.set_ylim(-1.6, 2.9)
    a1.plot(x, mu, color=T.ink, lw=1.5, label="mean")
    a1.plot(x, 3 * m1, color=T.series[2], lw=1.5, label="mode 1 (x 3)")
    a1.axhline(0, color=T.axis, lw=0.8)
    a1.set_title("b  mean and mode 1", fontsize=9, loc="left")
    common.legend(a1, loc="upper left", fontsize=8)
    a1.set_ylim(-1.6, 2.9)
    for al, c in ((-2, T.series[0]), (2, T.series[1])):
        a2.plot(x, mu + al * sd1 * m1, color=c, lw=1.5, label=f"mean {al:+d} sd")
    a2.plot(x, particle(-6), color=T.ink3, lw=1.0, ls="--", label="particle at -6 Å")
    a2.set_title("c  series along mode 1", fontsize=9, loc="left")
    print(f"  modes3d-pca-1d: r(coordinate, shift) = {r:.3f}, mode 1 variance share {var[0] / var.sum():.3f}")
    common.legend(a2, loc="upper left", fontsize=8)
    a2.set_ylim(-1.6, 2.9)
    for ax in axs:
        ax.set_xlabel("position (Å)")
        ax.set_xlim(-40, 40)
    save(fig, path)


@figure("statepathway-deconvolution", pages=("statepathway",))
@plotstyle.themed
def statepathway_deconvolution(path):
    """celeris.statepath.landscape on 20,000 simulated 1D coordinates: two states (65 / 35 %) measured with noise of a
    different size per particle. The measurements' own free energy has shallow dips; the deconvolved one recovers the
    true landscape and the populations."""
    from celeris import statepath as sp
    g = rng(3)
    N = 20000
    m_, s_, p_ = (-0.7, 1.3), (0.45, 0.35), (0.65, 0.35)
    st = g.random(N) < p_[1]
    z = np.where(st, g.normal(m_[1], s_[1], N), g.normal(m_[0], s_[0], N))
    sd = g.uniform(0.25, 0.8, N)                                     # each particle's measurement noise
    zh = z + g.normal(0, 1, N) * sd
    L = sp.landscape(zh[:, None], (sd ** 2)[:, None], None, None, n_boot=20, seed=0, log=lambda *a: None,
                     sensitivity_check=False)
    x = L["grid"].axes()[0]
    true_p = sum(p / (s * math.sqrt(2 * math.pi)) * np.exp(-0.5 * ((x - m) / s) ** 2) for m, s, p in zip(m_, s_, p_))
    G_true = -np.log(true_p / true_p.max())
    G, G_obs = L["G"], L["G_obs"]
    cap = sp.G_CAP if hasattr(sp, "G_CAP") else 12.0
    G = np.where(G >= cap, np.nan, G)
    G_obs = np.where(G_obs >= cap, np.nan, G_obs - np.nanmin(G_obs))
    band = L["G_boot"].std(0)
    fig, (a0, a1) = new(3.1, ncols=2, gridspec_kw=dict(wspace=0.22, width_ratios=(1, 1.5)))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.84, bottom=0.16)
    bins = np.linspace(-3.2, 3.6, 70)
    a0.hist(z, bins=bins, color=T.series[0], alpha=0.5, histtype="stepfilled", ec=T.series[0], label="true coordinates")
    a0.hist(zh, bins=bins, color=T.ink3, histtype="step", lw=1.3, label="measured coordinates")
    a0.set_xlabel("coordinate $z$ (prior sd)")
    a0.set_ylabel("particles")
    a0.set_yticks([])
    a0.set_title("a  particles", fontsize=9, loc="left")
    common.legend(a0, loc="upper left", fontsize=8)
    lab = L["labels"]
    for k, b in enumerate(L["basins"]):
        sel = lab == k
        a1.fill_between(x, -0.3, 6.2, where=sel, color=(T.series[0], T.series[1])[k % 2], alpha=0.06, lw=0)
        a1.text(float(b["minimum"][0]), 5.6, f"state {k + 1}\n{b['population'] * 100:.1f} ± {b['population_err'] * 100:.1f} %",
                ha="center", va="top", fontsize=8, color=T.ink2)
    a1.plot(x, G_true, color=T.ink3, lw=1.2, ls="--", label="true")
    a1.plot(x, G_obs, color=T.series[1], lw=1.4, label="from the measurements")
    ok = np.isfinite(G) & (G < 5.5)
    a1.fill_between(x, G - band, G + band, where=ok, color=T.series[2], alpha=0.25, lw=0)
    a1.plot(x, G, color=T.series[2], lw=1.8, label="deconvolved")
    a1.set_ylim(-0.3, 6.2)
    a1.set_xlim(-3.2, 3.6)
    a1.set_xlabel("coordinate $z$ (prior sd)")
    a1.set_ylabel("free energy $G$ ($k_BT$)")
    a1.text(-0.1, 1.04, "b", transform=a1.transAxes, fontsize=9, fontweight="bold")
    common.legend(a1, loc="lower left", fontsize=8, ncol=3, bbox_to_anchor=(0.03, 1.0), handlelength=1.5,
                  columnspacing=0.9)
    sad = L["saddles"][0]
    obs = L["observed_barriers"][0]
    print(f"  statepathway-deconvolution: populations {[round(b['population'], 4) for b in L['basins']]} "
          f"+- {[round(b['population_err'], 4) for b in L['basins']]}; true share {st.mean():.4f}; dips deconvolved "
          f"{sad['barrier_from_a_kT']:.2f} / {sad['barrier_from_b_kT']:.2f}, measured {obs['barrier_from_a_kT']:.2f} / "
          f"{obs['barrier_from_b_kT']:.2f}; true {G_true[np.argmin(np.abs(x - sad['point'][0]))]:.2f} at the saddle")
    save(fig, path)


# ================================================================================ helical
HEL_RISE, HEL_TWIST, HEL_R = 10.0, 360.0 * 2 / 11, 40.0     # Å, °, Å: 11 subunits in 2 turns (5.5 per turn)


@figure("helical-lattice", pages=("helicalsearch",))
@plotstyle.themed
def helical_lattice(path):
    """A helix of subunits on a cylinder (rise 10 Å, twist 65.45°, 5.5 subunits per turn), seen from the side and
    unrolled into its helical net, with the screw's rise and twist and two other screws of the same lattice."""
    from matplotlib.patches import Ellipse
    k = np.arange(-14, 15)
    phi = np.radians(k * HEL_TWIST)
    z = k * HEL_RISE
    fig, (a0, a1) = new(3.6, ncols=2, gridspec_kw=dict(width_ratios=(0.8, 1.5), wspace=0.28))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.14)
    # a: side view; subunits in front of the axis drawn over those behind
    front = np.cos(phi) > 0
    tt = np.linspace(phi.min(), phi.max(), 600)
    xs, zs, ds = HEL_R * np.sin(tt), np.degrees(tt) / HEL_TWIST * HEL_RISE, np.cos(tt)
    a0.plot(np.where(ds <= 0, xs, np.nan), zs, color=T.ink3, lw=0.8, ls=":")
    for sel, alpha in ((~front, 0.35), (front, 1.0)):
        for x_, z_, f_ in zip(HEL_R * np.sin(phi[sel]), z[sel], np.cos(phi[sel])):
            a0.add_patch(Ellipse((x_, z_), 9 * (0.6 + 0.4 * abs(f_)), 8.5, color=T.series[0], alpha=alpha, lw=0))
    a0.plot(np.where(ds > 0, xs, np.nan), zs, color=T.ink2, lw=1.0)
    a0.axvline(0, color=T.ink3, lw=0.8, ls="--")
    a0.set_xlim(-62, 62)
    a0.set_ylim(-75, 75)
    a0.set_aspect("equal")
    a0.set_xlabel("x (Å)")
    a0.set_ylabel("z, along the axis (Å)")
    a0.set_title("a  side view", fontsize=9, loc="left")
    pitch = 360 / HEL_TWIST * HEL_RISE
    a0.annotate("", xy=(56, 0), xytext=(56, pitch), arrowprops=dict(arrowstyle="<->", color=T.ink2, lw=0.9))
    a0.text(58, pitch / 2, f"pitch\n{pitch:.0f} Å", fontsize=8, color=T.ink2, va="center")
    # b: the helical net (the cylinder cut along one line and unrolled), two periods in phi
    kk = np.arange(-4, 12)
    zz = kk * HEL_RISE
    pp = (kk * HEL_TWIST) % 360
    for off in (0, 360):
        a1.scatter(pp + off, zz, s=26, color=T.series[0], zorder=3, lw=0)
    for k0 in range(-4, 11):                    # the 1-start helix: subunit k to k + 1
        p0 = (k0 * HEL_TWIST) % 360
        a1.plot([p0, p0 + HEL_TWIST], [k0 * HEL_RISE, (k0 + 1) * HEL_RISE], color=T.series[0], lw=1.0, alpha=0.8)
    d5 = (5 * HEL_TWIST + 180) % 360 - 180      # 5 subunits on: -32.7° (a 5-start helix of the other hand)
    for k0 in range(-9, 6):
        p0 = (k0 * HEL_TWIST) % 360
        a1.plot([p0, p0 + d5], [k0 * HEL_RISE, (k0 + 5) * HEL_RISE], color=T.series[1], lw=1.0, alpha=0.8)
    for k0 in range(-4, 1):                     # 11 subunits later: straight up (the repeat)
        p0 = (k0 * HEL_TWIST) % 360
        a1.plot([p0, p0], [k0 * HEL_RISE, (k0 + 11) * HEL_RISE], color=T.ink3, lw=0.8, ls="--")
    a1.annotate("", xy=(HEL_TWIST, HEL_RISE), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=T.ink, lw=1.4, shrinkA=0, shrinkB=3))
    a1.text(HEL_TWIST / 2 + 4, HEL_RISE / 2 - 7, f"screw: {HEL_RISE:.0f} Å, {HEL_TWIST:.2f}°", fontsize=8,
            color=T.ink, ha="left", va="top")
    a1.set_xlim(-20, 400)
    a1.set_ylim(-45, 165)
    a1.set_xticks([0, 90, 180, 270, 360])
    a1.axvline(360, color=T.axis, lw=0.8)
    a1.set_xlabel("azimuth $\\phi$ (°)")
    a1.set_ylabel("z (Å)")
    a1.set_title("b  helical net", fontsize=9, loc="left")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=T.series[0], lw=1.2, label="1-start: the generator (k = 1)"),
          Line2D([], [], color=T.series[1], lw=1.2, label="5 x the generator: 50 Å, -32.7°"),
          Line2D([], [], color=T.ink3, lw=0.9, ls="--", label="11 x: the repeat, 110 Å, no turn")]
    common.legend(a1, handles=hs, loc="upper left", fontsize=8, ncol=1, bbox_to_anchor=(0.0, 1.0))
    save(fig, path)


@figure("helical-layerlines", pages=("helicalsearch", "helicalindex"))
@plotstyle.themed
def helical_layerlines(path):
    """The power spectrum of a side view (projection along x) of the helix of helical-lattice: intensity only on layer
    lines at Z = l / 110 Å, each line carrying a Bessel function of order n with l = 2 n + 11 m."""
    apix, nz, ny = 2.0, 1024, 256
    k = np.arange(-120, 121)
    phi = np.radians(k * HEL_TWIST)
    zc, yc = k * HEL_RISE, HEL_R * np.sin(phi)
    zz = (np.arange(nz) - nz // 2) * apix
    yy = (np.arange(ny) - ny // 2) * apix
    s = 3.0
    img = np.zeros((nz, ny))
    gy = np.exp(-(yy[None, :] - yc[:, None]) ** 2 / (2 * s * s))       # (n, ny)
    gz = np.exp(-(zz[None, :] - zc[:, None]) ** 2 / (2 * s * s))       # (n, nz)
    img = gz.T @ gy
    img *= np.hanning(nz)[:, None]
    P = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2
    Zf = np.fft.fftshift(np.fft.fftfreq(nz, apix))
    Rf = np.fft.fftshift(np.fft.fftfreq(ny, apix))
    zsel = (Zf >= 0) & (Zf <= 0.125)
    rsel = np.abs(Rf) <= 0.07
    from scipy import ndimage
    P = ndimage.gaussian_filter1d(P, 1.2, axis=0)                 # lines two pixels wide, to be seen at print size
    Q = np.log10(P[np.ix_(zsel, rsel)] + P.max() * 1e-7)
    fig, ax = new(3.6)
    fig.subplots_adjust(left=0.09, right=0.78, top=0.95, bottom=0.14)
    ax.imshow(Q, origin="lower", aspect="auto", cmap=T.density, vmin=Q.max() - 5, vmax=Q.max(),
              extent=(Rf[rsel][0], Rf[rsel][-1], Zf[zsel][0], Zf[zsel][-1]), interpolation="nearest")
    c = 11 * HEL_RISE                          # the repeat: 110 Å
    for l_ in range(0, 14):
        sols = [(n, (l_ - 2 * n) // 11) for n in range(-12, 13) if (l_ - 2 * n) % 11 == 0]
        n_min = min(sols, key=lambda t: abs(t[0]))[0]
        ax.text(0.0715, l_ / c, f"l = {l_}: n = {n_min}", fontsize=8, color=T.ink2, va="center", ha="left",
                clip_on=False)
        ax.plot([0.066, 0.07], [l_ / c] * 2, color=T.ink2, lw=0.8, clip_on=False)
    ax.set_xlim(-0.07, 0.07)
    ax.annotate("1 / rise", xy=(0.0, 1 / HEL_RISE), xytext=(-0.045, 0.106), fontsize=8, color=T.ink,
                arrowprops=dict(arrowstyle="-", color=T.ink2, lw=0.8))
    ax.annotate("1 / pitch", xy=(0.008, 2 / c), xytext=(-0.05, 0.03), fontsize=8, color=T.ink,
                arrowprops=dict(arrowstyle="-", color=T.ink2, lw=0.8))
    ax.set_xlabel("R, across the axis (1/Å)")
    ax.set_ylabel("Z, along the axis (1/Å)")
    save(fig, path)


# ================================================================================ particle subsets and weights


@figure("particlecurve-slope", pages=("particlecurve",))
@plotstyle.themed
def particlecurve_slope(path):
    """celeris.particlecurve.fit_curve on simulated subset resolutions that follow the Rosenthal-Henderson law with
    B = 120 Å^2 (three draws per count, a little scatter): the line 1/d^2 against ln N and the B its slope gives."""
    from celeris.particlecurve import fit_curve, ladder
    g = rng(4)
    B, n_all, box, box_a = 120.0, 50000, 256, 256.0
    m = 2.0 / B
    c0 = 1 / 36.0 - m * math.log(500)                    # 500 particles reach 6 Å
    pts = []
    for n in ladder(n_all, 8, 500):
        for dr in range(3):
            y = m * math.log(n) + c0 + g.normal(0, 0.0015)
            pts.append(dict(n=n, draw=dr, shell=box_a * math.sqrt(y)))
    fit = fit_curve(pts, box_a, box)
    x = np.array([math.log(p["n"]) for p in pts])
    y = np.array([(p["shell"] / box_a) ** 2 for p in pts])
    fig, ax = new(3.4)
    fig.subplots_adjust(left=0.1, right=0.88, top=0.93, bottom=0.15)
    ax.scatter(x, y, s=14, color=T.series[0], zorder=3, lw=0, label="subsets (three draws per count)")
    xx = np.linspace(x.min() - 0.2, x.max() + 0.2, 50)
    ax.plot(xx, fit["m"] * xx + fit["c"], color=T.series[1], lw=1.5,
            label=f"fit: slope {fit['m']:.4f} Å$^{{-2}}$, B = 2 / slope = {fit['b_a2']:.0f} ± {fit['b_se_a2']:.0f} Å$^2$")
    ns = [500, 1000, 2000, 5000, 10000, 20000, 50000]
    ax.set_xticks([math.log(n) for n in ns], [f"{n:,}" for n in ns])
    ax.set_xlabel("particles N (log scale)")
    ax.set_ylabel("$1/d^2$ (Å$^{-2}$)")
    ax2 = ax.twinx()
    ds = [6, 5, 4.5, 4, 3.5, 3.2]
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([1 / d ** 2 for d in ds], [f"{d:g}" for d in ds])
    ax2.set_ylabel("resolution d (Å)")
    common.legend(ax, loc="upper left", fontsize=8)
    print(f"  particlecurve-slope: B {fit['b_a2']:.1f} +- {fit['b_se_a2']:.1f}; m {fit['m']:.5f}")
    save(fig, path)


# ================================================================================ symmetry relaxation
def _sphere_frame():
    """Screen -> map rotation, the visible hemisphere's points (map frame) and its disk mask (as symmetry-groups)."""
    n = 300
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, -u)
    inside = X ** 2 + Y ** 2 <= 1
    Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, 1))
    el, az = math.radians(28), math.radians(-35)
    c, s_ = math.cos(-el), math.sin(-el)
    Rx = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    R = Rz @ Rx @ B
    return R, np.stack([X, Y, Z], -1) @ R.T, inside


@figure("symrelax-cosets", pages=("symmetry-relaxation",))
@plotstyle.themed
def symrelax_cosets(path):
    """The copies a relaxed refinement searches (celeris.jobs.relax_copies / relax_frame): the view sphere cut into the
    |G| regions of a point group, the regions of the kept subgroup H in blue (one coset) and those of one other coset
    in orange; every other coset is another copy searched. D2 -> C2: 2 copies; O -> C4: 6; I -> C5: 12 (the 5-fold
    nearest z turned onto z first)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Ellipse
    from celeris.abinitio import symmetry_ops
    from celeris.jobs import relax_copies, relax_frame
    R, P, inside = _sphere_frame()
    gen = R @ np.array([0.12, 0.05, 1.0])
    gen /= np.linalg.norm(gen)
    cmap = ListedColormap([T.well, T.ink3, T.series[0], T.series[1]])
    fig, axs = new(2.9, ncols=3, gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.04)
    for ax, (sym, to) in zip(axs, (("D2", "C2"), ("O", "C4"), ("I", "C5"))):
        fr = relax_frame(sym, to)
        Rf = None if fr is None else fr[0]
        ops = symmetry_ops(sym).double()
        if Rf is not None:
            ops = Rf @ ops @ Rf.T                                     # the group in the frame with the axis on z
        reps = relax_copies(sym, to, Rf).double()
        H = symmetry_ops(to).double()
        ops_np = ops.numpy()
        d = np.einsum("gij,hwj,i->hwg", ops_np, P, gen)              # each direction's copy nearest gen: |G| regions
        k = d.argmax(-1)
        coset = np.zeros(len(ops), int)                              # each operator's coset (left coset S H)
        for gi, g in enumerate(ops):
            for ri, r_ in enumerate(reps):
                if float(((r_.T @ g)[None] - H).abs().amax((1, 2)).min()) < 1e-4:
                    coset[gi] = ri
                    break
        ck = coset[k]
        edge = np.zeros_like(inside)
        dy, dx = k[:-1] != k[1:], k[:, :-1] != k[:, 1:]
        edge[:-1] |= dy
        edge[1:] |= dy
        edge[:, :-1] |= dx
        edge[:, 1:] |= dx
        img = np.where(edge, 1, np.where(ck == 0, 2, np.where(ck == 1, 3, 0))).astype(float)
        ax.imshow(np.where(inside, img, np.nan), cmap=cmap, vmin=0, vmax=3, extent=(-1, 1, -1, 1),
                  interpolation="nearest")
        ax.add_patch(Ellipse((0, 0), 2, 2, fill=False, color=T.ink3, lw=0.8))
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal")
        plotstyle.image_axes(ax)
        ax.set_title(f"{sym} relaxed to {to}: {len(reps)} copies", fontsize=9)
    save(fig, path)


def _c4_sites(n=73, r0=12.0):
    """A pseudo-C4 particle seen from the top (2D, pixel units): four subunits and a small protein bound to subunit 1
    only; returns the image, its C4 average, the subunits alone and the four binding sites."""
    ang = np.radians([0, 90, 180, 270])
    cen = [(r0 * math.cos(a), r0 * math.sin(a)) for a in ang]
    sites = [(2.0 * r0 * math.cos(a), 2.0 * r0 * math.sin(a)) for a in ang]
    sub = _blob2d(n, cen, 4.5)
    img = sub + _blob2d(n, sites[:1], 3.0, [0.9])
    avg = np.mean([np.rot90(img, k) for k in range(4)], 0)          # the C4 average (90 degree turns of the grid)
    return img, avg, sub, sites


@figure("symrelax-pseudo-c4", pages=("symmetry-relaxation",))
@plotstyle.themed
def symrelax_pseudo_c4(path):
    """A pseudo-C4 particle (a protein bound to one of four subunits) seen from the top: as it is, which a relaxed
    refinement recovers, and its C4 average, which a refinement with C4 imposed makes - the bound protein at a quarter
    of its density on every site (numbers: the bound protein's density at each site over that at its own site)."""
    from matplotlib.patches import Circle
    n = 73                                                          # (odd: the grid's 90 degree turns keep its centre)
    img, avg, sub, sites = _c4_sites(n)
    yy, xx = np.mgrid[0:n, 0:n] - n // 2

    def at(m, c):
        """The bound protein's density at site c: the map minus the subunits alone, weighted about c."""
        w = np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * 2.0 ** 2))
        return float(((m - sub) * w).sum() / w.sum())
    base = at(img, sites[0])
    fig, axs = new(2.9, ncols=2, gridspec_kw=dict(wspace=0.06))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.86, bottom=0.03)
    lim = img.max()
    for ax, m, title in ((axs[0], img, "the particle (C1, as relaxation finds it)"),
                         (axs[1], avg, "its C4 average (C4 imposed)")):
        ax.imshow(m, cmap=plotstyle.GRAY, vmin=0, vmax=lim, origin="lower")
        for c in sites:
            ax.add_patch(Circle((n // 2 + c[0], n // 2 + c[1]), 4.5, fill=False, color=T.series[1], lw=1.0))
            ax.text(n // 2 + 1.36 * c[0], n // 2 + 1.36 * c[1], f"{abs(at(m, c) / base):.2f}", color=T.series[1],
                    fontsize=8, ha="center", va="center")
        ax.set_title(title, fontsize=9)
        plotstyle.image_axes(ax)
    save(fig, path)
def _alternating_helix(bz=96, b=64, apix=2.0, rise_a=6.0, twist_deg=40.0, r_a=26.0):
    """A helix of blobs on a cylinder, one per subunit (rise rise_a, twist twist_deg); every second subunit carries an
    extra blob farther out (a feature that alternates along the helix). (bz, b, b) array, z the helical axis."""
    z, y, x = np.meshgrid(*(np.arange(s, dtype=float) - s // 2 for s in (bz, b, b)), indexing="ij")
    v = np.zeros((bz, b, b))
    nsub = int(bz * apix / rise_a) + 4
    for i in range(-nsub // 2, nsub // 2 + 1):
        phi = math.radians(i * twist_deg)
        zc = i * rise_a / apix
        for rr, s, a in ((r_a, 3.0, 1.0),) + (((r_a + 9.0, 2.2, 0.8),) if i % 2 == 0 else ()):
            cx, cy = rr / apix * math.cos(phi), rr / apix * math.sin(phi)
            v += a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - zc) ** 2) / (2 * (s / apix) ** 2))
    return v


@figure("symrelax-helical-k2", pages=("symmetry-relaxation",))
@plotstyle.themed
def symrelax_helical_k2(path):
    """A helix whose every second subunit carries an extra feature, unrolled: the density on the cylinder through
    the feature (azimuth across, height along the axis) - as it is, with the full screw imposed (rise 6 A, twist 40
    deg: the feature at half its density on every subunit) and with the screw of every second subunit (rise 12 A,
    twist 80 deg: the alternation kept); both celeris.helical.symmetrize_helical."""
    from scipy import ndimage
    from celeris.helical import symmetrize_helical
    apix, r_feat = 2.0, 35.0
    v = _alternating_helix(apix=apix)
    full = symmetrize_helical(v, apix, 6.0, 40.0, z_percentage=0.5)
    sub = symmetrize_helical(v, apix, 12.0, 80.0, z_percentage=0.5)
    bz, b = v.shape[0], v.shape[1]
    phi = np.radians(np.arange(0, 360, 2.0))
    zs = np.arange(int(bz * 0.3), int(bz * 0.7))
    P, Z = np.meshgrid(phi, zs)
    rr = r_feat / apix
    coords = [Z, b // 2 + rr * np.sin(P), b // 2 + rr * np.cos(P)]
    ims = [ndimage.map_coordinates(np.asarray(m, dtype=float), coords, order=1) for m in (v, full, sub)]
    lim = max(float(np.max(m)) for m in ims)
    fig, axs = new(2.7, ncols=3, gridspec_kw=dict(wspace=0.12))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.18)
    ext = (0, 360, zs[0] * apix - bz * apix / 2, zs[-1] * apix - bz * apix / 2)
    for ax, m, title in zip(axs, ims, ("the helix", "full screw (6 Å, 40°)", "every 2nd subunit (12 Å, 80°)")):
        ax.imshow(m, cmap=plotstyle.GRAY, vmin=0, vmax=lim, origin="lower", aspect="auto", extent=ext)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("azimuth (°)", fontsize=8)
        ax.set_xticks([0, 120, 240])
    axs[0].set_ylabel("height (Å)", fontsize=8)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    save(fig, path)
