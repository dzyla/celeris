# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Preprint figure: 2D template matching (tm2d, the TemplateMatch search) of 60S ribosomal subunits on one yeast lamella
image of EMPIAR-11544 - the whole micrograph with every kept pick, and a zoomed region with the template's projected
outline at each pick's pose; colour = the pick's depth about the ice plane fitted to that micrograph's picks.

    python tm_ribosomes.py RUN_DIR MIC_DIR TEMPLATE.mrc OUT.png [--image 111] [--zoom X,Y,W,H] [--apix 1.06]

RUN_DIR: a tm2d search's output, one <stem>.npz per micrograph as scripts/tm2d_audit.py `run` writes it (xy (A), z,
dz, rot / tilt / psi, thr, seconds; every stored candidate - kept = z >= thr, as the TemplateMatch job keeps them).
MIC_DIR: the micrographs <stem>.mrc it searched. TEMPLATE: the map searched (its projections draw the outlines).
--zoom: the zoomed region in A (x0, y0, width, height); default: the densest window of the panel's shape.
Depth: defocus_offset minus the plane tm2d.depth_stats fits to the micrograph's kept picks (dz > 0 = lower in the
ice, nearer the objective lens: red, as the dashboard's TemplateMatch page draws it; dz < 0 higher: blue).
Colours: the light theme of celeris/plotstyle.py (@plotstyle.themed with CELERIS_THEMES=light, as the preprint's
make_figures.py uses it); CPU only (numpy / scipy / matplotlib). Prints one JSON line of the numbers in the caption.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

os.environ["CELERIS_THEMES"] = "light"          # print: the light theme only (set before plotstyle is imported)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mrcfile  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

from celeris import plotstyle  # noqa: E402
from celeris.tm2d import depth_stats  # noqa: E402

W_IN = 7.0                                        # figure width (in), journal page width
PRINT_RC = {                                      # sizes for a printed page (the theme's colours kept), as make_figures.py
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
}


def euler_to_matrix(rot, tilt, psi):
    """RELION Euler angles (deg) -> (3, 3); the same matrix as celeris.abinitio.euler_to_matrix (image = A @ volume)."""
    a, b, g = np.deg2rad([rot, tilt, psi])
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array([[cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
                     [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
                     [sc, ss, cb]])


def fourier_crop(vol, n):
    """The map Fourier-cropped to n^3 (exact downsampling)."""
    N = vol.shape[0]
    F = np.fft.fftshift(np.fft.fftn(vol))
    c, h = N // 2, n // 2
    F = F[c - h:c - h + n, c - h:c - h + n, c - h:c - h + n]
    return np.real(np.fft.ifftn(np.fft.ifftshift(F))).astype(np.float32) * (n / N) ** 3


def projector(vol):
    n = vol.shape[0]
    g = np.arange(n) - n // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)          # image (x, y, z)

    def project(rot, tilt, psi):
        r = euler_to_matrix(rot, tilt, psi).T @ pts                              # volume coordinates = A^T image
        v = map_coordinates(vol, [r[2] + n // 2, r[1] + n // 2, r[0] + n // 2], order=1, cval=0.0)
        return v.reshape(n, n, n).sum(0)                                         # along the beam: (y, x)
    return project


def display(img, b, sigma_a, apix):
    """Binned by b, Gaussian low-pass of sigma_a A, clipped at 0.5 / 99.5 %, 0..1."""
    h, w = img.shape[0] // b * b, img.shape[1] // b * b
    s = img[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
    s = gaussian_filter(s, sigma_a / (b * apix))
    return plotstyle.norm_img(s, 0.5, 99.5)


def densest(xy, size, extent, step=50.0):
    """The window of this size (A) holding the most picks (centres at least half a diameter inside)."""
    best, at = -1, (0.0, 0.0)
    for x0 in np.arange(0, extent[0] - size[0], step):
        for y0 in np.arange(0, extent[1] - size[1], step):
            k = ((xy[:, 0] > x0 + 150) & (xy[:, 0] < x0 + size[0] - 150) & (xy[:, 1] > y0 + 150)
                 & (xy[:, 1] < y0 + size[1] - 150)).sum()
            if k > best:
                best, at = k, (float(x0), float(y0))
    return at


def scalebar(ax, x1, y1, length_a, label):
    """A bar of length_a ending at (x1, y1) (data coordinates, A), its label above."""
    halo = [patheffects.withStroke(linewidth=1.6, foreground=plotstyle.T.ink)]      # legible over picks
    ax.plot([x1 - length_a, x1], [y1, y1], color=plotstyle.T.surface, lw=2.0, solid_capstyle="butt",
            path_effects=[patheffects.Stroke(linewidth=3.0, foreground=plotstyle.T.ink), patheffects.Normal()])
    ax.annotate(label, (x1 - length_a / 2, y1), xytext=(0, 2.5), textcoords="offset points", ha="center",
                va="bottom", color=plotstyle.T.surface, fontsize=7.5, fontweight="bold", path_effects=halo)


def layout(H, Wd):
    """Panel sizes (in): the whole micrograph (wa x ha), the zoom (wb x ha), the colour bar to the right."""
    wa = 3.80
    ha = wa * H / Wd
    wb = W_IN - 0.03 - wa - 0.10 - 0.12 - 0.10 - 0.62
    return wa, wb, ha


def grey(disp):
    """Display values 0..1 into the middle of the grey scale, so outlines near Δz = 0 (light) and the darkest
    colours both stand out."""
    return 0.10 + 0.62 * disp


@plotstyle.themed
def tm_figure(path, mic, apix, xy, z, rel, poses, project, proj_apix, diameter_a, zoom, lim):
    T = plotstyle.T
    plt.rcParams.update(PRINT_RC)
    H, Wd = mic.shape[0] * apix, mic.shape[1] * apix
    wa, wb, ha = layout(H, Wd)
    left, gap, top, bottom = 0.03, 0.10, 0.20, 0.04
    fw, fh = W_IN, ha + top + bottom
    y0 = bottom / fh
    fig = plt.figure(figsize=(fw, fh))
    axa = fig.add_axes([left / fw, y0, wa / fw, ha / fh])
    axb = fig.add_axes([(left + wa + gap) / fw, y0, wb / fw, ha / fh])
    cmap, norm = T.diverging_cmap, matplotlib.colors.Normalize(-lim, lim)

    # a: the whole micrograph, every kept pick as a dot at its centre
    disp = grey(display(mic, 8, 30.0, apix))
    axa.imshow(disp, cmap=plotstyle.GRAY, vmin=0, vmax=1, extent=(0, Wd, H, 0), interpolation="lanczos")
    for (x, y), d in zip(xy, rel):
        axa.add_patch(Circle((x, y), 52.0, lw=0.3, fc=cmap(norm(d)), ec=T.ink))
    axa.add_patch(Rectangle(zoom[:2], zoom[2], zoom[3], fill=False, lw=1.1, ec=T.accent))
    axa.set_xlim(0, Wd)
    axa.set_ylim(H, 0)
    plotstyle.image_axes(axa)
    scalebar(axa, Wd - 150, H - 150, 1000, "100 nm")
    axa.text(0, 1.015, "a", transform=axa.transAxes, fontsize=9, fontweight="bold", va="bottom")

    # b: the zoomed region, each pick drawn as the template's projected outline at its pose
    x0, y0_, w, h = zoom
    b = 2
    i0, i1 = int(y0_ / apix) // b * b, int((y0_ + h) / apix) // b * b
    j0, j1 = int(x0 / apix) // b * b, int((x0 + w) / apix) // b * b
    crop = mic[max(i0 - 200, 0):i1 + 200, max(j0 - 200, 0):j1 + 200]          # a margin for the filter's edges
    oy, ox = max(i0 - 200, 0) * apix, max(j0 - 200, 0) * apix
    dz = grey(display(crop, b, 12.0, apix))
    axb.imshow(dz, cmap=plotstyle.GRAY, vmin=0, vmax=1, interpolation="lanczos",
               extent=(ox, ox + dz.shape[1] * b * apix, oy + dz.shape[0] * b * apix, oy))
    inside = ((xy[:, 0] > x0 - diameter_a) & (xy[:, 0] < x0 + w + diameter_a) & (xy[:, 1] > y0_ - diameter_a)
              & (xy[:, 1] < y0_ + h + diameter_a))
    for i in np.flatnonzero(inside):
        p = gaussian_filter(project(*poses[i]), 2.5)                        # ~10 A: a smooth outline
        n = p.shape[0]
        g = (np.arange(n) - n // 2) * proj_apix
        axb.contour(xy[i, 0] + g, xy[i, 1] + g, p, levels=[0.25 * p.max()], colors=[cmap(norm(rel[i]))],
                    linewidths=1.0)
    axb.set_xlim(x0, x0 + w)
    axb.set_ylim(y0_ + h, y0_)
    plotstyle.image_axes(axb)
    for sp in axb.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(T.accent)
        sp.set_linewidth(1.1)
    scalebar(axb, x0 + w - 0.06 * w, y0_ + h - 0.05 * h, 500, "50 nm")
    axb.text(0, 1.015, "b", transform=axb.transAxes, fontsize=9, fontweight="bold", va="bottom")

    # colour bar: depth about the fitted ice plane, higher in the ice (towards the source) at the top
    cx = left + wa + gap + wb + 0.12
    cax = fig.add_axes([cx / fw, (bottom + 0.15 * ha) / fh, 0.10 / fw, 0.70 * ha / fh])
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cax.invert_yaxis()
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=1.5)
    cb.set_label("Δz about the fitted ice plane (Å)", labelpad=2)
    cax.text(0.5, 1.03, "higher", transform=cax.transAxes, ha="center", va="bottom", fontsize=7, color=T.ink2)
    cax.text(0.5, -0.03, "lower", transform=cax.transAxes, ha="center", va="top", fontsize=7, color=T.ink2)
    fig.savefig(path, dpi=300, facecolor=T.surface)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("mics")
    ap.add_argument("template")
    ap.add_argument("out")
    ap.add_argument("--image", default="111", help="the micrograph: its EMPIAR-11544 image number (stem prefix)")
    ap.add_argument("--zoom", default="", help="x0,y0,w,h in A")
    ap.add_argument("--apix", type=float, default=1.06)
    ap.add_argument("--proj-box", type=int, default=96, help="the template Fourier-cropped to this box for outlines")
    a = ap.parse_args()

    stem = next(f[:-4] for f in sorted(os.listdir(a.run)) if f.startswith(a.image + "_") and f.endswith(".npz"))
    r = np.load(os.path.join(a.run, stem + ".npz"))
    thr = float(r["thr"])
    k = r["z"] >= thr
    xy, z, dz = r["xy"][k], r["z"][k], r["dz"][k]
    poses = np.stack([r["rot"][k], r["tilt"][k], r["psi"][k]], 1)
    ds = depth_stats(xy, dz)
    p = ds["plane"]
    rel = dz - (p[0] * xy[:, 0] + p[1] * xy[:, 1] + p[2])
    lim = float(np.ceil(np.percentile(np.abs(rel), 95) / 100) * 100)

    with mrcfile.open(os.path.join(a.mics, stem + ".mrc"), permissive=True) as f:
        mic = np.asarray(f.data, np.float32)
    with mrcfile.open(a.template, permissive=True) as f:
        vol = np.asarray(f.data, np.float32)
        vapix = float(f.voxel_size.x)
    small = fourier_crop(vol, a.proj_box)
    proj_apix = vapix * vol.shape[0] / a.proj_box
    diameter = 341.7                                              # the search's particle diameter (A)

    H, Wd = mic.shape[0] * a.apix, mic.shape[1] * a.apix
    if a.zoom:
        zoom = tuple(float(v) for v in a.zoom.split(","))
    else:
        wa, wb, ha = layout(H, Wd)
        zh = 0.38 * H
        zw = zh * wb / ha
        zoom = densest(xy, (zw, zh), (Wd, H)) + (zw, zh)
    tmp = a.out + ".tmp.png"
    out = tm_figure(tmp, mic, a.apix, xy, z, rel, poses, projector(small), proj_apix, diameter, zoom, lim)
    shutil.move(out, a.out)
    inz = ((xy[:, 0] >= zoom[0]) & (xy[:, 0] < zoom[0] + zoom[2]) & (xy[:, 1] >= zoom[1]) & (xy[:, 1] < zoom[1] + zoom[3]))
    print(json.dumps(dict(
        data="EMPIAR-11544", image=a.image, micrograph_px=list(mic.shape[::-1]), apix=a.apix, picks=int(k.sum()),
        candidates=int(len(r["z"])), threshold=round(thr, 3), z_range=[round(float(z.min()), 2), round(float(z.max()), 2)],
        z_median=round(float(np.median(z)), 2), depth_rel_5_95_a=[round(float(np.percentile(rel, q)), 0) for q in (5, 95)],
        depth_rel_min_max_a=[round(float(rel.min()), 0), round(float(rel.max()), 0)], colour_limit_a=lim,
        depth_spread_a=ds["depth_spread_a"], ice_tilt_deg=ds["ice_tilt_deg"], dz_median_a=ds["dz_median_a"],
        search_seconds=round(float(r["seconds"]), 1), zoom_a=[round(v) for v in zoom], picks_in_zoom=int(inz.sum()),
        template_box=vol.shape[0], template_apix=vapix, outline_apix=round(proj_apix, 2))))


if __name__ == "__main__":
    main()
