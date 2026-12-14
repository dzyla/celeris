# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Preprint figure tm_ribosomes3d, second layout (2026-11-17 rework): the layout around the path-traced scenes of
tm3d_scene2.py. Changes from tm3d_figure.py: (a) a 50 nm scale bar drawn on the micrograph plane at its projected
position (--scalebar x0,y0,x1,y1 in SCENE.png's pixels, from tm3d_scene2.py's report); (c) larger, with the FSC of
--fsc-job (the reconstruction drawn); (d) compact; one typeface (--font, Celeris Figure Sans: plain zeros).

    python tm3d_figure.py PROJECT REC_JOB UNIT TEMPLATE.mrc SCENE.png REC.png OUT.png --region X0,Y0,W,H --place JOB
        [--font AtkinsonHyperlegibleNext.ttf] [--dpi 450] [--crop-a L,T,R,B]

(a) SCENE.png (tm3d_scene.py: the region's ribosomes at their poses and heights, the micrograph as a plane at the
    fitted ice plane), the full width; --crop-a trims it (shares of its width / height).
(b) The region (--region, A, image coordinates) of micrograph UNIT, drawn with y up as the 3D views show the plane;
    every pick of REC_JOB (a Reconstruct at the TemplateMatch poses: its particles carry the poses) on this
    micrograph as the outline of TEMPLATE projected at its pose (tm_ribosomes.py's projector; RELION Euler angles,
    image = A @ map) in ice cyan.
(c) REC.png (tm3d_scene.py --single: the reconstruction split into 60S / 40S), with REC_JOB's FSC (corrected masked)
    as an inset.
(d) The picks' heights above the plane fitted to this micrograph's pick depths (z = -(defocus - median) of each pick's
    own best defocus plane, as the PlaceMolecules job --place placed them; tm2d.depth_stats),
    a histogram for the micrograph with the region's picks on top, the 5 - 95 % range marked.
Colours: the dashboard's (60S ice cyan #3CCFE0, 40S amber #F2B33D), ink from the light plot theme; Atkinson Hyperlegible
Next when --font is given. CPU only. Prints one JSON line of the numbers for the caption.
"""
import argparse
import json
import os
import sys

os.environ["CELERIS_THEMES"] = "light"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mrcfile  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import celeris as cel  # noqa: E402
from celeris import plotstyle  # noqa: E402
from celeris.project import Project  # noqa: E402
from celeris.tm2d import depth_stats  # noqa: E402
from tm_ribosomes import fourier_crop, projector  # noqa: E402

ICE, ICE_DARK, AMBER = "#3CCFE0", "#0F8E9D", "#F2B33D"
W_IN = 7.0


def trim(path, crop=None, white=246, pad=0.01, offset=False):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg.convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    a = np.asarray(im).copy()
    a[a.min(2) >= white] = 255                      # the renderer's near-white background as the page's white
    im = Image.fromarray(a)
    ys, xs = np.nonzero(a.min(2) < white)
    py, px = int(pad * a.shape[0]), int(pad * a.shape[1])
    box = (max(xs.min() - px, 0), max(ys.min() - py, 0), min(xs.max() + px, a.shape[1]), min(ys.max() + py, a.shape[0]))
    out = np.asarray(im.crop(box))
    return (out, box) if offset else out


def letter(ax, s):
    ax.text(0.0, 1.015, s, transform=ax.transAxes, fontsize=11, va="bottom", ha="left", color=plotstyle.T.ink)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project"); ap.add_argument("rec"); ap.add_argument("unit"); ap.add_argument("template")
    ap.add_argument("scene"); ap.add_argument("recimg"); ap.add_argument("out")
    ap.add_argument("--region", required=True)
    ap.add_argument("--place", required=True, help="the PlaceMolecules job of SCENE.png (its copies' heights)")
    ap.add_argument("--crop-a", default="")
    ap.add_argument("--font", default="")
    ap.add_argument("--dpi", type=int, default=450)
    ap.add_argument("--proj-box", type=int, default=96)
    ap.add_argument("--fsc-job", default="", help="the reconstruction drawn in c (its FSC); default REC_JOB")
    ap.add_argument("--scalebar", default="", help="x0,y0,x1,y1: the 50 nm bar's ends in SCENE.png (px)")
    ap.add_argument("--family", default="Celeris Figure Sans")
    a = ap.parse_args()

    family = ["DejaVu Sans"]
    if a.font and os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        family = [a.family, "DejaVu Sans"]
        bold = a.font.replace(".ttf", "-Bold.ttf")
        if os.path.exists(bold):
            font_manager.fontManager.addfont(bold)
    plotstyle.apply("light")
    T = plotstyle.T
    plt.rcParams.update({"font.family": family, "font.size": 7.5, "axes.linewidth": 0.6, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "axes.labelsize": 7, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": T.ink2,
                         "xtick.color": T.ink2, "ytick.color": T.ink2, "axes.labelcolor": T.ink})
    x0, y0, rw, rh = map(float, a.region.split(","))

    prj = cel.open(a.project)
    rec = prj.job(int(a.rec))
    parts = rec.particles()
    p = parts[parts["stem"] == a.unit]
    # heights from the PlaceMolecules job (each copy's z from its pick's own best defocus plane, placespa), by uid
    from celeris import placemol as pm
    d = next(iter(pm.instances_of(Project(prj.root), a.place, a.unit)["types"].values()))
    ixyz = np.asarray(d["xyz"], np.float64).reshape(-1, 3)
    zof = dict(zip(np.asarray(d["uid"], np.int64).tolist(), ixyz[:, 2]))
    p = p[p["uid"].astype(np.int64).isin(list(zof))].reset_index(drop=True)
    xy = np.c_[p["x_a"] + p["shift_x_a"], p["y_a"] + p["shift_y_a"]].astype(np.float64)
    z = np.array([zof[int(u)] for u in p["uid"]])
    st = depth_stats(xy, -z)
    pl = st["plane"]
    h = z + (pl[0] * xy[:, 0] + pl[1] * xy[:, 1] + pl[2])
    inside = (xy[:, 0] > x0) & (xy[:, 0] < x0 + rw) & (xy[:, 1] > y0) & (xy[:, 1] < y0 + rh)

    m = p.iloc[0]
    with mrcfile.open(prj.root + "/" + m["mic_path"] if not os.path.isabs(m["mic_path"]) else m["mic_path"],
                      permissive=True) as f:
        mic = np.asarray(f.data, np.float32).squeeze()
    apix = float(m["mic_apix"])
    with mrcfile.open(a.template, permissive=True) as f:
        tv = np.asarray(f.data, np.float32)
        tapix = float(f.voxel_size.x)
    small = fourier_crop(tv, a.proj_box)
    papix = tapix * tv.shape[0] / a.proj_box
    project = projector(small)

    frec = prj.job(int(a.fsc_job)) if a.fsc_job else rec
    fsc = frec.fsc()
    cv = fsc.curves

    scene, sbox = trim(a.scene, [float(v) for v in a.crop_a.split(",")] if a.crop_a else None, pad=0.02, offset=True)
    recim = trim(a.recimg, pad=0.04)
    # ---- layout (in)
    left, right, top, bottom = 0.03, 0.03, 0.24, 0.42
    wa = W_IN - left - right
    ha = wa * scene.shape[0] / scene.shape[1]
    hb = 2.7
    gap_ab = 0.30
    fh = top + ha + gap_ab + hb + bottom
    fig = plt.figure(figsize=(W_IN, fh), facecolor="white")
    Y = lambda yy: yy / fh          # noqa: E731
    axa = fig.add_axes([left / W_IN, Y(bottom + hb + gap_ab), wa / W_IN, Y(ha)])
    axa.imshow(scene, interpolation="lanczos")
    plotstyle.image_axes(axa)
    letter(axa, "a")
    if a.scalebar:
        x0b, y0b, x1b, y1b = map(float, a.scalebar.split(","))
        ox, oy = sbox[0], sbox[1]
        if a.crop_a:
            cw = [float(v) for v in a.crop_a.split(",")]
            ox += cw[0] * Image.open(a.scene).width; oy += cw[1] * Image.open(a.scene).height
        hal = [patheffects.withStroke(linewidth=1.6, foreground=T.ink)]
        axa.plot([x0b - ox, x1b - ox], [y0b - oy, y1b - oy], color="white", lw=2.2, solid_capstyle="butt",
                 path_effects=[patheffects.Stroke(linewidth=3.2, foreground=T.ink), patheffects.Normal()])
        axa.annotate("50 nm", xy=((x0b + x1b) / 2 - ox, y0b - oy), xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.5, color="white", path_effects=hal, annotation_clip=False, zorder=10)
        axa.set_xlim(-0.5, scene.shape[1] - 0.5); axa.set_ylim(scene.shape[0] - 0.5, -0.5)

    # (b) the region with the template's outline at each pick's pose
    wb = hb * rw / rh
    axb = fig.add_axes([left / W_IN, Y(bottom), wb / W_IN, Y(hb)])
    b = 2
    i0, i1 = max(int(y0 / apix) - 150, 0), int((y0 + rh) / apix) + 150
    j0, j1 = max(int(x0 / apix) - 150, 0), int((x0 + rw) / apix) + 150
    crop = mic[i0:i1, j0:j1]
    crop = crop[:crop.shape[0] // b * b, :crop.shape[1] // b * b]
    s = gaussian_filter(crop.reshape(crop.shape[0] // b, b, crop.shape[1] // b, b).mean((1, 3)), 12.0 / (b * apix))
    s = 0.12 + 0.76 * plotstyle.norm_img(s, 0.5, 99.5)
    axb.imshow(s, cmap=plotstyle.GRAY, vmin=0, vmax=1, origin="lower", interpolation="lanczos",
               extent=(j0 * apix, (j0 + s.shape[1] * b) * apix, i0 * apix, (i0 + s.shape[0] * b) * apix))
    g = (np.arange(a.proj_box) - a.proj_box // 2) * papix
    near = (xy[:, 0] > x0 - 300) & (xy[:, 0] < x0 + rw + 300) & (xy[:, 1] > y0 - 300) & (xy[:, 1] < y0 + rh + 300)
    for k in np.flatnonzero(near):
        r = p.iloc[k]
        pr = gaussian_filter(project(float(r["rot"]), float(r["tilt"]), float(r["psi"])), 2.0)
        axb.contour(xy[k, 0] + g, xy[k, 1] + g, pr, levels=[0.25 * pr.max()], colors=[ICE], linewidths=0.9)
    axb.set_xlim(x0, x0 + rw)
    axb.set_ylim(y0, y0 + rh)
    plotstyle.image_axes(axb)
    halo = [patheffects.withStroke(linewidth=1.6, foreground=T.ink)]
    L = 500.0
    bx, by = x0 + rw - 120, y0 + 140
    axb.plot([bx - L, bx], [by, by], color="white", lw=2.0, solid_capstyle="butt",
             path_effects=[patheffects.Stroke(linewidth=3.0, foreground=T.ink), patheffects.Normal()])
    axb.text(bx - L / 2, by + 60, "50 nm", ha="center", va="bottom", color="white", fontsize=7, path_effects=halo)
    letter(axb, "b")

    # (c) the reconstruction from the TemplateMatch poses; its FSC below (a full-size plot, the fonts of d)
    gap = 0.25
    xc = left + wb + gap
    wc = 2.2
    hf = 1.02                                          # the FSC plot's height
    hm = hb - hf - 0.45
    axc = fig.add_axes([(xc + 0.2) / W_IN, Y(bottom + hf + 0.45), (wc - 0.2) / W_IN, Y(hm)])
    axc.imshow(recim, interpolation="lanczos")
    plotstyle.image_axes(axc)
    axc.set_anchor("C")
    letter(axc, "c")
    axc.texts[-1].set_position((-0.08, 1.015))
    # subunit labels beside the map (data coordinates: right of the image, at the height of each subunit)
    hh, ww = recim.shape[:2]
    axc.text(ww * 1.04, hh * 0.25, "60S", color=ICE_DARK, fontsize=7.5, ha="left", va="center", clip_on=False)
    axc.text(ww * 1.04, hh * 0.72, "40S", color="#B07A12", fontsize=7.5, ha="left", va="center", clip_on=False)
    ins = fig.add_axes([(xc + 0.42) / W_IN, Y(bottom), (wc - 0.45) / W_IN, Y(hf)])
    fr = cv["frequency_inv_a"].to_numpy()
    ins.plot(fr, cv["corrected"].to_numpy(), color=ICE_DARK, lw=1.2)
    ins.axhline(0.143, color=T.ink3, lw=0.6, ls=(0, (2, 2)))
    ins.text(1 / 3.5, 0.143 + 0.03, "0.143", ha="right", va="bottom", fontsize=6.5, color=T.ink2)
    ins.axvline(1 / fsc.resolution_a, color=AMBER, lw=1.0)
    ins.set_xlim(0, 1 / 3.5)
    ins.set_ylim(-0.05, 1.05)
    ins.set_xticks([1 / 20, 1 / 10, 1 / 6, 1 / 5, 1 / 4])
    ins.set_xticklabels(["20", "10", "6", "5", "4"])
    ins.set_yticks([0, 0.5, 1])
    ins.set_yticklabels(["0", "0.5", "1"])
    ins.set_xlabel("resolution (Å)")
    ins.set_ylabel("FSC")
    ins.text(1 / fsc.resolution_a - 0.004, 0.97, f"{fsc.resolution_a:.2f} Å", ha="right", va="top", fontsize=7,
             color=T.ink)
    ins.set_facecolor("white")

    # (d) heights above the fitted ice plane
    xd = xc + wc + 0.55
    wd = W_IN - right - xd
    axd = fig.add_axes([xd / W_IN, Y(bottom), wd / W_IN, Y(hb)])
    lo, hi = np.percentile(h, [5, 95])
    bins = np.arange(-1300, 1301, 100)
    axd.hist(h, bins=bins, orientation="horizontal", color="#C9EEF3", edgecolor="white", lw=0.4,
             label=f"image ({len(h)})")
    axd.hist(h[inside], bins=bins, orientation="horizontal", color=ICE, edgecolor="white", lw=0.4,
             label=f"region in a, b ({int(inside.sum())})")
    for v in (lo, hi):
        axd.axhline(v, color=AMBER, lw=1.0)
    axd.set_xlim(0, 44)                               # room right of the bars for the 5-95 % arrow and its label
    axd.annotate("", xy=(0.93, (hi + 1300) / 2600), xytext=(0.93, (lo + 1300) / 2600), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="<->", color=T.ink, lw=0.7, shrinkA=0, shrinkB=0))
    axd.text(0.86, (hi + lo + 2600) / 5200, f"{hi - lo:,.0f} Å (5–95 %)", transform=axd.transAxes, ha="right", va="center", rotation=90,
             fontsize=6.5, color=T.ink, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    axd.set_ylim(-1300, 1300)
    axd.set_ylabel("height above ice plane (Å)")
    axd.set_xlabel("picks")
    axd.set_facecolor("white")
    axd.legend(loc="upper right", fontsize=6, frameon=False, handlelength=1.0, borderaxespad=0.1)
    letter(axd, "d")
    axd.texts[-1].set_position((-0.55, 1.015))
    fig.savefig(a.out, dpi=a.dpi, facecolor="white")
    print(json.dumps(dict(unit=a.unit, picks=int(len(h)), region_picks=int(inside.sum()), ice_tilt_deg=st.get("ice_tilt_deg"),
                          height_5_95=[round(float(lo)), round(float(hi))], thickness_5_95=round(float(hi - lo)),
                          height_min_max=[round(float(h.min())), round(float(h.max()))],
                          region_height_5_95=[round(float(np.percentile(h[inside], 5))),
                                              round(float(np.percentile(h[inside], 95)))],
                          fsc_a=fsc.resolution_a, fsc_job=frec.name, size_px=list(Image.open(a.out).size))))


if __name__ == "__main__":
    main()
