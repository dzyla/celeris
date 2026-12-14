# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Projections ("Generate projections"): 2D projections of a map at chosen orientations - templates for picking, views
to look at, references where 2D class averages are taken, or RELION-readable images with their angles for other
programs.

Orientations (RELION Euler angles, image = A @ volume as every Celeris 3D job; abinitio.euler_to_matrix):
    even   viewing directions about step_deg apart (a Fibonacci sphere, abinitio.sphere_directions) kept in one
           asymmetric unit of the point group `sym`: the directions d whose orbit {S d} has d nearest a reference
           direction p0 (the Dirichlet cell of p0 - exactly 1 / |G| of the sphere for every Cn / Dn / T / O / I), each
           at psi 0 or at psi_step_deg steps; hemisphere = also leave out the views that are mirror images of others
           (d and -d), half of them again
    views  the six axis views: top (+z), bottom (-z), +x, -x, +y, -y
    list   rot / tilt / psi triples typed, or read from a .star (rlnAngleRot / Tilt / Psi) or .csv file
The direction of A is its third row, (sin tilt cos rot, sin tilt sin rot, cos tilt); a projection at A and at A S^T
(S a symmetry operator) are the same image of a symmetric map, and its direction moves to S d.

Projection: the map (or map x mask, or map x (1 - mask), the soft mask as it is) resampled exactly to the output
grid (jobs.map_to_box), its spectrum on a 2x padded grid with the gridding correction (abinitio.Volume, the
projector of the 3D jobs; without it for orientations whose slice lies on the grid's nodes: on_grid), central slices
batched on the GPU (batches from engine.gpu_free; project_map is also cel.projections), then per image: low-pass
(a raised-cosine edge from 0.85 to 1.15 / lowpass_a), CTF (optional, api.ctf), normalisation inside the inscribed
circle (optional), inversion (optional: dark protein). Projections are linear in the map: inside + outside = the
unmasked projection (normalize off).

Outputs: projections.mrcs (float32 stack, written as it is made), projections.star (RELION: optics + particles with
rlnImageName, rlnAngleRot / Tilt / Psi, origins 0, CTF columns when ctf is on; readable by sources.RelionSource),
projections.json (angles and labels for the page, web/projections.js), projections.png (a gallery) and sampling.png
(the directions with their symmetry copies), and the page's thumbnail atlas in data/NNN/ (made again on demand,
volproj_api.py). A Pick job takes the job as its templates (pipeline.pick_templates -> template_images: white
protein, so an inverted job is turned back; CTF-modulated projections are refused there).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from .jobspec import params_of, settings_of, warn_mark
from .plotstyle import themed
from .project import Job, Project, logged
from . import pathmap

MODES = ("even", "views", "list")
MASK_MODES = ("none", "inside", "outside")
MAX_PROJECTIONS = 100_000           # a job's projections at most (step 1 deg with psi steps runs into millions)
TILE = 80                           # thumbnail size (px) of the page's atlas
PER_PAGE = 1024                     # thumbnails per atlas image (32 x 32)
VIEWS = (("top (+z)", 0.0, 0.0), ("bottom (-z)", 0.0, 180.0), ("+x", 0.0, 90.0), ("-x", 180.0, 90.0),
         ("+y", 90.0, 90.0), ("-y", 270.0, 90.0))      # (label, rot, tilt); psi 0


@dataclass
class ProjectionsSettings:
    mode: str = "even"              # even (viewing directions spread evenly over the asymmetric unit of sym), views
                                    # (the six axis views: top, bottom, +-x, +-y) or list (the angles given in angles)
    step_deg: float = 15.0          # even: angle between neighbouring directions (deg); 5: ~1,650 directions over the
                                    # whole sphere (C1), 15: ~180
    psi_step_deg: float = 0.0       # even: in-plane angles 0, step, 2 step ... below 360 at every direction; 0: one
                                    # (psi 0)
    sym: str = ""                   # point group whose asymmetric unit is sampled (C1, Cn, Dn, T, O, I); empty: the map
                                    # job's own symmetry (C1 when it has none)
    hemisphere: bool = False        # even: also leave out the directions whose projection is the mirror image of
                                    # another's (d and -d: half the directions); off for templates matched without
                                    # mirroring
    angles: str = ""                # list: rot tilt psi triples (deg, RELION convention) separated by ";" or new lines
                                    # ("0 90 0; 90 90 0"), or a .star (rlnAngleRot / Tilt / Psi) or .csv (columns rot,
                                    # tilt, psi) file, absolute or relative to the project
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    mask_mode: str = "none"         # none (the whole map), inside (map x mask: what is inside the mask) or outside
                                    # (map x (1 - mask): what is outside it); the soft mask as it is
    lowpass_a: float = 0.0          # low-pass the projections to this resolution (A; raised-cosine edge); 0: none
    box_px: int = 0                 # box of the projections (px); 0: the map's (or its field of view at a new apix)
    apix: float = 0.0               # pixel size of the projections (A); 0: the map's; the map is resampled exactly
                                    # (Fourier crop / pad)
    normalize: bool = False         # each projection zero mean, unit standard deviation inside the inscribed circle;
                                    # off: plain line integrals (inside + outside add up to the whole map's)
    invert: bool = False            # dark protein (negated), as particles in a micrograph; off: white protein (what
                                    # Pick templates and 2D class averages are)
    ctf: bool = False               # multiply each projection by a CTF (the settings below), as for templates matched
                                    # against unflipped images
    defocus_um: float = 1.5         # ctf: defocus (um, positive = underfocus)
    kv: float = 300.0               # ctf: voltage (kV)
    cs: float = 2.7                 # ctf: spherical aberration (mm)
    amp_contrast: float = 0.1       # ctf: amplitude contrast


# ------------------------------------------------------------------------------------------------- orientations
def _reference_direction(sym: str, ops: np.ndarray) -> np.ndarray:
    """p0 of the asymmetric unit (its Dirichlet cell): moved by no operator but the identity (on no rotation axis and,
    with mirror views counted, on no mirror plane). Cn: at rot 180 / n, so the unit is the wedge 0 <= rot <= 360 / n;
    Dn: a third of the way into that wedge (rot 180 / n lies on a mirror plane of D2, D4, ...)."""
    s = sym.upper()
    if s[0] in "CD" and s[1:].isdigit():
        n = int(s[1:])
        rot, tilt = 180.0 / n, 60.0
    else:
        rot, tilt = 25.3, 21.7
    for k in range(50):                      # (a generic point: the first try for every group here)
        p = direction(rot + 0.731 * k, tilt + 0.377 * k)
        if int((np.abs(ops @ p - p).max(1) < 1e-6).sum()) == 1:
            return p
    raise RuntimeError(f"{sym}: no reference direction off every axis")


def direction(rot, tilt) -> np.ndarray:
    """Viewing directions (n, 3) of RELION (rot, tilt) in degrees: the third row of A."""
    r, t = np.radians(np.asarray(rot, np.float64)), np.radians(np.asarray(tilt, np.float64))
    return np.stack([np.sin(t) * np.cos(r), np.sin(t) * np.sin(r), np.cos(t)], -1)


def direction_ops(sym: str, hemisphere: bool = False) -> np.ndarray:
    """The operators that make two viewing directions equivalent: the point group's rotations, with -1 x each when
    mirror images count as the same view (hemisphere)."""
    from .abinitio import symmetry_ops
    ops = symmetry_ops(sym or "C1").double().numpy()
    return np.concatenate([ops, -ops]) if hemisphere else ops


def in_asymmetric_unit(d: np.ndarray, sym: str, hemisphere: bool = False) -> np.ndarray:
    """Which directions d (n, 3) lie in the asymmetric unit: d is the member of its orbit {S d} nearest p0."""
    ops = direction_ops(sym, hemisphere)
    if len(ops) == 1:
        return np.ones(len(d), bool)
    p0 = _reference_direction(sym or "C1", ops)
    own = d @ p0
    best = np.einsum("sij,nj,i->ns", ops, d, p0).max(1)
    return own >= best - 1e-9


def asu_directions(step_deg: float, sym: str = "C1", hemisphere: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(rot, tilt) in degrees of the even grid's directions in the asymmetric unit, sorted by tilt then rot."""
    from .abinitio import sphere_directions
    if not step_deg > 0:
        raise ValueError("step_deg must be > 0")
    rot, tilt = (x.double().numpy() for x in sphere_directions(float(step_deg)))
    keep = in_asymmetric_unit(direction(rot, tilt), sym, hemisphere)
    rot, tilt = rot[keep] % 360.0, tilt[keep]
    keep = _thin_boundary(direction(rot, tilt), sym, hemisphere, 0.4 * float(step_deg))   # 0.5: gaps of 1.1 steps (I)
    rot, tilt = rot[keep], tilt[keep]
    o = np.lexsort((rot, np.round(tilt, 6)))
    return rot[o], tilt[o]


def _thin_boundary(d: np.ndarray, sym: str, hemisphere: bool, min_deg: float) -> np.ndarray:
    """Which directions to keep so that none lies within min_deg of a symmetry copy of another: the grid is not
    symmetric, so along the unit's edges a direction and a copy of one across the edge can nearly coincide (2-13 % of
    them at 15 deg). Those nearest p0 are kept first."""
    from scipy.spatial import cKDTree
    ops = direction_ops(sym, hemisphere)
    keep = np.ones(len(d), bool)
    if len(ops) == 1 or len(d) < 2:
        return keep
    copies = np.einsum("sij,nj->sni", ops, d).reshape(-1, 3)
    owner = np.tile(np.arange(len(d)), len(ops))
    r = 2 * math.sin(math.radians(min_deg) / 2)                  # chord of min_deg
    pairs = cKDTree(copies).query_ball_point(d, r)
    order = np.argsort(-(d @ _reference_direction(sym or "C1", ops)))
    rank = np.empty(len(d), int)
    rank[order] = np.arange(len(d))
    for n in order:
        near = {int(owner[k]) for k in pairs[n]} - {int(n)}
        if any(keep[m] and rank[m] < rank[n] for m in near):
            keep[n] = False
    return keep


def parse_angles(text: str, root: str = "") -> np.ndarray:
    """(n, 3) rot, tilt, psi from typed triples or a .star / .csv file (see ProjectionsSettings.angles)."""
    t = str(text or "").strip()
    if not t:
        raise ValueError("mode list: give the angles (rot tilt psi triples, or a .star / .csv file)")
    if t.lower().endswith((".star", ".csv")):
        path = t if not root else pathmap.join(root, t)
        if not os.path.exists(path):
            raise ValueError(f"angles file {t} not found")
        if path.lower().endswith(".star"):
            from .star import read_star
            for df in read_star(path).values():
                if "rlnAngleTilt" in df:
                    cols = [df[c].to_numpy(np.float64) if c in df else np.zeros(len(df))
                            for c in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")]
                    return np.stack(cols, 1)
            raise ValueError(f"{t}: no table with rlnAngleTilt")
        import pandas as pd
        df = pd.read_csv(path, sep=None, engine="python")
        low = {str(c).strip().lower(): c for c in df.columns}
        names = [low.get(k) or low.get("rlnangle" + k) for k in ("rot", "tilt", "psi")]
        if all(n is not None for n in names[:2]):
            return np.stack([df[n].to_numpy(np.float64) if n is not None else np.zeros(len(df)) for n in names], 1)
        df = pd.read_csv(path, sep=None, engine="python", header=None)       # no header: the first three columns
        a = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").to_numpy(np.float64)
        if a.shape[1] < 2:
            raise ValueError(f"{t}: needs columns rot, tilt (and psi)")
        return np.concatenate([a[:, :3], np.zeros((len(a), max(0, 3 - a.shape[1])))], 1)
    rows = []
    for part in t.replace("\n", ";").split(";"):
        v = [float(x) for x in part.replace(",", " ").split()]
        if not v:
            continue
        if len(v) not in (2, 3):
            raise ValueError(f"angles: {part.strip()!r} is not 'rot tilt psi'")
        rows.append(v + [0.0] * (3 - len(v)))
    if not rows:
        raise ValueError("angles: no rot tilt psi triple found")
    return np.array(rows, np.float64)


def orientations(s: ProjectionsSettings, sym: str = "C1", root: str = "") -> tuple[np.ndarray, list | None]:
    """The job's orientations: (n, 3) rot, tilt, psi (deg) and labels (views mode) or None."""
    mode = (s.mode or "even").strip().lower()
    if mode == "views":
        return np.array([[r, t, 0.0] for _, r, t in VIEWS]), [v[0] for v in VIEWS]
    if mode == "list":
        return parse_angles(s.angles, root), None
    if mode != "even":
        raise ValueError(f"mode {s.mode!r}: one of {MODES}")
    rot, tilt = asu_directions(s.step_deg, sym, s.hemisphere)
    psis = np.arange(0.0, 360.0 - 1e-6, float(s.psi_step_deg)) if s.psi_step_deg > 0 else np.zeros(1)
    n = len(rot) * len(psis)
    if n > MAX_PROJECTIONS:
        raise ValueError(f"{n:,} projections (> {MAX_PROJECTIONS:,}): a coarser step_deg / psi_step_deg")
    a = np.stack([np.repeat(rot, len(psis)), np.repeat(tilt, len(psis)), np.tile(psis, len(rot))], 1)
    return a, None


# ------------------------------------------------------------------------------------------------- projection
def _filters(b: int, apix: float, lowpass_a: float, ctf: dict | None, dev) -> torch.Tensor | None:
    """The per-image filter on the rfft2 half plane (b, b//2+1): low-pass x CTF, or None."""
    from .engine import freqs
    f = None
    if lowpass_a and lowpass_a > 0:
        fy, fx = freqs(b, dev)
        k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (b * apix)            # 1/A
        lo, hi = 0.85 / lowpass_a, 1.15 / lowpass_a
        f = torch.clamp((hi - k) / (hi - lo), 0, 1)
        f = 0.5 - 0.5 * torch.cos(math.pi * f)
    if ctf:
        from .api import ctf as ctf_fn
        c = torch.as_tensor(ctf_fn(b, apix, half=True, **ctf), device=dev)
        f = c if f is None else f * c
    return f


def _pad_for(b: int, dev) -> int:
    """2 (the 3D jobs' projector) when its spectrum and the transform's temporaries fit, else 1."""
    from . import gpu
    from .engine import gpu_free
    need = 120 * b ** 3
    if gpu.is_gpu(dev):
        return 2 if need < 0.8 * gpu_free(dev) else 1
    return 2 if b <= 320 else 1


def on_grid(A) -> np.ndarray:
    """Which orientations (k, 3, 3) are signed permutations (the axis views, psi steps of 90 deg): their central slices
    fall on the padded grid's nodes, so trilinear sampling is exact and the gridding correction would only add its own
    error (Gaussian blobs, box 64 / 128: 3-6 % rms with it, 0 without; oblique views 1.8-2.6 % with it, 3-5 % without)."""
    a = np.abs(np.asarray(A, np.float64))
    return (np.minimum(a, np.abs(a - 1)).max((1, 2)) < 1e-6) & (np.round(a).sum(1) == 1).all(1)


def project_map(vol, angles, apix: float, lowpass_a: float = 0.0, ctf: dict | None = None, normalize: bool = False,
                invert: bool = False, shifts_a=None, out=None, dev=None, log=None) -> np.ndarray:
    """Projections (k, b, b) of a map (b^3, centre at voxel b // 2) at RELION Euler angles (k, 3) deg or rotation
    matrices (k, 3, 3): central slices of abinitio.Volume (pad 2 when it fits, else 1), gridding-corrected except at
    orientations on the grid (on_grid), batched from engine.gpu_free. The one projector of the Projections job and of
    cel.projections (api.projections). shifts_a (k, 2): x, y shift of each image (A; the particle centre at +shift).
    ctf: api.ctf() arguments (defocus_u, ...). out: an array (k, b, b) to fill (e.g. an mrcfile memory map); returned."""
    from . import gpu
    from .abinitio import Volume, euler_to_matrix
    from .engine import freqs, gpu_free
    if dev is None:
        dev = gpu.default() if gpu.available() else "cpu"
    v = torch.as_tensor(np.asarray(vol, np.float32)) if not torch.is_tensor(vol) else vol.detach().float()
    b = int(v.shape[0])
    a = np.asarray(angles, np.float64)
    if a.ndim == 3:
        A_all = torch.as_tensor(a, dtype=torch.float32)
    else:
        a = a.reshape(-1, 3)
        A_all = euler_to_matrix(*(torch.as_tensor(a[:, i]) for i in range(3))).float()
    k = len(A_all)
    sh = None if shifts_a is None else torch.as_tensor(np.asarray(shifts_a, np.float32).reshape(-1, 2) / float(apix))
    if sh is not None and len(sh) == 1 and k > 1:
        sh = sh.expand(k, 2)
    if out is None:
        out = np.empty((k, b, b), np.float32)
    pad = _pad_for(b, dev)
    filt = _filters(b, apix, lowpass_a, ctf, dev)
    yy, xx = torch.meshgrid(torch.arange(b, device=dev) - b // 2, torch.arange(b, device=dev) - b // 2, indexing="ij")
    circ = ((yy ** 2 + xx ** 2) <= (b / 2) ** 2).float()
    nc = float(circ.sum())
    per = 48 * b * (b // 2 + 1) + 24 * b * b          # bytes per image in flight (spectrum, image, temporaries)
    fy, fx = freqs(b, dev) if sh is not None else (None, None)
    grid = on_grid(A_all.numpy())
    done = 0
    for gc in (False, True):                          # the on-grid views first, then the rest (one spectrum at a time)
        idx = np.flatnonzero(grid != gc)
        if not len(idx):
            continue
        V = Volume(b, dev, pad=pad, grid_correct=gc)
        V.set_real(v.to(dev))
        if gpu.is_gpu(dev):
            batch = int(np.clip(0.5 * gpu_free(dev) // per, 1, 4096))
        else:
            batch = int(np.clip(2e9 // per, 1, 1024))
        for i in range(0, len(idx), batch):
            sel = idx[i:i + batch]
            P = V.project(A_all[sel].to(dev))
            if filt is not None:
                P = P * filt[None]
            if sh is not None:                              # (api.projections' convention: +x moves the content right)
                t = sh[sel].to(dev)
                P = P * torch.exp(-2j * math.pi / b * (fx[None, None, :] * t[:, 0, None, None]
                                                       + fy[None, :, None] * t[:, 1, None, None]))
            img = torch.fft.irfft2(P, s=(b, b), norm="forward")
            del P
            if normalize:
                mu = (img * circ).sum((1, 2), keepdim=True) / nc
                sd = torch.sqrt((((img - mu) * circ) ** 2).sum((1, 2), keepdim=True) / nc).clamp_min(1e-12)
                img = (img - mu) / sd
            if invert:
                img = -img
            img = img.cpu().numpy()
            if sel[-1] - sel[0] == len(sel) - 1:            # (a contiguous run: one slice of a memory map)
                out[sel[0]:sel[-1] + 1] = img
            else:
                out[sel] = img
            done += len(sel)
            if log and k > batch and (i // batch) % 10 == 0:
                log(f"[proj] {done:,} / {k:,}")
        del V
    return out


# ------------------------------------------------------------------------------------------------- figures
@themed
def gallery_figure(path: str, imgs: np.ndarray, angles: np.ndarray, labels, title_: str, sub: str = ""):
    """Up to 40 of the projections (evenly through the set) with their angles."""
    import matplotlib.pyplot as plt
    from .plotstyle import GRAY, T, image_axes, norm_img, title
    n = len(imgs)
    cols = min(8, max(1, n))
    rows = (n + cols - 1) // cols
    W = 10.5
    cell = W / cols
    H = rows * (cell + 0.32) + 0.85
    fig, axs = plt.subplots(rows, cols, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.85 / H, bottom=0.01, wspace=0.05, hspace=0.32)
    for i, ax in enumerate(axs.flat):
        image_axes(ax)
        if i >= n:
            ax.set_visible(False)
            continue
        ax.imshow(norm_img(imgs[i]), cmap=GRAY)
        r, t, p = angles[i]
        cap = labels[i] if labels else f"{r:.0f}° / {t:.0f}° / {p:.0f}°"
        ax.set_title(cap, fontsize=7.5, color=T.ink2, fontweight="normal", loc="center")
    title(fig, "Projections", (sub + " · " if sub else "") + "rot / tilt / psi under each")
    fig.savefig(path)
    plt.close(fig)


@themed
def sampling_figure(path: str, angles: np.ndarray, sym: str, hemisphere: bool, title_: str, sub: str = ""):
    """The projections' viewing directions (rot vs tilt) with their symmetry copies (the rest of the sphere they
    stand for)."""
    import matplotlib.pyplot as plt
    from .plotstyle import T, grid_y, note, title
    d = np.unique(np.round(angles[:, :2], 4), axis=0)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    fig.subplots_adjust(left=0.09, right=0.98, top=1 - 0.85 / 4.4, bottom=0.13)
    ops = direction_ops(sym, hemisphere)
    if len(ops) > 1:
        dv = direction(d[:, 0], d[:, 1])
        c = np.einsum("sij,nj->sni", ops[1:], dv).reshape(-1, 3)
        if len(c) > 20000:
            c = c[np.random.default_rng(0).choice(len(c), 20000, replace=False)]
        ax.scatter(np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360, np.degrees(np.arccos(np.clip(c[:, 2], -1, 1))),
                   s=4, color=T.ink3, alpha=0.5, lw=0, label="symmetry copies" if not hemisphere else
                   "symmetry / mirror copies")
    ax.scatter(d[:, 0] % 360, d[:, 1], s=9, color=T.series[0], lw=0, label="projected")
    ax.set_xlim(0, 360)
    ax.set_ylim(180, 0)
    ax.set_xticks(range(0, 361, 45))
    ax.set_yticks(range(0, 181, 30))
    ax.set_xlabel("rot (°)")
    ax.set_ylabel("tilt (°)")
    grid_y(ax)
    note(ax, f"{len(d):,} directions · {sym}" + (" · mirrors left out" if hemisphere else ""), "lower right")
    if len(ops) > 1:
        ax.legend(loc="upper right", markerscale=2)
    title(fig, "Viewing directions", sub)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- the job
def projections_job(project: Project, map_in, mask, s: ProjectionsSettings = None, label: str = "") -> Job:
    """A Generate projections job: map_in (any job holding a map, or "job:class"), mask (optional: any job holding a
    mask, or an .mrc path) for mask_mode inside / outside."""
    from .jobinputs import need, parse_ref
    s = s or ProjectionsSettings()
    mode, mm = (s.mode or "even").strip().lower(), (s.mask_mode or "none").strip().lower()
    if mode not in MODES:
        raise ValueError(f"mode {s.mode!r}: one of {MODES}")
    if mm not in MASK_MODES:
        raise ValueError(f"mask_mode {s.mask_mode!r}: one of {MASK_MODES}")
    if map_in in (None, "", 0):
        raise ValueError("Generate projections: choose the map")
    if s.sym:
        from .abinitio import symmetry_ops
        symmetry_ops(s.sym)
    if mode == "list":
        parse_angles(s.angles, str(project.root))
    elif mode == "even" and not s.step_deg > 0:
        raise ValueError("step_deg must be > 0")
    if s.box_px < 0 or s.apix < 0:
        raise ValueError("box_px and apix: 0 (the map's) or > 0")
    mj = need(project, map_in, who="Generate projections")
    k = parse_ref(map_in)[1]
    params = dict(params_of(s), mode=mode, mask_mode=mm, sym=str(s.sym or "").upper(), map=mj.id,
                  cls=int(k or s.cls or 0))
    ins = [mj]
    if mask not in (None, "", 0):
        if str(mask).endswith(".mrc"):
            params["mask"] = str(mask)
        else:
            kj = need(project, mask, kinds=("mask",), who="Generate projections")
            params["mask"] = kj.id
            if kj.id != mj.id:
                ins.append(kj)
    elif mm != "none":
        raise ValueError(f"mask_mode {mm}: choose a mask")
    tag = {"even": f"{s.step_deg:g}deg", "views": "views", "list": "list"}[mode]
    label = label or f"{tag}{'' if mm == 'none' else '_' + mm}{'_' + params['sym'] if params['sym'] else ''}"
    return project.new_job("Projections", params, ins, label)


def _write_stack_start(path: str, n: int, b: int):
    import mrcfile
    tmp = path + f".tmp{os.getpid()}.mrcs"
    m = mrcfile.new_mmap(tmp, shape=(n, b, b), mrc_mode=2, overwrite=True)
    m.set_image_stack()
    return m, tmp


def write_star(project: Project, job: Job, stack: str, angles: np.ndarray, b: int, apix: float, s: ProjectionsSettings,
               labels=None) -> str:
    """projections.star: RELION optics + particles (rlnImageName relative to the project, angles, origins 0, CTF columns
    when the projections carry a CTF)."""
    import pandas as pd
    from .star import write_star as ws
    rel = pathmap.rel(stack, project.root)
    n = len(angles)
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnImagePixelSize=[apix],
                               rlnImageSize=[b], rlnImageDimensionality=[2], rlnVoltage=[s.kv],
                               rlnSphericalAberration=[s.cs], rlnAmplitudeContrast=[s.amp_contrast]))
    parts = dict(rlnImageName=[f"{i + 1:06d}@{rel}" for i in range(n)],
                 rlnAngleRot=np.round(angles[:, 0], 4), rlnAngleTilt=np.round(angles[:, 1], 4),
                 rlnAnglePsi=np.round(angles[:, 2], 4), rlnOriginXAngst=np.zeros(n), rlnOriginYAngst=np.zeros(n),
                 rlnOpticsGroup=np.ones(n, int))
    if s.ctf:
        df = float(s.defocus_um) * 1e4
        parts.update(rlnDefocusU=np.full(n, df), rlnDefocusV=np.full(n, df), rlnDefocusAngle=np.zeros(n))
    p = job.out("projections.star")
    ws(p, dict(optics=optics, particles=pd.DataFrame(parts)))
    return p


def atlas_dir(job: Job) -> str:
    return os.path.join(job.data_path, "atlas")


def write_atlas(job: Job, stack: str | None = None, page: int | None = None, dev=None) -> list[str]:
    """The page's thumbnails: TILE px each, PER_PAGE per JPEG (atlas/page_NNN.jpg in data/NNN), each projection at its
    own contrast (0.5 - 99.5 percentiles). page None: every page."""
    import mrcfile
    from PIL import Image
    stack = stack or job.find("projections.mrcs")
    if stack is None:
        raise ValueError(f"{job.name} has no projections.mrcs")
    os.makedirs(atlas_dir(job), exist_ok=True)
    out = []
    with mrcfile.mmap(stack, permissive=True, mode="r") as m:
        d = m.data
        d = d[None] if d.ndim == 2 else d
        n = len(d)
        pages = range((n + PER_PAGE - 1) // PER_PAGE) if page is None else [int(page)]
        cols = int(math.sqrt(PER_PAGE))
        for pg in pages:
            lo, hi = pg * PER_PAGE, min(n, (pg + 1) * PER_PAGE)
            if lo >= hi:
                continue
            x = torch.as_tensor(np.array(d[lo:hi], np.float32))
            if dev is not None:
                x = x.to(dev)
            t = torch.nn.functional.interpolate(x[:, None], size=(TILE, TILE), mode="area")[:, 0]
            q = torch.quantile(t.flatten(1), torch.tensor([0.005, 0.995], device=t.device), dim=1)
            t = ((t - q[0][:, None, None]) / (q[1] - q[0]).clamp_min(1e-12)[:, None, None]).clamp(0, 1)
            t = (t * 255).round().to(torch.uint8).cpu().numpy()
            k = hi - lo
            rows = (k + cols - 1) // cols
            img = np.zeros((rows * TILE, cols * TILE), np.uint8)
            for j in range(k):
                r, c = divmod(j, cols)
                img[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = t[j]
            p = os.path.join(atlas_dir(job), f"page_{pg:03d}.jpg")
            tmp = p + f".tmp{os.getpid()}.jpg"
            Image.fromarray(img).save(tmp, quality=90)
            pathmap.replace(tmp, p)
            out.append(p)
    return out


@logged
def run_projections(project: Project, job, log=print) -> dict:
    from . import gpu
    from .engine import cap_memory
    from .jobs import load_mask, map_to_box
    from .voltools import job_maps
    job = project.job(job)
    s = settings_of(job, ProjectionsSettings)
    t0 = time.time()
    warnings = []
    jm = job_maps(project, job.params["map"], cls=int(s.cls or 0), halves=False)
    v, ap0 = np.asarray(jm["map"], np.float32), float(jm["apix"])
    b0 = int(v.shape[0])
    sym = (s.sym or jm.get("sym") or "C1").upper()
    apix = float(s.apix) if s.apix > 0 else ap0
    box = int(s.box_px) if s.box_px > 0 else (b0 if abs(apix / ap0 - 1) < 1e-6 else
                                              int(round(b0 * ap0 / apix / 2)) * 2)
    vt = torch.from_numpy(v)
    if box != b0 or abs(apix / ap0 - 1) >= 1e-6:
        vt = map_to_box(vt, ap0, box, apix)
        log(f"[proj] map {b0} px at {ap0:.4f} A/px -> {box} px at {apix:.4f} A/px")
    mm = (s.mask_mode or "none").lower()
    mask_ref, mask_share = job.params.get("mask"), None
    if mm != "none":
        m = torch.from_numpy(load_mask(project, mask_ref, box, apix, like=job.params["map"])).float()
        mask_share = float(m.mean())
        vt = vt * (m if mm == "inside" else 1 - m)
        log(f"[proj] mask {mask_ref} ({100 * mask_share:.1f} % of the box): projecting what is {mm} it")
    elif mask_ref not in (None, ""):
        warnings.append("a mask was given but mask_mode is none: the whole map was projected")
    if s.lowpass_a and s.lowpass_a < 2 * apix:
        warnings.append(f"lowpass_a {s.lowpass_a:g} A is finer than Nyquist ({2 * apix:.2f} A): no effect")
    angles, labels = orientations(s, sym, str(project.root))
    n = len(angles)
    if n == 0:
        raise ValueError("no orientations")
    ctf = dict(defocus_u=float(s.defocus_um) * 1e4, voltage=float(s.kv), cs=float(s.cs),
               amp_contrast=float(s.amp_contrast)) if s.ctf else None
    dev = gpu.default() if gpu.available() else "cpu"
    cap_memory(dev)
    log(f"[proj] {n:,} projections ({s.mode}{f', {s.step_deg:g} deg' if s.mode == 'even' else ''}, {sym}) of "
        f"{jm['name']}, box {box} at {apix:.4f} A/px on {dev}")
    stack = job.out("projections.mrcs")
    mrc, tmp = _write_stack_start(stack, n, box)
    t1 = time.perf_counter()
    try:
        project_map(vt, angles, apix, s.lowpass_a, ctf, s.normalize, s.invert, out=mrc.data, dev=dev, log=log)
        mrc.voxel_size = apix
        mrc.update_header_stats()
        mrc.close()
        pathmap.replace(tmp, stack)
    except BaseException:
        mrc.close()
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    t_proj = time.perf_counter() - t1
    log(f"[proj] {n:,} projections in {t_proj:.2f} s ({n / max(t_proj, 1e-9):,.0f} per s)")
    write_star(project, job, stack, angles, box, apix, s, labels)
    try:
        write_atlas(job, stack, dev=dev)
    except Exception as e:              # the page makes it again on demand
        log(f"[proj] thumbnails not written: {e}")
    with open(job.out("projections.json"), "w", encoding="utf-8") as f:
        json.dump(dict(version=1, n=n, box=box, apix=round(apix, 5), sym=sym, mode=s.mode, tile=TILE,
                       per_page=PER_PAGE, cols=int(math.sqrt(PER_PAGE)), labels=labels,
                       angles=np.round(angles, 3).tolist(), inverted=bool(s.invert), ctf=bool(s.ctf),
                       hemisphere=bool(s.hemisphere and s.mode == "even"),
                       ops=direction_ops(sym, bool(s.hemisphere and s.mode == "even")).round(6).tolist()
                       if s.mode == "even" else None), f)
    import mrcfile
    with mrcfile.mmap(stack, permissive=True, mode="r") as m:
        pick = np.unique(np.linspace(0, n - 1, min(n, 40)).round().astype(int))
        data = m.data if m.data.ndim == 3 else m.data[None]       # (one image: mrcfile reads it as 2D)
        sample = np.array(data[pick], np.float32)
    sub = f"{n:,} projections · {sym} · box {box} at {apix:.3f} Å/px" + (f" · {mm} the mask" if mm != "none" else "")
    gallery_figure(job.out("projections.png"), sample, angles[pick], [labels[i] for i in pick] if labels else None,
                   f"{job.name}", sub)
    sampling_figure(job.out("sampling.png"), angles, sym if s.mode == "even" else "C1",
                    bool(s.hemisphere and s.mode == "even"), f"{job.name}", sub)
    summ = dict(projections=int(n), box=int(box), apix=round(apix, 5), sym=sym, mode=s.mode,
                step_deg=float(s.step_deg) if s.mode == "even" else None,
                psi_step_deg=float(s.psi_step_deg) if s.mode == "even" else None,
                directions=int(len(np.unique(np.round(angles[:, :2], 4), axis=0))),
                map=jm["name"], map_source=pathmap.rel(jm["source"], project.root), mask_mode=mm,
                mask=None if mask_ref in (None, "") else str(mask_ref),
                mask_share=None if mask_share is None else round(mask_share, 4),
                lowpass_a=float(s.lowpass_a), ctf=bool(s.ctf), inverted=bool(s.invert), normalized=bool(s.normalize),
                projection_seconds=round(t_proj, 2), per_second=round(n / max(t_proj, 1e-9), 1),
                device=str(dev), warnings=warnings, seconds=round(time.time() - t0, 1))
    project.set_status(job, "finished", summ)
    return summ


def template_images(job: Job, numbers=()) -> tuple[np.ndarray, float]:
    """A Generate projections job as Pick templates: (n, b, b) white protein (an inverted job's turned back) and the
    pixel size; numbers: only these 1-based projections. CTF-modulated projections are refused (Pick correlates
    templates with phase-flipped micrographs)."""
    import mrcfile
    p = job.find("projections.mrcs")
    if p is None:
        raise ValueError(f"{job.name} has no projections")
    prm = job.params or {}
    if prm.get("ctf"):
        raise ValueError(f"{job.name}: its projections carry a CTF; Pick templates need them without (ctf off)")
    with mrcfile.mmap(p, permissive=True, mode="r") as m:
        d = m.data[None] if m.data.ndim == 2 else m.data
        idx = np.asarray(numbers, int) - 1 if len(numbers or ()) else np.arange(len(d))
        imgs = np.array(d[idx], np.float32)
        apix = float(m.voxel_size.x)
    return (-imgs if prm.get("invert") else imgs), apix


def key(s: dict) -> str:
    if not s.get("projections"):
        return ""
    return (f"{s['projections']:,} projections · {s.get('sym', 'C1')} · box {s.get('box')}"
            + (f" · {s['mask_mode']} mask" if s.get("mask_mode") not in (None, "none") else "")
            + warn_mark(s))


def spec():
    """The Projections entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("Projections", "2D projections of a map at chosen orientations (an even grid over the asymmetric "
                   "unit, the axis views or a list), optionally of what is inside or outside a mask: templates, "
                   "references, views", ProjectionsSettings,
                   (Input("map", (), kind="map", doc="the map projected (any job holding a map, or one class map)"),
                    Input("mask", (), optional=True, kind="mask",
                          doc="mask_mode inside / outside: the mask (a Create mask job, a refinement's or an imported "
                              "map's mask)")),
                   projections_job, run_projections, key=key, figures=("projections.png", "sampling.png"),
                   holds=("templates",))
