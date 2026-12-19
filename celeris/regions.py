# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Region map of a micrograph: where picking is worth trying.

A tiny U-Net (RegionNet, 91k parameters, weights in regions.pt next to this file) segments a micrograph binned
to ~8.5 A/px into five regions at ~17 A/px:

    ice            pickable ice: the region where 2D-classified / refined particles were found
    film           flat region without particles, brighter than the particle ice (support film with thin ice, or
                   ice-free)
    thick          markedly darker region (thick ice, dark support, grid bar)
    edge           high-variance band: hole rims, cracks, folds, crystalline ice, the micrograph's border stripes
    contamination  compact dark blobs (ethane, ice crystals, aggregates)

Labels were never drawn by hand: `ice` is a disk around every true particle of a training set, the other four are the
strong tails of two physical features of the binned micrograph - the local mean intensity relative to the level at
those particles (film: brighter, thick: darker, contamination: a dark compact blob) and the particle-scale local standard
deviation relative to the micrograph's noise floor (edge) - only where no particle is within two diameters
(training/regions/train_regions.py, cut-offs per set from its own particles: `labels --auto`). Everything else is unlabelled.

Weights (training/regions/, docs/training.md): CryoPPP EMPIAR-10017, -10005, -10075, -10077, -10093, -10240, T20S
(EMPIAR-10025) and 100 micrographs of our D2 set; the file's data list also names CryoPPP EMPIAR-10028, whose
micrographs did not load in that run, so it did not contribute. CryoPPP's coordinates are read with its own y axis:
read mirrored, the filter removed real particles on unseen data (10345: 37 % of the true particles at 0.1). Held out (training/regions/
regions_heldout.py, P(ice) over half a diameter): at MIN_ICE 0.05 true particles kept 100 % (10081), 100 % (10345),
99.0 % (other micrographs of our D2 set), 100 % (bgal); picks removed 0.0 / 0.0 / 2.5 / 0.1 %. It is
conservative: on 10345 it removes the picks on its large contamination blobs and on our set the dark carbon at the hole edge;
CryoPPP's own "excluded" particles are not removed more than the true ones, so it is no junk-particle filter. On by
default for Pick and DeepPick on cryo-EM (not on stain, not on filaments); TemplateMatch only on request (lamellae: the
network has seen no cells).

    rm = region_map(mic, apix)                      # RegionMap: prob (5, h, w) at ~17 A/px, 1.4 ms on an RTX PRO 4000
    ok = rm.pickable(cand.xy_a, margin_a=70)        # bool per candidate (rm.ice_margin: the value, pick column)
    rm.area()                                       # {"ice": 0.71, "film": 0.2, ...}
    np.savez_compressed(path, **rm.compact())       # uint8 class map + P(ice), for the dashboard overlay
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import gpu

CLASSES = ("ice", "film", "thick", "edge", "contamination")
WORK_APIX = 8.5              # input pixel size (A); the map is at 2x this
WEIGHTS = os.path.join(os.path.dirname(__file__), "regions.pt")


# ------------------------------------------------------------------------------------------------- the network
class _Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1)
        self.n1, self.n2 = nn.BatchNorm2d(o), nn.BatchNorm2d(o)

    def forward(self, x):
        x = F.silu(self.n1(self.c1(x)))
        return F.silu(self.n2(self.c2(x)))


class RegionNet(nn.Module):
    """2-channel input (fractional intensity, noise-normalised image) at WORK_APIX; logits (5) at 2x WORK_APIX.
    Encoder widths (10, 20, 32, 40) with 3 poolings: a receptive field of ~100 input px (~850 A) at the output.
    BatchNorm (folded at inference) rather than GroupNorm: the latter costs 10x the convolutions at this size."""

    def __init__(self, widths=(10, 20, 32, 40), n_in=2, n_out=len(CLASSES)):
        super().__init__()
        self.widths = tuple(widths)
        w = widths
        self.e0, self.e1, self.e2, self.e3 = _Block(n_in, w[0]), _Block(w[0], w[1]), _Block(w[1], w[2]), _Block(w[2], w[3])
        self.d2, self.d1 = _Block(w[3] + w[2], w[2]), _Block(w[2] + w[1], w[1])
        self.head = nn.Conv2d(w[1], n_out, 1)

    def forward(self, x):
        e0 = self.e0(x)
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1))
        return self.head(d1)


_models: dict = {}


def load_model(path: str | None = None, device=None) -> RegionNet:
    """The shipped network (or another weights file), cached per device, in eval mode."""
    path, device = path or WEIGHTS, gpu.here(device)    # ("cuda" resolved: each GPU worker thread its own copy)
    key = (path, device)
    if key not in _models:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"The region network file {os.path.basename(path)} is not in this installation (expected at {path}). "
                "Install Celeris again (pip install --force-reinstall --no-deps celeris, or the installer) to restore it.")
        from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
        sd = torch_load(path, map_location="cpu")
        m = RegionNet(sd.get("widths", (10, 20, 32, 40)))
        m.load_state_dict(sd["model"] if "model" in sd else sd)
        m = m.to(device).eval()
        _models[key] = m
    return _models[key]


# ---------------------------------------------------------------------------------------------------- the input
def bin_micrograph(mic: torch.Tensor, apix: float, work_apix: float = WORK_APIX) -> tuple[torch.Tensor, float, float]:
    """Fourier-crop a micrograph to about work_apix per pixel (even sizes): (image, apix_y, apix_x)."""
    ny, nx = mic.shape
    my = max(16, int(round(ny * apix / work_apix / 2)) * 2)
    mx = max(16, int(round(nx * apix / work_apix / 2)) * 2)
    if my >= ny or mx >= nx:
        return mic.float(), apix, apix
    Fm = torch.fft.rfft2(mic.float(), norm="forward")
    hy, hx = my // 2, mx // 2 + 1
    G = torch.cat([Fm[:hy, :hx], Fm[-hy:, :hx]], 0)
    return torch.fft.irfft2(G, s=(my, mx), norm="forward"), apix * ny / my, apix * nx / mx


# A binned micrograph whose |mean| is below this x its standard deviation was mean-subtracted elsewhere (imported):
# it carries no transmission level, and x / mean would blow the first channel up. Transmission images (22 benchmark
# sets, raw or dose-weighted) read 12.7 - 362; mean-subtracted ones 4e-9 - 1.2e-3. With a guard of 1e-6
# two CryoPPP sets at 5e-5 - 1.2e-3 got maps of 100 % edge / contamination and DeepPick / Pick kept no pick.
ZERO_MEAN = 0.1


def net_input(binned: torch.Tensor, dark: bool = True) -> torch.Tensor:
    """(1, 2, h, w): fractional intensity (x10, mass negative) and the noise-normalised image (clipped to +-6)."""
    x = binned.float()
    mean = x.mean()
    sign = 1.0 if dark else -1.0
    if mean.abs() < ZERO_MEAN * (x.std() + 1e-12):     # mean-subtracted input: no transmission information
        a = torch.zeros_like(x)
    else:
        a = (x / mean - 1) * 10 * (1.0 if float(mean) > 0 else -1.0)
    flat = x.flatten()
    k = max(1, flat.numel() // 200000)
    sub = flat[::k]
    med = sub.median()
    mad = (sub - med).abs().median() * 1.4826 + 1e-12
    b = ((x - med) / mad).clamp(-6, 6)
    return torch.stack([a * sign, b * sign])[None]


# ----------------------------------------------------------------------------------------------------- the map
# The decision (RegionMap.bad): a candidate is dropped when the probability of not-ice within half a diameter exceeds
# 1 - MIN_ICE. Two optional contrast gates make a class count only where the physics agrees: thick only where the
# local intensity is THICK_CONTRAST below the ice level, film only where it is FILM_CONTRAST above it (None: off).
# The film gate is off by default: on our D2 set most of what the network removes is flat, empty ice at the same
# intensity as the particle ice (27 % of the 2D-rejected picks vs 1.5 % of the selected ones at MIN_ICE 0.2, held-out),
# and the gate would keep nearly all of it (removal 22 % -> 4 %). The price is a dataset of uniformly flat,
# low-contrast particles (EMPIAR-10005 held-out: 99.3 % recall at MIN_ICE 0.2, 99.9 % at 0.1); FILM_CONTRAST = 0.03
# makes that 100 %. (Those numbers are the earlier, mirrored-label weights'.) With the current weights 0.05 is the default:
# our held-out D2 micrographs: true particles kept 99.0 % vs 97.9 % at 0.1, the other held-out sets 100 % at both.
MIN_ICE = 0.05
# the limit of the earlier region weights: a Pick job made with them has no region_min and its stored region column
# came from the old network, so re-thresholding its candidates keeps that limit (at 0.05 it kept picks it dropped)
LEGACY_MIN_ICE = 0.1
JUNK_DIST_CAP_A = 2000.0     # junk_dist_a: distances are cut here (also on a micrograph without junk)
# Junk for the masking outside picking (MotionCtf / Extract junk_mask): thick (on our D2 set the dark carbon beside the
# hole), edge (hole rims, cracks) and contamination. Not film: there the network's "film" is mostly the empty ice of the
# hole between particles (its class is ice only near particles), so junk_box / junk_dist_a and the background statistics
# would call good ice junk.
JUNK_CLASSES = ("thick", "edge", "contamination")
JUNK_TRUST = 0.75            # a map calling more than this share of its micrograph junk (JUNK_CLASSES) is not believed
                             # (trusted()): filament traces are kept whole and Extract's junk columns are NaN - a
                             # 242-micrograph TMV set's maps were 100 % junk on every one (the network fails there), and
                             # cutting at them removed every filament
FILM_CONTRAST: float | None = None
THICK_CONTRAST: float | None = 0.04


@dataclass
class RegionMap:
    prob: torch.Tensor          # (5, h, w) class probabilities on the device
    apix_y: float               # pixel size of the map (A), rows
    apix_x: float               # columns
    shape_a: tuple              # micrograph extent (height_a, width_a)
    fi: torch.Tensor | None = None   # (h, w) smoothed fractional intensity (mass negative; 0 = micrograph mean)
    binned: torch.Tensor | None = None   # the network's input image (keep_input=True), for figures
    binned_apix: float = 0.0
    dark: bool | None = None    # the contrast it was made for (region_map's dark; None: not known)

    def trusted(self) -> bool:
        """Whether the map is believed: at most JUNK_TRUST of the micrograph junk."""
        return float(self.junk().mean()) <= JUNK_TRUST

    def gated(self) -> torch.Tensor:
        """(5, h, w) probabilities after the contrast gates (module constants). Two reference levels of the local
        intensity: the P(ice)-weighted mean (the micrograph mean when there is no ice) and the micrograph's median
        (its dominant region); thick counts only where the intensity is THICK_CONTRAST below both, film only where it
        is FILM_CONTRAST above both, the rest of their probability goes to ice. Ice with particles that is darker than the rest of the micrograph (a bright film on one side) is then
        not "thick", and a uniformly flat micrograph is not "film". Everything downstream (classes, area, compact,
        pickable) uses these; `prob` is the network's raw output."""
        p = self.prob
        if self.fi is None or (FILM_CONTRAST is None and THICK_CONTRAST is None):
            return p
        w = p[0]
        ice = (self.fi * w).sum() / w.sum() if float(w.sum()) > 0.02 * w.numel() else self.fi.new_zeros(())
        med = self.fi.flatten()[::max(1, self.fi.numel() // 100000)].median()    # the micrograph's dominant level
        q = p.clone()
        if FILM_CONTRAST is not None:                    # film: brighter than both the ice and the dominant level
            keep = torch.sigmoid((self.fi - torch.maximum(ice, med) - FILM_CONTRAST) / 0.01)
            q[0], q[1] = q[0] + p[1] * (1 - keep), p[1] * keep
        if THICK_CONTRAST is not None:                   # thick: darker than both
            keep = torch.sigmoid((torch.minimum(ice, med) - self.fi - THICK_CONTRAST) / 0.01)
            q[0], q[2] = q[0] + p[2] * (1 - keep), p[2] * keep
        return q

    def bad(self) -> torch.Tensor:
        """Probability of not-ice for the decision (after the gates)."""
        return 1 - self.gated()[0]

    @property
    def apix(self) -> float:
        return 0.5 * (self.apix_y + self.apix_x)

    def at(self, xy_a: np.ndarray, prob: torch.Tensor | None = None) -> np.ndarray:
        """(n, 5) gated probabilities at positions (A), bilinear."""
        xy = np.asarray(xy_a, np.float32).reshape(-1, 2)
        prob = self.gated() if prob is None else prob
        if len(xy) == 0:
            return np.zeros((0, prob.shape[0]), np.float32)
        h, w = prob.shape[-2:]
        g = torch.as_tensor(xy, device=self.prob.device)
        gx = (g[:, 0] / self.apix_x - 0.5) / (w - 1) * 2 - 1       # pixel i is centred at (i + 0.5) * apix
        gy = (g[:, 1] / self.apix_y - 0.5) / (h - 1) * 2 - 1
        grid = torch.stack([gx, gy], 1)[None, :, None]              # (1, n, 1, 2)
        v = F.grid_sample(prob[None], grid, mode="bilinear", padding_mode="border", align_corners=True)
        return v[0, :, :, 0].T.cpu().numpy()


    def ice_margin(self, xy_a: np.ndarray, margin_a: float = 0.0) -> np.ndarray:
        """1 - bad() at each position, taken as its maximum over a square of half-width margin_a (so a particle at a
        region border keeps its ice value): the pick column "region"."""
        xy = np.asarray(xy_a, np.float32).reshape(-1, 2)
        if len(xy) == 0:
            return np.zeros(0, np.float32)
        bad = self.bad()
        r = int(round(margin_a / self.apix))
        if r > 0:
            bad = -F.max_pool2d(-bad[None, None], 2 * r + 1, 1, r)[0, 0]
        return self.at(xy, torch.stack([1 - bad]))[:, 0]

    def pickable(self, xy_a: np.ndarray, margin_a: float = 0.0, max_bad: float = 1 - MIN_ICE) -> np.ndarray:
        """Candidates kept: the probability of not-ice within margin_a of the position is at most max_bad."""
        return self.ice_margin(xy_a, margin_a) >= 1 - max_bad

    def classes(self) -> np.ndarray:
        return self.gated().argmax(0).to(torch.uint8).cpu().numpy()

    def area(self) -> dict:
        """Fraction of the micrograph per class (argmax)."""
        c = self.gated().argmax(0)
        n = c.numel()
        return {k: round(float((c == i).sum()) / n, 4) for i, k in enumerate(CLASSES)}

    def compact(self, full: bool = False, dark: bool = True) -> dict:
        """uint8 class map, P(ice) (0-255), pixel size, area fractions: ~20 kB per micrograph in an .npz. full: also
        every class's gated probability (uint8, `prob`) and `dark` - what from_compact needs to stand in for the map
        (MotionCtf keeps these: Pick / Extract read them instead of computing the map again)."""
        g = self.gated()
        out = dict(cls=self.classes(), p_ice=(g[0] * 255).round().to(torch.uint8).cpu().numpy(),
                   apix=np.array([self.apix_y, self.apix_x], np.float32),
                   shape_a=np.array(self.shape_a, np.float32), area=np.array([self.area()[k] for k in CLASSES], np.float32),
                   classes=np.array(CLASSES))
        if full:
            out.update(prob=(g * 255).round().to(torch.uint8).cpu().numpy(), dark=np.array(bool(dark)))
        return out

    def clear(self) -> torch.Tensor:
        """(h, w) the probability of no JUNK_CLASSES region (gated): what MotionCtf junk_mask "on" keeps in the CTF fit."""
        g = self.gated()
        return 1 - sum(g[CLASSES.index(c)] for c in JUNK_CLASSES)

    def junk(self, classes: tuple = JUNK_CLASSES) -> torch.Tensor:
        """(h, w) 1 where the map's class (classes(), the overlay's tint) is one of classes (JUNK_CLASSES), else 0."""
        c = self.gated().argmax(0)
        return sum((c == CLASSES.index(k)).float() for k in classes)

    def junk_distance(self, xy_a: np.ndarray, cap_a: float = JUNK_DIST_CAP_A, classes: tuple = JUNK_CLASSES) -> np.ndarray:
        """Distance (A) from each position to the nearest junk map pixel (classes: JUNK_CLASSES, as junk()), at most
        cap_a (also when the micrograph has none); 0 on junk. Read at the map pixel holding the position, as
        junk_columns' junk_dist_a."""
        from scipy.ndimage import distance_transform_edt
        xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
        junk = self.junk(classes).cpu().numpy() > 0.5
        if not len(xy) or not junk.any():
            return np.full(len(xy), cap_a, np.float32)
        h, w = junk.shape
        d = distance_transform_edt(~junk, sampling=(self.apix_y, self.apix_x))
        iy = np.clip((xy[:, 1] / self.apix_y).astype(int), 0, h - 1)
        ix = np.clip((xy[:, 0] / self.apix_x).astype(int), 0, w - 1)
        return np.minimum(d[iy, ix], cap_a).astype(np.float32)

    def junk_columns(self, xy_a: np.ndarray, box_a: float, cap_a: float = JUNK_DIST_CAP_A) -> dict:
        """Per-particle columns of an Extract job, from the classes the overlay shows: junk_box = the share of the
        particle's box (a square of side box_a) whose class is junk (JUNK_CLASSES), junk_dist_a = distance (A) from its
        centre to the nearest junk map pixel, at most cap_a (also when the micrograph has none)."""
        from scipy.ndimage import distance_transform_edt
        xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
        if not len(xy):
            return dict(junk_box=np.zeros(0, np.float32), junk_dist_a=np.zeros(0, np.float32))
        bad = self.junk().cpu().numpy().astype(np.float64)
        h, w = bad.shape
        ay, ax = self.apix_y, self.apix_x
        ii = np.pad(bad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))         # integral image: box sums in O(1)
        hy, hx = 0.5 * box_a / ay, 0.5 * box_a / ax
        cy, cx = xy[:, 1] / ay, xy[:, 0] / ax
        y0 = np.clip(np.round(cy - hy).astype(int), 0, h); y1 = np.clip(np.round(cy + hy).astype(int), 0, h)
        x0 = np.clip(np.round(cx - hx).astype(int), 0, w); x1 = np.clip(np.round(cx + hx).astype(int), 0, w)
        y1, x1 = np.maximum(y1, y0 + 1).clip(max=h), np.maximum(x1, x0 + 1).clip(max=w)
        y0, x0 = np.minimum(y0, y1 - 1), np.minimum(x0, x1 - 1)
        s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
        box = s / ((y1 - y0) * (x1 - x0))
        junk = bad > 0.5
        if junk.any():
            d = distance_transform_edt(~junk, sampling=(ay, ax))
            dist = np.minimum(d[np.clip(cy.astype(int), 0, h - 1), np.clip(cx.astype(int), 0, w - 1)], cap_a)
        else:
            dist = np.full(len(xy), cap_a)
        return dict(junk_box=box.astype(np.float32), junk_dist_a=dist.astype(np.float32))


def region_map(mic: torch.Tensor, apix: float, dark: bool = True, model: RegionNet | None = None,
               weights: str | None = None, keep_input: bool = False):
    """Region probabilities of a micrograph (any pixel size; (ny, nx) tensor, on the GPU preferably)."""
    dev = mic.device
    model = model or load_model(weights, dev)
    b, ay, ax = bin_micrograph(mic, apix)
    x = net_input(b, dark)
    with torch.no_grad():
        logits = model(x)
        p = torch.softmax(logits[0], 0)
    rm = RegionMap(p, ay * b.shape[0] / p.shape[1], ax * b.shape[1] / p.shape[2],
                   (mic.shape[0] * apix, mic.shape[1] * apix), fractional_intensity(x, p.shape[-2:]))
    rm.dark = bool(dark)
    if keep_input:
        rm.binned, rm.binned_apix = b, 0.5 * (ay + ax)
    return rm


def fractional_intensity(x: torch.Tensor, size) -> torch.Tensor:
    """Channel 0 of the network input (fractional intensity x10) smoothed over ~16 input px, at the map size."""
    a = F.avg_pool2d(x[:, :1], 2)
    a = F.avg_pool2d(F.pad(a, (4, 4, 4, 4), mode="replicate"), 9, 1)
    return F.interpolate(a, size=size, mode="bilinear", align_corners=False)[0, 0] / 10


def from_compact(c: dict, device=None) -> RegionMap:
    """The RegionMap a compact(full=True) stands for (its gated probabilities as `prob`, no gates left to apply)."""
    if "prob" not in c:
        raise KeyError("a compact region map without its class probabilities (an older Pick job's): compute it")
    ay, ax = (float(v) for v in c["apix"])
    prob = torch.as_tensor(np.asarray(c["prob"]), device=gpu.here(device)).float() / 255
    return RegionMap(prob, ay, ax, tuple(float(v) for v in c["shape_a"]),
                     dark=bool(c["dark"]) if "dark" in c else None)


def load_compact(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
