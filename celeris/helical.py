# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical symmetry: geometry, imposing it on a map, finding it in a map or in a 2D class average.

Convention (RELION's): the helical axis is the map's z axis (axis 0 of a (z, y, x) array, the volume's third
coordinate in abinitio's A @ volume geometry). A helix of rise dz (A per subunit, > 0) and twist dphi (deg per
subunit, in (-180, 180]) is unchanged by the screw S: (x, y, z) -> (R_z(dphi) (x, y), z + dz), R_z a rotation
counterclockwise about +z (x towards y): V(S^k r) = V(r) for every integer k. Twist > 0 with rise > 0 is a
right-handed helix (most protein polymers: actin -167 deg is the left-handed 1-start of a right-handed 2-start
long-pitch helix; amyloids are mostly left-handed, twist ~ -0.5 to -3 deg at 4.75 A). An optional point group about
the axis (Cn: rotations by 360 m / n; Dn: also a 2-fold about x at z = 0) is part of the symmetry ("C1" none). The
twist is then defined modulo 360 / n.

    sym = HelicalSymmetry(4.75, -1.0)                       # pitch 1710 A, crossover 855 A, left-handed
    out = symmetrize_helical(vol, apix, 4.75, -1.0, z_percentage=0.3)
    cands, info = search_helical_symmetry(vol, apix, rise_range=(4, 6), twist_range=(-3, 3))

symmetrize_helical works in real space, as the helical reconstruction of He & Scheres (2017) does (RELION's
helical_z_percentage): every output voxel is the
average of the map at its screw-equivalent positions that fall in the central z_percentage of the box, so the whole
box is rebuilt from the part of the reconstruction that is reliable (the ends of a box cut through a filament hold
only segments' worth of half-covered density, and a screw shift there is not periodic, which is why the
Fourier-accumulator route - abinitio.Volume.symmetrize with screw phases - is not used: a phase ramp is a circular
shift of the whole box, which wraps the top of the filament onto its bottom). Each copy is exact along z (the
sub-voxel part of k dz is a Fourier phase shift of the zero-padded central slab, the rest an index shift) and
bicubic in-plane (the rotation about z, per z slice), not trilinear in 3D: averaging tens of trilinear copies at
scattered sub-voxel offsets low-passes the map (measured on the phantoms below; tests/test_helical_symmetry.py).

search_helical_symmetry: in cylindrical coordinates (r, phi, z) a screw operation is a translation in (phi, z), so
the correlation of the map with every screw-moved copy of itself is one autocorrelation over (phi, z) (2D FFT per
radius, phi circular, z zero-padded; the cylindrical average per (r, z) removed, it would correlate at every lag),
normalised by the energy of the overlapping z ranges. The score of a candidate (dz, dphi) is the mean of that
correlation at the lags (k dphi, k dz), k = 1..K: k = 1 alone pins the rise but hardly the twist when the twist is
small (amyloids), the long lags pin the twist. A grid search at K = 1 over the given window is followed by a
continuation K = 2, 4, 8, ... (each a local grid search, its width the lag-0 peak's width / K), and of the best
candidate the sub-multiples (dz / m, (dphi + 360 j) / m) are scored too: a lattice's multiples are valid but
incomplete symmetries, the smallest rise that scores as well is the helix. The landscape of the autocorrelation is
kept for a figure (search_figure).

Helical refinement (refine_particles(helical=HelicalRefine(...)), Refine3D's helical_* settings): the screw symmetry is
imposed on each half map after every solve (symmetrize_helical, before the FSC and the references); the references
are masked by a cylinder over the whole box (helical_masks), the FSC and the final map by that cylinder times a cosine
taper to the central z_percentage. Poses: tilt within tilt_range_deg of 90 and the in-plane axis within psi_range_deg
of the filament's psi prior (either polarity), rot free (prior_excluded: hard limits of the local search; snap_to_priors
first puts every pose inside them); shifts across the axis within perp_range_a of the start, along it wrapped into
+-rise / 2 with the equivalent rot (wrap_axial: (A, t) and (A Rz(-k twist), t - k rise g) give the same image of a
helix, g = (A e_z)_xy the axis in the image); after every iteration each filament's segments vote on its polarity and
the minority is turned round (A Rx(180) Rz(phi), phi searched: flip_candidates). With search, every iteration (RELION's
helical_symmetry_search) the rise and twist are refined on the joined halves' mean, then on each half's unsymmetrised
map (refine_symmetry: an exhaustive local grid at the full number of screw steps within +-2 % / +-1 deg of the last
values, then finer; a K = 1, 2, 4 continuation drifted along TMV's 23 A lattice ridge), each half keeping its own, never
outside the run's bounds (HelicalRefine.bounds: the start +- 3 % / +- 3 deg by default).
Starting maps: a C1 map with its axis put on z by symmetry correlation (align_axis; the density's principal axis only
starts it) and its hand chosen by the twist's sign, the poses moved with it (transform_poses, flip_hand_poses), or a
cylinder carrying the helical lattice (lattice_map) with poses from prior_candidates searched in the first iterations,
the polarity of each filament decided there by its segments' summed score differences (TMV from the lattice: as good
as from the C1 map; from a featureless cylinder, cylinder_map, rot never locked: 16-17 A).

layer_lines: the layer-line spectrum of a side view (2D class average, filament axis along x after psi): the
amplitude spectrum summed over the radial direction gives the layer-line heights Z; candidates (dz, dphi) are
ranked by how well the allowed layer lines (Z = n dphi / (360 dz) + m / dz, Bessel order n) explain the observed
ones (layer_line_candidates). One projection cannot tell a helix from its mirror (J_n and J_-n give the same
amplitudes), so it ranks |dphi| only, and many lattices fit the same few lines: it narrows the 3D search, it does
not replace it.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu, splat
from .mapfilter import cosine_lowpass as _lowpass
from .plotstyle import T, note, plt, themed, title, top


# --------------------------------------------------------------------------- geometry
def parse_point_group(sym: str) -> tuple[int, bool]:
    """'C1' / 'C3' / 'D2' (the point group about the helical axis) -> (n, dihedral)."""
    m = re.fullmatch(r"([CD])(\d+)", (sym or "C1").strip().upper())
    if not m or int(m.group(2)) < 1:
        raise ValueError(f"helical point group {sym!r}: Cn or Dn about the helical axis")
    return int(m.group(2)), m.group(1) == "D"


@dataclass
class HelicalSymmetry:
    rise_a: float                   # axial rise per subunit (A, > 0)
    twist_deg: float                # azimuthal twist per subunit (deg; > 0 right-handed with rise > 0)
    sym: str = "C1"                 # point group about the helical axis: Cn, Dn (2-fold about x)

    def __post_init__(self):
        if not self.rise_a > 0:
            raise ValueError(f"helical rise must be > 0 A (got {self.rise_a})")
        self.twist_deg = wrap_deg(self.twist_deg)

    @property
    def n(self) -> int:
        return parse_point_group(self.sym)[0]

    @property
    def handedness(self) -> str:
        """Of the 1-start helix through consecutive subunits (twist taken in (-180, 180])."""
        return "right" if self.twist_deg > 0 else "left" if self.twist_deg < 0 else "none"

    @property
    def subunits_per_turn(self) -> float:
        return 360.0 / abs(self.twist_deg) if self.twist_deg else math.inf

    @property
    def pitch_a(self) -> float:
        """Axial distance of one full turn of the 1-start helix."""
        return self.rise_a * self.subunits_per_turn

    @property
    def crossover_a(self) -> float:
        """Half the pitch: the distance between two narrowest points of a twisted ribbon (amyloid crossover)."""
        return 0.5 * self.pitch_a

    def operators(self, extent_a: float) -> tuple[np.ndarray, np.ndarray]:
        """The screw operators that move a point by at most extent_a / 2 along z (the ones within a box of that
        height), point-group copies included: (angles deg (n,), z shifts A (n,)); identity first."""
        return screw_operators(self.rise_a, self.twist_deg, extent_a, self.sym)

    def matrices(self, extent_a: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The same as (R (n, 3, 3), t (n, 3) A): r -> R r + t, (x, y, z) coordinates; Dn copies have the 2-fold
        about x (diag(1, -1, -1)) applied first."""
        return screw_matrices(self.rise_a, self.twist_deg, extent_a, self.sym)


def wrap_deg(a):
    """Angle(s) to (-180, 180]."""
    w = np.mod(np.asarray(a, np.float64) + 180.0, 360.0) - 180.0
    w = np.where(w == -180.0, 180.0, w)
    return float(w) if np.ndim(w) == 0 else w


def screw_operators(rise_a: float, twist_deg: float, extent_a: float, sym: str = "C1") -> tuple[np.ndarray, np.ndarray]:
    """(angle deg, z shift A) of every screw S^k with |k rise| <= extent_a / 2, times the Cn rotations 360 m / n
    (Dn: the 2-fold copies are matrices only, screw_matrices); identity first."""
    n, _ = parse_point_group(sym)
    kmax = int(math.floor(0.5 * extent_a / rise_a + 1e-9))
    ks = sorted(range(-kmax, kmax + 1), key=lambda k: (abs(k), k))
    ang, dz = [], []
    for k in ks:
        for m in range(n):
            ang.append(k * twist_deg + 360.0 * m / n)
            dz.append(k * rise_a)
    return wrap_deg(np.array(ang)), np.array(dz)


def screw_matrices(rise_a: float, twist_deg: float, extent_a: float,
                   sym: str = "C1") -> tuple[torch.Tensor, torch.Tensor]:
    n, dihedral = parse_point_group(sym)
    ang, dz = screw_operators(rise_a, twist_deg, extent_a, sym)
    a = torch.deg2rad(torch.tensor(ang, dtype=torch.float64))
    c, s, o, z = a.cos(), a.sin(), torch.ones_like(a), torch.zeros_like(a)
    R = torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)
    t = torch.stack([z, z, torch.tensor(dz, dtype=torch.float64)], -1)
    if dihedral:                                     # r -> S (D r): the 2-fold about x, then the screw
        D = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64))
        R, t = torch.cat([R, R @ D]), torch.cat([t, t])
    return R.float(), t.float()


# --------------------------------------------------------------------------- phantoms (tests, examples)
def helix_points(rise_a: float, twist_deg: float, unit: np.ndarray, z_range_a: tuple[float, float],
                 sym: str = "C1") -> np.ndarray:
    """Points (x, y, z) A of a helix: the asymmetric unit `unit` (m, 3) (x, y, z) moved by every screw (and Cn
    rotation / Dn 2-fold) whose copies fall in z_range_a (with a margin of the unit's own extent)."""
    unit = np.asarray(unit, np.float64).reshape(-1, 3)
    n, dihedral = parse_point_group(sym)
    z0, z1 = z_range_a
    ext = np.abs(unit[:, 2]).max() + 1.0
    ks = np.arange(math.floor((z0 - ext) / rise_a) - 1, math.ceil((z1 + ext) / rise_a) + 2)
    base = [unit] + ([unit * np.array([1.0, -1.0, -1.0])] if dihedral else [])
    out = []
    for u in base:
        for k in ks:
            for m in range(n):
                a = math.radians(k * twist_deg + 360.0 * m / n)
                c, s = math.cos(a), math.sin(a)
                p = np.stack([c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1], u[:, 2] + k * rise_a], 1)
                out.append(p)
    p = np.concatenate(out)
    return p[(p[:, 2] >= z0 - ext) & (p[:, 2] <= z1 + ext)]


def points_to_map(points: np.ndarray, b: int, apix: float, sigma_a: float = 2.0, weights=None,
                  dev=None) -> torch.Tensor:
    """Sum of isotropic Gaussians (sigma_a, unit peak x weight) at points (x, y, z) A from the box centre (b // 2):
    a (b, b, b) map (z, y, x)."""
    dev = dev or gpu.default()
    p = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=dev) / apix
    w = torch.ones(len(p), device=dev) if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=dev)
    c = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    s = sigma_a / apix
    v = torch.zeros(b, b, b, device=dev)
    r = int(math.ceil(4 * s))
    for (x, y, z), wi in zip(p.tolist(), w.tolist()):         # each Gaussian on its own sub-cube
        i0 = [max(0, int(math.floor(q + b // 2)) - r) for q in (z, y, x)]
        i1 = [min(b, int(math.floor(q + b // 2)) + r + 2) for q in (z, y, x)]
        if any(a >= e for a, e in zip(i0, i1)):
            continue
        gz = torch.exp(-0.5 * ((c[i0[0]:i1[0]] - z) / s) ** 2)
        gy = torch.exp(-0.5 * ((c[i0[1]:i1[1]] - y) / s) ** 2)
        gx = torch.exp(-0.5 * ((c[i0[2]:i1[2]] - x) / s) ** 2)
        v[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] += wi * gz[:, None, None] * gy[None, :, None] * gx[None, None, :]
    return v


# --------------------------------------------------------------------------- imposing the symmetry
# symmetrize_helical builds every shell past the data from the in-band signal, the same in both half maps, unless the
# copies are exact to b / 2 - 1: a helical refinement's halves (EMPIAR-10031 MAVS, box 288, 1.05 A/px, data inserted to
# 2.4 A) had corrected FSC 0.54 at Nyquist. Two sources (scripts/helical_fsc_check.py): the slab's sharp z edge (2 px) -
# the product map x edge is not band-limited, its sub-voxel Fourier shift aliases to |kz| ~ Nyquist - and the in-plane
# bicubic rotation's moire (k_xy ~ Nyquist). MAVS halves' mean low-passed to 3.6 A + noise with the halves' difference
# spectrum, corrected FSC 5-shell mean at Nyquist (control without symmetrisation -0.009): edge 2 0.21, edge 8 0.18,
# edge 8 + 2x oversampled 0.031, 3x 0.003, 4x -0.007; 0.30 / 0.68 / 1.07 / 2.25 s per map (RTX PRO 6000; box 360, rise
# 1.54 px: 1.8 / 4.8 / 8.4 s). The crossing itself did not move (3.64 A in every arm).
# In the iterations the maps only make references, low-passed to the alignment band, and the crossing never moved:
# there the 8 px edge alone (TMV EMPIAR-13339 Refine3D, box 360: 2x oversampling in every iteration took 83 -> 194 s,
# map the same: vs EMD-55006 0.686 / 0.521 at 3 / 2.5 A against 0.687 / 0.519)
SLAB_EDGE_PX = 8.0        # the central slab's soft edge (px; was 2)
SLAB_UP = 1               # in-plane oversampling of the slab before the rotations (exact Fourier upsampling: 1 = none)
SLAB_UP_FINAL = 3         # ... for maps that are reported (refine_particles' last reconstruction)


def _cosine_edge(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """1 below lo, 0 above hi, raised cosine between."""
    if hi <= lo:
        return (x <= lo).float()
    return 0.5 * (1 + torch.cos(math.pi * ((x - lo) / (hi - lo)).clamp(0, 1)))


def cylinder_mask(shape, apix: float, outer_a: float, inner_a: float = 0.0, soft_a: float = 5.0,
                  dev=None) -> torch.Tensor:
    """Soft cylinder about the z axis (b//2 centre): 1 for inner_a <= r <= outer_a (radii A), cosine edges of soft_a."""
    bz, by, bx = shape
    dev = dev or gpu.default()
    y = (torch.arange(by, device=dev, dtype=torch.float32) - by // 2) * apix
    x = (torch.arange(bx, device=dev, dtype=torch.float32) - bx // 2) * apix
    r = torch.sqrt(y[:, None] ** 2 + x[None, :] ** 2)
    m = _cosine_edge(r, outer_a, outer_a + soft_a)
    if inner_a > 0:
        m = m * (1 - _cosine_edge(r, max(0.0, inner_a - soft_a), inner_a))
    return m[None].expand(bz, by, bx)


def _rotation_grid(by: int, bx: int, ang_deg: torch.Tensor, dev, up: int = 1) -> torch.Tensor:
    """grid_sample grids (n, by, bx, 2) that sample an image at R(-ang) r (the image rotated by +ang about the
    centre b//2), align_corners=False. up: the image sampled is the (by, bx) one upsampled up x in-plane
    (_upsample_xy: its pixel up i is the original pixel i); the grid's points stay the original pixels."""
    a = torch.deg2rad(ang_deg.float().to(dev))
    y = torch.arange(by, device=dev, dtype=torch.float32) - by // 2
    x = torch.arange(bx, device=dev, dtype=torch.float32) - bx // 2
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    c, s = a.cos()[:, None, None], a.sin()[:, None, None]
    xs = c * xx + s * yy                                     # R(-a) (x, y)
    ys = -s * xx + c * yy
    return torch.stack([(up * (xs + bx // 2) + 0.5) / (up * bx) * 2 - 1,
                        (up * (ys + by // 2) + 0.5) / (up * by) * 2 - 1], -1)


def _upsample_xy(v: torch.Tensor, up: int) -> torch.Tensor:
    """v (..., by, bx) upsampled up x in its last two axes by zero-padding its spectrum (exact for the band-limited
    image: its pixel up i, up j is v's pixel i, j); even sizes' Nyquist row / column split between +- Nyquist."""
    if up == 1:
        return v
    by, bx = v.shape[-2:]
    X = torch.fft.rfft2(v)                                   # (..., by, bx // 2 + 1)
    Y = torch.zeros(*v.shape[:-2], up * by, up * bx // 2 + 1, dtype=X.dtype, device=v.device)
    hy, hx_ = (by + 1) // 2, bx // 2 + 1                     # rows 0 .. hy - 1 and the last by - hy rows
    Y[..., :hy, :hx_] = X[..., :hy, :]
    Y[..., up * by - (by - hy):, :hx_] = X[..., hy:, :]
    if by % 2 == 0:                                          # the Nyquist row: half at +by/2, half at -by/2
        Y[..., by // 2, :hx_] = 0.5 * X[..., by // 2, :]
        Y[..., up * by - by // 2, :hx_] = 0.5 * X[..., by // 2, :]
    if bx % 2 == 0:                                          # the Nyquist column (its -bx/2 mate is implied)
        Y[..., :, bx // 2] *= 0.5
    return torch.fft.irfft2(Y, s=(up * by, up * bx)) * (up * up)


def _rot90(v: torch.Tensor, q: int) -> torch.Tensor:
    """v turned by q x 90 deg about z (x towards y) about the voxel b//2 (exact: index moves; rows from outside 0)."""
    q %= 4
    if q == 0:
        return v
    b = v.shape[-1]
    even = 1 - b % 2
    if q == 2:
        out = torch.roll(torch.flip(v, (-2, -1)), shifts=(even, even), dims=(-2, -1))
        if even:
            out[..., 0, :] = 0
            out[..., :, 0] = 0
        return out
    # +90: out(x, y) = v(y, -x): out[i, j] = v[2c - j, i]; -90: out(x, y) = v(-y, x): out[i, j] = v[j, 2c - i]
    t = v.transpose(-1, -2)
    out = torch.roll(torch.flip(t, (-1,) if q == 1 else (-2,)), shifts=even, dims=-1 if q == 1 else -2)
    if even:
        if q == 1:
            out[..., :, 0] = 0
        else:
            out[..., 0, :] = 0
    return out


def z_percentage_max(bz: int, edge_px: float | None = None) -> float:
    """The largest z_percentage whose central part plus its soft edge fits a box of bz px (symmetrize_helical)."""
    return 1.0 - (SLAB_EDGE_PX if edge_px is None else float(edge_px)) / float(bz)


def z_percentage_refusal(z, name: str = "helical_z_percentage") -> None:
    """The make-time check of every job with the setting: a share of the box in (0, 1). 0 imposed the symmetry from
    one rise whatever the box, 1 and more failed at the first symmetrisation (the soft edge needs room: the run
    refuses values above z_percentage_max of its box)."""
    if not 0.0 < float(z) < 1.0:
        raise ValueError(f"{name} {float(z):g}: the central part of the box as a fraction, above 0 and below 1 "
                         f"(0.3 = 30 %)")



def _screw_operator(
    shape: tuple[int, ...], dev: torch.device | str, apix: float, rise_a: float, twist_deg: float, sym: str,
    z_percentage: float, outer_a: float | None, inner_a: float | None = 0.0, soft_a: float = 5.0,
    log: Callable | None = None, dihedral_axis: Any = None, edge_px: float | None = None,
    oversample: tuple[int, int] | None = None, rows: tuple[int, int] | None = None,
    *, reuse: bool = False,
) -> Callable:
    """Prepare the slab weights, Fourier offsets and rotations for maps on one grid."""
    bz, by, bx = shape
    n, dihedral = parse_point_group(sym)
    if dihedral:
        rows = None                                            # (the 2-fold reads the mirrored rows too)
    rise_px = rise_a / apix
    w = SLAB_EDGE_PX if edge_px is None else float(edge_px)   # soft edge of the central slab (px)
    h = max(0.5 * z_percentage * bz, 0.5 * rise_px + w)        # half thickness: every output z gets >= 1 copy
    if 2 * h + w > bz:
        raise ValueError(f"helical rise {rise_a} A does not fit the box ({bz} px of {apix} A)")
    up = SLAB_UP if oversample is None else int(oversample)
    zc = torch.arange(bz, device=dev, dtype=torch.float32) - bz // 2
    zlo, zhi = max(0, int(math.floor(bz // 2 - h - w))), min(bz, int(math.ceil(bz // 2 + h + w)) + 1)
    pad = 4
    extra = int((zhi - zlo) % 2 == 0)                          # an odd FFT length: no Nyquist bin to shift
    Lp = zhi - zlo + 2 * pad + extra
    weights = _cosine_edge(zc[zlo:zhi].abs(), h - w / 2, h + w / 2)
    nu = torch.fft.rfftfreq(Lp, device=dev)
    # the weights shifted as the data are (the same Fourier phase, ringing included): the analytic slab_w(z - s) was up
    # to 0.7 % off the numerator's shifted weights (a constant map came out modulated along z)
    wS = torch.zeros(Lp, device=dev)
    wS[pad:pad + zhi - zlo] = weights
    FW = torch.fft.rfft(wS)
    den = torch.zeros(bz, device=dev)
    kmin = int(math.floor((zc[0] - h - w - 1) / rise_px))
    kmax = int(math.ceil((zc[-1] + h + w + 1) / rise_px))
    steps = []                                                 # (k, sub-voxel shift, output index of slab row 0, rows)
    for k in range(kmin, kmax + 1):
        s = k * rise_px
        i0 = int(math.floor(s))
        o0 = zlo - pad + i0
        ja, jb = max(0, -o0), min(Lp, bz - o0)
        if rows is not None:
            ja, jb = max(ja, int(rows[0]) - o0), min(jb, int(rows[1]) - o0)
        if ja < jb:
            steps.append((k, s - i0, o0, ja, jb))
    # screw steps in batches: one FFT for their sub-voxel z shifts, one bicubic rotation per point-group copy with the
    # slab's rows as channels (one grid per step). The same map to 1e-6; 1.0x (amyloid, box 384: big kernels already)
    # to 3.2x (TMV, rise 0.8 px, box 180: ~250 small steps) faster
    # C2 / C4 (square in-plane box): the screw copies summed once, then turned by 90 / 180 deg exactly (index moves
    # commute with the screw): n times fewer interpolations, no extra damping
    exact = n in (2, 4) and by == bx
    nm = 1 if exact else n
    # Preserve the FFT batch sizes and the order of additions across point-group copies.
    nb = max(1, min(16, int(1e8 // (Lp * by * bx * up * up))))

    # Upload the scalar geometry once. Constructing a CUDA tensor for each
    # batch would synchronize the stream with the preceding FFT and rotation.
    fractions = torch.tensor([step[1] for step in steps], dtype=torch.float32, device=dev)
    angles = torch.tensor([[step[0] * twist_deg + 360.0 * m / n for step in steps]
                           for m in range(nm)], device=dev)

    # Shift the normalization weights with the exact phases used for the data.
    # Keep individual inverse plans: batching can change cuFFT rounding.
    batches = []
    for i in range(0, len(steps), nb):
        bt = steps[i:i + nb]
        phase = torch.exp(-2j * math.pi * nu * fractions[i:i + nb, None])
        for (_, _, o0, ja, jb), spectrum in zip(bt, FW * phase):
            ws = torch.fft.irfft(spectrum, n=Lp)
            den[o0 + ja:o0 + jb] += n * ws[ja:jb]
        # z rows are independent channels, so sample only their requested union.
        lo, hi = min(step[3] for step in bt), max(step[4] for step in bt)
        batches.append((bt, phase[:, :, None, None], lo, hi))

    def grids(i: int) -> Iterator:
        for a in angles[:, i:i + nb]:
            yield _rotation_grid(by, bx, a, dev, up)

    # Only retain rotation grids across repeated axis searches on small boxes.
    cached = None
    if reuse and len(steps) * (nm * by * bx + len(nu)) * 8 <= (32 << 20):
        cached = [list(grids(i)) for i in range(0, len(steps), nb)]

    norm = den.clamp_min(1e-3)[:, None, None]
    mask = cylinder_mask(shape, apix, outer_a, inner_a, soft_a, dev) if outer_a else None

    def apply(v: torch.Tensor) -> torch.Tensor:
        t0 = time.time()
        num = torch.zeros_like(v)
        S = torch.zeros(Lp, by, bx, device=dev)
        S[pad:pad + zhi - zlo] = v[zlo:zhi] * weights[:, None, None]
        S = _upsample_xy(S, up)
        FS = torch.fft.rfft(S, dim=0)                              # (real data: half the spectrum, the same shifts)
        del S
        pack = (gpu.sm80_or_newer(dev) and FS.dtype == torch.complex64 and not FS.requires_grad
                and Lp * by * bx * up * up >= 1 << 20 and splat.enabled(FS))
        for j, (bt, phase, lo, hi) in enumerate(batches):
            # Combine cuFFT normalization with the transpose into spatial planes.
            sub = torch.fft.irfft(FS[None] * phase, n=Lp, dim=1, norm="forward" if pack else "backward")[:, lo:hi]
            if pack:
                pack = False
                with gpu.optional_kernel("helical slab transpose"):
                    sub = splat.slab_planes(sub, Lp)
                    pack = True
                if not pack:
                    sub = sub.mul(1.0 / Lp).contiguous()
            elif gpu.uses_cuda(sub.device):
                sub = sub.contiguous()
            for g in cached[j] if cached is not None else grids(j * nb):
                rot = F.grid_sample(sub, g, mode="bicubic", padding_mode="zeros", align_corners=False)
                for (_, _, o0, ja, jb), r in zip(bt, rot):
                    num[o0 + ja:o0 + jb] += r[ja - lo:jb - lo]
            del sub, rot, r, g
        if exact:
            num = sum(_rot90(num, q * 4 // n) for q in range(n))
        out = num / norm
        symmetrize_helical.last_dihedral_axis = None
        if dihedral:
            ax = dihedral_axis
            if isinstance(ax, str):
                fd = find_dihedral_axis(out, apix, rise_a, twist_deg, n, outer_a)
                ax = (fd["phi0_deg"], fd["z0_a"])
            out = dihedral_average(out, apix, *(ax or (0.0, 0.0)))
            symmetrize_helical.last_dihedral_axis = tuple(float(x) for x in (ax or (0.0, 0.0)))
        if mask is not None:
            out = out * mask
        if log:
            n_copies = len(steps) * n
            log(f"[helical] rise {rise_a:.4g} A, twist {twist_deg:.4g} deg, {sym}: {n_copies} copies from the central "
                f"{2 * h * apix:.0f} A, {time.time() - t0:.2f} s")
        return out

    return apply


def symmetrize_helical(vol, apix: float, rise_a: float, twist_deg: float, sym: str = "C1", z_percentage: float = 0.3,
                       outer_a: float | None = None, inner_a: float = 0.0, soft_a: float = 5.0, log=None,
                       dihedral_axis=None, edge_px: float | None = None, oversample: int | None = None,
                       rows: tuple | None = None):
    """The map with the helical symmetry imposed in real space (He & Scheres 2017): each voxel the mean of
    the map at its screw-equivalent positions inside the central z_percentage of the box (at least one rise thick,
    soft edges of edge_px, default SLAB_EDGE_PX). Each copy's sub-voxel z shift is a Fourier phase on the zero-padded
    slab, its rotation bicubic on the slab upsampled oversample x in-plane (default SLAB_UP; SLAB_UP_FINAL for a map
    that is reported): without both the map's shells past its data were filled from its in-band signal, identically
    in both half maps (see SLAB_EDGE_PX). sym: point group about the axis (Cn, Dn). outer_a / inner_a:
    a soft cylindrical mask on the result (radii A; RELION's helical_outer_diameter / 2). vol: (bz, b, b) tensor or
    array (numpy in, numpy out); the box need not be cubic along z.
    dihedral_axis (Dn): None - the 2-fold is x at z = 0; (phi0_deg, z0_a) - about that axis; "find" - the 2-fold of
    the screw-symmetrised map nearest x at z = 0 (find_dihedral_axis: a refinement's map drifts in phi and z, and a
    flip about the old axis then averages two misaligned copies); symmetrize_helical.last_dihedral_axis holds it.
    rows: (z0, z1) - only these output rows are needed (symmetry_cc's central slab): screw steps that add nothing to
    them are skipped, the rows' values unchanged, the others incomplete (a rise of 0.5 px in a 144 px box: half the
    steps). Cn only: a Dn map's 2-fold reads row 2 c - z, so rows is ignored for Dn."""
    is_np = not torch.is_tensor(vol)
    dev = gpu.default() if is_np else vol.device
    v = torch.as_tensor(np.asarray(vol) if is_np else vol, dtype=torch.float32).to(dev)
    bz, by, bx = v.shape
    n, dihedral = parse_point_group(sym)
    if dihedral:
        rows = None                                            # (the 2-fold reads the mirrored rows too)
    rise_px = rise_a / apix
    w = SLAB_EDGE_PX if edge_px is None else float(edge_px)   # soft edge of the central slab (px)
    h = max(0.5 * z_percentage * bz, 0.5 * rise_px + w)        # half thickness: every output z gets >= 1 copy
    if 2 * h + w > bz:
        if rise_px + 3 * w > bz:                               # (one rise and its edges: no z_percentage fits)
            raise ValueError(f"helical rise {rise_a} A does not fit the box ({bz} px of {apix} A)")
        raise ValueError(f"helical_z_percentage {z_percentage:g}: the central part and its soft edge ({w:g} px) do "
                         f"not fit the box ({bz} px) - at most {math.floor(100 * z_percentage_max(bz, w)) / 100:.2f} at this box")
    up = SLAB_UP if oversample is None else int(oversample)
    zc = torch.arange(bz, device=dev, dtype=torch.float32) - bz // 2
    slab_w = lambda z: _cosine_edge(z.abs(), h - w / 2, h + w / 2)   # noqa: E731 - weight of a source z (px)
    zlo, zhi = max(0, int(math.floor(bz // 2 - h - w))), min(bz, int(math.ceil(bz // 2 + h + w)) + 1)
    pad = 4
    extra = int((zhi - zlo) % 2 == 0)                          # an odd FFT length: no Nyquist bin to shift
    S = torch.zeros(zhi - zlo + 2 * pad + extra, by, bx, device=dev)
    S[pad:pad + zhi - zlo] = v[zlo:zhi] * slab_w(zc[zlo:zhi])[:, None, None]
    Lp = len(S)
    S = _upsample_xy(S, up)
    FS = torch.fft.rfft(S, dim=0)                              # (real data: half the spectrum, the same shifts)
    del S
    nu = torch.fft.rfftfreq(Lp, device=dev)[:, None, None]
    # the weights shifted as the data are (the same Fourier phase, ringing included): the analytic slab_w(z - s) was up
    # to 0.7 % off the numerator's shifted weights (a constant map came out modulated along z)
    wS = torch.zeros(Lp, device=dev)
    wS[pad:pad + zhi - zlo] = slab_w(zc[zlo:zhi])
    FW = torch.fft.rfft(wS)
    num = torch.zeros_like(v)
    den = torch.zeros(bz, device=dev)
    kmin = int(math.floor((zc[0] - h - w - 1) / rise_px))
    kmax = int(math.ceil((zc[-1] + h + w + 1) / rise_px))
    t0 = time.time()
    n_copies = 0
    steps = []                                                 # (k, sub-voxel shift, output index of slab row 0, rows)
    for k in range(kmin, kmax + 1):
        s = k * rise_px
        i0 = int(math.floor(s))
        o0 = zlo - pad + i0
        ja, jb = max(0, -o0), min(Lp, bz - o0)
        if rows is not None:
            ja, jb = max(ja, int(rows[0]) - o0), min(jb, int(rows[1]) - o0)
        if ja < jb:
            steps.append((k, s - i0, o0, ja, jb))
            ws = torch.fft.irfft(FW * torch.exp(-2j * math.pi * nu[:, 0, 0] * (s - i0)), n=Lp)
            den[o0 + ja:o0 + jb] += n * ws[ja:jb]
    # screw steps in batches: one FFT for their sub-voxel z shifts, one bicubic rotation per point-group copy with the
    # slab's rows as channels (one grid per step). The same map to 1e-6; 1.0x (amyloid, box 384: big kernels already)
    # to 3.2x (TMV, rise 0.8 px, box 180: ~250 small steps) faster
    # C2 / C4 (square in-plane box): the screw copies summed once, then turned by 90 / 180 deg exactly (index moves
    # commute with the screw): n times fewer interpolations, no extra damping
    exact = n in (2, 4) and by == bx
    nm = 1 if exact else n
    nb = max(1, min(16, int(1e8 // (Lp * by * bx * up * up))))
    for i in range(0, len(steps), nb):
        bt = steps[i:i + nb]
        f = torch.tensor([b_[1] for b_ in bt], device=dev, dtype=torch.float32)[:, None, None, None]
        sub = torch.fft.irfft(FS[None] * torch.exp(-2j * math.pi * nu[None] * f), n=Lp, dim=1)  # (B, Lp, up by, up bx)
        for m in range(nm):
            ang = torch.tensor([b_[0] * twist_deg + 360.0 * m / n for b_ in bt], device=dev)
            rot = F.grid_sample(sub, _rotation_grid(by, bx, ang, dev, up), mode="bicubic", padding_mode="zeros",
                                align_corners=False)
            for (_, _, o0, ja, jb), r in zip(bt, rot):
                num[o0 + ja:o0 + jb] += r[ja:jb]
            n_copies += len(bt) * (n if exact else 1)
        del sub
    if exact:
        num = sum(_rot90(num, q * 4 // n) for q in range(n))
    out = num / den.clamp_min(1e-3)[:, None, None]
    symmetrize_helical.last_dihedral_axis = None
    if dihedral:
        ax = dihedral_axis
        if isinstance(ax, str):
            fd = find_dihedral_axis(out, apix, rise_a, twist_deg, n, outer_a)
            ax = (fd["phi0_deg"], fd["z0_a"])
        out = dihedral_average(out, apix, *(ax or (0.0, 0.0)))
        symmetrize_helical.last_dihedral_axis = tuple(float(x) for x in (ax or (0.0, 0.0)))
    if outer_a:
        out = out * cylinder_mask(out.shape, apix, outer_a, inner_a, soft_a, dev)
    if log:
        log(f"[helical] rise {rise_a:.4g} A, twist {twist_deg:.4g} deg, {sym}: {n_copies} copies from the central "
            f"{2 * h * apix:.0f} A, {time.time() - t0:.2f} s")
    return out.cpu().numpy() if is_np else out


def symmetrize_reported(vol, apix: float, rise_a: float, twist_deg: float, sym: str = "C1",
                        z_percentage: float = 0.3, final: bool = True, log=None, **kw):
    """symmetrize_helical for a refinement's half maps: final (maps that are reported) with SLAB_UP_FINAL, else
    SLAB_UP. The upsampled slab takes ~4 x up^2 x its size on the GPU (box 512, z 0.3, up 3: ~7 GB at the peak): out of
    memory, the plain rotation instead (logged) - a refinement is never lost at its last step for it."""
    up = SLAB_UP_FINAL if final else SLAB_UP
    if up == SLAB_UP:
        return symmetrize_helical(vol, apix, rise_a, twist_deg, sym, z_percentage, oversample=up, **kw)

    def said(e_):
        if log:
            log(f"[helical] no GPU room for the {up}x oversampled symmetrisation: {SLAB_UP}x (the shells past the data "
                f"may hold symmetrisation artefacts; the FSC guard reads the resolution before any rise)")
    # (the smaller slab after the except block: inside it the failed attempt's slab was still held, gpu.retry_on_oom)
    return gpu.retry_on_oom(
        lambda: symmetrize_helical(vol, apix, rise_a, twist_deg, sym, z_percentage, oversample=up, **kw),
        lambda: symmetrize_helical(vol, apix, rise_a, twist_deg, sym, z_percentage, oversample=SLAB_UP, **kw),
        on_oom=said)


def _shift_z(v: torch.Tensor, dz_px: float) -> torch.Tensor:
    """out(z) = v(z - dz) along axis 0 (sub-voxel by a Fourier phase on the zero-padded box: no wrap-around of the
    ends beyond the pad; the rows shifted in from outside are 0)."""
    if abs(dz_px) < 1e-6:
        return v
    bz = v.shape[0]
    pad = int(math.ceil(abs(dz_px))) + 2
    L = bz + 2 * pad
    nu = torch.fft.fftfreq(L, device=v.device)[:, None, None]
    S = torch.fft.fft(F.pad(v, (0, 0, 0, 0, pad, pad)), dim=0)
    return torch.fft.ifft(S * torch.exp(-2j * math.pi * nu * dz_px), dim=0).real[pad:pad + bz]


def dihedral_average(v: torch.Tensor, apix: float, phi0_deg: float = 0.0, z0_a: float = 0.0) -> torch.Tensor:
    """The mean of a map and its copy turned 180 deg about the axis perpendicular to z at azimuth phi0 and height z0
    (r, phi, z) -> (r, 2 phi0 - phi, 2 z0 - z): F(r) = Rz(2 phi0) F0 r + 2 z0 e_z, F0 = (x, -y, -z). Voxels about the
    box centre b//2."""
    bz, by, bx = v.shape
    h = v
    if abs(phi0_deg) > 1e-6:                                   # h(r) = v(Rz(2 phi0) r): bicubic per z slice
        h = F.grid_sample(v[None], _rotation_grid(by, bx, torch.tensor([-2.0 * phi0_deg]), v.device), mode="bicubic",
                          padding_mode="zeros", align_corners=False)[0]
    h = _shift_z(h, -2.0 * z0_a / apix)                        # h(r) = v(Rz r + 2 z0 e_z)
    f = torch.roll(torch.flip(h, (0, 1)), shifts=(1 - bz % 2, 1 - by % 2), dims=(0, 1))   # h(F0 r)
    return 0.5 * (v + f)


def find_dihedral_axis(vol, apix: float, rise_a: float, twist_deg: float, n: int = 1,
                       outer_a: float | None = None) -> dict:
    """The 2-fold axis perpendicular to z of a helically symmetric map nearest x at z = 0: the 2-folds of a Dn helix
    sit at (phi0 + j twist / 2 + 180 m / n, z0 + j rise / 2), so the window |z| <= rise / 4, |phi| <= 90 / n holds one
    of them; searched there on CylindricalCorrelation(flip=True), the grid's best refined by a parabola in each
    direction. Returns dict(phi0_deg, z0_a, cc, cc_at_origin)."""
    cc = CylindricalCorrelation(vol, apix, r_outer_a=outer_a, z_fraction=0.6, flip=True)
    dev = cc.dev
    sp, sz = max(0.1, 0.1 * cc.width_phi_deg), max(0.02, 0.25 * apix / cc.up)
    pp = torch.arange(-90.0 / n, 90.0 / n + 1e-9, sp, device=dev)
    zz = torch.arange(-0.25 * rise_a, 0.25 * rise_a + 1e-9, sz, device=dev)

    def f(P, Z):
        out = torch.zeros_like(P)
        for m in range(n):
            out += cc.flip_at(P + 180.0 * m / n, Z)
        return out / n
    P, Z = torch.meshgrid(pp, zz, indexing="ij")
    S = f(P, Z)
    i = int(torch.argmax(S))
    ip, iz = i // len(zz), i % len(zz)
    phi0, z0 = float(pp[ip]), float(zz[iz])
    for k, (grid, j, step) in enumerate(((pp, ip, sp), (zz, iz, sz))):
        if 0 < j < len(grid) - 1:
            l0, l1, l2 = (float(S[ip + d, iz]) if k == 0 else float(S[ip, iz + d]) for d in (-1, 0, 1))
            c = l0 - 2 * l1 + l2
            if c < 0:
                off = max(-0.5, min(0.5, 0.5 * (l0 - l2) / c)) * step
                phi0, z0 = (phi0 + off, z0) if k == 0 else (phi0, z0 + off)
    best = float(f(torch.tensor([phi0], device=dev), torch.tensor([z0], device=dev))[0])
    org = float(f(torch.zeros(1, device=dev), torch.zeros(1, device=dev))[0])
    return dict(phi0_deg=round(phi0, 4), z0_a=round(z0, 4), cc=round(best, 4), cc_at_origin=round(org, 4))


# --------------------------------------------------------------------------- finding the symmetry in a map
@dataclass
class HelicalCandidate:
    rise_a: float
    twist_deg: float
    score: float                    # mean normalised correlation of the map with its copies at k = 1..k_max
    k_max: int                      # screw steps the score used
    score_k1: float = float("nan")  # the same at k = 1 only
    note: str = ""

    def as_dict(self) -> dict:
        return dict(rise_a=round(self.rise_a, 4), twist_deg=round(self.twist_deg, 4), score=round(self.score, 4),
                    k_max=self.k_max, score_k1=round(self.score_k1, 4), note=self.note)


def _nice(n: int) -> int:
    n = int(max(8, n))
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class CylindricalCorrelation:
    """The normalised correlation C(dphi, dz) of a map with its copy rotated by dphi about z and moved by dz along
    it, for all lags at once (see the module docstring). Lags on a grid upsampled `up` times (exact band-limited
    interpolation of the correlation by zero padding); between grid points bilinear. flip=True: also the correlation
    with the copy turned by a 2-fold axis perpendicular to z (flip_at: for every axis azimuth and height at once, the
    same samples convolved instead of correlated)."""

    def __init__(self, vol, apix: float, r_inner_a: float = 0.0, r_outer_a: float | None = None,
                 z_fraction: float = 0.9, res_a: float | None = None, up: int = 4, dev=None, flip: bool = False):
        dev = dev or (vol.device if torch.is_tensor(vol) else gpu.default())
        v = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(dev)
        bz, by, bx = v.shape
        if res_a:
            v = _lowpass(v, apix, res_a)
        b = min(by, bx)
        r_out = min(r_outer_a / apix if r_outer_a else 0.45 * b, 0.5 * b - 1.5)
        r_in = max(r_inner_a / apix, 1.0)
        r = torch.arange(r_in, r_out + 1e-6, 1.0, device=dev)
        nphi = _nice(int(math.ceil(2 * math.pi * r_out / 0.7)))
        nzh = int(math.floor(0.5 * z_fraction * bz))
        z = torch.arange(-nzh, nzh + 1, device=dev, dtype=torch.float32)
        phi = torch.arange(nphi, device=dev, dtype=torch.float32) * (2 * math.pi / nphi)
        nz = len(z)
        Lz = _nice(2 * nz)
        gz = ((z + bz // 2 + 0.5) / bz * 2 - 1)[None, None, :].expand(-1, nphi, -1)
        Pw = torch.zeros(nphi, Lz // 2 + 1, device=dev)
        Cv = torch.zeros(nphi, Lz // 2 + 1, device=dev, dtype=torch.complex64) if flip else None
        E = torch.zeros(nz, device=dev)
        cr = max(1, int(4e6 // (nphi * nz)))                    # radii per pass (box 384 at once: 5 GB)
        for i in range(0, len(r), cr):
            rr = r[i:i + cr]
            X, Y = rr[:, None] * phi.cos()[None], rr[:, None] * phi.sin()[None]          # (nr, nphi)
            g = torch.stack([((X + bx // 2 + 0.5) / bx * 2 - 1)[..., None].expand(-1, -1, nz),
                             ((Y + by // 2 + 0.5) / by * 2 - 1)[..., None].expand(-1, -1, nz),
                             gz.expand(len(rr), -1, -1)], -1)
            Vc = F.grid_sample(v[None, None], g[None], mode="bilinear", align_corners=False)[0, 0]   # (nr, nphi, nz)
            Vc = Vc - Vc.mean(1, keepdim=True)                 # the cylindrical average of every (r, z): no lattice
            Vc = Vc * torch.sqrt(rr)[:, None, None]            # area element r dr dphi dz
            Fc = torch.fft.rfft2(Vc, s=(nphi, Lz))
            Pw += (Fc.real ** 2 + Fc.imag ** 2).sum(0)         # (nphi, Lz // 2 + 1)
            if flip:
                Cv += (Fc * Fc).sum(0)                         # convolution: sum V(phi, z) V(P - phi, Z - z)
            E += (Vc ** 2).sum((0, 1))                         # energy per z slice
            del g, Vc, Fc
        # upsampled inverse: zero-padded spectrum
        h = nphi // 2
        kz = Lz // 2                                           # the Nyquist columns / rows are dropped (one-sided)

        def upsampled(S):
            U = torch.zeros(up * nphi, up * Lz // 2 + 1, device=dev, dtype=S.dtype)
            U[:h, :kz] = S[:h, :kz]
            U[-(nphi - h - 1):, :kz] = S[h + 1:, :kz]
            return torch.fft.irfft2(U, s=(up * nphi, up * Lz)) * (up * up)
        corr = upsampled(Pw)
        self.conv = upsampled(Cv) if flip else None
        self.nzh = nzh
        cs = torch.cat([torch.zeros(1, device=dev), torch.cumsum(E, 0)])
        self.corr, self.cs, self.nz, self.up, self.nphi, self.Lz = corr, cs, nz, up, nphi, Lz
        self.apix, self.dev = apix, dev
        self.r_a = (r_in * apix, r_out * apix)
        self.z_extent_a = (nz - 1) * apix
        self.max_lag_a = 0.75 * self.z_extent_a                # lags beyond: overlap < 25 % of the z range
        self.E0 = float(cs[-1])
        # width of the lag-0 peak (A along z, deg along phi), half maximum: sets the steps of the searches
        c0 = self.at(torch.zeros(1, device=dev), torch.zeros(1, device=dev))
        zz = torch.linspace(0, 0.25 * self.z_extent_a, 400, device=dev)
        cz = self.at(torch.zeros_like(zz), zz)
        self.width_z_a = float(zz[int(torch.nonzero(cz < 0.5 * c0).flatten()[0])]) if (cz < 0.5 * c0).any() else apix
        aa = torch.linspace(0, 90, 900, device=dev)
        ca = self.at(aa, torch.zeros_like(aa))
        self.width_phi_deg = float(aa[int(torch.nonzero(ca < 0.5 * c0).flatten()[0])]) if (ca < 0.5 * c0).any() else 1.0

    def _energy(self, l: torch.Tensor) -> torch.Tensor:
        """sqrt(E1 E2) of the slices overlapping at lag l (px, >= 0, fractional)."""
        n = self.nz
        l = l.clamp(0, n - 1)
        cs = self.cs

        def S(x):                                               # sum of E over slices [0, x), x fractional
            i = x.floor().long().clamp(0, n - 1)
            return cs[i] + (x - i) * (cs[i + 1] - cs[i])
        e1 = S(n - l)                                           # slices [0, n - l)
        e2 = cs[-1] - S(l)                                      # slices [l, n)
        return (torch.sqrt(e1.clamp_min(0)) * torch.sqrt(e2.clamp_min(0))).clamp_min(1e-10)

    def at(self, dphi_deg: torch.Tensor, dz_a: torch.Tensor) -> torch.Tensor:
        """C at lags (any shape; dz may be negative: C(-a, -z) = C(a, z))."""
        neg = dz_a < 0
        dphi = torch.where(neg, -dphi_deg, dphi_deg)
        lz = torch.where(neg, -dz_a, dz_a) / self.apix          # px
        up, NP, NZ = self.up, self.up * self.nphi, self.up * self.Lz
        fp = torch.remainder(dphi / 360.0 * NP, NP)
        fz = lz * up
        p0, z0 = fp.floor(), fz.floor()
        wp, wz = fp - p0, fz - z0
        p0, z0 = p0.long() % NP, z0.long().clamp(0, NZ - 2)
        p1 = (p0 + 1) % NP
        c = self.corr
        val = ((1 - wp) * (1 - wz) * c[p0, z0] + wp * (1 - wz) * c[p1, z0] + (1 - wp) * wz * c[p0, z0 + 1]
               + wp * wz * c[p1, z0 + 1])
        out = val / self._energy(lz)
        return torch.where(lz > self.nz - 2, torch.zeros_like(out), out)

    def flip_at(self, phi0_deg: torch.Tensor, z0_a: torch.Tensor) -> torch.Tensor:
        """Correlation of the map with its copy turned by 180 deg about the axis perpendicular to z at azimuth phi0 and
        height z0 ((r, phi, z) -> (r, 2 phi0 - phi, 2 z0 - z); CylindricalCorrelation(flip=True)). Normalised by the
        whole energy: for |z0| much less than the z extent (the 2-fold axes of a helix repeat every half rise)."""
        up, NP, NZ = self.up, self.up * self.nphi, self.up * self.Lz
        fp = torch.remainder(2 * phi0_deg / 360.0 * NP, NP)
        fz = (2 * z0_a / self.apix + 2 * self.nzh) * up
        p0, z0 = fp.floor(), fz.floor()
        wp, wz = fp - p0, fz - z0
        p0, z0 = p0.long() % NP, z0.long().clamp(0, NZ - 2)
        p1 = (p0 + 1) % NP
        c = self.conv
        val = ((1 - wp) * (1 - wz) * c[p0, z0] + wp * (1 - wz) * c[p1, z0] + (1 - wp) * wz * c[p0, z0 + 1]
               + wp * wz * c[p1, z0 + 1])
        return val / max(self.E0, 1e-20)

    def score(self, rise_a: torch.Tensor, twist_deg: torch.Tensor, K: int, n: int = 1) -> torch.Tensor:
        """Mean of C(k twist + 360 m / n, k rise) over k = 1..K (only lags within max_lag_a) and m: (N,)."""
        rise_a, twist_deg = rise_a.reshape(-1), twist_deg.reshape(-1)
        k = torch.arange(1, K + 1, device=self.dev, dtype=torch.float32)
        lz = rise_a[:, None] * k[None]
        tot = torch.zeros(len(rise_a), device=self.dev)
        cnt = (lz <= self.max_lag_a).float()
        for m in range(n):
            c = self.at(twist_deg[:, None] * k[None] + 360.0 * m / n, lz)
            tot += (c * cnt).sum(1)
        return tot / (n * cnt.sum(1)).clamp_min(1)

    def k_max(self, rise_a: float) -> int:
        return max(1, int(math.floor(self.max_lag_a / rise_a)))


def _local_maxima(S: torch.Tensor, n: int, size: int = 5) -> list[tuple[int, int]]:
    """Up to n local maxima (i, j) of a 2D score grid, best first."""
    mp = F.max_pool2d(S[None, None], size, 1, size // 2)[0, 0]
    pk = torch.nonzero((S >= mp) & torch.isfinite(S))
    if not len(pk):
        return []
    v = S[pk[:, 0], pk[:, 1]]
    o = torch.argsort(v, descending=True)[:n]
    return [tuple(int(x) for x in pk[i]) for i in o]


def _refine(cc: CylindricalCorrelation, rise: float, twist: float, rise_range, twist_range, n: int,
            steps: int = 21) -> tuple[float, float, float, int]:
    """Continuation K = 2, 4, ..., K_max: a local grid search at each K, half widths = the lag-0 peak's / K."""
    Kmax = cc.k_max(rise)
    dev = cc.dev
    K = 1
    while True:
        K = min(Kmax, 2 * K)
        # (a quasi-continuous density along z - amyloid at ~4 A - has a lag-0 peak wider than its rise)
        dr = max(min(cc.width_z_a, 0.4 * rise) / K, 0.002 * rise)
        dt = max(cc.width_phi_deg / K, 1e-3)
        for _ in range(2):                                     # the grid, then a finer one about its best
            rr = torch.linspace(max(rise_range[0], rise - dr), min(rise_range[1], rise + dr), steps, device=dev)
            tt = torch.linspace(max(twist_range[0], twist - dt), min(twist_range[1], twist + dt), steps, device=dev)
            R_, T_ = torch.meshgrid(rr, tt, indexing="ij")
            s = cc.score(R_, T_, K, n)
            i = int(torch.argmax(s))
            rise, twist = float(R_.reshape(-1)[i]), float(T_.reshape(-1)[i])
            dr, dt = 2.5 * dr / steps, 2.5 * dt / steps
        if K >= Kmax:
            break
    best = float(cc.score(torch.tensor([rise], device=dev), torch.tensor([twist], device=dev), Kmax, n)[0])
    return rise, twist, best, Kmax


def search_helical_symmetry(vol, apix: float, rise_range: tuple[float, float] = (1.5, 100.0),
                            twist_range: tuple[float, float] = (-180.0, 180.0), sym: str = "C1",
                            r_inner_a: float = 0.0, r_outer_a: float | None = None, z_fraction: float = 0.9,
                            res_a: float | None = None, n_candidates: int = 5, log=print):
    """Rise and twist of a map's helical symmetry within the given ranges (A, deg; the helical axis on z through the
    box centre): candidates (HelicalCandidate, best first) and info (the correlation landscape for search_figure,
    peak widths, Cn scores about the axis, timing). sym: the point group about the axis the map is known to have
    (twist then modulo 360 / n). res_a: low-pass the map first (A; a rise below it cannot be seen - amyloids at
    4.75 A need a map better than ~4 A, else only the ratio twist / rise, the crossover, is defined)."""
    t0 = time.time()
    n, _ = parse_point_group(sym)
    cc = CylindricalCorrelation(vol, apix, r_inner_a, r_outer_a, z_fraction, res_a)
    dev = cc.dev
    lo, hi = max(rise_range[0], 0.5 * apix), min(rise_range[1], cc.max_lag_a)
    if lo > rise_range[0] and log:
        log(f"[helical] rises below half a pixel ({lo:.2f} A) are not searched: resample the map to a finer pixel for "
            f"them")                                 # (TMV's 1.408 A rise was outside the window on a 2.9 A/px map)
    if lo >= hi:
        raise ValueError(f"rise range {rise_range} A: the map's usable z extent is {cc.max_lag_a:.0f} A")
    twist_range = (max(twist_range[0], -180.0), min(twist_range[1], 180.0))
    # K = 1 over the window, on the correlation's own grid
    dz = apix / cc.up
    dp = 360.0 / (cc.up * cc.nphi)
    rr = torch.arange(lo, hi + 1e-9, dz, device=dev)
    tt = torch.arange(twist_range[0], twist_range[1] + 1e-9, dp, device=dev)
    R_, T_ = torch.meshgrid(rr, tt, indexing="ij")
    S1 = cc.score(R_, T_, 1, n).reshape(R_.shape)
    peaks = _local_maxima(S1, 4 * n_candidates, size=max(3, int(round(cc.width_phi_deg / dp)) | 1))
    cands = []

    def add(c: HelicalCandidate):                              # one candidate per lattice point
        tol_r = min(0.5 * cc.width_z_a, 0.1 * c.rise_a)
        tol_t = 0.5 * cc.width_phi_deg / max(1, c.k_max) ** 0.5
        if not any(abs(o.rise_a - c.rise_a) < tol_r and abs(wrap_deg(o.twist_deg - c.twist_deg)) < tol_t
                   for o in cands):
            cands.append(c)
    for i, j in peaks:
        r1, w1, s, K = _refine(cc, float(rr[i]), float(tt[j]), (lo, hi), twist_range, n)
        add(HelicalCandidate(r1, float(wrap_deg(w1)), s, K, float(S1[i, j])))
    cands.sort(key=lambda c: -c.score)
    # sub-multiples of the best: (rise / m, (twist + 360 j) / m) - the multiples of a lattice score too
    if cands:
        top = cands[0]
        for m in range(2, 7):
            r_m = top.rise_a / m
            if r_m < lo:
                break
            for j in range(m):
                t_m = float(wrap_deg((top.twist_deg + 360.0 * j) / m))
                if not twist_range[0] <= t_m <= twist_range[1]:
                    continue
                r1, w1, s, K = _refine(cc, r_m, t_m, (lo, hi), twist_range, n)
                if s >= 0.9 * top.score:
                    add(HelicalCandidate(r1, float(wrap_deg(w1)), s, K, float("nan"),
                                         note=f"1/{m} of the rise of the best peak"))
        # the fundamental: the smallest rise scoring within 10 % of the best
        good = [c for c in cands if c.score >= 0.9 * max(c_.score for c_ in cands)]
        fund = min(good, key=lambda c: c.rise_a)
        cands.remove(fund)
        cands.sort(key=lambda c: -c.score)
        cands.insert(0, fund)
    cn = {}
    for m in range(2, 13):                                     # Cn about the axis: C(360 / m, 0) vs C(180 / m, 0)
        a = torch.tensor([360.0 / m, 180.0 / m], device=dev)
        s = cc.at(a, torch.zeros(2, device=dev))
        cn[f"C{m}"] = (round(float(s[0]), 3), round(float(s[1]), 3))
    land = S1.cpu().numpy().astype(np.float32)
    info = dict(seconds=round(time.time() - t0, 2), width_z_a=round(cc.width_z_a, 3),
                width_phi_deg=round(cc.width_phi_deg, 3), z_extent_a=round(cc.z_extent_a, 1),
                radii_a=tuple(round(x, 1) for x in cc.r_a), cn_scores=cn,
                landscape=land, rise_axis=rr.cpu().numpy(), twist_axis=tt.cpu().numpy())
    cands = cands[:n_candidates]
    if log and cands:
        c = cands[0]
        log(f"[helical] search: rise {c.rise_a:.3f} A, twist {c.twist_deg:.3f} deg (score {c.score:.3f} over "
            f"{c.k_max} steps; next {cands[1].score:.3f} at {cands[1].rise_a:.2f} A / {cands[1].twist_deg:.2f} deg)"
            if len(cands) > 1 else f"[helical] search: rise {c.rise_a:.3f} A, twist {c.twist_deg:.3f} deg "
            f"(score {c.score:.3f})")
    return cands, info


def symmetry_cc(vol, apix: float, rise_a: float, twist_deg: float, sym: str = "C1", z_percentage: float = 0.3,
                outer_a: float | None = None) -> float:
    """Correlation of a map with its helically symmetrised self in the central z_percentage (a check of a found or
    given symmetry; a wrong one averages density away)."""
    v = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32)
    v = v.to(gpu.default() if not torch.is_tensor(vol) else vol.device)
    return _symmetry_scorer(v, apix, rise_a, twist_deg, sym, z_percentage, outer_a, reuse=False)(v)


def _symmetry_scorer(
    v: torch.Tensor, apix: float, rise_a: float, twist_deg: float, sym: str, z_percentage: float,
    outer_a: float | None,
    *, reuse: bool = True,
) -> Callable:
    """Score maps in the same frame, retaining only geometry between calls."""
    h = max(1, int(0.5 * z_percentage * len(v)))
    rows = (len(v) // 2 - h, len(v) // 2 + h)
    slab = slice(*rows)
    apply = _screw_operator(v.shape, v.device, apix, rise_a, twist_deg, sym, z_percentage, None,
                            rows=rows, reuse=reuse)
    mask = cylinder_mask(v[slab].shape, apix, outer_a, dev=v.device) if outer_a else None

    def score(moved: torch.Tensor) -> float:
        a, b = moved[slab], apply(moved)[slab]
        if mask is not None:
            # The cylinder masks the symmetrized map, then both correlation inputs.
            a, b = a * mask, (b * mask) * mask
        return _slab_cc(a, b)

    return score


def _slab_cc(a: torch.Tensor, b: torch.Tensor) -> float:
    # in float64: torch's float32 norm on the CPU was 4.6e-5 high on a 64 px map (the GPU's and float64's agree to 1e-9),
    # which lowered the correlation by 1e-4 and made in_frame's 1e-5 comparisons a matter of rounding (a 0.25 deg tilt
    # of an untouched map read as better)
    a, b = gpu.exact(a), gpu.exact(b)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


# --------------------------------------------------------------------------- 2D: layer lines of a side view
def straighten(img, psi_deg: float) -> np.ndarray:
    """A 2D image (b, b) rotated so that a filament along in-plane angle psi (RELION's psi prior: the helical axis
    projects along (-cos psi, sin psi), filament.psi_from_direction) lies along x."""
    t = torch.as_tensor(np.asarray(img), dtype=torch.float32)
    b = t.shape[-1]
    # the axis direction d = (-cos psi, sin psi) has image angle 180 - psi: rotate the image by psi - 180
    g = _rotation_grid(b, b, torch.tensor([psi_deg - 180.0]), t.device)
    return F.grid_sample(t[None, None], g, mode="bicubic", align_corners=False)[0, 0].numpy()


def layer_lines(img, apix: float, psi_deg: float | None = None, width_a: float | None = None) -> dict:
    """Layer-line spectrum of a side view (filament along x, or along psi_deg if given): the amplitude spectrum
    |F(Z, R)| (Z along the axis, R across), its sum over R per Z (the layer-line profile), and the Z of its peaks.
    width_a: the filament diameter (default: from the projected density's extent across the axis)."""
    im = np.asarray(img, np.float64) if psi_deg is None else straighten(img, psi_deg).astype(np.float64)
    b = im.shape[0]
    y = np.arange(b) - b // 2
    prof = im.mean(1)                                          # across the axis (rows)
    if width_a is None:
        p = prof - np.median(prof)
        inside = np.flatnonzero(p > 0.25 * p.max())
        width_a = float((inside.max() - inside.min() + 1) * apix) if len(inside) else 0.5 * b * apix
    win_y = np.exp(-0.5 * (y / max(1.0, 0.75 * width_a / apix)) ** 4)     # across: the filament only
    win_x = np.hanning(b)                                                  # along: no box-edge streak
    x = (im - im.mean()) * win_y[:, None] * win_x[None, :]
    Fa = np.abs(np.fft.fftshift(np.fft.fft2(x)))               # rows: R (across), columns: Z (along x)
    Z = np.fft.fftshift(np.fft.fftfreq(b, d=apix))
    pz = Fa[np.abs(y) > 0].sum(0) + 0.0                        # every R but the equator's own row is in
    pz = pz / np.median(pz[Z > 0]) if np.any(Z > 0) else pz
    half = Z > 1.0 / (0.5 * b * apix)                          # beyond the box's own lowest lines
    zz, pp = Z[half], pz[half]
    loc = np.flatnonzero((pp[1:-1] > pp[:-2]) & (pp[1:-1] >= pp[2:])) + 1
    loc = loc[np.argsort(-pp[loc])]
    # where along R each line peaks (A^-1, +R and -R folded): J_n's first maximum is at 2 pi r R ~ n + 0.81 n^(1/3),
    # so a line peaking at R holds no order above what the filament's outer radius allows (layer_line_candidates)
    col = np.flatnonzero(half)[loc][:20]
    fold = np.zeros((b // 2 + 1, len(col)))
    np.add.at(fold, np.abs(y), Fa[:, col])
    r_peaks = np.argmax(fold, 0) / (b * apix)
    return dict(amplitude=Fa.astype(np.float32), Z=Z, profile=pz, peaks_z=zz[loc][:20], peak_heights=pp[loc][:20],
                r_peaks=r_peaks, width_a=width_a, apix=apix)


def layer_line_candidates(ll: dict, rise_range: tuple[float, float],
                          twist_range: tuple[float, float] = (0.0, 180.0), n_lines: int = 6, max_order: int = 12,
                          n_candidates: int = 10, rise_step_a: float = 0.0,
                          use_r_peaks: bool = True) -> list[HelicalCandidate]:
    """|twist| / rise pairs (grid: rise in quarter pixels, twist in 0.25 deg) ranked by how well their allowed layer
    lines (Z = n twist / (360 rise) + m / rise, |n|, |m| <= max_order; per line its lowest Bessel order) explain the
    n_lines strongest observed ones: observed lines matched within 0.6 Fourier pixel, minus 0.5 per predicted
    low-order line (|n| <= 2, the strongest at any radius) not observed, minus 0.02 per predicted line (fewer lines,
    a simpler lattice, first). A filter for the 3D search, not an answer. rise_step_a: the rise grid (0: a quarter
    pixel). use_r_peaks: an observed line counts only for a lattice whose lowest order there could peak as far out as
    it does (J_n's first maximum within 2 pi (width / 2) R_peak, x 1.15). Tests: a 22 A / 60 deg side view in a 384 A
    box ranks the truth 13th of ~22,000 (16th without use_r_peaks); in a 192 A box the lines are too few to rank it.
    TMV 2D class averages (2.9 A/px, 330 A box; rise 1.2-1.7 A by 0.002 A, twist by 0.25 deg): the truth (1.408 A,
    22.03 deg) outscored by 0.46 % of the grid without, 0.04 % with (3 of 4 classes; best candidate 1.39 A /
    22.05 deg)."""
    rises = np.arange(rise_range[0], rise_range[1] + 1e-9, rise_step_a or 0.25 * ll["apix"])
    tws = np.arange(max(0.05, twist_range[0]), twist_range[1] + 1e-9, 0.25)
    R_, T_ = (a.reshape(-1) for a in np.meshgrid(rises, tws, indexing="ij"))
    s, n_pred = layer_line_scores(ll, R_, T_, n_lines, max_order, use_r_peaks)
    if s is None:
        return []
    idx = np.flatnonzero(n_pred > 0)
    idx = idx[np.argsort(-s[idx], kind="stable")][:n_candidates]
    return [HelicalCandidate(float(R_[i]), float(T_[i]), float(s[i]), 0, note="layer lines (|twist| only)")
            for i in idx]


def layer_line_scores(ll: dict, rises, twists, n_lines: int = 6, max_order: int = 12, use_r_peaks: bool = True,
                      cn: int = 1):
    """layer_line_candidates' score of given (rise, twist) pairs (arrays of one length; |twist| is used: one projection
    cannot tell the hands apart): (scores, number of predicted lines) or (None, None) without observed lines. cn: the
    helix has Cn about its axis (Bessel orders only multiples of n)."""
    apix, b = ll["apix"], len(ll["Z"])
    dZ = 1.0 / (b * apix)
    obs = np.asarray(ll["peaks_z"][:n_lines])
    if not len(obs):
        return None, None
    R_ = np.asarray(rises, np.float64).reshape(-1)
    T_ = np.maximum(np.abs(np.asarray(twists, np.float64).reshape(-1)), 0.05)
    zmax = float(obs.max()) + 2 * dZ
    # every (rise, twist) at once: the allowed lines Z = n t / (360 rise) + m / rise up to zmax, on the Fourier grid
    # (key = round(Z / dZ)), each with its lowest |n|; observed lines matched by key (vectorised: 22k candidates x
    # 625 (n, m) took 3.9 s as Python loops)
    nn, mm = (a.reshape(-1) for a in np.meshgrid(np.arange(-max_order, max_order + 1),
                                                 np.arange(-max_order, max_order + 1), indexing="ij"))
    if cn > 1:
        keep = nn % cn == 0
        nn, mm = nn[keep], mm[keep]
    kmax = int(round(zmax / dZ)) + 1
    o = np.full((len(R_), kmax + 1), 99, np.int16)            # lowest |n| per (candidate, line key); 99: no line
    for i in range(0, len(R_), 4096):
        r, t = R_[i:i + 4096, None], T_[i:i + 4096, None]
        z = nn[None] * t / (360.0 * r) + mm[None] / r
        ok = (z >= dZ) & (z <= zmax)
        bb, j = np.nonzero(ok)
        np.minimum.at(o, (i + bb, np.round(z[bb, j] / dZ).astype(np.int64)), np.abs(nn[j]).astype(np.int16))
    present = o < 99
    keys = np.arange(kmax + 1) * dZ
    near = np.abs(keys[:, None] - obs[None, :]) <= 0.6 * dZ        # (key, observed line) within the tolerance
    if use_r_peaks and "r_peaks" in ll:
        from scipy.special import jnp_zeros
        xn = np.array([0.0] + [float(jnp_zeros(n, 1)[0]) for n in range(1, max_order + 1)])
        rp = np.asarray(ll["r_peaks"][:len(obs)])
        nmax = np.array([int(np.flatnonzero(xn <= 1.15 * 2 * math.pi * 0.5 * ll["width_a"] * r + 1e-9).max())
                         for r in rp])
        hits = np.zeros(len(R_), np.int64)
        for i in range(len(obs)):
            hits += ((o[:, near[:, i]] <= nmax[i]).any(1)).astype(np.int64)
    else:
        hits = (present.astype(np.float32) @ near.astype(np.float32) > 0).sum(1)
    miss = (present & (o <= 2) & ~near.any(1)[None]).sum(1)
    n_pred = present.sum(1)
    return hits - 0.5 * miss - 0.02 * n_pred, n_pred


# --------------------------------------------------------------------------- helical refinement
@dataclass
class HelicalRefine:
    """Helical symmetry and priors for refine_particles(helical=...) (see the module docstring). Per-particle arrays are
    in refine_particles' particle order."""
    rise_a: float
    twist_deg: float
    sym: str = "C1"                     # point group about the axis (Cn, Dn)
    z_percentage: float = 0.3           # central part of the box the symmetry is imposed from, and the FSC's mask
    outer_a: float = 0.0                # outer radius (A) of the cylinder masks (0: 0.45 of the box)
    inner_a: float = 0.0                # inner radius (A; a lumen)
    tilt_range_deg: float = 15.0        # tilt within 90 +- this
    psi_range_deg: float = 10.0         # the axis in the image within this of the psi prior (either polarity)
    perp_range_a: float = 5.0           # shift across the axis within this of the start (A)
    search: bool = False                # refine rise / twist every iteration (RELION's helical_symmetry_search): on the
    #                                     joined halves' mean, then on each half's unsymmetrised map
    search_below_a: float = 0.0         # ... only once the halves are finer than this (A; 0: every iteration, RELION's)
    search_rise_frac: float = 0.02      # ... per-iteration window about the last values: rise +- this fraction, twist +-
    search_twist_deg: float = 1.0       #     search_twist_deg (coarse to fine inside it), clipped to the bounds below
    rise_min_a: float = 0.0             # ... bounds for the whole run (RELION's --helical_rise_min / _max, twist_min /
    rise_max_a: float = 0.0             #     _max); 0: the start +- BOUND_RISE_FRAC / BOUND_TWIST_DEG (one twist
    #                                     bound at 0 beside a given one: that default, never past 0 deg)
    twist_min_deg: float = 0.0
    twist_max_deg: float = 0.0
    at_bound: list = field(default_factory=list)     # the bounds the last AT_BOUND_LAST searches ended on (rise_min ...)
    bound_recent: list = field(default_factory=list)  # (those searches' at_bound lists)
    unresolved: object = None           # (resolution, subunit spacing) A when the last search's map did not resolve the
    #                                     lattice's nearest subunits (SEARCH_RESOLVE), else None
    vote: bool = True                   # per-filament polarity voting after every iteration
    track: object = None                # (n,) A: each segment's position along its filament (rlnHelicalTrackLengthAngst)
    step_a: float = 0.0                 # the segment step of the picking (A; neighbour_table breaks a filament at gaps)
    register: bool = False              # every iteration, each segment also scored at the lattice phase its neighbours
    #                                     predict (register_candidates), taken when it scores better
    sigma_tilt_deg: float = 0.0         # Gaussian priors (0: none; the hard ranges above still apply): tilt about 90 ...
    sigma_psi_deg: float = 0.0          # ... the axis about the psi prior ...
    sigma_perp_a: float = 0.0           # ... the shift across the axis about the start
    smooth: bool = False                # ... centred on the segment's neighbours' tilt / axis / shift across instead
    sigma_phase_deg: float = 0.0        # ... with smooth: the lattice phase about the neighbours' prediction
    lock_iters: int = 0                 # first iterations both halves align to their mean, low-passed to lock_res_a (RELION
    #                                     joins its halves below 40 A, cryoSPARC splits at ~20 A): with a featureless
    #                                     start the halves otherwise lock in different frames of the lattice (MAVS,
    #                                     26,667 segments: 30 A without, 4.09 A with; the halves share poses' information
    #                                     to validation.align_limit_a of it: 1.15 x + 3 shells, 9.5 A for 12 A at a 330 A
    #                                     box; lock_record has the run's, the final FSC is far beyond it)
    lock_res_a: float = 12.0
    lock_record: dict = field(default_factory=dict)  # what those iterations did (validation.py): iters, declared_res_a,
    #                                     passes, finest_align_a (the E-step band: past lock_res_a), final_joined
    class_unit: str = "filament"        # several models (helical classification): one class per "filament" (its segments'
    #                                     evidence summed), per "window" (a stretch of class_window_a along it: a
    #                                     filament may change class along its length) or per "segment"
    class_window_a: float = 0.0
    class_overlap: float = 1.0          # segments per box length along a filament (they share data): the summed evidence
    #                                     is divided by it, so the class posteriors are not overconfident
    psi_prior: object = None            # (n,) deg: RELION psi of each segment's filament direction (None: no psi prior)
    filament: object = None             # (n,) int: each segment's filament (None: no voting)
    scan_start: bool = False            # the search within the priors also scans rot over 360 / n at each segment's
    #                                     own tilt and psi (start_rot_scan; a start from poses without a helical record)
    halves_sym: list = field(default_factory=list)   # [(rise, twist) per half] in use (search: each half its own)
    dihedral_axes: list = field(default_factory=lambda: [None, None])   # Dn: per half the 2-fold used last (phi, z)
    history: list = field(default_factory=list)      # per iteration: symmetry per half, polarity flips, wraps

    def __post_init__(self):
        if not self.rise_a > 0:
            raise ValueError(f"helical rise must be > 0 A (got {self.rise_a})")
        self.twist_deg = float(wrap_deg(self.twist_deg))
        parse_point_group(self.sym)
        if self.class_unit not in ("filament", "window", "segment"):
            raise ValueError(f"class_unit {self.class_unit!r}: filament, window or segment")
        if self.class_unit == "window" and not self.class_window_a > 0:
            raise ValueError("class_unit window needs class_window_a > 0 (A along the filament)")
        if not self.halves_sym:
            self.halves_sym = [(float(self.rise_a), float(self.twist_deg))] * 2
        r0, w0 = float(self.rise_a), float(self.twist_deg)
        self.rise_min_a = float(self.rise_min_a or r0 * (1.0 - BOUND_RISE_FRAC))
        self.rise_max_a = float(self.rise_max_a or r0 * (1.0 + BOUND_RISE_FRAC))
        if self.twist_min_deg or self.twist_max_deg:     # given: as unwrapped degrees about the start's twist
            lo = float(self.twist_min_deg if self.twist_min_deg else w0 - BOUND_TWIST_DEG)
            hi = float(self.twist_max_deg if self.twist_max_deg else w0 + BOUND_TWIST_DEG)
            # 0 beside a given bound is "not given" (its default) - unless that default lies past 0 deg from the
            # twist: then 0 is the bound (twist -1.2, bounds -3 .. 0: the search does not cross into the other hand)
            if not self.twist_max_deg and w0 < 0 < hi:
                hi = 0.0
            if not self.twist_min_deg and lo < 0 < w0:
                lo = 0.0
            sh = 360.0 * round((0.5 * (lo + hi) - w0) / 360.0)     # (bounds given about -266 for a twist of 94 ...)
            self.twist_min_deg, self.twist_max_deg = lo - sh, hi - sh
        else:
            self.twist_min_deg, self.twist_max_deg = w0 - BOUND_TWIST_DEG, w0 + BOUND_TWIST_DEG
        if not (0 < self.rise_min_a <= r0 <= self.rise_max_a):
            raise ValueError(f"helical rise {r0:g} A outside its search bounds {self.rise_min_a:g} - {self.rise_max_a:g} A")
        if not (self.twist_min_deg <= w0 <= self.twist_max_deg) or self.twist_max_deg - self.twist_min_deg >= 360:
            raise ValueError(f"helical twist {w0:g} deg outside its search bounds {self.twist_min_deg:g} - "
                             f"{self.twist_max_deg:g} deg")

    def bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """((rise min, max) A, (twist min, max) deg) of the symmetry search for the whole run."""
        return (self.rise_min_a, self.rise_max_a), (self.twist_min_deg, self.twist_max_deg)


def _rz(a_deg: torch.Tensor) -> torch.Tensor:
    """Rotations (n, 3, 3) about the volume's z axis (x towards y), as the screw's."""
    a = torch.deg2rad(a_deg.float())
    c, s, z, o = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def prior_direction(psi_prior_deg, dev=None) -> torch.Tensor:
    """(n, 2) unit vectors (x, y image) along which a segment's helical axis projects at its psi prior (tilt 90:
    A e_z = (-cos psi, sin psi, 0) for A = euler(rot, 90, psi); filament.direction_from_psi)."""
    p = torch.deg2rad(torch.as_tensor(np.asarray(psi_prior_deg, np.float64), dtype=torch.float32))
    return torch.stack([-p.cos(), p.sin()], -1).to(dev) if dev is not None else torch.stack([-p.cos(), p.sin()], -1)


def prior_excluded(Ac: torch.Tensor, gp: torch.Tensor | None, tilt_range_deg: float,
                   psi_range_deg: float) -> torch.Tensor:
    """Orientations outside the priors: Ac (..., 3, 3), gp (..., 2) the prior's axis direction (broadcast; None: no
    psi prior). The axis A e_z: its z component sets the tilt (out of the image plane), its (x, y) the in-plane angle,
    compared with the prior up to the polarity (local steps never turn a segment round). Boolean (...)."""
    ax = Ac[..., :, 2]
    ex = ax[..., 2].abs() > math.sin(math.radians(min(90.0, tilt_range_deg)))
    if gp is not None:
        g = ax[..., :2]
        c = (g * gp).sum(-1).abs() / g.norm(dim=-1).clamp_min(1e-6)
        ex = ex | (c < math.cos(math.radians(min(90.0, psi_range_deg))))
    return ex


def perp_excluded(Ac: torch.Tensor, t_hyp: torch.Tensor, t_ref: torch.Tensor, perp_range_a: float) -> torch.Tensor:
    """Shift hypotheses across the axis farther than perp_range_a from the start: Ac (nb, M, J, 3, 3), t_hyp (nb, M, S,
    2) the shifts searched, t_ref (nb, 2). Boolean (nb, M, J, S)."""
    g = Ac[..., :2, 2]
    nrm = torch.stack([-g[..., 1], g[..., 0]], -1) / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)   # (nb, M, J, 2)
    d = t_hyp - t_ref[:, None, None, :]                                                               # (nb, M, S, 2)
    perp = (nrm[:, :, :, None, :] * d[:, :, None, :, :]).sum(-1)
    return perp.abs() > perp_range_a


def snap_to_priors(A: torch.Tensor, psi_prior_deg, tilt_range_deg: float, psi_range_deg: float):
    """Poses moved to the nearest one inside the priors (tilt clamped to 90 +- range, psi to prior (or prior + 180,
    whichever is nearer) +- range; rot kept). Returns (A, number moved)."""
    from .abinitio import euler_to_matrix, matrix_to_euler
    rot, tilt, psi = matrix_to_euler(A.cpu())
    t2 = tilt.clamp(90.0 - tilt_range_deg, 90.0 + tilt_range_deg)
    p2 = psi
    if psi_prior_deg is not None:
        pp = torch.as_tensor(np.asarray(psi_prior_deg, np.float64), dtype=torch.float32)
        d = torch.remainder(psi - pp + 180.0, 360.0) - 180.0
        base = torch.where(d.abs() > 90.0, pp + 180.0, pp)
        dd = (torch.remainder(psi - base + 180.0, 360.0) - 180.0).clamp(-psi_range_deg, psi_range_deg)
        p2 = base + dd
    moved = ((t2 - tilt).abs() > 1e-3) | ((torch.remainder(p2 - psi + 180.0, 360.0) - 180.0).abs() > 1e-3)
    out = A.clone()
    if moved.any():
        out[moved.to(A.device)] = euler_to_matrix(rot[moved], t2[moved], p2[moved]).to(A.device, A.dtype)
    return out, int(moved.sum())


def wrap_axial(A: torch.Tensor, t: torch.Tensor, rise_a: float, twist_deg: float):
    """Shifts along the helical axis wrapped into +-rise / 2: (A, t) -> (A Rz(-k twist), t - k rise g), the same image
    of a map with the screw symmetry (g = (A e_z)_xy, the axis in the image; t: model shift, particle = projection
    moved by t). Side views only (|g| > 0.5). Returns (A, t, k (n,))."""
    g = A[:, :2, 2]
    g2 = (g * g).sum(1)
    k = torch.where(g2 > 0.25, torch.round((t * g).sum(1) / (rise_a * g2.clamp_min(1e-6))), torch.zeros_like(g2))
    return A @ _rz(-k * twist_deg).to(A.device), t - (k * rise_a)[:, None] * g, k


def polarity(A: torch.Tensor, gp: torch.Tensor) -> torch.Tensor:
    """+1 where the axis in the image points along the prior direction, -1 against it (n,)."""
    return torch.where((A[:, :2, 2] * gp.to(A.device)).sum(1) >= 0, 1, -1)


def filament_polarity(pol, filament, evidence=None) -> np.ndarray:
    """Each segment's filament polarity (+1 / -1, (n,)): the sign of the summed evidence of its segments (evidence:
    per segment the best score along the prior direction minus the best against it, e.g. log-likelihoods - one
    segment's choice is often noise, a clear segment outweighs several unsure ones), ties (or no evidence) by the
    count of the segments' polarities pol, a tie there +1 (deterministic: a tied filament is never left mixed)."""
    pol = np.asarray(pol.cpu() if torch.is_tensor(pol) else pol, np.int64).reshape(-1)
    _, inv = np.unique(np.asarray(filament), return_inverse=True)
    inv = inv.reshape(-1)
    m = int(inv.max()) + 1 if len(inv) else 0
    c = np.sign(np.bincount(inv, weights=pol, minlength=m))
    if evidence is not None:
        e = np.asarray(evidence.cpu() if torch.is_tensor(evidence) else evidence, np.float64).reshape(-1)
        e = np.nan_to_num(e, nan=0.0, posinf=1e6, neginf=-1e6)
        w = np.sign(np.bincount(inv, weights=e, minlength=m))
        c = np.where(w != 0, w, c)
    return np.where(c != 0, c, 1).astype(np.int64)[inv]


def vote_polarity(pol, filament, evidence=None) -> np.ndarray:
    """Segments against their filament's polarity (filament_polarity: summed evidence, else the majority, ties +1):
    boolean (n,)."""
    pol = np.asarray(pol.cpu() if torch.is_tensor(pol) else pol, np.int64).reshape(-1)
    return pol != filament_polarity(pol, filament, evidence)


def window_track_problem(track, window_a: float) -> str | None:
    """Why helical_classes "window" cannot run on these segments (no window length, no track lengths, or a segment
    whose track length is not a number), else None."""
    if not (window_a or 0) > 0:
        return "helical_classes window needs helical_class_window_a > 0 (A)"
    if track is None:
        return ("helical_classes window needs each segment's track length (rlnHelicalTrackLengthAngst): these segments "
                "have none - use helical_classes filament or segment")
    bad = int((~np.isfinite(np.asarray(track, np.float64))).sum())
    if bad:
        return (f"helical_classes window: {bad:,} segments have no track length (not a number): windows along the "
                f"filament cannot be placed - use helical_classes filament or segment, or segments with track lengths")
    return None


def filament_class_evidence(ll, filament, track=None, unit: str = "filament", window_a: float = 0.0,
                            overlap: float = 1.0):
    """Class evidence per segment from its filament: ll (n, M) each segment's best log-likelihood in every class
    (-inf: a retired class); unit "filament": the sum over the segment's filament, "window": over the segments of its
    filament within +-window_a / 2 along the track (track (n,) A; a filament may change class along its length),
    "segment": ll itself. The sums are divided by overlap (segments per box length: overlapping segments share their
    data and noise, so their plain sum would make every posterior ~1). Returns (n, M) on ll's device (float32)."""
    if unit == "segment":
        return ll
    dev = ll.device
    x = ll.cpu().double()
    fin = torch.isfinite(x)
    dead = ~fin.any(0)                  # a retired class: no segment has a score there
    x[:, dead] = 0.0
    fin[:, dead] = True
    if not fin.all():                   # a segment a class cannot score (no pose inside the priors): far below its
        lo = torch.where(fin, x, torch.full_like(x, float("inf"))).amin(1, keepdim=True)   # worst finite score there,
        lo = torch.where(torch.isfinite(lo), lo - 50.0, torch.zeros_like(lo))    # not -inf: one such segment must not
        x = torch.where(fin, x, lo.expand_as(x))                                  # rule its filament out of a class
        x[:, dead] = 0.0
    fil = np.unique(np.asarray(filament), return_inverse=True)[1].reshape(-1)
    if unit == "window":                # a missing track would pool the whole data set (NaN span) or, absent, whole
        problem = window_track_problem(track, window_a)                 # filaments: refused, never guessed
        if problem:
            raise ValueError(problem)
    if unit == "filament" or track is None or not window_a > 0:
        fk = torch.as_tensor(fil)
        s = torch.zeros(int(fk.max()) + 1, x.shape[1], dtype=torch.float64).index_add_(0, fk, x)[fk]
    else:
        tr = np.asarray(track, np.float64).reshape(-1)
        span = float(tr.max() - tr.min()) + 2 * window_a + 1.0
        key = fil * span + (tr - tr.min())
        o = np.argsort(key, kind="stable")
        ks = key[o]
        cs = torch.cat([torch.zeros(1, x.shape[1], dtype=torch.float64), torch.cumsum(x[torch.as_tensor(o)], 0)])
        lo = np.searchsorted(ks, key - 0.5 * window_a, side="left")
        hi = np.searchsorted(ks, key + 0.5 * window_a, side="right")
        s = cs[torch.as_tensor(hi)] - cs[torch.as_tensor(lo)]
    s = s / max(1.0, float(overlap))
    s[:, dead] = -float("inf")
    return s.float().to(dev)


def filament_classes(z, filament, K: int) -> dict:
    """Per filament its segments' class counts: dict(n_filaments, mixed (filaments whose segments are in more than one
    class), share_major (median share of a filament's segments in its largest class), per_class (filaments per
    class: the class most of its segments are in))."""
    z = np.asarray(z, np.int64).reshape(-1)
    fil = np.unique(np.asarray(filament), return_inverse=True)[1].reshape(-1)
    nf = int(fil.max()) + 1 if len(fil) else 0
    cnt = np.zeros((nf, K), np.int64)
    np.add.at(cnt, (fil, z), 1)
    tot = cnt.sum(1).clip(1)
    major = cnt.argmax(1)
    return dict(n_filaments=int(nf), mixed=int(((cnt > 0).sum(1) > 1).sum()),
                share_major=round(float(np.median(cnt.max(1) / tot)), 3) if nf else None,
                per_class=np.bincount(major, minlength=K).astype(int).tolist())


# ---- neighbours along a filament: lattice phase, register candidates, smoothness priors
NEIGHBOUR_GAP = 4.0     # neighbour_table: a jump in track length of more than this x the step breaks a filament (a cut at
                        # contamination is wider than its 3 missing segments; a selection's single dropped segment keeps
                        # its neighbours as before)


def neighbour_table(filament, track_a, width: int = 2, step_a: float = 0.0) -> np.ndarray:
    """(n, 2 width) indices of each segment's neighbours along its filament by track length: columns (i - 1, i + 1,
    i - 2, i + 2, ...), -1 where there is none. step_a: the step the segments were picked at (the Pick's, not read
    from a selection's spacing): a filament cut at contamination (a jump in track length of more than NEIGHBOUR_GAP
    steps) has no neighbours across the gap - its pieces count as filaments of their own here (a segment 500 A away
    is no neighbour of one 15 A away); a few segments left out by a selection are no gap. 0: no breaks."""
    from .filament import track_pieces
    fil = np.asarray(filament).reshape(-1)
    tr = np.asarray(track_a, np.float64).reshape(-1)
    n = len(fil)
    if n > 1 and step_a and step_a > 0:
        code = np.unique(fil, return_inverse=True)[1].reshape(-1)
        pc = track_pieces(code + 1, tr, float(step_a), NEIGHBOUR_GAP)
        if pc.any():
            fil = code * (int(pc.max()) + 1) + pc
    out = np.full((n, 2 * width), -1, np.int64)
    o = np.lexsort((tr, np.unique(fil, return_inverse=True)[1].reshape(-1)))
    fo = fil[o]
    for k in range(1, width + 1):
        same = fo[k:] == fo[:-k]
        out[o[k:][same], 2 * (k - 1)] = o[:-k][same]           # the k-th before
        out[o[:-k][same], 2 * (k - 1) + 1] = o[k:][same]       # the k-th after
    return out


def lattice_phase(A: torch.Tensor, t: torch.Tensor, rise_a: float, twist_deg: float) -> torch.Tensor:
    """theta = rot + (a / rise) twist (deg) of poses A (..., 3, 3) with model shifts t (..., 2): a = (t . g) / |g|^2 the
    shift along the axis (A of map z), g = (A e_z)_xy. A Rz(alpha) has RELION rot - alpha, so theta is unchanged by the
    screw moves wrap_axial makes ((A Rz(-k twist), t - k rise g): rot + k twist, a - k rise): one number per segment
    for where on the lattice it sits. Along a straight filament theta advances by e (dz / rise) twist (dz the axial
    distance, e = +-1 the filament's direction against the axis)."""
    g = A[..., :2, 2]
    a = (t * g).sum(-1) / (g * g).sum(-1).clamp_min(1e-6)
    rot = torch.rad2deg(torch.atan2(A[..., 2, 1], A[..., 2, 0]))
    return rot + a * (twist_deg / rise_a)


def _wrap(x, period: float = 360.0):
    return torch.remainder(x + 0.5 * period, period) - 0.5 * period


def _circmean(a: torch.Tensor, w: torch.Tensor, dim: int = -1) -> torch.Tensor:
    r = torch.deg2rad(a)
    return torch.rad2deg(torch.atan2((r.sin() * w).sum(dim), (r.cos() * w).sum(dim)))


def mean_symmetry(halves_sym) -> tuple[float, float]:
    """(rise, twist) between the two halves' (their twists on the circle: 179.9 and -179.9 are 0.2 deg apart, not 360)."""
    (r1, w1), (r2, w2) = halves_sym
    return 0.5 * (r1 + r2), float(wrap_deg(w1 + 0.5 * float(wrap_deg(w2 - w1))))


def neighbour_centres(A: torch.Tensor, t: torch.Tensor, t_ref: torch.Tensor, nb: torch.Tensor, track: torch.Tensor,
                      rise_a: float, twist_deg: float, fil: torch.Tensor | None = None, n_axis: int = 1) -> dict:
    """What a segment's neighbours along its filament (nb: neighbour_table, on A's device) say its pose should be:
    tilt (deviation from 90, deg), axis direction g (unit, (n, 2), the segment's own polarity), shift across the axis
    (A, about t_ref) - each the mean over the neighbours of the same polarity -, and the lattice phase: from each
    symmetric pair (i - k, i + k: a pace error cancels) and, at the ends, from the nearest neighbour alone
    (theta_cand (n, C), valid (n, C)), with the sign e of the phase advance (the filament's direction against the
    axis) per filament (fil (n,) long: its index) the one its segments agree with best (both signs' candidates without
    fil). theta_pred: the nearest symmetric pair's prediction (else the end's), theta_ok where there is one. n_axis: Cn
    about the axis - a phase is then known only modulo 360 / n (neighbours sit on any of the n copies: the mean of a
    pair is taken on that circle, each prediction is the copy nearest the segment's own phase)."""
    per = 360.0 / max(1, int(n_axis))
    n = A.shape[0]
    dev = A.device
    ax = A[:, :, 2]
    g = ax[:, :2]
    gn = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    tilt = torch.rad2deg(torch.asin(ax[:, 2].clamp(-1, 1)))
    nrm = torch.stack([-gn[:, 1], gn[:, 0]], -1)
    th = lattice_phase(A, t, rise_a, twist_deg)
    has = nb >= 0
    j = nb.clamp_min(0)
    dot = (gn[j] * gn[:, None]).sum(-1)                                   # (n, W2): same polarity as the segment
    ok = has & (dot > 0)
    w = ok.float()
    cnt = w.sum(1).clamp_min(1)
    tilt_c = (tilt[j] * w).sum(1) / cnt
    gc = (gn[j] * w[..., None]).sum(1)
    gc = torch.where(w.sum(1, keepdim=True) > 0, gc / gc.norm(dim=-1, keepdim=True).clamp_min(1e-6), gn)
    perp_c = ((nrm[:, None] * (t[j] - t_ref[j])).sum(-1) * w).sum(1) / cnt   # the neighbours' offsets across this axis
    sinT = g.norm(dim=-1).clamp(0.5, 1.0)
    dz = (track[:, None] - track[j]) / sinT[:, None]                       # axial distance from each neighbour (A)
    W = nb.shape[1] // 2
    per_e = []
    for e in (1.0, -1.0):
        pr = th[j] + e * dz * (twist_deg / rise_a)                         # (n, W2) phase predicted by each neighbour
        cands, valid = [], []
        for k in range(W):
            a_, b_ = 2 * k, 2 * k + 1
            pair = torch.stack([pr[:, a_], pr[:, b_]], 1)
            cands.append(_circmean(pair * (360.0 / per), torch.ones_like(pair)) * (per / 360.0))
            valid.append(ok[:, a_] & ok[:, b_])
        cands.append(torch.where(ok[:, 0], pr[:, 0], pr[:, 1]))            # an end: the nearest neighbour
        valid.append(ok[:, 0] ^ ok[:, 1])
        near = th[:, None] + _wrap(torch.stack(cands, 1) - th[:, None], per)
        per_e.append((_wrap(near), torch.stack(valid, 1), pr[:, 1], ok[:, 1]))
    if fil is not None:
        # per filament the sign whose one-sided predictions (from the next segment) its segments meet best (a
        # symmetric pair cannot tell: with the wrong sign its two predictions straddle the right one)
        nf = int(fil.max()) + 1 if len(fil) else 0
        score = []
        for _, _, p1_, m_ in per_e:
            d_ = _wrap(th - p1_, per).abs()
            # (a mean of capped errors per filament: robust, no per-filament median on the GPU)
            sc_ = torch.zeros(nf, device=dev).index_add_(0, fil[m_], d_[m_].clamp(max=0.25 * abs(twist_deg)))
            score.append(sc_ / torch.zeros(nf, device=dev).index_add_(0, fil[m_], torch.ones_like(d_[m_])).clamp_min(1))
        pos = (score[0] <= score[1])[fil]
        tc = torch.where(pos[:, None], per_e[0][0], per_e[1][0])
        vc = torch.where(pos[:, None], per_e[0][1], per_e[1][1])
        pos_f = score[0] <= score[1]
    else:
        tc, vc = torch.cat([per_e[0][0], per_e[1][0]], 1), torch.cat([per_e[0][1], per_e[1][1]], 1)
    first = vc.float().argmax(1)                                            # the nearest pair, else the end
    ar = torch.arange(n, device=dev)
    return dict(theta=th, theta_cand=tc, valid=vc, theta_pred=tc[ar, first], theta_ok=vc.any(1),
                tilt=tilt_c, g=gc, perp=perp_c, n_ok=w.sum(1))


def register_candidates(A: torch.Tensor, t: torch.Tensor, theta_cand: torch.Tensor, rise_a: float,
                        twist_deg: float) -> torch.Tensor:
    """Poses (n, C, 3, 3) with the lattice phases theta_cand (n, C) and the segment's own tilt, psi and shift: rot moved
    to theta - (a / rise) twist (A Rz(rot - rot_new))."""
    th = lattice_phase(A, t, rise_a, twist_deg)
    return A[:, None] @ _rz(_wrap(th[:, None] - theta_cand).reshape(-1)).to(A.device).reshape(*theta_cand.shape, 3, 3)


def helical_log_prior(Ac: torch.Tensor, t_hyp: torch.Tensor, t_ref: torch.Tensor, c: dict, s: "HelicalRefine",
                      w: float) -> torch.Tensor:
    """Gaussian log-priors (score units: x w, PosePrior's 1 / 2f) of hypotheses Ac (nb, M, J, 3, 3) at shifts t_hyp
    (nb, M, Sh, 2): tilt about c["tilt"] (deg from 90), the axis direction about c["g"] (unit, either polarity), the
    shift across the axis about c["perp"] (A from t_ref (nb, 2)), and (c["theta"] given) the lattice phase about it -
    sigmas from s (0: none). Returns (nb, M, J, Sh)."""
    ax = Ac[..., :, 2]                                                     # (nb, M, J, 3)
    out = torch.zeros(Ac.shape[:3] + (t_hyp.shape[2],), device=Ac.device)
    if s.sigma_tilt_deg > 0:
        dt = torch.rad2deg(torch.asin(ax[..., 2].clamp(-1, 1))) - c["tilt"][:, None, None]
        out += (-0.5 * w / s.sigma_tilt_deg ** 2) * (dt * dt)[..., None]
    g = ax[..., :2]
    gl = g.norm(dim=-1).clamp_min(1e-6)
    if s.sigma_psi_deg > 0:
        cs = ((g * c["g"][:, None, None]).sum(-1).abs() / gl).clamp(max=1.0)
        dp = torch.rad2deg(torch.acos(cs))
        out += (-0.5 * w / s.sigma_psi_deg ** 2) * (dp * dp)[..., None]
    if s.sigma_perp_a > 0:
        nrm = torch.stack([-g[..., 1], g[..., 0]], -1) / gl[..., None]                       # (nb, M, J, 2)
        d = t_hyp - t_ref[:, None, None, :]                                                    # (nb, M, Sh, 2)
        perp = (nrm[:, :, :, None, :] * d[:, :, None, :, :]).sum(-1) - c["perp"][:, None, None, None]
        out += (-0.5 * w / s.sigma_perp_a ** 2) * perp * perp
    if s.sigma_phase_deg > 0 and c.get("theta") is not None:
        sy_ = c["sym"]                  # (rise, twist), or (nb, 2): each segment's half set's own
        if torch.is_tensor(sy_):
            sy_ = (sy_[:, 0].reshape(-1, 1, 1, 1), sy_[:, 1].reshape(-1, 1, 1, 1))
        th = lattice_phase(Ac[:, :, :, None], t_hyp[:, :, None], *sy_)                  # (nb, M, J, Sh)
        dth = _wrap(th - c["theta"][:, None, None, None], 360.0 / parse_point_group(s.sym)[0])    # Cn: modulo 360 / n
        dth = dth * c["theta_w"][:, None, None, None]
        out += (-0.5 * w / s.sigma_phase_deg ** 2) * dth * dth
    return out


def flip_candidates(A: torch.Tensor, rot_step_deg: float) -> torch.Tensor:
    """Poses turned round (the axis reversed, A e_z -> -A e_z: A Rx(180)) at every rotation phi about the axis (a
    step of rot_step_deg over 360): (n, J, 3, 3)."""
    Rx = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=A.device))
    phi = torch.arange(0.0, 360.0 - 1e-6, rot_step_deg)
    return (A @ Rx)[:, None] @ _rz(phi).to(A.device)[None]


def start_rot_scan(A: torch.Tensor, rot_step_deg: float, n_axis: int = 1) -> torch.Tensor:
    """Each pose with its rot over 360 / n_axis in rot_step_deg, its tilt and psi kept (A Rz(phi): rot is the first
    rotation, so the axis A e_z stays): (n, J, 3, 3)."""
    phi = torch.arange(0.0, 360.0 / n_axis - 1e-6, rot_step_deg)
    return A[:, None] @ _rz(phi).to(A.device, A.dtype)[None]


def drop_axial(A: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The shifts t (n, 2) without their component along the helical axis in the image (g = (A e_z)_xy; side views
    only, |g| > 0.5, as wrap_axial): the shift across the axis is kept."""
    g = A[:, :2, 2].to(t.device, t.dtype)
    g2 = (g * g).sum(1)
    k = torch.where(g2 > 0.25, (t * g).sum(1) / g2.clamp_min(1e-6), torch.zeros_like(g2))
    return t - k[:, None] * g


def prior_candidates(psi_prior_deg, rot_step_deg: float, tilt_range_deg: float, psi_range_deg: float,
                     step_deg: float, n_axis: int = 1) -> torch.Tensor:
    """Orientations of a search within the priors for each segment: rot over 360 / n_axis (Cn about the axis) in
    rot_step_deg, tilt 90 +- tilt_range_deg and psi prior (+ 0 and 180: both polarities) +- psi_range_deg in step_deg:
    (n, J, 3, 3)."""
    from .abinitio import euler_to_matrix
    rot = torch.arange(0.0, 360.0 / n_axis - 1e-6, rot_step_deg)
    nt = max(0, int(math.floor(tilt_range_deg / step_deg)))
    npsi = max(0, int(math.floor(psi_range_deg / step_deg)))
    dt = torch.arange(-nt, nt + 1, dtype=torch.float32) * step_deg
    dp = torch.cat([torch.arange(-npsi, npsi + 1, dtype=torch.float32) * step_deg + o for o in (0.0, 180.0)])
    R_, T_, P_ = torch.meshgrid(rot, 90.0 + dt, dp, indexing="ij")
    R_, T_, P_ = R_.reshape(-1), T_.reshape(-1), P_.reshape(-1)
    pp = torch.as_tensor(np.asarray(psi_prior_deg, np.float64), dtype=torch.float32)
    n, J = len(pp), len(R_)
    return euler_to_matrix(R_[None].expand(n, J).reshape(-1), T_[None].expand(n, J).reshape(-1),
                           (pp[:, None] + P_[None]).reshape(-1)).reshape(n, J, 3, 3)


def helical_masks(b: int, apix: float, outer_a: float, inner_a: float = 0.0, z_percentage: float = 0.3,
                  dev=None, soft_a: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(reference mask, FSC mask) for a b^3 box: a soft cylinder about z over the whole box (references: the
    symmetrised map is a filament through it), and the cylinder times a cosine taper beyond the central z_percentage
    (the FSC and the final map: the part the symmetry was imposed from)."""
    dev = dev or gpu.default()
    soft = soft_a if soft_a is not None else max(2.0 * apix, 5.0)
    outer = outer_a or 0.45 * b * apix
    ref = cylinder_mask((b, b, b), apix, outer, inner_a, soft, dev).contiguous()
    zc = (torch.arange(b, device=dev, dtype=torch.float32) - b // 2).abs() * apix
    h = 0.5 * z_percentage * b * apix
    w = max(3.0 * apix, 0.05 * b * apix)
    return ref, ref * _cosine_edge(zc, h, h + w)[:, None, None]


def cylinder_map(b: int, apix: float, outer_a: float, inner_a: float = 0.0, soft_a: float = 8.0, dev=None):
    """A featureless solid cylinder about z (1 inside, soft edges): a start for a helix of known symmetry."""
    return cylinder_mask((b, b, b), apix, outer_a, inner_a, soft_a, dev).contiguous()


def lattice_map(b: int, apix: float, outer_a: float, rise_a: float, twist_deg: float, sym: str = "C1",
                dev=None) -> torch.Tensor:
    """A cylinder carrying the helical lattice: half the featureless cylinder plus Gaussian blobs at every subunit
    position at 0.6 x the outer radius (sigma the smaller of 0.15 x the radius and a quarter of the 1-start pitch, so
    the lowest helices - e.g. TMV's 23 A groove - are in it). Unlike a featureless cylinder its projections depend on
    rot, so the first searches have something to align to; it has no polarity (each blob is round)."""
    dev = dev or gpu.default()
    sym_ = HelicalSymmetry(rise_a, twist_deg, sym)
    sig = min(0.15 * outer_a, 0.25 * sym_.pitch_a if math.isfinite(sym_.pitch_a) else 0.15 * outer_a)
    sig = max(sig, 2.0 * apix)
    pts = helix_points(rise_a, twist_deg, np.array([[0.6 * outer_a, 0.0, 0.0]]), (-0.5 * b * apix, 0.5 * b * apix), sym)
    lat = points_to_map(pts, b, apix, sig, dev=dev)
    lat = lat / lat.max().clamp_min(1e-12)
    return (0.5 * cylinder_map(b, apix, outer_a, dev=dev) + lat) * cylinder_mask((b, b, b), apix, outer_a, 0.0, 8.0, dev)


SEARCH_RADIUS_FRAC = 0.7     # subunit_spacing's radius: this x the outer radius (where most of the mass is)
SEARCH_RESOLVE = 0.8         # a map coarser than this x the subunit spacing does not resolve the lattice (the rise / twist
#                              search then runs within its bounds and the log says so)
BOUND_RISE_FRAC = 0.03       # default bounds of the rise / twist search for a whole refinement (RELION's rise / twist min
BOUND_TWIST_DEG = 3.0        # / max): the start +- 3 % / +- 3 deg. Rough estimates (HelicalScan, layer-line index) of
#                              EMPIAR-13411's pilus were 0.5 % / 0.6 - 0.9 deg off (8.014 A / 94.553 deg), within a third of
#                              it; the next lattice of similar score there was 8.5 deg away (86 deg), and a ridge of an
#                              unresolved map (tau PHF rise 4.75 -> 1.2 A unbounded) stops at the bound
AT_BOUND_LAST = 3            # a run warns when any of its last this many rise / twist searches ended on a bound


def subunit_spacing(rise_a: float, twist_deg: float, radius_a: float, n: int = 1, k_max: int = 24) -> float:
    """The shortest distance (A) between subunits of the helical lattice at radius_a: the minimum over k = 1..k_max
    screw steps of sqrt((k rise)^2 + (r dphi_k)^2), dphi_k = k twist wrapped into +-180 / n (a Cn's copies). A map that
    does not resolve it is a continuous ridge, the same for every (rise, twist) along it: a rise / twist search there
    slides along it (tau PHF: rise 4.75 -> 1.2 A in six iterations; its pseudo-2_1 2.375 A / 179.45 deg, whose two
    steps are 4.75 A / -1.1 deg, 2.375 -> 1.41 A)."""
    per = 360.0 / max(1, int(n))
    best = math.inf
    for k in range(1, int(k_max) + 1):
        d = (k * float(twist_deg) + 0.5 * per) % per - 0.5 * per
        best = min(best, math.hypot(k * float(rise_a), float(radius_a) * math.radians(d)))
    return best


FIRST_STEP_WINDOWS = 2.0    # refine_symmetry: its first grid's step is at most this many search windows


def refine_symmetry(vol, apix: float, rise_a: float, twist_deg: float, sym: str = "C1", r_inner_a: float = 0.0,
                    r_outer_a: float | None = None, rise_frac: float = 0.02, twist_range_deg: float = 1.0,
                    z_fraction: float = 0.9, res_a: float | None = None, max_points: int = 2_000_000,
                    cc: "CylindricalCorrelation | None" = None, rise_bounds: tuple | None = None,
                    twist_bounds: tuple | None = None) -> dict:
    """Rise and twist refined about (rise_a, twist_deg) on an unsymmetrised map: the score of
    search_helical_symmetry (cylindrical autocorrelation at k (twist, rise)) at the full number of screw steps K from
    the start, on an exhaustive grid over rise +- rise_frac and twist +- twist_range_deg with steps of a third of the
    lag-0 peak's width / K, then twice finer about the best. (A continuation K = 1, 2, 4, ... drifts along a lattice
    ridge on a map whose subunits are blurred: TMV's C1 map went to the 16-subunit point.) Returns dict(rise_a,
    twist_deg, score, score_start, k_max, seconds, at_bound). cc: the map's correlation, already computed (vol, the radii,
    z_fraction and res_a are then not used). rise_bounds / twist_bounds: (min, max) no grid point leaves (a refinement's
    bounds for the whole run, RELION's helical_rise_min / _max; twist in unwrapped degrees about twist_deg); at_bound
    names the bounds the result lies on (within a grid step): the optimum may be beyond."""
    t0 = time.time()
    n, _ = parse_point_group(sym)
    cc = cc or CylindricalCorrelation(vol, apix, r_inner_a, r_outer_a, z_fraction, res_a)
    dev = cc.dev
    K = cc.k_max(rise_a)
    s0 = float(cc.score(torch.tensor([rise_a], device=dev), torch.tensor([twist_deg], device=dev), K, n)[0])
    dr, dt = rise_frac * rise_a, twist_range_deg
    sr, st = max(cc.width_z_a / K / 3, 1e-5), max(cc.width_phi_deg / K / 3, 1e-5)
    # the first grid's step at most FIRST_STEP_WINDOWS windows: a map smooth along z (a lag-0 peak far wider than the
    # window x K - an amyloid-like ridge, a faded box) had its first grid at rise +- step, far outside +- rise_frac,
    # and the finer levels then searched +- 3 steps about that (a 4.75 A rise "refined within 2 %" returned 2.43 A).
    # A step of up to two windows is left as it is: a short box at low resolution has a peak that wide, and the grid
    # of such a refinement is unchanged
    sr, st = min(sr, max(FIRST_STEP_WINDOWS * dr, 1e-5)), min(st, max(FIRST_STEP_WINDOWS * dt, 1e-5))
    rise, twist = rise_a, twist_deg
    rlo, rhi = rise_bounds if rise_bounds is not None else (0.0, math.inf)
    if twist_bounds is not None:            # unwrapped about the start
        sh = 360.0 * round((0.5 * (twist_bounds[0] + twist_bounds[1]) - twist_deg) / 360.0)
        tlo, thi = twist_bounds[0] - sh, twist_bounds[1] - sh
    else:
        tlo, thi = -math.inf, math.inf
    rise, twist = min(max(rise, rlo), rhi), min(max(twist, tlo), thi)
    best = s0
    tol_r = tol_t = None                # at_bound's tolerance: the second level's steps
    for _ in range(3):
        nr, nt = int(math.ceil(dr / sr)), int(math.ceil(dt / st))
        while (2 * nr + 1) * (2 * nt + 1) > max_points:          # cap the grid: coarser steps
            sr, st, nr, nt = 1.5 * sr, 1.5 * st, int(math.ceil(nr / 1.5)), int(math.ceil(nt / 1.5))
        rr = rise + torch.arange(-nr, nr + 1, dtype=torch.float64) * sr          # (float64 on the host: MPS has none)
        tt = twist + torch.arange(-nt, nt + 1, dtype=torch.float64) * st
        rr = rr[(rr > 0) & (rr >= rlo - 1e-9) & (rr <= rhi + 1e-9)].float().to(dev)
        tt = tt[(tt >= tlo - 1e-9) & (tt <= thi + 1e-9)].float().to(dev)
        if not len(rr):
            rr = torch.tensor([min(max(rise, rlo), rhi)], device=dev)
        if not len(tt):
            tt = torch.tensor([min(max(twist, tlo), thi)], device=dev)
        sc = torch.empty(len(rr), len(tt), device=dev)
        ch = max(1, int(4e6 // (len(tt) * K)))
        for i in range(0, len(rr), ch):
            R_, T_ = torch.meshgrid(rr[i:i + ch], tt, indexing="ij")
            sc[i:i + ch] = cc.score(R_, T_, K, n).reshape(R_.shape)
        j = int(torch.argmax(sc))
        rise, twist, best = float(rr[j // len(tt)]), float(tt[j % len(tt)]), float(sc.reshape(-1)[j])
        dr, dt = 3 * sr, 3 * st
        sr, st = sr / 5, st / 5
        if tol_r is None:
            tol_r, tol_t = sr, st
    # on a bound: within the second level's grid step of it, not the finest (EMPIAR-13411 from the wrong 86 deg
    # lattice: the rise alternated between 7.731 A, the bound, and 7.736 - 7.738 A, and the last value was not
    # flagged; the coarse level's step flagged both rise bounds +- 1 % about a 22 A rise in the tests)
    at = [k for k, hit in (("rise_min", rise <= rlo + tol_r), ("rise_max", rise >= rhi - tol_r),
                           ("twist_min", twist <= tlo + tol_t), ("twist_max", twist >= thi - tol_t)) if hit]
    return dict(rise_a=rise, twist_deg=float(wrap_deg(twist)), score=best, score_start=s0, k_max=K,
                seconds=round(time.time() - t0, 2), at_bound=at)


def _principal_axis(v: torch.Tensor):
    """(axis unit vector (x, y, z), centroid (x, y, z) voxels from the centre) of the strongest 10 % of the positive
    density: the long axis of a filament through the box."""
    b = v.shape[0]
    w = (v - v.mean()).clamp_min(0)
    w = torch.where(w > torch.quantile(w.reshape(-1)[::7], 0.9), w, torch.zeros_like(w))
    c = torch.arange(b, device=v.device, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    P = torch.stack([x, y, z], -1).reshape(-1, 3)
    wf = w.reshape(-1)
    com = (P * wf[:, None]).sum(0) / wf.sum().clamp_min(1e-12)
    Q = P - com
    C = (Q * wf[:, None]).T @ Q / wf.sum().clamp_min(1e-12)
    return torch.linalg.eigh(C)[1][:, -1], com


def _rot_to(a: torch.Tensor) -> torch.Tensor:
    """A rotation R with R e_z = a (unit)."""
    a = a / a.norm()
    ez = torch.tensor([0.0, 0.0, 1.0], device=a.device)
    u = torch.linalg.cross(ez, a)
    s, c = float(u.norm()), float(a @ ez)
    if s < 1e-8:
        return torch.eye(3, device=a.device) if c > 0 else torch.diag(torch.tensor([1.0, -1.0, -1.0], device=a.device))
    u = u / s
    K = torch.tensor([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], device=a.device)
    th = math.atan2(s, c)
    return torch.eye(3, device=a.device) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def _rxy(ax_deg: float, ay_deg: float, dev) -> torch.Tensor:
    a, b = math.radians(ax_deg), math.radians(ay_deg)
    Rx = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]], device=dev)
    Ry = torch.tensor([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]], device=dev)
    return (Rx @ Ry).float()


def moved_map(vol: torch.Tensor, R: torch.Tensor, c_px: torch.Tensor, upsample: int = 0) -> torch.Tensor:
    """out(r) = vol(R r + c) (r, c in voxels (x, y, z) about the centre)."""
    from .voltools import transform_map
    return transform_map(vol, R, -(R.T @ c_px.to(R.device)), upsample=upsample)


def screw_align(mov, ref, apix: float, res_a: float, mask=None, step_deg: float = 2.0, rise_a: float = 0.0) -> dict:
    """Two helically symmetric maps with their axes on z through the box centre (e.g. the random starts of a cylinder
    refinement, jobs._seed_report) put in one frame: a turn about z, a slide along z within one rise (a slide by a
    whole rise is a turn by the twist; a fraction of it is not, with discrete subunits: synthetic trial maps cc 0.83
    after a quarter-rise slide at the best turn) and the polarity (a 2-fold about x) are all that can differ. Searched
    on maps low-passed to res_a and binned to ~res_a / 3 per voxel: turns every step_deg x slides every half binned
    voxel over -rise_a / 2 .. rise_a / 2 (one slide, 0, when the rise is under a binned voxel), both polarities, then
    finer steps about the best; correlation inside mask (the box without one). Returns map (mov in ref's frame, full
    size), phi_deg, dz_a, flipped, cc (the binned search's) and fsc (per shell, inside mask). Much cheaper than
    voltools.align_maps' search over every rotation and shift (seconds on a CPU at box 48)."""
    from .abinitio import fsc_maps
    from .voltools import resample
    r = torch.as_tensor(ref).float()
    dev = r.device
    m = torch.as_tensor(mov).float().to(dev)
    n = r.shape[0]
    mk = torch.ones_like(r) if mask is None else torch.as_tensor(mask).float().to(dev).clamp(0, 1)
    ps = max(apix, res_a / 3.0)
    nb = max(16, 2 * int(round(0.5 * n * apix / ps)))
    if nb < n:
        rb, mb, kb = (resample(x, apix, n * apix / nb, nb)[0].to(dev) for x in (_lowpass(r, apix, res_a),
                                                                               _lowpass(m, apix, res_a), mk))
    else:
        nb, rb, mb, kb = n, _lowpass(r, apix, res_a), _lowpass(m, apix, res_a), mk
    kb = kb.clamp(0, 1)
    c = nb // 2
    ax = torch.arange(nb, device=dev, dtype=torch.float32) - c
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    P = torch.stack([xx, yy, zz], -1).reshape(-1, 3)                   # voxel (x, y, z) about the centre
    ra = (rb * kb).reshape(-1)
    ra = ra - ra.mean()
    def rot(phi, flip):
        a = math.radians(phi)
        Rz = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], device=dev)
        return Rz @ torch.diag(torch.tensor([1.0, -1.0, -1.0], device=dev)) if flip else Rz
    pb = n * apix / nb                                                 # binned voxel (A)
    def score(phi, dz, flip):
        q = P @ rot(phi, flip).T                                       # out(r) = mov(R r + dz e_z)
        q[:, 2] += dz / pb
        g = ((q + c + 0.5) / nb * 2 - 1).reshape(1, nb, nb, nb, 3)
        v = F.grid_sample(mb[None, None], g, mode="bilinear", align_corners=False)[0, 0].reshape(-1) * kb.reshape(-1)
        v = v - v.mean()
        return float((v * ra).sum() / ((v * v).sum().sqrt() * (ra * ra).sum().sqrt()).clamp_min(1e-12))
    half = 0.5 * abs(float(rise_a or 0.0))
    nz = int(math.floor(half / (0.5 * pb))) if half >= pb else 0
    dzs = [k * 0.5 * pb for k in range(-nz, nz + 1)]
    best = max(((score(p, z, f), p, z, f) for f in (False, True) for z in dzs for p in np.arange(0.0, 360.0, step_deg)),
               key=lambda x: x[0])
    zst = 0.25 * pb if nz else 0.0
    for st in (step_deg / 4, step_deg / 16):
        cand = [best]
        for d in (-3 * st, -2 * st, -st, 0.0, st, 2 * st, 3 * st):
            for e in ((-zst, 0.0, zst) if zst else (0.0,)):
                if d or e:
                    cand.append((score(best[1] + d, best[2] + e, best[3]), best[1] + d, best[2] + e, best[3]))
        best = max(cand, key=lambda x: x[0])
        zst *= 0.5
    cc, phi, dz, flip = best
    out = moved_map(m, rot(phi, flip), torch.tensor([0.0, 0.0, dz / apix], device=dev))
    return dict(map=out, phi_deg=round(float(phi) % 360.0, 2), dz_a=round(float(dz), 2), flipped=bool(flip), cc=round(cc, 4),
                fsc=fsc_maps(r * mk, out * mk).cpu().numpy())


def transform_poses(A: torch.Tensor, t: torch.Tensor, R: torch.Tensor, c_a: torch.Tensor):
    """Poses against out(r) = vol(R r + c) (c in A) giving the same images as (A, t) against vol: (A R, t + (A c)_xy)."""
    R, c_a = R.to(A.device).float(), c_a.to(A.device).float()
    return A @ R, t + (A @ c_a)[:, :2]


def flip_hand_poses(A: torch.Tensor) -> torch.Tensor:
    """Poses against the z-mirrored map (voltools.flip_hand(vol, 0)) giving the same images: diag(-1, -1, 1) A
    diag(-1, -1, 1) (a mirror's projections are those of the map, turned 180 deg in the image; shifts unchanged)."""
    D = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=A.device))
    return D @ A @ D


POLISH_EVALS = 200      # align_axis(polish=True): the simplex's symmetry correlations at most
IN_FRAME_A = 6.0        # in_frame: the map low-passed to this and binned to a third of it per voxel
IN_FRAME_CC = 0.9       # in_frame: least symmetry correlation of a map taken as already in the helical frame
IN_FRAME_TILT = (0.5, 0.25)      # deg: axis tilts tried about x and y
IN_FRAME_OFF_A = (1.0, 0.5)      # A: axis offsets tried along x and y


def in_frame(v: torch.Tensor, apix: float, rise_a: float, twist_deg: float, sym: str = "C1",
             outer_a: float | None = None, z_percentage: float = 0.3) -> bool:
    """Whether a map's helical axis is already on z through the box centre, in twist_deg's hand: on a copy low-passed
    to IN_FRAME_A and binned, its symmetry correlation is >= IN_FRAME_CC, above the other hand's, and no tilt of the
    axis by IN_FRAME_TILT or offset by IN_FRAME_OFF_A raises it. in_frame.last = (cc, the other hand's cc)."""
    from .voltools import resample
    px = max(apix, IN_FRAME_A / 3.0)
    vs = _lowpass(v, apix, IN_FRAME_A)
    if px > 1.2 * apix:
        vs, px = resample(vs, apix, px, dev=v.device)
    dev = vs.device
    score = _symmetry_scorer(vs, px, rise_a, twist_deg, sym, z_percentage, outer_a)
    cc = score(vs)
    other = symmetry_cc(vs, px, rise_a, -twist_deg, sym, z_percentage, outer_a)
    in_frame.last = (cc, other)
    if cc < IN_FRAME_CC or other >= cc:
        return False
    eye, zero = torch.eye(3, device=dev), torch.zeros(3, device=dev)
    for i in range(2):
        for sgn in (1.0, -1.0):
            for a in IN_FRAME_TILT:
                R = _rxy(sgn * a if i == 0 else 0.0, sgn * a if i == 1 else 0.0, dev)
                if score(moved_map(vs, R, zero, upsample=1)) > cc + 1e-5:
                    return False
            for d in IN_FRAME_OFF_A:
                c = torch.zeros(3, device=dev)
                c[i] = sgn * d / px
                if score(moved_map(vs, eye, c, upsample=1)) > cc + 1e-5:
                    return False
    return True


def align_axis(vol, apix: float, rise_a: float, twist_deg: float, sym: str = "C1", outer_a: float | None = None,
               z_percentage: float = 0.3, res_a: float | None = None, log=print, both_hands: bool = True,
               start: tuple | None = None, polish: bool = False) -> dict:
    """A map's helical axis put on z through the box centre by the correlation with its own helically symmetrised
    copy (symmetry_cc), not by the density's centroid: the principal axis of the density starts it, then the two
    tilts and the two offsets across the axis are refined (coordinate search, steps 2 -> 0.25 deg / px) for each hand
    (twist_deg and -twist_deg); the hand whose symmetry fits better is kept. A map of the other hand than twist_deg's
    (ab initio's hand is arbitrary) is mirrored (voltools.flip_hand along z after the alignment). both_hands=False:
    twist_deg's hand only, the map never mirrored (cc_other_hand None; the helical symmetry search's axis).
    start: (R, c_px) to start from instead of the principal axis (e.g. the identity for a map already near z).
    Returns dict(map (aligned, in twist_deg's hand), R, c_px (out(r) = vol_h(R r + c), vol_h the map before the
    mirror), flipped (the mirror applied after the move), cc, cc_other_hand, seconds)."""
    from .voltools import flip_hand
    t0 = time.time()
    v = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(gpu.default())
    if start is None and both_hands and in_frame(v, apix, rise_a, twist_deg, sym, outer_a, z_percentage):
        # a map already in the helical frame (a helical refinement's map, or one derived from it): nothing moved, no
        # interpolation of the start, the poses as they are (on a cluster, box 400: this search was 176 s of a
        # continued helical refinement whose reference was its poses' own density-modified map)
        cc, other = in_frame.last
        res = dict(map=v, R=torch.eye(3, device=v.device), c_px=torch.zeros(3, device=v.device), flipped=False,
                   cc=round(cc, 4), cc_other_hand=round(other, 4), tilt_deg=(0.0, 0.0), offset_px=(0.0, 0.0),
                   seconds=round(time.time() - t0, 1), in_frame=True)
        if log:
            log(f"[helical] the start map is already in the helical frame (symmetry correlation {cc:.3f} at {IN_FRAME_A:g} "
                f"A, {other:.3f} with the twist's sign reversed; no tilt or offset of the axis raises it): map and poses "
                f"kept as they are, {res['seconds']:.0f} s")
        return res
    vs = _lowpass(v, apix, res_a) if res_a else v
    dev = v.device
    if start is None:
        a, com = _principal_axis(vs)
        R0 = _rot_to(a)
    else:
        R0, com = (torch.as_tensor(x, dtype=torch.float32).to(dev) for x in start)

    def place(p):
        R = R0 @ _rxy(p[0], p[1], dev)
        return R, com + R @ torch.tensor([p[2], p[3], 0.0], device=dev)

    seen = {}

    def score(p, tw):                       # (the coordinate search comes back to points it has scored)
        key = (tuple(round(x, 6) for x in p), tw)
        if key not in seen:
            R, c = place(p)
            moved = moved_map(vs, R, c, upsample=1)
            seen[key] = correlate(moved)
        return seen[key]

    out = {}
    for tw in (twist_deg, -twist_deg) if both_hands else (twist_deg,):
        correlate = _symmetry_scorer(vs, apix, rise_a, tw, sym, z_percentage, outer_a)
        p = [0.0, 0.0, 0.0, 0.0]
        best = score(p, tw)
        for step in (2.0, 1.0, 0.5, 0.25):
            improved = True
            while improved:
                improved = False
                for i in range(4):
                    for sgn in (1, -1):
                        q = list(p)
                        q[i] += sgn * step
                        s = score(q, tw)
                        if s > best + 1e-5:
                            best, p, improved = s, q, True
                            break
        if polish:
            # the one-at-a-time search stops on a ridge when the screw hardly feels a tilt (a tilt about the box centre
            # only pays with an offset): a simplex over the four from there. A helix tilted by 7 deg, its 22.5 A /
            # -7.5 deg lattice point: 1.5 -> 0.8 deg from the true axis; (30, 20) deg: 2.4 -> 0.06 deg
            from scipy.optimize import minimize
            p0 = np.asarray(p, np.float64)
            res = minimize(lambda q: -score([float(x) for x in q], tw), p0, method="Nelder-Mead",
                           options=dict(xatol=0.02, fatol=1e-7, maxfev=POLISH_EVALS,
                                        initial_simplex=np.vstack([p0, p0 + 0.75 * np.eye(4)])))
            if -float(res.fun) > best:
                best, p = -float(res.fun), [float(x) for x in res.x]
        out[tw] = (best, p)
        correlate = None
    keep = twist_deg if not both_hands or out[twist_deg][0] >= out[-twist_deg][0] else -twist_deg
    flipped = keep != twist_deg
    R, c = place(out[keep][1])
    m = moved_map(v, R, c)
    if flipped:
        m = flip_hand(m, 0)
    res = dict(map=m, R=R, c_px=c, flipped=flipped, cc=round(out[keep][0], 4),
               cc_other_hand=round(out[-keep][0], 4) if both_hands else None,
               tilt_deg=tuple(round(x, 2) for x in out[keep][1][:2]),
               offset_px=tuple(round(x, 2) for x in out[keep][1][2:]), seconds=round(time.time() - t0, 1))
    if log:
        log(f"[helical] axis on z by symmetry correlation: {res['cc']:.3f}"
            + (f" ({'the other hand' if flipped else 'this hand'}; {res['cc_other_hand']:.3f} with the twist's sign "
               f"reversed{', map mirrored' if flipped else ''})" if both_hands else "") + f", {res['seconds']:.0f} s")
    return res


def start_map_and_poses(vol, apix: float, A: torch.Tensor | None, t: torch.Tensor | None, hel: HelicalRefine,
                        halves=None, res_a: float | None = None, log=print, same_frame: bool = False) -> dict:
    """A C1 start (map and its poses, optional half maps) put in the helical frame (align_axis), every map moved the
    same way, the poses moved with them (transform_poses, flip_hand_poses). same_frame: the map and the poses come from
    one job made without a screw at the poses of a helical refinement of this hand (jobs_refine3d.in_helical_frame): they
    are in the helical frame already and nothing is moved (align_axis on a noisy class map found another axis and moved every
    pose outside the priors). Returns dict(map, halves, A, t, info)."""
    from .voltools import flip_hand
    if same_frame:
        v = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(gpu.default())
        in_frame(v, apix, hel.rise_a, hel.twist_deg, hel.sym, hel.outer_a or None, hel.z_percentage)   # (its cc only)
        cc, other = in_frame.last
        if log:
            log(f"[helical] the start map and its poses come from one job with a helical record: in the helical frame "
                f"already, nothing moved (symmetry correlation {cc:.3f} at {IN_FRAME_A:g} A, {other:.3f} with the "
                f"twist's sign reversed)")
        return dict(map=v, halves=None if halves is None else [
            torch.as_tensor(h, dtype=torch.float32).to(v.device) for h in halves], A=A, t=t,
            info=dict(flipped=False, cc=round(float(cc), 4), cc_other_hand=round(float(other), 4), tilt_deg=(0.0, 0.0),
                      offset_px=(0.0, 0.0), seconds=0.0, in_frame=True, same_frame=True))
    al = align_axis(vol, apix, hel.rise_a, hel.twist_deg, hel.sym, hel.outer_a or None, hel.z_percentage, res_a, log)
    info = {k: al[k] for k in ("flipped", "cc", "cc_other_hand", "tilt_deg", "offset_px", "seconds")}
    if al.get("in_frame"):       # already in the helical frame: nothing moved
        return dict(map=al["map"], halves=None if halves is None else [
            torch.as_tensor(h, dtype=torch.float32).to(al["R"].device) for h in halves], A=A, t=t,
            info=dict(info, in_frame=True))
    R, c = al["R"], al["c_px"]
    hs = None
    if halves is not None:
        hs = []
        for h in halves:
            m = moved_map(torch.as_tensor(h, dtype=torch.float32).to(R.device), R, c)
            hs.append(flip_hand(m, 0) if al["flipped"] else m)
    if A is not None:
        A, t = transform_poses(A, t, R.cpu(), (c * apix).cpu())
        if al["flipped"]:
            A = flip_hand_poses(A)
    return dict(map=al["map"], halves=hs, A=A, t=t, info=info)


# --------------------------------------------------------------------------- figures
@themed
def search_figure(path: str, info: dict, cands: list[HelicalCandidate], title_: str = "Helical symmetry search"):
    """The k = 1 correlation landscape over the search window (search_helical_symmetry's info) with the candidates
    marked."""
    S = info["landscape"]
    rr, tt = info["rise_axis"], info["twist_axis"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    fig.subplots_adjust(left=0.11, right=0.97, top=top(fig, 0.75), bottom=0.13)
    ax.imshow(S, origin="lower", aspect="auto", cmap=T.density, extent=(tt[0], tt[-1], rr[0], rr[-1]),
              vmin=0, vmax=max(1e-3, float(np.nanmax(S))))
    for i, c in enumerate(cands[:3]):
        ax.plot([c.twist_deg], [c.rise_a], "o", ms=8, mfc="none", mec=T.series[i], mew=1.6,
                label=f"{c.rise_a:.3f} Å, {c.twist_deg:.3f}°  ({c.score:.2f})")
    ax.set_xlabel("twist (°)")
    ax.set_ylabel("rise (Å)")
    if cands:
        ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=T.ink2)
    note(ax, f"lag-0 peak {info['width_z_a']:.2f} Å × {info['width_phi_deg']:.2f}°", loc="lower left")
    title(fig, title_, "correlation of the map with its screw-moved copy, one step (k = 1); circles: candidates")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ sub-symmetry relaxation
# A helix whose subunits alternate (every k-th alike: alternating conformations, a seam, a register) has the screw
# (k rise, k twist) only. Refined with the full screw, each segment's pose is known up to its k registers - the screw
# moves by j = 0 .. k-1 subunits, (A Rz(-j twist), t - j rise g) - which the full map cannot tell apart. Relaxed to the
# k-multiple, each segment is scored at its k registers every iteration (refine_particles(helical_registers=)), the
# registers of one filament tied by its segments' spacing (register_vote), and half 2 turned into half 1's register
# (screw_map) on the shells the halves' start shared.

def screw_move_poses(A: torch.Tensor, t: torch.Tensor, rise_a: float, twist_deg: float, j) -> tuple:
    """Poses (n, 3, 3) and model shifts (n, 2) moved by j subunits along the screw (rise_a, twist_deg): (A Rz(-j twist),
    t - j rise g), g = (A e_z)_xy - the pose at which a map turned by screw_map(j) gives the image the map gave at
    (A, t). j: a number or (n,) per pose."""
    j = torch.as_tensor(j, dtype=torch.float32, device=A.device).expand(len(A)) if not torch.is_tensor(j) or j.dim() == 0 \
        else j.float().to(A.device)
    g = A[:, :2, 2]
    return A @ _rz(-j * twist_deg).to(A.device), t - (j * rise_a)[:, None].to(t.device) * g.to(t.device)


def screw_map(v: torch.Tensor, apix: float, rise_a: float, twist_deg: float, j: int) -> torch.Tensor:
    """The map moved by j subunits along the screw: out(r) = v(S^-1 r), S r = Rz(j twist) r + j rise e_z (real space,
    trilinear; arrays z, y, x). With poses moved by screw_move_poses(j) it gives the same images."""
    import torch.nn.functional as F
    if j == 0:
        return v
    bz, by, bx = v.shape
    dev = v.device
    a = math.radians(j * twist_deg)
    c, s = math.cos(a), math.sin(a)
    zz = torch.arange(bz, device=dev, dtype=torch.float32) - bz // 2
    yy = torch.arange(by, device=dev, dtype=torch.float32) - by // 2
    xx = torch.arange(bx, device=dev, dtype=torch.float32) - bx // 2
    Z, Y, X = torch.meshgrid(zz, yy, xx, indexing="ij")
    Zs = Z - j * rise_a / apix                                   # S^-1 r: back along z, then turned by -j twist
    Xs, Ys = c * X + s * Y, -s * X + c * Y
    grid = torch.stack([(Xs + bx // 2 + 0.5) / bx * 2 - 1, (Ys + by // 2 + 0.5) / by * 2 - 1,
                        (Zs + bz // 2 + 0.5) / bz * 2 - 1], -1)[None]
    return F.grid_sample(v[None, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]


def register_vote(ll: torch.Tensor, a0: torch.Tensor, track, filament, rise_a, k: int,
                  sin_tilt: torch.Tensor | None = None) -> tuple:
    """The register (0 .. k-1, (n,)) each segment takes from ll (n, k), its log-likelihood at the screw moves by j
    subunits (screw_move_poses), when its filament's segments must agree: along a filament the subunit at the image
    centre, round((track + e a_j) / rise) for the shift a_j = a0 - j rise along the axis (a0: the pose's) and the
    filament's direction e = +-1, is the same class mod k in every segment of it. Per filament the (e, class) with the
    largest summed ll; segments without a filament take their own best. Returns (j (n,), the share of segments whose
    filament's vote overruled their own best register - None: no filament information). sin_tilt (n,): |(A e_z)_xy|,
    the axis' tilt out of the image: the track (image plane) is that times the distance along the axis (as
    neighbour_centres). A negative filament id (none) is a filament of its own segment. rise_a: one number, or (n,)
    per segment (each half set's own screw)."""
    n = len(ll)
    best = ll.argmax(1)
    if filament is None or track is None:
        return best, None
    f_ = np.asarray(filament)
    if np.issubdtype(f_.dtype, np.number):          # (no filament: each such segment on its own)
        f_ = np.where(f_ < 0, -(1 + np.arange(n)), f_)
    fil = np.unique(f_, return_inverse=True)[1].reshape(-1)
    tr = torch.as_tensor(np.asarray(track, np.float64), dtype=torch.float64)
    if sin_tilt is not None:                        # image-plane track -> distance along the axis
        tr = tr / torch.as_tensor(sin_tilt, dtype=torch.float64).cpu().clamp_min(0.2)
    a = a0.cpu().double()
    ra = torch.as_tensor(rise_a, dtype=torch.float64).cpu()
    ra = ra.expand(n) if ra.ndim == 0 else ra
    L = ll.cpu().double()
    jj = torch.arange(k)
    out = best.clone().cpu()
    # each filament's segments from one stable sort (ascending rows, as np.flatnonzero(fil == f) gave them: the same
    # sums) - a scan of every segment per filament was 20,000 x 278,000 comparisons a call
    order = np.argsort(fil, kind="stable")
    cuts = np.flatnonzero(np.diff(fil[order])) + 1
    for sel in np.split(order, cuts) if n else []:
        sel = torch.as_tensor(sel)
        top, choice = -math.inf, None
        for e in (1, -1):
            u0 = torch.round((tr[sel] + e * a[sel]) / ra[sel]).long()       # the image subunit at j = 0
            for cls in range(k):
                j_ = torch.remainder(e * (u0 - cls), k)                        # the j that puts class cls there
                s_ = float(L[sel, j_].sum())
                if s_ > top:
                    top, choice = s_, j_
        out[sel] = choice
    return out.to(ll.device), float((out != best.cpu()).float().mean())
