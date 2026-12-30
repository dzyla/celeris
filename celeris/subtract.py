# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle signal subtraction, symmetry expansion and focused local refinement (RELION Subtract + symmetry expansion
+ Refine3D with a mask and local searches; Bai et al. 2015, Scheres 2016, Ilca et al. 2015).

Subtract (a particle job). Inputs: particles, a poses job (Refine3D / HeteroRefine / LocalRefine) whose map is
subtracted, and a MaskCreate job: the region to KEEP. For every particle at its pose, with its CTF, the projection of
the map outside the mask is subtracted:

    particle - a_i g(k) CTF(k) e^{-i 2 pi k.t} P_A[map (1 - mask)](k)

The map is each particle's own half map (gold standard, as polishing and CTF refinement do: the half it was aligned
against), times the refinement's solvent mask, FSC-weighted and low-passed to the refinement's resolution (noise beyond
it is not subtracted). Scale: g(k) per shell (one curve for all particles, least squares of the full map's projections
against the particles: the map's units and B-factor are not the data's) and a_i per particle (least squares of the
projection of the whole map to the particle over a band; RELION's subtraction
scales by group / per-particle normalisation). Options: re-centre each new box on the mask's centre at the particle's
pose, and cut a smaller box from it (the region alone). Particles keep their uid (so their selections and their
gold-standard half), the table carries their poses (rot, tilt, psi, shifts relative to the new box centre, half), so
a Subtract job is also a poses job; any job that takes particles takes it (Class2D, Refine3D, HeteroRefine, Class3D).

Symmetry expansion (Subtract's sym_expand, the user's point group, never applied unless the user states it): every particle once per operator
S_k of the group, at pose A S_k. With a mask on one subunit, copy k keeps subunit S_k of the particle, re-centred on
it, the rest subtracted - each copy is a different image, so expansion is done where images are made. The copies keep
the particle's uid (lineage, selections, its half: all copies of a particle stay in one half set, or the FSC is
inflated); the table adds `copy` (0..S-1) and (uid, copy) is the row's key (jobs.match_rows). Copies share the
particle's centre, so duplicates are judged per uid and a particle's copies are kept or dropped together. Poses of
expanded particles must come from the Subtract job itself (or a refinement of it): a poses job with one pose per uid
cannot tell the copies apart (refused). Expansion without new images is the SymExpand job (symexpand.py): Subtract
takes it as poses and subtracts per copy, LocalRefine refines its copies on the original images.

LocalRefine (a 3D job): local refinement of the region in a focus mask, in the frame
centred on the fulcrum c (the reference map and the mask are moved by -c on the voxel grid, each pose's shift by
+(A c)_xy - exact: tests/test_localrefine.py), so orientations turn about the fulcrum, not the box centre. Fulcrum
(`fulcrum`): the mask's centre of mass (default), the box centre, a point (A or px from the map's corner, as ChimeraX /
cryoSPARC; the dashboard form picks it on the map, web/fulcrum.js) or another mask's centre (a hinge); with symmetry it
is moved onto the axes (they pass through the box centre). The box can be a Subtract job's small re-centred box. The
mask restricts the references (static, or dynamic: re-made from the region's map inside the focus mask,
refine_particles' solvent_within) and the FSC (corrected for the mask as relion_postprocess does). Searches: hard limits
max_angle_deg / max_shift_a (the shift limit is on the fulcrum's projected position) and Gaussian priors on the change
(abinitio.PosePrior; sd a third of the limits by default), both about the input poses or, re-centred, about each
iteration's start. `subtract` subtracts the consensus outside the mask in memory first (subtract_loaded: Subtract's
per-shell and per-particle scales, no new box). Local regularisation, marginalisation, per-particle scale, sub-pixel shifts as Refine3D.
Gold-standard halves are those of the input poses. Maps are written back in the consensus frame and box (they overlay
the input map; VolumeTools composite stitches several), poses in the consensus frame plus the fulcrum's projected
position (fulcrum_x_a / _y_a), and the summary compares the region's resolution with that of the consensus half maps
in the same mask (0.143 and the mean FSC from 1.5 x the consensus region's resolution to it).
Not done: symmetry relaxation inside the limits (symmetry-expand instead), minimum / extra final
iterations (n_iter is fixed), a smaller box cut on the fly (use Subtract's box).

    s = subtract_job(project, particles, refine, mask, SubtractSettings(sym_expand="D2", box=128)); run_subtract(...)
    l = local_refine_job(project, s, s, mask, None, LocalRefineSettings()); run_local_refine(project, l)
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import gpu, scratch
from .frames import frame_of
from .jobspec import params_of, retired_note, settings_of
from .refinecore import RefineCore, engine_args
from . import maputil
from .maputil import kgrid3, read_mrc
from .project import PARTICLE_JOBS, Job, Project, class_table, has_classes, logged
from .validation import remade_halves


# --------------------------------------------------------------------------------------------- geometry
def _peak_rss_gb() -> float | None:
    """This process's peak resident memory in GB; None where the resource module is missing (Windows). ru_maxrss is kB on
    Linux, bytes on macOS."""
    try:
        import resource
    except ImportError:
        return None
    import sys
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1e9 if sys.platform == "darwin" else 1e6), 2)


def mask_geometry(mask: np.ndarray, apix: float) -> tuple[np.ndarray, float]:
    """Centre of a mask (x, y, z in A from the box centre voxel n//2, the mask-weighted mean) and its radius (A,
    farthest voxel > 0.5 from that centre, the soft edge's half-width added)."""
    m = np.clip(np.asarray(mask, np.float64), 0, 1)
    n = m.shape[0]
    r = (np.arange(n) - n // 2) * apix
    w = m.sum()
    if w <= 0:
        raise ValueError("the mask is empty")
    c = np.array([(m.sum((0, 1)) * r).sum(), (m.sum((0, 2)) * r).sum(), (m.sum((1, 2)) * r).sum()]) / w
    z, y, x = np.nonzero(m > 0.5)
    if not len(z):
        z, y, x = np.nonzero(m > 0.5 * m.max())
    d = np.sqrt((r[x] - c[0]) ** 2 + (r[y] - c[1]) ** 2 + (r[z] - c[2]) ** 2)
    soft = 0.5 * apix * max(1, int(((m > 0.02) & (m < 0.98)).sum() ** (1 / 3) / 4))
    return c, float(d.max() + soft)


def mask_edge_a(mask: np.ndarray, apix: float) -> float:
    """Mean width (A) of a mask's soft edge: the volume where it lies between 0.02 and 0.98 over its surface area
    (the integral of |grad m|, co-area formula); 0 for a hard (binary) mask. A raised-cosine edge of width w reads
    ~0.9 w."""
    m = np.clip(np.asarray(mask, np.float64), 0, 1)
    g = np.gradient(m)
    area = float(np.sqrt(sum(x * x for x in g)).sum()) * apix ** 2
    if area <= 0:
        return 0.0
    return float(((m > 0.02) & (m < 0.98)).sum()) * apix ** 3 / area


class _Turns:
    """Turns for writers on several threads (Project.add_particles turn=): the k-th taken waits until k - 1 is done, so
    the rows go in in the order the turns were taken; fail() releases every waiter with an error."""

    def __init__(self):
        import threading
        self.cv, self.taken, self.now, self.failed = threading.Condition(), 0, 0, False

    def next(self):
        k, self.taken = self.taken, self.taken + 1
        turns = self

        class _T:
            def wait(self_):
                with turns.cv:
                    turns.cv.wait_for(lambda: turns.now == k or turns.failed)
                    if turns.failed:
                        raise RuntimeError("an earlier micrograph's stack could not be written")

            def done(self_):
                with turns.cv:
                    turns.now = k + 1
                    turns.cv.notify_all()
        return _T()

    def fail(self):
        with self.cv:
            self.failed = True
            self.cv.notify_all()


def _rotational(path: str) -> bool:
    """Whether a folder (or, before it exists, its nearest existing parent) lies on a rotating (hard) disk, from the
    kernel's view of its block device (Linux). A device without one (major 0: ZFS, btrfs, a network file system)
    counts as rotating - writes kept in line; False only where it cannot tell at all (another system)."""
    import os
    p = os.path.realpath(path)                  # (a job's data folder is made with its first stack: its nearest
    while not os.path.exists(p) and os.path.dirname(p) != p:      # existing folder - links followed - tells the disk)
        p = os.path.dirname(p)
    try:
        st = os.stat(p)
        if os.major(st.st_dev) == 0:
            return True
        d = f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
        for q in (os.path.join(d, "queue", "rotational"), os.path.join(d, "..", "queue", "rotational")):
            if os.path.exists(q):
                return open(q).read().strip() == "1"
    except (OSError, AttributeError, ValueError):
        pass
    return False


def _fits_float16(y: torch.Tensor) -> bool:
    """project.fits_float16 on a tensor where it is (the same rule and the same sample of values)."""
    v = y.reshape(-1)
    if not v.numel():
        return True
    smp = gpu.exact(v[::max(1, v.numel() // 1_000_000)])
    m, sd = float(smp.mean()), float(smp.std(unbiased=False))
    from .project import too_small
    top = float(v.abs().max())
    return bool(torch.isfinite(v).all()) and top < 6.0e4 and abs(m) < 200 * max(sd, 1e-30) and not too_small(sd, top)


def padded_box(b: int, pad: float) -> int:
    """The even box pad x b (at least b) the image models are made in (SubtractSettings.pad)."""
    return max(b, 2 * int(math.ceil(pad * b / 2)))


def model_in_box(P: torch.Tensor, f_p: torch.Tensor, b: int, bp: int) -> torch.Tensor:
    """Image models made in a larger box and cut, as an image is cut from its micrograph: projections P (n, b,
    b//2+1; half spectra of the particles' box, norm="forward"), f_p (n, bp, bp//2+1) the CTF x shift on the grid of
    the box bp >= b -> the models' half spectra in the particles' box. Each projection is placed in the bp box (real
    space, centre pixel b//2 on bp//2), modulated there and cut back to b, so neither the CTF's spread of density near
    the edge nor the shift wraps round the box (both are lost past the edge, as in the image). bp == b: P f_p."""
    if bp == b:
        return P * f_p
    o = bp // 2 - b // 2
    p = torch.fft.irfft2(P, s=(b, b), norm="forward")
    q = torch.nn.functional.pad(p, (o, bp - b - o, o, bp - b - o))
    q = torch.fft.irfft2(torch.fft.rfft2(q, norm="forward") * f_p, s=(bp, bp), norm="forward")
    return torch.fft.rfft2(q[:, o:o + b, o:o + b].contiguous(), norm="forward")


def fov_box(n: int, apix: float, apix_new: float) -> int:
    """The even box (voxels of apix_new) that holds a map of n voxels at apix: n x apix / apix_new rounded up to even,
    where a pixel size read from an MRC header (float32: 1.32 reads 1.3200000525) counts as the same pixel size. A
    plain ceil turned a LocalRefine's 288 px reference at 1.3200000525 A into a 290 px box for 1.32 A particles:
    maps and mask written at 290 px (zero-padded, centre voxel 145) beside a 288 px input."""
    x = n * float(apix) / float(apix_new)
    return int(math.ceil(round(x, 3) / 2)) * 2


def _box_slices(n: int, c_vox, b: int):
    """(map slices, box slices) of the overlap of a map (n^3) with the b^3 box about voxel n//2 + c_vox."""
    ms, bs = [], []
    for c in c_vox:
        lo = n // 2 - b // 2 + int(c)
        a, e = max(lo, 0), min(lo + b, n)
        e = max(e, a)
        ms.append(slice(a, e))
        bs.append(slice(a - lo, e - lo))
    return tuple(ms), tuple(bs)


def _roll_crop(v: torch.Tensor, c_vox, b: int) -> torch.Tensor:
    """The b^3 box of a map v (n^3) centred on voxel n//2 + c_vox (z, y, x integers): the map moved by -c_vox, cut,
    zeros where the box reaches past the map's edge (a cyclic roll brought the opposite side in there)."""
    ms, bs = _box_slices(v.shape[0], c_vox, b)
    out = torch.zeros((b, b, b), dtype=v.dtype, device=v.device)
    out[bs] = v[ms]
    return out


def _outside_focus_box(v: torch.Tensor, c_vox, b: int) -> float:
    """Share of a mask v (n^3) outside the b^3 box _roll_crop cuts about voxel n//2 + c_vox (the part past the map's
    edge counts as outside)."""
    tot = float(v.sum())
    if tot <= 0:
        return 0.0
    return max(0.0, 1.0 - float(v[_box_slices(v.shape[0], c_vox, b)[0]].sum()) / tot)


MASK_MIN_SHARE = 0.01   # RecentredFrame.mask: refused when the region's box keeps nothing, or less than this share of
                        # the whole mask (jobs.mask_weight) and of every mask piece it reaches (connected voxels at a
                        # piece level, _piece_levels). Judged by the cut's own weight, not by a peak above 0.5: a soft
                        # mask peaking at 0.4 outside the box gave an all-zero cut that passed, and a cut of valid 0.4
                        # weights was refused when the mask peaked above 0.5 elsewhere. Per piece as well: a 3^3 lobe
                        # kept whole beside a large lobe elsewhere (0.17 % of the mask's weight) was refused, and so was
                        # a 3^3 lobe at 0.009 beside one at 1 (0.89 %: below the whole mask's piece level) - a piece kept
                        # whole passes whatever its weight. Pieces only when the whole share fails (labelling costs a
                        # window about the box: crop_share); a mask with weight on the faces of the grid it was placed on
                        # (before its move into the consensus frame: moved 30 voxels, a clipped face lay inside the grid
                        # and a tangent voxel passed as its whole piece) is then weighed on a grid half a box wider each
                        # side; a piece reaching past that too is weighed by its part on it (lenient: the rule refuses
                        # empty and all but empty cuts, not proving a placement)
MASK_PIECE_LEVEL = 0.01  # the pieces: connected voxels of the mask at or above this value, or 5 % of its peak when
                         # that is lower (masks are 0..1; 5 % of the peak alone left out a lobe at 0.04 beside a peak
                         # of 1, 0.01 alone a whole mask peaking at 0.009); read also at the same level of what the
                         # region's box reaches (its own peak), so a faint piece the box keeps is a piece of its own
PIECE_WINDOW_B = 5       # host bytes per voxel of crop_share's labelling window (a bool and an int32 label per voxel)
MASK_NOISE = 1e-3        # crop_share: weights under this share of the mask's peak are no weight (an exact Fourier
                         # resampling of a soft mask, 0.5 -> 1 A/px, rang 3e-7 into a box wholly outside it: a piece of
                         # its own, kept whole, it passed)
MAX_LEVELS = 16          # crop_share: at most this many levels of the cut's own pieces (each one labelling)
RELOAD_B = 16            # RecentredFrame.mask: host bytes per voxel of a wider load (the grid, its moved and clipped copies)


def piece_level(v: torch.Tensor) -> float:
    """The level of crop_share's pieces for a mask v (its peak's)."""
    return _level_of(float(v.max())) if v.numel() else MASK_PIECE_LEVEL


def _level_of(peak: float) -> float:
    return min(MASK_PIECE_LEVEL, 0.05 * peak)


def _as_numpy(big) -> np.ndarray:
    """A mask grid as a float32 numpy array (no copy for the float32 CPU tensor / array load_mask gives)."""
    if torch.is_tensor(big):
        big = big.detach()
        return (big if big.dtype == torch.float32 and big.device.type == "cpu" else big.float().cpu()).numpy()
    return np.asarray(big, np.float32)


def _piece_levels(v: np.ndarray, ms, peak: float | None = None) -> list[float]:
    """The levels crop_share reads pieces at: the whole mask's peak's (peak: the mask file's, so that the level does
    not depend on how much of the mask the grid holds) and that of what the box (slices ms) reaches, none under the
    noise floor (_floor); empty when the box reaches nothing above it."""
    cut = v[ms]
    if not cut.size:
        return []
    pc = float(cut.max())
    top = float(v.max()) if peak is None else max(float(peak), pc)
    fl = _floor(top)
    if pc < fl or pc <= 0:
        return []
    return sorted({max(fl, _level_of(top)), max(fl, _level_of(pc))})


def _floor(top: float) -> float:
    """The lowest weight crop_share counts, for a mask peaking at top (MASK_NOISE of it, above 0)."""
    return max(FLOOR, MASK_NOISE * float(top))


def _sum_at(v: np.ndarray, lv: float, slab: int = 16) -> float:
    """The sum of v's voxels at or above lv, in float64, slab by slab along the first axis (no full-size temporary)."""
    tot = 0.0
    for z in range(0, v.shape[0], slab):
        s = v[z:z + slab]
        tot += float(s[s >= lv].sum(dtype=np.float64))
    return tot


def _label_sums(lab: np.ndarray, w: np.ndarray, n: int, slab: int = 16) -> np.ndarray:
    """Per label 0..n the sum of w (same shape as lab), float64, slab by slab along the first axis."""
    out = np.zeros(n + 1, np.float64)
    for z in range(0, lab.shape[0], slab):
        out += np.bincount(lab[z:z + slab].ravel(), weights=w[z:z + slab].ravel(), minlength=n + 1)
    return out


def _label_peaks(lab: np.ndarray, w: np.ndarray, index, slab: int = 16) -> np.ndarray:
    """The largest w of each label in index (labels of lab), slab by slab along the first axis."""
    from scipy import ndimage
    out = np.zeros(len(index), np.float64)
    for z in range(0, lab.shape[0], slab):
        out = np.fmax(out, np.nan_to_num(np.asarray(ndimage.maximum(w[z:z + slab], lab[z:z + slab], index), np.float64)))
    return out


FLOOR = float(np.finfo(np.float32).tiny)   # the lowest level of all: above 0


def _room_for(need: float) -> None:
    """Refused (ValueError) when need bytes of labelling would take more than half the host memory left."""
    from . import engine
    room = engine._host_available()
    if need > 0.5 * room:
        raise ValueError(f"not enough host memory to weigh the mask's pieces about the region's box ({need / 1e9:.1f} GB, "
                         f"{room / 1e9:.1f} GB available)")


def _cut_peaks(cut: np.ndarray, floor: float) -> np.ndarray:
    """The peaks of the pieces of the cut alone (connected voxels at or above floor within the box), the same whatever
    grid the cut came from."""
    from scipy import ndimage
    from . import hostmem
    need = PIECE_WINDOW_B * float(cut.size)
    _room_for(need)
    tok = hostmem.reserve(need, "Subtract region mask pieces")
    try:
        lab = np.empty(cut.shape, np.int32)
        k = ndimage.label(cut >= floor, structure=np.ones((3, 3, 3), bool), output=lab)
        return _label_peaks(lab, cut, np.arange(1, k + 1)) if k else np.zeros(0)
    finally:
        hostmem.release(tok)


def _piece_share(v: np.ndarray, lv: float, ms) -> float:
    """The largest share of a piece of v (connected voxels >= lv, 26-connected) reached by the box (slices ms) that the
    box keeps. Labelled on a window about the box, grown while a piece the box reaches runs into one of its sides inside
    the grid (at worst the whole grid) and no piece wholly in the window already passes; refused when that window
    would not fit in the host memory left."""
    from scipy import ndimage
    from . import hostmem
    n = v.shape
    lo, hi = [s.start for s in ms], [s.stop for s in ms]
    pad = max(8, max(e - a for a, e in zip(lo, hi)) // 4)
    while True:
        w_lo = [max(0, a - pad) for a in lo]
        w_hi = [min(N, e + pad) for e, N in zip(hi, n)]
        W = tuple(slice(a, e) for a, e in zip(w_lo, w_hi))
        need = PIECE_WINDOW_B * float(np.prod([e - a for a, e in zip(w_lo, w_hi)]))
        _room_for(need)
        tok = hostmem.reserve(need, "Subtract region mask pieces")
        try:
            on = v[W] >= lv
            lab = np.empty(on.shape, np.int32)
            k = ndimage.label(on, structure=np.ones((3, 3, 3), bool), output=lab)
            del on
            B = tuple(slice(s.start - a, s.stop - a) for s, a in zip(ms, w_lo))
            reached = np.unique(lab[B])
            reached = reached[reached > 0]
            if not len(reached):
                return 0.0
            inner = [f for d in range(3) for f, edge in ((np.take(lab, 0, axis=d), w_lo[d] > 0),
                                                         (np.take(lab, -1, axis=d), w_hi[d] < n[d])) if edge]
            open_ = np.isin(reached, np.unique(np.concatenate([f.ravel() for f in inner]))) if inner else \
                np.zeros(len(reached), bool)           # (pieces running on past the window)
            whole = _label_sums(lab, v[W], k)[reached]
            kept = _label_sums(np.ascontiguousarray(lab[B]), v[ms], k)[reached]
            del lab, inner                             # (before a wider window is sized: not held beside it)
        finally:
            hostmem.release(tok)
        sh = np.where(whole > 0, kept / np.maximum(whole, 1e-30), 0.0)
        whole_in = sh[~open_]                          # (pieces wholly in the window: their shares are final)
        if not open_.any() or (len(whole_in) and float(whole_in.max()) >= MASK_MIN_SHARE):
            return float(sh.max() if not open_.any() else whole_in.max())
        pad *= 2                                       # (a piece runs on past the window: a wider one)


def crop_share(big, c_vox, b: int, peak: float | None = None) -> float:
    """The largest share of a mask piece reached by the b^3 box about voxel n//2 + c_vox that the box keeps; 0 when it
    reaches none (an empty cut). Pieces: connected voxels at or above a level - the whole mask's (peak: the mask file's
    peak, else the grid's) and that of what the box reaches (_piece_levels), the noise floor (_floor: weights under it
    are none), and the level of each piece of the cut alone (_cut_peaks: a faint lobe kept whole beside a bright voxel
    of another piece in the box, or beside a fainter one; at most MAX_LEVELS, brightest first). Every level is the same
    on any grid holding the box, so a wider grid can only lower the share (its pieces hold those of a narrower one). At
    a level where the box keeps MASK_MIN_SHARE or more of all the mask's weight at that level, that share (some piece's
    is then at least as large). Works on a window about the box in float32 with float64 sums (_piece_share): no
    full-grid copies."""
    v = _as_numpy(big)
    if not v.size:
        return 0.0
    ms, _ = _box_slices(v.shape[0], c_vox, b)
    levels = _piece_levels(v, ms, peak)
    if not levels:
        return 0.0
    cut = v[ms]
    fl = _floor(float(v.max()) if peak is None else max(float(peak), float(cut.max())))
    best, done, short = 0.0, set(), []

    def at(lv):
        done.add(lv)
        if not bool((cut >= lv).any()):
            return 0.0
        tot, inside = _sum_at(v, lv), _sum_at(cut, lv)
        if tot > 0 and inside >= MASK_MIN_SHARE * tot:
            return inside / tot
        try:
            return _piece_share(v, lv, ms)
        except ValueError as e:                        # (its window does not fit: another level may still decide)
            short.append(e)
            return 0.0
    for lv in sorted(set(levels), reverse=True) + [fl]:   # (the whole mask's level first: the cheapest, smallest pieces)
        if lv in done:
            continue
        best = max(best, at(lv))
        if best >= MASK_MIN_SHARE:
            return best
    try:
        own = sorted({max(fl, _level_of(float(q))) for q in _cut_peaks(cut, fl)} - done, reverse=True)
    except ValueError as e:
        own = []
        short.append(e)
    for lv in own[:MAX_LEVELS]:                        # (the cut's pieces at their own levels)
        best = max(best, at(lv))
        if best >= MASK_MIN_SHARE:
            return best
    if short:                                          # (undecided for want of memory: refused with that reason)
        raise short[0]
    return best


def _face_max(v, depth: int = 2) -> float:
    """The largest value within depth voxels of the six faces of a mask grid (0 for an empty or all-zero grid). Two
    layers: a fractional frame move (linear interpolation) joins a piece one voxel past a face to one inside it."""
    a = _as_numpy(v)
    if not a.size:
        return 0.0
    d = max(1, min(int(depth), a.shape[0]))
    return max(float(f.max()) for f in (a[:d], a[-d:], a[:, :d], a[:, -d:], a[:, :, :d], a[:, :, -d:]))


class RecentredFrame:
    """The frame of a re-centring Subtract job's images: its region's centre c (mask centre, A from the consensus box
    centre, rounded to the voxel grid) is their box centre, while its poses (shift = t - (A c)_xy) still describe the
    consensus map about its own centre (as do a LocalRefine's poses of those images). A job that refines or classifies
    those images at those poses against a consensus-frame map (Refine3D, Class3D) works in the region's frame instead,
    as LocalRefine does: maps and masks
    moved by -c before they are cut to the (smaller) box (_roll_crop), shifts t + (A c)_xy. Its maps and poses are
    then those of the region about the box centre."""

    def __init__(self, centre_a, apix: float, b: int):
        self.apix, self.b = float(apix), int(b)
        c = np.asarray(centre_a, np.float64)
        self.c_vox = tuple(int(round(x)) for x in (c[2] / apix, c[1] / apix, c[0] / apix))          # z, y, x
        self.c_xyz = torch.tensor([self.c_vox[2], self.c_vox[1], self.c_vox[0]], dtype=torch.float32) * self.apix
        self.n_big = self.b + 2 * max(abs(x) for x in self.c_vox)

    def _big(self, n: int, apix: float) -> int:
        return max(self.n_big, fov_box(n, apix, self.apix))

    def map(self, vol, vol_apix: float, frame: dict | None = None) -> torch.Tensor:
        """A map (any box / pixel size) on the working grid, about the region's centre. frame: the map's own frame
        (frames.frame_of; None = the consensus frame). A map made in a region's frame holds that region's centre at its
        box centre, so it is cut about this region's centre less its own - for this very region not at all: it goes on
        the grid as it is (cut about this centre as a consensus map is, the start of a refinement from such a map sat
        the region's offset away from its mask, which is placed through the same frame)."""
        from .frames import centre
        from .jobs import map_to_box
        src_vox = centre(frame)[::-1] / self.apix                    # z, y, x
        if np.abs(src_vox).max() < 1e-3:                             # same zero-shift tolerance as frames.move
            src_vox[:] = 0
        src_int = tuple(int(round(s)) for s in src_vox)
        c_vox = tuple(c - s for c, s in zip(self.c_vox, src_int))
        big = max(self._big(max(vol.shape), vol_apix), self.b + 2 * max(abs(x) for x in c_vox))
        v = map_to_box(vol, vol_apix, big, self.apix)
        frac = src_vox - src_int
        if np.abs(frac).max() < 1e-6:
            return _roll_crop(v, c_vox, self.b)
        from scipy.ndimage import shift

        # Keep a voxel around the crop for interpolation. A 0.5-voxel source offset must move the density with its mask.
        win = _roll_crop(v, c_vox, self.b + 2)
        moved = shift(win.numpy(), frac, order=1, mode="constant", cval=0.0)
        return torch.from_numpy(moved[1:-1, 1:-1, 1:-1]).contiguous()

    def mask(self, project: Project, spec, like=None) -> torch.Tensor:
        """A MaskCreate job / .mrc mask on the working grid, about the region's centre. like: the map the mask file is
        placed against (jobs.load_mask), when it is not the consensus job's map - a refinement's reference_map file or
        reference job, whose map is the start (rf.map); a mask placed against a region-frame map is in that region's
        frame and is moved to the consensus frame before the cut. Refused when the region's box keeps less than
        MASK_MIN_SHARE of the whole mask's weight (jobs.mask_weight: not of what an intermediate box holds - a mask
        clipped to nothing there passed) or nothing at all (an empty or all but empty mask)."""
        from .jobs import load_mask
        from .jobs_refine3d import mask_stats
        like = like if like is not None else getattr(self, "consensus_job", None)
        # (the intermediate box holds the region's box about its centre, with room for the mask's move from its own
        # frame to the consensus frame - cut before that move, a lobe landing in the region was lost; what lies beyond
        # it is judged below, not by load_mask's own check against that box)
        n = self.n_big + 2 * self._move_vox(project, spec, like)

        faces = []                                 # (the largest face value of each load, before its frame move)

        def load(n_):
            faces.clear()
            m = torch.as_tensor(load_mask(project, spec, n_, self.apix, frame=None, like=like, edge_check=False,
                                          placed=lambda a: faces.append(_face_max(a))))
            return m, max(faces + [_face_max(m)])  # (after the move too: a part moved off the grid leaves its rest there)
        big, face = load(n)
        out = _roll_crop(big, self.c_vox, self.b)  # (a mask made on a region-frame map: to the consensus frame first)
        kept = float(out.sum(dtype=torch.float64))  # (the cut is whole on this grid: it holds the box and the move)
        if kept <= 0:
            share = 0.0
        else:
            weight, peak = mask_stats(project, spec, self.apix)
            if kept >= MASK_MIN_SHARE * weight:
                return out                         # (the whole mask's share: nothing more to weigh)
            share = crop_share(big, self.c_vox, self.b, peak)   # (per piece the box reaches)
        del big
        from .engine import _host_available        # (a piece may reach past the grid: weighed on a wider one. The
        wide = n + self.b                          # levels are the file's and the cut's, the same on any grid, so a
        if share >= MASK_MIN_SHARE and face >= _floor(peak) and \
                RELOAD_B * wide ** 3 <= 0.5 * _host_available():   # share can only fall there: a refusal needs no
            try:                                   # wider grid. One that would not fit: weighed by its part here)
                big, _ = load(wide)
            except ValueError:
                pass
            else:
                share = crop_share(big, self.c_vox, self.b, peak)
                del big
        if kept <= 0 or share < MASK_MIN_SHARE:
            c = self.c_xyz.tolist()
            raise ValueError(f"mask {spec}: the region's {self.b}^3 box about ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) A "
                             f"from the consensus centre "
                             + (f"keeps less than {100 * MASK_MIN_SHARE:g} % of the mask and at most "
                                f"{100 * share:.2g} % of any piece of it" if share > 0 else "holds none of it")
                             + " - make the mask on the region, or on the map in its frame")
        return out

    def _move_vox(self, project: Project, spec, like) -> int:
        """Voxels a mask may be moved by into the consensus frame (frames.move after load_mask's cut to its grid): the
        largest distance of the frame of the mask or of the map it is placed against from the consensus centre."""
        from .frames import centre, frame_of
        from .jobs_refine3d import like_path
        d = 0.0
        for r in (spec, like, like_path(project, like)):  # (the map file too: a SymExpand's map is its refinement's)
            if r is None:
                continue
            try:
                f = frame_of(project, getattr(r, "id", r))
            except (KeyError, ValueError, TypeError, OSError):
                continue
            d = max(d, float(np.abs(centre(f)).max()))
        return int(math.ceil(d / self.apix - 1e-6)) + 1 if d > 0 else 0   # (+1: a fractional move interpolates)

    def record(self, project: Project) -> dict:
        """The frame's summary record (frames.region): its centre, where it lies in the consensus map file."""
        from .frames import region
        return region(project, self, getattr(self, "consensus_job", None))

    def shifts(self, A: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return t + (A.float() @ self.c_xyz.to(A.device))[..., :2].to(t.device)

    def describe(self) -> str:
        c = self.c_xyz.tolist()
        return f"({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) A"


def nested_region_refusal(project: Project, q, what: str = "") -> str | None:
    """Why a re-centring Subtract cannot be made / used at poses q (its poses job, or the Subtract itself), or None:
    the map it cuts its region from (jobs.whole_map_job) is itself in a re-centred region's frame (frames.frame_of: a
    refinement of a first Subtract's images). Its region's centre is then measured from that region's centre, while the
    frame records and every job that places maps and masks in a region's frame (RecentredFrame.map / .mask, frames.move,
    the revert) read centres from the consensus map: a start map was cut a region's offset away (a 12^3 crop +3 A from
    a +8 A parent read at -5 A). Region frames do not chain, so a region of a region is refused."""
    from .jobs import whole_map_job
    try:
        rj = whole_map_job(project, q)
    except (KeyError, ValueError):
        return None
    f = frame_of(project, rj)
    if f is None:
        return None
    c = [float(x) for x in f.get("centre_a") or (0, 0, 0)]
    return (f"{what or project.job(q).name}: {rj.name}'s map is itself in a re-centred region's frame (centre "
            f"({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) A from {f.get('of') or 'the consensus map'}) - re-centring on a region "
            f"of a region is not supported. Carry {rj.name}'s poses back to the original particles first (Subtract "
            f"with revert on, particles and poses {rj.name}), then subtract at the revert's poses with the smaller "
            f"region's mask (a mask made on {rj.name}'s map is moved to the consensus frame)")


TURN_MIN_DEG = 0.5      # turned_reference_refusal: a symmetry frame turned by less than this is the map's own frame


def _turned_deg(summ: dict) -> float:
    """How far (deg) a refinement turned its map and its poses into a symmetry frame (summary symmetry_frame, the
    sym_relax frame); 0 when it kept its start's frame."""
    deg = 0.0
    for f in ((summ.get("symmetry_frame") or {}),
              ((summ.get("sym_relax") or {}).get("frame") or {}) if isinstance(summ.get("sym_relax"), dict) else {}):
        if not isinstance(f, dict) or f.get("kept_frame") is True:
            continue
        if f.get("rotation") is not None:
            R = np.asarray(f["rotation"], np.float64)
            deg = max(deg, math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2)))))
        elif f.get("kept_frame") is False and f.get("rotation_deg") is not None:
            deg = max(deg, abs(float(f["rotation_deg"])))
    return deg


def _frame_turn(project: Project, j):
    """The rotation by which a region-frame refinement turned its map and poses into a symmetry frame (summary
    symmetry_frame.rotation; None: its start's frame kept). A sym_relax turn is refused: its frame record is of
    another kind."""
    summ = project.summary_of(j) or {}
    f = summ.get("symmetry_frame") or {}
    rel = (summ.get("sym_relax") or {}).get("frame") if isinstance(summ.get("sym_relax"), dict) else None
    if isinstance(rel, dict) and _turned_deg(dict(sym_relax=dict(frame=rel))) >= TURN_MIN_DEG:
        raise ValueError(f"height_defocus: {j.name} turned its map in sym_relax inside a region's frame - the region's "
                         f"height cannot be told from its poses; refine without height_defocus")
    if not isinstance(f, dict) or f.get("kept_frame") is True or f.get("rotation") is None:
        return None
    return np.asarray(f["rotation"], np.float64)


def turned_reference_refusal(project: Project, ref, rf, poses_job) -> str | None:
    """Why a reference in a region's frame cannot start a job at the poses that rf (a re-centring Subtract's region,
    recentred_frame) describes, or None: the refinement that made the reference turned its map, with its own poses,
    into a symmetry frame (align_symmetry, sym_relax), while the Subtract's poses describe the map before that turn -
    the start map would sit turned against them (a peak at x = +2 A held at z = +2 A projected at x = 0 under an
    identity view). A job made on that map (Sharpen, MaskCreate, DensityModify) is judged by the refinement behind it.
    Not supported: the reference's own poses carry the turn."""
    if rf is None or ref in (None, "", 0):
        return None
    from .frames import FOLLOWERS, _job
    from .jobinputs import parse_ref
    j = _job(project, getattr(ref, "id", ref))
    if j is None or frame_of(project, j) is None:
        return None
    for _ in range(4):
        key = FOLLOWERS.get(j.type)
        v = (j.params or {}).get(key) if key else None
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if v in (None, "", 0):
            break
        try:
            j = project.job(parse_ref(v)[0])
        except (KeyError, ValueError):
            break
    summ = project.summary_of(j) or {}
    deg = _turned_deg(summ)
    if deg < TURN_MIN_DEG:
        return None
    sym = (summ.get("symmetry_frame") or {}).get("sym") or summ.get("sym") or "its"
    q = project.job(poses_job)
    return (f"{j.name}'s map was turned {deg:.1f} deg into the {sym} symmetry frame (its summary's symmetry_frame), "
            f"with its own poses; the poses of {q.name} describe the map before that turn, so this start would sit "
            f"turned against them - not supported. Refine at {j.name}'s own poses (poses {j.name}), or start from a "
            f"map in the region's frame that was not turned (a refinement without align_symmetry, or the consensus map)")


def _recentring(project: Project, j) -> bool:
    """A Subtract job whose images are re-centred on its region (not a revert: those are the original images)."""
    if j is None or j.type != "Subtract":
        return False
    sm = project.summary_of(j) or {}
    return bool(sm.get("recentred")) and sm.get("mask_centre_a") is not None


def recentred_frame(project: Project, poses_job, apix: float, b: int, particles=None) -> RecentredFrame | None:
    """The region's frame when the poses are a re-centring Subtract job's (its own images, at its poses, in the
    consensus map's frame) or a LocalRefine job's on such images (LocalRefine writes its poses back in the frame of
    its reference's maps about the images' box centres: the consensus frame, so they keep the Subtract's frame), else
    None. Without it a Class3D /
    Refine3D at a LocalRefine's poses of re-centred images cut the consensus box about its own centre: the region,
    off that centre, was clipped by the smaller box and its classes read the box's middle.
    Never for poses already in a region's frame (frames.frame_of the poses job: a Refine3D / Class3D / Reconstruct of
    the re-centred images, or a LocalRefine started from one - its poses are written back in THAT frame, and moving
    them again put the region c off the centre a second time: Class3D at such a LocalRefine's poses, map against the
    region 0.10 where its own map read 0.99).
    particles (the job whose images are used): also when those images are a re-centring Subtract's and the poses come
    from a job made on other images - the consensus refinement itself, whose shifts _posed_particles moves to the
    re-centred box centres: the consensus frame again (Refine3D / Class3D of re-centred images at the consensus
    refinement's poses read 0.11 against the region, 0.99 at the Subtract's own poses). A poses job made on those very
    images that records no frame is left as it is (it may be in either)."""
    if poses_job is None:
        return None
    from .frames import frame_of
    q0 = project.job(poses_job)
    if frame_of(project, q0) is not None:
        return None
    q = q0
    if q.type == "LocalRefine":
        p = q.params.get("particles")
        p = None if p in (None, "", 0) else project.job(p)
        q = None if p is None else p if p.type in PARTICLE_JOBS else project.ancestor(p, PARTICLE_JOBS)
    if not _recentring(project, q) and particles is not None:
        from .jobs import _image_source
        img = _image_source(project, project.job(particles))
        own = None
        if _recentring(project, img):
            try:
                own = _image_source(project, q0)        # the images the poses job itself was made on
            except (KeyError, ValueError):
                own = None
        q = img if _recentring(project, img) and (own is None or own.id != img.id) else None
    if not _recentring(project, q):
        return None
    why = nested_region_refusal(project, q)       # (a Subtract made before such Subtracts were refused)
    if why:
        raise ValueError(why)
    sm = project.summary_of(q)
    rf = RecentredFrame(sm["mask_centre_a"], apix, b)
    rf.subtract_job = q                               # the job whose images are re-centred
    from .jobs import map_job
    try:
        rf.consensus_job = map_job(project, q)        # the refinement whose map the region is cut from
    except (KeyError, ValueError):
        rf.consensus_job = None
    return rf


def images_frame(project: Project, pj, qj, apix: float, b: int) -> RecentredFrame | None:
    """The region's frame for a job that reconstructs pj's images at qj's poses with no reference of its own
    (Reconstruct, Sieve, ParticleCurve; CtfRefine's projections): recentred_frame of the poses, when the images are
    that Subtract's re-centred ones (pj the Subtract job or a selection of it) - their box centre is the region's
    centre, c away from the centre the poses describe, and the box is cut to the region. In the consensus frame such a
    reconstruction put the region c off its box centre: at the box edge or past it (wrapped), cut by every mask about
    the centre. The original images at the same poses (their own box, the consensus centre in it) stay in the
    consensus frame: None."""
    rf = recentred_frame(project, qj, apix, b, particles=pj)
    if rf is None:
        return None
    from .jobs import _image_source
    img = _image_source(project, project.job(pj))
    return rf if img is not None and img.id == rf.subtract_job.id else None


def map_frame(project: Project, pj, mj, apix: float, b: int) -> RecentredFrame | None:
    """The region's frame for a job that compares pj's images with mj's map and has no poses (MapScore): pj's images
    are a re-centring Subtract's (the job, or a selection of it) and the map is in the consensus frame (frames.frame_of
    None; a map made in a region's frame - a Refine3D of those images - is taken as it is: None). The images hold the
    region at their box centre in a box cut to it, the map holds it c away: cut about its own centre to that box, the
    map's projections showed the particle's middle (MapScore of such images against the consensus map: 60 % fitted,
    99.6 % against a region-frame map of the same images)."""
    from .frames import frame_of
    from .jobs import _image_source
    img = _image_source(project, project.job(pj))
    if not _recentring(project, img) or frame_of(project, mj) is not None:
        return None
    why = nested_region_refusal(project, img)
    if why:
        raise ValueError(why)
    rf = RecentredFrame(project.summary_of(img)["mask_centre_a"], apix, b)
    rf.subtract_job = img
    return rf


def region_map(project: Project, rf: RecentredFrame, vol, vol_apix: float) -> torch.Tensor:
    """A consensus-frame map on rf's grid about the region's centre, and - when the Subtract job kept the region of a
    mask (mask_marks keep) - only what that mask holds: what the re-centred images show."""
    v = rf.map(torch.as_tensor(np.asarray(vol, np.float32)), vol_apix)
    q = rf.subtract_job
    if q.params.get("mask") not in (None, "", 0) and q.params.get("mask_marks", "keep") == "keep":
        v = v * rf.mask(project, q.params["mask"]).to(v.device).float().clamp(0, 1)
    return v


def frame_note(rf: RecentredFrame, qj) -> str:
    """The log line of a job working in a region's frame (images_frame)."""
    return (f"{qj.name}'s images are re-centred on its region: the poses, the masks and the comparison map moved to "
            f"its centre {rf.describe()} (the region's frame, as LocalRefine and Refine3D)")


def _uncrop_roll(v: torch.Tensor, c_vox, n: int) -> torch.Tensor:
    """Inverse of _roll_crop: a b^3 map placed back in an n^3 box at voxel n//2 + c_vox, the part past the box's edge
    left out (not wrapped to the other side)."""
    ms, bs = _box_slices(n, c_vox, v.shape[0])
    out = torch.zeros((n, n, n), dtype=v.dtype, device=v.device)
    out[ms] = v[bs]
    return out


def _refinement_halves(project: Project, rj: Job, cls: int = 0):
    """Half maps, solvent mask, pixel size, FSC (per shell of a fsc_box_a box), fsc_box_a and resolution of a
    refinement: Refine3D / LocalRefine, or class cls (1-based) of a HeteroRefine."""
    import json
    from .jobs import refinement_halves
    pre = f"class{cls:02d}_" if has_classes(rj) else ""
    h1, h2, apix = refinement_halves(rj, cls)
    if rj.find(pre + "mask.mrc") is None:
        raise ValueError(f"{rj.name} has no {pre}mask.mrc")
    out = [h1, h2, read_mrc(rj.find(pre + "mask.mrc"))[0]]
    summ = project.summary_of(rj)
    if has_classes(rj):
        fp = rj.find(f"class{cls:02d}_fsc.json")
        if fp is not None:
            d = json.load(open(fp, encoding="utf-8"))
            fsc = np.asarray([0.0 if x is None else x for x in d["curves"]["corrected"]], np.float64)
            box_a = float(d["box_a"])
            res_f = d.get("resolution_a")
        else:       # (a multi-class InitialModel made before it wrote them): from the half maps, as the job does
            from .abinitio import corrected_masked_fsc, resolution_from_fsc
            f_c = corrected_masked_fsc(*(torch.as_tensor(np.array(x)) for x in out))
            fsc, box_a = f_c.numpy().astype(np.float64), out[0].shape[0] * apix
            res_f = resolution_from_fsc(f_c, box_a)
        res = next((c.get("resolution_solvent_mask_a") or c.get("resolution_a") for c in class_table(summ)
                    if c["cls"] == cls), None) or float(res_f or 8.0)
    elif summ.get("fsc_solvent"):
        fsc = np.asarray([np.nan if x is None else x for x in summ["fsc_solvent"]], np.float64)   # (LocalRefine: None
        box_a = float(summ.get("fsc_box_a") or summ["box"] * summ["apix"])                   # where NaN)
        res = float(summ.get("resolution_solvent_mask_a") or summ.get("resolution_a") or 8.0)
    else:   # a job whose summary keeps no curve (an InitialModel of one model): from its half maps, as it measured it
        from .abinitio import corrected_masked_fsc, resolution_from_fsc
        f_c = corrected_masked_fsc(*(torch.as_tensor(np.array(x)) for x in out))
        fsc, box_a = f_c.numpy().astype(np.float64), out[0].shape[0] * apix
        res = float(summ.get("resolution_solvent_mask_a") or summ.get("resolution_a") or resolution_from_fsc(f_c, box_a))
    return out[0], out[1], out[2], apix, fsc, box_a, float(res)


def _fsc_weighted(v: np.ndarray, apix: float, b: int, apix_b: float, fsc: np.ndarray, fsc_box_a: float,
                  res_a: float, dev) -> torch.Tensor:
    """A map resampled to b^3 at apix_b, weighted by sqrt(2 FSC / (1 + FSC)) and cut at res_a (real, on dev)."""
    from .jobs import map_to_box
    v = map_to_box(v, apix, b, apix_b).to(dev)
    kr = kgrid3(b, dev, half=False) / (b * apix_b)                                     # 1/A
    f_ = np.interp((kr * fsc_box_a).cpu().numpy(), np.arange(len(fsc)), np.clip(fsc, 0, 1), right=0.0)
    w = torch.as_tensor(np.sqrt(2 * f_ / (1 + f_)), device=dev, dtype=torch.float32) * (kr <= 1 / res_a)
    return torch.fft.ifftn(torch.fft.fftn(v) * w).real


# --------------------------------------------------------------------------------------------- Subtract
MASK_MARKS = ("keep", "remove")
REVERT_COPIES = ("best", "all")


@dataclass
class SubtractSettings:
    mask_marks: str = "keep"        # what the mask input marks: "keep" = the region to keep (the map OUTSIDE the mask
                                    # is subtracted: one domain, one subunit, a bound factor); "remove" = the density to
                                    # remove (the map INSIDE the mask is subtracted: a detergent micelle, a nanodisc, a
                                    # Fab, a flexible domain; the rest of the particle is kept). Re-centring and the new
                                    # box follow the region kept
    sym_expand: str = "C1"          # symmetry expansion: each particle once per operator of this point group (the
                                    # user's choice, never applied unless the user states it; C1: none). Copy k keeps the masked region at its
                                    # k-th symmetry position (own image and pose; uid kept, column `copy`)
    subtract: bool = True           # subtract the map outside the mask (inside it with mask_marks "remove"); off: only
                                    # expand / re-centre / re-box
    recentre: bool = True           # centre each new box on the centre of the region kept at the particle's pose
    box: int = 0                    # new box (px, even; cut around the new centre); 0: the particles' box
    res_a: float = 0.0              # the map is low-passed to this before projection (A; 0: the refinement's resolution)
    scale: str = "particle"         # "particle": a per-shell scale (all particles) and a per-particle scale of the map's
                                    # projection to each image; "shell": the per-shell scale only
    res_lo_a: float = 40.0          # band of the scale fits: from this resolution (A) to res_a
    pad: float = 2.0                # the model of each image (projection, CTF, shift) is made in a box this many times
                                    # the particles' box and cut to it, as the image was cut from its micrograph: the
                                    # CTF spreads the signal of density near the box edge outside the box, and the
                                    # particle's shift moves density across the edge - in the particles' own box both
                                    # would wrap round to the opposite edge and be subtracted where nothing is. 1: in
                                    # the particles' box
    revert: bool = False            # give back the ORIGINAL images instead: the images of the particles input (a
                                    # Subtract job, or a refinement / classification / selection of its particles) as
                                    # they were before any subtraction, in their original box, with the poses of the
                                    # poses input carried back to that box (re-centring and box undone; a region frame's
                                    # move too). No image is written (the original stacks are read); the mask and the
                                    # subtraction settings are not used
    copies: str = "best"            # revert of symmetry-expanded copies: "best" = one row per particle, its best-fitting
                                    # copy's pose turned back by that copy's symmetry operator (a pose of the whole
                                    # particle); "all" = every copy kept as a pose of the original image (copy k at
                                    # pose A S_k, as SymExpand's rows)
    dtype: str = "float16"          # precision of the new particle stacks
    particle_format: str = "project"  # particle stacks written as: "project" = the project's setting (Compute &
                                    # storage), "mrcs" (MRC), "int8" (.npy, 2x smaller than float16), "int8-zstd" (.i8z,
                                    # ~2.6x); stored resolved when the job is made (particlestore.py)
    batch: int = 256                # particles per GPU batch (fewer if memory is short)
    gpus: str = "auto"              # GPU to use: "auto" (the one with most free memory) or a number like "1"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting


# the jobs whose poses Subtract takes: a refinement with the map and half maps the poses were found against or made
# from (jobs.REFINEMENT_JOBS), or a SymExpand of one (every copy)
POSE_JOBS = ("Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "InitialModel", "Reconstruct", "Sieve", "SymExpand")


def reverted(job) -> bool:
    """A Subtract job made with revert: its images are the original (not subtracted) ones of its source."""
    return job is not None and job.type == "Subtract" and bool((job.params or {}).get("revert"))


def check_subtract(s: SubtractSettings, old: SubtractSettings | None = None) -> None:
    """The settings refusals of a Subtract job (made, or edited in place: scheduler.change_settings, with the old
    settings: revert is what the job's inputs were made for, never switched on a made job)."""
    from .jobspec import refuse
    if s.res_lo_a <= 0 or (s.res_a > 0 and s.res_lo_a <= s.res_a):
        refuse(f"res_lo_a {s.res_lo_a:g} A: the scale fits' band runs from it to res_a - give a coarser "
               "resolution than res_a (default 40 A)")
    if str(s.mask_marks) not in MASK_MARKS:
        refuse(f"mask_marks {s.mask_marks!r}: keep (the mask marks the region to keep) or remove (the mask marks the "
               f"density to remove)")
    if str(s.copies) not in REVERT_COPIES:
        refuse(f"copies {s.copies!r}: best (one pose per particle) or all (every symmetry copy)")
    if not 1.0 <= float(s.pad) <= 4.0:
        refuse(f"pad {s.pad:g}: from 1 (the model made in the particles' box) to 4")
    if old is not None and bool(old.revert) != bool(s.revert):
        refuse("revert: a revert and a subtraction take different inputs - make a new Subtract job")


def subtract_job(project: Project, particles, poses, mask, s: SubtractSettings, label: str = "") -> Job:
    """particles: an Extract / Polish / CtfRefine / Select / Subtract / SymExpand job; poses: the job whose poses and
    map are used (Refine3D, HeteroRefine, Class3D, LocalRefine; or a SymExpand job: every copy, subtracted per copy);
    mask: a MaskCreate job, the region to keep (mask_marks "keep") or the density to remove ("remove").
    revert: particles = subtracted particles (a Subtract job, or a refinement / classification / selection of its
    particles), poses = the job whose poses are carried back (default: the particles job's); no mask."""
    # res_lo_a 0 divided by zero after the maps had loaded; finer than res_a left an empty fit band (scales 0: nothing
    # subtracted, only the generic scale warning)
    from .jobspec import refuse
    check_subtract(s)
    if s.revert:
        return _revert_job(project, particles, poses, mask, s, label)
    p, q = project.job(particles), project.job(poses)
    if q.type not in POSE_JOBS and not reverted(q):
        from .jobinputs import REFUSED_POSES
        raise ValueError(f"Subtract cannot take {q.name} as poses: {REFUSED_POSES['Subtract']}")
    if reverted(q) and q.status == "finished" and not project.summary_of(q).get("halves_match_map", False):
        refuse(f"{q.name}'s half sets are not those of the map its poses go with: each particle's own half map "
               f"cannot be subtracted (subtract at the poses of the refinement those half sets come from)")
    if mask in (None, "", 0):
        refuse("Particle subtraction: the mask input is required (made on the refinement's map: the region to keep "
               "with mask_marks keep, or the density to remove with mask_marks remove); revert takes none")
    m = project.job(mask)
    from .jobinputs import need
    m = need(project, m, ("mask",), who="Subtract")        # a MaskCreate job, or any job holding a mask
    if q.type == "SymExpand" and s.sym_expand.upper() != "C1":
        raise ValueError(f"{q.name} is already symmetry-expanded ({q.params.get('sym')}): set sym_expand to C1")
    if s.recentre:              # (a map whose frame is not known yet - queued - is checked when the job runs)
        why_ = nested_region_refusal(project, q, "Subtract")
        if why_:
            refuse(why_)
    ex = p if p.type in PARTICLE_JOBS else project.ancestor(p, PARTICLE_JOBS)
    if ex is None:
        raise ValueError(f"{p.name} holds no particles")
    if s.subtract:              # (a poses job without a map yet is checked when the job runs)
        try:
            why_ = resubtraction_refusal(project, ex, subtraction_map_job(project, q))
        except (KeyError, ValueError, OSError):
            why_ = None
        if why_:
            refuse(f"Subtract: {why_}")
    from .abinitio import symmetry_ops
    symmetry_ops(s.sym_expand)                                      # a group it knows (Cn, Dn)
    if s.box and (s.box % 2 or s.box > int(ex.params.get("box", 1 << 30))):
        raise ValueError(f"box {s.box}: an even number of pixels, at most the particles' box")
    e = ex.params
    keep = {k: e[k] for k in ("picks", "micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark") if k in e}
    if s.box:
        keep.update(box=s.box, box_a_used=round(s.box * float(e.get("out_apix", 1.0)), 2))
    xs = str(q.params.get("sym")).upper() if q.type == "SymExpand" else s.sym_expand.upper()
    tag = ("sub" + ("_out" if s.mask_marks == "remove" else "") if s.subtract else "rebox") \
        + (f"_{xs}x" if xs != "C1" else "") + (f"_{s.box}px" if s.box else "")
    return project.new_job("Subtract", dict(params_of(s), particles=p.id, poses=q.id, mask=m.id, source=ex.id, **keep),
                           [x for i, x in enumerate([p, q, m]) if x.id not in [y.id for y in [p, q, m][:i]]],
                           label or f"{tag}_mask{m.id:03d}_on{q.id:03d}")


CARRY = ("scale",)          # per-particle columns of the poses carried to the subtracted rows (the refinement's
                            # contrast scale: a Reconstruct / Refine3D at a Subtract's or a revert's poses inserts with it)


# --------------------------------------------------------------------------------------------- revert
_IMAGE_COLUMNS = ("uid", "movie", "x_a", "y_a", "dx_a", "dy_a", "slice", "stack_w", "stack_id", "sign", "score",
                  "sub_scale", "defocus_u", "defocus_v", "defocus_angle", "phase_shift", "ctf_bfactor", "ctf_scale",
                  "optics_group", "ctf_delta_a", "ctf_cc_gain")
_POSE_COLUMNS = ("rot", "tilt", "psi", "shift_x_a", "shift_y_a", "half", "fit", "copy", "cls", "used", "scale",
                 "maxprob")
# a revert's rows: the original images' table less its pose columns, then every column of the poses' table but the
# images' (shifts moved; columns relative to other box centres - a LocalRefine's anchor_* / fulcrum_* - left out)


def subtractions_behind(project: Project, job) -> tuple[list, Job | None]:
    """The Subtract jobs (not reverts) whose images a particle job's images are, the latest first, and the particle job
    whose images the first of them subtracted from (the original images); ([], None) for images never subtracted."""
    from .jobinputs import images_of
    j = images_of(project, project.job(job))
    if j.type not in PARTICLE_JOBS:                         # (a Select: the images it selects from)
        j = project.ancestor(j, PARTICLE_JOBS)
    chain = []
    while j is not None and j.type == "Subtract" and not reverted(j) and j.id not in [c.id for c in chain]:
        chain.append(j)
        nxt = j.params.get("source")
        j = project.job(nxt) if nxt not in (None, "", 0) else None
    return (chain, j) if chain else ([], None)


def resubtraction_refusal(project: Project, source, rj: Job) -> str | None:
    """Why the map of rj cannot be subtracted from the images of the particle job source, or None: images a Subtract
    job already subtracted from take only a map made from those same subtracted images. The map of the particles
    before that subtraction still holds the part already removed, and subtracting it again leaves that part's
    negative in the images (Subtract keep -> LocalRefine -> Subtract at its poses: 0.41 of the removed part's energy
    back, correlation with it -0.99; tests/test_subtract.py)."""
    chain, orig = subtractions_behind(project, source)
    if not chain:
        return None
    try:
        behind = [c.id for c in subtractions_behind(project, rj)[0]]
    except (KeyError, ValueError, OSError):
        behind = []
    if behind == [c.id for c in chain]:
        return None
    return (f"the particles are {chain[0].name}'s subtracted images and the map of {rj.name} was made from the images "
            f"before that subtraction, so its density would be subtracted a second time: choose the original "
            f"particles" + (f" ({orig.name})" if orig is not None else "") + f" or a revert of {chain[0].name} as the "
            f"particles")


def expansion_group(project: Project, chain, poses_job=None) -> str:
    """The point group symmetry copies were made by: a chain of Subtract jobs' (its own sym_expand, or a SymExpand
    job's as poses), else the poses job's history (a SymExpand, a Class3D's or Subtract's sym_expand behind it - a
    LocalRefine / Class3D of SymExpand copies on subtracted particles), else C1."""
    def own(j):
        if j.type == "SymExpand":
            return str(j.params.get("sym") or "C1").upper()
        if j.type in ("Subtract", "Class3D"):
            return str(j.params.get("sym_expand") or "C1").upper()
        return "C1"
    for c in chain:
        g = own(c)
        if g != "C1":
            return g
        q = c.params.get("poses")
        q = project.job(q) if q not in (None, "", 0) else None
        if q is not None and own(q) != "C1":
            return own(q)
    if poses_job is not None:
        for nm in [poses_job.name] + list(project.lineage(poses_job)):
            g = own(project.job(nm))
            if g != "C1":
                return g
    return "C1"


def split_refusal(project: Project, rj: Job, uid, half) -> str | None:
    """Why the half maps of rj cannot be subtracted from these particles at these half sets, or None: each particle
    must meet the half map of its own half in rj's split (a revert carrying poses of another split - halves_match_map
    false - would subtract, for some particles, a half map holding the other half's particles: the gold standard
    crossed). The split is that of the job whose particles made rj's half maps: rj's own, or that of the refinement
    behind a map made from another's half maps (Sharpen refine, DensityModify maps); None where none is found."""
    own = _split_owner(project, rj)
    if own is None or half is None:
        return None
    t = project.table(own, "particles").read(["uid", "half"])
    from .jobs import match_rows
    r = match_rows(t["uid"], None, np.asarray(uid, np.int64))
    ok = r >= 0
    bad = int((np.asarray(t["half"], np.int64)[r[ok]] != np.asarray(half, np.int64)[ok]).sum())
    if not bad:
        return None
    return (f"{bad:,} particles are in the other half set than in {rj.name}, whose half maps would be subtracted from "
            f"them (poses of another half split, e.g. a revert of a refinement that split anew): the gold standard "
            f"would be crossed - set subtract off, or refine at poses of {rj.name}'s split")


def _split_owner(project: Project, rj: Job, depth: int = 8):
    """The job whose particle table holds the half split of rj's half maps: rj when its table has half sets, else
    through the job its maps were made from (Sharpen refine, DensityModify maps, VolumeTools map); None if none."""
    from .jobinputs import parse_ref
    j = rj
    for _ in range(depth):
        try:
            if "half" in project.table(j, "particles").columns:
                return j
        except (OSError, ValueError, KeyError):
            pass
        p = j.params or {}
        nxt = p.get("refine") if j.type == "Sharpen" else p.get("maps") if j.type == "DensityModify" \
            else p.get("map") if j.type == "VolumeTools" else None
        if isinstance(nxt, (list, tuple)):
            nxt = nxt[0] if nxt else None
        if nxt in (None, "", 0):
            return None
        j = project.job(parse_ref(nxt)[0])
    return None


def subtraction_map_job(project: Project, ref) -> Job:
    """The job whose half maps an in-memory subtraction of the rest of the particle uses (LocalRefine subtract,
    Modes3D at its poses): the whole particle's map (jobs.whole_map_job), and for a map made from another job's half
    maps (Sharpen, DensityModify, VolumeTools) the refinement behind it - its raw half maps and its half split."""
    from .jobs import whole_map_job
    j = whole_map_job(project, ref)
    if j.type in ("Sharpen", "DensityModify", "VolumeTools"):
        own = _split_owner(project, j)
        if own is not None:
            return own
    return j


def revert_split_refusal(project: Project, jobs_) -> str | None:
    """A make-time form of split_refusal: a finished revert among these jobs whose poses carry another split than its
    map's (halves_match_map false), or a SymExpand whose halves were made again (halves_match_map False: by filament
    or at random - not those of the refinement whose map it names), or a Subtract that carries such halves."""
    for j in jobs_:
        if j is None or j.status != "finished":
            continue
        hm = project.summary_of(j).get("halves_match_map")
        if (reverted(j) and not hm) or remade_halves(project.summary_of(j), j.type, reverted(j)):
            return (f"{j.name}'s half sets are not those of the map its poses go with: that map's half maps cannot be "
                    f"subtracted from its particles (set subtract off)")
    return None


def _revert_job(project: Project, particles, poses, mask, s: SubtractSettings, label: str = "") -> Job:
    from .jobspec import refuse
    p = project.job(particles)
    q = project.job(poses) if poses not in (None, "", 0) else p
    if mask not in (None, "", 0):
        refuse("revert gives back the original particles: no mask is used (leave the mask input empty)")
    chain, orig = subtractions_behind(project, p)
    if not chain:
        from .jobinputs import images_of
        im = images_of(project, p)
        sub = project.ancestor(im, ("Subtract",)) if im.type in ("CtfRefine", "Polish") else None
        if sub is not None and not reverted(sub):
            refuse(f"{p.name}'s images are those of {im.name}, a {im.type} of subtracted particles: revert {sub.name}'s "
                   f"particles (particles {sub.name}, poses {p.name})")
        refuse(f"{p.name}'s images were never subtracted: nothing to revert (revert takes a Subtract job, or a "
               f"refinement, classification or selection of its particles)")
    if q.status == "finished" and not {"rot", "half"} <= set(project.table(q, "particles").columns):
        refuse(f"{q.name} holds no 3D poses with half sets to carry back")     # (queued: checked when it runs)
    from .frames import frame_of
    from .jobs import map_job
    for c in chain[1:]:             # (the poses are carried in the frame of the latest subtraction's map)
        if frame_of(project, map_job(project, c)) != frame_of(project, map_job(project, chain[0])):
            refuse(f"{c.name} and {chain[0].name} subtracted with maps in different frames: poses cannot be carried "
                   f"back through both (revert takes chains of subtractions made with maps in one frame)")
    e = {}
    for j in (orig, project.ancestor(orig, ("Polish", "Extract"))):
        for k in ("picks", "micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark"):
            if j is not None and k in (j.params or {}) and k not in e:
                e[k] = j.params[k]
    ins = [x for i, x in enumerate([p, q]) if x.id not in [y.id for y in [p, q][:i]]]
    return project.new_job("Subtract", dict(params_of(s), particles=p.id, poses=q.id, mask=None, source=orig.id,
                                            subtracted=chain[0].id, **e),
                           ins, label or f"revert_on{p.id:03d}")


def run_revert(project: Project, job, s: SubtractSettings | None = None, log=print) -> dict:
    """The original images of a subtracted particle set (no image written: the table and catalog rows of the original
    particle job's images, for these particles) with the poses carried back to the original boxes: each row's aligned
    centre (the box centre of the images its poses were found on + its shift, moved out of a region frame: t - (A c)_xy)
    minus the original box centre. Symmetry-expanded rows: the best copy turned back by its operator (copies "best": A_k
    S_k^T, one row per particle), or every copy as SymExpand's rows (copies "all")."""
    from . import abinitio as ab
    from .frames import frame_of
    from .jobs import _centres, map_job, match_rows, pose_particles, selected_copies
    job = project.job(job)
    s = s or settings_of(job, SubtractSettings)
    t0 = time.perf_counter()
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    src, sub0 = project.job(job.params["source"]), project.job(job.params["subtracted"])
    chain, _ = subtractions_behind(project, sub0)
    poses = project.table(qj, "particles").read()
    pu = np.asarray(poses["uid"], np.int64)
    pc = np.asarray(poses["copy"], np.int64) if "copy" in poses else None
    from .jobinputs_core import _uids
    from .jobs_refine3d import upstream_check          # (poses found upstream: checked again now)
    u_ = _uids(project, pj)
    if u_ is not None:
        upstream_check(project, job, pj, qj, u_, pu, expanded=bool(pc is not None and (pc > 0).any()))
    # the particles input's rows (a selection of uids or of symmetry copies): only those
    sel = np.ones(len(pu), bool)
    if pj.id != qj.id:
        kc = selected_copies(project, pj)
        if kc is not None and pc is not None:
            import pandas as pd
            sel = pd.MultiIndex.from_arrays([pu, pc]).isin(pd.MultiIndex.from_arrays(list(kc)))
        else:
            sel = np.isin(pu, np.asarray(project.table(pj, "particles").read(["uid"])["uid"], np.int64))
    if not sel.any():
        raise ValueError(f"none of the particles of {pj.name} have poses in {qj.name}")
    poses = {k: np.asarray(v)[sel] for k, v in poses.items()}
    pu, pc = pu[sel], None if pc is None else pc[sel]
    A = ab.euler_to_matrix(torch.as_tensor(np.asarray(poses["rot"], np.float64)),
                           torch.as_tensor(np.asarray(poses["tilt"], np.float64)),
                           torch.as_tensor(np.asarray(poses["psi"], np.float64))).double()
    t = np.stack([poses["shift_x_a"], poses["shift_y_a"]], 1).astype(np.float64)
    # out of a region frame (a Refine3D / Class3D on re-centred images: the map moved by -c) into the frame of the map
    # the latest subtraction used
    c_of = lambda f: np.asarray(f["centre_a"], np.float64) if f else np.zeros(3)      # noqa: E731
    mj_ = map_job(project, sub0)
    c = c_of(frame_of(project, qj)) - c_of(frame_of(project, mj_))
    if np.abs(c).max() > 0:
        t = t - (A @ torch.as_tensor(c))[:, :2].numpy()
        log(f"[revert] poses of {qj.name} moved out of its region frame (centre {c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f} A)")
    on = pose_particles(project, qj)                     # the images the shifts are relative to
    on_copy = pc if (pc is not None and "copy" in project.table(on, "particles").columns) else None
    t = _centres(project, on, pu, on_copy) + t - _centres(project, src, pu)
    # symmetry copies
    group = expansion_group(project, chain, qj)
    expanded = pc is not None and bool((pc > 0).any())
    copy_out = None
    if expanded and s.copies == "best":
        ops = ab.symmetry_ops(group).double()
        fit = np.asarray(poses["fit"] if "fit" in poses else np.ones(len(pu)), np.float64)
        o = np.lexsort((pc, -fit, pu))                   # per uid: the best fit first, then the lowest copy
        first = o[np.r_[True, pu[o][1:] != pu[o][:-1]]]
        if (pc[first] >= len(ops)).any():
            raise ValueError(f"copy numbers past the {len(ops)} operators of {group}")
        A = A[torch.as_tensor(first)] @ ops[torch.as_tensor(pc[first])].transpose(1, 2)
        t, pu, poses = t[first], pu[first], {k: v[first] for k, v in poses.items()}
        log(f"[revert] {len(first):,} particles: the best-fitting of their {group} copies, turned back by its operator")
    elif expanded:
        copy_out = pc
    # the rows of the original images: their own columns, these poses
    T = project.table(src, "particles").read()
    row = match_rows(T["uid"], None, pu)
    if (row < 0).any():
        raise ValueError(f"{src.name} lacks {int((row < 0).sum())} of these particles")
    movie = np.asarray(T["movie"], np.int64)[row]
    rot, tilt, psi = ab.matrix_to_euler(A.float())
    cols = {k: np.asarray(v)[row] for k, v in T.items() if k != "movie" and k not in _POSE_COLUMNS
            and not k.startswith(("anchor_", "fulcrum_"))}
    cols.update({k: np.asarray(v) for k, v in poses.items() if k not in _IMAGE_COLUMNS and k != "copy"
                 and not k.startswith(("anchor_", "fulcrum_")) and np.asarray(v).dtype.kind in "biuf"})
    cols.update(rot=rot.numpy().astype(np.float32), tilt=tilt.numpy().astype(np.float32),
                psi=psi.numpy().astype(np.float32), shift_x_a=t[:, 0].astype(np.float32),
                shift_y_a=t[:, 1].astype(np.float32), half=np.asarray(poses["half"]).astype(np.uint8),
                fit=np.asarray(poses["fit"] if "fit" in poses else np.ones(len(pu)), np.float32))
    if copy_out is not None:
        cols["copy"] = copy_out.astype(np.int16)
    # the map the reverted poses go with (map_job) is that of the subtraction: its half maps are made of its own split,
    # so the reverted halves must be those (else a refinement starting each half from its own half map, or a
    # subtraction of each particle's own half map, would cross the gold standard: half_maps_start / subtract_job)
    mj_t = project.table(mj_, "particles").read(["uid", "half"]) if "half" in project.table(
        mj_, "particles").columns else None
    if mj_t is None:
        halves_match = False
    else:
        r_ = match_rows(mj_t["uid"], None, pu)
        halves_match = bool((r_ >= 0).all() and np.array_equal(np.asarray(mj_t["half"], np.int64)[r_],
                                                               np.asarray(poses["half"], np.int64)))
    if not halves_match:
        log(f"[revert] the half sets of {qj.name} are not those of {mj_.name}, whose maps go with these poses: a "
            f"refinement of them starts both halves from one map")
    project.table(job, "particles").write(cols, movie)
    with project._db() as c_:                           # the original stacks, as the original particle job reads them
        ch = c_.execute("SELECT movie_id, table_path, stack_path, box, apix FROM chunks WHERE job_id=?",
                        (src.id,)).fetchall()
        mv, cnt = np.unique(movie, return_counts=True)
        n_of = dict(zip(mv.tolist(), cnt.tolist()))
        now = time.time()
        c_.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                       [(job.id, int(m), tp, sp, int(n_of[int(m)]), int(bx), float(ap), now)
                        for m, tp, sp, bx, ap in ch if int(m) in n_of])
    project.consolidate(job)
    n_part = int(len(np.unique(pu)))
    P = project.particles(job, columns=["uid"])
    box, apix = int(P["box"].iloc[0]), float(P["apix"].iloc[0])
    dt = np.linalg.norm(t - np.stack([poses["shift_x_a"], poses["shift_y_a"]], 1), axis=1)     # (the re-centring undone)
    summ = dict(reverted=True, particles=n_part, images=n_part, rows=int(len(pu)),
                copies=int(pc.max() + 1) if copy_out is not None else 1, sym_expand=group if copy_out is not None else "C1",
                copies_mode=s.copies if expanded else None, box=box, apix=round(apix, 4), box_a=round(box * apix, 1),
                subtracted=False, recentred=False, source=src.name, subtractions=[c_.name for c_ in chain],
                poses=qj.name, map=map_job(project, job).name,
                frame_centre_a=[round(float(x), 2) for x in c] if np.abs(c).max() > 0 else None,
                halves_match_map=halves_match,
                recentring_undone_a_median=round(float(np.median(dt)), 2), seconds=round(time.perf_counter() - t0, 1),
                warnings=[])
    project.update_params(job, box=box, box_a_used=round(box * apix, 2))
    project.set_status(job, "finished", summ)
    log(f"[revert] {job.name}: the original images of {n_part:,} particles ({src.name}, box {box}), "
        f"{len(pu):,} rows with the poses of {qj.name} carried to their boxes, {summ['seconds']} s")
    return summ


def scale_spread(a_s: torch.Tensor, v_s: torch.Tensor) -> float:
    """The per-particle scales' true spread tau^2 = var(a) - mean estimate variance (>= 0), for their shrinkage. One
    fit sample has no spread: 0 (torch's sample variance of one value is NaN, which went into every pixel written)."""
    if a_s.numel() < 2:
        return 0.0
    v = float(a_s.var()) - float(v_s.mean())
    return max(v, 0.0) if v == v else 0.0


def _band_volumes(project: Project, rj: Job, cls_list, keep_mask_ref, b: int, apix: float, res_a: float | None,
                  dev, log=print, inside: bool = False, removed_ref=None):
    """Per class and half: (whole map, map outside the keep mask - or inside the mask, inside=True: a mask of the
    density to remove) as _BandVolumes projecting at box b / apix, and the resolution used. The mask is resampled to
    the refinement's grid. removed_ref: a mask of density the images no longer hold, left out of both."""
    from .abinitio import Volume, auto_pad
    from .jobs import load_mask
    from .polish import _BandVolume
    vols, used_res, info = {}, {}, {}
    for k in cls_list:
        h1, h2, smask, ap_r, fsc, fsc_box_a, res_r = _refinement_halves(project, rj, k)
        res = float(res_a or res_r)
        bb = min(b, int(math.ceil(2 * b * apix / res / 2)) * 2 + 8)
        apb = b * apix / bb
        keep = load_mask(project, keep_mask_ref, h1.shape[0], ap_r, frame=frame_of(project, rj), like=rj)
        if removed_ref not in (None, "", 0):        # (already gone from the images: not in the whole map either)
            smask = smask * (1 - load_mask(project, removed_ref, h1.shape[0], ap_r, frame=frame_of(project, rj),
                                           like=rj))
        pad = auto_pad(bb, 2 * len(cls_list), dev)        # 4 spectra per class (no accumulators)
        out = []
        for h in (h1, h2):
            pair = []
            for part in (h * smask, h * smask * (keep if inside else 1 - keep)):
                v = _fsc_weighted(part, ap_r, bb, apb, fsc, fsc_box_a, res, dev)
                vol = Volume(bb, dev, pad=pad, grid_correct=pad == 1)
                vol.set_real(v)
                pair.append(_BandVolume(vol, b))
            out.append(pair)
        vols[k] = out
        used_res[k] = res
        info[k] = dict(band_box=bb, pad=pad, refinement_res_a=round(res_r, 2))
        log(f"[subtract] map{'' if k == 0 else f' class {k}'}: half maps at {res:.2f} A, band box {bb} (pad {pad})")
    return vols, used_res, info


def _rows(project: Project, job: Job):
    """The images to subtract and the rows made from them. Returns P (DataFrame, one row per image: stack, slice,
    centre, CTF, uid ...; sorted by micrograph and stack slice) and per row (the rows of an image next to each other, in
    image order): img (index into P), A (n, 3, 3), t (n, 2) A relative to the image's box centre, half, cls (1-based;
    0: not a class job), fit, copy (or None). One row per image, except for poses with several copies per particle
    (a SymExpand job): a row per copy, the image shared."""
    from .abinitio import euler_to_matrix
    from .jobs import _centres, match_rows, polish_track_offsets
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    poses = project.table(qj, "particles").read()
    from .jobinputs_core import _uids
    from .jobs_refine3d import upstream_check          # (poses found upstream: checked again now)
    u_ = _uids(project, pj)
    if u_ is not None:
        upstream_check(project, job, pj, qj, u_, poses["uid"],
                       expanded=bool("copy" in poses and (np.asarray(poses["copy"]) > 0).any()))
    rj = subtraction_map_job(project, qj)
    ex = project.job(job.params["source"])
    P = project.particles(ex)
    if pj.type not in PARTICLE_JOBS:
        uids = project.selected_uids(pj) if pj.type == "Select" else project.table(pj, "particles").read(["uid"])["uid"]
        P = P[np.isin(P["uid"].to_numpy(np.int64), np.asarray(uids, np.int64))]
    if "half" not in poses:
        raise ValueError(f"{qj.name} has no half sets (made by an older version: run the refinement again)")
    from .jobs import selected_copies
    kept_ = selected_copies(project, pj) if pj.id != qj.id else None
    if kept_ is not None and "copy" in poses:       # some copies of each particle (a class choice): only those
        import pandas as pd
        sel_ = pd.MultiIndex.from_arrays([np.asarray(poses["uid"], np.int64), np.asarray(poses["copy"], np.int64)]
                                         ).isin(pd.MultiIndex.from_arrays(list(kept_)))
        poses = {k: np.asarray(v)[sel_] for k, v in poses.items()}
    cp = P["copy"].to_numpy(np.int64) if "copy" in P else None
    pc = poses.get("copy")
    pu = np.asarray(poses["uid"], np.int64)
    if cp is None and pc is not None and (np.asarray(pc) > 0).any():      # expanded poses: every copy of an image
        o = np.lexsort((np.asarray(pc, np.int64), pu))
        uid = P["uid"].to_numpy(np.int64)
        lo, hi = np.searchsorted(pu[o], uid, "left"), np.searchsorted(pu[o], uid, "right")
        ok = hi > lo
        lo, cnt = lo[ok], (hi - lo)[ok]
        img = np.repeat(np.arange(len(lo)), cnt)
        r = o[np.repeat(lo, cnt) + np.arange(len(img)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
        copy = np.asarray(pc, np.int64)[r]
    else:
        rows = match_rows(pu, pc, P["uid"].to_numpy(np.int64), cp)
        ok = rows >= 0
        r = rows[ok]
        img = np.arange(len(r))
        copy = None if cp is None else cp[ok]
    if not ok.any():
        raise ValueError(f"none of the particles of {pj.name} have poses in {qj.name}")
    P = P[ok].reset_index(drop=True)
    c_box = P[["x_a", "y_a"]].to_numpy(np.float64)[img]
    on = project.aligned_particles(qj)
    c_al = _centres(project, on, pu[r], None if pc is None else np.asarray(pc)[r]) \
        + np.stack([poses["shift_x_a"][r], poses["shift_y_a"][r]], 1)
    off = polish_track_offsets(project, ex, P["uid"].to_numpy(np.int64)[img], None, on)
    if off is not None:                                   # an older Polish's images: at their refined centres
        c_box = c_box - off
    A = euler_to_matrix(torch.as_tensor(poses["rot"][r]), torch.as_tensor(poses["tilt"][r]),
                        torch.as_tensor(poses["psi"][r])).float()
    cls = (poses["cls"][r].astype(np.int64) + 1) if (has_classes(rj) and "cls" in poses) else np.zeros(len(r), np.int64)
    fit = poses["fit"][r].astype(np.float32) if "fit" in poses else np.ones(len(r), np.float32)
    o = np.lexsort((P["slice"].to_numpy(), P["movie_id"].to_numpy()))              # by micrograph, then stack slice
    P = P.iloc[o].reset_index(drop=True)
    inv = np.empty(len(o), np.int64)
    inv[o] = np.arange(len(o))
    img = inv[img]
    ro = np.argsort(img, kind="stable")                                            # rows follow their images
    _rows.carry = {k: np.asarray(poses[k])[r][ro].astype(np.float32) for k in CARRY if k in poses}
    # the poses the whole particle's map was made at, where the poses job's are a region's refined ones (a
    # LocalRefine's table: anchor_* = the poses its chain started from): the model of the rest of the particle is
    # projected at those, as LocalRefine's own subtraction (run_subtract)
    _rows.anchor = None
    if all(f"anchor_{k}" in poses for k in ("rot", "tilt", "psi", "shift_x_a", "shift_y_a")):
        A_anc = euler_to_matrix(torch.as_tensor(poses["anchor_rot"][r]), torch.as_tensor(poses["anchor_tilt"][r]),
                                torch.as_tensor(poses["anchor_psi"][r])).float()
        d_anc = np.stack([np.asarray(poses["anchor_shift_x_a"])[r] - np.asarray(poses["shift_x_a"])[r],
                          np.asarray(poses["anchor_shift_y_a"])[r] - np.asarray(poses["shift_y_a"])[r]], 1)
        _rows.anchor = (A_anc[torch.as_tensor(ro)], ((c_al - c_box) + d_anc)[ro].astype(np.float32))
    return P, img[ro], A[torch.as_tensor(ro)], (c_al - c_box)[ro].astype(np.float32), \
        poses["half"][r][ro].astype(np.int64), cls[ro], fit[ro], None if copy is None else copy[ro]


@logged
def run_subtract(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .cli import pick_devices
    from .engine import TWO_PI, ctf_2d, freqs, gpu_free, release_cache
    from .jobs import half_map_files, load_mask, map_job
    from .pipeline import optics_of
    from .particlestore import read_rows
    import mrcfile
    job = project.job(job)
    s = settings_of(job, SubtractSettings)
    if s.revert:
        return run_revert(project, job, s, log)
    t_start = time.perf_counter()
    qj, mj = project.job(job.params["poses"]), project.job(job.params["mask"])
    why_ = revert_split_refusal(project, [qj])     # (a revert still queued when this job was made: checked now)
    if why_ and (reverted(qj) or s.subtract):     # (a resplit SymExpand: only its half maps' subtraction is refused)
        raise ValueError(why_)
    remove = s.mask_marks == "remove"
    # the whole particle's map (a LocalRefine's holds its region only); for a map made from another job's half maps
    # (a LocalRefine whose reference is a Sharpen job) the refinement behind it, as LocalRefine's own subtraction
    rj = subtraction_map_job(project, qj)
    if s.recentre:                           # (made while that map's job was queued: its frame known now)
        why_ = nested_region_refusal(project, qj, job.name)
        if why_:
            raise ValueError(why_)
    if s.subtract:
        why_ = resubtraction_refusal(project, job.params["source"], rj)
        if why_:
            raise ValueError(f"Subtract: {why_}")
    P, img0, A0, t0_, half0, cls0, fit0, copy0 = _rows(project, job)
    # each particle meets the half map of its own half only if the poses' halves are the split of the map subtracted
    # (poses of a LocalRefine whose reference is a refinement that split the particles anew: checked as LocalRefine
    # and Modes3D check it)
    why_ = split_refusal(project, rj, P["uid"].to_numpy(np.int64)[img0], half0)
    if why_:
        raise ValueError(why_)
    n0 = len(P)                                           # images read (particles, or images of expanded particles)
    b = int(P["box"].iloc[0])
    apix = float(P["apix"].iloc[0])
    if (P["box"] != b).any():
        raise ValueError("particles of different box sizes")
    box_a = b * apix
    nb_out = int(s.box or b)
    copies_in = copy0 is not None and bool((copy0 > 0).any())
    S = len(ab.symmetry_ops(s.sym_expand))
    if S > 1 and copies_in:
        raise ValueError(f"{project.job(job.params['particles']).name} is already symmetry-expanded")
    dev = torch.device(pick_devices(s.gpus, 1)[0] if s.gpus != "auto" else
                       gpu.device(max(gpu.usable(), key=lambda i: gpu_free(gpu.device(i)))))
    gpu.set_device(dev)
    if dev.type != "cpu":
        gpu.reset_peak_memory_stats(dev)
    # the region kept: centre and size in the refinement's frame
    p_r = half_map_files(rj, 1)[0]                  # (class 1's of a multi-class job: the same grid)
    if p_r is None:
        raise ValueError(f"{rj.name} has no half maps")
    with mrcfile.open(p_r, permissive=True, header_only=True) as f:
        n_r, ap_r = int(f.header.nz), float(f.voxel_size.x)
    from .frames import frame_of
    keep_r = load_mask(project, mj.id, n_r, ap_r, frame=frame_of(project, rj))
    edge_a = mask_edge_a(keep_r, ap_r)
    if remove:      # the region kept: the particle (the refinement's solvent mask) outside the mask
        sm_p = rj.find("mask.mrc") or rj.find("class01_mask.mrc")
        if sm_p is None:
            raise ValueError(f"{rj.name} has no mask.mrc")
        keep_r = np.clip(load_mask(project, sm_p, n_r, ap_r, frame=frame_of(project, rj)), 0, 1) * (1 - keep_r)
    c_mask, radius = mask_geometry(keep_r, ap_r)
    log(f"[subtract] {n0:,} images of {project.job(job.params['particles']).name} with poses in {qj.name}; mask "
        f"{mj.name} ({'the density to remove: the map inside it is' if remove else 'the region to keep: the map outside it is'}"
        f" subtracted, soft edge {edge_a:.1f} A); region kept: centre ({c_mask[0]:.1f}, {c_mask[1]:.1f}, "
        f"{c_mask[2]:.1f}) A from the map centre, radius {radius:.0f} A; {len(img0) * S:,} rows ({S} per pose row); "
        f"box {b} -> {nb_out} px at {apix:.3f} A")
    # rows: one per (image, copy); own expansion (sym_expand) as SymExpand's: row j S + k = pose row j at A_j S_k
    if S > 1:
        from .symexpand import expand_poses
        A, copy, j_ = expand_poses(A0, s.sym_expand)
        src_i, t, half_r, cls_r, fit_r = img0[j_], t0_[j_], half0[j_], cls0[j_], fit0[j_]
        carry = {k: v[j_] for k, v in _rows.carry.items()}
    else:
        A, copy, src_i, t, half_r, cls_r, fit_r = A0, copy0, img0, t0_, half0, cls0, fit0
        carry = dict(_rows.carry)
    # the poses of the model that is fitted and subtracted. At a LocalRefine's poses the region's refined pose is not
    # the pose of the rest of the particle: the whole particle's map was made at the poses the chain started from, and
    # its projection there is what the images hold outside the region (a 25 deg hinge, keep the moving body: 0.38 of
    # the rest left at the refined poses, 0.04 at the starting ones). The region's centre, the re-centring and the
    # poses written stay the refined ones. Removing the LocalRefine's own region is the one case the refined pose
    # models (mask_marks remove with that job's mask).
    A_mod, t_mod = A, t
    own_region = remove and qj.type == "LocalRefine" and str(qj.params.get("mask")) == str(mj.id)
    if _rows.anchor is not None and s.subtract and not own_region:
        A_mod, t_mod = _rows.anchor
        if S > 1:
            A_mod, t_mod = expand_poses(A_mod, s.sym_expand)[0], t_mod[j_]
        log(f"[subtract] the map is projected at the poses {qj.name} started from (the whole particle's), the kept "
            f"region placed at its refined poses")
    off = np.searchsorted(src_i, np.arange(n0 + 1))                 # rows of image i: off[i]:off[i + 1]
    S_eff = int(copy.max()) + 1 if copy is not None else 1
    c_t = torch.as_tensor(c_mask, dtype=torch.float32)
    p_off = ((A @ c_t)[:, :2].numpy() + t) if s.recentre else np.zeros_like(t)     # region's centre in the box (A)
    n = len(A)
    lim = 0.5 * nb_out * apix
    outside = float(np.mean(np.abs(p_off).max(1) + min(radius, lim) > 0.5 * box_a))
    if outside > 0.01:
        log(f"[subtract] warning: for {outside * 100:.1f}% of the particles the region reaches past the original box")
    if s.recentre and radius > lim:
        log(f"[subtract] warning: the region (radius {radius:.0f} A) is larger than the new box ({2 * lim:.0f} A)")
    # CTF and optics; optics a CtfRefine applies on the fly (polish.particle_optics): images corrected as read, the
    # defocus in the corrected frame, the even aberrations in the CTF
    optics = optics_of(project, project.job(job.params["source"]))
    from .polish import particle_optics
    po = particle_optics(project, project.job(job.params["source"]), lambda: P["uid"].to_numpy(np.int64))
    if po["fit"] is not None:
        from .optics import transform_defocus
        du, dv, an = transform_defocus(P["defocus_u"].to_numpy(np.float64), P["defocus_v"].to_numpy(np.float64),
                                       P["defocus_angle"].to_numpy(np.float64), po["fit"].mag)
        P = P.assign(defocus_u=du, defocus_v=dv, defocus_angle=an)
        fix_g = torch.as_tensor(np.asarray(po["group"], np.int64))
        log(f"[subtract] optics of {', '.join(po['jobs'])} applied to the images as they are read")
    import dataclasses
    if po["even"] is not None:
        optics = dataclasses.replace(optics, even_u4=tuple(po["even"][0]), even_s_max=po["even"][1])
    if po["ctf_mag"] is not None:
        optics = dataclasses.replace(optics, ctf_mag=po["ctf_mag"])
    ctf_p = torch.zeros((n0, 6))
    ctf_p[:, 0] = torch.as_tensor(P["defocus_u"].to_numpy(np.float64))
    ctf_p[:, 1] = torch.as_tensor(P["defocus_v"].to_numpy(np.float64))
    ctf_p[:, 2] = torch.as_tensor(P["defocus_angle"].to_numpy(np.float64))
    ctf_p[:, 5] = 1.0
    from .ctflocal import CTF_COLUMN
    from .export import ctf_extra                  # phase shift, CTF B-factor / scale (CtfRefine, an imported set)
    xc = ctf_extra(project, P, project.ancestor(job.params["source"], "Extract"), P["uid"].to_numpy(np.int64))
    for k_, v_ in xc.items():
        ctf_p[:, CTF_COLUMN[k_]] = torch.as_tensor(v_)
    cls_list = sorted(set(int(c) for c in cls_r))
    vols, used_res, vinfo = _band_volumes(project, rj, cls_list, mj.id, b, apix, s.res_a or None, dev, log,
                                           inside=remove)
    res_hi = max(used_res.values())
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / s.res_lo_a) & (kr <= box_a / res_hi)
    shell = torch.round(kr).long().clamp(max=b // 2)
    nsh = b // 2 + 1
    herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
    ph = TWO_PI / box_a
    bp = padded_box(b, s.pad)                           # the box the image models are made in (then cut to b)
    fyp, fxp = (fy, fx) if bp == b else freqs(bp, dev)
    php = TWO_PI / (bp * apix)
    free = ab._free(dev)                                # (cached blocks released first; one GPU, no threads)
    bt = int(max(16, min(s.batch, free * 0.3 / (bp * (bp // 2 + 1) * 8 * 14))))

    stacks_, slices_ = P["stack"].to_numpy(), P["slice"].to_numpy()
    sign_ = P["sign"].to_numpy(np.float32) if "sign" in P else None

    def read_movie(rows):
        """Images (len(rows), b, b) of these particle rows (one micrograph's: one stack file, or several for an
        import read in place)."""
        rows = np.asarray(rows)
        img = read_rows(stacks_, slices_, sign_, rows, b, lambda s_: scratch.local_path(project.abs(s_)))
        if po["fit"] is not None:
            from .optics import correct_images
            g_ = fix_g[torch.as_tensor(np.asarray(rows))]
            img = np.concatenate([correct_images(torch.as_tensor(img[k:k + 256], device=dev), po["fit"], box_a,
                                                 g_[k:k + 256]).cpu().numpy() for k in range(0, len(img), 256)])
        return img

    def models(X, ii, rr):
        """For rows rr (expanded) of the images X (of particles ii): CTF x shift x projection of the whole map and of
        the map outside the mask, each particle at its own half (and class)."""
        A_ = A_mod[rr].to(dev)
        ctf = ctf_2d(ctf_p[ii].to(dev), optics, fyp, fxp, bp * apix)          # (on the grid of the model's box)
        tt = torch.as_tensor(t_mod[rr], device=dev)
        e = torch.exp(-1j * php * (fxp[None, None, :] * tt[:, 0, None, None] + fyp[None, :, None] * tt[:, 1, None, None]))
        Mf = torch.empty((len(rr), b, b // 2 + 1), dtype=torch.complex64, device=dev)
        Mo = torch.empty_like(Mf)
        hh, cc = half_r[rr], cls_r[rr]
        for k in cls_list:
            for h in (0, 1):
                sel = np.flatnonzero((hh == h) & (cc == k))
                if len(sel):
                    si = torch.as_tensor(sel, device=dev)
                    Mf[si] = vols[k][h][0].project(A_[si])
                    Mo[si] = vols[k][h][1].project(A_[si])
        f = ctf * e
        return model_in_box(Mf, f, b, bp), model_in_box(Mo, f, b, bp)

    def fft(img):
        return torch.fft.rfft2(torch.as_tensor(img, device=dev), norm="forward")

    # ---- per-shell scale g(k), noise and the spread of per-particle scales, from a subset of whole micrographs
    rng = np.random.default_rng(0)
    movies = P["movie_id"].to_numpy()
    um, first_, count_ = np.unique(movies, return_index=True, return_counts=True)   # (P is sorted by micrograph)
    of_movie = {int(m): np.arange(f_, f_ + c_) for m, f_, c_ in zip(um, first_, count_)}
    cache, taken = [], 0
    for m in rng.permutation(um):
        ii = of_movie[int(m)]
        cache.append((fft(read_movie(ii)).cpu(), ii))
        taken += off[ii[-1] + 1] - off[ii[0]]
        if taken >= 2000:
            break

    def subset_():
        for Xc, ii in cache:
            X = Xc.to(dev)
            rr = np.arange(off[ii[0]], off[ii[-1] + 1])
            jj = src_i[rr] - ii[0]
            for i in range(0, len(rr), bt):
                r_, j_ = rr[i:i + bt], jj[i:i + bt]
                Xr = X[torch.as_tensor(j_, device=dev)]
                yield Xr, models(Xr, src_i[r_], r_)[0]
    # the three fits below read the same images and models: made once and kept where they fit in a fifth of the free
    # GPU memory (2,000 rows at box 600: ~6 GB; symmetry copies count as rows), else made again for each fit
    fit_bytes = taken * 2 * b * (b // 2 + 1) * 8
    fitset = list(subset_()) if fit_bytes < 0.2 * gpu_free(dev) else None
    subset = (lambda: iter(fitset)) if fitset is not None else subset_       # noqa: E731

    def per_shell(v):                                             # (nb, b, bh) -> (nsh,) sums over the half plane
        return torch.zeros(nsh, device=dev, dtype=gpu.wide(dev)).index_add_(
            0, shell.reshape(-1), (v * herm).sum(0).reshape(-1).to(gpu.wide(dev)))
    num = den = 0
    for Xr, Mf in subset():                                       # g(k): least squares over all particles (a = 1)
        num = num + per_shell((Xr.conj() * Mf).real)
        den = den + per_shell(Mf.abs() ** 2)
    k_lo, k_hi = int(math.ceil(box_a / s.res_lo_a)), int(box_a / res_hi)
    g = (num / den.clamp_min(1e-30)).float()
    gs = g.clone()
    for k in range(1, nsh - 1):                                   # 3-shell running mean
        gs[k] = g[max(0, k - 1):k + 2].mean()
    g = gs.clamp(min=0)
    g[:max(1, k_lo)] = g[max(1, k_lo)]                            # below the band: the band's first shell
    g[0] = g[1]
    g[k_hi + 1:] = 0
    G = g[shell]
    rp = rc = 0
    for Xr, Mf in subset():                                       # noise: residual power per shell
        rp = rp + per_shell((Xr - Mf * G).abs() ** 2)
        rc = rc + per_shell(torch.ones_like(Xr.real))
    sig2 = (rp / rc.clamp_min(1)).float().clamp_min(1e-30)
    w = (band / sig2[shell]) * herm                               # noise-weighted band for the per-particle fits
    # per-particle scales are noisy (variance 1 / sum w |M|^2): shrunk towards the mean by their reliability
    # (empirical Bayes: true spread tau^2 = var(a) - mean noise variance)
    a_s, v_s = [], []
    for Xr, Mf in subset():
        M_ = Mf * G
        d_ = ((M_.abs() ** 2) * w).sum((1, 2)).clamp_min(1e-30)
        a_s.append(((Xr.conj() * M_).real * w).sum((1, 2)) / d_)
        v_s.append(1.0 / d_)
    a_s, v_s = torch.cat(a_s), torch.cat(v_s)
    a_mean = float(a_s.median())
    tau2 = scale_spread(a_s, v_s)
    del cache, fitset
    log(f"[subtract] per-shell scale from {taken:,} images: {float(g[k_lo]):.3f} at {s.res_lo_a:.0f} A, "
        f"{float(g[(k_lo + k_hi) // 2]):.3f} at {box_a / max((k_lo + k_hi) // 2, 1):.1f} A, {float(g[k_hi]):.3f} at "
        f"{box_a / max(k_hi, 1):.1f} A; per-particle scale {a_mean:.3f}, spread {math.sqrt(tau2):.3f} (sd), "
        f"estimate noise {math.sqrt(float(v_s.mean())):.3f} (sd)")

    # ---- every particle: subtract, re-centre, cut, write per micrograph
    o0 = b // 2 - nb_out // 2
    a_all = np.zeros(n, np.float32)
    cc_all = np.zeros(n, np.float32)
    examples = []
    pool = ThreadPoolExecutor(2)
    # stacks encoded and written on threads while the GPU subtracts the next micrographs (the encoders - int8 + zstd,
    # float16 - are CPU work; the table and catalog rows go in one at a time, Project.add_particles); the MRC float16
    # output converted on the GPU (as numpy rounds) where it fits float16, as write_stack would decide
    import os as os_
    from collections import deque
    from .particlestore import job_format
    # (4: the codecs and MRC's header statistics are CPU work; MRC on a hard disk: 1 - parallel streams to one
    # rotating disk were 2.2x slower, 91k images 458 s with 4 writers against 209 s in line; on an NVMe disk one
    # writer left MRC write-bound, 27 - 44 s of waiting)
    mrc_ = job_format(job) == "mrcs"
    n_writers = 1 if mrc_ and _rotational(job.data_path) else max(1, min(8 if mrc_ else 4, (os_.cpu_count() or 2) // 2))
    writers = ThreadPoolExecutor(n_writers)
    pending = deque()
    turns = _Turns()                    # (rows go into the table in micrograph order, whichever writer ends first)
    half_on_gpu = s.dtype == "float16" and job_format(job) == "mrcs"
    from . import hostmem             # (the micrographs waiting for a writer: their images reserved in the host ledger)
    host_tok = None
    jobs_ = [(m, of_movie[int(m)]) for m in um]
    # per image, once (a column of a 1M-row table converted per micrograph cost O(images x micrographs))
    xy_all = P[["x_a", "y_a"]].to_numpy(np.float64)
    pick_all = xy_all - P[["dx_a", "dy_a"]].to_numpy(np.float64) if "dx_a" in P else xy_all
    uid_all = P["uid"].to_numpy(np.int64)
    ctf_cols = {k_: P[k_].to_numpy(np.float32) for k_ in ("defocus_u", "defocus_v", "defocus_angle")}
    ctf_cols.update({k_: np.asarray(v_, np.float32) for k_, v_ in xc.items()})
    fut = {i: pool.submit(read_movie, jobs_[i][1]) for i in range(min(2, len(jobs_)))}
    done = 0
    tm = dict(fits=time.perf_counter() - t_start, read_wait=0.0, compute=0.0, write_wait=0.0)   # (summary timing_s)
    try:
        host_tok = hostmem.reserve((n_writers + 2) * int(count_.max()) * max(1, n // max(n0, 1)) * nb_out * nb_out
                                   * (2 if half_on_gpu else 4), "Subtract stacks waiting to be written")
        for q_, (m, ii) in enumerate(jobs_):
            t_ = time.perf_counter()
            img = fut.pop(q_).result()
            tm["read_wait"] += time.perf_counter() - t_
            t_ = time.perf_counter()
            if q_ + 2 < len(jobs_):
                fut[q_ + 2] = pool.submit(read_movie, jobs_[q_ + 2][1])
            X = fft(img)
            rr = np.arange(off[ii[0]], off[ii[-1] + 1])
            jj = src_i[rr] - ii[0]
            outs, a_g, cc_g = [], [], []
            for i in range(0, len(rr), bt):
                r_, j_ = rr[i:i + bt], jj[i:i + bt]
                Xr = X[torch.as_tensor(j_, device=dev)]
                Mf, Mo = models(Xr, src_i[r_], r_)
                Mf, Mo = Mf * G, Mo * G
                if s.scale == "particle":
                    d_ = ((Mf.abs() ** 2) * w).sum((1, 2)).clamp_min(1e-30)
                    a = ((Xr.conj() * Mf).real * w).sum((1, 2)) / d_
                    lam = tau2 / (tau2 + 1.0 / d_)
                    a = (a_mean + lam * (a - a_mean)).clamp(min=0)
                else:
                    a = torch.ones(len(r_), device=dev)
                cc = (((Xr.conj() * Mf).real * w).sum((1, 2))
                      / (((Xr.abs() ** 2) * w).sum((1, 2)).sqrt() * ((Mf.abs() ** 2) * w).sum((1, 2)).sqrt()).clamp_min(1e-30))
                a_g.append(a)
                cc_g.append(cc)
                Y = Xr - a[:, None, None] * Mo if s.subtract else Xr
                if s.recentre:
                    pp = torch.as_tensor(p_off[r_], device=dev, dtype=torch.float32)
                    Y = Y * torch.exp(1j * ph * (fx[None, None, :] * pp[:, 0, None, None] + fy[None, :, None] * pp[:, 1, None, None]))
                y = torch.fft.irfft2(Y, s=(b, b), norm="forward")[:, o0:o0 + nb_out, o0:o0 + nb_out].contiguous()
                outs.append(y)                                  # (the cut alone: not the whole box the view would keep)
                if len(examples) < 4 and done == 0:
                    x0 = torch.fft.irfft2(Xr[:4], s=(b, b), norm="forward").cpu().numpy()
                    mo = torch.fft.irfft2(a[:4, None, None] * Mo[:4], s=(b, b), norm="forward").cpu().numpy()
                    for e_ in range(min(4, len(r_))):
                        examples.append((x0[e_], mo[e_], y[e_].cpu().numpy(), p_off[r_[e_]] / apix))
            a_all[rr], cc_all[rr] = torch.cat(a_g).cpu().numpy(), torch.cat(cc_g).cpu().numpy()
            y = torch.cat(outs)
            imgs = (y.half() if half_on_gpu and _fits_float16(y) else y).cpu().numpy()
            c_new = xy_all[src_i[rr]] + p_off[rr]
            pick = pick_all[src_i[rr]]
            Ar = A[rr]
            rot, tilt, psi = ab.matrix_to_euler(Ar)
            cols = dict(score=cc_all[rr], fit=fit_r[rr], sub_scale=a_all[rr], half=half_r[rr].astype(np.uint8),
                        **{k_: v_[rr] for k_, v_ in carry.items()},
                        rot=rot.numpy(), tilt=tilt.numpy(), psi=psi.numpy(),
                        shift_x_a=(t[rr, 0] - p_off[rr, 0]).astype(np.float32),
                        shift_y_a=(t[rr, 1] - p_off[rr, 1]).astype(np.float32),
                        **{k_: v_[src_i[rr]] for k_, v_ in ctf_cols.items()})
            if copy is not None:
                cols["copy"] = copy[rr].astype(np.float32)
            if has_classes(rj):
                cols["cls"] = (cls_r[rr] - 1).astype(np.float32)
            tm["compute"] += time.perf_counter() - t_
            t_ = time.perf_counter()
            while len(pending) > n_writers:                     # (at most this many micrographs waiting to be written)
                pending.popleft().result()
            pending.append(writers.submit(project.add_particles, job, int(m), c_new, imgs, apix, dtype=s.dtype,
                                          uid=uid_all[src_i[rr]], pick_xy_a=pick, columns=cols, turn=turns.next()))
            tm["write_wait"] = tm.get("write_wait", 0.0) + time.perf_counter() - t_
            done += 1
            if done % 50 == 0 or done == len(jobs_):
                log(f"[subtract] {done}/{len(jobs_)} micrographs, {(time.perf_counter() - t_start) / done:.2f} s each")
        t_ = time.perf_counter()
        for f_ in pending:
            f_.result()
        tm["write_wait"] = tm.get("write_wait", 0.0) + time.perf_counter() - t_
    except BaseException:
        turns.fail()                    # (writers waiting for their turn give up; the first error is raised)
        for f_ in pending:
            f_.cancel()
        raise
    finally:
        writers.shutdown(wait=True)
        pool.shutdown(cancel_futures=True)
        hostmem.release(host_tok)
    project.consolidate(job)
    seconds = time.perf_counter() - t_start
    region_a = 2 * radius
    n_part = len(np.unique(P["uid"].to_numpy()))
    xs = str(qj.params.get("sym")).upper() if qj.type == "SymExpand" else s.sym_expand.upper()
    # the particle size downstream jobs mask with (job_source: 1.25 x this, within the box): the region when re-centred
    project.update_params(job, particle_a=round(region_a if s.recentre else job.params.get("particle_a", region_a), 1),
                          box=nb_out, box_a_used=round(nb_out * apix, 2))
    figure(job.out("subtract.png"), examples, a_all, g.cpu().numpy(), box_a, k_lo, k_hi, nb_out,
           f"{job.name} · {n:,} images ({n_part:,} particles x {S_eff}) · mask {mj.name} · map {rj.name}")
    summ = dict(particles=int(n_part), images=int(n), copies=int(S_eff), sym_expand=xs, box=int(nb_out),
                apix=round(apix, 4), box_a=round(nb_out * apix, 1), subtracted=bool(s.subtract),
                recentred=bool(s.recentre), mask_marks=s.mask_marks, mask_edge_a=round(edge_a, 1), model_box=int(bp),
                mask_centre_a=[round(float(x), 1) for x in c_mask],     # (the centre of the region kept)
                region_diameter_a=round(region_a, 1), map=rj.name, map_res_a=round(res_hi, 2),
                scale_mode=s.scale, scale_median=round(float(np.median(a_all)), 4),
                scale_spread_sd=round(math.sqrt(tau2), 4), scale_estimate_noise_sd=round(math.sqrt(float(v_s.mean())), 4),
                scale_p05_p95=[round(float(np.percentile(a_all, 5)), 4), round(float(np.percentile(a_all, 95)), 4)],
                shell_scale=[round(float(x), 4) for x in g.cpu()],
                fit_cc_median=round(float(np.median(cc_all)), 4), region_outside_box_share=round(outside, 4),
                seconds=round(seconds, 1), images_per_s=round(n / max(seconds, 1e-6), 1),
                timing_s={k_: round(v_, 1) for k_, v_ in tm.items()},
                gpu_peak_gb=round(gpu.max_memory_allocated(dev) / 1e9, 2) if dev.type != "cpu" else None,
                host_peak_rss_gb=_peak_rss_gb(), dtype=s.dtype, band_volumes=vinfo)
    remade = remade_halves(project.summary_of(qj), qj.type, bool(qj.params.get("revert")))
    if remade:                  # (a SymExpand whose halves were made again: its rows' halves pass on, and so does that)
        summ.update(halves_match_map=False, split_rule=remade)
    warnings = []
    if outside > 0.01:
        warnings.append(f"for {outside * 100:.1f}% of the images the region reaches past the original box (wrapped)")
    if s.recentre and radius > lim:
        warnings.append(f"the region (radius {radius:.0f} A) is larger than the new box ({2 * lim:.0f} A)")
    if np.median(a_all) <= 0:
        warnings.append("the map's projections do not fit the particles (scale <= 0): check the poses job")
    summ["warnings"] = warnings
    project.set_status(job, "finished", summ)
    release_cache()
    log(f"[subtract] {job.name}: {n:,} images ({n_part:,} particles x {S_eff}), box {nb_out}, scale median "
        f"{summ['scale_median']} ({summ['scale_p05_p95'][0]}-{summ['scale_p05_p95'][1]}), {seconds:.0f} s")
    return summ


def figure(path, examples, a_all, g, box_a, k_lo, k_hi, nb_out, title_):
    from .plotstyle import themed
    themed(_draw)(path, examples, a_all, g, box_a, k_lo, k_hi, nb_out, title_)


def _draw(path, examples, a_all, g, box_a, k_lo, k_hi, nb_out, title_):
    """Examples (particle, model subtracted, result with the new box), the per-particle scales, the per-shell scale."""
    from .plotstyle import GRAY, T, grid_y, image_axes, norm_img, note, plt, title, top
    ne = min(3, len(examples))
    fig = plt.figure(figsize=(14, 2.6 * max(ne, 1) + 0.9))
    gs = fig.add_gridspec(max(ne, 1), 5, left=0.02, right=0.98, top=top(fig, 0.8), bottom=0.08, wspace=0.35, hspace=0.25)
    for r in range(ne):
        x0, mo, y, p = examples[r]
        b = x0.shape[0]
        lo, hi = np.percentile(x0, [1, 99.5])
        for c, (im, lab) in enumerate(((x0, "particle"), (mo, "subtracted model"), (y, f"result ({nb_out} px)"))):
            a = fig.add_subplot(gs[r, c])
            a.imshow(np.clip((im - lo) / max(hi - lo, 1e-9), 0, 1) if c < 2 else norm_img(im), cmap=GRAY)
            image_axes(a)
            if c == 0:
                o = b // 2 - nb_out // 2
                a.add_patch(plt.Rectangle((o + p[0] - 0.5, o + p[1] - 0.5), nb_out, nb_out, fill=False,
                                          ec=T.series[1], lw=1.2))
            if r == 0:
                a.set_title(lab, fontsize=9)
    a = fig.add_subplot(gs[:, 3])
    v = a_all[np.isfinite(a_all)]
    if len(v):
        a.hist(np.clip(v, *np.percentile(v, [0.5, 99.5])), bins=60, color=T.series[0])
        note(a, f"median {np.median(v):.3f}", "upper right")
    a.set(xlabel="per-particle scale", ylabel="images", title="Scale of the map to each image")
    grid_y(a)
    a = fig.add_subplot(gs[:, 4])
    k = np.arange(len(g))
    sel = (k >= 1) & (k <= k_hi + 2)
    a.plot(k[sel] / box_a, g[sel], color=T.series[0])
    a.axvspan(k_lo / box_a, k_hi / box_a, color=T.ink3, alpha=0.12, lw=0)
    a.set(xlabel="spatial frequency (1/Å)", ylabel="scale", title="Per-shell scale (band shaded)")
    grid_y(a)
    title(fig, "Particle subtraction", title_)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- LocalRefine
EXPANDED_PRIORS = dict(prior_angle_deg=0.5, prior_shift_a=0.5)
# LocalRefine of symmetry-expanded copies (a SymExpand job, or a Subtract of one): these priors where the settings keep
# the plain defaults (1 deg / 1 A). One subunit's model mask, map-model FSC, 1 deg -> 0.5 deg: C4 channel 39,352
# particles 4.5 - 3.6 A 0.511 -> 0.555, D2 enzyme 4,452 3.5 - 2.8 A 0.502 -> 0.523, D7 protease 10,113 (one alpha /
# beta pair) 3.5 - 3.0 A 0.580 -> 0.629, C8 channel 100,639 4.5 - 3.6 A 0.628 -> 0.672 - each at the level of the
# copies reconstructed at their consensus poses (0.572 / 0.524 / 0.634 / 0.669), the consensus 0.577 / 0.533 / 0.647 /
# 0.675: re-aligning a rigid subunit on its own signal moves it off the poses aligned on the whole particle


@dataclass
class LocalRefineSettings(RefineCore):
    VERSION: ClassVar[int] = 8      # 2: nu retired for local_reg (jobs.nu_renamed); 3:
                                    # min_step_deg "auto" (older jobs without it: 0.3, as they ran); 4:
                                    # particle_weights (older jobs: off, as they ran); 5: particle_weights_from_a
                                    # 8 -> 4 A (older jobs: 8, as they were made); 6: local_reg_noise unsupported (it
                                    # never took effect here: older jobs' value is dropped, they ran as they still do);
                                    # 7: within-half ref_denmod (refdenmod: the estimator that combined each half against the other is gone; jobs made
                                    # before run the within-half one and say so in their summary, ref_denmod_note); 8:
                                    # local_reg on by default, its power chosen by held-out particles (older jobs:
                                    # off / fixed, as they ran)
    STEP_MIN_AUTO_BASE: ClassVar[float] = 0.3   # min_step_deg "auto" starts from this finest step (refinecore)
    UNSUPPORTED: ClassVar[dict] = {"prior_deg": "LocalRefine has its own priors (prior, max_angle_deg / max_shift_a)",
                                   "prior_a": "LocalRefine has its own priors (prior, max_angle_deg / max_shift_a)",
                                   "relax_sym": "the symmetry copies of a pose lie outside max_angle_deg and the "
                                                "pose priors, which keep each particle near its input pose; for a "
                                                "mask over the whole symmetric assembly use Refine3D with sym_relax, "
                                                "for one subunit a SymExpand job",
                                   "local_reg_noise": "LocalRefine measures the local regularisation's noise outside the "
                                                      "particle's sphere (the rest of the particle lies outside the "
                                                      "focus mask), whatever this setting says"}
    STEP_MIN_AUTO_OFF: ClassVar[str] = ("not applied for focused refinement (not measured there; its search limits and "
                                        "pose priors narrow the pose posterior): the finest step stays 0.3 deg")
    sym: str = "C1"                 # symmetry imposed on the focused region, the user's choice (expanded copies: C1).
                                    # Its axes go through the box centre: an off-axis fulcrum is moved onto them
    fulcrum: str = "mask"           # the rotation centre: "mask" (the focus mask's centre of mass), "box" (the box
                                    # centre), "x, y, z" (A from the map's corner, voxel i at i x pixel size, as ChimeraX
                                    # shows a map at the origin and cryoSPARC takes it; "x, y, z px": voxels), or "mask
                                    # NNN" (the centre of MaskCreate job NNN's mask, e.g. a hinge between two domains)
    n_iter: int = 8                 # iterations of local search and reconstruction
    max_angle_deg: float = 20.0     # orientations searched only within this angle of the input pose (deg)
    max_shift_a: float = 10.0       # the fulcrum's projected position searched only within this distance of the
                                    # input's (A)
    prior: bool = True              # Gaussian priors on the change of orientation and of shift (in the posterior of each
                                    # local hypothesis)
    prior_angle_deg: float = 1.0    # ... standard deviation of the rotation prior (deg; 0: a third of max_angle_deg).
                                    # Wide priors let a rigid region's poses scatter. Map-model FSC 4.5-3.5 A in the
                                    # region, INX-6 lower domain vs 6KFH: consensus 0.449, sd 6.7 deg 0.304, 2 deg 0.343;
                                    # HCN1 cytoplasmic domain, mean half-map FSC 6.2-4.2 A: consensus 0.41, sd 4 / 2 / 1 /
                                    # 0.5 deg 0.27 / 0.30 / 0.40 / 0.42. Raise it to the motion expected of a flexible
                                    # region (a simulated hinge turning up to 25 deg: 10)
    prior_shift_a: float = 1.0      # ... standard deviation of the shift prior (A; 0: a third of max_shift_a)
    recentre_angles: bool = False   # the rotation prior and limit about each iteration's start, not the input pose
                                    # (poses can then travel further than max_angle_deg over the iterations)
    recentre_shifts: bool = False   # ... the same for the shift prior and limit
    prior_centre: str = "origin"    # the priors' centre: "origin" (the poses the first LocalRefine of a chain started
                                    # from - each LocalRefine writes them as anchor_* columns; one LocalRefine alone:
                                    # its input) or "input" (this job's input poses). LocalRefine chained on its own
                                    # output, half maps / map-model in the region: HCN1 copies (157k, subunit A, 4.5-3.6
                                    # A) input 0.480 / 0.462 / 0.444 / 0.430, origin 0.480 / 0.480 / 0.480 / 0.480
                                    # (poses 0.005 deg apart from round 1 on); beta-gal subunit (4.4k, 3.5-2.8 A
                                    # map-model) input 0.274 / 0.252 / 0.242 / 0.231, origin 0.271 / 0.273 / 0.272 /
                                    # 0.271
    subtract: bool = True           # subtract the consensus map outside the focus mask from the particles before
                                    # refining (in memory; as a Subtract job does, without re-centring or a new box).
                                    # Skipped for a Subtract job's particles and for symmetry-expanded rows (one image,
                                    # several copies: use a Subtract job). Without it the region's references are fitted
                                    # to whole particles
    mask: str = "static"            # the focus mask during refinement: "static" (as given) or "dynamic" (made from the
                                    # region's map every iteration below 15 A, within the focus mask)
    mask_tighten: str = "off"       # with mask "dynamic": how that mask follows the resolution (as Refine3D's;
                                    # masking.tighten_settings: off / edges / peak / peak_edges)
    res_start_a: float = 0.0        # first alignment resolution, the starting map low-passed to it (0: the input map's
                                    # resolution, at least 8 A)
    step_deg: float = 0.0           # first angular step (deg; 0: from res_start and the region's size); halves once
                                    # < 30% of particles move
    min_step_deg: str = "auto"      # finest angular step (deg), or "auto": 0.3 (STEP_MIN_AUTO_BASE). Refine3D's auto rule
                                    # (one halving finer when the pose posterior is narrower than the grid) is not
                                    # applied here (STEP_MIN_AUTO_OFF): not measured on focused refinements, and their
                                    # limits / priors narrow the posterior; the summary says so
    n_local: int = 1                # local search: (2 n + 1) steps per rotation axis
    limit_tilt_deg: float = 0.0     # view directions searched, as Refine3D's (0: the whole sphere;
                                    # X > 0 side views, tilt X - 180 - X, X < 0 top and bottom views), a pose inside when
                                    # any symmetry copy is; a starting pose outside moves to the nearest edge (then the
                                    # max_angle_deg cone is about it)
    local_reg: bool = True          # local regularisation of the region's references from each half's own statistics
                                    # (Refine3D local_reg, localreg.py): the noise from outside the
                                    # particle's sphere
    local_reg_choose: str = "auto"  # ... its power: "fixed" (local_reg_power), "heldout" - each iteration and half the
                                    # power of 1, 4, 6, 9 under which a held-out tenth of that half's particles (left
                                    # out of its reconstructions, each image's held-out sector out of its own search) are
                                    # most likely; kept once that half chose the same for 2 iterations, its held-out
                                    # particles then back in (heldout.py; each half on its own) - or "auto": heldout while local_reg_power
                                    # is -1 (the default), else fixed at the power given (an explicit 0 or 1 included)
    local_reg_power: float = -1.0   # local_reg's gain exponent (Refine3D's local_reg_power: 0 and up, as before);
                                    # -1: chosen by held-out particles (local_reg_choose auto), or 1 with
                                    # local_reg_choose fixed
    ref_denmod: bool = False        # "RefineX" (Refine3D ref_denmod): each half set's alignment reference of the region
                                    # density-modified every iteration from that half's own data (denmod.reference_prior
                                    # -> refdenmod.refine_half; the focus mask, or the half's own envelope inside it, as
                                    # the prior's protein / solvent envelope; the noise level from the two halves' FSC
                                    # in the focus region). Only the references change: the maps and their FSC are the
                                    # images' as always. Off by default: with local_reg held-out it read pure noise
                                    # finer in
                                    # tests/test_refine_honesty.py with local searches only (8 of 12 passed; alone 11 of
                                    # 12; local_reg held-out alone 12 of 12) - docs/wiki/localrefine.md
    ref_denmod_from_a: float = 6.0  # ... once the region's resolution is finer than this (A)
    marginalize: int = 0            # each particle inserted at its this many best local poses, weighted by their
                                    # posterior (pose marginalisation); 0: only the best pose
    insertion: str = "best"         # how each particle goes into the map, as Refine3D's (jobs.INSERTION): "best", "final"
                                    # (= soft_final 1), "top4" (= marginalize 4); a detailed setting changed from its
                                    # default wins
    soft_final: int = 0             # iterations with soft insertion after the local refinement ends, as Refine3D's
                                    # soft_final (each particle at the local poses holding 0.99 of its posterior)
    particle_scale: bool = False    # a contrast scale per particle, fitted every iteration
    subpixel: bool = True           # shifts between the grid points (parabola peak per axis), as Refine3D
    height_defocus: bool = False    # each row's defocus moved by the region's height along the beam: defocus + (A c)_z,
                                    # c the focus mask's centre from the particle's centre (with a reference in a
                                    # re-centred region's frame: that region's centre added), A the row's pose (image = A @ map),
                                    # as SubParticles' height_defocus (Ilca 2015). Symmetry copies then read their image
                                    # once per copy (memory and reading x the copies)
    height_sign: int = 1            # ... defocus + sign x height; -1 fits better on a map of the wrong hand (as SubParticles)
    drop_frac: float = 0.1          # share of worst-fitting particles left out of each reconstruction
    diameter_a: float = 0.0         # mask diameter for the particle images (0: from the particles - the region's size
                                    # for a re-centred Subtract job)
    sharpen: bool = True            # sharpen the final half maps with the job's own mask and compute their local
                                    # resolution (as a Sharpen job with mask "refine"; no separate job needed)
    mtf: str = ""                   # ... detector MTF (RELION .star, "auto": found from the movies, "ideal") for the
                                    # sharpening; empty: none
    ewald: str = "off"              # Ewald sphere curvature correction, as Refine3D's (ewald.py): off, +1 / -1, both (the
                                    # last reconstruction flat / +1 / -1, the best in the focus mask kept), auto (the
                                    # sign a CtfRefine behind the particles measured)
    reference_class: int = 0        # the reference job has classes (3D classification, multi-class ab initio, ...): start
                                    # from this class's map (1-based); 0: the class most of the particles are in

    @classmethod
    def renamed(cls, values: dict) -> dict:
        from .jobs import nu_renamed
        return nu_renamed(values)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        params = cls.renamed(params) if from_version < 2 else dict(params)
        if from_version < 3:
            params.setdefault("min_step_deg", 0.3)
        if from_version < 4:
            params.setdefault("particle_weights", False)
        if from_version < 5 and params.get("particle_weights"):   # (only a job with weights on uses it)
            params.setdefault("particle_weights_from_a", 8.0)
        if from_version < 6:            # local_reg_noise had no effect (run_local_refine sets noise_region "sphere",
            params.pop("local_reg_noise", None)   # where fsc and solvent are the same): UNSUPPORTED now
        if from_version < 8:            # made with local_reg off by default, the power fixed (1 unless given)
            params.setdefault("local_reg", False)
            params.setdefault("local_reg_choose", "fixed")
            params.setdefault("local_reg_power", 1.0)
        return params


def local_reg_choice(s) -> str:
    """LocalRefine's local_reg_choose resolved: "heldout" or "fixed" ("auto": heldout while local_reg_power is -1, its
    default - a job that names a power, 0 and 1 included, keeps it)."""
    c = str(getattr(s, "local_reg_choose", "fixed"))
    if c == "auto":
        return "heldout" if float(getattr(s, "local_reg_power", -1.0)) < 0 else "fixed"
    return c


def power_of(s) -> float:
    """LocalRefine's local_reg power for the engine: the one given (0 and up, as Refine3D's), or 1 for -1 (the held-out
    choice's base candidate; with local_reg_choose fixed, the default exponent)."""
    p = float(getattr(s, "local_reg_power", -1.0))
    return p if p >= 0 else 1.0


def heldout_args(s, src, img):
    """refine_particles' local_reg_heldout for a LocalRefine (None: off): the free set by physical particle - every row
    of a particle (symmetry copies, also each copy loaded as an image of its own) free or not together."""
    if not s.local_reg or local_reg_choice(s) != "heldout":
        return None
    img = np.asarray(img, np.int64)
    parts = getattr(src, "parts", None)
    if parts is not None and "celUid" in parts:
        return dict(groups=parts["celUid"].to_numpy(np.int64)[img])
    return dict(groups=img)


_PRIOR_WORDS = {"prior_angle_deg": ("Rotation prior width", "°"), "prior_shift_a": ("Shift prior width", " Å")}


def expanded_priors_warning(params: dict) -> str | None:
    """The summary warning of a LocalRefine of symmetry-expanded copies whose prior widths local_refine_job set to
    EXPANDED_PRIORS (params expanded_priors: {setting: [default, used]}; only those still at the value it set - not
    after a change of settings), else None."""
    tightened = {k: v for k, v in (params.get("expanded_priors") or {}).items()
                 if isinstance(v, (list, tuple)) and len(v) == 2 and params.get(k) == v[1]}
    if not tightened:
        return None
    said = ", ".join(f"{_PRIOR_WORDS.get(k, (k, ''))[0]} {v[1]:g}{_PRIOR_WORDS.get(k, (k, ''))[1]} (default "
                     f"{v[0]:g}{_PRIOR_WORDS.get(k, (k, ''))[1]})" for k, v in tightened.items())
    return (f"Symmetry-expanded copies: the priors were tightened to {said}, since a subunit re-aligned on its own "
            f"signal drifts off the poses aligned on the whole particle")


def local_refine_job(project: Project, particles, poses, mask, reference, s: LocalRefineSettings,
                     label: str = "") -> Job:
    """particles: any particle job (a Subtract job's subtracted, re-centred ones; or the original particles);
    poses: the job whose poses start it (Refine3D, HeteroRefine, LocalRefine, or the Subtract job - required for
    expanded copies); mask: the focus mask (a MaskCreate job on the consensus map); reference: the job whose map starts
    it (default: the poses job's map)."""
    from .jobspec import refuse
    p, q = project.job(particles), project.job(poses)
    xp_ = [j for j in (p, q) if j.type == "SymExpand" or (j.type == "Subtract"
                                                           and int(project.summary_of(j).get("copies") or 1) > 1)]
    if not xp_:         # copies further down the route: a LocalRefine / Class3D / Select of SymExpand copies (or of
        from .jobs import selected_copies     # a Class3D's own sym_expand)
        xp_ = [j for j in (q, p) if j.type not in ("Refine3D", "Reconstruct", "InitialModel")
               and (project.ancestor(j, ("SymExpand",)) is not None or selected_copies(project, j) is not None)]
    if xp_ and str(s.sym or "C1").strip().upper() != "C1":
        raise ValueError(f"{xp_[0].name} holds symmetry-expanded copies: every copy is refined on its own, in C1 - set "
                         f"sym to C1 (a symmetry imposed on them would average the region with its copies about the "
                         f"box centre)")
    tightened = {}
    if xp_:                         # expanded copies: the priors' expanded-copy defaults where the settings kept the plain ones
        import dataclasses
        d_ = LocalRefineSettings()
        tightened = {k: [getattr(d_, k), v] for k, v in EXPANDED_PRIORS.items()
                     if getattr(s, k) == getattr(d_, k) and v != getattr(d_, k)}
        s = dataclasses.replace(s, **{k: v for k, (_, v) in tightened.items()})
    if s.subtract and q.status == "finished" and "half" in project.table(q, "particles").columns:
        sub_ = subtraction_map_job(project, reference if reference not in (None, "", 0) else q.id)   # (what the
        #                                         run subtracts: the whole particle's map behind the reference)
        t_ = project.table(q, "particles").read(["uid", "half"])
        why_ = split_refusal(project, sub_, t_["uid"], t_["half"])
        if why_:
            refuse(why_)
    from .jobinputs import need
    m = need(project, mask, ("mask",), who="LocalRefine")     # a MaskCreate job, or any job holding a mask
    parse_fulcrum(s.fulcrum)                                        # a form it understands
    from .viewlimit import check_settings
    check_settings(s)
    from .jobs import regulariser_refusal
    regulariser_refusal(s)
    if str(s.local_reg_choose) not in ("auto", "heldout", "fixed"):
        raise ValueError(f"local_reg_choose {s.local_reg_choose!r}: 'auto', 'heldout' or 'fixed'")
    if not (float(s.local_reg_power) >= 0 or float(s.local_reg_power) == -1):
        raise ValueError(f"local_reg_power {s.local_reg_power!r}: -1 (chosen by held-out particles) or an exponent >= 0")
    if str(s.mask).lower() not in ("static", "dynamic"):
        raise ValueError(f"mask {s.mask!r}: static or dynamic")
    from .masking import tighten_mode
    tighten_mode(getattr(s, "mask_tighten", "off"))
    from .jobs import INSERTION
    if str(getattr(s, "insertion", "best") or "best") not in INSERTION:
        raise ValueError(f"insertion must be one of {', '.join(INSERTION)}, not {s.insertion!r}")
    r = project.job(reference) if reference not in (None, "", 0) else q
    ins = [p, q, m] + ([r] if r.id not in (p.id, q.id, m.id) else [])
    # (expanded_priors: the defaults replaced, [default, used] per setting - run_local_refine's summary warning)
    return project.new_job("LocalRefine", dict(params_of(s), particles=p.id, poses=q.id, mask=m.id, reference=r.id,
                                               **({"expanded_priors": tightened} if tightened else {})),
                           [x for i, x in enumerate(ins) if x.id not in [y.id for y in ins[:i]]],
                           label or f"{s.sym}_mask{m.id:03d}_on{p.id:03d}")


def parse_fulcrum(spec) -> tuple:
    """The fulcrum setting -> ("mask",) | ("box",) | ("mask", job or .mrc) | ("point", (x, y, z), "A" or "px")."""
    import re
    s = str(spec if spec is not None else "mask").strip()
    low = s.lower()
    if low in ("", "mask", "mask centre", "mask center", "mask_centre", "mask_center", "auto"):
        return ("mask",)
    if low in ("box", "box centre", "box center", "box_centre", "box_center", "centre", "center"):
        return ("box",)
    if low.startswith("mask"):
        ref = s[4:].strip(" :=")
        return ("mask", int(ref) if ref.isdigit() else ref) if ref else ("mask",)
    unit = "px" if re.search(r"(px|pix|vox)\w*\s*$", low) else "A"
    vals = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?", low)
    if len(vals) != 3:
        raise ValueError(f"fulcrum {spec!r}: mask, box, mask NNN, or x, y, z (A from the map's corner; 'px' for voxels)")
    return ("point", tuple(float(v) for v in vals), unit)


def fulcrum_centre(project: Project, spec, mask_big: np.ndarray, apix: float, ref_n: int, ref_apix: float,
                   frame=False, like=None):
    """The fulcrum (x, y, z in A from the box centre voxel n//2) and a description. A point is given on the reference
    map's grid (ref_n voxels at ref_apix; voxel i at i x ref_apix from the corner, the box centre at ref_n // 2).
    frame: the frame the maps (and the focus mask) are in, a mask fulcrum moved into it as jobs.load_mask does (False:
    as stored). like: the map the grid follows (jobs.load_mask's)."""
    f = parse_fulcrum(spec)
    if f[0] == "box":
        return np.zeros(3), "box centre"
    if f[0] == "mask" and len(f) == 1:
        return mask_geometry(mask_big, apix)[0], "focus mask centre of mass"
    if f[0] == "mask":
        from .jobs import load_mask
        m = load_mask(project, f[1], mask_big.shape[0], apix, frame=frame, like=like)
        return mask_geometry(m, apix)[0], f"centre of mask {f[1]}"
    xyz = np.asarray(f[1], np.float64) * (ref_apix if f[2] == "px" else 1.0)
    return xyz - (ref_n // 2) * ref_apix, f"point ({', '.join(f'{v:g}' for v in f[1])}) {f[2]} from the corner"


def _reach(mask: np.ndarray, apix: float, c) -> float:
    """Farthest point of a mask (> 0.5) from c (x, y, z A from the box centre): how far a turn about c moves it."""
    n = mask.shape[0]
    z, y, x = np.nonzero(np.asarray(mask) > 0.5)
    if not len(z):
        return 0.0
    r = (np.arange(n) - n // 2) * apix
    return float(np.sqrt((r[x] - c[0]) ** 2 + (r[y] - c[1]) ** 2 + (r[z] - c[2]) ** 2).max())


def _sym_fixed(c, sym: str) -> np.ndarray:
    """The point nearest c that every operator of the point group keeps in place (the mean of its images)."""
    from .abinitio import symmetry_ops
    ops = symmetry_ops(sym).double().numpy()
    return (ops @ np.asarray(c, np.float64)).mean(0)


def _first_below(f: torch.Tensor, thr: float) -> int:
    below = torch.nonzero(f[1:] < thr)
    return int(below[0]) + 1 if len(below) else len(f) - 1


def _halves_frame(rj: Job, cls: int, n_big: int, apix: float, c_vox, b: int, start: bool = False):
    """A refinement's half maps resampled to apix in an n_big box, moved to the focus frame, cut to b^3 (or None).
    start: the halves a refinement starts from (jobs.start_half_files: a Reconstruct's regularised halves)."""
    from .jobs import half_map_files, map_to_box, refinement_halves, start_half_files
    if None in (start_half_files(rj, cls) if start else half_map_files(rj, cls)):
        return None
    h1, h2, ap = refinement_halves(rj, cls, start=start)
    return [_roll_crop(map_to_box(v, ap, n_big, apix), c_vox, b) for v in (h1, h2)]


def subtract_loaded(project: Project, clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, half,
                    rj: Job, cls: int, mask_ref, res_lo_a: float = 40.0, n_fit: int = 2000, log=print,
                    removed_ref=None) -> dict:
    """Signal subtraction on the loaded particles (LocalRefine subtract): from the spectrum of every particle idx at its
    pose (A, t: consensus frame, shifts A from the box centre), its half's map of refinement rj outside the focus mask
    (`_band_volumes`: solvent-masked, FSC-weighted, cut at the refinement's resolution), CTF-modulated, times a per-shell
    scale g(k) (least squares of the whole map's projections, all particles) and a per-particle scale a_i (shrunk to
    the median by its reliability) - Subtract's model, without re-centring or a new box. clf.data is changed in place
    (one image per row: not for symmetry-expanded rows). removed_ref: a mask whose map the images no longer hold (a
    Subtract with mask_marks remove made them): left out of what is subtracted. Returns statistics."""
    from .engine import TWO_PI, ctf_2d, freqs, has_bfactor
    if len(np.unique(np.asarray(idx))) != len(idx):
        raise ValueError("on-the-fly subtraction needs one image per row: for symmetry-expanded copies use a Subtract "
                         "job (sym_expand, or SymExpand poses)")
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    vols, used_res, _ = _band_volumes(project, rj, [cls], mask_ref, b, box_a / b, None, dev, log,
                                      removed_ref=removed_ref)
    res = used_res[cls]
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shell = torch.round(kr).long().clamp(max=b // 2)
    nsh = b // 2 + 1
    herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
    band = (kr >= box_a / res_lo_a) & (kr <= box_a / res)
    ph = TWO_PI / box_a
    half = np.asarray(half, np.int64)
    n = len(idx)
    bt = 256

    def models(rows):
        j = idx[rows]
        x = clf._fetch(j, dev, b)
        ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
        tt = t[rows].to(dev).float()
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        A_ = A[rows].to(dev).float()
        Mf = torch.empty((len(rows), b, b // 2 + 1), dtype=torch.complex64, device=dev)
        Mo = torch.empty_like(Mf)
        for h in (0, 1):
            sel = np.flatnonzero(half[rows] == h)
            if len(sel):
                si = torch.as_tensor(sel, device=dev)
                Mf[si] = vols[cls][h][0].project(A_[si])
                Mo[si] = vols[cls][h][1].project(A_[si])
        f = ctf * e
        return j, x, Mf * f, Mo * f

    def per_shell(v):
        return torch.zeros(nsh, device=dev, dtype=gpu.wide(dev)).index_add_(
            0, shell.reshape(-1), (v * herm).sum(0).reshape(-1).to(gpu.wide(dev)))

    sub = np.sort(np.random.default_rng(0).permutation(n)[:n_fit])
    batches = [sub[i:i + bt] for i in range(0, len(sub), bt)]
    num = den = 0
    for rows in batches:                                          # g(k): least squares over all particles (a = 1)
        _, x, Mf, _ = models(rows)
        num = num + per_shell((x.conj() * Mf).real)
        den = den + per_shell(Mf.abs() ** 2)
    k_lo, k_hi = int(math.ceil(box_a / res_lo_a)), min(nsh - 1, int(box_a / res))
    g = (num / den.clamp_min(1e-30)).float()
    gs = g.clone()
    for k in range(1, nsh - 1):                                   # 3-shell running mean
        gs[k] = g[max(0, k - 1):k + 2].mean()
    g = gs.clamp(min=0)
    g[:max(1, k_lo)] = g[max(1, k_lo)]
    g[0] = g[1]
    g[k_hi + 1:] = 0
    G = g[shell]
    rp = rc = 0
    for rows in batches:                                          # noise: residual power per shell
        _, x, Mf, _ = models(rows)
        rp = rp + per_shell((x - Mf * G).abs() ** 2)
        rc = rc + per_shell(torch.ones_like(x.real))
    sig2 = (rp / rc.clamp_min(1)).float().clamp_min(1e-30)
    w = (band / sig2[shell]) * herm
    a_s, v_s = [], []
    for rows in batches:                                          # per-particle scales: their spread and noise
        _, x, Mf, _ = models(rows)
        M_ = Mf * G
        d_ = ((M_.abs() ** 2) * w).sum((1, 2)).clamp_min(1e-30)
        a_s.append(((x.conj() * M_).real * w).sum((1, 2)) / d_)
        v_s.append(1.0 / d_)
    a_s, v_s = torch.cat(a_s), torch.cat(v_s)
    a_mean = float(a_s.median())
    tau2 = scale_spread(a_s, v_s)
    d = clf.data
    a_all = np.zeros(n, np.float32)
    sgn = -1.0 if clf.flip else 1.0
    for i in range(0, n, bt):
        rows = np.arange(i, min(n, i + bt))
        j, x, Mf, Mo = models(rows)
        Mf, Mo = Mf * G, Mo * G
        d_ = ((Mf.abs() ** 2) * w).sum((1, 2)).clamp_min(1e-30)
        a = ((x.conj() * Mf).real * w).sum((1, 2)) / d_
        a = (a_mean + tau2 / (tau2 + 1.0 / d_) * (a - a_mean)).clamp(min=0)
        a_all[rows] = a.cpu().numpy()
        delta = sgn * a[:, None, None] * Mo                       # _fetch's units; the store holds the raw spectra
        if getattr(clf, "_packed", None) is not None:          # packed store (store_bits): read, changed, stored
            clf._packed.add(j, -delta, dev)
            continue
        dj = j.to(d.device)
        if clf.half:
            cur = torch.view_as_complex(d[dj].to(dev).float().contiguous()) - delta * clf.store_scale
            d[dj] = torch.view_as_real(cur).half().to(d.device)
        else:
            d[dj] = (d[dj].to(dev) - delta).to(d.device)
    if getattr(clf, "_packed", None) is not None:              # (once after the loop: a late disk write error raised)
        clf._packed.sync()
    # g in the particle box's units: a projection's amplitude grows with the box it is made at (_BandVolume) while the
    # loaded spectra do not (norm="forward" crops), so g fitted on a working box b holds a factor B / b - the same
    # subtraction, reported comparably whatever working box the job used
    unit = b / float(getattr(clf, "B_full", b) or b)
    k_mid = (k_lo + k_hi) // 2
    out = dict(map=rj.name, cls=int(cls), map_res_a=round(res, 2), scale_median=round(float(np.median(a_all)), 4),
               **({"removed_mask": removed_ref} if removed_ref not in (None, "", 0) else {}),
               scale_spread_sd=round(math.sqrt(tau2), 4),
               shell_scale=[round(float(g[k]) * unit, 4) for k in (k_lo, k_mid, k_hi)],
               shell_scale_a=[round(box_a / max(k, 1), 2) for k in (k_lo, k_mid, k_hi)])
    log(f"[local] subtracted the map of {rj.name} outside the focus mask from {n:,} particles in memory (at "
        f"{res:.2f} A; per-shell scale {out['shell_scale'][0]} / {out['shell_scale'][1]} / {out['shell_scale'][2]} "
        f"at {' / '.join(f'{x:g}' for x in out['shell_scale_a'])} A, per-particle scale median {out['scale_median']}, "
        f"spread {out['scale_spread_sd']})")
    return out


def _anchor_columns(A: torch.Tensor, t: torch.Tensor) -> dict:
    """The chain's origin as particle-table columns (anchor_rot / _tilt / _psi, anchor_shift_x_a / _y_a: the shift
    columns' convention), read back by a LocalRefine started from these poses (prior_centre "origin")."""
    from . import abinitio as ab
    r, tl, p = ab.matrix_to_euler(A.cpu())
    f32 = lambda x: np.asarray(x, np.float32)           # noqa: E731
    return dict(anchor_rot=f32(r), anchor_tilt=f32(tl), anchor_psi=f32(p), anchor_shift_x_a=f32(t[:, 0].cpu()),
                anchor_shift_y_a=f32(t[:, 1].cpu()))


def region_height(A, c_mask, frame: dict | None = None, sign: int = 1, turn=None):
    """LocalRefine height_defocus: (each row's defocus change sign x (A c)_z, c) with c the focus mask's centre from
    the PARTICLE's centre (x, y, z A): the mask's centre in its maps' box plus that box's own centre in the consensus
    frame (frames.centre; a reference in a re-centred region's frame holds the region at its box centre, while the
    images of the re-centring Subtract keep the whole particle's defocus - the mask centre alone left out the region's
    own height). As SubParticles' height (A S v)_z, v from the particle's centre.
    turn: the rotation R by which the reference's refinement turned its map and poses into a symmetry frame (poses
    A R, summary symmetry_frame.rotation). The frame's centre is recorded in the axes before that turn: in the map's
    it is R^T c, so (A R)(R^T c) is the height the unturned pose gives."""
    from .frames import centre
    cf = centre(frame)
    if turn is not None:
        cf = np.asarray(turn, np.float64).T @ cf
    c = np.asarray(c_mask, np.float64) + cf
    dz = (1 if int(sign) >= 0 else -1) * (torch.as_tensor(A).double() @ torch.as_tensor(c))[:, 2]
    return dz, c


@logged
@maputil.shared_band_job
def run_local_refine(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .engine import release_cache
    from .jobs import (_posed_particles, session_3d, _write_results, half_maps_start,
                       iteration_columns, load_mask, map_job, map_to_box, refinement_report)
    from .jobs_refine3d import class_like
    from . import refinecore as rc
    rc.run_shared_reset()           # (summary ref_shared: this job's references only)
    job = project.job(job)
    s = settings_of(job, LocalRefineSettings)
    pj, qj, mj = (project.job(job.params[k]) for k in ("particles", "poses", "mask"))
    rj = map_job(project, job.params.get("reference") or qj)
    t_wall = time.perf_counter()
    for d_ in range(gpu.count() if gpu.initialized() else 0):   # (a fresh process: from 0)
        gpu.reset_peak_memory_stats(gpu.device(d_))
    # symmetry-expanded poses (a SymExpand job): one row per copy, the image of each row loaded once (img)
    from .refinecore import load
    L = load(project, job, s, pj, qj, expand=True, log=log,          # the common loading stage (refinecore.py)
             own_images=bool(s.height_defocus))
    src, poses, t_start, half, n_dup, dist, img = L.src, L.poses, L.t_start, L.half, L.n_dup, L.dist, L.img
    vh, max_res, ses, clf, info = L.history, L.max_res_a, L.ses, L.clf, L.info
    clf.align_window = False    # no box-edge window in alignment even in a box under engine.WINDOW_MIN_BOX x the
    # particle (Refine3D keeps it): the region sits off the box centre and its CTF-delocalised high-resolution signal
    # reaches the box edge. HCN1 cytoplasmic region (C4, 39k, 333 A box, 5U6O 4.5-3.6 A): Standard 0.386 with the
    # window vs 0.413 without, High resolution 0.465 vs 0.477 (the window only while aligning coarser than 8 A: 0.413);
    # CB1 and the beta-gal half alike either way. HCN1 Refine3D with the window 0.525, without 0.524
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    apix = box_a / b
    n = len(img)
    from . import refinecore as rc
    R0 = rc.reference(project, rj, s, poses, n, log=log, poses_job=qj)      # (the common start stage: refinecore)
    ref_cls, ref, ref_apix = R0.cls, R0.map, R0.apix
    n_big = max(b, fov_box(ref.shape[0], ref_apix, apix))
    vol_big = map_to_box(ref, ref_apix, n_big, apix)
    from .frames import frame_of
    # (placed against the reference's map: a MaskCreate mask keeps its map's origin, so one made on an imported crop
    # goes to the crop's place in a full reference that carries an origin too - jobs.mask_shift own)
    like_r = class_like(rj, ref_cls)             # (the class map the start came from)
    mask_big = torch.as_tensor(load_mask(project, mj.id, n_big, apix, frame=frame_of(project, rj), like=like_r))
    c_mask, radius_m = mask_geometry(mask_big.numpy(), apix)
    warnings = []
    height_rec = None
    # the fulcrum: the rotation centre of the region, the origin of the focus frame
    c_f, f_desc = fulcrum_centre(project, s.fulcrum, mask_big.numpy(), apix, ref.shape[0], ref_apix,
                                 frame=frame_of(project, rj), like=like_r)
    if s.sym.upper() != "C1":
        c_s = _sym_fixed(c_f, s.sym)
        if np.linalg.norm(c_s - c_f) > 0.5 * apix:
            warnings.append(f"the fulcrum ({f_desc}) is off the {s.sym} symmetry axes: moved onto them by "
                            f"{np.linalg.norm(c_s - c_f):.1f} A (the symmetry is about the box centre)")
            log(f"[local] warning: {warnings[-1]}")
            c_f, f_desc = c_s, f_desc + f", on the {s.sym} axes"
    c_vox = tuple(int(round(x)) for x in (c_f[2] / apix, c_f[1] / apix, c_f[0] / apix))     # z, y, x voxels
    c_xyz = torch.tensor([c_vox[2], c_vox[1], c_vox[0]], dtype=torch.float32) * apix         # A, on the voxel grid
    radius = max(_reach(mask_big.numpy(), apix, c_xyz.numpy()), 2 * apix)     # how far a turn about it moves the region
    fmask = _roll_crop(mask_big, c_vox, b)
    lost = _outside_focus_box(mask_big, c_vox, b)
    if lost > 0.01:
        warnings.append(f"{lost * 100:.1f}% of the focus mask lies outside the {b} px box around the fulcrum")
    init = _roll_crop(vol_big, c_vox, b) * fmask
    res0 = rc.start_res(s, R0)
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float()
    # the chain's origin: the poses its first LocalRefine started from (anchor_* columns), else this job's input
    if "anchor_rot" in poses:
        A_anc = ab.euler_to_matrix(torch.as_tensor(poses["anchor_rot"]), torch.as_tensor(poses["anchor_tilt"]),
                                   torch.as_tensor(poses["anchor_psi"])).float()
        t_anc = (torch.as_tensor(t_start).float() + torch.as_tensor(np.stack(
            [np.asarray(poses["anchor_shift_x_a"]) - np.asarray(poses["shift_x_a"]),
             np.asarray(poses["anchor_shift_y_a"]) - np.asarray(poses["shift_y_a"])], 1)).float())
    else:
        A_anc, t_anc = A.clone(), torch.as_tensor(t_start).float().clone()
    idx = torch.as_tensor(img)
    half_in = half
    if half is None:                    # (refine_particles' own split, made here for the subtraction too)
        half = (torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2).numpy()
    sub_info = None
    images_job = pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)
    do_sub = bool(s.subtract)
    removed = None              # a part a Subtract removed from these images (mask_marks remove): not subtracted again
    if images_job is not None and images_job.type == "Subtract" and not reverted(images_job) \
            and images_job.params.get("mask_marks") == "remove" and images_job.params.get("subtract", True):
        removed = images_job.params.get("mask")
    if do_sub and images_job is not None and ((images_job.type == "Subtract" and not reverted(images_job)
                                               and removed is None) or (
            images_job.type == "SubParticles" and images_job.params.get("subtract", True))):
        do_sub = False
        log(f"[local] the particles are {images_job.name}'s subtracted images: no subtraction here")
    if do_sub and (len(np.unique(img)) != len(img) or getattr(L, "own_copies", False)):
        do_sub = False
        warnings.append("symmetry-expanded rows share an image: not subtracted (a Subtract job subtracts per copy)")
        log(f"[local] warning: {warnings[-1]}")
    if do_sub:          # the rest of the particle subtracted: consensus frame, before the move to the fulcrum
        # (from the whole particle's map: a LocalRefine's maps hold its region only - started from one, the rest of the
        # particle was subtracted as nothing, and every chained round lost; beta-gal subunit, 3.5 - 2.8 A map-model
        # 0.271, 0.245, 0.225, 0.202)
        from .jobs import whole_map_job
        sub_rj = subtraction_map_job(project, rj.id)
        sub_cls = ref_cls if sub_rj.id == rj.id else 0      # (the class a LocalRefine started from does not carry over)
        if sub_rj.id != rj.id:
            log(f"[local] the rest of the particle subtracted with {sub_rj.name}'s half maps (those of the whole "
                f"particle behind {rj.name})")
        # at the chain's origin poses (the whole particle's map was made at those, not at a region's refined ones)
        why_ = split_refusal(project, sub_rj, src.parts["celUid"].to_numpy(np.int64)[np.asarray(img)], half)
        if why_:
            raise ValueError(why_)
        sub_info = subtract_loaded(project, clf, idx, A_anc, t_anc, half, sub_rj, sub_cls, mj.id, log=log,
                                   removed_ref=removed)
        if removed is not None:
            log(f"[local] {images_job.name} removed the map inside {project.job(removed).name} already: the rest "
                f"outside the focus mask is subtracted without it")
    # the region's depth: after the subtraction, which models the rest of the particle at the particle's own defocus
    if s.height_defocus:                            # the region's own depth (SubParticles' height_defocus)
        A_h = ab.euler_to_matrix(torch.as_tensor(np.asarray(poses["rot"], np.float64)),
                                 torch.as_tensor(np.asarray(poses["tilt"], np.float64)),
                                 torch.as_tensor(np.asarray(poses["psi"], np.float64))).double()
        fr_h = frame_of(project, rj)
        dz, c_h = region_height(A_h, c_mask, fr_h, s.height_sign, _frame_turn(project, rj) if fr_h else None)
        ii = torch.as_tensor(np.asarray(img, np.int64))
        if len(torch.unique(ii)) < len(ii):
            raise RuntimeError("height_defocus: rows share images")       # (load gave each row its own)
        clf.ctf_p[ii, 0] += dz.float()
        clf.ctf_p[ii, 1] += dz.float()
        height_rec = dict(centre_a=[round(float(x), 1) for x in c_h], median_abs_a=round(float(dz.abs().median()), 1),
                          max_abs_a=round(float(dz.abs().max()), 1))
        log(f"[local] defocus of every row moved by the region's height along the beam (centre "
            f"{np.linalg.norm(c_h):.0f} A from the particle's centre): median |dz| {height_rec['median_abs_a']} A, "
            f"largest {height_rec['max_abs_a']} A")
    # the focus frame: the fulcrum is the origin; its projection is at t + (A c)_xy in each image
    t = torch.as_tensor(t_start).float() + (A @ c_xyz)[:, :2]
    log(f"[local] {n:,} particles{f' ({clf.N:,} images)' if n > clf.N else ''} of {pj.name}, poses of {qj.name}, map "
        f"of {rj.name}; focus mask {mj.name}: centre ({c_mask[0]:.1f}, {c_mask[1]:.1f}, {c_mask[2]:.1f}) A, radius "
        f"{radius_m:.0f} A; fulcrum: {f_desc}, ({c_xyz[0]:.1f}, {c_xyz[1]:.1f}, {c_xyz[2]:.1f}) A from the box centre, "
        f"the region within {radius:.0f} A of it; box {b} at {apix:.3f} A; limits {s.max_angle_deg:g} deg / "
        f"{s.max_shift_a:g} A{' (re-centred every iteration)' if s.recentre_angles or s.recentre_shifts else ''}; "
        f"fulcrum {float(t.norm(dim=1).median()):.1f} A from the image centre (median)")
    ho_args = heldout_args(s, src, img)
    if ho_args is None:
        init, _, sc = rc.scale_start(clf, idx, A, t, init, b, res0, "the masked reference at their poses", log, warnings)
    else:       # (held-out power choice: each half's start is scaled to its own kept particles in refine_particles)
        sc = 1.0
    init = init.to(dev)
    start = "one map"
    if half_maps_start(project, rj, qj, half_in, ref_cls, load=False, resplit=L.resplit) is not None and getattr(ab, "HALF_STARTS", False):
        # gold standard from the first iteration: each half set aligned against its own half map of the consensus
        hh = _halves_frame(rj, ref_cls, n_big, apix, c_vox, b, start=True)
        if hh is not None:
            # each half map scaled to its own half set's particles (the merged map's scale sc came from both half sets')
            hm_ = [h * fmask for h in hh]
            scs_ = ([1.0, 1.0] if ho_args is not None else
                    rc.half_scales(clf, idx, A, t, hm_, half, b, res0, "the masked half map at their poses", log,
                                   warnings, tag="local"))
            init, start = tuple((h * s_).to(dev) for h, s_ in zip(hm_, scs_)), rc.half_start(rj, ref_cls, res0, log,
                                                                                            "local")
    band = rc.set_shared_band(rc.job_band(start, res0, box_a, b, *((project.summary_of(rj.id), rj.name)
                                                                  if start == "half maps" else ())), box_a)
    # first step: a turn that moves the region's edge by a quarter of the starting resolution (shift steps follow the
    # angular step: one step moves the edge by one shift step)
    step0 = s.step_deg or min(max(0.5, math.degrees(res0 / (4 * radius))), s.max_angle_deg / 4)
    prior = None
    if s.prior:
        prior = dict(sigma_deg=s.prior_angle_deg or s.max_angle_deg / 3, sigma_a=s.prior_shift_a or s.max_shift_a / 3,
                     recentre_rot=s.recentre_angles, recentre_shift=s.recentre_shifts)
        origin = str(s.prior_centre).lower() == "origin" and "anchor_rot" in poses
        if origin:                                      # (in the focus frame, as the start poses t)
            prior.update(centre_A=A_anc, centre_t=t_anc + (A_anc @ c_xyz)[:, :2])
        log(f"[local] Gaussian priors: rotation sd {prior['sigma_deg']:.1f} deg, shift sd {prior['sigma_a']:.1f} A, "
            f"about the {'current' if s.recentre_angles else 'origin of the chain' if origin else 'input'} "
            f"orientation and the {'current' if s.recentre_shifts else 'origin of the chain' if origin else 'input'} "
            f"shift")
    elif s.recentre_angles or s.recentre_shifts:        # limits re-centred, no priors
        prior = dict(sigma_deg=0, sigma_a=0, recentre_rot=s.recentre_angles, recentre_shift=s.recentre_shifts)
    dynamic = str(s.mask).lower() == "dynamic"
    t0 = time.perf_counter()
    A_start, t_in = A.clone(), t.clone()
    from . import ewald as ew
    e_mode, e_sign = ew.resolve(project, s.ewald, [pj, qj], log=log)
    # the core settings' engine arguments (refinecore.engine_args), then LocalRefine's own: the focus mask, the limits
    # and priors about the fulcrum, the noise region of the local regularisation
    core_args = engine_args(s, src=src, img=img, log=log)
    ref_prior = core_args.get("ref_prior")    # the region's references: the focus (or dynamic) mask is the envelope
    from .refdenmod import old_job_note
    rdm_note = old_job_note(job) if ref_prior is not None else None
    if rdm_note:
        log(f"[local] {rdm_note}")
    core_args["local_reg_opts"] = dict(core_args.get("local_reg_opts") or {}, noise_region="sphere",
                                       power=power_of(s))
    maps, A, t, z, fscs, res, vols = ab.refine_particles(
        clf, idx, A, t, [init], **core_args, res_start=res0, step_start=step0, box=b,
        half=torch.as_tensor(half), solvent_mask="auto" if dynamic else fmask.to(dev),
        solvent_within=fmask.to(dev) if dynamic else None,
        ref_level_window=fmask.to(dev) if ref_prior is not None else None,   # (ref_denmod's noise level in the focus)
        max_angle=s.max_angle_deg, max_shift=s.max_shift_a, shift_per_deg=radius * math.pi / 180,
        prior=prior, ewald="both" if e_mode == "both" else e_sign,
        local_reg_heldout=ho_args, log=log)
    warnings += list(getattr(ab.refine_particles, "last_start_warnings", None) or [])
    eo = rc.engine_out()        # (the common results stage: refinecore.engine_out / pose_columns / close_summary)
    sl_info = eo.search_limits                          # the views searched, the poses the limit moved (None: off)
    if eo.start_A is not None:                          # angle change and the cone measured from the moved-in start
        A_start = eo.start_A.to(A_start.dtype)
    seconds = time.perf_counter() - t0
    h1, h2 = vols[0][0].real(), vols[0][1].real()
    fm = fmask.to(dev)
    dmask = ab.refine_particles.last_mask if dynamic else None
    fsc_unm = ab.fsc(vols[0][0], vols[0][1])
    # the consensus half maps in the same frame, box and mask: the region's resolution before. Both FSCs are corrected
    # from one shell, where the first of the two masked FSCs drops below 0.95: the unmasked FSC (RELION's choice of
    # shell) of the consensus is that of the whole particle, sharp where the region is not, and left the mask's own
    # correlation in the region uncorrected (synthetic test: a blurred domain read 6.7 A instead of ~8 A). Not 0.8: the
    # focus mask spreads the intact shells' correlation into the first randomised ones, the corrected FSC dips there for
    # ~3 shells, and from FSC 0.8 that dip crossed 0.143 (INX-6 lower domain: 5.94 A from shell 49, 3.53 A from 44; its
    # consensus 4.42 A from its own 0.8 shell 66, 3.67 from 56)
    cons = _halves_frame(rj, ref_cls, n_big, apix, c_vox, b)
    pairs = [(h1, h2)] + ([(cons[0].to(dev), cons[1].to(dev))] if cons is not None else [])
    k_r = min(_first_below(ab.fsc_maps(x * fm, y * fm), 0.95) for x, y in pairs)
    # shells past a half map's content get no FSC: the masked FSC there is the mask's leakage only (as Sharpen and
    # fscset, which end every curve there too). refine_particles' last reconstruction reaches b / 2 - 1, so this only
    # cuts the consensus halves of an older refinement (theirs stopped at 1.3 x its resolution)
    from .sharpen import halves_content_end
    kk = kgrid3(b, dev)

    def masked_fsc(x, y, **kw):
        f = ab.corrected_masked_fsc(x, y, fm, k_r=k_r, **kw)
        k_end = halves_content_end(x, y, kk)
        f[k_end + 1:] = float("nan")
        return f, ab.resolution_from_fsc(f[:k_end + 1], box_a)
    fsc_loc, res_loc = masked_fsc(h1, h2)
    fsc_cons, res_cons = None, float("nan")
    cons_dip = None
    if cons is not None:
        fsc_cons, res_cons = masked_fsc(*pairs[1], shared_k=0)     # (the consensus job's halves: not this job's band)
        from .maputil import dip_entry, dip_note        # the comparison curve's own bridge decision, said as such
        cons_dip = dip_entry(ab.fsc_info_of(fsc_cons), box_a,
                             ab.resolution_from_fsc(ab.fsc_maps(*pairs[1]), box_a))
        if cons_dip:
            warnings.append(dip_note(cons_dip, label="the consensus curve in the focus mask"))
        # a mask whose edge cuts through the consensus density (the region of a larger particle) correlates the
        # consensus halves past their resolution, which phase randomisation does not remove (our D2 set, half of the
        # D2 particle, 5 A edge: corrected FSC back to 0.78 at 2.7 A); subtracted particles have no density there
        fc = fsc_cons.nan_to_num(0).cpu().numpy()
        k0 = int(np.argmax(fc < 0.143)) if (fc < 0.143).any() else len(fc)
        if k0 < len(fc) and fc[k0:].max() > 0.3:
            warnings.append(f"the consensus FSC in the focus mask rises again to {fc[k0:].max():.2f} at "
                            f"{box_a / (k0 + int(np.argmax(fc[k0:]))):.1f} A: the mask's edge cuts through density "
                            f"(a softer edge, or a mask that follows the density, gives a cleaner comparison)")
    del pairs
    # maps back in the consensus frame and box (FSC weights to the iterations' band, as refine_particles' own map: the
    # half maps go on to one Fourier pixel below Nyquist, noise past it)
    fw = torch.sqrt((2 * fsc_loc / (1 + fsc_loc)).clamp(0, 1).nan_to_num(0))
    fw[int(getattr(ab.refine_particles, "last_kband", [b])[0]) + 1:] = 0
    avg = ab.Volume(b, dev, pad=vols[0][0].pad, ft=0.5 * (vols[0][0].ft + vols[0][1].ft), pre=vols[0][0].pre,
                    grid_correct=vols[0][0].grid_correct)
    vols = None                         # (the half Volumes: not read again, freed before the report and the sharpening)
    avg.filter_shells(fw)
    nomask = avg.real()
    del avg
    back = lambda v: _uncrop_roll(v.float().cpu(), c_vox, n_big)
    for name, v in (("map.mrc", nomask * fm), ("map_nomask.mrc", nomask), ("half1_unfil.mrc", h1),
                    ("half2_unfil.mrc", h2)):
        ab._save_mrc(job.out(name), back(v), apix)
    ab._save_mrc(job.out("mask.mrc"), mask_big, apix)
    if dmask is not None:
        ab._save_mrc(job.out("mask_dynamic.mrc"), back(torch.as_tensor(dmask)), apix)
    # poses in the consensus frame, relative to the particles' box centres (they overlay the input map); the fulcrum's
    # projected position in each image too (fulcrum_x_a / _y_a: the shifts about the fulcrum)
    A_c = A.cpu()
    t_out = t.cpu() - (A_c @ c_xyz)[:, :2]
    fit, used, half_used = eo.score, eo.used, eo.half
    _write_results(project, job, src, img, rc.pose_columns(
        job, s, A_c, t_out, eo, poses, src, box_a,
        fulcrum_x_a=t[:, 0].cpu().numpy().astype(np.float32), fulcrum_y_a=t[:, 1].cpu().numpy().astype(np.float32),
        **_anchor_columns(A_anc, t_anc)))            # (t_anc: as t_out, about these particles' box centres)
    from . import diagnostics as dg
    moved = dg.orientation_change(A_start, A_c, "C1")
    dshift = (t.cpu() - t_in).norm(dim=1).numpy()
    tag = f"{job.name} · {n:,} particles · focus {mj.name} · {s.sym}"
    report = refinement_report(job, tag, s.sym, box_a, apix, A_start, A_c, t.cpu(), fit, used,
                               ab.refine_particles.last_history,
                               fsc=dict(corrected=fsc_loc, unmasked=fsc_unm),
                               resolution_a=res_loc, maps=[(nomask * fm).cpu().numpy()], masks=[fmask.numpy()],
                               nomask=[nomask],         # (map_nomask.mrc is in the consensus box: this one's crop)
                               halves=[(h1, h2)], corrected=fsc_loc, device=dev, log=log,   # FSC set + 3DFSC
                               limit_tilt=sl_info)
    report["envelope_a"] = ab.mask_diameter(clf)    # the map sphere, distinct from the focus mask used for the FSC
    from .plots3d import fsc_figure
    curves = [("local refinement, focus mask", fsc_loc.cpu().numpy())]
    if fsc_cons is not None:
        curves.append(("consensus, focus mask", fsc_cons.cpu().numpy()))
    fsc_figure(job.out("focus_fsc.png"), curves, box_a, apix, tag, heading="Focused region: corrected masked FSC")
    from .jobs import ewald_summary
    e_summ = ewald_summary(job, e_mode, e_sign, s.ewald, clf.optics.wavelength, clf.p.diameter_a, box_a, apix, tag,
                           res_loc, report)
    from .jobs import search_limits_warnings
    warnings += search_limits_warnings(sl_info, hint=False) + report.pop("warnings", [])
    # the mean corrected FSC from 1.5 x the consensus region's resolution to it: one number for small differences
    band_mean = None
    if fsc_cons is not None and res_cons == res_cons:
        k_a, k_b = int(math.ceil(box_a / (1.5 * res_cons))), int(box_a / res_cons)
        band_mean = dict(band_a=[round(1.5 * res_cons, 2), round(res_cons, 2)],
                         local=round(float(fsc_loc[k_a:k_b + 1].nan_to_num(0).mean()), 4),
                         consensus=round(float(fsc_cons[k_a:k_b + 1].nan_to_num(0).mean()), 4))
    gpu_peak = max([gpu.max_memory_allocated(gpu.device(d_)) for d_ in range(gpu.count())] + [0])
    summ = dict(rc.base_summary(s, eo, n, clf.N, n_dup, dist), resolution_a=round(res_loc, 2),
                resolution_solvent_mask_a=round(res_loc, 2),
                resolution_unmasked_a=round(ab.resolution_from_fsc(fsc_unm, box_a), 2),
                consensus_region_resolution_a=round(res_cons, 2) if res_cons == res_cons else None,
                **({"consensus_region_fsc_dip": cons_dip} if cons_dip else {}),
                focus_fsc_band_mean=band_mean,
                consensus=rj.name, mask_centre_a=[round(float(x), 1) for x in c_mask], region_radius_a=round(radius_m, 1),
                fulcrum=f_desc, fulcrum_a=[round(float(x), 2) for x in c_xyz],
                fulcrum_from_corner_a=[round(float(x) + (ref.shape[0] // 2) * ref_apix, 2) for x in c_xyz],
                region_reach_a=round(radius, 1),
                prior=None if not s.prior else dict(rotation_sd_deg=round(prior["sigma_deg"], 2),
                                                    shift_sd_a=round(prior["sigma_a"], 2)),
                recentred=dict(angles=bool(s.recentre_angles), shifts=bool(s.recentre_shifts)),
                mask_mode="dynamic" if dynamic else "static", local_reg=bool(s.local_reg), subtracted=sub_info,
                **({"local_reg_heldout": ab.refine_particles.last_heldout}
                   if getattr(ab.refine_particles, "last_heldout", None) else {}),
                **({"ref_denmod": ref_prior.history} if ref_prior is not None else {}),
                **({"ref_denmod_note": rdm_note} if ref_prior is not None and rdm_note else {}),
                **({"retired_note": retired_note(job)} if retired_note(job) else {}),
                **({"search_limits": dict(sl_info)} if sl_info else {}),
                apix=round(apix, 4), box=n_big, local_box=b, fsc_box_a=round(box_a, 3), res_start_a=round(res0, 1),
                start=start,
                angle_change_deg_median=round(float(np.median(moved)), 2),
                angle_change_deg_p90=round(float(np.percentile(moved, 90)), 2),
                shift_change_a_median=round(float(np.median(dshift)), 2),
                at_angle_limit=round(float((moved > 0.9 * s.max_angle_deg).mean()), 4),
                at_shift_limit=round(float((dshift > 0.9 * s.max_shift_a).mean()), 4),
                seconds=round(seconds, 1), wall_seconds=round(time.perf_counter() - t_wall, 1),
                gpu_peak_gb=round(gpu_peak / 1e9, 2),
                host_peak_rss_gb=_peak_rss_gb(),
                **report, warnings=warnings, height_defocus=height_rec,
                fsc_solvent=[None if x != x else round(float(x), 4) for x in fsc_loc.cpu()],
                fsc_consensus_region=None if fsc_cons is None else [None if x != x else round(float(x), 4)
                                                                    for x in fsc_cons.cpu()],
                map=project.rel(job.find("map.mrc")), **e_summ)
    rs_ = rc.ref_shared_summary(box_a)
    if rs_:
        summ["ref_shared"] = rs_
    if band:
        summ[rc.BAND_KEY] = band
    rc.start_band_note(summ, res_loc, band, what="The region", log=log)
    from .jobs import _sharpen_job_maps
    rc.close_summary(summ, eo, apix)
    # (the files are in the consensus box: the band in its shells)
    maputil.shared_band_set(n_big * apix, band["limit_a"] if band else None)
    sharp = _sharpen_job_maps(project, job, s, log=log)               # with the focus mask
    if sharp:
        summ["sharpened"] = sharp
    from . import validation as vl
    from .jobs import regularised_halves
    own_ = start == "half maps"
    from .frames import stamp
    fr_ = frame_of(project, rj)          # (its maps are written back in the frame of the consensus refinement's maps)
    if fr_:
        summ["frame"] = fr_
        stamp(job, fr_)
    from .jobs_class2d import note_blanked
    note_blanked(clf, summ)                         # images the loader set to zero, a working box the GPU lowered
    xw_ = expanded_priors_warning(job.params)
    if xw_:
        summ["warnings"] = list(summ.get("warnings") or []) + [xw_]
    rc.reduced_box_summary(summ, rc.reduced_box_note(clf))
    vl.attach(project, job, summ, log=log, resolution_a=res_loc, box_a=box_a, qj=qj, pj=pj, src=src, img=img,
              half=half_used, history=vh,
              start=vl.start_info(project, rj, src, kind=("own_half_maps" + (
                  "_nu" if regularised_halves(rj, ref_cls) else "")) if own_ else ""),
              **rc.half_start_record(start, res0, box_a, b))
    project.set_status(job, "finished", summ)
    log(f"[local] {job.name}: focused region {res_loc:.2f} A (consensus in the same mask {res_cons:.2f} A), orientation "
        f"change median {summ['angle_change_deg_median']} deg, shift {summ['shift_change_a_median']} A, {seconds:.0f} s")
    ses.clf = None
    release_cache()
    return summ
