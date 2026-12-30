# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Real-space refinement of an atomic model on the GPU, and the RefineModel job ("Refine model in map").

    refine_model(model, map, apix, resolution, ...) -> {"model": refined Model, "summary": ..., "history": [...]}

Target: geometry (restraints.py: the library's bonds, true angles, torsions, chiral centres, planes, links; Top8000 Ramachandran
surface and rotamer mixture, nonbonded contacts with riding hydrogens, C-beta, tethered waters and ions) + w x the map
at the atoms (occupancy and Z weighted, the map z-scored at the atoms: Afonine et al. 2018's atom-centred target), L-BFGS with
a contact skin checked once per round of REFRESH iterations, on a blur cascade (2r, 1.4r, r). Whole-model weight trials select map fit
subject to geometry limits; the longer run is validated again and can fall back to a feasible checkpoint.
Backbone angles and bonds follow each residue's phi / psi (CDL, restraints.cdl_update); the last level's map is blurred
less (FINAL_BLUR). Side chains: shortlisted library proposals are relaxed and ranked with the same energy as the
incumbent; a move also needs density support. Peptides next to non-favoured residues are tried turned (peptide_flips).
ADP: one B per residue (log-B smoothing over covalent links, bounded by B_MAX) and a penalised deviation of each atom's log B
from its residue's (adp_atom; the job's default 30, refine_model's 0), by correlation with the differentiable model
map. No hydrogens are written: they ride, for the energy and the clash count only.

Measured against Phenix (real_space_refine) on a random EMDB / PDB draw: docs/model-refine-benchmark.md (the earlier
comparison with phenix.real_space_refine 1.21.2, superseded: docs/model-refine-vs-phenix.md).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged
from .restraints import contact_pairs, cross3, dot3, norm3, plane_normals, take  # noqa: F401  (contact_pairs moved to restraints; modelmorph imports it here)
from . import pathmap

REFRESH = 25                        # L-BFGS iterations between neighbour-list updates
B_MIN, B_MAX = 5.0, 300.0           # refine_model's default bound; RefineModel jobs (settings version 4) pass b_max 999,
                                    # the PDB column's limit (the prototype's unbounded B reached 1502 and overflowed it):
                                    # TRPV1 (3J5P, 3.3 A) CC_mask 0.760 at 300, 0.803 at 999 (Phenix 0.789), the other
                                    # tuning cases unchanged. B_NEAR: the summary counts residues above it x b_max
B_NEAR = 0.9
Z = {"C": 6, "N": 7, "O": 8, "S": 16, "SE": 34, "P": 15, "H": 1, "F": 9, "CL": 17, "MG": 12, "ZN": 30, "CA": 20, "NA": 11,
     "K": 19, "FE": 26, "MN": 25, "CU": 29, "BR": 35, "I": 53, "NI": 28, "CO": 27, "CD": 48, "HG": 80}
# term weights of the geometry energy; tuned only on the tuning set in scripts/modelrefine_vs_phenix.py
WEIGHTS = dict(bond=1.0, angle=1.0, torsion=1.0, chiral=1.0, plane=1.0, nonbonded=1.0, rama=4.0, rotamer=1.0, cbeta=1.0, tether=1.0,
               rotamer_grid=0.0)
NB_SIGMA, NB_MARGIN = 0.05, 0.15     # contact term ((r0 - margin - d)+ / sigma)^2
NB_MARGIN_H = None                   # the margin of pairs with a riding H (None: NB_MARGIN)
NB_ACTIVE_CPU = True                 # Energy._nonbonded: on the CPU only the touching pairs carry a gradient (same energy)
CONTACT_UPDATE_CPU = True            # Energy.ensure_contacts: on the CPU the moved atoms' pairs only, when at most
CONTACT_UPDATE_MAX = 0.1             # this share of the atoms moved past half the skin (else the whole list again);
CONTACT_UPDATE_EARLY = 0.6           # the update takes every atom past this share of half the skin (a 46k-atom live run
                                     # moved ~100 atoms past it at 2 of 3 evaluations: drift, swinging methyl H)
# Held-out (9 EMDB / PDB pairs 2.4 - 4.3 A not in the tuning set, deposited / 1.0 A perturbed starts; scratch bench):
# NB_MARGIN 0 CC_mask -0.009 / -0.006, angles +0.36 / +0.39 deg; 0.3 heavy-atom clash score +38 / +25; NB_MARGIN_H 0.3
# CC_mask +0.004 / +0.002, rotamer outliers +0.30 / +0.01 %, Rama favoured -0.24 / +0.06 % (MolProbity's all-atom
# clashscore, which counts H, not measured): kept at 0.15 for every pair.
CBETA_SIGMA, TETHER_SIGMA = 0.1, 0.3
# the weight trials' limits on rms bonds / angles against the restraints' own targets (the CDL's when cdl is on). Angles
# 0.8 deg: with the library's sigmas = the measured spread (scripts/make_monomer_restraints.py SIGMA_SCALE) the
# development maps (aldolase EMD-8743, TRPV1 EMD-5778 half map 1, scored against half map 2) refined at their defaults
# to MolProbity angle rmsd 0.83 - 0.91 deg (CDL yardstick; Phenix real_space_refine 0.81 / 1.07) with free FSC equal
# to the 1.0 limit's (TRPV1 0.5743 both; Phenix 0.5004); at 1.0 the trials took weights up to 60 and 1.02 - 1.09 deg
TARGET_BOND, TARGET_ANGLE = 0.010, 0.8
TRIAL_GEOSTD = False                 # the weight trials' bond / angle limits measured against geostd's targets even when the
                                     # refinement restrains with the CDL (MolProbity's yardstick); False: against the CDL's
CDL = False                          # refine_model's default (RefineModel jobs: setting cdl, on from settings version 4):
                                     # backbone angle / bond targets by phi, psi (restraints.cdl_setup); False: the library's.
                                     # Tuning cases: weights 2 - 3x, CC_mask +0.004, Q +0.005 - 0.008, CA to
                                     # deposited 0.31 -> 0.27 A; low-passed ground truth CC_mask 0.881 -> 0.888, Q 0.559 ->
                                     # 0.568, real rotamer outliers kept 41 -> 54 %; MolProbity angles 0.99 -> 1.22 deg
RAMA_LOSS = 1.0                      # favoured % a weight trial may lose against the smallest weight's
WEIGHT_GRID = (3.0, 10.0, 20.0, 30.0, 45.0, 60.0)
LEVEL_ITERS = None       # main L-BFGS iterations per level (2r, 1.4r, r); None: refine_model's iters at every level
LEVEL_TOL = None         # stop a level's main L-BFGS when a round of REFRESH iterations moves the atoms less (rms, A)
NEAR = (0.5, 0.7, 1.0, 1.4, 2.0)      # the trials of later blur levels, x the level before's weight (WEIGHT_CONTINUOUS
                                      # off; on: the window 0.5 - 2 x on a fixed ladder, _near_grid)
LADDER_BASE, LADDER_STEP = 10.0, math.sqrt(2.0)   # _near_grid's ladder: 10 x 2^(i/2) (= NEAR x 10 or 20, to 1 %)


# ------------------------------------------------------------------------------------------------- the map
BLUR = 0.225          # MapLevel's Gaussian blur: sigma = BLUR x the level's resolution ("an atom's blob at that resolution")
FINAL_BLUR = None     # refine_model's default for the last level (None: BLUR; RefineModel jobs pass final_blur, 0.15
                      # from settings version 4); 0.15 against 0.225: tuning Q +0.003 / +0.004 (deposited /
                      # perturbed starts), ground-truth Q +0.002, clash score -0.2


LEVEL_PAD_A, LEVEL_MAX_BOX = 14.0, 512      # MapLevel's defaults: padding around the model (A), most voxels an axis


def level_crop(x_lo, x_hi, o, apix, n_xyz, pad_a=LEVEL_PAD_A):
    """The voxel box (lo, hi: (3,) long, x y z, hi exclusive) of a map of n_xyz voxels at origin o (float32 tensors)
    that a MapLevel around the points' corners x_lo .. x_hi (A) is cut to."""
    lo = torch.floor((x_lo - pad_a - o) / apix).long().clamp_min(0)
    hi = torch.ceil((x_hi + pad_a - o) / apix).long()
    return lo, torch.min(hi, torch.as_tensor(n_xyz, device=hi.device, dtype=hi.dtype))


class MapLevel:
    """The map (optionally low-passed), on <= 0.7 A voxels, in a box around the model, z-scored at the atoms.
    stats (bg, sd): the z-scoring of an earlier level of the same map, kept by a level built again over another box
    (the model editor's, when atoms are placed past the first box: ZoneEngine.cover) so the map weight keeps its
    meaning; x_ref then only gives the box."""

    def __init__(self, v, apix, origin, res, x_ref, dev, pad_a=LEVEL_PAD_A, max_voxel=0.7, max_box=LEVEL_MAX_BOX, blur=None,
                 stats=None):
        self.res = res
        self.blur = BLUR if blur is None else float(blur)
        self.sigma = self.blur * res if res > 0 else 0.0
        self.self_term = None          # MapSelf: the model's own density at its atoms (refine_model sets it)
        t = v.to(device=dev, dtype=torch.float32) if torch.is_tensor(v) else \
            torch.as_tensor(np.asarray(v), device=dev, dtype=torch.float32)
        o = torch.as_tensor(np.asarray(origin, np.float32), device=dev)
        nz, ny, nx = t.shape
        lo, hi = level_crop(x_ref.min(0).values, x_ref.max(0).values, o, apix, (nx, ny, nz), pad_a)
        # the sides (x, y, z) where the box was cut inside the map: past them the level reads its border value
        self.pad_a = float(pad_a)
        self.cut_lo = (lo > 0).cpu().numpy()
        self.cut_hi = (hi < torch.tensor([nx, ny, nz], device=dev)).cpu().numpy()
        c = t[int(lo[2]):int(hi[2]), int(lo[1]):int(hi[1]), int(lo[0]):int(hi[0])]
        self.o = o + lo.to(o.dtype) * apix
        shp = c.shape
        f = torch.fft.rfftn(c)
        kz, ky = torch.fft.fftfreq(shp[0], apix, device=dev), torch.fft.fftfreq(shp[1], apix, device=dev)
        kx = torch.fft.rfftfreq(shp[2], apix, device=dev)
        if res > 0:
            k2 = kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
            f = f * torch.exp(-2 * math.pi ** 2 * self.sigma ** 2 * k2)     # an atom's blob at that resolution
            del k2
        ap2 = apix
        out = shp
        if apix > max_voxel:
            s = apix / 0.65
            out = tuple(min(max_box, int(math.ceil(n * s / 2) * 2)) for n in shp)
            need = 3 * 4 * np.prod(out) * 2
            if gpu.is_gpu(dev):
                from .engine import gpu_free
                while need > gpu_free(dev) and s > 1.05:
                    s *= 0.9
                    out = tuple(min(max_box, int(math.ceil(n * s / 2) * 2)) for n in shp)
                    need = 3 * 4 * np.prod(out) * 2
            # Axis-wise real resampling preserves voxel zero, odd end bins and
            # splits/merges even Nyquist components. Crops need not be cubic.
            t2 = fourier_resize(torch.fft.irfftn(f, s=shp), out)
            ap2 = apix * shp[2] / out[2]
            self.ap = torch.as_tensor([apix * shp[2] / out[2], apix * shp[1] / out[1], apix * shp[0] / out[0]], device=dev, dtype=torch.float32)
        else:
            t2 = torch.fft.irfftn(f, s=shp)
            self.ap = torch.as_tensor([apix, apix, apix], device=dev, dtype=torch.float32)
        del f, c
        self.size = torch.tensor([out[2], out[1], out[0]], device=dev, dtype=torch.float32)
        V = t2[None, None]
        if stats is None:
            vals = self._sample(V, x_ref)
            bg = float(t2.flatten()[::7].median())
            sd = float((vals - bg).std()) + 1e-6
        else:
            bg, sd = float(stats[0]), float(stats[1])
        self.bg, self.sd = bg, sd
        self.V = (V - bg) / sd
        self.apix2 = float(ap2)
        self.lo_a = self.o.cpu().numpy().astype(np.float64)                       # the box's corners (A, xyz)
        self.hi_a = self.lo_a + ((self.size - 1) * self.ap).cpu().numpy().astype(np.float64)

    def short_of(self, lo, hi, edge_a: float = 0.0) -> bool:
        """True when the box lo .. hi (A, (3,) xyz) comes within edge_a of a side where the level was cut inside the
        map (or lies past it): the map there is not in the level. Never for a side that is the map's own edge."""
        if getattr(self, "lo_a", None) is None:                   # (a cut of a level: MapLevel.local)
            return False
        lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        return bool(((lo - edge_a < self.lo_a) & self.cut_lo).any() or ((hi + edge_a > self.hi_a) & self.cut_hi).any())

    def _sample(self, V, x):
        g = ((x - self.o) / self.ap / (self.size - 1) * 2 - 1).reshape(1, 1, 1, -1, 3)
        return F.grid_sample(V, g, align_corners=True, padding_mode="border").reshape(-1)

    def rho(self, x):
        if TRILINEAR_CPU and x.device.type == "cpu" and V_CPU_OK(self.V):
            return _Trilinear.apply(x.reshape(-1, 3), self.V, self.o, self.ap, self.size)
        return self._sample(self.V, x)

    def local(self, lo, hi, dev):
        """The level cut to the box lo .. hi (A, (3,) xyz) on device dev: the same trilinear samples inside the box (the
        voxels of the cut are the level's own), the border value outside. score_rotamer_candidates relaxes one side
        chain in it on the CPU, where its few hundred atoms do not wait on GPU kernel launches."""
        out = MapLevel.__new__(MapLevel)
        lo = torch.as_tensor(np.asarray(lo, np.float32), device=self.o.device)
        hi = torch.as_tensor(np.asarray(hi, np.float32), device=self.o.device)
        # at least 2 voxels per axis inside the level: a box partly or wholly outside it (atoms moved past the level's
        # padding, e.g. by a morph) is cut to the level's edge slab, which gives the border values the whole level gives
        n = self.size.long()
        i1 = torch.ceil((hi - self.o) / self.ap).long() + 2
        i1 = torch.maximum(torch.minimum(i1, n), torch.full_like(n, 2))
        i0 = torch.floor((lo - self.o) / self.ap).long().clamp_min(0)
        i0 = torch.minimum(i0, i1 - 2)
        (x0, y0, z0), (x1, y1, z1) = i0.tolist(), i1.tolist()
        out.res, out.apix2, out.blur, out.sigma, out.self_term = self.res, self.apix2, self.blur, self.sigma, None
        out.V = self.V[:, :, z0:z1, y0:y1, x0:x1].to(dev).contiguous()
        out.o = (self.o + i0.to(self.o.dtype) * self.ap).to(dev)
        out.ap = self.ap.to(dev)
        out.size = torch.tensor([x1 - x0, y1 - y0, z1 - z0], device=dev, dtype=torch.float32)
        return out


    def local_many(self, lo, hi):
        """local() for many boxes lo, hi ((J, 3) A, xyz) on the CPU with one copy from the level's device:
        (buffer, offsets (J + 1,), origins (J, 3), sizes (J, 3) x y z) - box j is buffer[offsets[j]:offsets[j + 1]]
        as (z, y, x), the voxels local(lo[j], hi[j]) cuts (zonebatch.score_many: a GPU slice and copy per side chain
        was a host sync each)."""
        dev = self.o.device
        lo = torch.as_tensor(np.asarray(lo, np.float32), device=dev)
        hi = torch.as_tensor(np.asarray(hi, np.float32), device=dev)
        n = self.size.long()
        i1 = torch.ceil((hi - self.o) / self.ap).long() + 2
        i1 = torch.maximum(torch.minimum(i1, n), torch.full_like(n, 2))
        i0 = torch.floor((lo - self.o) / self.ap).long().clamp_min(0)
        i0 = torch.minimum(i0, i1 - 2)
        o = (self.o + i0.to(self.o.dtype) * self.ap).cpu()
        b0, b1 = i0.tolist(), i1.tolist()
        V = self.V[0, 0]
        buf = torch.cat([V[z0:z1, y0:y1, x0:x1].reshape(-1) for (x0, y0, z0), (x1, y1, z1) in zip(b0, b1)]).cpu()
        size = (i1 - i0).cpu()
        offs = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(size.prod(1), 0)])
        return buf, offs, o, size.to(torch.float32)

# MapLevel.rho on the CPU: grid_sample's 3D CPU kernel runs one thread per batch item (a batch of 1 here: one thread)
# and its backward fills a zero gradient of the whole map (88 MB for a 46k-atom model) at every evaluation; this
# sampler is the same trilinear interpolation with border padding (align_corners, the same normalisation), its
# gradient worked out in the forward pass. 46k atoms, 4 threads: 10 -> 0.6 ms per evaluation + gradient; values equal
# to grid_sample's to float32 rounding (tests/test_modelrefine_speed.py).
TRILINEAR_CPU = True


def V_CPU_OK(V) -> bool:
    return V.device.type == "cpu" and V.dtype == torch.float32 and V.dim() == 5 and V.shape[0] == 1 and V.shape[1] == 1


class _Trilinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, V, o, ap, size):
        with torch.no_grad():
            D, H, W = V.shape[2], V.shape[3], V.shape[4]
            n1 = (size - 1).clamp_min(1)                                # (a one-voxel axis: u = its voxel 0, no gradient)
            g = (x - o) / ap / n1 * 2 - 1                               # (as _sample: grid_sample's input)
            u = (g + 1) / 2 * n1                                        # (its unnormalisation, align_corners)
            hi = size - 1
            ok = torch.isfinite(u).all(1, keepdim=True)                 # a non-finite trial point (a line search's): the
            u = torch.where(torch.isnan(u), hi.expand_as(u), u)         # border value as grid_sample's (NaN: the upper
            u = torch.nan_to_num(u, posinf=float(hi.max()), neginf=0.0)  # border), no gradient
            inside = (u > 0) & (u < hi) & ok                            # border padding: clipped, no gradient on or past
                                                                        # the border (grid_sample's clip_coordinates_set_grad)
            u = torch.minimum(torch.maximum(u, torch.zeros_like(u)), hi)
            i0 = torch.minimum(torch.floor(u), (size - 2).clamp_min(0))
            f = u - i0
            i0 = i0.long()
            ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
            sx = (ix + 1 < W).long()                                    # (a 1-voxel axis: the one voxel)
            sy = (iy + 1 < H).long() * W
            sz = (iz + 1 < D).long() * (H * W)
            base = (iz * H + iy) * W + ix
            vf = V.reshape(-1)
            c000 = vf[base]
            c100 = vf[base + sx]
            c010 = vf[base + sy]
            c110 = vf[base + sy + sx]
            c001 = vf[base + sz]
            c101 = vf[base + sz + sx]
            c011 = vf[base + sz + sy]
            c111 = vf[base + sz + sy + sx]
            fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
            gx, gy, gz = 1 - fx, 1 - fy, 1 - fz
            a00 = c000 * gx + c100 * fx
            a10 = c010 * gx + c110 * fx
            a01 = c001 * gx + c101 * fx
            a11 = c011 * gx + c111 * fx
            b0 = a00 * gy + a10 * fy
            b1 = a01 * gy + a11 * fy
            out = b0 * gz + b1 * fz
            dx = ((c100 - c000) * gy + (c110 - c010) * fy) * gz + ((c101 - c001) * gy + (c111 - c011) * fy) * fz
            dy = (a10 - a00) * gz + (a11 - a01) * fz
            dz = b1 - b0
            grad = torch.stack([dx, dy, dz], 1) * inside / ap            # d rho / d x (A): du / dx = 1 / ap
        ctx.save_for_backward(grad)
        return out

    @staticmethod
    def backward(ctx, gout):
        (grad,) = ctx.saved_tensors
        return gout[:, None] * grad, None, None, None, None


def fourier_resize(v, shape):
    """Periodic real-grid resizing, preserving voxel zero and Fourier amplitudes."""
    for dim, m in enumerate(shape):
        n = v.shape[dim]
        if n == m:
            continue
        f = torch.fft.rfft(v, dim=dim)
        size = list(f.shape)
        size[dim] = m // 2 + 1
        out = f.new_zeros(size)
        k = min(n, m)
        out.narrow(dim, 0, k // 2 + 1).copy_(f.narrow(dim, 0, k // 2 + 1))
        if k % 2 == 0:
            out.narrow(dim, k // 2, 1).mul_(0.5 if m > n else 2.0)
        v = torch.fft.irfft(out, n=m, dim=dim) * (m / n)
    return v


# ------------------------------------------------------------------------------------------------- the model's own density
MAP_SELF = False        # the map target's self term (MapSelf); False: the plain sum of the map at the atoms
SELF_LEVELS = "all"     # the levels that get it: "all" or "last"
SELF_WIDTHS = (0.5, 0.8, 1.2, 1.8)   # the kernel's Gaussians' widths over the blur's, sqrt(sigma_b^2 + t^2), t (A)
SELF_RIDGE = 1e-3       # ridge on the kernel's coefficients, x the normal matrix's mean diagonal
SELF_CUT = 3.7          # pairs to this many widths (K < 1e-3)
SELF_SKIN = 1.0         # their list's Verlet skin (A)
SELF_SHRINK = 8.0       # a residue's scale shrunk toward the model's, as if this many atoms of the model's were added
SELF_MAX_PAIRS = 60_000_000


class MapSelf:
    """The model's own density at its atoms, the term the plain map target leaves out.

    The map target sum_i z_i rho(x_i) is the cross term of a least-squares fit of the map by the model's density
    (rho = the map blurred by the level's Gaussian, sampled at an atom). Its other term, the model's density with
    itself, is sum_{i<j} c_ij z_i z_j K(d_ij): without it every atom climbs its neighbours' density, so a correct model
    is pulled together. On the deposited tuning models a fifth to two fifths of the plain target's force at the atoms
    is that pull along their bonds, compressing 80 - 97 % of them (docs/model-refine-benchmark.md, "The current defaults: CDL, peptide flips, B bound and last-level blur").
    K = sum_k a_k exp(-d^2 / 2 s_k^2) (s_k from the blur and SELF_WIDTHS) is fitted at the start of the level: the a_k
    by ridge least squares of z_i grad rho(x_i) on the forces each Gaussian would give, any sign (a sharpened map's
    neighbours read lower than a Gaussian's); c_ij the two residues' scales, each the same fit by residue shrunk
    toward 1. For the present model the two forces then cancel where the map's force is explained by the neighbours'
    density: the pull along bonds falls to 1 - 2 % of the force. Off (MAP_SELF): on the tuning set it lowered rms bonds
    0.006 -> 0.004 A and the clash score 3.1 -> 1.2 but left CC_mask and Q where they were (the angles, not the bonds,
    stop the weight trials), and it costs time; a single Gaussian fitted to the map values instead removed half of the
    pull and lowered CC_mask and Q."""

    def __init__(self, level, x, zs, atom_res, log=None):
        from types import SimpleNamespace
        dev = x.device
        self._tt = SimpleNamespace(excl=torch.zeros(0, dtype=torch.long, device=dev))
        sb = max(level.sigma, 0.3)
        ar = torch.as_tensor(np.asarray(atom_res), device=dev, dtype=torch.long)
        nres = int(ar.max()) + 1 if len(ar) else 1
        self.zs = zs
        x = x.detach()
        sk = [math.sqrt(sb * sb + t * t) for t in SELF_WIDTHS]
        y = x.clone().requires_grad_(True)
        with torch.enable_grad():
            (zs * level.rho(y)).sum().backward()
        with torch.no_grad():
            g = y.grad                                               # (N, 3): the map's force at each atom
            p = contact_pairs(self._tt, x, SELF_CUT * sk[-1])
            a, b = p[:, 0], p[:, 1]
            dv = x[a] - x[b]
            d2 = (dv * dv).sum(1)
            w = (zs[a] * zs[b])[:, None] * dv
            Fk = []
            for s in sk:                                             # grad_i of z_i z_j G(d_ij) = -z_i z_j G / s^2 (x_i - x_j)
                q = w * (torch.exp(-d2 / (2 * s * s)) / (s * s))[:, None]
                Fk.append(torch.zeros_like(x).index_add(0, a, -q).index_add(0, b, q))
            Fm = torch.stack(Fk, 0).double()                         # (m, N, 3)
            A = torch.einsum("kni,lni->kl", Fm, Fm)
            bb = torch.einsum("kni,ni->k", Fm, g.double())
            A = A + (SELF_RIDGE * A.diagonal().mean() + 1e-12) * torch.eye(len(sk), device=dev, dtype=A.dtype)
            coef = torch.linalg.solve(A, bb) if len(p) else torch.zeros(len(sk), device=dev, dtype=A.dtype)
            pg = torch.einsum("k,kni->ni", coef, Fm).float()         # the force the fitted kernel predicts
            r = float((pg * g).sum() / (pg.norm() * g.norm() + 1e-9))
            num = torch.zeros(nres, device=dev).index_add(0, ar, (pg * g).sum(1))
            den = torch.zeros(nres, device=dev).index_add(0, ar, (pg * pg).sum(1))
            m2 = float((pg * pg).sum(1).mean()) if len(pg) else 0.0
            cr = ((num + SELF_SHRINK * m2) / (den + SELF_SHRINK * m2).clamp_min(1e-12)).clamp(0.0, 2.0)
        self.sk = torch.as_tensor(sk, device=dev, dtype=torch.float32)
        self.a = coef.float()
        self.c = cr[ar]
        self.r, self.s = r, sk[int(torch.argmax(coef.abs()))]
        self.c_model = float(coef.sum())
        self.cut = SELF_CUT * float(self.sk.max())
        self.pairs, self.x_ref = None, None
        self.ensure(x)
        if log:
            log(f"[refine] level {level.res:.2f} A: the model's own density, widths "
                + ", ".join(f"{float(q):.2f}" for q in self.sk) + " A, coefficients "
                + ", ".join(f"{float(q):.3g}" for q in self.a) + f" (corr {self.r:.3f}), {len(self.pairs):,} pairs")

    def kernel(self, d2):
        """K at squared distances d2 (any shape)."""
        sk, a = self.sk.to(d2.device), self.a.to(d2.device)
        return (a * torch.exp(-d2[..., None] / (2 * sk * sk))).sum(-1)

    def ensure(self, x):
        """The pair list within cut + skin, rebuilt when an atom moved more than half the skin."""
        with torch.no_grad():
            x = x.detach()
            if self.x_ref is not None and float((x - self.x_ref).norm(dim=1).max()) <= SELF_SKIN / 2:
                return
            p = contact_pairs(self._tt, x, self.cut + SELF_SKIN)
            if len(p) > SELF_MAX_PAIRS:
                p = p[(((x[p[:, 0]] - x[p[:, 1]]) ** 2).sum(1)).argsort()[:SELF_MAX_PAIRS]]
            a, b = p[:, 0], p[:, 1]
            self.pairs, self.wp = p, 0.5 * (self.c[a] + self.c[b]) * self.zs[a] * self.zs[b]
            self.x_ref = x.clone()

    def energy(self, x):
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        d2 = ((x[a] - x[b]) ** 2).sum(1)
        return (self.wp * self.kernel(d2)).sum()

    def at(self, xm, zm, cm, xe, ze, ce):
        """The term of moving atoms xm with themselves and with fixed atoms xe (small sets, any device): what changes
        when only xm move (score_rotamer_candidates, the rotamer shortlist, peptide flips). xm (..., M, 3)."""
        e = torch.zeros(xm.shape[:-2], device=xm.device, dtype=xm.dtype)
        if xe is not None and len(xe):
            d2 = ((xm[..., :, None, :] - xe[None, :, :]) ** 2).sum(-1)
            e = e + ((0.5 * (cm[:, None] + ce[None]) * zm[:, None] * ze[None]) * self.kernel(d2)).sum((-1, -2))
        d2 = ((xm[..., :, None, :] - xm[..., None, :, :]) ** 2).sum(-1)
        w = torch.triu(0.5 * (cm[:, None] + cm[None]) * zm[:, None] * zm[None], 1)
        return e + (w * self.kernel(d2)).sum((-1, -2))


def map_objective(level, zs, x):
    """The map part of the refinement target (to be maximised): sum z_i rho(x_i), less the model's own density when
    the level has a MapSelf."""
    t = (zs * level.rho(x)).sum()
    st = getattr(level, "self_term", None)
    return t - st.energy(x) if st is not None else t


# ------------------------------------------------------------------------------------------------- the energy
def validate_geostd(tt, x: torch.Tensor) -> dict:
    """validate_fast with bonds and angles against the library's fixed targets, whatever the refinement restrains with (the CDL)."""
    from .restraints import geostd_targets
    with geostd_targets(tt):
        return validate_fast(tt, x)


def rated(tt, x):
    """tt for the rotamer numbers a summary shows: Leu / Val chis ending at the IUPAC first methyl at x
    (modelgeom.validation_tensors, ModelValidate's rating); the restraints keep tt's named atom."""
    from . import modelgeom as mg
    return mg.validation_tensors(tt, x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x))


def validate_fast(tt, x: torch.Tensor) -> dict:
    """restraints.validate with its clash pairs from contact_pairs (the same pairs, without the all-pairs search)."""
    from .restraints import ride, validate
    with torch.no_grad():
        return validate(tt, x, contact_pairs(tt, ride(tt, x), 3.5))


class Energy:
    """Geometry energy of one Topology on a device."""

    def __init__(self, T, dev, weights=None, reference=None, w_reference=0.0, reference_d=10.0):
        from .restraints import Tensors
        self.T, self.dev = T, dev
        self.tt = Tensors(T, dev)
        self.w = dict(WEIGHTS, **(weights or {}))
        self.pairs, self.r0, self.r0m = None, None, None
        self.contact_xh = None
        self.contact_skin = 1.0
        m_min = min(NB_MARGIN, NB_MARGIN if NB_MARGIN_H is None else NB_MARGIN_H)
        self.contact_cutoff = max(4.2, 2 * float(self.tt.radius.max()) - m_min + self.contact_skin)
        self.z = torch.as_tensor([Z.get(e, 6) for e in T.el], device=dev, dtype=torch.float32)
        self.occ = torch.as_tensor(T.model.occ if T.model is not None else T.occ, device=dev, dtype=torch.float32).clamp_min(0)
        self.zs = self.z * self.occ / self.z.mean()
        self.x_tether = None
        if len(T.tether):
            self.x_tether = torch.as_tensor(T.x0[T.tether], device=dev)
        self.ref = None
        self.ncs = None                         # NCS restraints (ncsrestraints.NCSTerm; refine_model's ncs setting)
        self.sym = None                         # strict symmetry (ncsrestraints.SymmetryTie): copies generated from the reference
        self.extra = None                       # distance restraints (modelrestr.Restraints.for_sub): (i, j, d0, sigma, w, alpha)
        self.w_ref = float(w_reference)
        if reference is not None and w_reference > 0 and len(T.ca):
            c = torch.as_tensor(np.asarray(reference, np.float32), device=dev)[torch.as_tensor(T.ca, device=dev)]
            d = torch.cdist(c, c)
            a, b = torch.nonzero((d < reference_d) & (d > 0), as_tuple=True)
            keep = a < b
            ca = torch.as_tensor(T.ca, device=dev)
            self.ref = (ca[a[keep]], ca[b[keep]], d[a, b][keep])

    def refresh(self, x, xh=None):
        from .restraints import ride
        with torch.no_grad():
            xh = ride(self.tt, x) if xh is None else xh.detach()
            self.pairs = contact_pairs(self.tt, xh, self.contact_cutoff)
            self.r0, self.r0m = self._r0(self.pairs)
            if self.tight_contacts:
                self._tight(xh)
            self.contact_xh = xh.detach().clone()

    # Only the pairs within their own contact distance + the skin (`tight_contacts`; a third of the cutoff's pairs on a
    # 46k-atom model): exact while every evaluation checks the list (check_contacts, as modelzone.Live's), each atom then
    # within half the skin of its reference. A run that checks once per round (lbfgs) keeps the cutoff's pairs.
    tight_contacts = False
    # A live refinement's energy (modelzone.Live, FlexFit: set there): the list brought up to date for the moved atoms
    # only (`_update`); every other user - RefineModel's lbfgs, morphfit.pull, modelmorph's rigid pieces, rotamer shells
    # - rebuilds it whole as before
    live_contacts = False

    def _tight(self, ref, first: int = 0):
        p = self.pairs[first:]
        k = (ref[p[:, 0]] - ref[p[:, 1]]).norm(dim=1) < self.r0m[first:] + self.contact_skin
        if not bool(k.all()):
            keep = torch.cat([torch.ones(first, dtype=torch.bool, device=k.device), k])
            self.pairs, self.r0, self.r0m = self.pairs[keep], self.r0[keep], self.r0m[keep]

    def _r0(self, pairs):
        """Contact distances of pairs and the same less their margin."""
        from .restraints import pair_r0
        r0 = pair_r0(self.tt, pairs)
        m = torch.full_like(r0, NB_MARGIN)
        if NB_MARGIN_H is not None:
            m = torch.where((pairs >= self.tt.n).any(1), torch.full_like(m, NB_MARGIN_H), m)
        return r0, r0 - m                                           # the contact distance less its margin

    def ensure_contacts(self, x, xh=None):
        """A Verlet skin: when every ridden atom moved at most half the skin since the list was made, no omitted pair can
        enter the support of the repulsion, and rebuilding preserves the objective. Checked at every evaluation unless
        `check_contacts` is off: lbfgs() checks once per round of REFRESH iterations instead (the check is a host sync;
        a pair missed inside a round only delays its repulsion to the next round, and every round's final value, the
        one kept or compared, is taken on a checked list).
        On the CPU, in a live refinement (`live_contacts`) while every evaluation checks the list, only the moved atoms
        are brought up to date when they are few (`_update`): contact_xh is then each atom's own reference and the list holds every pair whose references
        are within the cutoff - the same guarantee. A live refinement of a 46k-atom model (+ 46k riding H) rebuilt the
        whole list (0.15 - 0.4 s) about once a round for 1 - 150 atoms past half the skin: half its time; an update
        takes 4 - 30 ms."""
        from .restraints import ride
        with torch.no_grad():
            if self.contact_xh is None:
                self.refresh(x, xh)
                return
            xh = ride(self.tt, x) if xh is None else xh.detach()
            d = (xh - self.contact_xh).norm(dim=1)
            if float(d.max()) > self.contact_skin / 2:
                moved = d > self.contact_skin / 2 * CONTACT_UPDATE_EARLY    # (the ones nearly there too: fewer updates)
                if CONTACT_UPDATE_CPU and self.live_contacts and self.check_contacts and xh.device.type == "cpu" \
                        and self.pairs is not None and int(moved.sum()) <= CONTACT_UPDATE_MAX * len(d):
                    self._update(xh, moved)
                else:
                    self.refresh(x, xh)

    def _update(self, xh, moved):
        """The list brought up to date for the moved atoms only: their pairs dropped, then found again at their present
        places against every other atom's reference (restraints.pairs_of)."""
        from .restraints import pairs_of
        ref = self.contact_xh.clone()
        ref[moved] = xh[moved]
        p = self.pairs
        keep = ~(moved[p[:, 0]] | moved[p[:, 1]])
        new = pairs_of(self.tt, ref, self.contact_cutoff, torch.nonzero(moved).squeeze(1))
        r0, r0m = self._r0(new)
        n_kept = int(keep.sum())
        self.pairs = torch.cat([p[keep], new])
        self.r0, self.r0m = torch.cat([self.r0[keep], r0]), torch.cat([self.r0m[keep], r0m])
        if self.tight_contacts:
            self._tight(ref, n_kept)
        self.contact_xh = ref

    check_contacts = True

    def terms(self, x: torch.Tensor, groups=None) -> dict:
        """Each term's energy at x. groups (g, G): g a long group index per heavy atom (-1: none), G groups - each term
        is then a (G,) tensor, every restraint and contact counted in the group of its atoms (the largest index among
        them; groups that share no term: rotamer_search_batched's residues, each its own)."""
        from .restraints import dihedral
        xh = self.ride(x)
        if self.check_contacts or self.contact_xh is None:
            self.ensure_contacts(x, xh)
        t, w = self.tt, self.w
        if groups is None:
            def S(v, idx):
                return v.sum()
        else:
            gh, G = _group_index(t, groups[0]), int(groups[1])

            def S(v, idx):                                     # idx (items, k) atoms or (items,) group indices given
                g = idx if idx.dim() == 1 else gh[idx].amax(1)
                return v.new_zeros(G).index_add(0, g.clamp_min(0), v * (g >= 0))
        e = {}
        xb = take(x, t.bonds)
        d = norm3(xb[:, 0] - xb[:, 1])
        e["bond"] = S(((d - t.bond_d) / t.bond_s) ** 2, t.bonds) * w["bond"]
        if len(t.ang):
            xa = take(x, t.ang)
            u, v = xa[:, 0] - xa[:, 1], xa[:, 2] - xa[:, 1]
            a = torch.atan2(norm3(cross3(u, v)) + 1e-6, dot3(u, v)) * 180 / math.pi
            e["angle"] = S(((a - t.ang_v) / t.ang_s) ** 2, t.ang) * w["angle"]
        if len(t.tor):
            th = dihedral(take(x, t.tor)) * 180 / math.pi
            span = 360.0 / t.tor_p.clamp_min(1.0)
            dl = (th - t.tor_v + span / 2) % span - span / 2
            e["torsion"] = S((dl / t.tor_s) ** 2, t.tor) * w["torsion"]
        if len(t.chir):
            xc = take(x, t.chir)
            c = xc[:, 0]
            vol = dot3(xc[:, 1] - c, cross3(xc[:, 2] - c, xc[:, 3] - c))
            vol = torch.where(t.chir_abs, vol.abs(), vol)
            e["chiral"] = S(((vol - t.chir_v) / 0.2) ** 2, t.chir) * w["chiral"]
        if groups is None:
            e["plane"] = plane_energy(t, x) * w["plane"]
        elif t.plane_idx is not None:
            e["plane"] = S(plane_energy(t, x, per=True),
                           torch.where(t.plane_mask > 0, gh[t.plane_idx], torch.full_like(t.plane_idx, -1)).amax(1)) * w["plane"]
        if len(t.phi):
            ph, ps = dihedral(take(x, t.phi)), dihedral(take(x, t.psi))
            g = torch.stack([(ph / math.pi + 1) * 90 - 0.5, (ps / math.pi + 1) * 90 - 0.5], 1)
            g0 = g.floor()
            f = g - g0
            i0 = g0.long() % 180
            i1 = (i0 + 1) % 180
            # indexed by (class, cell): t.rama_e[t.rama_cls] made a (residues, 180, 180) copy every evaluation (4x 5VY5,
            # 41,888 atoms: 88 -> 1.7 ms per evaluation and gradient of this term on the CPU, the same energy)
            R, c = t.rama_e, t.rama_cls
            er = (R[c, i0[:, 0], i0[:, 1]] * (1 - f[:, 0]) * (1 - f[:, 1]) + R[c, i1[:, 0], i0[:, 1]] * f[:, 0] * (1 - f[:, 1])
                  + R[c, i0[:, 0], i1[:, 1]] * (1 - f[:, 0]) * f[:, 1] + R[c, i1[:, 0], i1[:, 1]] * f[:, 0] * f[:, 1])
            e["rama"] = S(er, torch.cat([t.phi, t.psi], 1)) * w["rama"]
        if groups is None:
            e["rotamer"] = (rotamer_energy(t, x) if w["rotamer"] > 0 else x.new_zeros(())) * w["rotamer"]
        elif w["rotamer"] > 0 and getattr(t, "rot_n", 0):
            gr = torch.full((t.rot_n,), -1, dtype=torch.long, device=x.device).scatter_reduce(
                0, t.rot_slot // 4, gh[t.rot_atoms].amax(1), "amax")
            e["rotamer"] = S(rotamer_energy(t, x, per=True), gr) * w["rotamer"]
        if w.get("rotamer_grid", 0.0) > 0 and getattr(t, "rot_n", 0):
            if groups is None:
                e["rotamer_grid"] = rotamer_grid_energy(t, x) * w["rotamer_grid"]
            else:
                gq = torch.full((t.rot_n,), -1, dtype=torch.long, device=x.device).scatter_reduce(
                    0, t.rot_slot // 4, gh[t.rot_atoms].amax(1), "amax")
                e["rotamer_grid"] = S(rotamer_grid_energy(t, x, per=True), gq) * w["rotamer_grid"]
        if len(t.cbeta):
            from .restraints import cbeta_deviation
            e["cbeta"] = S((cbeta_deviation(t, x) / CBETA_SIGMA) ** 2, t.cbeta) * w["cbeta"]
        if self.x_tether is not None:
            e["tether"] = S((((x[t.tether] - self.x_tether) / TETHER_SIGMA) ** 2).sum(1), gh[t.tether] if groups is not None else t.tether) * w["tether"]
        if self.pairs is not None and len(self.pairs):
            wr = self.ride_weights(x)
            if groups is None:
                e["nonbonded"] = self._nonbonded(xh, wr)
            else:
                p = self.pairs
                dd = norm3(xh[p[:, 0]] - xh[p[:, 1]]).clamp_min(1e-2)
                v = (F.relu(self.r0m - dd) / NB_SIGMA) ** 2
                if wr is not None:
                    v = v * (wr[p[:, 0]] * wr[p[:, 1]])
                e["nonbonded"] = S(v, p) * self.w["nonbonded"]
        if self.ref is not None:
            a, b, d0 = self.ref
            e["reference"] = self.w_ref * S(((x[a] - x[b]).norm(dim=1) - d0) ** 2, torch.stack([a, b], 1))
        if self.ncs is not None and groups is None:
            e["ncs"] = self.ncs.energy(x) * w.get("ncs", 1.0)
        if self.extra is not None:              # w r^2 / (1 + r^2 / alpha^2), r = (d - d0) / sigma; alpha 0: harmonic
            i, j, d0, s, wx, al = self.extra
            r2 = (((x[i] - x[j]).norm(dim=1) - d0) / s) ** 2
            e["restraints"] = S(wx * torch.where(al > 0, r2 / (1 + r2 / (al * al).clamp_min(1e-12)), r2), torch.stack([i, j], 1))
        return e

    def geom(self, x):
        return sum(self.terms(x).values())

    def ride(self, x):
        """The heavy atoms with their ridden hydrogens (restraints.ride; zonebatch's union of zones places only the
        hydrogens that a moving atom moves)."""
        from .restraints import ride
        return ride(self.tt, x)

    def ride_weights(self, x):
        """restraints.ride_weights: the contact weight of each ridden H whose placement is near-singular (None: all 1)."""
        from .restraints import ride_weights
        return ride_weights(self.tt, x)

    def _nonbonded(self, xh, wr=None):
        """The contact term over the list's pairs (wr: ride_weights, each pair weighted by its atoms' product). On the CPU
        with a gradient wanted, only the pairs inside their contact distance now (the others give exactly 0 and a zero
        gradient) go through autograd: the backward of ~1 M gathered pairs (46k-atom model + riding H) was a third of an
        evaluation, and few of them touch."""
        p, r0m = self.pairs, self.r0m
        if NB_ACTIVE_CPU and xh.device.type == "cpu" and xh.requires_grad:
            with torch.no_grad():
                k = torch.nonzero(norm3(xh[p[:, 0]] - xh[p[:, 1]]) < r0m).squeeze(1)
            p, r0m = p[k], r0m[k]
        xp = take(xh, p)
        dd = norm3(xp[:, 0] - xp[:, 1]).clamp_min(1e-2)
        v = (F.relu(r0m - dd) / NB_SIGMA) ** 2
        if wr is not None:
            v = v * (wr[p[:, 0]] * wr[p[:, 1]])
        return v.sum() * self.w["nonbonded"]

    def some_terms(self, x: torch.Tensor, names=("nonbonded", "reference")) -> dict:
        """Only these terms, as terms() computes them: a rigid-body stage (modelmorph.rigid_pieces) changes nothing
        within a body, so bonds, angles, planes, Ramachandran... are constant there. terms() on 6YWE (219k atoms + 164k
        ridden H) also rebuilt the clash neighbour list whenever a body moved half the skin, clashes or not."""
        from .restraints import ride
        e = {}
        if "nonbonded" in names:
            xh = ride(self.tt, x)
            if self.check_contacts or self.contact_xh is None:
                self.ensure_contacts(x, xh)
            if self.pairs is not None and len(self.pairs):
                e["nonbonded"] = self._nonbonded(xh, self.ride_weights(x))
        if "reference" in names and self.ref is not None:
            a, b, d0 = self.ref
            e["reference"] = self.w_ref * (((x[a] - x[b]).norm(dim=1) - d0) ** 2).sum()
        return e


def _group_index(t, g: torch.Tensor) -> torch.Tensor:
    """Energy.terms' group per atom of the heavy atoms + ridden hydrogens (a hydrogen in its parent's group)."""
    g = torch.as_tensor(g, dtype=torch.long, device=t.bonds.device)
    if t.N == t.n:
        return g
    return torch.cat([g, g[t.h_parent]])


def plane_energy(t, x: torch.Tensor, per: bool = False) -> torch.Tensor:
    """sum over planes of (smallest eigenvalue of the atoms' scatter matrix) / sigma^2, all planes in one padded batch:
    the squared distances of the atoms to their best plane, its normal from restraints.plane_normals (held fixed, so the
    gradient is the eigenvalue's). Same value as eigvalsh per plane size to float rounding (5VY5: 1880 planes)."""
    if t.plane_idx is None:
        return x.new_zeros(())
    p = take(x, t.plane_idx)                                # (P, k, 3)
    m = t.plane_mask[..., None]
    c = (p - (p * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)) * m
    with torch.no_grad():
        dt = torch.float32 if c.device.type == "mps" else torch.float64
        cd = c.detach().to(dt)
        nrm = plane_normals(cd.transpose(1, 2) @ cd).to(c.dtype)
    v = (dot3(c, nrm[:, None]) ** 2).sum(1) / t.plane_sig ** 2
    return v if per else v.sum()


def rotamer_energy(t, x: torch.Tensor, per: bool = False) -> torch.Tensor:
    """- sum over residues of log (sum over library rotamers f_j prod_chi exp(kappa / per^2 (cos(per (chi - mu)) - 1))
    + e^-9): the Top8000 rotamer mixture, the floor so that far from every rotamer nothing pulls through the barriers
    (the rotamer search moves those). Every residue type in one batch (restraints.Tensors._flat_rotamers)."""
    from .restraints import dihedral
    if not getattr(t, "rot_n", 0):
        return x.new_zeros(())
    chi = x.new_zeros(t.rot_n * 4).index_put((t.rot_slot,), dihedral(take(x, t.rot_atoms))).reshape(t.rot_n, 4)
    lp = (t.rot_kappa * (torch.cos(t.rot_per * (chi[t.rot_res] - t.rot_mu)) - 1)).sum(-1) + t.rot_logf      # (pairs,)
    with torch.no_grad():
        mx = torch.full((t.rot_n,), -9.0, device=x.device, dtype=x.dtype).scatter_reduce(0, t.rot_res, lp, "amax")
    s = x.new_zeros(t.rot_n).index_add(0, t.rot_res, torch.exp(lp - mx[t.rot_res])) + torch.exp(-9.0 - mx)
    v = -(mx + torch.log(s))
    return v if per else v.sum()


_ROT_GRID = {}
_BITS4 = None


def _rot_grid_all(dev):
    """Every Top8000 rotamer grid's table in one flat tensor on dev, made once: -ln(percentile) less -ln(ROT_GRID_FLAT),
    0 where the percentile is above ROT_GRID_FLAT, smoothed ROT_GRID_SIGMA cells (wrapped) so that the lookup has a
    gradient into the allowed region; and per residue type (offset, sizes and strides on 4 axes - 1 for an axis the grid
    lacks -, lower edge and span in degrees). 3.6 M values."""
    from scipy.ndimage import gaussian_filter
    from .restraints import grids
    ck = (ROT_GRID_FLAT, ROT_GRID_SIGMA, str(dev))
    if ck not in _ROT_GRID:
        g = grids()
        flat, types, n0 = [], {}, 0
        for name, key in g["rota_map"].items():
            lo, hi, G = g["rota_" + key]
            L = np.minimum(np.log(np.clip(G, 1e-6, 1.0)), math.log(ROT_GRID_FLAT))
            if ROT_GRID_SIGMA > 0:
                L = gaussian_filter(L, ROT_GRID_SIGMA, mode="wrap")
            E = (math.log(ROT_GRID_FLAT) - L).clip(min=0).astype(np.float32)
            d = E.ndim
            size = list(E.shape) + [1] * (4 - d)
            types[name] = (n0, size, [int(np.prod(size[i + 1:])) for i in range(4)],
                           list(np.asarray(lo, float)[:d]) + [0.0] * (4 - d), list((np.asarray(hi, float) - np.asarray(lo, float))[:d]) + [360.0] * (4 - d))
            flat.append(E.reshape(-1))
            n0 += E.size
        flat.append(np.zeros(1, np.float32))          # a type without a grid: this one cell of zero
        types[None] = (n0, [1] * 4, [1] * 4, [0.0] * 4, [360.0] * 4)
        _ROT_GRID[ck] = (torch.as_tensor(np.concatenate(flat), device=dev, dtype=torch.float32), types)
    return _ROT_GRID[ck]


def _rot_grid_table(t, dev):
    """rotamer_grid_energy's per-residue lookup data (rotamer_energy's order: t.chi's types in turn), made once per
    Tensors: the flat table (_rot_grid_all) and per residue its type's offset, sizes, strides, lower edge and span."""
    key = (ROT_GRID_FLAT, ROT_GRID_SIGMA, str(dev))
    c = getattr(t, "_rot_grid", None)
    if c is not None and c[0] == key:
        return c[1]
    flat, types = _rot_grid_all(dev)
    rows = [[], [], [], [], []]
    for name, (atoms, *_r) in t.chi.items():
        q = types.get(name, types[None])
        for i, v in enumerate(q):
            rows[i].append(np.tile(np.asarray(v), (atoms.shape[0], 1)) if i else np.full(atoms.shape[0], v))
    off, sz, st = (torch.as_tensor(np.concatenate(r), device=dev) for r in rows[:3])
    lo, sp = (torch.as_tensor(np.concatenate(r), device=dev, dtype=torch.float32) for r in rows[3:])
    tab = (flat, off, sz, st, lo, sp)
    t._rot_grid = (key, tab)
    return tab


def rotamer_grid_energy(t, x: torch.Tensor, per: bool = False) -> torch.Tensor:
    """The rotamer-outlier term: per residue -ln(Top8000 percentile) above -ln(ROT_GRID_FLAT) (_rot_grid_all), a multilinear
    lookup at cell centres wrapped on every axis (restraints._interp_periodic, every residue type in one batch). The
    mixture of rotamer_energy is flat far from every rotamer; this term is not, so an outlier is pulled to the nearest
    allowed region while the map holds it."""
    from .restraints import dihedral
    global _BITS4
    if not getattr(t, "rot_n", 0):
        return x.new_zeros(())
    chi = x.new_zeros(t.rot_n * 4).index_put((t.rot_slot,), dihedral(take(x, t.rot_atoms))).reshape(t.rot_n, 4)
    tab, off, sz, st, lo, sp = _rot_grid_table(t, x.device)
    if _BITS4 is None or _BITS4.device != x.device:
        _BITS4 = torch.tensor([[(c >> k) & 1 for k in range(4)] for c in range(16)], device=x.device)
    u = ((chi * (180.0 / math.pi) - lo) % sp) / (sp / sz) - 0.5
    i0 = torch.floor(u)
    f = torch.where(sz > 1, u - i0, torch.zeros_like(u))
    i0 = i0.long() % sz
    idx = off[:, None] + (((i0[:, None, :] + _BITS4[None]) % sz[:, None, :]) * st[:, None, :]).sum(-1)    # (R, 16)
    w = torch.where(_BITS4[None].bool(), f[:, None, :], 1 - f[:, None, :]).prod(-1)
    v = (tab[idx] * w).sum(-1)
    return v if per else v.sum()


HISTORY = 30            # L-BFGS history


def lbfgs(energy: Energy, x0, level, w_map, iters, log=None, tol=None) -> torch.Tensor:
    """L-BFGS on the geometry - w_map x map_objective (sum z_i rho(x_i), less the model's own density when the level has
    a MapSelf); the neighbour lists checked every REFRESH iterations. tol (A): also stop when a round of REFRESH
    iterations moved the atoms less than this (rms), after at least min(iters, 2 x REFRESH) iterations; iters is then
    the cap. energy.last_optimization["rounds"]: (iterations, objective, rms shift) per round."""
    x = torch.as_tensor(x0, device=energy.dev, dtype=torch.float32).clone()
    sym = getattr(energy, "sym", None)               # strict symmetry: the variables are the reference copies' atoms, the
    if sym is not None:                              # tied copies are generated from them at every evaluation
        x = sym.expand(x)
    x = x.requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=1.0, max_iter=min(REFRESH, max(1, iters)), max_eval=2 * REFRESH, history_size=HISTORY, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-3, tolerance_change=1e-6)
    zs = energy.zs

    evals = 0
    def closure():
        nonlocal evals
        evals += 1
        opt.zero_grad()
        xe = x if sym is None else sym.expand(x)
        e = energy.geom(xe)
        if level is not None and w_map > 0:
            e = e - w_map * map_objective(level, zs, xe)
        e.backward()
        return e
    done, retries, reason = 0, 0, "iteration limit"
    checking = getattr(energy, "check_contacts", None)          # (None: an energy without a contact list)
    tt = getattr(energy, "tt", None)
    if getattr(tt, "cdl", None) is not None:        # the CDL bins of the start, held for the whole call (cctbx: once per
        from .restraints import cdl_update          # macro-cycle): every energy compared inside it is one function's
        cdl_update(tt, x.detach())
    _check(energy, x, level)
    best, best_e = x.detach().clone(), float(closure().detach())
    if checking is not None:
        energy.check_contacts = False               # once per round (ensure_contacts), not at every evaluation
    rounds = []
    try:
        done, reason, retries, best, best_e, opt = _lbfgs_rounds(energy, x, closure, opt, iters, done, reason, retries, best, best_e,
                                                                 level, tol, rounds)
    finally:
        if checking is not None:
            energy.check_contacts = checking
    with torch.no_grad():
        x.copy_(best)
    _check(energy, x, level)
    terminal = float(closure().detach())
    energy.last_optimization = dict(iterations=done, evaluations=evals, energy=terminal,
                                    gradient_max=float(x.grad.abs().max()), stop=reason, rounds=rounds)
    return x.detach() if sym is None else sym.expand(x.detach())


def stalled(opt: dict) -> bool:
    """An L-BFGS call (its last_optimization) that ended on failed steps without moving the atoms in any round. Two of
    about 60 half-map refinements in one benchmark run ended so at every weight trial and level with no message (bonds 0.013 A
    after the morph, the start's), and refined normally when run again: a transient failure, cause not found."""
    return str(opt.get("stop", "")).endswith("restored checkpoint") and not any(r[2] > 0 for r in opt.get("rounds") or [])


def stall_warning(history) -> str | None:
    """The summary warning for the blur levels of a refinement's history whose optimisation could not move the atoms
    (stalled(): the level kept the model it started from), or None when every level moved them."""
    at = [float(h["res"]) for h in history or () if h.get("stalled")]
    if not at:
        return None
    where = ", ".join(f"{a:.2f}" for a in at[:-1]) + (" and " if len(at) > 1 else "") + f"{at[-1]:.2f}"
    return (f"at {where} A the atoms could not be moved (every optimisation step failed), so the model was not refined "
            f"at {'these levels' if len(at) > 1 else 'this level'}: run the job again")


def _check(energy, x, level=None):
    """The contact (and self-density) lists checked at x."""
    sym = getattr(energy, "sym", None)
    if sym is not None:                              # (the tied copies as the evaluation sees them)
        x = sym.expand(x.detach())
    if hasattr(energy, "ensure_contacts"):
        energy.ensure_contacts(x.detach())
    st = getattr(level, "self_term", None)
    if st is not None:
        st.ensure(x)


def _lbfgs_rounds(energy, x, closure, opt, iters, done, reason, retries, best, best_e, level=None, tol=None, rounds=None):
    error = None                            # the last exception a step raised (in the stop reason)
    while done < iters:
        opt.param_groups[0]["max_iter"] = min(REFRESH, iters - done)
        before = opt.state[x].get("n_iter", 0)
        x_before = x.detach().clone()
        try:
            _check(energy, x, level)
            opt.step(closure)
            _check(energy, x, level)
            e = float(closure().detach())  # step() returns its initial loss
            finite = math.isfinite(e) and bool(torch.isfinite(x.grad).all())
        except (RuntimeError, ValueError) as err:
            if gpu.is_oom(err):             # (not a numerical failure: retrying smaller steps cannot help, and the level
                raise                       # would silently end at its start)
            finite, error = False, f"{type(err).__name__}: {err}"[:200]
        used = opt.state[x].get("n_iter", before) - before
        done += used
        if not finite:
            with torch.no_grad():
                x.copy_(best)
            retries += 1
            if retries > 2:
                reason = ("non-finite trial; restored checkpoint" if error is None
                          else f"a step failed ({error}); restored checkpoint")
                break
            opt = torch.optim.LBFGS([x], lr=0.5 ** retries, max_iter=min(REFRESH, max(1, iters - done)),
                                    max_eval=2 * REFRESH, history_size=HISTORY, line_search_fn="strong_wolfe", tolerance_grad=1e-3, tolerance_change=1e-6)
            continue
        if e <= best_e:
            best, best_e = x.detach().clone(), e
        shift = None
        if rounds is not None or tol:
            with torch.no_grad():
                moved = getattr(energy, "sym", None)
                if moved is not None:                       # (the tied copies cannot move: they would dilute the shift)
                    k = moved.free_rows(len(x))
                    shift = float(((x.detach()[k] - x_before[k]) ** 2).sum(1).mean().sqrt())
                else:
                    shift = float(((x.detach() - x_before) ** 2).sum(1).mean().sqrt())
            if rounds is not None:
                rounds.append((int(done), round(e, 2), round(shift, 5)))
        if float(x.grad.abs().max()) <= 1e-3:
            reason = "gradient tolerance"
            break
        if used == 0:
            reason = "optimizer stopped"
            break
        if tol and done >= min(iters, 2 * REFRESH) and shift < tol:
            reason = "converged"
            break
    return done, reason, retries, best, best_e, opt


# ------------------------------------------------------------------------------------------------- side chains
ROT_MARGIN = 0.25                    # refine_model's rotamer search: a non-outlier's density gain to move (z)
ROT_TOP_K = 2                        # shortlisted poses relaxed per residue
ROT_RELAX = 8                        # L-BFGS iterations relaxing each
ROT_EARLY_LEVEL = 1                  # the search also runs, before that level's weight, at this blur level (index; None: only
                                     # at the last): turned side chains are found while the map is still blurred and the
                                     # model has not settled into a neighbour's density (16 half-map cases, deposited models
                                     # with 526 side chains turned 120 deg about chi1: restored 31.6 -> 43.7 %, 3.5 A and
                                     # finer, side chains of Q >= 0.6 kept 96.0 -> 95.7 %; level 0: 40 %, both: no more)
ROT_GRID_FLAT = 0.005                # rotamer_grid_energy (RefineModel rotamer_outlier_weight): -ln(Top8000 percentile)
ROT_GRID_SIGMA = 1.0                 # below this percentile (outliers: under 0.003), the grid smoothed this many cells.
                                     # Flat 0.005 against 0.02 (weight 5, 11 development entries): the same outliers
                                     # removed (-1.71 points, full map), full-map Q -0.0010 against -0.0037


ROTAMER_SHELL_ON_CPU = True         # score_rotamer_candidates on the CPU when the refinement runs on a GPU
ZONE_BATCH = os.environ.get("CELERIS_ZONE_BATCH", "1") != "0"    # the rotamer search's and the peptide flips' zones scored
                                     # many at a time (zonebatch.score_many; _Many): the same decisions, in a
                                     # fraction of the time (TRPV1 3J5P in EMD-5778, 18,636 atoms, RTX 5090: the two
                                     # searches and the flips 61 of a refinement's 94 s)
ZONE_WAVE = 128                      # zones in one union (each ~400 atoms + their hydrogens per candidate)
ZONE_REACH_A = 7.0                   # a zone: whole residues within this of the moving atoms and their candidates
SHELL_THREADS = 2                    # torch's CPU threads while refine_model scores shells there: their few hundred atoms
                                     # gain nothing from more (the protein fragment's 43 flips: 13.6 s on 1, 12.4 s on 4),
                                     # and torch's default, every core of a shared node, made them several times slower


import threading as _threading
_THREADS_LOCK = _threading.Lock()
_THREADS_STATE = {"depth": 0, "old": None}


class _cpu_threads:
    """torch's CPU threads set to n for a block (n None or 0: unchanged), restored when the last of any overlapping
    blocks (other threads of the process too: the setting is process-wide) ends. While one is active every CPU torch
    user of the process gets n threads; a block entered while another is active keeps the first block's n."""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        if not self.n:
            return self
        with _THREADS_LOCK:
            st = _THREADS_STATE
            if st["depth"] == 0:
                st["old"] = torch.get_num_threads()
                if self.n < st["old"]:
                    torch.set_num_threads(self.n)
            st["depth"] += 1
        return self

    def __exit__(self, *exc):
        if not self.n:
            return
        with _THREADS_LOCK:
            st = _THREADS_STATE
            st["depth"] -= 1
            if st["depth"] == 0 and st["old"] is not None and torch.get_num_threads() != st["old"]:
                torch.set_num_threads(st["old"])
ROTAMER_BOX_MARGIN_A = 4.0           # its map cut: the candidates' box + this (relaxed poses moving > 1 A are refused)
def _downstream(mon_bonds: list, names: list, b: str, c: str) -> list:
    """Atoms on c's side of the bond b - c."""
    adj = {a: [] for a in names}
    for p, q in mon_bonds:
        if p in adj and q in adj:
            adj[p].append(q)
            adj[q].append(p)
    seen, st = {b}, [c]
    while st:
        a = st.pop()
        if a in seen:
            continue
        seen.add(a)
        st += adj[a]
    seen.discard(b)
    return list(seen)


def _rot(p, o, u, th):
    v = p - o
    co, si = torch.cos(th)[..., None], torch.sin(th)[..., None]
    return o + v * co + torch.linalg.cross(u.expand_as(v), v, dim=-1) * si + u * (u * v).sum(-1, keepdim=True) * (1 - co)


def score_rotamer_candidates(energy, x, level, side, candidates, w_map=20.0, relax_iters=0, tree=None, relax_first=False,
                             max_move=1.0, data=False, reject_unrelaxed=False):
    """Evaluate incumbent and proposals with the same refinement objective.

    Side-chain atoms move in a fixed shell covering every candidate's contact
    envelope. Complete environment residues retain crossing chemical restraints.
    Occupancy, riding-H contacts, exclusions and torsional priors are shared with
    minimization. Returns energies and optionally relaxed coordinates.
    tree: (cKDTree of x, x on the host) made once by the caller for many residues (rotamer_search: once per search,
    again after an accepted move); default made here.
    """
    from scipy.spatial import cKDTree
    from .modelzone import Sub
    side = np.asarray(side, dtype=np.int64)
    cn = candidates.detach().cpu().numpy()
    if tree is None:
        xn = x.detach().cpu().numpy()
        tree = (cKDTree(xn), xn)
    kd, xn = tree
    near = kd.query_ball_point(np.concatenate([xn[side], cn.reshape(-1, 3)]), 7.0)
    atoms = np.unique(np.concatenate([side] + [np.asarray(a, np.int64) for a in near]))
    if energy.extra is not None:
        ei, ej = (q.detach().cpu().numpy() for q in energy.extra[:2])
        touching = np.isin(ei, side) | np.isin(ej, side)
        atoms = np.unique(np.r_[atoms, ei[touching], ej[touching]])
    L = np.flatnonzero(np.isin(energy.T.atom_res, np.unique(energy.T.atom_res[atoms])))
    N = energy.T.n + energy.T.n_h
    dev = energy.dev
    st = getattr(level, "self_term", None)             # (level.local drops it)
    if gpu.is_gpu(dev) and ROTAMER_SHELL_ON_CPU:
        # the shell's few hundred atoms on the CPU with the level cut around them: on a GPU every evaluation waited on
        # ~100 kernel launches (4x 5VY5, 41,888 atoms, RTX PRO 4000: 138 ms per residue; the scores are the same sums)
        lo = np.minimum(xn[side].min(0), cn.reshape(-1, 3).min(0)) - ROTAMER_BOX_MARGIN_A
        hi = np.maximum(xn[side].max(0), cn.reshape(-1, 3).max(0)) + ROTAMER_BOX_MARGIN_A
        level = level.local(lo, hi, torch.device("cpu"))
        dev = torch.device("cpu")
        x_l = torch.as_tensor(xn[L], dtype=torch.float32)
        candidates = candidates.detach().cpu()
    else:
        x_l = x[torch.as_tensor(L, device=dev)]
    from .restraints import present_geometry
    s = Sub(energy.T, L, side, dev, (energy.T.excl // N, energy.T.excl % N), float(energy.z.mean()),
            geometry=present_geometry(energy.tt))         # (the CDL's targets when the refinement uses them)
    s.E.w = dict(energy.w)
    # one contact list per candidate, made with a skin that covers every move the relaxation may keep (max_move): the
    # same pairs in the support of the repulsion, without the rebuilds a 1 A skin made (a turned peptide's atoms move
    # far: 235 rebuilds of 43 flips' relaxations took a third of their time)
    skin = 2 * max_move + 0.5
    s.E.contact_cutoff += skin - s.E.contact_skin
    s.E.contact_skin = skin
    if energy.extra is not None:
        i, j, *values = (q.to(dev) for q in energy.extra)
        gi = torch.as_tensor(s.g2l, device=dev)
        ok = (gi[i] >= 0) & (gi[j] >= 0)
        s.E.extra = (gi[i[ok]], gi[j[ok]], *(v[ok] for v in values))
    base = x_l.detach().clone()
    mv_ = s.mov_t
    order = torch.as_tensor(np.argsort(side), device=dev)
    scores, relaxed, dens = [], [], []
    self_args = None
    if st is not None:                                  # the model's own density: moving atoms with themselves and the rest
        fixed = torch.ones(len(L), dtype=torch.bool, device=dev)
        fixed[mv_] = False
        cl = st.c[torch.as_tensor(L, device=st.c.device)].to(dev)
        self_args = (s.E.zs[mv_], cl[mv_], base[fixed], s.E.zs[fixed], cl[fixed])
    for ci, c in enumerate(candidates):
        do_relax = bool(relax_iters) and (ci > 0 or relax_first)  # first entry is the unchanged incumbent
        v = c[order].detach().clone().requires_grad_(do_relax)
        s.E.check_contacts = True
        s.E.refresh(base.index_put((mv_,), v.detach()))
        s.E.check_contacts = False

        def objective():
            e = s.E.geom(base.index_put((mv_,), v)) - w_map * (s.E.zs[mv_] * level.rho(v)).sum()
            if self_args is not None:
                zm, cm, xe, ze, ce = self_args
                e = e + w_map * st.at(v, zm, cm, xe, ze, ce)
            return e
        with torch.no_grad():
            initial = float(objective())
        if do_relax:
            opt = torch.optim.LBFGS([v], max_iter=relax_iters, history_size=8, line_search_fn="strong_wolfe")
            def closure():
                opt.zero_grad()
                e = objective()
                e.backward()
                return e
            failed = False
            try:
                opt.step(closure)
                with torch.no_grad():
                    final = float(objective())
                if not math.isfinite(final) or final > initial or float((v.detach() - c[order]).norm(dim=1).max()) > max_move:
                    v, failed = c[order].detach(), True
            except (RuntimeError, ValueError):
                v, failed = c[order].detach(), True
            if failed and reject_unrelaxed and ci > 0:  # (a library rotamer as proposed is a pose; a turned peptide
                scores.append(math.inf)                  # unrelaxed is not)
                relaxed.append(v.detach()[torch.argsort(order)])
                if data:
                    dens.append(-math.inf)
                continue
        s.E.check_contacts = True                       # the score on a list made at the kept coordinates: exact
        s.E.refresh(base.index_put((mv_,), v.detach()))
        s.E.check_contacts = False
        with torch.no_grad():
            scores.append(float(objective()))
            relaxed.append(v.detach()[torch.argsort(order)])
            if data:                                    # the moving atoms' density, less the model's own there
                zm = s.E.zs[mv_]
                d = (zm * level.rho(v)).sum()
                if self_args is not None:
                    d = d - st.at(v, *self_args)
                dens.append(float(d / zm.sum().clamp_min(1e-6)))
    out = np.asarray(scores), torch.stack(relaxed).to(energy.dev)
    return out + (np.asarray(dens),) if data else out


def _rotamer_scan(energy: Energy, X: torch.Tensor, level, residues=None, env_skip=None, batch: int = 128):
    """rotamer_search's shortlist, residue type by type in batches of `batch`: yields (I (B, A) atom indices N, CA, CB,
    side chain; cand (B, K, S, 3) the library poses' side chains; s_all (B, K) their scores - density less overlaps;
    gain (B,) the best over the present conformation; is_out (B,) rotamer outliers now). X is read when each batch is
    made: a caller that changes it in place between batches has later shortlists see the change."""
    from .restraints import ALIAS_ATOM, CHI, RADII, library, rotamer_values
    T, t = energy.T, energy.tt
    dev = energy.dev
    st = getattr(level, "self_term", None)
    lib = library()
    pct = rotamer_values(t, X)
    atom_res = torch.as_tensor(T.atom_res, device=dev)
    rad_heavy = torch.as_tensor([RADII.get(e, 1.6) for e in T.el], device=dev, dtype=torch.float32)
    for name, (atoms, mu, kappa, logf, per, res) in t.chi.items():
        if name == "PRO":
            continue
        rows = lib["rotamers"].get(name, [])
        mon = lib["monomers"].get(name)
        if not rows or mon is None:
            continue
        res_idx = res.cpu().numpy()
        bonds = [(mon["atoms"][a], mon["atoms"][b]) for a, b, _, _ in mon["bonds"]]
        names = list(mon["atoms"])
        side = [a for a in names if a not in ("N", "CA", "C", "O", "CB")]
        if not side:
            continue
        # residues with all the atoms under their standard names
        idx, keep = [], []
        ren = {v: k for k, v in ALIAS_ATOM.get(name, {}).items()}
        for j, ri in enumerate(res_idx):
            at = T.res_atoms[ri]
            if T.res_name[ri] != name:
                continue            # modified residues keep their conformation
            if residues is not None and int(ri) not in residues:
                continue
            if all(a in at for a in ("N", "CA", "CB", *side)):
                idx.append([at[a] for a in ("N", "CA", "CB", *side)])
                keep.append(j)
        if not idx:
            continue
        idx = torch.as_tensor(idx, device=dev)
        local = ["N", "CA", "CB", *side]
        pos = {a: i for i, a in enumerate(local)}
        chis = []
        for c in CHI[name]:
            a, b, c2, d = c.split()
            mv_ = [pos[q] for q in _downstream(bonds, local, b, c2) if q in pos]
            chis.append((pos[a], pos[b], pos[c2], pos[d], torch.as_tensor(mv_, device=dev)))
        mus = torch.as_tensor([r[2] for r in rows], device=dev, dtype=torch.float32) * math.pi / 180
        freqs = torch.as_tensor([r[1] for r in rows], device=dev, dtype=torch.float32)
        # symmetric last chi and amide / His flips: the other side too
        flip = name in ("ASN", "GLN", "HIS")
        if flip:
            m2 = mus.clone()
            m2[:, -1] = m2[:, -1] + math.pi
            mus = torch.cat([mus, m2])
            freqs = torch.cat([freqs, freqs])
        K = len(mus)
        p_all = pct.get(name)
        now_pct = p_all[1][torch.as_tensor(keep, device=dev)] if p_all is not None else None
        side_slice = torch.arange(3, len(local), device=dev)
        zz = torch.as_tensor([Z.get(T.el[int(i)], 6) for i in idx[0, 3:]], device=dev, dtype=torch.float32)
        r_side = rad_heavy[idx[:, 3:]]
        for b0 in range(0, len(idx), batch):
            I = idx[b0:b0 + batch]
            B = len(I)
            P = X[I]                                        # (B, A, 3)
            Q = P[:, None].repeat(1, K, 1, 1)               # (B, K, A, 3)
            for k, (i0, i1, i2, i3, mv_) in enumerate(chis):
                from .restraints import dihedral
                cur = dihedral(torch.stack([Q[:, :, i0], Q[:, :, i1], Q[:, :, i2], Q[:, :, i3]], 2))
                dl = mus[None, :, k] - cur
                ax = F.normalize(Q[:, :, i2] - Q[:, :, i1], dim=-1, eps=1e-6)
                o = Q[:, :, i1]
                Q[:, :, mv_] = _rot(Q[:, :, mv_], o[:, :, None], ax[:, :, None], dl[:, :, None].expand(B, K, len(mv_)))
            # the environment: nearest atoms of other residues
            ca = X[I[:, 1]]
            dist = torch.cdist(ca, X)
            own = atom_res[I[:, 1]]
            dist[atom_res[None].expand(B, -1) == own[:, None]] = 1e9
            if env_skip is not None:
                dist[:, torch.as_tensor(np.asarray(env_skip, bool), device=dev)] = 1e9
            nE = min(160, X.shape[0] - 1)
            eD, eI = dist.topk(nE, dim=1, largest=False)
            E = X[eI]                                       # (B, E, 3)
            rE = rad_heavy[eI]
            cand = Q[:, :, 3:]                              # (B, K, S, 3)

            def score(q):
                """(B, K)"""
                rho = level.rho(q.reshape(-1, 3)).reshape(q.shape[:3])
                ms = (rho * zz).sum(-1) / zz.sum()
                dd = torch.cdist(q.reshape(B, -1, 3), E)    # (B, K * S, E)
                if st is not None:                          # less the environment's own density at the side chain
                    cs = st.c[I[:, 3]][:, None, None, None]  # (a residue's scale)
                    wE = (0.5 * (cs + st.c[eI][:, None, None]) * zz[None, None, :, None] * energy.zs[eI][:, None, None])
                    ov_d = (wE * st.kernel(dd.reshape(B, q.shape[1], q.shape[2], -1) ** 2)).sum((2, 3))
                    ms = ms - ov_d / zz.sum()
                ov = F.relu(r_side[b0:b0 + batch][:, None, :, None].expand(B, q.shape[1], q.shape[2], E.shape[1]).reshape(B, -1, E.shape[1]) + rE[:, None] - 0.75 - dd)
                cl = (ov ** 2).sum((1, 2)) if q.shape[1] == 1 else (ov ** 2).reshape(B, q.shape[1], q.shape[2], -1).sum((2, 3))
                return ms, cl
            ms, cl = score(cand)
            s_all = ms - 3.0 * cl
            ms0, cl0 = score(P[:, None, 3:])
            s0 = ms0 - 3.0 * cl0.reshape(B, -1)
            bv, bi = s_all.max(1)
            gain = bv - s0[:, 0]
            is_out = (now_pct[b0:b0 + batch] < 0.003) if now_pct is not None else torch.zeros(B, dtype=torch.bool, device=dev)
            yield I, cand, s_all, gain, is_out


def rotamer_search(energy: Energy, x, level, only_outliers=False, margin=0.25, outlier_slack=0.0, batch=128,
                   w_map=None, top_k=2, relax_iters=8, residues=None, rebuild=False, env_skip=None) -> tuple[torch.Tensor, dict]:
    """Shortlist Top8000 poses by density and heavy-atom overlaps; relax top_k
    with a fixed shell, then compare to the unchanged incumbent using the actual
    refinement energy. Non-outliers need a density gain above margin (z units);
    outliers may lose at most outlier_slack (default zero). Each accepted move
    lowers the common objective and is checked against the current environment.
    residues: only these residue indices (default all). rebuild: the incumbent is a side chain just built (sidechains.py,
    an arbitrary conformation): the relaxed shortlisted pose with the lowest energy is taken, not compared with it.
    env_skip: atoms (bool per atom) the shortlist's overlap term ignores (side chains not placed yet); the relaxed
    poses are still ranked by the whole energy, those atoms included (sidechains.py's second pass, with every side
    chain in place, revisits them).
    """
    T = energy.T
    w_map = float(getattr(energy, "map_weight", 20.0) if w_map is None else w_map)
    st = getattr(level, "self_term", None)
    X = torch.as_tensor(x, device=energy.dev, dtype=torch.float32).clone()
    moved, tried = 0, 0
    many = _Many(energy, level, w_map, relax_iters)
    for I, cand, s_all, gain, is_out in _rotamer_scan(energy, X, level, residues, env_skip, batch):
        B, K = s_all.shape
        tried += B
        # The scan shortlists; sequential, relaxed common-energy comparisons
        # decide. A new proposal never gets a prior absent from the incumbent.
        # Preserve supported non-outlier conformations unless the data
        # provide the same positive improvement required by the public
        # margin. A lower total energy alone can merely idealize a good
        # side chain toward a more common prior mode.
        consider = (gain > margin) | is_out
        if only_outliers:
            consider &= is_out
        if rebuild:
            consider = torch.ones_like(consider)
        jobs, rows = [], []
        Ic = I.detach().cpu().numpy()
        for row in torch.nonzero(consider, as_tuple=True)[0].tolist():
            pick = s_all[row].topk(min(top_k, K)).indices
            side_idx = Ic[row, 3:]
            proposals = torch.cat([X[I[row, 3:]][None], cand[row, pick]], 0)
            movable = getattr(energy, "movable", np.ones(T.n, bool))[side_idx]
            if not movable.any():
                continue
            side_idx = side_idx[movable]
            jobs.append((side_idx, proposals[:, torch.as_tensor(movable, device=energy.dev)]))
            rows.append(row)

        def decide(k, es, qs, data):
            # Priors alone do not justify moving a supported conformation.
            # A rare outlier may remain flagged rather than lose density.
            gains = data - data[0]
            threshold = -outlier_slack - 1e-6 if bool(is_out[rows[k]]) else margin
            valid = np.isfinite(es) & (es < es[0] - 1e-4) & (gains > threshold)
            if rebuild:                         # a just-built side chain: the best relaxed library pose
                valid = np.isfinite(es)
                valid[0] = False
            return qs[int(np.argmin(np.where(valid, es, np.inf)))] if valid.any() else None
        moved += many.run(X, jobs, decide, data=st is not None)
    return X, dict(moved=moved, tried=tried)


class _Many:
    """Residues decided one after another, each against the model as the ones before it left it, with the comparisons
    of all of them made at once (zonebatch.score_many) where no earlier decision can reach: jobs [(moving atoms,
    candidates)] are scored against X together; they are then decided in order, and a job whose zone an accepted move
    entered (an atom of a moved residue in it, or a moved atom now within its reach) is scored again against the
    model as it is then, with every other job still waiting. The decisions are those of scoring each job alone in
    order (score_rotamer_candidates; a MapSelf level, a zone energy on a GPU and CELERIS_ZONE_BATCH=0 still do that)."""

    def __init__(self, energy, level, w_map, relax_iters, **kw):
        self.energy, self.level, self.w_map, self.relax_iters, self.kw = energy, level, w_map, relax_iters, kw
        self.batched = ZONE_BATCH and getattr(level, "self_term", None) is None \
            and (ROTAMER_SHELL_ON_CPU or not gpu.is_gpu(energy.dev))
        self.zi = None

    def _score(self, X, jobs, tree, data):
        e = self.energy
        if self.batched and len(jobs):
            from . import zonebatch
            if self.zi is None:
                self.zi = zonebatch.ZoneIndex(e.T)
            try:
                return [r for k in range(0, len(jobs), ZONE_WAVE)
                        for r in zonebatch.score_many(e, X, self.level, jobs[k:k + ZONE_WAVE], self.w_map, self.relax_iters,
                                                      tree, zi=self.zi, **self.kw)]
            except (RuntimeError, ValueError):          # (as a zone alone: its own recovery decides)
                pass
        out = []
        for side, cand in jobs:
            r = score_rotamer_candidates(e, X, self.level, side, cand, self.w_map, self.relax_iters, tree, data=True, **self.kw) \
                if data or self.kw else score_rotamer_candidates(e, X, self.level, side, cand, self.w_map, self.relax_iters, tree)
            if len(r) == 2:                             # (the candidates' density, as the search without a MapSelf read it)
                es, qs = r
                zs = e.zs[torch.as_tensor(side, device=e.dev)]
                with torch.no_grad():
                    rho = self.level.rho(qs.reshape(-1, 3)).reshape(len(qs), -1)
                    r = (es, qs, ((rho * zs).sum(1) / zs.sum().clamp_min(1e-6)).cpu().numpy())
            out.append(r)
        return out

    def run(self, X, jobs, decide, data=False) -> int:
        """Decides jobs in order, X changed in place by the accepted ones: decide(k, energies, relaxed, density) -> the
        coordinates to take for job k's moving atoms, or None. A job is (moving atoms, candidates), or a function of X
        that makes them (candidates made from the coordinates: made again when the job is scored again; None: no job
        as the model is now, asked again at its turn). Returns the number accepted."""
        from scipy.spatial import cKDTree
        from .zonebatch import zone_residues
        T = self.energy.T
        extra = None if self.energy.extra is None else tuple(q.detach().cpu().numpy() for q in self.energy.extra[:2])
        res, reach, n, done, moved = {}, {}, len(jobs), 0, 0
        while done < n:
            xn = X.detach().cpu().numpy()
            tree = (cKDTree(xn), xn)
            todo = [k for k in range(done, n) if k not in res]
            made = [jobs[k](X) if callable(jobs[k]) else jobs[k] for k in todo]
            for k, job in zip(todo, made):
                if job is None:                         # (nothing to compare as the model is now: asked again at its turn)
                    res[k] = None
            todo, made = [k for k, job in zip(todo, made) if job is not None], [job for job in made if job is not None]
            for k, job, r in zip(todo, made, self._score(X, made, tree, data)):
                q = np.concatenate([xn[job[0]], job[1].detach().cpu().numpy().reshape(-1, 3)])
                c = q.mean(0)
                res[k] = (job, r)
                reach[k] = (q, c, float(np.sqrt(((q - c) ** 2).sum(1).max())), set(zone_residues(T, tree[0], q, job[0], extra).tolist()))
            while done < n and done in res:
                k = done
                if res[k] is None:
                    del res[k]
                    if jobs[k](X) is None:
                        done += 1
                        continue
                    break                               # (an earlier move made it a job: scored now)
                (side, cand), r = res.pop(k)
                reach.pop(k)
                take_ = decide(k, *r)
                done += 1
                if take_ is None:
                    continue
                X[torch.as_tensor(side, device=X.device)] = take_
                moved += 1
                # the later jobs this move can reach (its residue in their zone, or a moved atom now within their
                # zone's reach): scored again, against the model as it is then
                new = take_.detach().cpu().numpy().reshape(-1, 3).astype(np.float64)
                cn_, mres = new.mean(0), set(np.unique(T.atom_res[side]).tolist())
                rn = float(np.sqrt(((new - cn_) ** 2).sum(1).max()))
                for j in list(reach):
                    q, c, rq, zres = reach[j]
                    hit = bool(mres & zres)
                    if not hit and float(np.sqrt(((c - cn_) ** 2).sum())) <= rq + rn + ZONE_REACH_A + 1e-3:
                        hit = float(((q[:, None] - new[None]) ** 2).sum(-1).min()) <= (ZONE_REACH_A + 1e-3) ** 2
                    if hit:
                        del res[j], reach[j]
        return moved


BATCH_RELAX_FACTOR = 2      # rotamer_search_batched: L-BFGS iterations of a joint relaxation = this x relax_iters (one
                            # line search for every residue of a colour where rotamer_search gives each its own)


def rotamer_search_batched(energy: Energy, x, level, margin=0.25, outlier_slack=0.0, batch=128, w_map=None, top_k=2,
                           relax_iters=8, residues=None, rebuild=False, env_skip=None, max_move=1.0, log=None,
                           label="rotamers") -> tuple[torch.Tensor, dict]:
    """rotamer_search over many residues at once (a whole model on a GPU): the same shortlist and the same decision per
    residue, but the relaxed comparison is made for a set of residues in one optimisation. The residues to decide are
    coloured so that no two of a colour can touch (their side chains' reach from CA, + max_move, + the contact list's
    cutoff, apart): the zone energy of a colour is then the sum of its residues' own, each read by Energy.terms(groups=)
    - the terms of a residue's moving atoms, which rotamer_search's per-residue zone holds less its constant fixed-fixed
    contacts, so the same differences between poses. Each pose slot (the incumbent, then the shortlist's) is relaxed for
    the whole colour jointly (BATCH_RELAX_FACTOR x relax_iters L-BFGS iterations); a residue whose relaxation raised its
    own energy or moved an atom more than max_move keeps that pose unrelaxed (rotamer_search's rule). Colours run in
    turn on the coordinates the earlier ones left. Differences from rotamer_search: every shortlist is made from the
    coordinates at the start (rotamer_search makes each batch's after the earlier batches' moves), and the residues are
    decided in colour order, not residue-type order. A level with the model's own density (MapLevel.self_term) uses
    rotamer_search. Returns (coordinates, {moved, tried, colours, seconds})."""
    from scipy.spatial import cKDTree
    from . import progress
    from .modelzone import Sub
    from .restraints import present_geometry
    if getattr(level, "self_term", None) is not None:
        return rotamer_search(energy, x, level, margin=margin, outlier_slack=outlier_slack, batch=batch, w_map=w_map,
                              top_k=top_k, relax_iters=relax_iters, residues=residues, rebuild=rebuild, env_skip=env_skip)
    t0 = time.perf_counter()
    T = energy.T
    dev = energy.dev
    w_map = float(getattr(energy, "map_weight", 20.0) if w_map is None else w_map)
    X = torch.as_tensor(x, device=dev, dtype=torch.float32).clone()
    movable_all = getattr(energy, "movable", None)
    # 1 the shortlists, from the coordinates as they are
    ents, tried = [], 0
    for I, cand, s_all, gain, is_out in _rotamer_scan(energy, X, level, residues, env_skip, batch):
        B, K = s_all.shape
        tried += B
        consider = torch.ones_like(gain, dtype=torch.bool) if rebuild else ((gain > margin) | is_out)
        rows = torch.nonzero(consider, as_tuple=True)[0]
        if not len(rows):
            continue
        pick = s_all[rows].topk(min(top_k, K), dim=1).indices                       # (R, k)
        Ir = I[rows]
        props = torch.cat([X[Ir[:, 3:]][:, None], torch.gather(cand[rows], 1, pick[:, :, None, None].expand(
            -1, -1, cand.shape[2], 3))], 1)                                          # (R, 1 + k, S, 3)
        reach = (props - X[Ir[:, 1]][:, None, None]).norm(dim=-1).amax((1, 2)) + max_move
        Ir_h, reach_h, out_h = Ir.cpu().numpy(), reach.cpu().numpy(), is_out[rows].cpu().numpy()
        for j in range(len(rows)):
            side = Ir_h[j, 3:]
            mv = np.ones(len(side), bool) if movable_all is None else np.asarray(movable_all, bool)[side]
            if not mv.any():
                continue
            ents.append(dict(side=side[mv], props=props[j][:, torch.as_tensor(mv, device=dev)], out=bool(out_h[j]),
                             ca=int(Ir_h[j, 1]), reach=float(reach_h[j])))
    if not ents:
        return X, dict(moved=0, tried=tried, colours=0, seconds=round(time.perf_counter() - t0, 1))
    # 2 colours: no two residues of a colour within reach_a + reach_b + the zone's contact cutoff (+ riding H)
    skin = 2 * max_move + 0.5
    cut = energy.contact_cutoff + skin - energy.contact_skin + 2 * 1.1
    xn = X.detach().cpu().numpy()
    cpos = xn[[e["ca"] for e in ents]]
    reach = np.asarray([e["reach"] for e in ents])
    nb = cKDTree(cpos).query_ball_point(cpos, 2 * float(reach.max()) + cut)
    colour = np.full(len(ents), -1, np.int64)
    for i in range(len(ents)):
        j = np.asarray(nb[i], np.int64)
        j = j[colour[j] >= 0]
        j = j[np.linalg.norm(cpos[j] - cpos[i], axis=1) < reach[i] + reach[j] + cut]
        used = np.zeros(len(j) + 1, bool)
        cj = colour[j]
        used[cj[cj <= len(j)]] = True
        colour[i] = int(np.argmin(used))                                # the lowest colour no neighbour has
    n_col = int(colour.max()) + 1
    steps = progress.Steps(n_col, label, log=log, tag="[sidechains]", what="residue group") if log else None
    N = T.n + T.n_h
    excl = (T.excl // N, T.excl % N)
    zmean = float(energy.z.mean())
    geometry = present_geometry(energy.tt)
    moved = 0
    for ci in range(n_col):
        E_ = [ents[i] for i in np.flatnonzero(colour == ci)]
        G = len(E_)
        xn = X.detach().cpu().numpy()
        kd = cKDTree(xn)
        sides = np.concatenate([e["side"] for e in E_])
        pts = np.concatenate([xn[sides]] + [e["props"].reshape(-1, 3).detach().cpu().numpy() for e in E_])
        near = kd.query_ball_point(pts, 7.0)
        atoms = np.unique(np.concatenate([sides] + [np.asarray(a, np.int64) for a in near]))
        if energy.extra is not None:
            ei, ej = (q.detach().cpu().numpy() for q in energy.extra[:2])
            touching = np.isin(ei, sides) | np.isin(ej, sides)
            atoms = np.unique(np.r_[atoms, ei[touching], ej[touching]])
        L = np.flatnonzero(np.isin(T.atom_res, np.unique(T.atom_res[atoms])))
        s = Sub(T, L, sides, dev, excl, zmean, geometry=geometry)
        s.E.w = dict(energy.w)
        s.E.contact_cutoff += skin - s.E.contact_skin
        s.E.contact_skin = skin
        if energy.extra is not None:
            i_, j_, *values = (q.to(dev) for q in energy.extra)
            gi = torch.as_tensor(s.g2l, device=dev)
            ok = (gi[i_] >= 0) & (gi[j_] >= 0)
            s.E.extra = (gi[i_[ok]], gi[j_[ok]], *(v[ok] for v in values))
        base = X[torch.as_tensor(L, device=dev)].detach().clone()
        mv_ = s.mov_t                                                   # local moving atoms, L order
        mov_g = L[s.mov_l]                                              # their global indices
        where = np.full(T.n, -1, np.int64)
        where[mov_g] = np.arange(len(mov_g))
        pos = torch.as_tensor(np.concatenate([where[e["side"]] for e in E_]), device=dev)    # entries' atoms in v
        grp_v = torch.as_tensor(np.concatenate([np.full(len(e["side"]), g) for g, e in enumerate(E_)]), device=dev)
        gm = torch.full((len(mov_g),), -1, dtype=torch.long, device=dev).index_put((pos,), grp_v)   # group per moving atom
        g_loc = torch.full((len(L),), -1, dtype=torch.long, device=dev).index_put((mv_,), gm)
        zs_m = s.E.zs[mv_]
        zw = torch.zeros(G, device=dev).index_add(0, gm, zs_m).clamp_min(1e-6)
        P = max(e["props"].shape[0] for e in E_)
        n_p = torch.as_tensor([e["props"].shape[0] for e in E_], device=dev)

        def slot(k):
            return torch.cat([e["props"][min(k, e["props"].shape[0] - 1)] for e in E_])            # (atoms, 3)

        def per_group(v):
            """(G,) energies and densities of the groups with the moving atoms at v."""
            xl = base.index_put((mv_,), v)
            with torch.no_grad():
                te = s.E.terms(xl, groups=(g_loc, G))
                rho = zs_m * level.rho(v)
                dens = torch.zeros(G, device=dev).index_add(0, gm, rho)
                return sum(te.values()) - w_map * dens, dens / zw

        es = torch.full((G, P), float("inf"), device=dev)
        dd = torch.zeros(G, P, device=dev)
        qs = []
        for k in range(P):
            v0 = base[mv_].clone()
            v0[pos] = slot(k)
            v = v0
            if relax_iters and k > 0:
                s.E.check_contacts = True
                s.E.refresh(base.index_put((mv_,), v0))
                s.E.check_contacts = False
                e0, _ = per_group(v0)
                vv = v0.clone().requires_grad_(True)
                opt = torch.optim.LBFGS([vv], max_iter=BATCH_RELAX_FACTOR * relax_iters, history_size=8,
                                        line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    e = s.E.geom(base.index_put((mv_,), vv)) - w_map * (zs_m * level.rho(vv)).sum()
                    e.backward()
                    return e
                try:
                    opt.step(closure)
                    v = vv.detach()
                    e1, _ = per_group(v)
                    shift = torch.zeros(G, device=dev).scatter_reduce(0, gm, (v - v0).norm(dim=1), "amax")
                    bad = ~torch.isfinite(e1) | (e1 > e0) | (shift > max_move)
                    v = torch.where(bad[gm][:, None], v0, v)            # (a residue's relaxation refused: its pose as given)
                except (RuntimeError, ValueError):
                    v = v0
            s.E.check_contacts = True                                   # the scores on a list made at the kept coordinates
            s.E.refresh(base.index_put((mv_,), v))
            s.E.check_contacts = False
            e_k, d_k = per_group(v)
            ok = n_p > k
            es[:, k] = torch.where(ok, e_k, es[:, k])
            dd[:, k] = d_k
            qs.append(v[pos])
        es_h, dd_h = es.cpu().numpy(), dd.cpu().numpy()
        Q = torch.stack(qs)                                             # (P, atoms of the colour, 3)
        off = np.cumsum([0] + [len(e["side"]) for e in E_])
        take_rows, take_slot = [], []
        for g, e in enumerate(E_):
            es_g = es_h[g, :e["props"].shape[0]]
            gains = dd_h[g, :len(es_g)] - dd_h[g, 0]
            threshold = -outlier_slack - 1e-6 if e["out"] else margin
            valid = np.isfinite(es_g) & (es_g < es_g[0] - 1e-4) & (gains > threshold)
            if rebuild:
                valid = np.isfinite(es_g)
                valid[0] = False
            if valid.any():
                take_rows.append(np.arange(off[g], off[g + 1]))
                take_slot.append(np.full(off[g + 1] - off[g], int(np.argmin(np.where(valid, es_g, np.inf)))))
                moved += 1
        if take_rows:
            r_ = torch.as_tensor(np.concatenate(take_rows), device=dev)
            k_ = torch.as_tensor(np.concatenate(take_slot), device=dev)
            X[torch.as_tensor(sides, device=dev)[r_]] = Q[k_, r_]
        if steps is not None:
            steps(ci + 1)
    return X, dict(moved=moved, tried=tried, colours=n_col, seconds=round(time.perf_counter() - t0, 1))


# ------------------------------------------------------------------------------------------------- peptide flips
FLIPS = False            # refine_model's default (RefineModel jobs: setting peptide_flips, on from settings version 4):
                         # a peptide-flip search at the last level (after the rotamer search); alone on the low-passed
                         # ground truth 1 -> 105 of 193 flipped peptides restored (an earlier form of the search; FLIP_MIN_GAIN's numbers are current)
FLIP_MAX_RES = 4.0       # no flip search at maps coarser than this (A): the carbonyl O is not resolved there
FLIP_MIN_GAIN = 0.02     # a flip must also raise the two residues' density by this much (z, the atoms' mean). Ground
                         # truth, 10 flip + 10 deposited starts, 0 / 0.02 / 0.05: 118 / 112 / 99 of 193 restored, 3 / 3 /
                         # 3 peptides of the deposited models turned: a larger margin only loses flips
FLIP_SELECT = "rama"     # the peptides tried: "rama" (residue i or i+1 not Ramachandran-favoured), "all"
FLIP_MARGIN = 0.0        # a flip must lower the relaxed energy by more than this
FLIP_RELAX = 30          # L-BFGS iterations relaxing each of the two candidates (both residues' atoms move)


def peptide_flips(energy: Energy, x, level, w_map, select=None, margin=None, min_gain=None, relax_iters=None,
                  log=None) -> tuple[torch.Tensor, dict]:
    """Each chosen peptide (C, O of residue i and N of i + 1) turned 180 degrees about CA(i) - CA(i + 1), then the
    unchanged and the turned peptide each relaxed with residues i and i + 1 free and their surroundings fixed, and
    compared by the refinement's own objective (geometry, Ramachandran, rotamers, contacts, map): the flip is kept when
    it lowers that by more than `margin` and raises the two residues' density by more than `min_gain` (z, their atoms'
    mean: flat density at low resolution does not let the Ramachandran term flip peptides alone). cis peptides and
    peptides before a Pro are left alone. The shells are restrained with the refinement's present targets (the CDL's
    when it uses them)."""
    from scipy.spatial import cKDTree
    from .restraints import RAMA_FAVOURED, dihedral, rama_values
    select = FLIP_SELECT if select is None else select
    margin = FLIP_MARGIN if margin is None else margin
    min_gain = FLIP_MIN_GAIN if min_gain is None else min_gain
    relax_iters = FLIP_RELAX if relax_iters is None else relax_iters
    T, t = energy.T, energy.tt
    X = torch.as_tensor(x, device=energy.dev, dtype=torch.float32).clone()
    if not len(T.psi):
        return X, dict(tried=0, flipped=0)
    pct, _thr = rama_values(t, X)
    pct = pct.cpu().numpy()
    row_of = {int(r): j for j, r in enumerate(np.asarray(T.rama_res))}
    cand = []
    # every peptide link (T.omega rows: CA(i), C(i), N(i+1), CA(i+1)), a chain's first one too; trans only, and none before
    # a Pro (its ring holds N(i+1))
    for (ca_i, c_i, n_j, ca_j), cis in zip(np.asarray(T.omega).reshape(-1, 4), np.asarray(T.omega_cis, bool).reshape(-1)):
        ri, rj = int(T.atom_res[c_i]), int(T.atom_res[n_j])
        o_i = T.res_atoms[ri].get("O")
        if cis or o_i is None or ri == rj or str(T.res_name[rj]) == "PRO":
            continue
        pi = pct[row_of[ri]] if ri in row_of else 1.0
        pj = pct[row_of[rj]] if rj in row_of else 1.0
        if select == "rama" and min(pi, pj) >= RAMA_FAVOURED:
            continue
        cand.append((ri, rj, int(ca_i), int(c_i), int(o_i), int(n_j), int(ca_j)))
    tried, flipped, keys = 0, 0, []
    jobs, info = [], []
    for ri, rj, ca_i, c_i, o_i, n_j, ca_j in cand:
        move = np.unique(np.r_[list(T.res_atoms[ri].values()), list(T.res_atoms[rj].values())]).astype(np.int64)
        move = move[move < T.n]
        movable = getattr(energy, "movable", None)
        if movable is not None and not np.asarray(movable)[move].all():
            continue
        jobs.append(move)
        info.append((ri, ca_i, c_i, o_i, n_j, ca_j))

    def turned(k):
        """Peptide k as it is and turned, from the coordinates now (a peptide whose neighbour was flipped is scored
        again from what that left)."""
        def make(X):
            move, (ri, ca_i, c_i, o_i, n_j, ca_j) = jobs[k], info[k]
            with torch.no_grad():
                om = float(dihedral(X[[ca_i, c_i, n_j, ca_j]][None])[0]) * 180 / math.pi
                if abs(om) < 90:
                    return None                         # cis
                P = X[torch.as_tensor(move, device=X.device)]
                o, u = X[ca_i], F.normalize(X[ca_j] - X[ca_i], dim=0)
                Q = P.clone()
                sel = torch.as_tensor(np.isin(move, (c_i, o_i, n_j)), device=X.device)
                Q[sel] = _rot(P[sel], o, u, torch.full((int(sel.sum()),), math.pi, device=X.device))
            return move, torch.stack([P, Q])
        return make

    def decide(k, es, qs, data):
        nonlocal tried
        tried += 1
        if np.isfinite(es[:2]).all() and es[1] < es[0] - margin and data[1] - data[0] > min_gain:
            ri = info[k][0]
            ch, rs = T.model.chain[T.res_atoms[ri]["CA"]], T.model.resseq[T.res_atoms[ri]["CA"]]
            keys.append(f"{str(ch).strip()}:{str(rs).strip()}")
            return qs[1]
        return None
    many = _Many(energy, level, w_map, relax_iters, relax_first=True, max_move=1.5, reject_unrelaxed=True)
    flipped = many.run(X, [turned(k) for k in range(len(jobs))], decide, data=True)
    if log:
        log(f"[refine] peptide flips: {flipped} of {tried} tried ({len(cand)} candidates, {select})")
    return X, dict(tried=tried, flipped=flipped, candidates=len(cand), residues=keys[:200])


# ------------------------------------------------------------------------------------------------- ADP
SPLAT_SIGMAS = 0.0       # _splat's radius: this many sigmas of the widest Gaussian (B + b + b_add), >= 4.2 A; 0: 4.2 A
SPLAT_MAX_A = 9.0        # 3 sigmas (~7 A at B 300): TRPV1 CC_mask 0.7431 -> 0.7432, refine_adp's correlation 0.7528 -> 0.7556,
                         # 9 held-out pairs CC_mask -0.0002, Q 0.0000: the 4.2 A cut is not TRPV1's gap to Phenix (B_MAX is)


def _splat(x, B, a_t, b_t, shape, ap, origin, chunk=1500):
    """Five-Gaussian density of atoms x with per-atom B, differentiable in B: the model's map on a grid (z, y, x)."""
    nz, ny, nx = shape
    dev = x.device
    p = (x - origin) / ap
    b_add = 10 * ap * ap
    r_a = 4.2
    if SPLAT_SIGMAS > 0:          # the widest Gaussian's reach: 4.2 A cut B 300 atoms' density at ~1.5 sigma
        bt = float((B.detach().max() + b_t.max()).item()) + b_add if len(B) else 0.0
        r_a = min(SPLAT_MAX_A, max(4.2, SPLAT_SIGMAS * math.sqrt(bt / (8 * math.pi ** 2))))
    h = int(math.ceil(r_a / ap))
    o = torch.arange(-h, h + 1, device=dev)
    oz, oy, ox = torch.meshgrid(o, o, o, indexing="ij")
    offs = torch.stack([ox, oy, oz], -1).reshape(-1, 3)
    offs = offs[(offs.float() ** 2).sum(1) <= (h + 1) ** 2]
    vol = torch.zeros(nz * ny * nx, device=dev)
    size = torch.tensor([nx, ny, nz], device=dev)
    for i in range(0, len(p), chunk):
        pi = p[i:i + chunk]
        Bt = B[i:i + chunk, None] + b_t[i:i + chunk] + b_add
        A = a_t[i:i + chunk] * (4 * math.pi / Bt) ** 1.5
        K = 4 * math.pi ** 2 / Bt
        idx = torch.round(pi).long()[:, None] + offs[None]
        d2 = ((idx.float() - pi[:, None]) * ap).pow(2).sum(-1)
        val = (A[:, None] * torch.exp(-K[:, None] * d2[..., None])).sum(-1)
        ok = ((idx >= 0) & (idx < size)).all(-1)
        lin = (idx[..., 2] * ny + idx[..., 1]) * nx + idx[..., 0]
        vol = vol.index_add(0, lin[ok], val[ok])
    return vol.reshape(nz, ny, nx)


B_INIT = 60.0           # refine_adp's start, every residue (A^2)


def b_bound(T, B, b_max: float, log=print) -> dict:
    """How many residues sit at the B bound (mean B per residue >= B_NEAR x b_max): such residues add little to the
    model map, so CC_mask cannot show whether they fit. The summary's `b_bound`; the job warns above 5 %."""
    res = np.asarray(T.atom_res[:T.n])
    B = np.asarray(B, np.float64)[:T.n]
    if not len(res):
        return dict(b_max=b_max, residues_near_bound=0, share_near_bound=0.0, residues_above_300=0, b_median=None)
    _, inv = np.unique(res, return_inverse=True)
    res_b = np.bincount(inv, weights=B) / np.bincount(inv)
    near = int((res_b >= B_NEAR * b_max).sum())
    if near:
        log(f"[refine] {near} of {len(res_b)} residues ({100 * near / len(res_b):.1f} %) have B within "
            f"{100 * (1 - B_NEAR):.0f} % of the bound {b_max:g} A^2: weak or misplaced density there adds little to "
            "CC_mask - read Q and the per-residue scores")
    return dict(b_max=b_max, residues_near_bound=near, share_near_bound=round(near / len(res_b), 4),
                residues_above_300=int((res_b > 300).sum()), b_median=round(float(np.median(res_b)), 1))


def adp_bound(u, b_init: float = B_INIT, b_max: float | None = None):
    """refine_adp's B of its free variable u: log B = log b_init + u, bounded smoothly to B_MIN .. B_MAX, and exactly
    b_init at u = 0 (the logistic is centred so; it was centred at sqrt(B_MIN B_MAX), so every residue started at
    190 A^2 instead of 60)."""
    b_max = B_MAX if b_max is None else float(b_max)
    if b_init >= b_max:                             # a bound at or under the usual start (b_max 50 on a fine map): the
        b_init = 0.5 * (B_MIN + b_max)              # start is the middle of the range (q >= 1 has no logistic centre)
    q = (b_init - B_MIN) / (b_max - B_MIN)
    c = math.log(b_init) - math.log(q / (1 - q)) / 1.2
    return B_MIN + (b_max - B_MIN) * torch.sigmoid((math.log(b_init) + u - c) * 1.2)


def adp_edges(T, dev):
    """Residue smoothing edges from actual covalent links, never file adjacency."""
    b = np.asarray(getattr(T, "bonds", np.empty((0, 2), int))).reshape(-1, 2)
    ar = np.asarray(T.atom_res)
    e = np.sort(ar[b], axis=1)
    e = np.unique(e[e[:, 0] != e[:, 1]], axis=0)
    return torch.as_tensor(e, dtype=torch.long, device=dev)


def adp_observed(v, apix, res):
    """Observed map with the same sampling blur as _splat, and fit band."""
    shape, dev = v.shape, v.device
    kz, ky = torch.fft.fftfreq(shape[0], apix, device=dev), torch.fft.fftfreq(shape[1], apix, device=dev)
    kx = torch.fft.rfftfreq(shape[2], apix, device=dev)
    k2 = kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
    band = (k2 <= 1 / res ** 2).to(v.dtype) if res > 0 else torch.ones_like(k2)
    observed = torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-10 * apix ** 2 * k2 / 4) * band, s=shape)
    return observed, band


ADP_SHELLS = ("flat", "whiten", "fsc")


def adp_shell_weights(observed, band, apix, how, model=None):
    """Fourier-shell weights of the B fit inside its band: (observed, band) with both multiplied by them (refine_adp
    filters the model's density by the returned band, so the map and the model carry the same weights). flat: none (the
    correlation is dominated by the strong low-resolution shells); whiten: 1 / the map's rms amplitude in the shell, so
    every shell up to the resolution counts alike; fsc: that x sqrt(FSC) of the starting model's density (model, same
    grid) against the map, clipped at 0 - shells where model and map do not agree count less. Shell 0 gets weight 0."""
    if how in ("", "flat", None):
        return observed, band
    if how not in ADP_SHELLS:
        raise ValueError(f"adp_shells {how!r}: one of {', '.join(ADP_SHELLS)}")
    shape, dev = observed.shape, observed.device
    kz, ky = torch.fft.fftfreq(shape[0], apix, device=dev), torch.fft.fftfreq(shape[1], apix, device=dev)
    kx = torch.fft.rfftfreq(shape[2], apix, device=dev)
    k = torch.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2)
    sh = torch.round(k * max(shape) * apix).long()
    n = int(sh.max()) + 1
    f = torch.fft.rfftn(observed)
    inb = (band > 0).reshape(-1)
    shf = sh.reshape(-1)[inb]
    wd = gpu.wide(dev)                      # (float32 on MPS)
    p_obs = torch.zeros(n, device=dev, dtype=wd).index_add_(0, shf, (f.abs() ** 2).reshape(-1)[inb].to(wd))
    cnt = torch.zeros(n, device=dev, dtype=wd).index_add_(0, shf, torch.ones_like(shf, dtype=wd))
    w = torch.where(cnt > 0, 1.0 / torch.sqrt(p_obs / cnt.clamp_min(1) + 1e-30), torch.zeros_like(p_obs))
    if how == "fsc":
        if model is None:
            raise ValueError("adp_shells fsc needs the starting model's density")
        g = torch.fft.rfftn(model)
        num = torch.zeros(n, device=dev, dtype=wd).index_add_(0, shf, (f * g.conj()).real.reshape(-1)[inb].to(wd))
        p_mod = torch.zeros(n, device=dev, dtype=wd).index_add_(0, shf, (g.abs() ** 2).reshape(-1)[inb].to(wd))
        fsc = num / (torch.sqrt(p_obs) * torch.sqrt(p_mod) + 1e-30)
        w = w * torch.sqrt(fsc.clamp_min(0.0))
    w[0] = 0.0
    wv = w.to(band.dtype)[sh] * band
    return torch.fft.irfftn(f * wv, s=shape), wv


MAIN_CHAIN = ("N", "CA", "C", "O", "OXT")


def adp_pairs(T, x, cutoff=5.0, width=2.5):
    """Atom pairs whose B is pulled together: covalently bonded and spatial neighbours within `cutoff` A, main-chain with
    main-chain and side-chain with side-chain only (a side chain's B is kept apart from the backbone's), weight
    exp(-(d / width)^2) by distance. Returns (i, j, w) arrays."""
    from scipy.spatial import cKDTree
    n = len(x)
    x = np.asarray(x, np.float64)
    nm = getattr(T, "names", None)
    mc = np.isin(np.char.strip(np.asarray(nm[:n]).astype(str)), MAIN_CHAIN) if nm is not None else np.ones(n, bool)
    pr = cKDTree(x).query_pairs(cutoff, output_type="ndarray")
    if not len(pr):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    same_res = np.asarray(T.atom_res)[pr[:, 0]] == np.asarray(T.atom_res)[pr[:, 1]]
    keep = (mc[pr[:, 0]] == mc[pr[:, 1]]) & ~(same_res & (np.linalg.norm(x[pr[:, 0]] - x[pr[:, 1]], axis=1) > 3.0))
    pr = pr[keep]
    d = np.linalg.norm(x[pr[:, 0]] - x[pr[:, 1]], axis=1)
    return pr[:, 0], pr[:, 1], np.exp(-(d / width) ** 2)


def adp_groups(T, length):
    """Residue ranges of `length` consecutive residues of one chain (a group's B is shared, each residue deviates a little):
    the group number of every residue of the Topology."""
    ar = np.asarray(T.atom_res)[:getattr(T, "n", len(T.atom_res))]
    first = np.unique(ar, return_index=True)[1]
    mdl = getattr(T, "model", None)
    ch = np.asarray(mdl.chain).astype(str)[first] if mdl is not None else np.zeros(len(first), str)
    g = np.zeros(len(first), int)
    gi, k = 0, 0
    for i in range(len(first)):
        if i and (ch[i] != ch[i - 1] or k >= length):
            gi += 1
            k = 0
        g[i] = gi
        k += 1
    return g


def adp_report(T, B) -> dict:
    """B sanity for the summary: the atoms' B against their residue's mean B and the B range inside residues."""
    ar = np.asarray(T.atom_res)[:getattr(T, "n", len(T.atom_res))]
    B = np.asarray(B, np.float64)[:len(ar)]
    _, inv = np.unique(ar, return_inverse=True)
    mean = np.bincount(inv, weights=B) / np.bincount(inv)
    dev = np.abs(np.log(B / mean[inv]))
    hi = np.full(len(mean), -np.inf)
    lo = np.full(len(mean), np.inf)
    np.maximum.at(hi, inv, B)
    np.minimum.at(lo, inv, B)
    rng = hi / lo
    return dict(atom_dev_median=round(float(np.median(dev)), 3), atom_dev_p95=round(float(np.percentile(dev, 95)), 3),
                residue_range_ratio_median=round(float(np.median(rng)), 2), residue_range_ratio_p95=round(float(np.percentile(rng, 95)), 2),
                residues_range_above_3=int((rng > 3).sum()), b_min=round(float(B.min()), 1), b_max_used=round(float(B.max()), 1))


def check_adp(s, who: str = "Refine model in map") -> None:
    """The B settings' refusals, at make: a value refine_adp would silently not use, a bound it cannot fit under."""
    atom = float(getattr(s, "adp_atom", 0.0) or 0.0)
    nb, slope, fold = (float(getattr(s, k, 0.0) or 0.0) for k in ("adp_neighbour", "adp_slope", "adp_dev_fold"))
    if not float(getattr(s, "b_max", B_MAX)) > B_MIN:
        raise ValueError(f"{who}: b_max {getattr(s, 'b_max', B_MAX)!r} - the B factors' upper bound (A^2), above their lower "
                         f"bound of {B_MIN:g}")
    if atom < 0 or nb < 0 or int(getattr(s, "adp_group", 0) or 0) < 0 or float(getattr(s, "adp_group_pen", 30.0)) < 0:
        raise ValueError(f"{who}: adp_atom, adp_neighbour, adp_group and adp_group_pen are 0 (off) or more")
    if fold and fold <= 1:
        raise ValueError(f"{who}: adp_dev_fold {fold:g} - a factor above 1 (1.5: an atom's B within 1.5 times its residue's), "
                         "or 0 for no limit")
    if str(getattr(s, "adp_shells", "flat") or "flat") not in ADP_SHELLS:
        raise ValueError(f"{who}: adp_shells is one of {', '.join(ADP_SHELLS)}")
    if atom == 0 and (nb or slope or fold):
        raise ValueError(f"{who}: adp_neighbour, adp_slope and adp_dev_fold act on the B per atom: set adp_atom above 0, or "
                         "leave them at 0")


def adp_opts_of(s) -> dict:
    """refine_adp's options from a job's settings."""
    return dict(neighbour=getattr(s, "adp_neighbour", 0.0), group=getattr(s, "adp_group", 0), group_pen=getattr(s, "adp_group_pen", 30.0),
                slope=getattr(s, "adp_slope", 0.0), dev_fold=getattr(s, "adp_dev_fold", 0.0),
                shells=getattr(s, "adp_shells", "flat"))


ADP_ATOM = 0.0       # per-atom B on top of the residue's: weight of the penalty on the atoms' log-B deviations from their residue's (0: one B per residue)


def refine_adp(T, x, v, apix, origin, dev, res=0.0, iters=30, smooth=0.05, log=print, b_max=None, atom=None, opts=None, report=None) -> np.ndarray:
    """One B per residue, B_MIN <= B <= B_MAX, covalently linked residues smoothed in log B, maximising the correlation with the map
    within 2.5 A of the atoms (cropped to the model), both low-passed at res when given. Returns B per atom of the Topology,
    on the map's scale: _splat widens every atom by b_add = 10 apix^2 (sampling), so the map is blurred by the same
    exp(-b_add s^2 / 4) before the fit - without it the B written was low by b_add (10 A^2 at 1 A/px, 22.5 at 1.5;
    checked on a model of known B).
    opts (all off by default): neighbour = weight of the pull of bonded / spatial neighbours' atom B together (adp_pairs);
    group = residues per group B (adp_groups) with group_pen the penalty on a residue's deviation from its group's; slope =
    the atom penalty x (res / 3 A)^slope (stronger at lower resolution); dev_fold = the largest factor between an atom's B
    and its residue's; shells = the Fourier-shell weights of the fit (adp_shell_weights: flat, whiten, fsc)."""
    from . import modelval as mv
    opts = opts or {}
    xd = torch.as_tensor(np.asarray(x), device=dev, dtype=torch.float32)
    o0 = torch.as_tensor(np.asarray(origin, np.float32), device=dev)
    V0 = torch.as_tensor(np.asarray(v), device=dev, dtype=torch.float32)
    lo = torch.floor((xd.min(0).values - 8.0 - o0) / apix).long().clamp_min(0)
    nz0, ny0, nx0 = V0.shape
    hi = torch.min(torch.ceil((xd.max(0).values + 8.0 - o0) / apix).long(), torch.tensor([nx0, ny0, nz0], device=dev))
    V = V0[int(lo[2]):int(hi[2]), int(lo[1]):int(hi[1]), int(lo[0]):int(hi[0])]
    del V0
    origin_c = o0 + lo.to(o0.dtype) * apix
    shape = V.shape
    a, bb = mv._coeffs(np.asarray(T.el))
    occ = np.asarray(T.model.occ) if getattr(T, "model", None) is not None else np.ones(len(x))
    a_t, b_t = torch.as_tensor(a * occ[:, None], device=dev, dtype=torch.float32), torch.as_tensor(bb, device=dev, dtype=torch.float32)
    V, band = adp_observed(V, apix, res)
    shells = str(opts.get("shells", "flat") or "flat")
    if shells != "flat":                    # the starting model's density (B_INIT everywhere) for the fsc weights
        with torch.no_grad():
            y0 = _splat(xd, torch.full((len(xd),), B_INIT, device=dev), a_t, b_t, shape, apix, origin_c) \
                if shells == "fsc" else None
        V, band = adp_shell_weights(V, band, apix, shells, model=y0)
        del y0
    edges = adp_edges(T, dev)
    with torch.no_grad():
        p = (xd - origin_c) / apix
        ij = torch.round(p).long()
        size = torch.tensor([shape[2], shape[1], shape[0]], device=dev)
        ok = ((ij >= 0) & (ij < size)).all(1)
        M = torch.zeros(shape, device=dev)
        M[ij[ok, 2], ij[ok, 1], ij[ok, 0]] = 1
        r = int(math.ceil(2.5 / apix))
        M = F.max_pool3d(M[None, None], 2 * r + 1, 1, r)[0, 0] > 0
        Vm = V[M]
        Vm = Vm - Vm.mean()
    res_of = torch.as_tensor(T.atom_res, device=dev)
    nres = int(res_of.max()) + 1
    u = torch.full((nres,), 0.0, device=dev, requires_grad=True)     # B = adp_bound(u): B_INIT at u = 0
    atom = ADP_ATOM if atom is None else float(atom)
    slope = float(opts.get("slope", 0.0) or 0.0)
    if atom > 0 and slope and res > 0:
        atom = atom * (res / 3.0) ** slope
    nb_w = float(opts.get("neighbour", 0.0) or 0.0)
    glen = int(opts.get("group", 0) or 0)
    gpen = float(opts.get("group_pen", 30.0))
    dev_fold = float(opts.get("dev_fold", 0.0) or 0.0)
    d = torch.zeros(len(res_of), device=dev, requires_grad=atom > 0)   # per-atom deviation of log B from the residue's
    pi = None
    if atom > 0 and nb_w > 0:
        i_, j_, w_ = adp_pairs(T, x)
        if len(i_):
            pi = (torch.as_tensor(i_, device=dev), torch.as_tensor(j_, device=dev), torch.as_tensor(w_, device=dev, dtype=torch.float32))
    gres = None
    if glen > 0:
        gres = torch.as_tensor(adp_groups(T, glen), device=dev)
        if len(gres) != nres:
            raise ValueError("group B needs consecutive residue numbers in the topology")
        ug = torch.zeros(int(gres.max()) + 1, device=dev, requires_grad=True)
        ue = torch.zeros(nres, device=dev, requires_grad=True)

    def u_res():
        return ug[gres] + ue if gres is not None else u

    def B_of(u_):
        return adp_bound(u_, b_max=b_max)

    def d_of():
        if dev_fold > 1:
            c = math.log(dev_fold)
            return c * torch.tanh(d / c)
        return d

    def B_atoms():
        if atom > 0:
            return adp_bound(u_res()[res_of] + d_of(), b_max=b_max)
        return B_of(u_res())[res_of]
    params = ([ug, ue] if gres is not None else [u]) + ([d] if atom > 0 else [])
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters * (3 if atom > 0 else 1), history_size=20, line_search_fn="strong_wolfe")

    def cc():
        y = _splat(xd, B_atoms(), a_t, b_t, shape, apix, origin_c)
        if band is not None:
            y = torch.fft.irfftn(torch.fft.rfftn(y) * band, s=shape)
        y = y[M]
        y = y - y.mean()
        return (y * Vm).sum() / (y.norm() * Vm.norm() + 1e-9)

    def closure():
        opt.zero_grad()
        lb = -cc() * 1000
        if len(edges):
            log_b = B_of(u_res()).log()
            lb = lb + smooth * ((log_b[edges[:, 0]] - log_b[edges[:, 1]]) ** 2).mean()
        if gres is not None:
            lb = lb + gpen * (ue ** 2).mean()
        if atom > 0:
            lb = lb + atom * (d_of() ** 2).mean()
        if pi is not None:
            la = B_atoms().log()
            lb = lb + nb_w * (pi[2] * (la[pi[0]] - la[pi[1]]) ** 2).sum() / pi[2].sum()
        lb.backward()
        return lb
    c0 = float(cc().detach())
    opt.step(closure)
    c1 = float(cc().detach())
    B = B_atoms().detach().cpu().numpy()
    log(f"[adp] correlation in the model mask {c0:.4f} -> {c1:.4f}; B {B.min():.1f} .. {B.max():.1f} (mean {B.mean():.1f})")
    if report is not None:
        report.update(adp_report(T, B))
    return B


# ------------------------------------------------------------------------------------------------- whole model
WEIGHT_CONTINUOUS = True             # _pick_weight: the weight continuous in the trials' numbers (False: the best trial
                                     # itself - a threshold on the minimised coordinates, so the last bit of a GPU sum
                                     # moved a level's weight by a whole grid step: 3J5P 20 or 28, 5VY5 28 or 20 from one
                                     # run to the next on unchanged code)
WEIGHT_BAND = 0.01                   # a trial that keeps its rms limits by less than this margin (in the limits' units:
                                     # 0.007 deg of a 0.7 deg angle limit, 0.0001 A of a 0.01 A bond limit) counts in
                                     # part, from fully at this margin to not at all on the limit: the weight moves
                                     # between that trial and the one below in proportion. Elsewhere the weight is the
                                     # best trial's, as before; it is never above it. Trial margins differ from one run
                                     # to the next by 0.002 (median; 90th percentile 0.011) on the development panel.
                                     # A band on both sides of the limit (0.02) and interpolating every level to where
                                     # the trials meet the limits raised weights and angles where a trial sat just over
                                     # a limit in every run (records/benchmarks/refinemodel-weight-continuous.md)


def _trial_excess(g, base, targets):
    """A weight trial's excess over each geometry limit, in that limit's unit (> 0: exceeded). The limits are relative
    to the smallest weight's result: a target that even the smallest weight misses after these few iterations is not
    the weight's doing."""
    tb, ta = targets["bond"], targets["angle"]
    return ((g["bond_rmsd"] - max(tb, base["bond_rmsd"] * 1.1)) / tb,
            (g["angle_rmsd"] - max(ta, base["angle_rmsd"] * 1.05)) / ta,
            (base["rama_favoured_pct"] - g["rama_favoured_pct"] - targets["rama_loss"]) / 1.0,
            (g["rama_outliers_pct"] - base["rama_outliers_pct"] - 0.2) / 0.5,
            (g["contact_score_riding"] - base["contact_score_riding"] - 2.0) / 5.0,
            (g["rotamer_outliers_pct"] - base["rotamer_outliers_pct"] - 1.0) / 3.0)


def _soft_largest(u, m, counts=None, band=None, reach=None):
    """u: the trials' log weights (ascending), m: their margins on the rms limits (the larger excess of bonds and angles;
    <= 0: kept), counts: their margins on the count limits (Ramachandran, rotamers, contacts; > 0: a trial out). The
    log weight of the largest trial within the limits, with a trial counted in part when it keeps its rms limits by
    less than `band` (share 1 at -band, 0 at the limit and over it, linear between): u[0] + the sum over intervals of
    the interval's length x the largest share of a trial above it. Equal to the largest trial within the limits when
    no rms margin is in (-band, 0); never above it; continuous in the rms numbers (one crossing its limit moves the
    result by a share of one interval, not a whole one). The counts move by whole residues, so they stay a step: a
    trial over one is out."""
    band = WEIGHT_BAND if band is None else band
    m = np.asarray(m, np.float64)
    f = np.where(np.isfinite(m), np.clip(-m / band, 0.0, 1.0), 0.0)   # a trial without finite numbers is out
    if counts is not None:
        c = np.asarray(counts, np.float64)
        f = np.where(np.isfinite(c) & (c <= 0), f, 0.0)
    if reach is not None:                                      # (a trial's share scaled by how far the window reaches it)
        f = f * np.asarray(reach, np.float64)
    above = np.maximum.accumulate(f[::-1])[::-1]               # above[j] = the largest share among trials j ..
    return float(u[0] + np.sum(np.diff(u) * above[1:]))


def _fit_peak(u, rho, ok):
    """The log weight at which a free map's fit peaks among the trials within the limits (ok), as the discrete rule takes it:
    +inf when the largest of them fits best (the weight is then the limits'), else that best trial's log weight - never
    above the discrete rule's choice. No trial within the limits: +inf (the limits decide)."""
    idx = [i for i in range(len(rho)) if ok[i] and np.isfinite(rho[i])]
    if not idx:
        return math.inf
    j = max(idx, key=lambda i: rho[i])
    return math.inf if j == idx[-1] else float(u[j])


def _between(u, gs, t):
    """The trials' geometry numbers (dicts gs at log weights u) linear in log weight at t (the end trials' outside)."""
    i = int(np.clip(np.searchsorted(u, t) - 1, 0, len(u) - 2)) if len(u) > 1 else 0
    if len(u) == 1 or t <= u[0]:
        return dict(gs[0]) if t <= u[0] else dict(gs[-1])
    if t >= u[-1]:
        return dict(gs[-1])
    f = (t - u[i]) / (u[i + 1] - u[i])
    return {k: (1 - f) * float(v) + f * float(gs[i + 1][k]) if isinstance(v, (int, float, np.floating)) else v for k, v in gs[i].items()}


def _near_grid(last_w):
    """The trials of a later blur level around the last level's weight last_w, and their window (lo, hi). Continuous
    (WEIGHT_CONTINUOUS): lo = 0.5 last_w itself - the discrete rule's lowest trial, so the limits are relative to the same
    trial in both rules - then the points of a fixed ladder (LADDER_BASE x LADDER_STEP^i) above lo up to the last below one
    ladder step past hi = 2 last_w; _pick_weight weighs a trial past hi down to nothing over that step. Only lo moves
    with last_w, so a ladder point enters or leaves at lo with an interval of length zero and the weight is continuous in
    last_w. (On a grid that moves with last_w, the largest trial within the limits is a sawtooth of last_w: 3J5P's last
    level took 20 or 24.5 as the level before took 20 or 17.5.) Otherwise last_w x NEAR, no window."""
    if not WEIGHT_CONTINUOUS or not (math.isfinite(last_w) and NEAR[0] * last_w > 0 and math.isfinite(LADDER_STEP * NEAR[-1] * last_w)):
        return tuple(last_w * f for f in NEAR), None
    lo, hi = NEAR[0] * last_w, NEAR[-1] * last_w
    h, u0 = math.log(LADDER_STEP), math.log(LADDER_BASE)
    i_lo = math.floor((math.log(lo) - u0) / h + 1e-9) + 1
    i_hi = math.ceil((math.log(hi) + h - u0) / h - 1e-9) - 1
    pts = [float(LADDER_BASE * LADDER_STEP ** i) for i in range(i_lo, i_hi + 1)]
    return (float(lo),) + tuple(p for p in pts if p > lo * (1 + 1e-9)), (lo, hi)


def _best_trial(grid, ws, rhos, gs, ys, opts, targets, energy, rows=True):
    """The discrete rule on collected trials (ascending ws, the grid's own values): limits relative to the first trial, the
    least violation, among equal ones the best map fit; energy.weight_checkpoint = that trial. Returns (best, trace,
    violations); with rows=False no trace rows."""
    best, best_v, best_rho, trace, base, vs = grid[0], 1e18, -math.inf, [], None, []
    for w, rho, g, y, o in zip(ws, rhos, gs, ys, opts):
        base = base or g
        # a target that even the smallest weight misses after these few iterations is not the weight's doing
        v = sum(max(0.0, e) for e in _trial_excess(g, base, targets))   # (one formula with the continuous rule's)
        vs.append(v)
        if rows:
            trace.append(dict(w=w, map=round(rho, 3), bond=round(g["bond_rmsd"], 4), angle=round(g["angle_rmsd"], 2), rama_fav=round(g["rama_favoured_pct"], 1),
                              rama_out=round(g["rama_outliers_pct"], 2), rot_out=round(g["rotamer_outliers_pct"], 2),
                              clash=round(g["contact_score_riding"], 1), violation=round(v, 3)))
        if v < best_v - 1e-9 or (abs(v - best_v) <= 1e-9 and rho > best_rho):
            best, best_v, best_rho = w, v, rho
            energy.weight_checkpoint = (y.clone(), w, g, o)
    return best, trace, vs


def _finite_trial(g, rho):
    return math.isfinite(rho) and all(math.isfinite(float(v)) for v in g.values() if isinstance(v, (int, float, np.floating)))


def _pick_weight(energy, x, level, grid, targets, iters, start, log, window=None):
    """The level's map weight from short whole-model trials at the grid's weights. Each trial's geometry is compared with
    limits relative to the smallest weight's result (_trial_excess). The best trial is the best map fit among those
    meeting the limits (if none, the least violation); the map refined against fits better at every larger weight, so
    that is the largest trial within the limits (_best_trial, the discrete rule; WEIGHT_CONTINUOUS off: exactly that).
    Continuous: a trial keeping its rms limits by less than WEIGHT_BAND counts in part (_soft_largest), so a tiny change
    of the trials' numbers moves the weight by a tiny amount; with a free map, no further than its best fit among the
    trials within the limits (_fit_peak); never above the discrete rule's choice on the same trials. window (lo, hi;
    _near_grid, whose lowest trial is lo): a trial past hi counts less over one ladder step. A trial with a non-finite
    number is out (the limits are then relative to the lowest finite trial, the discrete rule's choice taken among the finite
    trials). energy.weight_checkpoint = (coordinates, weight, geometry, optimisation) of the largest trial within the
    limits at or below the chosen weight, as the level's fallback (always set); the geometry check after the level's
    refinement takes its limits from that trial's own geometry, as the discrete rule does from its chosen trial's - so the
    fallback always passes its own check. A grid with a weight <= 0 takes the discrete rule."""
    for k in ("weight_checkpoint", "weight_reference"):
        if hasattr(energy, k):
            delattr(energy, k)
    energy.weight_choice = None
    gw, ws, rhos, gs, ys, opts = [], [], [], [], [], []
    w_grid = energy.w.get("rotamer_grid", 0.0)
    for w in sorted(grid):
        energy.w["rotamer_grid"] = 0.0      # the rotamer-outlier term stays out of the trials: with it the smallest
                                            # weight's few outliers made the others' count a loss (weight 5, 11 development
                                            # entries: 2 fell from 19.6 to 14; full-map Q -0.0018 median, without: -0.0006)
        try:
            y = lbfgs(energy, x, level, w, iters)
        finally:
            energy.w["rotamer_grid"] = w_grid
        g = validate_geostd(energy.tt, y) if TRIAL_GEOSTD else validate_fast(energy.tt, y)
        with torch.no_grad():
            rho = float(map_objective(level, energy.zs, y)) / max(1, len(y))
            free = getattr(level, "free", None)     # cross-validated: rank by the map the refinement does not see
            if free is not None:
                rho = float((energy.zs * free.rho(y)).sum()) / max(1, len(y))
        gw.append(w), ws.append(float(w)), rhos.append(rho), gs.append(g), ys.append(y), opts.append(dict(energy.last_optimization))
    fin = [_finite_trial(g, r) for g, r in zip(gs, rhos)]
    if not WEIGHT_CONTINUOUS or len(ws) < 2 or not any(fin) or min(ws) <= 0:
        best, trace, _v = _best_trial(grid, gw, rhos, gs, ys, opts, targets, energy)
        if not hasattr(energy, "weight_checkpoint"):          # (every violation infinite: the lowest trial)
            energy.weight_checkpoint = (ys[0].clone(), gw[0], gs[0], opts[0])
        return best, trace
    f_idx = [i for i in range(len(ws)) if fin[i]]
    # the discrete rule among the finite trials: the cap (never above it); also its trial is the fallback if nothing else
    best, _t, _v = _best_trial([ws[f_idx[0]]], [ws[i] for i in f_idx], [rhos[i] for i in f_idx], [gs[i] for i in f_idx],
                               [ys[i] for i in f_idx], [opts[i] for i in f_idx], targets, energy, rows=False)
    base, inf = gs[f_idx[0]], math.inf
    u = np.log(ws)
    ms, mcs, trace = [], [], []
    for i, (w, rho, g) in enumerate(zip(ws, rhos, gs)):
        if fin[i]:
            ex = _trial_excess(g, base, targets)
            v, m, mc = sum(max(0.0, e) for e in ex), max(ex[:2]), max(ex[2:])
        else:
            v, m, mc = inf, inf, inf
        ms.append(m), mcs.append(mc)
        r = lambda q, n: round(float(q), n) if math.isfinite(float(q)) else None
        trace.append(dict(w=w, map=r(rho, 3), bond=r(g["bond_rmsd"], 4), angle=r(g["angle_rmsd"], 2), rama_fav=r(g["rama_favoured_pct"], 1),
                          rama_out=r(g["rama_outliers_pct"], 2), rot_out=r(g["rotamer_outliers_pct"], 2), clash=r(g["contact_score_riding"], 1),
                          violation=r(v, 3), margin=r(m, 4), counts=r(mc, 4)))
    reach = None
    if window is not None:                          # a trial past the window's top counts less, to nothing one step on
        reach = np.clip((math.log(window[1]) + math.log(LADDER_STEP) - u) / math.log(LADDER_STEP), 0.0, 1.0)
    t_lim = _soft_largest(u, ms, mcs, reach=reach)
    feasible = [ms[i] <= 0 and mcs[i] <= 0 for i in range(len(ws))]
    # the fit to the map refined against rose with the weight in every trial set of the development panel (87 of 87);
    # a free map's fit may peak inside the range: the best free fit among the trials within the limits, as before
    t_peak = _fit_peak(u, np.asarray(rhos), feasible) if getattr(level, "free", None) is not None else inf
    t = min(t_lim, t_peak, math.log(best))
    # not below the window's floor nor the lowest finite trial (the limits' reference, within them by construction)
    t = max(float(u[f_idx[0]]) if window is None else max(float(u[f_idx[0]]), math.log(window[0])), t)
    j = int(np.argmin(np.abs(u - t)))
    w = ws[j] if abs(float(u[j]) - t) <= 1e-9 else float(math.exp(t))     # on a trial: that trial's weight itself
    ok = [i for i in f_idx if feasible[i] and ws[i] <= w * (1 + 1e-9)]
    k = ok[-1] if ok else f_idx[0]
    # the fallback: that trial's own coordinates, weight, geometry and optimisation; its geometry is also the reference of
    # the level's geometry check (refine_model), as the discrete rule's chosen trial's is. (Blends of the trials around the
    # weight jump when a trial crosses its limit and can fail the fallback's own check: not used.)
    energy.weight_checkpoint = (ys[k].clone(), ws[k], gs[k], opts[k])
    energy.weight_choice = dict(limits=round(math.exp(t_lim), 3), fit_peak=None if math.isinf(t_peak) else round(math.exp(t_peak), 3),
                                old_rule=round(float(best), 3), in_band=int(sum(-WEIGHT_BAND < q <= 0 and c <= 0 for q, c in zip(ms, mcs))))
    return w, trace


def _untether(energy):
    """Waters and ions untethered for a stage that may move them with their domain (the morph, the global fit, the
    prior's rigid stage: morphfit._attach): its own minimisations (joins, shift-field cycles) pulled them back toward
    their input places. Returns the tether to give back (_retether; restore it in a finally)."""
    saved, energy.x_tether = energy.x_tether, None
    return saved


def _retether(energy, T, x_before, x, saved, moved: bool):
    """After such a stage: when it ran (moved) and moved the waters and ions (from x_before), tethered where they are
    now (tethered to their input places, every later minimisation pulled them back to where the domain had been);
    else the tether as it was (a stage that accepted no move changes nothing)."""
    energy.x_tether = saved
    if not moved or saved is None or not len(T.tether):
        return
    idx = torch.as_tensor(T.tether, device=x.device)
    if float((x[idx] - x_before[idx]).abs().max()) > 1e-4:
        energy.x_tether = x[idx].detach().clone()


def _repeatable(fn):
    """fn run with the GPU's sums in a fixed order (gpu.repeatable): the same input gives the same output from one run
    to the next on one machine."""
    import functools

    @functools.wraps(fn)
    def run(*a, **k):
        with gpu.repeatable():
            return fn(*a, **k)
    return run


@_repeatable
def refine_model(model, map, apix, resolution, origin_a=(0.0, 0.0, 0.0), levels=None, map_weight=None, weights=None,
                 reference=None, w_reference=0.0, rotamers=True, adp=True, iters=100, trial_iters=25, weight_grid=WEIGHT_GRID,
                 targets=None, no_library=(), morph="off", morph_res=0.0, morph_domains="auto", device=None, log=print,
                 extra=None, cdl=None, flips=None, b_max=None, final_blur=None, free_map=None, disulfides="auto",
                 prior=None, global_fit=None, on_level=None, adp_atom=None, ncs=None, adp_opts=None) -> dict:
    """Refine `model` (a modelval.Model or a file) against `map` ((z, y, x) array, apix A/px, voxel = (x - origin_a) / apix) at
    `resolution` A. levels: blur resolutions (default 2r, 1.4r, r); map_weight: fixed instead of the whole-model trials;
    weights: term weights (WEIGHTS); reference (heavy-atom coordinates of the same model) + w_reference: an elastic network on
    C-alphas within 10 A; no_library: residue names restrained to their own input geometry (restraints.build); morph auto / on /
    off: morphfit.morph_model first (rigid bodies and a shift field at morph_res, default max(8, 2 r), bodies morph_domains),
    pulling parts displaced beyond the cascade's reach into their density (auto: when its test finds such parts); extra:
    distance restraints added to the energy (Energy.extra, (i, j, d0, sigma, w, alpha) over the built topology's atoms),
    or a function (T, x0, device) -> that tuple or None, called on the topology refine_model builds (e.g.
    modelmorph.restraint_terms' helix / strand H-bonds); they are in every stage, the rotamer search's zones too. cdl:
    backbone angle and bond targets from the conformation-dependent library (default CDL); flips: the peptide-flip search
    at the last level (default FLIPS); b_max: the B bound (default B_MAX); final_blur: the last level's blur (default
    FINAL_BLUR). The RefineModel job passes its settings' values; these defaults keep other callers as they were.
    ncs: NCS restraints and strict symmetry (ncsrestraints.py; None / off: neither, the refinement is unchanged):
    {mode: off / auto / stated, groups: "A,B; C,D", sigma_a, cutoff_a, symmetry: off / C3 / D2 ..., rise_a, twist_deg,
    tol_a} - the summary's `ncs` reports the groups, the copies' spread before and after, and the symmetry's ties.
    free_map: an independent map on the same grid (the other half map when refining against one): among the weight trials
    that meet the geometry limits, the one fitting it best is taken, not the largest weight. disulfides: which cysteine
    pairs are bonded (restraints.build: auto = the model's records + SG - SG < 3 A, keep = the records, off); the model
    returned carries them (Model.ss: written as struct_conn / SSBOND). prior: a structure prediction as a prior
    (modelprior.setup: {plddt, pae, mode, weight, rigid}) - its domains moved as rigid bodies after the geometry-only
    start, then C-alpha distance restraints from its PAE / pLDDT, weighted per blur level (modelprior.SCHEDULE); the
    summary's `prior` and the result's `prior_rows` report it. global_fit: a global first stage for a model far from the
    map's state ({mode "on", starts, seed}: globalfit.setup - its domains pulled into the map by optimal transport from
    several starts, before the prior and the morph); the summary's `global_fit` reports it. on_level(info, model, xyz):
    called after each blur level (info: level 0-based, of, res; xyz: the model's atoms now, (n, 3) A) - a viewer's
    progress; an error in it is logged and ignored. Returns
    {model, summary, history, topology, parked}: the model has the input's
    atoms less hydrogens, in order; hydrogens ride and are not written. Alternate conformers (modelval.has_alternates):
    each residue's highest-occupancy conformer is refined and the others are written back after their residues, moved
    with its backbone (modelval.park_for_refinement / unpark; `parked` is that set, else None; the topology holds the
    refined conformer's atoms only). The stable entry point used by other modules."""
    from . import modelval as mv
    from . import restraints as rs
    from .engine import cap_memory
    kw = dict(origin_a=origin_a, levels=levels, map_weight=map_weight, weights=weights, reference=reference,
              w_reference=w_reference, rotamers=rotamers, adp=adp, iters=iters, trial_iters=trial_iters,
              weight_grid=weight_grid, targets=targets, no_library=no_library, morph=morph, morph_res=morph_res,
              morph_domains=morph_domains, device=device, extra=extra, cdl=cdl, flips=flips, b_max=b_max,
              final_blur=final_blur, free_map=free_map, disulfides=disulfides, prior=prior, on_level=on_level, adp_atom=adp_atom, adp_opts=adp_opts,
              ncs=ncs)
    if rs.ccd_lookup() is None:                        # (called without a job: ligands the library lacks from the PDB CCD,
        from . import ligandcif as lc                  # cached in this account's cache folder - ligandcif.ccd_monomer)
        with rs.using_ccd(lambda n: lc.ccd_monomer(None, n, fetch=True, log=log)):
            return refine_model(model, map, apix, resolution, global_fit=global_fit, log=log, **kw)
    if isinstance(model, str):
        model = mv.read_model(model)
    main, parked = mv.park_for_refinement(model)       # (restraints.build takes one position per atom)
    if parked is not None:
        log(f"[refine] {mv.parked_note(parked)}")
        r = refine_model(main, map, apix, resolution, global_fit=global_fit, log=log, **kw)
        ss, rep = r["model"].ss, {}
        r["model"] = mv.unpark(r["model"], parked, rep)
        r["model"].ss = ss
        r["parked"] = parked
        r["unparked"] = rep
        log(f"[refine] {mv.parked_note(parked, rep)}")
        return r
    if global_fit and str(global_fit.get("mode", "on")).lower() != "off" and not global_fit.get("_path"):
        from . import globalfit
        return globalfit.two_paths(refine_model, model, map, apix, resolution, global_fit, kw, log=log)
    t0 = time.perf_counter()
    dev = device or mv._dev()
    if gpu.is_gpu(dev):
        cap_memory(dev)
    res = float(resolution)
    T = rs.build(model, no_library=no_library, disulfides=disulfides, log=log)
    log(f"[refine] {rs.describe(T)}")
    if rs.restraint_sources(T):
        log(f"[restraints] {rs.restraint_sources(T)}")
    energy = Energy(T, dev, weights, reference, w_reference)
    if extra is not None:
        energy.extra = extra(T, T.x0, dev) if callable(extra) else extra
        if energy.extra is not None:
            energy.extra = tuple(torch.as_tensor(q, device=dev) for q in energy.extra)
            log(f"[refine] {len(energy.extra[0]):,} extra distance restraints")
    x = torch.as_tensor(T.x0, device=dev)
    ncs_state, fix = None, (lambda v: v)
    if ncs and (str(ncs.get("mode", "off")).lower() != "off" or str(ncs.get("symmetry", "off") or "off").lower() != "off"):
        from . import ncsrestraints as nr
        n_xyz = np.asarray(tuple(np.shape(map))[::-1], np.float64)
        ncs_state = nr.setup(mv.subset(T.model, np.arange(T.n)), np.asarray(T.x0[:T.n], np.float64), ncs,
                             np.asarray(origin_a, np.float64) + (n_xyz // 2) * float(apix), dev, log=log,
                             density=(map, float(apix), origin_a))
        energy.ncs = ncs_state["term"]
        if ncs_state["tie"] is not None and ncs_state["tie"].ties:
            energy.sym = ncs_state["tie"]
            fix = energy.sym.expand
        ncs_state["tied"] = set(ncs_state["record"].get("symmetry", {}).get("tied_chains", ())) if ncs_state["tie"] is not None else None
        ncs_state["start"] = nr.NCSTerm(ncs_state["groups"], dev).spread(x[:T.n]) if ncs_state["groups"] else []
    cdl = CDL if cdl is None else bool(cdl)
    flips = FLIPS if flips is None else bool(flips)
    b_max = B_MAX if b_max is None else float(b_max)
    final_blur = FINAL_BLUR if final_blur is None else float(final_blur)
    if cdl and rs.cdl_setup(energy.tt, T):        # backbone angles and bonds from the conformation-dependent library
        rs.cdl_update(energy.tt, x)
    t_map = dict(bond=TARGET_BOND, angle=TARGET_ANGLE, rama_loss=RAMA_LOSS)
    t_map.update(targets or {})
    start = validate_geostd(rated(energy.tt, x), x)
    start_cdl = validate_fast(rated(energy.tt, x), x) if getattr(energy.tt, "cdl", None) is not None else None
    log(f"[refine] start: bonds {start['bond_rmsd']:.4f} A, angles {start['angle_rmsd']:.2f} deg, Rama out {start['rama_outliers_pct']:.2f} %, "
        f"rotamer out {start['rotamer_outliers_pct']:.2f} %, contacts (riding H) {start['contact_score_riding']:.1f} per 1000")
    if levels is None:
        levels = [2 * res, 1.4 * res, res]
    hist = []
    last_w = 1.0
    # geometry alone first: trials from a strained start differ by how far they relaxed, not by the weight
    x = lbfgs(energy, x, None, 0.0, trial_iters * 2)
    global_rec = None
    if global_fit and str((global_fit or {}).get("mode", "on")).lower() != "off":
        from . import globalfit
        x0_, held = x, _untether(energy)
        try:
            x, global_rec = globalfit.setup(energy, T, x, global_fit, map, apix, origin_a, res, prior=prior, log=log)
        finally:
            energy.x_tether = held
        _retether(energy, T, x0_, x, held, bool(global_rec.get("kept")))
        if global_rec.get("kept"):
            x = lbfgs(energy, x, None, 0.0, trial_iters)          # the joins mended before the trials
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    pstate = None
    if prior:
        from . import modelprior
        x0_, held = x, _untether(energy)                # (its rigid stage moves waters and ions with their domain)
        try:
            x, pstate = modelprior.setup(energy, T, x, prior, map, apix, origin_a, res, log=log)
        finally:
            energy.x_tether = held
        _retether(energy, T, x0_, x, held, bool((pstate.get("record") or {}).get("rigid")))
        if pstate["scaled"] is not None:                # the restraints met before the trials: relaxed into them
            x = lbfgs(energy, x, None, 0.0, trial_iters)
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    morph_rec, x_morph = None, None
    if morph and str(morph).lower() not in ("off", "false", "0", "no"):
        from . import morphfit
        x_before = x.clone()
        held = _untether(energy)
        try:
            x, morph_rec = morphfit.morph_model(energy, x, map, apix, origin_a, res, morph_res, morph_domains,
                                                "on" if str(morph).lower() in ("on", "true", "1", "yes") else "auto", T=T,
                                                log=log)
        finally:
            energy.x_tether = held
        moved = bool(morph_rec.get("ran") and not morph_rec.get("undone"))
        _retether(energy, T, x_before, x, held, moved)
        if moved:
            x_morph = x.clone()
            x = lbfgs(energy, x, None, 0.0, trial_iters)          # the links between bodies mended before the trials
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    level_iters = LEVEL_ITERS if LEVEL_ITERS is not None else [iters] * len(levels)
    for k, lres in enumerate(levels):
        last = k == len(levels) - 1
        if pstate is not None and pstate["scaled"] is not None:
            from . import modelprior
            pstate["scaled"].set(modelprior.level_scale(k, len(levels)))
        level = MapLevel(map, apix, origin_a, lres, x, dev, blur=final_blur if last else None)
        if free_map is not None:
            level.free = MapLevel(free_map, apix, origin_a, lres, x, dev, blur=final_blur if last else None)
        if MAP_SELF and (SELF_LEVELS == "all" or last):
            level.self_term = MapSelf(level, x, energy.zs, T.atom_res[:T.n], log=log)
        it_k = int(level_iters[min(k, len(level_iters) - 1)])
        lv = dict(res=round(lres, 3))
        if level.self_term is not None:
            lv["self"] = dict(width=round(level.self_term.s, 3), corr=round(level.self_term.r, 3), scale=round(level.self_term.c_model, 4))
        if rotamers and not last and ROT_EARLY_LEVEL is not None and k == ROT_EARLY_LEVEL:
            with _cpu_threads(SHELL_THREADS):
                x, st = rotamer_search(energy, x, level, w_map=last_w, margin=ROT_MARGIN, top_k=ROT_TOP_K, relax_iters=ROT_RELAX)
            lv["rotamers_early"] = st
            log(f"[refine] rotamer search at {lres:.2f} A: {st['moved']} of {st['tried']} moved")
        if rotamers and last:
            with _cpu_threads(SHELL_THREADS):
                x, st = rotamer_search(energy, x, level, w_map=last_w, margin=ROT_MARGIN, top_k=ROT_TOP_K, relax_iters=ROT_RELAX)
            lv["rotamers"] = st
            log(f"[refine] rotamer search: {st['moved']} of {st['tried']} moved")
        if flips and last and res <= FLIP_MAX_RES:
            with _cpu_threads(SHELL_THREADS):
                x, fl = peptide_flips(energy, x, level, last_w, log=log)
            lv["flips"] = fl
        elif flips and last:
            lv["flips"] = dict(tried=0, flipped=0, candidates=0, skipped=f"map coarser than {FLIP_MAX_RES:g} A")
            log(f"[refine] peptide flips: none tried (the map's {res:.2f} A is coarser than {FLIP_MAX_RES:g} A)")
        if map_weight is not None:
            w = float(map_weight)
        else:
            # the whole grid at the first level; after that around the last level's weight
            grid, window = (weight_grid, None) if k == 0 else _near_grid(last_w)
            w, tr = _pick_weight(energy, x, level, grid, t_map, trial_iters, start, log, window=window)
            lv["trials"] = tr
            if getattr(energy, "weight_choice", None):
                lv["weight_choice"] = energy.weight_choice
            log(f"[refine] level {lres:.2f} A: weight {(f'{w:.4g}' if WEIGHT_CONTINUOUS else w)} (" + "; ".join(f"{q['w']:.3g}: b {q['bond']} a {q['angle']} f {q['rama_fav']} r {q['rama_out']} rot {q['rot_out']} c {q['clash']}" for q in tr) + ")")
        x = lbfgs(energy, x, level, w, it_k, tol=LEVEL_TOL)
        lv["rounds"] = energy.last_optimization.get("rounds")
        if stalled(energy.last_optimization):
            lv["stalled"] = True
            log(f"[refine] warning: at {lres:.2f} A the atoms could not be moved ({energy.last_optimization['stop']}), so "
                "this level kept its starting model; run the job again")
        if rotamers and last:
            with _cpu_threads(SHELL_THREADS):
                x2, st = rotamer_search(energy, x, level, only_outliers=True, w_map=w, margin=ROT_MARGIN, top_k=ROT_TOP_K, relax_iters=ROT_RELAX)
            lv["rotamers_final"] = st
            if st["moved"]:
                log(f"[refine] rotamer outliers fixed: {st['moved']}")
                x = lbfgs(energy, x2, level, w, max(iters // 2, it_k // 4), tol=LEVEL_TOL)
        g = validate_geostd(energy.tt, x) if TRIAL_GEOSTD else validate_fast(energy.tt, x)
        # Short weight trials are not a certificate for the longer refinement.
        # Keep their feasible checkpoint and back off when the final geometry
        # deteriorates beyond it. Choose map fit among feasible full results.
        if map_weight is None and hasattr(energy, "weight_checkpoint"):
            checkpoint, cw, cg, co = energy.weight_checkpoint
            limits = (max(t_map["bond"], cg["bond_rmsd"] * 1.1), max(t_map["angle"], cg["angle_rmsd"] * 1.05))
            def feasible(q):
                return (q["bond_rmsd"] <= limits[0] and q["angle_rmsd"] <= limits[1]
                        and q["rama_outliers_pct"] <= cg["rama_outliers_pct"] + 0.2
                        and q["rotamer_outliers_pct"] <= cg["rotamer_outliers_pct"] + 1.0
                        and q["contact_score_riding"] <= cg["contact_score_riding"] + 2.0)
            if not feasible(g):
                choices = [(checkpoint, cw, energy.weight_checkpoint[2], co)]
                for factor in (0.7, 0.49):
                    y = lbfgs(energy, x, level, w * factor, max(25, it_k // 2), tol=LEVEL_TOL)
                    gy = validate_geostd(energy.tt, y) if TRIAL_GEOSTD else validate_fast(energy.tt, y)
                    if feasible(gy):
                        choices.append((y, w * factor, gy, dict(energy.last_optimization)))
                x, w, g, chosen_optimization = max(choices, key=lambda q: float(map_objective(level, energy.zs, q[0]).detach()))
                energy.last_optimization = chosen_optimization
                lv["geometry_backoff"] = True
        lv.update(weight=w, optimization=energy.last_optimization, seconds=round(time.perf_counter() - t0, 1), **{a: round(b, 3) for a, b in g.items()})
        hist.append(lv)
        log(f"[refine] level {lres:.2f} A done ({lv['seconds']} s): bonds {g['bond_rmsd']:.4f}, angles {g['angle_rmsd']:.2f}, Rama out "
            f"{g['rama_outliers_pct']:.2f}, rot out {g['rotamer_outliers_pct']:.2f}, contacts (riding H) {g['contact_score_riding']:.1f} per 1000")
        last_w = w
        del level
        if on_level is not None:
            try:
                on_level(dict(level=k, of=len(levels), res=float(lres)), T.model,
                         x[:T.n].detach().cpu().numpy().astype(np.float64))
            except Exception as e:                  # noqa: BLE001 - a viewer's hook never stops a refinement
                log(f"[refine] on_level: {type(e).__name__}: {e}")
        if gpu.is_gpu(dev):
            gpu.synchronize(dev)
    x = fix(x)
    if gpu.is_gpu(dev):
        gpu.empty_cache()
    t_coord = time.perf_counter() - t0
    xn = x.detach().cpu().numpy().astype(np.float64)
    B = None
    if adp:
        adp_rep = {}
        B = refine_adp(T, xn, map, apix, origin_a, dev, res=res, log=log, b_max=b_max, atom=adp_atom, opts=adp_opts, report=adp_rep)
        if ncs_state is not None and ncs_state["groups"]:
            from . import ncsrestraints as nr
            ncs_state["b_free"] = nr.b_spread(ncs_state["groups"], np.asarray(B, np.float64), ncs_state["tied"])
            if energy.sym is not None:                  # (strict symmetry: a copy is the reference's image, so its B is the reference's)
                B = energy.sym.share(np.asarray(B, np.float64))
                ncs_state["b_final"] = nr.b_spread(ncs_state["groups"], np.asarray(B, np.float64), ncs_state["tied"])
                adp_rep = adp_report(T, B)              # (the B written)
    m = mv.subset(T.model, np.arange(T.n))
    m.xyz = xn.copy()
    m.ss = list(T.ss)                               # the disulfides bonded (written as struct_conn / SSBOND)
    if B is not None:
        m.b = np.asarray(B, np.float32)
    final = validate_geostd(rated(energy.tt, x), x)  # bonds and angles against the library's fixed targets, comparable across jobs
    final_cdl = None
    if getattr(energy.tt, "cdl", None) is not None:
        rs.cdl_update(energy.tt, x)                 # (the targets of the coordinates kept: a back-off may keep a trial's)
        final_cdl = validate_fast(rated(energy.tt, x), x)
    if morph_rec is not None:
        from . import morphfit
        shift = morph_rec.pop("residue_shift", None)
        if x_morph is not None:
            ri = morphfit.residues_of(T)
            rm = morph_rec["resolution_a"]
            try:
                morph_rec["chains"] = morphfit.chain_table(T, ri, [x_before, x_morph, x], ["before", "morph", "refined"], map, apix,
                                                           origin_a, rm, dev, shift)
                worst = sorted((c for c in morph_rec["chains"] if c.get("cc_before") is not None), key=lambda c: c["cc_before"])[:5]
                log(f"[morph] CC at {rm:.1f} A per chain, before -> morphed -> refined (the {len(worst)} lowest before): "
                    + "; ".join(f"{c['chain']} {c['cc_before']:.2f} -> {c['cc_morph']:.2f} -> {c['cc_refined']:.2f}" for c in worst))
            except Exception as e:                      # noqa: BLE001 - a report, never the refinement's failure
                log(f"[morph] the per-chain CC could not be computed: {type(e).__name__}: {e}")
    summ = dict(atoms=int(T.n), riding_hydrogens=int(T.n_h), residues=len(T.res_name), links=T.links,
                self_restrained=sorted(set(T.self_restrained)), dropped_input_hydrogens=int(len(model) - len(T.keep)),
                ccd_restrained=sorted(set(str(q) for q in getattr(T, "ccd_restrained", ()))),
                disulfides=ss_summary(T, model, xn),
                start=start, final=final, map_weight=last_w if not WEIGHT_CONTINUOUS or last_w is None or map_weight is not None else round(float(last_w), 3), seconds_coordinates=round(t_coord, 1), seconds=round(time.perf_counter() - t0, 1),
                restraints="cdl" if getattr(energy.tt, "cdl", None) is not None else "geostd", b_max=b_max, final_blur=final_blur if final_blur is not None else BLUR)
    if final_cdl is not None:                       # what the restraints and the weight trials saw
        summ["start_cdl"] = {k: start_cdl[k] for k in ("bond_rmsd", "angle_rmsd")}
        summ["final_cdl"] = {k: final_cdl[k] for k in ("bond_rmsd", "angle_rmsd")}
    fl = next((h["flips"] for h in hist if h.get("flips")), None)
    if fl is not None:
        summ["peptide_flips"] = {k: fl[k] for k in ("flipped", "tried", "candidates") if k in fl}
        if fl.get("residues"):
            summ["peptide_flips"]["residues"] = fl["residues"][:50]
        if fl.get("skipped"):
            summ["peptide_flips"]["skipped"] = fl["skipped"]
    if B is not None:                               # residues at the B bound contribute little to the model map: count them
        summ["b_bound"] = b_bound(T, B, b_max, log=log)
        summ["b_spread"] = adp_rep
    if energy.extra is not None:
        n_prior = len(pstate["scaled"].w0) if pstate is not None and pstate["scaled"] is not None else 0
        if int(len(energy.extra[0])) > n_prior:
            summ["extra_restraints"] = int(len(energy.extra[0])) - n_prior
    if global_rec is not None:
        summ["global_fit"] = global_rec
    if morph_rec is not None:
        summ["morph"] = morph_rec
    if ncs_state is not None:
        from . import ncsrestraints as nr
        rec = ncs_state["record"]
        if ncs_state["groups"]:
            rec["spread_start"] = ncs_state["start"]
            if "b_free" in ncs_state:
                rec["b_copies"] = dict(fitted=ncs_state["b_free"], shared=ncs_state.get("b_final"))
            rec["spread_final"] = nr.NCSTerm(ncs_state["groups"], dev).spread(x[:T.n])
        rec["ladder_start"] = nr.ladder_stats(T.model, np.asarray(T.x0[:T.n], np.float64))
        rec["ladder_final"] = nr.ladder_stats(T.model, xn)
        summ["ncs"] = rec
    out = dict(model=m, summary=summ, history=hist, topology=T, parked=None)
    if ncs_state is not None and energy.sym is not None:    # (a later B fit of the same atoms shares it too: side_chain_stage)
        out["symmetry_tie"] = dict(tie=energy.sym, groups=ncs_state["groups"], tied=ncs_state["tied"],
                                   atoms=(m.chain.astype(str), m.resseq.astype(str), m.name.astype(str)))
    if pstate is not None:
        from . import modelprior
        dv = modelprior.deviation(pstate, T.x0, xn)
        summ["prior"] = dict(pstate["record"], **dv["summary"])
        out["prior_rows"] = dv["rows"]
    return out


# ------------------------------------------------------------------------------------------------- the job
@dataclass
class RefineModelSettings:
    VERSION: ClassVar[int] = 7
    model: str = ""                 # the atomic model: a PDB id or a .pdb / .cif file in the map's frame; empty: the model of
                                    # the model input (a fit)
    assembly: str = ""              # PDB id: a biological assembly (1, 2, ...) instead of the deposited model
    conformer: str = ""             # alternate conformers (restraints take one position per atom): a label (A, B, ...)
                                    # refines that conformer plus the shared atoms and writes only those; auto: each
                                    # residue's highest-occupancy conformer is refined and the others are written back
                                    # with their residues, moved with its backbone; empty: as auto on a model with
                                    # alternates (restraints cannot hold several positions of one atom), every atom
                                    # kept otherwise
    chains: str = ""                # refine only these chains (e.g. "A, B"); empty: the whole model
    drop_chains: str = ""           # leave these chains out (e.g. "B, C": partners the map does not hold); auto: the
                                    # chains chainsupport.py finds absent from the map (CC, atom inclusion, density at
                                    # their atoms far below the best chain's). The job reports the per-chain numbers
                                    # and the suggestion (summary chain_support) either way
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    resolution_a: float = 0.0       # the map's resolution; 0: the map job's (a job that has none needs it)
    use_half: int = 0               # refine against half map 1 or 2 (overfitting test: the other is FSC_free); 0: the full map
    rotamers: bool = True           # rotamer search against the map and neighbours at the second and the last blur level
    peptide_flips: bool = True      # peptide-flip search at the last blur level: a peptide next to a residue off the
                                    # Ramachandran-favoured region is turned 180 deg when the refinement energy prefers it
    cdl: bool = True                # backbone angle and bond targets that follow each residue's phi / psi (the
                                    # conformation-dependent library, Berkholz et al. 2009); off: geostd's fixed ones
    b_max: float = 999.0            # the B factors' upper bound (A^2); residues near it are counted in the summary
    final_blur: float = 0.15        # the last blur level's Gaussian, x the resolution (earlier levels 0.225)
    restraint_sigma_scale: float = 1.0  # the library's own entries' sigmas x this (1.0: the measured spread;
                                        # restraints.set_sigma_scale; jobs before version 7: 1.5)

    # rama_weight 8 removed the last outliers but over-idealised the backbone: Rama-Z above 2 on 17 of 23 held-out models
    # (above 3 on 6), for a lower free Q and CC (refinemodel-geometry-pareto.md; docs/wiki/refinemodel.md)
    rama_weight: float = 4.0        # the weight of the Ramachandran term (WEIGHTS["rama"], the other callers', is 4 too);
                                    # a higher weight removes the last outliers but makes the backbone more regular than
                                    # real structures are

    # rotamer_outlier_weight 5 on 11 development entries (records/benchmarks/refinemodel-rotamers.md): rotamer outliers
    # -1.58 points (full map, p start) and -0.87 (half map 1, n), lower on 21 of 22 (one equal); MolProbity -0.21; but
    # full-map Q -0.003 to -0.007 (4 of 11) and free-half FSC -0.0003 to -0.0012 (5 of 11) where the map weight was the
    # same, where an unchanged repeat moves them <= 0.001 / 0.0003: off by default
    rotamer_outlier_weight: float = 0.0  # the weight of a term that pulls rotamer outliers to the nearest allowed
                                         # conformation (0: none); fewer outliers at a small cost in map fit

    adp: bool = True                # B factors after the coordinates: one per residue (bounded, smooth), each atom's
                                    # allowed to differ from it by adp_atom
    adp_atom: float = 30.0          # B per atom: each atom's log B may differ from its residue's, penalty weight of that
                                    # difference (0: one B per residue; 30 - 100 puts a side chain's B apart from its backbone's)

    # adp_neighbour 0 with adp_shells flat (records/benchmarks/refinemodel-adp-shells.md "flat shells and
    # no neighbour pull as the job default"): 34 paired row-67 model-benchmark runs (19 entries, starts half1_af and p1.0,
    # Phenix scoring) against fsc + neighbour 30: CC_mask full 0.859 vs 0.832 (+0.021, 28 up / 6 down), work - free 0.037 vs
    # 0.066 (-0.019, 14 of 15 half-map cases lower), free FSC 0.648 vs 0.640 (paired -0.011, 4 up / 11 down), median B 63 vs
    # 103 A^2, MolProbity 1.025 vs 1.02; the earlier record (flat, 0, before the geometry changes) 0.861 / 0.0375 / 0.644 /
    # MolProbity 1.14, clash 2.58 vs 1.82: the map fit of the earlier default, the geometry gain kept, the smaller gap.
    # (Neighbour 30 on fsc, B refitted on fixed coordinates: free FSC +0.002, 10 of 25 held-out cases up.)
    adp_neighbour: float = 0.0      # weight of the pull of bonded and nearby atoms' B together (main chain with main chain, side chain
                                    # with side chain, by distance; acts on the B per atom, adp_atom above 0); 0: off
    adp_group: int = 0              # residues per group B (consecutive residues of a chain share one B, each deviates a little); 0: off
    adp_group_pen: float = 30.0     # the penalty on a residue's deviation from its group's B
    adp_slope: float = 0.0          # the B-per-atom penalty x (resolution / 3 A)^slope: stronger at lower resolution; 0: the same
    adp_dev_fold: float = 0.0       # the largest factor between an atom's B and its residue's (above 1, e.g. 1.5); 0: none

    # adp_shells flat (same measurement as adp_neighbour above). fsc vs flat with B refitted on fixed
    # coordinates: free FSC 16 cases 2.6 - 3.6 A +0.009, 9 cases 3.4 - 4.5 A +0.043, but the work - free gap
    # larger (0.044 -> 0.077) and, in full refinements, CC_mask against the full map lower (row 67: 0.832 vs 0.859 flat)
    # with the median B 103 vs 63 A^2; whiten no better than fsc on the 5 development cases
    adp_shells: str = "flat"        # how the B fit weighs the map's resolution shells: flat (as they come: the strong low-resolution
                                    # shells dominate), whiten (every shell up to the resolution alike), fsc (whiten x the starting
                                    # model's agreement with the map per shell)
    morph: str = "auto"             # before the refinement, pull parts of the model that sit outside their density into it:
                                    # rigid bodies (domains, chains), then a smooth shift field, at the morph resolution
                                    # (morphfit.py); auto: when a first pass finds such parts; on; off
    morph_resolution_a: float = 0.0  # the morph's resolution (A); 0: max(8, 2 x the map's resolution)
    morph_domains: str = "auto"     # its rigid bodies: auto (the model's structural domains, then chains and their domains),
                                    # chains, domains, none (the shift field alone)
    map_weight: float = 0.0         # the map's weight; 0: whole-model trials to the geometry targets, per blur level
    target_bonds_a: float = 0.010   # the trials' limit on rms bonds (A)
    target_angles_deg: float = 0.7  # the trials' limit on rms angles (degrees; TARGET_ANGLE is 0.8 for the other callers)
    validate: bool = True           # the full model-vs-map report of the refined model
    q_scores: bool = True           # report: Q-scores per atom and residue
    edits: str = ""                 # a model file saved from a Refine model page's edits (Refine zone, Tug, Anneal): written
                                    # and scored as this job's model instead of a refinement (the model input: the job edited)
    score_only: bool = False        # the model as given (model / the model input) written and scored as this job's model,
                                    # not refined: the job Exemplar opens on a model and a map (as edits = the model itself)
    all_atom: bool = True           # report: MolProbity's all-atom contacts (hydrogens placed as Reduce does, the
                                    # clashscore; 10 s of the report's 13 for 37k atoms); off: no clashscore, heavy-atom
                                    # contacts named so (Exemplar's quick start: a job saved from the editor has them)
    build_side_chains: bool = True  # after the refinement, residues truncated at CB / CA get their side chain where the
                                    # density supports it (sidechains.py: built against half map 1, tested on half map 2;
                                    # docs/sidechain-build.md), the others stay truncated
    side_chain_max_res_a: float = 5.0   # no side chain built where the local resolution (the map job's local-resolution
                                    # map; without one, the map's resolution) is coarser than this (A; the calibration
                                    # reached 4.7 A); 0: no limit
    side_chain_sequence: str = ""   # the sequence (FASTA; ">A" headers name chains) that says what UNK residues and
                                    # poly-Ala runs are; empty: the sample's sequences (Project > Sample), else they are left
    finalize: bool = False          # after the refinement, a complete, consistent model (modelfinalize.py): residues whose atoms do
                                    # not match their name (a proline without its ring, a Lys cut at CB) are named by the
                                    # sequence or called from the map, every side chain of that type is built and fitted
                                    # wherever the local resolution allows (no acceptance test), what cannot be built is
                                    # named by the atoms present (ALA / UNK), OXT and atom order set; finalize.csv lists it
    truncate: str = "off"           # after refining (and building): off; cb: side chains removed past CB; ca: a CA trace
    truncate_res_a: float = 0.0     # truncate only residues whose local resolution is coarser than this (A); 0: every one
    ligand_restraints: str = ""     # restraint dictionaries (monomer-library mmCIF from AceDRG, eLBOW, Grade or Exemplar's
                                    # RDKit ones; project files, comma-separated) for ligands the restraint library lacks or
                                    # that replace its entry of that code; copied into the job's folder. The dictionaries of
                                    # the job it starts from (model_job) are used too. Empty: none (a ligand the library
                                    # lacks takes the ideal geometry of its PDB CCD entry, or its own input geometry when
                                    # that entry cannot be read or its atom names do not match)
    disulfides: str = "auto"        # cysteine pairs bonded (disulfide.py): auto = the model's records (mmCIF struct_conn /
                                    # PDB SSBOND) + pairs with SG - SG < 3 A; keep = the records only; off = none. The
                                    # refined model is written with the bonded ones. auto: 6KFH in EMD-9973 (16 pairs) and
                                    # 6VXX in EMD-21452 (36) with one SG of each pair turned 60 deg away kept 16 / 36 (the
                                    # distance rule alone: 8 / 15); pairs not formed are listed, never bonded
    prior: str = "off"              # a structure prediction as a prior (modelprior.py): its domains (from the PAE, else
                                    # its structure) moved as rigid bodies against the map, then C-alpha distance
                                    # restraints at the predicted distances weighted by the PAE (1 / PAE^2, pairs over
                                    # 6 A dropped) and the pLDDT (none under 50: low-confidence loops stay free), strong
                                    # at the coarse blur levels and weaker at the map's resolution. auto: when the model
                                    # is recognised as a prediction (AlphaFold DB / AlphaFold / ColabFold header, a
                                    # ModelCIF pLDDT, or a fit of one); prediction: the model's B column holds pLDDT;
                                    # rigid: the domain stage alone; off
    prior_pae: str = ""             # the prediction's PAE: a JSON (AlphaFold DB, AlphaFold, ColabFold, AlphaFold 3) or
                                    # .npz (Boltz) file for the whole model, or one per chain (A=a.json, B=b.json);
                                    # empty: the file the predictor wrote beside the model (an AlphaFold DB id fetches
                                    # its PAE too), else the pLDDT alone sets the pairs' errors (within domains)
    prior_weight: float = 1.0       # the prior restraints' strength (x the default)
    global_fit: str = "off"         # a global first stage for a model of another state than the map's (domains 5 - 15 A
                                    # from their density): the model's domains (a prediction's PAE domains, else each
                                    # chain's structural domains) pulled into the map as rigid bodies by entropic optimal
                                    # transport between the model's residues and the map's densest region, at 12, 8 and
                                    # 6 A, from several starts; the start whose model map correlates best with the map is
                                    # kept when it beats the model as given; the model as given is refined too and the
                                    # refined model that fits the map better is kept (about three times the time;
                                    # median 3.04 on ten EMDB maps: records/data/globalfit-test.json; globalfit.py).
                                    # on; off
    global_starts: int = 8          # global_fit's starts: the model as given and random turns (<= 12 deg) and shifts
                                    # (<= 3 A) of every domain
    ncs: str = "off"                # restrain copies of a chain to each other (ncsrestraints.py): auto = the chains found to
                                    # be copies by sequence and structure; stated = the groups of ncs_groups only; off.
                                    # Each copy is fitted onto the group's reference by the best rigid operator (refitted
                                    # during the refinement) and its atoms are pulled to the group's mean; where a copy
                                    # differs by more than ncs_cutoff_a the restraint stops growing and the map decides
    ncs_groups: str = ""            # copies you state: "A,B,C; D,E" (groups split by ;), a residue range limits a chain:
                                    # "A:10-80,B:10-80". With ncs auto, chains named here are grouped as stated and the
                                    # others are found
    ncs_sigma_a: float = 0.2        # the spread of copies expected where the map agrees, from the group's mean (A)
    ncs_cutoff_a: float = 1.0       # beyond this deviation an atom's NCS restraint stops growing (A): a loop or rotamer that
                                    # really differs is left to the map
    symmetry: str = "off"           # the map's symmetry, stated by you, as strict symmetry: the copies of a group (found as
                                    # for ncs auto) are generated from its reference copy by the operators of this point
                                    # group (C3, D2, ...; about the map's centre, as the reconstruction's axes) and the
                                    # helical screw below, so they are identical by construction; the whole assembly's
                                    # contacts (clashes between layers) stay in the energy. map: the symmetry and the
                                    # helical rise / twist of the map's own job (never guessed from the map); C1 with a
                                    # rise and twist: a helix alone; off
    helical_rise_a: float = 0.0     # symmetry: the rise per subunit along z (A; 4.7 - 4.9 for a cross-beta fibril); 0: none
    helical_twist_deg: float = 0.0  # symmetry: the twist per subunit (deg; as the map's refinement reports it)
    symmetry_tol_a: float = 6.0     # a copy is tied only if a stated operator reproduces it within this C-alpha rms (A; a
                                    # chain one register off the others is 4.7 - 4.8 A from its place);
                                    # the others stay free and are named in the summary
    symmetry_fit: bool = False      # symmetry: fit the screw (rise, twist, axis) or the point group's operators from the model's own
                                    # copies before refining and tie with the fitted ones; the stated values stay the start and the summary
                                    # names both; refused when the copies follow no one symmetry

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        # version 1 had no morph stage: such jobs keep running without it
        if from_version < 2:
            params = dict(params, morph=params.get("morph", "off"))
        # version 2 built no side chains: such jobs keep their models as refined
        if from_version < 3:
            params = dict(params, build_side_chains=params.get("build_side_chains", False))
        # version 3 had fixed backbone targets, no peptide flips, B up to 300 and the last level blurred 0.225 d
        if from_version < 4:
            params = dict(params, cdl=params.get("cdl", False), peptide_flips=params.get("peptide_flips", False),
                          b_max=params.get("b_max", 300.0), final_blur=params.get("final_blur", 0.225))
        # version 4 had no prediction prior
        if from_version < 5:
            params = dict(params, prior=params.get("prior", "off"))
        # version 5 had no global stage
        if from_version < 6:
            params = dict(params, global_fit=params.get("global_fit", "off"))
        # version 6 limited the weight trials at rms angles 1.0 deg and refined with the library's own sigmas at 1.5 x
        # the measured spread
        if from_version < 7:
            params = dict(params, target_angles_deg=params.get("target_angles_deg", 1.0),
                          restraint_sigma_scale=params.get("restraint_sigma_scale", 1.5))
        return params


def check_truncate(level, limit_a: float = 0.0, build: bool = False, who: str = "") -> str:
    """A job's truncate setting checked at make: off / cb / ca; truncate_res_a only with cb / ca; with build_side_chains
    only a truncation limited by local resolution (one that removes every side chain undoes the building)."""
    lv = str(level or "off").lower()
    if lv not in ("off", "cb", "ca"):
        raise ValueError(f"{who}: truncate {level!r} - off, cb (keep CB) or ca (a CA trace)")
    if limit_a and limit_a < 0:
        raise ValueError(f"{who}: truncate_res_a {limit_a:g} - a resolution in A, or 0 (every residue)")
    if limit_a and lv == "off":
        raise ValueError(f"{who}: truncate_res_a {limit_a:g} needs truncate cb or ca")
    if build and lv != "off" and not limit_a:
        raise ValueError(f"{who}: build_side_chains and truncate {lv} together would remove every side chain built: "
                         "turn one off, or limit the truncation to coarse regions with truncate_res_a")
    return lv


def ncs_options(s, tg: dict, mirrored: bool = False) -> dict | None:
    """refine_model's `ncs` from a job's settings (None: both off). symmetry map: the map job's symmetry and helical screw (as
    the user stated them to that job; a helical map's point group about its axis, tg["helical_sym"]), the twist's sign
    turned when the model is refined in the mirrored map."""
    mode = str(getattr(s, "ncs", "off") or "off").lower()
    sym = str(getattr(s, "symmetry", "off") or "off").strip()
    rise, twist = float(getattr(s, "helical_rise_a", 0) or 0), float(getattr(s, "helical_twist_deg", 0) or 0)
    if sym.lower() == "map":
        sym = str((tg or {}).get("sym") or "C1").upper()
        hel = (tg or {}).get("helical")
        if hel:
            rise, twist = float(hel[0]), float(hel[1]) * (-1 if mirrored else 1)
            if sym == "C1" and (tg or {}).get("helical_sym"):      # (a helical refinement's sym stays C1: the point group
                sym = str(tg["helical_sym"]).upper()               # about its axis is its helical_sym)
        if sym == "C1" and not rise:
            raise ValueError("symmetry map: the map's job holds no symmetry or helical screw (state it with symmetry and "
                             "helical_rise_a / helical_twist_deg, or leave it off)")
    if mode == "off" and sym.lower() == "off":
        return None
    return dict(mode=mode, groups=str(getattr(s, "ncs_groups", "") or ""), sigma_a=float(s.ncs_sigma_a), cutoff_a=float(s.ncs_cutoff_a),
                symmetry=sym, rise_a=rise, twist_deg=twist, tol_a=float(s.symmetry_tol_a),
                fit=bool(getattr(s, "symmetry_fit", False)))


def refine_model_job(project: Project, map_in, model_job=None, ligand_job=None, s: RefineModelSettings = None, label: str = "") -> Job:
    from .modelval import is_pdb_id, model_file
    if isinstance(model_job, RefineModelSettings):
        s, model_job, ligand_job, label = model_job, None, None, ligand_job if isinstance(ligand_job, str) else label
    elif isinstance(ligand_job, RefineModelSettings):          # (the older call: map, model job, settings, label)
        s, ligand_job, label = ligand_job, None, s if isinstance(s, str) else label
    s = s or RefineModelSettings()
    if not s.model and model_job in (None, "", 0):
        raise ValueError("Refine model in map: give the model (a PDB id or a .pdb / .cif file) or a job holding one")
    if s.use_half not in (0, 1, 2):
        raise ValueError(f"use_half {s.use_half}: 0 (the full map), 1 or 2")
    check_truncate(s.truncate, s.truncate_res_a, getattr(s, "build_side_chains", False) or getattr(s, "finalize", False), "Refine model in map")
    if str(getattr(s, "disulfides", "auto") or "auto").lower() not in ("auto", "keep", "off"):
        raise ValueError(f"Refine model in map: disulfides {s.disulfides!r} - auto, keep or off")
    check_adp(s)
    if not float(getattr(s, "rama_weight", 0.0)) >= 0:       # (a negative weight rewards outliers; nan too)
        raise ValueError(f"Refine model in map: rama_weight {s.rama_weight!r} - a weight of 0 (no Ramachandran term) or more")
    if not float(getattr(s, "rotamer_outlier_weight", 0.0)) >= 0:
        raise ValueError(f"Refine model in map: rotamer_outlier_weight {s.rotamer_outlier_weight!r} - a weight of 0 (none) or more")
    from . import ncsrestraints
    try:
        ncsrestraints.check_settings(getattr(s, "ncs", "off"), getattr(s, "ncs_groups", ""), float(getattr(s, "ncs_sigma_a", 0.2)),
                                     float(getattr(s, "ncs_cutoff_a", 1.0)),
                                     getattr(s, "symmetry", "off"),
                                     float(getattr(s, "helical_rise_a", 0)), float(getattr(s, "helical_twist_deg", 0)),
                                     float(getattr(s, "symmetry_tol_a", 6.0)), "Refine model in map",
                                     bool(getattr(s, "symmetry_fit", False)))
    except ValueError as e:
        raise ValueError(str(e)) from None
    from . import modelprior
    try:
        modelprior.mode_of(s)
        if not (float(getattr(s, "prior_weight", 1.0)) > 0):
            raise ValueError(f"prior_weight {s.prior_weight} - a positive strength (1: the default)")
        modelprior.find_pae(project, s, "")             # (prior_pae: its files exist; nothing found beside a model yet)
        from . import globalfit
        globalfit.mode_of(s)
        if not 1 <= int(getattr(s, "global_starts", 8)) <= 64:
            raise ValueError(f"global_starts {s.global_starts}: 1 - 64")
    except ValueError as e:
        raise ValueError(f"Refine model in map: {e}") from None
    if str(getattr(s, "ligand_restraints", "") or "").strip():
        from . import ligandcif
        ligandcif.check_setting(project, s.ligand_restraints)
    ins, params = [], dict(params_of(s))
    if map_in in (None, "", 0):
        if not s.map_path:
            raise ValueError("Refine model in map: give a map input or map_path")
    else:
        from .jobinputs import need
        mj = need(project, map_in, who="RefineModel")
        ins.append(mj)
        params["map"] = mj.id
    from .jobinputs import need_resolution
    need_resolution(project, map_in, s.resolution_a, s.cls, s.map_path)     # (refused at make, not after it queued)
    if model_job not in (None, "", 0):
        fj = project.job(model_job)
        if not model_file(fj) and fj.status == "finished":
            raise ValueError(f"Refine model in map: {fj.name} holds no atomic model")
        params["model_job"] = fj.id
        if fj.id not in [x.id for x in ins]:
            ins.append(fj)
    if ligand_job not in (None, "", 0, []):
        lids = []
        for ref in (ligand_job if isinstance(ligand_job, (list, tuple)) else [ligand_job]):
            lj = project.job(ref)
            if lj.type != "LigandRestraints":
                raise ValueError(f"Refine model in map: {lj.name} is a {lj.type}; ligand_job takes Ligand restraints jobs")
            lids.append(lj.id)
            if lj.id not in [x.id for x in ins]:
                ins.append(lj)
        params["ligand_job"] = lids
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) else os.path.splitext(os.path.basename(m))[0]) if m else f"model{params.get('model_job', 0):03d}"
    return project.new_job("RefineModel", params, ins, label or (tag + (f"_in{params['map']:03d}" if "map" in params else "")))


class _NotMeasured(Exception):
    """_setup(chains=False): the chain support step left out."""


def _maps_only(project: Project, job: Job, s: RefineModelSettings) -> dict:
    """_setup's maps, resolution and frame without the input model (_setup model False): the same map mirroring."""
    from . import modelval as mv
    from .modelfit import _target
    tg = _target(project, job, s)
    res = s.resolution_a or tg["res"] or 0.0
    if not res:
        raise ValueError("Refine model in map: the map job has no resolution; give resolution_a")
    vol, h1, h2, src = tg["map"], tg["half1"], tg["half2"], tg["source"]
    fit = project.job(job.params["model_job"]) if job.params.get("model_job") not in (None, "", 0) else None
    fit = mv.mirrored_fit(project, fit)
    if fit is not None:
        from .voltools import flip_hand

        def flip(a):
            if a is None:
                return None
            y = flip_hand(a)
            return y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
        vol, h1, h2 = flip(vol), flip(h1), flip(h2)
        tg = dict(tg, localres=flip(tg["localres"]))
        src = mv._flipped_map(fit)
    return dict(path=None, model=None, tg=tg, apix=tg["apix"], res=res, vol=vol, h1=h1, h2=h2, src=src, warnings=[],
                plddt_b=None, chain_support=None, parked=None, plddt=None)


def _setup(project: Project, job: Job, s: RefineModelSettings, log=print, chains: bool = True, model: bool = True) -> dict:
    """What a RefineModel job refines and reports against: the model (its chains), the map (mirrored when the fit placed
    the model in the mirrored map), half maps, local resolution, contour, resolution. The job and the input model's
    report (input_report) read the same. chains False: the chains are not measured against the map (chain_support None,
    drop_chains auto drops nothing) - the model editor reads only the maps (a 122k-atom model: 60 s on 4 CPU threads).
    model False: the job's input model is not read either (path, model None: the editor edits the job's own model; the
    read was 2 s of a 149k-atom model's editor start)."""
    from . import modelval as mv
    from .modelfit import _target
    if not model:
        return _maps_only(project, job, s)
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    plddt_b, model0 = None, model
    if hasattr(mv, "plddt_as_b"):          # a predicted model's pLDDT column -> B (phenix.process_predicted_model's rule)
        model, plddt_b = mv.plddt_as_b(path, model, project, None if s.model.strip() else job.params.get("model_job"))
        if plddt_b:
            log(f"[refine] {os.path.basename(path)} is a predicted model ({plddt_b['source']}): pLDDT (mean "
                f"{plddt_b['plddt_mean']}) read as B (mean {plddt_b['b_mean']} A^2)")
    parked = None
    conf = str(getattr(s, "conformer", "") or "").strip()
    if not conf or conf.lower() == "auto":      # each residue's main conformer refined, the others kept aside and written
        model, parked = mv.park_for_refinement(model)      # back (plan 3.3; restraints.build takes one position per
        if parked is not None:                             # atom; their hydrogens are not written: none are)
            log(f"[refine] {mv.parked_note(parked)}" + ("" if conf else " (conformer empty: as auto)"))
    elif conf:
        model = mv.select_conformer(model, conf)
    from . import chainsupport as cs
    drop_auto = str(getattr(s, "drop_chains", "") or "").strip().lower() == "auto"
    model = cs.split(model, s.chains, "" if drop_auto else getattr(s, "drop_chains", ""))
    tg = _target(project, job, s)
    res = s.resolution_a or tg["res"] or 0.0
    if not res:
        raise ValueError("Refine model in map: the map job has no resolution; give resolution_a")
    vol, h1, h2, src = tg["map"], tg["half1"], tg["half2"], tg["source"]
    warnings = []
    fit = project.job(job.params["model_job"]) if job.params.get("model_job") not in (None, "", 0) else None
    fit = mv.mirrored_fit(project, fit)          # (the fit itself, or the fit behind a refinement of its model)
    if fit is not None:
        from .voltools import flip_hand

        def flip(a):
            if a is None:
                return None
            y = flip_hand(a)
            return y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
        vol, h1, h2 = flip(vol), flip(h1), flip(h2)
        tg = dict(tg, localres=flip(tg["localres"]))       # the local resolution in the same (mirrored) frame
        src = mv._flipped_map(fit)
        warnings.append(f"{fit.name} placed the model in the mirrored map: refined in the mirrored map")
    chain_sup = None
    try:                                         # each chain against the map it is refined in (never stops the job)
        if not chains:
            raise _NotMeasured
        S = cs.measure(vol, model, tg["apix"], tg["origin"], res, contour=tg.get("contour") or None, q=False, log=log)
        log("[refine] " + cs.text(S).replace("\n", "\n[refine] "))
        chain_sup = cs.summary(S)
        if drop_auto:
            drop = cs.resolve_drop("auto", S)
            chain_sup["dropped"] = drop
            if drop:
                log(f"[refine] drop_chains auto: {', '.join(drop)} left out (no density for them)")
                model = cs.split(model, "", drop)
    except _NotMeasured:
        pass
    except ValueError:
        raise
    except Exception as e:                       # noqa: BLE001
        log(f"[refine] chain support not measured: {type(e).__name__}: {e}")
    return dict(path=path, model=model, tg=tg, apix=tg["apix"], res=res, vol=vol, h1=h1, h2=h2, src=src, warnings=warnings,
                plddt_b=plddt_b, chain_support=chain_sup, parked=parked, plddt=mv.residue_plddt(model0, plddt_b))


# ------------------------------------------------------------------------------------------------- the input model's report
INPUT_FILES = ("report_input.json", "residues_input.csv", "compare_input.json")
REPORT_FILES = ("report.json", "residues.csv")      # (what a report that failed part-way may have left)
# the restraints' own numbers (restraints.validate: riding hydrogens in the contacts) beside the report's
RESTRAINT_KEYS = (("bond_rmsd", "bond_rmsd", 4), ("angle_rmsd", "angle_rmsd", 2),
                  ("clash_score_riding", "contact_score_riding", 2))
# the one-line summary of what the refinement changed: (key, label, digits, unit)
IMPROVEMENT = (("q_mean", "Q", 2, ""), ("cc_mask", "CC_mask", 2, ""), ("clash_score", "clashscore", 1, ""),
               ("rama_outliers_pct", "Rama outliers", 2, " %"))


def ss_summary(T, model, x) -> dict:
    """The disulfides of a refinement (summary key disulfides): bonded, from the records / by distance, records not
    restrained, and the pairs not formed that could be (disulfide.survey: listed, never bonded)."""
    from . import disulfide as ds
    info = getattr(T, "ss_info", {}) or {}
    out = dict(bonded=len(T.ss), declared=int(info.get("declared", 0)), by_distance=int(info.get("distance", 0)))
    if info.get("declared_dropped"):
        out["declared_not_restrained"] = info["declared_dropped"][:20]
    try:
        S = ds.survey(T.model, x=np.asarray(x, np.float64)[:T.n], bonded=T.ss, declared=ds.pairs_of(model.ss))
        out.update(open=S["counts"]["open"], outliers=S["counts"]["outliers"],
                   open_pairs=[[p["a"], p["b"], round(p["d"], 2)] for p in S["pairs"] if p["state"] == "open"][:20])
    except Exception:                                   # noqa: BLE001 - a count, never the refinement's failure
        pass
    return out


def input_model(model):
    """The refined model's atoms at their input coordinates and B: the input less hydrogens (restraints.build's atoms)."""
    from . import modelval as mv
    return mv.subset(model, np.flatnonzero(~np.isin(model.element.astype(str), ("H", "D"))))


def _restraint_numbers(g: dict | None) -> dict:
    g = g or {}
    g = dict(g)
    if g.get("contact_score_riding") is None:           # (geometry stored by an older job: the count under its old name)
        g["contact_score_riding"] = g.get("clash_score")
    return {k: round(float(g[src]), d) for k, src, d in RESTRAINT_KEYS if g.get(src) is not None}


def improvement_line(cmp: dict) -> str:
    """'Q 0.41 → 0.45 (+0.04), CC_mask 0.80 → 0.85, clashscore 7.0 → 2.3, Rama outliers 0.36 → 0.10 %' (input → refined)."""
    rows = {r["key"]: r for r in cmp.get("summary", [])}
    out = []
    for k, lab, d, u in IMPROVEMENT:
        r = rows.get(k)
        if not r or r.get("a") is None or r.get("b") is None:
            continue
        t = f"{lab} {r['a']:.{d}f} → {r['b']:.{d}f}{u}"
        if k == "q_mean":
            t += f" ({r['b'] - r['a']:+.{d}f})"
        out.append(t)
    return ", ".join(out)


def _report_failed(summ: dict, warnings: list, part: str, e: BaseException, what: str, then: str):
    """A report of a finished refinement that failed (part: report / input_report): one warning, and the summary's
    validation_failed [{part, error}]. The error's frames are let go and the GPU cache emptied, so that what follows
    has the memory back."""
    summ.setdefault("validation_failed", []).append(dict(part=part, error=f"{type(e).__name__}: {e}"[:500]))
    warnings.append(f"{what} could not be made ({type(e).__name__}), so {then}")
    e.__traceback__ = None
    try:
        gpu.empty_cache()
    except Exception:                           # noqa: BLE001 - after a device error the cache stays as it is
        pass


def _drop(job: Job, names):
    """Remove the job's files of these names, if any (a report that failed part-way)."""
    for nm in names:
        f = job.find(nm)
        if f:
            try:
                os.remove(f)
            except OSError:
                pass


def _unchanged(model, refined) -> bool:
    """The job's model is its input as given (heavy atoms: the same atoms in the same order, coordinates, B and
    occupancy): a job of edits with none (Exemplar's scored model: RefineModel edits = the model itself)."""
    a = input_model(model)
    if len(a) != len(refined):
        return False
    try:
        return (all(np.array_equal(np.asarray(getattr(a, k)).astype(str), np.asarray(getattr(refined, k)).astype(str))
                    for k in ("chain", "resseq", "resname", "name", "element"))
                and np.allclose(np.asarray(a.xyz, np.float64), np.asarray(refined.xyz, np.float64), rtol=0, atol=1e-4)
                and np.allclose(np.asarray(a.b, np.float64), np.asarray(refined.b, np.float64), rtol=0, atol=1e-3)
                and np.allclose(np.asarray(a.occ, np.float64), np.asarray(refined.occ, np.float64), rtol=0, atol=1e-3))
    except (AttributeError, TypeError, ValueError):
        return False


def write_input_report(project: Project, X: dict, s: RefineModelSettings, refined: dict, start: dict | None,
                       final: dict | None, out, log=print, same: dict | None = None) -> dict:
    """The input model scored as the refined one was (modelval.report: same map, half maps, resolution, local
    resolution and the refined report's contour; each model in its own model mask of the same radius):
    report_input.json + residues_input.csv, and compare_input.json = modelval.compare_reports(input, refined) with the
    restraints' numbers of both. refined: the refined model's report.json contents; out(name) -> path. same: that
    report itself when the job's model is the input unchanged (_unchanged): the same numbers, not computed a second
    time (13 of 29 s for 6CVM's 37k atoms). Returns {input: the input's numbers, compare, improvement: the one-line
    summary}."""
    from . import modelval as mv
    if same is not None:
        payload = json.loads(json.dumps(same))
        payload["summary"] = dict(payload.get("summary") or {}, **_restraint_numbers(start))
        payload["summary"]["contour_source"] = "the refined model's"
        log("[refine] the input model is the job's model unchanged: its report is the job's own")
    else:
        tg = X["tg"]
        contour = (refined.get("summary") or {}).get("contour", tg["contour"])
        rep = mv.report(X["vol"], input_model(X["model"]), X["apix"], tg["origin"], X["h1"], X["h2"], X["res"],
                        s.use_half, 3.0, s.q_scores, tg["localres"], contour, True, log=log, plddt=X.get("plddt"),
                        all_atom=getattr(s, "all_atom", True), ccd=mv.project_ccd(project, log))
        rep["summary"].update(_restraint_numbers(start))
        rep["summary"]["contour_source"] = "the refined model's"
        payload = mv._jsonable(mv.report_payload(project, rep, X["path"], X["src"], X["apix"]))
    with open(out("report_input.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    mv.write_residues_csv(out("residues_input.csv"), payload["residues"])
    b = dict(refined, summary=dict(refined.get("summary") or {}, **_restraint_numbers(final)))
    cmp = mv.compare_reports(payload, b)
    cmp["other"] = "input model"
    with open(out("compare_input.json"), "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(cmp), f)
    line = improvement_line(cmp)
    log(f"[refine] input → refined: {line}")
    return dict(input={r["key"]: r["a"] for r in cmp["summary"] if r.get("a") is not None}, compare=cmp, improvement=line)


def _input_dir(job: Job) -> str:
    return os.path.join(job.data_path, "model_input")


def input_state(project: Project, job) -> dict:
    """The input model's report of a RefineModel job: the job's own files, or those computed on request
    (data/NNN/model_input/), or a computation running / failed. File paths relative to the project."""
    j = project.job(job)
    own = {n: j.find(n) for n in INPUT_FILES}
    if all(own.values()):
        return dict(state="done", source="job", files={n: project.rel(p) for n, p in own.items()})
    d = _input_dir(j)
    got = {n: os.path.join(d, n) for n in INPUT_FILES}
    if all(os.path.exists(p) for p in got.values()):
        return dict(state="done", source="request", files={n: project.rel(p) for n, p in got.items()})
    try:
        with open(os.path.join(d, "progress.json"), encoding="utf-8") as f:
            p = json.load(f)
    except (OSError, ValueError):
        return dict(state="none")
    if p.get("state") == "running":
        from .project import is_process_alive
        if not is_process_alive(p.get("pid")):
            p.update(state="failed", error=p.get("error") or "the computation stopped")
    return p


def _progress(job: Job, **kw):
    d = _input_dir(job)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "progress.json.tmp"), "w", encoding="utf-8") as f:
        json.dump(kw, f)
    pathmap.replace(os.path.join(d, "progress.json.tmp"), os.path.join(d, "progress.json"))


def start_input_report(project: Project, job) -> dict:
    """input_report in a process of its own (never in the dashboard's request threads), one per job."""
    import subprocess
    import sys
    j = project.job(job)
    if j.type != "RefineModel" or j.status != "finished":
        raise ValueError(f"{j.name}: a finished Refine model in map job")
    st = input_state(project, j)
    if st.get("state") in ("done", "running"):
        return st
    if not j.find("report.json"):
        raise ValueError(f"{j.name} has no report of the refined model (validate was off)")
    env = dict(os.environ)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    os.makedirs(_input_dir(j), exist_ok=True)
    with open(os.path.join(_input_dir(j), "compute.log"), "ab") as lg:
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        pr = subprocess.Popen([sys.executable, "-m", "celeris.modelrefine", project.root, j.name], stdout=lg,
                              stderr=subprocess.STDOUT, env=child_env(env), start_new_session=True)
    _progress(j, state="running", pid=pr.pid, started=time.time())
    return input_state(project, j)


def input_report(project: Project, job, log=print) -> dict:
    """For a finished RefineModel job without them (older jobs): the input model's report, cached in
    data/NNN/model_input/, and the job's summary given `input` and `improvement` (the job list's line)."""
    from . import ligandcif as lc
    from . import restraints as rs
    j = project.job(job)
    f = j.find(lc.LIST)                          # (the dictionaries the job refined with: the input scored with them too)
    mons, _ = lc.load(lc.listed(os.path.dirname(f)), log) if f else ({}, [])
    with rs.using_monomers(mons), rs.using_ccd(lambda n: lc.ccd_monomer(project, n, fetch=True, log=log)):
        return _input_report(project, j, log)


def _input_report(project: Project, job, log=print) -> dict:
    from . import modelval as mv
    j = project.job(job)
    s = settings_of(j, RefineModelSettings)
    ref = j.find("report.json")
    if not ref:
        raise ValueError(f"{j.name} has no report of the refined model (validate was off)")
    with open(ref, encoding="utf-8") as f:
        refined = json.load(f)
    summ = project.summary_of(j)
    X = _setup(project, j, s, log=log)
    d = _input_dir(j)
    os.makedirs(d, exist_ok=True)
    part = lambda n: os.path.join(d, n + ".part")             # noqa: E731 - the three appear at once, when done
    got = write_input_report(project, X, s, refined, summ.get("start_geometry"), summ.get("final_geometry"), part, log=log)
    for n in INPUT_FILES:
        pathmap.replace(part(n), os.path.join(d, n))
    project.write_summary(j, mv._jsonable(dict(summ, input=got["input"], improvement=got["improvement"])))
    return got


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the input model's report of a finished Refine model in map job")
    ap.add_argument("root")
    ap.add_argument("job")
    a = ap.parse_args(argv)
    prj = Project(a.root)
    j = prj.job(a.job)
    t0 = time.time()
    try:
        input_report(prj, j)
    except Exception as e:                       # noqa: BLE001 - said on the page
        _progress(j, state="failed", error=f"{type(e).__name__}: {e}")
        raise
    _progress(j, state="done", seconds=round(time.time() - t0, 1))


RESTRAINTS_NAME = "Celeris (restraint_data/monomers.json.gz)"   # (the PDB record: "CELERIS", wrapped to 80 columns)
RESTRAINTS_CDL = "CDL v1.2"


def restraints_record(kind, as_given=False) -> str:
    """The restraints a RefineModel model was refined with, as its file's REMARK 3 / _refine record says them
    ("" for a model scored as given): validators measure a model against the targets named there (phenix.molprobity
    switches to the conformation-dependent library only when the record names "CDL", as Phenix's own models' do)."""
    if as_given or not kind:
        return ""
    return f"{RESTRAINTS_NAME} + {RESTRAINTS_CDL}" if kind == "cdl" else RESTRAINTS_NAME


@logged
def run_refine_model(project: Project, job, log=print) -> dict:
    """The job: its ligand restraint dictionaries (ligandcif.py: the `ligand_restraints` setting's files and the
    dictionaries of the job it starts from) copied into its folder and used for the whole run, then _run_refine_model."""
    from . import ligandcif as lc
    from . import restraints as rs
    job = project.job(job)
    s = settings_of(job, RefineModelSettings)
    mons, recs = lc.keep_with_job(job, lc.job_files(project, job, getattr(s, "ligand_restraints", "")), log)
    k = float(getattr(s, "restraint_sigma_scale", 1.0) or 1.0)
    if k != 1.0:
        log(f"[refine] restraint sigmas {k:g} x the measured spread (the setting this job was made with)")
    # a ligand neither the library nor a dictionary has: the PDB CCD's ideal geometry (ligandcif.ccd_monomer; offline or
    # without an entry, its own input geometry as before - restraints.describe names which); its sigmas are its own
    # (ligandcif.from_ccd), never scaled by the library's factor
    with rs.using_monomers(mons), rs.using_sigma_scale(k), \
            rs.using_ccd(lambda n: lc.ccd_monomer(project, n, fetch=True, log=log)):
        return _run_refine_model(project, job, log, ligand_restraints=recs)


def _run_refine_model(project: Project, job, log=print, ligand_restraints=None) -> dict:
    from . import modelval as mv
    job = project.job(job)
    s = settings_of(job, RefineModelSettings)
    t0 = time.time()
    X = _setup(project, job, s, log=log)
    path, model, tg, apix, res = X["path"], X["model"], X["tg"], X["apix"], X["res"]
    vol, h1, h2, src, warnings = X["vol"], X["h1"], X["h2"], X["src"], X["warnings"]
    target = vol
    if s.use_half:
        target = h1 if s.use_half == 1 else h2
        if target is None:
            raise ValueError(f"use_half {s.use_half}: this map job has no half maps")
    if str(s.truncate or "off").lower() != "off" and s.truncate_res_a and tg["localres"] is None:
        raise ValueError(f"truncate_res_a {s.truncate_res_a:g}: the map job has no local-resolution map (Sharpen and "
                         "local resolution makes one); truncate every residue with truncate_res_a 0")
    log(f"[refine] {os.path.basename(path)}: {len(model):,} atoms, map {tg['name']} at {apix:.4f} A/px, {res} A"
        + (f", half map {s.use_half}" if s.use_half else ""))
    as_given = bool(s.edits) or bool(getattr(s, "score_only", False))     # scored as it is, not refined
    build = (bool(getattr(s, "build_side_chains", False)) or bool(getattr(s, "finalize", False))) and not as_given
    renamed = []
    if not as_given:                             # (the parked conformers keep their names, so their residues do)
        from .modelbuild import pdb_pair_names
        P = X["parked"]["model"] if X.get("parked") is not None else None
        model, renamed = pdb_pair_names(model, zip(P.chain, P.resseq) if P is not None else ())
        if renamed:
            # Keep X["model"] as read for the input report. Only the working copy is refined.
            log(f"[refine] {len(renamed)} residues had two like atoms under each other's name (Leu CD1 / CD2, Val CG1 / CG2, "
                f"Arg NH1 / NH2, OP1 / OP2): exchanged to the PDB's naming ({', '.join(renamed[:8])}"
                f"{', ...' if len(renamed) > 8 else ''})")
    if as_given:
        if str(getattr(s, "prior", "off") or "off").lower() != "off":
            log("[prior] the model is scored as given (edits / score_only): no refinement, no prior")
        src_m = None
        if not s.edits:                          # score_only: the model as the job read it (its chains, conformer, B)
            src_m = job.out("model_as_given.cif")  # with the other conformers conformer auto set aside (edited_result
            given = model if X.get("parked") is None else mv.unpark(model, X["parked"])    # parks them again)
            mv.write_cif(src_m, given, name=job.name)
        r = edited_result(project, job, s, model, log=log, src=src_m)
    else:
        from . import modelprior
        prior = modelprior.job_prior(project, s, X, job.params.get("model_job"), log=log)
        if prior and getattr(s, "use_half", 0):
            log("[prior] the prior restraints use no map: the free half stays free")
        r = refine_model(model, target, apix, res, tg["origin"], rotamers=s.rotamers, adp=s.adp and not build,
                         map_weight=s.map_weight or None, targets=dict(bond=s.target_bonds_a, angle=s.target_angles_deg),
                         morph=s.morph, morph_res=s.morph_resolution_a, morph_domains=s.morph_domains, log=log,
                         cdl=getattr(s, "cdl", False), flips=getattr(s, "peptide_flips", False),
                         b_max=getattr(s, "b_max", B_MAX), final_blur=getattr(s, "final_blur", None),
                         disulfides=getattr(s, "disulfides", "auto") or "auto", prior=prior,
                         global_fit=_global_opts(s), adp_atom=getattr(s, "adp_atom", None), adp_opts=adp_opts_of(s),
                         weights=dict(rama=float(getattr(s, "rama_weight", WEIGHTS["rama"])),
                                      rotamer_grid=float(getattr(s, "rotamer_outlier_weight", 0.0))),
                         ncs=ncs_options(s, tg, any("mirrored map" in w for w in warnings)))
    refined = r["model"]
    ss_bonded = list(r["topology"].ss)
    side = None
    if build:
        refined, side = side_chain_stage(project, job, s, X, refined, r, log=log)
    trunc = None
    if str(s.truncate or "off").lower() != "off":
        from . import sidechains as sc
        mv.write_cif(job.out("fitted_untruncated.cif"), refined, name=job.name,
                     restraints=restraints_record(r.get("summary", {}).get("restraints"), as_given), resolution=res)
        pre_trunc = refined
        refined, trunc = sc.apply_truncation(refined, s.truncate, tg["localres"], apix, tg["origin"], s.truncate_res_a, log=log)
    try:
        names = mv.source_entity_names(project, path, refined.chain)
    except Exception:                                   # noqa: BLE001 - names are a convenience
        names = {}
    refined.ss = ss_bonded                              # (side chains built / truncated: the pairs whose SG atoms remain are written)
    unparked = None
    if X.get("parked") is not None and not as_given:    # (a saved edit's model carries them already: edited_result)
        parked, unparked = X["parked"], {}
        if trunc is not None:                           # the other conformers truncated as their residues were
            parked, n_cut = mv.trim_parked(parked, pre_trunc, refined)
        refined = mv.unpark(refined, parked, unparked)
        if trunc is not None:
            unparked["truncated"] = n_cut
        refined.ss = ss_bonded
        log(f"[refine] {mv.parked_note(parked, unparked)}")
    restr = restraints_record(r.get("summary", {}).get("restraints"), as_given)
    mv.write_cif(job.out("fitted.cif"), refined, name=job.name, names=names, restraints=restr, resolution=res)
    mv.write_pdb(job.out("fitted.pdb"), refined, restraints=restr, log=log)
    with open(job.out("refinement.json"), "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(dict(history=r["history"], start=r["summary"]["start"], final=r["summary"]["final"])), f)
    sr = r["summary"]
    fin = sr["final"]
    summ = dict(model=pathmap.rel(path, project.root) if str(path).startswith(str(project.root)) else path,
                map=pathmap.rel(src, project.root) if str(src).startswith(str(project.root)) else src,
                atoms=sr["atoms"], riding_hydrogens=sr["riding_hydrogens"], residues=sr["residues"], links=sr["links"],
                self_restrained=sr["self_restrained"], ccd_restrained=sr.get("ccd_restrained") or [],
                map_weight=sr["map_weight"], refine_seconds=sr["seconds"],
                start_geometry=sr["start"], final_geometry=fin, bond_rmsd=round(fin["bond_rmsd"], 4), angle_rmsd=round(fin["angle_rmsd"], 2),
                rama_favoured_pct=round(fin["rama_favoured_pct"], 2), rama_outliers_pct=round(fin["rama_outliers_pct"], 2),
                clash_score_riding=round(fin["contact_score_riding"], 2),
                use_half=s.use_half, origin_a=[float(x) for x in tg["origin"]], apix=round(apix, 5), box=int(tg["map"].shape[0]),
                restraints=sr.get("restraints", "geostd"), geometry_against="geostd")
    for k in ("final_cdl", "peptide_flips", "b_bound", "b_spread", "b_max", "final_blur", "disulfides", "ncs"):
        if k in sr:
            summ[k] = sr[k]
    stall = stall_warning(r.get("history"))            # (levels the optimiser could not move: refine_model's lv["stalled"])
    if stall:
        summ["stalled_levels"] = [float(h["res"]) for h in r["history"] if h.get("stalled")]
        warnings.append(stall)
    if renamed:
        summ["atom_names_exchanged"] = dict(residues=len(renamed), listed=renamed[:50])
    if unparked is not None:                     # the other alternate conformers: written back / dropped / truncated
        summ["alternate_conformers"] = unparked
        if unparked.get("dropped"):
            warnings.append(mv.parked_note(X["parked"], unparked))
    bb = sr.get("b_bound") or {}
    if bb.get("share_near_bound", 0) > 0.05:
        warnings.append(f"{100 * bb['share_near_bound']:.0f} % of residues have B near the bound ({bb['b_max']:g} A^2): "
                        "weak or misplaced parts there add little to CC_mask - read Q and the per-residue scores")
    if sr["self_restrained"]:
        warnings.append(f"no library entry for {', '.join(str(x) for x in sr['self_restrained'])}: restrained to their input geometry")
    payload = None
    if s.validate:
        # the model is written: a report that fails (out of memory on a fine map) leaves the job finished with the
        # model, says which report failed and records it in the summary (validation_failed)
        try:
            rep = mv.report(vol, refined, apix, tg["origin"], h1, h2, res, s.use_half, 3.0, s.q_scores, tg["localres"], tg["contour"], True,
                            log=log, plddt=X.get("plddt"), all_atom=getattr(s, "all_atom", True),
                            ccd=mv.project_ccd(project, log))
            rs_ = rep["summary"]
            numbers = {k: v for k, v in rs_.items() if k not in summ and k != "seconds"}
            said = [w for w in mv.warnings_for(rs_) if "Fit model" not in w]
            payload = mv.write_report(project, job, rep, job.out("fitted.cif"), src, apix, tg["origin"], f"{job.name} - {os.path.basename(path)}")
            summ.update(numbers)                # (the report's numbers once its files are written)
            warnings += said
        except Exception as e:                  # noqa: BLE001 - the refinement finished: its model stays
            payload = None
            _drop(job, REPORT_FILES)
            _report_failed(summ, warnings, "report", e, "the refined model's validation report",
                           "the model was written without it: run ModelValidate on it")
        if payload is not None:
            try:
                mv.write_trace(job.out("model_trace.json"), refined, apix, tg["origin"], pathmap.rel(src, project.root) if str(src).startswith(str(project.root)) else src, rep)
            except Exception as e:              # noqa: BLE001 - the model and its report are written
                _drop(job, ("model_trace.json",))
                _report_failed(summ, warnings, "trace", e, "the model trace of the refined model",
                               "the model and its report were written without it")
    if payload is not None:
        # the input model scored the same way: input and refined side by side (the page's Numbers, the job list's line);
        # a job of edits whose model is its input unchanged (Exemplar's scored model) reuses the report it just made
        same = as_given and _unchanged(X["model"], refined)
        try:
            got = write_input_report(project, X, s, mv._jsonable(payload), sr["start"], fin, job.out, log=log,
                                     same=mv._jsonable(payload) if same else None)
            summ.update(input=got["input"], improvement=got["improvement"])
        except Exception as e:                  # noqa: BLE001 - the refined model and its report are written
            _drop(job, INPUT_FILES)             # (no partial file for prior_report or the page to read)
            _report_failed(summ, warnings, "input_report", e, "the input model's report",
                           "the refined model and its report were written without the comparison")
    else:
        summ["rotamer_outliers_pct"] = round(fin["rotamer_outliers_pct"], 2)
    if r.get("prior_rows") is not None:
        summ["prior"] = prior_report(job, r, mv._jsonable(payload) if payload is not None else None, log=log)
    if X.get("plddt_b"):
        summ["predicted_b"] = X["plddt_b"]
    if X.get("chain_support"):
        summ["chain_support"] = X["chain_support"]
    if as_given:
        summ.update(r["summary"]["edited"])
        if summ.get("free_half_used"):
            warnings.append(summ["free_half_used"])
    if side is not None:
        summ["side_chains"] = side
        if side.get("buildable") and not side.get("held_out"):
            why = (f"half map {s.use_half}, so that the other half stays free" if s.use_half else "no half maps")
            warnings.append(f"side chains were tested on the map they were built against ({why}): the test is "
                            "in-sample and keeps more than a held-out one would")
    if trunc is not None:
        summ.update(truncation=trunc, atoms=int(len(refined)))
    if r["summary"].get("global_fit"):
        summ["global_fit"] = r["summary"]["global_fit"]
    if r["summary"].get("morph"):
        summ["morph"] = r["summary"]["morph"]
        mo = summ["morph"]
        if mo.get("ran") and not mo.get("undone"):
            # chains of >= 30 residues: a short peptide or a few ions read a noisy CC
            sized = [c for c in mo.get("chains") or [] if c.get("cc_refined") is not None and (c.get("residues") or 0) >= 30]
            best = max((c["cc_refined"] for c in sized), default=0.0)
            low = [c for c in sized if c["cc_refined"] < 0.5 * best]
            if low:
                warnings.append(f"after the morph and refinement {len(low)} chain(s) still fit poorly at {mo['resolution_a']:g} A "
                                f"(CC under half the best chain's: {', '.join(c['chain'] for c in low[:12])}"
                                + (" ..." if len(low) > 12 else "") + "): check them on the page")
    summ["warnings"] = warnings
    summ["seconds"] = round(time.time() - t0, 1)
    if ligand_restraints:                        # (the dictionaries refined with: ligandcif.keep_with_job)
        summ["ligand_restraints"] = [{k: r[k] for k in ("code", "file", "sha256", "counts")} for r in ligand_restraints]
    for w in warnings:
        log(f"[refine] warning: {w}")
    project.set_status(job, "finished", mv._jsonable(summ))
    return summ


def _global_opts(s) -> dict | None:
    """refine_model's global_fit from a job's settings (None: off)."""
    from . import globalfit
    if globalfit.mode_of(s) == "off":
        return None
    return dict(mode="on", starts=int(getattr(s, "global_starts", globalfit.STARTS) or globalfit.STARTS), seed=0)


def prior_report(job: Job, r: dict, payload: dict | None, log=print) -> dict:
    """The prior's per-residue report (prior_residues.csv, prior.json): how far each residue moved from the
    prediction after its domain's superposition, its pLDDT, and the input and refined models' Q / CC there
    (report_input.json; without validate: the moves alone). Returns the summary's `prior`."""
    from . import modelprior
    from . import modelval as mv
    given = None
    f = job.find("report_input.json")
    if payload is not None and f:
        with open(f, encoding="utf-8") as fh:
            given = (json.load(fh) or {}).get("residues")
    rows, counts = modelprior.table(r["prior_rows"], (payload or {}).get("residues"), given)
    modelprior.write_table(job.out("prior_residues.csv"), rows)
    summ = dict(r["summary"]["prior"], **counts)
    with open(job.out("prior.json"), "w", encoding="utf-8") as fh:
        json.dump(mv._jsonable(dict(summary=summ, residues=rows)), fh)
    low = [x["residue"] for x in rows if x["low_plddt"]]
    log(f"[prior] {summ.get('moved_over_1a', 0)} residues moved > {modelprior.MOVED_A:g} A from the prediction (each domain "
        f"superposed; median {summ.get('moved_median_a')} A): density supports {counts['moved_supported']}, not "
        f"{counts['moved_not_supported']}, unclear {counts['moved_unclear']}; {len(low)} residues under pLDDT "
        f"{modelprior.PLDDT_MIN:g} (unrestrained)")
    return summ


def side_chain_stage(project: Project, job: Job, s: RefineModelSettings, X: dict, refined, r: dict, log=print) -> tuple:
    """RefineModel's build_side_chains: sidechains.build_side_chains on the refined model (the side chains built against
    half map 1 and tested on half map 2; with use_half built, tested and polished on that half alone, so that the other
    stays free for the report's FSC_free; in-sample without half maps), then the B
    factors (adp) of the model with them, and the job's final geometry again. Writes side_chains.csv / .json. Returns
    (model, summary)."""
    from . import modelval as mv
    from . import restraints as rs
    from . import sidechains as sc
    tg = X["tg"]
    smp = None
    if not s.side_chain_sequence.strip():
        try:
            from . import sample as sample_mod
            smp = sample_mod.read(project)
        except Exception:                                   # noqa: BLE001 - a sample problem never fails the job
            smp = None
    names = sc.identities(refined, s.side_chain_sequence, smp)
    if names:
        log(f"[sidechains] {len(names)} residues named by the sequence (UNK / poly-Ala)")
    if getattr(s, "finalize", False):
        from . import modelfinalize as mfin
        fo = mfin.finalize(refined, X["vol"], X["apix"], tg["origin"], X["res"], X["h1"], X["h2"], localres=tg["localres"],
                           sequence=s.side_chain_sequence, sample=smp, map_weight=r["summary"].get("map_weight") or 30.0,
                           max_res=s.side_chain_max_res_a, use_half=int(s.use_half or 0), cdl=getattr(s, "cdl", False),
                           log=log)
        out = dict(model=fo["model"], table=fo["side_table"] or [], summary=dict(fo["side_chains"] or {}))
        out["summary"]["finalize"] = fo["summary"]
        mfin.write_csv(job.out("finalize.csv"), fo["table"])
        with open(job.out("finalize.json"), "w", encoding="utf-8") as f:
            json.dump(mv._jsonable(dict(summary=fo["summary"], residues=fo["table"], before=fo["before"], after=fo["after"])), f)
    elif s.use_half:
        # refined against one half map: the other must stay free (the report's FSC_free) - built, tested and polished
        # on the work half alone, in-sample
        work = X["h1"] if s.use_half == 1 else X["h2"]
        out = sc.build_side_chains(refined, work, X["apix"], tg["origin"], X["res"], localres=tg["localres"],
                                   map_weight=r["summary"].get("map_weight") or 30.0, names=names, log=log,
                                   rule=dict(max_res=s.side_chain_max_res_a), cdl=getattr(s, "cdl", False),
                                   in_sample=f"half map {s.use_half} alone, the other kept free for the report")
        out["summary"]["test"] = f"half map {s.use_half} (the refinement's; the other half kept free)"
    else:
        out = sc.build_side_chains(refined, X["vol"], X["apix"], tg["origin"], X["res"], X["h1"], X["h2"],
                                   work_half=1, localres=tg["localres"],
                                   map_weight=r["summary"].get("map_weight") or 30.0, names=names, log=log,
                                   rule=dict(max_res=s.side_chain_max_res_a), cdl=getattr(s, "cdl", False))
    m = out["model"]
    dev = mv._dev()
    T = rs.build(m, disulfides=getattr(s, "disulfides", "auto") or "auto")   # (the job's setting, as refine_model ran)
    if s.adp:
        adp_rep = {}
        target = X["vol"] if not s.use_half else (X["h1"] if s.use_half == 1 else X["h2"])
        b_max = getattr(s, "b_max", B_MAX)
        Bs = refine_adp(T, np.asarray(T.x0, np.float64), target, X["apix"], tg["origin"], dev, res=X["res"], log=log, b_max=b_max, atom=getattr(s, "adp_atom", None),
                       opts=adp_opts_of(s), report=adp_rep)
        st = r.get("symmetry_tie")
        if st is not None:                       # strict symmetry: the copies' B (refine_model ran adp off)
            same = len(Bs) == len(st["atoms"][0]) and all(np.array_equal(np.asarray(a).astype(str)[:T.n], b) for a, b in
                                                           zip((T.model.chain, T.model.resseq, T.model.name), st["atoms"]))
            if same:                             # the atoms the copies were tied with (no side chain built): one B, as
                from . import ncsrestraints as nr   # refine_model gives them
                fitted = nr.b_spread(st["groups"], np.asarray(Bs, np.float64), st["tied"])
                Bs = st["tie"].share(np.asarray(Bs, np.float64))
                adp_rep = adp_report(T, Bs)      # (the B written, as refine_model reports it)
                if isinstance(r["summary"].get("ncs"), dict):
                    r["summary"]["ncs"]["b_copies"] = dict(fitted=fitted, shared=nr.b_spread(st["groups"], Bs, st["tied"]))
            else:
                log("[refine] the model's atoms changed after the copies were tied (side chains built, or alternate conformers "
                    "written back), so each copy has its own B here; turn build_side_chains off to keep the copies identical "
                    "and give them one B.")
        m.b = np.asarray(Bs, np.float32)
        r["summary"]["b_bound"] = b_bound(T, np.asarray(Bs), b_max, log=log)   # the B the job writes (refine_model ran adp off)
        r["summary"]["b_spread"] = adp_rep
    r["summary"].update(final=validate_fast(rated(rs.Tensors(T, dev), T.x0), torch.as_tensor(T.x0, device=dev)), atoms=int(T.n),
                        riding_hydrogens=int(T.n_h))
    if out["table"]:
        sc.write_csv(job.out("side_chains.csv"), out["table"])
    with open(job.out("side_chains.json"), "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(dict(summary=out["summary"], residues=out["table"])), f)
    summ = dict(out["summary"])
    summ["named_by_sequence"] = len(names)
    return m, summ


def edited_result(project: Project, job: Job, s: RefineModelSettings, source, log=print, src: str | None = None) -> dict:
    """A job of saved edits (s.edits, modelzone.save_as_job): refine_model's result without refining - the edited model
    (copied into this job as edited_input.cif), the restraints' geometry of the model it was made from and of the edited
    one, the map weight of the job edited. src: the model file itself instead of s.edits (score_only: the job's model
    as given)."""
    import shutil
    from . import modelval as mv
    from . import restraints as rs
    t0 = time.perf_counter()
    given = src is not None
    if src is None:
        src = pathmap.join(project.root, s.edits)
        if not os.path.exists(src):
            raise ValueError(f"the edited model {s.edits} is missing")
    own = job.out("edited_input.cif")
    if os.path.abspath(src) != os.path.abspath(own):
        shutil.copyfile(src, own)
    m, parked_e = mv.park_alternates(input_model(mv.read_model(own)))   # (the editor writes alternates back: kept aside
    base = mv.park_alternates(input_model(source))[0]                  #  for the restraints, returned with the model)
    dev = mv._dev()
    info = {}
    side = os.path.join(os.path.dirname(src), os.path.basename(src).rsplit(".", 1)[0] + ".json")
    if os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            info = json.load(f)
    ss_mode = "auto"
    if isinstance(info.get("disulfides"), list):     # the editor's own list (modelzone.save_as_job): exactly those
        m.ss, ss_mode = [tuple(p) for p in info["disulfides"]], "list"
    T = rs.build(m, disulfides=ss_mode)
    final = rs.validate(rated(rs.Tensors(T, dev), T.x0), torch.as_tensor(T.x0, device=dev))
    if given and ss_mode == "auto":            # score_only: the model it was made from is this model (built once)
        T0, start = T, final
    else:
        T0 = rs.build(base)
        start = rs.validate(rated(rs.Tensors(T0, dev), T0.x0), torch.as_tensor(T0.x0, device=dev))
    mj = job.params.get("model_job")
    w = (project.summary_of(project.job(mj)) or {}).get("map_weight") if mj not in (None, "", 0) else None
    # atoms matched by chain, residue number, residue and atom name (the edits may add, remove or rename atoms)
    def keys(mm):
        return np.char.add(np.char.add(np.char.add(mm.chain.astype(str), ":"), mm.resseq.astype(str)),
                           np.char.add(np.char.add(":", mm.resname.astype(str)), np.char.add(":", mm.name.astype(str))))
    common, im, ib = np.intersect1d(keys(m), keys(base), return_indices=True)
    moved = np.linalg.norm(np.asarray(m.xyz, float)[im] - np.asarray(base.xyz, float)[ib], axis=1)
    edited = dict(edited_from=info.get("source") or (project.job(mj).name if mj not in (None, "", 0) else ""),
                  edits=int(info.get("edits", 0)), atoms_moved=int((moved > 1e-3).sum()),
                  moved_max_a=round(float(moved.max()) if len(moved) else 0.0, 3),
                  atoms_added=int(len(m) - len(common)), atoms_removed=int(len(base) - len(common)))
    if info.get("free_half_used"):
        edited["free_half_used"] = info["free_half_used"]
    if info.get("keep_as_is"):                 # the edit session's residues kept as is (fix all): the job's editor keeps them
        with open(job.out("keep_as_is.json"), "w", encoding="utf-8") as f:
            json.dump(info["keep_as_is"], f)
    if info.get("restraints"):                 # the edit session's own restraints (modelrestr): kept with the job, and an
        with open(job.out("edit_restraints.json"), "w", encoding="utf-8") as f:      # editing session of this job starts with them
            json.dump(info["restraints"], f)
        edited["edit_restraints"] = info.get("restraint_counts") or {}
    log(f"[refine] edited model from {edited['edited_from']}: {edited['edits']} edits, {edited['atoms_moved']} atoms moved "
        f"(at most {edited['moved_max_a']} A), {edited['atoms_added']} added, {edited['atoms_removed']} removed; not refined")
    m.ss = list(T.ss)
    disulfides = ss_summary(T, m, T.x0)        # (the topology's atoms: before the other conformers are back among them)
    if parked_e is not None:
        m = mv.unpark(m, parked_e)
        m.ss = list(T.ss)
    summ = dict(atoms=int(T.n), riding_hydrogens=int(T.n_h), residues=len(T.res_name), links=T.links,
                self_restrained=sorted(set(T.self_restrained)), dropped_input_hydrogens=0, start=start, final=final,
                disulfides=disulfides,
                map_weight=w, seconds_coordinates=0.0, seconds=round(time.perf_counter() - t0, 1), edited=edited)
    return dict(model=m, summary=summ, history=[], topology=T)


def key(s: dict) -> str:
    if s.get("bond_rmsd") is None:
        return ""
    if s.get("improvement"):                 # input → refined, the numbers that say whether it helped
        pre = f"edited ({s.get('edits', 0)} edits): " if s.get("edited_from") else ""
        gl = s.get("global_fit") or {}
        if gl.get("kept") and gl.get("used", True):
            pre += f"global fit ({gl.get('domains', 0)} domains, {gl.get('moved_over_3a', 0)} residues > 3 Å) · "
        mo = s.get("morph") or {}
        if mo.get("ran") and not mo.get("undone"):
            pre += f"morphed ({mo.get('moved_over_3a', 0)} residues > 3 Å) · "
        sc = s.get("side_chains") or {}
        if sc.get("candidates"):
            pre += f"{sc.get('built', 0)} of {sc['candidates']} side chains built · "
        tr = s.get("truncation") or {}
        if tr.get("residues"):
            pre += f"{tr['residues']} truncated to {str(tr.get('level', '')).upper()} · "
        pr = s.get("prior") or {}
        if pr.get("mode"):
            pre += (f"prior: {pr.get('domains') or 0} domains, {pr.get('restraints') or 0:,} restraints · " if pr["mode"] != "rigid"
                    else f"prior: {pr.get('domains') or 0} domains (rigid) · ")
        tm = s.get("trimmed") or {}               # (older job summaries that hold removed residues)
        if tm.get("residues"):
            pre += f"{tm['residues']} unsupported residues removed · "
        return pre + s["improvement"] + warn_mark(s)
    out = f"bonds {s['bond_rmsd']:.3f}, angles {s['angle_rmsd']:.2f}"
    if s.get("cc_mask_phenix") is not None:
        out += f" · CC {s['cc_mask_phenix']:.3f}"
    if s.get("q_mean") is not None:
        out += f" · Q {s['q_mean']:.2f}"
    return out + warn_mark(s)


def spec():
    """The RefineModel entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("RefineModel", "an atomic model refined against a map on the GPU: restraints for protein (Celeris's own, measured in "
                   "PDB entries), nucleic acids, glycans and their links, Top8000 Ramachandran and rotamers, riding hydrogens in the contacts, blur cascade, "
                   "whole-model map weight, one bounded B per residue; then the model-vs-map report", RefineModelSettings,
                   (Input("map", (), optional=True, kind="map", doc="the map the model is refined against (or map_path)"),
                    Input("model_job", MODEL_JOBS, optional=True, require=("model",), doc="a job holding the model (a fit); or the model setting"),
                    Input("ligand_job", ("LigandRestraints",), optional=True, many=True, exact=True,
                          doc="Ligand restraints jobs: their dictionaries restrain the model's ligands of the same code "
                              "(in place of the library's entry of that code, if any)")),
                   refine_model_job, run_refine_model, key=key,
                   figures=("model_fsc.png", "residue_scores.png", "ramachandran.png"), holds=("model",))


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    _main()
