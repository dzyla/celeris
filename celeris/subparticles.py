# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Localized reconstruction: sub-particles of a symmetric particle as particles of their own (the idea of Ilca et al.
2015, Nat Commun 6:8843; our own code).

A refinement of a large symmetric assembly (an icosahedral capsid, a D7 chaperonin ...) averages every symmetry copy
of each part; a feature that breaks the symmetry (a portal or a fibre at one vertex, a protein bound to some capsomers,
a flexible spike) is smeared over all copies. SubParticles cuts each copy of a chosen part out of every particle image
as an image of its own, with its own pose, so the part can be reconstructed, refined (C1 or its own local symmetry)
and classified in a small box like any particle:

    sub-particle vector v (A, map frame: from the map's centre to the part; picked on the map in the form, typed, or
    a MaskCreate mask's centre), operators S_k of the refinement's point group, particle pose A, shift t:
      position in the image     (A S_k v)_xy + t                  (A: image = A @ map, RELION's convention)
      orientation               A S_k R_v^T                       (R_v turns v onto z when align_z: a local n-fold
                                                                   axis along v is then the sub-particle's z axis)
      height along the beam     h = (A S_k v)_z
      defocus                   defocus + height_sign x h          (each part at its own depth; height_sign +1,
                                                                   measured on EMPIAR-10455: -1 was worse than none)
Copies that put v at the same place (v on a symmetry axis: the 5 copies of an icosahedral vertex) are one sub-particle
(unique); sub-particles can be dropped by the angle between v and the beam, by overlap with another sub-particle of the
same particle in projection, and when their box leaves the micrograph (or the particle box).

Images: cut from the micrographs at the sub-particle centres (source "micrographs": the box may be larger than the
particle box allows near its edge, no wrap-around) or from the particle images (source "particles": when the
micrographs are not in the project, e.g. imported particle stacks; the images as every reader sees them - an import's
sign, the optics a CtfRefine or an import applies on the fly - as Subtract reads them), normalised with the particle's
own background statistics either way. subtract: the rest of the particle - the map's projection minus the part inside
a sphere of diameter_a about v (or the mask of the vector) - is removed first, as Subtract does (per-shell scale of the
map to the data, a per-particle scale shrunk to the mean; each particle's own half map when the map job has half maps).

Output: a particle job (images + poses: rows (uid, copy), uid = the particle's, so every sub-particle of a particle
stays in its gold-standard half; copy = vector x |G| + k; columns vector, sym_copy, height_a, beam_angle_deg) with
per-row defocus, and - reconstruct - its localized reconstruction at those poses (reconstruct.backproject /
solve_halves, as Reconstruct: map, half maps, mask, FSC set, half-set record; a map job). Refine3D / LocalRefine /
Class3D / HeteroRefine take it as particles, poses and reference directly (its half maps start each half: jobs.
HALF_START_JOBS); duplicate_distance is 0 below it (its particles' duplicates were left out here).

    j = subparticles_job(project, poses=53, particles=None, map_=None, mask=None, s=SubParticlesSettings(
            vectors="410.2, 512.0, 640.0", diameter_a=140, box=192))
    run_subparticles(project, j)
"""
from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu, scratch
from .jobspec import params_of, settings_of
from .maputil import shared_band_job
from .project import PARTICLE_JOBS, Job, Project, logged

# poses of whole particles (not expanded: SymExpand / an expanded Subtract are refused, the expansion is done here)
POSE_TYPES = ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct", "Sieve",
              "ImportParticles")


@dataclass
class SubParticlesSettings:
    vectors: str = ""               # sub-particle centres on the map, separated by ";": "x, y, z" in A (picked on the
                                    # map in the form: from the map's corner, voxel i at i x pixel size), "mask" (the
                                    # centre of the mask input), or a Chimera marker file .cmm (last marker minus the
                                    # first, from the map centre: RELION localrec's files)
    origin: str = "corner"          # typed "x, y, z": from the map's "corner" (as the picker and ChimeraX at origin 0)
                                    # or from the box "centre"
    group: str = ""                 # point group the poses were refined in, whose copies are cut out (empty: the poses
                                    # job's own symmetry)
    snap_deg: float = 5.0           # a vector within this angle of a symmetry axis is moved onto it (a vertex picked by
                                    # hand); 0: as given
    unique: bool = True             # copies that put the vector at the same place (on a symmetry axis) are one
                                    # sub-particle: 12 vertices of an icosahedron, not 60
    random_copy: bool = True        # ... each takes a random one of those copies (they differ by a turn about the
                                    # vector): its views then cover every direction even when the poses lie in one
                                    # asymmetric unit; the first copy: EMPIAR-10455 vertices 27 % of the
                                    # directions in C1
    align_z: bool = True            # the sub-particle's frame turned so the vector is its z axis (a local n-fold along
                                    # it: refine with Cn); off: the map's own frame
    diameter_a: float = 0.0         # sub-particle diameter (A): its mask, the region kept by the subtraction (a sphere)
                                    # and the automatic box; 0: a mask input's size, else a quarter of the particle
    box: int = 0                    # sub-particle box (px at the particles' pixel size, even); 0: 1.5 x diameter_a
    source: str = "auto"            # "micrographs" (cut again from the micrographs), "particles" (from the particle
                                    # images), "auto" (the micrographs when their files are in the project)
    subtract: bool = True           # remove the rest of the particle (the map's projection outside the sub-particle)
    subtract_res_a: float = 0.0     # ... the map low-passed to this (A; 0: the map job's resolution, at least 2.5 x the
                                    # particles' pixel size and 4 A)
    height_defocus: bool = True     # each sub-particle's defocus corrected by its height along the beam
    height_sign: int = 1            # ... defocus + sign x height (A S v)_z (A: image = A @ map). EMPIAR-10455 hexon,
                                    # 3,000 particles: +1 3.87 A, no correction 4.12 A, -1 4.49 A (corrected masked FSC
                                    # 0.143; interpolated 3.82 / 4.09 / 4.47 A). A map of the wrong
                                    # hand reverses the heights (then -1 fits better: a test of the hand)
    min_angle_deg: float = 0.0      # keep sub-particles whose vector makes at least this angle with the beam (0: seen
                                    # along v, at the top or bottom of the particle; 90: at its side)
    max_angle_deg: float = 90.0     # ... and at most this
    overlap_a: float = 0.0          # drop sub-particles whose projected centre is closer than this (A) to another one
                                    # of the same particle (both: each image holds the other); 0: keep all
    inside: bool = True             # drop sub-particles whose box leaves the micrograph (source particles: the particle
                                    # box)
    max_particles: int = 0          # only this many particles (a random subset; 0: all) - large assemblies give
                                    # |G| sub-particles each
    reconstruct: bool = True        # reconstruct the sub-particles at their poses (the localized reconstruction: map,
                                    # half maps, mask, FSC) so refinements and classifications start from it
    local_sym: str = "C1"           # ... point group imposed on that reconstruction (about the sub-particle's z with
                                    # align_z; C1 for a symmetry-mismatched part)
    max_res_a: float = 0.0          # ... finest resolution loaded (0: Nyquist)
    sharpen: bool = True            # ... sharpen it and its local resolution, as a refinement does
    local_res: bool = False         # ... including the local resolution
    mtf: str = ""                   # ... detector MTF (RELION .star, "auto", "ideal") for the sharpening
    mtf_apix: float = 0.0           # ... the pixel size the MTF refers to (0: the map's)
    seed: int = 0                   # particle subset and half split of poses without halves
    dtype: str = "float16"          # precision of the sub-particle stacks
    particle_format: str = "project"  # particle stacks written as: "project" = the project's setting (Compute &
                                    # storage), "mrcs" (MRC), "int8" (.npy, 2x smaller than float16), "int8-zstd" (.i8z,
                                    # ~2.6x); stored resolved when the job is made (particlestore.py)
    batch: int = 128                # sub-particles per GPU batch
    gpus: str = "auto"              # GPU to use: "auto" (the one with most free memory) or a number like "1"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off


# --------------------------------------------------------------------------------------------- geometry
def rotation_to_z(v) -> np.ndarray:
    """R (3, 3) with R v / |v| = z: the shortest turn (about z x v); v along -z: a half turn about x."""
    u = np.asarray(v, np.float64) / max(np.linalg.norm(v), 1e-12)
    c = u[2]
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    a = np.cross(u, [0.0, 0.0, 1.0])
    s = np.linalg.norm(a)
    a /= s
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def symmetry_axes(sym: str) -> list[tuple[np.ndarray, int]]:
    """Rotation axes of a point group: (unit axis, order), each axis once (either sign)."""
    from .abinitio import symmetry_ops
    out = []
    for R in symmetry_ops(sym).double().numpy():
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
        if ang < 1.0:
            continue
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.linalg.norm(w) < 1e-6:                       # a half turn: an eigenvector of R + I
            M = R + np.eye(3)
            w = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        w = w / np.linalg.norm(w)
        n = int(round(360.0 / ang))
        for i, (a, m) in enumerate(out):
            if abs(abs(float(a @ w)) - 1) < 1e-6:
                out[i] = (a, max(m, n))
                break
        else:
            out.append((w, n))
    return out


def snap_vector(v, sym: str, max_deg: float) -> tuple[np.ndarray, int]:
    """v moved onto the nearest symmetry axis within max_deg (its length kept), and that axis' order (1: none)."""
    v = np.asarray(v, np.float64)
    r = np.linalg.norm(v)
    best = (None, 1, 180.0)
    for a, n in symmetry_axes(sym):
        for s_ in (1, -1):
            d = math.degrees(math.acos(max(-1.0, min(1.0, float(s_ * a @ v) / max(r, 1e-12)))))
            if d < best[2]:
                best = (s_ * a, n, d)
    a, n, d = best
    if a is None or r < 1e-6:
        return v, 1
    if d <= max_deg:
        return a * r, n
    return v, n if d < 0.5 else 1


def geometry(A0: torch.Tensor, t: np.ndarray, vectors: list, sym: str, align_z: bool = True, unique: bool = True,
             rng: np.random.Generator | None = None):
    """Every sub-particle of every particle: dict of arrays, one row per (particle i, vector j, operator k) kept -
    parent i, vector j, sym_copy k, pose A (A0 S_k R_j^T), offset (A0 S_k v_j)_xy + t (A, from the particle box
    centre), height (A0 S_k v_j)_z (A), beam angle (deg, 0..90, between A0 S_k v_j and z). unique: of copies whose
    S_k v_j coincide (within 1 A) one sub-particle: the first operator, or with rng a random one per particle (they
    differ by a turn about v: poses refined in one asymmetric unit, as RELION's, then still cover every view)."""
    from .abinitio import symmetry_ops
    ops = symmetry_ops(sym).double()
    S = len(ops)
    n = len(A0)
    A0d = A0.double()
    rows = []
    for j, v in enumerate(vectors):
        vt = torch.as_tensor(np.asarray(v, np.float64))
        pos = ops @ vt                                                  # (S, 3) the vector's copies in the map frame
        groups = []                                                     # operators putting v at the same place
        for k in range(S):
            g = next((g for g in groups if unique and float((pos[k] - pos[g[0]]).norm()) <= 1.0), None)
            if g is None:
                groups.append([k])
            else:
                g.append(k)
        R = torch.as_tensor(rotation_to_z(v) if align_z else np.eye(3))
        for g in groups:
            kk = np.full(n, g[0]) if rng is None or len(g) == 1 else np.asarray(g)[rng.integers(0, len(g), n)]
            Ak = A0d @ ops[torch.as_tensor(kk)]                         # (n, 3, 3)
            p = Ak @ vt                                                 # (n, 3)
            rows.append(dict(i=np.arange(n), j=np.full(n, j), k=kk, A=(Ak @ R.T).float(), p=p.numpy()))
    if not rows:
        raise ValueError("no sub-particle vectors")
    cat = {k: np.concatenate([r[k] for r in rows]) for k in ("i", "j", "k")}
    p = np.concatenate([r["p"] for r in rows])
    A = torch.cat([r["A"] for r in rows])
    o = np.lexsort((cat["k"], cat["j"], cat["i"]))                    # a particle's sub-particles together
    p = p[o]
    off = p[:, :2] + np.asarray(t, np.float64)[cat["i"][o]]
    nrm = np.linalg.norm(p, axis=1).clip(1e-9)
    ang = np.degrees(np.arccos(np.clip(np.abs(p[:, 2]) / nrm, 0, 1)))
    return dict(i=cat["i"][o], j=cat["j"][o], k=cat["k"][o], A=A[torch.as_tensor(o)], offset=off, height=p[:, 2],
                angle=ang, copy=(cat["j"][o] * S + cat["k"][o]), n_ops=S)


def overlapping(i: np.ndarray, off: np.ndarray, dist: float) -> np.ndarray:
    """Rows (sorted by parent i) whose projected centre lies closer than dist to another row of the same parent."""
    bad = np.zeros(len(i), bool)
    if dist <= 0 or not len(i):
        return bad
    from scipy.spatial import cKDTree
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    ends = np.r_[starts[1:], len(i)]
    for a, b in zip(starts, ends):
        if b - a < 2:
            continue
        pairs = cKDTree(off[a:b]).query_pairs(dist, output_type="ndarray")
        if len(pairs):
            bad[a + pairs.ravel()] = True
    return bad


# --------------------------------------------------------------------------------------------- vectors
def _map_files(project: Project, mj: Job | None) -> dict | None:
    if mj is None:
        return None
    from .jobinputs import map_paths
    try:
        m = map_paths(mj, 0, project)
    except Exception:                                   # noqa: BLE001 - a job without a map
        return None
    return m if m.get("map") or m.get("masked") else None


def read_cmm(path: str) -> np.ndarray:
    """A Chimera marker file: the vector from the first marker to the last (A)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    pts = [tuple(float(m.group(i)) for i in (1, 2, 3))
           for m in re.finditer(r'x="([-\d.eE+]+)"\s+y="([-\d.eE+]+)"\s+z="([-\d.eE+]+)"', txt)]
    if len(pts) < 2:
        raise ValueError(f"{path}: needs two markers (the map centre and the sub-particle)")
    return np.asarray(pts[-1]) - np.asarray(pts[0])


def parse_vectors(project: Project, spec: str, origin: str, map_n: int | None, map_apix: float | None,
                  masks: list) -> list[dict]:
    """Sub-particle vectors (A from the box centre, x y z) from the settings' text: dicts (v, how, mask: the region
    array of a mask vector at map_n / map_apix, or None)."""
    from .jobs import load_mask
    from .subtract import mask_geometry
    out = []
    for part in [x.strip() for x in str(spec or "").split(";") if x.strip()]:
        if part.lower().startswith("mask"):
            if not masks:
                raise ValueError("vectors 'mask': give the mask whose centre is the sub-particle (the mask input)")
            if map_n is None:
                raise ValueError("vectors 'mask' need the map (its box and pixel size)")
            for m in masks:
                arr = load_mask(project, m, map_n, map_apix)
                c, rad = mask_geometry(arr, map_apix)
                out.append(dict(v=np.asarray(c, np.float64), how=f"centre of mask {project.job(m).name}", mask=arr,
                                radius=rad))
            continue
        if part.lower().endswith(".cmm"):
            p = project.abs(part)
            out.append(dict(v=read_cmm(p), how=f"markers {os.path.basename(part)}", mask=None, radius=None))
            continue
        nums = [float(x) for x in re.split(r"[\s,]+", part) if x]
        if len(nums) != 3:
            raise ValueError(f"vector {part!r}: three numbers x, y, z (A)")
        v = np.asarray(nums, np.float64)
        if str(origin).lower().startswith("corner"):
            if map_n is None:
                raise ValueError("vectors from the map's corner need the map (its box and pixel size): give the map "
                                 "input, or set origin to 'centre'")
            v = v - (map_n // 2) * map_apix
        out.append(dict(v=v, how=f"point {part}", mask=None, radius=None))
    if not out:
        raise ValueError("vectors: pick the sub-particle centre(s) on the map, type x, y, z (A), or give a mask")
    return out


# --------------------------------------------------------------------------------------------- the job
def subparticles_job(project: Project, poses, particles, map_, mask, s: SubParticlesSettings, label: str = "") -> Job:
    """poses: the refinement of the whole particles (Refine3D, LocalRefine, HeteroRefine, Class3D, InitialModel,
    ImportParticles with 3D poses); particles: the particle images (default the refinement's); map_: the map in that
    frame for the picker, the subtraction and typed vectors (default the poses job's); mask: a MaskCreate job (or any
    job holding a mask) whose centre is a vector ("mask") and whose region the subtraction keeps there."""
    from .abinitio import symmetry_ops
    from .jobs import map_job
    q = project.job(poses)
    if q.type not in POSE_TYPES:
        raise ValueError(f"{q.name}: the poses come from a {', '.join(POSE_TYPES)} job")
    from .symalign import applied_sym
    sym = re.sub(r"\s+", "", str(s.group or applied_sym(project, q))).upper()
    symmetry_ops(sym)
    symmetry_ops(s.local_sym or "C1")
    if s.source not in ("auto", "micrographs", "particles"):
        raise ValueError(f"source {s.source!r}: auto, micrographs or particles")
    if s.box and s.box % 2:
        raise ValueError(f"box {s.box}: an even number of pixels")
    if not 0 <= s.min_angle_deg <= s.max_angle_deg <= 90:
        raise ValueError("angles: 0 <= min_angle_deg <= max_angle_deg <= 90")
    if int(s.height_sign) not in (-1, 1):
        raise ValueError("height_sign: -1 or 1")
    if q.type == "ImportParticles" and q.status == "finished" and "rot" not in project.table(q, "particles").columns:
        raise ValueError(f"{q.name} has no 3D poses (its input had none)")
    if particles in (None, "", 0) and not q.params.get("particles"):
        raise ValueError(f"{q.name} has no particles yet")
    p = project.job(particles) if particles not in (None, "", 0) else project.job(q.params["particles"])
    m = None
    if map_ not in (None, "", 0):
        m = project.job(str(map_).split(":")[0])
    elif q.type != "ImportParticles":
        from .jobs import whole_map_job      # (the map it subtracts with holds the whole particle: not a LocalRefine's)
        m = whole_map_job(project, q)
    masks = [project.job(mask)] if mask not in (None, "", 0) else []
    ins = [p, q] + ([m] if m is not None else []) + masks
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    nv = len([x for x in str(s.vectors).split(";") if x.strip()]) or len(masks)
    # params "sym": the symmetry of the job's own map (what a refinement started from it compares with)
    params = dict(params_of(s), group=sym, sym=str(s.local_sym or "C1").upper(), poses=q.id, particles=p.id,
                  map=None if m is None else m.id, mask=masks[0].id if masks else None)
    if not str(s.vectors).strip():
        if not masks:
            raise ValueError("vectors: pick the sub-particle centre(s) on the map, type x, y, z (A), or give a mask")
        params["vectors"] = "mask"
    return project.new_job("SubParticles", params, ins,
                           label or f"{sym}_{nv}v{'_sub' if s.subtract else ''}{f'_{s.box}px' if s.box else ''}_on{q.id:03d}")


def _choose_device(gpus: str):
    from .cli import pick_devices
    from .engine import gpu_free
    if gpus not in ("auto", "", None):
        return torch.device(pick_devices(gpus, 1)[0])
    if not gpu.count():
        return torch.device("cpu")
    return gpu.device(max(gpu.usable(), key=lambda i: gpu_free(gpu.device(i))))


def _lowpass(n: int, apix: float, res_a: float, dev) -> torch.Tensor:
    """Raised-cosine low-pass (fftn grid of an n^3 box): 1 to 0.9 / res, 0 from 1 / res."""
    from .maputil import kgrid3
    k = kgrid3(n, dev, half=False) / (n * apix)
    k1, k0 = 1.0 / res_a, 0.9 / res_a
    return torch.where(k <= k0, 1.0, torch.where(k >= k1, 0.0, 0.5 + 0.5 * torch.cos(math.pi * (k - k0) / (k1 - k0))))


def _resample(vol: torch.Tensor, apix: float, coords: torch.Tensor) -> torch.Tensor:
    """Trilinear samples of a map (n^3, centre voxel n//2, pixel size apix) at points (..., 3) x y z in A from its
    centre (0 outside)."""
    n = vol.shape[0]
    g = (coords / apix + n // 2) / (n - 1) * 2 - 1                    # align_corners=True: index i -> -1 + 2 i / (n-1)
    s = torch.nn.functional.grid_sample(vol[None, None], g.reshape(1, 1, 1, -1, 3).float(), mode="bilinear",
                                        padding_mode="zeros", align_corners=True)
    return s.reshape(coords.shape[:-1])


def local_map(vol: torch.Tensor, apix: float, v, R: np.ndarray, nb: int, apix_b: float) -> torch.Tensor:
    """The map around v in the sub-particle frame: L(r') = vol(R^T r' + v) on an nb^3 grid at apix_b (centre nb//2)."""
    dev = vol.device
    r = (torch.arange(nb, device=dev, dtype=torch.float32) - nb // 2) * apix_b
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    rp = torch.stack([x, y, z], -1)                                    # (nb, nb, nb, 3) x y z
    Rt = torch.as_tensor(R, dtype=torch.float32, device=dev)
    pts = rp @ Rt + torch.as_tensor(np.asarray(v), dtype=torch.float32, device=dev)   # R^T r' + v (row vectors)
    return _resample(vol, apix, pts)


def _sphere(n: int, apix: float, centre, radius: float, edge: float, dev) -> torch.Tensor:
    r = (torch.arange(n, device=dev, dtype=torch.float32) - n // 2) * apix
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    c = [float(a) for a in centre]
    d = torch.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
    w = ((radius + edge - d) / max(edge, 1e-6)).clamp(0, 1)
    return 0.5 - 0.5 * torch.cos(math.pi * w)


def _cut_raw(mic: torch.Tensor, apix: float, xy_a: np.ndarray, box: int, out_apix: float, dark: bool) -> torch.Tensor:
    """Boxes (n, box, box) cut at sub-pixel positions (A) from a micrograph, Fourier-cropped to out_apix as Extract
    does (picking.extract), contrast flipped for dark protein - not normalised. Outside the micrograph: reflected."""
    from .particleimage import cut_windows
    from .picking import source_box
    bi = source_box(box, apix, out_apix if out_apix > apix * 1.001 else None)
    out = torch.empty(len(xy_a), box, box, device=mic.device)
    for sl, p in cut_windows(mic, apix, xy_a, bi, box, dark, chunk=128):
        out[sl] = p
    return out


def _windows(X: torch.Tensor, src: torch.Tensor, oy: np.ndarray, ox: np.ndarray, nb: int) -> torch.Tensor:
    """Windows (len(src), nb, nb) of the images X (m, b, b) whose centres are oy, ox px from the box centre b//2
    (integers), zero outside the image - also for a window wholly outside it."""
    m, b, _ = X.shape
    dev = X.device
    r = torch.arange(nb, device=dev)
    y = torch.as_tensor(b // 2 + oy - nb // 2, device=dev)[:, None] + r       # each window's rows / columns in the
    x = torch.as_tensor(b // 2 + ox - nb // 2, device=dev)[:, None] + r       # image, where they leave it too
    out = X[src[:, None, None], y.clamp(0, b - 1)[:, :, None], x.clamp(0, b - 1)[:, None, :]]
    inside = ((y >= 0) & (y < b))[:, :, None] & ((x >= 0) & (x < b))[:, None, :]
    return out * inside                  # (no padded copy of the images: a window's worth each side doubled them)


def _parent_groups(movies: np.ndarray, slices: np.ndarray, ri: np.ndarray) -> list:
    """The parent particles (rows of the table) of each micrograph that has a sub-particle (ri: every sub-particle's
    parent row), in stack order, micrographs in rising order - one sort (a scan of every particle per micrograph and
    an isin of every sub-particle row per micrograph took minutes on large sets)."""
    from .jobs_sources import rows_by
    has = np.zeros(len(movies), bool)
    has[np.asarray(ri, np.int64)] = True
    return [g for g in rows_by(movies, np.lexsort((slices, movies)))[1] if has[g].any()]


def _rows_table(project: Project, ex: Job, uids: np.ndarray):
    """The images job's particle table rows of these uids (one each; error if missing)."""
    P = project.particles(ex)
    if "copy" in P and (P["copy"].to_numpy() > 0).any():
        raise ValueError(f"{ex.name} holds symmetry-expanded copies: take the particles of the whole refinement")
    u = P["uid"].to_numpy(np.int64)
    o = np.argsort(u)
    pos = np.searchsorted(u[o], uids).clip(0, max(len(o) - 1, 0))
    ok = u[o[pos]] == uids
    if not ok.all():
        raise ValueError(f"{ex.name} lacks {int((~ok).sum())} of the particles")
    return P.iloc[o[pos]].reset_index(drop=True)


@logged
@shared_band_job
def run_subparticles(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from . import progress
    from .abinitio import Volume, auto_pad
    from .ctflocal import CTF_COLUMN
    from .engine import TWO_PI, ctf_2d, freqs, release_cache
    from .export import ctf_extra
    from .jobs import _posed_particles, map_to_box
    from .maputil import read_mrc
    from .pipeline import nice_box, optics_of
    from .polish import particle_optics
    import dataclasses
    import mrcfile
    job = project.job(job)
    s = settings_of(job, SubParticlesSettings)
    t_start = time.perf_counter()
    sym = str(job.params.get("group") or "C1")
    qj, pj = project.job(job.params["poses"]), project.job(job.params["particles"])
    mj = project.job(job.params["map"]) if job.params.get("map") not in (None, "", 0) else None
    masks = [job.params["mask"]] if job.params.get("mask") not in (None, "", 0) else []
    warnings = []
    pose_tab = project.table(qj, "particles")
    if "copy" in pose_tab.columns and (np.asarray(pose_tab.read(["copy"])["copy"]) > 0).any():
        raise ValueError(f"{qj.name} holds symmetry-expanded poses: give the refinement of the whole particles (the "
                         f"expansion is done here)")
    progress.stages([("load", "poses and geometry"), ("cut", "sub-particles"), ("reconstruct", "reconstruction")])
    progress.stage("load")
    src, poses, t0, half, n_dup, dist = _posed_particles(project, job, pj, qj, (), log)
    parent_history = dict(_posed_particles.half_history)
    n_all = src.N
    uid_all = src.parts["celUid"].to_numpy(np.int64)
    sel = np.arange(n_all)
    if s.max_particles and s.max_particles < n_all:
        sel = np.sort(np.random.default_rng(s.seed).choice(n_all, s.max_particles, replace=False))
        log(f"[subparticles] a random {s.max_particles:,} of the {n_all:,} particles (max_particles)")
    uid = uid_all[sel]
    t_par = np.asarray(t0, np.float64)[sel]
    if half is None:
        half = (np.random.default_rng(s.seed + 1).permutation(n_all) % 2)
        log(f"[subparticles] {qj.name} has no half sets: a random split (seed {s.seed})")
    half = np.asarray(half, np.int64)[sel]
    fit_par = np.asarray(poses["fit"] if "fit" in poses else np.ones(n_all), np.float32)[sel]
    A0 = ab.euler_to_matrix(torch.as_tensor(poses["rot"][sel]), torch.as_tensor(poses["tilt"][sel]),
                            torch.as_tensor(poses["psi"][sel])).float()
    ex = pj if pj.type in PARTICLE_JOBS else project.ancestor(pj, PARTICLE_JOBS)
    if ex is None:
        raise ValueError(f"{pj.name} holds no particle images")
    if ex.type == "SubParticles":
        raise ValueError(f"{ex.name} holds sub-particles: take the particles of the whole refinement")
    P = _rows_table(project, ex, uid)
    b = int(P["box"].iloc[0])
    ap = float(P["apix"].iloc[0])
    if (P["box"] != b).any():
        raise ValueError("particles of different box sizes")
    # the optics every reader of these images applies (a CtfRefine on the fly, an import's RELION optics): the images
    # corrected as they are read (source particles), the defocus in the corrected frame, even aberrations in the CTF
    po = particle_optics(project, ex, lambda: P["uid"].to_numpy(np.int64))
    if po["fit"] is not None:
        from .optics import transform_defocus
        du_, dv_, an_ = transform_defocus(P["defocus_u"].to_numpy(np.float64), P["defocus_v"].to_numpy(np.float64),
                                          P["defocus_angle"].to_numpy(np.float64), po["fit"].mag)
        P = P.assign(defocus_u=du_, defocus_v=dv_, defocus_angle=an_)
        fix_g = torch.as_tensor(np.asarray(po["group"], np.int64))
    xc = ctf_extra(project, P, project.ancestor(ex, "Extract"), P["uid"].to_numpy(np.int64))
    # ---- the map (picker frame, subtraction): its files, box and pixel size
    mf = _map_files(project, mj)
    map_n = map_ap = None
    if mf is not None:
        with mrcfile.open(mf["map"] or mf["masked"], permissive=True, header_only=True) as f:
            map_n, map_ap = int(f.header.nz), float(f.voxel_size.x)
    vecs = parse_vectors(project, s.vectors if str(s.vectors).strip() else "mask", s.origin, map_n, map_ap, masks)
    axis_order = []
    for d in vecs:
        v0 = d["v"]
        d["v"], order = snap_vector(v0, sym, s.snap_deg) if s.snap_deg > 0 else (v0, 1)
        moved = float(np.linalg.norm(d["v"] - v0))
        axis_order.append(order)
        d["order"] = order
        log(f"[subparticles] vector {len(axis_order)}: {d['how']} -> ({d['v'][0]:.1f}, {d['v'][1]:.1f}, "
            f"{d['v'][2]:.1f}) A from the centre, |v| {np.linalg.norm(d['v']):.1f} A"
            + (f", on a {order}-fold axis" if order > 1 else "") + (f" (moved {moved:.1f} A onto it)" if moved > 0.05 else ""))
    radius_par = 0.5 * float(ex.params.get("particle_a") or b * ap)
    diam = float(s.diameter_a or 0)
    if not diam:
        rr = [d["radius"] for d in vecs if d.get("radius")]
        diam = 2 * max(rr) if rr else 0.5 * radius_par
        log(f"[subparticles] sub-particle diameter {diam:.0f} A ({'the mask' if rr else 'a quarter of the particle'})")
    nb = int(s.box) or nice_box(int(math.ceil(1.5 * diam / ap / 2)) * 2)
    nb += nb % 2
    # ---- every sub-particle: pose, position, height, filters
    G = geometry(A0, t_par, [d["v"] for d in vecs], sym, s.align_z, s.unique,
                 np.random.default_rng(s.seed + 7) if s.random_copy else None)
    S = G["n_ops"]
    n_geo = len(G["i"])
    keep = (G["angle"] >= s.min_angle_deg - 1e-6) & (G["angle"] <= s.max_angle_deg + 1e-6)
    n_angle = int((~keep).sum())
    ov = overlapping(G["i"], G["offset"], s.overlap_a) & keep
    keep &= ~ov
    # ---- where the images come from
    have_mics = "mic_path" in P and all(os.path.isfile(project.abs(x)) for x in P["mic_path"].unique())
    source = s.source if s.source != "auto" else ("micrographs" if have_mics and po["fit"] is None else "particles")
    if source == "micrographs" and not have_mics:
        raise ValueError("source micrographs: the micrographs of these particles are not in the project (source "
                         "'particles' cuts the sub-particles from the particle images)")
    if source == "micrographs" and po["fit"] is not None:
        warnings.append(f"cut from the micrographs: the optics of {', '.join(po['jobs'])} (applied to the particle "
                        f"images as they are read) are not applied to the sub-particles; source 'particles' applies them")
        log(f"[subparticles] warning: {warnings[-1]}")
    pi = G["i"]
    c_par = P[["x_a", "y_a"]].to_numpy(np.float64) + t_par           # the particles' centres on the micrographs
    if source == "particles":
        o_px = np.round(G["offset"] / ap).astype(np.int64)           # window centre, px from the particle box centre
        lo = b // 2 + o_px - nb // 2
        inside = (lo >= 0).all(1) & (lo + nb <= b).all(1)
        delta = G["offset"] - o_px * ap                               # the sub-particle's shift in its window
        xy_box = P[["x_a", "y_a"]].to_numpy(np.float64)[pi] + o_px * ap
    else:
        o_px = np.round((G["offset"] - t_par[pi]) / ap).astype(np.int64)   # from the parent cut at its true centre
        delta = (G["offset"] - t_par[pi]) - o_px * ap
        xy_box = c_par[pi] + o_px * ap
        m_ap = P["mic_apix"].to_numpy(np.float64)[pi]
        from .picking import source_box
        half_raw = np.array([source_box(nb, a, ap if ap > a * 1.001 else None) * a / 2 for a in m_ap])
        nx_a = P["mic_nx"].to_numpy(np.float64)[pi] * m_ap
        ny_a = P["mic_ny"].to_numpy(np.float64)[pi] * m_ap
        inside = ((xy_box[:, 0] - half_raw >= 0) & (xy_box[:, 1] - half_raw >= 0)
                  & (xy_box[:, 0] + half_raw <= nx_a) & (xy_box[:, 1] + half_raw <= ny_a))
    n_out = int((keep & ~inside).sum()) if s.inside else 0
    if s.inside:
        keep &= inside
    r = np.flatnonzero(keep)
    if not len(r):
        raise ValueError(f"no sub-particles left ({n_geo:,} before the filters: {n_angle:,} by angle, "
                         f"{int(ov.sum()):,} overlapping, {n_out:,} outside)")
    log(f"[subparticles] {len(uid):,} particles of {pj.name} at the poses of {qj.name} ({sym}, {S} operators): "
        f"{n_geo:,} sub-particles ({n_geo / max(len(uid), 1):.1f} per particle), {len(r):,} kept "
        f"({n_angle:,} by angle to the beam, {int(ov.sum()):,} overlapping, {n_out:,} with the box outside the "
        f"{'micrograph' if source == 'micrographs' else 'particle box'}); box {nb} px at {ap:.3f} A, from the {source}")
    if source == "particles" and not s.inside and (~inside[r]).any():
        warnings.append(f"{int((~inside[r]).sum()):,} sub-particle boxes reach past the particle box (zero there)")
    # ---- per row
    ri, A_sub, dl = pi[r], G["A"][torch.as_tensor(r)], delta[r]
    h_sub = G["height"][r]
    du0 = P["defocus_u"].to_numpy(np.float64)
    dv0 = P["defocus_v"].to_numpy(np.float64)
    dang = P["defocus_angle"].to_numpy(np.float64)
    dz = int(s.height_sign) * h_sub if s.height_defocus else np.zeros(len(r))
    dev = _choose_device(s.gpus)
    if gpu.is_gpu(dev):
        gpu.set_device(dev)
    optics = optics_of(project, ex)
    if po["even"] is not None:
        optics = dataclasses.replace(optics, even_u4=tuple(po["even"][0]), even_s_max=po["even"][1])
    if po["ctf_mag"] is not None:
        optics = dataclasses.replace(optics, ctf_mag=po["ctf_mag"])
    if po["fit"] is not None:
        log(f"[subparticles] optics of {', '.join(po['jobs'])} applied to the particle images as they are read")
    # ---- the subtraction model: the map (its half maps when it has them) on the particles' grid
    do_sub = bool(s.subtract)
    sub_info = {}
    maps_in = [None]
    if do_sub and mf is None:
        do_sub = False
        warnings.append("not subtracted: no map (give the map input)")
        log(f"[subparticles] warning: {warnings[-1]}")
    res_sub = 0.0
    if do_sub:
        from .jobinputs import resolution as _res_of
        res_map = None
        try:
            res_map = _res_of(project.summary_of(mj))
        except Exception:                               # noqa: BLE001 - a map without a resolution
            res_map = None
        res_sub = float(s.subtract_res_a or max(float(res_map or 0), 2.5 * ap, 4.0))
        halves = [mf["half1"], mf["half2"]] if mf.get("half1") and mf.get("half2") else None
        maps_in = [read_mrc(p_)[0] for p_ in halves] if halves else [read_mrc(mf["map"] or mf["masked"])[0]]
        smask = read_mrc(mf["mask"])[0] if mf.get("mask") else None
        bb = min(b, int(math.ceil(2 * b * ap / res_sub / 2)) * 2 + 8)
        free = ab._free(dev)
        bb_max = int((0.35 * free / (24.0 * len(maps_in))) ** (1 / 3)) // 2 * 2     # pad-1 volumes (8 G^3 bytes + work)
        if bb > bb_max:                     # a large particle: the subtracted map at a coarser resolution
            bb = bb_max
            res_sub = 2 * b * ap / (bb - 8)
            log(f"[subparticles] the subtracted map at {res_sub:.1f} A (GPU memory: band box {bb})")
        apb = b * ap / bb
        from .polish import _BandVolume
        pad_b = auto_pad(bb, 2 * len(maps_in), dev)
        pad_l = auto_pad(nb, 2 * len(maps_in) * len(vecs), dev)
        full_v, loc_v = [], []
        for mp in maps_in:
            on = dev if mp.size * 4 * 3 < 0.25 * ab._free(dev) else torch.device("cpu")     # (a 1200^3 map: CPU)
            v_ = torch.as_tensor(np.array(mp, np.float32), device=on)
            if smask is not None and smask.shape == mp.shape:
                v_ = v_ * torch.as_tensor(np.array(smask, np.float32), device=on)
            vb = map_to_box(v_, map_ap, bb, apb).to(dev)
            vb = torch.fft.ifftn(torch.fft.fftn(vb) * _lowpass(bb, apb, res_sub, dev)).real
            vol = Volume(bb, dev, pad=pad_b, grid_correct=pad_b == 1)
            vol.set_real(vb)
            full_v.append(_BandVolume(vol, b))
            per = []
            for d in vecs:                                # the part kept: a sphere about v (or the vector's mask)
                keepm = (torch.as_tensor(np.array(d["mask"], np.float32), device=on) if d.get("mask") is not None
                         else _sphere(v_.shape[0], map_ap, d["v"], diam / 2, max(2 * map_ap, 0.05 * diam), on))
                R = rotation_to_z(d["v"]) if s.align_z else np.eye(3)
                L = local_map(v_ * keepm, map_ap, d["v"], R, nb, ap).to(dev)
                del keepm
                L = torch.fft.ifftn(torch.fft.fftn(L) * _lowpass(nb, ap, res_sub, dev)).real
                vl = Volume(nb, dev, pad=pad_l, grid_correct=pad_l == 1)
                vl.set_real(L)
                per.append(vl)
            loc_v.append(per)
            del v_
        log(f"[subparticles] subtraction: {'half maps' if halves else 'the map'} of {mj.name} at {res_sub:.1f} A "
            f"(band box {bb}, pad {pad_b}), the part kept: "
            + ("the mask" if any(d.get('mask') is not None for d in vecs) else f"a {diam:.0f} A sphere about v"))
        sub_info = dict(map=mj.name, res_a=round(res_sub, 2), halves=bool(halves))
    n_maps = len(maps_in)
    maps_in = None
    # ---- frequencies
    fy, fx = freqs(b, dev)
    fys, fxs = freqs(nb, dev)
    box_a, box_s = b * ap, nb * ap
    ph, phs = TWO_PI / box_a, TWO_PI / box_s
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shell = torch.round(kr).long().clamp(max=b // 2)
    nsh = b // 2 + 1
    herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
    krs = torch.sqrt(fys[:, None] ** 2 + fxs[None, :] ** 2) * (b / nb)   # small-box frequencies in big-box shells

    def ctf_of(rows_par, extra_dz, fy_, fx_, bx):
        c = torch.zeros((len(rows_par), 6))
        c[:, 0] = torch.as_tensor(du0[rows_par] + extra_dz)
        c[:, 1] = torch.as_tensor(dv0[rows_par] + extra_dz)
        c[:, 2] = torch.as_tensor(dang[rows_par])
        c[:, 5] = 1.0
        for k_, v_ in xc.items():                     # phase shift, CTF B-factor / scale (CtfRefine, an import)
            c[:, CTF_COLUMN[k_]] = torch.as_tensor(np.asarray(v_, np.float64)[rows_par])
        return ctf_2d(c.to(dev), optics, fy_, fx_, bx)

    def which(par):
        return half if n_maps > 1 else np.zeros_like(half)

    # ---- the particle images (normalised) of one micrograph
    movies = P["movie_id"].to_numpy(np.int64)
    dark = bool(ex.params.get("dark", True))
    pick_d = None
    pk_job = project.ancestor(ex, ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "TemplateMatch", "ImportPicks"))
    if pk_job is not None and pk_job.params.get("diameter_a"):
        pick_d = float(pk_job.params["diameter_a"])
    yy = (torch.arange(b, device=dev) - b // 2).float()
    rr2 = torch.sqrt(yy[:, None] ** 2 + yy[None, :] ** 2)
    bg_par = rr2 > min((0.55 * pick_d / ap) if pick_d else 0.8 * b / 2, 0.9 * b / 2)
    mic_cache = {}
    stacks_, slices_ = (P["stack"].to_numpy(), P["slice"].to_numpy()) if "stack" in P else (None, None)
    sign_ = P["sign"].to_numpy(np.float32) if "sign" in P else None

    def load_mic(path):
        if path not in mic_cache:
            mic_cache.clear()
            from .maputil import read_micrograph
            mic_cache[path] = (torch.as_tensor(read_micrograph(scratch.local_path(project.abs(path)), np.float32),
                                               device=dev),)
        return mic_cache[path][0]

    def parents(ii):
        """(X (len(ii), b, b) normalised particle images on dev, stats (mean, std) for the sub-particle boxes)."""
        if source == "particles":                    # as every reader sees them: sign, on-the-fly optics (Subtract's)
            from .particlestore import read_rows
            out = read_rows(stacks_, slices_, sign_, ii, b, lambda f_: scratch.local_path(project.abs(f_)))
            X = torch.as_tensor(out, device=dev)
            if po["fit"] is not None:
                from .optics import correct_images
                g_ = fix_g[torch.as_tensor(np.asarray(ii))]
                X = torch.cat([correct_images(X[k:k + 256], po["fit"], box_a, g_[k:k + 256])
                               for k in range(0, len(X), 256)])
            return X, None
        mic = load_mic(P["mic_path"].iloc[ii[0]])
        X = _cut_raw(mic, float(P["mic_apix"].iloc[ii[0]]), c_par[ii], b, ap, dark)
        bgv = X[:, bg_par]
        mu, sd = bgv.mean(1), bgv.std(1).clamp_min(1e-6)
        return (X - mu[:, None, None]) / sd[:, None, None], (mu, sd)

    def full_models(ii, X_ft):
        """CTF x shift x projection of the whole map for particles ii (each at its half), parent box spectra."""
        M = torch.empty((len(ii), b, b // 2 + 1), dtype=torch.complex64, device=dev)
        A_ = A0[torch.as_tensor(ii)].to(dev)
        hh = which(ii)[ii]
        for h_ in np.unique(hh):
            w = torch.as_tensor(np.flatnonzero(hh == h_), device=dev)
            M[w] = full_v[int(h_)].project(A_[w])
        ctf = ctf_of(ii, 0.0, fy, fx, box_a)
        tt = torch.as_tensor(t_par[ii] if source == "particles" else np.zeros((len(ii), 2)), device=dev,
                             dtype=torch.float32)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        return M * ctf * e

    def per_shell(v):
        return torch.zeros(nsh, device=dev, dtype=gpu.wide(dev)).index_add_(
            0, shell.reshape(-1), (v * herm).sum(0).reshape(-1).to(gpu.wide(dev)))

    groups = _parent_groups(movies, P["slice"].to_numpy(), ri)
    g_scale = torch.ones(nsh, device=dev)
    a_mean, tau2, w_band = 1.0, 0.0, None
    k_lo = k_hi = 0
    if do_sub:              # per-shell scale g(k) and the per-particle scale's spread, from a subset (Subtract's fit)
        rng = np.random.default_rng(0)
        from .subtract import scale_spread
        k_lo, k_hi = int(math.ceil(box_a / 40.0)), int(box_a / res_sub)
        band = (kr >= k_lo) & (kr <= k_hi)
        cache, taken = [], 0
        n_fit = max(100, min(600, int(2e9 / (b * (b // 2 + 1) * 16))))     # (box 1200: 173 particles, 2 GB, host)
        for gi in rng.permutation(len(groups)):
            ii = groups[gi]
            X, _ = parents(ii)
            for c0 in range(0, len(ii), 16):
                Xf = torch.fft.rfft2(X[c0:c0 + 16], norm="forward")
                cache.append((Xf.cpu(), full_models(ii[c0:c0 + 16], Xf).cpu()))
            taken += len(ii)
            if taken >= n_fit:
                break
        cache = _OnDevice(cache, dev)
        num = den = 0
        for Xf, Mf in cache:
            num = num + per_shell((Xf.conj() * Mf).real)
            den = den + per_shell(Mf.abs() ** 2)
        g = (num / den.clamp_min(1e-30)).float()
        gs = g.clone()
        for k in range(1, nsh - 1):
            gs[k] = g[max(0, k - 1):k + 2].mean()
        g = gs.clamp(min=0)
        g[:max(1, k_lo)] = g[max(1, k_lo)]
        g[0] = g[1]
        g[k_hi + 1:] = 0
        g_scale = g
        Gb = g[shell]
        rp = rc = 0
        for Xf, Mf in cache:
            rp = rp + per_shell((Xf - Mf * Gb).abs() ** 2)
            rc = rc + per_shell(torch.ones_like(Xf.real))
        sig2 = (rp / rc.clamp_min(1)).float().clamp_min(1e-30)
        w_band = (band / sig2[shell]) * herm
        a_s, v_s = [], []
        for Xf, Mf in cache:
            M_ = Mf * Gb
            d_ = ((M_.abs() ** 2) * w_band).sum((1, 2)).clamp_min(1e-30)
            a_s.append(((Xf.conj() * M_).real * w_band).sum((1, 2)) / d_)
            v_s.append(1.0 / d_)
        a_s, v_s = torch.cat(a_s), torch.cat(v_s)
        a_mean = float(a_s.median())
        tau2 = scale_spread(a_s, v_s)
        del cache
        log(f"[subparticles] map-to-data scale from {taken:,} particles: per shell {float(g[k_lo]):.3f} at 40 A, "
            f"{float(g[k_hi]):.3f} at {box_a / max(k_hi, 1):.1f} A; per particle {a_mean:.3f} (spread {math.sqrt(tau2):.3f})")
        if a_mean <= 0:
            warnings.append("the map's projections do not fit the particles (scale <= 0): wrong map or frame?")
    G_small = torch.as_tensor(np.interp(krs.reshape(-1).cpu().numpy(), np.arange(nsh), g_scale.cpu().numpy(),
                                        right=0.0), device=dev, dtype=torch.float32).reshape(krs.shape)

    # ---- every micrograph: windows, subtraction, write
    progress.stage("cut")
    steps = progress.Steps(len(groups), "micrographs", log=log, tag="[subparticles]")
    sorted_rows = np.argsort(ri, kind="stable")
    rpos = np.searchsorted(ri[sorted_rows], np.arange(len(uid) + 1))
    a_par = np.ones(len(uid), np.float32)
    cc_par = np.zeros(len(uid), np.float32)
    S_rows = 0
    done = 0
    examples = []
    pick_par = P[["x_a", "y_a"]].to_numpy(np.float64)
    if "dx_a" in P:
        pick_par = pick_par - P[["dx_a", "dy_a"]].to_numpy(np.float64)
    rot_all, tilt_all, psi_all = (x.numpy() for x in ab.matrix_to_euler(A_sub))
    loc_par = np.zeros(len(uid), np.int64)
    for ii in groups:
        rows = np.concatenate([sorted_rows[rpos[i]:rpos[i + 1]] for i in ii])     # rows (into r) of these particles
        if not len(rows):
            continue
        X, stats = parents(ii)
        loc_par[ii] = np.arange(len(ii))            # (each parent's place in X)
        if do_sub:
            Fm = []
            for c0 in range(0, len(ii), 16):
                Xf = torch.fft.rfft2(X[c0:c0 + 16], norm="forward")
                Mf = full_models(ii[c0:c0 + 16], Xf) * g_scale[shell]
                d_ = ((Mf.abs() ** 2) * w_band).sum((1, 2)).clamp_min(1e-30)
                a = ((Xf.conj() * Mf).real * w_band).sum((1, 2)) / d_
                lam = tau2 / (tau2 + 1.0 / d_)
                a = (a_mean + lam * (a - a_mean)).clamp(min=0)
                cc = (((Xf.conj() * Mf).real * w_band).sum((1, 2))
                      / (((Xf.abs() ** 2) * w_band).sum((1, 2)).sqrt() * d_.sqrt()).clamp_min(1e-30))
                a_par[ii[c0:c0 + 16]] = a.cpu().numpy()
                cc_par[ii[c0:c0 + 16]] = cc.cpu().numpy()
                Fm.append(torch.fft.irfft2(Mf * a[:, None, None], s=(b, b), norm="forward"))
            Fm = torch.cat(Fm)
        imgs = []
        for c0 in range(0, len(rows), s.batch):
            rw = rows[c0:c0 + s.batch]
            par = ri[rw]
            loc = torch.as_tensor(loc_par[par], device=dev)
            oy, ox = o_px[r[rw], 1], o_px[r[rw], 0]
            if source == "particles":
                Y = _windows(X, loc, oy, ox, nb)
            else:
                mic = load_mic(P["mic_path"].iloc[par[0]])
                Y = _cut_raw(mic, float(P["mic_apix"].iloc[par[0]]), xy_box[r[rw]], nb, ap, dark)
                mu, sd = stats
                Y = (Y - mu[loc, None, None]) / sd[loc, None, None]
            if do_sub:
                Fw = _windows(Fm, loc, oy, ox, nb)
                Lm = torch.empty((len(rw), nb, nb // 2 + 1), dtype=torch.complex64, device=dev)
                Ar = A_sub[torch.as_tensor(rw)].to(dev)
                hh = which(par)[par]
                jj = G["j"][r[rw]]
                for h_ in np.unique(hh):
                    for j_ in np.unique(jj):
                        w = np.flatnonzero((hh == h_) & (jj == j_))
                        if len(w):
                            wt = torch.as_tensor(w, device=dev)
                            Lm[wt] = loc_v[int(h_)][int(j_)].project(Ar[wt])
                ctf_s = ctf_of(par, 0.0, fys, fxs, box_s)
                tt = torch.as_tensor(dl[rw], device=dev, dtype=torch.float32)
                e = torch.exp(-1j * phs * (fxs[None, None, :] * tt[:, 0, None, None] + fys[None, :, None] * tt[:, 1, None, None]))
                aa = torch.as_tensor(a_par[par], device=dev)[:, None, None]
                Lw = torch.fft.irfft2(Lm * ctf_s * e * G_small * aa, s=(nb, nb), norm="forward")
                rest = Fw - Lw
                if len(examples) < 4:
                    for q in range(min(4 - len(examples), len(rw))):
                        examples.append((Y[q].cpu().numpy(), rest[q].cpu().numpy()))
                Y = Y - rest
            elif len(examples) < 4:
                for q in range(min(4 - len(examples), len(rw))):
                    examples.append((Y[q].cpu().numpy(), None))
            imgs.append(Y.cpu().numpy())
        imgs = np.concatenate(imgs)
        rr_ = r[rows]
        pr = ri[rows]
        cols = dict(score=cc_par[pr], fit=fit_par[pr], sub_scale=a_par[pr],
                    half=half[pr].astype(np.uint8), rot=rot_all[rows], tilt=tilt_all[rows], psi=psi_all[rows],
                    shift_x_a=dl[rows, 0].astype(np.float32), shift_y_a=dl[rows, 1].astype(np.float32),
                    defocus_u=(du0[pr] + dz[rows]).astype(np.float32),
                    defocus_v=(dv0[pr] + dz[rows]).astype(np.float32),
                    defocus_angle=dang[pr].astype(np.float32),
                    copy=G["copy"][rr_].astype(np.float32), vector=G["j"][rr_].astype(np.float32),
                    sym_copy=G["k"][rr_].astype(np.float32), height_a=h_sub[rows].astype(np.float32),
                    beam_angle_deg=G["angle"][rr_].astype(np.float32),
                    **{k_: np.asarray(v_, np.float32)[pr] for k_, v_ in xc.items()})
        project.add_particles(job, int(movies[ii[0]]), xy_box[rr_], imgs, ap, dtype=s.dtype, uid=uid[pr],
                              pick_xy_a=pick_par[pr], columns=cols)
        S_rows += len(rows)
        done += 1
        steps(done)
        if done % 50 == 0 or done == len(groups):
            log(f"[subparticles] {done}/{len(groups)} micrographs, {S_rows:,} sub-particles, "
                f"{(time.perf_counter() - t_start) / done:.2f} s each" + steps.tail())
    project.consolidate(job)
    e = ex.params
    keep_p = {k: e[k] for k in ("picks", "micrographs", "dark") if k in e}
    project.update_params(job, **keep_p, box=nb, out_apix=ap, box_a_used=round(nb * ap, 2), particle_a=round(diam, 1),
                          source_used=source, images=ex.id)     # (images: polish.chain_even / imported_in_chain walk on)
    _figure(job.out("subparticles.png"), examples, G["angle"][r], h_sub,
            f"{job.name} · {len(r):,} sub-particles of {len(uid):,} particles · {sym}")
    per_vec = [dict(vector=[round(float(x), 2) for x in d["v"]], how=d["how"], axis_order=int(d["order"]),
                    rows=int((G["j"][r] == j).sum()), per_particle=round(float((G["j"][r] == j).sum()) / max(len(uid), 1), 2))
               for j, d in enumerate(vecs)]
    summ = dict(particles=int(len(uid)), parents=int(len(uid)), rows=int(len(r)), images=int(len(r)),
                sub_particles=int(len(r)), operators=int(S), group=sym, sym=str(s.local_sym or "C1").upper(),
                vectors=per_vec, box=int(nb), apix=round(ap, 4), box_a=round(nb * ap, 1), diameter_a=round(diam, 1),
                source=source, subtracted=bool(do_sub), subtraction=sub_info, height_defocus=bool(s.height_defocus),
                height_sign=int(s.height_sign),
                height_a_p05_p95=[round(float(np.percentile(h_sub, 5)), 1), round(float(np.percentile(h_sub, 95)), 1)],
                dropped=dict(angle=n_angle, overlap=int(ov.sum()), outside=n_out), duplicates_removed=n_dup,
                duplicate_distance_a=round(float(dist), 1), align_z=bool(s.align_z), unique=bool(s.unique),
                random_copy=bool(s.random_copy), poses=qj.name, particles_job=pj.name,
                map_job=None if mj is None else mj.name,
                optics_applied=list(po["jobs"]) if po["fit"] is not None and source == "particles" else [])
    if do_sub:
        summ.update(scale_median=round(float(np.median(a_par)), 4), fit_cc_median=round(float(np.median(cc_par)), 4))
    log(f"[subparticles] {S_rows:,} sub-particles written, {time.perf_counter() - t_start:.0f} s")
    loc_v = full_v = None
    release_cache()
    if s.reconstruct:
        progress.stage("reconstruct")
        summ.update(reconstruct_sub(project, job, s, qj, pj, parent_history, log))
    else:
        from .validation import not_assessed     # (the record every reader takes: a dict, validation.not_assessed)
        not_assessed(summ, "No reconstruction of the sub-particles was made: there are no half maps and no FSC here.")
    summ["warnings"] = warnings + summ.get("warnings", [])
    summ["seconds"] = round(time.perf_counter() - t_start, 1)
    project.set_status(job, "finished", summ)
    log(f"[subparticles] {job.name}: {len(r):,} sub-particles"
        + (f", localized reconstruction {summ.get('resolution_solvent_mask_a')} A" if s.reconstruct else "")
        + f", {summ['seconds']:.0f} s")
    return summ


class _OnDevice:
    """A list of (X, M) spectra kept in host memory, handed out on the device one pair at a time."""

    def __init__(self, items, dev):
        self.items, self.dev = items, dev

    def __iter__(self):
        for x, m in self.items:
            yield x.to(self.dev), m.to(self.dev)


# --------------------------------------------------------------------------------------------- reconstruction
def reconstruct_sub(project: Project, job: Job, s, qj: Job, pj: Job, parent_history: dict, log=print) -> dict:
    """The localized reconstruction of a SubParticles job's own sub-particles at their poses, as Reconstruct makes one
    (reconstruct.backproject / solve_halves, each sub-particle in its particle's half; the automatic solvent mask; map
    files, FSC set, views, sharpening) and its half-set record (the parent refinement's split, fixed poses). Returns its
    summary entries (resolution_a, resolution_solvent_mask_a, fsc_solvent, validation, ...)."""
    from . import abinitio as ab
    from . import validation as vl
    from .engine import release_cache
    from .jobs import (_posed_particles, _sharpen_job_maps, refinement_report, report_mask, session_3d, sphere_fsc,
                       write_model_maps)
    from .maputil import resolution_from_fsc
    from .reconstruct import backproject, solve_halves
    job = project.job(job)
    t0 = time.perf_counter()
    src, poses, t_start, half, _, _, img = _posed_particles(project, job, job, job, (), log, with_img=True)
    max_res = s.max_res_a or 2.0 * src.apix
    ses, clf, _ = session_3d(project, job, src, s.diameter_a or float(job.params.get("particle_a") or 0), max_res,
                             s.gpus, log)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    from . import refinecore as rc
    band = rc.set_shared_band(rc.poses_band(project, qj), box_a)     # (the parent refinement's: Reconstruct's rule)
    apix = box_a / b
    diam = clf.p.diameter_a
    n = len(img)
    idx = torch.as_tensor(img)
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t_start).float()
    half = np.asarray(half, np.int64)
    sym = str(s.local_sym or "C1").upper()
    pad = ab.auto_pad(b, 1.0, dev)
    gc = pad == 1
    log(f"[subparticles] localized reconstruction: {n:,} sub-particles, {sym}, box {b} at {apix:.4f} A/px, pad {pad}")
    vols = backproject(clf, idx, A, t, torch.as_tensor(half), sym, b, pad=pad, grid_correct=gc)
    solve_halves(vols)
    ses.clf = clf = None
    release_cache()
    for v in vols:
        v.free_acc()
    h1, h2 = vols[0].real(), vols[1].real()
    if not (bool(torch.isfinite(h1).all()) and bool(torch.isfinite(h2).all())):
        raise RuntimeError("a half map has NaN / inf values: a sub-particle image or its CTF / pose is not finite")
    sph = ab.sphere_mask(b, diam / 2 / apix, 3.0, dev)
    res_sph = resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
    mask_rec = {}
    try:
        smask = report_mask((h1 + h2) * 0.5 * sph, apix, res_sph, h1, h2, diam, record=mask_rec, log=log).float()
    except Exception as e:                           # noqa: BLE001 - too noisy for a mask: the sphere
        log(f"[subparticles] no solvent mask ({e}): the particle sphere")
        smask = sph
        mask_rec = dict(kind="sphere", reason=f"no automatic mask ({e})")
    fsc_sol = ab.corrected_masked_fsc(h1, h2, smask)
    res_sol = resolution_from_fsc(fsc_sol, box_a)
    f_unm = ab.fsc(vols[0], vols[1])
    res0 = resolution_from_fsc(f_unm, box_a)
    out = ab.Volume(b, dev, pad=pad, ft=0.5 * (vols[0].ft + vols[1].ft), pre=vols[0].pre, grid_correct=gc)
    out.filter_shells(torch.sqrt((2 * fsc_sol / (1 + fsc_sol)).clamp(0, 1).nan_to_num(0)))
    mp = (out.real() * sph).nan_to_num(0)
    del out
    vols = None
    write_model_maps(job, mp, smask, h1, h2, apix)
    fsc_msk = ab.fsc_maps(h1 * smask, h2 * smask)
    fit = np.asarray(poses.get("fit", np.ones(n)), np.float32)
    tag = f"{job.name} · {n:,} sub-particles · {sym}"
    f_sph = sphere_fsc(h1, h2, diam, apix)
    from .jobs import sphere_resolution
    res_sph = sphere_resolution(f_sph, box_a)        # (not the uncorrected control the mask above was made at)
    report = refinement_report(job, tag, sym, box_a, apix, None, A, t, fit, np.ones(n, bool), [],
                               fit_carried=True, fsc=dict(corrected=fsc_sol, unmasked=f_unm, masked=fsc_msk, sphere_masked=f_sph),
                               resolution_a=res_sol, maps=[mp.cpu().numpy() * smask.cpu().numpy()],
                               masks=[smask.cpu().numpy()], nomask=[mp], halves=[(h1, h2)], corrected=fsc_sol, diameter_a=diam,
                               device=dev, log=log)
    log(f"[subparticles] localized reconstruction ({sym}): {res_sol:.2f} A (corrected, solvent mask), unmasked "
        f"{res0:.2f} A, soft sphere {res_sph:.2f} A, {time.perf_counter() - t0:.0f} s")
    h1 = h2 = mp = None
    release_cache()
    sharp = _sharpen_job_maps(project, job, s, log=log)
    out = dict(resolution_a=round(res_sol, 2), resolution_solvent_mask_a=round(res_sol, 2),
               resolution_unmasked_a=round(res0, 2), resolution_sphere_a=round(res_sph, 2), local_sym=sym,
               recon_box=int(b), recon_apix=round(apix, 4), pad=pad,
               fsc_solvent=[round(float(x), 4) for x in fsc_sol.cpu()], fsc_box_a=round(box_a, 2),
               map=project.rel(job.find("map.mrc")), **report, **({"sharpened": sharp} if sharp else {}))
    if band:
        out[rc.BAND_KEY] = band
    rc.start_band_note(out, res_sol, band, what="The localized reconstruction", log=log)
    from .jobs import solvent_mask_summary
    solvent_mask_summary(out, mask_rec)
    # the half sets are the parent refinement's (each sub-particle in its particle's half), the poses fixed: the
    # record of those poses and their split, the leak checks on the sub-particles (one uid in one half) and on the
    # parents' picks (near duplicates in both halves)
    vl.attach(project, job, out, log=log, resolution_a=float(res_sol), box_a=box_a, qj=qj, pj=pj, src=src, img=img,
              half=half, history=parent_history, fixed=True, start=vl.start_info(project, kind="no reference"))
    return out


# --------------------------------------------------------------------------------------------- figure
def _figure(path, examples, angle, height, title_):
    from .plotstyle import themed
    themed(_draw)(path, examples, angle, height, title_)


def _draw(path, examples, angle, height, title_):
    """Example sub-particles (with the rest of the particle and the result when subtracted) and every sub-particle's
    angle to the beam against its height."""
    from .plotstyle import GRAY, T, grid_y, image_axes, norm_img, plt, title, top
    ne = min(4, len(examples))
    sub = any(e[1] is not None for e in examples[:ne])
    nrow = 3 if sub else 1
    fig = plt.figure(figsize=(2.3 * max(ne, 1) + 5.0, 2.3 * nrow + 0.9))
    gs = fig.add_gridspec(nrow, max(ne, 1) + 3, left=0.02, right=0.98, top=top(fig, 0.8), bottom=0.12,
                          wspace=0.3, hspace=0.25, width_ratios=[1] * max(ne, 1) + [0.35, 1, 1])
    for q in range(ne):
        y, rest = examples[q]
        panels = [("sub-particle", y)] + ([("rest of the particle", rest), ("subtracted", y - rest)] if sub else [])
        for r_, (nm, im) in enumerate(panels):
            a = fig.add_subplot(gs[r_, q])
            a.imshow(norm_img(im), cmap=GRAY)
            image_axes(a)
            if q == 0:
                a.set_title(nm, fontsize=9, loc="left")
    a = fig.add_subplot(gs[:, max(ne, 1) + 1:])
    a.scatter(angle, height, s=2, color=T.series[0], alpha=0.3, linewidths=0)
    a.set(xlabel="angle between the vector and the beam (deg)", ylabel="height along the beam (Å)",
          title="Sub-particles")
    grid_y(a)
    title(fig, "Localized reconstruction: sub-particles", title_)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- registry
def key(s: dict) -> str:
    from .jobspec import warn_mark
    if not s.get("rows"):
        return ""
    r = s.get("resolution_solvent_mask_a")
    return (f"{s['rows']:,} sub-ptcls x{s['rows'] / max(s.get('particles') or 1, 1):.0f}"
            + (f" · {r:.2f} Å" if r else "") + warn_mark(s))


def spec(particle_types: tuple):
    """The SubParticles JobSpec (jobs.registry())."""
    from .jobspec import Input, JobSpec
    return JobSpec(
        "SubParticles", "localized reconstruction: each symmetry copy of a chosen part of the particle (a vertex, a "
        "capsomer, a bound protein) cut out as a sub-particle of its own, with its pose and its own defocus, and "
        "reconstructed in a small box", SubParticlesSettings,
        (Input("poses", POSE_TYPES, kind="poses", exact=True,
               doc="the refinement of the whole particles (its poses, half sets and symmetry)"),
         Input("particles", particle_types, optional=True, kind="particles", exclude=("SymExpand",),
               doc="the particle images (default: the refinement's)"),
         Input("map", (), optional=True, kind="map",
               doc="the map in the refinement's frame: where the vectors are picked, what is subtracted (default: "
                   "the refinement's)"),
         Input("mask", ("MaskCreate",), optional=True, kind="mask",
               doc="a mask whose centre is a sub-particle vector (vectors 'mask') and whose region the subtraction "
                   "keeps")),
        subparticles_job, run_subparticles, key=key,
        figures=("subparticles.png", "map_views.png", "fsc.png", "postprocess.png", "views.png", "particles.png"))
