# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A synthetic Dynamo project for the Dynamo tests: tomograms (MRC) with a particle (tomo_sim.phantom, a random
cluster of blobs: no symmetry) pasted at known positions and orientations, and the Dynamo table (.tbl) and tomogram
list (.doc) that describe them.

    truth = make_project(folder, n=12)
    truth["X"]   (n, 3) Å, x y z, in each tomogram's own frame (voxel n // 2 of each axis at 0, as
                 tomo_pick.Tomogram.to_angstrom); truth["M"] (n, 3, 3): reference -> particle (x = X + M r)
    truth["voxel"] (n, 3) 0-based (x, y, z) voxel of each particle's centre; truth["tomo"] (n,) Dynamo tomogram index

Each centre is an integer voxel c; the table splits it between x (columns 24-26) and dx (4-6) as a refined table does:
x = c + 0.5 + s, dx = -s with s in (-3, 3) (two decimals), so x + dx - 0.5 = c (dynamo_io.centre_voxel). With
table_apix != apix the table's positions and shifts are scaled by apix / table_apix from the voxel corner (a table of
the same tomogram at another binning), and column 36 holds table_apix.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from tomo_sim import phantom  # noqa: E402

from celeris import dynamo_io as dio  # noqa: E402
from celeris.tomo_pick import rotate  # noqa: E402

PARTICLE_BOX = 24


def particle(seed=3) -> np.ndarray:
    """The reference (box 24, z y x): random blobs off the centre's symmetry."""
    v, _ = phantom(shape=(PARTICLE_BOX,) * 3, n_beads=0, n_blobs=8, seed=seed)
    return v


def random_rotations(n, rng) -> np.ndarray:
    """(n, 3, 3) uniformly random rotations (from unit quaternions)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def write_mrc(path, vol, apix):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(vol, np.float32))
        m.voxel_size = apix


def make_project(folder, n=12, shape=(56, 120, 136), apix=10.8, table_apix=None, tomos=(1,), listed=None,
                 paste=True, seed=0, swap_yz_file=False):
    """Write tomo_<k>.mrc (shape z y x, voxel apix Å) for k in tomos, particles.tbl (n rows spread over tomos) and
    tomograms.doc (the tomograms of `listed`, default all) in folder; return the truth (module docstring).
    swap_yz_file: the MRC files are written with y and z swapped (a tomogram as IMOD writes it without rotx / flipyz)
    while the table stays in the original frame."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    h = PARTICLE_BOX // 2 + 1
    tomo = np.asarray([tomos[i % len(tomos)] for i in range(n)], np.int64)
    vox = np.stack([rng.integers(h, nx - h, n), rng.integers(h, ny - h, n), rng.integers(h, nz - h, n)], 1)
    M = random_rotations(n, rng)
    ref = torch.as_tensor(particle())
    for k in tomos:
        vol = rng.normal(0, 0.02, shape).astype(np.float32)
        if paste:
            for i in np.flatnonzero(tomo == k):
                p = rotate(ref, torch.as_tensor(M[i:i + 1], dtype=torch.float32))[0].numpy()
                lo = vox[i] - PARTICLE_BOX // 2                     # voxel box // 2 of the box at the centre
                vol[lo[2]:lo[2] + PARTICLE_BOX, lo[1]:lo[1] + PARTICLE_BOX, lo[0]:lo[0] + PARTICLE_BOX] += p
        write_mrc(os.path.join(folder, f"tomo_{k}.mrc"), vol.transpose(1, 0, 2) if swap_yz_file else vol, apix)
    s = np.round(rng.uniform(-3, 3, (n, 3)), 2)          # (two decimals)
    f = apix / (table_apix or apix)                                  # tomogram px -> table px, from the corner
    xyz, dxyz = (vox + 0.5 + s) * f, -s * f
    tdrot, tilt, narot = dio.dynamo_angles(M)
    cols = np.zeros((n, 41))
    cols[:, 0] = np.arange(1, n + 1)                                 # tag
    cols[:, 1] = cols[:, 2] = 1                                      # aligned, averaged
    cols[:, 3:6] = dxyz
    cols[:, 6], cols[:, 7], cols[:, 8] = tdrot, tilt, narot
    cols[:, 9] = rng.uniform(0.1, 0.5, n)                            # cc
    cols[:, 12] = 1                                                  # ftype: single axis about y
    cols[:, 13], cols[:, 14], cols[:, 15], cols[:, 16] = -54, 66, -60, 60
    cols[:, 19] = tomo
    cols[:, 21] = 1 + np.arange(n) % 2                               # class
    cols[:, 23:26] = xyz
    cols[:, 35] = table_apix or 0.0                                  # 0: not given (the tomograms' header)
    dio.write_tbl(pd.DataFrame(cols, columns=dio._names(cols.shape[1])), os.path.join(folder, "particles.tbl"))
    dio.write_doc(os.path.join(folder, "tomograms.doc"),
                  {k: f"tomo_{k}.mrc" for k in (tomos if listed is None else listed)})
    X = (vox - np.array([nx // 2, ny // 2, nz // 2])) * apix
    return dict(X=X, M=M, voxel=vox, tomo=tomo, shape=shape, apix=apix, n=n, cc=cols[:, 9], tag=cols[:, 0],
                table=os.path.join(folder, "particles.tbl"), doc=os.path.join(folder, "tomograms.doc"))


def axis_angle(axis, deg) -> np.ndarray:
    """(n, 3, 3) rotations by deg (scalar or (n,)) about unit axes (n, 3)."""
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    th = np.radians(np.broadcast_to(np.asarray(deg, np.float64), (len(a),)))
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
    K = K - K.transpose(0, 2, 1)
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def make_grid_project(folder, n=600, snr=0.3, perturb_deg=10.0, side=160, step=32, apix=10.8, seed=0,
                      wedge=(-54.0, 66.0), sub_box=32, ref=None, refs=None):
    """A synthetic Dynamo project for alignment tests: cubic tomograms tomo_<k>.mrc (side^3 voxels) with particles
    (`particle()`, or ref: a cube z y x of at most `step` voxels) on a grid `step` voxels apart (no two particles' boxes overlap,
    every crop of sub_box fits), white noise of variance var(particle in a sub_box cube) / snr, then each tomogram
    filtered by a single-axis missing wedge about y (subvolumes.wedge_mask of Wedge(1, *wedge): the wedge of a tilt
    series is the same for every position), and the table / tomogram list. The table's poses are the true ones turned
    by perturb_deg about a random axis each (M_table = M_true R). refs: several states (cubes as ref), the same number
    of particles of each in random order (truth `state`, 0-based). Returns the truth as make_project, plus M_table."""
    from celeris.subvolumes import Wedge, wedge_mask
    from celeris.voltools import window
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    states = [torch.as_tensor(np.asarray(r_, np.float32)) for r_ in refs] if refs is not None else \
        [torch.as_tensor(particle() if ref is None else np.asarray(ref, np.float32))]
    ref = states[0]
    slots = np.arange(step // 2, side - step // 2 + 1, step)
    grid = np.stack(np.meshgrid(slots, slots, slots, indexing="ij"), -1).reshape(-1, 3)      # x y z voxels
    per = len(grid)
    n_tomo = -(-n // per)
    tomo = np.repeat(np.arange(1, n_tomo + 1), per)[:n]
    vox = np.concatenate([grid] * n_tomo)[:n]
    M = random_rotations(n, rng)
    state = rng.permutation(np.arange(n) % len(states))
    R = axis_angle(rng.normal(size=(n, 3)), perturb_deg)
    Mt = M @ R
    pv = window(ref, sub_box)
    var = float(torch.stack([rotate(pv, torch.as_tensor(M[i:i + 1], dtype=torch.float32))[0]
                             for i in range(min(n, 20))]).var(dim=(1, 2, 3)).mean())
    sd = np.sqrt(var / snr) if snr else 0.0
    W = wedge_mask(Wedge(1, wedge[0], wedge[1], -60, 60), side, None).float()
    for k in range(1, n_tomo + 1):
        vol = torch.zeros((side,) * 3)
        ids = np.flatnonzero(tomo == k)
        P = torch.zeros((len(ids),) + tuple(ref.shape))
        for q, st in enumerate(states):
            j_ = np.flatnonzero(state[ids] == q)
            if len(j_):
                P[j_] = rotate(st, torch.as_tensor(M[ids[j_]], dtype=torch.float32))
        pb = P.shape[-1]
        for j, i in enumerate(ids):
            lo = vox[i] - pb // 2
            vol[lo[2]:lo[2] + pb, lo[1]:lo[1] + pb, lo[0]:lo[0] + pb] += P[j]
        vol += torch.as_tensor(rng.normal(0, sd, vol.shape), dtype=torch.float32)
        vol = torch.fft.irfftn(torch.fft.rfftn(vol) * W, s=vol.shape)
        write_mrc(os.path.join(folder, f"tomo_{k}.mrc"), vol.numpy(), apix)
    tdrot, tilt, narot = dio.dynamo_angles(Mt)
    cols = np.zeros((n, 41))
    cols[:, 0] = np.arange(1, n + 1)
    cols[:, 1] = cols[:, 2] = 1
    cols[:, 6], cols[:, 7], cols[:, 8] = tdrot, tilt, narot
    cols[:, 12] = 1
    cols[:, 13], cols[:, 14], cols[:, 15], cols[:, 16] = wedge[0], wedge[1], -60, 60
    cols[:, 19] = tomo
    cols[:, 21] = 1
    cols[:, 23:26] = vox + 0.5                                       # integer centres: x + dx - 0.5 = the voxel
    dio.write_tbl(pd.DataFrame(cols, columns=dio._names(cols.shape[1])), os.path.join(folder, "particles.tbl"))
    dio.write_doc(os.path.join(folder, "tomograms.doc"), {k: f"tomo_{k}.mrc" for k in range(1, n_tomo + 1)})
    X = (vox - side // 2) * apix
    return dict(X=X, M=M, M_table=Mt, voxel=vox, tomo=tomo, shape=(side,) * 3, apix=apix, n=n, tag=cols[:, 0],
                table=os.path.join(folder, "particles.tbl"), doc=os.path.join(folder, "tomograms.doc"), ref=ref.numpy(),
                state=state, refs=[st.numpy() for st in states])
