# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dynamo conventions (dynamo_io.py): Euler angles, particle centres and integer crops, pinned against Dynamo itself.

    CELERIS_DEVICE=cpu pytest -q tests/test_dynamo_conventions.py
    DYNAMO_ROOT=/path/to/dynamo pytest -q tests/test_dynamo_conventions.py      # + the comparisons with Dynamo
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_ref import needs_dynamo, run  # noqa: E402

from celeris import dynamo_io as dio  # noqa: E402
from celeris.abinitio import euler_to_matrix  # noqa: E402


def _triples(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-180, 180, n), rng.uniform(0, 180, n), rng.uniform(-180, 180, n)], 1)


def _dynamo_euler2matrix(tdrot, tilt, narot):
    """Dynamo's rotation matrix of a (tdrot, tilt, narot) triplet (ZXZ, Dynamo's documented convention), m =
    Rz(narot) Rx(tilt) Rz(tdrot): m @ p is a point p rotated by the triplet; a volume rotated by dynamo_rot moves the
    voxel at r to inv(m) @ r. Pinned black-box to what Dynamo's dynamo_euler2matrix returns and to volumes dynamo_rot
    writes (test_rotation_matches_dynamo, with DYNAMO_ROOT)."""
    d, t, n = (np.deg2rad(np.asarray(v, np.float64)) for v in (tdrot, tilt, narot))
    cd, ct, cn, sd, st, sn = np.cos(d), np.cos(t), np.cos(n), np.sin(d), np.sin(t), np.sin(n)
    return np.stack([
        np.stack([cd * cn - sd * ct * sn, -cn * sd - cd * ct * sn, sn * st], -1),
        np.stack([cd * sn + cn * sd * ct, cd * cn * ct - sd * sn, -cn * st], -1),
        np.stack([sd * st, cd * st, ct], -1)], -2)


def _angle_deg(A, B):
    """Rotation angle between matrices (n, 3, 3), from the Frobenius distance (well conditioned near 0)."""
    f = np.linalg.norm(np.asarray(A, np.float64) - np.asarray(B, np.float64), axis=(1, 2))
    return np.rad2deg(2 * np.arcsin(np.clip(f / (2 * np.sqrt(2)), 0, 1)))


def test_relion_closed_form():
    r = dio.to_relion(0.0, 0.0, 0.0)
    np.testing.assert_allclose(np.ravel(r), [-90, 0, 90], atol=1e-12)
    a = _triples(200, 0)
    rot, tilt, psi = dio.to_relion(a[:, 0], a[:, 1], a[:, 2])
    M = dio.dynamo_matrix(a[:, 0], a[:, 1], a[:, 2])
    assert M.shape == (200, 3, 3)
    np.testing.assert_allclose(euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi))
                               .double().numpy(), M, atol=1e-6)
    # independent of the RELION route: Celeris's M (reference -> particle) is Dynamo's matrix transposed
    np.testing.assert_allclose(M, np.swapaxes(_dynamo_euler2matrix(a[:, 0], a[:, 1], a[:, 2]), 1, 2), atol=1e-6)
    d2 = dio.from_relion(rot, tilt, psi)
    np.testing.assert_allclose(dio.dynamo_matrix(*d2), M, atol=1e-6)
    d3 = dio.dynamo_angles(M)
    np.testing.assert_allclose(dio.dynamo_matrix(*d3), M, atol=1e-5)
    assert np.all((d3[1] >= 0) & (d3[1] <= 180))


def test_scalar_and_wrapping():
    rot, tilt, psi = dio.to_relion(400.0, 30.0, -300.0)
    assert -180 < rot <= 180 and -180 < psi <= 180
    td, ti, na = dio.from_relion(rot, tilt, psi)
    np.testing.assert_allclose(dio.dynamo_matrix(td, ti, na), dio.dynamo_matrix(400.0, 30.0, -300.0), atol=1e-6)
    # tilt 0: only tdrot + narot is defined; the matrix still round-trips
    M = dio.dynamo_matrix(np.array([30.0, 30.0]), np.array([0.0, 180.0]), np.array([50.0, 50.0]))
    np.testing.assert_allclose(dio.dynamo_matrix(*dio.dynamo_angles(M)), M, atol=1e-6)


def test_centre_and_crop_pure():
    vol = np.arange(10 * 12 * 14, dtype=np.float32).reshape(10, 12, 14)      # (z, y, x): nx 14, ny 12, nz 10
    c = dio.centre_voxel(np.array([[7.5, 6.5, 5.5]]), np.zeros((1, 3)))
    np.testing.assert_allclose(c, [[7, 6, 5]])
    box = dio.crop_cube(vol, c[0], 4)
    np.testing.assert_array_equal(box, vol[3:7, 4:8, 5:9])                    # central voxel at box // 2
    assert dio.crop_cube(vol, c[0], 5).shape == (5, 5, 5)
    np.testing.assert_array_equal(dio.crop_cube(vol, c[0], 5), vol[3:8, 4:9, 5:10])
    # a fractional centre rounds half up (dtcrop: floor(x) + 1, 1-based)
    np.testing.assert_array_equal(dio.crop_cube(vol, np.array([7.49, 6.5, 5.0]), 4), vol[3:7, 5:9, 5:9])
    assert dio.crop_cube(vol, np.array([1.49, 6.0, 5.0]), 4) is None            # x start -1
    assert dio.crop_cube(vol, np.array([1.5, 6.0, 5.0]), 4) is not None         # x start 0
    assert dio.crop_cube(vol, np.array([12.0, 6.0, 5.0]), 4) is not None        # x end 14
    assert dio.crop_cube(vol, np.array([12.5, 6.0, 5.0]), 4) is None            # x end 15


# ------------------------------------------------------------------------------------------- against Dynamo
@needs_dynamo
@pytest.mark.parametrize("box", [48, 47])
def test_rotation_matches_dynamo(tmp_path, box):
    from tomo_sim import phantom

    from celeris.tomo_pick import rotate
    vol, _ = phantom(shape=(box, box, box), n_beads=6, n_blobs=25, bead_r=4.0, seed=3)
    dio.write_em(tmp_path / "ph.em", vol)
    a = _triples(20, 1 + box)
    np.savetxt(tmp_path / "angles.txt", a, fmt="%.6f")
    a = np.loadtxt(tmp_path / "angles.txt")                                  # the angles Dynamo reads
    run(["v=dread('ph.em')", "A=load('angles.txt')",
         "for i=1:size(A,1), dwrite(single(dynamo_rot(v,A(i,:))),sprintf('r%02d.em',i)); end",
         "fid=fopen('m.txt','w')",
         "for i=1:size(A,1), m=dynamo_euler2matrix(A(i,:)); fprintf(fid,'%.12g ',m'); fprintf(fid,'\\n'); end",
         "fclose(fid)"], tmp_path)
    M = dio.dynamo_matrix(a[:, 0], a[:, 1], a[:, 2])
    m = np.loadtxt(tmp_path / "m.txt").reshape(-1, 3, 3)                      # row-major: m'(:) = rows of m
    np.testing.assert_allclose(m, _dynamo_euler2matrix(a[:, 0], a[:, 1], a[:, 2]), atol=1e-9)
    ours = rotate(torch.as_tensor(vol), torch.as_tensor(M)).numpy()
    wrong = rotate(torch.as_tensor(vol), torch.as_tensor(np.swapaxes(M, 1, 2))).numpy()
    r = np.arange(box) - box // 2
    Z, Y, X = np.meshgrid(r, r, r, indexing="ij")
    inner = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) < box / 2 - 2      # both trilinear: they differ only at the border
    ccs, ccw, diff = [], [], 0.0
    for i in range(len(a)):
        d, _ = dio.read_em(tmp_path / ("r%02d.em" % (i + 1)))
        ccs.append(np.corrcoef(d.ravel(), ours[i].ravel())[0, 1])
        ccw.append(np.corrcoef(d.ravel(), wrong[i].ravel())[0, 1])
        diff = max(diff, float(np.abs(d - ours[i])[inner].max()))
    print("box %d: cc with dynamo_rot min %.7f (max |diff| inside %.2g of max %.2g); with M transposed median %.3f"
          % (box, min(ccs), diff, float(vol.max()), np.median(ccw)))
    assert min(ccs) > 0.999          # a centre 0.25 voxel off gave 0.996
    assert diff < 1e-4


def _crop_table(nx, ny, nz, n=30, seed=4):
    rng = np.random.default_rng(seed)
    xyz = np.stack([rng.uniform(20, nx - 20, n), rng.uniform(20, ny - 20, n), rng.uniform(20, nz - 20, n)], 1)
    xyz[:10] = np.floor(xyz[:10]) + 0.5                                       # semi-integer (what dtcrop writes)
    xyz[10:14] = np.floor(xyz[10:14])                                         # integers: floor(x) at its boundary
    # within half a box of an edge, on both sides of the 32 / 33 limits
    xyz[25] = [16.2, ny / 2, nz / 2]                  # start 0 for 32 and 33: kept
    xyz[26] = [nx / 2, 15.9, nz / 2]                  # start -1: skipped
    xyz[27] = [nx - 15.4, ny / 2, nz / 2]             # floor 104: end 120 for 32 (kept), 121 for 33 (skipped)
    xyz[28] = [nx / 2, ny - 16.6, nz - 16.5]          # ends 109 / 99 (32), 110 / 100 (33): kept
    xyz[29] = [nx / 2, ny / 2, 16.0 - 1e-3]           # floor 15: skipped
    import pandas as pd
    t = np.zeros((n, 35))
    t[:, 0] = np.arange(1, n + 1)
    t[:, 1] = t[:, 2] = 1
    t[:, 19] = 1                                                              # tomo
    t[:, 23:26] = xyz
    return pd.DataFrame(t, columns=dio.TBL_NAMES[:35]), xyz


def _compare_crops(folder, tomo, c, b, label):
    """(Dynamo's kept tags, ours, max |diff|) for the particle_NNNNNN.em files in folder."""
    kept_dyn, kept_ours, worst = [], [], 0.0
    for i in range(len(c)):
        f = folder / ("particle_%06d.em" % (i + 1))
        ours = dio.crop_cube(tomo, c[i], b)
        if ours is not None:
            kept_ours.append(i + 1)
        if f.exists():
            kept_dyn.append(i + 1)
            d, _ = dio.read_em(f)
            assert ours is not None, "%s tag %d: Dynamo cropped, crop_cube refused" % (label, i + 1)
            assert d.shape == ours.shape, (label, i + 1, d.shape)
            worst = max(worst, float(np.abs(d - ours).max()))
    print("%s (box %d): Dynamo kept %d, crop_cube kept %d, max |diff| %g, Dynamo skipped %s, crop_cube skipped %s"
          % (label, b, len(kept_dyn), len(kept_ours), worst, sorted(set(range(1, len(c) + 1)) - set(kept_dyn)),
             sorted(set(range(1, len(c) + 1)) - set(kept_ours))))
    return kept_dyn, kept_ours, worst


@needs_dynamo
def test_crop_matches_dtcrop(tmp_path):
    """dtcrop's particles = crop_cube at centre_voxel, voxel for voxel, the same particles skipped (box 32, both of
    dtcrop's modes: from the file and 'inmemory').

    dtcrop cannot crop an odd box: from the file it refuses it ("Non integer values in x range", every particle
    excluded) and in memory it writes all-zero cubes. Box 33 is checked against dynamo_crop(v, 33, floor(x) + 1, -1) -
    dtcrop's central pixel, Dynamo's own odd crop - which also drops a box starting exactly at voxel 1 (0-based 0):
    the only difference allowed."""
    from celeris.maputil import write_mrc
    nx, ny, nz = 120, 110, 100
    rng = np.random.default_rng(5)
    tomo = rng.normal(size=(nz, ny, nx)).astype(np.float32)
    write_mrc(str(tmp_path / "tomo.mrc"), tomo, 1.0)
    tbl, xyz = _crop_table(nx, ny, nz)
    dio.write_tbl(tbl, tmp_path / "in.tbl")
    runs = {"f32": (32, 0), "m32": (32, 1), "f33": (33, 0), "m33": (33, 1)}
    cmds = ["dtcrop('tomo.mrc','in.tbl','%s',%d,'normalize',0,'inmemory',%d)" % (k, b, m) for k, (b, m) in runs.items()]
    cmds += ["v=dread('tomo.mrc')", "T=dread('in.tbl')", "mkdir('p33')",
             "for i=1:size(T,1), s=dynamo_crop(v,33,ceil(floor(T(i,24:26))+0.5),-1); "
             "if all(size(s)==33), dwrite(single(s),sprintf('p33/particle_%06d.em',T(i,1))); end; end"]
    run(cmds, tmp_path, timeout_s=1200)
    c = dio.centre_voxel(xyz, np.zeros_like(xyz))
    for k in ("f32", "m32"):
        kept_dyn, kept_ours, worst = _compare_crops(tmp_path / k, tomo, c, 32, k)
        assert kept_dyn == kept_ours, (k, sorted(set(kept_dyn) ^ set(kept_ours)))
        assert worst == 0.0
        out = dio.read_tbl(tmp_path / k / "crop.tbl")
        # dtcrop's table: x semi-integer, the residual in dx, the particle centre unchanged
        sel = out["tag"].to_numpy() - 1
        x2 = out[["x", "y", "z"]].to_numpy()
        np.testing.assert_allclose(x2, np.floor(xyz[sel]) + 0.5, atol=1e-4)
        np.testing.assert_allclose(dio.centre_voxel(x2, out[["dx", "dy", "dz"]].to_numpy()), c[sel], atol=1e-4)
    f33 = list((tmp_path / "f33").glob("particle_*.em"))
    m33 = [float(np.abs(dio.read_em(f)[0]).max()) for f in (tmp_path / "m33").glob("particle_*.em")]
    print("dtcrop box 33: %d particles from the file path, %d in memory (largest |value| %s)"
          % (len(f33), len(m33), max(m33) if m33 else None))
    kept_dyn, kept_ours, worst = _compare_crops(tmp_path / "p33", tomo, c, 33, "dynamo_crop")
    assert worst == 0.0 and set(kept_dyn) <= set(kept_ours)
    starts_at_0 = {i + 1 for i in range(len(c)) if (np.floor(c[i] + 0.5) - 33 // 2 == 0).any()}
    assert set(kept_ours) - set(kept_dyn) == starts_at_0 & set(kept_ours)


@pytest.mark.skipif(not os.environ.get("CELERIS_EMPIAR10702"), reason="CELERIS_EMPIAR10702 not set")
def test_empiar10702_table_vs_star():
    """merged_particles.tbl through to_relion against a RELION star of the same particles, row for row."""
    from celeris.star import read_star
    root = os.environ["CELERIS_EMPIAR10702"]
    tbl = dio.read_tbl(os.path.join(root, "merged_particles.tbl"))
    blocks = read_star(os.path.join(root, "merged_particles.star"))
    st = next((b for b in blocks.values() if "rlnAngleRot" in b.columns), None)
    if st is None:
        pytest.skip("merged_particles.star has no RELION angles (a Dynamo tag -> particle file list)")
    assert len(st) == len(tbl)
    M = dio.dynamo_matrix(tbl["tdrot"].to_numpy(), tbl["tilt"].to_numpy(), tbl["narot"].to_numpy())
    R = euler_to_matrix(*(torch.as_tensor(st[k].to_numpy(np.float64)) for k in
                          ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"))).double().numpy()
    assert _angle_deg(M, R).max() < 0.01
    centre = tbl[["x", "y", "z"]].to_numpy() + tbl[["dx", "dy", "dz"]].to_numpy()
    star = st[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy(np.float64)
    off = star - centre
    print("star - (x + dx): mean %s, ptp %s" % (off.mean(0), np.ptp(off, 0)))
    assert np.ptp(off, 0).max() < 1e-3
