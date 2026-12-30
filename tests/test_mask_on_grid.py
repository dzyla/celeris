# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A mask put on a map's grid (jobs.load_mask / mask_to_box, ImportMap's mask): by its physical coordinates where its
header gives an origin, centre on centre (as maps are placed) where it gives none, file axis order and per-axis voxel
sizes read, 0 beyond the mask's own box. A mask made on the map's own grid comes out exactly as before (the old
load_mask was np.clip(map_to_box(read_mrc(path)), 0, 1))."""
import mrcfile
import numpy as np
import pytest
import torch

from celeris import jobs, voltools
from celeris.maputil import read_mrc
from celeris.project import Project


def _write(path, zyx, apix, origin=(0.0, 0.0, 0.0)):
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.ascontiguousarray(zyx, np.float32))
        m.voxel_size = apix
        m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in origin)
    return str(path)


def _blob(n, centre_zyx, sigma=2.0):
    g = np.indices((n,) * 3).astype(np.float64)
    r2 = sum((g[k] - centre_zyx[k]) ** 2 for k in range(3))
    return np.exp(-r2 / (2 * sigma ** 2)).astype(np.float32)


def _com(v):
    v = np.clip(np.asarray(v, np.float64), 0, None)
    g = np.indices(v.shape).astype(np.float64)
    return np.array([(g[k] * v).sum() / v.sum() for k in range(3)])


def _old(path, b, apix):
    m, ap = read_mrc(path)
    return np.clip(jobs.map_to_box(m, ap, b, apix).cpu().numpy(), 0, 1)


@pytest.fixture
def prj(tmp_path):
    return Project(str(tmp_path / "prj"))


def test_identical_grid_unchanged_bit_for_bit(prj, tmp_path):
    """Same box, pixel size and origin as the map: the array itself; a job's mask (Celeris) and a mask file without
    an origin give the old load_mask's result bit for bit on any grid, with or without the map given."""
    rng = np.random.default_rng(0)
    m = np.clip(rng.normal(0.5, 0.4, (32, 32, 32)), 0, 1).astype(np.float32)
    o = (12.5, -7.0, 3.0)
    mp = _write(tmp_path / "map.mrc", rng.normal(size=(32, 32, 32)), 1.5, o)
    kp = _write(tmp_path / "mask.mrc", m, 1.5, o)
    for like in (None, mp):
        out = jobs.load_mask(prj, kp, 32, 1.5, like=like)
        assert out.dtype == np.float32 and np.array_equal(out, m)
    j = prj.new_job("MaskCreate", {})
    prj.write_mrc(j.out("mask.mrc"), m, 1.5)
    prj.set_status(j, "finished", {})
    k0 = _write(tmp_path / "mask0.mrc", m, 1.5)
    for b, ap in ((32, 1.5), (40, 1.5), (24, 1.5), (40, 1.2), (28, 1.9)):
        old = _old(kp, b, ap)
        for ref, like in ((str(j.id), mp), (str(j.id), None), (k0, mp), (kp, None), (j.find("mask.mrc"), mp)):
            assert np.array_equal(jobs.load_mask(prj, ref, b, ap, like=like), old), (b, ap, ref, like)


def test_shifted_header_origin_lands_shifted(prj, tmp_path):
    """A mask whose origin is the map's + d lands d further along (whole voxels: exactly the identical-grid result
    moved); a shift that is not a whole number of voxels and another pixel size: its centre of mass moves by d."""
    n, ap = 40, 1.25
    o = np.array([-25.0, -25.0, -25.0])
    mp = _write(tmp_path / "map.mrc", np.zeros((n,) * 3), ap, o)
    m = _blob(n, (20, 18, 22))
    base = jobs.load_mask(prj, _write(tmp_path / "k0.mrc", m, ap, o), n, ap, like=mp)
    d_vox = np.array([3, -2, 1])                                       # x, y, z
    k1 = _write(tmp_path / "k1.mrc", m, ap, o + d_vox * ap)
    out = jobs.load_mask(prj, k1, n, ap, like=mp)
    want = np.zeros_like(base)                                         # base moved by d, 0 where it came from outside
    want[1:, :-2, 3:] = base[:-1, 2:, :-3]
    assert np.array_equal(out, want)
    d_a = np.array([2.1, -3.4, 1.7])
    k2 = _write(tmp_path / "k2.mrc", m, ap, o + d_a)
    for b, apix in ((n, ap), (48, 1.0)):
        ref = jobs.load_mask(prj, _write(tmp_path / "k0.mrc", m, ap, o), b, apix, like=mp)
        got = jobs.load_mask(prj, k2, b, apix, like=mp)
        assert np.allclose(_com(got) - _com(ref), d_a[::-1] / apix, atol=0.08)
        assert got.min() >= 0 and got.max() <= 1
    with pytest.raises(ValueError, match="outside the map's box"):
        jobs.load_mask(prj, _write(tmp_path / "far.mrc", m, ap, o + 60.0), n, ap, like=mp)


def _zxy_file(path, zyx, vs_xyz, origin):
    """A file with MAPC / MAPR / MAPS = 3 1 2 (columns z, rows x, sections y) and voxels vs (x, y, z)."""
    nz, ny, nx = zyx.shape
    with mrcfile.new(str(path), overwrite=True) as f:
        f.set_data(np.ascontiguousarray(zyx.transpose(1, 2, 0), np.float32))       # (y, x, z): sections y
        h = f.header
        h.mapc, h.mapr, h.maps = 3, 1, 2
        h.mx, h.my, h.mz = nx, ny, nz
        h.cella.x, h.cella.y, h.cella.z = nx * vs_xyz[0], ny * vs_xyz[1], nz * vs_xyz[2]
        h.origin.x, h.origin.y, h.origin.z = (float(x) for x in origin)
    return str(path)


def test_anisotropic_voxels_and_zxy_axis_order(prj, tmp_path):
    """(1, 1, 2) A voxels in z-x-y axis order: the mask lands on the map's voxels (a blob at a known point in A comes
    out at that point's voxel on 1 A and 0.8 A grids); without an origin it is placed as the same file read as a map
    would be."""
    o = np.array([-16.0, -16.0, -16.0])
    mp = _write(tmp_path / "map.mrc", np.zeros((32, 32, 32)), 1.0, o)
    g = np.indices((16, 32, 32)).astype(np.float64)                     # (z, y, x) voxels; z every 2 A
    p = np.array([10.0, 12.0, 20.0])                                     # z, y, x A from voxel 0
    phys = (2 * g[0], g[1], g[2])
    m = np.exp(-sum((phys[k] - p[k]) ** 2 for k in range(3)) / (2 * 2.5 ** 2)).astype(np.float32)
    kp = _zxy_file(tmp_path / "zxy.mrc", m, (1.0, 1.0, 2.0), o)
    for b, apix in ((32, 1.0), (40, 0.8)):
        out = jobs.load_mask(prj, kp, b, apix, like=mp)
        want = b // 2 + (o[::-1] + p) / apix                             # the point's voxel on this grid (z, y, x)
        assert np.allclose(_com(out), want, atol=0.25), (b, apix, _com(out), want)
    k0 = _zxy_file(tmp_path / "zxy0.mrc", m, (1.0, 1.0, 2.0), (0.0, 0.0, 0.0))
    v, ap = voltools._read(k0)                  # the file as a map is read: (31, 32, 32) at 1 A, padded to 32^3
    assert ap == 1.0 and v.shape == (32, 32, 32)
    mp0 = _write(tmp_path / "map0.mrc", np.zeros((32, 32, 32)), 1.0)    # no origin either: no frame to place by
    out = jobs.load_mask(prj, k0, 32, 1.0, like=mp0)
    # its centre voxel (15, 16, 16) on the box's (16, 16, 16), as the map's; the plane the map's padding adds is 0
    assert np.allclose(_com(out), 16 + p - np.array([15, 16, 16]), atol=0.05)
    assert not out[0].any()
    as_map = np.clip(jobs.map_to_box(v, ap, 32, 1.0).numpy(), 0, 1)
    assert np.allclose(out[1:], as_map[1:], atol=1e-6)


def test_slab_stays_a_slab(prj, tmp_path):
    """A slab mask in a box that is not a cube (its faces 1): 0 outside its box, never padded with its edge value
    (which made it the whole box)."""
    slab = np.ones((8, 32, 32), np.float32)                              # z 8 voxels thick, the whole x-y plane
    kp = _write(tmp_path / "slab.mrc", slab, 1.0)
    mp = _write(tmp_path / "map.mrc", np.zeros((32, 32, 32)), 1.0)
    out = jobs.load_mask(prj, kp, 32, 1.0, like=mp)
    assert np.array_equal(out[12:20], np.ones((8, 32, 32), np.float32))
    assert not out[:12].any() and not out[20:].any()
    out = jobs.load_mask(prj, kp, 40, 0.8, like=mp)                      # another pixel size: Fourier resampled
    prof = out[:, 20, 20]
    assert prof[20] == pytest.approx(1.0, abs=0.05) and np.abs(prof[:10]).max() < 0.05 and np.abs(prof[31:]).max() < 0.05
    assert out[:10].max() < 0.1 and out[31:].max() < 0.1


def test_other_box_placed_as_the_map(prj, tmp_path):
    """A mask in a larger or smaller box: without an origin centre on centre, exactly as the same file read as a map
    (voltools._read + map_to_box); with origins that put the two centres on one point, the same result."""
    mp = _write(tmp_path / "map.mrc", np.zeros((32, 32, 32)), 1.0)
    for nb in (48, 24, 25):
        c = nb // 2
        m = _blob(nb, (c + 3, c - 2, c + 1))
        kp = _write(tmp_path / f"k{nb}.mrc", m, 1.0)
        v, ap = voltools._read(kp)
        for b, apix in ((32, 1.0), (36, 1.1)):
            as_map = np.clip(jobs.map_to_box(v, ap, b, apix).numpy(), 0, 1)
            assert np.array_equal(jobs.load_mask(prj, kp, b, apix, like=mp), as_map)
        ko = _write(tmp_path / f"o{nb}.mrc", m, 1.0, (16.0 - c,) * 3)       # centre (voxel nb // 2) at the map's
        if nb != 32:
            got = jobs.load_mask(prj, ko, 32, 1.0, like=mp)
            assert np.allclose(got, jobs.load_mask(prj, kp, 32, 1.0, like=mp), atol=1e-6)
            assert np.allclose(_com(got), (19, 14, 17), atol=0.05)


def test_import_map_places_its_mask(prj, tmp_path):
    """ImportMap: a mask cut out of the map's box (its origin further in) put back where it was, a slab in a box that
    is not a cube stays a slab, a mask on the map's grid is kept as it is."""
    from celeris import jobs as J
    o = np.array([-20.0, -20.0, -20.0])
    rng = np.random.default_rng(3)
    mp = _write(tmp_path / "map.mrc", rng.normal(size=(40, 40, 40)), 1.0, o)
    full = _blob(40, (22, 17, 25), 2.5)
    sub = full[12:32, 7:27, 15:35]                                       # 20^3 cut, voxel 0 at map voxel (12, 7, 15)
    k_sub = _write(tmp_path / "sub.mrc", sub, 1.0, o + np.array([15.0, 7.0, 12.0]))
    k_slab = _write(tmp_path / "slab.mrc", np.ones((10, 40, 40), np.float32), 1.0, (-20.0, -20.0, -5.0))  # z 15:25
    k_same = _write(tmp_path / "same.mrc", full, 1.0, o)
    reg = J.registry()
    for k, check in ((k_sub, "sub"), (k_slab, "slab"), (k_same, "same")):
        j = J.new_job(prj, "ImportMap", {}, dict(path=mp, mask=k), check)
        reg["ImportMap"].run(prj, j, log=lambda *a: None)
        got, ap = read_mrc(prj.job(j.id).find("mask.mrc"))
        assert got.shape == (40, 40, 40) and ap == pytest.approx(1.0)
        if check == "sub":
            want = np.zeros_like(full)
            want[12:32, 7:27, 15:35] = sub
            assert np.array_equal(got, want)
            assert np.array_equal(jobs.load_mask(prj, str(j.id), 40, 1.0, like=mp), want)
        elif check == "slab":
            assert np.array_equal(got[15:25], np.ones((10, 40, 40), np.float32))
            assert not got[:15].any() and not got[25:].any()
        else:
            assert np.array_equal(got, full)


def _crop_case(tmp_path):
    """A 64^3 volume with origin (-32, -32, -32) A and a mask written with that origin; the map = a 32^3 crop at
    (x 8, y 16, z 16) voxels, its origin there."""
    ap = 1.0
    o = np.array([-32.0, -32.0, -32.0])
    rng = np.random.default_rng(5)
    vol = rng.normal(size=(64, 64, 64)).astype(np.float32)
    mask = _blob(64, (30, 26, 20), 3.0)                                  # inside the crop, off its centre
    crop = (slice(16, 48), slice(16, 48), slice(8, 40))
    mp = _write(tmp_path / "crop.mrc", vol[crop], ap, o + (8.0, 16.0, 16.0))
    kp = _write(tmp_path / "mask64.mrc", mask, ap, o)                    # the volume's origin: its frame
    return mp, kp, mask[crop]


def test_mask_of_the_volume_with_an_off_centre_crop(prj, tmp_path):
    """A mask of the whole volume with the volume's origin goes with a map cropped out of it at its crop origin
    (columns 8:40), in ImportMap and in load_mask; a zero-origin mask in the map's own box stays on the map's grid."""
    from celeris import jobs as J
    mp, kp, want = _crop_case(tmp_path)
    j = J.new_job(prj, "ImportMap", {}, dict(path=mp, mask=kp), "crop")
    s = J.registry()["ImportMap"].run(prj, j, log=lambda *a: None)
    got, _ = read_mrc(prj.job(j.id).find("mask.mrc"))
    assert np.array_equal(got, want), s["warnings"]
    assert np.array_equal(jobs.load_mask(prj, kp, 32, 1.0, like=mp), want)
    own = _write(tmp_path / "own_box.mrc", want, 1.0)                    # no origin, the map's own box
    assert np.array_equal(jobs.load_mask(prj, own, 32, 1.0, like=mp), want)


def test_mask_on_a_region_frame_map_grid_is_not_moved_again(prj, tmp_path):
    """A mask exported on exactly a region-frame map's grid (its stamped origin) lands unchanged for the job working
    in that frame (Sharpen / DensityModify / Subtract read with frame = the region's): placed against that map it is in
    its frame, so frames.move does not shift it by the region's centre again."""
    from celeris.frames import frame_of
    n, ap = 40, 1.0
    r = prj.new_job("Refine3D", {})
    o = (0.0, -20.0, -20.0)                                              # world centre (20, 0, 0) - 20 voxels
    rng = np.random.default_rng(7)
    h1 = r.out("half1_unfil.mrc")
    prj.write_mrc(h1, rng.normal(size=(n,) * 3).astype(np.float32), ap, origin_a=o)
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [20.0, 0.0, 0.0],
                                             "world_centre_a": [20.0, 0.0, 0.0]}})
    rj = prj.job(r.id)
    assert frame_of(prj, rj) is not None and frame_of(prj, h1) is not None
    m = _blob(n, (20, 20, 30), 3.0)
    kp = _write(tmp_path / "region_mask.mrc", m, ap, o)
    out = jobs.load_mask(prj, kp, n, ap, frame=frame_of(prj, rj), like=h1)
    assert np.array_equal(out, m)
    # a mask without that frame information (no origin) is read in the consensus frame and moved, as before
    k0 = _write(tmp_path / "plain_mask.mrc", m, ap)
    moved = jobs.load_mask(prj, k0, n, ap, frame=frame_of(prj, rj), like=h1)
    assert np.allclose(_com(moved)[2], _com(m)[2] - 20.0, atol=0.05)


def test_refinement_mask_follows_its_reference_map_file(prj, tmp_path):
    """Refine3D with reference_map (a file replacing the reference job's map): the given mask is placed against that
    file, so a mask of the volume the map was cropped from (with that volume's origin) lands at the crop (not centre on
    centre)."""
    from types import SimpleNamespace
    from celeris.jobs_refine3d import refine_mask_like
    mp, kp, want = _crop_case(tmp_path)
    rj, qj = object(), object()
    assert refine_mask_like(SimpleNamespace(reference_map=mp), rj, qj) == mp
    assert refine_mask_like(SimpleNamespace(reference_map=""), rj, qj) is rj
    assert refine_mask_like(SimpleNamespace(reference_map=""), None, qj) is qj
    assert refine_mask_like(SimpleNamespace(), None, qj) is qj
    sm = jobs.solvent_mask_arg(prj, kp, 32, 1.0, [], 8.0, 30.0, log=lambda *a: None,
                               like=refine_mask_like(SimpleNamespace(reference_map=mp), None, None))
    assert np.array_equal(sm.numpy(), want)
    # without the file (rj and qj both absent: like None, what Refine3D passed before) it went centre on centre
    assert not np.allclose(jobs.load_mask(prj, kp, 32, 1.0, like=None), want, atol=0.1)


def test_zero_origin_mask_is_unset_against_a_centred_origin_map(prj, tmp_path):
    """Origin 0 on a mask means unset: a 64^3 mask at 2 A with no origin goes centre on centre on a 128^3 map at 1 A
    whose header origin is (-64, -64, -64) A (a centred origin) - in load_mask and in ImportMap - exactly as without
    the map. Read by coordinates it moved +64 A per axis and was refused as lying outside the box."""
    from celeris import jobs as J
    mp = _write(tmp_path / "map128.mrc", np.random.default_rng(9).normal(size=(128,) * 3), 1.0, (-64.0,) * 3)
    kp = _write(tmp_path / "mask64.mrc", _blob(64, (34, 30, 33), 4.0), 2.0)
    want = jobs.load_mask(prj, kp, 128, 1.0, like=None)                  # centre on centre
    assert want.max() > 0.5
    assert np.array_equal(jobs.load_mask(prj, kp, 128, 1.0, like=mp), want)
    j = J.new_job(prj, "ImportMap", {}, dict(path=mp, mask=kp), "centred")
    summ = J.registry()["ImportMap"].run(prj, j, log=lambda *a: None)
    got, ap = read_mrc(prj.job(j.id).find("mask.mrc"))
    assert ap == pytest.approx(1.0) and np.array_equal(got, want)
    assert any("no origin" in w for w in summ["warnings"]), summ["warnings"]     # (said: the unset origin)


def test_zero_origin_mask_on_a_zero_stamped_region_map_is_moved_as_unset(prj, tmp_path):
    """A region-frame map (region 20 A along x) whose stamped origin happens to be (0, 0, 0) and an outside mask on the
    same grid without an origin: origin 0 is unset, so the mask carries no frame information and is read in the
    consensus frame and moved by -20 A, exactly as with a stamp of 0.01 A. Counting matching zero origins as the
    region's frame made the placement jump by 20 A between those two stamps."""
    from celeris.frames import frame_of
    n, ap = 40, 1.0
    m = _blob(n, (20, 20, 30), 3.0)
    kp = _write(tmp_path / "plain_mask0.mrc", m, ap)
    got = {}
    for k, stamp in enumerate((0.0, 0.01)):
        r = prj.new_job("Refine3D", {})
        h1 = r.out("half1_unfil.mrc")
        prj.write_mrc(h1, np.random.default_rng(8).normal(size=(n,) * 3).astype(np.float32), ap,
                      origin_a=(stamp, 0.0, 0.0))
        prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [20.0, 0.0, 0.0],
                                                 "world_centre_a": [20.0 + stamp, 20.0, 20.0]}})
        rj = prj.job(r.id)
        got[stamp] = jobs.load_mask(prj, kp, n, ap, frame=frame_of(prj, rj), like=h1)
    assert np.array_equal(got[0.0], got[0.01])
    assert np.allclose(_com(got[0.0])[2], _com(m)[2] - 20.0, atol=0.05)


def test_own_mask_with_origins_is_placed_by_coordinates_only_when_both_carry_one(prj, tmp_path):
    """A job's mask (MaskCreate keeps its map's origin) made on an imported off-centre crop, paired with the full
    imported map (both headers carry origins): placed by coordinates, at the crop. Against a map without an origin (a
    refinement's, written at 0) it stays centre on centre, bit for bit as before."""
    o = np.array([-32.0, -32.0, -32.0])
    rng = np.random.default_rng(4)
    full = _write(tmp_path / "full.mrc", rng.normal(size=(64,) * 3), 1.0, o)
    mask = _blob(64, (30, 26, 20), 3.0)
    crop = (slice(16, 48), slice(16, 48), slice(8, 40))
    mj = prj.new_job("MaskCreate", {})
    prj.write_mrc(mj.out("mask.mrc"), mask[crop], 1.0, origin_a=tuple(o + (8.0, 16.0, 16.0)))
    prj.set_status(mj, "finished", {})
    want = np.zeros_like(mask)
    want[crop] = mask[crop]
    assert np.allclose(jobs.load_mask(prj, str(mj.id), 64, 1.0, like=full), want, atol=1e-6)
    plain = _write(tmp_path / "plain.mrc", rng.normal(size=(64,) * 3), 1.0)
    centred = jobs.load_mask(prj, str(mj.id), 64, 1.0, like=None)
    assert np.array_equal(jobs.load_mask(prj, str(mj.id), 64, 1.0, like=plain), centred)
    assert not np.allclose(centred, want, atol=0.1)


def test_unset_origin_in_another_box_is_said(prj, tmp_path):
    """A mask without an origin in another box than the map's: placed centre on centre, and the log says so (a mask cut
    out of another box needs its origin); none on the map's own grid."""
    mp = _write(tmp_path / "map.mrc", np.zeros((32,) * 3), 1.0, (-16.0,) * 3)
    msgs = []
    jobs.load_mask(prj, _write(tmp_path / "k48.mrc", _blob(48, (24, 24, 24)), 1.0), 32, 1.0, like=mp, log=msgs.append)
    assert any("no origin" in m and "centre on centre" in m for m in msgs), msgs
    msgs.clear()
    jobs.load_mask(prj, _write(tmp_path / "k32.mrc", _blob(32, (16, 16, 16)), 1.0), 32, 1.0, like=mp, log=msgs.append)
    assert not msgs


def test_anisotropic_reference_map_and_its_mask_share_one_geometry(prj, tmp_path):
    """A reference_map with (1, 1, 2) A voxels and its mask on the same grid (same file geometry and origin): both are
    read with cubic voxels of the finest spacing (maputil.read_mrc cubic, as ImportMap and voltools._read do), so on
    the working grid a blob in the map and the same blob in the mask land on one voxel. Read at its raw dimensions
    with the x spacing, the map was squeezed twofold along z (the mask was not)."""
    from types import SimpleNamespace
    from celeris import refinecore as rc
    g = np.indices((16, 32, 32)).astype(np.float64)                     # (z, y, x) voxels; z every 2 A
    p = np.array([22.0, 12.0, 20.0])                                     # z, y, x A from voxel 0
    phys = (2 * g[0], g[1], g[2])
    blob = np.exp(-sum((phys[k] - p[k]) ** 2 for k in range(3)) / (2 * 2.5 ** 2)).astype(np.float32)
    o = (-16.0, -16.0, -16.0)
    paths = {}
    for name in ("ref", "mask"):
        paths[name] = tmp_path / f"{name}.mrc"
        with mrcfile.new(str(paths[name]), overwrite=True) as f:
            f.set_data(blob)
            f.voxel_size = (1.0, 1.0, 2.0)
            f.header.origin.x, f.header.origin.y, f.header.origin.z = o
    r = rc.reference(prj, None, SimpleNamespace(reference_map=str(paths["ref"]), res_start_a=0), None, 0,
                     log=lambda *a: None)
    assert r.apix == pytest.approx(1.0) and r.map.shape == (32, 32, 32)
    for b, apix in ((32, 1.0), (40, 0.8)):
        ref = jobs.map_to_box(r.map, r.apix, b, apix).numpy()
        msk = jobs.load_mask(prj, str(paths["mask"]), b, apix, like=str(paths["ref"]))
        assert np.allclose(_com(ref), _com(msk), atol=0.1), (b, apix, _com(ref), _com(msk))


def test_mask_like_without_poses_hetero_and_tomo():
    """The map a given mask is placed against when a job has no poses job: HeteroRefine's first reference that is a
    map job (not decoy / lattice), TomoRefine3D's reference_map, else its reference job; None without either."""
    from types import SimpleNamespace
    from celeris.jobs_hetero import hetero_mask_like
    from celeris.tomo_refine import mask_like
    qj = object()
    assert hetero_mask_like(SimpleNamespace(references=("12", "decoy")), qj) is qj
    assert hetero_mask_like(SimpleNamespace(references=("decoy", "25:2", "12")), None) == "25:2"
    assert hetero_mask_like(SimpleNamespace(references=("lattice",)), None) is None
    job = SimpleNamespace(params={"reference": 7})
    assert mask_like(SimpleNamespace(reference_map=" ref.mrc "), job) == "ref.mrc"
    assert mask_like(SimpleNamespace(reference_map=""), job) == "7"
    assert mask_like(SimpleNamespace(reference_map=""), SimpleNamespace(params={})) is None
    assert mask_like(SimpleNamespace(reference_map=""), None) is None


def test_centred_origin_of_a_smaller_mask_is_centre_on_centre(prj, tmp_path):
    """A smaller mask whose header origin is the centred one of its own box (-n / 2 x apix) is placed centre on
    centre on an unstamped map, as a whole map with that origin is: a 32^3 mask on a 64^3 map keeps every voxel (read
    as a crop it moved 32 A per axis and lost most of them)."""
    mp = _write(tmp_path / "map.mrc", np.zeros((64,) * 3), 1.0)
    mask = np.zeros((32,) * 3)
    mask[8:24, 8:24, 8:24] = 1
    kp = _write(tmp_path / "centred.mrc", mask, 1.0, (-16,) * 3)
    got = jobs.load_mask(prj, kp, 64, 1.0, like=mp)
    assert int((got > 0.5).sum()) == int(mask.sum())
    assert np.allclose(np.argwhere(got > 0.5).mean(0), [31.5, 31.5, 31.5], atol=0.6)


def test_crop_with_a_real_origin_still_maps_by_coordinates(prj, tmp_path):
    """A sub-box crop whose origin is not its own box's centred one is still placed by its coordinates."""
    mp = _write(tmp_path / "map.mrc", np.zeros((32,) * 3), 1.0, (-16,) * 3)
    mask = np.zeros((16,) * 3)
    mask[4, 4, 4] = 1
    kp = _write(tmp_path / "crop.mrc", mask, 1.0, (-12,) * 3)
    got = jobs.load_mask(prj, kp, 32, 1.0, like=mp)
    assert np.unravel_index(np.argmax(got), got.shape) == (8, 8, 8)


def test_same_grid_mask_on_a_map_without_origin_stays_on_its_grid(prj, tmp_path):
    """A mask written with a centred origin (-128, -128, -128) A on a 128^3 grid at 2 A, given with a reference on the same
    array grid whose header has no origin (0 = unset): on the reference's grid, not moved 64 voxels per axis (it was
    then refused as lying outside the box) - an unset map origin carries no coordinates to place by."""
    mp = _write(tmp_path / "ref.mrc", np.zeros((128,) * 3), 2.0)
    kp = _write(tmp_path / "centred.mrc", _blob(128, (66, 60, 63), 4.0), 2.0, (-128.0,) * 3)
    out = jobs.load_mask(prj, kp, 128, 2.0, like=mp)
    assert np.array_equal(out, jobs.load_mask(prj, kp, 128, 2.0, like=None))


def test_zero_stamped_region_mask_in_the_region_box_is_in_the_region_frame(prj, tmp_path):
    """A 40^3 mask exported on a zero-stamped 40^3 region map stays in the region frame when the consensus is 64^3.
    Reading the mask in the consensus frame would move it by the region's +20 A offset a second time."""
    from celeris.frames import frame_of
    n, ap = 40, 1.0
    cons = prj.new_job("Refine3D", {}, [], "consensus")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((64,) * 3, np.float32), ap)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {})
    h1 = r.out("half1_unfil.mrc")
    prj.write_mrc(h1, np.random.default_rng(8).normal(size=(n,) * 3).astype(np.float32), ap, origin_a=(0.0, 0.0, 0.0))
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [20.0, 0.0, 0.0],
                                             "world_centre_a": [20.0, 20.0, 20.0], "of": prj.job(cons.id).name}})
    rj = prj.job(r.id)
    m = _blob(n, (20, 20, 10), 3.0)
    kp = _write(tmp_path / "exported0.mrc", m, ap)
    assert np.array_equal(jobs.load_mask(prj, kp, n, ap, frame=frame_of(prj, rj), like=h1), m)


@pytest.mark.parametrize("consensus_box", [32, 16])
def test_originless_mask_against_a_stamped_region_reference(prj, tmp_path, consensus_box):
    from celeris.frames import frame_of

    cons = prj.new_job("Refine3D", {})
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((consensus_box,) * 3, np.float32), 1.0,
                  origin_a=(-consensus_box / 2,) * 3)
    prj.set_status(cons, "finished", {})
    region = prj.new_job("Refine3D", {})
    reference = region.out("half1_unfil.mrc")
    origin = (-4.0, -8.0, -8.0)
    prj.write_mrc(reference, np.zeros((16,) * 3, np.float32), 1.0, origin_a=origin)
    prj.set_status(region, "finished", {"frame": {"kind": "region", "centre_a": [4.0, 0.0, 0.0],
                                                  "of": cons.name}})
    frame = frame_of(prj, reference)
    mask = np.zeros((16,) * 3, np.float32)
    mask[8, 8, 12] = 1.0
    path = _write(tmp_path / "consensus_crop.mrc", mask, 1.0)

    if consensus_box == 32:
        placed = jobs.load_mask(prj, path, 16, 1.0, frame=frame, like=reference)
        assert np.unravel_index(placed.argmax(), placed.shape) == (8, 8, 8)
    else:
        with pytest.raises(ValueError, match="Select a MaskCreate job"):
            jobs.load_mask(prj, path, 16, 1.0, frame=frame, like=reference)

    stamped = _write(tmp_path / "region_mask.mrc", mask, 1.0, origin)
    assert np.array_equal(jobs.load_mask(prj, stamped, 16, 1.0, frame=frame, like=reference), mask)


def test_class_reference_places_the_mask_against_that_class(prj, tmp_path):
    """like "job:class": the mask is placed against that class's map, not the job's largest class (class maps of one
    job with different origins: an 8 A header difference was an 8 voxel error at 1 A)."""
    j = prj.new_job("Class3D", {})
    prj.write_mrc(j.out("class01_map_nomask.mrc"), np.zeros((32,) * 3, np.float32), 1.0, origin_a=(-16.0,) * 3)
    prj.write_mrc(j.out("class02_map_nomask.mrc"), np.zeros((32,) * 3, np.float32), 1.0, origin_a=(-8.0, -16.0, -16.0))
    prj.set_status(j, "finished", {"classes": 2, "class_table": [{"cls": 1, "particles": 100}, {"cls": 2, "particles": 10}]})
    m = _blob(32, (16, 16, 16), 3.0)
    kp = _write(tmp_path / "on_class2.mrc", m, 1.0, (-4.0, -16.0, -16.0))  # 4 A along x of class 2's grid
    want = np.zeros_like(m)
    want[:, :, 4:] = m[:, :, :-4]
    assert np.array_equal(jobs.load_mask(prj, kp, 32, 1.0, like=f"{j.id}:2"), want)
    assert not np.allclose(jobs.load_mask(prj, kp, 32, 1.0, like=str(j.id)), want, atol=0.1)  # (class 1: 8 A more)


def test_region_crop_that_empties_the_mask_is_refused(prj, tmp_path):
    """RecentredFrame.mask: a mask inside the padded box but outside the region's box (40 A box re-centred at x = +20 A,
    mask at x = -30 A) is refused instead of reaching the refinement as an empty mask."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    m = _blob(rf.n_big, (rf.n_big // 2, rf.n_big // 2, rf.n_big // 2 - 30), 3.0)
    kp = _write(tmp_path / "far.mrc", m, 1.0)
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, kp)
    ok = _write(tmp_path / "near.mrc", _blob(rf.n_big, (rf.n_big // 2,) * 2 + (rf.n_big // 2 + 18,), 3.0), 1.0)
    assert float(rf.mask(prj, ok).max()) > 0.5


def test_header_translation_on_a_map_without_origin_is_honoured(prj, tmp_path):
    """Against a map without an origin (0 = unset), a mask in the map's own box and pixel size whose header says +8 A
    along x is moved 8 voxels at 1 A (an origin other than 0 is a translation, on the same grid too); only the centred
    origin another program writes for its own box (-n / 2 x the pixel size) says nothing more than centre on centre,
    in the map's box (the test above) or in another box."""
    mp = _write(tmp_path / "zero.mrc", np.zeros((32,) * 3), 1.0)
    m = _blob(32, (16, 16, 16), 2.5)
    kp = _write(tmp_path / "moved8.mrc", m, 1.0, (8.0, 0.0, 0.0))
    want = np.zeros_like(m)
    want[:, :, 8:] = m[:, :, :-8]
    assert np.array_equal(jobs.load_mask(prj, kp, 32, 1.0, like=mp), want)
    k48 = _write(tmp_path / "centred48.mrc", _blob(48, (25, 22, 24), 3.0), 1.0, (-24.0,) * 3)
    assert np.array_equal(jobs.load_mask(prj, k48, 32, 1.0, like=mp), jobs.load_mask(prj, k48, 32, 1.0, like=None))


def test_region_crop_refusal_reads_the_crop_share(prj, tmp_path):
    """RecentredFrame.mask decides "nothing of it in the region's box" from the share of the mask's weight the cut
    keeps: a soft mask peaking at 0.4 outside the box (an all-zero cut) is refused; a cut holding 0.4 weights is kept
    though the mask peaks at 1 elsewhere."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    c = rf.n_big // 2
    far = 0.4 * _blob(rf.n_big, (c, c, c - 30), 3.0)
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, _write(tmp_path / "soft_far.mrc", far, 1.0))
    both = 0.4 * _blob(rf.n_big, (c, c, c + 18), 3.0) + _blob(rf.n_big, (c, c, c - 30), 3.0)
    out = rf.mask(prj, _write(tmp_path / "soft_near.mrc", both, 1.0))
    assert float(out.max()) == pytest.approx(0.4, abs=0.01)


def test_bare_hetero_reference_places_the_mask_against_its_start_class(prj, tmp_path):
    """A HeteroRefine reference given as a job with classes and no class ("25") starts from its class 1
    (jobs_hetero._reference); without poses the given mask is placed against that same class's map, not against the
    job's largest class (class maps of one job with different origins: an 8 A header difference is 8 voxels at 1 A)."""
    from types import SimpleNamespace
    from celeris.jobinputs import map_paths
    from celeris.jobs_hetero import _reference, hetero_mask_like
    from celeris.jobs_refine3d import like_path
    j = prj.new_job("Class3D", {})
    prj.write_mrc(j.out("class01_map_nomask.mrc"), np.zeros((32,) * 3, np.float32), 1.0, origin_a=(-16.0,) * 3)
    prj.write_mrc(j.out("class02_map_nomask.mrc"), np.zeros((32,) * 3, np.float32), 1.0, origin_a=(-8.0, -16.0, -16.0))
    prj.set_status(j, "finished", {"classes": 2,
                                   "class_table": [{"cls": 1, "particles": 10}, {"cls": 2, "particles": 100}]})
    j = prj.job(j.id)
    s = SimpleNamespace(references=("decoy", str(j.id)), mask="")
    assert _reference(prj, str(j.id))[2].endswith("class 1")
    like = hetero_mask_like(s, None, prj)
    assert like_path(prj, like) == map_paths(j, 1)["map"]
    kp = _write(tmp_path / "on_class1.mrc", _blob(32, (16, 16, 16), 3.0), 1.0, (-12.0, -16.0, -16.0))
    got = jobs.load_mask(prj, kp, 32, 1.0, like=like)
    assert np.array_equal(got, jobs.load_mask(prj, kp, 32, 1.0, like=f"{j.id}:1"))
    assert not np.allclose(got, jobs.load_mask(prj, kp, 32, 1.0, like=f"{j.id}:2"), atol=0.1)


def _nested_project(prj, tmp_path):
    """A consensus refinement (32^3 at 1 A), a refinement in a re-centred region's frame of it (16^3, region +8 A along
    x), a mask on that region map and particles: what a second, nested Subtract would be made from."""
    cons = prj.new_job("Refine3D", {}, [], "consensus")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((32,) * 3, np.float32), 1.0)
    prj.set_status(cons, "finished", {})
    reg = prj.new_job("Refine3D", {}, [], "region")
    prj.write_mrc(reg.out("map_nomask.mrc"), _blob(16, (8, 8, 8), 2.0), 1.0, origin_a=(16.0, 8.0, 8.0))
    prj.set_status(reg, "finished", {"frame": {"kind": "region", "centre_a": [8.0, 0.0, 0.0],
                                               "world_centre_a": [24.0, 16.0, 16.0], "of": prj.job(cons.id).name}})
    mj = prj.new_job("MaskCreate", dict(map=reg.id), [reg], "small")
    prj.write_mrc(mj.out("mask.mrc"), _blob(16, (8, 8, 11), 2.0), 1.0, origin_a=(16.0, 8.0, 8.0))
    prj.set_status(mj, "finished", {})
    ex = prj.new_job("Extract", dict(box=16, out_apix=1.0), [], "ex")
    prj.set_status(ex, "finished", dict(particles=0, box=16))
    return prj.job(cons.id), prj.job(reg.id), prj.job(mj.id), prj.job(ex.id)


def test_nested_recentring_is_refused(prj, tmp_path):
    """A re-centring Subtract of a map that is itself in a re-centred region's frame (a region of a region): its centre is
    measured from that region's centre, while frame records and the jobs placing maps and masks read centres from the
    consensus map, so a start map was cut a region's offset away (a 12^3 crop +3 A from a +8 A parent read at -5 A).
    Refused when the Subtract is made, when it runs (its map job's frame known only then) and by every job working in
    the frame of such a Subtract made before; a Subtract that does not re-centre is made."""
    from celeris.jobspec import params_of
    from celeris.subtract import SubtractSettings, map_frame, recentred_frame, run_subtract, subtract_job
    cons, reg, mj, ex = _nested_project(prj, tmp_path)
    with pytest.raises(ValueError, match="region of a region"):
        subtract_job(prj, ex, reg, mj, SubtractSettings(box=12))
    subtract_job(prj, ex, reg, mj, SubtractSettings(recentre=False, box=12))         # (not re-centred: made)
    p = dict(params_of(SubtractSettings(box=12)), particles=ex.id, poses=reg.id, mask=mj.id, source=ex.id)
    queued = prj.new_job("Subtract", p, [ex, reg, mj], "nested_queued")             # (made before the refusal)
    with pytest.raises(ValueError, match="region of a region"):
        run_subtract(prj, queued, log=lambda *a: None)
    old = prj.new_job("Subtract", p, [ex, reg, mj], "nested_old")
    prj.set_status(old, "finished", dict(recentred=True, mask_centre_a=[3.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="region of a region"):
        recentred_frame(prj, prj.job(old.id), 1.0, 12)
    with pytest.raises(ValueError, match="region of a region"):
        map_frame(prj, prj.job(old.id), cons, 1.0, 12)


def test_centred_origin_mask_in_the_region_box_is_in_the_region_frame(prj, tmp_path):
    """As the zero-origin case above, with the mask written with the centred origin of its own box (-n / 2 x the pixel
    size, which says no more than centre on centre): it too was made on the zero-stamped region map and is in its frame
    - mask_shift read it as centre on centre while region_box_mask, seeing a non-zero origin, put it in the consensus
    frame and moved it by the region's centre (20 voxels)."""
    from celeris.frames import frame_of
    n, ap = 40, 1.0
    cons = prj.new_job("Refine3D", {}, [], "consensus")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((64,) * 3, np.float32), ap)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {})
    h1 = r.out("half1_unfil.mrc")
    prj.write_mrc(h1, np.random.default_rng(8).normal(size=(n,) * 3).astype(np.float32), ap, origin_a=(0.0, 0.0, 0.0))
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [20.0, 0.0, 0.0],
                                             "world_centre_a": [20.0, 20.0, 20.0], "of": prj.job(cons.id).name}})
    rj = prj.job(r.id)
    m = _blob(n, (20, 20, 10), 3.0)
    kp = _write(tmp_path / "exported_centred.mrc", m, ap, (-20.0, -20.0, -20.0))
    assert np.array_equal(jobs.load_mask(prj, kp, n, ap, frame=frame_of(prj, rj), like=h1), m)


def test_region_crop_share_is_of_the_whole_mask(prj, tmp_path):
    """RecentredFrame.mask judges the crop against the mask's whole weight, not against what the intermediate box (the
    region's box plus its offset) holds: a 25^3 mask whose one voxel lies outside that 8^3 box was clipped to an empty
    mask there and passed (nothing to compare with); an 8^3 mask moved +2 A by its header, whose 1.0 voxel leaves the
    box while the 0.4 one stays in the crop, was refused by load_mask's own check ("mostly outside the map's box")
    though the crop keeps 29 % of its weight."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([2.0, 0.0, 0.0], 1.0, 4)
    one = np.zeros((25,) * 3, np.float32)
    one[12, 12, 4] = 1.0
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, _write(tmp_path / "one_voxel.mrc", one, 1.0))
    mp = _write(tmp_path / "map8.mrc", np.zeros((8,) * 3), 1.0)
    two = np.zeros((8,) * 3, np.float32)
    two[4, 4, 4], two[4, 4, 7] = 0.4, 1.0
    out = rf.mask(prj, _write(tmp_path / "moved2.mrc", two, 1.0, (2.0, 0.0, 0.0)), like=mp)
    assert float(out.max()) == pytest.approx(0.4, abs=1e-3) and float(out.sum()) == pytest.approx(0.4, abs=1e-3)


def test_hetero_masks_without_poses_stay_in_the_start_class_frame(prj, tmp_path):
    """HeteroRefine without poses from a bare Class3D reference whose class 1 is in a region's frame (+4 A along x) and a
    focus mask stamped as that class's map: the starts are the class maps as stored, so the focus mask stays on them
    (x = 8 of 16) - placed with frame None it was moved to the consensus frame (x = 12). The solvent mask goes the same
    way."""
    from types import SimpleNamespace
    from celeris.jobs_hetero import hetero_mask_frame, hetero_mask_like
    j = prj.new_job("Class3D", {})
    for k in (1, 2):
        prj.write_mrc(j.out(f"class{k:02d}_map_nomask.mrc"), np.zeros((16,) * 3, np.float32), 1.0, origin_a=(12.0, 8.0, 8.0))
    prj.set_status(j, "finished", {"classes": 2, "class_table": [{"cls": 1, "particles": 10}, {"cls": 2, "particles": 10}],
                                   "frame": {"kind": "region", "centre_a": [4.0, 0.0, 0.0],
                                             "world_centre_a": [20.0, 16.0, 16.0]}})
    j = prj.job(j.id)
    kp = _write(tmp_path / "focus_on_class1.mrc", _blob(16, (8, 8, 8), 2.0), 1.0, (12.0, 8.0, 8.0))
    like = hetero_mask_like(SimpleNamespace(references=(str(j.id),)), None, prj)
    fr = hetero_mask_frame(prj, None, like)
    assert fr is not None and fr["centre_a"][0] == 4.0
    got = jobs.load_mask(prj, kp, 16, 1.0, frame=fr, like=like)
    assert np.allclose(_com(got), (8, 8, 8), atol=0.05), _com(got)
    moved = jobs.load_mask(prj, kp, 16, 1.0, frame=None, like=like)           # (the frame it was given before)
    assert abs(_com(moved)[2] - 12.0) < 0.3, _com(moved)          # (its edge cut by the box)


def test_region_crop_share_reads_the_pieces_the_crop_reaches(prj, tmp_path):
    """RecentredFrame.mask judges a crop by what it keeps of the mask pieces it reaches (connected parts of the
    mask), not of the whole mask: a 3^3 lobe kept whole in the region's box beside a large lobe elsewhere (0.17 % of
    the mask's weight) is kept as it is; a mask the region's box does not reach is refused, also when it lies wholly
    past the padded grid the mask is loaded on (an empty load: before, no weight to compare, so it passed as zeros)."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    n = rf.n_big
    c = n // 2
    m = np.zeros((n,) * 3, np.float32)
    m[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 1.0          # the lobe at the region's centre (x = +20 A)
    g = np.indices(m.shape).astype(np.float64)
    m[np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 22)) ** 2) <= 15.6] = 1.0     # x = -22 A, r 15.6 A
    assert 27.0 / float(m.sum()) < 0.002
    out = rf.mask(prj, _write(tmp_path / "two_lobes.mrc", m, 1.0)).numpy()
    want = np.zeros((40,) * 3, np.float32)
    want[19:22, 19:22, 19:22] = 1.0
    assert np.array_equal(out, want)
    big = np.zeros((120,) * 3, np.float32)                     # 120^3, no origin: centre on centre on the load grid
    g = np.indices(big.shape).astype(np.float64)
    d = np.sqrt((g[0] - 60) ** 2 + (g[1] - 60) ** 2 + (g[2] - 115) ** 2)    # x = +55 A, past the load grid's +40
    big[:] = np.clip((6.0 - d) / 2.0, 0, 1)
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, _write(tmp_path / "past_the_load.mrc", big, 1.0))
    graze = m.copy()                                           # the large lobe grazing the box by a voxel
    graze[c, c, c:c + 2] = 1.0
    g = np.indices(m.shape).astype(np.float64)
    graze[np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 16)) ** 2) <= 15.6] = 1.0
    out = rf.mask(prj, _write(tmp_path / "graze.mrc", graze, 1.0)).numpy()
    assert np.array_equal(out[19:22, 19:22, 19:22], want[19:22, 19:22, 19:22])
    low = m.copy()                                             # the kept lobe at 0.04 beside a peak of 1
    low[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.04
    out = rf.mask(prj, _write(tmp_path / "low_lobe.mrc", low, 1.0)).numpy()
    assert np.allclose(out, 0.04 * want)
    faint = np.zeros((n,) * 3, np.float32)                     # a lobe at 0.009 beside one at 0.5 (1.8 % of the mask)
    faint[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.009
    faint[c - 1:c + 2, c - 1:c + 2, c - 21:c - 18] = 0.5
    out = rf.mask(prj, _write(tmp_path / "faint_lobe.mrc", faint, 1.0)).numpy()
    assert np.allclose(out, 0.009 * want)


def test_centred_origin_is_importable_from_jobs():
    """docs/job-inputs.md names jobs.centred_origin: it is importable from celeris.jobs."""
    from celeris.jobs import centred_origin
    assert centred_origin((-16.0, -16.0, -16.0), (32, 32, 32), 1.0)
    assert not centred_origin((8.0, 0.0, 0.0), (32, 32, 32), 1.0)


def test_region_crop_room_for_the_frame_move_and_the_edges(prj, tmp_path):
    """RecentredFrame.mask loads a mask with room for its move into the frame of the Subtract's map: a mask made in a
    region frame at x = -30 A whose lobe sits at +52 A on its own grid (+22 A from the consensus centre) lands at +2 A
    in a region at +20 A (on the padded box alone the lobe was cut before the move: refused as empty). A mask peaking at
    0.009 kept whole passes (pieces at 5 % of the peak below 0.01); a lobe that only touches the region's box by a
    tangent voxel while lying past the padded box is weighed on a wider grid and refused."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    cons = prj.new_job("Refine3D", {}, [], "consensus_rc")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((64,) * 3, np.float32), 1.0)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {}, [], "region_m30")
    prj.write_mrc(r.out("mask.mrc"), _blob(120, (60, 60, 112), 2.0), 1.0)
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [-30.0, 0.0, 0.0],
                                             "world_centre_a": None, "of": prj.job(cons.id).name}})
    out = rf.mask(prj, prj.job(r.id).find("mask.mrc"))
    assert np.allclose(_com(out.numpy()), (20, 20, 22), atol=0.05), _com(out.numpy())
    n, c = rf.n_big, rf.n_big // 2
    low = np.zeros((n,) * 3, np.float32)
    low[c - 2:c + 3, c - 2:c + 3, c + 18:c + 23] = 0.009
    assert float(rf.mask(prj, _write(tmp_path / "low.mrc", low, 1.0)).sum()) == pytest.approx(0.009 * 125, rel=1e-4)
    big = np.zeros((160,) * 3, np.float32)                       # 160^3 centre on centre: x offset = index - 80
    g = np.indices(big.shape).astype(np.float64)
    big[np.sqrt((g[0] - 80) ** 2 + (g[1] - 80) ** 2 + (g[2] - (80 + 39 + 16)) ** 2) <= 16.0] = 1.0   # x 39 .. 71 A
    with pytest.raises(ValueError, match="region"):             # (the box ends at x = +39 A: one voxel in it)
        rf.mask(prj, _write(tmp_path / "tangent.mrc", big, 1.0))


def test_region_crop_keeps_a_faint_piece_kept_whole(prj, tmp_path):
    """A piece the region's box keeps whole passes whatever its weight: a 3^3 lobe at 0.009 beside a 3^3 lobe at 1
    outside the box (0.89 % of the mask) was refused - the pieces' level (0.01, 5 % of the peak above it) left the faint
    lobe out of every piece. Pieces are also read at the level of what the box reaches; a cut keeping only the faint
    edge of a large piece is still refused."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    n = rf.n_big
    c = n // 2
    m = np.zeros((n,) * 3, np.float32)
    m[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.009           # in the region's box (x = +20 A)
    m[c - 1:c + 2, c - 1:c + 2, c - 21:c - 18] = 1.0             # outside it (x = -20 A)
    assert 0.009 * 27 / float(m.sum()) < 0.01
    out = rf.mask(prj, _write(tmp_path / "faint_whole.mrc", m, 1.0)).numpy()
    want = np.zeros((40,) * 3, np.float32)
    want[19:22, 19:22, 19:22] = 0.009
    assert np.allclose(out, want)
    edge = np.zeros((n,) * 3, np.float32)                       # a large lobe at 1 whose faint rim alone enters the box
    g = np.indices(edge.shape).astype(np.float64)
    d = np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 16)) ** 2)
    edge[d <= 15.0] = 1.0
    edge[(d > 15.0) & (d <= 17.5)] = 0.005
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, _write(tmp_path / "faint_rim.mrc", edge, 1.0))


def test_region_crop_clipping_is_judged_on_the_source_grid(prj, tmp_path):
    """Whether a mask may reach past its load grid is read on the grid it was placed on, before its move into the
    consensus frame: a mask made in a region frame at x = -30 A, its lobe clipped by that grid's +x face, was moved 30
    voxels into the grid's interior, so no face held weight and the tip voxel left in the region's box passed as the
    whole of its piece. Weighed on the wider grid, the box keeps that one voxel of a lobe 33 voxels across: refused."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    cons = prj.new_job("Refine3D", {}, [], "consensus_src")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((64,) * 3, np.float32), 1.0)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {}, [], "region_src")
    big = np.zeros((220,) * 3, np.float32)                       # centre on centre: own-frame x = index - 110
    g = np.indices(big.shape).astype(np.float64)
    big[np.sqrt((g[0] - 110) ** 2 + (g[1] - 110) ** 2 + (g[2] - 195) ** 2) <= 16.0] = 1.0   # own x 69 .. 101 A
    prj.write_mrc(r.out("mask.mrc"), big, 1.0)
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [-30.0, 0.0, 0.0],
                                             "world_centre_a": None, "of": prj.job(cons.id).name}})
    with pytest.raises(ValueError, match="region"):             # (consensus x 39 .. 71 A: the box ends at +39 A)
        rf.mask(prj, prj.job(r.id).find("mask.mrc"))


def test_region_crop_of_an_empty_load_is_not_reloaded(prj, tmp_path, monkeypatch):
    """A mask lying wholly past its load grid (an all-zero load) is refused from that load: its face level was 0, so
    every face "held weight" and the mask was loaded again on a grid a box wider, for the same refusal."""
    from celeris import jobs as jobs_mod
    from celeris.subtract import RecentredFrame, _face_max
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    big = np.zeros((120,) * 3, np.float32)
    g = np.indices(big.shape).astype(np.float64)
    big[:] = np.clip((6.0 - np.sqrt((g[0] - 60) ** 2 + (g[1] - 60) ** 2 + (g[2] - 115) ** 2)) / 2.0, 0, 1)
    calls = []
    load0 = jobs_mod.load_mask

    def counted(*a, **k):
        calls.append(a[2])
        return load0(*a, **k)
    monkeypatch.setattr(jobs_mod, "load_mask", counted)
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, _write(tmp_path / "past_the_load2.mrc", big, 1.0))
    assert len(calls) == 1, calls
    assert _face_max(torch.zeros((8, 8, 8))) == 0.0


def test_region_crop_share_works_on_the_region_not_the_grid(tmp_path, monkeypatch):
    """crop_share's per-piece fallback labels and weighs a window about the region's box that grows only while a piece
    it reaches runs into its sides, in float32 with float64 sums: no full-grid weighted copy, float64 copy, label
    array or box mask (at 1024^3: 4 + 8 + 4 + 1 GiB). Measured by tracemalloc (numpy's allocations) on a 160^3 grid:
    under a quarter of the grid's float32 bytes (the old fallback's label array alone was the grid's size). A window that
    would not fit in the host memory left is refused with the reason. mask_weight sums the file slab by slab (the old
    sum held the whole file, its float64 copy and the clipped copy: 5 x its float32 bytes)."""
    import tracemalloc
    from celeris import engine, subtract
    from celeris.subtract import crop_share
    n, c = 160, 80
    v = np.zeros((n,) * 3, np.float32)
    v[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.009             # kept whole by the box about x = +20
    g = np.indices(v.shape).astype(np.float64)
    v[np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 40)) ** 2) <= 30.0] = 1.0
    del g
    t = torch.from_numpy(v)
    tracemalloc.start()
    try:
        share = crop_share(t, (0, 0, 20), 40)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert share == pytest.approx(1.0)
    assert peak < 0.25 * v.nbytes, (peak, v.nbytes)
    with monkeypatch.context() as mp:
        mp.setattr(engine, "_host_available", lambda: 1e5)
        with pytest.raises(ValueError, match="host memory"):
            crop_share(t, (0, 0, 20), 40)
    p = Project(str(tmp_path / "prj_w"))
    kp = _write(tmp_path / "weight.mrc", v, 1.0)
    want = float(np.clip(v.astype(np.float64), 0, 1).sum())
    tracemalloc.start()
    try:
        got = jobs.mask_weight(p, kp, 1.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got == pytest.approx(want, rel=1e-9)
    assert peak < 0.5 * v.nbytes, (peak, v.nbytes)
    assert subtract.MASK_MIN_SHARE == 0.01


def test_region_crop_pieces_hold_beside_a_bright_voxel_and_on_any_grid(prj, tmp_path):
    """A 0.009 lobe kept whole beside one voxel of a large unit lobe reaching into the box (both piece levels 0.01: the
    faint lobe was in no piece) passes: pieces are also read above 0 and at the faintest piece of the cut's own level.
    The levels do not depend on the grid: a 0.02 lobe joined by a 0.005 bridge to a 0.04 mass passes by the mask
    file's peak (0.9, past the load grid: the grid's peak of 0.04 put the level under the bridge, and the refusal was
    final as a wider grid was not loaded)."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    n, c = rf.n_big, rf.n_big // 2
    m = np.zeros((n,) * 3, np.float32)
    g = np.indices(m.shape).astype(np.float64)
    m[np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 16)) ** 2) <= 15.0] = 1.0     # x -31 .. -1 A
    m[c, c, c - 1:c + 1] = 1.0                                   # one voxel of it at x = 0, in the box
    m[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.009
    out = rf.mask(prj, _write(tmp_path / "bright_tangent.mrc", m, 1.0)).numpy()
    assert np.allclose(out[19:22, 19:22, 19:22], 0.009) and out[20, 20, 0] == 1.0
    f = np.zeros((160,) * 3, np.float32)                         # 160^3 centre on centre: x offset = index - 80
    f[79:82, 79:82, 82:85] = 0.02                                # the lobe at x +2 .. +4 A, in the box (0 .. 39)
    f[80, 80, 71:82] = 0.005                                     # the bridge, x -9 .. +1 A
    g = np.indices(f.shape).astype(np.float64)
    f[np.sqrt((g[0] - 80) ** 2 + (g[1] - 80) ** 2 + (g[2] - 62) ** 2) <= 8.0] = 0.04        # the mass, x -26 .. -10 A
    f[79:82, 79:82, 149:152] = 0.9                               # x +70 A: past the 80^3 load grid (+-40 A)
    out = rf.mask(prj, _write(tmp_path / "bridge.mrc", f, 1.0)).numpy()
    assert float(out.max()) == pytest.approx(0.02, abs=1e-6)


def test_region_crop_clipping_seen_through_a_fractional_move(prj, tmp_path):
    """A frame 30.5 A off: the move interpolates half voxels. A tip kept in the box, one empty layer, then a large lobe
    past the source grid's face: both faces read 0 before and after the move, and the tip passed as its whole piece -
    on a wider grid the interpolation joins it to the lobe. Two face layers are read: weighed on the wider grid,
    refused."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    cons = prj.new_job("Refine3D", {}, [], "consensus_frac")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((64,) * 3, np.float32), 1.0)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {}, [], "region_frac")
    big = np.zeros((240,) * 3, np.float32)                       # own-frame x = index - 120; source grid x -71 .. +70
    big[120, 120, 189] = 1.0                                     # the tip at +69
    g = np.indices(big.shape).astype(np.float64)
    big[np.sqrt((g[0] - 120) ** 2 + (g[1] - 120) ** 2 + (g[2] - 207) ** 2) <= 16.0] = 1.0   # the lobe, +71 .. +103
    prj.write_mrc(r.out("mask.mrc"), big, 1.0)
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [-30.5, 0.0, 0.0],
                                             "world_centre_a": None, "of": prj.job(cons.id).name}})
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, prj.job(r.id).find("mask.mrc"))


def test_region_crop_ringing_room_and_memory(prj, tmp_path, monkeypatch):
    """Three limits of the per-piece rule. A soft mask resampled from 0.5 to 1 A/px rings far from itself (exact Fourier
    crop): a box wholly outside it held only that ringing, a piece of its own kept whole, and passed - weights under
    MASK_NOISE of the mask's peak are none. A frame move with a fractional part interpolates one voxel further than its
    whole voxels: the load grid has that room (30.0000005 A: 31 voxels). A wider load that would not fit in the host
    memory left is not made (the piece weighed by its part on the first grid)."""
    from celeris import engine, jobs as jobs_mod
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([20.0, 0.0, 0.0], 1.0, 40)
    g = np.indices((160,) * 3).astype(np.float64)                 # 160^3 at 0.5 A: x offset = (index - 80) / 2 A
    d = np.sqrt((g[0] - 80) ** 2 + (g[1] - 80) ** 2 + (g[2] - 40) ** 2) / 2      # about x = -20 A
    soft = (0.5 * (1 + np.cos(np.pi * np.clip((d - 6.0) / 6.0, 0, 1)))).astype(np.float32)   # r 6 A, 6 A soft edge
    del g, d
    with pytest.raises(ValueError, match="region"):
        rf.mask(prj, _write(tmp_path / "soft_half_A.mrc", soft, 0.5))
    cons = prj.new_job("Refine3D", {}, [], "consensus_eps")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((64,) * 3, np.float32), 1.0)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {}, [], "region_eps")
    prj.write_mrc(r.out("mask.mrc"), _blob(64, (32, 32, 32), 2.0), 1.0)
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [-30.0000005, 0.0, 0.0],
                                             "world_centre_a": None, "of": prj.job(cons.id).name}})
    assert rf._move_vox(prj, prj.job(r.id).find("mask.mrc"), None) == 31
    big = np.zeros((160,) * 3, np.float32)                       # the tangent lobe of the test above
    g = np.indices(big.shape).astype(np.float64)
    big[np.sqrt((g[0] - 80) ** 2 + (g[1] - 80) ** 2 + (g[2] - (80 + 39 + 16)) ** 2) <= 16.0] = 1.0
    del g
    calls = []
    load0 = jobs_mod.load_mask
    monkeypatch.setattr(jobs_mod, "load_mask", lambda *a, **k: (calls.append(a[2]), load0(*a, **k))[1])
    monkeypatch.setattr(engine, "_host_available", lambda: 1e7)  # (the windows fit, a 120^3 wider load does not)
    out = rf.mask(prj, _write(tmp_path / "tangent_small_ram.mrc", big, 1.0))
    assert len(calls) == 1 and float(out.sum()) > 0


def test_region_crop_tries_the_whole_mask_level_first(monkeypatch):
    """The cheap level (the whole mask's, 0.01 of its peak) is tried first: a 0.1 lobe kept whole, joined by a 0.006
    bridge to a large lobe outside, ran the cut's lower level (0.005) first, whose pieces grew the window to the whole
    grid and met the host-memory refusal before the 0.01 level could pass the lobe."""
    from celeris import engine
    from celeris.subtract import crop_share
    n, c = 160, 80
    v = np.zeros((n,) * 3, np.float32)
    v[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.1               # the lobe, in the box about x = +20
    v[c, c, c - 40:c + 19] = 0.006                                # the bridge to the large lobe at x = -50
    g = np.indices(v.shape).astype(np.float64)
    v[np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 55)) ** 2) <= 20.0] = 1.0
    del g
    monkeypatch.setattr(engine, "_host_available", lambda: 4e6)  # (a 60^3 window fits, the whole grid does not)
    assert crop_share(torch.from_numpy(v), (0, 0, 20), 40) == pytest.approx(1.0)


def test_region_crop_a_whole_piece_decides_before_the_window_grows(monkeypatch):
    """A faint lobe wholly in the box beside the tip of a large lobe outside: the lobe's share is final in the first
    window, so the large lobe running past it neither grows the window nor meets the host-memory refusal."""
    from celeris import engine
    from celeris.subtract import crop_share
    n, c = 160, 80
    v = np.zeros((n,) * 3, np.float32)
    v[c - 1:c + 2, c - 1:c + 2, c + 19:c + 22] = 0.1               # the lobe, in the box about x = +20
    g = np.indices(v.shape).astype(np.float64)
    v[np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - (c - 19)) ** 2) <= 20.0] = 1.0   # its tip at x = +1
    del g
    monkeypatch.setattr(engine, "_host_available", lambda: 4e6)
    assert crop_share(torch.from_numpy(v), (0, 0, 20), 40) == pytest.approx(1.0)


def test_region_crop_a_frame_shift_cannot_hide_clipping(prj, tmp_path):
    """A 40^3 mask made in a region frame +4 A along x: a piece of ~9,900 voxels grazes the 8^3 box by one voxel. Cut
    to the load grid before its move, the piece lost its far part and the faces were blank after the move, so the one
    voxel kept counted as the whole piece."""
    from celeris.subtract import RecentredFrame
    rf = RecentredFrame([-8.0, 0.0, 0.0], 1.0, 8)
    cons = prj.new_job("Refine3D", {}, [], "consensus_s4")
    prj.write_mrc(cons.out("map_nomask.mrc"), np.zeros((40,) * 3, np.float32), 1.0)
    prj.set_status(cons, "finished", {})
    r = prj.new_job("Refine3D", {}, [], "region_s4")
    m = np.zeros((40,) * 3, np.float32)                           # own x = index - 20; consensus x = own x + 4
    g = np.indices(m.shape).astype(np.float64)
    m[np.sqrt((g[0] - 20) ** 2 + (g[1] - 20) ** 2 + (g[2] - 24.3) ** 2) <= 13.31] = 1.0   # consensus x -5 .. 21.6
    assert 9000 < m.sum() < 10500
    prj.write_mrc(r.out("mask.mrc"), m, 1.0)
    prj.set_status(r, "finished", {"frame": {"kind": "region", "centre_a": [4.0, 0.0, 0.0],
                                             "world_centre_a": None, "of": prj.job(cons.id).name}})
    with pytest.raises(ValueError, match="region"):               # (the box: consensus x -12 .. -5)
        rf.mask(prj, prj.job(r.id).find("mask.mrc"))


def test_region_crop_keeps_a_faint_lobe_beside_a_bright_one_outside():
    """An 8^3 box keeps a whole 3^3 lobe of weight 0.005; a 10^3 lobe of weight 1 lies outside. The whole mask's
    level (0.01) erased the faint lobe, and the box was said to hold none of the mask."""
    from celeris.subtract import crop_share
    v = np.zeros((40,) * 3, np.float32)
    v[19:22, 19:22, 19:22] = 0.005
    v[15:25, 15:25, 28:38] = 1.0
    assert crop_share(torch.from_numpy(v), (0, 0, 0), 8, 1.0) == pytest.approx(1.0)


def test_a_map_that_cannot_be_found_is_said(prj, monkeypatch):
    """like_path: a map job whose map cannot be read (an error, not a job without a map) is told to the log - the mask
    then goes centre on centre - and still returns None."""
    from celeris import jobs_refine3d
    j = prj.new_job("Class3D", {})
    prj.set_status(j, "finished", {})

    def boom(*a, **k):
        raise KeyError("class 7")
    monkeypatch.setattr(jobs_refine3d, "map_job", boom)
    lines = []
    assert jobs_refine3d.like_path(prj, f"{j.id}:7", log=lines.append) is None
    assert len(lines) == 1 and "could not be found" in lines[0] and "centre on centre" in lines[0]
    assert jobs_refine3d.like_path(prj, f"{j.id}:7") is None      # (no log: as before)
