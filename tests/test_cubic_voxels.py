# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Maps whose voxels are not cubes (the header's x, y, z spacings differ): ImportMap, the map readers of jobs and
importmap._header (Fit model / Structor map files) resample them to cubic voxels of the finest spacing, voxel 0 in
place, so a density keeps its position in A. Read with the x spacing alone, every coordinate along y and z was off by
the ratio of the spacings (Structor refused such maps)."""
import mrcfile
import numpy as np
import pytest

VS = (1.0, 1.25, 0.8)                      # x, y, z (A)
SHAPE = (60, 40, 48)                       # z, y, x: 48 x 50 x 48 A
ORIGIN = (32.0, -16.0, 48.0)               # x, y, z (A) of voxel 0
CENTRE = np.array([20.0, 27.0, 22.0])      # x, y, z (A) from voxel 0


def _blob(shape_zyx, vs_xyz, centre, sigma=3.0):
    z, y, x = (np.arange(n) * s for n, s in zip(shape_zyx, vs_xyz[::-1]))
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    r2 = (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (zz - centre[2]) ** 2
    return np.exp(-r2 / (2 * sigma ** 2)).astype(np.float32)


def _write(path, v, vs=VS, origin=ORIGIN):
    with mrcfile.new(str(path), overwrite=True) as f:
        f.set_data(np.asarray(v, np.float32))
        f.voxel_size = vs
        f.header.origin = origin
    return str(path)


def _centroid(v, apix):
    """x, y, z (A from voxel 0) of a map's density above a tenth of its maximum."""
    w = np.where(v > 0.1 * v.max(), v, 0).astype(float)
    idx = np.indices(v.shape).reshape(3, -1)
    c = (idx * w.reshape(-1)).sum(1) / w.sum()                     # z, y, x voxels
    return c[::-1] * apix


def test_resampling_keeps_the_density_in_place():
    from celeris import maputil as mu
    assert mu.anisotropic(VS) and not mu.anisotropic((1.0, 1.0, 1.0)) and not mu.anisotropic((1.0, 1.0005, 1.0))
    assert not mu.anisotropic(None) and not mu.anisotropic((0.0, 1.0, 1.0))
    v = _blob(SHAPE, VS, CENTRE)
    out, a = mu.to_cubic_voxels(v, VS)
    assert a == pytest.approx(0.8)
    assert out.shape == mu.cubic_shape(SHAPE, VS) == (60, 61, 59)
    assert _centroid(out, a) == pytest.approx(CENTRE, abs=0.05)
    # read with the x spacing alone (the old reading) the centre is off along y and z
    assert np.abs(_centroid(v, VS[0]) - CENTRE).max() > 4


def test_readers_resample_a_file(tmp_path):
    from celeris import importmap, maputil, voltools
    p = _write(tmp_path / "aniso.mrc", _blob(SHAPE, VS, CENTRE))
    assert maputil.voxel_sizes(p) == pytest.approx(VS)
    v, ap, o = importmap._header(p)                                  # Fit model / Structor map files
    assert ap == pytest.approx(0.8) and o == pytest.approx(ORIGIN)
    assert _centroid(v, ap) == pytest.approx(CENTRE, abs=0.05)
    v2, ap2 = voltools._read(p)                                      # map files of jobs: padded to a cube too
    o2 = voltools.cube_origin(p, ap2, v2.shape[0])
    assert ap2 == pytest.approx(0.8) and len(set(v2.shape)) == 1
    assert o2 + _centroid(v2, ap2) == pytest.approx(np.array(ORIGIN) + CENTRE, abs=0.05)
    v3, ap3 = maputil.read_mrc(p)                                    # stacks and plain reads: as stored
    assert v3.shape == SHAPE and ap3 == pytest.approx(1.0)
    # the origin from n?start (no header origin) uses each axis's own spacing
    q = _write(tmp_path / "start.mrc", _blob(SHAPE, VS, CENTRE), origin=(0.0, 0.0, 0.0))
    with mrcfile.open(q, mode="r+") as f:
        f.header.nxstart, f.header.nystart, f.header.nzstart = 10, 4, -5
    assert maputil.mrc_origin(q, 1.0) == pytest.approx((10.0, 5.0, -4.0))
    assert importmap._header(q)[2] == pytest.approx((10.0, 5.0, -4.0))


def test_import_map_writes_cubic_voxels(tmp_path):
    from celeris.importmap import ImportMapSettings, import_map_job, run_import_map
    from celeris.maputil import mrc_origin, read_mrc
    from celeris.project import Project
    rng = np.random.default_rng(3)
    v = _blob(SHAPE, VS, CENTRE)
    paths = {k: _write(tmp_path / f"{k}.mrc", v + (0.02 * rng.normal(size=v.shape) if k != "map" else 0))
             for k in ("map", "half1", "half2")}
    prj = Project(str(tmp_path / "p"))
    j = import_map_job(prj, ImportMapSettings(path=paths["map"], half1=paths["half1"], half2=paths["half2"],
                                              resolution_a=4.0))
    run_import_map(prj, j, log=lambda *a, **k: None)
    j = prj.job(j.id)
    m, ap = read_mrc(j.find("map.mrc"))
    assert ap == pytest.approx(0.8) and len(set(m.shape)) == 1
    with mrcfile.open(j.find("map.mrc"), header_only=True) as f:
        assert maputil_vs(f) == pytest.approx((0.8, 0.8, 0.8))
    o = np.array(mrc_origin(j.find("map.mrc"), ap))
    assert o + _centroid(m, ap) == pytest.approx(np.array(ORIGIN) + CENTRE, abs=0.05)
    for h in ("half1_unfil.mrc", "half2_unfil.mrc"):
        x, apx = read_mrc(j.find(h))
        assert x.shape == m.shape and apx == pytest.approx(0.8)
    S = prj.summary_of(j)
    assert any("resampled to cubic voxels" in w for w in S.get("warnings") or []), S.get("warnings")


def maputil_vs(f):
    from celeris.maputil import header_voxel_sizes
    return tuple(header_voxel_sizes(f.header))
