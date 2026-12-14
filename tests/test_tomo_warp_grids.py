# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_warp's image-warp grids, no GPU: non-square grids (M's GridMovement is 6 x 4) stored and read back, square
3 x 3 tables read as written before, compose on mixed grids."""
import numpy as np
import pytest

from celeris import tomo_warp as tw
from celeris.tomo_io import TiltSeriesSet


def _warp_set(T=4):
    return TiltSeriesSet(series=[dict(name="TS_1")], tilts=dict(ts=np.zeros(T, np.int32)))


def test_non_square_warp_grids_store_and_read():
    """An image warp on nx x ny nodes (M's GridMovement is 6 x 4) is stored and read back on its own grid; a table of
    square grids is written and read as before (no warp_m column, 9 value columns for 3 x 3), so older jobs' 3 x 3
    columns read unchanged. Before: at most 3 x 3 (9 columns), and every grid was square."""
    rng = np.random.default_rng(1)
    shape = (400, 560)
    s = _warp_set()
    f33 = (3, rng.normal(0, 2, (9, 2)))
    tw.write_warp(s, {0: f33, 1: None})
    assert "warp_m" not in s.tilts and "warp_x8" in s.tilts and "warp_x9" not in s.tilts
    got = tw.read_warp(s, [0, 1])
    assert got[0][0] == 3 and np.allclose(got[0][1], f33[1], atol=1e-5) and got[1] is None
    f64 = ((6, 4), rng.normal(0, 2, (24, 2)))
    tw.write_warp(s, {2: f64})
    got = tw.read_warp(s, [0, 2, 3])
    assert got[0][0] == 3 and np.allclose(got[0][1], f33[1], atol=1e-5)          # the old row as it was
    assert got[1][0] == (6, 4) and np.allclose(got[1][1], f64[1], atol=1e-5) and got[2] is None
    # the field interpolates its nodes: x along the image's width, y along its height
    nodes = tw.node_px(shape, (6, 4))
    assert nodes.shape == (24, 2) and np.allclose(nodes[5], [shape[1] - 1, 0]) and np.allclose(nodes[6], [0, (shape[0] - 1) / 3])
    assert np.allclose(tw.evaluate(got[1], nodes, shape), f64[1], atol=1e-5)
    for bad in ("9x4", "0x3", "6x4x2", "a"):
        with pytest.raises(ValueError):
            tw.parse_dims(bad)


def test_compose_on_mixed_grids():
    """compose: exact where the grids nest (a linear field on any grid, 3 nodes in 5 / 7, square grids <= 3 as
    before), else least squares on the finer node counts (a 3 x 3 field on a 6 x 4 one: close, not exact)."""
    rng = np.random.default_rng(2)
    shape = (380, 520)
    pts = rng.uniform(0, 1, (300, 2)) * [shape[1] - 1, shape[0] - 1]
    both = lambda a, b: tw.evaluate(a, pts, shape) + tw.evaluate(b, pts, shape)
    lin, f33, f64, f53 = ((2, rng.normal(0, 3, (4, 2))), (3, rng.normal(0, 3, (9, 2))),
                          ((6, 4), rng.normal(0, 3, (24, 2))), ((5, 3), rng.normal(0, 3, (15, 2))))
    for a, b, g in ((lin, f33, 3), (lin, f64, (6, 4)), (f33, f53, (5, 3)), ((3, f33[1]), (7, rng.normal(0, 1, (49, 2))), 7)):
        c = tw.compose(a, b, shape)
        assert c[0] == g and np.abs(tw.evaluate(c, pts, shape) - both(a, b)).max() < 1e-6, g
    c = tw.compose(f33, f64, shape)
    err = np.abs(tw.evaluate(c, pts, shape) - both(f33, f64))
    assert c[0] == (6, 7) and tw.compose_dims(3, (6, 4)) == ((6, 7), False)
    assert 0 < err.max() < 0.25 * np.abs(tw.evaluate(f33, pts, shape)).max()


def test_compose_keeps_an_axis_exact_where_it_can():
    """A 3 x 3 TomoPolish field on M's 6 x 4 import: no x grid <= 8 nodes holds both (6 and 3 nodes: 11), but 7 nodes
    hold 3 and 4 in y, so only x is fitted. Least squares on both axes at 6 x 4 (as before) left several times the
    error."""
    rng = np.random.default_rng(5)
    shape = (4092, 5760)
    pts = rng.uniform(0, 1, (2000, 2)) * [shape[1] - 1, shape[0] - 1]
    errs, errs64 = [], []
    for _ in range(20):
        f33, f64 = (3, rng.normal(0, 3, (9, 2))), ((6, 4), rng.normal(0, 3, (24, 2)))
        want = tw.evaluate(f33, pts, shape) + tw.evaluate(f64, pts, shape)
        c = tw.compose(f33, f64, shape)
        q = tw.node_px(shape, (21, 13))                       # the old fallback: least squares on (6, 4)
        V64 = np.linalg.lstsq(tw.field_weights(q, shape, (6, 4)),
                              tw.evaluate(f33, q, shape) + tw.evaluate(f64, q, shape), rcond=None)[0]
        top = np.abs(tw.evaluate(f33, pts, shape)).max()
        errs.append(np.abs(tw.evaluate(c, pts, shape) - want).max() / top)
        errs64.append(np.abs(tw.evaluate(((6, 4), V64), pts, shape) - want).max() / top)
    assert c[0] == (6, 7) and np.median(errs) < 0.5 * np.median(errs64), (np.median(errs), np.median(errs64))


def test_series_without_warps_joined_to_warped_ones():
    """A series without warp columns joined to one with them (tomo_io._concat: tomo_stream.import_new adding series
    to an aligned import) reads as no warp there - warp_n / warp_m are int columns filled with 0, and NaN in an older
    table reads as 0 - instead of int(nan) raising in read_warp."""
    from celeris.tomo_io import _concat
    a = _warp_set(3)
    tw.write_warp(a, {0: ((6, 4), np.ones((24, 2))), 2: (3, np.full((9, 2), 2.0))})
    cols = {k: v for k, v in a.tilts.items() if k != "ts"}
    b = {"tilt_deg": np.zeros(2, np.float32)}
    s = _concat([(dict(name="TS_1"), dict(cols, tilt_deg=np.zeros(3, np.float32))), (dict(name="TS_2"), b)])
    assert s.tilts["warp_n"].dtype.kind == "i" and list(s.tilts["warp_n"]) == [6, 0, 3, 0, 0]
    f = tw.read_warp(s, range(5))
    assert f[0][0] == (6, 4) and f[1] is None and f[2][0] == 3 and f[3] is None and f[4] is None
    s.tilts["warp_n"] = s.tilts["warp_n"].astype(np.float32)
    s.tilts["warp_n"][3:] = np.nan                         # (as a table joined before the int columns)
    s.tilts["warp_m"] = s.tilts["warp_m"].astype(np.float32)
    s.tilts["warp_m"][3:] = np.nan
    assert tw.read_warp(s, [3, 4]) == [None, None] and tw.read_warp(s, [0])[0][0] == (6, 4)


def test_series_hash_ignores_warp_columns_another_series_brought():
    """tomo_stream.series_hash: a series without an image warp hashes the same after another series of the set got
    one (write_warp adds zero-filled warp columns to every row; the Live chain then did every series again), a
    series whose own warp changed does not."""
    from celeris import tomo_stream
    from celeris.tomo_io import TiltSeriesSet, _concat
    cols = lambda n: dict(tilt_deg=np.arange(n, dtype=np.float32), x_shift_a=np.ones(n, np.float32))   # noqa: E731
    s = _concat([(dict(name="TS_1"), cols(3)), (dict(name="TS_2"), cols(2))])
    h1, h2 = tomo_stream.series_hash(s, 0), tomo_stream.series_hash(s, 1)
    tw.write_warp(s, {3: (2, np.full((4, 2), 1.5))})                 # TS_2's first tilt: a 2 x 2 warp
    assert "warp_x3" in s.tilts and not np.any(np.asarray(s.tilts["warp_x3"])[:3])
    assert tomo_stream.series_hash(s, 0) == h1 and tomo_stream.series_hash(s, 1) != h2
    h2 = tomo_stream.series_hash(s, 1)
    tw.write_warp(s, {0: (3, np.full((9, 2), 0.5))})                 # TS_1 a larger grid: TS_2 gains zero columns
    assert tomo_stream.series_hash(s, 1) == h2 and tomo_stream.series_hash(s, 0) != h1


def test_mixed_grids_survive_a_save_and_load(tmp_path):
    """A tilt table holding 6 x 4, 3 x 3 and no warp reads back the same after TiltSeriesSet.save / load (the sharded
    table's columns: warp_m, 48 value columns)."""
    from celeris.project import Project
    P = Project(str(tmp_path / "prj"))
    job = P.new_job("TomoImport", {})
    s = _warp_set(3)
    s.tilts.update(tilt_uid=np.arange(3, dtype=np.int64), z_value=np.arange(3, dtype=np.int16),
                   tilt_deg=np.zeros(3, np.float32), enabled=np.ones(3, bool))
    V64, V33 = np.arange(48.0).reshape(24, 2), np.arange(18.0).reshape(9, 2) - 3
    tw.write_warp(s, {0: ((6, 4), V64), 1: (3, V33)})
    s.save(job)
    r = TiltSeriesSet.load(P, job)
    f = tw.read_warp(r, range(3))
    assert f[0][0] == (6, 4) and np.allclose(f[0][1], V64) and f[1][0] == 3 and np.allclose(f[1][1], V33)
    assert f[2] is None
