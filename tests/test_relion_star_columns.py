# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION tomography stars with columns missing: refused with the column's name, or read as RELION reads them - not
read as 0 / NaN into wrong positions and CTFs. CPU, < 1 s.

    pytest -q tests/test_relion_star_columns.py
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from celeris import tomo_io, tomo_pick
from celeris.star import write_star


def _particles(path, centred=True):
    n = 4
    cols = dict(rlnTomoName=["TS_01"] * n)
    if centred:
        cols.update(rlnCenteredCoordinateXAngst=np.arange(n) * 100.0, rlnCenteredCoordinateYAngst=np.zeros(n),
                    rlnCenteredCoordinateZAngst=np.zeros(n))
    else:                                            # a RELION 4 / Warp star: pixel coordinates
        cols.update(rlnCoordinateX=np.arange(n) * 10.0 + 500, rlnCoordinateY=np.full(n, 400.0),
                    rlnCoordinateZ=np.full(n, 150.0))
    write_star(str(path), {"particles": pd.DataFrame(cols)})


def test_pixel_coordinates_are_refused_not_read_as_the_centre(tmp_path):
    # before: every pick at (0, 0, 0) + the frame offset - the tomogram's centre - and no error
    p = tmp_path / "particles.star"
    _particles(p, centred=False)
    ts_set = SimpleNamespace(series=[dict(name="TS_01")])
    with pytest.raises(ValueError, match="rlnCenteredCoordinateXAngst.*RELION 4 / Warp"):
        tomo_pick.read_relion_particles(str(p), ts_set)


def _tilt_series(tmp_path, drop=(), defocus=True):
    n = 5
    tilt = np.array([0.0, 3.0, -3.0, 6.0, -6.0])
    d = dict(rlnMicrographMovieName=[f"frames/TS_01_{i + 1:03d}_{t:.1f}.eer" for i, t in enumerate(tilt)],
             rlnTomoTiltMovieFrameCount=np.full(n, 10), rlnTomoNominalStageTiltAngle=tilt,
             rlnTomoNominalTiltAxisAngle=np.full(n, 85.0), rlnMicrographPreExposure=np.arange(n) * 3.0,
             rlnTomoNominalDefocus=np.full(n, -4.0))
    if defocus:
        d["rlnDefocusU"] = np.full(n, 40000.0)
    for c in drop:
        d.pop(c)
    write_star(str(tmp_path / "TS_01.star"), {"TS_01": pd.DataFrame(d)})
    g = pd.DataFrame(dict(rlnTomoName=["TS_01"], rlnTomoTiltSeriesStarFile=["TS_01.star"], rlnVoltage=[300.0],
                          rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1],
                          rlnMicrographOriginalPixelSize=[1.0]))
    write_star(str(tmp_path / "tilt_series.star"), {"global": g})
    return str(tmp_path / "tilt_series.star")


@pytest.mark.parametrize("col", ["rlnMicrographPreExposure", "rlnTomoNominalStageTiltAngle"])
def test_tilt_series_without_dose_or_angles_is_refused(tmp_path, col):
    # before: a bare KeyError (pre-exposure) / NaN tilt angles (TomoPick's template weight NaN: no picks)
    with pytest.raises(ValueError, match=col):
        tomo_io.read_relion_tilt_series(_tilt_series(tmp_path, drop=(col,)))


def test_defocus_u_alone_is_round(tmp_path):
    # before: defocus V and angle NaN - every CTF of the series NaN
    (ser, cols), = tomo_io.read_relion_tilt_series(_tilt_series(tmp_path))
    assert ser["ctf"]
    assert np.allclose(cols["defocus_v"], cols["defocus_u"]) and np.allclose(cols["defocus_angle"], 0.0)
    assert np.allclose(cols["tilt_deg"], [0, 3, -3, 6, -6])


@pytest.mark.parametrize("v", ["data_2026/mic.mrc", "_data/mic.mrc", 'a "quoted" mic.mrc', "loop_x.mrc", "#hash.mrc",
                               "with space.mrc", "it's.mrc", "'quoted'", '"dq"', "$x", ";semi", 'a"b.mrc', "save_1",
                               "stop_x", "global_y", "plain.mrc", "", 'foo" bar\'', "'", 'end"'])
@pytest.mark.parametrize("ncol", [1, 2])
def test_star_values_round_trip(tmp_path, v, ncol):
    """write_star then read_star gives every value back: names beginning with a STAR word or reserved character
    (data_ / loop_ / save_ / stop_ / global_, _, #, $, ;, a quote) are quoted, and a value holding a double quote is
    quoted with the other quote character - to_csv's doubled quotes ("a ""quoted"" mic") split the row, and in a
    one-column loop a name like data_2026/mic.mrc ended the table."""
    from celeris.star import read_star, write_star
    df = pd.DataFrame({"rlnMicrographName": [v, "b.mrc"]})
    if ncol == 2:
        df["rlnOther"] = ["x y", "z"]
    write_star(str(tmp_path / "t.star"), {"micrographs": df, "after": pd.DataFrame({"rlnK": [1]})})
    b = read_star(str(tmp_path / "t.star"))
    assert list(b["micrographs"]["rlnMicrographName"]) == [v, "b.mrc"]
    assert len(b["after"]) == 1
    if ncol == 2:
        assert list(b["micrographs"]["rlnOther"]) == ["x y", "z"]


def test_star_value_that_no_quote_can_hold_is_refused(tmp_path):
    from celeris.star import write_star
    with pytest.raises(ValueError):
        write_star(str(tmp_path / "t.star"), {"m": pd.DataFrame({"rlnMicrographName": ['a" b\' c d']})})


def test_star_numeric_object_column_written(tmp_path):
    """An object column of numbers (pd.Series([1, 2], dtype=object)) raised at .str in write_star: only its string
    values are looked at for quoting."""
    from celeris.star import read_star, write_star
    df = pd.DataFrame({"rlnK": pd.Series([1, 2], dtype=object), "rlnName": pd.Series([3.5, "_x"], dtype=object)})
    write_star(str(tmp_path / "t.star"), {"m": df})
    b = read_star(str(tmp_path / "t.star"))["m"]
    assert list(b["rlnK"]) == [1, 2] and [str(x) for x in b["rlnName"]] == ["3.5", "_x"]
