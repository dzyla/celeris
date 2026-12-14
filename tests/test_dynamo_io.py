# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dynamo file formats (dynamo_io.py): .tbl, .em, .doc, .vll.

    CELERIS_DEVICE=cpu pytest -q tests/test_dynamo_io.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_ref import needs_dynamo, run  # noqa: E402

from celeris import dynamo_io as dio  # noqa: E402

INT_COLS = [1, 2, 3, 12, 13, 20, 21, 22, 23, 31, 32, 34, 35]


def _table(n_cols, rows=3):
    rng = np.random.default_rng(0)
    names = list(dio.TBL_NAMES) + ["col%d" % i for i in range(42, n_cols + 1)]
    names = names[:n_cols]
    df = pd.DataFrame(rng.normal(size=(rows, n_cols)).round(3), columns=names)
    for c in INT_COLS:
        df[names[c - 1]] = np.arange(1, rows + 1, dtype=np.int64) * c
    return df


def test_tbl_roundtrip_keeps_extra_columns(tmp_path):
    df = _table(43)
    df.loc[1, "cc"] = np.nan
    p = tmp_path / "a.tbl"
    dio.write_tbl(df, p)
    text = p.read_text(encoding="utf-8").splitlines()
    assert "." not in text[0].split()[0]
    p.write_text("# a comment\n" + p.read_text(encoding="utf-8"), encoding="utf-8")
    out = dio.read_tbl(p)
    assert out.shape == (3, 43)
    assert list(out.columns[40:]) == ["eig", "col42", "col43"]
    pd.testing.assert_frame_equal(out, df, check_dtype=False)


def test_tbl_one_row_and_35_columns(tmp_path):
    df = _table(35, rows=1)
    p = tmp_path / "b.tbl"
    dio.write_tbl(df, p)
    out = dio.read_tbl(p)
    assert out.shape == (1, 35)
    pd.testing.assert_frame_equal(out, df, check_dtype=False)


def test_tbl_matlab_complex_entries(tmp_path):
    # real tables hold MATLAB complex numbers where acos went past 1 (EMPIAR-10702, column 28): the real part
    p = tmp_path / "c.tbl"
    row = ["1"] + ["0"] * 26 + ["0+1.2074e-06i"] + ["0"] * 7
    p.write_text(" ".join(row) + "\n" + " ".join(row[:27] + ["2.5-3i"] + row[28:]) + "\n", encoding="utf-8")
    out = dio.read_tbl(p)
    assert out["daxis"].tolist() == [0.0, 2.5]
    p.write_text(" ".join(["1"] + ["x"] + ["0"] * 33) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        dio.read_tbl(p)


@pytest.mark.parametrize("dt,code", [(np.float32, 5), (np.int16, 2), (np.int8, 1)])
def test_em_roundtrip_types(tmp_path, dt, code):
    rng = np.random.default_rng(1)
    v = (rng.normal(size=(5, 6, 7)) * 20).astype(dt)
    p = tmp_path / "v.em"
    # hand-written header of the given type, x fastest
    hdr = bytearray(512)
    hdr[0], hdr[3] = 6, code
    hdr[4:16] = np.array([7, 6, 5], "<i4").tobytes()
    p.write_bytes(bytes(hdr) + v.astype(v.dtype.newbyteorder("<")).tobytes())
    a, h = dio.read_em(p)
    assert a.shape == (5, 6, 7) and h["dtype_code"] == code
    np.testing.assert_array_equal(a, v.astype(np.float32))
    q = tmp_path / "w.em"
    dio.write_em(q, v)
    b, h2 = dio.read_em(q)
    assert h2["dtype_code"] == 5 and q.read_bytes()[3] == 5
    np.testing.assert_array_equal(b, v.astype(np.float32))


def test_em_refuses_big_endian(tmp_path):
    p = tmp_path / "x.em"
    p.write_bytes(bytes([3]) + bytes(511))
    with pytest.raises(ValueError, match="machine"):
        dio.read_em(p)


def test_doc_vll_parse(tmp_path):
    d = tmp_path / "t.doc"
    dio.write_doc(d, {1: "/x/a.mrc", 2: "/x/b.mrc"})
    assert dio.read_doc(d) == {1: "/x/a.mrc", 2: "/x/b.mrc"}
    v = tmp_path / "c.vll"
    v.write_text("/x/a.mrc\n* apix = 2.7\n* ytilt = -54 66\n> a.tbl\n> b.tbl\n\n/x/b.mrc\n> c.tbl\n", encoding="utf-8")
    e = dio.read_vll(v)
    assert [x["path"] for x in e] == ["/x/a.mrc", "/x/b.mrc"]
    assert e[0]["options"] == {"apix": 2.7, "ytilt": [-54.0, 66.0]}
    assert e[0]["sources"] == ["a.tbl", "b.tbl"]
    assert e[1]["options"] == {} and e[1]["sources"] == ["c.tbl"]
    bad = tmp_path / "bad.vll"
    bad.write_text("# c\n* apix = 2\n/x/a.mrc\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.vll.*line 2"):
        dio.read_vll(bad)
    bad.write_text("> a.tbl\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        dio.read_vll(bad)


def test_doc_whitespace_and_errors(tmp_path):
    d = tmp_path / "w.doc"
    d.write_text("1\t/x/a b.mrc\n2:   /x/c.mrc\n", encoding="utf-8")
    assert dio.read_doc(d) == {1: "/x/a b.mrc", 2: "/x/c.mrc"}
    d.write_text("1 /x/a.mrc\nonlyone\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"w\.doc.*line 2"):
        dio.read_doc(d)
    d.write_text("x /x/a.mrc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        dio.read_doc(d)


@needs_dynamo
def test_em_written_by_dynamo(tmp_path):
    root = os.environ.get("DYNAMO_TUTORIAL")             # a folder made by Dynamo's dtutorial (t1/data/*.em)
    if not root:
        pytest.skip("DYNAMO_TUTORIAL not set")
    import glob
    fs = sorted(glob.glob(os.path.join(root, "t1", "data", "particle_*.em")))   # dtutorial leaves gaps in the tags
    if not fs:
        pytest.skip("tutorial particles missing")
    f = fs[0]
    a, _ = dio.read_em(f)
    assert a.shape == (64, 64, 64)
    run(["a=dread('%s')" % f, "fid=fopen('x.txt','w')", "fprintf(fid,'%.9g\\n',a(:))", "fclose(fid)"], tmp_path)
    # dread gives a(x,y,z), so a(:) runs x fastest: a C-order reshape to (nz, ny, nx) is our (z, y, x)
    ref = np.loadtxt(tmp_path / "x.txt").reshape(a.shape)
    np.testing.assert_allclose(a, ref, rtol=1e-5, atol=1e-5)
