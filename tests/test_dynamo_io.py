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


def test_a_write_that_fails_leaves_the_file_it_would_replace(tmp_path, monkeypatch):
    """Tables, catalogues and volumes are written to a temporary file and renamed: a write that stops half way (a
    rerun killed, a full disk) leaves the earlier file whole and no part file under its name."""
    from celeris import dynamo_io as dio
    tbl, doc, em = tmp_path / "t.tbl", tmp_path / "t.doc", tmp_path / "t.em"
    a = np.arange(3 * dio.MIN_COLUMNS, dtype=np.float64).reshape(3, -1)
    dio.write_tbl(pd.DataFrame(a), str(tbl))
    dio.write_doc(str(doc), {1: "a.mrc", 2: "b.mrc"})
    dio.write_em(str(em), np.ones((2, 3, 4), np.float32))
    before = [p.read_bytes() for p in (tbl, doc, em)]

    class Boom(Exception):
        pass

    class Bad(dict):                                  # the catalogue's second entry fails after the first is written
        def __getitem__(self, k):
            if k == 2:
                raise Boom()
            return dict.__getitem__(self, k)
    with pytest.raises(Boom):
        dio.write_doc(str(doc), Bad({1: "x.mrc", 2: "y.mrc"}))
    real = np.isfinite
    calls = []

    def finite(v):                                   # the table's second row fails
        calls.append(1)
        if len(calls) > len(dio.INT_COLUMNS):
            raise Boom()
        return real(v)
    monkeypatch.setattr(dio.np, "isfinite", finite)
    with pytest.raises(Boom):
        dio.write_tbl(pd.DataFrame(a + 1), str(tbl))
    monkeypatch.setattr(dio.np, "isfinite", real)
    assert [p.read_bytes() for p in (tbl, doc, em)] == before
    assert sorted(os.listdir(tmp_path)) == ["t.doc", "t.em", "t.tbl"]
    dio.write_tbl(pd.DataFrame(a + 1), str(tbl))
    assert np.allclose(dio.read_tbl(str(tbl)).to_numpy()[:, :a.shape[1]], a + 1)


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    """project._atomic (every whole-file write: the Warp / AreTomo / IMOD exports, the helical results): a writer that
    fails half way leaves the earlier file and nothing under the temporary name (the writer ran before the cleanup
    was armed); the helical search's candidates.json goes through it."""
    from celeris import helsearch, project
    p = tmp_path / "a" / "x.json"

    def good(t):
        with open(t, "w") as fh:
            fh.write("old")

    def bad(t):
        with open(t, "w") as fh:
            fh.write("half")
            fh.flush()
            raise OSError(28, "No space left on device")
    project._atomic(str(p), good)
    with pytest.raises(OSError):
        project._atomic(str(p), bad)
    assert p.read_text() == "old" and os.listdir(p.parent) == ["x.json"]
    c = tmp_path / "a" / "candidates.json"
    helsearch.write_candidates(str(c), dict(rows=[1, 2], best=dict(rise_a=float("nan"))))
    first = c.read_text()
    assert "NaN" not in first
    with pytest.raises(TypeError):
        helsearch.write_candidates(str(c), dict(rows=[1, object()]))
    assert c.read_text() == first and sorted(os.listdir(p.parent)) == ["candidates.json", "x.json"]
    em = tmp_path / "v.em"                           # a volume whose write fails: the earlier file, no part file
    from celeris import dynamo_io as dio
    dio.write_em(str(em), np.ones((2, 3, 4), np.float32))
    was = em.read_bytes()

    class Half(np.ndarray):                          # the header is written, the data fails
        def tobytes(self, *a, **k):
            raise OSError(28, "No space left on device")
    real = np.ascontiguousarray
    monkeypatch.setattr(dio.np, "ascontiguousarray", lambda *a, **k: real(*a, **k).view(Half))
    with pytest.raises(OSError):
        dio.write_em(str(em), np.zeros((2, 3, 4), np.float32))
    assert em.read_bytes() == was and [x for x in os.listdir(tmp_path) if x.startswith("v.em")] == ["v.em"]
