# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The compact micrograph copy (micstore.py) on the CPU:

    - round trip: decode within half a step of the MRC's pixels, the added noise at the rule's level, an outlier pixel
      (gold) kept exactly, the numpy and torch decodes bit-identical, the copy several times smaller than the MRC;
    - read_micrograph (maputil) reads the copy while it is valid and the MRC otherwise;
    - a stale copy is never read: the MRC rewritten (new size or new mtime) -> the MRC's pixels, ensure() writes it again;
    - the MRC missing: the copy is the only copy (read_micrograph, header, to_mrc with the quantisation in the labels),
      a cut-short copy is refused;
    - free_mrc deletes the MRC only when the copy is valid and decodes;
    - a micrograph with a non-finite value gets no copy;
    - the project / job setting micrograph_format: "mrc" when unset, a job's own setting wins, an unknown name is refused.

    CELERIS_DEVICE=cpu pytest -q tests/test_micstore.py
"""
import json
import os

import numpy as np
import pytest

from celeris import maputil, micstore as ms


def _mic(seed=0, shape=(520, 700), outlier=True):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:shape[0], :shape[1]]
    base = 20 + 2 * np.sin(x / 90.0) + 1.5 * np.cos(y / 70.0)          # a slow ice gradient
    a = (base + 4.0 * rng.standard_normal(shape)).astype(np.float32)
    if outlier:
        a[100:104, 200:204] += 400.0                                     # a gold bead
    return a


def _write(tmp_path, a, name="m.mrc", dtype="float32"):
    p = str(tmp_path / name)
    maputil.write_mrc(p, a, 1.1, dtype)
    return p


def test_round_trip(tmp_path):
    a = _mic()
    p = _write(tmp_path, a)
    d = ms.write(p)
    assert d == p + ".m8z" and ms.valid(p) and ms.usable(p)
    h = ms.header(p)
    assert h["format"] == ms.FORMAT and h["shape"] == [520, 700] and abs(h["apix"] - 1.1) < 1e-6
    c = ms.read_coded(p)
    y = c.numpy()
    step = c.step
    inlier = np.ones(a.shape, bool)
    inlier.reshape(-1)[c.exc_idx] = False
    assert np.abs(y - a)[inlier].max() <= step / 2 * 1.0001 + 1e-5
    assert np.array_equal(y.reshape(-1)[c.exc_idx], a.reshape(-1)[c.exc_idx])      # the bead: exact
    assert len(c.exc_idx) >= 16
    noise = np.sqrt(np.mean((y - a)[inlier] ** 2))
    assert noise < a[inlier].std() / ms.DIVISOR / np.sqrt(12) * 1.1                # the rule's added noise
    import torch
    assert np.array_equal(c.torch("cpu").numpy(), y)                               # torch == numpy, bit for bit
    assert os.path.getsize(d) < os.path.getsize(p) / 3.0                           # float32 MRC: > 3x smaller


def test_reader_prefers_valid_copy_and_falls_back(tmp_path):
    a = _mic(1)
    p = _write(tmp_path, a, dtype="float16")
    assert np.array_equal(maputil.read_micrograph(p), a.astype(np.float16))        # no copy: the MRC as stored
    ms.write(p)
    r = maputil.read_micrograph(p)
    assert r.dtype == np.float32 and not np.array_equal(r, a.astype(np.float32))   # the copy's pixels
    assert np.abs(r - a).max() < 1.0 and np.abs(r - a).mean() < 0.2
    assert maputil.read_micrograph(p, np.float32).shape == a.shape
    os.remove(p + ms.EXT)
    assert maputil.read_micrograph(p).dtype == np.float16


def test_stale_copy_is_never_read(tmp_path):
    a, b = _mic(2), _mic(3)
    p = _write(tmp_path, a)
    ms.write(p)
    assert ms.valid(p)
    maputil.write_mrc(p, b, 1.1, "float32")                      # the MRC made again: other pixels, new mtime
    assert not ms.valid(p) and not ms.usable(p)
    assert np.array_equal(maputil.read_micrograph(p), b)
    # the same size, only the mtime moved (a copy of the project): not valid either
    ms.ensure(p)
    assert ms.valid(p)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert not ms.valid(p) and np.array_equal(maputil.read_micrograph(p), b)
    assert ms.ensure(p) and ms.valid(p)                          # written again
    assert np.abs(maputil.read_micrograph(p) - b).max() < 1.0


def test_missing_mrc_the_copy_is_the_only_copy(tmp_path):
    a = _mic(4)
    p = _write(tmp_path, a)
    ms.write(p)
    y = maputil.read_micrograph(p)
    os.remove(p)
    assert ms.usable(p) and not ms.valid(p)
    assert np.array_equal(maputil.read_micrograph(p), y)
    assert ms.shape_of(p) == (520, 700, pytest.approx(1.1))
    out = ms.to_mrc(p, str(tmp_path / "back.mrc"))
    import mrcfile
    with mrcfile.open(out, permissive=True) as m:
        assert np.array_equal(np.asarray(m.data), y)
        assert abs(float(m.voxel_size.x) - 1.1) < 1e-4
        labels = " ".join(bytes(v).decode().strip() for v in m.header.label[:2])
    assert "int8 copy: step" in labels and "m.mrc" in labels
    with open(p + ms.EXT, "r+b") as f:                           # cut short: refused, not misread
        f.truncate(os.path.getsize(p + ms.EXT) - 100)
    with pytest.raises(ValueError):
        ms.read_coded(p)
    with pytest.raises(ValueError):                              # (the MRC is gone too: nothing to fall back to)
        maputil.read_micrograph(p)
    q = _write(tmp_path, _mic(4), "n.mrc")                       # a damaged copy beside its MRC: the MRC is read
    ms.write(q)
    with open(q + ms.EXT, "r+b") as f:
        f.truncate(os.path.getsize(q + ms.EXT) - 100)
    assert np.array_equal(maputil.read_micrograph(q), _mic(4))


def test_free_mrc_needs_a_valid_decodable_copy(tmp_path):
    p = _write(tmp_path, _mic(5))
    assert not ms.free_mrc(p) and os.path.exists(p)              # no copy
    ms.write(p)
    with open(p + ms.EXT, "r+b") as f:
        f.truncate(os.path.getsize(p + ms.EXT) - 10)
    assert not ms.free_mrc(p) and os.path.exists(p)              # a damaged copy
    ms.write(p)
    assert ms.free_mrc(p) and not os.path.exists(p) and ms.usable(p)


def test_non_finite_micrograph_has_no_copy(tmp_path):
    a = _mic(6)
    a[3, 3] = np.nan
    p = _write(tmp_path, a)
    assert ms.write(p) is None and not os.path.exists(p + ms.EXT)


def test_coarse_step_when_many_pixels_exceed_the_levels(tmp_path):
    a = _mic(7, outlier=False)
    a[:60] += 300.0                                              # a band of carbon: > 0.1 % of the pixels
    e = ms.encode(a)
    assert len(e.exc_idx) <= ms.EXC_MAX * a.size and e.step > 4.0 / ms.DIVISOR * 2      # (noise 4: the plain rule gives 0.25)


def test_unknown_file_and_format_setting(tmp_path):
    bad = tmp_path / "x.mrc.m8z"
    bad.write_bytes(b"not a micrograph at all")
    assert ms.header(str(tmp_path / "x.mrc")) is None
    assert ms.project_format(str(tmp_path)) == "mrc"
    (tmp_path / "project.json").write_text(json.dumps({"name": "p"}))
    assert ms.project_format(str(tmp_path)) == "mrc"
    ms.set_project_format(str(tmp_path), "int8")
    assert ms.project_format(str(tmp_path)) == "int8"

    class J:
        root = str(tmp_path)
        params = {"micrograph_format": "project"}
    assert ms.job_format(J) == "int8"
    J.params = {"micrograph_format": "mrc"}
    assert ms.job_format(J) == "mrc"
    J.params = {}
    assert ms.job_format(J) == "mrc"
    with pytest.raises(ValueError):
        ms.check_format("png")


def test_motionctf_job_records_the_resolved_format(tmp_path):
    """A MotionCtf job stores micrograph_format resolved (the project's setting now, kept for a rerun); a job's own
    setting wins; an unknown name is refused."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    f = tmp_path / "raw" / "m0.tif"
    f.parent.mkdir()
    f.write_bytes(b"\0" * 64)
    imp = p.import_movies([str(f)])
    assert p.new_job("MotionCtf", {}, [imp], "a").params["micrograph_format"] == "mrc"
    ms.set_project_format(p, "int8")
    assert p.new_job("MotionCtf", {}, [imp], "b").params["micrograph_format"] == "int8"
    assert p.new_job("MotionCtf", {"micrograph_format": "mrc"}, [imp], "c").params["micrograph_format"] == "mrc"
    with pytest.raises(ValueError):
        p.new_job("MotionCtf", {"micrograph_format": "png"}, [imp], "d")


def test_convert_a_folder_and_back(tmp_path):
    a = _write(tmp_path, _mic(8), "a.mrc", "float16")
    (tmp_path / "sub").mkdir()
    _write(tmp_path / "sub", _mic(9), "b.mrc", "float16")
    out = ms.convert(str(tmp_path), log=lambda *_: None)
    assert out["written"] == 2 and ms.usable(a)
    assert ms.convert(str(tmp_path), log=lambda *_: None)["valid"] == 2          # nothing written twice
    ms.main(["to-mrc", a + ms.EXT, str(tmp_path / "back.mrc")])
    assert np.array_equal(maputil.read_mrc_micrograph(str(tmp_path / "back.mrc"))[0], ms.read(a))


def test_damaged_frame_falls_back_and_band_limited_image(tmp_path):
    p = _write(tmp_path, _mic(10))
    ms.write(p)
    h, pos = ms._open(p + ms.EXT)
    with open(p + ms.EXT, "r+b") as f:                           # the first zstd frame's magic zeroed
        f.seek(os.path.getsize(p + ms.EXT) - 5000)
        f.write(b"\0" * 64)
    try:
        r = maputil.read_micrograph(p)
        assert r.shape == (520, 700)                              # (a hit in a frame body may decode: no error either way)
    except Exception as e:                                        # noqa: BLE001
        pytest.fail(f"a damaged copy must not raise beside its MRC: {e!r}")
    rng = np.random.default_rng(0)
    F = np.fft.rfft2(rng.standard_normal((256, 256)))
    F[:, 100:] = 0
    F[100:156] = 0
    e = ms.encode(np.fft.irfft2(F).astype(np.float32) * 5)
    assert len(e.exc_idx) < 0.01 * 256 * 256
