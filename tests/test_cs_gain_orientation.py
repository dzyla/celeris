# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The cryoSPARC gain-orientation test of scripts/hybrid_interop.py on
simulated data: every one of the 8 orientations as the truth, cryoSPARC's 8 parameter combinations simulated with a
convention of its own, a non-square gain (no rotations), micrographs on a grid 2x coarser than the gain, an unrelated
grid (refused), a gain without pattern (refused), the Celeris test on the raw frames (MotionCtf's rule) agreeing,
a gain that has to divide (refused), and pose_change on known rotations.

    CELERIS_DEVICE=cpu pytest -q tests/test_cs_gain_orientation.py
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_interop as h  # noqa: E402

INVERSE = {"as is": "as is", "flip y": "flip y", "flip x": "flip x", "rotate 180": "rotate 180", "transpose": "transpose",
           "rotate 90": "rotate 270", "rotate 270": "rotate 90", "anti-transpose": "anti-transpose"}


def _sens(rng, shape, weak=0.0):
    s = (1 + 0.03 * rng.standard_normal(shape[1]))[None, :] * (1 + 0.02 * rng.standard_normal(shape))
    return np.where(rng.random(shape) < weak, 0.01, s)


def _gain_file(sens, truth, rng, noise=0.01):
    """The file whose orientation `truth` gives the gain that flattens these frames (1 / sensitivity)."""
    g = (1 / sens) * (1 + noise * rng.standard_normal(sens.shape))
    return np.ascontiguousarray(h.ORIENT[INVERSE[truth]](g))


def _cs_apply(f, fx, fy, rot):
    """A convention of its own, of the kind cryoSPARC files use: flip x, then flip y, then rot x 90 deg."""
    g = f[:, ::-1] if fx else f
    g = g[::-1] if fy else g
    return np.rot90(g, rot)


def _mics(rng, sens, gain_file, combo, n=4, counts=40.0, bin2=False):
    """n corrected micrographs of a flat specimen as cryoSPARC would write them with this combination."""
    g = _cs_apply(gain_file, *combo)
    if g.shape != sens.shape:
        return None
    out = []
    for _ in range(n):
        m = rng.poisson(counts * sens) * g
        if bin2:
            m = m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2).mean((1, 3))
        out.append(m)
    return np.mean(out, 0)


def _decide(rng, sens, f, bin2=False):
    left = {}
    for c in h.CS_COMBOS:
        m = _mics(rng, sens, f, c, bin2=bin2)
        left[h.combo_key(c)] = None if m is None else h.pattern_left(m, f)[0]
    return h.decide_gain(left)


@pytest.mark.parametrize("truth", list(h.ORIENT))
def test_every_orientation_found_through_cryosparcs_parameters(truth):
    rng = np.random.default_rng(1)
    sens = _sens(rng, (192, 192))
    f = _gain_file(sens, truth, rng)
    best, why = _decide(rng, sens, f)
    assert best is not None, why
    combo = next(c for c in h.CS_COMBOS if h.combo_key(c) == best)
    assert np.allclose(_cs_apply(f, *combo), h.ORIENT[truth](f)), (truth, best, why)


@pytest.mark.parametrize("truth", ["as is", "flip y", "flip x", "rotate 180"])
def test_non_square_gain_and_a_coarser_micrograph_grid(truth):
    rng = np.random.default_rng(2)
    sens = _sens(rng, (160, 224))
    f = _gain_file(sens, truth, rng)
    for bin2 in (False, True):
        best, why = _decide(rng, sens, f, bin2=bin2)
        assert best is not None, why
        combo = next(c for c in h.CS_COMBOS if h.combo_key(c) == best)
        assert combo[2] == 0 and np.allclose(_cs_apply(f, *combo), h.ORIENT[truth](f)), (truth, bin2, best)


def test_unrelated_grid_and_flat_gain_are_refused():
    rng = np.random.default_rng(3)
    assert h.pattern_left(rng.random((100, 128)), rng.random((128, 128))) == (None, {})
    assert h.decide_gain({"a": None, "b": None})[0] is None
    sens = np.ones((128, 128))
    f = np.ones((128, 128)) * (1 + 1e-4 * rng.standard_normal((128, 128)))
    best, why = _decide(rng, sens, f)
    assert best is None and "pattern" in why, why


def test_helpers():
    from scipy.ndimage import uniform_filter
    x = np.random.default_rng(4).random((70, 90))
    assert np.allclose(h.highpass(x), x - uniform_filter(x, 31, mode="reflect"))
    g = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(h.to_grid(g, (6, 8)), np.repeat(np.repeat(g, 2, 0), 2, 1))
    assert np.allclose(h.to_grid(np.repeat(np.repeat(g, 2, 0), 2, 1), (3, 4)), g)
    assert h.to_grid(g, (5, 8)) is None and h.to_grid(g, (6, 12)) is None


def _write_movie(path, frames):
    import tifffile
    tifffile.imwrite(path, frames)


def _celeris(monkeypatch):
    """Run the gain-score step in this process instead of Celeris's environment."""
    def fake(_py, *args):
        a = SimpleNamespace(gain="", movies=[], mics="", result="")
        it = iter(args)
        for x in it:
            if x == "--movies":
                rest = list(it)
                k = rest.index("--result")
                a.movies, a.result = rest[:k], rest[k + 1]
                break
            setattr(a, x[2:], next(it))
        h.cmd_gain_score(a)
    monkeypatch.setattr(h, "celeris_env", fake)


@pytest.mark.parametrize("truth,inverted", [("flip y", False), ("rotate 90", False), ("as is", True)])
def test_choose_cs_gain_end_to_end(tmp_path, monkeypatch, truth, inverted):
    from celeris import gpu
    from celeris.maputil import write_mrc
    if not gpu.count():
        pytest.skip("needs a GPU (or CELERIS_DEVICE=cpu)")
    rng = np.random.default_rng(5)
    n = 256
    sens = _sens(rng, (n, n))
    movies = []
    for k in range(4):
        p = tmp_path / f"m{k}.tif"
        _write_movie(p, rng.poisson(4.0 * sens, (12, n, n)).astype(np.uint8))
        movies.append(str(p))
    g = (sens if inverted else 1 / sens) * (1 + 0.01 * rng.standard_normal(sens.shape))
    f = np.ascontiguousarray(h.ORIENT[INVERSE[truth]](g)).astype(np.float32)
    gain = tmp_path / "gain.mrc"
    write_mrc(str(gain), f, 1.0)
    proj = tmp_path / "proj"
    proj.mkdir()

    def run(key, typ, conn, params, use_gpu):
        if typ == "import_movies":
            return SimpleNamespace(uid=key)
        c = next(c for c in h.CS_COMBOS if key.endswith(h.combo_key(c)))
        gg = _cs_apply(f, *c)
        rel = []
        for k in range(2):
            m = rng.poisson(40.0 * sens) * gg
            r = f"{key}_{k}.mrc"
            write_mrc(str(proj / r), m.astype(np.float32), 1.0)
            rel.append(r)
        return SimpleNamespace(uid=key, load_output=lambda _n: {"micrograph_blob/path": rel})
    _celeris(monkeypatch)
    if inverted:
        with pytest.raises(SystemExit, match="divide"):
            h.choose_cs_gain(run, str(proj), {}, movies, str(gain), str(tmp_path / "w"), "python", log=lambda *a: None)
        return
    combo, rec = h.choose_cs_gain(run, str(proj), {}, movies, str(gain), str(tmp_path / "w"), "python",
                                  log=lambda *a: None)
    assert rec["celeris"]["name"] == truth, json.dumps(rec["celeris"])[:500]
    assert np.allclose(_cs_apply(f, *combo), h.ORIENT[truth](f)), (truth, combo, rec["why"])
    assert rec["agrees_with_celeris"] in ((True,) if truth in h.CELERIS_TO_CS else (None,))


def test_pose_change_on_known_rotations():
    """pose_change: symmetry mates are 0 deg apart, a known extra rotation is found, shifts in A."""
    import pandas as pd
    import torch
    from celeris.abinitio import euler_to_matrix, matrix_to_euler, symmetry_ops
    rng = np.random.default_rng(6)
    n = 400
    e = rng.uniform([-180, 0, -180], [180, 180, 180], (n, 3))
    A = euler_to_matrix(*e.T).double().numpy()
    G = np.asarray(symmetry_ops("D2"), float)
    want = rng.uniform(0, 30, n)
    want[: n // 4] = 0.0
    ax = rng.standard_normal((n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec(ax * np.radians(want)[:, None]).as_matrix()
    B = np.einsum("nij,njk,nkl->nil", A, G[rng.integers(0, len(G), n)], R)
    rot, tilt, psi = matrix_to_euler(torch.as_tensor(B, dtype=torch.float64))
    sh = rng.normal(0, 2, (n, 2))
    m = pd.DataFrame(dict(rlnAngleRot_c=e[:, 0], rlnAngleTilt_c=e[:, 1], rlnAnglePsi_c=e[:, 2],
                          rlnAngleRot_r=np.asarray(rot, float), rlnAngleTilt_r=np.asarray(tilt, float),
                          rlnAnglePsi_r=np.asarray(psi, float), rlnOriginXAngst_c=0.0, rlnOriginYAngst_c=0.0,
                          rlnOriginXAngst_r=sh[:, 0], rlnOriginYAngst_r=sh[:, 1]))
    r = h.pose_change(m, "D2")
    assert r["n"] == n
    assert abs(r["angle_median_deg"] - np.median(want)) < 0.2, r
    assert abs(r["over_10deg_share"] - float((want > 10).mean())) < 0.01, r
    assert abs(r["shift_median_a"] - float(np.median(np.hypot(sh[:, 0], sh[:, 1])))) < 1e-3
    assert h.pose_change(m.assign(rlnAngleRot_r=m.rlnAngleRot_c, rlnAngleTilt_r=m.rlnAngleTilt_c,
                                  rlnAnglePsi_r=m.rlnAnglePsi_c), "D2")["angle_p90_deg"] < 0.05
