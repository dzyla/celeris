# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""csbench_score moves a map exactly when its rotation into the reference frame lies within ROT_MIN of a grid rotation
(a symmetry operator or an axis permutation between independent maps), instead of resampling its halves."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import csbench_score as cs  # noqa: E402


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def test_grid_rotations_are_the_24_proper_signed_permutations():
    g = cs.grid_rotations()
    assert len(g) == 24
    assert len({tuple(P.ravel()) for P in g}) == 24
    for P in g:
        assert np.allclose(P @ P.T, np.eye(3)) and round(np.linalg.det(P)) == 1


@pytest.mark.parametrize("axis,deg", [((0, 0, 1), 180.0), ((1, 1, 1), 120.0), ((1, 0, 0), 90.0)])
def test_nearest_grid_rotation_finds_the_operator_under_a_small_error(axis, deg):
    P0 = np.round(_rot(axis, deg))
    R = _rot((0.3, -0.5, 0.8), 0.07) @ P0                  # 0.07 deg off, as align_maps leaves it
    P, resid = cs.nearest_grid_rotation(R)
    assert np.allclose(P, P0) and resid == pytest.approx(0.07, abs=1e-3)
    _, far = cs.nearest_grid_rotation(_rot((0.2, 0.7, 0.1), 37.0))
    assert far > cs.ROT_MIN


def test_grid_rotate_matches_transform_map_and_is_exact():
    from celeris import voltools as vt
    g = torch.Generator().manual_seed(0)
    n = 24
    v = torch.zeros(n, n, n)
    v[4:20, 4:20, 4:20] = torch.randn(16, 16, 16, generator=g)          # content away from the edge
    v = vt.fourier_resize(vt.fourier_resize(v, n // 2), n)              # band-limited, so interpolation is near exact
    for P in (np.round(_rot((0, 0, 1), 180.0)), np.round(_rot((1, 1, 1), 120.0))):
        exact = cs.grid_rotate(v, P)
        interp = vt.transform_map(v, torch.as_tensor(P, dtype=torch.float32), None, upsample=2)
        inner = (slice(3, -3),) * 3
        c = np.corrcoef(exact[inner].cpu().numpy().ravel(), interp[inner].cpu().numpy().ravel())[0, 1]
        assert c > 0.999                                    # the same convention as transform_map: out(x) = v(P x)
        assert sorted(exact.cpu().numpy().ravel().tolist()) == sorted(v.cpu().numpy().ravel().tolist())   # a permutation
    P = np.round(_rot((0, 1, 0), 180.0))
    assert torch.equal(cs.grid_rotate(cs.grid_rotate(v, P), P), v)


def _test_map(n=32, seed=1):
    """A band-limited, asymmetric map with detail out to 0.7 x Nyquist."""
    g = torch.Generator().manual_seed(seed)
    v = torch.zeros(n, n, n)
    m = n - 12
    v[6:6 + m, 6:6 + m, 6:6 + m] = torch.randn(m, m, m, generator=g)
    f = torch.fft.fftn(v)
    k = torch.fft.fftfreq(n)
    kz, ky, kx = torch.meshgrid(k, k, k, indexing="ij")
    f[(kx ** 2 + ky ** 2 + kz ** 2).sqrt() > 0.35] = 0
    return torch.fft.ifftn(f).real.float()


@pytest.mark.parametrize("delta,snapped", [(0.05, True), (1.5, False)])
def test_snap_only_when_the_grid_rotation_fits_as_well(delta, snapped):
    ref = _test_map()
    P0 = np.round(_rot((0, 0, 1), 180.0))
    R = _rot((0.6, 0.3, -0.7), delta) @ P0                  # mov(R x) = ref(x)
    mov = cs.spline_transform(ref, R.T, (0.0, 0.0, 0.0))
    kind, P, info = cs.choose_move(mov, ref, R, (0.0, 0.0, 0.0))
    assert np.allclose(P, P0) and info["grid_residual_deg"] == pytest.approx(delta, abs=1e-3)
    assert (kind == "grid") is snapped                       # 1.5 deg is inside ROT_MIN but not snapped: spline
    if not snapped:
        assert info["score_grid"] < info["score_refined"] - cs.SNAP_TOL


def test_spline_transform_follows_transform_maps_convention():
    from celeris import voltools as vt
    v = _test_map(seed=2)
    R = _rot((1, 2, 3), 33.0)
    t = (1.5, -0.5, 2.0)
    a = cs.spline_transform(v, R, t)
    b = vt.transform_map(v, torch.as_tensor(R, dtype=torch.float32), torch.as_tensor(t), upsample=2)
    inner = (slice(6, -6),) * 3
    assert np.corrcoef(a[inner].cpu().numpy().ravel(), b[inner].cpu().numpy().ravel())[0, 1] > 0.99


@pytest.mark.parametrize("n", [24, 25])
def test_grid_move_with_shift_matches_the_spline_move_even_and_odd_boxes(n):
    from celeris import voltools as vt
    v = _test_map(n=n, seed=3)
    P = np.round(_rot((1, 1, 1), 120.0))
    t = (1.5, -2.25, 0.75)
    g = vt.fourier_shift(cs.grid_rotate(v, P), t)            # what csbench_score applies on a snap
    r = cs.spline_transform(v, P, t)
    inner = (slice(5, -5),) * 3
    assert np.corrcoef(g[inner].cpu().numpy().ravel(), r[inner].cpu().numpy().ravel())[0, 1] > 0.99
    assert sorted(cs.grid_rotate(v, P).numpy().ravel().tolist()) == sorted(v.cpu().numpy().ravel().tolist())


def test_far_from_any_grid_rotation_falls_back_to_spline():
    ref = _test_map(seed=4)
    R = _rot((0.2, 0.7, 0.1), 37.0)
    kind, P, info = cs.choose_move(cs.spline_transform(ref, R.T, (0, 0, 0)), ref, R, (0.0, 0.0, 0.0))
    assert kind == "spline" and P is None and info["grid_residual_deg"] > cs.ROT_MIN


def test_hand_flipped_halves_convert_for_the_move():
    from celeris import voltools as vt
    a = np.random.default_rng(0).standard_normal((8, 8, 8)).astype(np.float32)
    t = torch.as_tensor(np.asarray(vt.flip_hand(a)))        # as csbench_score does before moving a flipped map
    assert t.shape == (8, 8, 8) and torch.equal(t, torch.as_tensor(np.ascontiguousarray(vt.flip_hand(a))))
