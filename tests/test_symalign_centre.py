# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""symalign.symmetry_centre / holds (Refine3D symmetry_check): an off-centre symmetric map is centred and its frame
found; a map without the n-fold fails the gate; a centred symmetric map passes it unchanged (no false alarm)."""
import math

import numpy as np
import pytest
import torch

from celeris import symalign

B = 64


def _blobs(sym_n: int, dihedral: bool, seed: int = 3):
    r = np.random.default_rng(seed)
    base = [(r.uniform(8, 16), r.uniform(0, 360), r.uniform(-10, 10), r.uniform(1.5, 2.0)) for _ in range(5)]
    pts = []
    for rad, ph, z, s in base:
        for k in range(sym_n):
            a = math.radians(ph) + 2 * math.pi * k / sym_n
            pts.append((rad * math.cos(a), rad * math.sin(a), z, s))
            if dihedral:                                   # the 2-fold about x: (x, y, z) -> (x, -y, -z)
                pts.append((rad * math.cos(a), -rad * math.sin(a), -z, s))
    return pts


def _volume(pts, shift=(0.0, 0.0, 0.0), R=None):
    c = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(B, B, B)
    for px, py, pz, s in pts:
        p = torch.tensor([px, py, pz])
        if R is not None:
            p = R @ p
        p = p + torch.tensor(shift)
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


def _rot(axis, deg):
    a = torch.tensor(axis, dtype=torch.float32)
    return symalign._rotmat((a / a.norm())[None], math.radians(deg))[0]


def test_off_centre_map_is_centred_and_its_frame_found():
    R = _rot([1.0, 0.4, 0.2], 37.0)
    v = _volume(_blobs(7, True), shift=(3.0, -2.0, 4.0), R=R)
    _, f0 = symalign.sym_frame(v, 2.0, "D7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    c, info = symalign.symmetry_centre(v, 2.0, "D7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert info["moved"]
    assert np.allclose(c.numpy() / 2.0, [3.0, -2.0, 4.0], atol=1.0), c
    vc, _ = symalign.move_to_centre(v, c, 2.0)
    _, f1 = symalign.sym_frame(vc, 2.0, "D7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert symalign.holds(f1), f1["scores"]
    a0 = f0["scores"]["C7 about its axis"]
    assert f1["scores"]["C7 about its axis"] > a0 + 0.03


def test_gate_fires_without_the_n_fold_and_not_on_a_good_map():
    r = np.random.default_rng(5)                         # no symmetry: random blobs
    pts = [(r.uniform(-14, 14), r.uniform(-14, 14), r.uniform(-10, 10), r.uniform(2.0, 3.5)) for _ in range(30)]
    _, f_bad = symalign.sym_frame(_volume(pts), 2.0, "C7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert not symalign.holds(f_bad), f_bad["scores"]
    good = _volume(_blobs(7, False), R=_rot([0.3, 1.0, 0.1], 50.0))
    c, info = symalign.symmetry_centre(good, 2.0, "C7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert not info["moved"], info                       # a centred map stays where it is
    _, f_good = symalign.sym_frame(good, 2.0, "C7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert symalign.holds(f_good), f_good["scores"]


def test_move_to_centre_shift_rule():
    """The map moved by -c and the shifts by + (A c)_xy give the same projection (RecentredFrame's rule)."""
    v = torch.zeros(B, B, B)
    v[B // 2 + 2, B // 2 - 3, B // 2 + 5] = 1.0          # (z, y, x) = centre + (2, -3, 5)
    c = torch.tensor([5.0, -3.0, 2.0])                    # x, y, z voxels (apix 1)
    vc, c_a = symalign.move_to_centre(v, c, 1.0)
    assert float(vc[B // 2, B // 2, B // 2]) == 1.0
    A = torch.eye(3)[None]
    t = torch.zeros(1, 2) + (A @ c_a)[..., :2]
    assert torch.allclose(t[0], torch.tensor([5.0, -3.0]))


def _fast(monkeypatch):
    import functools
    monkeypatch.setattr(symalign, "sym_frame", functools.partial(symalign.sym_frame, res_a=6.0, nb=48, n_axes=600))
    monkeypatch.setattr(symalign, "symmetry_centre",
                        functools.partial(symalign.symmetry_centre, res_a=6.0, nb=48, n_axes=600))


def test_refine3d_fallback_always_frames_the_c1_map(monkeypatch):
    """Both strong and weak second frames turn the half maps and poses. Only the weak one needs a warning."""
    from celeris import jobs
    _fast(monkeypatch)
    A, t = torch.eye(3)[None].repeat(4, 1, 1), torch.zeros(4, 2)
    good = _volume(_blobs(7, True), shift=(2.0, 1.0, -2.0), R=_rot([0.2, 1.0, 0.5], 40.0))
    r = np.random.default_rng(5)
    bad = _volume([(r.uniform(-14, 14), r.uniform(-14, 14), r.uniform(-10, 10), r.uniform(2.0, 3.5))
                   for _ in range(30)])
    for vol, holds in ((good, True), (bad, False)):
        calls = []

        class _Half:                                 # (refine_particles' half Volumes: .real())
            def __init__(self, v):
                self.v = v

            def real(self):
                return self.v

        def run(init_, A_, t_, sm_, extra, vol=vol):
            calls.append(extra)
            return [vol], A_, t_, None, None, None, [[_Half(vol), _Half(vol)]]
        frame, warns = {}, []
        init, A2, t2, sm, args = jobs._symmetry_fallback(run, (vol, vol), A, t, None, dict(sym="D7", n_iter=10),
                                                         2.0, "D7", frame, warns, lambda *a: None)
        assert isinstance(init, tuple) and len(init) == 2   # half maps in, half maps out (each its own)
        assert calls == [dict(sym="C1", n_iter=2)]
        assert frame["after_c1"]["holds"] is holds
        assert args == dict(sym="D7", n_iter=10)
        assert torch.allclose(A2, A @ torch.tensor(frame["rotation"]), atol=1e-6)
        assert not torch.allclose(A2, A)
        assert bool(warns) is (not holds)


def test_symmetry_check_on_for_every_job():
    from celeris.jobs import Refine3DSettings
    assert Refine3DSettings.VERSION >= 8 and Refine3DSettings().symmetry_check
    assert "symmetry_check" not in Refine3DSettings.migrate({}, 7)      # (no old-job path: the default applies)


def test_near_cylindrical_map_is_compatible():
    """A centred Gaussian cylinder scores its n-fold and its control both ~1: compatible with the group (no false
    alarm), and reported as nearly cylindrical."""
    c = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    cyl = torch.exp(-(x ** 2 + y ** 2) / (2 * 6.0 ** 2)) * torch.exp(-z ** 2 / (2 * 12.0 ** 2))
    _, f = symalign.sym_frame(cyl, 2.0, "C7", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert symalign.cylindrical(f) and symalign.holds(f), f["scores_raw"]


def test_d1_control_is_a_75_degree_turn():
    """D1: the 2-fold's control is a turn by CONTROL_FRAC x 180 deg about the axis found (not a box-dependent
    median)."""
    v = _volume([(6.0, 2.0, 1.0, 2.0), (-6.0, -2.0, -1.0, 2.0), (2.0, 8.0, -3.0, 1.5), (2.0, -8.0, 3.0, 1.5)],
                R=_rot([0.3, 1.0, 0.2], 25.0))
    _, f = symalign.sym_frame(v, 2.0, "D1", res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    r = f["scores_raw"]
    assert r["two_fold"] > r["two_fold_control"]


@pytest.mark.parametrize("group,sub", [("C4", "C2"), ("C8", "C4"), ("D4", "D2")])
def test_subgroup_of_a_noisy_map_holds(group, sub):
    """A correct subgroup must hold: the control (CONTROL_FRAC of the subgroup's angle) is not a turn the particle
    has (with half the angle, C4 of a C8 map scored 0.979 against 0.980 and failed)."""
    n = int(group[1:])
    pts = _blobs(n, group[0] == "D", seed=7)
    g = torch.Generator().manual_seed(2)
    v = _volume(pts, shift=(1.5, -2.0, 1.0), R=_rot([0.5, 0.2, 1.0], 33.0))
    v = v + 0.3 * float(v.std()) * torch.randn(v.shape, generator=g)
    c, info = symalign.symmetry_centre(v, 2.0, sub, res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    vc = symalign.move_to_centre(v, c, 2.0)[0] if info["moved"] else v
    _, f = symalign.sym_frame(vc, 2.0, sub, res_a=6.0, nb=48, n_axes=600, log=lambda *a: None)
    assert symalign.holds(f), (group, sub, f["scores"])
