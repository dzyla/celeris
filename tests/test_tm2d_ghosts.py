# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch same-position picks (tm2d.drop_ghosts, TemplateMatchSettings.ghost_xy_a / ghost_deg /
ghost_any_xy_a): of two final picks closer than ghost_xy_a in the image whose poses agree within ghost_deg up to the
template's symmetry, or closer than ghost_any_xy_a whatever their poses, the weaker is dropped whatever the depths, and
counted per rule; ghost_deg 0 is the position-only rule of settings version 3; older jobs keep their behaviour. CPU, < 1 s.

    pytest -q tests/test_tm2d_ghosts.py
"""
import numpy as np
import torch

from celeris import tm2d
from celeris.abinitio import euler_to_matrix, symmetry_ops


def _A(rot, tilt, psi):
    return euler_to_matrix(torch.tensor(rot, dtype=torch.float32), torch.tensor(tilt, dtype=torch.float32),
                           torch.tensor(psi, dtype=torch.float32)).numpy()


def test_depth_separation_help_explains_orientation_suppression():
    xy = np.array([[0.0, 0.0], [40.0, 0.0]])
    z, dz = np.array([9.0, 8.0]), np.array([0.0, 500.0])
    same = torch.as_tensor(_A([0.0, 0.0], [60.0, 60.0], [0.0, 0.0]))
    different = torch.as_tensor(_A([0.0, 90.0], [60.0, 60.0], [0.0, 0.0]))
    assert tm2d.final_picks(xy, same, z, 100.0, dz=dz, depth_a=60.0).tolist() == [True, False]
    assert tm2d.final_picks(xy, different, z, 100.0, dz=dz, depth_a=60.0).tolist() == [True, True]
    help_text = tm2d.UI["fields"]["depth_sep_frac"]["help"]
    assert "similar orientations" in help_text and "first" in help_text


def test_position_only_rule():
    xy = np.array([[100.0, 100.0], [100.6, 100.3], [300.0, 300.0], [302.5, 300.0], [500.0, 500.0], [500.2, 500.0]])
    z = np.array([9.0, 10.0, 8.0, 7.9, 6.0, 12.0])
    keep = np.array([True, True, True, True, False, True])      # pick 4 is not a final pick: it shadows nothing
    k, n0p, n = tm2d.drop_ghosts(xy, z, keep, 1.0)
    assert n0p == 0 and n == 1 and k.tolist() == [False, True, True, True, False, True]
    k3, _, n3 = tm2d.drop_ghosts(xy, z, keep, 3.0)
    assert n3 == 2 and k3.tolist() == [False, True, True, False, False, True]
    k0, _, n0 = tm2d.drop_ghosts(xy, z, keep, 0.0)                  # off
    assert n0 == 0 and k0.tolist() == keep.tolist()
    assert keep.tolist() == [True, True, True, True, False, True]          # the input is not changed


def test_same_pose_up_to_the_symmetry():
    """Pairs 2 A apart: the same pose (5 deg off) goes; a D2 mate of the pose goes only when the template is D2; an
    unrelated pose (a second particle above the first) stays."""
    D2 = symmetry_ops("D2").double().numpy()
    A0 = _A([10.0], [70.0], [30.0])[0]
    near = _A([14.0], [72.0], [33.0])[0]
    mate = A0 @ D2[2]                                              # the same projection of a D2 particle
    other = _A([120.0], [20.0], [-90.0])[0]
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [500.0, 0.0], [502.0, 0.0], [900.0, 0.0], [902.0, 0.0]])
    z = np.array([10.0, 9.0, 10.0, 9.0, 10.0, 9.0])
    A = np.stack([A0, near, A0, mate, A0, other])
    keep = np.ones(6, bool)
    assert tm2d.pose_angles(A0[None], mate[None], D2)[0] < 0.1 and tm2d.pose_angles(A0[None], mate[None])[0] > 170
    k, n, nx = tm2d.drop_ghosts(xy, z, keep, 5.0, A, 30.0, D2)
    assert n == 2 and nx == 0 and k.tolist() == [True, False, True, False, True, True]
    k1, n1, _ = tm2d.drop_ghosts(xy, z, keep, 5.0, torch.as_tensor(A), 30.0, None)     # C1 template: the mate stays
    assert n1 == 1 and k1.tolist() == [True, False, True, True, True, True]


def test_old_jobs_keep_their_rule():
    s = tm2d.TemplateMatchSettings()
    assert (s.ghost_xy_a, s.ghost_deg, s.ghost_any_xy_a) == (5.0, 30.0, 1.0)
    v2 = tm2d.TemplateMatchSettings.migrate({"diameter_a": 200.0}, 2)
    assert v2["ghost_xy_a"] == 0.0 and v2["diameter_a"] == 200.0              # before version 3: every pick kept
    v3 = tm2d.TemplateMatchSettings.migrate({}, 3)
    assert (v3["ghost_xy_a"], v3["ghost_deg"]) == (1.0, 0.0)                    # version 3: 1 A, position alone
    v3s = tm2d.TemplateMatchSettings.migrate({"ghost_xy_a": 2.0}, 3)
    assert (v3s["ghost_xy_a"], v3s["ghost_deg"]) == (2.0, 0.0)
    assert v3["ghost_any_xy_a"] == 0.0
    v4 = tm2d.TemplateMatchSettings.migrate({}, 4)
    assert "ghost_deg" not in v4 and v4["ghost_any_xy_a"] == 0.0               # version 4: the pose rule alone
    assert "ghost_any_xy_a" not in tm2d.TemplateMatchSettings.migrate({}, 5)


def test_same_position_any_pose_beside_the_pose_rule():
    """A C1 search of a nearly symmetric particle: the alias 0.5 A away at ~180 deg goes by the position rule alone
    (counted apart), the same pose 3 A away by the pose rule, a second particle 3 A away at another pose stays; with
    ghost_any_xy_a 0 (settings version 4) the alias stays."""
    A0 = _A([10.0], [70.0], [30.0])[0]
    flip = A0 @ np.diag([-1.0, -1.0, 1.0])                         # 180 deg about the particle's z
    near = _A([13.0], [71.0], [32.0])[0]
    other = _A([120.0], [20.0], [-90.0])[0]
    xy = np.array([[0.0, 0.0], [0.5, 0.0], [500.0, 0.0], [503.0, 0.0], [900.0, 0.0], [903.0, 0.0]])
    z = np.array([10.0, 9.0, 10.0, 9.0, 10.0, 9.0])
    A = np.stack([A0, flip, A0, near, A0, other])
    keep = np.ones(6, bool)
    k, n_pose, n_xy = tm2d.drop_ghosts(xy, z, keep, 5.0, A, 30.0, None, 1.0)
    assert (n_pose, n_xy) == (1, 1) and k.tolist() == [True, False, True, False, True, True]
    k4, n4, nx4 = tm2d.drop_ghosts(xy, z, keep, 5.0, A, 30.0, None, 0.0)
    assert (n4, nx4) == (1, 0) and k4.tolist() == [True, True, True, False, True, True]
    kb, nb, nxb = tm2d.drop_ghosts(xy[[2, 3]] * [1, 0] + [[0, 0], [0.5, 0]], z[[2, 3]], keep[:2], 5.0, A[[2, 3]], 30.0,
                                   None, 1.0)                      # both rules: counted as the same pose
    assert (nb, nxb) == (1, 0) and kb.tolist() == [True, False]
