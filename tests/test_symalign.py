# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""symalign: a D2 object turned by a known rotation is put back into the symmetry frame (n-fold on z, 2-fold on x,
up to the group's own operators), and apply_frame keeps every projection: the map sampled at R r with poses A @ R
gives the images of the original map with poses A."""

import numpy as np
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris.symalign import apply_frame, sym_frame


def _blob(b, centres, sig=3.0):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p in centres:
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * sig ** 2))
    return v


def _d2_points():
    base = [(9, 4, 6), (5, -7, 3), (12, 2, -2)]          # asymmetric unit; D2 ops: x,y,z 2-folds
    out = []
    for (x, y, z) in base:
        out += [(x, y, z), (-x, -y, z), (x, -y, -z), (-x, y, -z)]
    return out


def test_sym_frame_recovers_d2_axes():
    b = 48
    dev = gpu.default()
    v0 = _blob(b, _d2_points())
    Rt = ab.euler_to_matrix(torch.tensor([23.0]), torch.tensor([37.0]), torch.tensor([71.0]))[0]
    v = ab._rotate_volumes(v0.to(dev), Rt[None].to(dev))[0].cpu()          # the object in an arbitrary frame
    R, info = sym_frame(v, 2.0, "D2", res_a=6.0, nb=48, n_axes=1500, log=lambda *a: None)
    back = ab._rotate_volumes(v.to(dev), R[None].to(dev))[0].cpu()
    # in the found frame the D2 operators hold
    for S in ab.symmetry_ops("D2")[1:]:
        w = ab._rotate_volumes(back.to(dev), S[None].float().to(dev))[0].cpu()
        cc = float(torch.corrcoef(torch.stack([back.flatten(), w.flatten()]))[0, 1])
        assert cc > 0.95, (cc, info)
    assert info["scores"]["C2 about its axis"] > 0.95


def test_apply_frame_keeps_projections():
    b = 40
    dev = gpu.default()
    rng = np.random.default_rng(0)
    v = _blob(b, [tuple(rng.uniform(-10, 10, 3)) for _ in range(6)])
    A = ab.euler_to_matrix(torch.rand(5) * 360, torch.rand(5) * 180, torch.rand(5) * 360).float()
    R = ab.euler_to_matrix(torch.tensor([40.0]), torch.tensor([65.0]), torch.tensor([-20.0]))[0].float()
    v2, A2 = apply_frame(v, A, R)
    p = []
    for vol, AA in ((v, A), (v2, A2)):
        V = ab.Volume(b, dev)
        V.set_real(vol.to(dev))
        p.append(torch.fft.irfft2(V.project(AA.to(dev)), s=(b, b)).cpu())
    cc = [float(torch.corrcoef(torch.stack([p[0][i].flatten(), p[1][i].flatten()]))[0, 1]) for i in range(5)]
    assert min(cc) > 0.97, cc


def _cn_points(n):
    base = [(9, 4, 6), (5, -7, 3), (12, 2, -2)]
    out = []
    for (x, y, z) in base:
        for k in range(n):
            a = 2 * np.pi * k / n
            out.append((x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z))
    return out


def _angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R, np.float64)) - 1) / 2, -1, 1))))


def test_cn_frame_keeps_a_map_already_on_its_axis():
    """A C3 map whose axis is on z is left as it is (R = I). A frame taking an arbitrary perpendicular as x can give a
    90 deg turn about z (not a C3 operator), so the refined map would leave the input's frame while a user's mask
    does not."""
    for n in (2, 3, 5):
        R, info = sym_frame(_blob(48, _cn_points(n)), 2.0, f"C{n}", res_a=6.0, nb=48, n_axes=1500, log=lambda *a: None)
        assert _angle_deg(R) < 1.5, (n, R, info)


def test_cn_frame_is_the_smallest_rotation_onto_the_axis():
    """A C3 map tilted 20 deg off z: the frame turns it by the tilt only (the smallest rotation putting the axis on z),
    and the C3 operators hold in it."""
    dev = gpu.default()
    v0 = _blob(48, _cn_points(3))
    Rt = ab.euler_to_matrix(torch.tensor([30.0]), torch.tensor([20.0]), torch.tensor([-30.0]))[0]
    v = ab._rotate_volumes(v0.to(dev), Rt[None].to(dev))[0].cpu()
    R, info = sym_frame(v, 2.0, "C3", res_a=6.0, nb=48, n_axes=1500, log=lambda *a: None)
    assert abs(_angle_deg(R) - info["axis_from_box_z_deg"]) < 1.0, (R, info)
    back = ab._rotate_volumes(v.to(dev), R[None].to(dev))[0].cpu()
    for S in ab.symmetry_ops("C3")[1:]:
        w = ab._rotate_volumes(back.to(dev), S[None].float().to(dev))[0].cpu()
        assert float(torch.corrcoef(torch.stack([back.flatten(), w.flatten()]))[0, 1]) > 0.95


def _dn_points(n):
    base = [(9, 4, 6), (5, -7, 3), (12, 2, -2)]
    out = []
    for (x, y, z) in base:
        for k in range(n):
            a = 2 * np.pi * k / n
            c, s = np.cos(a), np.sin(a)
            out += [(x * c - y * s, x * s + y * c, z), (x * c + y * s, x * s - y * c, -z)]   # Cn and the 2-fold on x
    return out


def test_dn_map_in_its_frame_keeps_it():
    """A D2 / D3 / D7 map already in the group's frame keeps it: R = I exactly, kept_frame. Before, the three 2-folds of
    D2 scored alike and the best by noise became z (a beta-gal Refine3D map came out turned by 120 deg)."""
    for n in (2, 3, 7):
        R, info = sym_frame(_blob(48, _dn_points(n)), 2.0, f"D{n}", res_a=6.0, nb=48, n_axes=1500, log=lambda *a: None)
        assert info["kept_frame"] and torch.equal(R, torch.eye(3)) and info["rotation_deg"] == 0.0, (n, info)
    R, info = sym_frame(_blob(48, _cn_points(4)), 2.0, "C4", res_a=6.0, nb=48, n_axes=1500, log=lambda *a: None)
    assert info["kept_frame"] and torch.equal(R, torch.eye(3))


def test_frame_found_is_the_closest_to_the_box():
    """A D2 map turned 8 deg off its frame: re-framed (not kept), by ~8 deg - the equivalent frame closest to the box,
    not one of the 2-folds permuted onto z - and the rotation recorded."""
    dev = gpu.default()
    v0 = _blob(48, _dn_points(2))
    Rt = ab.euler_to_matrix(torch.tensor([5.0]), torch.tensor([8.0]), torch.tensor([-5.0]))[0]
    v = ab._rotate_volumes(v0.to(dev), Rt[None].to(dev))[0].cpu()
    R, info = sym_frame(v, 2.0, "D2", res_a=6.0, nb=48, n_axes=1500, log=lambda *a: None)
    assert not info["kept_frame"] and abs(info["rotation_deg"] - _angle_deg(Rt)) < 1.5, (info, _angle_deg(Rt))
    assert np.allclose(np.asarray(info["rotation"]), R.numpy(), atol=1e-5)
