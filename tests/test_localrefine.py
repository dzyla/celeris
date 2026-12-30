# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local refinement's geometry and priors, on the CPU (no GPU, a few seconds):

  - the fulcrum re-expression is exact: the projection of the map moved by -c (the focus frame, rotations about c) at
    pose A and shift t + (A c)_xy equals the projection of the map at (A, t) about the box centre;
  - the fulcrum setting: mask / box / mask NNN / a point in A or px from the map's corner (ChimeraX's coordinates of a
    map at the origin: voxel i at i x pixel size), and an off-axis fulcrum moved onto the symmetry axes;
  - PosePrior: the Gaussian log-prior of each hypothesis (score units), its centre at the input pose or, re-centred,
    at each iteration's start (the search limits follow);
  - refine_particles with a tight prior keeps the poses near the input where the data pull them away.

The hinge (a domain turning about a point away from its centre, recovered with the fulcrum there) and the on-the-fly
subtraction are in tests/test_subtract.py, on its simulated two-domain particle.

    pytest -q tests/test_localrefine.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris.engine import TWO_PI, freqs
from celeris.subtract import _reach, _roll_crop, _sym_fixed, _uncrop_roll, fulcrum_centre, parse_fulcrum


def _blobs(b, seed=0, n=24, spread=9.0):
    g = np.random.default_rng(seed)
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for _ in range(n):
        c = g.uniform(-spread, spread, 3)
        s = g.uniform(1.0, 2.0)
        v += g.uniform(0.5, 1.0) * torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return v


def _rot(n, seed):
    g = torch.Generator().manual_seed(seed)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    return ab.euler_to_matrix(rot, tilt, psi).float()


def test_fulcrum_reexpression_is_exact():
    b, apix = 48, 2.0
    box_a = b * apix
    v = _blobs(b)
    c_vox = (3, -4, 5)                                             # z, y, x voxels: the fulcrum, on the voxel grid
    c_xyz = torch.tensor([c_vox[2], c_vox[1], c_vox[0]], dtype=torch.float32) * apix
    vc = _roll_crop(v, c_vox, b)                                   # the map in the focus frame (moved by -c)
    assert torch.allclose(_uncrop_roll(vc, c_vox, b), v)           # and back
    A = _rot(16, 1)
    t = (torch.rand(16, 2, generator=torch.Generator().manual_seed(2)) - 0.5) * 8.0
    V, Vc = ab.Volume(b, "cpu", pad=4), ab.Volume(b, "cpu", pad=4)     # pad 4: little interpolation error
    V.set_real(v)
    Vc.set_real(vc)
    fy, fx = freqs(b, "cpu")
    ph = TWO_PI / box_a

    def img(vol, A_, t_):
        e = torch.exp(-1j * ph * (fx[None, None, :] * t_[:, 0, None, None] + fy[None, :, None] * t_[:, 1, None, None]))
        return torch.fft.irfft2(vol.project(A_) * e, s=(b, b), norm="forward")
    x0 = img(V, A, t)
    x1 = img(Vc, A, t + (A @ c_xyz)[:, :2])                        # about the fulcrum, its projection at t + (A c)_xy
    rel = float((x1 - x0).norm() / x0.norm())
    assert rel < 0.02, rel                                         # the same images (interpolation differences only)
    # a wrong sign of the re-expression is far off
    bad = float((img(Vc, A, t - (A @ c_xyz)[:, :2]) - x0).norm() / x0.norm())
    assert bad > 0.3, bad


def test_fulcrum_settings():
    assert parse_fulcrum("mask") == ("mask",) and parse_fulcrum("") == ("mask",)
    assert parse_fulcrum("box") == ("box",) and parse_fulcrum("Box centre") == ("box",)
    assert parse_fulcrum("mask 12") == ("mask", 12) and parse_fulcrum("mask:x.mrc") == ("mask", "x.mrc")
    assert parse_fulcrum("120, 100.5, 96") == ("point", (120.0, 100.5, 96.0), "A")
    assert parse_fulcrum("120 100 96 Å") == ("point", (120.0, 100.0, 96.0), "A")
    assert parse_fulcrum("60,50,48 px") == ("point", (60.0, 50.0, 48.0), "px")
    with pytest.raises(ValueError):
        parse_fulcrum("1, 2")
    n, apix = 64, 1.5
    m = np.zeros((n, n, n), np.float32)
    m[40:44, 30:34, 20:24] = 1                                     # z, y, x: centre voxel (21.5, 31.5, 41.5) x, y, z
    c, d = fulcrum_centre(None, "mask", m, apix, n, apix)
    assert np.allclose(c, (np.array([21.5, 31.5, 41.5]) - n // 2) * apix, atol=1e-4), c
    assert np.allclose(fulcrum_centre(None, "box", m, apix, n, apix)[0], 0)
    # a point from the corner: the box centre voxel n // 2 is the origin; px on the reference map's grid
    c, _ = fulcrum_centre(None, "48, 32, 40", m, apix, n, apix)
    assert np.allclose(c, [48 - 32 * apix, 32 - 32 * apix, 40 - 32 * apix]), c
    c, _ = fulcrum_centre(None, "40, 32, 20 px", m, apix, 2 * n, apix / 2)     # reference at half the pixel size
    assert np.allclose(c, [(40 - n) * apix / 2, (32 - n) * apix / 2, (20 - n) * apix / 2]), c
    # reach about a point: the farthest mask voxel
    r = _reach(m, apix, c=(np.array([21.5, 31.5, 41.5]) - n // 2) * apix)
    assert abs(r - math.sqrt(3) * 1.5 * apix) < 1e-6, r
    # symmetry about the box centre: an off-axis fulcrum moves onto the axes
    assert np.allclose(_sym_fixed([3.0, 4.0, 10.0], "C8"), [0, 0, 10], atol=1e-6)
    assert np.allclose(_sym_fixed([3.0, 4.0, 10.0], "C1"), [3, 4, 10])
    assert np.allclose(_sym_fixed([3.0, 4.0, 10.0], "D2"), [0, 0, 0], atol=1e-6)


class _Clf:
    class p:
        image_mask_a = -1.0
    radius_a, box_a = 40.0, 160.0


def test_pose_prior_terms():
    b = 80
    A0 = _rot(5, 3)
    t0 = torch.zeros(5, 2)
    pz = ab.PosePrior(_Clf, A0, t0, b, sigma_deg=5.0, sigma_a=2.0)
    r_px = 1.5 * 40.0 / 2.0
    assert abs(pz.w - 1 / (2 * math.pi * r_px ** 2 / b ** 2)) < 1e-9
    R = ab.rotz(torch.tensor([0.0, 5.0, 10.0]))                    # hypotheses 0 / 5 / 10 deg from the centre
    Ac = (R[None, :] @ A0[:, None])[:, None]                        # (5, 1, 3, 3, 3)
    sg = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 4.0]])
    lp = pz.log_prior(Ac, t0[:, None], sg, 0, 5, "cpu")            # (5, 1, J, Sh)
    assert lp.shape == (5, 1, 3, 3)
    w = pz.w
    expect = -0.5 * w * (torch.tensor([0.0, 5.0, 10.0])[:, None] ** 2 / 25 + torch.tensor([0.0, 4.0, 16.0])[None] / 4)
    assert torch.allclose(lp[0, 0], expect, rtol=2e-3, atol=2e-3 * w), (lp[0, 0], expect)
    # not re-centred: the centre stays; re-centred: it (and the limits) follow the poses
    A1 = R[1][None] @ A0
    assert pz.recentre(A1, t0 + 1, A0.clone(), t0.clone())[0] is not None
    assert torch.allclose(pz.cA, A0)
    pz2 = ab.PosePrior(_Clf, A0, t0, b, sigma_deg=5.0, sigma_a=2.0, recentre_rot=True, recentre_shift=True)
    la, lt = pz2.recentre(A1, t0 + 1, A0.clone(), t0.clone())
    assert torch.allclose(pz2.cA, A1) and torch.allclose(la, A1) and torch.allclose(lt, t0 + 1)
    assert float(pz2.log_prior((R[None, :] @ A0[:, None])[:, None], (t0 + 1)[:, None], sg[:1], 0, 5, "cpu")[0, 0, 1, 0]) > -1e-3 * w


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D: the particle spectra (norm forward), CTF, optics."""

    def __init__(self, x, ctf_p, optics, apix, diameter_a):
        from types import SimpleNamespace
        b = x.shape[-1]
        self.dev, self.bmax, self.box_a = torch.device("cpu"), b, b * apix
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=diameter_a, image_mask_a=0.0)
        self.radius_a = diameter_a / 2
        self.X = torch.fft.rfft2(x, norm="forward")

    def _fetch(self, idx, dev, b):
        return self.X[torch.as_tensor(idx)].to(dev)

    _fetch_align = _fetch


def test_prior_holds_poses():
    """A local search from poses 6 deg off the truth: without a prior the poses move back to the truth, with a tight
    prior about the input pose they stay near it (the prior is in the posterior of every hypothesis)."""
    from celeris.engine import Optics, ctf_2d
    b, apix, n = 40, 3.0, 300
    box_a = b * apix
    v = _blobs(b, seed=4, n=30, spread=9.0)
    V = ab.Volume(b, "cpu")
    V.set_real(v)
    A = _rot(n, 7)
    fy, fx = freqs(b, "cpu")
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 15000.0
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    c = ctf_2d(ctf_p, optics, fy, fx, box_a)
    x = torch.fft.irfft2(V.project(A) * c, s=(b, b), norm="forward")
    x = x / x.std() + 0.5 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
    off = ab.rotz(torch.full((n,), 6.0)) @ A                        # 6 deg off about z
    clf = _Loaded(x, ctf_p, optics, apix, diameter_a=60.0)
    out = {}
    for name, prior in (("none", None), ("tight", dict(sigma_deg=0.3, sigma_a=0.3))):
        _, A_, t_, *_ = ab.refine_particles(clf, torch.arange(n), off.clone(), torch.zeros(n, 2), [v], n_iter=3,
                                            res_start=10.0, step_start=2.0, step_min=1.0, max_angle=15.0,
                                            max_shift=6.0, prior=prior, log=lambda *a: None)
        Q = A_.transpose(1, 2) @ off
        out[name] = float(torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))).median())
    assert out["none"] > 3.0 and out["tight"] < 1.5, out


def test_focus_mask_outside_the_box_about_the_fulcrum_is_counted_without_wrapping():
    """LocalRefine's warning "X % of the focus mask lies outside the b px box around the fulcrum" compared the cut mask
    with the whole one, but the cut is a cyclic roll: with the map's box equal to the local box (or a fulcrum farther
    than (n - b) / 2 from the centre) the part beyond b / 2 of the fulcrum came back on the other side and counted as
    kept - the warning never fired. The share is now counted without wrapping."""
    from celeris.subtract import _outside_focus_box
    n = b = 32
    m = torch.zeros(n, n, n)
    m[10:22, 10:22, 10:22] = 1.0                    # a 12-voxel cube about the centre (16)
    assert _outside_focus_box(m, (0, 0, 0), b) == 0.0
    assert abs(1 - float(_roll_crop(m, (0, 0, 12), b).sum()) / float(m.sum()) - 2 / 12) < 1e-6   # the crop agrees
    # fulcrum 12 voxels along x: the focus box spans x in [12, 44) of [0, 32): x 10, 11 lie outside
    assert abs(_outside_focus_box(m, (0, 0, 12), b) - 2 / 12) < 1e-6
    big = torch.zeros(48, 48, 48)
    big[18:30, 18:30, 18:30] = 1.0                  # n 48 > b 32, fulcrum 6 along z: x unchanged, nothing out
    assert _outside_focus_box(big, (6, 0, 0), b) == 0.0
    lost_cut = 1 - float(_roll_crop(big, (14, 0, 0), b).sum() / big.sum())   # no wrap: the same share as before
    assert abs(_outside_focus_box(big, (14, 0, 0), b) - lost_cut) < 1e-6


def test_focus_box_crop_pads_instead_of_wrapping():
    """_roll_crop cut LocalRefine's b^3 box about the fulcrum by a cyclic roll: where the box reaches past the map's
    edge (n = b with any fulcrum, or a fulcrum farther than (n - b) / 2 from the centre) the density of the opposite
    side came in, and _uncrop_roll wrapped the outputs back the same way. The box is now cut with zeros beyond the
    map's edge and put back clipped; a box inside the map is cut exactly as before."""
    from celeris.subtract import _uncrop_roll
    g = torch.Generator().manual_seed(0)
    v = torch.rand(32, 32, 32, generator=g)
    old = lambda v, c, b: torch.roll(v, shifts=tuple(-x for x in c), dims=(0, 1, 2))[8:8 + b, 8:8 + b, 8:8 + b]
    assert torch.equal(_roll_crop(v, (3, -2, 4), 16), old(v, (3, -2, 4), 16))        # inside: the same
    c = _roll_crop(v, (0, 0, 12), 32)              # x from 12 to 44 of 0..32: x' >= 20 lies beyond the edge
    assert torch.equal(c[:, :, :20], v[:, :, 12:]) and float(c[:, :, 20:].abs().max()) == 0.0
    back = _uncrop_roll(c, (0, 0, 12), 32)
    assert torch.equal(back[:, :, 12:], v[:, :, 12:]) and float(back[:, :, :12].abs().max()) == 0.0
    assert torch.equal(_uncrop_roll(_roll_crop(v, (3, -2, 4), 16), (3, -2, 4), 32)[11:27, 6:22, 12:28],
                       v[11:27, 6:22, 12:28])


def test_fulcrum_of_a_mask_made_in_another_frame_is_moved_into_the_maps_frame(tmp_path):
    """fulcrum "mask NNN": the hinge mask was read as stored, while the focus mask beside it is moved into the
    reference's frame - a hinge mask made on a region-frame map (centre 10 A along x) gave a fulcrum 10 A off in the
    consensus frame. fulcrum_centre takes the frame the focus mask was loaded in."""
    from celeris.maputil import write_mrc
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    n, apix = 32, 2.0
    mj = prj.new_job("MaskCreate", {}, [], "hinge")
    m = np.zeros((n, n, n), np.float32)
    m[14:19, 14:19, 14:19] = 1.0                        # about the box centre (voxel 16) of its region-frame map
    write_mrc(mj.out("mask.mrc"), m, apix)
    prj.set_status(mj, "finished", dict(frame=dict(kind="region", centre_a=[10.0, 0.0, 0.0])))
    big = np.zeros((n, n, n), np.float32)
    c_as_stored, _ = fulcrum_centre(prj, f"mask {mj.id}", big, apix, n, apix)
    c_consensus, _ = fulcrum_centre(prj, f"mask {mj.id}", big, apix, n, apix, frame=None)
    assert np.allclose(c_as_stored, 0, atol=1e-3)
    assert np.allclose(c_consensus, [10.0, 0.0, 0.0], atol=1e-3)


def test_height_defocus_counts_the_region_frames_own_centre():
    """LocalRefine height_defocus with a reference in a re-centred region's frame: the mask's centre is read from the
    region's box centre, the images keep the whole particle's defocus, so the height is ((mask centre + the frame's
    centre) seen along the beam) - the value and sign SubParticles gives a vector there. Without a frame (a consensus
    reference) the mask centre alone, as before."""
    from celeris import subparticles as sp
    from celeris.subtract import region_height
    A = _rot(50, 3)
    c_mask, c = np.array([3.0, -2.0, 5.0]), np.array([10.0, -20.0, 80.0])
    frame = dict(kind="region", centre_a=c.tolist(), world_centre_a=None)
    dz, c_h = region_height(A, c_mask, frame, 1)
    assert np.allclose(c_h, c_mask + c)
    want = sp.geometry(A, np.zeros((50, 2)), [c_mask + c], "C1")["height"]
    assert np.allclose(dz.numpy(), want, atol=1e-3) and np.abs(want).max() > 40
    assert np.allclose(dz.numpy(), (A.double().numpy() @ (c_mask + c))[:, 2], atol=1e-4)
    assert np.allclose(region_height(A, c_mask, frame, -1)[0].numpy(), -want, atol=1e-3)
    dz0, c0 = region_height(A, c_mask, None, 1)
    assert np.allclose(c0, c_mask) and np.allclose(dz0.numpy(), (A.double().numpy() @ c_mask)[:, 2], atol=1e-4)


def test_height_defocus_in_a_turned_region_frame():
    """A region-frame refinement that turned its map and poses into a symmetry frame (poses A R) keeps the frame's
    centre in the axes before the turn: A R applied to it gave a height the region does not have (80 A for a region
    at x = 80 A under an identity view turned 90 deg about y). The centre goes into the map's axes first."""
    from celeris.subtract import region_height
    A = _rot(40, 5).double()
    c = np.array([80.0, 0.0, 0.0])
    frame = dict(kind="region", centre_a=c.tolist(), world_centre_a=None)
    R = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)   # 90 deg about y
    want = (A.numpy() @ c)[:, 2]
    dz, c_h = region_height(A @ R, np.zeros(3), frame, 1, R.numpy())
    assert np.allclose(dz.numpy(), want, atol=1e-9) and np.allclose(c_h, R.numpy().T @ c)
    eye = torch.eye(3, dtype=torch.float64)[None]
    assert abs(float(region_height(eye @ R, np.zeros(3), frame, 1, R.numpy())[0][0])) < 1e-9     # (not 80)
