# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical refinement (helical.HelicalRefine in abinitio.refine_particles) on a simulated helix (CPU is enough; ~2 min).

Pose algebra checked against projections: a map moved (transform_poses), mirrored (flip_hand_poses), a pose wrapped
along the axis by one rise (wrap_axial) and a pose turned round (flip_candidates) give the same images. Then segments
of a 22 A / 60 deg helix on 40 filaments (side views, psi prior = the traced direction, each filament one random
polarity) are refined from perturbed poses, a fifth of them turned the wrong way round: the map comes out with the
screw symmetry, closer to the truth than a C1 refinement of the same data, every pose inside the priors and each
filament's segments agreeing on one polarity, and the rise / twist found from a start off by 0.4 % / 0.2 deg; without
a map or poses, from the lattice on a cylinder (helical.lattice_map, searches within the priors), a helix with a polar
subunit is solved with every filament's polarity decided. Also: refine_symmetry finds the rise / twist from a start
off by 0.5 % / 0.3 deg, align_axis puts a tilted, shifted, mirrored copy of the helix back on z in the right hand.

    CELERIS_DEVICE=cpu pytest -q tests/test_helical_refine.py
"""
import math

import mrcfile
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import helical as hx
from celeris.engine import TWO_PI, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX = 48, 4.0
RISE, TWIST = 22.0, 60.0
UNIT = np.array([[38, 0, 0], [30, 12, 6], [44, -8, -5], [24, -10, 3], [35, 5, -9]], float)
# a subunit that leans along the axis as it goes out (a vane): polar at 15 A, where UNIT's blobs merge into one round
# lump (a lattice start then never told the filaments' directions apart)
UNIT_POLAR = np.array([[22, 0, -8], [30, 2, -3], [38, 4, 2], [46, 6, 7], [34, -6, 0]], float)


def _helix(b=BOX, dev=None, sigma=6.0, rise=RISE, twist=TWIST, unit=UNIT):
    pts = hx.helix_points(rise, twist, unit, (-b * APIX / 2, b * APIX / 2))
    return hx.points_to_map(pts, b, APIX, sigma, dev=dev or gpu.default())


def _blobs(b=BOX, seed=0):
    g = np.random.default_rng(seed)
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for _ in range(10):
        c, s = g.uniform(-10, 10, 3), g.uniform(1.5, 3.0)
        v += torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return v.to(gpu.default())


def _model(V, A, t, b=BOX):
    """Real-space images of map V at poses A, model shifts t (A), as refine_particles models them."""
    dev = V.dev
    fy, fx = freqs(b, dev)
    ph = TWO_PI / (b * APIX)
    P = V.project(A.to(dev).float())
    t = t.to(dev).float()
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
    return torch.fft.irfft2(P * e, s=(b, b), norm="forward")


def _ncc(a, b, radius):
    n = a.shape[-1]
    c = torch.arange(n, device=a.device) - n // 2
    m = (c[:, None] ** 2 + c[None, :] ** 2) <= radius ** 2
    x, y = a[:, m], b[:, m]
    x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    return ((x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-12)).cpu()


def _rand_poses(n, g, side=True):
    rot = torch.rand(n, generator=g) * 360
    tilt = 90 + (torch.rand(n, generator=g) - 0.5) * 20 if side else torch.rand(n, generator=g) * 180
    psi = torch.rand(n, generator=g) * 360
    return ab.euler_to_matrix(rot, tilt, psi), psi


def test_pose_algebra():
    dev = gpu.default()
    g = torch.Generator().manual_seed(0)
    A, psi = _rand_poses(12, g)
    t = (torch.rand(12, 2, generator=g) - 0.5) * 8
    # the prior direction is the axis in the image of a side view
    A90 = ab.euler_to_matrix(torch.rand(12, generator=g) * 360, torch.full((12,), 90.0), psi)
    assert torch.allclose(A90[:, :2, 2], hx.prior_direction(psi.numpy()), atol=1e-5)
    # a moved map: out(r) = vol(R r + c)
    v = _blobs()
    V = ab.Volume(BOX, dev)
    V.set_real(v)
    R = hx._rot_to(torch.tensor([0.2, -0.1, 1.0]))
    c_px = torch.tensor([1.5, -2.0, 0.7])
    Vm = ab.Volume(BOX, dev)
    Vm.set_real(hx.moved_map(v, R.to(dev), c_px.to(dev)))
    A2, t2 = hx.transform_poses(A, t, R, c_px * APIX)
    assert _ncc(_model(V, A, t), _model(Vm, A2, t2), 18).min() > 0.97
    # the mirrored map
    from celeris.voltools import flip_hand
    Vf = ab.Volume(BOX, dev)
    Vf.set_real(flip_hand(v, 0))
    assert _ncc(_model(V, A, t), _model(Vf, hx.flip_hand_poses(A), t), 18).min() > 0.97
    # turned round: the axis reversed
    Af = hx.flip_candidates(A, 30.0)
    assert Af.shape == (12, 12, 3, 3) and torch.allclose(Af[:, :, :, 2], -A[:, None, :, 2].expand(-1, 12, -1), atol=1e-5)
    # a helix: one rise along the axis = the twist in rot
    Vh = ab.Volume(BOX, dev)
    Vh.set_real(_helix())
    g_ = A[:, :2, 2]
    t_along = t + 0.8 * RISE * g_ / (g_ * g_).sum(1, keepdim=True)          # 0.8 rise along: wrapped by one
    Aw, tw, k = hx.wrap_axial(A, t_along, RISE, TWIST)
    assert (k.abs() == 1).all()
    assert ((tw * g_).sum(1).abs() <= 0.5 * RISE * (g_ * g_).sum(1) + 1e-4).all()
    assert _ncc(_model(Vh, A, t_along), _model(Vh, Aw, tw), 14).min() > 0.95
    # snapping into the priors
    As, n_moved = hx.snap_to_priors(A, psi.numpy() + 25.0, 5.0, 10.0)
    assert n_moved > 0 and not hx.prior_excluded(As, hx.prior_direction(psi.numpy() + 25.0), 5.01, 10.01).any()


def test_refine_symmetry_and_axis():
    dev = gpu.default()
    v = _helix(b=64, sigma=4.0)
    v = v + 0.15 * float(v.std()) * torch.randn(v.shape, generator=torch.Generator().manual_seed(1)).to(dev)
    r = hx.refine_symmetry(v, APIX, RISE * 1.005, TWIST - 0.3, rise_frac=0.02, twist_range_deg=1.0)
    assert abs(r["rise_a"] - RISE) < 0.03 and abs(r["twist_deg"] - TWIST) < 0.06, r
    # tilted, shifted and mirrored: back on z, right hand
    from celeris.voltools import flip_hand
    R = hx._rxy(4.0, -3.0, dev)
    m = flip_hand(hx.moved_map(v, R, torch.tensor([2.0, -1.0, 0.0], device=dev)), 0)
    al = hx.align_axis(m, APIX, RISE, TWIST, outer_a=60.0, log=None)
    assert al["flipped"] and al["cc"] > al["cc_other_hand"]
    assert hx.symmetry_cc(al["map"], APIX, RISE, TWIST, outer_a=60.0) > 0.9 * hx.symmetry_cc(v, APIX, RISE, TWIST,
                                                                                               outer_a=60.0)


def test_a_map_already_in_the_helical_frame_is_not_moved():
    """A helical refinement's own map as the start: found in the frame, returned untouched (no search, no
    interpolation, the poses as they are); a tilted or an offset copy is not taken as in the frame."""
    dev = gpu.default()
    v = _helix(b=64, sigma=4.0)
    v = v + 0.05 * float(v.std()) * torch.randn(v.shape, generator=torch.Generator().manual_seed(2)).to(dev)
    assert hx.in_frame(v, APIX, RISE, TWIST, outer_a=60.0)
    al = hx.align_axis(v, APIX, RISE, TWIST, outer_a=60.0, log=None)
    assert al.get("in_frame") and al["map"] is v and not al["flipped"]
    assert bool((al["R"] == torch.eye(3, device=dev)).all()) and float(al["c_px"].abs().max()) == 0
    A, t = torch.eye(3)[None].repeat(5, 1, 1), torch.randn(5, 2)
    st = hx.start_map_and_poses(v, APIX, A, t, hx.HelicalRefine(rise_a=RISE, twist_deg=TWIST, outer_a=60.0), log=None)
    assert st["info"]["in_frame"] and st["A"] is A and st["t"] is t and st["map"] is v
    tilted = hx.moved_map(v, hx._rxy(3.0, 0.0, dev), torch.zeros(3, device=dev))
    assert not hx.in_frame(tilted, APIX, RISE, TWIST, outer_a=60.0)
    off = hx.moved_map(v, torch.eye(3, device=dev), torch.tensor([3.0, 0.0, 0.0], device=dev))
    assert not hx.in_frame(off, APIX, RISE, TWIST, outer_a=60.0)
    assert not hx.align_axis(tilted, APIX, RISE, TWIST, outer_a=60.0, log=None).get("in_frame")


N_FIL, PER_FIL, NOISE = 40, 15, 1.2


def _segments(tmp_path_factory, unit):
    """Side-view segments of the helix: per filament a direction (psi prior) and a random polarity, per segment a
    random rot, tilt 90 +- 3 deg, psi 2 deg off the prior, small shifts."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(3)
    vol = _helix(unit=unit)
    V = ab.Volume(BOX, dev)
    V.set_real(vol)
    n = N_FIL * PER_FIL
    fil = torch.arange(N_FIL).repeat_interleave(PER_FIL)
    prior = (torch.rand(N_FIL, generator=g) * 360)[fil]
    polar = torch.where(torch.rand(N_FIL, generator=g) < 0.5, 0.0, 180.0)[fil]
    psi = prior + polar + torch.randn(n, generator=g) * 2.0
    rot = torch.rand(n, generator=g) * 360
    tilt = 90 + torch.randn(n, generator=g) * 3.0
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = torch.randn(n, 2, generator=g) * 2.0
    img = _model(V, A, t)
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    path = tmp_path_factory.mktemp("helical") / "segments.mrcs"
    with mrcfile.new(str(path)) as f:
        f.set_data(img.cpu().numpy().astype(np.float32))
        f.voxel_size = APIX
    return dict(path=str(path), A=A, t=t, prior=prior.numpy(), fil=fil.numpy(), vol=vol)


@pytest.fixture(scope="module")
def segments(tmp_path_factory):
    return _segments(tmp_path_factory, UNIT)


@pytest.fixture(scope="module")
def polar_segments(tmp_path_factory):
    return _segments(tmp_path_factory, UNIT_POLAR)


def _fsc_truth(m, truth, mask):
    f = ab.fsc_maps(m * mask, truth.to(m.device) * mask)
    return float(f[3:12].mean())


def _perturbed(seg, g, n_flip):
    n = len(seg["A"])
    # small errors (a few degrees, ~1 px), and some segments the wrong way round at a random rot
    E = hx._rz(torch.randn(n, generator=g) * 4.0) @ ab.euler_to_matrix(torch.zeros(n), torch.randn(n, generator=g) * 2,
                                                                         torch.zeros(n))
    A0 = seg["A"] @ E
    flip = torch.randperm(n, generator=g)[:n_flip]
    A0[flip] = hx.flip_candidates(A0[flip], 37.0)[:, 3]
    t0 = seg["t"] + torch.randn(n, 2, generator=g) * 2.0
    return A0, t0, flip


def test_helical_refine_on_segments(tmp_path, segments):
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(segments["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    idx = torch.arange(n)
    g = torch.Generator().manual_seed(5)
    A0, t0, flip = _perturbed(segments, g, n // 5)
    half = torch.as_tensor(half_sets(segments["fil"]))
    init = ab.Volume(BOX, gpu.default())
    init.set_real(segments["vol"])
    ab.lowpass(init, 20.0, BOX * APIX)
    start = init.real()
    common = dict(n_iter=5, res_start=15.0, half=half, box=BOX, log=lambda *a: None)
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=segments["prior"], filament=segments["fil"])
    maps, A, t, *_ = ab.refine_particles(clf, idx, A0, t0, [start], helical=hel, **common)
    mask_ref, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    assert ab.refine_particles.last_mask is not None and torch.allclose(ab.refine_particles.last_mask, mask_fsc)
    # symmetric, and closer to the truth than C1 refinement of the same segments
    sc = hx.symmetry_cc(maps[0], APIX, RISE, TWIST, z_percentage=0.5, outer_a=60.0)
    assert sc > 0.97, sc
    maps_c1, A_c1, *_ = ab.refine_particles(clf, idx, A0, t0, [start], **common)
    f_hel, f_c1 = _fsc_truth(maps[0], segments["vol"], mask_fsc), _fsc_truth(maps_c1[0], segments["vol"], mask_fsc)
    assert f_hel > f_c1 + 0.02, (f_hel, f_c1)
    # every pose inside the priors; one polarity per filament, the true one
    A = A.cpu()
    gp = hx.prior_direction(segments["prior"])
    assert not hx.prior_excluded(A, gp, 12.01, 10.01).any()
    pol, pol_true = hx.polarity(A, gp), hx.polarity(segments["A"], gp)
    assert not hx.vote_polarity(pol, segments["fil"]).any()
    agree = float((pol == pol_true).float().mean())
    assert agree > 0.97, agree
    assert hel.history and sum(h.get("flipped", 0) for h in hel.history) >= 0.8 * len(flip)
    # shifts along the axis within half a rise
    gax = A[:, :2, 2]
    along = (t.cpu() * gax).sum(1) / (gax * gax).sum(1)
    assert (along.abs() <= 0.5 * RISE + 1e-3).all()
    # rise and twist refined per half from a start off by 0.4 % / 0.2 deg
    hs = hx.HelicalRefine(RISE * 1.004, TWIST - 0.2, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0,
                          psi_range_deg=10.0, perp_range_a=8.0, search=True, search_below_a=30.0,
                          psi_prior=segments["prior"], filament=segments["fil"])
    ab.refine_particles(clf, idx, A0, t0, [start], helical=hs, **dict(common, n_iter=3))
    for r_, w_ in hs.halves_sym:
        assert abs(r_ - RISE) < 0.02 and abs(w_ - TWIST) < 0.1, hs.halves_sym


def test_helical_refine_from_lattice(tmp_path, polar_segments):
    """No map and no poses: the helical lattice on a cylinder, every segment at its psi prior with a random rot,
    searched within the priors in the first iterations (both polarities, decided per filament). The map's frame is
    free (rot about the axis and the shift along it are the segments'; the lattice has no polarity, so it may come out
    turned round): compared with the truth after alignment (voltools.align_maps, same hand)."""
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(polar_segments["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    g = torch.Generator().manual_seed(9)
    A0 = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.full((n,), 90.0),
                            torch.as_tensor(polar_segments["prior"], dtype=torch.float32))
    start = hx.lattice_map(BOX, APIX, 60.0, RISE, TWIST)
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=polar_segments["prior"], filament=polar_segments["fil"])
    maps, A, *_ = ab.refine_particles(clf, torch.arange(n), A0, torch.zeros(n, 2), [start], n_iter=6, res_start=20.0,
                                      half=torch.as_tensor(half_sets(polar_segments["fil"])), box=BOX,
                                      global_at=(1, 2, 3), global_res=12.0, helical=hel, log=lambda *a: None)
    from celeris.voltools import align_maps
    _, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    al = align_maps(maps[0], polar_segments["vol"].to(maps.device), APIX, check_hand=False, mask=mask_fsc,
                    log=lambda *a: None)
    f = float(np.mean(np.asarray(al["fsc_masked"])[3:12]))
    assert f > 0.8, f
    gp = hx.prior_direction(polar_segments["prior"])
    agree = float((hx.polarity(A.cpu(), gp) == hx.polarity(polar_segments["A"], gp)).float().mean())
    assert max(agree, 1 - agree) > 0.95, agree


def test_helical_view_limit_with_the_prior_search(tmp_path, polar_segments):
    """The lattice start of test_helical_refine_from_lattice with limit_tilt (viewlimit.ViewLimit) narrower than the
    tilt range (80-100 deg, tilt range 90 +- 12): the search within the priors, the local search and the polarity vote
    keep every segment's tilt inside it, the map still comes out (FSC to the truth) and the filaments' polarity is decided."""
    from celeris import viewlimit as vl
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(polar_segments["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    g = torch.Generator().manual_seed(9)
    A0 = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, 90.0 + 24.0 * (torch.rand(n, generator=g) - 0.5),
                            torch.as_tensor(polar_segments["prior"], dtype=torch.float32))
    start = hx.lattice_map(BOX, APIX, 60.0, RISE, TWIST)
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=polar_segments["prior"], filament=polar_segments["fil"])
    lim = vl.ViewLimit("side", 80, 100)
    maps, A, *_ = ab.refine_particles(clf, torch.arange(n), A0, torch.zeros(n, 2), [start], n_iter=6, res_start=20.0,
                                      half=torch.as_tensor(half_sets(polar_segments["fil"])), box=BOX,
                                      global_at=(1, 2, 3), global_res=12.0, helical=hel, limit_tilt=lim,
                                      log=lambda *a: None)
    rec = ab.refine_particles.last_search_limits
    assert rec["snapped"] > 0 and rec["end_outside"] == 0
    assert bool(lim.allowed(A.cpu()).all())
    from celeris.voltools import align_maps
    _, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    al = align_maps(maps[0], polar_segments["vol"].to(maps.device), APIX, check_hand=False, mask=mask_fsc,
                    log=lambda *a: None)
    assert float(np.mean(np.asarray(al["fsc_masked"])[3:12])) > 0.8
    gp = hx.prior_direction(polar_segments["prior"])
    agree = float((hx.polarity(A.cpu(), gp) == hx.polarity(polar_segments["A"], gp)).float().mean())
    assert max(agree, 1 - agree) > 0.95, agree
    with pytest.raises(ValueError, match="helical tilt range"):
        ab.refine_particles(clf, torch.arange(n), A0, torch.zeros(n, 2), [start], n_iter=1, box=BOX, helical=hel,
                            half=torch.as_tensor(half_sets(polar_segments["fil"])),
                            limit_tilt=vl.ViewLimit("side", 20, 60), log=lambda *a: None)


def _from_no_map(tmp_path, seg, start, seed, more=(), hel_kw=None, n_iter=14, out=None):
    """A refinement of the segments from `start` with the halves joined at first: FSC to the truth. more: seeds of
    further starts (refine_particles seed_starts)."""
    from celeris.filament import half_sets
    from celeris.session import Session
    from celeris.voltools import align_maps
    s = Session(str(tmp_path / f"work{seed}"), log=lambda *a: None)
    s.load(seg["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    def poses(sd):
        g = torch.Generator().manual_seed(sd)
        return ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.full((n,), 90.0),
                                  torch.as_tensor(seg["prior"], dtype=torch.float32))
    A0 = poses(seed)
    logged = []
    hk = dict(dict(rise_a=RISE, twist_deg=TWIST), **(hel_kw or {}))
    hel = hx.HelicalRefine(outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"], lock_iters=8, lock_res_a=12.0,
                           **hk)
    if out is not None:
        out.update(hel=hel, log=logged)
    maps, A, *_ = ab.refine_particles(clf, torch.arange(n), A0, torch.zeros(n, 2), [start], n_iter=n_iter, res_start=20.0,
                                      half=torch.as_tensor(half_sets(seg["fil"])), box=BOX, global_at=tuple(range(1, 11)),
                                      global_res=12.0, helical=hel, seed_starts=[poses(v) for v in more] or None,
                                      log=logged.append)
    assert sum("[helical] lock" in str(x) for x in logged) == 8 * (1 + len(more))
    _, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    al = align_maps(maps[0], seg["vol"].to(maps.device), APIX, check_hand=False, mask=mask_fsc, log=lambda *a: None)
    return float(np.mean(np.asarray(al["fsc_masked"])[3:12]))


def test_search_new_segments_start_from_priors(segments):
    """Refine3D search_new in a helical refinement (a live session's later rounds): the segments without a pose in the
    poses job (zero pose) start from their priors in the helical frame and are searched within them in the first
    iterations; the posed ones keep their (moved) poses. Before, they kept the zero pose and were never searched."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris.jobs import Refine3DSettings, _helical_start
    n = len(segments["A"])
    new = np.zeros(n, bool)
    new[::7] = True
    A, t = segments["A"].clone().float(), segments["t"].clone().float()
    A[torch.as_tensor(new)], t[torch.as_tensor(new)] = torch.eye(3), 0.0      # as _with_unposed gives them
    src = SimpleNamespace(parts=pd.DataFrame(dict(rlnAnglePsiPrior=segments["prior"])))
    clf = SimpleNamespace(bmax=BOX, box_a=BOX * APIX, dev=gpu.default(), p=SimpleNamespace(diameter_a=110.0))
    s = Refine3DSettings(helical_rise_a=RISE, helical_twist_deg=TWIST, helical_outer_a=60.0, helical_search=False)
    quiet = lambda *a: None
    run = lambda nw: _helical_start(None, None, src, np.arange(n), clf, s, A.clone(), t.clone(), segments["vol"], None,
                                    True, False, quiet, new=nw)
    *_, A0, t0, _, _, g0 = run(None)
    *_, A1, t1, _, _, g1 = run(new)
    assert g0 == () and g1 == (1, 2)
    nw = torch.as_tensor(new)
    assert torch.allclose(A1[~nw], A0[~nw], atol=1e-5) and torch.allclose(t1[~nw], t0[~nw], atol=1e-4)
    gp = hx.prior_direction(segments["prior"][new])
    assert not hx.prior_excluded(A1[nw], gp, 0.01, 0.01).any() and (t1[nw] == 0).all()
    # most segments new (4 of 5, a round that more than doubles the set): their identity poses are not counted in the
    # start's share outside the priors, so the old segments keep their (true) poses
    most = np.ones(n, bool)
    most[::5] = False
    Am, tm = segments["A"].clone().float(), segments["t"].clone().float()
    Am[torch.as_tensor(most)], tm[torch.as_tensor(most)] = torch.eye(3), 0.0
    _, info_t, A_t, t_t, *_ = _helical_start(None, None, src, np.arange(n), clf, s, segments["A"].clone().float(),
                                            segments["t"].clone().float(), segments["vol"], None, True, False, quiet)
    _, info2, A2, t2, _, _, g2 = _helical_start(None, None, src, np.arange(n), clf, s, Am, tm, segments["vol"], None,
                                                True, False, quiet, new=most)
    mo = torch.as_tensor(most)
    assert info2["start_outside_priors"] == info_t["start_outside_priors"] == 0.0 and "start_poses" not in info2
    assert g2 == (1, 2)
    assert torch.allclose(A2[~mo].cpu(), A_t[~mo].cpu(), atol=1e-5) and torch.allclose(t2[~mo].cpu(), t_t[~mo].cpu())
    assert not hx.prior_excluded(A2[mo].cpu(), hx.prior_direction(segments["prior"][most]), 0.01, 0.01).any()


def test_start_poses_mostly_outside_the_priors_are_not_used(segments):
    """A start whose poses mostly lie outside the priors in the helical frame (a C1 map without azimuthal detail, poses
    tilted 20-30 deg either way): every segment starts from its priors (tilt 90, psi prior, zero shift) and is searched
    within them in the first iterations - clamped to the priors' edges they made a two-peaked tilt start that the
    refinement kept (jobs_refine3d.START_OUTSIDE_MAX). The true poses (all inside) are kept as they are."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris.jobs import Refine3DSettings, _helical_start
    from celeris import jobs_refine3d as jr
    n = len(segments["A"])
    src = SimpleNamespace(parts=pd.DataFrame(dict(rlnAnglePsiPrior=segments["prior"])))
    clf = SimpleNamespace(bmax=BOX, box_a=BOX * APIX, dev=gpu.default(), p=SimpleNamespace(diameter_a=110.0))
    s = Refine3DSettings(helical_rise_a=RISE, helical_twist_deg=TWIST, helical_outer_a=60.0, helical_search=False)
    quiet = lambda *a: None
    run = lambda A_, t_: _helical_start(None, None, src, np.arange(n), clf, s, A_.clone(), t_.clone(), segments["vol"],
                                        None, True, False, quiet)
    A, t = segments["A"].clone().float(), segments["t"].clone().float()
    _, info0, A0, t0, _, _, g0 = run(A, t)
    assert g0 == () and info0["start_outside_priors"] == 0.0 and "start_poses" not in info0
    g = torch.Generator().manual_seed(4)
    rot, tilt, psi = ab.matrix_to_euler(A)
    off = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0) * (20.0 + 10.0 * torch.rand(n, generator=g))
    At = ab.euler_to_matrix(rot, tilt + off, psi)    # tilt 90 +- 20-30 deg
    _, info1, A1, t1, _, _, g1 = run(At, t)
    assert info1["start_outside_priors"] > jr.START_OUTSIDE_MAX and info1["start_poses"] == "priors"
    assert g1 == (1, 2) and (t1 == 0).all()
    gp = hx.prior_direction(segments["prior"])
    assert not hx.prior_excluded(A1.cpu(), gp, 0.01, 0.01).any()      # tilt 90 at the psi prior
    # a minority outside: clamped later by refine_particles as before, not reset here
    few = torch.zeros(n, dtype=torch.bool)
    few[::5] = True
    Am = A.clone()
    Am[few] = At[few]
    _, info2, A2, _, _, _, g2 = run(Am, t)
    assert g2 == () and 0.1 < info2["start_outside_priors"] < jr.START_OUTSIDE_MAX and "start_poses" not in info2
    assert torch.allclose(A2[~few].cpu(), A0[~few].cpu(), atol=1e-5)


def test_start_poses_without_a_helical_record_are_searched(segments):
    """Poses of a job without a helical record (a C1 refinement: jobs_refine3d.START_SEARCH) keep tilt, psi and the
    shift across the axis; rot is drawn anew and the shift along the axis dropped, both searched within the priors in
    iterations 1 - 2 (HelicalRefine.scan_start). Poses of a helical refinement keep their poses as before."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris.jobs import Refine3DSettings, _helical_start
    from celeris import jobs_refine3d as jr
    n = len(segments["A"])
    src = SimpleNamespace(parts=pd.DataFrame(dict(rlnAnglePsiPrior=segments["prior"])))
    clf = SimpleNamespace(bmax=BOX, box_a=BOX * APIX, dev=gpu.default(), p=SimpleNamespace(diameter_a=110.0))
    s = Refine3DSettings(helical_rise_a=RISE, helical_twist_deg=TWIST, helical_outer_a=60.0, helical_search=False)
    quiet = lambda *a: None
    run = lambda ph: _helical_start(None, None, src, np.arange(n), clf, s, segments["A"].clone().float(),
                                    segments["t"].clone().float(), segments["vol"], None, True, False, quiet,
                                    poses_helical=ph, poses_from="005_refine3d")
    hel0, info0, A0, t0, _, _, g0 = run(None)
    hel1, info1, A1, t1, _, _, g1 = run(True)
    assert g0 == g1 == () and "start_poses" not in info1 and not hel1.scan_start
    assert torch.allclose(A1.cpu(), A0.cpu(), atol=1e-5) and torch.allclose(t1.cpu(), t0.cpu(), atol=1e-4)
    hel2, info2, A2, t2, _, _, g2 = run(False)
    assert g2 == (1, 2) and hel2.scan_start and info2["start_poses"] == "searched"
    assert info2["start_search"]["iterations"] == [1, 2] and "005_refine3d" in info2["start_search"]["reason"]
    A0c, A2c, t0c, t2c = A0.cpu(), A2.cpu(), t0.cpu(), t2.cpu()
    assert torch.allclose(A2c[:, :, 2], A0c[:, :, 2], atol=1e-5)               # the axis: tilt and psi kept
    assert float((A2c[:, :, 0] - A0c[:, :, 0]).norm(dim=1).median()) > 0.3      # rot drawn anew
    g = A0c[:, :2, 2]
    along = (t2c * g).sum(1) / (g * g).sum(1)
    nrm = torch.stack([-g[:, 1], g[:, 0]], 1)
    assert along.abs().max() < 1e-4                                            # no shift along the axis
    assert torch.allclose((t2c * nrm).sum(1), (t0c * nrm).sum(1), atol=1e-4)   # the shift across it kept
    # the scan: every candidate on the segment's own axis, rot over the whole turn
    sc = hx.start_rot_scan(A2c[:3], 10.0)
    assert sc.shape == (3, 36, 3, 3) and torch.allclose(sc[..., 2], A2c[:3, None, :, 2].expand(3, 36, 3), atol=1e-5)
    # which jobs carry a helical record (followed through jobs that pass poses on)
    J = lambda i, ty, **p: SimpleNamespace(id=i, type=ty, name=f"{i:03d}", params=p)
    jobs = {1: J(1, "Refine3D"), 2: J(2, "Refine3D", helical_rise_a=1.4), 3: J(3, "Select", source=2),
            4: J(4, "Reconstruct", poses=1), 5: J(5, "InitialModel"), 6: J(6, "ImportParticles"),
            7: J(7, "CtfRefine", refine=3),
            # fixed-pose classifications and copies pass a helical refinement's poses on (HELICAL_POSE_PASSERS) ...
            8: J(8, "Class3D", poses=2), 9: J(9, "Class3D", poses=1), 10: J(10, "SymExpand", poses=2),
            11: J(11, "Modes3D", poses=2), 12: J(12, "ModeMaps", modes3d=11), 13: J(13, "Subtract", poses=2, recentre=False),
            # ... a re-centring Subtract moves them off the axis, a LocalRefine aligns again without the screw
            14: J(14, "Subtract", poses=2, recentre=True), 15: J(15, "Subtract", poses=2), 16: J(16, "LocalRefine", poses=2),
            17: J(17, "Sieve", refine=8), 18: J(18, "RebalanceViews", source=8), 19: J(19, "ParticleSets", poses=26),
            # copies by operators outside the helix's own group are not its poses; a D2 helix's C2 copies are
            20: J(20, "SymExpand", poses=2, sym="O"), 21: J(21, "Subtract", poses=2, recentre=False, sym_expand="O"),
            22: J(22, "Refine3D", helical_rise_a=4.8, helical_twist_deg=-1.2, helical_sym="D2"),
            23: J(23, "SymExpand", poses=22, sym="D2"), 24: J(24, "SymExpand", poses=22, sym="C2"),
            25: J(25, "SymExpand", poses=22, sym="C3"), 26: J(26, "Select", source=2), 27: J(27, "SymExpand", poses=6, sym="C2"),
            # ModeMaps: its Modes3D job's poses, not the copy of the parameter made with it
            28: J(28, "ModeMaps", modes3d=29, poses=2), 29: J(29, "Modes3D", poses=1),
            # a revert undoes the re-centring and (copies best) the expansion of the subtraction behind it
            30: J(30, "Subtract", poses=15, source=6, subtracted=15, revert=True),
            31: J(31, "Subtract", poses=21, source=6, subtracted=21, revert=True, copies="best"),
            32: J(32, "Subtract", poses=21, source=6, subtracted=21, revert=True, copies="all"),
            33: J(33, "Subtract", poses=16, source=6, subtracted=15, revert=True),
            # a classification that imposed a screw at poses found without one; one in a region's frame
            34: J(34, "Class3D", poses=1, helical_rise_a=1.4), 35: J(35, "Class3D", poses=2)}
    region = dict(kind="region", centre_a=[0.0, 30.0, 0.0])
    summ = {35: dict(frame=region)}
    prj = SimpleNamespace(job=lambda r: jobs[int(getattr(r, "id", r))], summary_of=lambda j: summ.get(j.id, {}))
    got = {i: jr.helical_poses(prj, jobs[i]) for i in jobs}
    assert got == {1: False, 2: True, 3: True, 4: False, 5: False, 6: True, 7: True, 8: True, 9: False, 10: True,
                   11: True, 12: True, 13: True, 14: False, 15: False, 16: False, 17: True, 18: True, 19: True,
                   20: False, 21: False, 22: True, 23: False, 24: True, 25: False, 26: True, 27: False, 28: False,
                   29: False, 30: True, 31: True, 32: False, 33: False, 34: False, 35: False}, got
    assert jr.helical_poses(prj, None) is None
    # a class map without a screw at the poses of a helical refinement of the same hand: nothing to move
    same = lambda q, r, tw: jr.in_helical_frame(prj, q and jobs[q], r and jobs[r], tw)
    jobs[2].params["helical_twist_deg"] = 22.0
    assert same(8, 8, 22.0) and same(8, 8, 21.0)
    assert not same(8, 8, -22.0)                        # the other hand: aligned and mirrored by its map
    assert not same(8, 2, 22.0) and not same(8, None, 22.0) and not same(None, 2, 22.0)
    assert not same(2, 2, 22.0)                         # a map with its own screw shows its frame
    assert not same(10, 2, 22.0) and not same(35, 35, 22.0)         # symmetry copies; a region's frame
    jobs.update({36: J(36, "Class3D", poses=6), 37: J(37, "Class3D", poses=2, helical_rise_a=1.4, helical_twist_deg=-22.0),
                 38: J(38, "Class3D", poses=13), 39: J(39, "Class3D", poses=2, sym_expand="C2"),
                 40: J(40, "HeteroRefine", helical_rise_a=[1.4], helical_twist_deg=["", 22.0]), 41: J(41, "Class3D", poses=40),
                 42: J(42, "HeteroRefine", helical_rise_a=[1.4], helical_twist_deg=[22.0, -22.0]), 43: J(43, "Class3D", poses=42),
                 44: J(44, "Refine3D", helical_rise_a=4.8, helical_twist_deg=170.0, helical_sym="C2"), 45: J(45, "Class3D", poses=44)})
    assert jr.helical_poses(prj, jobs[36]) and not same(36, 36, 22.0)                   # imported poses: any axis
    jobs.update({46: J(46, "Reconstruct", poses=2), 47: J(47, "Class3D", poses=2, particles=13),
                 48: J(48, "HeteroRefine", helical_rise_a=[" ", 4.75]), 49: J(49, "Class3D", poses=48, helical_rise_a=4.75),
                 50: J(50, "Reconstruct", poses=2), 51: J(51, "Refine3D", helical_rise_a=4.8, helical_twist_deg=0.0),
                 52: J(52, "Class3D", poses=51)})
    summ[50] = dict(frame=dict(kind="region", centre_a=[0.0, 0.0, 0.0]))
    assert not any(same(i, i, 22.0) for i in (37, 38, 39, 41, 43, 46, 47))
    assert jr.helical_poses(prj, jobs[49]) and jr.helical_poses(prj, jobs[50])          # blanks; a region at the centre
    assert same(52, 52, 0.0) and not same(52, 52, 1.0) and not same(52, 52, -1.0)       # 0 deg: no hand known
    assert same(45, 45, 170.0) and same(45, 45, -10.0) and not same(45, 45, 10.0)       # C2: twists modulo 180 deg
    summ[2] = dict(helical=dict(twist_deg=-22.1, sym="C1"))                             # the refined value, not the given
    assert same(8, 8, -22.0) and not same(8, 8, 22.0)


def test_start_poses_without_priors_are_kept_with_a_warning(segments):
    """Poses without a helical record on segments that have no psi priors: START_SEARCH cannot search within priors,
    so the poses are kept as before - said in the log and as a warning in the summary, not refused."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris.jobs import Refine3DSettings, _helical_start
    n = len(segments["A"])
    src = SimpleNamespace(parts=pd.DataFrame(index=range(n)))
    clf = SimpleNamespace(bmax=BOX, box_a=BOX * APIX, dev=gpu.default(), p=SimpleNamespace(diameter_a=110.0))
    s = Refine3DSettings(helical_rise_a=RISE, helical_twist_deg=TWIST, helical_outer_a=60.0, helical_search=False)
    lines = []
    run = lambda ph: _helical_start(None, None, src, np.arange(n), clf, s, segments["A"].clone().float(),
                                    segments["t"].clone().float(), segments["vol"], None, True, False, lines.append,
                                    poses_helical=ph, poses_from="005_refine3d")
    hel1, info1, A1, t1, _, _, g1 = run(True)
    assert not any("no psi" in str(x) for x in info1.get("warnings", []) + lines)
    hel0, info0, A0, t0, _, _, g0 = run(False)
    assert g0 == () and not hel0.scan_start and info0["start_poses"] == "kept, no priors"
    w = [x for x in info0["warnings"] if "no psi priors" in x]
    assert len(w) == 1 and "005_refine3d" in w[0]
    assert any("warning" in str(x) and "no psi priors" in str(x) for x in lines)
    assert torch.allclose(A0.cpu(), A1.cpu(), atol=1e-5) and torch.allclose(t0.cpu(), t1.cpu(), atol=1e-4)     # the poses kept


def test_searched_start_finds_rot_and_axial_shift(tmp_path, segments):
    """From the true tilt and psi with rot and the shift along the axis lost (a C1 refinement's poses in register with
    the grooves only), the search within the priors with scan_start finds the helix: map close to the truth."""
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(segments["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    g = torch.Generator().manual_seed(11)
    A0 = segments["A"] @ hx._rz(torch.rand(n, generator=g) * 360.0)
    t0 = hx.drop_axial(A0, segments["t"].clone().float())
    init = ab.Volume(BOX, gpu.default())
    init.set_real(segments["vol"])
    ab.lowpass(init, 20.0, BOX * APIX)
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=segments["prior"], filament=segments["fil"], scan_start=True)
    maps, A, *_ = ab.refine_particles(clf, torch.arange(n), A0, t0, [init.real()], n_iter=5, res_start=15.0,
                                      half=torch.as_tensor(half_sets(segments["fil"])), box=BOX, global_at=(1, 2),
                                      global_res=12.0, helical=hel, log=lambda *a: None)
    _, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    f = _fsc_truth(maps[0], segments["vol"], mask_fsc)
    assert f > 0.8, f


def test_helical_join_from_the_lattice(tmp_path, polar_segments):
    """The lattice with the halves joined at first solves the helix from every random start (6 of 6; without the join
    2 of 6 stayed at 24 A)."""
    f = _from_no_map(tmp_path, polar_segments, hx.lattice_map(BOX, APIX, 60.0, RISE, TWIST, "C1"), 9)
    assert f > 0.8, f


def test_symmetry_search_runs_in_the_joined_iterations(tmp_path, polar_segments, monkeypatch):
    """The rise / twist search runs every iteration (RELION's helical_symmetry_search), the joined ones included
    (lock_iters 8 of 10 iterations, as Refine3D's lattice start); triggered by the declared lock
    resolution (12 A) instead, a start off the true screw stays where it was given (EMPIAR-13411). Lattice start
    1 % / 0.5 deg off: both halves end at the truth (rise) or halfway to it (twist: the precision of this small map),
    found on the joined map, each iteration's values logged with the bounds."""
    o, live = {}, []
    monkeypatch.setattr(ab, "LIVE", lambda stage, it, n_iter, maps, res, apix, counts=None, extra=None, **kw:
                        live.append((stage, it, extra)))
    _from_no_map(tmp_path, polar_segments, hx.lattice_map(BOX, APIX, 60.0, RISE, TWIST, "C1"), 9, n_iter=10, out=o,
                 hel_kw=dict(rise_a=RISE * 1.01, twist_deg=TWIST + 0.5, search=True))
    # the live page's rise / twist per step (live.live_maps keeps extra in its history)
    hl = [x for st, _, x in live if st == "refine" and x and "helical" in x]
    assert len(hl) >= 9 and hl[0]["helical"]["joined"] and len(hl[-1]["helical"]["twist_deg"]) == 2, live[:3]
    sym_lines = [str(x) for x in o["log"] if "[helical] symmetry" in str(x)]
    assert any("symmetry of the joined halves" in x for x in sym_lines), sym_lines
    assert len(sym_lines) >= 9 and all("within 21.553 - 22.887 A, 57.50 - 63.50 deg" in x for x in sym_lines), sym_lines
    for r_, w_ in o["hel"].halves_sym:
        # (rise 22.22 -> 22.001 A; twist 60.5 -> 60.25 deg: a 48 px box at 8 A holds ~8 subunits, 0.25 deg x 8 at 30 A
        # radius is ~1 A - below what this map resolves)
        assert abs(r_ - RISE) < 0.02 and abs(w_ - TWIST) < 0.3, "\n".join(sym_lines)
    assert not o["hel"].at_bound


def test_symmetry_search_stays_within_its_bounds(tmp_path, polar_segments):
    """Bounds for the whole run (RELION's helical_rise_min / _max, twist_min / _max): with the true twist (60) below
    them the search ends on twist_min and says so (jobs.search_warnings); the rise, inside its bounds, is found."""
    from celeris.jobs import search_warnings
    o = {}
    _from_no_map(tmp_path, polar_segments, hx.lattice_map(BOX, APIX, 60.0, RISE, TWIST + 1.0, "C1"), 9, n_iter=10,
                 out=o, hel_kw=dict(rise_a=RISE * 1.01, twist_deg=TWIST + 1.0, search=True, twist_min_deg=TWIST + 0.6,
                                    twist_max_deg=TWIST + 1.4))
    hel = o["hel"]
    for r_, w_ in hel.halves_sym:
        assert TWIST + 0.6 - 1e-6 <= w_ <= TWIST + 0.65 and abs(r_ - RISE) < 0.05, hel.halves_sym
    assert "twist_min" in hel.at_bound
    assert any("ended on its bound" in w for w in search_warnings(hel))


def test_search_bounds_defaults_and_checks():
    """Default bounds: the start +- 3 % / +- 3 deg (either hand); given bounds are unwrapped about the twist; a start
    outside its bounds is refused; refine_symmetry never leaves them and names the bound it ends on."""
    h = hx.HelicalRefine(8.0, -94.0)
    assert h.bounds() == ((pytest.approx(7.76), pytest.approx(8.24)), (-97.0, -91.0))
    h = hx.HelicalRefine(8.0, 179.0, twist_min_deg=178.0, twist_max_deg=181.5)
    assert h.bounds()[1] == (178.0, 181.5)
    with pytest.raises(ValueError):
        hx.HelicalRefine(8.0, 94.0, twist_min_deg=95.0, twist_max_deg=97.0)
    # a bound at 0 deg (keep the hand of a small twist): 0 beside a given bound is the bound when its default would
    # lie past 0, in either hand; where the default stays on the twist's side, 0 is "not given" as before
    assert hx.HelicalRefine(4.8, -1.2, twist_min_deg=-3.0, twist_max_deg=0.0).bounds()[1] == (-3.0, 0.0)
    assert hx.HelicalRefine(4.8, 1.2, twist_min_deg=0.0, twist_max_deg=3.0).bounds()[1] == (0.0, 3.0)
    assert hx.HelicalRefine(4.8, -1.2).bounds()[1] == (pytest.approx(-4.2), pytest.approx(1.8))     # (neither given)
    assert hx.HelicalRefine(4.8, -1.2, twist_max_deg=-0.5).bounds()[1] == (pytest.approx(-4.2), -0.5)
    assert hx.HelicalRefine(8.0, -60.0, twist_min_deg=-62.0).bounds()[1] == (-62.0, -57.0)
    assert hx.HelicalRefine(8.0, 60.0, twist_max_deg=62.0).bounds()[1] == (57.0, 62.0)
    assert hx.HelicalRefine(8.0, 179.0, twist_min_deg=178.0).bounds()[1] == (178.0, 182.0)
    with pytest.raises(ValueError):
        hx.HelicalRefine(8.0, 94.0, rise_min_a=8.1)
    v = _helix(b=64, sigma=4.0)
    r = hx.refine_symmetry(v, APIX, RISE, TWIST + 0.6, rise_frac=0.02, twist_range_deg=1.0,
                           rise_bounds=(RISE * 0.99, RISE * 1.01), twist_bounds=(TWIST + 0.3, TWIST + 1.0))
    assert TWIST + 0.3 - 1e-4 <= r["twist_deg"] < TWIST + 0.35 and r["at_bound"] == ["twist_min"], r
    assert abs(r["rise_a"] - RISE) < 0.03, r
    r = hx.refine_symmetry(v, APIX, RISE * 1.005, TWIST - 0.3, rise_frac=0.02, twist_range_deg=1.0,
                           rise_bounds=(RISE * 0.97, RISE * 1.03), twist_bounds=(TWIST - 3, TWIST + 3))
    assert abs(r["rise_a"] - RISE) < 0.03 and abs(r["twist_deg"] - TWIST) < 0.06 and not r["at_bound"], r


def test_helical_join_from_a_cylinder(tmp_path, polar_segments):
    """A featureless cylinder with the join can solve the helix, not from every start: 8 of 12 seeds gave 0.99, the others
    ~0.25 at the same reported resolution (the guide says to check such a map). So: some start among these works."""
    fs = []
    for seed in (2, 3, 5, 6):
        fs.append(_from_no_map(tmp_path, polar_segments, hx.cylinder_map(BOX, APIX, 60.0), seed))
        if fs[-1] > 0.8:
            break
    assert max(fs) > 0.8, fs


def test_helical_seed_starts_continue_the_best(tmp_path, polar_segments):
    """Several cylinder starts (refine_particles seed_starts, Refine3D helical_start_seeds): each runs the 8 joined
    iterations alone and the best mean fit goes on. Before, a run kept its one start.
    Which random start ends in a wrong map is not a property of the seed but of the floating-point path: of seeds 0-11
    (mean fit after the joined iterations / FSC to the truth of that trial's map) seed 3 fails on an RTX 5090 (0.680 /
    0.20) and solves it on the CPU (0.733 / 0.99), seeds 1, 4, 9 and 11 fail on the CPU (0.680-0.684 / 0.25-0.28) and
    solve it on the GPU (0.729-0.733 / 0.99); seed 6 solves it on both (0.7336 / 0.99, the best fit of the 12 on both).
    So the starts are 1, 3, 6: one of the first two fails on either device and the last is the best on both, so a run
    that kept its first start (or any but the best) fails the chosen == best check on both. The test checks what the
    code does - the best-fitting start is chosen, a worse one was there, the run ends solved - not which seed fails.
    (With starts 3, 1 it asserted the GPU's order, and the CPU's best was the first start: it failed under
    CELERIS_DEVICE=cpu.)"""
    f = _from_no_map(tmp_path, polar_segments, hx.cylinder_map(BOX, APIX, 60.0), 1, more=(3, 6))
    tr = ab.refine_particles.last_seed_trials
    fits = [d["fit"] for d in tr]
    best = int(np.argmax(fits))
    assert [d["chosen"] for d in tr] == [i == best for i in range(3)], [(d["fit"], d["chosen"]) for d in tr]
    assert min(fits) < fits[best] - 0.02, fits                 # one start fitted clearly worse (a wrong map) ...
    assert tr[best]["map"].shape == (BOX,) * 3
    assert len(ab.refine_particles.last_history) == 14         # the chosen trial's history and the rest, nothing else
    assert f > 0.9, f                                          # ... and the run went on from a start that solves it


def test_polarity_vote_by_evidence():
    """A filament's polarity is the sign of its segments' summed evidence (a clear segment outweighs several unsure
    ones), ties by the count, a tie there +1: never left mixed."""
    fil = np.array([0] * 5 + [1] * 4 + [2] * 2 + [3] * 3)
    pol = np.array([-1, -1, -1, 1, 1] + [1, 1, -1, -1] + [1, -1] + [1, 1, 1])
    ev = np.array([-0.2, -0.1, -0.3, 6.0, 4.0] + [0.0] * 4 + [0.0, 0.0] + [0.0] * 3)
    out = hx.filament_polarity(pol, fil, ev)
    assert (out[:5] == 1).all()                     # the evidence: +1 though three of five say -1
    assert (out[5:9] == 1).all() and (out[9:11] == 1).all()     # count tied: +1
    assert (hx.filament_polarity(pol, fil)[:5] == -1).all()     # by count alone: the majority
    assert hx.vote_polarity(pol, fil, ev).tolist() == (pol != out).tolist()
    assert not hx.vote_polarity(pol[11:], fil[11:]).any()


def test_polarity_vote_against_a_wrong_majority(tmp_path, polar_segments):
    """Filaments with most of their segments turned the wrong way round: the vote by the segments' score differences
    (every segment of a mixed filament scored both ways) turns the wrong majority round; counting turned the right
    minority instead."""
    from celeris.filament import half_sets
    from celeris.session import Session
    seg = polar_segments
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(seg["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    g = torch.Generator().manual_seed(11)
    A0, t0, _ = _perturbed(seg, g, 0)
    wrong = []
    for f_ in range(0, N_FIL, 4):                         # every fourth filament: 9 of its 15 segments turned round
        w = np.nonzero(seg["fil"] == f_)[0][torch.randperm(PER_FIL, generator=g)[:9].numpy()]
        wrong.extend(w.tolist())
    wrong = torch.as_tensor(wrong)
    A0[wrong] = hx.flip_candidates(A0[wrong], 37.0)[:, 2]
    init = ab.Volume(BOX, gpu.default())
    init.set_real(seg["vol"])
    ab.lowpass(init, 15.0, BOX * APIX)
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"])
    _, A, *_ = ab.refine_particles(clf, torch.arange(n), A0, t0, [init.real()], n_iter=2, res_start=15.0,
                                   half=torch.as_tensor(half_sets(seg["fil"])), box=BOX, helical=hel,
                                   log=lambda *a: None)
    gp = hx.prior_direction(seg["prior"])
    pol, pol_true = hx.polarity(A.cpu(), gp), hx.polarity(seg["A"], gp)
    assert not hx.vote_polarity(pol, seg["fil"]).any()
    agree = float((pol == pol_true).float().mean())
    assert agree > 0.97, agree


STEP_FIL = 0.7 * RISE          # segments 0.7 rise apart along each filament: the lattice phase advances 42 deg a step


def _series(tmp_path_factory, noise, seed=3):
    """Continuous filaments: per filament one tilt, direction, polarity and rot; segment i sits i x STEP_FIL along it
    ((A, t0 - s d), wrapped into +-rise / 2: its lattice phase advances (s / rise) twist), small jitter across."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    vol = _helix()
    V = ab.Volume(BOX, dev)
    V.set_real(vol)
    fil = torch.arange(N_FIL).repeat_interleave(PER_FIL)
    track = torch.arange(PER_FIL).repeat(N_FIL).float() * STEP_FIL
    prior_f = torch.rand(N_FIL, generator=g) * 360
    polar = torch.where(torch.rand(N_FIL, generator=g) < 0.5, 0.0, 180.0)
    tilt_f = 90 + torch.randn(N_FIL, generator=g) * 3.0
    rot_f = torch.rand(N_FIL, generator=g) * 360
    t0_f = torch.randn(N_FIL, 2, generator=g) * 1.5
    prior = prior_f[fil]
    A = ab.euler_to_matrix(rot_f[fil], tilt_f[fil], prior + polar[fil])
    t = t0_f[fil] - track[:, None] * hx.prior_direction(prior.numpy()) + torch.randn(len(fil), 2, generator=g) * 0.3
    A, t, _ = hx.wrap_axial(A, t, RISE, TWIST)
    img = _model(V, A, t)
    img = img / img.std() + noise * torch.randn(img.shape, generator=g).to(dev)
    path = tmp_path_factory.mktemp("series") / "segments.mrcs"
    with mrcfile.new(str(path)) as f:
        f.set_data(img.cpu().numpy().astype(np.float32))
        f.voxel_size = APIX
    return dict(path=str(path), A=A, t=t, prior=(prior + torch.randn(len(fil), generator=g)).numpy(),
                fil=fil.numpy(), track=track.numpy(), vol=vol)


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    return _series(tmp_path_factory, 1.2)


@pytest.fixture(scope="module")
def series_noisy(tmp_path_factory):
    return _series(tmp_path_factory, 3.0)


def _series_errors(seg, A, t):
    """Median tilt error (deg), phase error (deg; the frame's rotation about the axis removed) and the share of
    segments out of register (phase off by more than half a twist)."""
    A, t = A.cpu(), t.cpu()
    _, t0_, _ = ab.matrix_to_euler(seg["A"])
    _, t1_, _ = ab.matrix_to_euler(A)
    d = hx._wrap(hx.lattice_phase(A, t, RISE, TWIST) - hx.lattice_phase(seg["A"], seg["t"], RISE, TWIST))
    d = hx._wrap(d - hx._circmean(d, torch.ones_like(d)))
    return float((t1_ - t0_).abs().median()), float(d.abs().median()), float((d.abs() > 0.5 * TWIST).float().mean())


def _series_refine(tmp_path, seg, A0, t0, **kw):
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(seg["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    init = ab.Volume(BOX, gpu.default())
    init.set_real(seg["vol"])
    ab.lowpass(init, 15.0, BOX * APIX)
    hel = hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"], track=seg["track"], **kw)
    n = s.clf.N
    maps, A, t, *_ = ab.refine_particles(s.clf, torch.arange(n), A0, t0, [init.real()], n_iter=5, res_start=15.0,
                                         half=torch.as_tensor(half_sets(seg["fil"])), box=BOX, helical=hel,
                                         log=lambda *a: None)
    _, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    f = ab.fsc_maps(maps[0] * mask_fsc, seg["vol"].to(maps.device) * mask_fsc)
    return A, t, float(f[3:12].mean()), float(f[8:16].mean()), hel


def _series_start(seg, out_frac, seed=5):
    """Poses a few degrees / ~1 A off, out_frac of the segments out of register by 1 or 2 subunits (rot - k twist at
    the same shift: another place on the lattice)."""
    n = len(seg["A"])
    g = torch.Generator().manual_seed(seed)
    E = hx._rz(torch.randn(n, generator=g) * 4.0) @ ab.euler_to_matrix(torch.zeros(n), torch.randn(n, generator=g) * 2,
                                                                         torch.zeros(n))
    A0 = seg["A"] @ E
    bad = torch.randperm(n, generator=g)[:int(out_frac * n)]
    k = torch.tensor([-2.0, -1.0, 1.0, 2.0])[torch.randint(0, 4, (len(bad),), generator=g)]
    A0[bad] = A0[bad] @ hx._rz(k * TWIST)
    return A0, seg["t"] + torch.randn(n, 2, generator=g) * 1.0


def test_neighbour_centres_on_true_poses(series):
    """On the true poses the neighbours' predictions are the segments' own: lattice phase, tilt, direction."""
    seg = series
    nb = torch.as_tensor(hx.neighbour_table(seg["fil"], seg["track"], 2))
    assert (nb[seg["track"] == 0, 0] == -1).all() and (nb[seg["track"] == 0, 1] >= 0).all()
    fil = torch.as_tensor(seg["fil"])
    c = hx.neighbour_centres(seg["A"], seg["t"], seg["t"], nb, torch.as_tensor(seg["track"]).float(), RISE, TWIST,
                             fil=fil)
    d = hx._wrap(c["theta"] - c["theta_pred"]).abs()
    assert c["theta_ok"].all() and float(d.median()) < 1.5 and float(d.max()) < 6.0, (float(d.median()), float(d.max()))
    tilt = torch.rad2deg(torch.asin(seg["A"][:, 2, 2]))
    assert float((c["tilt"] - tilt).abs().max()) < 1e-3
    # register candidates sit at the predicted phases, tilt and psi kept
    C = hx.register_candidates(seg["A"], seg["t"], c["theta_cand"], RISE, TWIST)
    th = hx.lattice_phase(C, seg["t"][:, None].expand(-1, C.shape[1], -1), RISE, TWIST)
    assert float(hx._wrap(th - c["theta_cand"]).abs().max()) < 1e-2
    # the priors are 0 at their centres
    hel = hx.HelicalRefine(RISE, TWIST, sigma_tilt_deg=2.0, sigma_psi_deg=2.0, sigma_perp_a=2.0, sigma_phase_deg=5.0)
    g = seg["A"][:, :2, 2]
    cen = dict(tilt=tilt, g=g / g.norm(dim=-1, keepdim=True), perp=torch.zeros(len(tilt)), theta=c["theta"],
               theta_w=torch.ones(len(tilt)), sym=(RISE, TWIST))
    lp = hx.helical_log_prior(seg["A"][:, None, None], seg["t"][:, None, None], seg["t"], cen, hel, 1.0)
    assert lp.shape == (len(tilt), 1, 1, 1) and float(lp.abs().max()) < 1e-3


def test_register_candidates(tmp_path, series):
    """A third of the segments out of register by 1 - 2 subunits (60 - 120 deg of rot at the same shift): scored at
    the lattice phase their neighbours along the filament predict, every one comes back, and the map is closer to the
    truth than without."""
    A0, t0 = _series_start(series, 0.3)
    assert _series_errors(series, A0, t0)[2] > 0.29
    A_b, t_b, f_b, f8_b, _ = _series_refine(tmp_path, series, A0, t0)
    A_r, t_r, f_r, f8_r, hel = _series_refine(tmp_path, series, A0, t0, register=True)
    out_b, out_r = _series_errors(series, A_b, t_b)[2], _series_errors(series, A_r, t_r)[2]
    print(f"register: out of register {out_b:.3f} -> {out_r:.3f}, FSC to the truth (shells 3-12) {f_b:.4f} -> "
          f"{f_r:.4f}, (8-16) {f8_b:.4f} -> {f8_r:.4f}; {[h.get('register') for h in hel.history]}")
    assert out_r < 0.005 and out_r < out_b
    assert f_r > f_b and f8_r > f8_b + 0.01
    assert sum(h["register"]["took"] for h in hel.history if h.get("register")) > 0.05 * len(A0)


def test_smoothness_priors_at_low_snr(tmp_path, series_noisy):
    """Low SNR: Gaussian priors centred on the neighbours along the filament (tilt, direction, shift across, lattice
    phase) halve the tilt errors without making the map worse."""
    A0, t0 = _series_start(series_noisy, 0.0)
    A_b, t_b, f_b, _, _ = _series_refine(tmp_path, series_noisy, A0, t0)
    A_s, t_s, f_s, _, _ = _series_refine(tmp_path, series_noisy, A0, t0, smooth=True, sigma_tilt_deg=2.0,
                                         sigma_psi_deg=2.0, sigma_perp_a=2.0, sigma_phase_deg=5.0)
    (tb, pb, _), (ts, ps, _) = _series_errors(series_noisy, A_b, t_b), _series_errors(series_noisy, A_s, t_s)
    print(f"smooth priors: tilt error {tb:.2f} -> {ts:.2f} deg, phase error {pb:.2f} -> {ps:.2f} deg, FSC to the truth "
          f"{f_b:.4f} -> {f_s:.4f}")
    assert ts < 0.7 * tb and f_s > f_b - 0.005


def test_phases_of_cn_filaments_are_modulo_360_over_n():
    """C2: a segment's pose and the pose turned 180 deg about the axis are the same pose, and refinement leaves segments
    on either copy (prior_candidates searches [0, 180)). The neighbours' prediction and the phase prior must not see
    the copy: the mean of neighbours on different copies was +-90 deg off, and an equivalent pose was penalised."""
    rise, twist, n = 5.0, 30.0, 40
    copy = torch.tensor(np.random.default_rng(0).integers(0, 2, n) * 180.0, dtype=torch.float32)
    track = torch.arange(n).float() * 3.0
    rot = -(track / rise) * twist + copy                      # one lattice, every segment on a random copy
    A = ab.euler_to_matrix(rot, torch.full((n,), 90.0), torch.zeros(n))
    t = torch.zeros(n, 2)
    nb = torch.as_tensor(hx.neighbour_table(np.zeros(n, int), track.numpy(), 2))
    fil = torch.zeros(n, dtype=torch.long)
    c = hx.neighbour_centres(A, t, t, nb, track, rise, twist, fil=fil, n_axis=2)
    th = hx.lattice_phase(A, t, rise, twist)
    d = hx._wrap(c["theta_pred"] - th).abs()
    assert c["theta_ok"].all() and float(d.max()) < 1e-2, float(d.max())
    hel = hx.HelicalRefine(rise, twist, sym="C2", sigma_phase_deg=5.0)
    cen = dict(tilt=torch.zeros(n), g=A[:, :2, 2], perp=torch.zeros(n), theta=th, theta_w=torch.ones(n), sym=(rise, twist))
    lp = hx.helical_log_prior((A @ hx._rz(torch.full((n,), 180.0)))[:, None, None], t[:, None, None], t, cen, hel, 1.0)
    assert float(lp.abs().max()) < 1e-2, float(lp.abs().max())
    # C1 stays on the full circle
    lp1 = hx.helical_log_prior((A @ hx._rz(torch.full((n,), 180.0)))[:, None, None], t[:, None, None], t, cen,
                               hx.HelicalRefine(rise, twist, sigma_phase_deg=5.0), 1.0)
    assert float(lp1.abs().min()) > 100


def test_mean_symmetry_keeps_the_twist_on_the_circle():
    r, w = hx.mean_symmetry(((4.0, 179.9), (4.2, -179.9)))
    assert abs(r - 4.1) < 1e-9 and abs(abs(w) - 180.0) < 1e-6, w
    r, w = hx.mean_symmetry(((4.0, -22.0), (4.0, -22.2)))
    assert abs(w + 22.1) < 1e-9, w


def _candidate_trial(tmp_path, seg, rise, twist, seed=9, n_iter=14):
    """One lattice-start refinement of the segments with the given symmetry (no rise / twist search): the row
    jobs._helical_trials records - cFAR of the half maps in the helical FSC mask, the mean segment fit."""
    from celeris import diagnostics as dg
    from celeris import refinecore as rc
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / f"cand{rise:.1f}"), log=lambda *a: None)
    s.load(seg["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    clf = s.clf
    n = clf.N
    g = torch.Generator().manual_seed(seed)
    A0 = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.full((n,), 90.0),
                            torch.as_tensor(seg["prior"], dtype=torch.float32))
    hel = hx.HelicalRefine(rise, twist, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0, psi_range_deg=10.0,
                           perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"], lock_iters=8, lock_res_a=12.0,
                           search=False)
    maps, A, t, z, fscs, res, vols = ab.refine_particles(
        clf, torch.arange(n), A0, torch.zeros(n, 2), [hx.lattice_map(BOX, APIX, 60.0, rise, twist, "C1")],
        n_iter=n_iter, res_start=20.0, half=torch.as_tensor(half_sets(seg["fil"])), box=BOX,
        global_at=tuple(range(1, 11)), global_res=12.0, helical=hel, log=lambda *a: None)
    eo = rc.engine_out()
    _, mask_fsc = hx.helical_masks(BOX, APIX, 60.0, 0.0, 0.5, maps.device)
    d = dg.directional_fsc_3d(vols[0][0].real(), vols[0][1].real(), APIX, mask_fsc, device=maps.device)
    return dict(rise_a=rise, twist_deg=twist, cfar=float(d["cfar"]) if d.get("status", "measured") == "measured"
                else None, fit=float(np.mean(eo.score[eo.used])), resolution_a=float(res[0]))


def test_candidate_choice_between_same_pitch_lattices(tmp_path, polar_segments):
    """Two lattices of one pitch (132 A): the true 22 A / 60 deg (6 subunits per turn) and its order shift 18.857 A /
    51.43 deg (7 per turn), which predicts the same layer-line positions. Each refined from its own lattice start
    (Refine3D helical_candidates' trials); jobs.choose_candidate takes the true one."""
    from celeris.jobs import choose_candidate
    pitch = RISE * 360.0 / TWIST
    wrong_rise = 1.0 / (1.0 / RISE + 1.0 / pitch)
    rows = [_candidate_trial(tmp_path, polar_segments, wrong_rise, 360.0 * wrong_rise / pitch),
            _candidate_trial(tmp_path, polar_segments, RISE, TWIST)]
    print("candidate rows", rows)
    k, _ = choose_candidate(rows)
    assert k == 1, rows
