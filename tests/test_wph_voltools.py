# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""voltools on synthetic maps with known answers (GPU if there is one; ~20 s).

    - flip_hand keeps the centre voxel: a point at +d from the centre along z goes to -d (a plain flip of an even box
      would put it at -d - 1), and flipping twice is the identity;
    - resample: exact Fourier crop / pad keeps the FSC of two maps for every shell below the smaller Nyquist, keeps
      the centre where it was, pad-then-crop is the identity, and an awkward pixel-size ratio is reached exactly;
    - align_maps: a copy turned by a known rotation, shifted and (once) mirrored is put back: rotation within 0.5 deg,
      shift within 0.3 voxel, the hand found, FSC with the original ~1;
    - composite_map: weights sum to one; a consensus with a blurred domain plus a sharp focused map of that domain
      gives a composite closer to the truth in the domain, unchanged elsewhere.

    pytest -q tests/test_wph_voltools.py
"""
import math
import os

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import voltools as vt


def _blobs(b, pts, sig=1.6):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p in pts:
        s = p[3] if len(p) > 3 else sig
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


def _object(b=64, n=40, rad=13.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-rad, rad, 3)
        if np.linalg.norm(p) < rad:
            pts.append(tuple(p) + (rng.uniform(1.2, 2.2),))
    return _blobs(b, pts)


def test_flip_hand_keeps_centre():
    for b in (32, 33):
        v = _blobs(b, [(2.0, -3.0, 5.0)], sig=1.0)
        f = vt.flip_hand(v)
        iz, iy, ix = np.unravel_index(int(f.argmax()), f.shape)
        assert (ix - b // 2, iy - b // 2, iz - b // 2) == (2, -3, -5), (b, ix, iy, iz)
        assert torch.allclose(vt.flip_hand(f), v)
        assert isinstance(vt.flip_hand(v.numpy()), np.ndarray)


def test_resample_keeps_fsc_and_centre():
    b, apix = 64, 1.5
    v = _object(b)
    g = torch.Generator().manual_seed(1)
    h1, h2 = (v + 0.6 * torch.randn(v.shape, generator=g) for _ in range(2))
    f0 = ab.fsc_maps(h1, h2).numpy()
    # crop (coarser pixel, same field of view) and pad (finer): every shell below the smaller Nyquist identical
    for ap2 in (2.4, 1.0):
        r1, a1 = vt.resample(h1, apix, ap2)
        r2, _ = vt.resample(h2, apix, ap2)
        assert abs(a1 - ap2) < 1e-6 and r1.shape[0] == round(b * apix / ap2)
        f1 = ab.fsc_maps(r1.cpu(), r2.cpu()).numpy()
        k = min(len(f0), len(f1)) - 1               # the Nyquist shell of the smaller grid differs (folded / split)
        assert np.abs(f1[:k] - f0[:k]).max() < 1e-4, np.abs(f1[:k] - f0[:k]).max()
    # values and centre kept: a smooth map resampled finer has its peak and values where they were
    s = _blobs(b, [(4.0, -2.0, 6.0)], sig=3.0)
    r, _ = vt.resample(s, apix, apix / 2)
    iz, iy, ix = np.unravel_index(int(r.argmax()), r.shape)
    n2 = r.shape[0]
    assert (ix - n2 // 2, iy - n2 // 2, iz - n2 // 2) == (8, -4, 12)
    assert abs(float(r.max()) - float(s.max())) < 1e-3
    # pad then crop is the identity
    up = vt.fourier_resize(h1, 96)
    assert torch.allclose(vt.fourier_resize(up, b).cpu(), h1, atol=1e-4)
    # an awkward ratio: reached exactly by padding first; the box windowed as asked
    r, a = vt.resample(s, 1.06, 1.31, box_out=50)
    assert r.shape[0] == 50 and abs(a / 1.31 - 1) < 1e-4, a


def _rot(rot, tilt, psi):
    return ab.euler_to_matrix(torch.tensor([rot]), torch.tensor([tilt]), torch.tensor([psi]))[0]


def test_align_maps_recovers_transform():
    b, apix = 64, 2.0
    ref = _object(b, seed=3)
    Rm = _rot(37.0, 71.0, -122.0)
    tm = torch.tensor([3.3, -2.1, 1.7])                     # voxels
    # mov(x) = ref(Rm (x - tm)): the aligner must give aligned(x) = mov(R (x - t)) = ref(x), R = Rm^T, t = -Rm tm
    mov = vt.transform_map(ref, Rm, tm).cpu()
    g = torch.Generator().manual_seed(2)
    mov_noisy = mov + 0.05 * float(mov.std()) * torch.randn(mov.shape, generator=g)
    for flip in (False, True):
        m = vt.flip_hand(mov_noisy) if flip else mov_noisy
        r = vt.align_maps(m, ref, apix, check_hand=True, log=print)
        assert r["flipped"] == flip, r["flipped"]
        if not flip:
            dR = vt.rotation_angle(r["R"].double() @ Rm.double())
            dt = float((r["t_a"] / apix + Rm @ tm).norm())
            print(f"\n[voltools] rotation error {dR:.3f} deg, shift error {dt:.3f} px, score {r['score']:.4f} vs other "
                  f"hand {r['score_other_hand']:.4f}, FSC 0.5 at {r['fsc_0.5_a']} A")
            assert dR < 0.5 and dt < 0.3, (dR, dt)
        cc = float(torch.corrcoef(torch.stack([r["aligned"].cpu().flatten(), ref.flatten()]))[0, 1])
        assert cc > 0.98, cc
        # the FSC with the original is what the noise allows (the noisy copy vs the clean one, no interpolation)
        best = vt.map_fsc(mov_noisy, mov, apix)["fsc_0.5_a"]
        assert r["fsc_0.5_a"] <= 1.1 * best, (r["fsc_0.5_a"], best)
        assert r["score_other_hand"] < r["score_coarse"] - 0.05
        assert r["score"] > 0.98, r["score"]


def test_align_maps_local_and_other_grid():
    """local=True from a small offset; mov on another pixel size and box (resampled onto the reference first)."""
    b, apix = 64, 2.0
    ref = _object(b, seed=5)
    Rm = _rot(4.0, 3.0, -2.0)
    mov = vt.transform_map(ref, Rm, torch.tensor([1.0, 0.5, -0.8])).cpu()
    r = vt.align_maps(mov, ref, apix, local=True)
    assert vt.rotation_angle(r["R"].double() @ Rm.double()) < 0.5
    mov2, a2 = vt.resample(mov, apix, 1.6, 90)
    r2 = vt.align_maps(mov2.cpu(), ref, apix, apix_mov=a2, check_hand=False)
    assert vt.rotation_angle(r2["R"].double() @ Rm.double()) < 0.5


def test_align_maps_local_in_off_centre_mask():
    """local=True with a mask on one domain away from the centre (a focused map against its consensus): the domain's
    turn about its own centre is recovered (rotations about the mask's centre)."""
    b, apix = 64, 2.0
    rng = np.random.default_rng(6)
    dom_a = [tuple(rng.uniform(-7, 7, 3) + [-8, 0, 0]) + (1.4,) for _ in range(30)]
    dom_b = [tuple(rng.uniform(-5, 5, 3) + [13, 2, 0]) + (1.3,) for _ in range(16)]
    ref = _blobs(b, dom_a + dom_b)
    cb = torch.tensor([13.0, 2.0, 0.0])
    Rb = _rot(2.0, 3.0, -2.5)
    # mov: domain A as it is, domain B turned by Rb about its centre: B_mov(x) = B(Rb (x - cb) + cb)
    mov = _blobs(b, dom_a) + vt.transform_map(_blobs(b, dom_b), Rb, cb - Rb.T @ cb).cpu()
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    d = torch.sqrt((x - 13) ** 2 + (y - 2) ** 2 + z ** 2)
    mask = 0.5 + 0.5 * torch.cos(math.pi * ((d - 9) / 3).clamp(0, 1))
    r = vt.align_maps(mov, ref, apix, mask=mask, local=True, log=print)
    dR = vt.rotation_angle(r["R"].double() @ Rb.double())
    m = mask > 0.5
    cc = float(torch.corrcoef(torch.stack([r["aligned"].cpu()[m], ref[m]]))[0, 1])
    print(f"\n[voltools] masked local: rotation error {dR:.3f} deg, cc in the mask {cc:.4f}")
    assert dR < 0.3 and cc > 0.995, (dR, cc)


def _find_part(obj, ref, p, apix, hands=(False, True), o=(0.0, 0.0, 0.0), noise=0.0, **kw):
    """align_maps of obj (turned, moved by o and mirrored for each hand, with noise) onto ref, where obj sits at p
    (voxels): R, t and the hand recovered."""
    Rm = _rot(-63.0, 112.0, 151.0)
    o = torch.tensor(o)
    for flip in hands:
        mov = vt.transform_map(obj, Rm, o).cpu()                 # mov(x) = obj(Rm (x - o))
        mov += noise * float(mov.std()) * torch.randn(mov.shape, generator=torch.Generator().manual_seed(9))
        r = vt.align_maps(vt.flip_hand(mov) if flip else mov, ref, apix, check_hand=True, log=print, **kw)
        # aligned(x) = mov(R (x - t)) = obj(x - p): R = Rm^T, t = p - Rm o
        dR = vt.rotation_angle(r["R"].double() @ Rm.double())
        dt = float((r["t_a"] / apix - (p - Rm @ o)).norm())
        print(f"[voltools] hand {'mirrored' if flip else 'kept'}: rotation error {dR:.2f} deg, shift error "
              f"{dt:.2f} px, flipped {r['flipped']}, search scores {r['score_coarse']:.3f} / other hand {r['score_other_hand']:.3f}")
        assert r["flipped"] == flip and dR < 0.5 and dt < 0.3, (flip, r["flipped"], dR, dt)
        assert r["score_other_hand"] < r["score_coarse"] - 0.05


def test_align_maps_part_off_centre_in_crowded_map():
    """A map of one object (a model map, say) found in a crowded reference where it sits off-centre among others: the
    reference's centre of mass is far from the object, so the global search has to search translations too (with the
    centres of mass matched: the wrong hand, 142 deg and 36 voxels off)."""
    b, apix = 64, 2.0
    obj = _object(b, n=30, rad=9.0, seed=7)
    p = torch.tensor([14.0, 11.0, -9.0])                    # the object in the reference (voxels, x y z)
    ref = vt.transform_map(obj, torch.eye(3), p).cpu()
    for seed, q in ((8, (-12.0, -12.0, 10.0)), (9, (-15.0, 12.0, -8.0)), (10, (8.0, -15.0, -14.0)),
                    (11, (-4.0, 2.0, 16.0))):
        ref += vt.transform_map(_object(b, n=30, rad=9.0, seed=seed), _rot(17.0 * seed, 40.0, 0.0),
                                torch.tensor(q)).cpu()
    g = torch.Generator().manual_seed(3)
    ref += 0.05 * float(ref.std()) * torch.randn(ref.shape, generator=g)
    print(f"\n[voltools] reference centre of mass {(vt._com(ref).cpu() - p).norm():.1f} voxels from the object")
    _find_part(obj, ref, p, apix)
    _find_part(obj, ref, p, apix, hands=(False,), o=(9.0, -7.0, 5.0), noise=0.3)   # mov off-centre and noisy
    _find_part(obj, ref, p, apix, hands=(False,), max_shift_a=2.0 * 30)     # within 30 voxels of the centre of mass
    with pytest.raises(ValueError):
        vt.align_maps(obj, ref, apix, max_shift_a=-1.0)


def test_align_maps_part_beside_brighter_decoy():
    """The object beside a three times brighter object of another shape: a correlation not normalised under the moving
    map's footprint prefers the bright one (a plain cross-correlation over the box: 169 deg and 33 voxels off)."""
    b, apix = 64, 2.0
    obj = _object(b, n=30, rad=9.0, seed=7)
    p = torch.tensor([-13.0, 9.0, 7.0])
    ref = vt.transform_map(obj, torch.eye(3), p).cpu()
    ref += 3.0 * vt.transform_map(_object(b, n=30, rad=9.0, seed=21), _rot(40.0, 70.0, 10.0),
                                  torch.tensor([12.0, -10.0, -8.0])).cpu()
    g = torch.Generator().manual_seed(4)
    ref += 0.05 * float(ref.std()) * torch.randn(ref.shape, generator=g)
    _find_part(obj, ref, p, apix)


def test_align_maps_part_near_box_face():
    """The object close to a box face (its density 2 voxels from it), the others elsewhere: found where it is, not
    wrapped round to the other side (a plain cross-correlation over the unpadded box: 133 deg and 30 voxels off)."""
    b, apix = 64, 2.0
    obj = _object(b, n=24, rad=7.0, seed=12)
    p = torch.tensor([21.0, -6.0, 4.0])
    ref = vt.transform_map(obj, torch.eye(3), p).cpu()
    for seed, q in ((13, (-14.0, 10.0, -8.0)), (14, (-6.0, -15.0, 12.0)), (15, (-16.0, -4.0, 14.0))):
        ref += vt.transform_map(_object(b, n=24, rad=7.0, seed=seed), _rot(23.0 * seed, 60.0, 0.0),
                                torch.tensor(q)).cpu()
    g = torch.Generator().manual_seed(5)
    ref += 0.05 * float(ref.std()) * torch.randn(ref.shape, generator=g)
    _find_part(obj, ref, p, apix)


def test_composite_map():
    b, apix = 64, 2.0
    rng = np.random.default_rng(4)
    dom_a = [tuple(rng.uniform(-6, 6, 3) + [-9, 0, 0]) + (1.3,) for _ in range(18)]
    dom_b = [tuple(rng.uniform(-5, 5, 3) + [11, 0, 0]) + (1.3,) for _ in range(12)]
    truth = _blobs(b, dom_a + dom_b)
    vb = _blobs(b, dom_b)
    # the consensus: B averaged over turns about a hinge (z axis through x = 2 voxels), as a refinement blurs it
    hinge = torch.tensor([2.0, 0.0, 0.0])
    blur_b = sum(vt.transform_map(vb, ab.rotz(torch.tensor([a]))[0], hinge - ab.rotz(torch.tensor([a]))[0].T @ hinge).cpu()
                 for a in (-12.0, -6.0, 0.0, 6.0, 12.0)) / 5
    cons = _blobs(b, dom_a) + blur_b
    local_b = truth.clone()                                    # the focused map: B sharp (A anything)
    local_b += 0.3 * torch.randn(local_b.shape, generator=torch.Generator().manual_seed(0)) * (
        torch.arange(b)[None, None, :] < b // 2)               # noise on A's side only, outside B's mask
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    d = torch.sqrt((x - 11) ** 2 + y ** 2 + z ** 2)
    mask_b = 0.5 + 0.5 * torch.cos(math.pi * ((d - 9) / 4).clamp(0, 1))
    w0, ws = vt.composite_weights([mask_b, 0.5 * mask_b])
    assert torch.allclose(w0 + ws[0] + ws[1], torch.ones_like(w0).to(w0.device))
    out = vt.composite_map(cons, [local_b * 1.7], [mask_b], apix, match_scale=True)
    comp = out["map"].cpu()
    assert abs(out["scales"][0] * 1.7 - 1) < 0.02, out["scales"]
    inb, outb = mask_b > 0.99, mask_b == 0
    err = lambda v, m: float(((v - truth)[m] ** 2).mean() / (truth[m] ** 2).mean())
    print(f"\n[voltools] composite: error in B {err(comp, inb):.4f} (consensus {err(cons, inb):.4f}); outside "
          f"{err(comp, outb):.5f} (consensus {err(cons, outb):.5f})")
    assert err(comp, inb) < 0.1 * err(cons, inb) and err(cons, inb) > 0.03
    assert torch.allclose(comp[outb], cons[outb], atol=1e-5)
    # halves: same weights
    h = vt.composite_map(cons, [local_b], [mask_b], apix, consensus_halves=(cons, cons),
                         local_halves=[(local_b, local_b)], match_scale=False)
    assert torch.allclose(h["half1"], h["map"])


@pytest.mark.skipif(not os.environ.get("CELERIS_NET_TESTS"), reason="downloads from the EMDB (CELERIS_NET_TESTS=1)")
def test_fetch_emdb(tmp_path):
    """EMD-1003 (7 MB): the map arrives as a valid MRC; an entry that does not exist is a clear error."""
    r = vt.fetch_emdb("EMD-1003", str(tmp_path), log=print)
    assert r["files"]["emd_1003.mrc"]["shape"] == [125, 125, 125] and abs(r["files"]["emd_1003.mrc"]["apix"] - 2.93) < 0.01
    assert sorted(os.listdir(tmp_path)) == ["emd_1003.mrc"]
    with pytest.raises(ValueError):
        vt.fetch_emdb("99999999", str(tmp_path), halves=False)
