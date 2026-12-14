# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D classes turned one way (orient2d, Class2D one_way, the class gallery's "one way" view)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from celeris import gpu
from celeris.engine import rot_grid
from celeris.jobs import turn_classes
from celeris.orient2d import axis_angle, class_angles, rotate

BOX = 64


def _rod(thick_end: float = 1.6):
    """A rod along x, thicker at +x (a polar filament segment)."""
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    w = 3.0 + (x.clamp(-20, 20) + 20) / 40 * thick_end * 3
    return (torch.exp(-y ** 2 / (2 * w ** 2)) * (x.abs() < 24)).numpy()


def _turn(img, deg):
    return F.grid_sample(torch.as_tensor(img)[None, None], rot_grid(torch.tensor([float(deg)]), BOX, BOX),
                         align_corners=False)[0, 0].numpy()


def test_filament_classes_one_way():
    """Rods at any angle (either way round) come out horizontal and all pointing the same way as the largest."""
    rod = _rod()
    angles = [0, 17, 95, 180 + 30, -60, 140]
    imgs = np.stack([_turn(rod, a) for a in angles])
    pops = np.array([10, 50, 5, 5, 5, 5])            # the largest is the 17 deg one
    turned = rotate(imgs, class_angles(imgs, pops))
    for t in turned:
        d = axis_angle(t)
        assert min(d, 180 - d) < 2.5, d
    # one direction: every turned rod correlates with the largest one better than with its 180-degree copy
    ref = turned[1]
    for t in turned:
        assert (t * ref).sum() > (np.rot90(t, 2) * ref).sum()


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_turned_classes_keep_the_particle_model(tmp_path):
    """Class2D one_way: classes rotated by a, psi by -a. A particle is still shift(rot_psi(class)) with the new psi and
    the new class: checked on a real classification of rotated synthetic shapes."""
    import mrcfile
    from celeris.session import Session
    g = torch.Generator().manual_seed(3)
    bases = [_rod(), _turn(_rod(0.5), 90) + 0.6 * np.roll(_rod(0.2), 12, axis=0)]
    imgs, clean = [], []
    for b in bases:
        psi = torch.rand(400, generator=g) * 360
        rot = F.grid_sample(torch.as_tensor(b)[None, None].expand(400, 1, BOX, BOX), rot_grid(psi, BOX, BOX),
                            align_corners=False)[:, 0]
        clean.append(rot)
        imgs.append(rot + 0.8 * torch.randn(rot.shape, generator=g))
    data = torch.cat(imgs).numpy().astype(np.float32)
    clean = torch.cat(clean).numpy()
    path = tmp_path / "rods.mrcs"
    with mrcfile.new(str(path)) as m:
        m.set_data(data)
        m.voxel_size = 4.0
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(str(path), diameter=200, max_res=12, gpus="0")
    s.classify("c", K=2, n_iter=10)
    r = s.results["c"]
    before, imgs0 = r.psi.copy(), r.images.copy()
    turn = turn_classes(r)
    assert np.abs(turn).max() > 1                    # the shapes really were turned

    def fit(psi, images=None):                        # model particle = rot_psi(class), vs the noise-free particle
        images = r.images if images is None else images
        cc = []
        for i in range(0, len(clean), 37):
            k = int(r.labels[i])
            p = F.grid_sample(torch.as_tensor(images[k], dtype=torch.float32)[None, None],
                              rot_grid(torch.tensor([float(psi[i])]), images.shape[-1], images.shape[-1]),
                              align_corners=False)[0, 0].numpy()
            p = F.interpolate(torch.as_tensor(p)[None, None], size=(BOX, BOX), mode="bilinear")[0, 0].numpy()
            a, b = p - p.mean(), clean[r.idx[i]] - clean[r.idx[i]].mean()
            cc.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        return float(np.median(cc))
    same, old, mixed = fit(r.psi), fit(before, imgs0), fit(before)
    assert abs(same - old) < 0.03, (same, old)       # new classes with new psi: the particles, as before turning
    assert mixed < same - 0.2, (mixed, same)         # new classes with the old psi: not
