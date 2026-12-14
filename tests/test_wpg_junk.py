# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D options off by default. Junk decoy classes (Params.junk_classes): the last classes become rotationally symmetric,
low-passed blobs centred on the box (CPU, instant); a run with decoys on synthetic data keeps the real classes (GPU,
~20 s). ctf_intact_first_peak: the CTF is 1 up to its first peak and unchanged beyond (CPU)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris.engine import Classifier2D, Params


def test_decoys_rotational_average_centred():
    b, box_a = 64, 128.0
    y, x = np.mgrid[:b, :b] - b // 2
    img = np.exp(-((x - 6) ** 2 + y ** 2) / (2 * 3.0 ** 2)) + np.exp(-(x ** 2 + (y + 8) ** 2) / (2 * 2.0 ** 2))
    ft = torch.fft.rfft2(torch.as_tensor(np.stack([img, img]), dtype=torch.float32), norm="forward")
    stub = SimpleNamespace(p=Params(n_classes=2, junk_classes=1, junk_res_a=10.0), dev=torch.device("cpu"), box_a=box_a)
    out = Classifier2D._decoys(stub, ft.to(torch.complex64), b)
    a = torch.fft.irfft2(out, s=(b, b), norm="forward").numpy()
    assert np.allclose(a[0], img, atol=1e-5)                        # real classes untouched
    d = a[1]
    r = np.hypot(x, y)
    for rad in (4, 8, 12):                                          # rotationally symmetric about the box centre
        ring = d[(r > rad - 0.5) & (r < rad + 0.5)]
        assert ring.std() < 0.05 * max(abs(d).max(), 1e-9) + 1e-6, rad
    assert np.isclose(d.sum(), img.sum(), rtol=1e-3)                # same mass (the DC term is kept)
    assert abs(np.unravel_index(np.argmax(d), d.shape)[0] - b // 2) <= 1 or d[b // 2, b // 2] > 0.5 * d.max()


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_junk_classes_run(tmp_path):
    """Two asymmetric shapes and structureless blobs (test_engine's synthetic stack): with 2 decoys among K = 4 the
    shapes are still separated and the blobs go to the decoys (classes 3, 4), not into the shapes' classes."""
    import mrcfile
    import torch.nn.functional as F
    from celeris.engine import rot_grid
    from celeris.session import Session
    box, apix, n_per = 64, 4.0, 800
    g = torch.Generator().manual_seed(1)
    r = torch.arange(box, dtype=torch.float32) - box // 2
    y, x = torch.meshgrid(r, r, indexing="ij")

    def blobs(spec):
        return sum(a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2)) for cx, cy, s, a in spec)
    shapes = [blobs([(-8, 0, 3, 1.0), (0, 0, 3, 1.0), (8, 0, 3, 1.0), (8, 8, 3, 1.0)]),
              blobs([(-9, -6, 3, 1.0), (0, -6, 3, 1.0), (9, -6, 3, 1.0), (0, 4, 4, 1.2)]),
              blobs([(0, 0, 7, 1.6)])]                                      # junk: a round blob, no orientation
    imgs, labels = [], []
    for k, base in enumerate(shapes):
        psi = torch.rand(n_per, generator=g) * 360
        rot = F.grid_sample(base[None, None].expand(n_per, 1, box, box), rot_grid(psi, box, box), align_corners=False)[:, 0]
        imgs.append(rot + 1.2 * torch.randn(rot.shape, generator=g))
        labels.append(np.full(n_per, k))
    data = torch.cat(imgs).numpy().astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(data))
    path = str(tmp_path / "synthetic.mrcs")
    with mrcfile.new(path) as m:
        m.set_data(data[perm])
        m.voxel_size = apix
    truth = np.concatenate(labels)[perm]
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(path, diameter=200, max_res=12, gpus="0")
    s.classify("j", K=4, junk_classes=2)
    lab = s.results["j"].labels
    views = [np.bincount(lab[truth == t], minlength=4).argmax() for t in (0, 1)]
    assert sorted(views) == [0, 1], views
    for t in (0, 1):
        assert np.mean(lab[truth == t] == views[t]) > 0.9
    assert np.mean(lab[truth == 2] >= 2) > 0.8, np.bincount(lab[truth == 2], minlength=4)
    dec = s.results["j"].images[2:]
    rr = np.hypot(*np.mgrid[:dec.shape[-1], :dec.shape[-1]] - dec.shape[-1] // 2)
    ring = dec[:, (rr > 5.5) & (rr < 6.5)]
    assert (ring.std(1) < 0.05 * np.abs(dec).max((1, 2)) + 1e-6).all()     # the decoys stay round


def test_ctf_intact_first_peak():
    from celeris.engine import Optics, ctf_2d
    b, box_a = 128, 256.0
    fy = torch.fft.fftfreq(b, d=1.0 / b)
    fx = torch.arange(b // 2 + 1, dtype=torch.float32)
    p = torch.tensor([[15000.0, 14000.0, 30.0, 0.0, 0.0, 1.0]])
    o = Optics(300.0, 2.7, 0.1)
    c0, c1 = ctf_2d(p, o, fy, fx, box_a)[0], ctf_2d(p, o, fy, fx, box_a, intact_first_peak=True)[0]
    s = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / box_a
    low, high = s < 1 / 60.0, s > 1 / 20.0                    # first peak of 1.45 um at 300 kV: ~1/33 A
    assert torch.allclose(c1[low], torch.ones_like(c1[low])) and c0[low].min() < 0.5
    assert torch.equal(c1[high], c0[high])
    assert (c1 >= c0 - 1e-6).all()                            # only raised, up to the first maximum
