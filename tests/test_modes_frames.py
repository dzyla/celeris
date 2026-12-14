# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D's rows and frames (modes.Posed) on simulated particles (tests/test_modes.py's simulator; GPU, or
CELERIS_DEVICE=cpu): (a) the region's frame - the same particles solved with the shifts of a re-centring Subtract's
frame (t + (A c)_xy, subtract.RecentredFrame) give the consensus solve's mean and modes moved by -c, so a LocalRefine's
region analysed in its own box is the same variability; (b) symmetry-expanded rows - rows that share an image (idx =
each row's image, a SymExpand job's copies) solve exactly as the same images stored once per row.

Measured (RTX 5090): (a) mean cc 0.997, mode 1 |cc| 0.995 after the move, |r(z1, u)| 0.97; (b) identical to 1e-5."""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import modes as md
from celeris.subtract import RecentredFrame, _roll_crop

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

from test_modes import APIX, _simulate  # noqa: E402


def _cc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def test_region_frame_moves_the_maps():
    n = 2000
    u = torch.rand(n, generator=torch.Generator().manual_seed(3)) * 2 - 1
    clf, A, t = _simulate(u, seed=5)
    kw = dict(n_comp=2, filter_res_a=12.0, n_iter=8, log=lambda *a: None, seed=0)
    r0 = md.solve(clf, torch.arange(n), A, t, **kw)
    # the frame of a region centred 8 voxels (32 A) along x and -4 along y off the box centre (the domain's side)
    rf = RecentredFrame([8 * APIX, -4 * APIX, 0.0], r0["apix"], r0["b"])
    r1 = md.solve(clf, torch.arange(n), A, rf.shifts(A, t), mask=_roll_crop(r0["mask"].cpu(), rf.c_vox, r0["b"]), **kw)
    moved = _roll_crop(r0["mean"].cpu(), rf.c_vox, r0["b"])
    c_mean = _cc(moved, r1["mean"].cpu())
    c_mode = abs(_cc(_roll_crop(r0["basis"][0].cpu(), rf.c_vox, r0["b"]), r1["basis"][0].cpu()))
    r_u = abs(np.corrcoef(r1["z"][:, 0].numpy(), u.numpy())[0, 1])
    print(f"region frame: mean cc {c_mean:.4f}, mode 1 |cc| {c_mode:.4f}, |r(z1, u)| {r_u:.3f}")
    assert c_mean > 0.98 and c_mode > 0.9 and r_u > 0.9, (c_mean, c_mode, r_u)
    # the wrong sign (t - (A c)_xy) does not line up
    r2 = md.solve(clf, torch.arange(n), A, t - (A @ rf.c_xyz)[:, :2], **kw)
    assert _cc(moved, r2["mean"].cpu()) < c_mean - 0.2


def test_rows_sharing_images():
    n = 800
    u = torch.rand(n, generator=torch.Generator().manual_seed(4)) * 2 - 1
    clf, A, t = _simulate(u, seed=6)
    img = np.repeat(np.arange(n), 2)                 # every image twice (two symmetry copies), its pose and a turn
    Rz = torch.tensor([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])
    A2 = torch.stack([A, A @ Rz], 1).reshape(-1, 3, 3)
    t2 = t[torch.as_tensor(img)]
    kw = dict(n_comp=2, filter_res_a=12.0, n_iter=4, log=lambda *a: None, seed=0)
    ra = md.solve(clf, torch.as_tensor(img), A2, t2, **kw)
    fetch = clf._fetch
    clf2 = type(clf)(**vars(clf))
    clf2.N, clf2.ctf_p = 2 * n, clf.ctf_p[torch.as_tensor(img)]
    clf2._fetch = lambda j, dv, b: fetch(torch.as_tensor(img)[j.cpu()].to(j.device), dv, b)
    rb = md.solve(clf2, torch.arange(2 * n), A2, t2, **kw)
    assert torch.allclose(ra["mean"], rb["mean"], atol=1e-5 * float(ra["mean"].abs().max()))
    assert np.allclose(ra["z"].numpy(), rb["z"].numpy(), atol=1e-4)
    h = md.row_halves(type("P", (), dict(half=None, img=img, n=len(img)))())
    assert (h[0::2] == h[1::2]).all() and 0.4 < h.mean() < 0.6       # a particle's copies in one half set
    rh = md.half_solves(clf, A2, t2, h, ra["mask"], kw, idx=torch.as_tensor(img))
    assert len(rh) == 2
