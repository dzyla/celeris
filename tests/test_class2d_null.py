# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The noise null of a 2D classification (Classifier2D.noise_null, jobs.class_noise_null): pure noise classified into
classes is flagged (every class near the null) while three shapes under noise are not, and the null pass leaves the
run as it was (CPU, ~1 min).

    CELERIS_DEVICE=cpu pytest -q tests/test_class2d_null.py
"""
import mrcfile
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from celeris import gpu
from celeris.engine import rot_grid
from celeris.jobs import NOISE_NULL_NATS, class_noise_null
from celeris.session import Session

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N_PER, NOISE = 48, 5.0, 200, 2.0
SHAPES = [[(-6, 0, 2.5, 1.0), (0, 0, 2.5, 1.0), (6, 0, 2.5, 1.0), (6, 6, 2.5, 1.0)],
          [(-7, -5, 2.5, 1.0), (0, -5, 2.5, 1.0), (7, -5, 2.5, 1.0), (0, 3, 3, 1.2)],
          [(-5, 5, 4, 1.3), (5, 5, 2.5, 0.8), (0, -6, 2, 1.0)]]


def _stack(path, signal: bool):
    g = torch.Generator().manual_seed(3)
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    imgs = []
    for spec in SHAPES:
        base = sum(a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2)) for cx, cy, s, a in spec)
        psi = torch.rand(N_PER, generator=g) * 360
        rot = F.grid_sample(base[None, None].expand(N_PER, 1, BOX, BOX), rot_grid(psi, BOX, BOX),
                            align_corners=False)[:, 0]
        imgs.append((rot if signal else 0 * rot) + NOISE * torch.randn(rot.shape, generator=g))
    with mrcfile.new(str(path)) as m:
        m.set_data(torch.cat(imgs).numpy().astype(np.float32))
        m.voxel_size = APIX
    return str(path)


def _classify(tmp_path, signal):
    s = Session(str(tmp_path / ("sig" if signal else "noise")), log=lambda *a: None)
    s.load(_stack(tmp_path / f"{signal}.mrcs", signal), diameter=160, max_res=15, gpus="0", n_iter=8,
           polarity=1)                          # as stored (the noise-only stack has no contrast to decide)
    s.classify("2d", K=3, seeds=1)
    return s


@pytest.mark.parametrize("signal", [True, False])
def test_noise_null_flags_classes_of_noise_only(tmp_path, signal):
    s = _classify(tmp_path, signal)
    c, r = s.clf, s.results["2d"]
    before = (c.class_res.clone(), c.cls.clone(), c.psi.clone(), c.classes.clone(), len(c.history))
    out = class_noise_null(c, r, log=lambda *a: None)
    assert out is not None
    # the run is as it was
    assert torch.equal(before[0], c.class_res) and torch.equal(before[1], c.cls) and torch.equal(before[2], c.psi)
    assert torch.equal(before[3], c.classes) and before[4] == len(c.history)
    scored = [v for v in out["per_class"] if v is not None]
    print(signal, out)
    if signal:
        assert not out["all_near"] and min(scored) >= NOISE_NULL_NATS, out
        assert out["share_above"] > 0.85
    else:
        assert out["all_near"] and max(scored) < NOISE_NULL_NATS, out
        assert out["share_above"] < 0.75
