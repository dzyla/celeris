# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The HeteroRefine search scale on fixed synthetic CPU projections."""

import pytest


@pytest.mark.parametrize("fit", ["first_reference", "class_members"])
def test_no_pose_scale_fits_the_full_search_band(monkeypatch, fit):
    import math
    from types import SimpleNamespace

    import torch

    from celeris import abinitio as ab, engine, jobs_hetero as hetero

    b, n = 20, 24
    dev = torch.device("cpu")
    phase = 2 * math.pi * torch.arange(b) / b
    vol = (8 + phase.cos() + (7 * phase).cos()).expand(b, b, b).contiguous()
    ref = ab.Volume(b, dev)
    ref.set_real(vol)
    projection = ref.project(torch.eye(3)[None])[0]
    image = torch.zeros_like(projection)
    image[0, 0] = 5 * projection[0, 0]
    image[0, 1] = 0.25 * projection[0, 1]
    image[0, 7] = 3.05 * projection[0, 7]
    clf = SimpleNamespace(dev=dev, box_a=64.0, p=SimpleNamespace(diameter_a=30), ctf_p=torch.zeros(n), optics=None,
                          _fetch=lambda idx, _dev, _b: image.expand(len(idx), -1, -1))

    def fixed_poses(clf, idx, orientations, offsets, refs, half, res_a, step, **kwargs):
        return torch.eye(3).expand(len(idx), 3, 3), torch.ones(len(idx)), None, offsets

    monkeypatch.setattr(ab, "global_search", fixed_poses)
    monkeypatch.setattr(engine, "ctf_2d", lambda p, optics, fy, fx, box: torch.ones(len(p), len(fy), len(fx)))
    idx, shifts = torch.arange(n), torch.zeros(n, 2)
    if fit == "first_reference":
        scale = hetero.scale_without_poses(clf, idx, shifts, vol, b, 8.0, shifts[:1])
    else:
        scale, = hetero.scales_by_members(clf, idx, shifts, [vol], [None], b, 8.0, shifts[:1])
    # At 8 A the fit includes shells 1 and 7 with equal power and excludes DC.
    assert scale == pytest.approx(1.65, abs=1e-5)
