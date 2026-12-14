# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch's map.mrc from a deposited map whose box is not a cube (EMD-21920 is 188 x 188 x 166): the map is put
on a cube of its largest side first (jobs.cube_map, centred as the search's template), masked there, the omitted sphere
left out there, and the job says so - instead of failing after the whole search (CPU)."""
import numpy as np
import torch

from celeris import jobs, tm2d


def _blob(shape, at=(0, 0, 0), s2=18.0):
    z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    return np.exp(-((x - at[2]) ** 2 + (y - at[1]) ** 2 + (z - at[0]) ** 2) / s2).astype(np.float32)


def test_masked_input_puts_a_non_cubic_box_on_a_cube():
    vol = _blob((40, 48, 48)) + np.random.default_rng(0).normal(0, 0.01, (40, 48, 48)).astype(np.float32)
    notes = []
    out = tm2d._masked_input(vol, 1.0, tm2d.TemplateMatchSettings(), 20.0, log=lambda *a: None, notes=notes)
    assert out.shape == (48, 48, 48)
    assert np.unravel_index(np.argmax(out), out.shape) == (24, 24, 24)        # centred as the template is
    cube = jobs.cube_map(torch.as_tensor(vol)).numpy()
    assert not np.allclose(out, cube)                                          # masked
    assert any("not a cube" in n and "48 x 48 x 40" in n for n in notes), notes


def test_omit_sphere_on_a_non_cubic_box():
    """With omit_sphere (the baited reconstruction) the omitted region is left out of the cube's map, no shape error."""
    vol = _blob((40, 48, 48)) + _blob((40, 48, 48), at=(0, 0, 8), s2=4.0)
    s = tm2d.TemplateMatchSettings(omit_sphere=(8.0, 0.0, 0.0, 4.0))            # x, y, z (A from the centre), radius
    out = tm2d._masked_input(vol, 1.0, s, 30.0, log=lambda *a: None, notes=[])
    assert out.shape == (48, 48, 48)
    full = tm2d._masked_input(vol, 1.0, tm2d.TemplateMatchSettings(), 30.0, log=lambda *a: None, notes=[])
    assert out[24, 24, 32] < 0.2 * full[24, 24, 32]                            # the sphere at x + 8 is gone
    assert abs(out[24, 24, 24] - full[24, 24, 24]) < 1e-3 * abs(full[24, 24, 24])


def test_map_to_box_centres_each_axis_of_a_non_cubic_map():
    """map_to_box (the search's template) cut every axis about the first axis's centre: a 40 x 48 x 48 map's y / x
    centre came out 4 voxels off; now each axis about its own."""
    v = jobs.map_to_box(_blob((40, 48, 48)), 1.0, 56, 1.0).numpy()
    assert np.unravel_index(np.argmax(v), v.shape) == (28, 28, 28)


def test_masked_input_still_masks_a_cube():
    vol = _blob((48, 48, 48)) + np.random.default_rng(0).normal(0, 0.01, (48, 48, 48)).astype(np.float32)
    notes = []
    out = tm2d._masked_input(vol, 1.0, tm2d.TemplateMatchSettings(), 20.0, log=lambda *a: None, notes=notes)
    assert out.shape == vol.shape and notes == []
    assert abs(out[0, 0, 0]) < abs(vol[0, 0, 0]) + 1e-6 and not np.allclose(out, vol)


def test_cube_map_pads_with_the_edge_value():
    """As importmap._cube and voltools._read: the solvent level continues, no step at the old box faces."""
    v = torch.full((4, 6, 6), 2.5)
    c = jobs.cube_map(v)
    assert c.shape == (6, 6, 6) and torch.allclose(c, torch.full((6, 6, 6), 2.5))
