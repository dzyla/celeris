# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The frame of a mask's working grid. masking._resize is an origin-preserving Fourier crop: working voxel j holds the map
at j x n / nb map voxels (voxel 0 stays where it is). A mask built there and brought back to the map's grid has to read
it in that frame, or every mask lands 0.5 (n / nb - 1) map voxels off along x, y and z (F.interpolate's
align_corners=False reads working voxel j at (j + 0.5) n / nb - 0.5). These tests put a blob at a known voxel and ask
for the mask's centroid there, for auto_mask, make_mask, the labels, the downsampling direction (values_on_grid, the
cut check's grid) and the user's regions / markers (A from the map's corner, voxel i at i x pixel size).

    CELERIS_DEVICE=cpu pytest -q tests/test_mask_frame.py
"""
import numpy as np
import pytest
import torch

from celeris import masking as mk


def _blob(n, c_vox, sigma_vox):
    r = torch.arange(n, dtype=torch.float32)
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    cx, cy, cz = c_vox
    return torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * sigma_vox ** 2))


def _centroid(m):
    m = torch.as_tensor(m, dtype=torch.float64)
    n = m.shape[0]
    r = torch.arange(n, dtype=torch.float64)
    s = m.sum()
    return np.array([float((m.sum((0, 1)) * r).sum() / s), float((m.sum((0, 2)) * r).sum() / s),
                     float((m.sum((1, 2)) * r).sum() / s)])       # x, y, z (voxels)


# (box, A/px, low-pass A, blob centre (x, y, z) in voxels): even and odd boxes, n / nb from 2.8 to 5.3
CASES = [(128, 1.0, 16.0, (60.0, 60.0, 60.0)),         # the reported case: nb 32, n / nb 4
         (128, 1.0, 16.0, (57.3, 66.6, 61.1)),
         (135, 1.0, 12.0, (63.0, 71.4, 66.2)),         # odd box, nb 46
         (200, 1.2, 15.0, (91.7, 104.2, 99.5)),        # nb 64
         (161, 0.85, 18.0, (75.5, 85.25, 80.0))]       # odd box, nb 32


@pytest.mark.parametrize("n,apix,lp,c", CASES)
def test_auto_mask_centroid_is_the_blobs(n, apix, lp, c):
    v = _blob(n, c, 8.0 / apix)
    nb, _ = mk._grid(n, apix, lp)
    assert nb < n
    m = mk.auto_mask(v, apix, lowpass_a=lp, k_sigma=3.0, min_frac=0.2)
    off = _centroid(m) - np.asarray(c)
    # the old frame: +0.5 (n / nb - 1) voxels on every axis (1.5 voxels at n / nb 4). What is left is the binary core's
    # sampling on the working grid (a blob between working voxels: up to ~0.1 working voxel), 0 on a working voxel.
    assert np.abs(off).max() < 0.12 * n / nb, (off, 0.5 * (n / nb - 1))


@pytest.mark.parametrize("n,apix,lp,c", CASES)
def test_make_mask_centroid_and_labels(n, apix, lp, c):
    v = _blob(n, c, 8.0 / apix)
    m, info, lab = mk.make_mask(v, apix, lowpass_a=lp, threshold=0.2 * float(mk._lowpass(
        mk._resize(v, mk._grid(n, apix, lp)[0]), mk._grid(n, apix, lp)[1], lp).max()), n_segments=1)
    nb = info["working_grid"]
    assert np.abs(_centroid(m) - np.asarray(c)).max() < 0.12 * n / nb
    assert lab is not None
    assert np.abs(_centroid(lab > 0) - np.asarray(c)).max() < 0.2 * n / nb     # nearest working voxel: coarser


def test_upsampled_working_map_matches_the_map():
    """A smooth map Fourier-cropped to the working grid and brought back is the map again (to trilinear accuracy), not
    a shifted copy."""
    n, nb = 128, 32
    v = _blob(n, (50.0, 70.0, 64.0), 10.0)
    back = mk.regrid(mk._resize(v, nb), n)
    assert np.abs(_centroid(back) - _centroid(v)).max() < 0.05
    assert float((back - v).abs().max()) < 0.07 * float(v.max())       # trilinear across 4-voxel steps


def test_downsampled_values_sit_where_the_crop_puts_them():
    """values_on_grid (local resolution onto the working grid) and the cut check's mask grid read map voxel j x n / nb,
    as _resize does."""
    n, nb = 128, 32
    v = _blob(n, (50.0, 70.0, 64.0), 10.0)
    crop = mk._resize(v, nb)
    on = torch.as_tensor(mk.values_on_grid(v.numpy(), nb))
    assert np.abs(_centroid(on) - _centroid(crop)).max() < 0.05
    sd = mk.StrongDensity(v, 1.0)
    g = sd._grid_mask(v)
    assert np.abs(_centroid(g) - _centroid(mk._resize(v, sd.nb))).max() < 0.05


def test_regrid_odd_and_even_round_trip():
    for n, nb in ((128, 32), (135, 46), (161, 32), (64, 64)):
        x = torch.arange(n, dtype=torch.float64)
        ramp = x[:, None, None] + 0 * x[None, :, None] + 0 * x[None, None, :]       # value = z voxel coordinate
        small = mk.regrid(ramp, nb)
        # working voxel j holds the map at j n / nb
        assert torch.allclose(small[:, 0, 0], torch.arange(nb, dtype=torch.float64) * n / nb, atol=1e-9)
        lab = mk.regrid_nearest(torch.arange(nb, dtype=torch.int32)[:, None, None].expand(nb, nb, nb), n)
        assert lab.shape == (n, n, n)
        want = torch.clamp(torch.floor(x * nb / n + 0.5), max=nb - 1).to(torch.int32)        # halves round up
        assert torch.equal(lab[:, 0, 0], want)
        runs = torch.bincount(lab[:, 0, 0].long(), minlength=nb)[1:-1]        # voxels per label (ends clipped)
        assert int(runs.max() - runs.min()) <= 1, runs                         # regular runs


def test_regions_and_markers_land_where_given():
    """A sphere region and a keep-sphere marker at a point (A from the map's corner, voxel i at i x pixel size) make a
    mask centred on that point."""
    n, apix, lp = 128, 1.0, 16.0
    v = torch.zeros(n, n, n)
    p = np.array([57.3, 66.6, 61.1])
    m, _, _ = mk.make_mask(v + 1e-6 * _blob(n, (20.0, 20.0, 20.0), 3.0), apix, lowpass_a=lp, threshold=1.0,
                           n_segments=0, include=[mk.parse_region(f"sphere {p[0]} {p[1]} {p[2]} 12")])
    assert np.abs(_centroid(m) - p / apix).max() < 0.3


def test_centre_frame_is_to_box_frame():
    """regrid(centre=True) reads abinitio._to_box's frame (voxel n // 2 kept): a smooth blob cropped by _to_box and
    brought back is the blob again, odd boxes too; for even boxes both frames are the same."""
    from celeris.abinitio import _to_box
    assert np.allclose(mk.grid_coords(128, 32, centre=True), mk.grid_coords(128, 32))
    for n, nb in ((128, 32), (135, 46), (161, 32)):
        v = _blob(n, (0.45 * n, 0.55 * n, 0.5 * n), n / 12)
        small = _to_box(v, nb, "cpu")
        back = mk.regrid(small, n, centre=True)
        assert np.abs(_centroid(back) - _centroid(v)).max() < 0.05, (n, nb)
        assert np.abs(_centroid(mk.regrid(v, nb, centre=True)) - _centroid(small)).max() < 0.05


@pytest.mark.parametrize("p", [(60.0, 60.0, 60.0), (57.3, 66.6, 61.1)])
def test_erased_sphere_removes_density_where_typed(p):
    """An "inside" erase sphere at a typed point (A from the corner, voxel i at i x pixel size) removes density centred
    on that point: the centroid of (mask without - mask with the erase) is the point. (In the old frame 60 read 58.6.)"""
    n, apix, lp = 128, 1.0, 16.0
    v = _blob(n, (64.0, 64.0, 64.0), 25.0)                     # one wide body: the sphere lies well inside its core
    kw = dict(lowpass_a=lp, threshold=0.2, n_segments=0)
    m0, _, _ = mk.make_mask(v, apix, **kw)
    m1, _, _ = mk.make_mask(v, apix, erase=[f"inside {p[0]} {p[1]} {p[2]} 18"], **kw)
    removed = (m0 - m1).clamp_min(0)
    assert float(removed.max()) > 0.99
    nb = mk._grid(n, apix, lp)[0]
    tol = 0.05 if all(abs(x / (n * apix / nb) - round(x / (n * apix / nb))) < 1e-9 for x in p) else 0.12 * n / nb
    assert np.abs(_centroid(removed) - np.asarray(p) / apix).max() < tol


def test_editor_and_job_round_halves_alike():
    """The editor's segment colours (maskedit _Grid.nearest) and the job's labels (regrid_nearest) round through one
    function, nearest_index, in grid_coords' order: at n 66, nb 45 map voxel 11 sits at 7.4999... in that order
    and at 7.5 written as x nb / n, which rounds to the next label."""
    from celeris import maskedit
    n, nb = 66, 45
    lab = mk.regrid_nearest(torch.arange(nb, dtype=torch.int32)[:, None, None].expand(nb, nb, nb), n)[:, 0, 0]
    x_map = maskedit.cell_centres(0, n, n)              # an unpooled payload: the editor's coordinates are voxels
    assert np.array_equal(lab.numpy(), mk.nearest_index(x_map, n, nb))
    assert np.floor(11 * nb / n + 0.5) == 8 and mk.nearest_index(11.0, n, nb) == lab[11] == 7
