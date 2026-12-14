# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Coarse links over large stage moves and the automatic tilt rejection of TomoAlign (reject_tilts), on CPU: the masked
correlation finds a shift that leaves a small overlap, the link graph leaves out a tilt that matches nothing and keeps
the others, the coverage of the reference field and the jump rule say which tilts do not follow the series, and jobs
made before reject_tilts keep every tilt."""
import numpy as np
import torch

from celeris import tomo_align as ta
from celeris.tomo_io import tilt_matrices

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-45, 46, 3.0)
PSI = 85.7


def _texture(shape, seed=0, blur=3):
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(rng.normal(size=shape), dtype=torch.float32)[None, None]
    k = 2 * blur + 1
    return torch.nn.functional.avg_pool2d(x, k, 1, blur)[0, 0]


def test_masked_link_finds_a_far_shift():
    big = _texture((400, 400))
    a = big[100:228, 100:228]
    b = big[100 - 30:228 - 30, 100 + 45:228 + 45]          # b(x) = a(x - t), t = (dx, dy) = (-45, +30) px
    ma = torch.ones_like(a)
    tau, ncc, z = ta._pair_link(a, ma, b, ma.clone(), APIX, 0.05)
    assert np.allclose(tau, [-450.0, 300.0], atol=APIX)
    assert ncc > 0.5 and z > ta.COARSE_MIN_Z
    noise = torch.as_tensor(np.random.default_rng(5).normal(size=a.shape), dtype=torch.float32)
    _, _, z0 = ta._pair_link(a, ma, noise, ma.clone(), APIX, 0.05)
    assert z0 < ta.COARSE_MIN_Z                               # unrelated images: no link


def test_coarse_links_a_stage_move_and_leaves_out_a_bad_tilt():
    vol, _ = phantom((40, 200, 200), n_beads=20, n_blobs=150, seed=0)
    rng = np.random.default_rng(3)
    sh = rng.normal(0, 30, (len(TILTS), 2))
    sh[TILTS < -20] += np.array([700.0, -400.0])            # the stage moved by 80 % of the half field
    sh[np.argmin(np.abs(TILTS))] = 0
    ims, A = tilt_series(vol, APIX, TILTS, PSI, sh, (200, 200), noise=0.5)
    bad = int(np.flatnonzero(TILTS == 30)[0])
    ims[bad] = np.random.default_rng(9).normal(0, ims.std(), ims[bad].shape).astype(np.float32)
    info = {}
    c = ta.coarse_shifts([ta.bandpass(ta.prepare(i, APIX, APIX, "cpu"), APIX, 500.0, 1.5 * APIX) for i in ims],
                         TILTS, PSI, APIX, info=info)
    assert info["unlinked"] == [bad]
    good = np.arange(len(TILTS)) != bad
    _, diff = ta.gauge_difference(A[good], c[good], sh[good])
    assert np.sqrt((diff ** 2).sum(1).mean()) < 60


def test_field_coverage():
    T = len(TILTS)
    A = tilt_matrices(np.zeros(T), TILTS, np.full(T, PSI))
    shape = (2000.0, 3000.0)
    s = np.zeros((T, 2))
    assert np.all(ta.field_coverage(A, s, TILTS, shape) > 0.99)   # a higher tilt sees a wider strip, not less
    s[0] = [3000.0, 0.0]                                            # moved by the whole width
    s[1] = [0.0, 1000.0]                                            # by half the height
    cov = ta.field_coverage(A, s, TILTS, shape)
    assert cov[0] < 0.05 and 0.4 < cov[1] < 0.6
    ref = int(np.argmin(np.abs(TILTS)))
    s[:] = 0
    s[ref] = [1500.0, 0.0]                                          # the 0 deg tilt alone sits apart
    assert np.median(ta.field_coverage(A, s, TILTS, shape)) < 0.6
    assert np.median(ta.field_coverage(A, s, TILTS, shape, ref=ref + 1)) > 0.99


def test_reject_candidates():
    s = ta.TomoAlignSettings()
    T = len(TILTS)
    jump = np.full(T, 10.0)
    k = int(np.flatnonzero(TILTS == 21)[0])
    jump[k], jump[k - 1], jump[k + 1] = 300.0, 160.0, 155.0        # one tilt moved: its neighbours read about half
    cov = np.ones(T)
    cov[0] = 0.2
    out = ta.reject_candidates(TILTS, jump, cov, [T - 1], s)
    assert set(out) == {0, k, T - 1}
    assert "out of line" in out[k] and "area" in out[0] and "none of its neighbours" in out[T - 1]
    ref = int(np.argmin(np.abs(TILTS)))
    jump[ref] = 1000.0                                               # the reference tilt is never left out for a jump
    assert ref not in ta.reject_candidates(TILTS, jump, np.ones(T), [], s)
    cov = np.ones(T)
    cov[ref] = 0.4                                                   # measured from another reference: it can go
    assert ref in ta.reject_candidates(TILTS, np.zeros(T), cov, [], s, ref=ref + 1)


def test_old_jobs_keep_every_tilt():
    old = ta.TomoAlignSettings.migrate({"tilts": 3, "apix": 10.0}, 2)
    assert old["reject_tilts"] == "off"
    assert ta.TomoAlignSettings.migrate({"apix": 10.0}, 2).get("reject_tilts") is None   # a preset: the new default
    assert ta.TomoAlignSettings().reject_tilts == "auto"


def test_series_left_out_by_name_or_pattern():
    from celeris.tomo_io import series_left_out
    assert series_left_out("TS_046", ("TS_046",)) and series_left_out("NAV_195", "TS_01, NAV_*")
    assert not series_left_out("TS_0461", ("TS_046",)) and not series_left_out("TS_01", ())
