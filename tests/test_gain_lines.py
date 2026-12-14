# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Defect lines in a gain reference (preprocess._gain_lines, gain_defects model 2): rows / columns, whole or partial,
alone or as adjacent pairs, whose gain is off their neighbours' by >= LINE_FACTOR - the pixel rule (20 robust sd of a
pixel's log ratio, x4.8 on EMPIAR-10345's K2 gain) missed EMPIAR-10345's two bad row pairs (x0.63 beside x2.5 over
~40 % of each row) and Blob Pick picked along the line in every micrograph."""
import inspect

import numpy as np
import torch

from celeris import preprocess as pp


def _gain(ny=1100, nx=1200, seed=0):
    """A clean K2-like gain: 8 % pixel spread, a gradient across x, odd rows and columns ~14 % above the even ones
    (super-resolution parity)."""
    rng = np.random.default_rng(seed)
    g = np.exp(rng.normal(0, 0.08, (ny, nx))).astype(np.float32)
    g *= (1 + 0.3 * np.linspace(0, 1, nx, dtype=np.float32))[None]
    g[1::2] *= 1.14
    g[:, 1::2] *= 1.14
    return g


def test_partial_row_pairs_and_column_found_clean_gain_flags_none():
    g = _gain()
    m2, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [] and info["line_columns"] == []
    assert np.array_equal(m2.numpy(), pp.gain_defects(g, model=1).numpy())        # a clean gain: as before
    bad = g.copy()
    n = int(0.4 * bad.shape[1])                    # 40 % of the row, from its left end (as on EMPIAR-10345)
    bad[500, :n] *= 0.63                           # a pair: x0.63 beside x2.5, and a second pair 4 rows on
    bad[501, :n] *= 2.5
    bad[504, :n] *= 2.5
    bad[505, :n] *= 0.63
    bad[200:800, 900] *= 1.3                       # a partial column: 600 px at x1.3
    m1, i1 = pp.gain_defects(bad, details=True, model=1)
    assert i1["bad_rows"] == [] and i1["bad_columns"] == []                        # the pixel rule alone: no line
    m, info = pp.gain_defects(bad, details=True)
    band = list(range(500, 506))                   # the two rows between the pairs too (LINE_FILL: on 10345 the
    assert info["line_rows"] == band and info["line_columns"] == [900]      # movies' dark rows were those)
    assert info["bad_rows"] == band and info["bad_columns"] == [900]       # whole lines replaced
    m = m.numpy()
    assert m[band].all() and m[:, 900].all()
    other = np.ones(m.shape, bool)
    other[band] = False
    other[:, 900] = False
    assert np.array_equal(m[other], m1.numpy()[other])                             # elsewhere: the pixel rule


def test_short_or_weak_lines_and_edge_rows_not_lines_distant_lines_no_band():
    g = _gain(seed=1)
    g[300, :400] *= 1.12                           # x1.12: under LINE_FACTOR
    g[600, 100:400] *= 2.0                         # 300 px: shorter than LINE_RUN x LINE_SEG
    g[800, :600] *= 1.5                            # two lines 5 rows apart: two lines, not a band
    g[805, :600] *= 1.5
    g[1, :] *= 1.5                                 # rows at the sensor's edge are not judged
    g[:, -2] *= 0.6
    _, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [800, 805] and info["line_columns"] == []


def test_old_jobs_keep_the_pixel_rule():
    """No gain_defect_model stored = model 1 (the pixel rule alone); new MotionCtf / TomoMotionCtf jobs store it, and
    every reader of a job's movies passes the job's rule."""
    assert pp.gain_defect_model({}) == 1 and pp.gain_defect_model({"gain_defect_model": 2}) == 2
    from celeris import pipeline, polish, tomo_frames, tomo_preprocess
    assert "gain_defect_model=pp.GAIN_DEFECT_MODEL" in inspect.getsource(pipeline.motion_job)
    assert inspect.getsource(tomo_preprocess.tomo_motion_job).count("gain_defect_model=pp.GAIN_DEFECT_MODEL") == 2
    assert "gain_model=pp.gain_defect_model(job.params)" in inspect.getsource(pipeline._motion)
    assert "gain_model=pp.gain_defect_model(mc.params)" in inspect.getsource(polish._movie_frames)
    assert "gain_defect_model(self.mc.params)" in inspect.getsource(tomo_frames)
    frames = np.random.default_rng(2).poisson(20, (3, 1100, 1200)).astype(np.uint16)
    g = _gain(seed=3)
    g[500, :480] *= 2.5
    h1, _ = pp.frame_defects(frames, g, torch.device("cpu"), gain_model=1)
    h2, _ = pp.frame_defects(frames, g, torch.device("cpu"), gain_model=2)
    assert not bool(h1[500].all()) and bool(h2[500].all())
    assert int((h2 & ~h1).sum()) == int((~h1[500]).sum())                         # only that row added


def test_a_step_in_the_gain_is_not_a_line():
    """A sector boundary: the gain x1.3 below row 550 (and right of column 600), 4 % pixel noise. The pixel rule flags
    nothing; one median of the references above and below split across the step and called the rows beside it
    lines (4 whole rows replaced). Each side's own median: a step is off one side only."""
    rng = np.random.default_rng(4)
    g = np.exp(rng.normal(0, 0.04, (1100, 1200))).astype(np.float32)
    g[550:] *= 1.3
    g[:, 600:] *= 1.3
    m1 = pp.gain_defects(g, model=1)
    assert not bool(m1.any())
    m2, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [] and info["line_columns"] == [] and not bool(m2.any())
    g[300, :700] *= 1.4                            # a line on the step's low side is still found
    g[800, 100:900] *= 0.7                         # and one on its high side
    _, info = pp.gain_defects(g, details=True)
    assert info["line_rows"] == [300, 800] and info["line_columns"] == []
