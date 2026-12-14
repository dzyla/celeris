# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D n_iter (0 = the engine's 25) and the Extract refusal of a raw box smaller than the particle."""
from types import SimpleNamespace

import pytest

from celeris import jobs, pipeline


def _ses():
    return SimpleNamespace(clf=SimpleNamespace(_auto_iter=False, p=SimpleNamespace(n_iter=25)))


def test_iterations_set_and_default():
    ses = _ses()
    jobs.class2d_iterations(ses, jobs.Class2DSettings())
    assert ses.clf.p.n_iter == 25
    jobs.class2d_iterations(ses, jobs.Class2DSettings(n_iter=60))
    assert ses.clf.p.n_iter == 60 and ses.clf._auto_iter is False


def test_box_smaller_than_particle_refused():
    b = dict(box_a_used=42.0, src_box=64, apix=0.66)
    with pytest.raises(ValueError, match="smaller than the particle"):
        pipeline.box_too_small(b, 103.0)
    pipeline.box_too_small(dict(b, box_a_used=150.0), 103.0)   # holds it
    pipeline.box_too_small(b, 0.0)                              # no size known: nothing to check
