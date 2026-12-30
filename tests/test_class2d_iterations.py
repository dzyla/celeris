# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D n_iter (0 = CLASS2D_ITERATIONS, 25) and the Extract refusal of a raw box smaller than the particle."""
from types import SimpleNamespace

import pytest

from celeris import jobs, pipeline
from celeris.engine import Params
from celeris.jobs_class2d import CLASS2D_ITERATIONS


def _ses(auto=False, psi_prior=0.0):
    return SimpleNamespace(clf=SimpleNamespace(_auto_iter=auto, p=SimpleNamespace(n_iter=Params().n_iter,
                                                                                  psi_prior_sigma_deg=psi_prior)))


def test_iterations_set_and_default():
    ses = _ses()
    jobs.class2d_iterations(ses, jobs.Class2DSettings())
    assert CLASS2D_ITERATIONS == 25 == Params().n_iter and ses.clf.p.n_iter == 25
    jobs.class2d_iterations(ses, jobs.Class2DSettings(n_iter=60))
    assert ses.clf.p.n_iter == 60 and ses.clf._auto_iter is False
    jobs.class2d_iterations(ses, jobs.Class2DSettings(n_iter=40))      # more, given (preset More iterations (40))
    assert ses.clf.p.n_iter == 40


def test_default_iterations_are_not_the_engines_size_rule():
    """n_iter 0 is the Class2D schedule at every particle count, never the engine's automatic 25 / 40 by size."""
    ses = _ses(auto=True)
    jobs.class2d_iterations(ses, jobs.Class2DSettings(n_iter=0))
    assert ses.clf._auto_iter is False and ses.clf.p.n_iter == CLASS2D_ITERATIONS


def test_filament_segments_and_single_particles_share_the_default():
    """Filament segments (the classifier holds their in-plane priors) and single particles both get 25 at n_iter 0."""
    for prior in (5.0, 0.0):
        ses = _ses(psi_prior=prior)
        jobs.class2d_iterations(ses, jobs.Class2DSettings())
        assert ses.clf.p.n_iter == 25 and ses.clf._auto_iter is False


def test_more_iterations_preset():
    from celeris.jobpresets import BUILTIN
    p = [d for d in BUILTIN if d["type"] == "Class2D" and d["name"] == "More iterations (40)"]
    assert len(p) == 1 and p[0]["values"] == {"n_iter": 40}


def test_box_smaller_than_particle_refused():
    b = dict(box_a_used=42.0, src_box=64, apix=0.66)
    with pytest.raises(ValueError, match="smaller than the particle"):
        pipeline.box_too_small(b, 103.0)
    pipeline.box_too_small(dict(b, box_a_used=150.0), 103.0)   # holds it
    pipeline.box_too_small(b, 0.0)                              # no size known: nothing to check
