# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""LocalRefine, Subtract, SymExpand, SubParticles and MultiBody: CPU checks of the
helpers and the queue path."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp  # noqa: E402


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    return fp.build(tmp_path_factory.mktemp("j10") / "prj")


def test_scale_spread_of_one_fit_sample_is_zero():
    """Subtract on one particle / SubParticles with max_particles 1: the scales' spread was torch's sample
    variance of one value, NaN, which the shrinkage carried into every pixel written. One sample has spread 0."""
    from celeris.subtract import scale_spread
    assert scale_spread(torch.tensor([0.9]), torch.tensor([0.01])) == 0.0
    assert scale_spread(torch.tensor([1.0, 3.0]), torch.tensor([0.5, 0.5])) == pytest.approx(1.5)
    assert scale_spread(torch.tensor([1.0, 1.0]), torch.tensor([0.5, 0.5])) == 0.0
    import inspect
    from celeris import subparticles, subtract
    for f in (subtract.run_subtract, subtract.subtract_loaded, subparticles.run_subparticles):
        assert "a_s.var()" not in inspect.getsource(f), f.__name__


def test_symexpand_runs_on_the_cpu_beside_gpu_jobs(P):
    """SymExpand works on CPU tensors and writes a table and a figure, but it was in neither CPU list: the
    dashboard's queue waited for a GPU claim for it behind GPU jobs. It is a table-only job now: the CPU path takes it."""
    from celeris import jobs, scheduler
    prj = P["prj"]
    j = jobs.new_job(prj, "SymExpand", dict(poses=P["r3"].id), dict(sym="C2"))
    assert scheduler.cpu_only(j) and scheduler.light(j)
    prj.set_status(j, "queued")
    got = scheduler.next_job(prj, light_only=True, where="local", accept=scheduler.cpu_only)
    assert got is not None and got.id == j.id
    prj.set_status(prj.job(j.id), "cancelled")
