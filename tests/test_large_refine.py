# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D's large-set options (abinitio.refine_particles coarse_sample, jobs.large_set / large_args;
records/benchmarks/large-refine-speed.md): the sample's iterations and the
per-particle results put back in the caller's order. CPU, ~10 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_large_refine.py
"""
import math

import torch

from celeris import abinitio as ab
from celeris import jobs
from test_noise_start import QUIET, _Loaded, _simulate


def _angles(A, B):
    tr = (A.transpose(1, 2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def _run(n=150, **kw):
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.7)
    clf = _Loaded(x, ctf_p, optics)
    out = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=4, res_start=15.0,
                              step_min=0.5, sym="C1", rescue_frac=0.0, settle_from=1, **kw, **QUIET)
    return A, out


def test_coarse_sample_searches_the_sample_first_and_keeps_the_rows_order():
    n = 150
    A_true, (maps, A, t, z, fscs, res, vols) = _run(n=n, step_start=4.0, coarse_sample=40, coarse_until=3)
    hist = ab.refine_particles.last_history
    assert [h.get("coarse_sample") for h in hist[:3]] == [40, 40, None], hist
    # every particle's result is its own: started at its true pose, it ends near it (a row mixed up would be tens of
    # degrees away)
    d = _angles(A_true.float(), A.cpu().float())
    assert A.shape == (n, 3, 3) and float(d.max()) < 10.0, (float(d.median()), float(d.max()))
    # the half split is the one of the run without the option (refine_particles' own, seed 1)
    half0 = torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2
    assert torch.equal(ab.refine_particles.last_half.long(), half0)
    assert ab.refine_particles.last_weights.shape[0] == n and bool((ab.refine_particles.last_weights > 0).all())
    assert math.isfinite(float(res[0]))


def test_coarse_sample_off_where_it_cannot_apply():
    logs = []
    x, ctf_p, optics, A, v, _ = _simulate(n=60, signal=1.0, noise=0.7)
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(60), A.clone(), torch.zeros(60, 2), [v], n_iter=2,
                        res_start=15.0, step_start=4.0, sym="C1", coarse_sample=40, coarse_until=2,
                        log=logs.append)
    assert any("coarse_sample not used" in str(m) for m in logs), logs
    assert all(h.get("coarse_sample") is None for h in ab.refine_particles.last_history)


def test_large_set():
    assert jobs.large_on("auto", jobs.LARGE_SET_MIN) and not jobs.large_on("auto", jobs.LARGE_SET_MIN - 1)
    assert jobs.large_on("on", 10) and not jobs.large_on("off", 10 ** 6)
    s = jobs.Refine3DSettings()
    assert s.large_set == "auto" and s.active_set == 0 and s.coarse_sample == 0
    big, small = jobs.large_args(s, 153345), jobs.large_args(s, 40000)
    assert big["coarse_sample"] == 0 and big["active_set"]["share"] == jobs.LARGE_ACTIVE_SET
    assert small == dict(active_set=None, coarse_sample=0)
    off = jobs.Refine3DSettings(large_set="off")
    assert jobs.large_args(off, 153345) == dict(active_set=None, coarse_sample=0)
    own = jobs.Refine3DSettings(active_set=0.1, coarse_sample=20000)       # the job's own values win
    a = jobs.large_args(own, 153345)
    assert a["coarse_sample"] == 20000 and a["active_set"]["share"] == 0.1
    # a job stored before settings version 4 keeps large_set off, as it ran
    assert jobs.Refine3DSettings.migrate({"sym": "C1"}, 3)["large_set"] == "off"


def test_large_set_reports_what_ran():
    """large_set's summary follows refine_particles' decision, not the request."""
    class Rp:
        last_active_status = dict(used=False, why_not=["Ewald correction"])
        last_active = None
    s = jobs.Refine3DSettings()
    out = jobs.large_set_summary(s, 153345, Rp, log=None)
    assert out["used"] is False and out["why_not"] == ["Ewald correction"] and out["active_set"] == jobs.LARGE_ACTIVE_SET
    assert jobs.large_set_summary(s, 40000, Rp) is None                         # nothing asked
    assert jobs.large_set_summary(jobs.Refine3DSettings(active_set=0.1), 153345, Rp) is None   # the job's own value
    # refine_particles records why the active set did not run: here too few particles for its minimum
    x, ctf_p, optics, A, v, _ = _simulate(n=60, signal=1.0, noise=0.7)
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(60), A.clone(), torch.zeros(60, 2), [v], n_iter=1,
                        res_start=15.0, step_start=4.0, sym="C1", rescue_frac=0.0,
                        active_set=dict(share=0.25, min_particles=1000), **QUIET)
    st = ab.refine_particles.last_active_status
    assert st["used"] is False and st["why_not"] == ["fewer particles than its minimum"], st
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(60), A.clone(), torch.zeros(60, 2), [v], n_iter=1,
                        res_start=15.0, step_start=4.0, sym="C1", rescue_frac=0.0, **QUIET)
    assert ab.refine_particles.last_active_status is None


def test_coarse_sample_never_converges_before_every_particle_is_searched():
    """Settled poses at step_min end a refinement (FAST_STEPS) - but under coarse_sample the passes before coarse_until
    search and reconstruct the sample only: the run ended there (n 24, sample 8, coarse_until 5: four iterations on 8
    particles, the final map from them, last_weights marking all 24 used). The convergence rule now waits for the first
    pass over every particle; a coarse_until after the last iteration turns coarse_sample off."""
    n = 24
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.05)
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=6,
                        res_start=15.0, step_start=0.5, step_min=0.5, sym="C1", rescue_frac=0.0, settle_from=1,
                        coarse_sample=8, coarse_until=5, **QUIET)
    hist = ab.refine_particles.last_history
    assert [h.get("coarse_sample") for h in hist[:4]] == [8] * 4 and len(hist) >= 5, hist
    assert hist[-1].get("coarse_sample") is None, hist
    # with active sets: their probes begin after a pass over every particle too (the probe's judge ended the run at
    # iteration 4, on the sample)
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=8,
                        res_start=15.0, step_start=0.5, step_min=0.5, sym="C1", rescue_frac=0.0, settle_from=1,
                        coarse_sample=8, coarse_until=5, active_set=dict(share=0.5, min_particles=1), **QUIET)
    hist = ab.refine_particles.last_history
    assert len(hist) >= 5 and hist[4].get("coarse_sample") is None, hist
    logs = []
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=3,
                        res_start=15.0, step_start=0.5, step_min=0.5, sym="C1", rescue_frac=0.0, settle_from=1,
                        coarse_sample=8, coarse_until=5, log=logs.append)
    assert any("coarse_sample not used" in str(m) for m in logs), logs
    assert all(h.get("coarse_sample") is None for h in ab.refine_particles.last_history)


def test_coarse_sample_iteration_records_are_per_particle_in_the_callers_order():
    """iter_stats (Refine3D save_iterations) under coarse_sample: the sample's iterations kept only the sample's angle /
    shift changes (8 of 24 rows beside 24 fit values: the particle table refused the columns at the end of the job),
    and the lists in last_iters stayed in the sample-first order. Now every record holds one value per particle in
    the caller's order, NaN for the particles an iteration did not search."""
    import numpy as np
    n, ns = 150, 40
    _run(n=n, step_start=4.0, coarse_sample=ns, coarse_until=3, iter_stats=True)
    it = ab.refine_particles.last_iters
    assert all(len(a) == n for k in ("angle", "shift", "fit") for a in it[k]), \
        {k: [len(a) for a in it[k]] for k in ("angle", "shift", "fit")}
    sample = np.zeros(n, bool)                       # _coarse_sample_run's sample (seed 7), in the caller's order
    sample[torch.randperm(n, generator=torch.Generator().manual_seed(7))[:ns].numpy()] = True
    for i in (0, 1):                                 # the sample's iterations: its rows only
        assert np.array_equal(np.isfinite(it["angle"][i].astype(np.float32)), sample)
        assert np.array_equal(np.isfinite(it["shift"][i].astype(np.float32)), sample)
        assert np.array_equal(np.isfinite(it["fit"][i].astype(np.float32)), sample)
    assert np.isfinite(it["angle"][2].astype(np.float32)).all()
    assert np.isfinite(it["fit"][2].astype(np.float32)).all()
