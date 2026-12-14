# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The step schedule of a refinement (abinitio.refine_particles FAST_STEPS, settle_from; jobs.MAP_START_SETTLE): poses
that hardly move settle at once and the step halves every iteration after it; settle_from holds the starting step
until that iteration. CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_step_schedule.py
"""
import torch

from celeris import abinitio as ab
from celeris import jobs
from test_noise_start import QUIET, _Loaded, _simulate


def _steps(settle_from):
    n = 150
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.7)
    clf = _Loaded(x, ctf_p, optics)
    ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=4, res_start=15.0,
                        step_start=4.0, step_min=0.5, sym="C1", rescue_frac=0.0, settle_from=settle_from, **QUIET)
    return [h["step"] for h in ab.refine_particles.last_history]


def test_settle_from_holds_the_starting_step():
    plain, held = _steps(1), _steps(3)
    assert plain[:3] == [4.0, 2.0, 1.0], plain           # at the true poses: settled after the first pass
    assert held[:3] == [4.0, 4.0, 4.0], held             # held until iteration 3, then halving
    assert held[3] == 2.0, held


def test_refine3d_from_a_map_holds_it():
    assert jobs.MAP_START_SETTLE == 4
    import inspect
    from celeris import jobs_refine3d
    src = inspect.getsource(jobs_refine3d)                # (split: Refine3D's code is in jobs_refine3d)
    assert "settle_from=settle_from" in src and "settle_from = MAP_START_SETTLE" in src


def _auto_run(monkeypatch, sd, auto=True, n_iter=5, **kw):
    monkeypatch.setattr(ab, "STEP_MIN_AUTO_SD", sd)
    n = 150
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.7)
    clf = _Loaded(x, ctf_p, optics)
    ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=n_iter, res_start=15.0,
                        step_start=1.0, step_min=0.5, step_min_auto=auto, sym="C1", rescue_frac=0.0, **QUIET, **kw)
    return [h["step"] for h in ab.refine_particles.last_history], ab.refine_particles.last_step_min


def test_auto_finest_step_follows_the_pose_posterior(monkeypatch):
    """min_step_deg auto: a pass at the finest step whose pose posterior is narrower than STEP_MIN_AUTO_SD halves it
    once more (never below STEP_MIN_AUTO_FLOOR); a wider one keeps it; a number is never changed."""
    steps, rec = _auto_run(monkeypatch, 10.0)           # every posterior is narrower than 10 steps
    assert min(steps) == ab.STEP_MIN_AUTO_FLOOR == 0.25, steps
    assert rec["auto"] and rec["used"] == 0.25 and rec["base"] == 0.5 and rec["finer"], rec
    assert rec["finer"][0]["step"] == 0.5 and "finest step went to 0.25" in rec["why"], rec
    steps, rec = _auto_run(monkeypatch, 0.0)            # none is
    assert min(steps) == 0.5 and rec["used"] == 0.5 and not rec["finer"], (steps, rec)
    assert rec["sd_at_min"] is not None and "0.5 deg kept" in rec["why"], rec
    steps, rec = _auto_run(monkeypatch, 10.0, auto=False)
    assert min(steps) == 0.5 and rec == dict(rec, setting=0.5, used=0.5, auto=False, why="set to 0.5 deg"), rec


def test_auto_finest_step_not_on_the_last_pass(monkeypatch):
    """A pass at the finest step that is the run's last does not halve it (no pass would run at the finer step):
    three iterations at 1.0, 1.0, 0.5: the last ran at 0.5 with a narrow posterior and stays the finest, used 0.5."""
    steps, rec = _auto_run(monkeypatch, 10.0, n_iter=3)
    assert steps[-1] == 0.5 and min(steps) == 0.5 and rec["used"] == 0.5 and not rec["finer"], (steps, rec)
    assert rec["sd_at_min"] is not None, rec


def test_auto_not_applied_with_limits_or_priors(monkeypatch):
    """The posterior is measured after the limits and priors, which narrow it: with search limits (the limited
    elif branch of the step schedule), pose priors or a job type's reason, auto keeps the step and says why."""
    steps, rec = _auto_run(monkeypatch, 10.0, max_angle=10.0)
    assert min(steps) == 0.5 and rec["used"] == 0.5 and not rec["finer"] and not rec["auto"], (steps, rec)
    assert rec["setting"] == "auto" and "search limits" in rec["why"], rec
    steps, rec = _auto_run(monkeypatch, 10.0, prior=dict(sigma_deg=3.0, sigma_a=2.0))
    assert min(steps) == 0.5 and not rec["finer"] and "pose priors" in rec["why"], (steps, rec)
    steps, rec = _auto_run(monkeypatch, 10.0, auto="not applied for focused refinement")
    assert min(steps) == 0.5 and rec["why"] == "auto: not applied for focused refinement", rec


def test_min_step_setting_auto_or_number():
    """The setting: auto (the default of Refine3D, HeteroRefine, LocalRefine) or a number; older jobs keep the number
    they ran with (settings version and migrate); the engine gets (step, auto)."""
    import pytest

    from celeris import refinecore as rc
    from celeris.jobspec import coerce
    from celeris.subtract import LocalRefineSettings
    R, H, L = jobs.Refine3DSettings, jobs.HeteroRefineSettings, LocalRefineSettings
    # the last versions before min_step_deg "auto" (later versions added other settings)
    for cls, base, auto, before in ((R, 0.5, True, 4), (H, 0.5, True, 2), (L, 0.3, L.STEP_MIN_AUTO_OFF, 2)):
        assert cls().min_step_deg == "auto"
        a = rc.engine_args(cls(), log=lambda *x: None)
        assert (a["step_min"], a["step_min_auto"]) == (base, auto)
        assert cls.migrate({}, before)["min_step_deg"] == base                 # as the earlier default ran
        assert "min_step_deg" not in cls.migrate({}, before + 1)
        assert "min_step_deg" not in cls.migrate({}, cls.VERSION)
        assert cls.migrate({"min_step_deg": 1.3}, before)["min_step_deg"] == 1.3
    assert coerce(R, {"min_step_deg": "0.25"}) == {"min_step_deg": 0.25}
    assert coerce(R, {"min_step_deg": " AUTO "}) == {"min_step_deg": "auto"}
    assert coerce(R, {"min_step_deg": 0.5}) == {"min_step_deg": 0.5}
    s = R(min_step_deg=0.25)
    assert rc.step_min_value(s) == (0.25, False)
    for bad in ("fine", "0", "-0.5", "nan"):
        with pytest.raises(ValueError, match="min_step_deg"):
            coerce(R, {"min_step_deg": bad})
