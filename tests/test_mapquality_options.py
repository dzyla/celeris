# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CPU checks of the map-quality experiment options: the late rescue's settings (off by default), the settings of
jobs made before adaptive local filtering was retired (migrated to local_reg), and scripts/mapquality_eval.py's
pose-error axes."""
import importlib.util
import math
import os

import numpy as np
import torch

from celeris import abinitio as ab


def test_late_rescue_constants():
    assert ab.LATE_RESCUE_RES == 12.0 and ab.LATE_RESCUE_SHIFT == 6.0
    assert ab.LATE_RESCUE_STEP_SCALE == 1.25
    import inspect
    sig = inspect.signature(ab.refine_particles).parameters
    assert sig["late_rescue"].default == () and sig["late_rescue_frac"].default == 1.0
    assert "nu" not in sig and "nu_paper" not in sig


def test_late_rescue_rules():
    assert ab.LATE_RESCUE_DISTINCT == int(os.environ.get("CELERIS_LATE_RESCUE_DISTINCT") or 2)   # default 2
    n = 4
    A = ab.euler_to_matrix(torch.zeros(n), torch.zeros(n), torch.tensor([0.0, 0.0, 3.0, 92.0]))
    I = torch.eye(3).expand(n, 3, 3)
    t = torch.tensor([[0.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    c4 = torch.stack([ab.euler_to_matrix(*torch.tensor([[0.0], [0.0], [90.0 * k]]))[0] for k in range(4)])
    far = lambda ops: ab.rescue_distinct(I, torch.zeros(n, 2), A, t, ops).tolist()       # noqa: E731
    assert far(torch.eye(3)[None]) == [False, True, False, True]
    assert far(c4) == [False, True, False, False]                                        # 92 deg = 2 deg from a C4 copy
    assert ab.kept_step_until(7, 0.5) == 10 and ab.kept_step_until(7, 0.25) == 11       # 1.5, 0.75, 0.5, 0.5


def test_refine3d_defaults_and_retired_nu_settings():
    """Refine3D settings version 2: a job (or preset, script) of version 1 with nu=True runs with local_reg, every
    nu_* setting is dropped; coerce takes the old names too."""
    import dataclasses
    from celeris.jobs import Refine3DSettings
    from celeris.jobspec import coerce, settings_of
    from celeris.reconstruct import ReconstructSettings
    from celeris.subtract import LocalRefineSettings
    s = Refine3DSettings()
    assert s.late_rescue_iters == () and s.late_rescue_frac == 1.0 and s.local_reg is True  # on by default
    names = {f.name for f in dataclasses.fields(Refine3DSettings)}
    assert not any(n == "nu" or n.startswith("nu_") for n in names)
    old = dict(sym="C4", nu=True, nu_strict=True, nu_bypass="global", nu_shift=1, ref_denmod=True,
               ref_denmod_order="dm_first", ref_denmod_nu_shift=True, settings_version=1)

    class J:
        params = old
    s = settings_of(J, Refine3DSettings)
    assert s.local_reg is True and s.ref_denmod is True and s.sym == "C4"
    old2 = dict(old, nu=False)
    J.params = old2
    assert settings_of(J, Refine3DSettings).local_reg is False
    assert coerce(Refine3DSettings, dict(nu=True, nu_awf=2.0)) == dict(local_reg=True)
    for cls in (ReconstructSettings, LocalRefineSettings):
        J.params = dict(nu=True, nu_objective="quarter", settings_version=1)
        assert settings_of(J, cls).local_reg is True


def _load_script():
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "mapquality_eval.py")
    spec = importlib.util.spec_from_file_location("mapquality_eval", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_pose_error_axes():
    me = _load_script()
    a = math.radians(10)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ax = me._axis(np.stack([Rz, Rx, np.eye(3)]))
    assert np.allclose(np.abs(ax[0]), [0, 0, 1], atol=1e-6)
    assert np.allclose(np.abs(ax[1]), [1, 0, 0], atol=1e-6)
    assert np.allclose(ax[2], 0)
    assert me._stack_key("/x/J23/imported/011925773440540681120_FoilHole_1_2.mrcs") == "FoilHole_1_2.mrcs"


def _deg(Pa, Pb):
    Q = Pa.transpose(1, 2) @ Pb
    return torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def test_late_rescue_runs_and_brings_back_poses():
    """refine_particles late_rescue on the standard rescue path (cropped box, the same scorers): particles started far from
    their pose are searched again at that iteration and come back."""
    from test_noise_start import _Loaded, _simulate, _rotations
    n, bad = 160, 24
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    A0 = A.clone()
    A0[:bad] = _rotations(bad, seed=99)                  # far off: a random orientation each
    msgs = []
    _, A_, _, *_ = ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A0.clone(), torch.zeros(n, 2), [v],
                                       n_iter=3, res_start=15.0, step_start=3.0, step_min=1.5, sym="C1",
                                       rescue_frac=0.0, late_rescue=(2,), late_rescue_frac=0.25, log=msgs.append)
    assert any("rescue (late, decided at" in str(m) for m in msgs), msgs
    before, after = _deg(A0[:bad], A[:bad]), _deg(A_[:bad].float(), A[:bad])
    assert float((after < 10).float().mean()) > float((before < 10).float().mean()) + 0.5, (before, after)


def test_late_rescue_wide_search_takes_the_coarser_step(monkeypatch):
    """The late rescue's wide search runs on LATE_RESCUE_STEP_SCALE x the global step (its candidates are polished and
    decided again); the early rescues keep the global step."""
    from test_noise_start import _Loaded, _simulate, _rotations
    n, bad = 80, 12
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    A0 = A.clone()
    A0[:bad] = _rotations(bad, seed=98)
    steps, real = [], ab.global_search_multi

    def spy(clf, idx, A_, t_, refs, half, res_a, step_deg, *a, **k):
        steps.append((k.get("topk", 1), step_deg))
        return real(clf, idx, A_, t_, refs, half, res_a, step_deg, *a, **k)
    monkeypatch.setattr(ab, "global_step", lambda *a, **k: 9.0)
    monkeypatch.setattr(ab, "global_search_multi", spy)
    msgs = []
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A0.clone(), torch.zeros(n, 2), [v], n_iter=3,
                        res_start=15.0, step_start=3.0, step_min=1.5, sym="C1", rescue_frac=0.5, rescue_at=(2,),
                        rescue_topk=4, late_rescue=(3,), late_rescue_frac=0.25, log=msgs.append)
    assert any("rescue (late, decided at" in str(m) for m in msgs), msgs
    wide = [s for k, s in steps if k > 1]
    assert wide == [9.0, 9.0 * ab.LATE_RESCUE_STEP_SCALE], steps      # the early rescue's, then the late one's
