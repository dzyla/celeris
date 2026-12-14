# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""maskevidence.py: alignment masks compared on frequencies the alignment did not use. CPU, small box.

    CELERIS_DEVICE=cpu pytest -q tests/test_maskevidence.py
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from celeris import abinitio as ab, jobs, maskevidence as mev    # noqa: E402
from test_noise_start import APIX, B, DIAM, _Loaded, _simulate    # noqa: E402


class _Clf(_Loaded):
    def _fetch_align(self, idx, dev, b, kmax=None):
        return super()._fetch_align(idx, dev, b)


def test_splits_share_no_shell():
    for a, s in mev.splits(40, 18.0, 4, 1).values():
        assert a.any() and s.any() and not (a & s).any() and not a[0] and not s[0]
    a, s = mev.splits(40, 18.0, 4, 1)["low"]
    assert int(torch.nonzero(a).max()) == 18 and int(torch.nonzero(s).min()) == 20      # (a gap of one shell between)


def test_shells_left_out_have_no_weight():
    s2 = torch.linspace(1, 2, 30)
    keep = torch.arange(20) < 10
    m = mev.masked_sigma2(s2, keep)
    assert torch.equal(m[:10], s2[:10]) and (m[10:] == mev.OUT).all()


def _case(fraction):
    """graded_against_plain for particles of one map, half sets of the same map, poses off by a few degrees."""
    n = 400
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=1.0, seed=3)
    clf = _Clf(x, ctf_p, optics)
    half = torch.arange(n) % 2
    s2, _ = ab.noise_spectrum(clf, torch.arange(n), half, log=lambda *_: None)
    g = torch.Generator().manual_seed(5)
    d = ab.euler_to_matrix(*(3.0 * torch.randn(3, n, generator=g)))
    r = torch.arange(B, dtype=torch.float32) - B // 2
    rr = (r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).sqrt()
    mask = (rr < DIAM / 2 / APIX).float()
    w = fraction(r, rr)
    return mev.graded_against_plain(clf, torch.arange(n), half, d @ A, torch.zeros(n, 2), [v, v], [mask, mask], [w, w],
                                    3 * APIX, s2, B, DIAM, 0.0)


def test_a_mask_that_removes_signal_is_refused():
    one = _case(lambda r, rr: torch.ones(B, B, B))
    assert one["diff"] == 0 and not one["against"]                      # weight 1 everywhere: the plain mask
    cut = _case(lambda r, rr: (r > 0).float().expand(B, B, B))          # half of an ordered particle taken away
    assert cut["diff"] < 0 and cut["against"], cut


def test_off_unless_asked(monkeypatch):
    s = jobs.Refine3DSettings()
    core = dict(local_reg=True, local_reg_opts=jobs.local_reg_opts(s))
    monkeypatch.delenv("CELERIS_MEMBRANE_CHECK", raising=False)
    assert "check" not in jobs.membrane_args(s, core)[0]
    monkeypatch.setenv("CELERIS_MEMBRANE_CHECK", "1")
    assert jobs.membrane_args(s, core)[0]["check"] is True


def test_graded_mask_waits_only_in_an_annealed_run(monkeypatch):
    ap = dict(jobs.MEMBRANE_APPLY)
    assert not ab._membrane_settles(dict(apply=ap), dict(n=12), 6)                      # off: the default
    assert not ab._membrane_settles(dict(apply=ap, settle=2), None, 0)                  # no annealing
    assert not ab._membrane_settles(dict(apply=ap, settle=2), dict(n=12), 12)           # annealing done
    m = dict(apply=ap, settle=2)
    assert ab._membrane_settles(m, dict(n=12), 6) and m["waits"]
    s = jobs.Refine3DSettings()
    core = dict(local_reg=True, local_reg_opts=jobs.local_reg_opts(s))
    monkeypatch.delenv("CELERIS_MEMBRANE_SETTLE", raising=False)
    assert "settle" not in jobs.membrane_args(s, core)[0]
    monkeypatch.setenv("CELERIS_MEMBRANE_SETTLE", "2")
    assert jobs.membrane_args(s, core)[0]["settle"] == 2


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
