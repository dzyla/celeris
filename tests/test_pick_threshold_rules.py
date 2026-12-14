# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The threshold rules of scripts/pick_threshold_eval.py (auto-threshold-2026-11.md): the local fdr's noise scaling, the
two knee readings, the candidates the rules estimate from and the public set names. CPU, no data."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import pick_threshold_eval as te  # noqa: E402


def test_lfdr_is_scaled_once():
    """N's counts scaled by pi0 and by len(R) / len(N) would let a duplicated N move the threshold from 4 to 0; pi0
    alone carries the count ratio."""
    R = np.linspace(0, 4, 1000)
    t1 = te.lfdr_rule(R, R.copy())
    t2 = te.lfdr_rule(R, np.r_[R, R])
    assert abs(t1 - t2) < 0.15, (t1, t2)
    rng = np.random.default_rng(0)
    noise = rng.normal(2, 0.5, 4000)
    real = np.r_[rng.normal(2, 0.5, 3000), rng.normal(5, 0.4, 1000)]     # 1000 particles above the noise
    t = te.lfdr_rule(real, noise)
    assert 2.8 < t < 4.6, t
    assert abs(te.lfdr_rule(real, np.r_[noise, noise]) - t) < 0.2


def test_pi0_count_ratio_and_its_bound():
    R = np.r_[np.linspace(0, 1, 500), np.linspace(3, 4, 500)]
    N = np.linspace(0, 2, 1000)
    assert abs(te.pi0_of(R, N) - 1.0) < 0.02              # 500 below N's median of 1 for 500 of N
    assert te.pi0_of(R[:10], N) <= 10 / 1000 + 1e-12     # never more noise than real peaks


def test_knee_readings():
    rng = np.random.default_rng(1)
    noise = rng.normal(2, 0.5, 4000)
    real = np.r_[rng.normal(2, 0.5, 3000), rng.normal(5, 0.4, 1000)]
    lo, hi = te.knee_rule(real, noise), te.knee_high_rule(real, noise)
    assert lo < hi, (lo, hi)        # the lowest t reaching 95 % of the maximum excess lies below the highest one


def test_candidates_are_filtered():
    m = dict(score=np.array([1.0, 2.0, 3.0]), ok=np.array([True, False, True]), noise_ok=np.array([True, True, False]))
    assert te._cand(m).tolist() == [1.0]


def test_public_names():
    priv = ["zz_one", "aa_two"]
    assert te.public_name("bgal", priv) == "EMPIAR-10204"
    assert te.public_name("cryoppp_10081", priv) == "C-10081"
    assert te.public_name("cryoppp_x10059", priv) == "EMPIAR-10059"
    assert te.public_name("empiar_10489", priv) == "EMPIAR-10489"
    assert te.public_name("aa_two", priv) == "ih2" and te.public_name("zz_one", priv) == "ih1"
    assert te.public_name("unlisted", priv) == "ih?"
    assert te.public_name("ih_a", ["ih_a"]) == "ih1" and te.public_name("ih3", []) == "ih3"   # ih<digits> only is public
