# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModeMaps clusters: the mixture takes each particle's coordinate noise out (modes.deconvolved_gmm via
modes.cluster_coordinates) - CPU, numpy only."""
import numpy as np

from celeris import modes as md


def _ari(a, b):
    from scipy.special import comb
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    s = comb(ct, 2).sum()
    sa, sb = comb(ct.sum(1), 2).sum(), comb(ct.sum(0), 2).sum()
    e = sa * sb / comb(len(a), 2)
    return float((s - e) / (0.5 * (sa + sb) - e))


def _table(n=6000, seed=0):
    """Two states at -1 / +1 along mode 1 (spread 0.15), mode 2 pure spread; half of the particles measured well
    (posterior sd 0.2), half poorly (sd 0.95: their posterior means sit near 0). Columns as a Modes3D particle
    table holds them: mode_k (posterior mean under the unit prior), mode_k_sd."""
    rng = np.random.default_rng(seed)
    state = (rng.random(n) < 0.35).astype(int)
    z = np.stack([np.where(state == 1, 1.0, -1.0) + 0.15 * rng.standard_normal(n), 0.5 * rng.standard_normal(n)], 1)
    sd = np.where(rng.random(n) < 0.5, 0.2, 0.95)[:, None] * np.ones((1, 2))
    s2 = sd ** 2
    nv = s2 / (1 - s2)                          # the measurement's noise variance (unit prior)
    meas = z + np.sqrt(nv) * rng.standard_normal(z.shape)
    E = meas * (1 - s2)                         # the posterior mean, shrunk towards 0 by its own noise
    lat = {"mode_1": E[:, 0], "mode_2": E[:, 1], "mode_1_sd": sd[:, 0], "mode_2_sd": sd[:, 1]}
    return lat, state, sd[:, 0]


def test_deconvolved_clusters_follow_the_states_not_the_noise():
    lat, state, sd = _table()
    row = np.arange(len(state))
    g0 = md.cluster_coordinates(lat, row, [1, 2], 2, 0, deconvolve=False, log=lambda *a: None)
    g1 = md.cluster_coordinates(lat, row, [1, 2], 2, 0, deconvolve=True, log=lambda *a: None)
    good = sd < 0.5
    a0, a1 = _ari(g0["labels"][good], state[good]), _ari(g1["labels"][good], state[good])
    a0_all, a1_all = _ari(g0["labels"], state), _ari(g1["labels"], state)
    print(f"well-measured particles ARI: mixture of the means {a0:.3f}, deconvolved {a1:.3f}; all {a0_all:.3f} / "
          f"{a1_all:.3f}")
    assert a1 > 0.95, a1
    assert a1_all > a0_all + 0.05, (a0_all, a1_all)
    # the weights: the states' shares, not a cluster of the poorly measured particles
    assert abs(sorted(g1["weights"])[0] - 0.35) < 0.03, g1["weights"]


def test_deconvolved_without_sd_columns_is_the_plain_mixture():
    lat, state, _ = _table(n=2000, seed=1)
    lat = {k: v for k, v in lat.items() if not k.endswith("_sd")}
    seen = []
    row = np.arange(len(state))
    g = md.cluster_coordinates(lat, row, [1, 2], 2, 0, deconvolve=True, log=seen.append)
    ref = md.gmm(np.stack([lat["mode_1"], lat["mode_2"]], 1), 2, seed=0)
    assert np.array_equal(g["labels"], ref["labels"])
    assert seen and "posterior sd" in seen[0]


def test_deconvolved_gmm_one_cluster_and_noise_free_rows():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3000, 3)) * [1.0, 0.5, 0.2] + [2.0, -1.0, 0.0]
    g = md.deconvolved_gmm(X, np.zeros_like(X), 1, seed=0)
    assert np.allclose(g["means"][0], X.mean(0), atol=1e-6)
    assert np.allclose(np.diag(g["covs"][0]), X.var(0), rtol=1e-3)
    assert g["labels"].shape == (3000,) and np.allclose(g["probs"], 1.0)


def test_deconvolved_probabilities_are_those_of_the_returned_parameters():
    """Stopped before convergence (n_iter 2): probs, labels and loglik belong to the means / spreads / weights
    returned, not to the step before them."""
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.standard_normal((500, 2)) - 2, rng.standard_normal((300, 2)) + 2])
    nv = rng.uniform(0.1, 1.0, X.shape)
    g = md.deconvolved_gmm(X, nv, 2, seed=0, n_init=1, n_iter=2)
    lp = np.stack([np.log(g["weights"][c]) - 0.5 * (((X - g["means"][c]) ** 2 / (np.diag(g["covs"][c]) + nv))
                                                    + np.log(2 * np.pi * (np.diag(g["covs"][c]) + nv))).sum(1)
                   for c in range(2)], 1)
    lse = np.logaddexp(lp[:, 0], lp[:, 1])
    assert np.allclose(g["probs"], np.exp(lp - lse[:, None]), atol=1e-10)
    assert np.isclose(g["loglik"], lse.sum()) and np.array_equal(g["labels"], g["probs"].argmax(1))


def test_deconvolve_is_opt_in():
    """The noise-aware mixture is opt-in: held-out two-state sets with weak modes clustered worse with it (a 20 %
    partner: ARI 0.200 -> -0.031, docs/covariance-modes.md). A ModeMaps job without the setting runs the plain mixture
    and does not cite the deconvolution paper; with it on, it does."""
    from celeris import citations
    assert md.ModeMapsSettings().deconvolve is False
    lat, state, _ = _table(n=2000, seed=2)
    row = np.arange(len(state))
    g = md.cluster_coordinates(lat, row, [1, 2], 2, 0, log=lambda *a: None)
    ref = md.gmm(np.stack([lat["mode_1"], lat["mode_2"]], 1), 2, seed=0)
    assert np.array_equal(g["labels"], ref["labels"])
    assert "bovy2011" not in citations.keys_for("ModeMaps", dict(kind="clusters"))
    assert "bovy2011" in citations.keys_for("ModeMaps", dict(kind="clusters", deconvolve=True))
