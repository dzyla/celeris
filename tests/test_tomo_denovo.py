# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Several de novo starts of a subtomogram refinement (tomo_denovo, TomoRefine3D denovo_starts) on simulated tilt
series (CPU): the particle subset carries exactly its rows of every per-particle and per-image array, the starts'
in-plane angles turn only about the map's z axis, each half set's score reads only its own particles' fit above the
join resolution (half 1's choice unchanged when half 2's images change), and a TomoRefine3D with denovo_starts > 1 runs
them, records them and goes on from each half set's best start."""

import numpy as np
import pytest
import torch

from celeris import tomo_denovo as td
from celeris import tomo_refine as tf
from celeris import tomojobs
from test_tomo_refine import project_with_stacks, simulate


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("denovo")
    star, X, sub, part, vmap = simulate(tmp, seed=1, noise=1.0)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp, X, sub, part, (np.arange(n) % 2 + 1))
    return P, reg, j3


def test_subset_takes_the_rows_of_every_array(sim):
    P, reg, j3 = sim
    S = tf.TomoSet.load(P, j3.id, torch.device("cpu"))
    idx = td.subset_rows(S, 12, seed=0)
    assert len(idx) == 12 and np.all(np.diff(idx) > 0)
    U = S.subset(idx)
    assert (U.n, int((U.half == 0).sum()), int((U.half == 1).sum())) == (12, 6, 6)
    assert np.all(np.diff(U.half.numpy()) >= 0)                        # half sets contiguous (half_range)
    for k, i in enumerate(idx):
        a, b = int(S.start[i]), int(S.start[i + 1])
        c, d = int(U.start[k]), int(U.start[k + 1])
        assert torch.equal(S.img[a:b], U.img[c:d]) and torch.equal(S.At[a:b], U.At[c:d])
        assert torch.equal(S.ctfp[a:b], U.ctfp[c:d]) and torch.equal(S.Mp[i], U.Mp[k]) and S.uid[i] == U.uid[k]
        assert torch.all(U.pid[c:d] == k)
    assert U.Mp.data_ptr() != S.Mp.data_ptr() and U.img.data_ptr() != S.img.data_ptr()    # copies
    S.extra = torch.zeros(S.n)                                         # an unknown per-particle array is refused
    with pytest.raises(ValueError, match="extra"):
        S.subset(idx)
    del S.extra
    assert np.array_equal(td.subset_rows(S, 10 * S.n, 0), np.arange(S.n))
    for k in (1, 2, 5, 13):                                            # exactly k, both half sets in it (k >= 2)
        r = td.subset_rows(S, k, seed=1)
        h = S.half.numpy()[r]
        assert len(r) == k and (k < 2 or (h == 0).any() and (h == 1).any())


def test_spins_keep_the_axis_and_differ_per_start():
    g = torch.as_tensor(np.random.default_rng(0).normal(size=(50, 3, 3)), dtype=torch.float32)
    Mp = torch.linalg.qr(g)[0]
    a, b, a2 = td.spin_frames(Mp, 3, 1), td.spin_frames(Mp, 3, 2), td.spin_frames(Mp, 3, 1)
    assert torch.allclose(a[:, :, 2], Mp[:, :, 2], atol=1e-5)          # the map's z axis where it was
    assert torch.equal(a, a2) and not torch.allclose(a, b)


def test_fit_score_reads_the_band_above_the_join():
    box_a, apix = 400.0, 8.0                                           # 50 px: shells 1 .. 25
    k0, k1 = td.score_band(box_a, apix, 40.0)
    assert (k0, k1) == (11, 22)                                        # 36.4 A .. 2.2 px (18.2 A)
    t = torch.zeros(3, 26, dtype=torch.float64)
    t[1], t[2] = 4.0, 9.0                                              # sqrt(4) sqrt(9) = 6
    t[0, :11] = 6.0                                                    # 40 A and coarser: not counted
    t[0, 11:] = 3.0                                                    # correlation 0.5
    assert td.half_fit_score(t, box_a, apix, 40.0) == pytest.approx(0.5)
    t[0, 17:], t[2, 17:] = 0.0, 0.0                                    # past the alignment band: counted 0
    assert td.half_fit_score(t, box_a, apix, 40.0) == pytest.approx(0.5 * 6 / 12)
    t[2, 11:] = 0.0                                                    # no model in the band: never chosen
    assert td.half_fit_score(t, box_a, apix, 40.0) == -np.inf
    assert td.half_fit_score(None, box_a, apix, 40.0) == -np.inf
    assert td.half_fit_score(t, box_a, apix, 10.0) == -np.inf          # no shell between 10 A and 2.2 px


def _fake_run(S_, n_iter, global_iters, log):
    """A start whose fit per half set depends only on that half's images and the start's spun frames: half 1 prefers
    start 2 whatever half 2 holds, half 2's preference follows its own images."""
    half = S_.half.numpy()
    rows = half[S_.pid.numpy()]
    spin = float(S_.Mp[:, 0, 1].sum())                                 # (differs per start: spin_frames)
    fs = torch.zeros(2, 3, 30, dtype=torch.float64)
    for h in (0, 1):
        d = float(S_.img[torch.as_tensor(rows == h)].double().abs().mean())
        fs[h, 1], fs[h, 2] = 1.0, 1.0
        fs[h, 0] = 0.5 + 0.1 * np.cos(spin * (1 + h) + (d if h == 1 else 0.0))
    halves = [torch.full((8, 8, 8), float(spin) + 10 * h) for h in (0, 1)]
    return dict(fsc=torch.ones(30), res=20.0, res_align=20.0, halves=halves, b=8, fit_shells=fs)


def test_each_half_chooses_by_its_own_particles_only(sim, monkeypatch):
    """Half 1's start (its fit per start, its choice and its map) does not move when half 2's images change; half 2's
    choice reads half 2's images; the returned maps are each half's own map of its own best start."""
    P, reg, j3 = sim
    monkeypatch.setattr(td, "MIN_START_PARTICLES", 8)
    S = tf.TomoSet.load(P, j3.id, torch.device("cpu"))
    a = td.select_start(S, _fake_run, 4, 1000, 3, 40.0, 60.0, 1, log=lambda m: None)
    S2 = tf.TomoSet.load(P, j3.id, torch.device("cpu"))
    two = torch.as_tensor(S2.half.numpy()[S2.pid.numpy()] == 1)
    found = False
    for k in range(1, 40):                     # half 2's images changed until half 2 chooses another start
        S2.img[two] = torch.as_tensor(np.random.default_rng(k).normal(size=tuple(S2.img[two].shape)) * k,
                                      dtype=S2.img.dtype)
        b = td.select_start(S2, _fake_run, 4, 1000, 3, 40.0, 60.0, 1, log=lambda m: None)
        assert b[2]["chosen"][0] == a[2]["chosen"][0]
        assert [r["fit"][0] for r in b[2]["runs"]] == [r["fit"][0] for r in a[2]["runs"]]
        assert torch.equal(b[0][0], a[0][0])
        if b[2]["chosen"][1] != a[2]["chosen"][1]:
            found = True
            break
    assert found                                                       # (half 2's own choice does follow its data)
    for res in (a, b):
        fits = np.array([r["fit"] for r in res[2]["runs"]], dtype=float)
        assert [int(np.argmax(fits[:, h])) + 1 for h in (0, 1)] == res[2]["chosen"]


def test_refinement_runs_the_starts_and_goes_on_from_the_best(sim, monkeypatch):
    P, reg, j3 = sim
    monkeypatch.setattr(td, "MIN_START_PARTICLES", 8)                 # (a 36-particle simulation)
    base = dict(sym="C1", n_iter=4, res_start_a=30.0, diameter_a=150.0, sharpen=False, mask="none", global_iters=1,
                global_step_deg=30.0, global_cone_deg=10.0, join_halves_a=40.0)
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(base, denovo_starts=2, denovo_particles=16,
                                                                     seed=2))
    s = reg["TomoRefine3D"].run(P, j)
    r = s["denovo_starts"]
    assert s["start"] == "denovo_starts" and r["starts"] == 2 and r["particles"] == 16 and len(r["runs"]) == 2
    for h in (0, 1):                                                   # each half set its own best fit
        fits = [x["fit"][h] for x in r["runs"]]
        assert all(f_ is not None for f_ in fits) and r["runs"][r["chosen"][h] - 1]["fit"][h] == max(fits)
    assert s["particles"] == 36                                        # the run on every particle after the starts
    j1 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(base))     # one start: as before
    s1 = reg["TomoRefine3D"].run(P, j1)
    assert "denovo_starts" not in s1 and s1["start"] == "reconstruction"


def test_too_few_particles_run_one_start(sim):
    """Starts of fewer than MIN_START_PARTICLES particles give no fit to choose by: one run, as before."""
    P, reg, j3 = sim
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=3, res_start_a=30.0,
                                                                     diameter_a=150.0, sharpen=False, mask="none",
                                                                     global_iters=1, global_step_deg=30.0,
                                                                     global_cone_deg=10.0, join_halves_a=40.0,
                                                                     denovo_starts=4, denovo_particles=5000))
    s = reg["TomoRefine3D"].run(P, j)
    assert s["start"] == "reconstruction" and s["denovo_starts"]["skipped"] == "too few particles"
    assert s["denovo_starts"]["particles"] == 9                       # (36 / 4 starts)
