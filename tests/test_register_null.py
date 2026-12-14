# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Register scan null (modelbuild.register_scan): the best threading is the best of
2 REG_SHIFTS + 1 shifts, so its z must be against shuffles that go through the same search over shifts. On a chain whose
side-chain fits carry no information about its sequence the best threading's z then centres near 0 and rarely passes
ROT_Z; against shuffles scored once (a plain null) it sits well above 0. CPU, no map: modelstretch.side_fit replaced by
random fits."""
from types import SimpleNamespace

import numpy as np

from celeris import modelbuild as mb
from celeris import modelstretch as mst


def _fake_engine(seq):
    n = len(seq)
    return SimpleNamespace(nres=n, res_start=np.arange(n), model=SimpleNamespace(chain=np.array(["A"] * n)),
                           T=SimpleNamespace(atom_res=np.arange(n), res_name=np.array(seq)))


def test_best_threading_z_is_against_maximised_shuffles(monkeypatch):
    rng = np.random.default_rng(1)
    zs, z0s = [], []
    for trial in range(30):
        seq = list(rng.choice(mb.AMINO, 24))
        F = rng.normal(0.0, 1.0, (len(seq), len(mb.AMINO)))          # fits that say nothing about the sequence
        monkeypatch.setattr(mst, "side_fit", lambda eng, rr, _F=F: _F[np.asarray(rr)].copy())
        out = mb.register_scan(_fake_engine(seq), residues=list(range(len(seq))), method="rotamer")
        zs.append(out["z"])
        z0s.append(out["z0"])
    # the old null (each shuffle once, at shift 0): mean z of the best threading +1.61, 18 / 30 at z >= ROT_Z; the
    # maximised null: +0.03, 1 / 30
    assert abs(np.mean(zs)) < 0.5, np.mean(zs)
    assert np.mean(np.asarray(zs) >= mb.ROT_Z) <= 0.2, zs
    assert abs(np.mean(z0s)) < 0.5, np.mean(z0s)                     # z0 (no selection) stays centred too


def test_no_usable_positions_is_not_decided(monkeypatch):
    """side_fit all NaN (no backbone atoms to place side chains on): a defined "not decided" result, statistics
    unavailable, nothing to apply (not a TypeError)."""
    seq = list(np.random.default_rng(2).choice(mb.AMINO, 20))
    monkeypatch.setattr(mst, "side_fit", lambda eng, rr: np.full((len(rr), len(mb.AMINO)), np.nan))
    out = mb.register_scan(_fake_engine(seq), residues=list(range(len(seq))), method="rotamer")
    assert out["level"] == "none" and out["verdict"].startswith("not decided")
    assert out["z"] is None and out["z0"] is None and out["margin"] is None and out["best"] == 0
    assert all(x["score"] is None for x in out["shifts"])


def test_degenerate_null_is_uninformative(monkeypatch):
    """A uniform chain with identical fits: every shuffle scores alike, so the null has no spread - no z (not z 43300
    and z0 1.6e12 from rounded observations against an unrounded null)."""
    seq = ["ALA"] * 24
    F = np.tile(np.linspace(0.1, 2.0, len(mb.AMINO)), (len(seq), 1))
    monkeypatch.setattr(mst, "side_fit", lambda eng, rr: F[np.asarray(rr)].copy())
    out = mb.register_scan(_fake_engine(seq), residues=list(range(len(seq))), method="rotamer")
    assert out["z"] is None and out["z0"] is None
    assert out["level"] == "none" and out["verdict"].startswith("not decided")


def test_statistics_on_unrounded_scores(monkeypatch):
    """The z is computed from the unrounded best score: rounding the observation to 4 decimals moves it by up to
    5e-5, which against a null of spread ~1e-4 is a z of ~0.5."""
    rng = np.random.default_rng(3)
    seq = list(rng.choice(mb.AMINO, 24))
    F = 1.0 + 1e-3 * rng.normal(size=(len(seq), len(mb.AMINO)))
    monkeypatch.setattr(mst, "side_fit", lambda eng, rr: F[np.asarray(rr)].copy())
    out = mb.register_scan(_fake_engine(seq), residues=list(range(len(seq))), method="rotamer")
    mu, sd = out["null"]["mean"], out["null"]["sd"]
    col = {n: k for k, n in enumerate(mb.AMINO)}
    sft, n = out["best"], len(seq)
    raw = np.mean([F[i, col[seq[i + sft]]] / 4.0 for i in range(n) if 0 <= i + sft < n])
    assert out["z"] is not None and abs(out["z"] - (raw - mu) / sd) < 0.01, (out["z"], (raw - mu) / sd)
