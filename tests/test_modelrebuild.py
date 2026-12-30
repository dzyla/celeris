# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The editor's Rebuild (modelrebuild.py): backbone torsions <-> coordinates, cyclic coordinate descent closing a stretch onto
its anchors, and the whole tool on a real fragment in its own map - a stretch put straight comes back near its place, the
candidates step, the editor's op starts a live refinement that Accept keeps as one history entry and undo takes back. CPU."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_modelrefine import APIX, RES, SILENT, frag, synth  # noqa: E402

from celeris import modelrebuild as rb  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import modelzone as mz  # noqa: E402


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case):
    m, v, o = case
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def _ca(eng, a, b):
    return [eng.T.res_atoms[i]["CA"] for i in range(a, b + 1)]


# (the timeout is a hang guard: it returns once settled; GitHub's 4-core runners took longer than 180 s)
def _settle(eng, timeout=900.0):
    import time
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        if f["phase"] in ("settled", "failed"):
            return f
        time.sleep(0.02)
    return eng.live_frame(0)


def test_torsions_and_closure(case):
    eng = engine(case)
    a, b = rb.stretch(eng, 20)
    assert (a, b) == (18, 22)
    ch = rb._Chain(eng, eng.x.astype(np.float64), a, b)
    rng = np.random.default_rng(1)
    t = rng.uniform(-180, 180, (16, 1 + 2 * ch.n))
    t[:, 1::2][:, ch.pro] = ch.phi0[ch.pro]
    P = ch.build(t)
    d = (ch.torsions(P) - t + 180) % 360 - 180
    assert np.abs(d).max() < 1e-6                              # torsions <-> NeRF coordinates
    Pt = ch.build(torch.as_tensor(t, dtype=torch.float64)).numpy()
    assert np.abs(Pt - P).max() < 1e-6                         # the torch builder (the polish) is the same chain
    # ideal bond lengths along the chain
    full = np.concatenate([np.broadcast_to(ch.base, (16, 3, 3)), P], 1)
    L = np.linalg.norm(np.diff(full, axis=1), axis=2)
    assert np.allclose(L[:, 2::3], rb.B_CN, atol=1e-6) and np.allclose(L[:, 3::3], rb.B_NCA, atol=1e-6)
    Q = ch.ccd(P, sweeps=600, tol=0.0)
    assert np.median(ch.gap(Q)) < 0.2 and np.median(ch.gap(P)) > 2.0   # cyclic coordinate descent closes random starts
    assert np.allclose(np.linalg.norm(np.diff(np.concatenate([np.broadcast_to(ch.base, (16, 3, 3)), Q], 1), axis=1), axis=2), L)


def test_stretch_limits(case):
    eng = engine(case)
    n = eng.nres
    assert rb.stretch(eng, 0) == (1, 2)                        # clipped: the chain's first residue stays as the anchor
    assert rb.stretch(eng, n - 1) == (n - 3, n - 2)
    with pytest.raises(ValueError):
        rb.stretch(eng, residues=[n - 2, n - 1])               # one residue before the last: too short to close
    a, b = rb.stretch(eng, residues=[5, 30])
    assert b - a + 1 == rb.MAX_LEN


def test_straight_stretch_rebuilt(case):
    eng = engine(case)
    truth = eng.x.copy()
    a, b = 22, 26
    ch = rb._Chain(eng, truth.astype(np.float64), a, b)
    x = rb._full_atoms(eng, truth.astype(np.float64), ch,
                       ch.build(np.r_[130.0, np.tile([-120.0, 130.0], ch.n)][None])[0]).astype(truth.dtype)
    cas = _ca(eng, a, b)
    before = np.sqrt(((x[cas] - truth[cas]) ** 2).sum(1).mean())
    assert before > 3.0
    eng.x = x.copy()
    z, xs, note = rb.rebuild_start(eng, 24)
    assert note["rebuild"] == [a, b] and note["candidates"] >= 2 and note["gap"] < rb.CLOSE_A
    assert set(range(a - 1, b + 2)) == set(int(r) for r in z["residues"])
    best = min(np.sqrt(((rb.rebuild_start(eng, 24, index=k)[1][cas] - truth[cas]) ** 2).sum(1).mean()) for k in range(2))
    assert best < 1.0, best                                    # one of the first two candidates is back near its place
    # the editor's op: a live refinement from candidate 0, Accept = one history entry, undo = the model before it
    n0 = len(eng.history)
    out = mz._handle(None, None, eng, "rebuild", dict(residue=24, index=0))
    assert out["live"] and out["what"] == "rebuild" and out["note"]["candidate"] == 0
    f = _settle(eng)
    assert f["phase"] == "settled"
    eng.accept()
    assert len(eng.history) == n0 + 1
    after = np.sqrt(((eng.x[cas] - truth[cas]) ** 2).sum(1).mean())
    assert after < before
    eng.undo()
    assert np.allclose(eng.x, x)
